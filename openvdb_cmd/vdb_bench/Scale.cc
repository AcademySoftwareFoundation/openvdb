// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

/// @file Scale.cc
///
/// @brief Group scale: what a search from the root costs as the tree grows, and tools on
/// grids that are larger than the caches or have many root entries. The group is not
/// part of all, since it needs a few GB and takes several minutes.

#include "Harness.h"

#include <openvdb/points/PointDataGrid.h>
#include <openvdb/points/PointSample.h>
#include <openvdb/points/PointScatter.h>
#include <openvdb/tools/Filter.h>
#include <openvdb/tools/GridOperators.h>
#include <openvdb/tools/GridTransformer.h>
#include <openvdb/tools/Interpolation.h>
#include <openvdb/tools/SignedFloodFill.h>

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/partitioner.h>

#include <initializer_list>
#include <random>

#if defined(__has_include)
#if __has_include(<openvdb/tree/NeighborAccessor.h>)
#include <openvdb/tree/NeighborAccessor.h>
#define BENCH_HAS_NEIGHBOR_ACCESSOR 1
#endif
#endif

namespace bench {

namespace {

using LeafType = FloatTree::LeafNodeType;
using UpperType = FloatTree::RootNodeType::ChildNodeType;

constexpr int kLeafDim = int(LeafType::DIM);
constexpr int kUpperDim = int(UpperType::DIM);

/// True if a row of one of the tools and one of the names is wanted, so that a grid is
/// only built when it is used
bool
anyWanted(const Context& context, std::initializer_list<std::string> tools,
    std::initializer_list<std::string> names)
{
    for (const std::string& tool : tools) {
        for (const std::string& name : names) {
            if (context.wanted(tool, name)) return true;
        }
    }
    return false;
}

////////////////////////////////////////
// Parent lookup

/// Every row visits this many leaves, so that the time per leaf is the time over 2^21
constexpr size_t kVisits = size_t(1) << 21;

/// One block of side^3 leaves in each of perAxis^3 upper nodes, so that the root has
/// perAxis^3 entries. A block is centered on a corner of parent nodes, so that the
/// neighbors of its leaves are in other parent nodes. The 8 corner voxels of every leaf
/// are active, so that the corner reads of a leaf fill all 27 regions.
FloatGrid::Ptr
makeSpreadBlocks(int perAxis, int side)
{
    FloatGrid::Ptr grid = FloatGrid::create(0.0f);
    FloatTree& tree = grid->tree();
    const int half = (side / 2) * kLeafDim;
    for (int i = 0; i < perAxis; ++i) {
        for (int j = 0; j < perAxis; ++j) {
            for (int k = 0; k < perAxis; ++k) {
                const Coord center(i * kUpperDim + kUpperDim / 2, j * kUpperDim + kUpperDim / 2,
                    k * kUpperDim + kUpperDim / 2);
                for (int a = 0; a < side; ++a) {
                    for (int b = 0; b < side; ++b) {
                        for (int c = 0; c < side; ++c) {
                            const Coord origin = center.offsetBy(
                                a * kLeafDim - half, b * kLeafDim - half, c * kLeafDim - half);
                            LeafType* leaf = tree.touchLeaf(origin);
                            for (int corner = 0; corner < 8; ++corner) {
                                const Coord xyz = origin.offsetBy((corner & 1) ? kLeafDim - 1 : 0,
                                    (corner & 2) ? kLeafDim - 1 : 0, (corner & 4) ? kLeafDim - 1 : 0);
                                leaf->setValueOn(xyz, float((xyz[0] * 7 + xyz[1] * 13 + xyz[2] * 29) % 101));
                            }
                        }
                    }
                }
            }
        }
    }
    return grid;
}

/// The leaves repeated up to kVisits, in tree order or shuffled with a fixed seed
std::vector<const LeafType*>
makeVisits(const FloatTree& tree, bool shuffled)
{
    std::vector<const LeafType*> leaves;
    tree.getNodes(leaves);
    std::vector<const LeafType*> visits;
    visits.reserve(kVisits + leaves.size());
    while (visits.size() < kVisits) visits.insert(visits.end(), leaves.begin(), leaves.end());
    visits.resize(kVisits);
    if (shuffled) {
        // The output of mt19937 is fixed by the standard, unlike std::shuffle
        std::mt19937 random(7);
        for (size_t i = visits.size() - 1; i > 0; --i) {
            std::swap(visits[i], visits[size_t(random()) % (i + 1)]);
        }
    }
    return visits;
}

using ConstAccessor = FloatGrid::ConstAccessor;

OPENVDB_NO_INLINE double
valueCorners(const LeafType& leaf, ConstAccessor& accessor)
{
    double sum = 0.0;
    for (auto iter = leaf.cbeginValueOn(); iter; ++iter) {
        const Coord xyz = iter.getCoord();
        for (int i = 0; i < 8; ++i) {
            sum += accessor.getValue(xyz.offsetBy((i & 1) ? 1 : -1, (i & 2) ? 1 : -1, (i & 4) ? 1 : -1));
        }
    }
    return sum;
}

#ifdef BENCH_HAS_NEIGHBOR_ACCESSOR

using Neighbors = tree::NeighborAccessor<const FloatTree>;

OPENVDB_NO_INLINE double
neighborCorners(const LeafType& leaf, Neighbors& accessor)
{
    accessor.moveTo(leaf.origin());
    double sum = 0.0;
    for (auto iter = leaf.cbeginValueOn(); iter; ++iter) {
        sum += accessor.getValue<1, 1, 1>(iter) + accessor.getValue<-1, 1, 1>(iter) +
            accessor.getValue<1, -1, 1>(iter) + accessor.getValue<-1, -1, 1>(iter) +
            accessor.getValue<1, 1, -1>(iter) + accessor.getValue<-1, 1, -1>(iter) +
            accessor.getValue<1, -1, -1>(iter) + accessor.getValue<-1, -1, -1>(iter);
    }
    return sum;
}

#endif // BENCH_HAS_NEIGHBOR_ACCESSOR

/// Ranges of a fixed size, so that an accessor sees the same leaves for any thread count
template<typename MakeAccessorFunction, typename LeafFunction>
void
visitRow(Context& context, const std::vector<const LeafType*>& visits, const std::string& tool,
    const std::string& name, MakeAccessorFunction makeAccessor, LeafFunction leafFunction)
{
    if (!context.wanted(tool, name)) return;
    context.progress(tool, name);
    std::vector<double> sums(visits.size(), 0.0);
    const Timing timing = context.time(
        []() { return 0; },
        [&](int) {
            tbb::parallel_for(tbb::blocked_range<size_t>(0, visits.size(), 256),
                [&](const tbb::blocked_range<size_t>& range) {
                    auto accessor = makeAccessor();
                    for (size_t i = range.begin(); i != range.end(); ++i) {
                        sums[i] = leafFunction(*visits[i], accessor);
                    }
                }, tbb::simple_partitioner());
        });
    Digest digest;
    digest.addArray(sums);
    context.record(tool, name, timing, digest);
}

void
runParentLookup(Context& context)
{
    struct Shape { int perAxis; int side; };
    // From a few hundred leaves that stay in the L2 cache to 262144 leaves (about 550 MB),
    // with 1, 64 and 4096 root entries
    const Shape shapes[] = {{1, 8}, {1, 16}, {1, 64}, {4, 2}, {4, 4}, {4, 16}, {16, 2}, {16, 4}};
    for (const Shape& shape : shapes) {
        const int rootEntries = shape.perAxis * shape.perAxis * shape.perAxis;
        const int leafCount = rootEntries * shape.side * shape.side * shape.side;
        const std::string label = std::to_string(rootEntries) + " root entries " +
            std::to_string(leafCount) + " leaves";
        if (!anyWanted(context, {"parent lookup ValueAccessor", "parent lookup NeighborAccessor"},
                {label + " leaf order", label + " shuffled"})) {
            continue;
        }
        FloatGrid::Ptr grid = makeSpreadBlocks(shape.perAxis, shape.side);
        const FloatTree& tree = grid->tree();
        for (bool shuffled : {false, true}) {
            const std::string name = label + (shuffled ? " shuffled" : " leaf order");
            const std::vector<const LeafType*> visits = makeVisits(tree, shuffled);
            visitRow(context, visits, "parent lookup ValueAccessor", name,
                [&]() { return grid->getConstAccessor(); }, valueCorners);
#ifdef BENCH_HAS_NEIGHBOR_ACCESSOR
            visitRow(context, visits, "parent lookup NeighborAccessor", name,
                [&]() { return Neighbors(tree); }, neighborCorners);
#endif
        }
    }
}

////////////////////////////////////////
// Tools on large grids

/// Points scattered in every grid, the same count for each so that rows compare.
/// Enough that a run takes about a second at 8 threads.
constexpr Index64 kPointCount = 40000000;

/// A fog sphere centered on the origin, so that it is in 8 upper nodes
FloatGrid::Ptr
makeOriginSphere(float voxelSize)
{
    FloatGrid::Ptr grid = tools::createLevelSetSphere<FloatGrid>(0.15f, Vec3f(0.0f), voxelSize, 3.0f);
    tools::sdfToFogVolume(*grid);
    return grid;
}

/// Fog spheres of radius 16 voxels, one in each of 8^3 upper nodes around the origin, at a
/// random place in the node. The root has 512 entries and many spheres cross parent nodes.
FloatGrid::Ptr
makeScatteredSpheres(float voxelSize)
{
    const double halfWidth = 3.0;
    const double radius = 16.0;
    const int reach = int(radius + halfWidth) + 1;
    FloatGrid::Ptr grid = FloatGrid::create(float(halfWidth * double(voxelSize)));
    grid->setTransform(math::Transform::createLinearTransform(voxelSize));
    grid->setGridClass(GRID_LEVEL_SET);
    FloatGrid::Accessor accessor = grid->getAccessor();
    std::mt19937 random(11);
    for (int i = -4; i < 4; ++i) {
        for (int j = -4; j < 4; ++j) {
            for (int k = -4; k < 4; ++k) {
                Coord center;
                const Coord corner(i * kUpperDim, j * kUpperDim, k * kUpperDim);
                for (int axis = 0; axis < 3; ++axis) {
                    center[axis] = corner[axis] + reach + int(random() % uint32_t(kUpperDim - 2 * reach));
                }
                for (int x = -reach; x <= reach; ++x) {
                    for (int y = -reach; y <= reach; ++y) {
                        for (int z = -reach; z <= reach; ++z) {
                            const double distance = std::sqrt(double(x * x + y * y + z * z)) - radius;
                            if (std::abs(distance) >= halfWidth) continue;
                            accessor.setValue(center.offsetBy(x, y, z), float(distance * double(voxelSize)));
                        }
                    }
                }
            }
        }
    }
    tools::signedFloodFill(grid->tree());
    tools::sdfToFogVolume(*grid);
    return grid;
}

const std::initializer_list<std::string> kLargeTools = {"points::boxSample",
    "resampleToMatch BoxSampler rotation 30 degrees", "tools::Filter mean 3 4 iterations",
    "meanCurvature"};

void
runLargeCase(Context& context, const std::string& label, const FloatGrid& grid)
{
    std::cerr << "scale: " << label << ": " << grid.tree().leafCount() << " leaves, "
        << grid.tree().root().getTableSize() << " root entries, " << grid.tree().activeTileCount()
        << " active tiles, " << grid.activeVoxelCount() << " active voxels, "
        << (grid.memUsage() >> 20) << " MB" << std::endl;

    {
        const std::string tool = "points::boxSample";
        if (context.wanted(tool, label)) {
            context.progress(tool, label);
            points::PointDataGrid::Ptr scattered = points::uniformPointScatter(grid, kPointCount, 3);
            points::PointDataGrid::Ptr last;
            const Timing timing = context.time(
                [&]() { return scattered->deepCopy(); },
                [&](points::PointDataGrid::Ptr& points) {
                    points::boxSample(*points, grid, "sampled");
                    last = points;
                });
            Digest digest;
            for (auto leaf = last->tree().cbeginLeaf(); leaf; ++leaf) {
                points::AttributeHandle<float> handle(leaf->constAttributeArray("sampled"));
                for (Index i = 0; i < handle.size(); ++i) digest.addValue(handle.get(i));
            }
            context.record(tool, label, timing, digest);
        }
    }

    {
        const std::string tool = "resampleToMatch BoxSampler rotation 30 degrees";
        if (context.wanted(tool, label)) {
            context.progress(tool, label);
            math::Transform::Ptr rotated = math::Transform::createLinearTransform(grid.voxelSize()[0]);
            rotated->postRotate(math::pi<double>() / 6.0, math::Y_AXIS);
            FloatGrid::Ptr last;
            const Timing timing = context.time(
                [&]() {
                    FloatGrid::Ptr destination = FloatGrid::create(grid.background());
                    destination->setTransform(rotated->copy());
                    destination->setGridClass(grid.getGridClass());
                    return destination;
                },
                [&](FloatGrid::Ptr& destination) {
                    tools::resampleToMatch<tools::BoxSampler>(grid, *destination);
                    last = destination;
                });
            // Tasks that overlap write the output in no fixed order, so the exact values vary
            Digest digest;
            digest.addGridCoarse(*last);
            context.record(tool, label, timing, digest);
        }
    }

    {
        // Several iterations, so that a run is not a few milliseconds
        const std::string tool = "tools::Filter mean 3 4 iterations";
        if (context.wanted(tool, label)) {
            context.progress(tool, label);
            FloatGrid::Ptr last;
            const Timing timing = context.time(
                [&]() { return grid.deepCopy(); },
                [&](FloatGrid::Ptr& copy) {
                    tools::Filter<FloatGrid> filter(*copy);
                    filter.mean(3, 4);
                    last = copy;
                });
            Digest digest;
            digest.addGrid(*last);
            context.record(tool, label, timing, digest);
        }
    }

    {
        const std::string tool = "meanCurvature";
        if (context.wanted(tool, label)) {
            context.progress(tool, label);
            FloatGrid::Ptr last = tools::meanCurvature(grid);
            const Timing timing = context.time(
                []() { return 0; }, [&](int&) { last = tools::meanCurvature(grid); });
            Digest digest;
            digest.addGrid(*last);
            context.record(tool, label, timing, digest);
        }
    }
}

void
runLarge(Context& context)
{
    {
        const float voxelSize = 1.0f / 2048.0f;
        const std::string label = "sphere at the origin " + voxelLabel(voxelSize);
        if (anyWanted(context, kLargeTools, {label})) {
            FloatGrid::Ptr grid = makeOriginSphere(voxelSize);
            runLargeCase(context, label, *grid);
        }
    }
    {
        const float voxelSize = 1.0f / 512.0f;
        const std::string label = "512 spheres " + voxelLabel(voxelSize);
        if (anyWanted(context, kLargeTools, {label})) {
            FloatGrid::Ptr grid = makeScatteredSpheres(voxelSize);
            runLargeCase(context, label, *grid);
        }
    }
    if (anyWanted(context, kLargeTools, {"cloud"})) {
        if (FloatGrid::Ptr cloud = loadFloatGrid(context.options().cloudPath)) {
            runLargeCase(context, "cloud", *cloud);
        }
    }
}

} // anonymous namespace

void
runScale(Context& context)
{
    runParentLookup(context);
    runLarge(context);
}

} // namespace bench
