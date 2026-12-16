// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

/// @file Tiles.cc
///
/// @brief Group tiles: tools on grids where a stencil often reads a tile instead of a leaf.
/// The other groups run on narrow band level sets, whose tiles are only the background.

#include "Harness.h"

#include <openvdb/tools/Filter.h>
#include <openvdb/tools/GridOperators.h>
#include <openvdb/tools/GridTransformer.h>
#include <openvdb/tools/Interpolation.h>

#include <algorithm>
#include <cmath>

namespace bench {

namespace {

const float kVoxelSize = 1.0f / 512.0f;

/// A ball in index space, built from tiles inside and leaves at the surface
struct Ball
{
    Vec3d center;
    double radius;
    double band; // half width of the leaves around the surface, in voxels
    bool fog;    // fog volume with an active interior, or a level set with an inactive one
    float voxelSize;

    float value(double distance) const
    {
        if (fog) return float(std::min(1.0, std::max(0.0, 0.5 - (distance - radius) / (2.0 * band))));
        const double limit = band * double(voxelSize);
        return float(std::min(limit, std::max(-limit, (distance - radius) * double(voxelSize))));
    }

    float interior() const { return fog ? 1.0f : -float(band * double(voxelSize)); }
};

/// The nearest and farthest distance from a point to the voxels of a cube of voxels
void
distanceRange(const Vec3d& point, const Coord& origin, int size, double& nearest, double& farthest)
{
    double nearestSquared = 0.0, farthestSquared = 0.0;
    for (int axis = 0; axis < 3; ++axis) {
        const double low = double(origin[axis]), high = double(origin[axis] + size - 1);
        const double toNearest = point[axis] < low ? low - point[axis] :
            (point[axis] > high ? point[axis] - high : 0.0);
        const double toFarthest = std::max(std::abs(point[axis] - low), std::abs(point[axis] - high));
        nearestSquared += toNearest * toNearest;
        farthestSquared += toFarthest * toFarthest;
    }
    nearest = std::sqrt(nearestSquared);
    farthest = std::sqrt(farthestSquared);
}

/// A cube of 128 voxels becomes one tile when it is inside, and else it is split in cubes of 8
void
fillCell(FloatTree& tree, const Ball& ball, const Coord& origin, int size)
{
    double nearest = 0.0, farthest = 0.0;
    distanceRange(ball.center, origin, size, nearest, farthest);
    if (nearest > ball.radius + ball.band) return;
    if (farthest < ball.radius - ball.band) {
        tree.addTile(size == 128 ? 2 : 1, origin, ball.interior(), ball.fog);
        return;
    }
    if (size == 128) {
        for (int x = 0; x < 128; x += 8) {
            for (int y = 0; y < 128; y += 8) {
                for (int z = 0; z < 128; z += 8) fillCell(tree, ball, origin.offsetBy(x, y, z), 8);
            }
        }
        return;
    }
    for (int x = 0; x < 8; ++x) {
        for (int y = 0; y < 8; ++y) {
            for (int z = 0; z < 8; ++z) {
                const Coord xyz = origin.offsetBy(x, y, z);
                const double distance = (xyz.asVec3d() - ball.center).length();
                tree.setValueOn(xyz, ball.value(distance));
            }
        }
    }
}

FloatGrid::Ptr
makeBall(float voxelSize, bool fog)
{
    Ball ball;
    ball.center = Vec3d(0.5 / double(voxelSize));
    ball.radius = 0.4 / double(voxelSize);
    ball.band = 3.0;
    ball.fog = fog;
    ball.voxelSize = voxelSize;

    FloatGrid::Ptr grid = FloatGrid::create(fog ? 0.0f : float(ball.band * double(voxelSize)));
    grid->setTransform(math::Transform::createLinearTransform(voxelSize));
    grid->setGridClass(fog ? GRID_FOG_VOLUME : GRID_LEVEL_SET);
    const int first = int(std::floor((ball.center[0] - ball.radius - ball.band) / 128.0)) * 128;
    const int last = int(std::ceil((ball.center[0] + ball.radius + ball.band) / 128.0)) * 128;
    for (int x = first; x < last; x += 128) {
        for (int y = first; y < last; y += 128) {
            for (int z = first; z < last; z += 128) fillCell(grid->tree(), ball, Coord(x, y, z), 128);
        }
    }
    return grid;
}

/// A smooth function, so that a tile and the leaves next to it agree
float
smooth(double x, double y, double z)
{
    return float(std::sin(0.11 * x) + std::cos(0.07 * y) + 0.05 * z - 3.0);
}

uint32_t
mixCell(int x, int y, int z)
{
    uint32_t hash = uint32_t(x) * 73856093u ^ uint32_t(y) * 19349663u ^ uint32_t(z) * 83492791u;
    hash ^= hash >> 13;
    hash *= 0x5bd1e995u;
    hash ^= hash >> 15;
    return hash;
}

/// Cubes of 8 voxels, chosen by a hash: 40% an active tile, 40% a leaf and 20% empty
FloatGrid::Ptr
makeBlocks(float voxelSize)
{
    FloatGrid::Ptr grid = FloatGrid::create(0.0f);
    grid->setTransform(math::Transform::createLinearTransform(voxelSize));
    FloatTree& tree = grid->tree();
    const int cells = 24;
    for (int cx = 0; cx < cells; ++cx) {
        for (int cy = 0; cy < cells; ++cy) {
            for (int cz = 0; cz < cells; ++cz) {
                const Coord origin(8 * cx, 8 * cy, 8 * cz);
                const uint32_t kind = mixCell(cx, cy, cz) % 5;
                if (kind < 2) {
                    tree.addTile(1, origin, smooth(origin[0] + 3.5, origin[1] + 3.5, origin[2] + 3.5), true);
                } else if (kind < 4) {
                    for (int x = 0; x < 8; ++x) {
                        for (int y = 0; y < 8; ++y) {
                            for (int z = 0; z < 8; ++z) {
                                const Coord xyz = origin.offsetBy(x, y, z);
                                tree.setValueOn(xyz, smooth(xyz[0], xyz[1], xyz[2]));
                            }
                        }
                    }
                }
            }
        }
    }
    return grid;
}

void
runCase(Context& context, const std::string& label, const FloatGrid& grid)
{
    std::cerr << "tiles: " << label << ": " << grid.tree().leafCount() << " leaves, "
        << grid.tree().activeTileCount() << " active tiles, " << grid.activeVoxelCount()
        << " active voxels" << std::endl;

    runAccessorPatterns(context, grid, label);

    auto row = [&](const std::string& tool, auto&& compute) {
        if (!context.wanted(tool, label)) return;
        context.progress(tool, label);
        auto result = compute();
        const Timing timing = context.time(
            []() { return 0; }, [&](int&) { result = compute(); });
        Digest digest;
        digest.addGrid(*result);
        context.record(tool, label, timing, digest);
    };
    row("gradient", [&]() { return tools::gradient(grid); });
    row("laplacian", [&]() { return tools::laplacian(grid); });
    row("meanCurvature", [&]() { return tools::meanCurvature(grid); });

    {
        const std::string tool = "tools::Filter mean 3";
        if (context.wanted(tool, label)) {
            context.progress(tool, label);
            FloatGrid::Ptr last;
            const Timing timing = context.time(
                [&]() { return grid.deepCopy(); },
                [&](FloatGrid::Ptr& copy) {
                    tools::Filter<FloatGrid> filter(*copy);
                    filter.mean(3);
                    last = copy;
                });
            Digest digest;
            digest.addGrid(*last);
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
}

} // anonymous namespace

void
runTiles(Context& context)
{
    const std::string size = voxelLabel(kVoxelSize);
    {
        FloatGrid::Ptr grid = makeBall(kVoxelSize, /*fog=*/true);
        runCase(context, "solid ball " + size, *grid);
    }
    {
        FloatGrid::Ptr grid = makeBall(kVoxelSize, /*fog=*/false);
        runCase(context, "level set ball " + size, *grid);
    }
    {
        FloatGrid::Ptr grid = makeBlocks(kVoxelSize);
        runCase(context, "mixed blocks " + size, *grid);
    }
    if (FloatGrid::Ptr cloud = loadFloatGrid(context.options().cloudPath)) {
        runCase(context, "cloud", *cloud);
    }
}

} // namespace bench
