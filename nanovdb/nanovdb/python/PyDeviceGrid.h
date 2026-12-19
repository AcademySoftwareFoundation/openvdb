// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_PYDEVICEGRID_HAS_BEEN_INCLUDED
#define NANOVDB_PYDEVICEGRID_HAS_BEEN_INCLUDED

#include <nanovdb/NanoVDB.h>

#include <cstdint> // for uint32_t, uint64_t
#include <memory> // for std::shared_ptr
#include <utility> // for std::move

namespace pynanovdb {

/// @brief The device side of a DeviceGridHandle (see cuda/PyDeviceGridHandle.h).
class DeviceStorage;

/// @brief A grid's topology counts and leaf layout, from its GridData and
///        TreeData headers. No tools.cuda function changes a grid's topology
///        in place, so they are read once, when the grid reaches the device.
struct GridCounts
{
    nanovdb::GridType type = nanovdb::GridType::Unknown; // says what data1 counts
    uint64_t data1 = 0; // GridData::mData1: valueCount of an index grid, pointCount of a point grid
    uint64_t activeVoxelCount = 0;
    uint32_t nodeCount[3] = {}; // leaf, lower, upper
    uint32_t activeTileCount[3] = {}; // lower, upper, root
    uint64_t firstLeaf = 0; // byte offset of the first leaf from the grid, if there are leaves
    bool     breadthFirst = false; // nodes of each level are contiguous, in breadth-first order

    /// @brief Values indexed by an index grid, including the background.
    uint64_t valueCount() const
    {
        NANOVDB_ASSERT(nanovdb::isIndex(type));
        return data1;
    }
    /// @brief Points of a point grid.
    uint64_t pointCount() const
    {
        NANOVDB_ASSERT(type == nanovdb::GridType::PointIndex);
        return data1;
    }

    /// @brief The counts and leaf layout of the grid whose headers start at
    ///        @a grid, in host memory.
    static GridCounts of(const nanovdb::GridData* grid)
    {
        const auto* tree = static_cast<const nanovdb::TreeData*>(grid->treePtr());
        GridCounts  counts;
        counts.type = grid->mGridType;
        counts.data1 = grid->mData1;
        counts.activeVoxelCount = tree->mVoxelCount;
        for (int i = 0; i < 3; ++i) {
            counts.nodeCount[i] = tree->mNodeCount[i];
            counts.activeTileCount[i] = tree->mTileCount[i];
        }
        if (counts.nodeCount[0] > 0) counts.firstLeaf = uint64_t(nanovdb::util::PtrDiff(tree, grid) + tree->mNodeOffset[0]);
        counts.breadthFirst = grid->mFlags.isMaskOn(nanovdb::GridFlags::IsBreadthFirst);
        return counts;
    }
};

/// @brief A grid on a CUDA device as Python sees it: its device pointer and
///        what is known about it without reading device memory.
/// @details Python binds no method that reads grid memory on the host (its
///          leaf arrays are device arrays), and only tools.cuda functions take
///          a device grid, so a device grid cannot reach host code and a host
///          grid cannot reach a kernel. It shares the device
///          storage of the handle it came from, so the grid stays valid after
///          that handle is reset or replaced.
struct DeviceGridBase
{
    void*                          data = nullptr; // non-const: the in-place tools write the grid
    int                            device = -1; // CUDA device that holds the grid
    nanovdb::GridType              type = nanovdb::GridType::Unknown;
    uint64_t                       size = 0; // bytes, without padding
    uint32_t                       index = 0; // of the grid in its storage
    GridCounts                     counts;
    std::shared_ptr<DeviceStorage> storage;
};

/// @brief A device grid of known BuildT, for the tools.cuda functions that need the value type.
template<typename BuildT>
struct DeviceGrid : DeviceGridBase
{
    DeviceGrid(nanovdb::NanoGrid<BuildT>* grid, int device, nanovdb::GridType type, uint64_t size, uint32_t index,
               const GridCounts& counts, std::shared_ptr<DeviceStorage> storage)
        : DeviceGridBase{grid, device, type, size, index, counts, std::move(storage)}
    {
        NANOVDB_ASSERT(type == nanovdb::toGridType<BuildT>());
    }

    nanovdb::NanoGrid<BuildT>* grid() const { return static_cast<nanovdb::NanoGrid<BuildT>*>(data); }
};

} // namespace pynanovdb

#endif // NANOVDB_PYDEVICEGRID_HAS_BEEN_INCLUDED
