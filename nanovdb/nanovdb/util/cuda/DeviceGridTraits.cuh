// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

/*
    \file DeviceGridTraits.cuh

    \author Efty Sifakis

    \date Aug 8, 2025

    \brief This file implements helpers probing grid traits of device-resident NanoVDB grids

*/

#ifndef NANOVDB_UTIL_CUDA_DEVICEGRIDTRAITS_CUH_HAS_BEEN_INCLUDED
#define NANOVDB_UTIL_CUDA_DEVICEGRIDTRAITS_CUH_HAS_BEEN_INCLUDED

#include <nanovdb/NanoVDB.h>
#include <nanovdb/util/cuda/Util.h>

#include <cstddef> // for std::size_t, offsetof

namespace nanovdb::util {

namespace cuda {

/// @brief Utility class for directly probing a device-resident IndexGrid for fundamental traits
///        of the tree topology
/// @details Each probe copies on @c stream and then synchronizes it, so the value it returns
///          reflects all work previously issued to @c stream, including on streams created
///          with cudaStreamNonBlocking, which a copy on the legacy default stream would not wait for.
///          The stream has no default: pass 0 for the default stream as configured for the
///          build (the per-thread stream under --default-stream per-thread), or cudaStreamLegacy
///          for the legacy default stream.
/// @tparam BuildT Build type for the grid
template <typename BuildT>
struct DeviceGridTraits
{
    using GridT = typename nanovdb::NanoGrid<BuildT>;
    using TreeT = typename nanovdb::NanoTree<BuildT>;
    using RootT = typename nanovdb::NanoRoot<BuildT>;
    using TreeDataT = typename TreeT::DataType;

    static TreeDataT getTreeData(const GridT *d_grid, cudaStream_t stream)
    {
        TreeDataT treeData;
        std::size_t offset = GridT::memUsage();
        cudaCheck(cudaMemcpyAsync(&treeData, util::PtrAdd(d_grid, offset), sizeof(TreeDataT), cudaMemcpyDeviceToHost, stream));
        cudaCheck(cudaStreamSynchronize(stream));
        return treeData;
    }

    static uint64_t getActiveVoxelCount(const GridT *d_grid, cudaStream_t stream)
    {
        uint64_t activeVoxelCount = 0;
        std::size_t offset = GridT::memUsage() + offsetof(TreeT, mVoxelCount);
        cudaCheck(cudaMemcpyAsync(&activeVoxelCount, util::PtrAdd(d_grid, offset), sizeof(uint64_t), cudaMemcpyDeviceToHost, stream));
        cudaCheck(cudaStreamSynchronize(stream));
        return activeVoxelCount;
    }

    static uint64_t getValueCount(const GridT *d_grid, cudaStream_t stream)
    {
        uint64_t valueCount = 0;
        std::size_t offset = offsetof(GridT, mData1);
        cudaCheck(cudaMemcpyAsync(&valueCount, util::PtrAdd(d_grid, offset), sizeof(uint64_t), cudaMemcpyDeviceToHost, stream));
        cudaCheck(cudaStreamSynchronize(stream));
        return valueCount;
    }

    static uint64_t getGridSize(const GridT *d_grid, cudaStream_t stream)
    {
        uint64_t gridSize = 0;
        std::size_t offset = offsetof(GridT, mGridSize);
        cudaCheck(cudaMemcpyAsync(&gridSize, util::PtrAdd(d_grid, offset), sizeof(uint64_t), cudaMemcpyDeviceToHost, stream));
        cudaCheck(cudaStreamSynchronize(stream));
        return gridSize;
    }

    static CoordBBox getIndexBBox(const GridT *d_grid, const TreeDataT &h_treeData, cudaStream_t stream)
    {
        CoordBBox box;
        std::size_t offset = GridT::memUsage() + h_treeData.mNodeOffset[3] + offsetof(RootT, mBBox);
        cudaCheck(cudaMemcpyAsync(&box, util::PtrAdd(d_grid, offset), sizeof(CoordBBox), cudaMemcpyDeviceToHost, stream));
        cudaCheck(cudaStreamSynchronize(stream));
        return box;
    }

    static uint32_t getRootTableSize(const GridT *d_grid, const TreeDataT &h_treeData, cudaStream_t stream)
    {
        uint32_t tableSize;
        std::size_t offset = GridT::memUsage() + h_treeData.mNodeOffset[3] + offsetof(RootT, mTableSize);
        cudaCheck(cudaMemcpyAsync(&tableSize, util::PtrAdd(d_grid, offset), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        cudaCheck(cudaStreamSynchronize(stream));
        return tableSize;
    }

};

} // namespace cuda

} // namespace nanovdb::util

#endif // NANOVDB_UTIL_CUDA_DEVICEGRIDTRAITS_H_HAS_BEEN_INCLUDED
