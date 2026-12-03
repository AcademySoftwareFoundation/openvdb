// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

/*!
    \file nanovdb/tools/cuda/MergeGrids.cuh

    \authors Efty Sifakis

    \brief Morphological union of NanoVDB indexGrids on the device

    \warning The header file contains cuda device code so be sure
             to only include it in .cu files (or other .cuh files)
*/

#ifndef NVIDIA_TOOLS_CUDA_MERGEGRIDS_CUH_HAS_BEEN_INCLUDED
#define NVIDIA_TOOLS_CUDA_MERGEGRIDS_CUH_HAS_BEEN_INCLUDED

#include <cub/cub.cuh>

#include <map>
#include <vector>

#include <nanovdb/NanoVDB.h>
#include <nanovdb/GridHandle.h>
#include <nanovdb/cuda/Buffer.h>
#include <nanovdb/tools/cuda/TopologyBuilder.cuh>
#include <nanovdb/util/cuda/DeviceGridTraits.cuh>
#include <nanovdb/util/cuda/Morphology.cuh>
#include <nanovdb/util/cuda/Timer.h>
#include <nanovdb/util/cuda/Util.h>
#include <cstddef> // for std::byte
#include <stdexcept>
#include <utility>


namespace nanovdb {

namespace tools::cuda {

template <typename BuildT, typename ResourceT = nanovdb::cuda::DeviceResource>
class MergeGrids
{
    static_assert(nanovdb::cuda::is_async_resource<ResourceT>::value,
                  "MergeGrids allocates stream-ordered scratch and requires an AsyncResource");

    using GridT  = NanoGrid<BuildT>;
    using TreeT  = NanoTree<BuildT>;
    using RootT  = NanoRoot<BuildT>;
    using UpperT = NanoUpper<BuildT>;

public:

    /// @brief Constructor for an N-ary merge
    /// @param d_srcGrids list of source device grids to be merged (active-mask union)
    /// @param stream optional CUDA stream (defaults to CUDA stream 0)
    /// @param resource resource instance all device scratch is allocated from;
    ///        must outlive this operator (defaults to the per-type default resource)
    MergeGrids(const std::vector<const GridT*>& d_srcGrids, cudaStream_t stream = 0,
               ResourceT& resource = nanovdb::cuda::default_resource<ResourceT>())
        : mBuilder(stream, resource), mStream(stream), mTimer(stream), mDeviceSrcGrids(d_srcGrids) {}

    /// @brief Convenience constructor for the common binary merge
    /// @param d_srcGrid1 first source device grid to be merged
    /// @param d_srcGrid2 second source device grid to be merged
    /// @param stream optional CUDA stream (defaults to CUDA stream 0)
    /// @param resource resource instance all device scratch is allocated from;
    ///        must outlive this operator (defaults to the per-type default resource)
    MergeGrids(const GridT* d_srcGrid1, const GridT* d_srcGrid2, cudaStream_t stream = 0,
               ResourceT& resource = nanovdb::cuda::default_resource<ResourceT>())
        : MergeGrids(std::vector<const GridT*>{d_srcGrid1, d_srcGrid2}, stream, resource) {}

    /// @brief Toggle on and off verbose mode
    /// @param level Verbose level: 0=quiet, 1=timing, 2=benchmarking
    void setVerbose(int level = 1) { mVerbose = level; }

    /// @brief Set the mode for checksum computation, which is disabled by default
    /// @param mode Mode of checksum computation
    void setChecksum(CheckMode mode = CheckMode::Disable){mBuilder.mChecksum = mode;}

    /// @brief Creates a handle to the merged grid
    /// @tparam BufferT Buffer type used for allocation of the grid handle
    /// @param buffer prototype buffer whose resource allocates the output
    /// @return returns a handle with a grid of type NanoGrid<BuildT>
    template<typename BufferT = nanovdb::cuda::Buffer<std::byte>>
    GridHandle<BufferT>
    getHandle(const BufferT &buffer = BufferT());

    /// @brief Resource form of getHandle: the grid allocates through this
    ///        builder's resource, the one its scratch uses, on its stream.
    /// @return a handle over cuda::Buffer<std::byte, ResourceRef<ResourceT>>,
    ///         which borrows the resource: it must outlive the handle
    GridHandle<nanovdb::cuda::Buffer<std::byte, nanovdb::cuda::ResourceRef<ResourceT>>> build()
    {
        using BufferT = nanovdb::cuda::Buffer<std::byte, nanovdb::cuda::ResourceRef<ResourceT>>;
        return this->getHandle(BufferT(mStream, mBuilder.ref(), 0, nanovdb::cuda::noInit));
    }

private:
    void mergeRoot();

    void mergeInternalNodes();

    void processGridTreeRoot();

    void mergeLeafNodes();

    static constexpr unsigned int mNumThreads = 128;// for kernels spawned via lambdaKernel (others may specialize)
    static unsigned int numBlocks(unsigned int n) {return (n + mNumThreads - 1) / mNumThreads;}

    TopologyBuilder<BuildT, ResourceT> mBuilder;
    cudaStream_t            mStream{0};
    util::cuda::Timer       mTimer;
    int                     mVerbose{0};
    std::vector<const GridT*> mDeviceSrcGrids;
    std::vector<TreeData>     mSrcTreeData;
};// tools::cuda::MergeGrids<BuildT, ResourceT>

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

template<typename BuildT, typename ResourceT>
template<typename BufferT>
GridHandle<BufferT>
MergeGrids<BuildT, ResourceT>::getHandle(const BufferT &pool)
{
    if (mDeviceSrcGrids.empty())
        throw std::runtime_error("MergeGrids: no input grids");

    // Copy TreeData from GPU -> CPU for every input grid
    cudaStreamSynchronize(mStream);
    mSrcTreeData.resize(mDeviceSrcGrids.size());
    for (size_t i = 0; i < mDeviceSrcGrids.size(); ++i)
        mSrcTreeData[i] = util::cuda::DeviceGridTraits<BuildT>::getTreeData(mDeviceSrcGrids[i], mStream);

    // Ensure that no input grid contains tile values
    for (const auto& td : mSrcTreeData)
        if (td.mTileCount[2] || td.mTileCount[1] || td.mTileCount[0])
            throw std::runtime_error("Topological operations not supported on grids with value tiles");

    // Merge root nodes
    if (mVerbose==1) mTimer.start("\nMerging root nodes");
    mergeRoot();

    // Allocate memory for merged upper/lower masks
    if (mVerbose==1) mTimer.restart("Allocating internal node mask buffers");
    mBuilder.allocateInternalMaskBuffers(mStream);

    // Merge masks of upper/lower nodes
    if (mVerbose==1) mTimer.restart("Merge internal nodes");
    mergeInternalNodes();

    // Enumerate tree nodes
    if (mVerbose==1) mTimer.restart("Count merged tree nodes");
    mBuilder.countNodes(mStream);

    cudaStreamSynchronize(mStream);

    // Allocate new device grid buffer for merged result
    if (mVerbose==1) mTimer.restart("Allocating merged grid buffer");
    auto buffer = mBuilder.getBuffer(pool, mStream);

    // Process GridData/TreeData/RootData of merged result
    if (mVerbose==1) mTimer.restart("Processing grid/tree/root");
    processGridTreeRoot();

    // Process upper nodes of merged result
    if (mVerbose==1) mTimer.restart("Processing upper nodes");
    mBuilder.processUpperNodes(mStream);

    // Process lower nodes of merged result
    if (mVerbose==1) mTimer.restart("Processing lower nodes");
    mBuilder.processLowerNodes(mStream);

    // Merge leaf node active masks into new topology
    if (mVerbose==1) mTimer.restart("Merging leaf nodes");
    mergeLeafNodes();

    // Process bounding boxes
    if (mVerbose==1) mTimer.restart("Processing bounding boxes");
    mBuilder.processBBox(mStream);

    // Post-process Grid/Tree data
    if (mVerbose==1) mTimer.restart("Post-processing grid/tree data");
    mBuilder.postProcessGridTree(mStream);
    if (mVerbose==1) mTimer.stop();

    cudaStreamSynchronize(mStream);

    return GridHandle<BufferT>(std::move(buffer));
}// MergeGrids<BuildT, ResourceT>::getHandle

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

template<typename BuildT, typename ResourceT>
void MergeGrids<BuildT, ResourceT>::mergeRoot()
{
    // Creates a new merged tree root with the merged tiles of the two input root topologies

    int device = 0;
    cudaGetDevice(&device);

    std::map<uint64_t, typename RootT::DataType::Tile> mergedTiles;

    // This encoding scheme mirrors the one used in PointsToGrid; note that it is different from Tile::key
    auto coordToKey = [](const Coord &ijk)->uint64_t{
        // Note: int32_t has a range of -2^31 to 2^31 - 1 whereas uint32_t has a range of 0 to 2^32 - 1
        static constexpr int64_t kOffset = 1 << 31;
        return (uint64_t(uint32_t(int64_t(ijk[2]) + kOffset) >> 12)      ) | // z is the lower 21 bits
            (uint64_t(uint32_t(int64_t(ijk[1]) + kOffset) >> 12) << 21) | // y is the middle 21 bits
            (uint64_t(uint32_t(int64_t(ijk[0]) + kOffset) >> 12) << 42); //  x is the upper 21 bits
    };// coordToKey lambda functor

    // Make a host copy of the source root topology RootNode for both inputs
    // Then, merge tiles of two sources in a sorted container

    // Union the root tiles of every (non-null) input into a sorted container.
    // emplace dedups by spatial key, so any number of inputs combine naturally.
    for (size_t i = 0; i < mDeviceSrcGrids.size(); ++i) {
        if (!mSrcTreeData[i].mVoxelCount) continue; // skip null grids
        // Make a host copy of this input's Root topology. The HostBuffer is
        // pageable, so the async D2H copy is effectively synchronous and the
        // host data is safe to read immediately below.
        auto deviceSrcRoot = static_cast<const RootT*>(util::PtrAdd(mDeviceSrcGrids[i], GridT::memUsage() + mSrcTreeData[i].mNodeOffset[3]));
        uint64_t rootSize = mSrcTreeData[i].mNodeOffset[2] - mSrcTreeData[i].mNodeOffset[3];
        auto srcRootBuffer = nanovdb::HostBuffer::create(rootSize);
        cudaCheck(cudaMemcpyAsync(srcRootBuffer.data(), deviceSrcRoot, rootSize, cudaMemcpyDeviceToHost, mStream));
        auto srcRoot = static_cast<RootT*>(srcRootBuffer.data());

        // Add all root tiles, reordering if necessary
        for (uint32_t t = 0; t < srcRoot->tileCount(); t++) {
            auto tile = srcRoot->tile(t);
            mergedTiles.emplace(coordToKey(tile->origin()), *tile);
        }
    }

    // Package the new root topology into a RootNode plus Tile list; upload to the GPU
    uint64_t rootSize = RootT::memUsage(mergedTiles.size());
    auto mergedRootPtr = mBuilder.allocateProcessedRoot(rootSize);
    mergedRootPtr->mTableSize = mergedTiles.size();
    uint32_t t = 0;
    for (const auto& [key, tile] : mergedTiles)
        *mergedRootPtr->tile(t++) = tile;
    mBuilder.uploadProcessedRoot(mStream);
}// MergeGrids<BuildT, ResourceT>::mergeRoot

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

template<typename BuildT, typename ResourceT>
void MergeGrids<BuildT, ResourceT>::mergeInternalNodes()
{
    // Merges the masks of upper and lower nodes from both input topologies into the
    // densified, pre-allocated mask arrays of the merged result
    using Op = util::morphology::cuda::MergeInternalNodesFunctor<BuildT>;
    // Each input scatter-ORs its internal-node masks into the shared, union-sized
    // accumulator; the merged root (built from all inputs) provides the slots.
    for (size_t i = 0; i < mDeviceSrcGrids.size(); ++i) {
        if (!mSrcTreeData[i].mNodeCount[1]) continue; // skip empty grids
        util::cuda::operatorKernel<Op>
            <<<mSrcTreeData[i].mNodeCount[1], Op::MaxThreadsPerBlock, 0, mStream>>>
            (mDeviceSrcGrids[i], mBuilder.deviceProcessedRoot(), mBuilder.deviceUpperMasks(), mBuilder.deviceLowerMasks());
    }
}// MergeGrids<BuildT, ResourceT>::mergeInternalNodes

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

template <typename BuildT, typename ResourceT>
void MergeGrids<BuildT, ResourceT>::processGridTreeRoot()
{
    // Copy GridData from the first source grid
    // TODO: Check for instances where extra processing is needed
    // TODO: check that the other grid inputs have consistent GridData, too
    cudaCheck(cudaMemcpyAsync(&mBuilder.data()->getGrid(), mDeviceSrcGrids.front()->data(), GridT::memUsage(), cudaMemcpyDeviceToDevice, mStream));
    util::cuda::lambdaKernel<<<1, 1, 0, mStream>>>(1, topology::detail::BuildGridTreeRootFunctor<BuildT>(), mBuilder.deviceData());
    cudaCheckError();
}// MergeGrids<BuildT, ResourceT>::processGridTreeRoot

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

template<typename BuildT, typename ResourceT>
void MergeGrids<BuildT, ResourceT>::mergeLeafNodes()
{
    using Op = util::morphology::cuda::MergeLeafNodesFunctor<BuildT>;
    // Each input ORs its leaf active masks into the merged leaf topology.
    for (size_t i = 0; i < mDeviceSrcGrids.size(); ++i) {
        if (!mSrcTreeData[i].mNodeCount[1]) continue; // skip empty grids
        util::cuda::operatorKernel<Op>
            <<<dim3(mSrcTreeData[i].mNodeCount[1],Op::SlicesPerLowerNode,1), Op::MaxThreadsPerBlock, 0, mStream>>>
            (mDeviceSrcGrids[i], static_cast<GridT*>(mBuilder.data()->d_bufferPtr));
    }

    // Update leaf offsets and prefix sums
    mBuilder.processLeafOffsets(mStream);
}// MergeGrids<BuildT, ResourceT>::mergeLeafNodes

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

}// namespace tools::cuda

}// namespace nanovdb

#endif // NVIDIA_TOOLS_CUDA_MERGEGRIDS_CUH_HAS_BEEN_INCLUDED
