// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

/*!
    \file nanovdb/tools/cuda/PartitionGrid.cuh

    \authors JaeHyun Lee and Efty Sifakis

    \brief Partitions a NanoVDB ValueOnIndex grid in two by a leaf-indexed selection mask, or into one grid per label

    \warning The header file contains cuda device code so be sure
             to only include it in .cu files (or other .cuh files)
*/

#ifndef NANOVDB_TOOLS_CUDA_PARTITIONGRID_CUH_HAS_BEEN_INCLUDED
#define NANOVDB_TOOLS_CUDA_PARTITIONGRID_CUH_HAS_BEEN_INCLUDED

#include <nanovdb/NanoVDB.h>
#include <nanovdb/GridHandle.h>
#include <nanovdb/HostBuffer.h>
#include <nanovdb/cuda/Buffer.h>
#include <nanovdb/cuda/DeviceResource.h>
#include <nanovdb/cuda/TempPool.h>
#include <nanovdb/tools/cuda/GridChecksum.cuh>
#include <nanovdb/tools/cuda/TopologyBuilder.cuh>
#include <nanovdb/util/cuda/DeviceGridTraits.cuh>
#include <nanovdb/util/cuda/Morphology.cuh>
#include <nanovdb/util/cuda/Timer.h>
#include <nanovdb/util/cuda/Util.h>

#include <cub/cub.cuh> // cub::DeviceHistogram, cub::DeviceScan

#include <algorithm> // std::upper_bound
#include <array>     // std::array
#include <cstddef>   // std::byte
#include <limits>    // std::numeric_limits
#include <stdexcept> // std::runtime_error
#include <utility>   // std::move
#include <vector>    // std::vector

namespace nanovdb {

namespace tools::cuda {

/// @brief Splits the active voxels of a ValueOnIndex grid in two, by a selection mask with one Mask<3> per source leaf.
/// @details Output 0 holds the active voxels whose selection bit is on, and output 1 the other active voxels.
///          Together they hold every active voxel exactly once. Selection bits of inactive voxels are ignored
///          on both sides. An output that keeps no voxel is a valid empty grid.
///
///          Both outputs are built in one pass: the root table is computed once, and each kernel that reads the
///          selection mask writes both outputs.
/// @note Scratch memory is about twice that of PruneGrid, since each output has its own TopologyBuilder, whose
///       dense lower-node masks take Mask<5>::SIZE Mask<4>s (16 MB) per root tile of the source grid.
/// @tparam BuildT NanoVDB build type; only ValueOnIndex is supported.
/// @tparam ResourceT Stream-ordered resource used for all scratch allocations.
template <typename BuildT, typename ResourceT = nanovdb::cuda::DeviceResource>
class PartitionGridBinary
{
    static_assert(nanovdb::BuildTraits<BuildT>::is_onindex,
                  "PartitionGridBinary partitions the active voxels of a ValueOnIndex grid");
    static_assert(nanovdb::cuda::is_async_resource<ResourceT>::value,
                  "PartitionGridBinary allocates stream-ordered scratch and requires an AsyncResource");

    using GridT    = NanoGrid<BuildT>;
    using RootT    = NanoRoot<BuildT>;
    using BuilderT = TopologyBuilder<BuildT, ResourceT>;

public:
    /// @brief Constructor
    /// @param d_srcGrid source device grid to be partitioned
    /// @param d_srcLeafMask selection mask: one Mask<3> per source leaf, in leaf order
    /// @param stream optional CUDA stream (defaults to CUDA stream 0)
    /// @param resource resource all device scratch allocates from; must outlive this operator
    PartitionGridBinary(const GridT* d_srcGrid, const Mask<3>* d_srcLeafMask, cudaStream_t stream = 0,
                        ResourceT& resource = nanovdb::cuda::default_resource<ResourceT>())
        : mBuilders{BuilderT(stream, resource), BuilderT(stream, resource)}
        , mStream(stream), mTimer(stream), mDeviceSrcGrid(d_srcGrid), mDeviceSrcLeafMask(d_srcLeafMask) {}

    /// @brief Toggle on and off verbose mode
    /// @param level Verbose level: 0=quiet, 1=timing, 2=benchmarking
    void setVerbose(int level = 1) { mVerbose = level; }

    /// @brief Set the checksum mode of both outputs, disabled by default.
    /// @param mode Mode of checksum computation
    void setChecksum(CheckMode mode = CheckMode::Disable)
    {
        for (auto& builder : mBuilders) builder.mChecksum = mode;
    }

    /// @brief Splits the grid by the selection mask.
    /// @return the handles of the two output grids: the first holds the voxels whose selection bit is on, the second
    ///         the rest.
    /// @tparam BufferT Buffer type of the returned grid handles.
    /// @param pool Prototype buffer the outputs take their resource from.
    /// @note The stream is synchronized before this method returns.
    /// @throw std::runtime_error if the grid has active tiles.
    template<typename BufferT = nanovdb::cuda::Buffer<std::byte>>
    std::array<GridHandle<BufferT>, 2> getHandles(const BufferT& pool = BufferT());

    /// @brief Resource form of getHandles: the outputs allocate through this
    ///        builder's resource, the one its scratch uses, on its stream.
    /// @return handles over cuda::Buffer<std::byte, ResourceRef<ResourceT>>,
    ///         which borrow the resource: it must outlive the handles
    std::array<GridHandle<nanovdb::cuda::Buffer<std::byte, nanovdb::cuda::ResourceRef<ResourceT>>>, 2> build()
    {
        using BufferT = nanovdb::cuda::Buffer<std::byte, nanovdb::cuda::ResourceRef<ResourceT>>;
        return this->getHandles(BufferT(mStream, mBuilders[0].ref(), 0, nanovdb::cuda::noInit));
    }

private:
    void partitionRoot();

    void partitionInternalNodes();

    void processGridTreeRoot();

    void partitionLeafNodes();

    static constexpr unsigned int threadsPerBlock = 128;

    BuilderT          mBuilders[2];
    cudaStream_t      mStream{0};
    util::cuda::Timer mTimer;
    int               mVerbose{0};
    const GridT*      mDeviceSrcGrid;
    const Mask<3>*    mDeviceSrcLeafMask;
    TreeData          mSrcTreeData;
};// tools::cuda::PartitionGridBinary<BuildT, ResourceT>

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

template<typename BuildT, typename ResourceT>
template<typename BufferT>
std::array<GridHandle<BufferT>, 2> PartitionGridBinary<BuildT, ResourceT>::getHandles(const BufferT& pool)
{
    mSrcTreeData = util::cuda::DeviceGridTraits<BuildT>::getTreeData(mDeviceSrcGrid, mStream);
    if (mSrcTreeData.mTileCount[2] || mSrcTreeData.mTileCount[1] || mSrcTreeData.mTileCount[0])
        throw std::runtime_error("Topological operations not supported on grids with value tiles");

    if (mVerbose==1) mTimer.start("\nPartition root node");
    partitionRoot();

    if (mVerbose==1) mTimer.restart("Allocating internal node mask buffers");
    for (auto& builder : mBuilders) builder.allocateInternalMaskBuffers(mStream);

    if (mVerbose==1) mTimer.restart("Partition internal nodes");
    partitionInternalNodes();

    if (mVerbose==1) mTimer.restart("Count partitioned tree nodes");
    for (auto& builder : mBuilders) builder.countNodes(mStream);

    if (mVerbose==1) mTimer.restart("Allocating partitioned grid buffers");
    auto buffer0 = mBuilders[0].getBuffer(pool, mStream);
    auto buffer1 = mBuilders[1].getBuffer(pool, mStream);

    if (mVerbose==1) mTimer.restart("Processing grid/tree/root");
    processGridTreeRoot();

    if (mVerbose==1) mTimer.restart("Processing upper nodes");
    for (auto& builder : mBuilders) builder.processUpperNodes(mStream);

    if (mVerbose==1) mTimer.restart("Processing lower nodes");
    for (auto& builder : mBuilders) builder.processLowerNodes(mStream);

    if (mVerbose==1) mTimer.restart("Partitioning leaf nodes");
    partitionLeafNodes();

    if (mVerbose==1) mTimer.restart("Processing bounding boxes");
    for (auto& builder : mBuilders) builder.processBBox(mStream);

    if (mVerbose==1) mTimer.restart("Post-processing grid/tree data");
    for (auto& builder : mBuilders) builder.postProcessGridTree(mStream);
    if (mVerbose==1) mTimer.stop();

    cudaCheck(cudaStreamSynchronize(mStream));
    return {GridHandle<BufferT>(std::move(buffer0)), GridHandle<BufferT>(std::move(buffer1))};
}// PartitionGridBinary<BuildT, ResourceT>::getHandles

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

template<typename BuildT, typename ResourceT>
void PartitionGridBinary<BuildT, ResourceT>::partitionRoot()
{
    // Like PruneGrid, both outputs start from every source root tile, and the tiles that keep no voxel are
    // dropped once the output nodes are counted. The table is built once on the host and given to each builder.
    topology::detail::ProcessedTileMap<RootT> tiles;
    if (mSrcTreeData.mVoxelCount) { // Unless the source grid is empty
        auto deviceSrcRoot = static_cast<const RootT*>(util::PtrAdd(mDeviceSrcGrid, GridT::memUsage() + mSrcTreeData.mNodeOffset[3]));
        const uint64_t srcRootSize = mSrcTreeData.mNodeOffset[2] - mSrcTreeData.mNodeOffset[3];
        auto srcRootBuffer = nanovdb::HostBuffer::create(srcRootSize);
        cudaCheck(cudaMemcpyAsync(srcRootBuffer.data(), deviceSrcRoot, srcRootSize, cudaMemcpyDeviceToHost, mStream));
        cudaCheck(cudaStreamSynchronize(mStream));
        auto srcRoot = static_cast<const RootT*>(srcRootBuffer.data());
        for (uint32_t t = 0; t < srcRoot->tileCount(); t++)
            topology::detail::insertProcessedTile<RootT>(tiles, srcRoot->tile(t)->origin());
    }

    for (auto& builder : mBuilders) {
        topology::detail::packProcessedRoot(tiles, builder.allocateProcessedRootTiles(static_cast<uint32_t>(tiles.size())));
        builder.uploadProcessedRoot(mStream);
    }
}// PartitionGridBinary<BuildT, ResourceT>::partitionRoot

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

template<typename BuildT, typename ResourceT>
void PartitionGridBinary<BuildT, ResourceT>::partitionInternalNodes()
{
    // Marks the upper and lower masks of both outputs in one pass over the source leaves. The masks are dense:
    // each processed root tile has room for a full set of lower nodes.
    if (const uint64_t srcLeafCount = mSrcTreeData.mNodeCount[0]) { // Unless the source grid is empty
        util::cuda::lambdaKernel<<<util::cuda::blocksPerGrid(srcLeafCount, threadsPerBlock), threadsPerBlock, 0, mStream>>>(
            srcLeafCount, util::morphology::cuda::PartitionInternalNodesFunctor<BuildT>(),
            mDeviceSrcGrid, mBuilders[0].deviceProcessedRoot(), mDeviceSrcLeafMask,
            mBuilders[0].deviceUpperMasks(), mBuilders[0].deviceLowerMasks(),
            mBuilders[1].deviceUpperMasks(), mBuilders[1].deviceLowerMasks());
        cudaCheckError();
    }
}// PartitionGridBinary<BuildT, ResourceT>::partitionInternalNodes

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

template<typename BuildT, typename ResourceT>
void PartitionGridBinary<BuildT, ResourceT>::processGridTreeRoot()
{
    // Copies the source GridData (name, map, ...) into each output, then resets what its builder owns
    for (auto& builder : mBuilders) {
        cudaCheck(cudaMemcpyAsync(&builder.data()->getGrid(), mDeviceSrcGrid->data(), GridT::memUsage(), cudaMemcpyDeviceToDevice, mStream));
        util::cuda::lambdaKernel<<<1, 1, 0, mStream>>>(1, topology::detail::BuildGridTreeRootFunctor<BuildT>(), builder.deviceData());
        cudaCheckError();
    }
}// PartitionGridBinary<BuildT, ResourceT>::processGridTreeRoot

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

template<typename BuildT, typename ResourceT>
void PartitionGridBinary<BuildT, ResourceT>::partitionLeafNodes()
{
    // Writes the leaf value masks of both outputs in one pass over the source leaves, then rebuilds the voxel
    // offsets of each output
    if (const uint64_t srcLeafCount = mSrcTreeData.mNodeCount[0]) { // Unless the source grid is empty
        util::cuda::lambdaKernel<<<util::cuda::blocksPerGrid(srcLeafCount, threadsPerBlock), threadsPerBlock, 0, mStream>>>(
            srcLeafCount, util::morphology::cuda::PartitionLeafMasksFunctor<BuildT>(), mDeviceSrcGrid,
            &mBuilders[0].data()->getGrid(), &mBuilders[1].data()->getGrid(), mDeviceSrcLeafMask);
        cudaCheckError();
    }
    for (auto& builder : mBuilders) builder.processLeafOffsets(mStream);
}// PartitionGridBinary<BuildT, ResourceT>::partitionLeafNodes

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

/// @brief Splits the active voxels of a ValueOnIndex grid into one grid per label.
/// @details The l-th output grid holds the active voxels with label l, and is a valid empty grid if there are none.
///          As with the other topology operators, grids with active tiles are rejected.
///          The labels are split recursively, each time at the label that halves the voxel count, by one
///          PartitionGridBinary. A single label still takes one split, since the source itself is never returned.
///          Unlike PartitionGridBinary, which takes its selection bitmask in the constructor, this operator takes the
///          labels as a sidecar in getHandles: their type is deduced there, so labels of any unsigned width need no
///          copy, and one operator can apply several labelings.
/// @tparam BuildT NanoVDB build type; only ValueOnIndex is supported.
/// @tparam ResourceT Stream-ordered resource used for all scratch allocations.
template <typename BuildT, typename ResourceT = nanovdb::cuda::DeviceResource>
class PartitionGrid
{
    static_assert(nanovdb::BuildTraits<BuildT>::is_onindex,
                  "PartitionGrid partitions the active voxels of a ValueOnIndex grid");
    static_assert(nanovdb::cuda::is_async_resource<ResourceT>::value,
                  "PartitionGrid allocates stream-ordered scratch and requires an AsyncResource");

    using GridT = NanoGrid<BuildT>;

    /// @brief Stream-ordered, device-only scratch storage borrowed from the injected resource.
    template <typename T>
    using BufT = nanovdb::cuda::Buffer<T, nanovdb::cuda::ResourceRef<ResourceT>>;

public:
    /// @brief Constructor
    /// @param d_srcGrid source device grid
    /// @param stream optional CUDA stream (defaults to CUDA stream 0)
    /// @param resource resource all device scratch allocates from; must outlive this operator
    PartitionGrid(const GridT* d_srcGrid, cudaStream_t stream = 0,
                  ResourceT& resource = nanovdb::cuda::default_resource<ResourceT>())
        : mStream(stream), mTimer(stream), mResource(&resource), mDeviceSrcGrid(d_srcGrid) {}

    /// @brief Toggle on and off verbose mode
    /// @param level Verbose level: 0=quiet, 1=timing, 2=benchmarking
    void setVerbose(int level = 1) { mVerbose = level; }

    /// @brief Set the checksum mode of the outputs, disabled by default.
    /// @param mode Mode of checksum computation
    void setChecksum(CheckMode mode = CheckMode::Disable) { mChecksum = mode; }

    /// @brief Splits the grid by label.
    /// @return the handles of the output grids, in label order: the l-th output grid holds the active voxels with
    ///         label l.
    /// @tparam BufferT Buffer type of the returned grid handles.
    /// @tparam LabelT Unsigned integer label type, deduced from d_srcLabels.
    /// @param d_srcLabels device labels, one per value index (the grid's value count), e.g. from ConnectedComponents.
    ///        Active voxels' labels must be in [0, labelCount), which is not checked. Slot 0 (the background) is
    ///        never read
    /// @param labelCount number of labels, and of outputs
    /// @param pool prototype buffer whose resource allocates the outputs, and the grids split on the way
    /// @note The stream is synchronized before this method returns.
    /// @throw std::runtime_error if labelCount + 1 does not fit in an int, or if the grid has active tiles.
    template<typename BufferT = nanovdb::cuda::Buffer<std::byte>, typename LabelT>
    std::vector<GridHandle<BufferT>> getHandles(const LabelT* d_srcLabels, uint32_t labelCount,
                                                const BufferT& pool = BufferT());

    /// @brief Resource form of getHandles: the outputs, and the grids split on the way, allocate through this
    ///        builder's resource, the one its scratch uses, on its stream.
    ///        d_srcLabels and labelCount are as for getHandles.
    /// @return handles over cuda::Buffer<std::byte, ResourceRef<ResourceT>>,
    ///         which borrow the resource: it must outlive the handles
    template<typename LabelT>
    std::vector<GridHandle<nanovdb::cuda::Buffer<std::byte, nanovdb::cuda::ResourceRef<ResourceT>>>>
    build(const LabelT* d_srcLabels, uint32_t labelCount)
    {
        using BufferT = nanovdb::cuda::Buffer<std::byte, nanovdb::cuda::ResourceRef<ResourceT>>;
        return this->getHandles(d_srcLabels, labelCount, BufferT(mStream, this->ref(), 0, nanovdb::cuda::noInit));
    }

private:

    // --- Pipeline stages (run in order by getHandles). ---

    // Stage 1: counts the active voxels of each label, and stores the exclusive prefix sum of these counts in
    // mLabelOffsets.
    template<typename LabelT>
    void countLabels(const LabelT* d_srcLabels, uint32_t labelCount, uint64_t activeVoxelCount);

    // Stage 2: splits the given grid, which holds the voxels of labels lo, ..., hi - 1, into one grid per label,
    // appended to outputs in label order.
    template<typename LabelT, typename BufferT>
    void split(const LabelT* d_srcLabels, GridHandle<BufferT> handle,
               uint32_t lo, uint32_t hi, const BufferT& pool, std::vector<GridHandle<BufferT>>& outputs);

    // The label that splits [lo, hi) in two, by voxel count.
    uint32_t pivotLabel(uint32_t lo, uint32_t hi) const;

    // Splits d_grid at pivot into two grids: the first holds the voxels with a label below pivot, the second the rest.
    template<typename LabelT, typename BufferT>
    std::array<GridHandle<BufferT>, 2> splitAt(const LabelT* d_srcLabels, const GridT* d_grid, uint32_t pivot,
                                               const BufferT& pool);

    /// @brief Borrowed handle to the injected resource, for the scratch allocated after construction.
    nanovdb::cuda::ResourceRef<ResourceT> ref() { return nanovdb::cuda::ResourceRef<ResourceT>(*mResource); }

    cudaStream_t          mStream{0};
    util::cuda::Timer     mTimer;
    int                   mVerbose{0};
    CheckMode             mChecksum{CheckMode::Disable};
    ResourceT*            mResource;     // non-owning; all device scratch routes through this instance
    const GridT*          mDeviceSrcGrid;
    // Exclusive prefix sum of the label counts, set by countLabels: mLabelOffsets[l], l = 0, ..., labelCount, is the
    // number of active voxels with a label below l
    std::vector<uint64_t> mLabelOffsets;
};// tools::cuda::PartitionGrid<BuildT, ResourceT>

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

template<typename BuildT, typename ResourceT>
template<typename BufferT, typename LabelT>
std::vector<GridHandle<BufferT>>
PartitionGrid<BuildT, ResourceT>::getHandles(const LabelT* d_srcLabels, uint32_t labelCount, const BufferT& pool)
{
    static_assert(std::is_unsigned<LabelT>::value, "PartitionGrid labels must be unsigned integers");
    // CUB's histogram requires labelCount + 1 to fit in an int. Memory runs out long before a valid labelCount gets
    // there, so this only catches a corrupt one, such as an underflowed ~0u
    if (labelCount >= uint32_t(std::numeric_limits<int>::max()))
        throw std::runtime_error("nanovdb::tools::cuda::PartitionGrid: labelCount + 1 does not fit in an int");
    // Value tiles are not supported, and are rejected up front, regardless of labelCount
    const TreeData srcTreeData = util::cuda::DeviceGridTraits<BuildT>::getTreeData(mDeviceSrcGrid, mStream);
    if (srcTreeData.mTileCount[0] || srcTreeData.mTileCount[1] || srcTreeData.mTileCount[2])
        throw std::runtime_error("Topological operations not supported on grids with value tiles");
    std::vector<GridHandle<BufferT>> outputs;
    if (labelCount == 0) return outputs;
    outputs.reserve(labelCount);

    if (labelCount == 1) {
        // The one output is the whole source, which is not ours to return: rebuild it as the lower side of a split
        // at labelCount. No counts are needed, as there is no pivot to choose
        if (mVerbose==1) mTimer.start("\nSplitting");
        outputs.push_back(std::move(splitAt(d_srcLabels, mDeviceSrcGrid, labelCount, pool)[0]));
    } else {
        if (mVerbose==1) mTimer.start("\nCounting labels");
        countLabels(d_srcLabels, labelCount, srcTreeData.mVoxelCount);
        if (mVerbose==1) mTimer.restart("Splitting");
        // split() releases each grid it splits, and the source is not ours to release, so its split is done here
        const uint32_t pivot = pivotLabel(0, labelCount);
        auto halves = splitAt(d_srcLabels, mDeviceSrcGrid, pivot, pool);
        split(d_srcLabels, std::move(halves[0]), 0, pivot, pool, outputs);
        split(d_srcLabels, std::move(halves[1]), pivot, labelCount, pool, outputs);
    }

    // Only the outputs get checksums: the splits leave them disabled, so the grids released on the way pay none
    if (mChecksum != CheckMode::Disable) {
        if (mVerbose==1) mTimer.restart("Updating checksums");
        for (auto& output : outputs) updateChecksum(output.template deviceGrid<BuildT>(), mChecksum, mStream);
    }
    if (mVerbose==1) mTimer.stop();

    cudaCheck(cudaStreamSynchronize(mStream));
    return outputs;
}// PartitionGrid<BuildT, ResourceT>::getHandles

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

// Stage 1: the voxel count of each label.
//
// One histogram, computed once: a split moves voxels between grids but never changes their labels, so the counts
// hold for the whole recursion. Their exclusive prefix sum is computed on the device too, and read back once.

// Calls a CUB device algorithm twice: once to size the scratch in pool, once to run on it
#ifdef CALL_CUBS
#error "PartitionGrid.cuh: conflicting declaration of CALL_CUBS"
#endif
#define CALL_CUBS(pool, func, ...) \
    cudaCheck(cub::func(nullptr, (pool).requestedSize(), __VA_ARGS__, mStream)); \
    (pool).reallocate(mStream); \
    cudaCheck(cub::func((pool).data(), (pool).size(), __VA_ARGS__, mStream));

template<typename BuildT, typename ResourceT>
template<typename LabelT>
void PartitionGrid<BuildT, ResourceT>::countLabels(const LabelT* d_srcLabels, uint32_t labelCount,
                                                   uint64_t activeVoxelCount)
{
    nanovdb::cuda::TempPool<ResourceT> tempPool(*mResource);

    // 64-bit counters, as one label may hold more than 2^32 voxels
    BufT<unsigned long long> d_counts(mStream, this->ref(), labelCount, nanovdb::cuda::noInit);
    // The active voxels' labels are slots 1, ..., activeVoxelCount; slot 0 (the background) is skipped. One
    // unit-wide bin per label, with edges 0, 1, ..., labelCount: the edges are uint32_t regardless of the LabelT
    // type, since labelCount may not fit in a narrow LabelT, and CUB compares in the wider type
    CALL_CUBS(tempPool, DeviceHistogram::HistogramEven, d_srcLabels + 1, d_counts.data(), int(labelCount) + 1, 0u,
              labelCount, activeVoxelCount);

    // The exclusive prefix sum of the counts, with the total last: a leading 0, then their inclusive sum
    BufT<uint64_t> d_offsets(mStream, this->ref(), labelCount + 1, nanovdb::cuda::noInit);
    cudaCheck(cudaMemsetAsync(d_offsets.data(), 0, sizeof(uint64_t), mStream));
    CALL_CUBS(tempPool, DeviceScan::InclusiveSum, d_counts.data(), d_offsets.data() + 1, labelCount);

    mLabelOffsets.resize(labelCount + 1);
    cudaCheck(cudaMemcpyAsync(mLabelOffsets.data(), d_offsets.data(), d_offsets.size_bytes(),
                              cudaMemcpyDeviceToHost, mStream));
    cudaCheck(cudaStreamSynchronize(mStream));
}// PartitionGrid<BuildT, ResourceT>::countLabels

#undef CALL_CUBS

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

// Stage 2: recursive bisection of the labels.
//
// Each split builds a selection mask of the voxels with a label below the pivot and runs PartitionGridBinary with it.
// Depth first, and a grid is released once it is split, so only the grids on the path from the source and their
// siblings are alive at once.

template<typename BuildT, typename ResourceT>
template<typename LabelT, typename BufferT>
void PartitionGrid<BuildT, ResourceT>::split(const LabelT* d_srcLabels, GridHandle<BufferT> handle,
                                             uint32_t lo, uint32_t hi, const BufferT& pool,
                                             std::vector<GridHandle<BufferT>>& outputs)
{
    if (hi - lo == 1) {
        // Appending puts this grid at outputs[lo]: every split, the first one in getHandles included, finishes its
        // left side [lo, pivot) before it starts its right side [pivot, hi), so the labels are completed in
        // increasing order and outputs already holds exactly labels 0, ..., lo - 1
        NANOVDB_ASSERT(outputs.size() == lo);
        outputs.push_back(std::move(handle)); // this grid holds exactly the voxels of label lo
        return;
    }
    const uint32_t pivot = pivotLabel(lo, hi);
    auto halves = splitAt(d_srcLabels, handle.template deviceGrid<BuildT>(), pivot, pool);
    handle.reset();
    split(d_srcLabels, std::move(halves[0]), lo, pivot, pool, outputs);
    split(d_srcLabels, std::move(halves[1]), pivot, hi, pool, outputs);
}// PartitionGrid<BuildT, ResourceT>::split

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

template<typename BuildT, typename ResourceT>
uint32_t PartitionGrid<BuildT, ResourceT>::pivotLabel(uint32_t lo, uint32_t hi) const
{
    // Splits [lo, hi), hi - lo >= 2, into [lo, pivot) and [pivot, hi) with voxel counts closest to half each,
    // keeping at least one label on each side
    // A range without voxels balances equally at every cut: cut at the middle label, so that a long run of empty
    // labels is halved rather than peeled one label at a time
    if (mLabelOffsets[lo] == mLabelOffsets[hi]) return (hi + lo) / 2;
    const uint64_t half = (mLabelOffsets[lo] + mLabelOffsets[hi]) / 2;
    const auto first = mLabelOffsets.begin();
    // Binary search (mLabelOffsets is sorted): the first of lo + 1, ..., hi - 1 whose offset exceeds half, or hi
    const uint32_t above = uint32_t(std::upper_bound(first + lo + 1, first + hi, half) - first);
    const uint32_t below = above - 1; // the last at or below half
    // The best cut is above or below, whichever is closer to half, if it leaves a label on each side
    if (above == hi) return below; // no candidate exceeds half
    if (below == lo) return above; // lo would leave the left side empty
    return half - mLabelOffsets[below] <= mLabelOffsets[above] - half ? below : above;
}// PartitionGrid<BuildT, ResourceT>::pivotLabel

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

namespace partition::detail {

/// @brief Fills the selection mask of each leaf of grid: a voxel is selected when it is active and its label is below
///        the pivot. One warp per leaf, lane i testing voxels i, i + 32, ..., so that a warp reads the labels of 32
///        consecutive voxels at once.
template <typename BuildT, typename LabelT>
struct SelectionMaskFunctor
{
    // Intended to be called via nanovdb::util::cuda::lambdaKernel, with one warp (32 threads) per leaf: the thread
    // count is a multiple of 32, so warps past the last leaf exit whole, and the full-mask ballot below is safe
    // srcGrid is the source grid, before any split. grid is the grid being split: srcGrid itself, or a subset of it
    // produced by earlier splits, with its own value numbering. srcLabels is indexed by the value indices of srcGrid,
    // and is never split: every split reads the same labels
    __device__
    void operator()(
        size_t tID,
        const NanoGrid<BuildT>* grid,
        const NanoGrid<BuildT>* srcGrid,
        const LabelT* srcLabels,
        uint32_t pivot,
        Mask<3>* leafMasks) const
    {
        const size_t leafID = tID >> 5;   // tID / 32
        const uint32_t lane = tID & 31;   // tID % 32
        const auto& leaf = grid->tree().template getFirstNode<0>()[leafID];
        // leaf and srcLeaf cover the same region of space but are different nodes: leaf is a node of grid, srcLeaf the
        // node of srcGrid with the same origin, generally at a different leafID and with more active voxels
        const auto* srcLeaf = srcGrid->tree().root().probeLeaf(leaf.origin());
        NANOVDB_ASSERT(srcLeaf);
        // Whether voxel n is in grid comes from leaf; its label comes from srcLeaf, since srcLabels is indexed only by
        // the value indices of srcGrid
        // Compared as uint64_t: pivot may not fit in a narrow LabelT, and a narrow label would otherwise promote to int
        auto selected = [&](uint32_t n) {
            return leaf.isActive(n) && uint64_t(srcLabels[srcLeaf->getValue(n)]) < pivot; };
        // The Mask<3> words recast as 32-bit words: one ballot fills one, bit i from lane i (voxel h * 32 + i)
        uint32_t* maskWords_u32 = reinterpret_cast<uint32_t*>(leafMasks[leafID].words());
        for (uint32_t h = 0; h < 2 * Mask<3>::WORD_COUNT; h++) {
            const uint32_t ballot = __ballot_sync(0xFFFFFFFF, selected(h * 32 + lane));
            if (lane == 0) maskWords_u32[h] = ballot;
        }
    }
};

}// namespace partition::detail

template<typename BuildT, typename ResourceT>
template<typename LabelT, typename BufferT>
std::array<GridHandle<BufferT>, 2>
PartitionGrid<BuildT, ResourceT>::splitAt(const LabelT* d_srcLabels, const GridT* d_grid, uint32_t pivot,
                                          const BufferT& pool)
{
    // Select the voxels with a label below pivot, one mask per leaf, and let PartitionGridBinary split on that mask
    const uint32_t leafCount = util::cuda::DeviceGridTraits<BuildT>::getTreeData(d_grid, mStream).mNodeCount[0];
    BufT<Mask<3>> d_leafMasks(mStream, this->ref(), leafCount, nanovdb::cuda::noInit);
    if (leafCount) {
        using SelectionMaskFunctorT = partition::detail::SelectionMaskFunctor<BuildT, LabelT>;
        static constexpr unsigned int threadsPerBlock = 128;
        const size_t threadCount = size_t(leafCount) * 32; // one warp per leaf
        util::cuda::lambdaKernel<<<util::cuda::blocksPerGrid(threadCount, threadsPerBlock), threadsPerBlock, 0, mStream>>>(
            threadCount, SelectionMaskFunctorT(), d_grid, mDeviceSrcGrid, d_srcLabels, pivot, d_leafMasks.data());
        cudaCheckError();
    }
    return PartitionGridBinary<BuildT, ResourceT>(d_grid, d_leafMasks.data(), mStream, *mResource).getHandles(pool);
}// PartitionGrid<BuildT, ResourceT>::splitAt

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

}// namespace tools::cuda

}// namespace nanovdb

#endif // NANOVDB_TOOLS_CUDA_PARTITIONGRID_CUH_HAS_BEEN_INCLUDED
