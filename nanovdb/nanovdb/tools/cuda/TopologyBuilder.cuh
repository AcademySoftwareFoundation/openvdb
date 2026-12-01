// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

/*!
    \file nanovdb/tools/cuda/TopologyBuilder.cuh

    \authors Efty Sifakis

    \brief Shared functionality of (mostly morphology) operators that alter the voxel content of grids

    \details The builder constructs one grid, or a batch of B independent grids laid out back to
             back in one buffer (grid g carries mGridIndex = g and mGridCount = B). Every scratch
             array is batch-wide and indexed by processed root tile or by node; each grid records
             where its tiles and nodes start (TopologyBuilderData::tileBase, upperBase, lowerBase,
             leafBase) so the build kernels can rebase into that grid's own node arrays. With one
             grid every base is zero and the builder behaves exactly as the single-grid consumers
             expect.

    \warning The header file contains cuda device code so be sure
             to only include it in .cu files (or other .cuh files)
*/

#ifndef NANOVDB_TOOLS_CUDA_TOPOLOGYBUILDER_CUH_HAS_BEEN_INCLUDED
#define NANOVDB_TOOLS_CUDA_TOPOLOGYBUILDER_CUH_HAS_BEEN_INCLUDED

#include <nanovdb/NanoVDB.h>
#include <nanovdb/cuda/TempPool.h>
#include <nanovdb/cuda/Buffer.h>
#include <nanovdb/cuda/DeviceResource.h>
#include <nanovdb/util/cuda/Morphology.cuh>
#include <nanovdb/cuda/HandleStorage.h>
#include <nanovdb/cuda/PinnedResource.h> // for the pinned host staging of the processed roots and builder parameters
#include <cub/cub.cuh> // for cub::WarpScan, cub::DeviceScan

#include <cstddef> // for std::byte, std::size_t
#include <cstring> // for std::memset
#include <map> // for the processed tile maps
#include <algorithm> // for std::min
#include <stdexcept> // for std::runtime_error, std::logic_error
#include <string> // for the mask-accessor error messages
#include <type_traits> // for std::is_invocable_v
#include <utility> // for std::exchange, std::swap
#include <vector> // for the tile counts handed to allocateProcessedRoots and the per-grid byte offsets

namespace nanovdb {

namespace tools::cuda {

/// @brief Per-grid offsets, node counts and batch position handed to the device functors.
///        Independent of the resource the builder allocates from, so it lives outside
///        TopologyBuilder and stays one type across every ResourceT instantiation.
template <typename BuildT>
struct TopologyBuilderData {
    void     *d_bufferPtr;// start of this grid in the output buffer
    uint64_t grid, tree, root, upper, lower, leaf, size;// byte offsets to nodes, relative to d_bufferPtr
    uint32_t nodeCount[3];// 0=leaf,1=lower, 2=upper
    uint32_t upperBase, lowerBase, leafBase;// this grid's first index into the batch-wide node arrays
    uint32_t *d_upperOffsets;// batch-wide, indexed by processed tile; shared by every grid
    uint32_t gridIndex, gridCount;// position of this grid in the batch (0 of 1 for a single grid)
    uint32_t tileCount, tileBase;// this grid's processed tiles, and its first index into the batch-wide tile arrays
    uint64_t processedRootOffset;// byte offset of this grid's processed root in the staging buffer
    static constexpr uint32_t CountFieldCount = 6;// nodeCount[3], upperBase, lowerBase, leafBase: the fields countNodes writes back, kept adjacent
    __hostdev__ NanoGrid<BuildT>&  getGrid() const {return *util::PtrAdd<NanoGrid<BuildT>>(d_bufferPtr, grid);}
    __hostdev__ NanoTree<BuildT>&  getTree() const {return *util::PtrAdd<NanoTree<BuildT>>(d_bufferPtr, tree);}
    __hostdev__ NanoRoot<BuildT>&  getRoot() const {return *util::PtrAdd<NanoRoot<BuildT>>(d_bufferPtr, root);}
    __hostdev__ NanoUpper<BuildT>& getUpper(int i) const {return *(util::PtrAdd<NanoUpper<BuildT>>(d_bufferPtr, upper)+i);}
    __hostdev__ NanoLower<BuildT>& getLower(int i) const {return *(util::PtrAdd<NanoLower<BuildT>>(d_bufferPtr, lower)+i);}
    __hostdev__ NanoLeaf<BuildT>&  getLeaf(int i) const {return *(util::PtrAdd<NanoLeaf<BuildT>>(d_bufferPtr, leaf)+i);}
};// TopologyBuilderData

namespace topology::detail {

using util::morphology::cuda::gridOfIndex;// batch-wide index -> owning grid, by tile or node base

/// @brief Sort key of a root tile: the offset-shifted encoding PointsToGrid orders tiles by,
///        so tiles sort by coordinate with negative coordinates first. It differs from the key
///        RootData::CoordToKey stores in the tile; consumers must use this one for ordering and
///        the stored one for the tile itself.
__hostdev__ inline uint64_t tileSortKey(const Coord &ijk)
{
    const Coord t = ijk >> 12; // root-tile index, floored: [-2^19, 2^19)
    auto field = [](int32_t i) { return uint64_t(i + (1 << 19)); }; // biased into [0, 2^20), negatives first
    return field(t[0]) << 42 | field(t[1]) << 21 | field(t[2]); // x high, y middle, z low
}

/// @brief Speculative root tiles in canonical order, keyed by tileSortKey
template <typename RootT>
using ProcessedTileMap = std::map<uint64_t, typename RootT::DataType::Tile>;

/// @brief Adds the root tile containing @a ijk. Only the key is set; the child offset and
///        value are filled by the builder once the tile is known to be non-empty.
template <typename RootT>
inline void insertProcessedTile(ProcessedTileMap<RootT> &tiles, const Coord &ijk)
{
    tiles.emplace(tileSortKey(ijk), typename RootT::DataType::Tile{RootT::CoordToKey(ijk)});
}

/// @brief Adds every root tile that overlaps @a bbox (an empty bbox adds nothing).
template <typename RootT>
inline void insertProcessedTiles(ProcessedTileMap<RootT> &tiles, const CoordBBox &bbox)
{
    if (bbox.empty()) return;
    static constexpr int32_t kLog2Dim = RootT::ChildNodeType::TOTAL;// 12: root tiles are 4096^3
    const Coord lo = bbox.min() >> kLog2Dim, hi = bbox.max() >> kLog2Dim;// arithmetic shift floors negatives
    for (int32_t i = lo[0]; i <= hi[0]; ++i)
    for (int32_t j = lo[1]; j <= hi[1]; ++j)
    for (int32_t k = lo[2]; k <= hi[2]; ++k)
        insertProcessedTile<RootT>(tiles, Coord(i, j, k) << kLog2Dim);
}

/// @brief Writes the tile table of a processed root allocated for tiles.size() tiles
template <typename RootT>
inline void packProcessedRoot(const ProcessedTileMap<RootT> &tiles, RootT *root)
{
    root->mTableSize = static_cast<uint32_t>(tiles.size());
    uint32_t t = 0;
    for (const auto &[key, tile] : tiles) *root->tile(t++) = tile;
}

/// @brief Owns a CUDA event without timing; movable, not copyable
class Event
{
    cudaEvent_t mEvent{nullptr};
public:
    Event() { cudaCheck(cudaEventCreateWithFlags(&mEvent, cudaEventDisableTiming)); }
    Event(Event &&other) noexcept : mEvent(std::exchange(other.mEvent, nullptr)) {}
    Event& operator=(Event &&other) noexcept { std::swap(mEvent, other.mEvent); return *this; }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    ~Event() { if (mEvent) cudaEventDestroy(mEvent); }

    void record(cudaStream_t stream) { cudaCheck(cudaEventRecord(mEvent, stream)); }
    void synchronize() const { cudaCheck(cudaEventSynchronize(mEvent)); }
};

}// namespace topology::detail

/// @brief Shared middle of the CUDA topology tools: given speculative root tiles and the
///        child masks a consumer fills in, it counts nodes, allocates the output and
///        writes every node except the leaf value masks. Builds one grid, or B grids into one
///        buffer laid out back to back (see the file comment).
///
/// Call sequence, single grid or batch (a consumer such as RefineGrid follows it exactly):
/// @code
///   TopologyBuilder<BuildT, ResourceT> builder(stream, resource);
///   // 1. speculative roots on the host, one per grid, tiles in tileSortKey order
///   builder.allocateProcessedRoots(tileCounts);            // or allocateProcessedRootTiles(tileCount) for one grid
///   for (g...) topology::detail::packProcessedRoot(tiles[g], builder.hostProcessedRoot(g));
///   builder.uploadProcessedRoot(stream);
///   // 2. child masks, filled by the consumer's *InternalNodesFunctor; maxRows bounds the
///   //    (tile, upper child) pairs the functors touch over the batch
///   builder.buildInternalMasks(stream, maxRows, [&](Mask<5> *upperMasks, auto lowerMasks) {
///       ...  launch with (deviceProcessedRoot(g), upperMasks + data(g)->tileBase, lowerMasks.offsetTiles(data(g)->tileBase))
///   });
///   // 3. node counts: enqueued; getBuffer waits for them before sizing the output
///   builder.countNodes(stream);
///   // 4. output buffer and every node except the leaf value masks
///   auto buffer = builder.getBuffer(BufferT(), stream);     // data(g)->nodeCount is valid from here
///   ...  copy each source GridData header to &builder.data(g)->getGrid()
///   builder.processGridTreeRoot(stream);
///   builder.processUpperNodes(stream);
///   builder.processLowerNodes(stream);                      // releases the processed roots and masks
///   ...  launch the consumer's *LeafMasksFunctor against &builder.data(g)->getGrid()
///   builder.processLeafOffsets(stream);
///   builder.processBBox(stream);
///   builder.postProcessGridTree(stream);
///   GridHandle<BufferT> handle(std::move(buffer));          // after the stream has drained
/// @endcode
///
/// Synchronization: every method is stream-ordered on the stream it is given. getBuffer is the
/// one method that blocks the host, because it sizes the output from data(g)->nodeCount; it
/// waits on an event countNodes records, so no work queued on the stream after countNodes is
/// waited for. A caller that reads data(g)->nodeCount or nodeCount(level) before getBuffer
/// must call waitForNodeCounts() first; a stream synchronize lands the counts but skips the
/// maxRows check below. waitForNodeCounts, and so getBuffer, throws if the functors touched
/// more (tile, upper child) pairs than maxRows. countNodes writes only
/// the node counts and node bases of data(g); every other field is the caller's to set until
/// getBuffer uploads data(g). The processed roots and mask buffers are released by
/// processLowerNodes; deviceProcessedRoot() is invalid after it, and the mask accessors throw.
/// data(g) exists once the processed roots are allocated. Every copy into or out of the
/// pinned host staging records the same event, and the root allocation waits on it before
/// reusing the block, so the next build may start before the previous one has drained.
template <typename BuildT, typename ResourceT = nanovdb::cuda::DeviceResource>
class TopologyBuilder
{
    static_assert(nanovdb::BuildTraits<BuildT>::is_onindex);// For now, only OnIndexGrids supported

    using GridT  = NanoGrid<BuildT>;
    using TreeT  = NanoTree<BuildT>;
    using RootT  = NanoRoot<BuildT>;
    using UpperT = NanoUpper<BuildT>;
    using LowerT = NanoLower<BuildT>;
    using LeafT  = NanoLeaf<BuildT>;

    static_assert(nanovdb::cuda::is_async_resource<ResourceT>::value,
                  "TopologyBuilder allocates stream-ordered scratch and requires an AsyncResource");
    static_assert(ResourceT::DEFAULT_ALIGNMENT >= NANOVDB_DATA_ALIGNMENT,
                  "TopologyBuilder stages the processed root as bytes and reinterprets it as a root node, which requires NANOVDB_DATA_ALIGNMENT-aligned allocations");

    /// @brief Device-only scratch storage, borrowing the injected resource
    ///        through a ResourceRef so all traffic reaches the caller's
    ///        instance (which may be stateful) rather than a copy. These
    ///        buffers are never read on the host.
    using ScratchT = nanovdb::cuda::Buffer<std::byte, nanovdb::cuda::ResourceRef<ResourceT>>;
    template<typename T>
    using BufT = nanovdb::cuda::Buffer<T, nanovdb::cuda::ResourceRef<ResourceT>>;
    using UpperMaskBufT = BufT<Mask<5>>;
    using LowerMaskBufT = BufT<Mask<4>>;
    using HostStagingT = nanovdb::cuda::Buffer<std::byte, nanovdb::cuda::PinnedResource>;

public:

    using Data = TopologyBuilderData<BuildT>;

    /// @param stream cuda stream the scratch allocations are ordered on
    /// @param resource resource instance all device scratch is allocated from;
    ///        must outlive this builder
    TopologyBuilder(cudaStream_t stream, ResourceT& resource = nanovdb::cuda::default_resource<ResourceT>())
        : mDeviceRoot(stream, nanovdb::cuda::detail::borrowInternal(resource), 0, nanovdb::cuda::noInit)
        , mUpperMasks(stream, nanovdb::cuda::detail::borrowInternal(resource), 0, nanovdb::cuda::noInit)
        , mLowerMasks(stream, nanovdb::cuda::detail::borrowInternal(resource), 0, nanovdb::cuda::noInit)
        , mUpperOffsets(stream, nanovdb::cuda::detail::borrowInternal(resource), 0, nanovdb::cuda::noInit)
        , mLowerOffsets(stream, nanovdb::cuda::detail::borrowInternal(resource), 0, nanovdb::cuda::noInit)
        , mLeafOffsets(stream, nanovdb::cuda::detail::borrowInternal(resource), 0, nanovdb::cuda::noInit)
        , mWordPrefix(stream, nanovdb::cuda::detail::borrowInternal(resource), 0, nanovdb::cuda::noInit)
        , mRowIndex(stream, nanovdb::cuda::detail::borrowInternal(resource), 0, nanovdb::cuda::noInit)
        , mRowState(stream, nanovdb::cuda::detail::borrowInternal(resource), 0, nanovdb::cuda::noInit)
        , mRowKeys(stream, nanovdb::cuda::detail::borrowInternal(resource), 0, nanovdb::cuda::noInit)
        , mRowOf(stream, nanovdb::cuda::detail::borrowInternal(resource), 0, nanovdb::cuda::noInit)
        , mVoxelOffsets(stream, nanovdb::cuda::detail::borrowInternal(resource), 0, nanovdb::cuda::noInit)
        , mLowerParents(stream, nanovdb::cuda::detail::borrowInternal(resource), 0, nanovdb::cuda::noInit)
        , mLeafParents(stream, nanovdb::cuda::detail::borrowInternal(resource), 0, nanovdb::cuda::noInit)
        , mDeviceData(stream, nanovdb::cuda::detail::borrowInternal(resource), 0, nanovdb::cuda::noInit)
        , mResource(&resource)
        , mTempDevicePool(resource)
    {
    }

    TopologyBuilder(const TopologyBuilder&) = delete;
    TopologyBuilder& operator=(const TopologyBuilder&) = delete;
    TopologyBuilder(TopologyBuilder&&) = default;
    TopologyBuilder& operator=(TopologyBuilder&&) = default;

    /// @brief Allocates and zeroes the densified upper and lower child masks for every processed
    ///        tile in the batch (16 MiB per tile); the consumer's *InternalNodesFunctor fills them
    /// @throw std::logic_error before uploadProcessedRoot
    [[deprecated("Use buildInternalMasks, which stores lower masks only for the upper-node children the functors touch")]]
    void allocateInternalMaskBuffers(cudaStream_t stream) { allocateDenseMasks(stream); }

    /// @brief maxRows for buildInternalMasks and allocateLowerMasks when no bound is known
    static constexpr uint64_t UnknownMaxRows = ~uint64_t(0);

    /// @brief Fills the upper and lower child masks through @a launch, which the builder calls
    ///        once as launch(Mask<5>* upperMasks, util::morphology::cuda::SparseLowerMasks lowerMasks)
    ///        to launch the consumer's internal-node functors (not at all when the batch has no
    ///        processed tiles). A lower mask is stored only for each (tile, upper child) the
    ///        functors touch.
    /// @param maxRows upper bound on the (tile, upper child) pairs the functors touch over the
    ///        whole batch. UnknownMaxRows reserves a row for every pair of every tile. Either is
    ///        capped at util::morphology::cuda::MaxLowerRows. A bound the functors exceed makes
    ///        waitForNodeCounts (and so getBuffer) throw.
    /// @throw std::logic_error before uploadProcessedRoot
    /// @throw std::runtime_error unless the kernels loaded for the current device target
    ///        compute capability 7.0 or newer
    template <typename LaunchT>
    void buildInternalMasks(cudaStream_t stream, uint64_t maxRows, LaunchT &&launch)
    {
        static_assert(std::is_invocable_v<LaunchT&, Mask<5>*, util::morphology::cuda::SparseLowerMasks>,
                      "buildInternalMasks: launch must be callable as launch(Mask<5>*, SparseLowerMasks)");
        allocateLowerMasks(stream, maxRows);
        if (mTileTotal) launch(deviceUpperMasks(), lowerMasks());
    }

    /// @brief Allocates and zeroes the upper masks and a pool of @a maxRows lower masks, capped
    ///        as in buildInternalMasks, for callers that launch the functors themselves with
    ///        deviceUpperMasks() and lowerMasks()
    /// @throw std::logic_error before uploadProcessedRoot
    /// @throw std::runtime_error unless the kernels loaded for the current device target
    ///        compute capability 7.0 or newer
    void allocateLowerMasks(cudaStream_t stream, uint64_t maxRows);

    /// @brief The view of the lower masks allocateLowerMasks reserved
    /// @throw std::logic_error unless allocateLowerMasks (or buildInternalMasks) set up this build
    util::morphology::cuda::SparseLowerMasks lowerMasks()
    {
        requireMode(LowerMaskMode::Sparse, "lowerMasks", "allocateLowerMasks");
        return {mRowIndex.data(), mLowerMasks.data(), mRowState.data(), mRowCapacity};
    }

    /// @brief Enumerates the nodes of every grid from the child masks and copies each grid's node
    ///        counts and node bases into data(g). The copy is asynchronous; getBuffer waits for
    ///        it, and any other host read of the counts must follow waitForNodeCounts()
    /// @throw std::logic_error unless a mask allocator set up this build
    void countNodes(cudaStream_t stream);

    /// @brief Blocks the host until the node counts countNodes enqueued have landed in data(g);
    ///        throws if the internal-node functors marked more rows than buildInternalMasks' bound
    void waitForNodeCounts()
    {
        mStagingDone.synchronize();
        if (mMode == LowerMaskMode::Sparse && *hostRowOverflow())
            throw std::runtime_error("TopologyBuilder: the internal-node functors marked more lower-node rows than the maxRows bound");
    }

    /// @brief Waits for the node counts countNodes produced, allocates one device buffer for all
    ///        grids sized from them on the host, lays the grids out back to back and uploads data(g)
    template<typename BufferT>
    BufferT getBuffer(const BufferT &buffer, cudaStream_t stream);

    /// @brief Initializes the grid, tree and root headers of every grid in the batch. The
    ///        caller copies each source GridData header into place first (name and map are
    ///        kept); single-grid consumers may keep launching BuildGridTreeRootFunctor themselves.
    void processGridTreeRoot(cudaStream_t stream);

    /// @brief Links each surviving processed tile to its upper node in the grid's root table
    void processUpperNodes(cudaStream_t stream);

    /// @brief Writes the upper and lower child masks and the leaf preambles from the dense mask
    ///        arrays or the sparse rows, then releases the processed roots and the mask buffers
    void processLowerNodes(cudaStream_t stream);

    /// @brief Computes each leaf's prefix sums and value offset (restarting at 1 in every grid);
    ///        call after the consumer has written the leaf value masks
    void processLeafOffsets(cudaStream_t stream);

    /// @brief Propagates bounding boxes leaf -> lower -> upper -> root and sets each grid's world bbox
    void processBBox(cudaStream_t stream);

    /// @brief Finishes each grid's voxel count and (optionally) checksum; the checksums of the
    ///        whole batch share one lookup table and need no host round trip
    void postProcessGridTree(cudaStream_t stream);

    HostStagingT                 mHostStaging; // one pinned block, so every transfer is asynchronous and one cudaMallocHost serves a build: the processed roots back to back, then the per-grid parameters, then the tile bases, then the row overflow flag; grown on demand by the root allocation, never shrunk
    uint64_t                     mRootBytes{0}; // bytes of processed roots at the start of mHostStaging; 0 before the roots are allocated and after processLowerNodes releases them
    uint64_t                     mHostDataOffset{0}; // byte offset of the per-grid parameters in mHostStaging
    uint64_t                     mTileBasesOffset{0}; // byte offset of the gridCount()+1 tile bases countNodes uploads
    uint32_t                     mGridCount{0}; // grids in the batch; 0 until the roots are allocated
    ScratchT                     mDeviceRoot; // device copy, made by uploadProcessedRoot
    UpperMaskBufT                mUpperMasks;
    LowerMaskBufT                mLowerMasks;
    BufT<uint32_t>               mUpperOffsets;
    BufT<uint32_t>               mLowerOffsets;
    BufT<uint32_t>               mLeafOffsets;
    BufT<uint32_t>               mWordPrefix; // sparse masks: exclusive scan of the upper-mask word popcounts, UpperMaskWords per tile plus the total
    BufT<uint32_t>               mRowIndex; // sparse masks: pool row of every (tile, upper child)
    BufT<uint32_t>               mRowState; // sparse masks: rows claimed so far, overflow flag
    BufT<uint64_t>               mRowKeys; // sparse masks: tile * Mask<5>::SIZE + upper child, by lower-node index
    BufT<uint32_t>               mRowOf; // sparse masks: pool row by lower-node index
    BufT<uint64_t>               mVoxelOffsets;
    BufT<uint32_t>               mLowerParents;
    BufT<uint32_t>               mLeafParents;
    BufT<Data>                   mDeviceData; // device copy of the per-grid parameters, made by uploadData
    topology::detail::Event      mStagingDone; // recorded after every copy into or out of mHostStaging; once it completes, the node counts are in data(g) and the block may be reused
    CheckMode                    mChecksum{CheckMode::Disable};

    /// @brief Number of grids in the batch: 0 until the roots are allocated, 1 after
    ///        allocateProcessedRootTiles, the batch size after allocateProcessedRoots
    uint32_t gridCount() const { return mGridCount; }

    RootT* deviceProcessedRoot(uint32_t g = 0) { return mDeviceRoot.empty() ? nullptr : util::PtrAdd<RootT>(mDeviceRoot.data(), data(g)->processedRootOffset); }
    RootT* hostProcessedRoot(uint32_t g = 0)   { return mRootBytes == 0    ? nullptr : util::PtrAdd<RootT>(mHostStaging.data(), data(g)->processedRootOffset); }

    /// @brief Allocates (pinned) host staging for one processed root of @a tileCount tiles,
    ///        sets its mTableSize and returns it for the caller to fill the tiles, in
    ///        tileSortKey order; any previous roots are dropped and the builder is reset to
    ///        a single grid.
    RootT* allocateProcessedRootTiles(uint32_t tileCount)
    {
        allocateHostStaging(1, RootT::memUsage(tileCount));
        RootT *root = hostProcessedRoot(0);
        root->mTableSize = tileCount;
        return root;
    }

    /// @brief Allocates (pinned) host staging of @a bytes for one processed root and returns
    ///        it for the caller to fill, including mTableSize; any previous roots are dropped
    ///        and the builder is reset to a single grid.
    [[deprecated("Use allocateProcessedRootTiles(tileCount), which also sets mTableSize")]]
    RootT* allocateProcessedRoot(uint64_t bytes)
    {
        allocateHostStaging(1, bytes);
        return hostProcessedRoot(0);
    }

    /// @brief Allocates (pinned) host staging for the processed roots of a batch, one root
    ///        of @a tileCounts[g] tiles per grid, and resets the builder to that batch size.
    ///        Each root's mTableSize is set; the caller fills the tiles, in tileSortKey
    ///        order, through hostProcessedRoot(g).
    void allocateProcessedRoots(const std::vector<uint32_t> &tileCounts)
    {
        const uint32_t count = static_cast<uint32_t>(tileCounts.size());
        if (count == 0) throw std::runtime_error("TopologyBuilder::allocateProcessedRoots requires at least one grid");
        std::vector<uint64_t> rootOffsets(count);
        uint64_t bytes = 0;
        for (uint32_t g = 0; g < count; ++g) {
            rootOffsets[g] = bytes;
            bytes += RootT::memUsage(tileCounts[g]);// a multiple of NANOVDB_DATA_ALIGNMENT, so every root stays aligned
        }
        allocateHostStaging(count, bytes);
        for (uint32_t g = 0; g < count; ++g) {
            data(g)->processedRootOffset = rootOffsets[g];
            hostProcessedRoot(g)->mTableSize = tileCounts[g];
        }
    }

    /// @brief Fixes the batch's tile layout from the roots' table sizes (data(g)->tileBase
    ///        and tileCount; every later stage reads it from there) and copies the host-staged
    ///        processed roots to the device, allocating through the builder's resource when
    ///        the device copy is missing or too small.
    void uploadProcessedRoot(cudaStream_t stream)
    {
        updateTileLayout();
        if (mDeviceRoot.size() < mRootBytes) mDeviceRoot = allocateScratch<std::byte>(stream, mRootBytes, "processed roots");
        cudaCheck(cudaMemcpyAsync(mDeviceRoot.data(), mHostStaging.data(), mRootBytes, cudaMemcpyHostToDevice, stream));
        mStagingDone.record(stream);
        mRootsUploaded = true;
    }

    /// @brief Copies the builder parameters of every grid to the device, allocating through
    ///        the builder's resource on first use or when the batch size changed.
    void uploadData(cudaStream_t stream)
    {
        if (mDeviceData.size() != gridCount())
            mDeviceData = allocateScratch<Data>(stream, gridCount(), "builder parameters");
        cudaCheck(cudaMemcpyAsync(mDeviceData.data(), data(0), gridCount() * sizeof(Data), cudaMemcpyHostToDevice, stream));
        mStagingDone.record(stream);
    }
    /// @brief The upper masks of this build, one Mask<5> per processed tile; nullptr when the
    ///        batch has no processed tiles
    /// @throw std::logic_error unless a mask allocator set up this build
    Mask<5>* deviceUpperMasks() { requireMasks("deviceUpperMasks"); return mUpperMasks.data(); }
    /// @brief The dense lower masks: one row of Mask<5>::SIZE Mask<4> per upper node, indexed
    ///        [upper node][lower node offset]. The private dense* helpers fix the row shape, so
    ///        consumers never re-derive the stride.
    /// @throw std::logic_error unless allocateInternalMaskBuffers set up this build
    [[deprecated("Use buildInternalMasks, which stores lower masks only for the upper-node children the functors touch")]]
    Mask<4> (*deviceLowerMasks())[Mask<5>::SIZE] { requireMode(LowerMaskMode::Dense, "deviceLowerMasks", "allocateInternalMaskBuffers"); return denseLowerMasks(); }
    //@{
    /// @brief The lower and leaf node offsets viewed one row of Mask<5>::SIZE per upper node,
    ///        indexed [upper node][lower node offset]; the private dense* helpers fix the row shape
    /// @throw std::logic_error unless allocateInternalMaskBuffers set up this build
    [[deprecated("Use buildInternalMasks, which stores lower masks only for the upper-node children the functors touch")]]
    uint32_t (*lowerOffsetRows())[Mask<5>::SIZE] { requireMode(LowerMaskMode::Dense, "lowerOffsetRows", "allocateInternalMaskBuffers"); return denseLowerOffsets(); }
    [[deprecated("Use buildInternalMasks, which stores lower masks only for the upper-node children the functors touch")]]
    uint32_t (*leafOffsetRows())[Mask<5>::SIZE] { requireMode(LowerMaskMode::Dense, "leafOffsetRows", "allocateInternalMaskBuffers"); return denseLeafOffsets(); }
    //@}
    /// @brief A borrowing reference to the builder's resource, for consumers
    ///        allocating sibling scratch from the same instance.
    nanovdb::cuda::ResourceRef<ResourceT> ref() { return nanovdb::cuda::detail::borrowInternal(*mResource); }

    /// @brief Builder parameters of grid @a g (grid 0 by default, the whole grid for single-grid builds);
    ///        valid once the roots are allocated
    Data* data(uint32_t g = 0)             { NANOVDB_ASSERT(g < mGridCount); return util::PtrAdd<Data>(mHostStaging.data(), mHostDataOffset) + g; }
    const Data* data(uint32_t g = 0) const { NANOVDB_ASSERT(g < mGridCount); return util::PtrAdd<const Data>(mHostStaging.data(), mHostDataOffset) + g; }
    /// @brief Device copy of the parameters of every grid, gridCount() entries
    Data* deviceData()          { return mDeviceData.data(); }

    /// @brief Nodes at @a level (0=leaf, 1=lower, 2=upper) over the whole batch, as counted by countNodes
    uint32_t totalNodeCount(int level) const
    {
        uint32_t total = 0;
        for (uint32_t g = 0; g < gridCount(); ++g) total += data(g)->nodeCount[level];
        return total;
    }

private:
    static constexpr unsigned int mNumThreads = 128;// for kernels spawned via lambdaKernel (others may specialize)
    static unsigned int numBlocks(unsigned int n) {return (n + mNumThreads - 1) / mNumThreads;}

    /// @brief Lays out the pinned staging block for @a count grids with @a rootBytes of
    ///        processed roots, growing it when the current block is too small, and resets the
    ///        per-grid parameters: zeroed, numbered, no tiles yet. Waits first for the previous
    ///        build's copies out of the block.
    void allocateHostStaging(uint32_t count, uint64_t rootBytes)
    {
        mStagingDone.synchronize();
        constexpr uint64_t A = NANOVDB_DATA_ALIGNMENT;
        mRootBytes       = rootBytes;
        mHostDataOffset  = (rootBytes + A - 1) & ~(A - 1);
        mTileBasesOffset = mHostDataOffset + uint64_t(count) * sizeof(Data);
        const uint64_t bytes = mTileBasesOffset + (uint64_t(count) + 1 + 1) * sizeof(uint32_t);// count+1 tile bases, then the row overflow flag
        if (mHostStaging.size() < bytes) mHostStaging = HostStagingT(bytes, nanovdb::cuda::noInit);
        mGridCount = count;
        std::memset(data(0), 0, count * sizeof(Data));
        for (uint32_t g = 0; g < count; ++g) {
            data(g)->gridIndex = g;
            data(g)->gridCount = count;
        }
        *hostRowOverflow() = 0;
        mTileTotal = 0;
        mRootsUploaded = false;
        mMode = LowerMaskMode::None;
    }

    uint32_t* hostTileBases() { return util::PtrAdd<uint32_t>(mHostStaging.data(), mTileBasesOffset); }
    uint32_t* hostRowOverflow() { return hostTileBases() + (gridCount() + 1); }// after the gridCount()+1 tile bases

    void allocateDenseMasks(cudaStream_t stream);
    /// @brief How the lower masks of the current build are stored; None until a mask allocator
    ///        runs, and again once processLowerNodes releases the masks or a new build starts
    enum class LowerMaskMode { None, Dense, Sparse };
    /// @brief The dense accessors index T × Mask<5>::SIZE rows, which buildInternalMasks does not
    ///        allocate; lowerMasks() views the sparse rows, which allocateInternalMaskBuffers does not
    void requireMode(LowerMaskMode mode, const char *accessor, const char *allocator) const
    {
        if (mMode != mode)
            throw std::logic_error(std::string("TopologyBuilder::") + accessor + " is only valid after " + allocator + " in the current build");
    }
    void requireMasks(const char *caller) const
    {
        if (mMode == LowerMaskMode::None)
            throw std::logic_error(std::string("TopologyBuilder::") + caller + " requires buildInternalMasks, allocateLowerMasks or allocateInternalMaskBuffers first");
    }
    /// @brief Sparse lower masks claim rows with compute capability 7.0 features, so the image
    ///        loaded for the current device must target 7.0 or newer (see LowerMasks.cuh for the
    ///        requirement this places on every translation unit)
    static void requireClaimCapableImage()
    {
        cudaFuncAttributes attr{};
        if (const cudaError_t err = cudaFuncGetAttributes(&attr, util::morphology::cuda::lowerMasksProbeKernel<>); err != cudaSuccess) {
            (void)cudaGetLastError();
            throw std::runtime_error(std::string("TopologyBuilder::buildInternalMasks found no kernel image for the current device: ") + cudaGetErrorString(err));
        }
        if (attr.ptxVersion < util::morphology::cuda::SparseLowerMasksMinMajor * 10)
            throw std::runtime_error("TopologyBuilder::buildInternalMasks, and so the CUDA topology tools, require kernels compiled for compute capability 7.0 or newer");
    }
    /// @brief Both mask allocators run after uploadProcessedRoot, which fixes the tile count they size from
    void requireRootsUploaded(const char *allocator) const
    {
        if (!mRootsUploaded)
            throw std::logic_error(std::string("TopologyBuilder::") + allocator + " requires uploadProcessedRoot first");
    }
    /// @brief Frees the mask buffers and the sparse row scratch of the current build, including
    ///        what a build that threw on row overflow left behind
    void releaseMasks(cudaStream_t stream)
    {
        mUpperMasks.destroy(stream);
        mLowerMasks.destroy(stream);
        mRowIndex.destroy(stream);
        mRowState.destroy(stream);
        mWordPrefix.destroy(stream);
        mRowKeys.destroy(stream);
        mRowOf.destroy(stream);
    }
    /// @brief @a count T from the builder's resource
    /// @throw std::runtime_error if the resource returns no memory for a non-zero count
    template <typename T>
    BufT<T> allocateScratch(cudaStream_t stream, std::size_t count, const char *what)
    {
        BufT<T> buffer(stream, this->ref(), count, nanovdb::cuda::noInit);
        if (count && buffer.data() == nullptr)
            throw std::runtime_error(std::string("TopologyBuilder: failed to allocate the ") + what + " on device");
        return buffer;
    }

    Mask<4> (*denseLowerMasks())[Mask<5>::SIZE] { return reinterpret_cast<Mask<4>(*)[Mask<5>::SIZE]>(mLowerMasks.data()); }
    uint32_t (*denseLowerOffsets())[Mask<5>::SIZE] { return reinterpret_cast<uint32_t(*)[Mask<5>::SIZE]>(mLowerOffsets.data()); }
    uint32_t (*denseLeafOffsets())[Mask<5>::SIZE] { return reinterpret_cast<uint32_t(*)[Mask<5>::SIZE]>(mLeafOffsets.data()); }
    void rankLowerNodes(cudaStream_t stream);
    void countNodesSparse(cudaStream_t stream);
    void processLowerRows(cudaStream_t stream);

    /// @brief Reads every grid's tile count from its processed root and assigns the grids
    ///        consecutive tile ranges; called once, by uploadProcessedRoot
    void updateTileLayout()
    {
        uint32_t base = 0;
        for (uint32_t g = 0; g < gridCount(); ++g) {
            Data *d = data(g);
            d->tileCount = hostProcessedRoot(g)->tileCount();
            d->tileBase  = base;
            base += d->tileCount;
        }
        mTileTotal = base;
    }

    uint32_t                          mTileTotal{0};// processed tiles over the whole batch, fixed by uploadProcessedRoot (0 after a reset)
    bool                              mRootsUploaded{false};// uploadProcessedRoot has fixed mTileTotal for the current build
    LowerMaskMode                     mMode{LowerMaskMode::None};
    uint32_t                          mRowCapacity{0};// sparse masks: Mask<4> rows in the pool
    ResourceT*                        mResource;// non-owning; all device scratch routes through this instance
    nanovdb::cuda::TempPool<ResourceT> mTempDevicePool;
};// tools::cuda::TopologyBuilder<BuildT, ResourceT>

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

// Define utility macro used to call cub functions that use dynamic temporary storage
#ifndef CALL_CUBS
#ifdef _WIN32
#define CALL_CUBS(func, ...) \
    cudaCheck(cub::func(nullptr, mTempDevicePool.requestedSize(), __VA_ARGS__, stream)); \
    mTempDevicePool.reallocate(stream); \
    cudaCheck(cub::func(mTempDevicePool.data(), mTempDevicePool.size(), __VA_ARGS__, stream));
#else// ndef _WIN32
#define CALL_CUBS(func, args...) \
    cudaCheck(cub::func(nullptr, mTempDevicePool.requestedSize(), args, stream)); \
    mTempDevicePool.reallocate(stream); \
    cudaCheck(cub::func(mTempDevicePool.data(), mTempDevicePool.size(), args, stream));
#endif// ifdef _WIN32
#endif// ifndef CALL_CUBS

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

template<typename BuildT, typename ResourceT>
void TopologyBuilder<BuildT, ResourceT>::allocateDenseMasks(cudaStream_t stream)
{
    requireRootsUploaded("allocateInternalMaskBuffers");
    mMode = LowerMaskMode::Dense;
    releaseMasks(stream);
    const uint32_t tileTotal = mTileTotal;
    if (tileTotal == 0) return; // Processing empty grid(s); nothing to allocate

    // Allocate (and zero-fill) the mask arrays:
    // (a) one Mask<5> per tile of the processed roots, and
    // (b) Mask<5>::SIZE Mask<4> per tile, as if every upper node had a full set of 32^3 lower children
    const uint64_t upperMaskCount = tileTotal;
    const uint64_t lowerMaskCount = upperMaskCount * Mask<5>::SIZE;
    mUpperMasks = allocateScratch<Mask<5>>(stream, upperMaskCount, "upper masks");
    cudaCheck(cudaMemsetAsync(mUpperMasks.data(), 0, mUpperMasks.size_bytes(), stream));
    mLowerMasks = allocateScratch<Mask<4>>(stream, lowerMaskCount, "lower masks");
    cudaCheck(cudaMemsetAsync(mLowerMasks.data(), 0, mLowerMasks.size_bytes(), stream));
}// TopologyBuilder<BuildT, ResourceT>::allocateDenseMasks

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

namespace topology::detail {

/// @brief Pool row holding the lower mask of lower node @a lowerID, or nullptr for a marked
///        upper child whose functors never wrote its lower mask
__device__ inline const Mask<4>* lowerRow(const Mask<4> *pool, const uint32_t *rowOf, uint32_t capacity, uint32_t lowerID)
{
    const uint32_t row = rowOf[lowerID];
    return row < capacity ? pool + row : nullptr;
}

/// @brief One thread per upper-mask word: writes the key (tile * Mask<5>::SIZE + upper child)
///        and the pool row of every set bit at its rank, which is its lower-node index
struct EmitRowKeysFunctor
{
    __device__ void operator()(size_t i, const Mask<5> *upperMasks, const uint32_t *wordPrefix, uint32_t capacity,
                               uint64_t *rowKeys, const uint32_t *rowIndex, uint32_t *rowOf, uint32_t *overflow)
    {
        const uint64_t tile = i / util::morphology::cuda::UpperMaskWords;
        const uint32_t w = uint32_t(i % util::morphology::cuda::UpperMaskWords);
        uint64_t word = upperMasks[tile].words()[w];
        uint32_t r = wordPrefix[i];
        for (; word; word &= word - 1, ++r) {
            const uint64_t key = tile * Mask<5>::SIZE + (w << 6) + uint32_t(__ffsll(static_cast<long long>(word)) - 1);
            if (r >= capacity) { atomicExch(overflow, 1u); return; }
            rowKeys[r] = key;
            rowOf[r] = rowIndex[key];
        }
    }
};

/// @brief Warps per block of the one-warp-per-lower-node kernels
static constexpr uint32_t RowWarpsPerBlock = 8, RowThreadsPerBlock = RowWarpsPerBlock * 32;

/// @brief One warp per lower node: its leaf count. Launched with RowThreadsPerBlock threads.
static __global__ void __launch_bounds__(RowThreadsPerBlock)
countRowLeavesKernel(const Mask<4> *pool, const uint32_t *rowOf, uint32_t capacity, const uint32_t *lowerTotal, uint32_t *leafCounts)
{
    NANOVDB_ASSERT(blockDim.x == RowThreadsPerBlock);
    // Warps stride over the lower nodes the functors produced, read on the device and capped
    // at the pool (an overflowed build has more); leafCounts past them stay zero from the
    // caller's memset
    const uint32_t lane = threadIdx.x & 31, warps = gridDim.x * RowWarpsPerBlock, total = min(*lowerTotal, capacity);
    for (uint64_t lowerID = uint64_t(blockIdx.x) * RowWarpsPerBlock + (threadIdx.x >> 5); lowerID < total; lowerID += warps) {
        uint32_t count = 0;
        if (const Mask<4> *row = lowerRow(pool, rowOf, capacity, uint32_t(lowerID)))
            count = __popcll(row->words()[2 * lane]) + __popcll(row->words()[2 * lane + 1]);
        for (int offset = 16; offset; offset >>= 1) count += __shfl_down_sync(0xFFFFFFFFu, count, offset);
        if (lane == 0) leafCounts[lowerID] = count;
    }
}

/// @brief One thread per processed tile: 1 if the tile holds at least one lower node
struct TileHasRowsFunctor
{
    __device__ void operator()(size_t t, const uint32_t *wordPrefix, uint32_t *counts)
    {
        counts[t] = wordPrefix[(t + 1) * util::morphology::cuda::UpperMaskWords] > wordPrefix[t * util::morphology::cuda::UpperMaskWords] ? 1 : 0;
    }
};

/// @brief One thread per upper-mask word: its popcount
struct UpperWordCountsFunctor
{
    __device__ void operator()(size_t i, const uint64_t *upperWords, uint32_t *counts) { counts[i] = uint32_t(__popcll(upperWords[i])); }
};

/// @brief Reads each grid's node counts and bases from the sparse offsets, at the
///        boundaries of that grid's processed tiles
template <typename BuildT>
struct GatherSparseNodeCountsFunctor
{
    __device__
    void operator()(size_t g, const uint32_t *tileBases, uint32_t *counts, const uint32_t *upperOffsets,
                    const uint32_t *wordPrefix, const uint32_t *leafOffsets, uint32_t capacity) {
        const uint32_t t0 = tileBases[g], t1 = tileBases[g + 1];
        const uint32_t lower0 = wordPrefix[uint64_t(t0) * util::morphology::cuda::UpperMaskWords], lower1 = wordPrefix[uint64_t(t1) * util::morphology::cuda::UpperMaskWords];
        const uint32_t leaf0 = leafOffsets[min(lower0, capacity)], leaf1 = leafOffsets[min(lower1, capacity)];
        uint32_t *c = counts + g * TopologyBuilderData<BuildT>::CountFieldCount;
        c[0] = leaf1 - leaf0;
        c[1] = lower1 - lower0;
        c[2] = upperOffsets[t1] - upperOffsets[t0];
        c[3] = upperOffsets[t0];
        c[4] = lower0;
        c[5] = leaf0;
    }
};

/// @brief One warp per lower node: links it into its upper node and writes its child mask
///        and its leaves' preambles, as ProcessLowerNodesFunctor does for the dense masks.
///        Launched with RowThreadsPerBlock threads.
template <typename BuildT>
__global__ void __launch_bounds__(RowThreadsPerBlock)
processLowerRowsKernel(const uint64_t *rowKeys, const Mask<4> *pool, const uint32_t *rowOf, uint32_t capacity,
                                       uint32_t lowerTotal, const uint32_t *upperOffsets, const uint32_t *leafOffsets,
                                       const TopologyBuilderData<BuildT> *d_data, uint32_t gridCount,
                                       uint32_t *lowerParents, uint32_t *leafParents)
{
    NANOVDB_ASSERT(blockDim.x == RowThreadsPerBlock);
    using DataT = TopologyBuilderData<BuildT>;
    using WarpScan = cub::WarpScan<uint32_t>;
    __shared__ typename WarpScan::TempStorage tempStorage[RowWarpsPerBlock];
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5, lowerID = blockIdx.x * RowWarpsPerBlock + warp;
    if (lowerID >= lowerTotal) return;// whole warps exit together

    const uint64_t key = rowKeys[lowerID];
    const uint32_t tile = uint32_t(key / Mask<5>::SIZE), jj = uint32_t(key % Mask<5>::SIZE);
    const DataT &d = d_data[gridOfIndex(d_data, gridCount, tile, &DataT::tileBase)];
    const auto &dstTree = d.getGrid().tree();
    const uint32_t localUpperID = upperOffsets[tile] - d.upperBase, localLowerID = lowerID - d.lowerBase;

    const auto upperOrigin = dstTree.root().tile(localUpperID)->origin();
    auto &upper = const_cast<NanoUpper<BuildT>&>(dstTree.template getFirstNode<2>()[localUpperID]);
    auto &lower = const_cast<NanoLower<BuildT>&>(dstTree.template getFirstNode<1>()[localLowerID]);
    const auto lowerOrigin = upperOrigin + (NanoUpper<BuildT>::OffsetToLocalCoord(jj) << NanoUpper<BuildT>::ChildNodeType::TOTAL);
    if (lane == 0) {
        const_cast<Mask<5>&>(upper.childMask()).setOnAtomic(jj);
        upper.setChild(jj, &lower);
        lowerParents[lowerID] = localUpperID;
        lower.mBBox = CoordBBox(); // To be further updated after the leaf-level operation is complete
        lower.mFlags = (uint64_t)GridFlags::HasBBox;
    }

    const Mask<4> *row = lowerRow(pool, rowOf, capacity, lowerID);
    const uint64_t words[2] = {row ? row->words()[2 * lane] : 0, row ? row->words()[2 * lane + 1] : 0};
    lower.mChildMask.words()[2 * lane    ] = words[0];
    lower.mChildMask.words()[2 * lane + 1] = words[1];
    uint32_t prefixSum = __popcll(words[0]) + __popcll(words[1]);
    WarpScan(tempStorage[warp]).ExclusiveSum(prefixSum, prefixSum);
    for (int i = 0; i < 2; ++i) {
        for (uint64_t word = words[i]; word; word &= word - 1) {
            const int kk = ((2 * lane + i) << 6) + (__ffsll(static_cast<long long>(word)) - 1);
            const uint32_t leafID = leafOffsets[lowerID] + prefixSum++;
            auto &leaf = const_cast<NanoLeaf<BuildT>&>(dstTree.template getFirstNode<0>()[leafID - d.leafBase]);
            lower.setChild(kk, &leaf);
            leafParents[leafID] = localLowerID;
            leaf.mBBoxMin = lowerOrigin + (NanoLower<BuildT>::OffsetToLocalCoord(kk) << NanoLower<BuildT>::ChildNodeType::TOTAL);
            leaf.mFlags = (uint64_t)GridFlags::HasBBox;
        }
    }
}

}// namespace topology::detail

template<typename BuildT, typename ResourceT>
void TopologyBuilder<BuildT, ResourceT>::allocateLowerMasks(cudaStream_t stream, uint64_t maxRows)
{
    requireRootsUploaded("allocateLowerMasks");
    requireClaimCapableImage();
    mMode = LowerMaskMode::Sparse;
    releaseMasks(stream);
    const uint64_t slots = uint64_t(mTileTotal) * Mask<5>::SIZE;
    mRowCapacity = uint32_t(std::min<uint64_t>({maxRows, slots, util::morphology::cuda::MaxLowerRows}));
    mRowState = allocateScratch<uint32_t>(stream, util::morphology::cuda::RowStateWords, "lower mask row state");
    cudaCheck(cudaMemsetAsync(mRowState.data(), 0, mRowState.size_bytes(), stream));
    if (mTileTotal == 0) return; // Processing empty grid(s); nothing else to allocate
    mUpperMasks = allocateScratch<Mask<5>>(stream, mTileTotal, "upper masks");
    cudaCheck(cudaMemsetAsync(mUpperMasks.data(), 0, mUpperMasks.size_bytes(), stream));
    mRowIndex = allocateScratch<uint32_t>(stream, slots, "lower mask row index");
    static_assert(util::morphology::cuda::UnclaimedRow == 0xFFFFFFFFu, "the row index memset fills every byte with 0xFF");
    cudaCheck(cudaMemsetAsync(mRowIndex.data(), 0xFF, mRowIndex.size_bytes(), stream));
    if (mRowCapacity == 0) return; // maxRows of 0: every claim overflows
    mLowerMasks = allocateScratch<Mask<4>>(stream, mRowCapacity, "lower mask pool");
    cudaCheck(cudaMemsetAsync(mLowerMasks.data(), 0, mLowerMasks.size_bytes(), stream));
}// TopologyBuilder<BuildT, ResourceT>::allocateLowerMasks

/// @brief Ranks every set upper-mask bit in output order: mWordPrefix holds the exclusive
///        scan of the upper-mask word popcounts, so a bit's rank is its lower-node index
template<typename BuildT, typename ResourceT>
void TopologyBuilder<BuildT, ResourceT>::rankLowerNodes(cudaStream_t stream)
{
    const std::size_t words = std::size_t(mTileTotal) * util::morphology::cuda::UpperMaskWords;
    BufT<uint32_t> wordCounts = allocateScratch<uint32_t>(stream, words, "upper mask word counts");
    util::cuda::lambdaKernel<<<numBlocks(words), mNumThreads, 0, stream>>>(words,
        topology::detail::UpperWordCountsFunctor(), reinterpret_cast<const uint64_t*>(mUpperMasks.data()), wordCounts.data());
    cudaCheckError();
    mWordPrefix = allocateScratch<uint32_t>(stream, words + 1, "upper mask word prefix");
    cudaCheck(cudaMemsetAsync(mWordPrefix.data(), 0, sizeof(uint32_t), stream));
    CALL_CUBS(DeviceScan::InclusiveSum, wordCounts.data(), mWordPrefix.data() + 1, words);
}// TopologyBuilder<BuildT, ResourceT>::rankLowerNodes

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

template<typename BuildT, typename ResourceT>
void TopologyBuilder<BuildT, ResourceT>::countNodesSparse(cudaStream_t stream)
{
    const uint32_t tileCount = mTileTotal;
    const uint32_t capacity = mRowCapacity;
    rankLowerNodes(stream);
    const std::size_t words = std::size_t(tileCount) * util::morphology::cuda::UpperMaskWords;
    const uint32_t *lowerTotal = mWordPrefix.data() + words;// device-side, ahead of the readback

    // Lower-node keys and pool rows in output order
    mRowKeys = allocateScratch<uint64_t>(stream, capacity, "lower node keys");
    mRowOf = allocateScratch<uint32_t>(stream, capacity, "lower node rows");
    util::cuda::lambdaKernel<<<numBlocks(words), mNumThreads, 0, stream>>>(words, topology::detail::EmitRowKeysFunctor(),
        mUpperMasks.data(), mWordPrefix.data(), capacity, mRowKeys.data(), mRowIndex.data(), mRowOf.data(), mRowState.data() + util::morphology::cuda::RowStateOverflow);
    cudaCheckError();

    // Leaves per lower node, and their exclusive scan
    BufT<uint32_t> leafCounts = allocateScratch<uint32_t>(stream, capacity, "leaf counts");
    if (capacity) {
        cudaCheck(cudaMemsetAsync(leafCounts.data(), 0, leafCounts.size_bytes(), stream));
        using topology::detail::RowWarpsPerBlock, topology::detail::RowThreadsPerBlock;
        const unsigned int blocks = unsigned(std::min<uint64_t>((uint64_t(capacity) + RowWarpsPerBlock - 1) / RowWarpsPerBlock, 1u << 16));
        topology::detail::countRowLeavesKernel<<<blocks, RowThreadsPerBlock, 0, stream>>>(
            mLowerMasks.data(), mRowOf.data(), capacity, lowerTotal, leafCounts.data());
        cudaCheckError();
    }
    mLeafOffsets = allocateScratch<uint32_t>(stream, std::size_t(capacity) + 1, "leaf offsets");
    cudaCheck(cudaMemsetAsync(mLeafOffsets.data(), 0, sizeof(uint32_t), stream));
    if (capacity) { CALL_CUBS(DeviceScan::InclusiveSum, leafCounts.data(), mLeafOffsets.data() + 1, capacity); }

    // Tiles that hold at least one lower node become upper nodes
    BufT<uint32_t> upperCounts = allocateScratch<uint32_t>(stream, tileCount, "upper counts");
    util::cuda::lambdaKernel<<<numBlocks(tileCount), mNumThreads, 0, stream>>>(tileCount,
        topology::detail::TileHasRowsFunctor(), mWordPrefix.data(), upperCounts.data());
    cudaCheckError();
    mUpperOffsets = allocateScratch<uint32_t>(stream, std::size_t(tileCount) + 1, "upper offsets");
    cudaCheck(cudaMemsetAsync(mUpperOffsets.data(), 0, sizeof(uint32_t), stream));
    CALL_CUBS(DeviceScan::InclusiveSum, upperCounts.data(), mUpperOffsets.data() + 1, tileCount);

    // Per-grid counts and bases, and the overflow flag, back to the host
    uint32_t *hostBases = hostTileBases();
    for (uint32_t g = 0; g < gridCount(); ++g) hostBases[g] = data(g)->tileBase;
    hostBases[gridCount()] = tileCount;
    BufT<uint32_t> tileBases = allocateScratch<uint32_t>(stream, gridCount() + 1, "tile bases");
    BufT<uint32_t> counts = allocateScratch<uint32_t>(stream, std::size_t(gridCount()) * Data::CountFieldCount, "node counts");
    cudaCheck(cudaMemcpyAsync(tileBases.data(), hostBases, (gridCount() + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
    util::cuda::lambdaKernel<<<numBlocks(gridCount()), mNumThreads, 0, stream>>>(
        gridCount(), topology::detail::GatherSparseNodeCountsFunctor<BuildT>(), tileBases.data(), counts.data(),
        mUpperOffsets.data(), mWordPrefix.data(), mLeafOffsets.data(), capacity);
    cudaCheckError();
    constexpr std::size_t rowBytes = Data::CountFieldCount * sizeof(uint32_t);
    cudaCheck(cudaMemcpy2DAsync(data(0)->nodeCount, sizeof(Data), counts.data(), rowBytes, rowBytes, gridCount(), cudaMemcpyDeviceToHost, stream));
    cudaCheck(cudaMemcpyAsync(hostRowOverflow(), mRowState.data() + util::morphology::cuda::RowStateOverflow, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
    mStagingDone.record(stream);
}// TopologyBuilder<BuildT, ResourceT>::countNodesSparse

template<typename BuildT, typename ResourceT>
void TopologyBuilder<BuildT, ResourceT>::processLowerRows(cudaStream_t stream)
{
    const uint32_t lowerTotal = totalNodeCount(1);
    mLowerParents = allocateScratch<uint32_t>(stream, lowerTotal, "lower node parents");
    mLeafParents = allocateScratch<uint32_t>(stream, totalNodeCount(0), "leaf node parents");
    if (lowerTotal) {
        using topology::detail::RowWarpsPerBlock, topology::detail::RowThreadsPerBlock;
        topology::detail::processLowerRowsKernel<BuildT>
            <<<unsigned((uint64_t(lowerTotal) + RowWarpsPerBlock - 1) / RowWarpsPerBlock), RowThreadsPerBlock, 0, stream>>>(
            mRowKeys.data(), mLowerMasks.data(), mRowOf.data(), mRowCapacity,
            lowerTotal, mUpperOffsets.data(), mLeafOffsets.data(), deviceData(), gridCount(),
            mLowerParents.data(), mLeafParents.data());
        cudaCheckError();
    }
}// TopologyBuilder<BuildT, ResourceT>::processLowerRows

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

namespace topology::detail {

/// @brief Reads each grid's node counts and node bases off the batch-wide offset scans,
///        at the boundaries of that grid's processed tiles
template <typename BuildT>
struct GatherNodeCountsFunctor
{
    /// @param tileBases gridCount+1 entries; grid g owns processed tiles [tileBases[g], tileBases[g+1])
    /// @param counts    CountFieldCount entries per grid, in the order of the fields they land in:
    ///                  nodeCount[0..2], upperBase, lowerBase, leafBase
    __device__
    void operator()(size_t g, const uint32_t *tileBases, uint32_t *counts,
                    const uint32_t *upperOffsets, const uint32_t *lowerOffsets, const uint32_t *leafOffsets) {
        const size_t t0 = tileBases[g], t1 = tileBases[g + 1];
        constexpr size_t S = Mask<5>::SIZE;
        uint32_t *c = counts + g * TopologyBuilderData<BuildT>::CountFieldCount;
        const uint32_t upperBase = upperOffsets[t0], lowerBase = lowerOffsets[t0 * S], leafBase = leafOffsets[t0 * S];
        c[0] = leafOffsets[t1 * S] - leafBase;
        c[1] = lowerOffsets[t1 * S] - lowerBase;
        c[2] = upperOffsets[t1] - upperBase;
        c[3] = upperBase;
        c[4] = lowerBase;
        c[5] = leafBase;
    }
};

}// namespace topology::detail

template<typename BuildT, typename ResourceT>
void TopologyBuilder<BuildT, ResourceT>::countNodes(cudaStream_t stream)
{
    requireMasks("countNodes");
    const uint32_t processedTileCount = mTileTotal;
    if (processedTileCount == 0) { // Processing empty grid(s); zero nodes at all levels
        for (uint32_t g = 0; g < gridCount(); ++g) {
            Data *d = data(g);
            d->nodeCount[0] = d->nodeCount[1] = d->nodeCount[2] = 0;
            d->upperBase = d->lowerBase = d->leafBase = 0;
        }
        mStagingDone.record(stream);
        return;
    }
    if (mMode == LowerMaskMode::Sparse) return countNodesSparse(stream);

    // Computes prefix sums of (a) non-empty lower nodes, (b) counts of their leaf children,
    // and (c) count of the speculatively updated root tiles that have actually been used.
    // These are used to reconstruct child offsets for the internal nodes of the updated tree,
    // as well as the tile table at the root. The scans run over the whole batch; each grid's
    // counts are the differences at its tile boundaries.
    std::size_t size = std::size_t(processedTileCount)*Mask<5>::SIZE;

    BufT<uint32_t> upperCountsBuffer = allocateScratch<uint32_t>(stream, processedTileCount, "upper counts");
    BufT<uint32_t> lowerCountsBuffer = allocateScratch<uint32_t>(stream, size, "lower counts");
    BufT<uint32_t> leafCountsBuffer = allocateScratch<uint32_t>(stream, size, "leaf counts");

    using CountType = uint32_t (*)[Mask<5>::SIZE];
    auto lowerCounts = reinterpret_cast<CountType>(lowerCountsBuffer.data());
    auto leafCounts = reinterpret_cast<CountType>(leafCountsBuffer.data());

    using Op = util::morphology::cuda::EnumerateNodesFunctor;
    util::cuda::operatorKernel<Op>
        <<<dim3(processedTileCount, Op::SlicesPerUpperNode, 1), Op::MaxThreadsPerBlock, 0, stream>>>
        (deviceUpperMasks(), denseLowerMasks(), lowerCounts, leafCounts);

    mUpperOffsets = allocateScratch<uint32_t>(stream, processedTileCount+1, "upper offsets");
    mLowerOffsets = allocateScratch<uint32_t>(stream, size+1, "lower offsets");
    mLeafOffsets = allocateScratch<uint32_t>(stream, size+1, "leaf offsets");

    cudaCheck(cudaMemsetAsync(mLowerOffsets.data(), 0, sizeof(uint32_t), stream));
    CALL_CUBS(DeviceScan::InclusiveSum,
        lowerCountsBuffer.data(),
        mLowerOffsets.data()+1,
        size);

    cudaCheck(cudaMemsetAsync(mLeafOffsets.data(), 0, sizeof(uint32_t), stream));
    CALL_CUBS(DeviceScan::InclusiveSum,
        leafCountsBuffer.data(),
        mLeafOffsets.data()+1,
        size);

    util::cuda::lambdaKernel<<<numBlocks(processedTileCount), mNumThreads, 0, stream>>>(
        processedTileCount,
        [] __device__(size_t tileID, CountType lowerOffsets, uint32_t* upperCounts)
            { upperCounts[tileID] = (lowerOffsets[tileID+1][0] > lowerOffsets[tileID][0]) ? 1 : 0; },
        denseLowerOffsets(),
        upperCountsBuffer.data());

    cudaCheck(cudaMemsetAsync( mUpperOffsets.data(), 0, sizeof(uint32_t), stream));
    CALL_CUBS(DeviceScan::InclusiveSum,
        upperCountsBuffer.data(),
        mUpperOffsets.data()+1,
        processedTileCount);

    // One gather over the grids and one strided copy back land each grid's counts and bases
    // in their own fields of data(g); nothing else in data(g) is read or written here, so the
    // host struct stays the caller's until getBuffer uploads it. The event marks when the
    // counts are on the host; getBuffer waits on it.
    static_assert(offsetof(Data, leafBase) - offsetof(Data, nodeCount) == (Data::CountFieldCount - 1) * sizeof(uint32_t),
                  "countNodes copies nodeCount[3], upperBase, lowerBase and leafBase as one block; keep them adjacent");
    uint32_t *hostBases = hostTileBases();
    for (uint32_t g = 0; g < gridCount(); ++g) hostBases[g] = data(g)->tileBase;
    hostBases[gridCount()] = processedTileCount;
    BufT<uint32_t> tileBases = allocateScratch<uint32_t>(stream, gridCount() + 1, "tile bases");
    BufT<uint32_t> counts = allocateScratch<uint32_t>(stream, std::size_t(gridCount()) * Data::CountFieldCount, "node counts");
    cudaCheck(cudaMemcpyAsync(tileBases.data(), hostBases, (gridCount() + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
    util::cuda::lambdaKernel<<<numBlocks(gridCount()), mNumThreads, 0, stream>>>(
        gridCount(), topology::detail::GatherNodeCountsFunctor<BuildT>(), tileBases.data(), counts.data(),
        mUpperOffsets.data(), mLowerOffsets.data(), mLeafOffsets.data());
    cudaCheckError();
    constexpr std::size_t rowBytes = Data::CountFieldCount * sizeof(uint32_t);
    cudaCheck(cudaMemcpy2DAsync(data(0)->nodeCount, sizeof(Data), counts.data(), rowBytes, rowBytes, gridCount(), cudaMemcpyDeviceToHost, stream));
    mStagingDone.record(stream);
}// TopologyBuilder<BuildT, ResourceT>::countNodes

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

template <typename BuildT, typename ResourceT>
template <typename BufferT>
BufferT TopologyBuilder<BuildT, ResourceT>::getBuffer(const BufferT &pool, cudaStream_t stream)
{
    // Allocates one device buffer for the destination grids, once the topology/size of every tree is known.
    // Grids are laid out back to back; each grid's offsets below are relative to its own start.
    waitForNodeCounts();
    uint64_t totalSize = 0;
    std::vector<uint64_t> gridOffsets(gridCount());
    for (uint32_t g = 0; g < gridCount(); ++g) {
        Data *d = data(g);
        d->grid  = 0;// grid is always stored at the start of its section
        d->tree  = GridT::memUsage();// grid ends and tree begins
        d->root  = d->tree  + TreeT::memUsage(); // tree ends and root node begins
        d->upper = d->root  + RootT::memUsage(d->nodeCount[2]);// root node ends and upper internal nodes begin
        d->lower = d->upper + UpperT::memUsage()*d->nodeCount[2];// upper internal nodes ends and lower internal nodes begin
        d->leaf  = d->lower + LowerT::memUsage()*d->nodeCount[1];// lower internal nodes ends and leaf nodes begin
        d->size  = d->leaf  + LeafT::DataType::memUsage()*d->nodeCount[0];// leaf nodes end and blind meta data begins
        gridOffsets[g] = totalSize;
        totalSize += d->size;// every node type has NANOVDB_DATA_ALIGNMENT-sized memUsage, so the next grid stays aligned
    }

    auto buffer = nanovdb::cuda::detail::createDeviceStorage<BufferT>(totalSize, &pool, stream); // only allocate buffer on the device
    void *base = nanovdb::cuda::detail::deviceStorageData(buffer);
    if (base == nullptr) throw std::runtime_error("Failed to allocate grid buffer on the device");
    cudaCheck(cudaMemsetAsync(base, 0, totalSize, stream));

    for (uint32_t g = 0; g < gridCount(); ++g) {
        Data *d = data(g);
        d->d_bufferPtr = util::PtrAdd(base, gridOffsets[g]);
        d->d_upperOffsets = mUpperOffsets.data();// batch-wide; never read for a grid without tiles
    }
    uploadData(stream);

    return buffer;
}// TopologyBuilder<BuildT, ResourceT>::getBuffer

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

namespace topology::detail {

template <typename BuildT>
struct BuildGridTreeRootFunctor
{
    __device__
    void operator()(size_t g, TopologyBuilderData<BuildT> *d_data) {
        const auto &d = d_data[g];

        // process Root
        auto &root = d.getRoot();
        root.mTableSize = d.nodeCount[2];
        root.mBackground = NanoRoot<BuildT>::ValueType(0);// background_value
        root.mMinimum = root.mMaximum = NanoRoot<BuildT>::ValueType(0);
        root.mAverage = root.mStdDevi = NanoRoot<BuildT>::FloatType(0);
        root.mBBox = CoordBBox(); // To be further updated after the leaf-level voxel update

        // process Tree
        auto &tree = d.getTree();
        tree.setRoot(&root);
        if (d.nodeCount[2]) {
            tree.setFirstNode(&d.getUpper(0));
            tree.setFirstNode(&d.getLower(0));
            tree.setFirstNode(&d.getLeaf(0));
        }
        else {
            tree.template setFirstNode<NanoUpper<BuildT>>(nullptr);
            tree.template setFirstNode<NanoLower<BuildT>>(nullptr);
            tree.template setFirstNode<NanoLeaf<BuildT>>(nullptr);
        }
        tree.mNodeCount[2] = d.nodeCount[2];
        tree.mNodeCount[1] = d.nodeCount[1];
        tree.mNodeCount[0] = d.nodeCount[0];
        tree.mVoxelCount = 0; // Actual voxel count (for non-empty grids) will only be known
                              // once leaf masks have been processed
        tree.mTileCount[2] = tree.mTileCount[1] =  tree.mTileCount[0] = 0;

        // process Grid
        // The GridData header has already been copied from the input;
        // reset what is necessary, and assert that others are at the expected values
        auto &grid = d.getGrid();

#ifdef NANOVDB_USE_NEW_MAGIC_NUMBERS
        NANOVDB_ASSERT(grid.mMagic == NANOVDB_MAGIC_GRID);
#else
        NANOVDB_ASSERT(grid.mMagic == NANOVDB_MAGIC_NUMB);
#endif
        grid.mChecksum.disable(); // all 64 bits ON means checksum is disabled
        NANOVDB_ASSERT(grid.mVersion == Version());
        NANOVDB_ASSERT(grid.mFlags.isMaskOn(GridFlags::IsBreadthFirst));
        grid.mFlags.initMask({GridFlags::IsBreadthFirst}); // expected flags (HasBBox will be set later if grid is non-empty)
        grid.mGridIndex = d.gridIndex; // Possibly overwriting input; the returned grid takes its place in the batch
        grid.mGridCount = d.gridCount;
        grid.mGridSize = d.size;
        // grid.mGridName expected to have been copied verbatim from input
        // grid.mMap expected to have been copied verbatim from input
        grid.mWorldBBox = Vec3dBBox();// invalid bbox
        grid.mVoxelSize = grid.mMap.getVoxelSize();
        NANOVDB_ASSERT(grid.mGridClass == GridClass::IndexGrid);
        NANOVDB_ASSERT(grid.mGridType == toGridType<BuildT>());
        grid.mBlindMetadataOffset = d.size; // i.e. no blind data, even if the input grid had any
        grid.mBlindMetadataCount = 0u; // i.e. no blind data
        NANOVDB_ASSERT(grid.mData0 == 0u); // zero padding
        grid.mData1 = 1u; // This will be updated (unless this is an empty grid) after voxels have been processed
#ifdef NANOVDB_USE_NEW_MAGIC_NUMBERS
        NANOVDB_ASSERT(grid.mData2 == 0u);
#else
        NANOVDB_ASSERT(grid.mData2 == NANOVDB_MAGIC_GRID);
#endif
    }
};

}// namespace topology::detail

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

namespace topology::detail {

/// @brief Variant of BuildGridTreeRootFunctor for grids constructed from scratch
///        (i.e. with no source grid to copy metadata from). Sets all GridData fields
///        explicitly rather than asserting they were pre-initialized.
template <typename BuildT>
struct InitGridTreeRootFunctor
{
    Map map; // transform to embed in the output grid

    __device__
    void operator()(size_t g, TopologyBuilderData<BuildT> *d_data) {
        const auto &d = d_data[g];

        // process Root (identical to BuildGridTreeRootFunctor)
        auto &root = d.getRoot();
        root.mTableSize = d.nodeCount[2];
        root.mBackground = NanoRoot<BuildT>::ValueType(0);
        root.mMinimum = root.mMaximum = NanoRoot<BuildT>::ValueType(0);
        root.mAverage = root.mStdDevi = NanoRoot<BuildT>::FloatType(0);
        root.mBBox = CoordBBox();

        // process Tree (identical to BuildGridTreeRootFunctor)
        auto &tree = d.getTree();
        tree.setRoot(&root);
        if (d.nodeCount[2]) {
            tree.setFirstNode(&d.getUpper(0));
            tree.setFirstNode(&d.getLower(0));
            tree.setFirstNode(&d.getLeaf(0));
        } else {
            tree.template setFirstNode<NanoUpper<BuildT>>(nullptr);
            tree.template setFirstNode<NanoLower<BuildT>>(nullptr);
            tree.template setFirstNode<NanoLeaf<BuildT>>(nullptr);
        }
        tree.mNodeCount[2] = d.nodeCount[2];
        tree.mNodeCount[1] = d.nodeCount[1];
        tree.mNodeCount[0] = d.nodeCount[0];
        tree.mVoxelCount = 0;
        tree.mTileCount[2] = tree.mTileCount[1] = tree.mTileCount[0] = 0;

        // process Grid — set all fields explicitly (no source grid to copy from)
        auto &grid = d.getGrid();
#ifdef NANOVDB_USE_NEW_MAGIC_NUMBERS
        grid.mMagic = NANOVDB_MAGIC_GRID;
#else
        grid.mMagic = NANOVDB_MAGIC_NUMB;
#endif
        grid.mChecksum.disable();
        grid.mVersion = Version();
        grid.mFlags.initMask({GridFlags::IsBreadthFirst});
        grid.mGridIndex = d.gridIndex;
        grid.mGridCount = d.gridCount;
        grid.mGridSize = d.size;
        // grid.mGridName is left zeroed; caller copies name via cudaMemcpyAsync
        grid.mMap = map;
        grid.mWorldBBox = Vec3dBBox();
        grid.mVoxelSize = map.getVoxelSize();
        grid.mGridClass = GridClass::IndexGrid;
        grid.mGridType = toGridType<BuildT>();
        grid.mBlindMetadataOffset = d.size;
        grid.mBlindMetadataCount = 0u;
        grid.mData0 = 0u;
        grid.mData1 = 1u;
#ifdef NANOVDB_USE_NEW_MAGIC_NUMBERS
        grid.mData2 = 0u;
#else
        grid.mData2 = NANOVDB_MAGIC_GRID;
#endif
    }
};

}// namespace topology::detail

template<typename BuildT, typename ResourceT>
inline void TopologyBuilder<BuildT, ResourceT>::processGridTreeRoot(cudaStream_t stream)
{
    util::cuda::lambdaKernel<<<numBlocks(gridCount()), mNumThreads, 0, stream>>>(
        gridCount(), topology::detail::BuildGridTreeRootFunctor<BuildT>(), deviceData());
    cudaCheckError();
}// TopologyBuilder<BuildT, ResourceT>::processGridTreeRoot

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

namespace topology::detail {

template <typename BuildT>
struct BuildUpperNodesFunctor
{
    __device__
    void operator()(size_t processedTileID, TopologyBuilderData<BuildT> *d_data, uint32_t gridCount,
                    void *d_processedRoots) {
        const auto &d = d_data[gridOfIndex(d_data, gridCount, uint32_t(processedTileID), &TopologyBuilderData<BuildT>::tileBase)];
        uint32_t tileID = d.d_upperOffsets[processedTileID];
        if (tileID != d.d_upperOffsets[processedTileID+1]) // if the offsets are the same, this was a speculatively introduced tile which was not necessary
        {
            tileID -= d.upperBase;// this grid's own upper node index
            auto &root  = d.getRoot();
            auto &dstUpper = d.getUpper(tileID);
            auto *processedRoot = util::PtrAdd<NanoRoot<BuildT>>(d_processedRoots, d.processedRootOffset);
            auto &processedTile = *processedRoot->tile(processedTileID - d.tileBase);
            root.tile(tileID)->setChild( processedTile.origin(), &dstUpper, &root );
            dstUpper.mBBox = CoordBBox(); // To be further updated after the operation has been applied at leaf-level
            // TODO: Is this accurate? Any other flags that should be set?
            dstUpper.mFlags = (uint64_t)GridFlags::HasBBox;
        }
    }
};

}// namespace topology::detail

template<typename BuildT, typename ResourceT>
inline void TopologyBuilder<BuildT, ResourceT>::processUpperNodes(cudaStream_t stream)
{
    // Connect all newly allocated upper nodes to their respective tiles
    // Also fill in any necessary part of the preamble (in InternalData) of upper nodes
    const uint32_t processedTileCount = mTileTotal;

    if (processedTileCount) { // Unless output grid is empty
        util::cuda::lambdaKernel<<<numBlocks(processedTileCount), mNumThreads, 0, stream>>>(
            processedTileCount, topology::detail::BuildUpperNodesFunctor<BuildT>(), deviceData(), gridCount(),
            static_cast<void*>(mDeviceRoot.data()));
        cudaCheckError();
    }
}// TopologyBuilder<BuildT, ResourceT>::processUpperNodes

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

template<typename BuildT, typename ResourceT>
inline void TopologyBuilder<BuildT, ResourceT>::processLowerNodes(cudaStream_t stream)
{
    // Fill out the contents of all newly allocated lower nodes (from the dense mask arrays, or the sparse rows via processLowerRows)
    // Also fill in the preamble (most of LeafData) for their leaf children
    const uint32_t processedTileCount = mTileTotal;

    if (processedTileCount && mMode == LowerMaskMode::Sparse) {
        processLowerRows(stream);
    } else if (processedTileCount) { // Unless output grid is empty
        std::size_t lowerCount = totalNodeCount(1);
        mLowerParents = allocateScratch<uint32_t>(stream, lowerCount, "lower node parents");
        std::size_t leafCount = totalNodeCount(0);
        mLeafParents = allocateScratch<uint32_t>(stream, leafCount, "leaf node parents");

        using Op = util::morphology::cuda::ProcessLowerNodesFunctor<BuildT>;
        util::cuda::operatorKernel<Op>
            <<<dim3(processedTileCount, Op::SlicesPerUpperNode, 1), Op::MaxThreadsPerBlock, 0, stream>>>(
                deviceUpperMasks(),
                denseLowerMasks(),
                mUpperOffsets.data(),
                denseLowerOffsets(),
                denseLeafOffsets(),
                deviceData(),
                gridCount(),
                mLowerParents.data(),
                mLeafParents.data()
            );
        cudaCheckError();
    }

    mRootBytes = 0;// the processed roots are released; the pinned block itself stays for reuse
    mRootsUploaded = false;
    mDeviceRoot.destroy(stream);
    releaseMasks(stream);
    mMode = LowerMaskMode::None;
    mLowerOffsets.destroy(stream);
    mLeafOffsets.destroy(stream);
}// TopologyBuilder<BuildT, ResourceT>::processLowerNodes

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

namespace topology::detail {

template <typename BuildT>
struct UpdateLeafVoxelCountsAndPrefixSumFunctor
{
    __device__
    void operator()(size_t leafID, TopologyBuilderData<BuildT> *d_data, uint32_t gridCount, uint64_t *d_voxelCounts) {
        const auto &d = d_data[gridOfIndex(d_data, gridCount, uint32_t(leafID), &TopologyBuilderData<BuildT>::leafBase)];
        auto &leaf = d.getLeaf(uint32_t(leafID) - d.leafBase);
        const uint64_t *w = leaf.mValueMask.words();
        uint64_t prefixSum = 0, sum = util::countOn(*w++);
        prefixSum = sum;
        for (int n = 9; n < 55; n += 9) {// n=i*9 where i=1,2,..6
            sum += util::countOn(*w++);
            prefixSum |= sum << n; }// each pre-fixed sum is encoded in 9 bits
        sum += util::countOn(*w);
        d_voxelCounts[leafID] = sum;
        leaf.mPrefixSum = prefixSum; }
};

template <typename BuildT>
struct UpdateLeafVoxelOffsetsFunctor
{
    __device__
    void operator()(size_t leafID, TopologyBuilderData<BuildT> *d_data, uint32_t gridCount, uint64_t *d_voxelOffsets) {
        const auto &d = d_data[gridOfIndex(d_data, gridCount, uint32_t(leafID), &TopologyBuilderData<BuildT>::leafBase)];
        auto &leaf = d.getLeaf(uint32_t(leafID) - d.leafBase);
        leaf.mOffset = d_voxelOffsets[leafID] - d_voxelOffsets[d.leafBase] + 1; }// offsets restart at 1 in every grid
};

}// namespace topology::detail

template<typename BuildT, typename ResourceT>
inline void TopologyBuilder<BuildT, ResourceT>::processLeafOffsets(cudaStream_t stream)
{
    std::size_t leafCount = totalNodeCount(0);
    if (leafCount) { // Unless output grid is empty
        mVoxelOffsets = allocateScratch<uint64_t>(stream, leafCount+1, "voxel offsets");
        cudaCheck(cudaMemsetAsync(mVoxelOffsets.data(), 0, sizeof(uint64_t), stream));
        util::cuda::lambdaKernel<<<numBlocks(leafCount), mNumThreads, 0, stream>>>(
            leafCount, topology::detail::UpdateLeafVoxelCountsAndPrefixSumFunctor<BuildT>(), deviceData(), gridCount(), mVoxelOffsets.data()+1);
        CALL_CUBS(DeviceScan::InclusiveSum,
            mVoxelOffsets.data()+1,
            mVoxelOffsets.data()+1,
            leafCount);
        util::cuda::lambdaKernel<<<numBlocks(leafCount), mNumThreads, 0, stream>>>(
            leafCount, topology::detail::UpdateLeafVoxelOffsetsFunctor<BuildT>(), deviceData(), gridCount(), mVoxelOffsets.data());
    }
}// TopologyBuilder<BuildT, ResourceT>::processLeafOffsets

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

// Undefine utility macro for cub functions
#ifdef CALL_CUBS
#undef CALL_CUBS
#endif

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

namespace topology::detail {

template <typename BuildT>
struct UpdateAndPropagateLeafBBoxFunctor
{
    __device__
    void operator()(size_t tid, TopologyBuilderData<BuildT> *d_data, uint32_t gridCount, const uint32_t* leafParents) {
        const auto &d = d_data[gridOfIndex(d_data, gridCount, uint32_t(tid), &TopologyBuilderData<BuildT>::leafBase)];
        auto &lower = d.getLower(leafParents[tid]);// parents are stored as the grid's own node indices
        auto &leaf = d.getLeaf(uint32_t(tid) - d.leafBase);
        leaf.updateBBox();
        lower.mBBox.expandAtomic(leaf.bbox());
    }
};

template <typename BuildT>
struct PropagateLowerBBoxFunctor
{
    __device__
    void operator()(size_t tid, TopologyBuilderData<BuildT> *d_data, uint32_t gridCount, const uint32_t* lowerParents) {
        const auto &d = d_data[gridOfIndex(d_data, gridCount, uint32_t(tid), &TopologyBuilderData<BuildT>::lowerBase)];
        auto &upper = d.getUpper(lowerParents[tid]);
        auto &lower = d.getLower(uint32_t(tid) - d.lowerBase);
        upper.mBBox.expandAtomic(lower.bbox()); }
};

template <typename BuildT>
struct PropagateUpperBBoxFunctor
{
    __device__
    void operator()(size_t tid, TopologyBuilderData<BuildT> *d_data, uint32_t gridCount) {
        const auto &d = d_data[gridOfIndex(d_data, gridCount, uint32_t(tid), &TopologyBuilderData<BuildT>::upperBase)];
        d.getRoot().mBBox.expandAtomic(d.getUpper(uint32_t(tid) - d.upperBase).bbox());
    }
};

template <typename BuildT>
struct UpdateRootWorldBBoxFunctor
{
    __device__
    void operator()(size_t g, TopologyBuilderData<BuildT> *d_data) {
        const auto &d = d_data[g];
        if (d.nodeCount[0] == 0) return; // empty grid; retain empty bounding box
        // TODO: check that the correct semantics are followed in this transformation
        auto BBox = d.getRoot().mBBox;
        BBox.max() += 1;
        d.getGrid().mFlags.setMaskOn(GridFlags::HasBBox);
        d.getGrid().mWorldBBox = BBox.transform(d.getGrid().data()->mMap);
    }
};

}// namespace topology::detail

template<typename BuildT, typename ResourceT>
inline void TopologyBuilder<BuildT, ResourceT>::processBBox(cudaStream_t stream)
{
    const uint32_t leafCount = totalNodeCount(0);
    if (leafCount == 0) return; // Output grid(s) empty; retain empty bounding boxes

    // TODO: Do we need a special case when flags indicates no bounding box?

    // update and propagate bbox from leaf -> lower/parent nodes
    util::cuda::lambdaKernel<<<numBlocks(leafCount), mNumThreads, 0, stream>>>(
        leafCount, topology::detail::UpdateAndPropagateLeafBBoxFunctor<BuildT>(), deviceData(), gridCount(), mLeafParents.data());
    mLeafParents.destroy(stream);
    cudaCheckError();

    // propagate bbox from lower -> upper/parent node
    const uint32_t lowerCount = totalNodeCount(1);
    util::cuda::lambdaKernel<<<numBlocks(lowerCount), mNumThreads, 0, stream>>>(
        lowerCount, topology::detail::PropagateLowerBBoxFunctor<BuildT>(), deviceData(), gridCount(), mLowerParents.data());
    mLowerParents.destroy(stream);
    cudaCheckError();

    // propagate bbox from upper -> root/parent node
    const uint32_t upperCount = totalNodeCount(2);
    util::cuda::lambdaKernel<<<numBlocks(upperCount), mNumThreads, 0, stream>>>(
        upperCount, topology::detail::PropagateUpperBBoxFunctor<BuildT>(), deviceData(), gridCount());
    cudaCheckError();

    // update the world-bbox in the root node of every grid
    util::cuda::lambdaKernel<<<numBlocks(gridCount()), mNumThreads, 0, stream>>>(
        gridCount(), topology::detail::UpdateRootWorldBBoxFunctor<BuildT>(), deviceData());
    cudaCheckError();
}// TopologyBuilder<BuildT, ResourceT>::processBBox

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

namespace topology::detail {

template <typename BuildT>
struct PostProcessGridTreeFunctor
{
    __device__
    void operator()(size_t g, TopologyBuilderData<BuildT> *d_data, uint64_t* d_voxelOffsets) {
        const auto &d = d_data[g];
        if (d.nodeCount[0] == 0) return; // empty grid; the default values are correct
        auto& grid = d.getGrid();
        auto& tree = grid.tree();
        tree.mVoxelCount = d_voxelOffsets[d.leafBase + d.nodeCount[0]] - d_voxelOffsets[d.leafBase];
        grid.mData1 = tree.mVoxelCount+1;
    }
};

}// namespace topology::detail

template<typename BuildT, typename ResourceT>
inline void TopologyBuilder<BuildT, ResourceT>::postProcessGridTree(cudaStream_t stream)
{
    // Finish updates to GridData/TreeData and (optionally) update checksums
    if (totalNodeCount(0)) // if every grid is empty, the default values are correct
        util::cuda::lambdaKernel<<<numBlocks(gridCount()), mNumThreads, 0, stream>>>(
            gridCount(), topology::detail::PostProcessGridTreeFunctor<BuildT>(), deviceData(), mVoxelOffsets.data());
    cudaCheckError();
    mVoxelOffsets.destroy(stream);

    // The same checksums tools::cuda::updateChecksum computes, from one lookup table for the
    // whole batch. Each grid's size is known on the host, so no header is read back.
    if (mChecksum == CheckMode::Disable) return;
    auto d_lut = util::cuda::createCrc32Lut(0, stream);
    for (uint32_t g = 0; g < gridCount(); ++g) {
        auto *d_grid = (uint8_t*)data(g)->d_bufferPtr;
        tools::cuda::crc32Head((GridData*)d_grid, d_lut.get(), (uint32_t*)d_grid + 2, stream);
        if (mChecksum != CheckMode::Half)
            util::cuda::blockedCRC32(d_grid + sizeof(GridData) + sizeof(TreeData), d_grid + data(g)->size, d_lut.get(), (uint32_t*)d_grid + 3, stream);
    }
}// TopologyBuilder<BuildT, ResourceT>::postProcessGridTree

//-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

}// namespace tools::cuda

}// namespace nanovdb

#endif // NANOVDB_TOOLS_CUDA_TOPOLOGYBUILDER_CUH_HAS_BEEN_INCLUDED
