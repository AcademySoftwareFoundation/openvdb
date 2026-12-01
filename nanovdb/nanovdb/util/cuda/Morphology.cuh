// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

/*!
    \file Morphology.cuh

    \author Efty Sifakis

    \date March 17, 2025

    \brief Implements various stages of morphology dilation operators
*/

#include <cub/cub.cuh>
#include <cstddef> // for std::size_t

#include <nanovdb/util/MorphologyHelpers.h>
#include <nanovdb/util/cuda/LowerMasks.cuh>

#ifndef NANOVDB_UTIL_MORPHOLOGY_CUDA_MORPHOLOGY_CUH_HAS_BEEN_INCLUDED
#define NANOVDB_UTIL_MORPHOLOGY_CUDA_MORPHOLOGY_CUH_HAS_BEEN_INCLUDED

namespace nanovdb::util {

namespace morphology {

namespace cuda {

/// @brief Finds the grid that owns batch-wide index @a index, given the per-grid base
///        offsets at member @a base of @a d_data (tools::cuda::TopologyBuilderData). Returns
///        the last grid whose base does not exceed the index; empty grids share their
///        successor's base and are skipped that way.
template <typename DataT>
__device__ inline uint32_t gridOfIndex(const DataT *d_data, uint32_t gridCount, uint32_t index, uint32_t DataT::*base)
{
    uint32_t lo = 0, hi = gridCount;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (d_data[mid].*base <= index) lo = mid + 1; else hi = mid;
    }
    return lo - 1;
}

/// @brief Marks the leaf at @a origin as a child of its lower node, and that lower node as a
///        child of its upper node, in the masks of the tile of @a root that holds @a origin.
///        Both writes are atomic. The tile must exist: a missing tile is a caller bug, which
///        only debug builds catch. (Refine and prune instead skip targets that may legitimately
///        be absent.)
template <typename BuildT, typename LowerMasksT>
__device__ inline void markLeafInMasks(const NanoRoot<BuildT> *root, Mask<5> *upperMasks, LowerMasksT lowerMasks, const Coord &origin)
{
    static_assert(isLowerMasksView<LowerMasksT>, "LowerMasksT must be a view from nanovdb/util/cuda/LowerMasks.cuh");
    const auto *tile = root->probeTile(origin);
    NANOVDB_ASSERT(tile);
    const uint64_t tileIndex = util::PtrDiff(tile, root->tile(0)) / sizeof(typename NanoRoot<BuildT>::Tile);
    const uint32_t upperChildIndex = NanoUpper<BuildT>::CoordToOffset(origin);
    upperMasks[tileIndex].setOnAtomic(upperChildIndex);
    lowerMasks.setOnAtomic(tileIndex, upperChildIndex, NanoLower<BuildT>::CoordToOffset(origin));
}

/// @brief Atomically ORs @a bits into the value mask of the leaf of @a dstGrid at @a origin.
///        The leaf must exist: a missing leaf is a caller bug, which only debug builds catch.
template <typename BuildT>
__device__ inline void orIntoLeafMask(NanoGrid<BuildT> *dstGrid, const Coord &origin, const Mask<3> &bits)
{
    const auto *dstLeaf = dstGrid->tree().root().probeLeaf(origin);
    NANOVDB_ASSERT(dstLeaf);
    auto &dstMask = const_cast<Mask<3>&>(dstLeaf->valueMask());
    for (uint32_t w = 0; w < Mask<3>::WORD_COUNT; ++w)
        if (const uint64_t word = bits.words()[w]) util::atomicOr(&dstMask.words()[w], word);
}

/// @brief Origin of target leaf @a leafOffset (see DilationBox) of the leaf at @a origin
template <typename BuildT>
__device__ inline Coord boxDilationTarget(const Coord &origin, const Coord &leafOffset)
{
    constexpr int dim = int(NanoLeaf<BuildT>::DIM);
    static_assert(dim == DilationBox::LeafDim, "DilationBox numbers targets in leaf-node widths");

    // In 64 bits: dim * leafOffset can overflow int32 even when the target origin fits
    const auto target = [&](int a) { return Coord::ValueType(int64_t(origin[a]) + int64_t(dim) * leafOffset[a]); };
    return Coord(target(0), target(1), target(2));
}

template<class BuildT, tools::morphology::NearestNeighbors nnType>
struct DilateInternalNodesFunctor
{
    // Intended to be called via nanovdb::util::cuda::operatorKernel
    static constexpr int MaxThreadsPerBlock = 128;
    static constexpr int MinBlocksPerMultiprocessor = 1;
    static constexpr int WarpsPerBlock = MaxThreadsPerBlock >> 5;
    static constexpr int SlicesPerLowerNode = 8;
    static constexpr int LeafNodesPerSlice = 4096 / SlicesPerLowerNode;

    [[deprecated("Pass a lower-mask view from nanovdb/util/cuda/LowerMasks.cuh")]]
    void __device__
    operator()(
        const NanoGrid<BuildT> *srcGrid,
        const NanoRoot<BuildT> *dilatedRoot,
        Mask<5> *upperMasks,
        Mask<4> (*lowerMasks)[Mask<5>::SIZE])
    {
        (*this)(srcGrid, dilatedRoot, upperMasks, DenseLowerMasks(lowerMasks));
    }

    template <typename LowerMasksT>
    void __device__
    operator()(
        const NanoGrid<BuildT> *srcGrid,
        const NanoRoot<BuildT> *dilatedRoot,
        Mask<5> *upperMasks,
        LowerMasksT lowerMasks)
    {
        static_assert(isLowerMasksView<LowerMasksT>, "LowerMasksT must be a view from nanovdb/util/cuda/LowerMasks.cuh");
        int tID = threadIdx.x;
        int lowerID = blockIdx.x;
        int sliceID = blockIdx.y;
        int threadInWarpID = threadIdx.x & 0x1f;
        int warpID = threadIdx.x >> 5;


        using LowerMaskT = Mask<4>;
        using LowerMaskStencilT = LowerMaskT (&)[3][3][3];
        __shared__ uint64_t sOffsetMasksRaw[LowerMaskT::WORD_COUNT*27];
        __shared__ uint64_t sNeighborMasksRaw[LowerMaskT::WORD_COUNT*27];
        auto sOffsetMasks = reinterpret_cast<LowerMaskStencilT>(sOffsetMasksRaw[0]);
        auto sNeighborMasks = reinterpret_cast<LowerMaskStencilT>(sNeighborMasksRaw[0]);

        using WarpReduce = cub::WarpReduce<uint32_t>;
        __shared__ typename WarpReduce::TempStorage temp_storage[WarpsPerBlock];

        // TODO: Use all available threads
        if (tID < LowerMaskT::WORD_COUNT)
            for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
            for (int k = 0; k < 3; k++) {
                const_cast<uint64_t*>(sOffsetMasks[i][j][k].words())[tID] = 0;
                const_cast<uint64_t*>(sNeighborMasks[i][j][k].words())[tID] = 0; }
        __syncthreads();

        const auto& srcTree = srcGrid->tree();
        const auto& lower = srcTree.template getFirstNode<1>()[lowerID];
        auto& valueMask = const_cast<LowerMaskT&>(lower.valueMask());

        for ( std::size_t jj = sliceID*LeafNodesPerSlice; jj < (sliceID+1)*LeafNodesPerSlice; jj += MaxThreadsPerBlock ) {

            // Compute the mask of affected lower nodes in packed uint32_t format
            uint32_t neighborMask = 0;
            if ( lower.childMask().isOn(jj+tID) ) {
                auto& leaf = *lower.data()->getChild(jj+tID);
                neighborMask = neighborMaskStencil<nnType>(leaf.valueMask()); }

            // Combine information from LeafNodes processed into an offset mask
            for (int bit = 0; bit < 27; bit++) {
                uint32_t mask = (neighborMask & (1u << bit)) ? (1u << threadInWarpID) : 0;
                mask = WarpReduce(temp_storage[warpID]).Sum( mask ); // Really a bitwise or, but since the inputs
                                                                     // have disjoint bits set, a sum is equivalent
                auto warpMaskPtr = reinterpret_cast<uint32_t*>(sOffsetMasks[0][0][bit].words()) + (jj >> 5);
                // Do we need to guard this ??
                if (threadInWarpID == 0)
                    warpMaskPtr[warpID] = mask;
                __syncthreads(); }
        }

        // Compute neighbor masks from offset masks
        // This version is optimized for 128 threads (and requires at least that many)
        if (warpID == 0) {
            // Contribution to mask of own lower node
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (1,1,1)
            MaskShift<  1,  1,  1>( sOffsetMasks[0][0][0], sNeighborMasks[1][1][1] );
            MaskShift<  1,  1,  0>( sOffsetMasks[0][0][1], sNeighborMasks[1][1][1] );
            MaskShift<  1,  1, -1>( sOffsetMasks[0][0][2], sNeighborMasks[1][1][1] );
            MaskShift<  1,  0,  1>( sOffsetMasks[0][1][0], sNeighborMasks[1][1][1] );
            MaskShift<  1,  0,  0>( sOffsetMasks[0][1][1], sNeighborMasks[1][1][1] );
            MaskShift<  1,  0, -1>( sOffsetMasks[0][1][2], sNeighborMasks[1][1][1] );
            MaskShift<  1, -1,  1>( sOffsetMasks[0][2][0], sNeighborMasks[1][1][1] );
            MaskShift<  1, -1,  0>( sOffsetMasks[0][2][1], sNeighborMasks[1][1][1] );
            MaskShift<  1, -1, -1>( sOffsetMasks[0][2][2], sNeighborMasks[1][1][1] );
            MaskShift<  0,  1,  1>( sOffsetMasks[1][0][0], sNeighborMasks[1][1][1] );
            MaskShift<  0,  1,  0>( sOffsetMasks[1][0][1], sNeighborMasks[1][1][1] );
            MaskShift<  0,  1, -1>( sOffsetMasks[1][0][2], sNeighborMasks[1][1][1] );
            MaskShift<  0,  0,  1>( sOffsetMasks[1][1][0], sNeighborMasks[1][1][1] );
            MaskShift<  0,  0,  0>( sOffsetMasks[1][1][1], sNeighborMasks[1][1][1] );
            MaskShift<  0,  0, -1>( sOffsetMasks[1][1][2], sNeighborMasks[1][1][1] );
            MaskShift<  0, -1,  1>( sOffsetMasks[1][2][0], sNeighborMasks[1][1][1] );
            MaskShift<  0, -1,  0>( sOffsetMasks[1][2][1], sNeighborMasks[1][1][1] );
            MaskShift<  0, -1, -1>( sOffsetMasks[1][2][2], sNeighborMasks[1][1][1] );
            MaskShift< -1,  1,  1>( sOffsetMasks[2][0][0], sNeighborMasks[1][1][1] );
            MaskShift< -1,  1,  0>( sOffsetMasks[2][0][1], sNeighborMasks[1][1][1] );
            MaskShift< -1,  1, -1>( sOffsetMasks[2][0][2], sNeighborMasks[1][1][1] );
            MaskShift< -1,  0,  1>( sOffsetMasks[2][1][0], sNeighborMasks[1][1][1] );
            MaskShift< -1,  0,  0>( sOffsetMasks[2][1][1], sNeighborMasks[1][1][1] );
            MaskShift< -1,  0, -1>( sOffsetMasks[2][1][2], sNeighborMasks[1][1][1] );
            MaskShift< -1, -1,  1>( sOffsetMasks[2][2][0], sNeighborMasks[1][1][1] );
            MaskShift< -1, -1,  0>( sOffsetMasks[2][2][1], sNeighborMasks[1][1][1] );
            MaskShift< -1, -1, -1>( sOffsetMasks[2][2][2], sNeighborMasks[1][1][1] );
            // Contribution to mask of lower node at offset (-1,-1,-1)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (-15,-15,-15)
            MaskShift<-15,-15,-15>( sOffsetMasks[0][0][0], sNeighborMasks[0][0][0] );
            // Contribution to mask of lower node at offset (-1,-1,1)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (-15,-15,17)
            MaskShift<-15,-15, 15>( sOffsetMasks[0][0][2], sNeighborMasks[0][0][2] );
            // Contribution to mask of lower node at offset (-1,1,-1)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (-15,17,-15)
            MaskShift<-15, 15,-15>( sOffsetMasks[0][2][0], sNeighborMasks[0][2][0] );
            // Contribution to mask of lower node at offset (-1,1,1)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (-15,17,17)
            MaskShift<-15, 15, 15>( sOffsetMasks[0][2][2], sNeighborMasks[0][2][2] );
            // Contribution to mask of lower node at offset (1,-1,-1)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (17,-15,-15)
            MaskShift< 15,-15,-15>( sOffsetMasks[2][0][0], sNeighborMasks[2][0][0] );
        }

        if (warpID == 1) {
            // Contribution to mask of lower node at offset (0,0,-1)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (1,1,-15)
            MaskShift<  1,  1,-15>( sOffsetMasks[0][0][0], sNeighborMasks[1][1][0] );
            MaskShift<  1,  0,-15>( sOffsetMasks[0][1][0], sNeighborMasks[1][1][0] );
            MaskShift<  1, -1,-15>( sOffsetMasks[0][2][0], sNeighborMasks[1][1][0] );
            MaskShift<  0,  1,-15>( sOffsetMasks[1][0][0], sNeighborMasks[1][1][0] );
            MaskShift<  0,  0,-15>( sOffsetMasks[1][1][0], sNeighborMasks[1][1][0] );
            MaskShift<  0, -1,-15>( sOffsetMasks[1][2][0], sNeighborMasks[1][1][0] );
            MaskShift< -1,  1,-15>( sOffsetMasks[2][0][0], sNeighborMasks[1][1][0] );
            MaskShift< -1,  0,-15>( sOffsetMasks[2][1][0], sNeighborMasks[1][1][0] );
            MaskShift< -1, -1,-15>( sOffsetMasks[2][2][0], sNeighborMasks[1][1][0] );
            // Contribution to mask of lower node at offset (0,0,1)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (1,1,17)
            MaskShift<  1,  1, 15>( sOffsetMasks[0][0][2], sNeighborMasks[1][1][2] );
            MaskShift<  1,  0, 15>( sOffsetMasks[0][1][2], sNeighborMasks[1][1][2] );
            MaskShift<  1, -1, 15>( sOffsetMasks[0][2][2], sNeighborMasks[1][1][2] );
            MaskShift<  0,  1, 15>( sOffsetMasks[1][0][2], sNeighborMasks[1][1][2] );
            MaskShift<  0,  0, 15>( sOffsetMasks[1][1][2], sNeighborMasks[1][1][2] );
            MaskShift<  0, -1, 15>( sOffsetMasks[1][2][2], sNeighborMasks[1][1][2] );
            MaskShift< -1,  1, 15>( sOffsetMasks[2][0][2], sNeighborMasks[1][1][2] );
            MaskShift< -1,  0, 15>( sOffsetMasks[2][1][2], sNeighborMasks[1][1][2] );
            MaskShift< -1, -1, 15>( sOffsetMasks[2][2][2], sNeighborMasks[1][1][2] );
            // Contribution to mask of lower node at offset (-1,-1,0)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (-15,-15,1)
            MaskShift<-15,-15,  1>( sOffsetMasks[0][0][0], sNeighborMasks[0][0][1] );
            MaskShift<-15,-15,  0>( sOffsetMasks[0][0][1], sNeighborMasks[0][0][1] );
            MaskShift<-15,-15, -1>( sOffsetMasks[0][0][2], sNeighborMasks[0][0][1] );
            // Contribution to mask of lower node at offset (-1,1,0)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (-15,17,1)
            MaskShift<-15, 15,  1>( sOffsetMasks[0][2][0], sNeighborMasks[0][2][1] );
            MaskShift<-15, 15,  0>( sOffsetMasks[0][2][1], sNeighborMasks[0][2][1] );
            MaskShift<-15, 15, -1>( sOffsetMasks[0][2][2], sNeighborMasks[0][2][1] );
            // Contribution to mask of lower node at offset (1,-1,0)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (17,-15,1)
            MaskShift< 15,-15,  1>( sOffsetMasks[2][0][0], sNeighborMasks[2][0][1] );
            MaskShift< 15,-15,  0>( sOffsetMasks[2][0][1], sNeighborMasks[2][0][1] );
            MaskShift< 15,-15, -1>( sOffsetMasks[2][0][2], sNeighborMasks[2][0][1] );
            // Contribution to mask of lower node at offset (1,1,0)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (17,17,1)
            MaskShift< 15, 15,  1>( sOffsetMasks[2][2][0], sNeighborMasks[2][2][1] );
            MaskShift< 15, 15,  0>( sOffsetMasks[2][2][1], sNeighborMasks[2][2][1] );
            MaskShift< 15, 15, -1>( sOffsetMasks[2][2][2], sNeighborMasks[2][2][1] );
            // Contribution to mask of lower node at offset (1,-1,1)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (17,-15,17)
            MaskShift< 15,-15, 15>( sOffsetMasks[2][0][2], sNeighborMasks[2][0][2] );
        }

        if (warpID == 2) {
            // Contribution to mask of lower node at offset (0,-1,0)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (1,-15,1)
            MaskShift<  1,-15,  1>( sOffsetMasks[0][0][0], sNeighborMasks[1][0][1] );
            MaskShift<  1,-15,  0>( sOffsetMasks[0][0][1], sNeighborMasks[1][0][1] );
            MaskShift<  1,-15, -1>( sOffsetMasks[0][0][2], sNeighborMasks[1][0][1] );
            MaskShift<  0,-15,  1>( sOffsetMasks[1][0][0], sNeighborMasks[1][0][1] );
            MaskShift<  0,-15,  0>( sOffsetMasks[1][0][1], sNeighborMasks[1][0][1] );
            MaskShift<  0,-15, -1>( sOffsetMasks[1][0][2], sNeighborMasks[1][0][1] );
            MaskShift< -1,-15,  1>( sOffsetMasks[2][0][0], sNeighborMasks[1][0][1] );
            MaskShift< -1,-15,  0>( sOffsetMasks[2][0][1], sNeighborMasks[1][0][1] );
            MaskShift< -1,-15, -1>( sOffsetMasks[2][0][2], sNeighborMasks[1][0][1] );
            // Contribution to mask of lower node at offset (0,1,0)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (1,17,1)
            MaskShift<  1, 15,  1>( sOffsetMasks[0][2][0], sNeighborMasks[1][2][1] );
            MaskShift<  1, 15,  0>( sOffsetMasks[0][2][1], sNeighborMasks[1][2][1] );
            MaskShift<  1, 15, -1>( sOffsetMasks[0][2][2], sNeighborMasks[1][2][1] );
            MaskShift<  0, 15,  1>( sOffsetMasks[1][2][0], sNeighborMasks[1][2][1] );
            MaskShift<  0, 15,  0>( sOffsetMasks[1][2][1], sNeighborMasks[1][2][1] );
            MaskShift<  0, 15, -1>( sOffsetMasks[1][2][2], sNeighborMasks[1][2][1] );
            MaskShift< -1, 15,  1>( sOffsetMasks[2][2][0], sNeighborMasks[1][2][1] );
            MaskShift< -1, 15,  0>( sOffsetMasks[2][2][1], sNeighborMasks[1][2][1] );
            MaskShift< -1, 15, -1>( sOffsetMasks[2][2][2], sNeighborMasks[1][2][1] );
            // Contribution to mask of lower node at offset (-1,0,-1)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (-15,1,-15)
            MaskShift<-15,  1,-15>( sOffsetMasks[0][0][0], sNeighborMasks[0][1][0] );
            MaskShift<-15,  0,-15>( sOffsetMasks[0][1][0], sNeighborMasks[0][1][0] );
            MaskShift<-15, -1,-15>( sOffsetMasks[0][2][0], sNeighborMasks[0][1][0] );
            // Contribution to mask of lower node at offset (-1,0,1)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (-15,1,17)
            MaskShift<-15,  1, 15>( sOffsetMasks[0][0][2], sNeighborMasks[0][1][2] );
            MaskShift<-15,  0, 15>( sOffsetMasks[0][1][2], sNeighborMasks[0][1][2] );
            MaskShift<-15, -1, 15>( sOffsetMasks[0][2][2], sNeighborMasks[0][1][2] );
            // Contribution to mask of lower node at offset (1,0,-1)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (17,1,-15)
            MaskShift< 15,  1,-15>( sOffsetMasks[2][0][0], sNeighborMasks[2][1][0] );
            MaskShift< 15,  0,-15>( sOffsetMasks[2][1][0], sNeighborMasks[2][1][0] );
            MaskShift< 15, -1,-15>( sOffsetMasks[2][2][0], sNeighborMasks[2][1][0] );
            // Contribution to mask of lower node at offset (1,0,1)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (17,1,17)
            MaskShift< 15,  1, 15>( sOffsetMasks[2][0][2], sNeighborMasks[2][1][2] );
            MaskShift< 15,  0, 15>( sOffsetMasks[2][1][2], sNeighborMasks[2][1][2] );
            MaskShift< 15, -1, 15>( sOffsetMasks[2][2][2], sNeighborMasks[2][1][2] );
            // Contribution to mask of lower node at offset (1,1,-1)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (17,17,-15)
            MaskShift< 15, 15,-15>( sOffsetMasks[2][2][0], sNeighborMasks[2][2][0] );
        }

        if (warpID == 3) {
            // Contribution to mask of lower node at offset (-1,0,0)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (-15,1,1)
            MaskShift<-15,  1,  1>( sOffsetMasks[0][0][0], sNeighborMasks[0][1][1] );
            MaskShift<-15,  1,  0>( sOffsetMasks[0][0][1], sNeighborMasks[0][1][1] );
            MaskShift<-15,  1, -1>( sOffsetMasks[0][0][2], sNeighborMasks[0][1][1] );
            MaskShift<-15,  0,  1>( sOffsetMasks[0][1][0], sNeighborMasks[0][1][1] );
            MaskShift<-15,  0,  0>( sOffsetMasks[0][1][1], sNeighborMasks[0][1][1] );
            MaskShift<-15,  0, -1>( sOffsetMasks[0][1][2], sNeighborMasks[0][1][1] );
            MaskShift<-15, -1,  1>( sOffsetMasks[0][2][0], sNeighborMasks[0][1][1] );
            MaskShift<-15, -1,  0>( sOffsetMasks[0][2][1], sNeighborMasks[0][1][1] );
            MaskShift<-15, -1, -1>( sOffsetMasks[0][2][2], sNeighborMasks[0][1][1] );
            // Contribution to mask of lower node at offset (1,0,0)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (17,1,1)
            MaskShift< 15,  1,  1>( sOffsetMasks[2][0][0], sNeighborMasks[2][1][1] );
            MaskShift< 15,  1,  0>( sOffsetMasks[2][0][1], sNeighborMasks[2][1][1] );
            MaskShift< 15,  1, -1>( sOffsetMasks[2][0][2], sNeighborMasks[2][1][1] );
            MaskShift< 15,  0,  1>( sOffsetMasks[2][1][0], sNeighborMasks[2][1][1] );
            MaskShift< 15,  0,  0>( sOffsetMasks[2][1][1], sNeighborMasks[2][1][1] );
            MaskShift< 15,  0, -1>( sOffsetMasks[2][1][2], sNeighborMasks[2][1][1] );
            MaskShift< 15, -1,  1>( sOffsetMasks[2][2][0], sNeighborMasks[2][1][1] );
            MaskShift< 15, -1,  0>( sOffsetMasks[2][2][1], sNeighborMasks[2][1][1] );
            MaskShift< 15, -1, -1>( sOffsetMasks[2][2][2], sNeighborMasks[2][1][1] );
            // Contribution to mask of lower node at offset (0,-1,-1)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (1,-15,-15)
            MaskShift<  1,-15,-15>( sOffsetMasks[0][0][0], sNeighborMasks[1][0][0] );
            MaskShift<  0,-15,-15>( sOffsetMasks[1][0][0], sNeighborMasks[1][0][0] );
            MaskShift< -1,-15,-15>( sOffsetMasks[2][0][0], sNeighborMasks[1][0][0] );
            // Contribution to mask of lower node at offset (0,-1,1)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (1,-15,17)
            MaskShift<  1,-15, 15>( sOffsetMasks[0][0][2], sNeighborMasks[1][0][2] );
            MaskShift<  0,-15, 15>( sOffsetMasks[1][0][2], sNeighborMasks[1][0][2] );
            MaskShift< -1,-15, 15>( sOffsetMasks[2][0][2], sNeighborMasks[1][0][2] );
            // Contribution to mask of lower node at offset (0,1,-1)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (1,17,-15)
            MaskShift<  1, 15,-15>( sOffsetMasks[0][2][0], sNeighborMasks[1][2][0] );
            MaskShift<  0, 15,-15>( sOffsetMasks[1][2][0], sNeighborMasks[1][2][0] );
            MaskShift< -1, 15,-15>( sOffsetMasks[2][2][0], sNeighborMasks[1][2][0] );
            // Contribution to mask of lower node at offset (0,1,1)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (1,17,17)
            MaskShift<  1, 15, 15>( sOffsetMasks[0][2][2], sNeighborMasks[1][2][2] );
            MaskShift<  0, 15, 15>( sOffsetMasks[1][2][2], sNeighborMasks[1][2][2] );
            MaskShift< -1, 15, 15>( sOffsetMasks[2][2][2], sNeighborMasks[1][2][2] );
            // Contribution to mask of lower node at offset (1,1,1)
            // Arguments to MaskShift plus indices to sOffsetMasks add up to (17,17,17)
            MaskShift< 15, 15, 15>( sOffsetMasks[2][2][2], sNeighborMasks[2][2][2] );
        }

        __syncthreads();

        // Compose contributions to the lower-node masks of the dilated tree

        for (int di = -1; di <= 1; di++)
        for (int dj = -1; dj <= 1; dj++)
        for (int dk = -1; dk <= 1; dk++) {
            int neighborID = (di+1)*9+(dj+1)*3+dk+1;
            if ((neighborID % WarpsPerBlock) == warpID) {
                auto neighborOrigin = lower.origin().offsetBy(di*128,dj*128,dk*128);
                auto upperChildIndex = NanoUpper<BuildT>::CoordToOffset(neighborOrigin);
                auto& neighborMask = sNeighborMasks[di+1][dj+1][dk+1];

                for (int tOffset = 0; tOffset < Mask<4>::WORD_COUNT; tOffset += 32) {
                    unsigned long long int computedWord = neighborMask.words()[threadInWarpID+tOffset];
                    if (computedWord) {
                        auto dilatedTile = dilatedRoot->probeTile(neighborOrigin);
                        uint64_t tileChildIndex =
                            util::PtrDiff(dilatedTile, dilatedRoot->tile(0))
                            / sizeof(NanoRoot<BuildT>::Tile); // TODO: consider some faster integer division? or a way to avoid this?
                        upperMasks[tileChildIndex].setOnAtomic(upperChildIndex);
                        lowerMasks.atomicOrWord(tileChildIndex, upperChildIndex, threadInWarpID+tOffset,
                                                static_cast<uint64_t>(computedWord)); } } } }
        __syncthreads();
    }

};

/// @brief Internal-node pass of a dilation by a DilationBox, one work item per (source leaf,
///        target leaf) pair, so that it runs in a launch of its caller's choosing: item
///        @c itemID is target leaf @c itemID % box.leafOffsetCount() of source leaf
///        @c itemID / box.leafOffsetCount(), and an empty box has no items. An item whose
///        target receives voxels marks that leaf in the masks of @a dilatedRoot's tile holding
///        it, which must exist; the tiles of box.dilate(bbox) for every upper node of
///        @a srcGrid suffice. Every write is atomic, so the items of several grids may share
///        a launch.
template <typename BuildT>
struct BoxDilateInternalNodesFunctor
{
    // Intended to be called via nanovdb::util::cuda::lambdaKernel with
    // leafCount * box.leafOffsetCount() items
    template <typename LowerMasksT>
    __device__
    void operator()(
        size_t itemID,
        const NanoGrid<BuildT> *srcGrid,
        const NanoRoot<BuildT> *dilatedRoot,
        const DilationBox &box,
        Mask<5> *upperMasks,
        LowerMasksT lowerMasks) const
    {
        const uint64_t count = box.leafOffsetCount();
        NANOVDB_ASSERT(count);
        if (!count) return;// an empty box has no items
        const auto &srcLeaf = srcGrid->tree().template getFirstNode<0>()[itemID / count];
        const Coord leafOffset = box.leafOffset(itemID % count);
        Mask<3> dilated;
        if (box.dilateLeafMask(srcLeaf.valueMask(), leafOffset, dilated))
            markLeafInMasks(dilatedRoot, upperMasks, lowerMasks, boxDilationTarget<BuildT>(srcLeaf.origin(), leafOffset));
    }
};

template<class BuildT>
struct MergeInternalNodesFunctor
{
    // The block forms are intended to be called via nanovdb::util::cuda::operatorKernel, one
    // block per source lower node; the per-leaf form via nanovdb::util::cuda::lambdaKernel
    static constexpr int MaxThreadsPerBlock = 64;
    static constexpr int MinBlocksPerMultiprocessor = 1;

    [[deprecated("Pass a lower-mask view from nanovdb/util/cuda/LowerMasks.cuh")]]
    void __device__
    operator()(
        const NanoGrid<BuildT> *srcGrid,
        const NanoRoot<BuildT> *mergedRoot,
        Mask<5> *upperMasks,
        Mask<4> (*lowerMasks)[Mask<5>::SIZE])
    {
        (*this)(srcGrid, mergedRoot, upperMasks, DenseLowerMasks(lowerMasks));
    }

    template <typename LowerMasksT>
    void __device__
    operator()(
        const NanoGrid<BuildT> *srcGrid,
        const NanoRoot<BuildT> *mergedRoot,
        Mask<5> *upperMasks,
        LowerMasksT lowerMasks)
    {
        static_assert(isLowerMasksView<LowerMasksT>, "LowerMasksT must be a view from nanovdb/util/cuda/LowerMasks.cuh");
        int tID = threadIdx.x;
        int lowerID = blockIdx.x;


        using LowerMaskT = Mask<4>;
        const auto& srcTree = srcGrid->tree();
        const auto& lower = srcTree.template getFirstNode<1>()[lowerID];
        auto& valueMask = const_cast<LowerMaskT&>(lower.childMask());

        auto mergedTile = mergedRoot->probeTile(lower.origin());
        uint64_t tileIndex =
            util::PtrDiff(mergedTile, mergedRoot->tile(0))
            / sizeof(NanoRoot<BuildT>::Tile); // TODO: consider some faster integer division? or a way to avoid this?
        auto upperChildIndex = NanoUpper<BuildT>::CoordToOffset(lower.origin());

        lowerMasks.orWord(tileIndex, upperChildIndex, tID, valueMask.words()[tID]);
        if (tID == 0)
            upperMasks[tileIndex].setOnAtomic(upperChildIndex);
        __syncthreads();
    }

    /// @brief Per-leaf form, intended to be called via nanovdb::util::cuda::lambdaKernel with one
    ///        item per leaf of @a srcGrid: marks the leaf in the masks of @a mergedRoot's tile
    ///        holding it, which must exist. Unlike the form above, which reads blockIdx and ORs
    ///        whole lower masks non-atomically, every write is atomic, so the leaves of both
    ///        inputs of a merge, and of several grids, may share a launch.
    template <typename LowerMasksT>
    void __device__
    operator()(
        size_t srcLeafID,
        const NanoGrid<BuildT> *srcGrid,
        const NanoRoot<BuildT> *mergedRoot,
        Mask<5> *upperMasks,
        LowerMasksT lowerMasks) const
    {
        const auto &srcLeaf = srcGrid->tree().template getFirstNode<0>()[srcLeafID];
        markLeafInMasks(mergedRoot, upperMasks, lowerMasks, srcLeaf.origin());
    }

};

template <typename BuildT>
struct PruneInternalNodesFunctor
{
    // Intended to be called via nanovdb::util::cuda::lambdaKernel
    [[deprecated("Pass a lower-mask view from nanovdb/util/cuda/LowerMasks.cuh")]]
    __device__
    void operator()(
        size_t srcLeafID,
        const NanoGrid<BuildT>* srcGrid,
        const NanoRoot<BuildT>* prunedRoot,
        const Mask<3>* srcLeafMask,
        Mask<5> *upperMasks,
        Mask<4> (*lowerMasks)[Mask<5>::SIZE])
    {
        (*this)(srcLeafID, srcGrid, prunedRoot, srcLeafMask, upperMasks, DenseLowerMasks(lowerMasks));
    }

    template <typename LowerMasksT>
    __device__
    void operator()(
        size_t srcLeafID,
        const NanoGrid<BuildT>* srcGrid,
        const NanoRoot<BuildT>* prunedRoot,
        const Mask<3>* srcLeafMask,
        Mask<5> *upperMasks,
        LowerMasksT lowerMasks)
    {
        static_assert(isLowerMasksView<LowerMasksT>, "LowerMasksT must be a view from nanovdb/util/cuda/LowerMasks.cuh");

        const auto& srcLeaf = srcGrid->tree().template getFirstNode<0>()[srcLeafID];
        const auto& leafMask = srcLeafMask[srcLeafID];
        bool retainLeaf = false;
        for (uint32_t w = 0; w < Mask<3>::WORD_COUNT; w++)
            if (srcLeaf.valueMask().words()[w] & leafMask.words()[w])
                retainLeaf = true;
        if (retainLeaf) {
            auto upperChildIndex = NanoUpper<BuildT>::CoordToOffset(srcLeaf.origin());
            auto lowerChildIndex = NanoLower<BuildT>::CoordToOffset(srcLeaf.origin());
            auto prunedTile = prunedRoot->probeTile(srcLeaf.origin());
            uint64_t tileChildIndex =
                util::PtrDiff(prunedTile, prunedRoot->tile(0))
                / sizeof(NanoRoot<BuildT>::Tile); // TODO: consider some faster integer division? or a way to avoid
            upperMasks[tileChildIndex].setOnAtomic(upperChildIndex);
            lowerMasks.setOnAtomic(tileChildIndex, upperChildIndex, lowerChildIndex); }
    }
};

template <typename BuildT>
struct RefineInternalNodesFunctor
{
    // Intended to be called via nanovdb::util::cuda::lambdaKernel
    [[deprecated("Pass a lower-mask view from nanovdb/util/cuda/LowerMasks.cuh")]]
    __device__
    void operator()(
        size_t srcLeafID,
        const NanoGrid<BuildT>* srcGrid,
        const NanoRoot<BuildT>* prunedRoot,
        Mask<5> *upperMasks,
        Mask<4> (*lowerMasks)[Mask<5>::SIZE])
    {
        (*this)(srcLeafID, srcGrid, prunedRoot, upperMasks, DenseLowerMasks(lowerMasks));
    }

    template <typename LowerMasksT>
    __device__
    void operator()(
        size_t srcLeafID,
        const NanoGrid<BuildT>* srcGrid,
        const NanoRoot<BuildT>* prunedRoot,
        Mask<5> *upperMasks,
        LowerMasksT lowerMasks)
    {
        static_assert(isLowerMasksView<LowerMasksT>, "LowerMasksT must be a view from nanovdb/util/cuda/LowerMasks.cuh");

        const auto& srcLeaf = srcGrid->tree().template getFirstNode<0>()[srcLeafID];
        uint64_t octantPresent[2][2][2] = {};
        const auto words = srcLeaf.valueMask().words();
        for (int w = 0; w < 8; w++) {
            octantPresent[w>>2][0][0] |= ( words[w] & 0x000000000f0f0f0fUL );
            octantPresent[w>>2][0][1] |= ( words[w] & 0x00000000f0f0f0f0UL );
            octantPresent[w>>2][1][0] |= ( words[w] & 0x0f0f0f0f00000000UL );
            octantPresent[w>>2][1][1] |= ( words[w] & 0xf0f0f0f000000000UL );
        }
        for (int di = 0; di < 2; di++)
        for (int dj = 0; dj < 2; dj++)
        for (int dk = 0; dk < 2; dk++) {
            if (octantPresent[di][dj][dk]) {
                const auto refinedOrigin = refineCoord(srcLeaf.origin()+nanovdb::Coord(di*4,dj*4,dk*4));
                auto upperChildIndex = NanoUpper<BuildT>::CoordToOffset(refinedOrigin);
                auto lowerChildIndex = NanoLower<BuildT>::CoordToOffset(refinedOrigin);
                auto prunedTile = prunedRoot->probeTile(refinedOrigin);
                uint64_t tileChildIndex =
                    util::PtrDiff(prunedTile, prunedRoot->tile(0))
                    / sizeof(NanoRoot<BuildT>::Tile); // TODO: consider some faster integer division? or a way to avoid
                upperMasks[tileChildIndex].setOnAtomic(upperChildIndex);
                lowerMasks.setOnAtomic(tileChildIndex, upperChildIndex, lowerChildIndex);
            }
        }
    }
};

template <typename BuildT>
struct CoarsenInternalNodesFunctor
{
    // Intended to be called via nanovdb::util::cuda::lambdaKernel
    [[deprecated("Pass a lower-mask view from nanovdb/util/cuda/LowerMasks.cuh")]]
    __device__
    void operator()(
        size_t srcLeafID,
        const NanoGrid<BuildT>* srcGrid,
        const NanoRoot<BuildT>* prunedRoot,
        Mask<5> *upperMasks,
        Mask<4> (*lowerMasks)[Mask<5>::SIZE])
    {
        (*this)(srcLeafID, srcGrid, prunedRoot, upperMasks, DenseLowerMasks(lowerMasks));
    }

    template <typename LowerMasksT>
    __device__
    void operator()(
        size_t srcLeafID,
        const NanoGrid<BuildT>* srcGrid,
        const NanoRoot<BuildT>* prunedRoot,
        Mask<5> *upperMasks,
        LowerMasksT lowerMasks)
    {
        static_assert(isLowerMasksView<LowerMasksT>, "LowerMasksT must be a view from nanovdb/util/cuda/LowerMasks.cuh");

        const auto& srcLeaf = srcGrid->tree().template getFirstNode<0>()[srcLeafID];
        if (!srcLeaf.valueMask().isOff()) { // Gratuitous check; leaf should have at least one active voxel
            auto coarsenedOrigin = coarsenCoord(srcLeaf.origin()); // it's ok if this is not a multiple of 8
            auto upperChildIndex = NanoUpper<BuildT>::CoordToOffset(coarsenedOrigin);
            auto lowerChildIndex = NanoLower<BuildT>::CoordToOffset(coarsenedOrigin);
            auto prunedTile = prunedRoot->probeTile(coarsenedOrigin);
            uint64_t tileChildIndex =
                util::PtrDiff(prunedTile, prunedRoot->tile(0))
                / sizeof(NanoRoot<BuildT>::Tile); // TODO: consider some faster integer division? or a way to avoid
            upperMasks[tileChildIndex].setOnAtomic(upperChildIndex);
            lowerMasks.setOnAtomic(tileChildIndex, upperChildIndex, lowerChildIndex);
        }
    }
};

struct EnumerateNodesFunctor
{
    // Intended to be called via nanovdb::util::cuda::operatorKernel
    static constexpr int MaxThreadsPerBlock = 256;
    static constexpr int MinBlocksPerMultiprocessor = 1;
    static constexpr int WarpsPerBlock = MaxThreadsPerBlock >> 5;
    static constexpr int SlicesPerUpperNode = 256;
    static constexpr int LowerNodesPerSlice = 32768 / SlicesPerUpperNode;

    void __device__
    operator()(
        const Mask<5> *upperMasks,
        const Mask<4> (*lowerMasks)[Mask<5>::SIZE],
        uint32_t (*lowerCounts)[Mask<5>::SIZE],
        uint32_t (*leafCounts)[Mask<5>::SIZE] )
    {
        int upperID = blockIdx.x;
        int sliceID = blockIdx.y;
        int threadInWarpID = threadIdx.x & 0x1f;
        int warpID = threadIdx.x >> 5;


        using WarpReduce = cub::WarpReduce<uint32_t>;
        __shared__ typename WarpReduce::TempStorage temp_storage[WarpsPerBlock];

        for ( std::size_t jj = sliceID*LowerNodesPerSlice + warpID; jj < (sliceID+1)*LowerNodesPerSlice; jj += WarpsPerBlock ) {
            if (upperMasks[upperID].isOn(jj)) {
                auto& lowerMask = lowerMasks[upperID][jj];
                uint32_t lowerCountOn = util::countOn(lowerMask.words()[2*threadInWarpID]) + util::countOn(lowerMask.words()[2*threadInWarpID+1]);
                lowerCountOn = WarpReduce(temp_storage[warpID]).Sum( lowerCountOn );
                if (threadInWarpID == 0) { // Only lane 0 in each warp has the proper reduction sum
                    lowerCounts[upperID][jj] = 1;
                    leafCounts[upperID][jj] = lowerCountOn; } }
            else if (threadInWarpID == 0) // TODO: do we need to guard this?
                lowerCounts[upperID][jj] = leafCounts[upperID][jj] = 0;
            __syncthreads(); }
    }
};

template<typename BuildT>
struct ProcessLowerNodesFunctor
{
    // Intended to be called via nanovdb::util::cuda::operatorKernel
    static constexpr int MaxThreadsPerBlock = 256;
    static constexpr int MinBlocksPerMultiprocessor = 1;
    static constexpr int WarpsPerBlock = MaxThreadsPerBlock >> 5;
    static constexpr int SlicesPerUpperNode = 256;
    static constexpr int LowerNodesPerSlice = 32768 / SlicesPerUpperNode;

    /// @brief The block's processed tile (blockIdx.x) belongs to the grid whose tile range
    ///        holds it; that grid's builder data supplies the destination grid and the bases
    ///        that turn batch-wide node offsets into the grid's own indices. A single grid is
    ///        a batch of one. DataT is tools::cuda::TopologyBuilderData<BuildT>.
    template<typename DataT>
    void __device__
    operator()(
        const Mask<5> *upperMasks,
        const Mask<4> (*lowerMasks)[Mask<5>::SIZE],
        const uint32_t *upperOffsets,
        const uint32_t (*lowerOffsets)[Mask<5>::SIZE],
        const uint32_t (*leafOffsets)[Mask<5>::SIZE],
        const DataT *d_data,
        uint32_t gridCount,
        uint32_t *lowerParents,
        uint32_t *leafParents)
    {
        const DataT &d = d_data[gridOfIndex(d_data, gridCount, blockIdx.x, &DataT::tileBase)];
        process(upperMasks, lowerMasks, upperOffsets, lowerOffsets, leafOffsets, &d.getGrid(),
                d.upperBase, d.lowerBase, d.leafBase, lowerParents, leafParents);
    }

    /// @brief Single-grid form: @a dstGrid is the only grid, so its node bases are 0
    void __device__
    operator()(
        const Mask<5> *upperMasks,
        const Mask<4> (*lowerMasks)[Mask<5>::SIZE],
        const uint32_t *upperOffsets,
        const uint32_t (*lowerOffsets)[Mask<5>::SIZE],
        const uint32_t (*leafOffsets)[Mask<5>::SIZE],
        NanoGrid<BuildT> *dstGrid,
        uint32_t *lowerParents,
        uint32_t *leafParents)
    {
        process(upperMasks, lowerMasks, upperOffsets, lowerOffsets, leafOffsets, dstGrid,
                0, 0, 0, lowerParents, leafParents);
    }

private:
    static void __device__
    process(
        const Mask<5> *upperMasks,
        const Mask<4> (*lowerMasks)[Mask<5>::SIZE],
        const uint32_t *upperOffsets,
        const uint32_t (*lowerOffsets)[Mask<5>::SIZE],
        const uint32_t (*leafOffsets)[Mask<5>::SIZE],
        NanoGrid<BuildT> *dstGrid,
        uint32_t upperBase,
        uint32_t lowerBase,
        uint32_t leafBase,
        uint32_t *lowerParents,
        uint32_t *leafParents)
    {
        int processedTileID = blockIdx.x;
        int upperID = upperOffsets[processedTileID];// batch-wide, like the parent tables below
        int sliceID = blockIdx.y;
        int threadInWarpID = threadIdx.x & 0x1f;
        int warpID = threadIdx.x >> 5;


        using WarpScan = cub::WarpScan<uint32_t>;
        __shared__ typename WarpScan::TempStorage temp_storage[WarpsPerBlock];

        const auto& dstTree = dstGrid->tree();

        if (upperOffsets[processedTileID+1] > upperID) { // check that this particular processed tile is not empty, i.e. it exists in the tree
            const int localUpperID = upperID - upperBase;
            const auto upperOrigin = dstTree.root().tile(localUpperID)->origin();
            auto& upper = const_cast<NanoUpper<BuildT>&>(dstTree.template getFirstNode<2>()[localUpperID]);
            for ( int jj = sliceID*LowerNodesPerSlice + warpID; jj < (sliceID+1)*LowerNodesPerSlice; jj += WarpsPerBlock ) {
                if (upperMasks[processedTileID].isOn(jj)) {
                    const_cast<Mask<5>&>(upper.childMask()).setOnAtomic(jj);
                    auto lowerID = lowerOffsets[processedTileID][jj];
                    const auto localLowerID = lowerID - lowerBase;
                    auto& lower = const_cast<NanoLower<BuildT>&>(dstTree.template getFirstNode<1>()[localLowerID]);
                    const auto lowerOrigin = upperOrigin + (NanoUpper<BuildT>::OffsetToLocalCoord(jj) << NanoUpper<BuildT>::ChildNodeType::TOTAL);
                    upper.setChild(jj, &lower);
                    lowerParents[lowerID] = localUpperID;

                    auto lowerWords = lowerMasks[processedTileID][jj].words();
                    lower.mChildMask.words()[2*threadInWarpID  ] = lowerWords[2*threadInWarpID  ];
                    lower.mChildMask.words()[2*threadInWarpID+1] = lowerWords[2*threadInWarpID+1];
                    uint32_t prefixSum = util::countOn(lowerWords[2*threadInWarpID]) + util::countOn(lowerWords[2*threadInWarpID+1]);
                    WarpScan(temp_storage[warpID]).ExclusiveSum(prefixSum, prefixSum);
                    for ( int wordID = 2*threadInWarpID; wordID <= 2*threadInWarpID+1; wordID++ )
                        for ( int bitID = 0; bitID < 64; bitID++)
                            if ( lowerWords[wordID] & (1UL << bitID) ) {
                                int kk = (wordID << 6) + bitID;
                                int leafID = leafOffsets[processedTileID][jj] + prefixSum;
                                auto& leaf = const_cast<NanoLeaf<BuildT>&>(dstTree.template getFirstNode<0>()[leafID - leafBase]);
                                lower.setChild(kk, &leaf);
                                leafParents[leafID] = localLowerID;
                                const auto leafOrigin = lowerOrigin + (NanoLower<BuildT>::OffsetToLocalCoord(kk) << NanoLower<BuildT>::ChildNodeType::TOTAL);
                                leaf.mBBoxMin = leafOrigin; // To be further updated after the leaf-level operation is complete
                                prefixSum++;
                                // TODO: Is this accurate? Any other flags that should be set?
                                leaf.mFlags = (uint64_t)GridFlags::HasBBox; }
                    lower.mBBox = CoordBBox(); // To be further updated after the leaf-level operation is complete
                    // TODO: Is this accurate? Any other flags that should be set?
                    lower.mFlags = (uint64_t)GridFlags::HasBBox;
                }
            }
        }
    }
};

template<class BuildT, tools::morphology::NearestNeighbors nnType>
struct DilateLeafNodesFunctor;

template<class BuildT>
struct DilateLeafNodesFunctor<BuildT, tools::morphology::NN_FACE>
{
    // Intended to be called via nanovdb::util::cuda::operatorKernel
    static constexpr int MaxThreadsPerBlock = 128;
    static constexpr int MinBlocksPerMultiprocessor = 1;
    static constexpr int SlicesPerLowerNode = 8;
    static constexpr int LeafNodesPerSlice = 4096 / SlicesPerLowerNode;

    __device__
    void operator()(
        const NanoGrid<BuildT> *srcGrid,
        NanoGrid<BuildT> *dstGrid )
    {
        int tID = threadIdx.x;
        int lowerID = blockIdx.x;
        int sliceID = blockIdx.y;

        const auto& srcTree = srcGrid->tree();
        const auto& dstTree = dstGrid->tree();
        const auto& dstLower = dstTree.template getFirstNode<1>()[lowerID];
        for ( std::size_t jj = sliceID*LeafNodesPerSlice; jj < (sliceID+1)*LeafNodesPerSlice; jj += MaxThreadsPerBlock )
            if ( dstLower.childMask().isOn(jj+tID) )
            {
                auto& dstLeaf = *dstLower.data()->getChild(jj+tID);
                const auto leafOrigin = dstLeaf.origin();
                auto originalLeafPtr  = srcTree.root().probeLeaf(leafOrigin);
                uint64_t originalWords[8] = {}, dilatedWords[8]; // Keep these in registers
                if (originalLeafPtr)
                    for (int i = 0; i < 8; i++)
                        originalWords[i] = originalLeafPtr->valueMask().words()[i];

                for (int i = 0; i < 8; i++) {
                    dilatedWords[i] = originalWords[i];
                    // Activate voxel if the neighbor at stencil offset ( 1, 0, 0) is active
                    if (i < 7) dilatedWords[i] |= originalWords[i+1];
                    // Activate voxel if the neighbor at stencil offset (-1, 0, 0) is active
                    if (i > 0) dilatedWords[i] |= originalWords[i-1];

                    // Activate voxel if the neighbor at stencil offset ( 0, 1, 0) is active
                    dilatedWords[i] |= (originalWords[i] & 0xffffffffffffff00UL) >> 8;
                    // Activate voxel if the neighbor at stencil offset ( 0,-1, 0) is active
                    dilatedWords[i] |= (originalWords[i] & 0x00ffffffffffffffUL) << 8;

                    // Activate voxel if the neighbor at stencil offset ( 0, 0, 1) is active
                    dilatedWords[i] |= (originalWords[i] & 0xfefefefefefefefeUL) >> 1;
                    // Activate voxel if the neighbor at stencil offset ( 0, 0,-1) is active
                    dilatedWords[i] |= (originalWords[i] & 0x7f7f7f7f7f7f7f7fUL) << 1;
                }

                auto leafPlusXPtr  = srcTree.root().probeLeaf(leafOrigin.offsetBy( 8, 0, 0));
                auto leafMinusXPtr = srcTree.root().probeLeaf(leafOrigin.offsetBy(-8, 0, 0));
                auto leafPlusYPtr  = srcTree.root().probeLeaf(leafOrigin.offsetBy( 0, 8, 0));
                auto leafMinusYPtr = srcTree.root().probeLeaf(leafOrigin.offsetBy( 0,-8, 0));
                auto leafPlusZPtr  = srcTree.root().probeLeaf(leafOrigin.offsetBy( 0, 0, 8));
                auto leafMinusZPtr = srcTree.root().probeLeaf(leafOrigin.offsetBy( 0, 0,-8));

                // Activate voxel if the neighbor at stencil offset ( 1, 0, 0) is active
                if (leafPlusXPtr) dilatedWords[7] |= leafPlusXPtr->valueMask().words()[0];
                // Activate voxel if the neighbor at stencil offset (-1, 0, 0) is active
                if (leafMinusXPtr) dilatedWords[0] |= leafMinusXPtr->valueMask().words()[7];

                // Activate voxel if the neighbor at stencil offset ( 0, 1, 0) is active
                if (leafPlusYPtr)
                    for (int i = 0; i < 8; i++)
                        dilatedWords[i] |= (leafPlusYPtr->valueMask().words()[i] & 0x00000000000000ffUL) << 56;
                // Activate voxel if the neighbor at stencil offset ( 0,-1, 0) is active
                if (leafMinusYPtr)
                    for (int i = 0; i < 8; i++)
                        dilatedWords[i] |= (leafMinusYPtr->valueMask().words()[i] & 0xff00000000000000UL) >> 56;

                // Activate voxel if the neighbor at stencil offset ( 0, 0, 1) is active
                if (leafPlusZPtr)
                    for (int i = 0; i < 8; i++)
                        dilatedWords[i] |= (leafPlusZPtr->valueMask().words()[i] & 0x0101010101010101UL) << 7;
                // Activate voxel if the neighbor at stencil offset ( 0, 0,-1) is active
                if (leafMinusZPtr)
                    for (int i = 0; i < 8; i++)
                        dilatedWords[i] |= (leafMinusZPtr->valueMask().words()[i] & 0x8080808080808080UL) >> 7;

                auto& dilatedMask = const_cast<Mask<3>&>(dstLeaf.valueMask());
                for (int i = 0; i < 8; i++)
                    dilatedMask.words()[i] = dilatedWords[i];
            }
        return;
    }

};

template<class BuildT>
struct DilateLeafNodesFunctor<BuildT, tools::morphology::NN_FACE_EDGE_VERTEX>
{
    // Intended to be called via nanovdb::util::cuda::operatorKernel
    static constexpr int MaxThreadsPerBlock = 128;
    static constexpr int MinBlocksPerMultiprocessor = 1;
    static constexpr int SlicesPerLowerNode = 8;
    static constexpr int LeafNodesPerSlice = 4096 / SlicesPerLowerNode;

    __device__
    void operator()(
        const NanoGrid<BuildT> *srcGrid,
        NanoGrid<BuildT> *dstGrid)
    {
        int tID = threadIdx.x;
        int lowerID = blockIdx.x;
        int sliceID = blockIdx.y;

        const auto& srcTree = srcGrid->tree();
        const auto& dstTree = dstGrid->tree();
        const auto& dstLower = dstTree.template getFirstNode<1>()[lowerID];
        for ( std::size_t jj = sliceID*LeafNodesPerSlice; jj < (sliceID+1)*LeafNodesPerSlice; jj += MaxThreadsPerBlock )
            if ( dstLower.childMask().isOn(jj+tID) )
            {
                auto& dstLeaf = *dstLower.data()->getChild(jj+tID);
                const auto leafOrigin = dstLeaf.origin();

                uint64_t originalWordsShifted[10][3][3] = {};
                using WordStencilT = uint64_t (&)[10][3][3]; // Dimensions: [x-voxel offset][y-block offset][z-block offset]
                auto& originalWords = reinterpret_cast<WordStencilT>(originalWordsShifted[1][1][1]); // Range: [-1,8][-1,1][-1,1]

                for (int dBi = -1; dBi <= 1; dBi++)
                for (int dBj = -1; dBj <= 1; dBj++)
                for (int dBk = -1; dBk <= 1; dBk++) {
                    auto neighborOrigin = leafOrigin.offsetBy( dBi*8, dBj*8, dBk*8);
                    if (auto neighborLeafPtr = srcTree.root().probeLeaf(neighborOrigin)) {
                        auto neighborWords = neighborLeafPtr->valueMask().words();
                        if (dBi == -1)
                            originalWords[-1][dBj][dBk] = neighborWords[7];
                        else if (dBi == 1)
                            originalWords[8][dBj][dBk] = neighborWords[0];
                        else
                            for (int i = 0; i < 8; i++)
                                originalWords[i][dBj][dBk] = neighborWords[i]; } }
                // Dilate along z-axis
                for (int i = -1; i <= 8; i++)
                for (int dBj = -1; dBj <= 1; dBj++) {
                    uint64_t dilatedWord = originalWords[i][dBj][0];
                    // Activate voxel if the neighbor at stencil offset ( 0, 0, 1) is active
                    dilatedWord |= (originalWords[i][dBj][ 0] & 0xfefefefefefefefeUL) >> 1;
                    dilatedWord |= (originalWords[i][dBj][ 1] & 0x0101010101010101UL) << 7;
                    // Activate voxel if the neighbor at stencil offset ( 0, 0,-1) is active
                    dilatedWord |= (originalWords[i][dBj][ 0] & 0x7f7f7f7f7f7f7f7fUL) << 1;
                    dilatedWord |= (originalWords[i][dBj][-1] & 0x8080808080808080UL) >> 7;
                    // Replace original with dilation result
                    originalWords[i][dBj][0] = dilatedWord; }

                // Dilate along y-axis
                for (int i = -1; i <= 8; i++) {
                    uint64_t dilatedWord = originalWords[i][0][0];
                    // Activate voxel if the neighbor at stencil offset ( 0, 1, 0) is active
                    dilatedWord |= (originalWords[i][ 0][0] & 0xffffffffffffff00UL) >> 8;
                    dilatedWord |= (originalWords[i][ 1][0] & 0x00000000000000ffUL) << 56;
                    // Activate voxel if the neighbor at stencil offset ( 0,-1, 0) is active
                    dilatedWord |= (originalWords[i][ 0][0] & 0x00ffffffffffffffUL) << 8;
                    dilatedWord |= (originalWords[i][-1][0] & 0xff00000000000000UL) >> 56;
                    // Replace original with dilation result
                    originalWords[i][0][0] = dilatedWord; }

                // Dilate along x-axis
                auto dilatedWords = const_cast<Mask<3>&>(dstLeaf.valueMask()).words();
                for (int i = 0; i <= 7; i++)
                    dilatedWords[i] = originalWords[i-1][0][0] | originalWords[i][0][0] | originalWords[i+1][0][0];
            }
        return;
    }

};

/// @brief Leaf pass of a dilation by a DilationBox, with the work items of
///        BoxDilateInternalNodesFunctor: an item ORs the voxels its source leaf contributes to
///        its target leaf into the leaf of @a dstGrid there. The OR is atomic, so the items of
///        several grids may share a launch.
template <typename BuildT>
struct BoxDilateLeafMasksFunctor
{
    // Intended to be called via nanovdb::util::cuda::lambdaKernel with
    // leafCount * box.leafOffsetCount() items
    __device__
    void operator()(
        size_t itemID,
        const NanoGrid<BuildT>* srcGrid,
        NanoGrid<BuildT>* dstGrid,
        const DilationBox &box) const
    {
        const uint64_t count = box.leafOffsetCount();
        NANOVDB_ASSERT(count);
        if (!count) return;// an empty box has no items
        const auto& srcLeaf = srcGrid->tree().template getFirstNode<0>()[itemID / count];
        const Coord leafOffset = box.leafOffset(itemID % count);
        Mask<3> dilated;
        if (box.dilateLeafMask(srcLeaf.valueMask(), leafOffset, dilated))
            orIntoLeafMask(dstGrid, boxDilationTarget<BuildT>(srcLeaf.origin(), leafOffset), dilated);
    }
};

template<class BuildT>
struct MergeLeafNodesFunctor
{
    // Intended to be called via nanovdb::util::cuda::operatorKernel
    static constexpr int MaxThreadsPerBlock = 128;
    static constexpr int MinBlocksPerMultiprocessor = 1;
    static constexpr int SlicesPerLowerNode = 8;
    static constexpr int LeafNodesPerSlice = 4096 / SlicesPerLowerNode;

    __device__
    void operator()(
        const NanoGrid<BuildT> *srcGrid,
        NanoGrid<BuildT> *dstGrid)
    {
        int tID = threadIdx.x;
        int lowerID = blockIdx.x;
        int sliceID = blockIdx.y;

        const auto& srcTree = srcGrid->tree();
        const auto& dstTree = dstGrid->tree();
        const auto& srcLower = srcTree.template getFirstNode<1>()[lowerID];

        for ( std::size_t jj = sliceID*LeafNodesPerSlice; jj < (sliceID+1)*LeafNodesPerSlice; jj += MaxThreadsPerBlock )
            if ( srcLower.childMask().isOn(jj+tID) ) {
                auto& srcLeaf = *srcLower.data()->getChild(jj+tID);
                const auto leafOrigin = srcLeaf.origin();
                auto dstLeafPtr = dstTree.root().probeLeaf(leafOrigin);
                auto& dstMask = const_cast<Mask<3>&>(dstLeafPtr->valueMask());
                for (uint32_t w = 0; w < nanovdb::Mask<3>::WORD_COUNT; w++)
                    dstMask.words()[w] |= srcLeaf.valueMask().words()[w]; }
    }

};

/// @brief Leaf pass of a merge, one work item per source leaf: ORs the leaf's value mask into
///        the leaf of @a dstGrid at its origin, which must exist. Unlike MergeLeafNodesFunctor,
///        which reads blockIdx and ORs non-atomically, the OR is atomic, so the leaves of both
///        inputs of a merge, and of several grids, may share a launch.
template <typename BuildT>
struct MergeLeafMasksFunctor
{
    // Intended to be called via nanovdb::util::cuda::lambdaKernel
    __device__
    void operator()(
        size_t srcLeafID,
        const NanoGrid<BuildT>* srcGrid,
        NanoGrid<BuildT>* dstGrid) const
    {
        const auto& srcLeaf = srcGrid->tree().template getFirstNode<0>()[srcLeafID];
        orIntoLeafMask(dstGrid, srcLeaf.origin(), srcLeaf.valueMask());
    }
};

template <typename BuildT>
struct PruneLeafMasksFunctor
{
    // Intended to be called via nanovdb::util::cuda::lambdaKernel
    __device__
    void operator()(
        size_t srcLeafID,
        const NanoGrid<BuildT>* srcGrid,
        NanoGrid<BuildT>* dstGrid,
        const Mask<3>* srcLeafMask)
    {
        const auto& srcLeaf = srcGrid->tree().template getFirstNode<0>()[srcLeafID];
        auto leafPtr = dstGrid->tree().root().probeLeaf(srcLeaf.origin());
        if (leafPtr) {
            const_cast<Mask<3>&>(leafPtr->valueMask()) = srcLeaf.valueMask();
            const_cast<Mask<3>&>(leafPtr->valueMask()) &= srcLeafMask[srcLeafID]; }
    }
};

template <typename BuildT>
struct RefineLeafMasksFunctor
{
    __device__
    static inline void refineMask(Mask<3>& mask)
    {
        for (int w = 0; w < 4; w++) {
            auto& word = mask.words()[w];
            // Refine and duplicate along z-axis
            word &= 0x000000000f0f0f0fUL;
            word |= (word << 2);
            word &= 0x0000000033333333UL;
            word |= (word << 1);
            word &= 0x0000000055555555UL;
            word |= (word << 1);
            // Refine and duplicate along y-axis
            word |= (word << 16);
            word &= 0x0000ffff0000ffffUL;
            word |= (word << 8);
            word &= 0x00ff00ff00ff00ffUL;
            word |= (word << 8);
        }
        // Refine and duplicate along x-axis
        for (int w = 7; w > 0; w--)
            mask.words()[w] = mask.words()[w>>1];
    }

    // Intended to be called via nanovdb::util::cuda::lambdaKernel
    __device__
    void operator()(
        size_t srcLeafID,
        const NanoGrid<BuildT>* srcGrid,
        NanoGrid<BuildT>* dstGrid)
    {
        const auto& srcLeaf = srcGrid->tree().template getFirstNode<0>()[srcLeafID];
        const auto refinedBaseOrigin = srcLeaf.origin()+srcLeaf.origin();
        for (int bi = 0; bi < 2; bi++)
        for (int bj = 0; bj < 2; bj++)
        for (int bk = 0; bk < 2; bk++) {
            auto dstLeafPtr = dstGrid->tree().root().probeLeaf(refinedBaseOrigin.offsetBy(8*bi,8*bj,8*bk));
            if (dstLeafPtr != nullptr) {
                auto& refinedMask = const_cast<Mask<3>&>(dstLeafPtr->valueMask());
                for (int w = 0; w < 4; w++)
                    refinedMask.words()[w] = srcLeaf.valueMask().words()[w+bi*4] >> (4*bk+32*bj);
                refineMask(refinedMask);
            }
        }
    }
};

template <typename BuildT>
struct CoarsenLeafMasksFunctor
{
    __device__
    static inline void coarsenMask(Mask<3>& mask)
    {
        // Coarsen along x-axis
        mask.words()[0] |= mask.words()[1];
        mask.words()[1] = mask.words()[2] | mask.words()[3];
        mask.words()[2] = mask.words()[4] | mask.words()[5];
        mask.words()[3] = mask.words()[6] | mask.words()[7];
        mask.words()[4] = mask.words()[5] = mask.words()[6] = mask.words()[7] = 0UL;

        for (int w = 0; w < 4; w++) {
            auto& word = mask.words()[w];
            // Coarsen along y-axis
            word |= (word >> 8);
            word &= 0x00ff00ff00ff00ffUL;
            word |= (word >> 8);
            word &= 0x0000ffff0000ffffUL;
            word |= (word >> 16);
            word &= 0x00000000ffffffffUL;
            // Coarsen along z-axis
            word |= (word >> 1);
            word &= 0x0000000055555555UL;
            word |= (word >> 1);
            word &= 0x0000000033333333UL;
            word |= (word >> 2);
            word &= 0x000000000f0f0f0fUL;
        }
    }

    // Intended to be called via nanovdb::util::cuda::lambdaKernel
    __device__
    void operator()(
        size_t srcLeafID,
        const NanoGrid<BuildT>* srcGrid,
        NanoGrid<BuildT>* dstGrid)
    {
        const auto& srcLeaf = srcGrid->tree().template getFirstNode<0>()[srcLeafID];
        const auto coarsenedOrigin = coarsenCoord(srcLeaf.origin());
        auto coarsenedMask = srcLeaf.valueMask();
        coarsenMask(coarsenedMask);
        int bi = (coarsenedOrigin[0] % 8 != 0);
        int bj = (coarsenedOrigin[1] % 8 != 0);
        int bk = (coarsenedOrigin[2] % 8 != 0);
        auto dstLeafPtr = dstGrid->tree().root().probeLeaf(coarsenedOrigin);
        auto& dstMask = const_cast<Mask<3>&>(dstLeafPtr->valueMask());
        for (int w = 0; w < 4; w++)
            util::atomicOr(&dstMask.words()[w+4*bi], coarsenedMask.words()[w] << (4*bk+32*bj));
    }
};

} // namespace cuda

} // namespace morphology

} // namespace nanovdb::util

#endif // NANOVDB_UTIL_MORPHOLOGY_CUDA_MORPHOLOGY_CUH_HAS_BEEN_INCLUDED
