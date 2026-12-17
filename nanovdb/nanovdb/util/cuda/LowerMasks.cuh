// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

/*!
    \file nanovdb/util/cuda/LowerMasks.cuh

    \brief Device views of the lower-node child masks that tools::cuda::TopologyBuilder
           collects from a consumer's internal-node functors.

    A functor marks lower node @c bit of upper-node child @c uc in processed root tile
    @c tile. It sets the upper-mask bit itself and writes the lower mask through a view:

        upperMasks[tile].setOnAtomic(uc);
        lowerMasks.setOnAtomic(tile, uc, bit);

    - SparseLowerMasks stores a Mask<4> only for the (tile, uc) pairs the functors touch.
      TopologyBuilder::buildInternalMasks hands this view to the functors.
    - DenseLowerMasks stores Mask<5>::SIZE Mask<4> per tile (16 MiB), for the deprecated
      TopologyBuilder::allocateInternalMaskBuffers path.

    A view passed for one grid of a batch is shifted to that grid's first tile with
    offsetTiles(tileBase).

    Claiming rows needs labeled coalesced groups, __nanosleep and independent thread scheduling, so a
    kernel that writes through SparseLowerMasks must be compiled for compute capability 7.0 or
    newer. For older targets the claim compiles to a trap, so builds that also target them still
    compile, and TopologyBuilder::allocateLowerMasks throws unless the image the driver loads for
    the current device targets 7.0 or newer. That image decides, not the device: PTX for an older
    target that the driver JIT-compiles for a newer device still traps. The check probes one
    translation unit's image, so every translation unit that includes this header must be compiled
    for the same CUDA architectures. DenseLowerMasks, and so the deprecated dense path, has no such
    requirement.

    \warning The header file contains cuda device code so be sure
             to only include it in .cu files (or other .cuh files)
*/

#ifndef NANOVDB_UTIL_CUDA_LOWERMASKS_CUH_HAS_BEEN_INCLUDED
#define NANOVDB_UTIL_CUDA_LOWERMASKS_CUH_HAS_BEEN_INCLUDED

#include <nanovdb/NanoVDB.h>

#include <cuda/atomic> // for cuda::atomic_ref
#include <cstdint> // for std::uintptr_t
#include <type_traits> // for std::is_base_of_v

// 700 is SparseLowerMasksMinMajor * 100
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
#define NANOVDB_LOWERMASKS_CAN_CLAIM 1
#include <cooperative_groups.h>
#else
#define NANOVDB_LOWERMASKS_CAN_CLAIM 0
#endif

namespace nanovdb::util::morphology::cuda {

/// @brief Lowest compute capability (major version) whose kernels can claim SparseLowerMasks rows
static constexpr int SparseLowerMasksMinMajor = 7;

/// @brief Empty kernel whose cudaFuncAttributes::ptxVersion is the virtual architecture of the
///        image the driver loads on the current device for a translation unit that includes this header
template <int = 0>
__global__ void lowerMasksProbeKernel() {}

/// @brief Upper-mask words per processed tile
static constexpr uint32_t UpperMaskWords = Mask<5>::WORD_COUNT;

/// @brief SparseLowerMasks row index of a (tile, uc) no functor has touched
static constexpr uint32_t UnclaimedRow = 0xFFFFFFFFu;
/// @brief SparseLowerMasks row index while one warp claims a row for (tile, uc)
static constexpr uint32_t ClaimingRow  = 0xFFFFFFFEu;
/// @brief SparseLowerMasks row index of a (tile, uc) whose claim overflowed the pool
static constexpr uint32_t OverflowRow  = 0xFFFFFFFDu;
/// @brief Largest SparseLowerMasks pool, so that every row index stays below the sentinels
static constexpr uint32_t MaxLowerRows = OverflowRow;

/// @brief Words of the SparseLowerMasks row state: rows claimed so far, then the overflow flag
static constexpr uint32_t RowStateClaimed = 0, RowStateOverflow = 1, RowStateWords = 2;

/// @brief Write calls shared by the views; Derived supplies row(tile, uc), which returns
///        nullptr when the write must be dropped
template <typename Derived>
struct LowerMasksWrites
{
    __device__ void setOnAtomic(uint64_t tile, uint32_t uc, uint32_t bit) const
    {
        if (Mask<4> *m = static_cast<const Derived&>(*this).row(tile, uc)) m->setOnAtomic(bit);
    }
    __device__ void atomicOrWord(uint64_t tile, uint32_t uc, uint32_t word, uint64_t bits) const
    {
        if (Mask<4> *m = static_cast<const Derived&>(*this).row(tile, uc)) util::atomicOr(m->words() + word, bits);
    }
    /// @brief Non-atomic OR, for callers whose threads own disjoint words of the row
    __device__ void orWord(uint64_t tile, uint32_t uc, uint32_t word, uint64_t bits) const
    {
        if (Mask<4> *m = static_cast<const Derived&>(*this).row(tile, uc)) m->words()[word] |= bits;
    }
};

/// @brief True for the views below, the only types the internal-node functors write through
template <typename T>
inline constexpr bool isLowerMasksView = std::is_base_of_v<LowerMasksWrites<T>, T>;

/// @brief Mask<5>::SIZE Mask<4> per tile, indexed [tile][uc]. Converts implicitly from the
///        Mask<4>(*)[Mask<5>::SIZE] array of TopologyBuilder's deprecated dense path.
struct DenseLowerMasks : LowerMasksWrites<DenseLowerMasks>
{
    Mask<4> *rows;

    __hostdev__ DenseLowerMasks(Mask<4> *rows) : rows(rows) {}
    __hostdev__ DenseLowerMasks(Mask<4> (*rows)[Mask<5>::SIZE]) : rows(rows ? rows[0] : nullptr) {}

    __hostdev__ DenseLowerMasks offsetTiles(uint64_t tileBase) const { return DenseLowerMasks(rows + tileBase * Mask<5>::SIZE); }
    __device__ Mask<4>* row(uint64_t tile, uint32_t uc) const { return rows + tile * Mask<5>::SIZE + uc; }
};

/// @brief Rows claimed on first touch from a pool of @c capacity zeroed Mask<4>. @c index
///        holds one row index per (tile, uc), initialized to UnclaimedRow. A claim past the
///        pool sets @c *overflow and drops the write. @c claimed and @c overflow are the two
///        words of a zeroed RowStateWords state.
struct SparseLowerMasks : LowerMasksWrites<SparseLowerMasks>
{
    uint32_t *index;
    Mask<4>  *pool;
    uint32_t *claimed;// rows handed out so far
    uint32_t *overflow;
    uint32_t  capacity;

    /// @param state RowStateWords zeroed words
    /// @param capacity at most MaxLowerRows, so that no claimed row collides with a sentinel
    __hostdev__ SparseLowerMasks(uint32_t *index, Mask<4> *pool, uint32_t *state, uint32_t capacity)
        : index(index), pool(pool), claimed(state + RowStateClaimed), overflow(state + RowStateOverflow), capacity(capacity)
    {
        NANOVDB_ASSERT(state && capacity <= MaxLowerRows && (capacity == 0 || (index && pool)));
    }

    __hostdev__ SparseLowerMasks offsetTiles(uint64_t tileBase) const
    {
        SparseLowerMasks v = *this;
        v.index += tileBase * Mask<5>::SIZE;
        return v;
    }

    __device__ Mask<4>* row(uint64_t tile, uint32_t uc) const
    {
#if NANOVDB_LOWERMASKS_CAN_CLAIM
        uint32_t *slot = index + tile * Mask<5>::SIZE + uc;
        uint32_t r = loadSlot(slot);
        if (r == UnclaimedRow || r == ClaimingRow) {
            // The lanes that reach here together for the same slot elect one leader to claim
            // it, so a row costs one claim per warp: the documented coalesced-group pattern.
            // The label is the slot's address as an integer, which every CUDA 12 release accepts.
            namespace cg = cooperative_groups;
            const auto label = static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(slot));
            const cg::coalesced_group peers = cg::labeled_partition(cg::coalesced_threads(), label);
            if (peers.thread_rank() == 0) r = claim(slot);
            r = peers.shfl(r, 0);
        }
        return r < capacity ? pool + r : nullptr;
#else
        __trap();// TopologyBuilder::allocateLowerMasks refuses these images, so this never runs
        return nullptr;
#endif
    }

#if NANOVDB_LOWERMASKS_CAN_CLAIM
private:
    /// @brief Relaxed load of a slot other warps may be claiming
    __device__ static uint32_t loadSlot(uint32_t *slot)
    {
        return ::cuda::atomic_ref<uint32_t, ::cuda::thread_scope_device>(*slot).load(::cuda::std::memory_order_relaxed);
    }

    /// @brief Pool row of @a slot, claiming one if the slot is unclaimed. The claimant never
    ///        waits between its CAS and its store, so a lane waiting on another warp's claim
    ///        is released once independent thread scheduling runs that claimant.
    ///
    ///        The publish is relaxed and unfenced because a claim carries no data: pool rows
    ///        are zeroed before the launch and every write into a row is atomic or owns its
    ///        word. A claimant that initializes its row before publishing needs a release
    ///        store here and an acquire load in the wait.
    __device__ uint32_t claim(uint32_t *slot) const
    {
        uint32_t r = atomicCAS(slot, UnclaimedRow, ClaimingRow);
        if (r == UnclaimedRow) {
            r = atomicAdd(claimed, 1u);
            if (r >= capacity) {
                r = OverflowRow;
                atomicExch(overflow, 1u);
            }
            ::cuda::atomic_ref<uint32_t, ::cuda::thread_scope_device>(*slot).store(r, ::cuda::std::memory_order_relaxed);
            return r;
        }
        while (r == ClaimingRow) {
            __nanosleep(32);
            r = loadSlot(slot);
        }
        return r;
    }
#endif
};

} // namespace nanovdb::util::morphology::cuda

#undef NANOVDB_LOWERMASKS_CAN_CLAIM

#endif // NANOVDB_UTIL_CUDA_LOWERMASKS_CUH_HAS_BEEN_INCLUDED
