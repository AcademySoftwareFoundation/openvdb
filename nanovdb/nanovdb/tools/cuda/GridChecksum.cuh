// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

/*!
    \file nanovdb/tools/cuda/GridChecksum.cuh

    \author Ken Museth

    \date September 28, 2023

    \brief Compute CRC32 checksum of NanoVDB grids

    \note before v32.6.0: checksum[0] = Grid+Tree+Root, checksum[1] = nodes
          after  v32.6.0: checksum[0] = Grid+Tree,      checksum[1] = nodes + blind data in 4K blocks

    When serialized:
                                [Grid,Tree][Root][ROOT TILES...][Node<5>...][Node<4>...][Leaf<3>...][BlindMeta...][BlindData...]
    checksum[2] before v32.6.0: <------------- [0] ------------><-------------- [1] --------------->
    checksum[]2 after  v32.6.0: <---[0]---><----------------------------------------[1]---------------------------------------->
*/

#ifndef NANOVDB_TOOLS_CUDA_GRIDCHECKSUM_CUH_HAS_BEEN_INCLUDED
#define NANOVDB_TOOLS_CUDA_GRIDCHECKSUM_CUH_HAS_BEEN_INCLUDED
#define NANOVDB_TOOLS_CUDA_GRIDCHECKSUM_DEFERS_GRIDHANDLE_CUH // see the end of nanovdb/GridHandle.h

#include <nanovdb/util/cuda/Util.h>
#include <nanovdb/cuda/Buffer.h>
#include <nanovdb/cuda/NodeManager.cuh>
#include <nanovdb/tools/GridChecksum.h>
#include <nanovdb/GridHandle.h>

#include <cstddef> // for offsetof
#include <stdexcept> // for std::runtime_error

namespace nanovdb {// =======================================================================

namespace tools::cuda {// ===================================================================

namespace detail {

/// @brief Host copy of the grid and tree headers of a device grid. The tree
///        header directly follows the grid header, as in a grid, so that
///        GridData methods that read the tree header (e.g. nodeCount) work on @c grid.
struct GridHead
{
    GridData grid;
    TreeData tree;
};
static_assert(offsetof(GridHead, tree) == sizeof(GridData), "TreeData must directly follow GridData");
static_assert(sizeof(GridHead) == sizeof(GridData) + sizeof(TreeData), "GridHead must have no trailing padding");

/// @brief Copy the grid and tree headers of @c d_gridData to the host on @c stream,
///        and synchronize @c stream so the copy can be read on return.
/// @throw std::runtime_error if the copied grid header is not valid
inline GridHead copyGridHead(const GridData *d_gridData, cudaStream_t stream)
{
    GridHead head{};
    cudaCheck(cudaMemcpyAsync(&head, d_gridData, sizeof(GridHead), cudaMemcpyDeviceToHost, stream));
    cudaCheck(cudaStreamSynchronize(stream));
    if (!head.grid.isValid()) throw std::runtime_error("tools::cuda: invalid device grid header");
    return head;
}

}// namespace detail

/// @brief Compute the (2 x CRC32) checksum of the specified @c d_gridData on the device
/// @param d_gridData Device base pointer to the grid from which the checksum is computed.
/// @param mode Defines the mode of computation for the checksum.
/// @param stream CUDA stream on which the work runs (defaults to zero). Unless @c mode is CheckMode::Empty,
///        the call synchronizes this stream before returning.
/// @return Return the (2 x CRC32) checksum of the specified @c d_gridData
Checksum evalChecksum(const GridData *d_gridData, CheckMode mode = CheckMode::Default, cudaStream_t stream = 0);

/// @brief Extract the checksum of a device grid
/// @param d_gridData Device basepointer to grid with a checksum
/// @param stream CUDA stream on which the work runs (defaults to zero). The call synchronizes this stream before returning.
/// @return Checksum encoded in the specified grid
Checksum getChecksum(const GridData *d_gridData, cudaStream_t stream = 0);

/// @brief Return true if the checksum of @c d_gridData matches the expected
///        value already encoded into the grid's meta data.
/// @tparam BuildT Template parameter used to build NanoVDB grid.
/// @param d_gridData Grid whose checksum is validated.
/// @param mode Defines the mode of computation for the checksum.
/// @param stream CUDA stream on which the work runs (defaults to zero). Unless @c mode is CheckMode::Empty,
///        the call synchronizes this stream before returning.
bool validateChecksum(const GridData *d_gridData, CheckMode mode = CheckMode::Default, cudaStream_t stream = 0);

/// @brief Update the checksum of a device grid
/// @param d_gridData Non-null device pointer to a complete grid, i.e. GridData followed by TreeData and the rest of the grid.
/// @param mode Mode of computation for the checksum. CheckMode::Empty leaves the grid unchanged.
/// @param stream CUDA stream on which the work runs (defaults to zero). With CheckMode::Full the call synchronizes this stream
///        to read the grid header on the host; the checksum itself is written asynchronously on @c stream.
void updateChecksum(GridData *d_gridData, CheckMode mode, cudaStream_t stream = 0);

/// @brief  Updates the checksum of a device grid by preserving its mode
/// @param d_gridData Device base pointer to grid
/// @param stream CUDA stream on which the work runs (defaults to zero). The call synchronizes this stream
///        to read the current checksum mode, and again with CheckMode::Full to read the grid header.
inline void updateChecksum(GridData *d_gridData, cudaStream_t stream = 0)
{
    updateChecksum(d_gridData, getChecksum(d_gridData, stream).mode(), stream);
}

}// namespace tools::cuda

namespace util::cuda {

/// @brief Cuda kernel that computes CRC32 checksums of blocks of data using a look-up-table
/// @param d_data device pointer to raw data from which to compute the CRC32 checksums
/// @param d_blockCRC device pointer to array of @c blockCount checksums for each block
/// @param blockCount number of blocks and checksums
/// @param blockSize size of each block in bytes
/// @param d_lut device pointer to CRC32 Lookup Table
template <typename T>
__global__ void crc32Kernel(const T *d_data, uint32_t* d_blockCRC, uint32_t blockCount, uint32_t blockSize, const uint32_t *d_lut)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < blockCount) d_blockCRC[tid] = crc32((const uint8_t*)d_data + tid * blockSize, blockSize, d_lut);
}

/// @brief Cuda kernel that computes CRC32 checksums of blocks of data (without using a look-up-table)
/// @param d_data device pointer to raw data from which to compute the CRC32 checksums
/// @param d_blockCRC device pointer to array of @c blockCount checksums for each block
/// @param blockCount number of blocks and checksums
/// @param blockSize size of each block in bytes
template <typename T>
__global__ void crc32Kernel(const T *d_data, uint32_t* d_blockCRC, uint32_t blockCount, uint32_t blockSize)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < blockCount) d_blockCRC[tid] = crc32((const uint8_t*)d_data + tid * blockSize, blockSize);
}

/// @brief Host function to allocate and initiate a Look-Up-Table of size 256 for subsequent CRC32 computation on the device
/// @param extra number of extra elements in the LUT
/// @param stream optional cuda stream (defaults to zero)
/// @return returns a nanovdb::util::cuda::unique_ptr point to a lookup-table for CRC32 computation
inline unique_ptr<uint32_t> createCrc32Lut(size_t extra = 0, cudaStream_t stream = 0)
{
    unique_ptr<uint32_t> lut(256 + extra, stream);
    uint32_t *d_lut = lut.get();
    lambdaKernel<<<1, 256, 0, stream>>>(256, [=] __device__(size_t tid) {initCrc32Lut(d_lut, tid);});
    cudaCheckError();
    return lut;
}

/// @brief Cuda kernel computing per-block CRC32 checksums via slicing-by-4.
/// The 256-entry base LUT is staged into shared memory and three derived
/// slice tables are built in place, so the four divergent lookups per 4-byte
/// step hit shared memory and the dependent update chain advances four bytes
/// per step instead of one. Bit-identical to the byte-serial crc32().
/// The final block absorbs any remainder of @c totalSize.
static __global__ void crc32SlicedKernel(const void *d_data, uint32_t* d_blockCRC, uint64_t blockCount, uint32_t log2BlockSize, uint64_t totalSize, const uint32_t *d_lut)
{
    __shared__ uint32_t sLut[4][256];
    for (uint32_t i = threadIdx.x; i < 256; i += blockDim.x) sLut[0][i] = d_lut[i];
    __syncthreads();
    for (int k = 1; k < 4; ++k) {
        for (uint32_t i = threadIdx.x; i < 256; i += blockDim.x) {
            const uint32_t c = sLut[k-1][i];
            sLut[k][i] = (c >> 8) ^ sLut[0][c & 0xffu];
        }
        __syncthreads();
    }
    const uint64_t tid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    if (tid >= blockCount) return;
    const uint8_t *p = (const uint8_t*)d_data + (tid << log2BlockSize);
    uint64_t n = uint64_t(1) << log2BlockSize;
    if (tid + 1 == blockCount) n += totalSize - (blockCount << log2BlockSize);
    uint32_t crc = ~0u;
    // blocks start at power-of-two offsets of a 32B-aligned buffer -> 4B aligned
    const uint32_t *w = (const uint32_t*)p;
    for (uint64_t i = 0, nw = n >> 2; i < nw; ++i) {
        const uint32_t x = crc ^ w[i];
        crc = sLut[3][x & 0xffu] ^ sLut[2][(x >> 8) & 0xffu] ^ sLut[1][(x >> 16) & 0xffu] ^ sLut[0][x >> 24];
    }
    for (uint64_t i = n & ~3ull; i < n; ++i) {
        crc ^= p[i];
        for (int j = 0; j < 8; ++j) crc = (crc >> 1) ^ (0xEDB88320u & (-(crc & 1u)));
    }
    d_blockCRC[tid] = ~crc;
}

/// @brief y = M x over GF(2), M given as 32 column words
__host__ __device__ inline uint32_t crc32Gf2MatTimes(const uint32_t *mat, uint32_t vec)
{
    uint32_t sum = 0;
    while (vec) {
        if (vec & 1u) sum ^= *mat;
        vec >>= 1;
        ++mat;
    }
    return sum;
}

/// @brief Build into @c dst[32] the GF(2) operator that advances a CRC past
/// @c bits zero bits, by binary exponentiation of the single-bit operator
/// (zlib crc32_combine construction). O(log bits x 32) - a few microseconds on
/// the host, which is where it is called so the device combine stays a cheap fold.
__host__ __device__ inline void crc32BuildShiftOp(uint32_t *dst, uint64_t bits)
{
    uint32_t oddBuf[32], evenBuf[32];
    uint32_t *cur = oddBuf, *nxt = evenBuf;
    cur[0] = 0xEDB88320u;// operator for a single zero bit
    for (int n = 1; n < 32; ++n) cur[n] = 1u << (n - 1);
    for (int n = 0; n < 32; ++n) dst[n] = 1u << n;// identity
    while (bits) {
        if (bits & 1ull) for (int n = 0; n < 32; ++n) dst[n] = crc32Gf2MatTimes(cur, dst[n]);
        bits >>= 1;
        if (bits) { for (int n = 0; n < 32; ++n) nxt[n] = crc32Gf2MatTimes(cur, cur[n]); uint32_t *t = cur; cur = nxt; nxt = t; }
    }
}

/// @brief Single-thread kernel folding per-chunk CRCs into the CRC of the whole
/// stream, using crc(A||B) = shift(crc(A), len(B)) ^ crc(B). The two GF(2) shift
/// operators - @c d_acc for a full chunk and @c d_accLast for the final,
/// possibly shorter, chunk - are precomputed on the host, so this is just an
/// O(chunkCount) fold. Bit-identical to a serial crc32 over the concatenated
/// stream. (@c d_accLast equals @c d_acc when the last chunk is full.)
static __global__ void crc32CombineKernel(const uint32_t *d_chunkCRC, uint64_t chunkCount, const uint32_t *d_acc, const uint32_t *d_accLast, uint32_t *d_crc)
{
    uint32_t crc = d_chunkCRC[0];
    for (uint64_t i = 1; i < chunkCount; ++i) {
        const uint32_t *op = (i + 1 == chunkCount) ? d_accLast : d_acc;
        crc = crc32Gf2MatTimes(op, crc) ^ d_chunkCRC[i];
    }
    *d_crc = crc;
}

/// @brief Compute CRC32 checksum of 4K block
/// @param d_data device pointer to start of data
/// @param size number of bytes
/// @param d_lut Look-Up-Table for CRC32 computation
/// @param stream optional cuda stream (defaults to zero)
inline void blockedCRC32(const void *d_data, size_t size, const uint32_t *d_lut, uint32_t *d_crc, cudaStream_t stream)
{
    NANOVDB_ASSERT(d_data && d_lut && d_crc);
    static constexpr unsigned int threadsPerBlock = 128;// seems faster than the old value of 256!
    const uint64_t checksumCount = size >> NANOVDB_CRC32_LOG2_BLOCK_SIZE;// 4 KB (4096 byte)
    if (checksumCount == 0) {// as on the host: ~0 for no bytes, else the CRC of an empty block-checksum array, 0
        cudaCheck(cudaMemsetAsync(d_crc, size == 0 ? 0xFF : 0, sizeof(uint32_t), stream));
        return;
    }
    unique_ptr<uint32_t> buffer(checksumCount, stream);// for checksums of 4 KB blocks
    uint32_t *d_checksums = buffer.get();
    crc32SlicedKernel<<<blocksPerGrid(checksumCount, threadsPerBlock), threadsPerBlock, 0, stream>>>(
        d_data, d_checksums, checksumCount, NANOVDB_CRC32_LOG2_BLOCK_SIZE, size, d_lut);
    cudaCheckError();
    // CRC of the block-checksum array itself. The former single-thread pass
    // over checksumCount*4 bytes (megabytes for multi-GB grids) is replaced
    // by parallel per-chunk CRCs plus a GF(2) combine - bit-identical result.
    const uint64_t checksumBytes = checksumCount*sizeof(uint32_t);
    constexpr uint64_t log2ChunkSize = 12, chunkSize = uint64_t(1) << log2ChunkSize;
    if (checksumBytes <= 2*chunkSize) {// small: single-thread CRC is fine
        lambdaKernel<<<1, 1, 0, stream>>>(1, [=] __device__(size_t) {
            *d_crc = crc32((const uint8_t*)d_checksums, checksumBytes, d_lut);
        }); cudaCheckError();
    } else {
        const uint64_t chunkCount = checksumBytes >> log2ChunkSize;// final chunk absorbs the remainder
        const uint64_t lastChunkBytes = chunkSize + (checksumBytes - (chunkCount << log2ChunkSize));
        unique_ptr<uint32_t> chunkBuffer(chunkCount, stream);
        uint32_t *d_chunkCRC = chunkBuffer.get();
        crc32SlicedKernel<<<blocksPerGrid(chunkCount, threadsPerBlock), threadsPerBlock, 0, stream>>>(
            d_checksums, d_chunkCRC, chunkCount, log2ChunkSize, checksumBytes, d_lut);
        cudaCheckError();
        // Precompute the two GF(2) shift operators on the host (data-independent,
        // ~microseconds) and upload them, instead of rebuilding them on a single
        // device thread inside the combine - that build dominated the checksum
        // for small and medium grids.
        uint32_t hOps[64];
        crc32BuildShiftOp(hOps,      chunkSize      * 8ull);// operator for a full chunk
        crc32BuildShiftOp(hOps + 32, lastChunkBytes * 8ull);// operator for the last chunk
        unique_ptr<uint32_t> opBuffer(64, stream);
        uint32_t *d_ops = opBuffer.get();
        cudaCheck(cudaMemcpyAsync(d_ops, hOps, 64*sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        crc32CombineKernel<<<1, 1, 0, stream>>>(d_chunkCRC, chunkCount, d_ops, d_ops + 32, d_crc);
        cudaCheckError();
    }
}// void cudaBlockedCRC32(const void *d_data, size_t size, const uint32_t *d_lut, uint32_t *d_crc, cudaStream_t stream)

/// @brief Compute CRC32 checksum of 4K block
/// @param d_begin device pointer to start of data (inclusive)
/// @param d_end device pointer to end of data (exclusive)
/// @param d_lut pointer to Look-Up-Table for accelerated CRC32 computation
/// @param stream optional cuda stream (defaults to zero)
inline void blockedCRC32(const void *d_begin, const void *d_end, const uint32_t *d_lut, uint32_t *d_crc, cudaStream_t stream)
{
    blockedCRC32(d_begin, PtrDiff(d_end, d_begin), d_lut, d_crc, stream);
}

}// namespace util::cuda

namespace tools::cuda {

/// @brief
/// @param d_gridData
/// @param d_lut pointer to Look-Up-Table for accelerated CRC32 computation
/// @param d_crc
/// @param stream optional cuda stream (defaults to zero)
inline void crc32Head(const GridData *d_gridData, const uint32_t *d_lut, uint32_t *d_crc, cudaStream_t stream)
{
    NANOVDB_ASSERT(d_gridData && d_lut && d_crc);
    util::cuda::lambdaKernel<<<1, 1, 0, stream>>>(1, [=] __device__(size_t){*d_crc = tools::crc32Head(d_gridData, d_lut);});
}// void cudaCrc32Head(const GridData *d_gridData, const uint32_t *d_lut, uint32_t *d_crc, cudaStream_t stream)

/// @brief
/// @param d_gridData
/// @param gridData
/// @param d_lut pointer to Look-Up-Table for accelerated CRC32 computation
/// @param stream optional cuda stream (defaults to zero)
inline void crc32Tail(const GridData *d_gridData, const GridData *gridData, const uint32_t *d_lut, uint32_t *d_crc, cudaStream_t stream)
{
    NANOVDB_ASSERT(d_gridData && gridData && d_lut && d_crc);
    NANOVDB_ASSERT(gridData->mVersion > Version(32,6,0));
    const uint8_t *d_begin = (const uint8_t*)d_gridData;
    util::cuda::blockedCRC32(d_begin + sizeof(GridData) + sizeof(TreeData), d_begin + gridData->mGridSize, d_lut, d_crc, stream);
}

/// @brief
/// @tparam ValueT
/// @param d_grid
/// @param gridData
/// @param d_lut pointer to Look-Up-Table for accelerated CRC32 computation
/// @param d_crc
/// @param stream
template <typename ValueT>
void crc32TailOld(const NanoGrid<ValueT> *d_grid, const GridData *gridData, const uint32_t *d_lut, uint32_t *d_crc, cudaStream_t stream)
{
    static constexpr unsigned int threadsPerBlock = 128;// seems faster than the old value of 256!
    auto nodeMgrHandle = nanovdb::cuda::createNodeManager<ValueT>(d_grid, stream);
    auto *d_nodeMgr = nodeMgrHandle.template deviceMgr<ValueT>();
    NANOVDB_ASSERT(isAligned(d_nodeMgr));
    const uint32_t nodeCount[3]={gridData->template nodeCount<0>(), gridData->template nodeCount<1>(), gridData->template nodeCount<2>()};
    if (nodeCount[0] + nodeCount[1] + nodeCount[2] == 0) {// an empty grid: the CRC of zero bytes is 0
        cudaCheck(cudaMemsetAsync(d_crc, 0, sizeof(uint32_t), stream));
        return;
    }
    util::cuda::unique_ptr<uint32_t> d_checksumsUP(nodeCount[0]+nodeCount[1]+nodeCount[2], stream);
    uint32_t *d_checksums = d_checksumsUP.get(), *d_ptr = d_checksums;

    if (nodeCount[2]) {
        util::cuda::lambdaKernel<<<util::cuda::blocksPerGrid(nodeCount[2], threadsPerBlock), threadsPerBlock, 0, stream>>>(nodeCount[2], [=] __device__(size_t tid) {
            auto &node = d_nodeMgr->upper(uint32_t(tid));
            d_ptr[tid] = util::crc32((const uint8_t*)&node, node.memUsage(), d_lut);
        }); cudaCheckError();
    }

    d_ptr += nodeCount[2];
    if (nodeCount[1]) {
        util::cuda::lambdaKernel<<<util::cuda::blocksPerGrid(nodeCount[1], threadsPerBlock), threadsPerBlock, 0, stream>>>(nodeCount[1], [=] __device__(size_t tid) {
            auto &node = d_nodeMgr->lower(uint32_t(tid));
            d_ptr[tid] = util::crc32((const uint8_t*)&node, node.memUsage(), d_lut);
        }); cudaCheckError();
    }

    d_ptr += nodeCount[1];
    if (nodeCount[0]) {
        util::cuda::lambdaKernel<<<util::cuda::blocksPerGrid(nodeCount[0], threadsPerBlock), threadsPerBlock, 0, stream>>>(nodeCount[0], [=] __device__(size_t tid) {
            auto &node = d_nodeMgr->leaf(uint32_t(tid));
            d_ptr[tid] = util::crc32((const uint8_t*)&node, node.memUsage(), d_lut);
        }); cudaCheckError();
    }

    util::cuda::lambdaKernel<<<1, 1, 0, stream>>>(1, [=] __device__(size_t) {
        *d_crc = util::crc32(d_checksums, d_nodeMgr->tree().totalNodeCount()*sizeof(uint32_t), d_lut);
    }); cudaCheckError();
}// void cudaCrc32TailOld(const NanoGrid<ValueT> *d_grid, const GridData *gridData, uint32_t *d_lut, cudaStream_t stream)

struct Crc32TailOld {
    template <typename BuildT>
    static void known(const GridData *d_gridData, const GridData *gridData, const uint32_t *d_lut, uint32_t *d_crc, cudaStream_t stream)
    {
        crc32TailOld((const NanoGrid<BuildT>*)d_gridData, gridData, d_lut, d_crc, stream);
    }
    static void unknown(const GridData*, const GridData*, const uint32_t*, uint32_t*, cudaStream_t)
    {
        throw std::runtime_error("Cannot call Crc32TailOld with grid of unknown type");
    }
};// Crc32TailOld

/// @brief Compute the (2 x CRC32) checksum of the specified @c d_gridData on the device
/// @param d_gridData Device base pointer to the grid from which the checksum is computed.
/// @param mode Defines the mode of computation for the checksum.
/// @param stream CUDA stream on which the work runs. Unless @c mode is CheckMode::Empty,
///        the call synchronizes this stream before returning.
/// @return Return the (2 x CRC32) checksum of the specified @c d_gridData
inline Checksum evalChecksum(const GridData *d_gridData, CheckMode mode, cudaStream_t stream)
{
    NANOVDB_ASSERT(d_gridData);
    Checksum cs;
    if (mode != CheckMode::Empty) {
        auto d_lut = util::cuda::createCrc32Lut(1, stream);
        crc32Head(d_gridData, d_lut.get(), d_lut.get() + 256, stream);
        cudaCheck(cudaMemcpyAsync(&(cs.head()), d_lut.get() + 256, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        if (mode == CheckMode::Full) {
            const auto head = detail::copyGridHead(d_gridData, stream);
            const GridData *gridData = &head.grid;
            if (gridData->mVersion > Version(32,6,0)) {
                crc32Tail(d_gridData, gridData, d_lut.get(), d_lut.get() + 256, stream);
            } else {
                callNanoGrid<Crc32TailOld>(d_gridData, gridData, d_lut.get(), d_lut.get() + 256, stream);
            }
            cudaCheck(cudaMemcpyAsync(&(cs.tail()), d_lut.get() + 256, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        }
        cudaCheck(cudaStreamSynchronize(stream));// cs is returned to the host
    }
    return cs;
}

/// @brief Compute the (2 x CRC32) checksum of the specified @c d_grid on the device
/// @tparam BuildT Template parameter used to build NanoVDB grid.
/// @param d_grid Device pointer to the grid from which the checksum is computed.
/// @param mode Defines the mode of computation for the checksum.
/// @param stream CUDA stream on which the work runs (defaults to zero). Unless @c mode is CheckMode::Empty,
///        the call synchronizes this stream before returning.
/// @return Return the (2 x CRC32) checksum of the specified @c d_grid
template <typename BuildT>
Checksum evalChecksum(const NanoGrid<BuildT> *d_grid, CheckMode mode, cudaStream_t stream = 0)
{
    NANOVDB_ASSERT(d_grid);
    Checksum cs;
    if (mode != CheckMode::Empty) {
        auto d_lut = util::cuda::createCrc32Lut(1, stream);
        crc32Head(d_grid, d_lut.get(), d_lut.get() + 256, stream);
        cudaCheck(cudaMemcpyAsync(&(cs.head()), d_lut.get() + 256, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        if (mode == CheckMode::Full) {
            const auto head = detail::copyGridHead(d_grid->data(), stream);
            const GridData *gridData = &head.grid;
            if (gridData->mVersion > Version(32,6,0)) {
                crc32Tail(d_grid, gridData, d_lut.get(), d_lut.get() + 256, stream);
            } else {
                crc32TailOld(d_grid, gridData, d_lut.get(), d_lut.get() + 256, stream);
            }
            cudaCheck(cudaMemcpyAsync(&(cs.tail()), d_lut.get() + 256, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        }
        cudaCheck(cudaStreamSynchronize(stream));// cs is returned to the host
    }
    return cs;
}

/// @brief Return true if the checksum of @c d_gridData matches the expected
///        value already encoded into the grid's meta data.
/// @param d_gridData Device base pointer to the grid whose checksum is validated.
/// @param mode Defines the mode of computation for the checksum.
/// @param stream CUDA stream on which the work runs. Unless @c mode is CheckMode::Empty,
///        the call synchronizes this stream before returning.
inline bool validateChecksum(const GridData *d_gridData, CheckMode mode, cudaStream_t stream)
{
    NANOVDB_ASSERT(d_gridData);
    if (mode == CheckMode::Empty) return true;

    // Copy GridData and TreeData from the device to the host
    const auto head = detail::copyGridHead(d_gridData, stream);
    const GridData *gridData = &head.grid;
    if (gridData->mChecksum.isEmpty()) return true;// checksum is empty so nothing to check

    // Allocate device LUT for CRC32 computation
    auto d_lut = util::cuda::createCrc32Lut(1, stream);// unique pointer
    uint32_t crc = 0, *d_crc = d_lut.get() + 256;

    // Check head checksum
    crc32Head(d_gridData, d_lut.get(), d_crc, stream);
    cudaCheck(cudaMemcpyAsync(&crc, d_crc, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
    cudaCheck(cudaStreamSynchronize(stream));
    const bool checkHead = (crc == gridData->mChecksum.head());
    if (gridData->mChecksum.isHalf() || mode == CheckMode::Half || !checkHead) return checkHead;

    // Check tail checksum
    if (gridData->mVersion > Version(32,6,0)) {
        crc32Tail(d_gridData, gridData, d_lut.get(), d_crc, stream);
    } else {
        callNanoGrid<Crc32TailOld>(d_gridData, gridData, d_lut.get(), d_crc, stream);
    }
    cudaCheck(cudaMemcpyAsync(&crc, d_crc, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
    cudaCheck(cudaStreamSynchronize(stream));
    return crc == gridData->mChecksum.tail();
}// bool validateChecksum(const GridData *d_gridData, CheckMode mode, cudaStream_t stream)

/// @brief Return true if the checksum of @c d_grid matches the expected
///        value already encoded into the grid's meta data.
/// @tparam BuildT Template parameter used to build NanoVDB grid.
/// @param d_grid Device pointer to the grid whose checksum is validated.
/// @param mode Defines the mode of computation for the checksum.
/// @param stream CUDA stream on which the work runs (defaults to zero). Unless @c mode is CheckMode::Empty,
///        the call synchronizes this stream before returning.
template <typename BuildT>
bool validateChecksum(const NanoGrid<BuildT> *d_grid, CheckMode mode, cudaStream_t stream = 0)
{
    NANOVDB_ASSERT(d_grid);
    if (mode == CheckMode::Empty) return true;

    // Copy GridData and TreeData from the device to the host
    const auto head = detail::copyGridHead(d_grid->data(), stream);
    const GridData *gridData = &head.grid;
    if (gridData->mChecksum.isEmpty()) return true;// checksum is empty so nothing to check

    // Allocate device LUT for CRC32 computation
    auto d_lut = util::cuda::createCrc32Lut(1, stream);// unique pointer
    uint32_t crc = 0, *d_crc = d_lut.get() + 256;

    // Check head checksum
    crc32Head(d_grid, d_lut.get(), d_crc, stream);
    cudaCheck(cudaMemcpyAsync(&crc, d_crc, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
    cudaCheck(cudaStreamSynchronize(stream));
    const bool checkHead = (crc == gridData->mChecksum.head());
    if (gridData->mChecksum.isHalf() || mode == CheckMode::Half || !checkHead) return checkHead;

    // Check tail checksum
    if (gridData->mVersion > Version(32,6,0)) {
        crc32Tail(d_grid, gridData, d_lut.get(), d_crc, stream);
    } else {
        crc32TailOld(d_grid, gridData, d_lut.get(), d_crc, stream);
    }
    cudaCheck(cudaMemcpyAsync(&crc, d_crc, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
    cudaCheck(cudaStreamSynchronize(stream));
    return crc == gridData->mChecksum.tail();
}// bool validateChecksum(const NanoGrid<BuildT> *d_grid, CheckMode mode, cudaStream_t stream)

/// @brief Extract the checksum of a device grid
/// @param d_gridData Device pointer to grid with a checksum
/// @param stream CUDA stream on which the copy runs. The call synchronizes this stream before returning.
inline Checksum getChecksum(const GridData *d_gridData, cudaStream_t stream)
{
    NANOVDB_ASSERT(d_gridData);
    Checksum cs;
    cudaCheck(cudaMemcpyAsync(&cs, (const uint8_t*)d_gridData + 8, sizeof(cs), cudaMemcpyDeviceToHost, stream));
    cudaCheck(cudaStreamSynchronize(stream));
    return cs;
}

/// @brief Update the checksum of a device grid
/// @param d_gridData Non-null device pointer to a complete grid, i.e. GridData followed by TreeData and the rest of the grid.
/// @param mode Mode of computation for the checksum. CheckMode::Empty leaves the grid unchanged.
/// @param stream CUDA stream on which the work runs. With CheckMode::Full the call synchronizes this stream
///        to read the grid header on the host; the checksum itself is written asynchronously on @c stream.
inline void updateChecksum(GridData *d_gridData, CheckMode mode, cudaStream_t stream)
{
    NANOVDB_ASSERT(d_gridData);
    if (mode == CheckMode::Empty) return;

    // Allocate device LUT for CRC32 computation
    auto d_lut = util::cuda::createCrc32Lut(0, stream);// unique pointers

    // Update head checksum
    crc32Head(d_gridData, d_lut.get(), (uint32_t*)d_gridData + 2, stream);

    if (mode == CheckMode::Half) return;

    // Copy GridData and TreeData from the device to the host
    const auto head = detail::copyGridHead(d_gridData, stream);
    const GridData *gridData = &head.grid;

    // Update tail checksum
    uint32_t *d_tail = (uint32_t*)d_gridData + 3;
    if (gridData->mVersion > Version(32,6,0)) {
        crc32Tail(d_gridData, gridData, d_lut.get(), d_tail, stream);
    } else {
        callNanoGrid<Crc32TailOld>(d_gridData, gridData, d_lut.get(), d_tail, stream);
    }
}// void updateChecksum(GridData *d_gridData, CheckMode mode, cudaStream_t stream)

/// @brief Update the checksum of a device grid
/// @tparam ValueT Template parameter used to build NanoVDB grid.
/// @param d_grid Non-null device pointer to a complete grid.
/// @param mode Mode of computation for the checksum. CheckMode::Empty leaves the grid unchanged.
/// @param stream CUDA stream on which the work runs (defaults to zero). With CheckMode::Full the call synchronizes this stream
///        to read the grid header on the host; the checksum itself is written asynchronously on @c stream.
template <typename ValueT>
void updateChecksum(NanoGrid<ValueT> *d_grid, CheckMode mode, cudaStream_t stream = 0)
{
    NANOVDB_ASSERT(d_grid);
    if (mode == CheckMode::Empty) return;

    // Allocate device LUT for CRC32 computation
    auto d_lut = util::cuda::createCrc32Lut(0, stream);// unique pointers

    // Update head checksum
    cuda::crc32Head(d_grid, d_lut.get(), (uint32_t*)d_grid + 2, stream);
    if (mode == CheckMode::Half) return;

    // Copy GridData and TreeData from the device to the host
    const auto head = detail::copyGridHead(d_grid->data(), stream);
    const GridData *gridData = &head.grid;

    // Update tail checksum
    uint32_t *d_tail = (uint32_t*)d_grid + 3;
    if (gridData->mVersion > Version(32,6,0)) {
        crc32Tail(d_grid->data(), gridData, d_lut.get(), d_tail, stream);
    } else {
        crc32TailOld(d_grid, gridData, d_lut.get(), d_tail, stream);
    }
}

}// namespace tools::cuda // ================================================

}// namespace nanovdb // ====================================================

#undef NANOVDB_TOOLS_CUDA_GRIDCHECKSUM_DEFERS_GRIDHANDLE_CUH
#if defined(__CUDACC__) && !defined(NANOVDB_CUDA_HANDLESTORAGE_DEFERS_GRIDHANDLE_CUH)
#include <nanovdb/cuda/GridHandle.cuh>
#endif

#endif // NANOVDB_TOOLS_CUDA_GRIDCHECKSUM_CUH_HAS_BEEN_INCLUDED
