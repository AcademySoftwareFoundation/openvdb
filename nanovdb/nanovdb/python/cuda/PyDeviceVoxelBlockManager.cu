// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifdef NANOVDB_USE_CUDA

#include "PyDeviceVoxelBlockManager.h"
#include "PyCudaUtil.h"
#include "PyDeviceArray.h"
#include "PyDeviceGridHandle.h"
#include "PyStream.h"
#include "../PyDeviceGrid.h"

#include <nanobind/ndarray.h>

#include <nanovdb/NanoVDB.h>
#include <nanovdb/cuda/Buffer.h>
#include <nanovdb/tools/VoxelBlockManager.h>
#include <nanovdb/tools/cuda/VoxelBlockManager.cuh>

#include <algorithm> // for std::min
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits> // for std::integral_constant
#include <utility>

namespace nb = nanobind;
using namespace nb::literals;

namespace pynanovdb {

namespace {

using OnIndexDeviceGrid = DeviceGrid<nanovdb::ValueOnIndex>;
using DeviceBufferT = nanovdb::cuda::Buffer<std::byte>;
using VBMHandleT = nanovdb::tools::VoxelBlockManagerHandle<DeviceBufferT>;

[[noreturn]] void fail(const char* caller, const std::string& message)
{
    throw nb::value_error((std::string(caller) + ": " + message).c_str());
}

// The four block widths bound, as in the host bindings (BlockWidth 64 to 512).
void requireLog2BlockWidth(const char* caller, int log2BlockWidth)
{
    if (log2BlockWidth < 6 || log2BlockWidth > 9)
        fail(caller, "log2BlockWidth must be 6, 7, 8 or 9 (BlockWidth 64, 128, 256 or 512)");
}

template<typename F>
auto dispatchLog2BlockWidth(int log2BlockWidth, F&& fn)
{
    switch (log2BlockWidth) {
    case 6: return fn(std::integral_constant<int, 6>{});
    case 7: return fn(std::integral_constant<int, 7>{});
    case 8: return fn(std::integral_constant<int, 8>{});
    default: return fn(std::integral_constant<int, 9>{});
    }
}

// Sets *found if any of the grid's leaves has no active voxel.
__global__ void emptyLeafKernel(const nanovdb::NanoGrid<nanovdb::ValueOnIndex>* grid, uint32_t leafCount, int* found)
{
    const auto* leaves = grid->tree().template getFirstNode<0>();
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < leafCount; i += blockDim.x * gridDim.x) {
        if (leaves[i].data()->valueCount() == 0) *found = 1;
    }
}

// Whether the grid has a leaf with no active voxel. A kernel checks once per
// grid and the grid's storage keeps the answer, so only the first call waits.
bool hasEmptyLeaves(const char* caller, const OnIndexDeviceGrid& grid, cudaStream_t stream)
{
    if (const auto known = grid.storage->emptyLeaves(grid.index)) return *known;
    bool found = false;
    if (const uint32_t leafCount = grid.counts.nodeCount[0]) {
        DeviceBufferT flag(stream, sizeof(int), nanovdb::cuda::noInit);
        checkCuda(cudaMemsetAsync(flag.data(), 0, sizeof(int), stream), caller);
        constexpr unsigned threads = 256;
        const unsigned     blocks = unsigned(std::min<uint64_t>((uint64_t(leafCount) + threads - 1) / threads, 4096));
        emptyLeafKernel<<<blocks, threads, 0, stream>>>(grid.grid(), leafCount, reinterpret_cast<int*>(flag.data()));
        checkLaunch(caller);
        found = readDevice<int>(flag.data(), stream, caller) != 0;
    }
    grid.storage->setEmptyLeaves(grid.index, found);
    return found;
}

// The device VBM addresses active voxels by value index 1..activeVoxelCount in
// leaf order, which needs one value index per active voxel plus the background
// (no stats, tile values or active tiles) and no empty leaves. The rest of the
// layout, sequential leaves, holds for every OnIndex grid NanoVDB builds.
const GridCounts& requireVoxelBlockManagerGrid(const char* caller, const OnIndexDeviceGrid& grid, cudaStream_t stream)
{
    const GridCounts& counts = grid.counts;
    if (counts.valueCount() != counts.activeVoxelCount + 1) {
        fail(caller, "the grid has " + std::to_string(counts.valueCount()) + " value indices for " +
                         std::to_string(counts.activeVoxelCount) +
                         " active voxels; it needs exactly one per active voxel plus the background, so no stats, "
                         "tile values or active tiles. Use voxelsToOnIndexGrid, or createNanoGridOnIndex(src, "
                         "includeStats=False, includeTiles=False) on a source without active tiles");
    }
    if (hasEmptyLeaves(caller, grid, stream)) fail(caller, "the grid has leaves with no active voxels");
    return counts;
}

void requireRows(const char* caller, const char* name, size_t rows, uint64_t valueCount)
{
    if (rows < valueCount) {
        fail(caller, std::string(name) + " has " + std::to_string(rows) + " rows but the grid has " +
                         std::to_string(valueCount) + " value indices; it needs one row for each");
    }
}

// The gathers read values while they write out, so the two must not share memory.
template<typename T>
void requireDisjoint(const char* caller, const T* values, size_t valueCount, const T* out, size_t outCount)
{
    const uintptr_t v = reinterpret_cast<uintptr_t>(values), o = reinterpret_cast<uintptr_t>(out);
    if (v < o + outCount * sizeof(T) && o < v + valueCount * sizeof(T)) fail(caller, "values and out must not overlap");
}

// Kernels launch one thread block per voxel block.
void requireLaunchable(const char* caller, uint64_t blocks)
{
    if (blocks > uint64_t(INT32_MAX)) fail(caller, "too many voxel blocks for one launch; use a larger log2BlockWidth");
}

// A built VBM that shares its buffers with the read-only DeviceArray views of them.
struct PyDeviceVBMHandle
{
    std::shared_ptr<VBMHandleT>       handle; // null when empty
    std::shared_ptr<const ReadyEvent> ready; // marks the build, for a returned VBM
    int                               log2BlockWidth = 6;
    int                               blockWidth = 64;
    int                               jumpMapLength = 1;
    int                               device = -1;

    uint64_t blockCount() const { return handle ? handle->blockCount() : 0; }
    uint64_t firstOffset() const { return handle ? handle->firstOffset() : 0; }
    uint64_t lastOffset() const { return handle ? handle->lastOffset() : 0; }

    template<typename T>
    DeviceArray view(const T* data, std::vector<size_t> shape) const
    {
        return DeviceArray::view(std::shared_ptr<void>(handle, const_cast<T*>(data)), data, std::move(shape), device, true,
                                 ready);
    }
};

// Who frees a VBM's buffers: the call's stream when the call ends, after the
// kernels that read it, or for a VBM returned to Python the legacy default
// stream, after the build. Consumers of its exports keep it alive until their
// own work is done.
enum class VBMLifetime { Call, Returned };

// Builds the VBM of the active voxels [firstOffset, lastOffset] of a grid
// checked by requireVoxelBlockManagerGrid, on the current device and @a stream.
template<int Log2BlockWidth>
PyDeviceVBMHandle build(const char* caller, const OnIndexDeviceGrid& grid, const GridCounts& counts, uint64_t firstOffset,
                        uint64_t lastOffset, uint64_t nBlocks, cudaStream_t stream, VBMLifetime lifetime)
{
    using Base = nanovdb::tools::VoxelBlockManagerBase<Log2BlockWidth>;
    constexpr uint64_t BlockWidth = Base::BlockWidth;
    constexpr uint64_t JumpMapLength = Base::JumpMapLength;

    PyDeviceVBMHandle result;
    result.log2BlockWidth = Log2BlockWidth;
    result.blockWidth = int(BlockWidth);
    result.jumpMapLength = int(JumpMapLength);
    result.device = grid.device;
    if (firstOffset != 0 && ((firstOffset - 1) & (BlockWidth - 1)) != 0)
        fail(caller, "firstOffset must be 1 more than a multiple of the block width; pass 0 for 1");
    if (lastOffset > counts.activeVoxelCount) {
        fail(caller, "lastOffset is " + std::to_string(lastOffset) + " but the grid has only " +
                         std::to_string(counts.activeVoxelCount) + " active voxels");
    }
    const bool defaulted = firstOffset == 0 && lastOffset == 0;
    if (firstOffset == 0) firstOffset = 1;
    if (lastOffset == 0) lastOffset = counts.activeVoxelCount;
    if (lastOffset < firstOffset) {
        if (defaulted) return result; // an empty grid
        fail(caller, "lastOffset must not be less than firstOffset");
    }
    const uint64_t minBlocks = (lastOffset - firstOffset + BlockWidth) >> Log2BlockWidth;
    if (nBlocks != 0 && nBlocks < minBlocks)
        fail(caller, "nBlocks must be at least " + std::to_string(minBlocks) + " to cover the offsets; pass 0 for that");
    if (nBlocks > uint64_t(INT32_MAX)) fail(caller, "nBlocks must be at most 2^31 - 1");
    if (nBlocks == 0) nBlocks = minBlocks;
    requireLaunchable(caller, nBlocks);

    DeviceBufferT firstLeafID(stream, nBlocks * sizeof(uint32_t), nanovdb::cuda::noInit);
    DeviceBufferT jumpMap(stream, nBlocks * JumpMapLength * sizeof(uint64_t), nanovdb::cuda::noInit);
    if (lifetime == VBMLifetime::Returned) {
        firstLeafID.set_stream(cudaStream_t(0));
        jumpMap.set_stream(cudaStream_t(0));
    }
    VBMHandleT handle(std::move(firstLeafID), std::move(jumpMap), nBlocks, firstOffset, lastOffset);
    try {
        nanovdb::tools::cuda::buildVoxelBlockManager<Log2BlockWidth>(grid.grid(), handle, stream);
        checkLaunch(caller);
    } catch (...) {
        // Buffers set to free on the legacy stream must not overtake the build.
        if (lifetime == VBMLifetime::Returned) reportCuda(cudaStreamSynchronize(stream), caller);
        throw;
    }
    if (lifetime == VBMLifetime::Call) {
        result.handle = std::make_shared<VBMHandleT>(std::move(handle));
    } else {
        result.handle = shareOnDevice(std::move(handle), grid.device, stream, caller);
        result.ready = std::make_shared<const ReadyEvent>(stream, caller);
    }
    return result;
}

// out[k, j] = values[the value index of spoke j of the voxel with value index k],
// where spoke j = (di+1)*9 + (dj+1)*3 + (dk+1) over the 3x3x3 neighborhood.
template<int Log2BlockWidth, typename T>
__global__ void gatherBoxStencilKernel(const nanovdb::NanoGrid<nanovdb::ValueOnIndex>* grid, const uint32_t* firstLeafID,
                                       const uint64_t* jumpMap, uint64_t firstOffset, const T* values, T* out)
{
    using VBM = nanovdb::tools::cuda::VoxelBlockManager<Log2BlockWidth>;
    uint32_t leafIndex;
    uint16_t voxelOffset;
    VBM::template decodeInverseMap<nanovdb::ValueOnIndex>(grid, firstLeafID[blockIdx.x], &jumpMap[uint64_t(blockIdx.x) * VBM::JumpMapLength],
                                                          firstOffset + uint64_t(blockIdx.x) * VBM::BlockWidth, threadIdx.x, leafIndex,
                                                          voxelOffset);
    if (leafIndex == VBM::UnusedLeafIndex) return;
    uint64_t stencil[27];
    VBM::template computeBoxStencil<nanovdb::ValueOnIndex>(grid, leafIndex, voxelOffset, stencil);
    const uint64_t center = stencil[13];
    for (int j = 0; j < 27; ++j) out[center * 27 + j] = values[stencil[j]]; // index 0 reads the background
}

// out[k] = the index-space coordinate of the voxel with value index k.
template<int Log2BlockWidth>
__global__ void activeVoxelCoordsKernel(const nanovdb::NanoGrid<nanovdb::ValueOnIndex>* grid, const uint32_t* firstLeafID,
                                        const uint64_t* jumpMap, uint64_t firstOffset, int32_t* out)
{
    using VBM = nanovdb::tools::cuda::VoxelBlockManager<Log2BlockWidth>;
    uint32_t leafIndex;
    uint16_t voxelOffset;
    VBM::template decodeInverseMap<nanovdb::ValueOnIndex>(grid, firstLeafID[blockIdx.x], &jumpMap[uint64_t(blockIdx.x) * VBM::JumpMapLength],
                                                          firstOffset + uint64_t(blockIdx.x) * VBM::BlockWidth, threadIdx.x, leafIndex,
                                                          voxelOffset);
    if (leafIndex == VBM::UnusedLeafIndex) return;
    const auto&          leaf = grid->tree().template getFirstNode<0>()[leafIndex];
    const nanovdb::Coord ijk = leaf.offsetToGlobalCoord(voxelOffset);
    const uint64_t       index = leaf.getValue(voxelOffset);
    out[index * 3 + 0] = ijk[0];
    out[index * 3 + 1] = ijk[1];
    out[index * 3 + 2] = ijk[2];
}

template<typename T>
void defineGatherBoxStencil(nb::module_& m)
{
    m.def(
        "gatherBoxStencil",
        [](const OnIndexDeviceGrid& grid, nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cuda> values,
           nb::ndarray<T, nb::shape<-1, 27>, nb::c_contig, nb::device::cuda> out, int log2BlockWidth, StreamArg stream) {
            constexpr const char* caller = "gatherBoxStencil";
            requireLog2BlockWidth(caller, log2BlockWidth);
            if (values.device_id() != grid.device || out.device_id() != grid.device) fail(caller, "the arrays must be on the grid's device");
            requireDisjoint(caller, values.data(), values.shape(0), out.data(), out.size());
            DeviceGridScope        scope(grid, caller);
            nb::gil_scoped_release release;
            const cudaStream_t     s = scope.stream(stream);
            const GridCounts&      counts = requireVoxelBlockManagerGrid(caller, grid, s);
            requireRows(caller, "values", values.shape(0), counts.valueCount());
            requireRows(caller, "out", out.shape(0), counts.valueCount());
            dispatchLog2BlockWidth(log2BlockWidth, [&](auto width) {
                constexpr int LBW = decltype(width)::value;
                const auto    vbm = build<LBW>(caller, grid, counts, 0, 0, 0, s, VBMLifetime::Call);
                if (const auto blocks = vbm.blockCount()) {
                    gatherBoxStencilKernel<LBW, T><<<unsigned(blocks), nanovdb::tools::cuda::VoxelBlockManager<LBW>::BlockWidth, 0, s>>>(
                        grid.grid(), vbm.handle->deviceFirstLeafID(), vbm.handle->deviceJumpMap(), vbm.firstOffset(),
                        values.data(), out.data());
                }
                checkLaunch(caller);
                return 0;
            });
        },
        "grid"_a, "values"_a, "out"_a, "log2BlockWidth"_a = 9, "stream"_a = nb::none(),
        "Gather the 3x3x3 neighborhood of every active voxel of an OnIndex device grid "
        "into a dense table, so array libraries can run stencils without walking the "
        "tree. values is a 1-D CUDA array indexed by value index (row 0 the "
        "background); out, an (N, 27) CUDA array with a row per value index, gets "
        "out[k, j] = the value at spoke j = (di+1)*9 + (dj+1)*3 + (dk+1) of voxel k, so "
        "column 13 is the voxel itself and columns 4, 10, 12, 14, 16 and 22 its faces. "
        "Inactive neighbors read values[0]. The grid must suit a VoxelBlockManager (see "
        "buildVoxelBlockManager). log2BlockWidth sets the block width of the "
        "VoxelBlockManager built internally. Queues the work on stream and returns without waiting for it."
        " The first call on a grid waits once, to check it for empty leaves.");
}

// The spokes a gatherBoxStencilColumns call keeps, passed to the kernel by value.
struct ColumnSpokes
{
    int count;     // the spokes kept, 1 to 27
    int spoke[27]; // the first count entries are used
};

// out[k, c] = values[the value index of spoke spokes.spoke[c] of the voxel with
// value index k], for the K chosen spokes.
template<int Log2BlockWidth, typename T>
__global__ void gatherBoxStencilColumnsKernel(const nanovdb::NanoGrid<nanovdb::ValueOnIndex>* grid, const uint32_t* firstLeafID,
                                              const uint64_t* jumpMap, uint64_t firstOffset, const T* values, T* out,
                                              ColumnSpokes spokes)
{
    using VBM = nanovdb::tools::cuda::VoxelBlockManager<Log2BlockWidth>;
    uint32_t leafIndex;
    uint16_t voxelOffset;
    VBM::template decodeInverseMap<nanovdb::ValueOnIndex>(grid, firstLeafID[blockIdx.x], &jumpMap[uint64_t(blockIdx.x) * VBM::JumpMapLength],
                                                          firstOffset + uint64_t(blockIdx.x) * VBM::BlockWidth, threadIdx.x, leafIndex,
                                                          voxelOffset);
    if (leafIndex == VBM::UnusedLeafIndex) return;
    uint64_t stencil[27];
    VBM::template computeBoxStencil<nanovdb::ValueOnIndex>(grid, leafIndex, voxelOffset, stencil);
    const uint64_t center = stencil[13];
    for (int c = 0; c < spokes.count; ++c) out[center * spokes.count + c] = values[stencil[spokes.spoke[c]]]; // index 0 reads the background
}

template<typename T>
void defineGatherBoxStencilColumns(nb::module_& m)
{
    m.def(
        "gatherBoxStencilColumns",
        [](const OnIndexDeviceGrid& grid, nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cuda> values,
           nb::ndarray<T, nb::ndim<2>, nb::c_contig, nb::device::cuda> out,
           nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> spokes, int log2BlockWidth, StreamArg stream) {
            constexpr const char* caller = "gatherBoxStencilColumns";
            requireLog2BlockWidth(caller, log2BlockWidth);
            if (spokes.shape(0) < 1 || spokes.shape(0) > 27) fail(caller, "spokes must hold 1 to 27 spoke indices");
            if (out.shape(1) != spokes.shape(0)) fail(caller, "out needs one column per spoke");
            ColumnSpokes chosen{};
            chosen.count = int(spokes.shape(0));
            for (int c = 0; c < chosen.count; ++c) {
                if (spokes.data()[c] < 0 || spokes.data()[c] >= 27) fail(caller, "each spoke must be in [0, 27)");
                chosen.spoke[c] = spokes.data()[c];
            }
            if (values.device_id() != grid.device || out.device_id() != grid.device) fail(caller, "values and out must be on the grid's device");
            requireDisjoint(caller, values.data(), values.shape(0), out.data(), out.size());
            DeviceGridScope        scope(grid, caller);
            nb::gil_scoped_release release;
            const cudaStream_t     s = scope.stream(stream);
            const GridCounts&      counts = requireVoxelBlockManagerGrid(caller, grid, s);
            requireRows(caller, "values", values.shape(0), counts.valueCount());
            requireRows(caller, "out", out.shape(0), counts.valueCount());
            dispatchLog2BlockWidth(log2BlockWidth, [&](auto width) {
                constexpr int LBW = decltype(width)::value;
                const auto    vbm = build<LBW>(caller, grid, counts, 0, 0, 0, s, VBMLifetime::Call);
                if (const auto blocks = vbm.blockCount()) {
                    gatherBoxStencilColumnsKernel<LBW, T><<<unsigned(blocks), nanovdb::tools::cuda::VoxelBlockManager<LBW>::BlockWidth, 0, s>>>(
                        grid.grid(), vbm.handle->deviceFirstLeafID(), vbm.handle->deviceJumpMap(), vbm.firstOffset(),
                        values.data(), out.data(), chosen);
                }
                checkLaunch(caller);
                return 0;
            });
        },
        "grid"_a, "values"_a, "out"_a, "spokes"_a, "log2BlockWidth"_a = 9, "stream"_a = nb::none(),
        "Like gatherBoxStencil, but keeps only the chosen spokes, so the table is "
        "(N, K) instead of (N, 27): out[k, c] is the value at spoke spokes[c] of voxel "
        "k. spokes is a 1-D host int32 array of 1 to 27 spoke indices in [0, 27), "
        "where spoke j = (di+1)*9 + (dj+1)*3 + (dk+1) and 13 is the voxel itself. "
        "Inactive neighbors read values[0]. Queues the work on stream and returns without waiting for it."
        " The first call on a grid waits once, to check it for empty leaves.");
}

} // namespace

void defineDeviceVoxelBlockManager(nb::module_& m)
{
    nb::class_<PyDeviceVBMHandle>(m, "DeviceVoxelBlockManagerHandle",
        "The device-side firstLeafID and jumpMap arrays of a VoxelBlockManager, built "
        "by nanovdb.tools.cuda.buildVoxelBlockManager, for decoding in your own CUDA "
        "kernels with <nanovdb/tools/cuda/VoxelBlockManager.cuh>.")
        .def(nb::init<>(), "An empty handle.")
        .def("blockCount", &PyDeviceVBMHandle::blockCount, "Number of voxel blocks.")
        .def("firstOffset", &PyDeviceVBMHandle::firstOffset, "Value index of the first active voxel covered.")
        .def("lastOffset", &PyDeviceVBMHandle::lastOffset, "Value index of the last active voxel covered.")
        .def("reset", [](PyDeviceVBMHandle& h) { h.handle.reset(); },
             "Release the arrays; views returned earlier keep them alive.")
        .def_prop_ro("log2BlockWidth", [](const PyDeviceVBMHandle& h) { return h.log2BlockWidth; },
                     "Log2 of the block width the handle was built with.")
        .def_prop_ro("blockWidth", [](const PyDeviceVBMHandle& h) { return h.blockWidth; },
                     "Active voxels per block (64, 128, 256 or 512).")
        .def_prop_ro("jumpMapLength", [](const PyDeviceVBMHandle& h) { return h.jumpMapLength; },
                     "uint64 jumpMap words per block (blockWidth / 64).")
        .def("__bool__", [](const PyDeviceVBMHandle& h) { return h.blockCount() > 0; }, nb::is_operator())
        .def("firstLeafID",
             [](const PyDeviceVBMHandle& h) {
                 return h.view(h.handle ? h.handle->deviceFirstLeafID() : nullptr, {size_t(h.blockCount())});
             },
             "The (blockCount,) uint32 firstLeafID array as a read-only DeviceArray, "
             "which keeps the arrays alive; its data() is the device pointer to pass "
             "to a kernel.")
        .def("jumpMap",
             [](const PyDeviceVBMHandle& h) {
                 return h.view(h.handle ? h.handle->deviceJumpMap() : nullptr, {size_t(h.blockCount()), size_t(h.jumpMapLength)});
             },
             "The (blockCount, jumpMapLength) uint64 jumpMap array as a read-only "
             "DeviceArray, which keeps the arrays alive.");

    m.def(
        "buildVoxelBlockManager",
        [](const OnIndexDeviceGrid& grid, int log2BlockWidth, uint64_t firstOffset, uint64_t lastOffset, uint64_t nBlocks,
           StreamArg stream) {
            constexpr const char* caller = "buildVoxelBlockManager";
            requireLog2BlockWidth(caller, log2BlockWidth);
            DeviceGridScope        scope(grid, caller);
            nb::gil_scoped_release release;
            const cudaStream_t     s = scope.stream(stream);
            const GridCounts&      counts = requireVoxelBlockManagerGrid(caller, grid, s);
            return dispatchLog2BlockWidth(log2BlockWidth, [&](auto width) {
                return build<decltype(width)::value>(caller, grid, counts, firstOffset, lastOffset, nBlocks, s,
                                                     VBMLifetime::Returned);
            });
        },
        "grid"_a, "log2BlockWidth"_a = 6, "firstOffset"_a = 0, "lastOffset"_a = 0, "nBlocks"_a = 0, "stream"_a = nb::none(),
        "Device counterpart of nanovdb.tools.buildVoxelBlockManager for an OnIndex "
        "device grid. The grid needs exactly one value index per active voxel plus "
        "the background, as voxelsToOnIndexGrid and createNanoGridOnIndex(src, "
        "includeStats=False, includeTiles=False) give for a source without active "
        "tiles, and no empty leaves; otherwise raises ValueError. Pass 0 for "
        "firstOffset, lastOffset and nBlocks to cover the whole grid with the fewest "
        "blocks. A nonzero firstOffset must be 1 more than a multiple of the block "
        "width, lastOffset must lie between firstOffset and activeVoxelCount, and "
        "nBlocks must cover the offsets and be below 2^31. stream is a CUDA stream: "
        "an int cudaStream_t handle, a CuPy or PyTorch stream, or None for "
        "nanovdb.cuda.currentStream(). Queues the work on stream and returns without "
        "waiting for it; the arrays' exports order their consumers after it."
        " The first call on a grid waits once, to check it for empty leaves.");

    defineGatherBoxStencil<float>(m);
    defineGatherBoxStencil<double>(m);
    defineGatherBoxStencil<int32_t>(m);
    defineGatherBoxStencil<uint32_t>(m);
    defineGatherBoxStencilColumns<float>(m);
    defineGatherBoxStencilColumns<double>(m);
    defineGatherBoxStencilColumns<int32_t>(m);
    defineGatherBoxStencilColumns<uint32_t>(m);

    m.def(
        "activeVoxelCoords",
        [](const OnIndexDeviceGrid& grid, nb::ndarray<int32_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cuda> out,
           int log2BlockWidth, StreamArg stream) {
            constexpr const char* caller = "activeVoxelCoords";
            requireLog2BlockWidth(caller, log2BlockWidth);
            if (out.device_id() != grid.device) fail(caller, "out must be on the grid's device");
            DeviceGridScope        scope(grid, caller);
            nb::gil_scoped_release release;
            const cudaStream_t     s = scope.stream(stream);
            const GridCounts&      counts = requireVoxelBlockManagerGrid(caller, grid, s);
            requireRows(caller, "out", out.shape(0), counts.valueCount());
            dispatchLog2BlockWidth(log2BlockWidth, [&](auto width) {
                constexpr int LBW = decltype(width)::value;
                const auto    vbm = build<LBW>(caller, grid, counts, 0, 0, 0, s, VBMLifetime::Call);
                if (const auto blocks = vbm.blockCount()) {
                    activeVoxelCoordsKernel<LBW><<<unsigned(blocks), nanovdb::tools::cuda::VoxelBlockManager<LBW>::BlockWidth, 0, s>>>(
                        grid.grid(), vbm.handle->deviceFirstLeafID(), vbm.handle->deviceJumpMap(), vbm.firstOffset(), out.data());
                }
                checkLaunch(caller);
                return 0;
            });
        },
        "grid"_a, "out"_a, "log2BlockWidth"_a = 9, "stream"_a = nb::none(),
        "Write the index-space coordinate of every active voxel of an OnIndex device "
        "grid into out, an (N, 3) int32 CUDA array with a row per value index: out[k] "
        "is the coordinate of the voxel with value index k; row 0 is left unchanged. "
        "The grid must suit a VoxelBlockManager (see buildVoxelBlockManager). Queues the "
        "work on stream and returns without waiting for it."
        " The first call on a grid waits once, to check it for empty leaves.");
}

} // namespace pynanovdb

#endif // NANOVDB_USE_CUDA
