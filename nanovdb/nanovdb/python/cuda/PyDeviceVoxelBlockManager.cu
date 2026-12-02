// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifdef NANOVDB_USE_CUDA

#include "PyDeviceVoxelBlockManager.h"
#include "PyCudaUtil.h"
#include "PyDeviceArray.h"
#include "../PyDeviceGrid.h"

#include <nanobind/ndarray.h>

#include <nanovdb/NanoVDB.h>
#include <nanovdb/cuda/Buffer.h>
#include <nanovdb/tools/VoxelBlockManager.h>
#include <nanovdb/tools/cuda/VoxelBlockManager.cuh>
#include <nanovdb/util/cuda/DeviceGridTraits.cuh>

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
using Traits = nanovdb::util::cuda::DeviceGridTraits<nanovdb::ValueOnIndex>;

// The four block widths bound, as in the host bindings (BlockWidth 64 to 512).
template<typename F>
auto dispatchLog2BlockWidth(int log2BlockWidth, F&& fn)
{
    switch (log2BlockWidth) {
    case 6: return fn(std::integral_constant<int, 6>{});
    case 7: return fn(std::integral_constant<int, 7>{});
    case 8: return fn(std::integral_constant<int, 8>{});
    case 9: return fn(std::integral_constant<int, 9>{});
    default: throw nb::value_error("VoxelBlockManager: log2BlockWidth must be 6, 7, 8 or 9 (BlockWidth 64, 128, 256 or 512)");
    }
}

[[noreturn]] void fail(const char* caller, const std::string& message)
{
    throw nb::value_error((std::string(caller) + ": " + message).c_str());
}

// The device VBM addresses active voxels by value index 1..activeVoxelCount,
// which holds only for a grid without stats or tile values. (The full leaf
// layout check, isVoxelBlockManagerCompatible, needs a host grid.)
// Returns the grid's value count.
uint64_t requireContiguousIndices(const char* caller, const OnIndexDeviceGrid& grid, cudaStream_t stream)
{
    const uint64_t valueCount = Traits::getValueCount(grid.grid(), stream);
    const uint64_t activeCount = Traits::getActiveVoxelCount(grid.grid(), stream);
    if (valueCount != activeCount + 1) {
        fail(caller, "the grid has " + std::to_string(valueCount) + " value indices for " + std::to_string(activeCount) +
                         " active voxels; it needs exactly one per active voxel plus the background, so no stats, "
                         "tile values or active tiles. Use voxelsToOnIndexGrid, or createNanoGridOnIndex(src, "
                         "includeStats=False, includeTiles=False) on a source without active tiles");
    }
    return valueCount;
}

void requireRows(const char* caller, const char* name, size_t rows, uint64_t valueCount)
{
    if (rows < valueCount) {
        fail(caller, std::string(name) + " has " + std::to_string(rows) + " rows but the grid has " +
                         std::to_string(valueCount) + " value indices; it needs one row for each");
    }
}

// A built VBM that shares its buffers with the DeviceArray views of them.
struct PyDeviceVBMHandle
{
    std::shared_ptr<VBMHandleT> handle; // null when empty
    int                         log2BlockWidth = 6;
    int                         device = -1;

    uint64_t blockCount() const { return handle ? handle->blockCount() : 0; }
    uint64_t firstOffset() const { return handle ? handle->firstOffset() : 0; }
    uint64_t lastOffset() const { return handle ? handle->lastOffset() : 0; }
    int      blockWidth() const { return 1 << log2BlockWidth; }
    int      jumpMapLength() const { return 1 << (log2BlockWidth - 6); }

    template<typename T>
    DeviceArray view(const T* data, std::vector<size_t> shape) const
    {
        DeviceArray array;
        array.owner = std::shared_ptr<void>(handle, const_cast<T*>(data));
        array.data = const_cast<T*>(data);
        array.shape = std::move(shape);
        array.dtype = nb::dtype<T>();
        array.typestr = typestrOf<T>();
        array.device = device;
        return array;
    }
};

// Builds the VBM of the active voxels [firstOffset, lastOffset] of a grid on
// the current device. The buffers are allocated on the default stream, which
// later frees them, and the build runs on @a stream.
template<int Log2BlockWidth>
PyDeviceVBMHandle build(const char* caller, const OnIndexDeviceGrid& grid, uint64_t firstOffset, uint64_t lastOffset,
                        uint64_t nBlocks, cudaStream_t stream)
{
    using Base = nanovdb::tools::VoxelBlockManagerBase<Log2BlockWidth>;
    constexpr uint64_t BlockWidth = Base::BlockWidth;
    constexpr uint64_t JumpMapLength = Base::JumpMapLength;

    PyDeviceVBMHandle result;
    result.log2BlockWidth = Log2BlockWidth;
    result.device = grid.device;
    if (firstOffset != 0 && ((firstOffset - 1) & (BlockWidth - 1)) != 0)
        fail(caller, "firstOffset must be 1 more than a multiple of the block width; pass 0 for 1");
    requireContiguousIndices(caller, grid, stream);
    if (firstOffset == 0) firstOffset = 1;
    if (lastOffset == 0) lastOffset = Traits::getActiveVoxelCount(grid.grid(), stream);
    if (lastOffset < firstOffset) return result;
    const uint64_t minBlocks = (lastOffset - firstOffset + BlockWidth) >> Log2BlockWidth;
    if (nBlocks != 0 && nBlocks < minBlocks)
        fail(caller, "nBlocks must be at least " + std::to_string(minBlocks) + " to cover the offsets; pass 0 for that");
    if (nBlocks == 0) nBlocks = minBlocks;

    DeviceBufferT firstLeafID(cudaStream_t(0), nBlocks * sizeof(uint32_t), nanovdb::cuda::noInit);
    DeviceBufferT jumpMap(cudaStream_t(0), nBlocks * JumpMapLength * sizeof(uint64_t), nanovdb::cuda::noInit);
    checkCuda(cudaStreamSynchronize(0), caller);
    result.handle = std::make_shared<VBMHandleT>(std::move(firstLeafID), std::move(jumpMap), nBlocks, firstOffset, lastOffset);
    nanovdb::tools::cuda::buildVoxelBlockManager<Log2BlockWidth>(grid.grid(), *result.handle, stream);
    finish(stream, caller);
    return result;
}

// out[k, j] = values[the value index of spoke j of the voxel with value index k],
// where spoke j = (di+1)*9 + (dj+1)*3 + (dk+1) over the 3x3x3 neighborhood.
template<int Log2BlockWidth, typename T>
__global__ void gatherBoxStencilKernel(const nanovdb::NanoGrid<nanovdb::ValueOnIndex>* grid, const uint32_t* firstLeafID,
                                       const uint64_t* jumpMap, uint64_t firstOffset, const T* values, T* out)
{
    constexpr int BlockWidth = 1 << Log2BlockWidth;
    using VBM = nanovdb::tools::cuda::VoxelBlockManager<Log2BlockWidth>;
    uint32_t leafIndex;
    uint16_t voxelOffset;
    VBM::template decodeInverseMap<nanovdb::ValueOnIndex>(grid, firstLeafID[blockIdx.x], &jumpMap[uint64_t(blockIdx.x) * (BlockWidth / 64)],
                                                          firstOffset + uint64_t(blockIdx.x) * BlockWidth, threadIdx.x, leafIndex, voxelOffset);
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
    constexpr int BlockWidth = 1 << Log2BlockWidth;
    using VBM = nanovdb::tools::cuda::VoxelBlockManager<Log2BlockWidth>;
    uint32_t leafIndex;
    uint16_t voxelOffset;
    VBM::template decodeInverseMap<nanovdb::ValueOnIndex>(grid, firstLeafID[blockIdx.x], &jumpMap[uint64_t(blockIdx.x) * (BlockWidth / 64)],
                                                          firstOffset + uint64_t(blockIdx.x) * BlockWidth, threadIdx.x, leafIndex, voxelOffset);
    if (leafIndex == VBM::UnusedLeafIndex) return;
    const auto&           leaf = grid->tree().template getFirstNode<0>()[leafIndex];
    const nanovdb::Coord  ijk = leaf.offsetToGlobalCoord(voxelOffset);
    const uint64_t        index = leaf.getValue(voxelOffset);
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
           nb::ndarray<T, nb::shape<-1, 27>, nb::c_contig, nb::device::cuda> out, int log2BlockWidth, uintptr_t stream) {
            constexpr const char* caller = "gatherBoxStencil";
            if (values.device_id() != grid.device || out.device_id() != grid.device) fail(caller, "the arrays must be on the grid's device");
            DeviceGuard            guard(grid.device, caller);
            nb::gil_scoped_release release;
            const cudaStream_t     s = toStream(stream);
            const uint64_t         valueCount = requireContiguousIndices(caller, grid, s);
            requireRows(caller, "values", values.shape(0), valueCount);
            requireRows(caller, "out", out.shape(0), valueCount);
            dispatchLog2BlockWidth(log2BlockWidth, [&](auto width) {
                constexpr int LBW = decltype(width)::value;
                const auto    vbm = build<LBW>(caller, grid, 0, 0, 0, s);
                if (const auto blocks = vbm.blockCount()) {
                    gatherBoxStencilKernel<LBW, T><<<unsigned(blocks), 1 << LBW, 0, s>>>(
                        grid.grid(), vbm.handle->deviceFirstLeafID(), vbm.handle->deviceJumpMap(), vbm.firstOffset(),
                        values.data(), out.data());
                }
                finish(s, caller);
                return 0;
            });
        },
        "grid"_a, "values"_a, "out"_a, "log2BlockWidth"_a = 9, "stream"_a = 0,
        "Gather the 3x3x3 neighborhood of every active voxel of an OnIndex device grid "
        "into a dense table, so array libraries can run stencils without walking the "
        "tree. values is a 1-D CUDA array indexed by value index (row 0 the "
        "background); out, an (N, 27) CUDA array with a row per value index, gets "
        "out[k, j] = the value at spoke j = (di+1)*9 + (dj+1)*3 + (dk+1) of voxel k, so "
        "column 13 is the voxel itself and columns 4, 10, 12, 14, 16 and 22 its faces. "
        "Inactive neighbors read values[0]. The grid needs one value index per active "
        "voxel (see buildVoxelBlockManager). log2BlockWidth sets the block width of "
        "the VoxelBlockManager built internally. Returns once done.");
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
        .def_prop_ro("blockWidth", &PyDeviceVBMHandle::blockWidth, "Active voxels per block (64, 128, 256 or 512).")
        .def_prop_ro("jumpMapLength", &PyDeviceVBMHandle::jumpMapLength, "uint64 jumpMap words per block (blockWidth / 64).")
        .def("__bool__", [](const PyDeviceVBMHandle& h) { return h.blockCount() > 0; }, nb::is_operator())
        .def("firstLeafID",
             [](const PyDeviceVBMHandle& h) {
                 return h.view(h.handle ? h.handle->deviceFirstLeafID() : nullptr, {size_t(h.blockCount())});
             },
             "The (blockCount,) uint32 firstLeafID array as a DeviceArray, which keeps "
             "the arrays alive; its data() is the device pointer to pass to a kernel.")
        .def("jumpMap",
             [](const PyDeviceVBMHandle& h) {
                 return h.view(h.handle ? h.handle->deviceJumpMap() : nullptr,
                               {size_t(h.blockCount()), size_t(h.jumpMapLength())});
             },
             "The (blockCount, jumpMapLength) uint64 jumpMap array as a DeviceArray, "
             "which keeps the arrays alive.");

    m.def(
        "buildVoxelBlockManager",
        [](const OnIndexDeviceGrid& grid, int log2BlockWidth, uint64_t firstOffset, uint64_t lastOffset, uint64_t nBlocks,
           uintptr_t stream) {
            DeviceGuard            guard(grid.device, "buildVoxelBlockManager");
            nb::gil_scoped_release release;
            return dispatchLog2BlockWidth(log2BlockWidth, [&](auto width) {
                return build<decltype(width)::value>("buildVoxelBlockManager", grid, firstOffset, lastOffset, nBlocks, toStream(stream));
            });
        },
        "grid"_a, "log2BlockWidth"_a = 6, "firstOffset"_a = 0, "lastOffset"_a = 0, "nBlocks"_a = 0, "stream"_a = 0,
        "Device counterpart of nanovdb.tools.buildVoxelBlockManager for an OnIndex "
        "device grid. The grid needs exactly one value index per active voxel plus "
        "the background, as voxelsToOnIndexGrid and createNanoGridOnIndex(src, "
        "includeStats=False, includeTiles=False) give for a source without active "
        "tiles; otherwise raises ValueError. Pass 0 for firstOffset, lastOffset and "
        "nBlocks to cover the whole grid with the fewest blocks; a nonzero firstOffset "
        "must be 1 more than a multiple of the block width. stream is a CUDA stream "
        "handle as an int (0 for the default stream). Returns once done.");

    defineGatherBoxStencil<float>(m);
    defineGatherBoxStencil<double>(m);
    defineGatherBoxStencil<int32_t>(m);
    defineGatherBoxStencil<uint32_t>(m);

    m.def(
        "activeVoxelCoords",
        [](const OnIndexDeviceGrid& grid, nb::ndarray<int32_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cuda> out,
           int log2BlockWidth, uintptr_t stream) {
            constexpr const char* caller = "activeVoxelCoords";
            if (out.device_id() != grid.device) fail(caller, "out must be on the grid's device");
            DeviceGuard            guard(grid.device, caller);
            nb::gil_scoped_release release;
            const cudaStream_t     s = toStream(stream);
            requireRows(caller, "out", out.shape(0), requireContiguousIndices(caller, grid, s));
            dispatchLog2BlockWidth(log2BlockWidth, [&](auto width) {
                constexpr int LBW = decltype(width)::value;
                const auto    vbm = build<LBW>(caller, grid, 0, 0, 0, s);
                if (const auto blocks = vbm.blockCount()) {
                    activeVoxelCoordsKernel<LBW><<<unsigned(blocks), 1 << LBW, 0, s>>>(
                        grid.grid(), vbm.handle->deviceFirstLeafID(), vbm.handle->deviceJumpMap(), vbm.firstOffset(), out.data());
                }
                finish(s, caller);
                return 0;
            });
        },
        "grid"_a, "out"_a, "log2BlockWidth"_a = 9, "stream"_a = 0,
        "Write the index-space coordinate of every active voxel of an OnIndex device "
        "grid into out, an (N, 3) int32 CUDA array with a row per value index: out[k] "
        "is the coordinate of the voxel with value index k; row 0 is left unchanged. "
        "The grid needs one value index per active voxel (see buildVoxelBlockManager). "
        "Returns once done.");
}

} // namespace pynanovdb

#endif // NANOVDB_USE_CUDA
