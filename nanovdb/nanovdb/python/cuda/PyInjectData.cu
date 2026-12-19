// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifdef NANOVDB_USE_CUDA

#include "PyInjectData.h"
#include "PyCudaUtil.h"
#include "PyDeviceGridHandle.h"
#include "PyStream.h"
#include "../PyDeviceGrid.h"

#include <nanobind/ndarray.h>

#include <nanovdb/NanoVDB.h>
#include <nanovdb/util/cuda/Injection.cuh>
#include <nanovdb/util/cuda/Util.h> // for operatorKernel, lambdaKernel, blocksPerGrid

#include <cstdint>
#include <string>

namespace nb = nanobind;
using namespace nb::literals;

namespace pynanovdb {

namespace {

using OnIndexDeviceGrid = DeviceGrid<nanovdb::ValueOnIndex>;
using Header = DeviceGridHeader<nanovdb::ValueOnIndex>;

constexpr size_t MaskWords = nanovdb::Mask<3>::WORD_COUNT; // uint64 words per leaf mask

[[noreturn]] void fail(const char* caller, const std::string& message)
{
    throw nb::value_error((std::string(caller) + ": " + message).c_str());
}

void requireSameDevice(const char* caller, const OnIndexDeviceGrid& grid, int arrayDevice)
{
    if (arrayDevice != grid.device) fail(caller, "the arrays must be on the grids' device");
}

uint32_t leafCount(const char* caller, const OnIndexDeviceGrid& grid, cudaStream_t stream)
{
    return Header::leafCount(grid.grid(), stream, caller);
}

// The kernels index sidecars by value index, so a shorter array would be read
// or written out of bounds.
void requireValueCountRows(const char* caller, const char* name, const OnIndexDeviceGrid& grid, size_t rows, cudaStream_t stream)
{
    const uint64_t valueCount = Header::valueCount(grid.grid(), stream, caller);
    if (rows < valueCount) {
        fail(caller, std::string(name) + " has " + std::to_string(rows) + " rows but its grid has " +
                         std::to_string(valueCount) + " value indices (grid.valueCount()); it needs one row for each");
    }
}

void requireMaskWords(const char* caller, size_t words, uint32_t leaves)
{
    if (words < size_t(leaves) * MaskWords) {
        fail(caller, "leafMasks needs " + std::to_string(MaskWords) + " uint64 words per leaf, " +
                         std::to_string(size_t(leaves) * MaskWords) + " in all");
    }
}

template<typename T>
using SidecarT = nb::ndarray<T, nb::ndim<1>, nb::c_contig, nb::device::cuda>;
template<typename T>
using FeaturesT = nb::ndarray<T, nb::ndim<2>, nb::c_contig, nb::device::cuda>;
using MasksT = nb::ndarray<uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cuda>;

template<typename T>
void defineInject(nb::module_& m)
{
    m.def(
        "inject",
        [](const OnIndexDeviceGrid& srcGrid, const OnIndexDeviceGrid& dstGrid, SidecarT<const T> srcSidecar,
           SidecarT<T> dstSidecar, StreamArg stream) {
            constexpr const char* caller = "inject";
            if (srcGrid.device != dstGrid.device) fail(caller, "the grids must be on the same device");
            requireSameDevice(caller, srcGrid, srcSidecar.device_id());
            requireSameDevice(caller, srcGrid, dstSidecar.device_id());
            DeviceGridScope          scope(srcGrid, caller);
            waitFor(dstGrid, caller);
            nb::gil_scoped_release   release;
            const cudaStream_t       s = toStream(stream, srcGrid.device, caller);
            requireValueCountRows(caller, "srcSidecar", srcGrid, srcSidecar.shape(0), s);
            requireValueCountRows(caller, "dstSidecar", dstGrid, dstSidecar.shape(0), s);
            using Op = nanovdb::util::cuda::InjectGridDataFunctor<nanovdb::ValueOnIndex, T>;
            if (const uint32_t leaves = leafCount(caller, srcGrid, s)) {
                nanovdb::util::cuda::operatorKernel<Op><<<leaves, Op::MaxThreadsPerBlock, 0, s>>>(
                    srcGrid.grid(), dstGrid.grid(), srcSidecar.data(), dstSidecar.data());
            }
            finish(s, caller);
        },
        "srcGrid"_a, "dstGrid"_a, "srcSidecar"_a, "dstSidecar"_a, "stream"_a = nb::none(),
        "For every voxel active in both OnIndex device grids, copy its value from "
        "srcSidecar to its slot in dstSidecar; other destination values are left "
        "unchanged. Each sidecar is a 1-D CUDA array indexed by its grid's value "
        "index, with a row per index (grid.valueCount() on the host grid). "
        "Returns once done.");
    m.def(
        "inject",
        [](const OnIndexDeviceGrid& srcGrid, const OnIndexDeviceGrid& dstGrid, FeaturesT<const T> srcSidecar,
           FeaturesT<T> dstSidecar, StreamArg stream) {
            constexpr const char* caller = "inject";
            if (srcGrid.device != dstGrid.device) fail(caller, "the grids must be on the same device");
            if (srcSidecar.shape(1) != dstSidecar.shape(1)) fail(caller, "the sidecars must have the same number of columns");
            requireSameDevice(caller, srcGrid, srcSidecar.device_id());
            requireSameDevice(caller, srcGrid, dstSidecar.device_id());
            DeviceGridScope          scope(srcGrid, caller);
            waitFor(dstGrid, caller);
            nb::gil_scoped_release   release;
            const cudaStream_t       s = toStream(stream, srcGrid.device, caller);
            requireValueCountRows(caller, "srcSidecar", srcGrid, srcSidecar.shape(0), s);
            requireValueCountRows(caller, "dstSidecar", dstGrid, dstSidecar.shape(0), s);
            using Op = nanovdb::util::cuda::InjectGridFeatureFunctor<nanovdb::ValueOnIndex, T>;
            if (const uint32_t leaves = leafCount(caller, srcGrid, s)) {
                nanovdb::util::cuda::operatorKernel<Op><<<leaves, Op::MaxThreadsPerBlock, 0, s>>>(
                    srcGrid.grid(), dstGrid.grid(), srcSidecar.data(), dstSidecar.data(), srcSidecar.shape(1));
            }
            finish(s, caller);
        },
        "srcGrid"_a, "dstGrid"_a, "srcSidecar"_a, "dstSidecar"_a, "stream"_a = nb::none(),
        "Feature form of inject: the sidecars are 2-D CUDA arrays with a row per "
        "value index and the same number of columns, and whole rows are copied.");
}

} // namespace

void defineInjectData(nb::module_& m)
{
    defineInject<float>(m);
    defineInject<double>(m);
    defineInject<int32_t>(m);
    defineInject<uint32_t>(m);

    m.def(
        "injectPredicateToMask",
        [](const OnIndexDeviceGrid& grid, SidecarT<const bool> predicate, MasksT leafMasks, StreamArg stream) {
            constexpr const char* caller = "injectPredicateToMask";
            requireSameDevice(caller, grid, predicate.device_id());
            requireSameDevice(caller, grid, leafMasks.device_id());
            DeviceGridScope        scope(grid, caller);
            nb::gil_scoped_release release;
            const cudaStream_t     s = toStream(stream, grid.device, caller);
            requireValueCountRows(caller, "predicate", grid, predicate.shape(0), s);
            const uint32_t leaves = leafCount(caller, grid, s);
            requireMaskWords(caller, leafMasks.shape(0), leaves);
            using Op = nanovdb::util::cuda::InjectPredicateToMaskFunctor<nanovdb::ValueOnIndex>;
            if (leaves) {
                nanovdb::util::cuda::operatorKernel<Op><<<leaves, Op::MaxThreadsPerBlock, 0, s>>>(
                    grid.grid(), predicate.data(), reinterpret_cast<nanovdb::Mask<3>*>(leafMasks.data()));
            }
            finish(s, caller);
        },
        "grid"_a, "predicate"_a, "leafMasks"_a, "stream"_a = nb::none(),
        "Write a per-leaf mask of the OnIndex device grid's active voxels whose "
        "predicate entry is true, for pruneGrid. predicate is a 1-D bool CUDA array "
        "indexed by value index; leafMasks is a 1-D uint64 CUDA array with 8 words "
        "per leaf, in leaf order (leaf count * 8; grid.tree().nodeCount(0) on the "
        "host grid gives the leaf count). Returns once done.");
    m.def(
        "injectGridMask",
        [](const OnIndexDeviceGrid& srcGrid, const OnIndexDeviceGrid& dstGrid, MasksT leafMasks, StreamArg stream) {
            constexpr const char* caller = "injectGridMask";
            if (srcGrid.device != dstGrid.device) fail(caller, "the grids must be on the same device");
            requireSameDevice(caller, dstGrid, leafMasks.device_id());
            DeviceGridScope        scope(dstGrid, caller);
            waitFor(srcGrid, caller);
            nb::gil_scoped_release release;
            const cudaStream_t     s = toStream(stream, dstGrid.device, caller);
            const uint32_t         leaves = leafCount(caller, dstGrid, s);
            requireMaskWords(caller, leafMasks.shape(0), leaves);
            using Op = nanovdb::util::cuda::InjectGridMaskFunctor<nanovdb::ValueOnIndex>;
            constexpr unsigned threads = 128;
            if (leaves) {
                nanovdb::util::cuda::lambdaKernel<<<nanovdb::util::cuda::blocksPerGrid(leaves, threads), threads, 0, s>>>(
                    leaves, Op{}, srcGrid.grid(), dstGrid.grid(), reinterpret_cast<nanovdb::Mask<3>*>(leafMasks.data()));
            }
            finish(s, caller);
        },
        "srcGrid"_a, "dstGrid"_a, "leafMasks"_a, "stream"_a = nb::none(),
        "Write a per-leaf mask over the destination OnIndex device grid of its "
        "voxels that are also active in the source grid, for pruneGrid. leafMasks "
        "is a 1-D uint64 CUDA array with 8 words per destination leaf, in leaf "
        "order. Returns once done.");
}

} // namespace pynanovdb

#endif // NANOVDB_USE_CUDA
