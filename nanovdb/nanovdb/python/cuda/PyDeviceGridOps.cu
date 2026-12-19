// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifdef NANOVDB_USE_CUDA

#include "PyDeviceGridOps.h"
#include "PyCudaUtil.h"
#include "PyDeviceArray.h"
#include "PyDeviceGridHandle.h"
#include "PyStream.h"
#include "../PyDeviceGrid.h"

#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <nanovdb/tools/cuda/AddBlindData.cuh>
#include <nanovdb/tools/cuda/CoarsenGrid.cuh>
#include <nanovdb/tools/cuda/ConnectedComponents.cuh>
#include <nanovdb/tools/cuda/DilateGrid.cuh>
#include <nanovdb/tools/cuda/IndexToGrid.cuh>
#include <nanovdb/tools/cuda/MergeGrids.cuh>
#include <nanovdb/tools/cuda/PruneGrid.cuh>
#include <nanovdb/tools/cuda/RefineGrid.cuh>

#include <cstdint>
#include <string>
#include <type_traits> // for std::conditional_t, std::is_same_v
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;
// Not `using namespace nanovdb`: these tools instantiate CUB, whose host stubs
// name `cuda::std::...` unqualified, which nanovdb::cuda would make ambiguous.

namespace pynanovdb {

namespace {

using OnIndexDeviceGrid = DeviceGrid<nanovdb::ValueOnIndex>;
using DeviceBufferT = DeviceGridHandle::DeviceBufferT;

[[noreturn]] void fail(const char* caller, const std::string& message)
{
    throw nb::value_error((std::string(caller) + ": " + message).c_str());
}

void requireDevice(const char* caller, int device, int arrayDevice)
{
    if (arrayDevice != device) fail(caller, "the arrays must be on the grid's device");
}

// Waits for the tool's stream and hands its output to a DeviceGridHandle, which
// then frees it on the device's default stream.
DeviceGridHandle adopt(nanovdb::GridHandle<DeviceBufferT>&& handle, cudaStream_t stream, const char* caller)
{
    finish(stream, caller);
    return DeviceGridHandle(std::move(handle));
}

constexpr const char* streamDoc = " stream is a CUDA stream: an int cudaStream_t handle, a CuPy or PyTorch "
                                  "stream, or None for nanovdb.cuda.currentStream(). Returns a new "
                                  "DeviceGridHandle with only a device side, once the work is done.";

void defineTopologyOps(nb::module_& m)
{
    using NN = nanovdb::tools::morphology::NearestNeighbors;
    m.def(
        "dilateGrid",
        [](const OnIndexDeviceGrid& grid, int neighbors, StreamArg stream) {
            if (neighbors != NN::NN_FACE && neighbors != NN::NN_FACE_EDGE_VERTEX) {
                fail("dilateGrid", "neighbors must be " + std::to_string(int(NN::NN_FACE)) + " (faces) or " +
                                       std::to_string(int(NN::NN_FACE_EDGE_VERTEX)) + " (faces, edges and vertices)");
            }
            DeviceGridScope        scope(grid, "dilateGrid");
            nb::gil_scoped_release release;
            const cudaStream_t     s = toStream(stream, grid.device, "dilateGrid");
            nanovdb::tools::cuda::DilateGrid<nanovdb::ValueOnIndex> dilator(grid.grid(), s);
            dilator.setOperation(static_cast<NN>(neighbors));
            return adopt(dilator.getHandle(DeviceBufferT()), s, "dilateGrid");
        },
        "grid"_a, "neighbors"_a = int(NN::NN_FACE_EDGE_VERTEX), "stream"_a = nb::none(),
        (std::string("Dilate the active voxels of an OnIndex device grid by one voxel "
                     "towards its 6 face neighbors or all 26 neighbors.") + streamDoc).c_str());
    m.def(
        "coarsenGrid",
        [](const OnIndexDeviceGrid& grid, StreamArg stream) {
            DeviceGridScope        scope(grid, "coarsenGrid");
            nb::gil_scoped_release release;
            const cudaStream_t     s = toStream(stream, grid.device, "coarsenGrid");
            nanovdb::tools::cuda::CoarsenGrid<nanovdb::ValueOnIndex> coarsener(grid.grid(), s);
            return adopt(coarsener.getHandle(DeviceBufferT()), s, "coarsenGrid");
        },
        "grid"_a, "stream"_a = nb::none(),
        (std::string("Coarsen the topology of an OnIndex device grid by 2: a voxel of the "
                     "result is active if any of the 8 voxels it covers is.") + streamDoc).c_str());
    m.def(
        "refineGrid",
        [](const OnIndexDeviceGrid& grid, StreamArg stream) {
            DeviceGridScope        scope(grid, "refineGrid");
            nb::gil_scoped_release release;
            const cudaStream_t     s = toStream(stream, grid.device, "refineGrid");
            nanovdb::tools::cuda::RefineGrid<nanovdb::ValueOnIndex> refiner(grid.grid(), s);
            return adopt(refiner.getHandle(DeviceBufferT()), s, "refineGrid");
        },
        "grid"_a, "stream"_a = nb::none(),
        (std::string("Refine the topology of an OnIndex device grid by 2: each active "
                     "voxel becomes 8 active voxels.") + streamDoc).c_str());
    m.def(
        "pruneGrid",
        [](const OnIndexDeviceGrid& grid, nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cuda> leafMasks,
           StreamArg stream) {
            requireDevice("pruneGrid", grid.device, leafMasks.device_id());
            DeviceGridScope        scope(grid, "pruneGrid");
            nb::gil_scoped_release release;
            const cudaStream_t     s = toStream(stream, grid.device, "pruneGrid");
            constexpr size_t words = nanovdb::Mask<3>::WORD_COUNT;
            const uint64_t   leaves = DeviceGridHeader<nanovdb::ValueOnIndex>::leafCount(grid.grid(), s, "pruneGrid");
            if (leafMasks.shape(0) < leaves * words) {
                fail("pruneGrid", "leafMasks needs " + std::to_string(words) + " uint64 words per leaf, " +
                                      std::to_string(leaves * words) + " in all");
            }
            nanovdb::tools::cuda::PruneGrid<nanovdb::ValueOnIndex> pruner(
                grid.grid(), reinterpret_cast<const nanovdb::Mask<3>*>(leafMasks.data()), s);
            return adopt(pruner.getHandle(DeviceBufferT()), s, "pruneGrid");
        },
        "grid"_a, "leafMasks"_a, "stream"_a = nb::none(),
        (std::string("Keep only the active voxels of an OnIndex device grid that leafMasks "
                     "marks: a 1-D uint64 CUDA array with 8 words (a 512-bit mask) per leaf, "
                     "in leaf order, as injectPredicateToMask and injectGridMask write.") + streamDoc).c_str());
    m.def(
        "mergeGrids",
        [](const std::vector<OnIndexDeviceGrid>& grids, StreamArg stream) {
            if (grids.empty()) fail("mergeGrids", "no grids to merge");
            std::vector<const nanovdb::NanoGrid<nanovdb::ValueOnIndex>*> pointers;
            for (const auto& grid : grids) {
                if (grid.device != grids.front().device) fail("mergeGrids", "the grids must be on the same device");
                pointers.push_back(grid.grid());
            }
            DeviceGridScope        scope(grids.front(), "mergeGrids");
            for (const auto& grid : grids) waitFor(grid, "mergeGrids");
            nb::gil_scoped_release release;
            const cudaStream_t     s = toStream(stream, grids.front().device, "mergeGrids");
            nanovdb::tools::cuda::MergeGrids<nanovdb::ValueOnIndex> merger(pointers, s);
            return adopt(merger.getHandle(DeviceBufferT()), s, "mergeGrids");
        },
        "grids"_a, "stream"_a = nb::none(),
        (std::string("Merge the topologies of a list of OnIndex device grids: a voxel of the "
                     "result is active if it is active in any of them. The result takes "
                     "its metadata from the first grid.") + streamDoc).c_str());
    m.def(
        "connectedComponents",
        [](const OnIndexDeviceGrid& grid, StreamArg stream) -> std::pair<DeviceArray, uint32_t> {
            using CC = nanovdb::tools::cuda::ConnectedComponents<nanovdb::ValueOnIndex>;
            DeviceGridScope        scope(grid, "connectedComponents");
            nb::gil_scoped_release release;
            const cudaStream_t     s = toStream(stream, grid.device, "connectedComponents");
            // C++ rejects active tiles with a runtime_error and checks the value
            // layout in debug builds only: check both here, as ValueError.
            using Header = DeviceGridHeader<nanovdb::ValueOnIndex>;
            const auto tree = Header::treeData(grid.grid(), s, "connectedComponents");
            if (tree.mTileCount[0] || tree.mTileCount[1] || tree.mTileCount[2])
                fail("connectedComponents", "the grid has active tiles; only active voxels can be labeled");
            const uint64_t values = Header::valueCount(grid.grid(), s, "connectedComponents");
            if (values != tree.mVoxelCount + 1) {
                fail("connectedComponents", "the grid must index exactly its active voxels, with no stats "
                                            "(as the tools.cuda builders make it)");
            }
            CC   labeler(grid.grid(), s);
            auto [labels, count] = labeler.getVoxelLabelsAndCount(); // synchronizes the stream
            return {DeviceArray::owning<uint32_t>(std::move(labels), {size_t(values)}, grid.device), count};
        },
        "grid"_a, "stream"_a = nb::none(),
        "Label the connected components of the active voxels of an OnIndex device "
        "grid: two active voxels share a label iff a path of face-adjacent active "
        "voxels joins them. Returns (labels, count): labels is a uint32 DeviceArray "
        "indexed like the grid's values (valueCount() entries), holding each active "
        "voxel's component id in [0, count) and 0xFFFFFFFF everywhere else, "
        "including entry 0 (the background). Raises ValueError for a grid with "
        "active tiles or stats. stream is a CUDA stream: an int cudaStream_t handle, "
        "a CuPy or PyTorch stream, or None for nanovdb.cuda.currentStream(); the "
        "labels are ready when the call returns.");
}

template<typename BuildT, typename BlindDataT>
void defineAddBlindData(nb::module_& m)
{
    m.def(
        "addBlindData",
        [](const DeviceGrid<BuildT>& grid, nb::ndarray<const BlindDataT, nb::ndim<1>, nb::c_contig, nb::device::cuda> blindData,
           nanovdb::GridBlindDataClass blindClass, nanovdb::GridBlindDataSemantic semantics, const std::string& name,
           StreamArg stream) {
            requireDevice("addBlindData", grid.device, blindData.device_id());
            if (name.size() >= size_t(nanovdb::GridBlindMetaData::MaxNameSize))
                fail("addBlindData", "name must be shorter than " + std::to_string(nanovdb::GridBlindMetaData::MaxNameSize) + " characters");
            if (!nanovdb::isValid(blindClass, semantics, nanovdb::toGridType<BlindDataT>()))
                fail("addBlindData", "blindClass and semantics do not fit together or with this data type");
            DeviceGridScope        scope(grid, "addBlindData");
            nb::gil_scoped_release release;
            const cudaStream_t     s = toStream(stream, grid.device, "addBlindData");
            return adopt(nanovdb::tools::cuda::addBlindData<BuildT, BlindDataT>(grid.grid(), blindData.data(), blindData.shape(0),
                                                                                blindClass, semantics, name.c_str(), DeviceBufferT(), s),
                         s, "addBlindData");
        },
        "grid"_a, "blindData"_a, "blindClass"_a = nanovdb::GridBlindDataClass::Unknown,
        "semantics"_a = nanovdb::GridBlindDataSemantic::Unknown, "name"_a = "", "stream"_a = nb::none(),
        (std::string("Copy the device grid with a 1-D CUDA array (float32, float64, int32, int64 or "
                     "uint32) appended as a new blind-data "
                     "channel, tagged with blindClass, semantics and name. Raises ValueError "
                     "for an invalid class and semantics combination.") + streamDoc).c_str());
}

// Value-count rows of an index grid, read from its device header.
template<typename SrcBuildT>
void requireValueCountRows(const DeviceGrid<SrcBuildT>& grid, size_t rows, cudaStream_t stream)
{
    const uint64_t valueCount = DeviceGridHeader<SrcBuildT>::valueCount(grid.grid(), stream, "indexToGrid");
    if (rows < valueCount) {
        fail("indexToGrid", "values has " + std::to_string(rows) + " rows but the grid has " + std::to_string(valueCount) +
                                " value indices (grid.valueCount()); it needs one row for each");
    }
}

// The array element type of a value: the value itself, or a Vec3's component.
template<typename T> struct ElementOf { using type = T; };
template<typename T> struct ElementOf<nanovdb::math::Vec3<T>> { using type = T; };

// DstBuildT values from a 1-D array (scalars) or an (N, 3) array (Vec3f / Vec3d).
template<typename DstBuildT, typename SrcBuildT>
void defineIndexToGrid(nb::module_& m)
{
    using ScalarT = typename nanovdb::BuildToValueMap<DstBuildT>::type;
    using ElementT = typename ElementOf<ScalarT>::type;
    constexpr bool isVec3 = !std::is_same_v<ElementT, ScalarT>;
    using ValuesT = std::conditional_t<isVec3, nb::ndarray<const ElementT, nb::shape<-1, 3>, nb::c_contig, nb::device::cuda>,
                                       nb::ndarray<const ElementT, nb::ndim<1>, nb::c_contig, nb::device::cuda>>;
    m.def(
        "indexToGrid",
        [](const DeviceGrid<SrcBuildT>& grid, ValuesT values, StreamArg stream) {
            requireDevice("indexToGrid", grid.device, values.device_id());
            DeviceGridScope        scope(grid, "indexToGrid");
            nb::gil_scoped_release release;
            const cudaStream_t     s = toStream(stream, grid.device, "indexToGrid");
            requireValueCountRows(grid, values.shape(0), s);
            return adopt(nanovdb::tools::cuda::indexToGrid<DstBuildT, SrcBuildT>(
                             grid.grid(), reinterpret_cast<const ScalarT*>(values.data()), DeviceBufferT(), s),
                         s, "indexToGrid");
        },
        "grid"_a, "values"_a, "stream"_a = nb::none(),
        (std::string("Make a value grid from an Index or OnIndex device grid and a CUDA array "
                     "with a row per value index: 1-D for float, double and int32 values, "
                     "(N, 3) for Vec3f and Vec3d. The result has GridClass.Unknown and no blind data.") +
         streamDoc).c_str());
}

template<typename SrcBuildT>
void defineIndexToGrids(nb::module_& m)
{
    defineIndexToGrid<float, SrcBuildT>(m);
    defineIndexToGrid<double, SrcBuildT>(m);
    defineIndexToGrid<int32_t, SrcBuildT>(m);
    defineIndexToGrid<nanovdb::Vec3f, SrcBuildT>(m);
    defineIndexToGrid<nanovdb::Vec3d, SrcBuildT>(m);
}

template<typename BuildT>
void defineAddBlindDatas(nb::module_& m)
{
    defineAddBlindData<BuildT, float>(m);
    defineAddBlindData<BuildT, double>(m);
    defineAddBlindData<BuildT, int32_t>(m);
    defineAddBlindData<BuildT, int64_t>(m);
    defineAddBlindData<BuildT, uint32_t>(m);
}

} // namespace

void defineDeviceGridOps(nb::module_& m)
{
    defineTopologyOps(m);
    defineAddBlindDatas<float>(m);
    defineAddBlindDatas<double>(m);
    defineAddBlindDatas<nanovdb::ValueIndex>(m);
    defineAddBlindDatas<nanovdb::ValueOnIndex>(m);
    defineIndexToGrids<nanovdb::ValueIndex>(m);
    defineIndexToGrids<nanovdb::ValueOnIndex>(m);
}

} // namespace pynanovdb

#endif // NANOVDB_USE_CUDA
