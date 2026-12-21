// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifdef NANOVDB_USE_CUDA

#include "PyDeviceGridHandle.h"
#include "PyDeviceArray.h"
#include "PyStream.h"
#include "../PyDeviceGrid.h"
#include "../PyGridHandle.h"
#include "../PyTree.h" // for hasLeafValueArray
#include "../PyTyped.h"

#include <nanovdb/cuda/GridHandle.cuh> // for the device grid-chain parse

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <algorithm> // for std::max
#include <cstddef> // for std::byte, size_t
#include <cstdint> // for uintptr_t, uint8_t, int32_t, int64_t, uint64_t
#include <memory> // for std::shared_ptr, std::make_shared
#include <stdexcept> // for std::invalid_argument, std::runtime_error
#include <string>
#include <type_traits> // for std::is_same_v, std::is_invocable_r_v
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;
using namespace nanovdb;

namespace pynanovdb {

std::vector<GridHandleMetaData> parseDeviceGridChain(const void* data, size_t bytes, cudaStream_t stream,
                                                     const std::string& caller)
{
    const auto* head = static_cast<const GridData*>(data);
    try {
        const uint32_t count = nanovdb::cuda::detail::validGridChainHead(head, bytes, stream);
        nanovdb::cuda::Buffer<std::byte> scratch(stream, nanovdb::cuda::detail::chainScratchSize(count), nanovdb::cuda::noInit);
        std::vector<GridHandleMetaData> meta;
        nanovdb::cuda::detail::parseGridChain(head, bytes, count, scratch, meta, stream);
        nanovdb::detail::validateGridLayout(meta, bytes);
        for (size_t n = 0; n < meta.size(); ++n) {
            // The handle reads each grid's GridData and TreeData headers.
            if (meta[n].size < sizeof(GridData) + sizeof(TreeData))
                throw std::runtime_error("grid " + std::to_string(n) + " is smaller than its headers");
        }
        return meta;
    } catch (const std::runtime_error& e) {
        throw std::invalid_argument(caller + ": cuda_t does not hold valid grids: " + e.what());
    }
}

namespace {

// The leaves of a breadth-first grid, or null if it has none.
// @throw nb::value_error naming @a caller if the grid is not breadth-first
template<typename BuildT>
const nanovdb::NanoLeaf<BuildT>* firstLeaf(const DeviceGrid<BuildT>& grid, const char* caller)
{
    if (!grid.counts.breadthFirst) {
        throw nb::value_error((std::string(caller) + " requires a breadth-first grid layout; rebuild via "
                                                     "nanovdb.tools.createNanoGrid(...).").c_str());
    }
    if (grid.counts.nodeCount[0] == 0) return nullptr;
    return nanovdb::util::PtrAdd<const nanovdb::NanoLeaf<BuildT>>(grid.data, grid.counts.firstLeaf);
}

// A view of the T elements that @a member addresses in every leaf, one row per
// leaf with @a columns elements, or a 1-D array if @a columns is 0. @a member
// only computes an address from the device pointer it gets. The view's exports
// wait for the work queued on @a stream before the call.
template<typename BuildT, typename T, typename MemberT>
DeviceArray leafView(const DeviceGrid<BuildT>& grid, MemberT member, size_t columns, bool readOnly, StreamArg stream,
                     const char* caller)
{
    using LeafT = nanovdb::NanoLeaf<BuildT>;
    static_assert(sizeof(LeafT) % sizeof(T) == 0, "a leaf's size must be a whole number of elements");
    static_assert(std::is_invocable_r_v<const T*, MemberT, const LeafT*>, "member maps a leaf to its T elements");
    const LeafT* leaves = firstLeaf(grid, caller);
    DeviceGuard  guard(grid.device, caller);
    auto         ready = std::make_shared<const ReadyEvent>(toStream(stream, grid.device, caller), caller);

    // An empty grid's (0, ...) view points at the grid, as the host's does.
    const T* data = leaves ? member(leaves) : static_cast<const T*>(grid.data);
    std::vector<size_t>  shape{grid.counts.nodeCount[0]};
    std::vector<int64_t> strides{int64_t(sizeof(LeafT) / sizeof(T))};
    if (columns) {
        shape.push_back(columns);
        strides.push_back(1);
    }
    return DeviceArray::view<T>(std::shared_ptr<void>(grid.storage, const_cast<T*>(data)), data, std::move(shape),
                                grid.device, readOnly, std::move(ready), std::move(strides));
}

template<typename BuildT>
__global__ void leafOriginsKernel(const nanovdb::NanoLeaf<BuildT>* leaves, uint32_t count, int32_t* out)
{
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const nanovdb::Coord origin = leaves[i].origin();
    out[3 * i] = origin[0], out[3 * i + 1] = origin[1], out[3 * i + 2] = origin[2];
}

// The typed class of one BuildT, adding the count C++ Grid gates to it and the
// leaf arrays, whose layout depends on BuildT.
template<typename BuildT>
void defineDeviceGrid(nb::module_& m, const char* name, const char* doc)
{
    using LeafT = nanovdb::NanoLeaf<BuildT>;
    using GridT = DeviceGrid<BuildT>;
    nb::class_<GridT, DeviceGridBase> cls(m, name, doc);

    if constexpr (hasLeafValueArray<BuildT>) {
        using ValueT = typename LeafT::ValueType;
        cls.def(
            "leafValues",
            [](const GridT& g, StreamArg stream) {
                const auto values = [](const LeafT* leaf) -> const ValueT* { return leaf->data()->mValues; };
                return leafView<BuildT, ValueT>(g, values, LeafT::voxelCount(), false, stream, "leafValues()");
            },
            "stream"_a = nb::none(),
            "Return a zero-copy (N_leaves, 512) view of every leaf's values in device "
            "memory, in breadth-first leaf order: row r is the r-th leaf, column n its "
            "n-th voxel. The DeviceArray is strided, one leaf apart per row. Writing "
            "through it changes the grid but not its statistics or checksum. Its "
            "exports wait for the work queued on stream before the call. As for "
            "Grid.leafValues(), only for scalar grids whose leaves store their "
            "values (not vector, Fp*, Index, Mask, bool or Point; Half grids give "
            "float16) and "
            "only on breadth-first grids; a grid with no leaves gives (0, 512).");
    }
    cls.def(
        "leafActiveMasks",
        [](const GridT& g, StreamArg stream) {
            const auto mask = [](const LeafT* leaf) -> const uint64_t* { return leaf->data()->mValueMask.words(); };
            return leafView<BuildT, uint64_t>(g, mask, nanovdb::Mask<3>::WORD_COUNT, true, stream, "leafActiveMasks()");
        },
        "stream"_a = nb::none(),
        "Return a zero-copy, read-only (N_leaves, 8) uint64 view of every leaf's "
        "512-bit active mask in device memory, in breadth-first leaf order: bit n "
        "% 64 of word n // 64 is set iff voxel n of the leaf is active. Like "
        "leafValues(), it is strided and its exports wait for the work queued on "
        "stream before the call. For every grid type, on breadth-first grids. "
        "Active tiles above the leaves are not included.");
    cls.def(
        "leafOrigins",
        [](const GridT& g, StreamArg stream) {
            constexpr const char* caller = "leafOrigins()";
            const LeafT*           leaves = firstLeaf(g, caller);
            const uint32_t         count = g.counts.nodeCount[0];
            DeviceGridScope        scope(g, caller);
            nb::gil_scoped_release release;
            const cudaStream_t     s = scope.stream(stream);
            nanovdb::cuda::Buffer<std::byte> out(s, std::max<size_t>(size_t(count) * 3 * sizeof(int32_t), 1),
                                                 nanovdb::cuda::noInit);
            if (count) {
                constexpr unsigned threads = 128;
                leafOriginsKernel<BuildT><<<unsigned((uint64_t(count) + threads - 1) / threads), threads, 0, s>>>(
                    leaves, count, reinterpret_cast<int32_t*>(out.data()));
            }
            checkLaunch(caller);
            return DeviceArray::owning<int32_t>(std::move(out), {count, 3}, g.device, s, caller);
        },
        "stream"_a = nb::none(),
        "Return a new (N_leaves, 3) int32 array of every leaf's origin, its "
        "minimum voxel coordinate, in breadth-first leaf order, so row r locates "
        "row r of leafValues() and leafActiveMasks(). Queues the work on stream "
        "and returns without waiting for it. On breadth-first grids.");
    if constexpr (nanovdb::BuildTraits<BuildT>::is_index) {
        cls.def(
            "leafFirstOffsets",
            [](const GridT& g, StreamArg stream) {
                const auto offset = [](const LeafT* leaf) -> const uint64_t* { return &leaf->data()->mOffset; };
                return leafView<BuildT, uint64_t>(g, offset, 0, true, stream, "leafFirstOffsets()");
            },
            "stream"_a = nb::none(),
            "Return a zero-copy, read-only (N_leaves,) uint64 view of every leaf's "
            "first value index, in breadth-first leaf order. In an OnIndex grid "
            "voxel n of a leaf has value index offset + (active voxels before n in "
            "the leaf's mask), if it is active; in an Index grid, offset + n. Like "
            "leafValues(), it is strided and its exports wait for the work queued "
            "on stream before the call. On breadth-first grids.");
    }
    if constexpr (nanovdb::BuildTraits<BuildT>::is_index) {
        cls.def("valueCount", [](const DeviceGrid<BuildT>& g) { return g.counts.valueCount(); },
                "Total number of values indexed by this grid, including the background at index 0: "
                "the rows a sidecar array of the grid needs.");
    }
    if constexpr (std::is_same_v<BuildT, nanovdb::Point>) {
        cls.def("pointCount", [](const DeviceGrid<BuildT>& g) { return g.counts.pointCount(); },
                "Total number of points indexed by this PointGrid.");
    }
}

// One Python class per BuildT, e.g. FloatDeviceGrid, all derived from
// DeviceGridBase. They bind nothing that reads grid memory on the host.
void defineDeviceGrids(nb::module_& m)
{
    nb::class_<DeviceGridBase>(m, "DeviceGridBase",
        "A grid on a CUDA device, as returned by DeviceGridHandle.deviceGrid(n). "
        "It exposes only what is known without reading device memory: its "
        "address, type and size, and its topology counts, read once when the "
        "grid reached the device (tools never change a grid's topology in "
        "place). The typed classes add its leaves as device arrays for kernels, "
        "e.g. FloatDeviceGrid.leafValues(). Only "
        "nanovdb.tools.cuda functions accept it; host methods and tools take "
        "the host grid from DeviceGridHandle.grid(n) instead. It shares its "
        "handle's device memory, so it stays valid after the handle is reset or "
        "replaced.")
        .def("data", [](const DeviceGridBase& g) { return reinterpret_cast<uintptr_t>(g.data); },
             "Device address of the grid, as an int, e.g. for a CuPy raw kernel or the nanovdb.numba "
             "device functions.")
        .def("device", [](const DeviceGridBase& g) { return g.device; },
             "CUDA device that holds the grid.")
        .def("gridType", [](const DeviceGridBase& g) { return g.type; },
             "GridType enumerator of the grid.")
        .def("gridSize", [](const DeviceGridBase& g) { return g.size; },
             "Byte size of the grid (without padding).")
        .def("activeVoxelCount", [](const DeviceGridBase& g) { return g.counts.activeVoxelCount; },
             "Total number of active voxels in the grid.")
        // The counts index fixed-size arrays.
        .def(
            "activeTileCount",
            [](const DeviceGridBase& g, uint32_t level) {
                if (level < 1 || level > 3)
                    throw nb::value_error("DeviceGridBase.activeTileCount(level): level must be 1, 2, or 3");
                return g.counts.activeTileCount[level - 1];
            },
            "level"_a, "Number of active tiles at the given tree level (1=lower, 2=upper, 3=root).")
        .def(
            "nodeCount",
            [](const DeviceGridBase& g, uint32_t level) {
                if (level >= 3) throw nb::value_error("DeviceGridBase.nodeCount(level): level must be 0, 1, or 2");
                return g.counts.nodeCount[level];
            },
            "level"_a, "Number of nodes at the given tree level (0=leaf, 1=lower, 2=upper).")
        .def("__repr__", [](nb::handle self) {
            // <nanovdb.FloatDeviceGrid: device 0, 2773856 bytes>, from what the
            // handle knows: the grid's own memory is never read on the host.
            const auto& g = nb::cast<const DeviceGridBase&>(self);
            return nb::str("<{}: device {}, {} bytes>").format(nb::inst_name(self), g.device, g.size);
        });

#define NANOVDB_PY_DEVICE_GRID(T, Suffix) \
    defineDeviceGrid<T>(m, #Suffix "DeviceGrid", "A " #Suffix " grid on a CUDA device; see DeviceGridBase.");
#define NANOVDB_PY_FOR_EACH_SCALAR_BUILDT(T, Suffix, GridTypeEnum) NANOVDB_PY_DEVICE_GRID(T, Suffix)
#define NANOVDB_PY_FOR_EACH_VECTOR_BUILDT(T, Suffix, AccessorName, GridTypeEnum) NANOVDB_PY_DEVICE_GRID(T, Suffix)
#define NANOVDB_PY_FOR_EACH_HALF_BUILDT(T, Suffix, GridTypeEnum) NANOVDB_PY_DEVICE_GRID(T, Suffix)
#define NANOVDB_PY_FOR_EACH_POINT_BUILDT(T, Suffix, GridTypeEnum) NANOVDB_PY_DEVICE_GRID(T, Suffix)
#define NANOVDB_PY_FOR_EACH_READONLY_BUILDT(T, Suffix, GridTypeEnum) NANOVDB_PY_DEVICE_GRID(T, Suffix)
#include "../BuildTypes.def"
#undef NANOVDB_PY_DEVICE_GRID
}

// Start of the device side, which the exports present as a 1-D uint8 array.
// @throw std::runtime_error if the handle has no device copy
void* exportedData(DeviceGridHandle& handle, const char* caller)
{
    void* data = handle.deviceData();
    if (data == nullptr) {
        throw std::runtime_error(std::string("DeviceGridHandle.") + caller +
                                 ": the handle has no device copy of its grids; call deviceUpload() first");
    }
    return data;
}

OrderBefore orderBefore(const DeviceGridHandle& handle, const char* caller)
{
    return [&handle, caller](cudaStream_t stream) { handle.orderBefore(stream, caller); };
}

} // namespace

void defineDeviceGridHandle(nb::module_& m)
{
    defineDeviceGrids(m);
    defineDeviceArray(m);

    using HandleT = DeviceGridHandle;
    nb::class_<HandleT> cls(m, "DeviceGridHandle",
        "Holds one or more NanoVDB grids on a host side and a device side, "
        "either of which may be empty. deviceUpload() and deviceDownload() "
        "copy between them. grid(n), handle[i] and iteration return the "
        "host-side grids; deviceGrid(n) returns the device-side ones.");
    cls.def(nb::init<>(),
            "Construct an empty handle. Use DeviceGridHandle(handle), the "
            "nanovdb.tools.cuda.create* factories or nanovdb.io.deviceReadGrid(s) "
            "instead in normal use.")
        .def(
            "__init__",
            [](HandleT& handle, const GridHandle<HostBuffer>& host) { new (&handle) HandleT(host.copy<HostBuffer>()); },
            "handle"_a,
            "Construct a DeviceGridHandle holding a deep copy of a host "
            "GridHandle's grids on its host side. It has no device side until "
            "deviceUpload(), which copies the grids to the device as C++ "
            "nanovdb::cuda::copyTo does. The source handle is left unchanged, "
            "and later changes to it do not reach the copy.")
        .def(
            "__init__",
            [](HandleT&                                                           handle,
               nb::ndarray<uint32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>  cpu_t,
               nb::ndarray<uint32_t, nb::ndim<1>, nb::c_contig, nb::device::cuda> cuda_t) {
                if (cpu_t.size() != cuda_t.size())
                    throw std::invalid_argument("DeviceGridHandle: cpu_t and cuda_t must have the same size");
                new (&handle) HandleT(cpu_t.data(), cuda_t.data(), cpu_t.size() * sizeof(uint32_t));
            },
            "cpu_t"_a.noconvert(),
            "cuda_t"_a.noconvert(),
            nb::keep_alive<1, 2>(),
            nb::keep_alive<1, 3>(),
            "Construct a DeviceGridHandle that views an existing pair of "
            "contiguous 1-D uint32 host and device arrays of the same size, "
            "each aligned to NANOVDB_DATA_ALIGNMENT; the host "
            "array must hold valid grids. The handle copies neither array "
            "and keeps both alive. Raises ValueError for arrays that are "
            "empty, misaligned or of different sizes, or a host array that "
            "does not hold valid grids.");
    cls.def(
        "__init__",
        [](HandleT& handle, nb::ndarray<nb::ndim<1>, nb::c_contig, nb::device::cuda> cuda_t, StreamArg stream) {
            if (cuda_t.dtype() != nb::dtype<uint8_t>() && cuda_t.dtype() != nb::dtype<uint32_t>())
                throw std::invalid_argument("DeviceGridHandle: cuda_t must be a uint8 or uint32 array");
            new (&handle) HandleT(cuda_t.data(), cuda_t.nbytes(), stream);
        },
        "cuda_t"_a.noconvert(),
        "stream"_a = nb::none(),
        nb::keep_alive<1, 2>(),
        "Construct a DeviceGridHandle that views grids already in device "
        "memory: a contiguous 1-D uint8 or uint32 CUDA array, aligned to "
        "NANOVDB_DATA_ALIGNMENT, whose bytes start with one or more grids, "
        "such as another library's NanoVDB buffer exported through DLPack or "
        "the CUDA array interface. The array may extend past the grids. The "
        "handle copies nothing, has no host side until deviceDownload(), and "
        "keeps cuda_t alive; if cuda_t does not own its memory, keep its owner "
        "alive too. It reads and checks the grid headers on stream, a CUDA "
        "stream: an int cudaStream_t handle, a CuPy or PyTorch stream, or None "
        "for nanovdb.cuda.currentStream(), and returns once they are read. "
        "Raises ValueError for an array that is empty, misaligned, of another "
        "dtype or not holding valid grids, or a stream of another device.");
    defineGridHandleCommon(cls);
    cls.def(
           "copy",
           [](const HandleT& handle) {
               return handle.withHost("copy", [](const auto& h) { return HandleT(h.template copy<HostBuffer>()); });
           },
           "Return a new DeviceGridHandle holding a deep copy of this "
           "handle's host-side grids; the copy has no device side until "
           "deviceUpload(). Raises RuntimeError if this handle has no host "
           "copy.")
        .def(
            "gridData",
            [](const HandleT& handle, uint32_t n) {
                if (n >= handle.gridCount())
                    throw nb::index_error("gridData: grid index out of range [0, gridCount()).");
                return handle.withHost("gridData", [n](const auto& h) { return nb::bytes(h.gridData(n), h.gridSize(n)); });
            },
            "n"_a = 0,
            "Raw byte contents of the n-th host-side grid as a Python bytes "
            "object. Raises RuntimeError if the handle has no host copy.")
        .def(
            "write",
            [](const HandleT& handle, const std::string& fileName) { handle.withHost("write", [&](const auto& h) { h.write(fileName); }); },
            "fileName"_a,
            "Write every host-side grid to the given .nvdb file. Raises "
            "RuntimeError if the handle has no host copy.")
        .def(
            "write",
            [](const HandleT& handle, const std::string& fileName, uint32_t n) {
                handle.withHost("write", [&](const auto& h) { h.write(fileName, n); });
            },
            "fileName"_a,
            "n"_a,
            "Write just the n-th host-side grid to the given .nvdb file. "
            "Raises RuntimeError if the handle has no host copy.")
        .def(
            "read",
            [](HandleT& handle, const std::string& fileName) {
                GridHandle<HostBuffer> host;
                host.read(fileName);
                handle = HandleT(std::move(host));
            },
            "fileName"_a,
            "Replace this handle's contents with every grid read from the "
            "given .nvdb file, held on the host side.")
        .def(
            "read",
            [](HandleT& handle, const std::string& fileName, uint32_t n) {
                GridHandle<HostBuffer> host;
                host.read(fileName, n);
                handle = HandleT(std::move(host));
            },
            "fileName"_a,
            "n"_a,
            "Replace this handle's contents with the n-th grid read from the "
            "given .nvdb file, held on the host side.")
        .def(
            "read",
            [](HandleT& handle, const std::string& fileName, const std::string& gridName) {
                GridHandle<HostBuffer> host;
                host.read(fileName, gridName);
                handle = HandleT(std::move(host));
            },
            "fileName"_a,
            "gridName"_a,
            "Replace this handle's contents with the grid of the given name "
            "read from the .nvdb file, held on the host side.")
        .def("deviceGrid", &pyGrid<HandleT, true>, "n"_a = 0,
             nb::keep_alive<0, 1>(),
             "Return the n-th device-side grid as the DeviceGridBase subclass "
             "selected by gridType(n), e.g. FloatDeviceGrid, for the "
             "nanovdb.tools.cuda functions. Returns None if n is out of range, "
             "the BuildT is not bound in Python, or the handle has no device "
             "copy yet. The returned grid keeps this handle alive.")
        .def(
            "deviceData",
            [](const HandleT& handle) -> std::optional<uintptr_t> {
                const void* data = handle.deviceData();
                if (!data) return std::nullopt;
                return reinterpret_cast<uintptr_t>(data);
            },
            "Device address of the device side, as an int, or None before it "
            "exists. The device side is bufferSize() bytes holding gridCount() "
            "grids back to back.")
        .def_prop_ro(
            "__cuda_array_interface__",
            [](HandleT& handle) {
                constexpr const char* caller = "DeviceGridHandle.__cuda_array_interface__";
                void*                 data = exportedData(handle, "__cuda_array_interface__");
                return cudaArrayInterface(data, {size_t(handle.bufferSize())}, typestrOf<uint8_t>(), false,
                                          handle.deviceId(), orderBefore(handle, caller), caller);
            },
            "CUDA array interface (version 3) for the device side as a 1-D "
            "uint8 array, e.g. for cupy.asarray(handle) or "
            "numba.cuda.as_cuda_array(handle). Its stream is "
            "nanovdb.cuda.currentStream(), ordered after the latest transfer. "
            "A consumer of this interface "
            "keeps only the handle alive, so do not reset() or read() the "
            "handle while it is in use; the DLPack export has no such limit. "
            "Raises RuntimeError if the handle has no device copy.")
        .def(
            "__dlpack__",
            [](nb::handle self, nb::args, nb::kwargs kwargs) -> Typed<nb::capsule> {
                auto& handle = nb::cast<HandleT&>(self);
                void* data = exportedData(handle, "__dlpack__");
                // The export shares the device storage, so it outlives reset() and
                // read(); it also keeps the handle, which keeps viewed arrays alive.
                auto* storage = new std::shared_ptr<DeviceStorage>(handle.deviceStorage());
                nb::capsule shared(storage, [](void* p) noexcept { delete static_cast<std::shared_ptr<DeviceStorage>*>(p); });
                constexpr const char* caller = "DeviceGridHandle.__dlpack__";
                return asTyped<nb::capsule>(dlpackCapsule(nb::make_tuple(shared, self), data, {size_t(handle.bufferSize())},
                                                          nb::dtype<uint8_t>(), handle.deviceId(), kwargs,
                                                          orderBefore(handle, caller), caller));
            },
            "DLPack export of the device side as a 1-D uint8 array, e.g. for "
            "torch.from_dlpack(handle). The consumer's stream waits on the "
            "device for the latest transfer; order it after tools that write "
            "the grids on other streams. The array shares the handle's device "
            "memory, so it stays valid after the handle is reset or replaced. "
            "Raises RuntimeError if the handle has no device copy, and "
            "BufferError for copy=True, another dl_device, or a stream that is not an "
            "int, is 0 or below -1, or is on another device.")
        .def(
            "__dlpack_device__",
            [](const HandleT& handle) {
                if (handle.deviceId() < 0) {
                    throw std::runtime_error(
                        "DeviceGridHandle.__dlpack_device__: the handle has no device copy of its grids; "
                        "call deviceUpload() first");
                }
                return nb::make_tuple(kDLCUDA, handle.deviceId());
            },
            "DLPack device (kDLCUDA, device id) of the device side.")
        .def("deviceUpload", &HandleT::upload, "stream"_a = nb::none(),
             "Queue a copy of the host-side grids to the device on stream "
             "(default: nanovdb.cuda.currentStream()) and return without "
             "waiting for it. An int stream must be a live cudaStream_t of the handle's device. The first upload allocates the device side on "
             "the current device; later transfers reuse it, so grids already "
             "returned stay valid. Tools on the same stream run after the "
             "copy, and the exports order their consumers' streams after it. "
             "grid(n), copy() and write() wait for it; until then, do not "
             "modify host-side grids obtained earlier. "
             "Raises RuntimeError if there is no host copy.")
        .def("synchronize", [](const HandleT& handle) { handle.synchronize("synchronize"); },
             "Wait for the latest deviceUpload or deviceDownload. Raises "
             "RuntimeError if it failed.")
        .def("deviceDownload", &HandleT::download, "stream"_a = nb::none(),
             "Queue a copy of the device-side grids back to the host side on "
             "stream (default: nanovdb.cuda.currentStream()) and return "
             "without waiting for it; the first download waits, since it "
             "allocates the host side, except for a handle viewing a caller's "
             "device array. An int stream must be a live cudaStream_t of the handle's device. Tools on the same stream queued "
             "earlier finish before the copy. grid(n), copy() and write() "
             "wait for it; until then, do not read host-side grids obtained "
             "earlier. Raises RuntimeError if there is no device copy.");
    // splitGrids / mergeGrids are host-only: defineGridHandleUtilities is
    // registered for HostBuffer alone. A DeviceGridHandle overload cannot
    // share the module-level name because both would take a Python sequence
    // and nanobind cannot pick an overload by element type. The host
    // mergeGrids raises a TypeError naming this limitation when it is handed
    // a DeviceGridHandle.
}

} // namespace pynanovdb

#endif
