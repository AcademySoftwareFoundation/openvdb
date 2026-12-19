// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifdef NANOVDB_USE_CUDA

#include "PyDeviceGridHandle.h"
#include "PyDeviceArray.h"
#include "../PyDeviceGrid.h"
#include "../PyGridHandle.h"
#include "../PyTyped.h"

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <cstdint> // for uintptr_t, uint8_t
#include <memory> // for std::shared_ptr
#include <stdexcept> // for std::invalid_argument, std::runtime_error
#include <type_traits> // for std::is_same_v

namespace nb = nanobind;
using namespace nb::literals;
using namespace nanovdb;

namespace pynanovdb {

namespace {

// The typed class of one BuildT, adding the count C++ Grid gates to it.
template<typename BuildT>
void defineDeviceGrid(nb::module_& m, const char* name, const char* doc)
{
    nb::class_<DeviceGrid<BuildT>, DeviceGridBase> cls(m, name, doc);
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
// DeviceGridBase. They bind nothing that reads grid memory.
void defineDeviceGrids(nb::module_& m)
{
    nb::class_<DeviceGridBase>(m, "DeviceGridBase",
        "A grid on a CUDA device, as returned by DeviceGridHandle.deviceGrid(n). "
        "It exposes only what is known without reading device memory: its "
        "address, type and size, and its topology counts, read once when the "
        "grid reached the device (tools never change a grid's topology in "
        "place). Only "
        "nanovdb.tools.cuda functions accept it; host methods and tools take "
        "the host grid from DeviceGridHandle.grid(n) instead. It shares its "
        "handle's device memory, so it stays valid after the handle is reset or "
        "replaced.")
        .def("data", [](const DeviceGridBase& g) { return reinterpret_cast<uintptr_t>(g.data); },
             "Device address of the grid, as an int, e.g. to pass to a CuPy or Numba kernel.")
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
             "allocates the host side. An int stream must be a live cudaStream_t of the handle's device. Tools on the same stream queued "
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
