// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifdef NANOVDB_USE_CUDA

#include "PyDeviceGridHandle.h"
#include "../PyGridHandle.h"

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <stdexcept> // for std::invalid_argument

namespace nb = nanobind;
using namespace nb::literals;
using namespace nanovdb;

namespace pynanovdb {

void defineDeviceGridHandle(nb::module_& m)
{
    using HandleT = DeviceGridHandle;
    nb::class_<HandleT> cls(m, "DeviceGridHandle",
        "Holds one or more NanoVDB grids on a host side and a device side, "
        "either of which may be empty. deviceUpload() and deviceDownload() "
        "copy between them. grid(n), handle[i] and iteration return the "
        "host-side grids; deviceGrid(n) returns the device-side ones.");
    cls.def(nb::init<>(),
            "Construct an empty handle. Use the nanovdb.tools.cuda.create* "
            "factories or nanovdb.io.deviceReadGrid(s) instead in normal use.")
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
             "Return the n-th device-side grid as a typed Grid subclass "
             "selected by gridType(n). Returns None if n is out of range, the "
             "BuildT is not bound in Python, or the handle has no device copy "
             "yet. The returned grid keeps this handle alive.")
        .def("deviceUpload", &HandleT::upload, "sync"_a = true,
             "Copy the host-side grids to the device, allocating the device "
             "side on the current device the first time. Later transfers "
             "reuse the existing storage, so grids already returned stay "
             "valid. If sync is True the call blocks until the copy "
             "completes. If sync is False the copy overlaps other host work, "
             "and the next access to the handle (grid(n), deviceGrid(n), "
             "copy(), write(), ...) waits for it; until then, do not modify "
             "host-side grids obtained earlier. Raises RuntimeError if there "
             "is no host copy.")
        .def("deviceDownload", &HandleT::download, "sync"_a = true,
             "Copy the device-side grids back to the host side. If sync is "
             "True the call blocks until the copy completes. If sync is False "
             "the copy overlaps other host work, and the next access to the "
             "handle (grid(n), deviceGrid(n), copy(), write(), ...) waits for "
             "it; until then, do not read host-side grids obtained earlier. "
             "Raises RuntimeError if there is no device copy.");
    // splitGrids / mergeGrids are host-only: defineGridHandleUtilities is
    // registered for HostBuffer alone. A DeviceGridHandle overload cannot
    // share the module-level name because both would take a Python sequence
    // and nanobind cannot pick an overload by element type. The host
    // mergeGrids raises a TypeError naming this limitation when it is handed
    // a DeviceGridHandle.
}

} // namespace pynanovdb

#endif
