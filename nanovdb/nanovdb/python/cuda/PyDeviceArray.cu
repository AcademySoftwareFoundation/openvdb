// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifdef NANOVDB_USE_CUDA

#include "PyDeviceArray.h"

#include <nanobind/stl/string.h>

#include <cstdint> // for uintptr_t
#include <string>

namespace nb = nanobind;
using namespace nb::literals;

namespace pynanovdb {

namespace {

nb::tuple toTuple(const std::vector<size_t>& shape)
{
    nb::list list;
    for (size_t extent : shape) list.append(extent);
    return nb::tuple(list);
}

} // namespace

nb::dict cudaArrayInterface(const void* data, const std::vector<size_t>& shape, const char* typestr)
{
    nb::dict cai;
    cai["shape"] = toTuple(shape);
    cai["typestr"] = typestr;
    cai["data"] = nb::make_tuple(reinterpret_cast<uintptr_t>(data), false);
    cai["version"] = 3;
    cai["strides"] = nb::none();
    cai["stream"] = 1;
    return cai;
}

nb::object dlpackCapsule(nb::handle owner, void* data, const std::vector<size_t>& shape, nb::dlpack::dtype dtype, int device)
{
    // A framework-less ndarray casts to an unversioned "dltensor" capsule, a
    // valid answer to any DLPack request.
    return nb::cast(nb::ndarray<nb::device::cuda>(data, shape.size(), shape.data(), owner, nullptr, dtype, kDLCUDA, device));
}

void defineDeviceArray(nb::module_& m)
{
    nb::class_<DeviceArray>(m, "DeviceArray",
        "A C-contiguous array in device memory returned by a nanovdb.tools.cuda "
        "function. Use it from CuPy, Numba or PyTorch through the CUDA array "
        "interface or DLPack, e.g. torch.from_dlpack(array); it keeps its "
        "memory alive while any of them uses it.")
        .def_prop_ro("shape", [](const DeviceArray& a) { return toTuple(a.shape); }, "Shape of the array.")
        .def_prop_ro("dtype", [](const DeviceArray& a) { return std::string(a.typestr); },
                     "Element type as a CUDA array interface typestr, e.g. '<f4' for float32.")
        .def("data", [](const DeviceArray& a) { return reinterpret_cast<uintptr_t>(a.data); },
             "Device address of the first element, as an int.")
        .def("device", [](const DeviceArray& a) { return a.device; }, "CUDA device that holds the array.")
        .def_prop_ro("__cuda_array_interface__",
                     [](const DeviceArray& a) { return cudaArrayInterface(a.data, a.shape, a.typestr); },
                     "CUDA array interface (version 3), e.g. for cupy.asarray(array).")
        .def(
            "__dlpack__",
            [](nb::handle self, nb::args, nb::kwargs) {
                const auto& a = nb::cast<const DeviceArray&>(self);
                return dlpackCapsule(self, a.data, a.shape, a.dtype, a.device);
            },
            "DLPack export, e.g. for torch.from_dlpack(array). The data is ready on any stream.")
        .def("__dlpack_device__", [](const DeviceArray& a) { return nb::make_tuple(kDLCUDA, a.device); },
             "DLPack device (kDLCUDA, device id).")
        .def("__repr__", [](const DeviceArray& a) {
            return nb::str("DeviceArray(shape={}, dtype='{}', device={})").format(toTuple(a.shape), a.typestr, a.device);
        });
}

} // namespace pynanovdb

#endif // NANOVDB_USE_CUDA
