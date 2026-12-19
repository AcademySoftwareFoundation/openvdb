// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifdef NANOVDB_USE_CUDA

#include "PyDeviceArray.h"
#include "PyStream.h"
#include "../PyTyped.h"

#include <nanobind/stl/string.h>

#include <cstdint> // for int64_t, uintptr_t
#include <stdexcept> // for std::invalid_argument
#include <string>

namespace nb = nanobind;
using namespace nb::literals;

namespace pynanovdb {

namespace {

OrderBefore orderBefore(const DeviceArray& array, const char* caller)
{
    return [&array, caller](cudaStream_t stream) { array.orderBefore(stream, caller); };
}

nb::tuple toTuple(const std::vector<size_t>& shape)
{
    nb::list list;
    for (size_t extent : shape) list.append(extent);
    return nb::tuple(list);
}

} // namespace

nb::dict cudaArrayInterface(const void* data, const std::vector<size_t>& shape, const char* typestr, bool readOnly,
                            int device, const OrderBefore& order, const char* caller, const std::vector<int64_t>& strides)
{
    DeviceGuard        guard(device, caller);
    const cudaStream_t stream = toStream(currentStream(device), device, caller);
    order(stream);
    nb::dict cai;
    cai["shape"] = toTuple(shape);
    cai["typestr"] = typestr;
    cai["data"] = nb::make_tuple(reinterpret_cast<uintptr_t>(data), readOnly);
    cai["version"] = 3;
    if (strides.empty()) {
        cai["strides"] = nb::none();
    } else {
        const int64_t itemsize = std::stoll(typestr + 2); // a typestr ends in the item size, e.g. "<f4"
        nb::list      bytes;
        for (int64_t stride : strides) bytes.append(stride * itemsize);
        cai["strides"] = nb::tuple(bytes);
    }
    cai["stream"] = isLegacyStream(stream) ? kLegacyStream : reinterpret_cast<uintptr_t>(stream);
    return cai;
}

nb::object dlpackCapsule(nb::handle owner, void* data, const std::vector<size_t>& shape, nb::dlpack::dtype dtype,
                         int device, const nb::kwargs& kwargs, const OrderBefore& order, const char* caller,
                         const std::vector<int64_t>& strides)
{
    if (kwargs.contains("copy") && !kwargs["copy"].is_none() && nb::cast<bool>(kwargs["copy"]))
        throw nb::buffer_error((std::string(caller) + ": copy=True is not supported; the export is zero-copy").c_str());
    if (kwargs.contains("dl_device") && !kwargs["dl_device"].is_none()) {
        const auto requested = nb::cast<nb::tuple>(kwargs["dl_device"]);
        if (nb::len(requested) != 2 || nb::cast<int>(requested[0]) != kDLCUDA || nb::cast<int>(requested[1]) != device) {
            throw nb::buffer_error((std::string(caller) + ": the data is on CUDA device " + std::to_string(device) +
                                    " and cannot be exported to another device").c_str());
        }
    }
    int64_t consumer = int64_t(kLegacyStream); // None
    if (kwargs.contains("stream") && !kwargs["stream"].is_none()) {
        nb::handle stream = kwargs["stream"];
        if (!PyLong_Check(stream.ptr()) || PyBool_Check(stream.ptr()) || !nb::try_cast<int64_t>(stream, consumer)) {
            throw nb::buffer_error((std::string(caller) + ": stream must be an int, the consumer's cudaStream_t, or None")
                                       .c_str());
        }
    }
    if (consumer == 0 || consumer < -1) {
        throw nb::buffer_error((std::string(caller) + ": stream " + std::to_string(consumer) +
                                " is not a DLPack stream; pass 1 for the legacy default stream").c_str());
    }
    if (consumer != -1) {
        DeviceGuard guard(device, caller);
        try {
            order(toStream(uintptr_t(consumer), device, caller));
        } catch (const std::invalid_argument& e) {
            throw nb::buffer_error(e.what()); // a stream on another device
        }
    }
    // A framework-less ndarray casts to an unversioned "dltensor" capsule, a
    // valid answer to any DLPack request.
    return nb::cast(nb::ndarray<nb::device::cuda>(data, shape.size(), shape.data(), owner,
                                                  strides.empty() ? nullptr : strides.data(), dtype, kDLCUDA, device));
}

void defineDeviceArray(nb::module_& m)
{
    nb::class_<DeviceArray>(m, "DeviceArray",
        "An array in device memory returned by a nanovdb.tools.cuda function "
        "or a device grid's leaf methods. Use it from CuPy, Numba or PyTorch "
        "through the CUDA array interface or DLPack, e.g. "
        "torch.from_dlpack(array); it keeps its memory alive while any of them "
        "uses it. A view of a grid's leaves is strided, one leaf apart per row. "
        "A read-only array, such as a VoxelBlockManager's, is marked read-only in the CUDA array interface; "
        "the DLPack export cannot carry that flag, so do not write through it. "
        "When the last reference goes, the memory is freed after the work that "
        "wrote it but not after work a consumer queued on a non-blocking "
        "stream: keep the consumer's array alive until that work is done, as "
        "PyTorch asks of its tensors with record_stream.")
        .def_prop_ro("shape", [](const DeviceArray& a) { return toTuple(a.shape()); }, "Shape of the array.")
        .def_prop_ro("dtype", [](const DeviceArray& a) { return std::string(a.typestr()); },
                     "Element type as a CUDA array interface typestr, e.g. '<f4' for float32.")
        .def_prop_ro("readOnly", &DeviceArray::readOnly, "True if the array must not be written.")
        .def("data", [](const DeviceArray& a) { return reinterpret_cast<uintptr_t>(a.data()); },
             "Device address of the first element, as an int.")
        .def("device", &DeviceArray::device, "CUDA device that holds the array.")
        .def_prop_ro("__cuda_array_interface__",
                     [](const DeviceArray& a) {
                         return cudaArrayInterface(a.data(), a.shape(), a.typestr(), a.readOnly(), a.device(),
                                                   orderBefore(a, "DeviceArray.__cuda_array_interface__"),
                                                   "DeviceArray.__cuda_array_interface__", a.strides());
                     },
                     "CUDA array interface (version 3), e.g. for cupy.asarray(array). Its "
                     "stream is nanovdb.cuda.currentStream(), ordered after the work that "
                     "writes the array.")
        .def(
            "__dlpack__",
            [](nb::handle self, nb::args, nb::kwargs kwargs) -> Typed<nb::capsule> {
                const auto& a = nb::cast<const DeviceArray&>(self);
                return asTyped<nb::capsule>(dlpackCapsule(self, a.data(), a.shape(), a.dtype(), a.device(), kwargs,
                                                          orderBefore(a, "DeviceArray.__dlpack__"), "DeviceArray.__dlpack__",
                                                          a.strides()));
            },
            "DLPack export, e.g. for torch.from_dlpack(array). The consumer's stream "
            "waits on the device for the work that writes the array. Raises "
            "BufferError for copy=True, another dl_device, or a stream that is not an "
            "int, is 0 or below -1, or is on another device.")
        .def("__dlpack_device__", [](const DeviceArray& a) { return nb::make_tuple(kDLCUDA, a.device()); },
             "DLPack device (kDLCUDA, device id).")
        .def("__repr__", [](nb::handle self) {
            // <nanovdb.DeviceArray: shape (512, 3), dtype '<f4', device 0>
            const auto& a = nb::cast<const DeviceArray&>(self);
            return nb::str("<{}: shape {}, dtype '{}', device {}{}>")
                .format(nb::inst_name(self), toTuple(a.shape()), a.typestr(), a.device(), a.readOnly() ? ", read-only" : "");
        });
}

} // namespace pynanovdb

#endif // NANOVDB_USE_CUDA
