// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_CUDA_PYDEVICEARRAY_HAS_BEEN_INCLUDED
#define NANOVDB_CUDA_PYDEVICEARRAY_HAS_BEEN_INCLUDED

#ifdef NANOVDB_USE_CUDA

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <nanovdb/cuda/Buffer.h>

#include <cuda_runtime_api.h>

#include <cstddef> // for std::byte, size_t
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace pynanovdb {

/// @brief DLPack's device type for CUDA memory.
inline constexpr int kDLCUDA = 2;

/// @brief A C-contiguous array in device memory that a tools.cuda function
///        returns, e.g. meshToGrid's distances. Python sees it through
///        __cuda_array_interface__ and __dlpack__, so CuPy, Numba and PyTorch
///        can use it without a copy, and it keeps its storage alive.
struct DeviceArray
{
    std::shared_ptr<void>     owner; // frees the storage on its device
    void*                     data = nullptr;
    std::vector<size_t>       shape;
    nanobind::dlpack::dtype   dtype{};
    const char*               typestr = ""; // CUDA array interface type, e.g. "<f4"
    int                       device = -1;
};

/// @brief The CUDA array interface (version 3) typestr of T.
template<typename T> const char* typestrOf();
template<> inline const char* typestrOf<float>() { return "<f4"; }
template<> inline const char* typestrOf<double>() { return "<f8"; }
template<> inline const char* typestrOf<int32_t>() { return "<i4"; }
template<> inline const char* typestrOf<uint32_t>() { return "<u4"; }
template<> inline const char* typestrOf<uint64_t>() { return "<u8"; }
template<> inline const char* typestrOf<uint8_t>() { return "|u1"; }

/// @brief Takes ownership of a device buffer that holds elements of T and
///        presents it with @a shape; the buffer is freed on @a device.
template<typename T>
DeviceArray makeDeviceArray(nanovdb::cuda::Buffer<std::byte>&& buffer, std::vector<size_t> shape, int device)
{
    using BufferT = nanovdb::cuda::Buffer<std::byte>;
    auto*       moved = new BufferT(std::move(buffer));
    DeviceArray array;
    array.data = moved->data();
    array.owner = std::shared_ptr<void>(moved, [device](void* p) {
        int previous = -1;
        const bool restore = cudaGetDevice(&previous) == cudaSuccess && previous != device && cudaSetDevice(device) == cudaSuccess;
        delete static_cast<BufferT*>(p);
        if (restore) cudaSetDevice(previous);
    });
    array.shape = std::move(shape);
    array.dtype = nanobind::dtype<T>();
    array.typestr = typestrOf<T>();
    array.device = device;
    return array;
}

/// @brief The CUDA array interface (version 3) of C-contiguous device memory.
///        All tools finish before they return, so the legacy default stream
///        (1) is a valid synchronization point.
nanobind::dict cudaArrayInterface(const void* data, const std::vector<size_t>& shape, const char* typestr);

/// @brief A DLPack capsule over C-contiguous device memory that keeps @a owner alive.
nanobind::object dlpackCapsule(nanobind::handle owner, void* data, const std::vector<size_t>& shape,
                               nanobind::dlpack::dtype dtype, int device);

/// @brief Register DeviceArray on module @a m.
void defineDeviceArray(nanobind::module_& m);

} // namespace pynanovdb

#endif // NANOVDB_USE_CUDA

#endif // NANOVDB_CUDA_PYDEVICEARRAY_HAS_BEEN_INCLUDED
