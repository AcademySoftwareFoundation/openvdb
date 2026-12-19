// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_CUDA_PYDEVICEARRAY_HAS_BEEN_INCLUDED
#define NANOVDB_CUDA_PYDEVICEARRAY_HAS_BEEN_INCLUDED

#ifdef NANOVDB_USE_CUDA

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <nanovdb/cuda/Buffer.h>

#include "PyCudaUtil.h"

#include <cuda_runtime_api.h>

#include <cstddef> // for std::byte, size_t
#include <cstdint>
#include <functional> // for std::multiplies
#include <memory>
#include <numeric> // for std::accumulate
#include <stdexcept> // for std::logic_error
#include <string>
#include <type_traits> // for std::is_lvalue_reference_v
#include <utility>
#include <vector>

namespace pynanovdb {

/// @brief DLPack's device type for CUDA memory.
inline constexpr int kDLCUDA = nanobind::device::cuda::value;

/// @brief The CUDA array interface (version 3) typestr of T.
template<typename T>
const char* typestrOf()
{
    static_assert(sizeof(T) == 0, "typestrOf: unsupported element type");
    return "";
}
template<> inline const char* typestrOf<float>() { return "<f4"; }
template<> inline const char* typestrOf<double>() { return "<f8"; }
template<> inline const char* typestrOf<int32_t>() { return "<i4"; }
template<> inline const char* typestrOf<uint32_t>() { return "<u4"; }
template<> inline const char* typestrOf<uint64_t>() { return "<u8"; }
template<> inline const char* typestrOf<uint8_t>() { return "|u1"; }
template<> inline const char* typestrOf<bool>() { return "|b1"; }

/// @brief A C-contiguous array in device memory that a tools.cuda function
///        returns, e.g. meshToGrid's distances. Python sees it through
///        __cuda_array_interface__ and __dlpack__, so CuPy, Numba and PyTorch
///        can use it without a copy, and it keeps its storage alive.
class DeviceArray
{
public:
    /// @brief Takes ownership of a device buffer (a nanovdb::cuda::Buffer of any
    ///        element type and resource) holding T elements with @a shape, which
    ///        work queued on @a stream writes. The buffer is freed on @a device's
    ///        legacy default stream, after that work.
    template<typename T, typename BufferT>
    static DeviceArray owning(BufferT&& buffer, std::vector<size_t> shape, int device, cudaStream_t stream,
                              const std::string& caller)
    {
        static_assert(!std::is_lvalue_reference_v<BufferT>, "DeviceArray::owning takes the buffer by move");
        if (count(shape) * sizeof(T) > buffer.size_bytes()) throw std::logic_error("DeviceArray: shape exceeds the buffer");
        buffer.set_stream(cudaStream_t(0));
        auto  owned = shareOnDevice(std::move(buffer), device, stream, caller);
        void* data = owned->data();
        return DeviceArray(std::move(owned), data, std::move(shape), nanobind::dtype<T>(), typestrOf<T>(), device, false);
    }

    /// @brief Presents T elements at @a data, which @a owner keeps alive.
    template<typename T>
    static DeviceArray view(std::shared_ptr<void> owner, const T* data, std::vector<size_t> shape, int device, bool readOnly)
    {
        return DeviceArray(std::move(owner), const_cast<T*>(data), std::move(shape), nanobind::dtype<T>(), typestrOf<T>(),
                           device, readOnly);
    }

    void*                      data() const { return mData; }
    const std::vector<size_t>& shape() const { return mShape; }
    nanobind::dlpack::dtype    dtype() const { return mDtype; }
    const char*                typestr() const { return mTypestr; }
    int                        device() const { return mDevice; }
    bool                       readOnly() const { return mReadOnly; }

private:
    DeviceArray(std::shared_ptr<void> owner, void* data, std::vector<size_t> shape, nanobind::dlpack::dtype dtype,
                const char* typestr, int device, bool readOnly)
        : mOwner(std::move(owner))
        , mData(data)
        , mShape(std::move(shape))
        , mDtype(dtype)
        , mTypestr(typestr)
        , mDevice(device)
        , mReadOnly(readOnly)
    {
    }

    static size_t count(const std::vector<size_t>& shape)
    {
        return std::accumulate(shape.begin(), shape.end(), size_t(1), std::multiplies<size_t>());
    }

    std::shared_ptr<void>   mOwner;
    void*                   mData = nullptr;
    std::vector<size_t>     mShape;
    nanobind::dlpack::dtype mDtype{};
    const char*             mTypestr = "";
    int                     mDevice = -1;
    bool                    mReadOnly = false;
};

/// @brief The CUDA array interface (version 3) of C-contiguous device memory.
///        All tools finish before they return, so the legacy default stream
///        (1) is a valid synchronization point.
nanobind::dict cudaArrayInterface(const void* data, const std::vector<size_t>& shape, const char* typestr, bool readOnly);

/// @brief A DLPack capsule over C-contiguous device memory on @a device that
///        keeps @a owner alive.
/// @throw nanobind::buffer_error naming @a caller if @a kwargs ask for a copy
///        or for another device, which a zero-copy export cannot give
nanobind::object dlpackCapsule(nanobind::handle owner, void* data, const std::vector<size_t>& shape,
                               nanobind::dlpack::dtype dtype, int device, const nanobind::kwargs& kwargs,
                               const char* caller);

/// @brief Register DeviceArray on module @a m.
void defineDeviceArray(nanobind::module_& m);

} // namespace pynanovdb

#endif // NANOVDB_USE_CUDA

#endif // NANOVDB_CUDA_PYDEVICEARRAY_HAS_BEEN_INCLUDED
