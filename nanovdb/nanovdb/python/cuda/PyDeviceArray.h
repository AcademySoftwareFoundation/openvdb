// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_CUDA_PYDEVICEARRAY_HAS_BEEN_INCLUDED
#define NANOVDB_CUDA_PYDEVICEARRAY_HAS_BEEN_INCLUDED

#ifdef NANOVDB_USE_CUDA

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <nanovdb/cuda/Buffer.h>

#include "PyCudaUtil.h"
#include "../PyHalf.h" // for nanovdb::Half's DLPack dtype

#include <cuda_runtime_api.h>

#include <cstddef> // for std::byte, size_t
#include <cstdint>
#include <functional> // for std::function, std::multiplies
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
template<> inline const char* typestrOf<nanovdb::Half>() { return "<f2"; }
template<> inline const char* typestrOf<float>() { return "<f4"; }
template<> inline const char* typestrOf<double>() { return "<f8"; }
template<> inline const char* typestrOf<int16_t>() { return "<i2"; }
template<> inline const char* typestrOf<int32_t>() { return "<i4"; }
template<> inline const char* typestrOf<int64_t>() { return "<i8"; }
template<> inline const char* typestrOf<uint32_t>() { return "<u4"; }
template<> inline const char* typestrOf<uint64_t>() { return "<u8"; }
template<> inline const char* typestrOf<uint8_t>() { return "|u1"; }
template<> inline const char* typestrOf<bool>() { return "|b1"; }

/// @brief Checks that @a strides, if any, give one stride per dimension of @a shape.
/// @throw std::logic_error naming @a caller otherwise
inline void requireStrides(const std::vector<size_t>& shape, const std::vector<int64_t>& strides, const std::string& caller)
{
    if (!strides.empty() && strides.size() != shape.size())
        throw std::logic_error(caller + ": strides and shape differ in length");
}

/// @brief An array in device memory that a tools.cuda function returns, e.g.
///        meshToGrid's distances, or that views a device grid, e.g. its leaf
///        values. Python sees it through __cuda_array_interface__ and
///        __dlpack__, so CuPy, Numba and PyTorch can use it without a copy, and
///        it keeps its storage alive. It is C-contiguous unless it has strides.
///        An event marks the end of the work that writes it, which the exports
///        order their consumers' streams after.
class DeviceArray
{
public:
    /// @brief Takes ownership of a device buffer (a nanovdb::cuda::Buffer of any
    ///        element type and resource) holding T elements with @a shape, which
    ///        work queued on @a stream writes. The buffer is freed on @a device's
    ///        legacy default stream, after that work. Call with @a device current.
    template<typename T, typename BufferT>
    static DeviceArray owning(BufferT&& buffer, std::vector<size_t> shape, int device, cudaStream_t stream,
                              const std::string& caller)
    {
        static_assert(!std::is_lvalue_reference_v<BufferT>, "DeviceArray::owning takes the buffer by move");
        if (count(shape) * sizeof(T) > buffer.size_bytes()) throw std::logic_error("DeviceArray: shape exceeds the buffer");
        buffer.set_stream(cudaStream_t(0));
        auto  owned = shareOnDevice(std::move(buffer), device, stream, caller);
        void* data = owned->data();
        return DeviceArray(std::move(owned), data, std::move(shape), {}, nanobind::dtype<T>(), typestrOf<T>(), device,
                           false, std::make_shared<const ReadyEvent>(stream, caller));
    }

    /// @brief Presents T elements at @a data, which @a owner keeps alive and
    ///        the work that @a ready marks writes. @a strides are in elements,
    ///        one per dimension, or empty for a C-contiguous array.
    template<typename T>
    static DeviceArray view(std::shared_ptr<void> owner, const T* data, std::vector<size_t> shape, int device, bool readOnly,
                            std::shared_ptr<const ReadyEvent> ready, std::vector<int64_t> strides = {})
    {
        requireStrides(shape, strides, "DeviceArray");
        return DeviceArray(std::move(owner), const_cast<T*>(data), std::move(shape), std::move(strides),
                           nanobind::dtype<T>(), typestrOf<T>(), device, readOnly, std::move(ready));
    }

    void*                      data() const { return mData; }
    const std::vector<size_t>& shape() const { return mShape; }
    const std::vector<int64_t>& strides() const { return mStrides; } // in elements; empty if C-contiguous

    /// @brief The strides in bytes, as the CUDA array interface gives them; empty if C-contiguous.
    std::vector<int64_t> byteStrides() const
    {
        std::vector<int64_t> bytes;
        for (int64_t stride : mStrides) bytes.push_back(stride * int64_t(mDtype.bits / 8));
        return bytes;
    }
    nanobind::dlpack::dtype    dtype() const { return mDtype; }
    const char*                typestr() const { return mTypestr; }
    int                        device() const { return mDevice; }
    bool                       readOnly() const { return mReadOnly; }

    /// @brief Makes work queued on @a stream from now on wait for the array's data.
    void orderBefore(cudaStream_t stream, const std::string& caller) const
    {
        if (mReady) mReady->orderBefore(stream, caller);
    }

private:
    DeviceArray(std::shared_ptr<void> owner, void* data, std::vector<size_t> shape, std::vector<int64_t> strides,
                nanobind::dlpack::dtype dtype, const char* typestr, int device, bool readOnly,
                std::shared_ptr<const ReadyEvent> ready)
        : mOwner(std::move(owner))
        , mData(data)
        , mShape(std::move(shape))
        , mStrides(std::move(strides))
        , mDtype(dtype)
        , mTypestr(typestr)
        , mDevice(device)
        , mReadOnly(readOnly)
        , mReady(std::move(ready))
    {
    }

    static size_t count(const std::vector<size_t>& shape)
    {
        return std::accumulate(shape.begin(), shape.end(), size_t(1), std::multiplies<size_t>());
    }

    std::shared_ptr<void>   mOwner;
    void*                   mData = nullptr;
    std::vector<size_t>     mShape;
    std::vector<int64_t>    mStrides;
    nanobind::dlpack::dtype mDtype{};
    const char*             mTypestr = "";
    int                     mDevice = -1;
    bool                    mReadOnly = false;
    std::shared_ptr<const ReadyEvent> mReady; // null when the data needs no wait
};

/// @brief Makes work queued on a stream from now on wait for an export's data.
using OrderBefore = std::function<void(cudaStream_t)>;

/// @brief The CUDA array interface (version 3) of device memory on @a device,
///        with @a strides in bytes, or C-contiguous if they are empty. Its
///        stream is the device's current stream, which @a order first makes
///        wait for the data, as PyTorch reports its own current stream.
nanobind::dict cudaArrayInterface(const void* data, const std::vector<size_t>& shape, const char* typestr, bool readOnly,
                                  int device, const OrderBefore& order, const char* caller,
                                  const std::vector<int64_t>& strides = {});

/// @brief A DLPack capsule over device memory on @a device, with @a strides in
///        elements or C-contiguous if they are empty, that keeps @a owner
///        alive. @a order makes the stream the consumer names in @a kwargs
///        wait for the data: None means the legacy default stream, and -1
///        that the consumer orders its own work.
/// @throw nanobind::buffer_error naming @a caller if @a kwargs ask for a copy,
///        for another device, or for a stream that is not an int, is 0 (which
///        DLPack leaves ambiguous) or below -1, or is on another device
nanobind::object dlpackCapsule(nanobind::handle owner, void* data, const std::vector<size_t>& shape,
                               nanobind::dlpack::dtype dtype, int device, const nanobind::kwargs& kwargs,
                               const OrderBefore& order, const char* caller, const std::vector<int64_t>& strides = {});

/// @brief Register DeviceArray on module @a m.
void defineDeviceArray(nanobind::module_& m);

} // namespace pynanovdb

#endif // NANOVDB_USE_CUDA

#endif // NANOVDB_CUDA_PYDEVICEARRAY_HAS_BEEN_INCLUDED
