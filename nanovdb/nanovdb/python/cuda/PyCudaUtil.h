// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_CUDA_PYCUDAUTIL_HAS_BEEN_INCLUDED
#define NANOVDB_CUDA_PYCUDAUTIL_HAS_BEEN_INCLUDED

#ifdef NANOVDB_USE_CUDA

// CUDA helpers for the bindings, which raise where NanoVDB's cudaCheck exits.
// Host-callable only, so host-compiled translation units may include it.

#include <nanovdb/NanoVDB.h>

#include <cuda_runtime_api.h>

#include <cstddef> // for offsetof
#include <cstdint> // for uintptr_t, uint32_t, uint64_t
#include <memory> // for std::shared_ptr
#include <stdexcept> // for std::invalid_argument, std::runtime_error
#include <string>
#include <utility> // for std::move

namespace pynanovdb {

/// @throw std::runtime_error naming @a caller if @a err is not cudaSuccess
inline void checkCuda(cudaError_t err, const std::string& caller)
{
    if (err == cudaSuccess) return;
    cudaGetLastError(); // clear a non-sticky error so later calls are not blamed for it
    throw std::runtime_error(caller + ": " + cudaGetErrorString(err));
}

/// @brief Makes @a device current for its lifetime, restoring the previous one.
///        A negative device leaves the current device alone.
class DeviceGuard
{
    int mPrevious = -1;

public:
    DeviceGuard(int device, const std::string& caller)
    {
        if (device < 0) return;
        checkCuda(cudaGetDevice(&mPrevious), caller);
        if (mPrevious != device) checkCuda(cudaSetDevice(device), caller);
    }
    ~DeviceGuard()
    {
        if (mPrevious >= 0) cudaSetDevice(mPrevious);
    }
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;
};

/// @brief Calls @a f with @a device current, then restores the previous device.
///        Never throws, for destructors and deleters.
template<typename F>
void onDevice(int device, F&& f) noexcept
{
    int        previous = -1;
    const bool restore = device >= 0 && cudaGetDevice(&previous) == cudaSuccess && previous != device &&
                         cudaSetDevice(device) == cudaSuccess;
    f();
    if (restore) cudaSetDevice(previous);
}

/// @brief Shares @a object, destroying it with @a device current, as the
///        stream-ordered frees of its device buffers require.
template<typename T>
std::shared_ptr<T> shareOnDevice(T&& object, int device)
{
    return std::shared_ptr<T>(new T(std::move(object)), [device](T* p) { onDevice(device, [p] { delete p; }); });
}

/// @brief A CUDA stream passed from Python as an int, for work on @a device.
///        0, 1 and 2 are the default streams of the current device.
/// @throw std::invalid_argument if the stream belongs to another device
///        (checked with CUDA 12.8 and later)
inline cudaStream_t toStream(uintptr_t stream, int device, const std::string& caller)
{
    const auto s = reinterpret_cast<cudaStream_t>(stream);
#if CUDART_VERSION >= 12080
    if (stream > 2 && device >= 0) {
        int streamDevice = -1;
        checkCuda(cudaStreamGetDevice(s, &streamDevice), caller);
        if (streamDevice != device) {
            throw std::invalid_argument(caller + ": the stream belongs to device " + std::to_string(streamDevice) +
                                        ", not the grid's device " + std::to_string(device));
        }
    }
#else
    (void)device;
    (void)caller;
#endif
    return s;
}

/// @brief Raises on a failed kernel launch, then waits for @a stream: tools.cuda
///        functions return once their work is done.
inline void finish(cudaStream_t stream, const std::string& caller)
{
    checkCuda(cudaGetLastError(), caller);
    checkCuda(cudaStreamSynchronize(stream), caller);
}

/// @brief Copies a T from device address @a address to the host and waits for it.
template<typename T>
T readDevice(const void* address, cudaStream_t stream, const std::string& caller)
{
    T value{};
    checkCuda(cudaMemcpyAsync(&value, address, sizeof(T), cudaMemcpyDeviceToHost, stream), caller);
    checkCuda(cudaStreamSynchronize(stream), caller);
    return value;
}

/// @brief Header fields of a grid in device memory, read as util::cuda::DeviceGridTraits
///        reads them but raising on a CUDA error.
template<typename BuildT>
struct DeviceGridHeader
{
    using GridT = nanovdb::NanoGrid<BuildT>;
    using TreeDataT = typename nanovdb::NanoTree<BuildT>::DataType;

    /// @brief Number of value indices of an index grid, including the background.
    static uint64_t valueCount(const GridT* grid, cudaStream_t stream, const std::string& caller)
    {
        return readDevice<uint64_t>(nanovdb::util::PtrAdd(grid, offsetof(nanovdb::GridData, mData1)), stream, caller);
    }
    static uint64_t activeVoxelCount(const GridT* grid, cudaStream_t stream, const std::string& caller)
    {
        return readDevice<uint64_t>(nanovdb::util::PtrAdd(grid, GridT::memUsage() + offsetof(TreeDataT, mVoxelCount)),
                                    stream, caller);
    }
    static TreeDataT treeData(const GridT* grid, cudaStream_t stream, const std::string& caller)
    {
        return readDevice<TreeDataT>(nanovdb::util::PtrAdd(grid, GridT::memUsage()), stream, caller);
    }
    static uint32_t leafCount(const GridT* grid, cudaStream_t stream, const std::string& caller)
    {
        return readDevice<uint32_t>(nanovdb::util::PtrAdd(grid, GridT::memUsage() + offsetof(TreeDataT, mNodeCount)),
                                    stream, caller);
    }
};

} // namespace pynanovdb

#endif // NANOVDB_USE_CUDA

#endif // NANOVDB_CUDA_PYCUDAUTIL_HAS_BEEN_INCLUDED
