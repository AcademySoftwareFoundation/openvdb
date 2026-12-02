// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_CUDA_PYCUDAUTIL_HAS_BEEN_INCLUDED
#define NANOVDB_CUDA_PYCUDAUTIL_HAS_BEEN_INCLUDED

#ifdef NANOVDB_USE_CUDA

// CUDA error handling for the bindings: raise instead of exiting, as NanoVDB's
// cudaCheck does. Host-callable only, so host-compiled translation units may
// include it.

#include <cuda_runtime_api.h>

#include <cstdint> // for uintptr_t
#include <stdexcept> // for std::runtime_error
#include <string>

namespace pynanovdb {

/// @throw std::runtime_error naming @a caller if @a err is not cudaSuccess
inline void checkCuda(cudaError_t err, const std::string& caller)
{
    if (err == cudaSuccess) return;
    cudaGetLastError(); // clear a non-sticky error so later calls are not blamed for it
    throw std::runtime_error(caller + ": " + cudaGetErrorString(err));
}

/// @brief A CUDA stream passed from Python as an int (0 for the legacy default stream).
inline cudaStream_t toStream(uintptr_t stream) { return reinterpret_cast<cudaStream_t>(stream); }

/// @brief Raises on a failed kernel launch, then waits for @a stream: tools.cuda
///        functions return once their work is done.
inline void finish(cudaStream_t stream, const std::string& caller)
{
    checkCuda(cudaGetLastError(), caller);
    checkCuda(cudaStreamSynchronize(stream), caller);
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

} // namespace pynanovdb

#endif // NANOVDB_USE_CUDA

#endif // NANOVDB_CUDA_PYCUDAUTIL_HAS_BEEN_INCLUDED
