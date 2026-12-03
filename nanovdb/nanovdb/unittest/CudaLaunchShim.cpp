// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

/// @file CudaLaunchShim.cpp
///
/// @brief Interposes the CUDA runtime's kernel launch entry points so that
///        TestCudaCapture.cu sees the stream of every kernel launch, including
///        <<<>>> launches and the ones CUB makes. Each definition here takes
///        precedence over the shared CUDA runtime's, then forwards to it, so
///        the executable must link the shared runtime and libdl.

#include <cuda_runtime_api.h>
#include <dlfcn.h>

extern "C" void nanovdb_test_on_kernel_launch(const void* func, cudaStream_t stream);

extern "C" cudaError_t cudaLaunchKernel(const void* func, dim3 grid, dim3 block, void** args, size_t sharedMem, cudaStream_t stream)
{
    using Fn = cudaError_t (*)(const void*, dim3, dim3, void**, size_t, cudaStream_t);
    static const Fn real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "cudaLaunchKernel"));
    nanovdb_test_on_kernel_launch(func, stream);
    return real(func, grid, block, args, sharedMem, stream);
}

extern "C" cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t* config, const void* func, void** args)
{
    using Fn = cudaError_t (*)(const cudaLaunchConfig_t*, const void*, void**);
    static const Fn real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "cudaLaunchKernelExC"));
    nanovdb_test_on_kernel_launch(func, config ? config->stream : cudaStream_t(0));
    return real(config, func, args);
}
