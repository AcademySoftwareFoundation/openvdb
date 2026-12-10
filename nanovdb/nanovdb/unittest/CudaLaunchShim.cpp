// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

/// @file CudaLaunchShim.cpp
///
/// @brief Interposes the CUDA runtime's kernel launch entry points so that
///        TestCudaCapture.cu sees the stream of every kernel launch, including
///        <<<>>> launches and the ones CUB makes. Each definition here takes
///        precedence over the shared CUDA runtime's, forwards to it, and then
///        reports the launch with its result, so the executable must link the
///        shared runtime and libdl.
///        Not intercepted: the per-thread-default-stream variants (_ptsz),
///        used only by a build with --default-stream per-thread, which
///        CudaInterposer.h rejects with #error, and
///        cudaLaunchCooperativeKernel. TestCudaLaunchShim checks that plain
///        launches are seen.

#include "CudaInterposer.h" // for kHarnessError and kHarnessExit

#include <dlfcn.h>
#include <unistd.h>

#include <cstdio>

extern "C" void nanovdb_test_on_kernel_launch(const void* func, cudaStream_t stream, cudaError_t result);

namespace {

void* realFunction(const char* name)
{
    void* f = dlsym(RTLD_NEXT, name);
    if (!f) {
        std::fprintf(stderr, "%sCudaLaunchShim: dlsym(RTLD_NEXT, \"%s\") failed: %s\n", nanovdb_test::kHarnessError, name,
                     dlerror());
        std::fflush(stderr);
        _exit(nanovdb_test::kHarnessExit);
    }
    return f;
}

} // namespace

extern "C" cudaError_t cudaLaunchKernel(const void* func, dim3 grid, dim3 block, void** args, size_t sharedMem, cudaStream_t stream)
{
    using Fn = cudaError_t (*)(const void*, dim3, dim3, void**, size_t, cudaStream_t);
    static const Fn real = reinterpret_cast<Fn>(realFunction("cudaLaunchKernel"));
    const cudaError_t result = real(func, grid, block, args, sharedMem, stream);
    nanovdb_test_on_kernel_launch(func, stream, result);
    return result;
}

extern "C" cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t* config, const void* func, void** args)
{
    using Fn = cudaError_t (*)(const cudaLaunchConfig_t*, const void*, void**);
    static const Fn real = reinterpret_cast<Fn>(realFunction("cudaLaunchKernelExC"));
    const cudaError_t result = real(config, func, args);
    nanovdb_test_on_kernel_launch(func, config ? config->stream : cudaStream_t(0), result);
    return result;
}
