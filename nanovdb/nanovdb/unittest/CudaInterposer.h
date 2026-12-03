// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

/// @file CudaInterposer.h
///
/// @brief Wrappers around the CUDA runtime calls that the NanoVDB headers
///        make, for TestCudaCapture.cu. The wrappers see each call with its
///        file, line and function, and can do two things besides forwarding
///        it:
///        - Defer: make device-to-host copies into pageable memory truly
///          asynchronous (see Interposer).
///        - Audit: record every call on the legacy default stream. That
///          covers calls given stream 0 or cudaStreamLegacy, the synchronous
///          cudaMemcpy, cudaMemset, cudaMalloc and cudaFree, and kernel
///          launches, which CudaLaunchShim.cpp reports.
///
///        Include this header after every CCCL header and before every
///        NanoVDB header, in one translation unit of the executable: the macros at the
///        end rename the calls in everything that follows, and CCCL's include
///        guards keep them out of CCCL. The state is global and not locked,
///        so only one thread may make CUDA calls while a watch is on.

#ifndef NANOVDB_UNITTEST_CUDAINTERPOSER_H_HAS_BEEN_INCLUDED
#define NANOVDB_UNITTEST_CUDAINTERPOSER_H_HAS_BEEN_INCLUDED

#include <cuda_runtime.h>

#include <cxxabi.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace nanovdb_test {

/// @brief What the wrappers do besides forwarding the call.
enum class Watch { Off, Defer, Audit };

/// @brief Legacy-stream uses, keyed by (file, function, call) with the file
///        relative to the nanovdb include root, mapped to the lines of the
///        call sites. A kernel launch is keyed by ("kernel", name, "launch")
///        with no line.
using SiteKey    = std::tuple<std::string, std::string, std::string>;
using LegacyUses = std::map<SiteKey, std::set<int>>;

/// @brief Written to stderr, and the process ended, when the staging buffer
///        for deferred readbacks is full: a silent synchronous copy instead
///        would hide the readbacks the test exists to defer.
constexpr const char* kStagingExhausted = "deferred-readback staging buffer exhausted";

struct Interposer
{
    Watch watch = Watch::Off;

    // Defer: a device-to-host copy into pageable memory goes to a pinned
    // staging buffer, its destination is filled with garbage at once, and
    // the bytes reach the destination at the next synchronizing call
    // (cudaStreamSynchronize, cudaDeviceSynchronize, cudaEventSynchronize,
    // cudaMemcpy, cudaMemset or cudaFree). Every synchronizing call delivers
    // everything, which can only hide a missing synchronize, never invent one.
    // A pending destination that is used as the source of a later copy is
    // delivered first, because stream order would make that copy correct.
    // Kernels are not checked: they cannot read pageable memory without HMM.
    struct Deferred { void* dst; const void* staging; size_t bytes; };
    static constexpr size_t kStagingBytes = size_t(64) << 20;
    char*                 staging = nullptr;
    size_t                stagingUsed = 0;
    std::vector<Deferred> deferred;

    // Audit
    LegacyUses legacy;
    int        launches = 0;
};

inline Interposer& interposer()
{
    static Interposer instance;
    return instance;
}

/// @brief Path relative to the nanovdb include root, e.g. "tools/cuda/GridStats.cuh",
///        whichever include directory the file was found through.
inline std::string includePath(const char* file)
{
    const std::string path(file);
    const size_t root = path.rfind("nanovdb/");
    return root == std::string::npos ? path : path.substr(root + std::strlen("nanovdb/"));
}

inline bool isLegacy(cudaStream_t stream) { return stream == nullptr || stream == cudaStreamLegacy; }

/// @brief Records a legacy-stream use by the library. The tests' own calls,
///        from files under unittest/, are not recorded; kernel launches are
///        recorded from every file.
inline void auditLegacy(const char* file, int line, const char* function, const char* call)
{
    Interposer& ip = interposer();
    if (ip.watch != Watch::Audit) return;
    const std::string path = includePath(file);
    if (path.rfind("unittest/", 0) == 0) return;
    ip.legacy[SiteKey(path, function, call)].insert(line);
}

inline void auditStream(const char* file, int line, const char* function, const char* call, cudaStream_t stream)
{
    if (isLegacy(stream)) auditLegacy(file, line, function, call);
}

/// @brief Waits for every staging copy, then delivers the pending readbacks
///        for which @c pick returns true.
template<typename Pick>
void deliverDeferred(Pick pick)
{
    Interposer& ip = interposer();
    bool any = false;
    for (const auto& d : ip.deferred) any = any || pick(d);
    if (!any) return;
    (::cudaDeviceSynchronize)();
    std::vector<Interposer::Deferred> kept;
    for (const auto& d : ip.deferred) {
        if (pick(d)) std::memcpy(d.dst, d.staging, d.bytes);
        else kept.push_back(d);
    }
    ip.deferred.swap(kept);
    if (ip.deferred.empty()) ip.stagingUsed = 0;
}

inline void deliverAll()
{
    if (interposer().watch == Watch::Defer) deliverDeferred([](const Interposer::Deferred&) { return true; });
}

/// @brief Delivers the pending readbacks that overlap [p, p + bytes), before
///        that range is read as the source of a copy.
inline void deliverOverlapping(const void* p, size_t bytes)
{
    if (interposer().watch != Watch::Defer) return;
    const char* begin = static_cast<const char*>(p);
    const char* end = begin + bytes;
    deliverDeferred([=](const Interposer::Deferred& d) {
        const char* dBegin = static_cast<const char*>(d.dst);
        return dBegin < end && begin < dBegin + d.bytes;
    });
}

/// @brief True if @c dst is pageable host memory and @c src is device memory,
///        as @c kind says or, for cudaMemcpyDefault, as the pointers say.
inline bool isPageableReadback(void* dst, const void* src, cudaMemcpyKind kind)
{
    if (kind != cudaMemcpyDeviceToHost && kind != cudaMemcpyDefault) return false;
    cudaPointerAttributes d{};
    if ((::cudaPointerGetAttributes)(&d, dst) != cudaSuccess) {
        (::cudaGetLastError)(); // clears only the error of the query above
        return false;
    }
    if (d.type != cudaMemoryTypeUnregistered) return false;
    if (kind == cudaMemcpyDeviceToHost) return true;
    cudaPointerAttributes s{};
    if ((::cudaPointerGetAttributes)(&s, src) != cudaSuccess) {
        (::cudaGetLastError)();
        return false;
    }
    return s.type == cudaMemoryTypeDevice || s.type == cudaMemoryTypeManaged;
}

//----------------------------------------------------------------------
// Wrappers
//----------------------------------------------------------------------

/// @brief Wraps a synchronizing call that does no work of its own.
template<typename R>
R afterSynchronizing(R result)
{
    deliverAll();
    return result;
}

inline cudaError_t memcpySync(const char* file, int line, const char* function,
                              void* dst, const void* src, size_t bytes, cudaMemcpyKind kind)
{
    auditLegacy(file, line, function, "cudaMemcpy");
    deliverOverlapping(src, bytes);
    return afterSynchronizing((::cudaMemcpy)(dst, src, bytes, kind));
}

inline cudaError_t memsetSync(const char* file, int line, const char* function, void* ptr, int value, size_t bytes)
{
    auditLegacy(file, line, function, "cudaMemset");
    return afterSynchronizing((::cudaMemset)(ptr, value, bytes));
}

template<typename T>
cudaError_t mallocSync(const char* file, int line, const char* function, T** ptr, size_t bytes)
{
    auditLegacy(file, line, function, "cudaMalloc");
    return (::cudaMalloc)(reinterpret_cast<void**>(ptr), bytes);
}

inline cudaError_t freeSync(const char* file, int line, const char* function, void* ptr)
{
    auditLegacy(file, line, function, "cudaFree");
    return afterSynchronizing((::cudaFree)(ptr));
}

inline cudaError_t memcpyAsync(const char* file, int line, const char* function, void* dst, const void* src,
                               size_t bytes, cudaMemcpyKind kind, cudaStream_t stream = 0)
{
    Interposer& ip = interposer();
    auditStream(file, line, function, "cudaMemcpyAsync", stream);
    deliverOverlapping(src, bytes);
    if (ip.watch == Watch::Defer && isPageableReadback(dst, src, kind)) {
        if (ip.stagingUsed + bytes > Interposer::kStagingBytes) {
            std::fprintf(stderr, "%s by a copy of %zu bytes at %s:%d\n", kStagingExhausted, bytes, file, line);
            std::fflush(stderr);
            _exit(125);
        }
        char* stage = ip.staging + ip.stagingUsed;
        ip.stagingUsed += (bytes + 255) & ~size_t(255);
        const cudaError_t result = (::cudaMemcpyAsync)(stage, src, bytes, cudaMemcpyDeviceToHost, stream);
        std::memset(dst, 0xA5, bytes);
        ip.deferred.push_back({dst, stage, bytes});
        return result;
    }
    return (::cudaMemcpyAsync)(dst, src, bytes, kind, stream);
}

inline cudaError_t memsetAsync(const char* file, int line, const char* function,
                               void* ptr, int value, size_t bytes, cudaStream_t stream = 0)
{
    auditStream(file, line, function, "cudaMemsetAsync", stream);
    return (::cudaMemsetAsync)(ptr, value, bytes, stream);
}

template<typename T>
cudaError_t mallocAsync(const char* file, int line, const char* function, T** ptr, size_t bytes, cudaStream_t stream)
{
    auditStream(file, line, function, "cudaMallocAsync", stream);
    return (::cudaMallocAsync)(reinterpret_cast<void**>(ptr), bytes, stream);
}

inline cudaError_t freeAsync(const char* file, int line, const char* function, void* ptr, cudaStream_t stream)
{
    auditStream(file, line, function, "cudaFreeAsync", stream);
    return (::cudaFreeAsync)(ptr, stream);
}

inline cudaError_t eventRecord(const char* file, int line, const char* function, cudaEvent_t event, cudaStream_t stream = 0)
{
    auditStream(file, line, function, "cudaEventRecord", stream);
    return (::cudaEventRecord)(event, stream);
}

inline cudaError_t streamWaitEvent(const char* file, int line, const char* function,
                                   cudaStream_t stream, cudaEvent_t event, unsigned flags = 0)
{
    auditStream(file, line, function, "cudaStreamWaitEvent", stream);
    return (::cudaStreamWaitEvent)(stream, event, flags);
}

//----------------------------------------------------------------------
// Watch scopes
//----------------------------------------------------------------------

/// @brief Defers readbacks while alive. On every way out, it waits for the
///        device and drops what is still pending, because unwinding may have
///        ended the lifetime of a pending destination.
struct DeferScope
{
    DeferScope()
    {
        Interposer& ip = interposer();
        if (!ip.staging && (::cudaMallocHost)(&ip.staging, Interposer::kStagingBytes) != cudaSuccess) {
            ip.staging = nullptr;
            throw std::runtime_error("cudaMallocHost failed for the deferred-readback staging buffer");
        }
        ip.watch = Watch::Defer;
    }
    ~DeferScope()
    {
        Interposer& ip = interposer();
        ip.watch = Watch::Off;
        (::cudaDeviceSynchronize)();
        ip.deferred.clear();
        ip.stagingUsed = 0;
    }
    DeferScope(const DeferScope&) = delete;
    DeferScope& operator=(const DeferScope&) = delete;
};

/// @brief Records legacy-stream uses while alive, starting from none.
struct AuditScope
{
    AuditScope()
    {
        Interposer& ip = interposer();
        ip.legacy.clear();
        ip.launches = 0;
        ip.watch = Watch::Audit;
    }
    ~AuditScope() { interposer().watch = Watch::Off; }
    AuditScope(const AuditScope&) = delete;
    AuditScope& operator=(const AuditScope&) = delete;
};

} // namespace nanovdb_test

/// @brief Called by CudaLaunchShim.cpp for every kernel launch it intercepts.
///        Not inline, so that it is emitted for the shim to link against.
extern "C" void nanovdb_test_on_kernel_launch(const void* func, cudaStream_t stream)
{
    nanovdb_test::Interposer& ip = nanovdb_test::interposer();
    if (ip.watch != nanovdb_test::Watch::Audit) return;
    ++ip.launches;
    if (!nanovdb_test::isLegacy(stream)) return;
    std::string kernel = "unknown kernel";
#if CUDART_VERSION >= 12030
    const char* name = nullptr;
    if (cudaFuncGetName(&name, func) != cudaSuccess) {
        cudaGetLastError(); // clears only the error of the query above
    } else if (name) {
        int status = 0;
        char* demangled = abi::__cxa_demangle(name, nullptr, nullptr, &status);
        kernel = status == 0 && demangled ? demangled : name;
        std::free(demangled);
        const size_t paren = kernel.find('(');
        if (paren != std::string::npos) kernel.resize(paren);
    }
#else
    (void)func;
#endif
    ip.legacy[nanovdb_test::SiteKey("kernel", kernel, "launch")];
}

#define NANOVDB_TEST_SITE __FILE__, __LINE__, __func__
#define cudaStreamSynchronize(...) ::nanovdb_test::afterSynchronizing((::cudaStreamSynchronize)(__VA_ARGS__))
#define cudaDeviceSynchronize(...) ::nanovdb_test::afterSynchronizing((::cudaDeviceSynchronize)(__VA_ARGS__))
#define cudaEventSynchronize(...)  ::nanovdb_test::afterSynchronizing((::cudaEventSynchronize)(__VA_ARGS__))
#define cudaMemcpy(...)            ::nanovdb_test::memcpySync(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaMemset(...)            ::nanovdb_test::memsetSync(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaMalloc(...)            ::nanovdb_test::mallocSync(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaFree(...)              ::nanovdb_test::freeSync(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaMemcpyAsync(...)       ::nanovdb_test::memcpyAsync(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaMemsetAsync(...)       ::nanovdb_test::memsetAsync(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaMallocAsync(...)       ::nanovdb_test::mallocAsync(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaFreeAsync(...)         ::nanovdb_test::freeAsync(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaEventRecord(...)       ::nanovdb_test::eventRecord(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaStreamWaitEvent(...)   ::nanovdb_test::streamWaitEvent(NANOVDB_TEST_SITE, __VA_ARGS__)

#endif // NANOVDB_UNITTEST_CUDAINTERPOSER_H_HAS_BEEN_INCLUDED
