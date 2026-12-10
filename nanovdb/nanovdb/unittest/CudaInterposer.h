// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

/// @file CudaInterposer.h
///
/// @brief Wrappers around the CUDA runtime calls that the NanoVDB headers
///        make, for TestCudaCapture.cu. The wrappers see each call with its
///        file, line and function, and can do two things besides forwarding
///        it:
///        - Defer: make device-to-host copies truly asynchronous (see
///          Interposer).
///        - Audit: record every use, by a wrapped call or a kernel launch, of
///          a stream other than the one the caller passed: the legacy default
///          stream (a stream argument of 0 or cudaStreamLegacy, and the
///          synchronous cudaMemcpy, cudaMemset, cudaMalloc, cudaFree,
///          cudaMallocManaged, cudaMallocHost and cudaFreeHost), the
///          per-thread default stream, any other stream, and
///          cudaDeviceSynchronize. Kernel launches are seen through
///          CudaLaunchShim.cpp, which calls nanovdb_test_on_kernel_launch():
///          the test file must define it and forward to onKernelLaunch().
///
///        In the test file, include this header after every CCCL header and
///        before every NanoVDB header: the macros at the end rename the calls
///        in everything that follows, and CCCL's include guards keep them out
///        of CCCL. The state lives in inline functions, so it is shared by
///        every translation unit that includes the header; CudaLaunchShim.cpp
///        includes it only for kHarnessError and kHarnessExit, and makes no
///        wrapped call. The calls CCCL makes itself are
///        therefore not seen, apart from its kernel launches. The state is
///        global and not locked, so only one thread may make CUDA calls while
///        a watch is on, and watch scopes do not nest. Stream 0 is taken to be
///        the legacy default stream, so compiling with --default-stream
///        per-thread is an error.
///
///        The diagnostic queries that the wrappers make keep the caller's
///        error state: cudaPointerGetAttributes and cudaFuncGetName are
///        skipped while a CUDA error is pending, and cudaStreamGetFlags, which
///        is made even then (see isBlocking), clears its own error only when
///        none was pending. A pointer query that fails with one of its own
///        documented errors is a harness error; any other error it reports
///        is left untouched for the forwarded call to report.

#ifndef NANOVDB_UNITTEST_CUDAINTERPOSER_H_HAS_BEEN_INCLUDED
#define NANOVDB_UNITTEST_CUDAINTERPOSER_H_HAS_BEEN_INCLUDED

#include <cuda_runtime.h>

#if defined(CUDA_API_PER_THREAD_DEFAULT_STREAM)
#error "CudaInterposer.h assumes that stream 0 is the legacy default stream; do not compile with --default-stream per-thread"
#endif

#include <cxxabi.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace nanovdb_test {

/// @brief What the wrappers do besides forwarding the call.
enum class Watch { Off, Defer, Audit };

/// @brief The garbage byte that fills a deferred destination, and that the
///        tests fill results with before a run that must overwrite them.
constexpr unsigned char kPoisonByte = 0xA5;

/// @brief Starts the message written to stderr when the harness itself
///        fails, after which the process ends with kHarnessExit.
constexpr const char* kHarnessError = "harness error: ";
constexpr int         kHarnessExit = 125;

/// @brief A call site, as the macros at the end of this header pass it.
struct Site
{
    const char* file;
    int         line;
    const char* function;  // __func__, which names the known-list entries
    const char* signature; // __PRETTY_FUNCTION__, which tells overloads apart
};

[[noreturn]] inline void harnessFailure(const Site& site, const std::string& what)
{
    std::fprintf(stderr, "%s%s at %s:%d\n", kHarnessError, what.c_str(), site.file, site.line);
    std::fflush(stderr);
    _exit(kHarnessExit);
}

/// @brief Names of the streams a use is recorded on.
constexpr const char* kLegacyStream    = "the legacy default stream";
constexpr const char* kPerThreadStream = "the per-thread default stream";
constexpr const char* kOtherStream     = "another stream";
constexpr const char* kWholeDevice     = "the whole device";

/// @brief Uses of a stream other than the caller's, keyed by (file, function,
///        call, stream) with the file relative to the nanovdb include root,
///        mapped to the lines of the call sites and, for each line, the
///        signatures of the functions it was seen in. A kernel launch is keyed
///        by ("kernel", name, "launch", stream) with line 0.
using UseKey     = std::tuple<std::string, std::string, std::string, std::string>;
using StreamUses = std::map<UseKey, std::map<int, std::set<std::string>>>;

/// @brief For each stream, the issue sequence number up to which its work is
///        known to complete before some point: a vector clock.
using Clock = std::map<cudaStream_t, uint64_t>;

inline void join(Clock& into, const Clock& from)
{
    for (const auto& entry : from) {
        uint64_t& seq = into[entry.first];
        seq = std::max(seq, entry.second);
    }
}

inline bool covers(const Clock& clock, cudaStream_t stream, uint64_t seq)
{
    const auto it = clock.find(stream);
    return it != clock.end() && it->second >= seq;
}

struct Interposer
{
    Watch watch = Watch::Off;

    // Defer: a cudaMemcpyAsync that isReadback() accepts (one of kind
    // cudaMemcpyDeviceToHost, whatever its destination, managed memory
    // included, or of kind cudaMemcpyDefault from device or managed memory
    // into pageable or pinned host memory) goes to a pinned staging buffer,
    // its destination is filled with kPoisonByte at once, and the bytes reach
    // the destination only when a call that the CUDA documentation says
    // synchronizes guarantees that the copy has completed:
    // - cudaStreamSynchronize(s), or a successful cudaStreamQuery(s), delivers
    //   the copies that stream order puts before that point of s;
    // - cudaEventSynchronize(e), or a successful cudaEventQuery(e), delivers
    //   the copies that stream order puts before the last record of e;
    // - a cudaMemcpy other than between device (or managed) memory, and a
    //   cudaMemset of pinned host memory, deliver the copies before that point
    //   of the legacy default stream; memory that cannot be queried counts as
    //   host memory for both;
    // - cudaDeviceSynchronize delivers everything.
    // cudaFree and cudaFreeHost deliver nothing, since their synchronization is
    // not guaranteed; cudaFreeHost drops the pending copies into the block it
    // frees. Stream order follows each stream's own order, cudaEventRecord
    // with cudaStreamWaitEvent, and the implicit ordering between the legacy
    // default stream and the blocking streams (the per-thread default stream
    // among them); it is tracked with a vector clock per stream and event,
    // updated only by calls that succeed. A pending destination read as the
    // source of a later copy is delivered first if stream order puts it before
    // that copy, even if the copy then fails. A newer write to host memory
    // supersedes the overlapping bytes of every older pending copy, so no
    // delivery can put older bytes over newer ones. A delivery waits only for
    // the staging copies it delivers, and staging space is reused only by the
    // next scope, after the device is idle, since a superseded staging copy
    // may still be running.
    // Not checked: kernels that read pinned host memory a deferred copy is
    // filling, and work that CCCL issues itself, apart from kernel launches.
    struct Deferred
    {
        char*        dst;
        const char*  staging;
        size_t       bytes;
        cudaStream_t stream;
        uint64_t     seq;
        cudaEvent_t  staged; // recorded after the staging copy
    };
    struct StreamState { Clock clock; bool blocking = true; };
    static constexpr size_t kStagingBytes = size_t(64) << 20;
    char*                                 staging = nullptr;
    size_t                                stagingUsed = 0;
    std::vector<Deferred>                 deferred;
    std::vector<cudaEvent_t>              stagedEvents; // reused from one scope to the next
    size_t                                stagedEventsUsed = 0;
    uint64_t                              seq = 0;
    std::map<cudaStream_t, StreamState>   streams;
    std::map<cudaEvent_t, Clock>          events;
    std::map<const void*, size_t>         pinned; // cudaMallocHost blocks, always tracked

    // Audit
    cudaStream_t callerStream = nullptr;
    StreamUses   uses;
    int          launches = 0;
};

inline Interposer& interposer()
{
    static Interposer instance;
    return instance;
}

/// @brief Path relative to the nanovdb include root, e.g.
///        "tools/cuda/GridStats.cuh", whichever include directory the file
///        was found through.
inline std::string includePath(const char* file)
{
    const std::string path(file);
    const size_t root = path.rfind("nanovdb/");
    return root == std::string::npos ? path : path.substr(root + std::strlen("nanovdb/"));
}

inline cudaStream_t canonical(cudaStream_t stream) { return stream == nullptr ? cudaStreamLegacy : stream; }

//----------------------------------------------------------------------
// Diagnostic queries
//----------------------------------------------------------------------

/// @brief True if no CUDA error is pending, so that a query which fails
///        replaces no error of the caller's.
inline bool noErrorPending() { return (::cudaPeekAtLastError)() == cudaSuccess; }

/// @brief Whether a created stream was made with cudaStreamNonBlocking, or
///        @c known if it cannot be queried. The query is made even while an
///        error is pending: it fails for a stream handle that the forwarded
///        call fails for too, with the same effect on the error state, or with
///        an earlier asynchronous error, which is sticky.
inline bool isBlocking(cudaStream_t stream, bool known)
{
    if (stream == cudaStreamLegacy || stream == cudaStreamPerThread) return true;
    const bool pending = !noErrorPending();
    unsigned flags = 0;
    if ((::cudaStreamGetFlags)(stream, &flags) != cudaSuccess) {
        if (!pending) (::cudaGetLastError)(); // clears the query's own error
        return known;
    }
    return (flags & cudaStreamNonBlocking) == 0;
}

enum class Memory { Pageable, Pinned, Device, Managed, Unknown };

inline bool isHost(Memory m) { return m == Memory::Pageable || m == Memory::Pinned; }

/// @brief Whether @c p is pageable or pinned host memory, device memory or
///        managed memory. Unknown while an error is pending, or if the query
///        reports any error other than its own documented ones: that is an
///        earlier asynchronous error, left for the forwarded call to report.
///        cudaErrorInvalidValue and cudaErrorInvalidDevice are the query's
///        own, and are cleared and reported as a harness error.
inline Memory memoryOf(const Site& site, const void* p)
{
    if (!noErrorPending()) return Memory::Unknown;
    cudaPointerAttributes attributes{};
    const cudaError_t result = (::cudaPointerGetAttributes)(&attributes, p);
    if (result == cudaErrorInvalidValue || result == cudaErrorInvalidDevice) {
        (::cudaGetLastError)(); // none was pending: clears the query's own error
        harnessFailure(site, std::string("cudaPointerGetAttributes failed with ") + cudaGetErrorName(result));
    }
    if (result != cudaSuccess) return Memory::Unknown; // an earlier asynchronous error
    switch (attributes.type) {
    case cudaMemoryTypeDevice:  return Memory::Device;
    case cudaMemoryTypeManaged: return Memory::Managed;
    case cudaMemoryTypeHost:    return Memory::Pinned;
    default:                    return Memory::Pageable;
    }
}

/// @brief Demangled name of a kernel, without its parameter list.
inline std::string kernelName(const void* func)
{
    std::string kernel = "unknown kernel";
#if CUDART_VERSION >= 12030
    if (!noErrorPending()) return kernel;
    const char* name = nullptr;
    if ((::cudaFuncGetName)(&name, func) != cudaSuccess) {
        (::cudaGetLastError)(); // none was pending: clears the query's own error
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
    return kernel;
}

//----------------------------------------------------------------------
// Audit
//----------------------------------------------------------------------

/// @brief The stream a use is recorded on, or nullptr for the caller's stream.
inline const char* strayStream(cudaStream_t stream)
{
    const cudaStream_t s = canonical(stream);
    if (s == canonical(interposer().callerStream)) return nullptr;
    if (s == cudaStreamLegacy) return kLegacyStream;
    if (s == cudaStreamPerThread) return kPerThreadStream;
    return kOtherStream;
}

/// @brief Records a use by the library. The tests' own calls, from files
///        under unittest/, are not recorded; kernel launches are recorded
///        from every file.
inline void record(const Site& site, const char* call, const char* stream)
{
    Interposer& ip = interposer();
    if (ip.watch != Watch::Audit) return;
    const std::string path = includePath(site.file);
    if (path.rfind("unittest/", 0) == 0) return;
    ip.uses[UseKey(path, site.function, call, stream)][site.line].insert(site.signature);
}

/// @brief Records a call on @c stream unless it is the caller's. The
///        synchronous calls pass the legacy default stream.
inline void auditStream(const Site& site, const char* call, cudaStream_t stream)
{
    if (interposer().watch != Watch::Audit) return;
    if (const char* where = strayStream(stream)) record(site, call, where);
}

//----------------------------------------------------------------------
// Defer
//----------------------------------------------------------------------

inline bool deferring() { return interposer().watch == Watch::Defer; }

/// @brief The clock @c stream would have after one more operation, which
///        commit() records once the operation has been accepted.
inline Clock nextClock(cudaStream_t stream)
{
    Interposer& ip = interposer();
    const cudaStream_t s = canonical(stream);
    const auto found = ip.streams.find(s);
    Clock clock = found == ip.streams.end() ? Clock() : found->second.clock;
    const bool blocking = isBlocking(s, found == ip.streams.end() || found->second.blocking);
    if (s == cudaStreamLegacy) {
        // Legacy-stream work waits for the work issued on every blocking
        // stream.
        for (const auto& other : ip.streams) {
            if (other.first != s && other.second.blocking) join(clock, other.second.clock);
        }
    } else if (blocking) {
        // Work on a blocking stream waits for the work issued on the legacy
        // stream.
        const auto legacy = ip.streams.find(cudaStreamLegacy);
        if (legacy != ip.streams.end()) join(clock, legacy->second.clock);
    }
    clock[s] = ip.seq + 1;
    return clock;
}

/// @brief Records an accepted operation on @c stream, whose clock was
///        computed by nextClock() since the last commit.
inline void commit(cudaStream_t stream, const Clock& clock)
{
    Interposer& ip = interposer();
    const cudaStream_t s = canonical(stream);
    Interposer::StreamState& state = ip.streams[s];
    state.clock = clock;
    state.blocking = isBlocking(s, state.blocking);
    ip.seq = clock.at(s);
}

inline void issue(cudaStream_t stream) { commit(stream, nextClock(stream)); }

/// @brief Waits for the staging copies of the pending copies for which
///        @c pick returns true, then delivers them. A copy whose wait fails,
///        after an earlier asynchronous error, stays pending.
template<typename Pick>
void deliver(Pick pick)
{
    Interposer& ip = interposer();
    std::vector<Interposer::Deferred> kept;
    for (const auto& d : ip.deferred) {
        if (pick(d) && (::cudaEventSynchronize)(d.staged) == cudaSuccess) std::memcpy(d.dst, d.staging, d.bytes);
        else kept.push_back(d);
    }
    ip.deferred.swap(kept);
}

inline bool overlaps(const Interposer::Deferred& d, const void* p, size_t bytes)
{
    const char* begin = static_cast<const char*>(p);
    return d.dst < begin + bytes && begin < d.dst + d.bytes;
}

inline void deliverAll()
{
    deliver([](const Interposer::Deferred&) { return true; });
}

/// @brief Delivers the pending copies that @c clock covers.
inline void deliverCovered(const Clock& clock)
{
    deliver([&](const Interposer::Deferred& d) { return covers(clock, d.stream, d.seq); });
}

/// @brief Delivers the pending copies that @c clock covers and that overlap
///        [p, p + bytes), before that range is read as the source of a copy.
inline void deliverCoveredSource(const Clock& clock, const void* p, size_t bytes)
{
    deliver([&](const Interposer::Deferred& d) { return overlaps(d, p, bytes) && covers(clock, d.stream, d.seq); });
}

/// @brief After a write to [p, p + bytes), drops the overlapping bytes of
///        every older pending copy: the newer write wins, as it does in stream
///        order, and wins either way if the two are unordered. A range in
///        device memory overlaps no pending copy.
inline void supersede(const void* p, size_t bytes)
{
    Interposer& ip = interposer();
    const char* begin = static_cast<const char*>(p);
    const char* end = begin + bytes;
    std::vector<Interposer::Deferred> kept;
    for (const auto& d : ip.deferred) {
        if (!overlaps(d, p, bytes)) {
            kept.push_back(d);
            continue;
        }
        if (d.dst < begin) {
            Interposer::Deferred head = d;
            head.bytes = size_t(begin - d.dst);
            kept.push_back(head);
        }
        if (end < d.dst + d.bytes) {
            const size_t skip = size_t(end - d.dst);
            Interposer::Deferred tail = d;
            tail.dst += skip;
            tail.staging += skip;
            tail.bytes -= skip;
            kept.push_back(tail);
        }
    }
    ip.deferred.swap(kept);
}

/// @brief True for every copy of kind cudaMemcpyDeviceToHost, whatever its
///        destination (managed memory included), and for a copy of kind
///        cudaMemcpyDefault from device or managed memory into pageable or
///        pinned host memory.
inline bool isReadback(const Site& site, void* dst, const void* src, cudaMemcpyKind kind)
{
    if (kind == cudaMemcpyDeviceToHost) return true;
    if (kind != cudaMemcpyDefault) return false;
    const Memory from = memoryOf(site, src);
    return isHost(memoryOf(site, dst)) && (from == Memory::Device || from == Memory::Managed);
}

/// @brief True unless the synchronous copy is between device (or managed)
///        memory, which cudaMemcpy does not synchronize the host for. Memory
///        that cannot be queried counts as host memory.
inline bool synchronizesHost(const Site& site, void* dst, const void* src, cudaMemcpyKind kind)
{
    if (kind == cudaMemcpyDeviceToDevice) return false;
    if (kind != cudaMemcpyDefault) return true;
    auto onDevice = [&](const void* p) {
        const Memory m = memoryOf(site, p);
        return m == Memory::Device || m == Memory::Managed;
    };
    return !onDevice(dst) || !onDevice(src);
}

/// @brief A harness event for the end of a staging copy.
inline cudaEvent_t stagedEvent(const Site& site)
{
    Interposer& ip = interposer();
    if (ip.stagedEventsUsed == ip.stagedEvents.size()) {
        cudaEvent_t event = nullptr;
        if ((::cudaEventCreateWithFlags)(&event, cudaEventDisableTiming) != cudaSuccess) {
            harnessFailure(site, "cudaEventCreateWithFlags failed for a staging copy");
        }
        ip.stagedEvents.push_back(event);
    }
    return ip.stagedEvents[ip.stagedEventsUsed++];
}

//----------------------------------------------------------------------
// Wrappers
//----------------------------------------------------------------------

inline cudaError_t memcpySync(const Site& site, void* dst, const void* src, size_t bytes, cudaMemcpyKind kind)
{
    auditStream(site, "cudaMemcpy", cudaStreamLegacy);
    if (!deferring()) return (::cudaMemcpy)(dst, src, bytes, kind);
    const Clock clock = nextClock(cudaStreamLegacy);
    deliverCoveredSource(clock, src, bytes);
    const bool synchronizing = synchronizesHost(site, dst, src, kind);
    const cudaError_t result = (::cudaMemcpy)(dst, src, bytes, kind);
    if (result != cudaSuccess) return result;
    commit(cudaStreamLegacy, clock);
    supersede(dst, bytes);
    if (synchronizing) deliverCovered(clock);
    return result;
}

/// @brief cudaMemset synchronizes the host only for pinned host memory. The
///        CUDA 11 documentation also named Unified Memory; the CUDA 12 and
///        13 documentation does not, so a memset of managed memory delivers
///        nothing. As in synchronizesHost, memory that cannot be queried
///        counts as host memory.
inline cudaError_t memsetSync(const Site& site, void* ptr, int value, size_t bytes)
{
    auditStream(site, "cudaMemset", cudaStreamLegacy);
    if (!deferring()) return (::cudaMemset)(ptr, value, bytes);
    const Clock clock = nextClock(cudaStreamLegacy);
    const Memory memory = memoryOf(site, ptr);
    const bool synchronizing = memory == Memory::Pinned || memory == Memory::Unknown;
    const cudaError_t result = (::cudaMemset)(ptr, value, bytes);
    if (result != cudaSuccess) return result;
    commit(cudaStreamLegacy, clock);
    supersede(ptr, bytes);
    if (synchronizing) deliverCovered(clock);
    return result;
}

template<typename T>
cudaError_t mallocSync(const Site& site, T** ptr, size_t bytes)
{
    auditStream(site, "cudaMalloc", cudaStreamLegacy);
    return (::cudaMalloc)(reinterpret_cast<void**>(ptr), bytes);
}

inline cudaError_t freeSync(const Site& site, void* ptr)
{
    auditStream(site, "cudaFree", cudaStreamLegacy);
    return (::cudaFree)(ptr);
}

template<typename T>
cudaError_t mallocManaged(const Site& site, T** ptr, size_t bytes, unsigned int flags)
{
    auditStream(site, "cudaMallocManaged", cudaStreamLegacy);
    return (::cudaMallocManaged)(reinterpret_cast<void**>(ptr), bytes, flags);
}

template<typename T>
cudaError_t mallocManaged(const Site& site, T** ptr, size_t bytes)
{
    return mallocManaged(site, ptr, bytes, cudaMemAttachGlobal);
}

template<typename T>
cudaError_t mallocHost(const Site& site, T** ptr, size_t bytes)
{
    auditStream(site, "cudaMallocHost", cudaStreamLegacy);
    const cudaError_t result = (::cudaMallocHost)(reinterpret_cast<void**>(ptr), bytes);
    if (result == cudaSuccess) interposer().pinned[*ptr] = bytes;
    return result;
}

/// @brief Drops the pending copies into a freed block, which a later
///        delivery would otherwise write after the block is freed.
inline cudaError_t freeHost(const Site& site, void* ptr)
{
    auditStream(site, "cudaFreeHost", cudaStreamLegacy);
    const cudaError_t result = (::cudaFreeHost)(ptr);
    Interposer& ip = interposer();
    const auto block = ip.pinned.find(ptr);
    if (result == cudaSuccess && block != ip.pinned.end()) {
        supersede(ptr, block->second);
        ip.pinned.erase(block);
    }
    return result;
}

inline cudaError_t memcpyAsync(const Site& site, void* dst, const void* src, size_t bytes, cudaMemcpyKind kind,
                               cudaStream_t stream)
{
    auditStream(site, "cudaMemcpyAsync", stream);
    if (!deferring()) return (::cudaMemcpyAsync)(dst, src, bytes, kind, stream);
    Interposer& ip = interposer();
    const Clock clock = nextClock(stream);
    deliverCoveredSource(clock, src, bytes);
    if (!dst || !isReadback(site, dst, src, kind)) {
        const cudaError_t result = (::cudaMemcpyAsync)(dst, src, bytes, kind, stream);
        if (result == cudaSuccess) {
            commit(stream, clock);
            supersede(dst, bytes);
        }
        return result;
    }
    if (ip.stagingUsed + bytes > Interposer::kStagingBytes) {
        harnessFailure(site, "deferred-readback staging buffer exhausted by a copy of " + std::to_string(bytes) + " bytes");
    }
    char* stage = ip.staging + ip.stagingUsed;
    const cudaError_t result = (::cudaMemcpyAsync)(stage, src, bytes, cudaMemcpyDeviceToHost, stream);
    if (result != cudaSuccess) return result;
    const cudaEvent_t staged = stagedEvent(site);
    if ((::cudaEventRecord)(staged, stream) != cudaSuccess) harnessFailure(site, "cudaEventRecord failed after a staging copy");
    ip.stagingUsed += (bytes + 255) & ~size_t(255);
    commit(stream, clock);
    supersede(dst, bytes);
    std::memset(dst, kPoisonByte, bytes);
    ip.deferred.push_back({static_cast<char*>(dst), stage, bytes, canonical(stream), clock.at(canonical(stream)), staged});
    return result;
}

inline cudaError_t memsetAsync(const Site& site, void* ptr, int value, size_t bytes, cudaStream_t stream)
{
    auditStream(site, "cudaMemsetAsync", stream);
    if (!deferring()) return (::cudaMemsetAsync)(ptr, value, bytes, stream);
    const Clock clock = nextClock(stream);
    const cudaError_t result = (::cudaMemsetAsync)(ptr, value, bytes, stream);
    if (result == cudaSuccess) {
        commit(stream, clock);
        supersede(ptr, bytes);
    }
    return result;
}

/// @brief Prefetching moves managed memory and writes none, so it is only
///        ordered on its stream. CUDA 13 replaced the device argument with a
///        cudaMemLocation and flags.
#if CUDART_VERSION < 13000
inline cudaError_t memPrefetchAsync(const Site& site, const void* ptr, size_t bytes, int device, cudaStream_t stream)
{
    auditStream(site, "cudaMemPrefetchAsync", stream);
    if (!deferring()) return (::cudaMemPrefetchAsync)(ptr, bytes, device, stream);
    const Clock clock = nextClock(stream);
    const cudaError_t result = (::cudaMemPrefetchAsync)(ptr, bytes, device, stream);
    if (result == cudaSuccess) commit(stream, clock);
    return result;
}
#else
inline cudaError_t memPrefetchAsync(const Site& site, const void* ptr, size_t bytes, cudaMemLocation location,
                                    unsigned int flags, cudaStream_t stream)
{
    auditStream(site, "cudaMemPrefetchAsync", stream);
    if (!deferring()) return (::cudaMemPrefetchAsync)(ptr, bytes, location, flags, stream);
    const Clock clock = nextClock(stream);
    const cudaError_t result = (::cudaMemPrefetchAsync)(ptr, bytes, location, flags, stream);
    if (result == cudaSuccess) commit(stream, clock);
    return result;
}
#endif

template<typename T>
cudaError_t mallocAsync(const Site& site, T** ptr, size_t bytes, cudaStream_t stream)
{
    auditStream(site, "cudaMallocAsync", stream);
    const cudaError_t result = (::cudaMallocAsync)(reinterpret_cast<void**>(ptr), bytes, stream);
    if (deferring() && result == cudaSuccess) issue(stream);
    return result;
}

inline cudaError_t freeAsync(const Site& site, void* ptr, cudaStream_t stream)
{
    auditStream(site, "cudaFreeAsync", stream);
    const cudaError_t result = (::cudaFreeAsync)(ptr, stream);
    if (deferring() && result == cudaSuccess) issue(stream);
    return result;
}

inline cudaError_t eventRecord(const Site& site, cudaEvent_t event, cudaStream_t stream)
{
    auditStream(site, "cudaEventRecord", stream);
    const cudaError_t result = (::cudaEventRecord)(event, stream);
    if (deferring() && result == cudaSuccess) {
        const Clock clock = nextClock(stream);
        commit(stream, clock);
        interposer().events[event] = clock;
    }
    return result;
}

inline cudaError_t streamWaitEvent(const Site& site, cudaStream_t stream, cudaEvent_t event, unsigned flags)
{
    auditStream(site, "cudaStreamWaitEvent", stream);
    const cudaError_t result = (::cudaStreamWaitEvent)(stream, event, flags);
    if (deferring() && result == cudaSuccess) {
        Interposer& ip = interposer();
        Clock clock = nextClock(stream);
        const auto it = ip.events.find(event);
        if (it != ip.events.end()) join(clock, it->second);
        commit(stream, clock);
    }
    return result;
}

/// @brief Delivers what a wait for @c stream guarantees. Waiting for the
///        legacy stream also waits for the work issued on the blocking streams.
inline void streamWaited(cudaStream_t stream)
{
    const cudaStream_t s = canonical(stream);
    if (s == cudaStreamLegacy) {
        const Clock clock = nextClock(s);
        commit(s, clock);
        deliverCovered(clock);
        return;
    }
    Interposer& ip = interposer();
    const auto it = ip.streams.find(s);
    if (it != ip.streams.end()) deliverCovered(it->second.clock);
}

inline cudaError_t streamSynchronize(const Site& site, cudaStream_t stream)
{
    auditStream(site, "cudaStreamSynchronize", stream);
    const cudaError_t result = (::cudaStreamSynchronize)(stream);
    if (deferring() && result == cudaSuccess) streamWaited(stream);
    return result;
}

inline cudaError_t streamQuery(const Site& site, cudaStream_t stream)
{
    auditStream(site, "cudaStreamQuery", stream);
    const cudaError_t result = (::cudaStreamQuery)(stream);
    if (deferring() && result == cudaSuccess) streamWaited(stream);
    return result;
}

/// @brief Forgets the stream's clock, so that a stream created later with
///        the same handle does not inherit it.
inline cudaError_t streamDestroy(const Site&, cudaStream_t stream)
{
    const cudaError_t result = (::cudaStreamDestroy)(stream);
    if (result == cudaSuccess) interposer().streams.erase(canonical(stream));
    return result;
}

inline void eventWaited(cudaEvent_t event)
{
    Interposer& ip = interposer();
    const auto it = ip.events.find(event);
    if (it != ip.events.end()) deliverCovered(it->second);
}

inline cudaError_t eventSynchronize(const Site&, cudaEvent_t event)
{
    const cudaError_t result = (::cudaEventSynchronize)(event);
    if (deferring() && result == cudaSuccess) eventWaited(event);
    return result;
}

inline cudaError_t eventQuery(const Site&, cudaEvent_t event)
{
    const cudaError_t result = (::cudaEventQuery)(event);
    if (deferring() && result == cudaSuccess) eventWaited(event);
    return result;
}

/// @brief Forgets the event's clock, so that an event created later with
///        the same handle does not inherit it.
inline cudaError_t eventDestroy(const Site&, cudaEvent_t event)
{
    const cudaError_t result = (::cudaEventDestroy)(event);
    if (result == cudaSuccess) interposer().events.erase(event);
    return result;
}

inline cudaError_t deviceSynchronize(const Site& site)
{
    record(site, "cudaDeviceSynchronize", kWholeDevice);
    const cudaError_t result = (::cudaDeviceSynchronize)();
    if (deferring() && result == cudaSuccess) deliverAll();
    return result;
}

/// @brief Called for every kernel launch that CudaLaunchShim.cpp intercepts,
///        after the launch, with its result.
inline void onKernelLaunch(const void* func, cudaStream_t stream, cudaError_t result)
{
    Interposer& ip = interposer();
    if (ip.watch == Watch::Defer) {
        if (result == cudaSuccess) issue(stream);
        return;
    }
    if (ip.watch != Watch::Audit) return;
    ++ip.launches;
    if (const char* where = strayStream(stream)) ip.uses[UseKey("kernel", kernelName(func), "launch", where)][0];
}

//----------------------------------------------------------------------
// Watch scopes
//----------------------------------------------------------------------

/// @brief Defers readbacks while alive. On every way out, it waits for the
///        device and drops what is still pending, because unwinding may have
///        ended the lifetime of a pending destination. A staging buffer that
///        cannot be allocated is a harness error.
struct DeferScope
{
    DeferScope()
    {
        Interposer& ip = interposer();
        const Site site{__FILE__, __LINE__, __func__, __PRETTY_FUNCTION__};
        if (ip.watch != Watch::Off) harnessFailure(site, "watch scopes do not nest");
        if (!ip.staging && (::cudaMallocHost)(&ip.staging, Interposer::kStagingBytes) != cudaSuccess) {
            ip.staging = nullptr;
            harnessFailure(site, "cudaMallocHost failed for the deferred-readback staging buffer");
        }
        reset();
        ip.watch = Watch::Defer;
    }
    ~DeferScope()
    {
        interposer().watch = Watch::Off;
        (::cudaDeviceSynchronize)();
        reset();
    }
    DeferScope(const DeferScope&) = delete;
    DeferScope& operator=(const DeferScope&) = delete;

private:
    static void reset()
    {
        Interposer& ip = interposer();
        ip.deferred.clear();
        ip.stagingUsed = 0;
        ip.stagedEventsUsed = 0;
        ip.seq = 0;
        ip.streams.clear();
        ip.events.clear();
    }
};

/// @brief Records, while alive and starting from none, the uses of streams
///        other than @c callerStream.
struct AuditScope
{
    explicit AuditScope(cudaStream_t callerStream)
    {
        Interposer& ip = interposer();
        if (ip.watch != Watch::Off) {
            harnessFailure(Site{__FILE__, __LINE__, __func__, __PRETTY_FUNCTION__}, "watch scopes do not nest");
        }
        ip.uses.clear();
        ip.launches = 0;
        ip.callerStream = callerStream;
        ip.watch = Watch::Audit;
    }
    ~AuditScope() { interposer().watch = Watch::Off; }
    AuditScope(const AuditScope&) = delete;
    AuditScope& operator=(const AuditScope&) = delete;
};

} // namespace nanovdb_test

#define NANOVDB_TEST_SITE ::nanovdb_test::Site{__FILE__, __LINE__, __func__, __PRETTY_FUNCTION__}
#define cudaStreamSynchronize(...) ::nanovdb_test::streamSynchronize(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaStreamQuery(...)       ::nanovdb_test::streamQuery(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaStreamDestroy(...)     ::nanovdb_test::streamDestroy(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaEventSynchronize(...)  ::nanovdb_test::eventSynchronize(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaEventQuery(...)        ::nanovdb_test::eventQuery(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaEventDestroy(...)      ::nanovdb_test::eventDestroy(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaDeviceSynchronize()    ::nanovdb_test::deviceSynchronize(NANOVDB_TEST_SITE)
#define cudaMemcpy(...)            ::nanovdb_test::memcpySync(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaMemset(...)            ::nanovdb_test::memsetSync(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaMalloc(...)            ::nanovdb_test::mallocSync(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaFree(...)              ::nanovdb_test::freeSync(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaMallocManaged(...)     ::nanovdb_test::mallocManaged(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaMallocHost(...)        ::nanovdb_test::mallocHost(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaFreeHost(...)          ::nanovdb_test::freeHost(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaMemcpyAsync(...)       ::nanovdb_test::memcpyAsync(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaMemsetAsync(...)       ::nanovdb_test::memsetAsync(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaMemPrefetchAsync(...)  ::nanovdb_test::memPrefetchAsync(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaMallocAsync(...)       ::nanovdb_test::mallocAsync(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaFreeAsync(...)         ::nanovdb_test::freeAsync(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaEventRecord(...)       ::nanovdb_test::eventRecord(NANOVDB_TEST_SITE, __VA_ARGS__)
#define cudaStreamWaitEvent(...)   ::nanovdb_test::streamWaitEvent(NANOVDB_TEST_SITE, __VA_ARGS__)

#endif // NANOVDB_UNITTEST_CUDAINTERPOSER_H_HAS_BEEN_INCLUDED
