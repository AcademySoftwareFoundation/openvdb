// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

/// @file TestCudaCapture.cu
///
/// @brief Tests of CUDA graph capture and stream use in the NanoVDB GPU API.
///
///        - TestCudaCapture: operations that capture today are captured on a
///          created stream, instantiated, launched twice, and give the eager
///          result each time.
///        - TestCudaDeferredReadback: device-to-host copies into pageable
///          memory are made truly asynchronous, so a tool that uses such a
///          copy before synchronizing gives a different result than a normal
///          run, or fails.
///        - TestCudaStream0: a tool run on a created stream issues nothing on
///          the legacy default stream, kernel launches included.
///
///        The CUDA runtime calls in the NanoVDB headers are wrapped by macros
///        that are defined after the CCCL headers and before the NanoVDB
///        headers, so the wrappers see NanoVDB's calls, with their source
///        location, but not CCCL's. Kernel launches are seen through
///        CudaLaunchShim.cpp. Both are why these tests are an executable of
///        their own.

// CCCL first: its include guards keep the macros below out of it. This must
// cover every CCCL header that the NanoVDB headers included below include.
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cub/util_type.cuh>
#include <cuda/std/limits>
#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/transform_iterator.h>

#include <gtest/gtest.h>

#include <cxxabi.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// Named rather than anonymous: gtest marks each test class's static test_info_
// [[maybe_unused]], an attribute the CUDA front end ignores. Under internal
// linkage it proves the member unreferenced and reports #177, which
// NANOVDB_CUDA_WERROR promotes to an error.
namespace nanovdb_test {

//======================================================================
// Interposition of the CUDA runtime calls made by NanoVDB
//======================================================================

/// @brief What the wrappers do besides forwarding the call.
enum class Watch { Off, Defer, Audit };

/// @brief Calls on the legacy default stream, keyed by (file, call) for a
///        library call or by ("kernel", name) for a kernel launch. The value
///        holds the file:line of each site, for the failure message.
using LegacyUses = std::map<std::pair<std::string, std::string>, std::set<std::string>>;

struct Interposer
{
    Watch watch = Watch::Off;

    // Defer: a device-to-host copy into pageable memory goes to a pinned
    // staging buffer, its destination is filled with garbage at once, and the
    // bytes reach the destination at the next synchronizing call. Every
    // synchronizing call delivers everything, which can only hide a missing
    // synchronize, never invent one.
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

/// @brief Calls made by this file are not audited.
inline bool isTestFile(const char* file) { return std::strcmp(file, __FILE__) == 0; }

/// @brief Path relative to the nanovdb include root, e.g. "tools/cuda/GridStats.cuh",
///        whichever include directory the header was found through.
inline std::string includePath(const char* file)
{
    const std::string path(file);
    const size_t root = path.rfind("nanovdb/");
    return root == std::string::npos ? path : path.substr(root + std::strlen("nanovdb/"));
}

inline bool isLegacy(cudaStream_t stream) { return stream == nullptr || stream == cudaStreamLegacy; }

inline void deliverDeferred()
{
    Interposer& ip = interposer();
    if (ip.deferred.empty()) return;
    // The synchronizing call that triggers a delivery need not cover every
    // staging copy, so wait for all of them.
    (::cudaDeviceSynchronize)();
    for (const auto& d : ip.deferred) std::memcpy(d.dst, d.staging, d.bytes);
    ip.deferred.clear();
    ip.stagingUsed = 0;
}

inline void auditStream(const char* call, const char* file, int line, cudaStream_t stream)
{
    Interposer& ip = interposer();
    if (ip.watch != Watch::Audit || !isLegacy(stream) || isTestFile(file)) return;
    ip.legacy[{includePath(file), call}].insert(includePath(file) + ":" + std::to_string(line));
}

/// @brief Wraps a call that synchronizes with the device.
template<typename R>
R afterSynchronizing(R result)
{
    if (interposer().watch == Watch::Defer) deliverDeferred();
    return result;
}

inline cudaError_t memcpyAsync(const char* file, int line, void* dst, const void* src, size_t bytes,
                               cudaMemcpyKind kind, cudaStream_t stream = 0)
{
    Interposer& ip = interposer();
    auditStream("cudaMemcpyAsync", file, line, stream);
    if (ip.watch == Watch::Defer && (kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDefault)) {
        cudaPointerAttributes d{}, s{};
        const bool dstKnown = (::cudaPointerGetAttributes)(&d, dst) == cudaSuccess;
        const bool srcKnown = (::cudaPointerGetAttributes)(&s, src) == cudaSuccess;
        (::cudaGetLastError)();
        const bool srcDevice = srcKnown && (s.type == cudaMemoryTypeDevice || s.type == cudaMemoryTypeManaged);
        const bool pageable = dstKnown && d.type == cudaMemoryTypeUnregistered &&
                              (kind == cudaMemcpyDeviceToHost || srcDevice);
        if (pageable && ip.stagingUsed + bytes <= Interposer::kStagingBytes) {
            char* stage = ip.staging + ip.stagingUsed;
            ip.stagingUsed += (bytes + 255) & ~size_t(255);
            const cudaError_t result = (::cudaMemcpyAsync)(stage, src, bytes, cudaMemcpyDeviceToHost, stream);
            std::memset(dst, 0xA5, bytes);
            ip.deferred.push_back({dst, stage, bytes});
            return result;
        }
    }
    return (::cudaMemcpyAsync)(dst, src, bytes, kind, stream);
}

inline cudaError_t memsetAsync(const char* file, int line, void* ptr, int value, size_t bytes, cudaStream_t stream = 0)
{
    auditStream("cudaMemsetAsync", file, line, stream);
    return (::cudaMemsetAsync)(ptr, value, bytes, stream);
}

template<typename T>
cudaError_t mallocAsync(const char* file, int line, T** ptr, size_t bytes, cudaStream_t stream)
{
    auditStream("cudaMallocAsync", file, line, stream);
    return (::cudaMallocAsync)(reinterpret_cast<void**>(ptr), bytes, stream);
}

inline cudaError_t freeAsync(const char* file, int line, void* ptr, cudaStream_t stream)
{
    auditStream("cudaFreeAsync", file, line, stream);
    return (::cudaFreeAsync)(ptr, stream);
}

inline cudaError_t eventRecord(const char* file, int line, cudaEvent_t event, cudaStream_t stream = 0)
{
    auditStream("cudaEventRecord", file, line, stream);
    return (::cudaEventRecord)(event, stream);
}

inline cudaError_t streamWaitEvent(const char* file, int line, cudaStream_t stream, cudaEvent_t event, unsigned flags = 0)
{
    auditStream("cudaStreamWaitEvent", file, line, stream);
    return (::cudaStreamWaitEvent)(stream, event, flags);
}

} // namespace nanovdb_test

/// @brief Called by CudaLaunchShim.cpp for every kernel launch.
extern "C" void nanovdb_test_on_kernel_launch(const void* func, cudaStream_t stream)
{
    nanovdb_test::Interposer& ip = nanovdb_test::interposer();
    if (ip.watch != nanovdb_test::Watch::Audit) return;
    ++ip.launches;
    if (!nanovdb_test::isLegacy(stream)) return;
    std::string kernel = "unknown kernel";
#if CUDART_VERSION >= 12030
    const char* name = nullptr;
    if (cudaFuncGetName(&name, func) == cudaSuccess && name) {
        int status = 0;
        char* demangled = abi::__cxa_demangle(name, nullptr, nullptr, &status);
        kernel = status == 0 && demangled ? demangled : name;
        std::free(demangled);
        const size_t paren = kernel.find('(');
        if (paren != std::string::npos) kernel.resize(paren);
    }
    cudaGetLastError();
#else
    (void)func;
#endif
    ip.legacy[{"kernel", kernel}].insert("kernel " + kernel);
}

#define NANOVDB_TEST_SYNCHRONIZING(fn, ...) ::nanovdb_test::afterSynchronizing((::fn)(__VA_ARGS__))
#define cudaStreamSynchronize(...) NANOVDB_TEST_SYNCHRONIZING(cudaStreamSynchronize, __VA_ARGS__)
#define cudaDeviceSynchronize(...) NANOVDB_TEST_SYNCHRONIZING(cudaDeviceSynchronize, __VA_ARGS__)
#define cudaEventSynchronize(...)  NANOVDB_TEST_SYNCHRONIZING(cudaEventSynchronize, __VA_ARGS__)
#define cudaMemcpy(...)            NANOVDB_TEST_SYNCHRONIZING(cudaMemcpy, __VA_ARGS__)
#define cudaMemset(...)            NANOVDB_TEST_SYNCHRONIZING(cudaMemset, __VA_ARGS__)
#define cudaFree(...)              NANOVDB_TEST_SYNCHRONIZING(cudaFree, __VA_ARGS__)
#define cudaMemcpyAsync(...)       ::nanovdb_test::memcpyAsync(__FILE__, __LINE__, __VA_ARGS__)
#define cudaMemsetAsync(...)       ::nanovdb_test::memsetAsync(__FILE__, __LINE__, __VA_ARGS__)
#define cudaMallocAsync(...)       ::nanovdb_test::mallocAsync(__FILE__, __LINE__, __VA_ARGS__)
#define cudaFreeAsync(...)         ::nanovdb_test::freeAsync(__FILE__, __LINE__, __VA_ARGS__)
#define cudaEventRecord(...)       ::nanovdb_test::eventRecord(__FILE__, __LINE__, __VA_ARGS__)
#define cudaStreamWaitEvent(...)   ::nanovdb_test::streamWaitEvent(__FILE__, __LINE__, __VA_ARGS__)

#include <nanovdb/NanoVDB.h>
#include <nanovdb/HostBuffer.h>
#include <nanovdb/cuda/Buffer.h>
#include <nanovdb/cuda/DeviceResource.h>
#include <nanovdb/cuda/PinnedResource.h>
#include <nanovdb/cuda/TempPool.h>
#include <nanovdb/cuda/GridHandle.cuh>
#include <nanovdb/cuda/HandleStorage.h>
#include <nanovdb/cuda/NodeManager.cuh>
#include <nanovdb/tools/cuda/AddBlindData.cuh>
#include <nanovdb/tools/cuda/CoarsenGrid.cuh>
#include <nanovdb/tools/cuda/DilateGrid.cuh>
#include <nanovdb/tools/cuda/GridChecksum.cuh>
#include <nanovdb/tools/cuda/GridStats.cuh>
#include <nanovdb/tools/cuda/GridValidator.cuh>
#include <nanovdb/tools/cuda/IndexToGrid.cuh>
#include <nanovdb/tools/cuda/MergeGrids.cuh>
#include <nanovdb/tools/cuda/MeshToGrid.cuh>
#include <nanovdb/tools/cuda/PointsToGrid.cuh>
#include <nanovdb/tools/cuda/PruneGrid.cuh>
#include <nanovdb/tools/cuda/RefineGrid.cuh>
#include <nanovdb/tools/cuda/SignedFloodFill.cuh>

namespace nanovdb_test {

namespace ncu = nanovdb::cuda;
namespace ntc = nanovdb::tools::cuda;

//======================================================================
// Known defects
//======================================================================
//
// GoogleTest has no expected-failure state. A known entry therefore inverts
// its test: the test passes while the defect is still there, and fails once
// it is gone, asking the author of the fix to remove the entry. A case or
// site that is not listed here must be clean.

/// @brief Cases whose result changes, or which fail, when readbacks are
///        deferred. Some need fixes from two issues before they pass.
struct KnownDeferFailure { const char* name; const char* issues; };
const KnownDeferFailure kKnownDeferFailures[] = {
    {"VoxelsToGrid",    "#2458"},
    {"PointsToGrid",    "#2458"},
    {"MeshToGrid",      "#2457"},
    {"DilateGrid",      "#2457"},
    {"CoarsenGrid",     "#2457"},
    {"RefineGrid",      "#2457"},
    {"PruneGrid",       "#2457"},
    {"MergeGrids",      "#2457"},
    {"IndexToGrid",     "#2459 and #2456"},
    {"AddBlindData",    "#2459"},
    {"SignedFloodFill", "#2459 and #2456"},
    {"UpdateGridStats", "#2459"},
    {"UpdateChecksum",  "#2456"},
    {"EvalChecksum",    "#2456"},
    {"IsValid",         "#2456"},
};

/// @brief Calls on the legacy default stream made by a case run on a created
///        stream, by include path of the file and call.
struct KnownStream0Use { const char* name; const char* file; const char* call; const char* issue; };
const KnownStream0Use kKnownStream0Uses[] = {
    {"SignedFloodFill", "util/cuda/Timer.h",           "cudaEventRecord", "#2459"},
    {"IsValid",         "util/cuda/Util.h",            "cudaMallocAsync", "#2456"},
    {"IsValid",         "util/cuda/Util.h",            "cudaFreeAsync",   "#2456"},
    {"IsValid",         "tools/cuda/GridChecksum.cuh", "cudaMemcpyAsync", "#2456"},
};

//======================================================================
// Helpers
//======================================================================

using Bytes  = std::vector<uint8_t>;
using DevBuf = ncu::Buffer<std::byte>;
using Handle = nanovdb::GridHandle<DevBuf>;

/// @brief Checks the tests' own CUDA calls; a failure throws, which fails the test.
inline void check(cudaError_t err, const char* call)
{
    if (err != cudaSuccess) throw std::runtime_error(std::string(call) + ": " + cudaGetErrorName(err));
}
#define NANOVDB_TEST_CHECK(call) ::nanovdb_test::check((call), #call)

/// @brief A created stream, blocking with respect to the legacy default stream.
struct Stream
{
    cudaStream_t stream = nullptr;
    Stream() { NANOVDB_TEST_CHECK(cudaStreamCreate(&stream)); }
    ~Stream() { cudaStreamDestroy(stream); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

/// @brief Device memory owned by a case.
template<typename T>
struct DeviceArray
{
    T*     ptr = nullptr;
    size_t bytes = 0;
    explicit DeviceArray(size_t count) : bytes(count * sizeof(T)) { NANOVDB_TEST_CHECK(cudaMalloc(&ptr, bytes)); }
    DeviceArray(const std::vector<T>& v) : DeviceArray(v.size())
    {
        NANOVDB_TEST_CHECK(cudaMemcpy(ptr, v.data(), bytes, cudaMemcpyHostToDevice));
    }
    ~DeviceArray() { cudaFree(ptr); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
};

inline Bytes toHost(const void* d, size_t bytes)
{
    Bytes b(bytes);
    if (bytes) NANOVDB_TEST_CHECK(cudaMemcpy(b.data(), d, bytes, cudaMemcpyDeviceToHost));
    return b;
}

inline Bytes snapHandle(const Handle& h) { return toHost(h.buffer().data(), h.bufferSize()); }

template<typename T>
Bytes snapValue(const T& v)
{
    Bytes b(sizeof(T));
    std::memcpy(b.data(), &v, sizeof(T));
    return b;
}

constexpr int    kCount = 4096;
constexpr size_t kMiB = size_t(1) << 20;

inline std::vector<nanovdb::Coord> makeCoords(unsigned seed)
{
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> d(-64, 63);
    std::vector<nanovdb::Coord> v(kCount);
    for (auto& c : v) c = nanovdb::Coord(d(rng), d(rng), d(rng));
    return v;
}

inline std::vector<nanovdb::Vec3f> makePoints(unsigned seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-32.f, 32.f);
    std::vector<nanovdb::Vec3f> v(kCount);
    for (auto& p : v) p = nanovdb::Vec3f(d(rng), d(rng), d(rng));
    return v;
}

/// @brief Builds a grid from random voxels on the given stream, before any capture.
template<typename BuildT>
Handle buildGrid(unsigned seed, cudaStream_t stream)
{
    DeviceArray<nanovdb::Coord> coords(makeCoords(seed));
    auto handle = ntc::voxelsToGrid<BuildT, nanovdb::Coord*, DevBuf>(coords.ptr, kCount, 1.0, DevBuf(), stream);
    NANOVDB_TEST_CHECK(cudaStreamSynchronize(stream));
    return handle;
}

/// @brief Fills recently freed heap blocks with garbage, so that a host read
///        of memory a captured copy has not filled yet cannot see stale values
///        from the eager run and pass by luck.
inline void poisonHeap()
{
    std::vector<void*> blocks;
    for (size_t n = 8; n <= 16384; n += 8) {
        for (int i = 0; i < 4; ++i) {
            void* p = std::malloc(n);
            std::memset(p, 0xA5, n);
            blocks.push_back(p);
        }
    }
    for (void* p : blocks) std::free(p);
}

//======================================================================
// Cases
//======================================================================

/// @brief One operation under test. Slot 0 holds the result of the reference
///        run and slot 1 that of the run under test, so both can be compared
///        after the second has finished.
struct Case
{
    std::string                            name;
    std::function<void(cudaStream_t)>      setup; // runs once, before any run
    std::function<void(cudaStream_t, int)> run;
    std::function<Bytes(int)>              snap;
};

/// @brief Two device scratch slots that a case copies its result into, so a
///        result allocated and freed inside a graph can still be compared.
struct Slots
{
    std::unique_ptr<DeviceArray<uint8_t>> slot[2];
    void   alloc(size_t bytes) { for (auto& s : slot) s.reset(new DeviceArray<uint8_t>(bytes)); }
    void*  operator[](int k) const { return slot[k]->ptr; }
    size_t bytes() const { return slot[0]->bytes; }
    Bytes  snap(int k) const { return toHost(slot[k]->ptr, slot[k]->bytes); }
};

/// @brief A case whose result is a device grid handle.
inline Case handleCase(std::string name, std::function<void(cudaStream_t)> setup,
                       std::function<Handle(cudaStream_t)> make)
{
    auto out = std::make_shared<std::vector<Handle>>(2);
    return {std::move(name), std::move(setup),
            [=](cudaStream_t s, int k) { (*out)[k] = make(s); },
            [=](int k) { return snapHandle((*out)[k]); }};
}

/// @brief A case that runs a tool in place on a copy of a float grid.
inline Case inPlaceCase(std::string name, std::function<void(nanovdb::NanoGrid<float>*, cudaStream_t)> tool)
{
    auto src = std::make_shared<Handle>();
    auto work = std::make_shared<Slots>();
    return {std::move(name),
            [=](cudaStream_t s) { *src = buildGrid<float>(1, s); work->alloc(src->bufferSize()); },
            [=](cudaStream_t s, int k) {
                NANOVDB_TEST_CHECK(cudaMemcpyAsync((*work)[k], src->buffer().data(), work->bytes(), cudaMemcpyDeviceToDevice, s));
                tool(reinterpret_cast<nanovdb::NanoGrid<float>*>((*work)[k]), s);
            },
            [=](int k) { return work->snap(k); }};
}

/// @brief A case that fills a device buffer of type BufferT and copies its head out.
template<typename BufferT>
Case bufferCase(std::string name, std::function<BufferT(cudaStream_t)> make)
{
    auto out = std::make_shared<Slots>();
    return {std::move(name),
            [=](cudaStream_t) { out->alloc(4096); },
            [=](cudaStream_t s, int k) {
                BufferT b = make(s);
                NANOVDB_TEST_CHECK(cudaMemsetAsync(b.data(), 0x5A, b.size(), s));
                NANOVDB_TEST_CHECK(cudaMemcpyAsync((*out)[k], b.data(), out->bytes(), cudaMemcpyDeviceToDevice, s));
            },
            [=](int k) { return out->snap(k); }};
}

inline std::vector<Case> makeCases()
{
    using IndexGrid = nanovdb::NanoGrid<nanovdb::ValueOnIndex>;
    std::vector<Case> cases;

    // Memory
    cases.push_back(bufferCase<DevBuf>("Buffer_AllocateFree",
        [](cudaStream_t s) { return DevBuf(s, kMiB, ncu::noInit); }));
    cases.push_back(bufferCase<DevBuf>("Buffer_ResizeNew",
        [](cudaStream_t s) { DevBuf b(s, 1024, ncu::noInit); b.resize(s, kMiB); return b; }));
    {
        auto out = std::make_shared<Slots>();
        auto bufs = std::make_shared<std::vector<DevBuf>>();
        cases.push_back({"Buffer_ResizeExisting",
            [=](cudaStream_t s) {
                out->alloc(4096);
                for (int k = 0; k < 2; ++k) bufs->emplace_back(s, 1024, ncu::noInit);
                NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));
            },
            [=](cudaStream_t s, int k) {
                DevBuf& b = (*bufs)[k];
                b.resize(s, kMiB);
                NANOVDB_TEST_CHECK(cudaMemsetAsync(b.data(), 0x3C, b.size(), s));
                NANOVDB_TEST_CHECK(cudaMemcpyAsync((*out)[k], b.data(), out->bytes(), cudaMemcpyDeviceToDevice, s));
            },
            [=](int k) { return out->snap(k); }});
    }
    {
        using RefBuf = ncu::Buffer<std::byte, ncu::ResourceRef<ncu::DeviceResource>>;
        cases.push_back(bufferCase<RefBuf>("ResourceRef", [](cudaStream_t s) {
            static ncu::DeviceResource resource;
            return RefBuf(s, ncu::ResourceRef<ncu::DeviceResource>(resource), kMiB, ncu::noInit);
        }));
    }
    for (const bool empty : {true, false}) {
        auto out = std::make_shared<Slots>();
        auto pools = std::make_shared<std::vector<std::unique_ptr<ncu::TempPool<ncu::DeviceResource>>>>();
        cases.push_back({empty ? "TempPool_GrowEmpty" : "TempPool_GrowExisting",
            [=](cudaStream_t s) {
                out->alloc(4096);
                for (int k = 0; k < 2; ++k) {
                    pools->emplace_back(new ncu::TempPool<ncu::DeviceResource>());
                    if (!empty) {
                        pools->back()->requestedSize() = 1024;
                        pools->back()->reallocate(s);
                    }
                }
                NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));
            },
            [=](cudaStream_t s, int k) {
                auto& pool = *(*pools)[k];
                pool.requestedSize() = kMiB;
                pool.reallocate(s);
                NANOVDB_TEST_CHECK(cudaMemsetAsync(pool.data(), 0x22, pool.size(), s));
                NANOVDB_TEST_CHECK(cudaMemcpyAsync((*out)[k], pool.data(), out->bytes(), cudaMemcpyDeviceToDevice, s));
            },
            [=](int k) { return out->snap(k); }});
    }
    {
        using SyncBuf = ncu::Buffer<std::byte, ncu::AsyncFromSync<ncu::MallocResource>>;
        cases.push_back(bufferCase<SyncBuf>("AsyncFromSync",
            [](cudaStream_t s) { return SyncBuf(s, kMiB, ncu::noInit); }));
    }

    // Grid handles and transfers
    {
        auto src = std::make_shared<Handle>();
        cases.push_back(handleCase("CopyTo_DeviceToDevice",
            [=](cudaStream_t s) { *src = buildGrid<float>(1, s); },
            [=](cudaStream_t s) { return ncu::copyTo<DevBuf>(*src, s); }));
    }
    {
        auto src = std::make_shared<Handle>();
        auto out = std::make_shared<std::vector<nanovdb::GridHandle<nanovdb::HostBuffer>>>(2);
        cases.push_back({"CopyTo_DeviceToHost",
            [=](cudaStream_t s) { *src = buildGrid<float>(1, s); },
            [=](cudaStream_t s, int k) { (*out)[k] = ncu::copyTo<nanovdb::HostBuffer>(*src, s); },
            [=](int k) {
                const auto* p = reinterpret_cast<const uint8_t*>((*out)[k].data());
                return Bytes(p, p + (*out)[k].bufferSize());
            }});
    }
    {
        using PinBuf = ncu::Buffer<std::byte, ncu::PinnedResource>;
        auto src = std::make_shared<Handle>();
        auto out = std::make_shared<std::vector<nanovdb::GridHandle<PinBuf>>>(2);
        cases.push_back({"CopyTo_DeviceToPinned",
            [=](cudaStream_t s) { *src = buildGrid<float>(1, s); },
            [=](cudaStream_t s, int k) { (*out)[k] = ncu::copyTo<PinBuf>(*src, s); },
            [=](int k) {
                const auto* p = reinterpret_cast<const uint8_t*>((*out)[k].buffer().data());
                return Bytes(p, p + (*out)[k].bufferSize());
            }});
    }
    {
        auto src = std::make_shared<nanovdb::GridHandle<nanovdb::HostBuffer>>();
        cases.push_back(handleCase("CopyTo_HostToDevice",
            [=](cudaStream_t s) {
                *src = ncu::copyTo<nanovdb::HostBuffer>(buildGrid<float>(1, s), s);
                NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));
            },
            [=](cudaStream_t s) { return ncu::copyTo<DevBuf>(*src, s); }));
    }
    for (const bool adopt : {false, true}) {
        auto src = std::make_shared<Handle>();
        cases.push_back(handleCase(adopt ? "GridHandle_Adopt" : "GridHandle_Construct",
            [=](cudaStream_t s) { *src = buildGrid<float>(1, s); },
            [=](cudaStream_t s) {
                DevBuf b(s, src->bufferSize(), ncu::noInit);
                NANOVDB_TEST_CHECK(cudaMemcpyAsync(b.data(), src->buffer().data(), src->bufferSize(), cudaMemcpyDeviceToDevice, s));
                return adopt ? Handle::adopt(std::move(b), src->metaData()) : Handle(std::move(b));
            }));
    }
    {
        auto srcs = std::make_shared<std::vector<Handle>>();
        cases.push_back(handleCase("MergeGridHandles",
            [=](cudaStream_t s) { srcs->push_back(buildGrid<float>(1, s)); srcs->push_back(buildGrid<float>(2, s)); },
            [=](cudaStream_t s) { return ncu::mergeGridHandles<DevBuf, std::vector>(*srcs, s); }));
    }
    {
        auto merged = std::make_shared<Handle>();
        auto out = std::make_shared<std::vector<std::vector<Handle>>>(2);
        cases.push_back({"SplitGridHandles",
            [=](cudaStream_t s) {
                std::vector<Handle> v;
                v.push_back(buildGrid<float>(1, s));
                v.push_back(buildGrid<float>(2, s));
                *merged = ncu::mergeGridHandles<DevBuf, std::vector>(v, s);
                NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));
            },
            [=](cudaStream_t s, int k) { (*out)[k] = ncu::splitGridHandles<DevBuf, std::vector>(*merged, s); },
            [=](int k) {
                Bytes all;
                for (const auto& h : (*out)[k]) { const Bytes b = snapHandle(h); all.insert(all.end(), b.begin(), b.end()); }
                return all;
            }});
    }

    // Builders
    {
        auto coords = std::make_shared<std::unique_ptr<DeviceArray<nanovdb::Coord>>>();
        cases.push_back(handleCase("VoxelsToGrid",
            [=](cudaStream_t) { coords->reset(new DeviceArray<nanovdb::Coord>(makeCoords(1))); },
            [=](cudaStream_t s) { return ntc::voxelsToGrid<float, nanovdb::Coord*, DevBuf>((*coords)->ptr, kCount, 1.0, DevBuf(), s); }));
    }
    {
        auto points = std::make_shared<std::unique_ptr<DeviceArray<nanovdb::Vec3f>>>();
        cases.push_back(handleCase("PointsToGrid",
            [=](cudaStream_t) { points->reset(new DeviceArray<nanovdb::Vec3f>(makePoints(1))); },
            [=](cudaStream_t s) {
                return ntc::pointsToGrid<nanovdb::Vec3f*, DevBuf>((*points)->ptr, kCount, 0.5, nanovdb::PointType::Default, DevBuf(), s);
            }));
    }
    {
        auto points = std::make_shared<std::unique_ptr<DeviceArray<nanovdb::Vec3f>>>();
        auto tris = std::make_shared<std::unique_ptr<DeviceArray<nanovdb::Vec3i>>>();
        cases.push_back(handleCase("MeshToGrid",
            [=](cudaStream_t) {
                points->reset(new DeviceArray<nanovdb::Vec3f>({{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {0.f, 0.f, 1.f}}));
                tris->reset(new DeviceArray<nanovdb::Vec3i>({{0, 1, 2}, {0, 2, 3}, {0, 3, 1}, {1, 2, 3}}));
            },
            [=](cudaStream_t s) {
                nanovdb::Map map;
                map.set(0.1, nanovdb::Vec3d(0.0));
                ntc::MeshToGrid<nanovdb::ValueOnIndex> op((*points)->ptr, 4u, (*tris)->ptr, 4u, map, s);
                return op.getHandle();
            }));
    }
    {
        auto src = std::make_shared<Handle>();
        auto build = [=](cudaStream_t s) { *src = buildGrid<nanovdb::ValueOnIndex>(1, s); };
        auto grid = [=]() { return src->deviceGrid<nanovdb::ValueOnIndex>(); };
        cases.push_back(handleCase("DilateGrid", build,
            [=](cudaStream_t s) { return ntc::DilateGrid<nanovdb::ValueOnIndex>(grid(), s).getHandle(); }));
        cases.push_back(handleCase("CoarsenGrid", build,
            [=](cudaStream_t s) { return ntc::CoarsenGrid<nanovdb::ValueOnIndex>(grid(), s).getHandle(); }));
        cases.push_back(handleCase("RefineGrid", build,
            [=](cudaStream_t s) { return ntc::RefineGrid<nanovdb::ValueOnIndex>(grid(), s).getHandle(); }));
    }
    {
        auto src = std::make_shared<Handle>();
        auto masks = std::make_shared<std::unique_ptr<DeviceArray<nanovdb::Mask<3>>>>();
        cases.push_back(handleCase("PruneGrid",
            [=](cudaStream_t s) {
                *src = buildGrid<nanovdb::ValueOnIndex>(1, s);
                const Bytes host = snapHandle(*src);
                const uint32_t leafCount = reinterpret_cast<const IndexGrid*>(host.data())->tree().nodeCount(0);
                std::vector<nanovdb::Mask<3>> m(leafCount);
                for (size_t i = 0; i < m.size(); ++i) {
                    if (i % 2) m[i].setOn(); else m[i].setOff();
                }
                masks->reset(new DeviceArray<nanovdb::Mask<3>>(m));
            },
            [=](cudaStream_t s) {
                return ntc::PruneGrid<nanovdb::ValueOnIndex>(src->deviceGrid<nanovdb::ValueOnIndex>(), (*masks)->ptr, s).getHandle();
            }));
    }
    {
        auto a = std::make_shared<Handle>();
        auto b = std::make_shared<Handle>();
        cases.push_back(handleCase("MergeGrids",
            [=](cudaStream_t s) { *a = buildGrid<nanovdb::ValueOnIndex>(1, s); *b = buildGrid<nanovdb::ValueOnIndex>(2, s); },
            [=](cudaStream_t s) {
                return ntc::MergeGrids<nanovdb::ValueOnIndex>(a->deviceGrid<nanovdb::ValueOnIndex>(),
                                                              b->deviceGrid<nanovdb::ValueOnIndex>(), s).getHandle();
            }));
    }
    {
        auto src = std::make_shared<Handle>();
        auto values = std::make_shared<std::unique_ptr<DeviceArray<float>>>();
        cases.push_back(handleCase("IndexToGrid",
            [=](cudaStream_t s) {
                *src = buildGrid<nanovdb::ValueOnIndex>(1, s);
                std::vector<float> v(size_t(1) << 20);
                for (size_t i = 0; i < v.size(); ++i) v[i] = float(i % 977);
                values->reset(new DeviceArray<float>(v));
            },
            [=](cudaStream_t s) {
                ntc::IndexToGrid<nanovdb::ValueOnIndex> op(src->deviceGrid<nanovdb::ValueOnIndex>(), s);
                return op.getHandle<float>((*values)->ptr);
            }));
    }
    {
        auto src = std::make_shared<Handle>();
        auto blind = std::make_shared<std::unique_ptr<DeviceArray<float>>>();
        cases.push_back(handleCase("AddBlindData",
            [=](cudaStream_t s) {
                *src = buildGrid<float>(1, s);
                blind->reset(new DeviceArray<float>(std::vector<float>(64, 1.5f)));
            },
            [=](cudaStream_t s) {
                return ntc::addBlindData<float, float, DevBuf>(src->deviceGrid<float>(), (*blind)->ptr, 64,
                    nanovdb::GridBlindDataClass::Unknown, nanovdb::GridBlindDataSemantic::Unknown, "test", DevBuf(), s);
            }));
    }

    // Grid tools
    cases.push_back(inPlaceCase("SignedFloodFill",
        [](nanovdb::NanoGrid<float>* g, cudaStream_t s) { ntc::SignedFloodFill<float> op(false, s); op(g); }));
    cases.push_back(inPlaceCase("UpdateGridStats",
        [](nanovdb::NanoGrid<float>* g, cudaStream_t s) { ntc::updateGridStats(g, nanovdb::tools::StatsMode::All, s); }));
    cases.push_back(inPlaceCase("UpdateChecksum",
        [](nanovdb::NanoGrid<float>* g, cudaStream_t s) {
            ntc::updateChecksum(reinterpret_cast<nanovdb::GridData*>(g), nanovdb::CheckMode::Full, s);
        }));
    {
        auto src = std::make_shared<Handle>();
        auto out = std::make_shared<std::vector<DevBuf>>(2);
        cases.push_back({"CreateNodeManager",
            [=](cudaStream_t s) { *src = buildGrid<float>(1, s); },
            [=](cudaStream_t s, int k) {
                auto h = ncu::createNodeManager(src->deviceGrid<float>(), s);
                DevBuf b(s, h.buffer().size(), ncu::noInit);
                NANOVDB_TEST_CHECK(cudaMemcpyAsync(b.data(), h.buffer().data(), h.buffer().size(), cudaMemcpyDeviceToDevice, s));
                (*out)[k] = std::move(b);
            },
            [=](int k) { return toHost((*out)[k].data(), (*out)[k].size()); }});
    }
    {
        auto src = std::make_shared<Handle>();
        auto out = std::make_shared<std::vector<nanovdb::Checksum>>(2);
        cases.push_back({"EvalChecksum",
            [=](cudaStream_t s) { *src = buildGrid<float>(1, s); },
            [=](cudaStream_t s, int k) { (*out)[k] = ntc::evalChecksum(src->deviceGrid<float>(), nanovdb::CheckMode::Full, s); },
            [=](int k) { return snapValue((*out)[k]); }});
    }
    {
        auto src = std::make_shared<Handle>();
        auto out = std::make_shared<std::vector<int>>(2);
        cases.push_back({"IsValid",
            [=](cudaStream_t s) { *src = buildGrid<float>(1, s); },
            [=](cudaStream_t s, int k) { (*out)[k] = ntc::isValid(src->deviceGrid<float>(), nanovdb::CheckMode::Full, false, s) ? 1 : 0; },
            [=](int k) { return snapValue((*out)[k]); }});
    }
    return cases;
}

inline std::vector<std::string> allCaseNames()
{
    std::vector<std::string> names;
    for (const auto& c : makeCases()) names.push_back(c.name);
    return names;
}

/// @brief The cases, built afresh for each test so that no state carries over.
///        Declare it after the Stream the cases use, so it is destroyed first.
struct Cases
{
    std::vector<Case> cases = makeCases();
    Case& operator[](const std::string& name)
    {
        for (auto& c : cases) if (c.name == name) return c;
        throw std::invalid_argument("no case named " + name);
    }
};

struct CaseName
{
    template<typename ParamT>
    std::string operator()(const ::testing::TestParamInfo<ParamT>& info) const { return info.param; }
};

//======================================================================
// Capture
//======================================================================

/// @brief The operations that capture today.
const std::vector<std::string> kCapturable = {"Buffer_AllocateFree", "Buffer_ResizeNew", "ResourceRef",
                                              "TempPool_GrowEmpty", "CopyTo_DeviceToDevice",
                                              "CopyTo_HostToDevice", "GridHandle_Adopt"};

class TestCudaCapture : public ::testing::TestWithParam<std::tuple<std::string, cudaStreamCaptureMode>> {};

TEST_P(TestCudaCapture, ReplayMatchesEagerRun)
{
    const std::string name = std::get<0>(GetParam());
    const cudaStreamCaptureMode mode = std::get<1>(GetParam());
    Stream stream;
    Cases cases;
    Case& c = cases[name];
    const cudaStream_t s = stream.stream;

    c.setup(s);
    NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));
    c.run(s, 0);
    NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));
    const Bytes eager = c.snap(0);

    poisonHeap();
    ASSERT_EQ(cudaSuccess, cudaStreamBeginCapture(s, mode));
    try {
        c.run(s, 1);
    } catch (const std::exception& e) {
        cudaGraph_t graph = nullptr;
        cudaStreamEndCapture(s, &graph);
        if (graph) cudaGraphDestroy(graph);
        FAIL() << "exception during capture: " << e.what();
    }
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaSuccess, cudaStreamEndCapture(s, &graph));
    cudaGraphExec_t exec = nullptr;
    const cudaError_t instantiated = cudaGraphInstantiateWithFlags(&exec, graph, cudaGraphInstantiateFlagAutoFreeOnLaunch);
    cudaGraphDestroy(graph);
    ASSERT_EQ(cudaSuccess, instantiated);

    for (int launch = 1; launch <= 2; ++launch) {
        ASSERT_EQ(cudaSuccess, cudaGraphLaunch(exec, s));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(s));
        EXPECT_TRUE(c.snap(1) == eager) << "launch " << launch << " differs from the eager result";
    }
    EXPECT_EQ(cudaSuccess, cudaGraphExecDestroy(exec));
}

INSTANTIATE_TEST_SUITE_P(, TestCudaCapture,
    ::testing::Combine(::testing::ValuesIn(kCapturable),
                       ::testing::Values(cudaStreamCaptureModeGlobal, cudaStreamCaptureModeThreadLocal,
                                         cudaStreamCaptureModeRelaxed)),
    [](const ::testing::TestParamInfo<TestCudaCapture::ParamType>& info) {
        const cudaStreamCaptureMode mode = std::get<1>(info.param);
        return std::get<0>(info.param) + (mode == cudaStreamCaptureModeGlobal ? "_Global"
                                       : mode == cudaStreamCaptureModeThreadLocal ? "_ThreadLocal" : "_Relaxed");
    });

//======================================================================
// Deferred readbacks
//======================================================================

enum DeferOutcome : int { kSameResult = 0, kDifferentResult = 1, kThrew = 2 };

/// @brief Written to stderr once the normal run has finished, so a known
///        failure counts only if it happened in the deferred run.
constexpr const char* kDeferredRunStarted = "deferred run started";

/// @brief Runs a case normally, then again with deferred readbacks, and
///        compares the results. Only an exception from the deferred run is
///        an outcome; one from the setup or the normal run propagates. In a
///        death-test child, it marks the start of the deferred run and bounds
///        the deferred run with an alarm.
inline DeferOutcome runDeferred(Case& c, cudaStream_t s, std::string* error, bool inChild = false)
{
    Interposer& ip = interposer();
    if (!ip.staging) NANOVDB_TEST_CHECK(cudaMallocHost(&ip.staging, Interposer::kStagingBytes));
    c.setup(s);
    NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));
    c.run(s, 0);
    NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));
    const Bytes normal = c.snap(0);

    if (inChild) {
        std::fprintf(stderr, "%s\n", kDeferredRunStarted);
        std::fflush(stderr);
        alarm(10);
    }
    ip.watch = Watch::Defer;
    try {
        c.run(s, 1);
    } catch (const std::exception& e) {
        // Unwinding may have ended the lifetime of pending destinations, so
        // drop the pending deliveries instead of making them.
        ip.watch = Watch::Off;
        cudaStreamSynchronize(s);
        ip.deferred.clear();
        ip.stagingUsed = 0;
        if (error) *error = e.what();
        return kThrew;
    }
    NANOVDB_TEST_CHECK(cudaStreamSynchronize(s)); // delivers what the case left deferred
    ip.watch = Watch::Off;
    return c.snap(1) == normal ? kSameResult : kDifferentResult;
}

class TestCudaDeferredReadback : public ::testing::TestWithParam<std::string> {};

TEST_P(TestCudaDeferredReadback, MatchesNormalRun)
{
    const std::string name = GetParam();
    const KnownDeferFailure* known = nullptr;
    for (const auto& k : kKnownDeferFailures) if (name == k.name) known = &k;

    if (!known) {
        Stream stream;
        Cases cases;
        std::string error;
        const DeferOutcome outcome = runDeferred(cases[name], stream.stream, &error);
        EXPECT_NE(kThrew, outcome) << "threw with deferred readbacks: " << error;
        EXPECT_NE(kDifferentResult, outcome) << "gives a different result with deferred readbacks: "
                                                "it uses a device-to-host copy before synchronizing";
        return;
    }
    // A known defect can crash, fault a kernel, exit() through cudaCheck, or
    // loop over garbage on the host, so it runs in a child process that an
    // alarm ends. "threadsafe" re-executes this binary instead of forking a
    // process that already holds a CUDA context. The child must fail after
    // it has written kDeferredRunStarted; a failure before that is not the
    // known defect, and fails this test.
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        {
            int outcome = kThrew;
            try {
                Stream stream;
                Cases cases;
                outcome = runDeferred(cases[name], stream.stream, nullptr, true);
            } catch (...) {}
            std::fflush(nullptr);
            _exit(outcome);
        },
        [](int status) { return !(WIFEXITED(status) && WEXITSTATUS(status) == kSameResult); }, kDeferredRunStarted)
        << name << " now gives the same result with deferred readbacks, so " << known->issues
        << " looks fixed: remove its entry from kKnownDeferFailures in " << __FILE__;
}

INSTANTIATE_TEST_SUITE_P(, TestCudaDeferredReadback, ::testing::ValuesIn(allCaseNames()), CaseName());

//======================================================================
// Legacy default stream
//======================================================================

/// @brief Runs a case on a created stream and returns its uses of the legacy
///        default stream. A first run is not audited, so one-time
///        initialization is left out.
inline LegacyUses auditLegacyStream(Case& c, cudaStream_t s)
{
    Interposer& ip = interposer();
    c.setup(s);
    NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));
    c.run(s, 0);
    NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));

    ip.legacy.clear();
    ip.launches = 0;
    ip.watch = Watch::Audit;
    try {
        c.run(s, 1);
    } catch (...) {
        ip.watch = Watch::Off;
        throw;
    }
    ip.watch = Watch::Off;
    NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));
    return ip.legacy;
}

__global__ void emptyKernel() {}

// Without this, a toolkit whose launches bypass the shim would let kernel
// launches on stream 0 pass unseen.
TEST(TestCudaLaunchShim, SeesKernelLaunches)
{
    Stream stream;
    Interposer& ip = interposer();
    ip.legacy.clear();
    ip.launches = 0;
    ip.watch = Watch::Audit;
    emptyKernel<<<1, 1, 0, stream.stream>>>();
    emptyKernel<<<1, 1>>>();
    ip.watch = Watch::Off;
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
    EXPECT_EQ(2, ip.launches);
    ASSERT_EQ(1u, ip.legacy.size());
    EXPECT_EQ("kernel", ip.legacy.begin()->first.first);
}

class TestCudaStream0 : public ::testing::TestWithParam<std::string> {};

TEST_P(TestCudaStream0, NoLegacyStreamUse)
{
    const std::string name = GetParam();
    Stream stream;
    Cases cases;
    LegacyUses uses = auditLegacyStream(cases[name], stream.stream);
    for (const auto& k : kKnownStream0Uses) {
        if (name != k.name) continue;
        if (uses.erase({k.file, k.call}) == 0) {
            ADD_FAILURE() << k.call << " in " << k.file << " no longer uses the legacy default stream, so " << k.issue
                          << " looks fixed: remove its entry from kKnownStream0Uses in " << __FILE__;
        }
    }
    for (const auto& u : uses) {
        for (const auto& site : u.second) ADD_FAILURE() << u.first.second << " on the legacy default stream at " << site;
    }
}

INSTANTIATE_TEST_SUITE_P(, TestCudaStream0, ::testing::ValuesIn(allCaseNames()), CaseName());

} // namespace nanovdb_test
