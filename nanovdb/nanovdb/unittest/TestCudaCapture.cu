// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

/// @file TestCudaCapture.cu
///
/// @brief Tests of CUDA graph capture and stream use in the NanoVDB GPU API.
///
///        - TestCudaCapture: operations that capture today are captured on a
///          created stream, instantiated, launched twice, and give the eager
///          result each time.
///        - TestCudaDeferredReadbackDeathTest: device-to-host copies are made
///          truly asynchronous, so a tool that uses such a copy before
///          synchronizing gives a different result than a normal run, or
///          fails. Each case runs in a child process.
///        - TestCudaStreamUse: a tool run on a created stream uses no other
///          stream, the legacy default stream included, for kernel launches,
///          synchronous calls or anything else.
///        - TestCudaInterposer, TestCudaLaunchShim: the harness itself.
///
///        CudaInterposer.h wraps the CUDA calls in the NanoVDB headers and
///        CudaLaunchShim.cpp intercepts kernel launches; both are why these
///        tests are an executable of their own.

// CCCL first: its include guards keep the interposer's macros out of it. This
// must cover every CCCL header that the NanoVDB headers below include.
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cub/util_type.cuh>
#include <cuda/std/limits>
#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/transform_iterator.h>

#include <gtest/gtest.h>

#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <ostream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "CudaInterposer.h"

#include <nanovdb/NanoVDB.h>
#include <nanovdb/HostBuffer.h>
#include <nanovdb/cuda/Buffer.h>
#include <nanovdb/cuda/DeviceResource.h>
#include <nanovdb/cuda/ManagedResource.h>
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
#include <nanovdb/tools/cuda/VoxelBlockManager.cuh>

/// @brief Called by CudaLaunchShim.cpp after every kernel launch it intercepts.
extern "C" void nanovdb_test_on_kernel_launch(const void* func, cudaStream_t stream, cudaError_t result)
{
    nanovdb_test::onKernelLaunch(func, stream, result);
}

// Named rather than anonymous: gtest marks each test class's static test_info_
// [[maybe_unused]], an attribute the CUDA front end ignores. Under internal
// linkage it proves the member unreferenced and reports #177, which
// NANOVDB_CUDA_WERROR promotes to an error.
namespace nanovdb_test {

namespace ncu = nanovdb::cuda;
namespace ntc = nanovdb::tools::cuda;

//======================================================================
// Known defects
//======================================================================
//
// GoogleTest has no expected-failure state. A known entry therefore inverts
// its test: the test passes while the defect shows exactly as recorded, and
// fails once it is gone, asking the author of the fix to remove the entry.
// It also fails if the defect shows differently, so the entry stays accurate.
// A case or site that is not listed here must be clean.

/// @brief How a case ends when its readbacks are deferred.
enum class DeferOutcome {
    Same,           // the result matches the normal run
    Different,      // the result differs
    Threw,          // the deferred run threw
    CudaError,      // the process exited nonzero during the deferred run, normally through cudaCheck
    Crash,          // the process died of a signal during the deferred run
    Hang,           // the watchdog ended the deferred run
    SetupFailed,    // the process failed or hung before the deferred run started
    AfterRunFailed, // the process failed or hung after the deferred run ended
    HarnessError    // the interposer failed, e.g. its staging buffer ran out
};

/// @brief Cases that fail when readbacks are deferred: how they fail, a text
///        the child's output must contain (the error, exception or signal),
///        and, if not null, the source of that error. Some need fixes from
///        two issues before they pass.
struct KnownDeferFailure
{
    const char*  name;
    DeferOutcome outcome;
    const char*  what;
    const char*  where;
    const char*  issues;
};
constexpr KnownDeferFailure kKnownDeferFailures[] = {
    {"MeshToGrid",      DeferOutcome::Crash,     "terminated by signal 11",                  nullptr,                                  "#2457"},
    {"DilateGrid",      DeferOutcome::Crash,     "terminated by signal 11",                  nullptr,                                  "#2457"},
    {"CoarsenGrid",     DeferOutcome::Hang,      "hung during the deferred run",             nullptr,                                  "#2457"},
    {"RefineGrid",      DeferOutcome::Crash,     "terminated by signal 11",                  nullptr,                                  "#2457"},
    {"PruneGrid",       DeferOutcome::Crash,     "terminated by signal 11",                  nullptr,                                  "#2457"},
    {"MergeGrids",      DeferOutcome::Crash,     "terminated by signal 11",                  nullptr,                                  "#2457"},
    {"IndexToGrid",     DeferOutcome::CudaError, "CUDA error 2: out of memory",              "nanovdb/cuda/DeviceResource.h:",         "#2459 and #2456"},
    {"AddBlindData",    DeferOutcome::Threw,     "element count exceeds the maximum buffer size", nullptr,                             "#2459"},
    {"SignedFloodFill", DeferOutcome::CudaError, "CUDA error 9: invalid configuration argument", "nanovdb/tools/cuda/SignedFloodFill.cuh:", "#2459 and #2456"},
    {"UpdateGridStats", DeferOutcome::CudaError, "CUDA error 2: out of memory",              "nanovdb/cuda/DeviceResource.h:",         "#2459"},
    {"UpdateChecksum",  DeferOutcome::CudaError, "CUDA error 2: out of memory",              "nanovdb/util/cuda/Util.h:",              "#2456"},
    {"EvalChecksum",    DeferOutcome::CudaError, "CUDA error 2: out of memory",              "nanovdb/util/cuda/Util.h:",              "#2456"},
    {"IsValid",         DeferOutcome::Different, "deferred result: different",               nullptr,                                  "#2456"},
};

/// @brief Uses of a stream other than the caller's by a case run on a created
///        stream: the call, in a function of a file relative to the nanovdb
///        include root, the stream it uses, and how many call sites it has
///        there. A new site in the same function changes the count and fails
///        the test.
struct KnownStreamMisuse
{
    const char* name;
    const char* file;
    const char* function;
    const char* call;
    const char* stream;
    int         sites;
    const char* issue;
};
const KnownStreamMisuse kKnownStreamMisuses[] = {
    {"MeshToGrid",      "cuda/PinnedResource.h",          "allocate",            "cudaMallocHost",    kLegacyStream, 1, "#2464"},
    {"MeshToGrid",      "cuda/PinnedResource.h",          "deallocate",          "cudaFreeHost",      kLegacyStream, 1, "#2464"},
    {"MeshToGrid",      "tools/cuda/MeshToGrid.cuh",      "buildRasterizedRoot", "cudaMemcpy",        kLegacyStream, 1, "#2464"},
    {"DilateGrid",      "cuda/PinnedResource.h",          "allocate",            "cudaMallocHost",    kLegacyStream, 1, "#2464"},
    {"DilateGrid",      "cuda/PinnedResource.h",          "deallocate",          "cudaFreeHost",      kLegacyStream, 1, "#2464"},
    {"CoarsenGrid",     "cuda/PinnedResource.h",          "allocate",            "cudaMallocHost",    kLegacyStream, 1, "#2464"},
    {"CoarsenGrid",     "cuda/PinnedResource.h",          "deallocate",          "cudaFreeHost",      kLegacyStream, 1, "#2464"},
    {"RefineGrid",      "cuda/PinnedResource.h",          "allocate",            "cudaMallocHost",    kLegacyStream, 1, "#2464"},
    {"RefineGrid",      "cuda/PinnedResource.h",          "deallocate",          "cudaFreeHost",      kLegacyStream, 1, "#2464"},
    {"PruneGrid",       "cuda/PinnedResource.h",          "allocate",            "cudaMallocHost",    kLegacyStream, 1, "#2464"},
    {"PruneGrid",       "cuda/PinnedResource.h",          "deallocate",          "cudaFreeHost",      kLegacyStream, 1, "#2464"},
    {"MergeGrids",      "cuda/PinnedResource.h",          "allocate",            "cudaMallocHost",    kLegacyStream, 1, "#2464"},
    {"MergeGrids",      "cuda/PinnedResource.h",          "deallocate",          "cudaFreeHost",      kLegacyStream, 1, "#2464"},
    {"SignedFloodFill", "util/cuda/Timer.h",              "Timer",               "cudaEventRecord",   kLegacyStream, 1, "#2459"},
    {"SignedFloodFill", "tools/cuda/SignedFloodFill.cuh", "processRoot",         "cudaMemcpy",        kLegacyStream, 3, "#2464"},
    {"SignedFloodFill", "cuda/ManagedResource.h",         "allocate",            "cudaMallocManaged", kLegacyStream, 1, "#2464"},
    {"SignedFloodFill", "cuda/ManagedResource.h",         "deallocate",          "cudaFree",          kLegacyStream, 1, "#2464"},
    {"SignedFloodFill", "cuda/Buffer.h",                  "resize",              "cudaMemcpy",        kLegacyStream, 1, "#2464"},
    {"IsValid",         "util/cuda/Util.h",               "mallocAsync",         "cudaMallocAsync",   kLegacyStream, 1, "#2456"},
    {"IsValid",         "util/cuda/Util.h",               "freeAsync",           "cudaFreeAsync",     kLegacyStream, 1, "#2456"},
    {"IsValid",         "tools/cuda/GridChecksum.cuh",    "validateChecksum",    "cudaMemcpyAsync",   kLegacyStream, 1, "#2456"},
};

/// @brief Synchronous calls that are the design, not a defect: the
///        synchronous resources that a case's own code chooses, and the
///        synchronous fallback that util::cuda::mallocAsync and freeAsync use
///        under NANOVDB_USE_SYNC_CUDA_MALLOC, which the build chooses. A use
///        is excluded from the case named, or from every case if @c name is
///        null, if its file, function and call match and the signature of the
///        function it is in contains @c signature. A tool that takes a stream
///        and allocates from a synchronous resource itself is a defect (#2464)
///        and is listed in kKnownStreamMisuses instead.
struct SynchronousByDesign
{
    const char* name;
    const char* file;
    const char* function;
    const char* call;
    const char* signature;
};
const SynchronousByDesign kSynchronousByDesign[] = {
    {"AsyncFromSync",         "cuda/DeviceResource.h", "allocate",    "cudaMalloc",     "MallocResource::allocate("},
    {"AsyncFromSync",         "cuda/DeviceResource.h", "deallocate",  "cudaFree",       "MallocResource::deallocate("},
    {"CopyTo_DeviceToPinned", "cuda/PinnedResource.h", "allocate",    "cudaMallocHost", "PinnedResource::allocate("},
    {nullptr,                 "util/cuda/Util.h",      "mallocAsync", "cudaMalloc",     "util::cuda::mallocAsync("},
    {nullptr,                 "util/cuda/Util.h",      "freeAsync",   "cudaFree",       "util::cuda::freeAsync("},
};

//======================================================================
// Helpers
//======================================================================

using Bytes  = std::vector<uint8_t>;
using DevBuf = ncu::Buffer<std::byte>;
using PinBuf = ncu::Buffer<std::byte, ncu::PinnedResource>;
using Handle = nanovdb::GridHandle<DevBuf>;

/// @brief Checks the tests' own CUDA calls; a failure throws, which fails the test.
inline void check(cudaError_t err, const char* call)
{
    if (err != cudaSuccess) throw std::runtime_error(std::string(call) + ": " + cudaGetErrorName(err));
}
#define NANOVDB_TEST_CHECK(call) ::nanovdb_test::check((call), #call)

/// @brief A created stream, with cudaStreamCreateWithFlags flags: by default
///        blocking with respect to the legacy default stream.
struct Stream
{
    cudaStream_t stream = nullptr;
    explicit Stream(unsigned flags) { NANOVDB_TEST_CHECK(cudaStreamCreateWithFlags(&stream, flags)); }
    Stream() : Stream(cudaStreamDefault) {}
    ~Stream() { cudaStreamDestroy(stream); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

/// @brief Device memory owned by a case: a Buffer allocated, and later freed,
///        in order on the stream it was made on.
template<typename T>
struct DeviceArray
{
    DevBuf buffer;
    DeviceArray(size_t count, cudaStream_t s) : buffer(s, count * sizeof(T), ncu::noInit) {}
    DeviceArray(const std::vector<T>& v, cudaStream_t s) : DeviceArray(v.size(), s)
    {
        NANOVDB_TEST_CHECK(cudaMemcpyAsync(buffer.data(), v.data(), bytes(), cudaMemcpyHostToDevice, s));
        NANOVDB_TEST_CHECK(cudaStreamSynchronize(s)); // v may not outlive the copy
    }
    T*     ptr() { return reinterpret_cast<T*>(buffer.data()); }
    size_t bytes() const { return buffer.size(); }
};

inline Bytes toHost(cudaStream_t s, const void* d, size_t bytes)
{
    Bytes b(bytes);
    if (bytes) {
        NANOVDB_TEST_CHECK(cudaMemcpyAsync(b.data(), d, bytes, cudaMemcpyDeviceToHost, s));
        NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));
    }
    return b;
}

inline Bytes snapHandle(cudaStream_t s, const Handle& h) { return toHost(s, h.buffer().data(), h.bufferSize()); }

inline Bytes hostBytes(const void* p, size_t bytes)
{
    const auto* b = static_cast<const uint8_t*>(p);
    return Bytes(b, b + bytes);
}

template<typename T>
Bytes snapValue(const T& v)
{
    static_assert(std::is_trivially_copyable<T>::value, "snapValue copies the object representation");
    return hostBytes(&v, sizeof(T));
}

constexpr int    kCount = 4096;
constexpr size_t kMiB = size_t(1) << 20;
constexpr size_t kSlotBytes = 4096;               // the head of a buffer that a buffer case compares
constexpr size_t kIndexValueCount = size_t(1) << 20; // values for IndexToGrid, more than its grid's voxels
constexpr size_t kBlindCount = 64;                // blind-data values for AddBlindData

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
    DeviceArray<nanovdb::Coord> coords(makeCoords(seed), stream);
    auto handle = ntc::voxelsToGrid<BuildT, nanovdb::Coord*, DevBuf>(coords.ptr(), kCount, 1.0, DevBuf(), stream);
    NANOVDB_TEST_CHECK(cudaStreamSynchronize(stream));
    return handle;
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
    std::function<Bytes(cudaStream_t, int)> snap;
    std::function<void(cudaStream_t, int)> poison = nullptr; // fills a result with garbage; capture cases only
    bool                                   resultInGraphMemory = false; // allocated by the run
    bool                                   resultOnHost = false; // snap reads host memory and makes no CUDA call
};

/// @brief Two device scratch slots that a case copies its result into, so a
///        result allocated and freed inside a graph can still be compared.
struct Slots
{
    std::unique_ptr<DeviceArray<uint8_t>> slot[2];
    void   alloc(size_t bytes, cudaStream_t s) { for (auto& p : slot) p.reset(new DeviceArray<uint8_t>(bytes, s)); }
    void*  operator[](int k) const { return slot[k]->ptr(); }
    size_t bytes() const { return slot[0]->bytes(); }
    Bytes  snap(cudaStream_t s, int k) const { return toHost(s, slot[k]->ptr(), slot[k]->bytes()); }
    void   poison(cudaStream_t s, int k) const
    {
        NANOVDB_TEST_CHECK(cudaMemsetAsync(slot[k]->ptr(), kPoisonByte, slot[k]->bytes(), s));
    }
};

/// @brief A case whose result is a device grid handle.
inline Case handleCase(std::string name, std::function<void(cudaStream_t)> setup,
                       std::function<Handle(cudaStream_t)> make)
{
    auto out = std::make_shared<std::vector<Handle>>(2);
    return {std::move(name), std::move(setup),
            [=](cudaStream_t s, int k) { (*out)[k] = make(s); },
            [=](cudaStream_t s, int k) { return snapHandle(s, (*out)[k]); },
            [=](cudaStream_t s, int k) {
                Handle& h = (*out)[k];
                if (h.bufferSize()) NANOVDB_TEST_CHECK(cudaMemsetAsync(h.buffer().data(), kPoisonByte, h.bufferSize(), s));
            },
            true};
}

/// @brief A case that runs a tool in place on a copy of a float grid.
inline Case inPlaceCase(std::string name, std::function<void(nanovdb::NanoGrid<float>*, cudaStream_t)> tool)
{
    auto src = std::make_shared<Handle>();
    auto work = std::make_shared<Slots>();
    return {std::move(name),
            [=](cudaStream_t s) { *src = buildGrid<float>(1, s); work->alloc(src->bufferSize(), s); },
            [=](cudaStream_t s, int k) {
                NANOVDB_TEST_CHECK(cudaMemcpyAsync((*work)[k], src->buffer().data(), work->bytes(), cudaMemcpyDeviceToDevice, s));
                tool(reinterpret_cast<nanovdb::NanoGrid<float>*>((*work)[k]), s);
            },
            [=](cudaStream_t s, int k) { return work->snap(s, k); }};
}

/// @brief A case that fills a device buffer of type BufferT and copies its head out.
template<typename BufferT>
Case bufferCase(std::string name, std::function<BufferT(cudaStream_t)> make)
{
    auto out = std::make_shared<Slots>();
    return {std::move(name),
            [=](cudaStream_t s) { out->alloc(kSlotBytes, s); },
            [=](cudaStream_t s, int k) {
                BufferT b = make(s);
                NANOVDB_TEST_CHECK(cudaMemsetAsync(b.data(), 0x5A, b.size(), s));
                NANOVDB_TEST_CHECK(cudaMemcpyAsync((*out)[k], b.data(), out->bytes(), cudaMemcpyDeviceToDevice, s));
            },
            [=](cudaStream_t s, int k) { return out->snap(s, k); },
            [=](cudaStream_t s, int k) { out->poison(s, k); }};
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
                out->alloc(kSlotBytes, s);
                for (int k = 0; k < 2; ++k) bufs->emplace_back(s, 1024, ncu::noInit);
                NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));
            },
            [=](cudaStream_t s, int k) {
                DevBuf& b = (*bufs)[k];
                b.resize(s, kMiB);
                NANOVDB_TEST_CHECK(cudaMemsetAsync(b.data(), 0x3C, b.size(), s));
                NANOVDB_TEST_CHECK(cudaMemcpyAsync((*out)[k], b.data(), out->bytes(), cudaMemcpyDeviceToDevice, s));
            },
            [=](cudaStream_t s, int k) { return out->snap(s, k); },
            [=](cudaStream_t s, int k) { out->poison(s, k); }});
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
                out->alloc(kSlotBytes, s);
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
            [=](cudaStream_t s, int k) { return out->snap(s, k); },
            [=](cudaStream_t s, int k) { out->poison(s, k); }});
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
            [=](cudaStream_t, int k) { return hostBytes((*out)[k].data(), (*out)[k].bufferSize()); },
            nullptr, false, true});
    }
    {
        auto src = std::make_shared<Handle>();
        auto out = std::make_shared<std::vector<nanovdb::GridHandle<PinBuf>>>(2);
        cases.push_back({"CopyTo_DeviceToPinned",
            [=](cudaStream_t s) { *src = buildGrid<float>(1, s); },
            [=](cudaStream_t s, int k) { (*out)[k] = ncu::copyTo<PinBuf>(*src, s); },
            [=](cudaStream_t, int k) { return hostBytes((*out)[k].buffer().data(), (*out)[k].bufferSize()); },
            nullptr, false, true});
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
            [=](cudaStream_t s, int k) {
                Bytes all;
                for (const auto& h : (*out)[k]) { const Bytes b = snapHandle(s, h); all.insert(all.end(), b.begin(), b.end()); }
                return all;
            }});
    }

    // Builders
    {
        auto coords = std::make_shared<std::unique_ptr<DeviceArray<nanovdb::Coord>>>();
        cases.push_back(handleCase("VoxelsToGrid",
            [=](cudaStream_t s) { coords->reset(new DeviceArray<nanovdb::Coord>(makeCoords(1), s)); },
            [=](cudaStream_t s) { return ntc::voxelsToGrid<float, nanovdb::Coord*, DevBuf>((*coords)->ptr(), kCount, 1.0, DevBuf(), s); }));
    }
    {
        auto points = std::make_shared<std::unique_ptr<DeviceArray<nanovdb::Vec3f>>>();
        cases.push_back(handleCase("PointsToGrid",
            [=](cudaStream_t s) { points->reset(new DeviceArray<nanovdb::Vec3f>(makePoints(1), s)); },
            [=](cudaStream_t s) {
                return ntc::pointsToGrid<nanovdb::Vec3f*, DevBuf>((*points)->ptr(), kCount, 0.5, nanovdb::PointType::Default, DevBuf(), s);
            }));
    }
    {
        auto points = std::make_shared<std::unique_ptr<DeviceArray<nanovdb::Vec3f>>>();
        auto tris = std::make_shared<std::unique_ptr<DeviceArray<nanovdb::Vec3i>>>();
        cases.push_back(handleCase("MeshToGrid",
            [=](cudaStream_t s) {
                points->reset(new DeviceArray<nanovdb::Vec3f>({{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {0.f, 0.f, 1.f}}, s));
                tris->reset(new DeviceArray<nanovdb::Vec3i>({{0, 1, 2}, {0, 2, 3}, {0, 3, 1}, {1, 2, 3}}, s));
            },
            [=](cudaStream_t s) {
                nanovdb::Map map;
                map.set(0.1, nanovdb::Vec3d(0.0));
                ntc::MeshToGrid<nanovdb::ValueOnIndex> op((*points)->ptr(), 4u, (*tris)->ptr(), 4u, map, s);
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
                const Bytes host = snapHandle(s, *src);
                const uint32_t leafCount = reinterpret_cast<const IndexGrid*>(host.data())->tree().nodeCount(0);
                std::vector<nanovdb::Mask<3>> m(leafCount);
                for (size_t i = 0; i < m.size(); ++i) {
                    if (i % 2) m[i].setOn(); else m[i].setOff();
                }
                masks->reset(new DeviceArray<nanovdb::Mask<3>>(m, s));
            },
            [=](cudaStream_t s) {
                return ntc::PruneGrid<nanovdb::ValueOnIndex>(src->deviceGrid<nanovdb::ValueOnIndex>(), (*masks)->ptr(), s).getHandle();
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
                std::vector<float> v(kIndexValueCount);
                for (size_t i = 0; i < v.size(); ++i) v[i] = float(i % 977);
                values->reset(new DeviceArray<float>(v, s));
            },
            [=](cudaStream_t s) {
                ntc::IndexToGrid<nanovdb::ValueOnIndex> op(src->deviceGrid<nanovdb::ValueOnIndex>(), s);
                return op.getHandle<float>((*values)->ptr());
            }));
    }
    {
        auto src = std::make_shared<Handle>();
        auto blind = std::make_shared<std::unique_ptr<DeviceArray<float>>>();
        cases.push_back(handleCase("AddBlindData",
            [=](cudaStream_t s) {
                *src = buildGrid<float>(1, s);
                blind->reset(new DeviceArray<float>(std::vector<float>(kBlindCount, 1.5f), s));
            },
            [=](cudaStream_t s) {
                return ntc::addBlindData<float, float, DevBuf>(src->deviceGrid<float>(), (*blind)->ptr(), kBlindCount,
                    nanovdb::GridBlindDataClass::Unknown, nanovdb::GridBlindDataSemantic::Unknown, "test", DevBuf(), s);
            }));
    }

    {
        // The allocating build reads the active voxel count back to size its buffers;
        // the in-place build into an existing handle reads nothing back.
        using VbmHandle = nanovdb::tools::VoxelBlockManagerHandle<DevBuf>;
        static constexpr int kLog2BlockWidth = 7;
        static constexpr int kJumpMapLength = nanovdb::tools::VoxelBlockManagerBase<kLog2BlockWidth>::JumpMapLength;
        auto src = std::make_shared<Handle>();
        auto out = std::make_shared<std::vector<VbmHandle>>(2);
        auto snapVbm = [](cudaStream_t s, const VbmHandle& h) {
            Bytes b = toHost(s, h.deviceFirstLeafID(), h.blockCount() * sizeof(uint32_t));
            const Bytes j = toHost(s, h.deviceJumpMap(), h.blockCount() * kJumpMapLength * sizeof(uint64_t));
            b.insert(b.end(), j.begin(), j.end());
            return b;
        };
        cases.push_back({"BuildVoxelBlockManager",
            [=](cudaStream_t s) { *src = buildGrid<nanovdb::ValueOnIndex>(1, s); },
            [=](cudaStream_t s, int k) {
                (*out)[k] = ntc::buildVoxelBlockManager<kLog2BlockWidth, DevBuf>(src->deviceGrid<nanovdb::ValueOnIndex>(), 0, 0, 0, s);
            },
            [=](cudaStream_t s, int k) { return snapVbm(s, (*out)[k]); }});
        auto inPlace = std::make_shared<std::vector<VbmHandle>>(2);
        cases.push_back({"BuildVoxelBlockManager_InPlace",
            [=](cudaStream_t s) {
                *src = buildGrid<nanovdb::ValueOnIndex>(1, s);
                for (auto& h : *inPlace) h = ntc::buildVoxelBlockManager<kLog2BlockWidth, DevBuf>(src->deviceGrid<nanovdb::ValueOnIndex>(), 0, 0, 0, s);
                NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));
            },
            [=](cudaStream_t s, int k) {
                ntc::buildVoxelBlockManager<kLog2BlockWidth>(src->deviceGrid<nanovdb::ValueOnIndex>(), (*inPlace)[k], s);
            },
            [=](cudaStream_t s, int k) { return snapVbm(s, (*inPlace)[k]); },
            [=](cudaStream_t s, int k) {
                VbmHandle& h = (*inPlace)[k];
                NANOVDB_TEST_CHECK(cudaMemsetAsync(h.deviceFirstLeafID(), kPoisonByte, h.blockCount() * sizeof(uint32_t), s));
                NANOVDB_TEST_CHECK(cudaMemsetAsync(h.deviceJumpMap(), kPoisonByte, h.blockCount() * kJumpMapLength * sizeof(uint64_t), s));
            }});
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
            [=](cudaStream_t s, int k) { return toHost(s, (*out)[k].data(), (*out)[k].size()); }});
    }
    {
        auto src = std::make_shared<Handle>();
        auto out = std::make_shared<std::vector<nanovdb::Checksum>>(2);
        cases.push_back({"EvalChecksum",
            [=](cudaStream_t s) { *src = buildGrid<float>(1, s); },
            [=](cudaStream_t s, int k) { (*out)[k] = ntc::evalChecksum(src->deviceGrid<float>(), nanovdb::CheckMode::Full, s); },
            [=](cudaStream_t, int k) { return snapValue((*out)[k]); },
            nullptr, false, true});
    }
    {
        auto src = std::make_shared<Handle>();
        auto out = std::make_shared<std::vector<int>>(2);
        cases.push_back({"IsValid",
            [=](cudaStream_t s) { *src = buildGrid<float>(1, s); },
            [=](cudaStream_t s, int k) { (*out)[k] = ntc::isValid(src->deviceGrid<float>(), nanovdb::CheckMode::Full, false, s) ? 1 : 0; },
            [=](cudaStream_t, int k) { return snapValue((*out)[k]); },
            nullptr, false, true});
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

/// @brief The operations that capture today.
const std::vector<std::string> kCapturable = {"Buffer_AllocateFree", "Buffer_ResizeNew", "ResourceRef",
                                              "TempPool_GrowEmpty", "CopyTo_DeviceToDevice",
                                              "CopyTo_HostToDevice", "GridHandle_Adopt",
                                              "BuildVoxelBlockManager_InPlace"};

TEST(TestCudaKnownLists, NameExistingCases)
{
    Cases cases;
    auto find = [&](const char* name) -> const Case* {
        for (const auto& c : cases.cases) if (c.name == name) return &c;
        return nullptr;
    };
    for (const auto& k : kKnownDeferFailures) {
        EXPECT_NE(nullptr, find(k.name)) << "kKnownDeferFailures names no case " << k.name;
        EXPECT_TRUE(k.outcome != DeferOutcome::Same && k.outcome != DeferOutcome::SetupFailed &&
                    k.outcome != DeferOutcome::AfterRunFailed && k.outcome != DeferOutcome::HarnessError)
            << "kKnownDeferFailures lists " << k.name << " with an outcome that is no known defect";
        EXPECT_NE(nullptr, k.what) << "kKnownDeferFailures lists " << k.name << " without the text its output must contain";
    }
    for (const auto& k : kKnownStreamMisuses) {
        EXPECT_NE(nullptr, find(k.name)) << "kKnownStreamMisuses names no case " << k.name;
        EXPECT_GT(k.sites, 0) << "kKnownStreamMisuses lists " << k.name << " with no sites";
    }
    for (const auto& d : kSynchronousByDesign) {
        if (d.name) EXPECT_NE(nullptr, find(d.name)) << "kSynchronousByDesign names no case " << d.name;
    }
    for (const auto& name : kCapturable) {
        const Case* c = find(name.c_str());
        EXPECT_NE(nullptr, c) << "kCapturable names no case " << name;
        if (c) EXPECT_TRUE(bool(c->poison)) << "capturable case " << name << " has no poison";
    }
}

//======================================================================
// Capture
//======================================================================

/// @brief Fills recently freed heap blocks and a stretch of stack below the
///        caller with garbage. A host read of memory that a captured copy has
///        not filled yet is then unlikely to see stale values from the eager
///        run and pass by luck.
__attribute__((noinline)) inline void poisonHostMemory()
{
    std::vector<void*> blocks;
    for (size_t n = 8; n <= 16384; n += 8) {
        for (int i = 0; i < 4; ++i) {
            void* p = std::malloc(n);
            std::memset(p, kPoisonByte, n);
            blocks.push_back(p);
        }
    }
    for (void* p : blocks) std::free(p);
    volatile unsigned char stack[64 * 1024];
    for (size_t i = 0; i < sizeof(stack); ++i) stack[i] = kPoisonByte;
}

struct GraphDeleter { void operator()(cudaGraph_t g) const { cudaGraphDestroy(g); } };
struct GraphExecDeleter { void operator()(cudaGraphExec_t e) const { cudaGraphExecDestroy(e); } };
using GraphPtr     = std::unique_ptr<std::remove_pointer_t<cudaGraph_t>, GraphDeleter>;
using GraphExecPtr = std::unique_ptr<std::remove_pointer_t<cudaGraphExec_t>, GraphExecDeleter>;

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
    const Bytes eager = c.snap(s, 0);

    poisonHostMemory();
    ASSERT_EQ(cudaSuccess, cudaStreamBeginCapture(s, mode));
    try {
        c.run(s, 1);
    } catch (const std::exception& e) {
        cudaGraph_t failed = nullptr;
        cudaStreamEndCapture(s, &failed);
        GraphPtr destroy(failed);
        FAIL() << "exception during capture: " << e.what();
    }
    cudaGraph_t captured = nullptr;
    const cudaError_t ended = cudaStreamEndCapture(s, &captured);
    GraphPtr graph(captured);
    ASSERT_EQ(cudaSuccess, ended);
    size_t nodes = 0;
    EXPECT_EQ(cudaSuccess, cudaGraphGetNodes(graph.get(), nullptr, &nodes));
    cudaGraphExec_t instantiated = nullptr;
    const cudaError_t result = cudaGraphInstantiateWithFlags(&instantiated, graph.get(), cudaGraphInstantiateFlagAutoFreeOnLaunch);
    GraphExecPtr exec(instantiated);
    graph.reset();
    ASSERT_EQ(cudaSuccess, result);
    ASSERT_GT(nodes, 0u) << "the capture recorded no work";

    for (int launch = 1; launch <= 2; ++launch) {
        // Garbage in the result first, so a match proves this launch wrote it.
        // A result in graph-allocated memory exists only after a launch.
        if (!c.resultInGraphMemory || launch > 1) c.poison(s, 1);
        ASSERT_EQ(cudaSuccess, cudaGraphLaunch(exec.get(), s));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(s));
        EXPECT_TRUE(c.snap(s, 1) == eager) << "launch " << launch << " differs from the eager result";
    }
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

/// @brief Written by the child to stderr: when its deferred run starts and
///        ends, then the deferred run's result.
constexpr const char* kDeferredRunStarted = "deferred run started";
constexpr const char* kDeferredRunEnded   = "deferred run ended";
constexpr const char* kResultSame         = "deferred result: same";
constexpr const char* kResultDifferent    = "deferred result: different";
constexpr const char* kResultThrew        = "deferred result: threw";

/// @brief Written by the watchdog, for the phase the child hung in.
constexpr const char* kHungBefore = "watchdog: the child hung before the deferred run\n";
constexpr const char* kHungDuring = "watchdog: the child hung during the deferred run\n";
constexpr const char* kHungAfter  = "watchdog: the child hung after the deferred run\n";

inline const char* toString(DeferOutcome outcome)
{
    switch (outcome) {
    case DeferOutcome::Same:           return "the same result";
    case DeferOutcome::Different:      return "a different result";
    case DeferOutcome::Threw:          return "an exception";
    case DeferOutcome::CudaError:      return "a nonzero exit, normally a CUDA error through cudaCheck";
    case DeferOutcome::Crash:          return "a crash";
    case DeferOutcome::Hang:           return "a hang, ended by the watchdog";
    case DeferOutcome::SetupFailed:    return "a failure before the deferred run";
    case DeferOutcome::AfterRunFailed: return "a failure after the deferred run";
    case DeferOutcome::HarnessError:   return "a harness error";
    }
    return "?";
}

inline std::ostream& operator<<(std::ostream& os, DeferOutcome outcome) { return os << toString(outcome); }

#ifndef NANOVDB_TEST_CTEST_TIMEOUT
#error "NANOVDB_TEST_CTEST_TIMEOUT, the TIMEOUT of nanovdb_cuda_capture_unit_test, must be defined by CMakeLists.txt"
#endif

/// @brief The TIMEOUT of nanovdb_cuda_capture_unit_test, which bounds the
///        whole executable.
constexpr unsigned long kCtestTimeout = NANOVDB_TEST_CTEST_TIMEOUT;
constexpr unsigned      kDefaultDeferTimeout = 60;

constexpr unsigned long knownHangs()
{
    unsigned long n = 0;
    for (const auto& k : kKnownDeferFailures) n += k.outcome == DeferOutcome::Hang ? 1 : 0;
    return n;
}

/// @brief The largest child timeout for which every known hang, which always
///        lasts the whole timeout, plus one more, end before kCtestTimeout.
constexpr unsigned long maxDeferTimeout() { return (kCtestTimeout - 1) / (1 + knownHangs()); }
static_assert(kCtestTimeout > 0, "NANOVDB_TEST_CTEST_TIMEOUT must be positive");
static_assert(kDefaultDeferTimeout <= maxDeferTimeout(),
              "the default child timeout is too long for the known hangs to end within the CTest TIMEOUT");

/// @brief Seconds a deferred-readback child may take, from the value of
///        NANOVDB_TEST_DEFER_TIMEOUT if @c env is not null. Returns 0, with
///        @c error set, for a value that is not a whole number of seconds from
///        1 to maxDeferTimeout().
inline unsigned parseDeferTimeout(const char* env, std::string* error)
{
    if (!env) return kDefaultDeferTimeout;
    errno = 0;
    char* end = nullptr;
    const unsigned long seconds = std::strtoul(env, &end, 10);
    if (!std::isdigit(static_cast<unsigned char>(env[0])) || *end != '\0' || errno == ERANGE || seconds == 0 ||
        seconds > maxDeferTimeout()) {
        *error = "NANOVDB_TEST_DEFER_TIMEOUT=\"" + std::string(env) + "\" is not a number of seconds from 1 to " +
                 std::to_string(maxDeferTimeout()) + ": the " + std::to_string(knownHangs()) +
                 " known hang(s), plus one more, must end within the CTest TIMEOUT of " +
                 std::to_string(kCtestTimeout) + " seconds for the whole run";
        return 0;
    }
    return unsigned(seconds);
}

TEST(TestCudaDeferTimeout, Parse)
{
    std::string error;
    const unsigned long max = maxDeferTimeout();
    EXPECT_LE(kDefaultDeferTimeout, max);
    EXPECT_LT(max * (1 + knownHangs()), kCtestTimeout);
    EXPECT_EQ(kDefaultDeferTimeout, parseDeferTimeout(nullptr, &error));
    EXPECT_EQ(1u, parseDeferTimeout("1", &error));
    EXPECT_EQ(max, parseDeferTimeout(std::to_string(max).c_str(), &error));
    EXPECT_TRUE(error.empty());
    const std::string tooLong = std::to_string(max + 1), ctest = std::to_string(kCtestTimeout);
    for (const char* bad : {"", "0", tooLong.c_str(), ctest.c_str(), "-5", " 5", "5s", "abc", "99999999999999999999999"}) {
        error.clear();
        EXPECT_EQ(0u, parseDeferTimeout(bad, &error)) << bad;
        EXPECT_FALSE(error.empty()) << bad;
    }
}

/// @brief The child's phase, for the watchdog's message.
volatile sig_atomic_t gChildPhase = 0;

extern "C" void onWatchdog(int)
{
    const char* message = gChildPhase == 0 ? kHungBefore : gChildPhase == 1 ? kHungDuring : kHungAfter;
    ssize_t written = write(STDERR_FILENO, message, std::strlen(message));
    (void)written;
    signal(SIGALRM, SIG_DFL);
    raise(SIGALRM);
}

inline void enterPhase(int phase, const char* marker)
{
    gChildPhase = phase;
    if (marker) {
        std::fprintf(stderr, "%s\n", marker);
        std::fflush(stderr);
    }
}

/// @brief The child process: runs a case normally, then again with deferred
///        readbacks, and reports on stderr how the deferred run went. The
///        watchdog covers the whole child and reports the phase it hung in.
[[noreturn]] inline void runDeferredChild(const std::string& name, unsigned timeout)
{
    gChildPhase = 0;
    signal(SIGALRM, onWatchdog);
    alarm(timeout);
    try {
        Stream stream;
        Cases cases;
        Case& c = cases[name];
        const cudaStream_t s = stream.stream;
        c.setup(s);
        NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));
        c.run(s, 0);
        NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));
        const Bytes normal = c.snap(s, 0);

        // The markers delimit the operation itself: a failure of the harness
        // before or after it is not attributed to the operation.
        DeferScope deferring;
        enterPhase(1, kDeferredRunStarted);
        const char* result = kResultThrew;
        try {
            c.run(s, 1);
            result = nullptr;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
        } catch (...) {
        }
        enterPhase(2, kDeferredRunEnded);
        if (!result) {
            // A host result is read as soon as the operation returns, before
            // any synchronization of the harness's own could deliver it.
            Bytes deferred;
            if (c.resultOnHost) deferred = c.snap(s, 1);
            NANOVDB_TEST_CHECK(cudaStreamSynchronize(s)); // delivers what the case left pending
            if (!c.resultOnHost) deferred = c.snap(s, 1);
            result = deferred == normal ? kResultSame : kResultDifferent;
        }
        std::fprintf(stderr, "%s\n", result);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
    }
    std::fflush(nullptr);
    _exit(0);
}

inline bool contains(const std::string& s, const char* text) { return s.find(text) != std::string::npos; }

inline DeferOutcome classify(int status, const std::string& err)
{
    if (contains(err, kHarnessError)) return DeferOutcome::HarnessError;
    if (!contains(err, kDeferredRunStarted)) return DeferOutcome::SetupFailed;
    const bool ended = contains(err, kDeferredRunEnded);
    if (WIFSIGNALED(status)) {
        if (ended) return DeferOutcome::AfterRunFailed;
        return WTERMSIG(status) == SIGALRM ? DeferOutcome::Hang : DeferOutcome::Crash;
    }
    if (WIFEXITED(status) && WEXITSTATUS(status) != 0) return ended ? DeferOutcome::AfterRunFailed : DeferOutcome::CudaError;
    if (contains(err, kResultSame)) return DeferOutcome::Same;
    if (contains(err, kResultDifferent)) return DeferOutcome::Different;
    if (contains(err, kResultThrew)) return DeferOutcome::Threw;
    return DeferOutcome::AfterRunFailed;
}

/// @brief Accepts any child output and keeps it for classify().
class KeepOutput : public ::testing::MatcherInterface<const std::string&>
{
public:
    explicit KeepOutput(std::string* out) : mOut(out) {}
    bool MatchAndExplain(const std::string& s, ::testing::MatchResultListener*) const override
    {
        *mOut = s;
        return true;
    }
    void DescribeTo(std::ostream* os) const override { *os << "any output"; }

private:
    std::string* mOut;
};

/// @brief Every case runs in a child process, because a defect can crash,
///        fault a kernel, exit() through cudaCheck, corrupt the heap, or loop
///        on garbage, which the watchdog ends. The "threadsafe" style
///        re-executes this binary instead of forking a process that holds a
///        CUDA context.
class TestCudaDeferredReadbackDeathTest : public ::testing::TestWithParam<std::string>
{
protected:
    void SetUp() override { GTEST_FLAG_SET(death_test_style, "threadsafe"); }
};

TEST_P(TestCudaDeferredReadbackDeathTest, MatchesNormalRun)
{
    const std::string name = GetParam();
    std::string error;
    const unsigned timeout = parseDeferTimeout(std::getenv("NANOVDB_TEST_DEFER_TIMEOUT"), &error);
    ASSERT_NE(0u, timeout) << error;
    int status = 0;
    std::string err;
    EXPECT_EXIT(runDeferredChild(name, timeout), [&status](int s) { status = s; return true; },
                ::testing::MakeMatcher(new KeepOutput(&err)));
    const DeferOutcome outcome = classify(status, err);
    // The output, with how the child ended, which the known entries match.
    std::string output = err;
    if (WIFSIGNALED(status)) output += "terminated by signal " + std::to_string(WTERMSIG(status)) + "\n";
    else if (WIFEXITED(status)) output += "exited with status " + std::to_string(WEXITSTATUS(status)) + "\n";

    const KnownDeferFailure* known = nullptr;
    for (const auto& k : kKnownDeferFailures) if (name == k.name) known = &k;
    const std::string shown = "\nChild output:\n" + output;
    if (outcome == DeferOutcome::SetupFailed || outcome == DeferOutcome::AfterRunFailed ||
        outcome == DeferOutcome::HarnessError) {
        ADD_FAILURE() << "the test itself failed, with " << outcome << shown;
    } else if (!known) {
        EXPECT_EQ(DeferOutcome::Same, outcome)
            << "deferred readbacks give " << outcome << ": the case uses a device-to-host copy before synchronizing"
            << shown;
    } else if (outcome == DeferOutcome::Same) {
        ADD_FAILURE() << name << " now gives the same result with deferred readbacks, so " << known->issues
                      << " looks fixed: remove its entry from kKnownDeferFailures in " << __FILE__;
    } else {
        const bool what = contains(output, known->what);
        const bool where = !known->where || contains(output, known->where);
        EXPECT_TRUE(known->outcome == outcome && what && where)
            << name << " fails differently with deferred readbacks than its entry in kKnownDeferFailures ("
            << known->issues << ") says: " << outcome << ", where the entry expects " << known->outcome
            << " with \"" << known->what << "\"" << (known->where ? std::string(" from ") + known->where : "")
            << ": update the entry" << shown;
    }
}

INSTANTIATE_TEST_SUITE_P(, TestCudaDeferredReadbackDeathTest, ::testing::ValuesIn(allCaseNames()), CaseName());

//======================================================================
// The interposer
//======================================================================

constexpr size_t kProbeBytes = 16;

/// @brief Device memory of kProbeBytes filled with @c value.
inline DevBuf filled(cudaStream_t s, int value)
{
    DevBuf b(s, kProbeBytes, ncu::noInit);
    NANOVDB_TEST_CHECK(cudaMemsetAsync(b.data(), value, kProbeBytes, s));
    NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));
    return b;
}

inline Bytes bytesOf(std::initializer_list<std::pair<size_t, uint8_t>> runs)
{
    Bytes b;
    for (const auto& r : runs) b.insert(b.end(), r.first, r.second);
    return b;
}

// Some of these tests call the interposer's wrappers by name (memcpySync,
// memsetSync, freeSync, memsetAsync, streamSynchronize), because the wrappers
// are what they test, or to pass a call site of their own.
TEST(TestCudaInterposer, OverlappingCopiesKeepTheirOrder)
{
    Stream stream;
    const cudaStream_t s = stream.stream;
    DevBuf one = filled(s, 1), two = filled(s, 2), sink = filled(s, 0);
    Bytes host(12, 0);
    DeferScope deferring;
    ASSERT_EQ(cudaSuccess, cudaMemcpyAsync(host.data(), one.data(), 8, cudaMemcpyDeviceToHost, s));
    ASSERT_EQ(cudaSuccess, cudaMemcpyAsync(host.data() + 4, two.data(), 8, cudaMemcpyDeviceToHost, s));
    EXPECT_EQ(bytesOf({{12, kPoisonByte}}), host);
    // Reading [8, 12) as a source delivers the newer copy alone, in stream order.
    ASSERT_EQ(cudaSuccess, cudaMemcpyAsync(sink.data(), host.data() + 8, 4, cudaMemcpyHostToDevice, s));
    EXPECT_EQ(bytesOf({{4, kPoisonByte}, {8, 2}}), host);
    // The older copy must not put its bytes over the newer one's.
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(s));
    EXPECT_EQ(bytesOf({{4, 1}, {8, 2}}), host);
}

TEST(TestCudaInterposer, SyncOnAnotherStreamDeliversNothing)
{
    Stream first, second;
    DevBuf one = filled(first.stream, 1);
    Bytes host(kProbeBytes, 0);
    DeferScope deferring;
    ASSERT_EQ(cudaSuccess, cudaMemcpyAsync(host.data(), one.data(), kProbeBytes, cudaMemcpyDeviceToHost, first.stream));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(second.stream));
    EXPECT_EQ(Bytes(kProbeBytes, kPoisonByte), host);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(first.stream));
    EXPECT_EQ(Bytes(kProbeBytes, 1), host);
}

TEST(TestCudaInterposer, EventsDeliverOnlyWhatPrecedesTheirRecord)
{
    Stream first, second;
    DevBuf one = filled(first.stream, 1);
    cudaEvent_t before, after;
    ASSERT_EQ(cudaSuccess, cudaEventCreateWithFlags(&before, cudaEventDisableTiming));
    ASSERT_EQ(cudaSuccess, cudaEventCreateWithFlags(&after, cudaEventDisableTiming));
    Bytes host(kProbeBytes, 0), chained(kProbeBytes, 0);
    {
        DeferScope deferring;
        ASSERT_EQ(cudaSuccess, cudaEventRecord(before, first.stream));
        ASSERT_EQ(cudaSuccess, cudaMemcpyAsync(host.data(), one.data(), kProbeBytes, cudaMemcpyDeviceToHost, first.stream));
        ASSERT_EQ(cudaSuccess, cudaEventSynchronize(before));
        EXPECT_EQ(Bytes(kProbeBytes, kPoisonByte), host);
        ASSERT_EQ(cudaSuccess, cudaEventRecord(after, first.stream));
        ASSERT_EQ(cudaSuccess, cudaEventSynchronize(after));
        EXPECT_EQ(Bytes(kProbeBytes, 1), host);

        // A stream that waits for an event recorded after a copy covers it.
        ASSERT_EQ(cudaSuccess, cudaMemcpyAsync(chained.data(), one.data(), kProbeBytes, cudaMemcpyDeviceToHost, first.stream));
        ASSERT_EQ(cudaSuccess, cudaEventRecord(after, first.stream));
        ASSERT_EQ(cudaSuccess, cudaStreamWaitEvent(second.stream, after, 0));
        EXPECT_EQ(Bytes(kProbeBytes, kPoisonByte), chained);
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(second.stream));
        EXPECT_EQ(Bytes(kProbeBytes, 1), chained);
    }
    cudaEventDestroy(before);
    cudaEventDestroy(after);
}

TEST(TestCudaInterposer, SyncCopyOverPendingDestinationWins)
{
    for (const unsigned flags : {unsigned(cudaStreamDefault), unsigned(cudaStreamNonBlocking)}) {
        Stream stream(flags);
        DevBuf one = filled(stream.stream, 1), two = filled(stream.stream, 2);
        Bytes host(kProbeBytes, 0);
        DeferScope deferring;
        ASSERT_EQ(cudaSuccess, cudaMemcpyAsync(host.data(), one.data(), kProbeBytes, cudaMemcpyDeviceToHost, stream.stream));
        ASSERT_EQ(cudaSuccess, memcpySync(NANOVDB_TEST_SITE, host.data(), two.data(), kProbeBytes, cudaMemcpyDeviceToHost));
        EXPECT_EQ(Bytes(kProbeBytes, 2), host) << "flags " << flags;
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.stream));
        EXPECT_EQ(Bytes(kProbeBytes, 2), host) << "flags " << flags;
    }
}

TEST(TestCudaInterposer, SyncMemsetDeliversNothing)
{
    Stream stream;
    DevBuf one = filled(stream.stream, 1), other = filled(stream.stream, 0);
    Bytes host(kProbeBytes, 0);
    DeferScope deferring;
    ASSERT_EQ(cudaSuccess, cudaMemcpyAsync(host.data(), one.data(), kProbeBytes, cudaMemcpyDeviceToHost, stream.stream));
    ASSERT_EQ(cudaSuccess, memsetSync(NANOVDB_TEST_SITE, other.data(), 0, kProbeBytes));
    EXPECT_EQ(Bytes(kProbeBytes, kPoisonByte), host);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.stream));
    EXPECT_EQ(Bytes(kProbeBytes, 1), host);
}

TEST(TestCudaInterposer, FailedCallsChangeNothing)
{
    Stream stream;
    DevBuf one = filled(stream.stream, 1);
    Bytes host(kProbeBytes, 0);
    DeferScope deferring;
    ASSERT_EQ(cudaSuccess, cudaMemcpyAsync(host.data(), one.data(), kProbeBytes, cudaMemcpyDeviceToHost, stream.stream));
    EXPECT_NE(cudaSuccess, cudaMemcpyAsync(host.data(), one.data(), kProbeBytes, cudaMemcpyKind(-1), stream.stream));
    EXPECT_NE(cudaSuccess, cudaGetLastError());
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.stream));
    EXPECT_EQ(Bytes(kProbeBytes, 1), host);
}

TEST(TestCudaInterposer, FreesDeliverNothing)
{
    Stream stream;
    DevBuf one = filled(stream.stream, 1);
    Bytes host(kProbeBytes, 0);
    auto pinned = std::make_unique<PinBuf>(kProbeBytes, ncu::noInit);
    DeferScope deferring;
    ASSERT_EQ(cudaSuccess, cudaMemcpyAsync(host.data(), one.data(), kProbeBytes, cudaMemcpyDeviceToHost, stream.stream));
    ASSERT_EQ(cudaSuccess, cudaMemcpyAsync(pinned->data(), one.data(), kProbeBytes, cudaMemcpyDeviceToHost, stream.stream));
    // cudaFree and cudaFreeHost are not documented to synchronize; freeing
    // the pinned block drops the copy into it instead of delivering it later.
    ASSERT_EQ(cudaSuccess, freeSync(NANOVDB_TEST_SITE, nullptr));
    pinned.reset();
    EXPECT_EQ(Bytes(kProbeBytes, kPoisonByte), host);
    EXPECT_EQ(1u, interposer().deferred.size());
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.stream));
    EXPECT_EQ(Bytes(kProbeBytes, 1), host);
}

// The CUDA 12 and 13 documentation says a synchronous cudaMemset synchronizes
// the host only for pinned host memory, so one of managed memory delivers
// nothing.
TEST(TestCudaInterposer, SyncMemsetOfManagedMemoryDeliversNothing)
{
    Stream stream;
    DevBuf one = filled(stream.stream, 1);
    ncu::Buffer<std::byte, ncu::ManagedResource> managed(kProbeBytes, ncu::noInit);
    Bytes host(kProbeBytes, 0);
    DeferScope deferring;
    ASSERT_EQ(cudaSuccess, cudaMemcpyAsync(host.data(), one.data(), kProbeBytes, cudaMemcpyDeviceToHost, stream.stream));
    ASSERT_EQ(cudaSuccess, memsetSync(NANOVDB_TEST_SITE, managed.data(), 0, kProbeBytes));
    EXPECT_EQ(Bytes(kProbeBytes, kPoisonByte), host);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.stream));
    EXPECT_EQ(Bytes(kProbeBytes, 1), host);
}

TEST(TestCudaInterposer, PinnedReadbacksAreDeferred)
{
    Stream stream;
    DevBuf one = filled(stream.stream, 1);
    PinBuf pinned(kProbeBytes, ncu::noInit);
    std::memset(pinned.data(), 0, kProbeBytes);
    DeferScope deferring;
    ASSERT_EQ(cudaSuccess, cudaMemcpyAsync(pinned.data(), one.data(), kProbeBytes, cudaMemcpyDefault, stream.stream));
    EXPECT_EQ(Bytes(kProbeBytes, kPoisonByte), hostBytes(pinned.data(), kProbeBytes));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.stream));
    EXPECT_EQ(Bytes(kProbeBytes, 1), hostBytes(pinned.data(), kProbeBytes));
}

__global__ void emptyKernel() {}

TEST(TestCudaInterposer, PendingErrorSurvivesInterception)
{
    Stream stream;
    DevBuf one = filled(stream.stream, 1);
    Bytes host(kProbeBytes, 0);
    int device = 0;
    ASSERT_EQ(cudaSuccess, cudaGetDevice(&device));
    // A non-sticky error, pending until cudaGetLastError reads it.
    ASSERT_EQ(cudaErrorInvalidDevice, cudaSetDevice(-1));
    {
        DeferScope deferring;
        // cudaMemcpyDefault would make the interposer query the pointers,
        // which it must skip while an error is pending.
        EXPECT_EQ(cudaSuccess, cudaMemcpyAsync(host.data(), one.data(), kProbeBytes, cudaMemcpyDefault, stream.stream));
        EXPECT_EQ(cudaErrorInvalidDevice, cudaPeekAtLastError());
        EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream.stream));
        EXPECT_EQ(cudaErrorInvalidDevice, cudaPeekAtLastError());
    }
    {
        AuditScope auditing(stream.stream);
        // A launch on another stream would make the interposer query the
        // kernel's name, which it must skip while an error is pending.
        emptyKernel<<<1, 1, 0, cudaStreamLegacy>>>();
        EXPECT_EQ(cudaErrorInvalidDevice, cudaPeekAtLastError());
    }
    EXPECT_EQ(cudaErrorInvalidDevice, cudaGetLastError());
    EXPECT_EQ(cudaSuccess, cudaDeviceSynchronize());
    EXPECT_EQ(Bytes(kProbeBytes, 1), host);
    EXPECT_EQ(cudaSuccess, cudaGetDevice(&device));
}

TEST(TestCudaInterposer, AuditFlagsEveryOtherStream)
{
    Stream caller, other;
    DevBuf buf = filled(caller.stream, 0);
    // A library file, since the tests' own calls are not recorded.
    auto site = [](int line) { return Site{"include/nanovdb/tools/cuda/Fake.cuh", line, "fake", "void fake()"}; };
    StreamUses uses;
    {
        AuditScope auditing(caller.stream);
        ASSERT_EQ(cudaSuccess, memsetAsync(site(1), buf.data(), 0, kProbeBytes, caller.stream));
        ASSERT_EQ(cudaSuccess, memsetAsync(site(2), buf.data(), 0, kProbeBytes, cudaStreamPerThread));
        ASSERT_EQ(cudaSuccess, memsetAsync(site(3), buf.data(), 0, kProbeBytes, other.stream));
        ASSERT_EQ(cudaSuccess, memsetAsync(site(4), buf.data(), 0, kProbeBytes, nullptr));
        ASSERT_EQ(cudaSuccess, streamSynchronize(site(5), cudaStreamLegacy));
        ASSERT_EQ(cudaSuccess, streamSynchronize(site(6), caller.stream));
        uses = interposer().uses;
    }
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
    const StreamUses expected = {
        {UseKey("tools/cuda/Fake.cuh", "fake", "cudaMemsetAsync", kPerThreadStream), {{2, {"void fake()"}}}},
        {UseKey("tools/cuda/Fake.cuh", "fake", "cudaMemsetAsync", kOtherStream), {{3, {"void fake()"}}}},
        {UseKey("tools/cuda/Fake.cuh", "fake", "cudaMemsetAsync", kLegacyStream), {{4, {"void fake()"}}}},
        {UseKey("tools/cuda/Fake.cuh", "fake", "cudaStreamSynchronize", kLegacyStream), {{5, {"void fake()"}}}},
    };
    EXPECT_TRUE(expected == uses);

    // A synchronous call is on the legacy default stream, so a caller that
    // passes that stream sees no use.
    {
        AuditScope auditing(cudaStreamLegacy);
        ASSERT_EQ(cudaSuccess, memsetSync(site(7), buf.data(), 0, kProbeBytes));
        ASSERT_EQ(cudaSuccess, memsetAsync(site(8), buf.data(), 0, kProbeBytes, nullptr));
        uses = interposer().uses;
    }
    EXPECT_TRUE(uses.empty());
}

// Without this, a toolkit whose launches bypass the shim would let kernel
// launches on other streams pass unseen.
TEST(TestCudaLaunchShim, SeesKernelLaunches)
{
    Stream caller, other;
    StreamUses uses;
    int launches = 0;
    {
        AuditScope auditing(caller.stream);
        emptyKernel<<<1, 1, 0, caller.stream>>>();
        emptyKernel<<<1, 1>>>();
        emptyKernel<<<1, 1, 0, cudaStreamPerThread>>>();
        emptyKernel<<<1, 1, 0, other.stream>>>();
        uses = interposer().uses;
        launches = interposer().launches;
    }
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
    EXPECT_EQ(4, launches);
    std::set<std::string> streams;
    for (const auto& u : uses) {
        EXPECT_EQ("kernel", std::get<0>(u.first));
        streams.insert(std::get<3>(u.first));
    }
    EXPECT_EQ(std::set<std::string>({kLegacyStream, kPerThreadStream, kOtherStream}), streams);
}

//======================================================================
// Stream use
//======================================================================

/// @brief Runs a case on a created stream and returns its uses of other
///        streams, without the synchronous calls that are the design. A first
///        run is not audited, so one-time initialization is left out.
inline StreamUses auditStreamUse(Case& c, cudaStream_t s)
{
    c.setup(s);
    NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));
    c.run(s, 0);
    NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));
    StreamUses uses;
    {
        AuditScope auditing(s);
        c.run(s, 1);
        uses = interposer().uses;
    }
    NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));
    for (const auto& d : kSynchronousByDesign) {
        if (d.name && c.name != d.name) continue;
        const auto it = uses.find(UseKey(d.file, d.function, d.call, kLegacyStream));
        if (it == uses.end()) continue;
        for (auto line = it->second.begin(); line != it->second.end();) {
            auto& signatures = line->second;
            for (auto sig = signatures.begin(); sig != signatures.end();) {
                sig = contains(*sig, d.signature) ? signatures.erase(sig) : std::next(sig);
            }
            line = signatures.empty() ? it->second.erase(line) : std::next(line);
        }
        if (it->second.empty()) uses.erase(it);
    }
    return uses;
}

inline std::string describe(const UseKey& key)
{
    return std::get<2>(key) + " on " + std::get<3>(key) + " in " + std::get<1>(key) + " in " + std::get<0>(key);
}

class TestCudaStreamUse : public ::testing::TestWithParam<std::string> {};

TEST_P(TestCudaStreamUse, OnlyTheCallerStream)
{
    const std::string name = GetParam();
    Stream stream;
    Cases cases;
    StreamUses uses = auditStreamUse(cases[name], stream.stream);
    for (const auto& k : kKnownStreamMisuses) {
        if (name != k.name) continue;
        const UseKey key(k.file, k.function, k.call, k.stream);
        const auto it = uses.find(key);
        const int sites = it == uses.end() ? 0 : int(it->second.size());
        if (sites == 0) {
            ADD_FAILURE() << describe(key) << " is gone, so " << k.issue
                          << " looks fixed: remove its entry from kKnownStreamMisuses in " << __FILE__;
        } else if (sites != k.sites) {
            ADD_FAILURE() << describe(key) << " has " << sites << " sites, not " << k.sites
                          << " as its entry in kKnownStreamMisuses (" << k.issue << ") says: update the entry";
        }
        if (it != uses.end()) uses.erase(it);
    }
    for (const auto& u : uses) {
        std::string lines;
        for (const auto& line : u.second) {
            lines += (lines.empty() ? " at lines " : ", ") + std::to_string(line.first);
            for (const auto& sig : line.second) lines += " [" + sig + "]";
        }
        ADD_FAILURE() << describe(u.first) << lines;
    }
}

INSTANTIATE_TEST_SUITE_P(, TestCudaStreamUse, ::testing::ValuesIn(allCaseNames()), CaseName());

} // namespace nanovdb_test
