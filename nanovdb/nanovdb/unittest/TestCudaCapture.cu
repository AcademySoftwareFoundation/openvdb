// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

/// @file TestCudaCapture.cu
///
/// @brief Tests of CUDA graph capture and stream use in the NanoVDB GPU API.
///
///        - TestCudaCapture: operations that capture today are captured on a
///          created stream, instantiated, launched twice, and give the eager
///          result each time.
///        - TestCudaDeferredReadbackDeathTest: device-to-host copies into
///          pageable memory are made truly asynchronous, so a tool that uses
///          such a copy before synchronizing gives a different result than a
///          normal run, or fails. Each case runs in a child process.
///        - TestCudaStream0: a tool run on a created stream does nothing on
///          the legacy default stream, kernel launches and synchronous calls
///          included.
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

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <ostream>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "CudaInterposer.h"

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
    Same,        // the result matches the normal run
    Different,   // the result differs
    Threw,       // the deferred run threw
    CudaError,   // the process exited nonzero, normally through cudaCheck
    Crash,       // the process died of a signal
    Hang,        // the alarm ended the deferred run
    SetupFailed, // the process ended before the deferred run started
    HarnessError // the staging buffer ran out
};

/// @brief Cases that fail when readbacks are deferred, with how they fail.
///        Some need fixes from two issues before they pass.
struct KnownDeferFailure { const char* name; DeferOutcome outcome; const char* issues; };
const KnownDeferFailure kKnownDeferFailures[] = {
    {"VoxelsToGrid",    DeferOutcome::CudaError, "#2458"},
    {"PointsToGrid",    DeferOutcome::CudaError, "#2458"},
    {"MeshToGrid",      DeferOutcome::Crash,     "#2457"},
    {"DilateGrid",      DeferOutcome::Crash,     "#2457"},
    {"CoarsenGrid",     DeferOutcome::Hang,      "#2457"},
    {"RefineGrid",      DeferOutcome::Crash,     "#2457"},
    {"PruneGrid",       DeferOutcome::Crash,     "#2457"},
    {"MergeGrids",      DeferOutcome::Crash,     "#2457"},
    {"IndexToGrid",     DeferOutcome::CudaError, "#2459 and #2456"},
    {"AddBlindData",    DeferOutcome::Threw,     "#2459"},
    {"SignedFloodFill", DeferOutcome::CudaError, "#2459 and #2456"},
    {"UpdateGridStats", DeferOutcome::CudaError, "#2459"},
    {"UpdateChecksum",  DeferOutcome::CudaError, "#2456"},
    {"EvalChecksum",    DeferOutcome::CudaError, "#2456"},
    {"IsValid",         DeferOutcome::Different, "#2456"},
};

/// @brief Legacy-stream uses by a case run on a created stream: the call, in
///        a function of a file relative to the nanovdb include root, and how
///        many call sites it has there. A new site in the same function
///        changes the count and fails the test.
struct KnownStream0Use { const char* name; const char* file; const char* function; const char* call; int sites; const char* issue; };
const KnownStream0Use kKnownStream0Uses[] = {
    {"MeshToGrid",      "util/cuda/DeviceGridTraits.cuh",  "getTreeData",         "cudaMemcpy",      1, "#2460"},
    {"MeshToGrid",      "tools/cuda/MeshToGrid.cuh",       "buildRasterizedRoot", "cudaMemcpy",      1, "#2464"},
    {"DilateGrid",      "util/cuda/DeviceGridTraits.cuh",  "getTreeData",         "cudaMemcpy",      1, "#2460"},
    {"CoarsenGrid",     "util/cuda/DeviceGridTraits.cuh",  "getTreeData",         "cudaMemcpy",      1, "#2460"},
    {"RefineGrid",      "util/cuda/DeviceGridTraits.cuh",  "getTreeData",         "cudaMemcpy",      1, "#2460"},
    {"PruneGrid",       "util/cuda/DeviceGridTraits.cuh",  "getTreeData",         "cudaMemcpy",      1, "#2460"},
    {"MergeGrids",      "util/cuda/DeviceGridTraits.cuh",  "getTreeData",         "cudaMemcpy",      1, "#2460"},
    {"SignedFloodFill", "util/cuda/Timer.h",               "Timer",               "cudaEventRecord", 1, "#2459"},
    {"SignedFloodFill", "tools/cuda/SignedFloodFill.cuh",  "processRoot",         "cudaMemcpy",      3, "#2464"},
    {"IsValid",         "util/cuda/Util.h",                "mallocAsync",         "cudaMallocAsync", 1, "#2456"},
    {"IsValid",         "util/cuda/Util.h",                "freeAsync",           "cudaFreeAsync",   1, "#2456"},
    {"IsValid",         "tools/cuda/GridChecksum.cuh",     "validateChecksum",    "cudaMemcpyAsync", 1, "#2456"},
};

/// @brief Synchronous calls that are the design, not a defect: the
///        synchronous resource tier, which a caller chooses explicitly, and
///        the Buffer paths over a synchronous resource. They are excluded by
///        site from every case.
struct SynchronousByDesign { const char* file; const char* function; const char* call; };
const SynchronousByDesign kSynchronousByDesign[] = {
    {"cuda/DeviceResource.h", "allocate",    "cudaMalloc"}, // MallocResource
    {"cuda/DeviceResource.h", "deallocate",  "cudaFree"},   // MallocResource
    {"cuda/ManagedResource.h", "deallocate", "cudaFree"},
    {"cuda/Buffer.h",         "copy",        "cudaMemcpy"}, // over a synchronous resource
    {"cuda/Buffer.h",         "resize",      "cudaMemcpy"}, // over a synchronous resource
    {"util/cuda/Util.h",      "mallocAsync", "cudaMalloc"}, // NANOVDB_USE_SYNC_CUDA_MALLOC
    {"util/cuda/Util.h",      "freeAsync",   "cudaFree"},   // NANOVDB_USE_SYNC_CUDA_MALLOC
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
    std::function<void(int)>               poison = nullptr; // fills a result with garbage; capture cases only
    bool                                   resultInGraphMemory = false; // allocated by the run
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
    void   poison(int k) const { NANOVDB_TEST_CHECK(cudaMemset(slot[k]->ptr, 0xA5, slot[k]->bytes)); }
};

/// @brief A case whose result is a device grid handle.
inline Case handleCase(std::string name, std::function<void(cudaStream_t)> setup,
                       std::function<Handle(cudaStream_t)> make)
{
    auto out = std::make_shared<std::vector<Handle>>(2);
    return {std::move(name), std::move(setup),
            [=](cudaStream_t s, int k) { (*out)[k] = make(s); },
            [=](int k) { return snapHandle((*out)[k]); },
            [=](int k) {
                Handle& h = (*out)[k];
                if (h.bufferSize()) NANOVDB_TEST_CHECK(cudaMemset(h.buffer().data(), 0xA5, h.bufferSize()));
            },
            true};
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
            [=](int k) { return out->snap(k); },
            [=](int k) { out->poison(k); }};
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
            [=](int k) { return out->snap(k); },
            [=](int k) { out->poison(k); }});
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
            [=](int k) { return out->snap(k); },
            [=](int k) { out->poison(k); }});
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

TEST(TestCudaKnownLists, NameExistingCases)
{
    const std::vector<std::string> names = allCaseNames();
    auto exists = [&](const char* name) { return std::find(names.begin(), names.end(), name) != names.end(); };
    for (const auto& k : kKnownDeferFailures) EXPECT_TRUE(exists(k.name)) << "kKnownDeferFailures names no case " << k.name;
    for (const auto& k : kKnownStream0Uses) EXPECT_TRUE(exists(k.name)) << "kKnownStream0Uses names no case " << k.name;
}

//======================================================================
// Capture
//======================================================================

/// @brief The operations that capture today.
const std::vector<std::string> kCapturable = {"Buffer_AllocateFree", "Buffer_ResizeNew", "ResourceRef",
                                              "TempPool_GrowEmpty", "CopyTo_DeviceToDevice",
                                              "CopyTo_HostToDevice", "GridHandle_Adopt"};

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
            std::memset(p, 0xA5, n);
            blocks.push_back(p);
        }
    }
    for (void* p : blocks) std::free(p);
    volatile unsigned char stack[64 * 1024];
    for (size_t i = 0; i < sizeof(stack); ++i) stack[i] = 0xA5;
}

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

    poisonHostMemory();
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
    size_t nodes = 0;
    EXPECT_EQ(cudaSuccess, cudaGraphGetNodes(graph, nullptr, &nodes));
    cudaGraphExec_t exec = nullptr;
    const cudaError_t instantiated = cudaGraphInstantiateWithFlags(&exec, graph, cudaGraphInstantiateFlagAutoFreeOnLaunch);
    cudaGraphDestroy(graph);
    ASSERT_EQ(cudaSuccess, instantiated);
    ASSERT_GT(nodes, 0u) << "the capture recorded no work";

    for (int launch = 1; launch <= 2; ++launch) {
        // Garbage in the result first, so a match proves this launch wrote it.
        // A result in graph-allocated memory exists only after a launch.
        if (!c.resultInGraphMemory || launch > 1) c.poison(1);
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

/// @brief Written by the child to stderr when its normal run has finished and
///        its deferred run starts, then the deferred run's result.
constexpr const char* kDeferredRunStarted = "deferred run started";
constexpr const char* kResultSame         = "deferred result: same";
constexpr const char* kResultDifferent    = "deferred result: different";
constexpr const char* kResultThrew        = "deferred result: threw";

inline const char* toString(DeferOutcome outcome)
{
    switch (outcome) {
    case DeferOutcome::Same:         return "the same result";
    case DeferOutcome::Different:    return "a different result";
    case DeferOutcome::Threw:        return "an exception";
    case DeferOutcome::CudaError:    return "a nonzero exit, normally a CUDA error through cudaCheck";
    case DeferOutcome::Crash:        return "a crash";
    case DeferOutcome::Hang:         return "a hang, ended by the alarm";
    case DeferOutcome::SetupFailed:  return "a failure before the deferred run";
    case DeferOutcome::HarnessError: return "an exhausted staging buffer";
    }
    return "?";
}

inline std::ostream& operator<<(std::ostream& os, DeferOutcome outcome) { return os << toString(outcome); }

/// @brief Seconds the deferred run may take before the alarm ends it, from
///        NANOVDB_TEST_DEFER_TIMEOUT if set.
inline unsigned deferTimeout()
{
    const char* env = std::getenv("NANOVDB_TEST_DEFER_TIMEOUT");
    const int seconds = env ? std::atoi(env) : 0;
    return seconds > 0 ? unsigned(seconds) : 60u;
}

/// @brief The child process: runs a case normally, then again with deferred
///        readbacks, and reports on stderr how the deferred run went.
[[noreturn]] inline void runDeferredChild(const std::string& name)
{
    try {
        Stream stream;
        Cases cases;
        Case& c = cases[name];
        const cudaStream_t s = stream.stream;
        c.setup(s);
        NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));
        c.run(s, 0);
        NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));
        const Bytes normal = c.snap(0);

        std::fprintf(stderr, "%s\n", kDeferredRunStarted);
        std::fflush(stderr);
        alarm(deferTimeout());
        const char* result = kResultThrew;
        try {
            DeferScope deferring;
            c.run(s, 1);
            NANOVDB_TEST_CHECK(cudaStreamSynchronize(s)); // delivers what the case left pending
            result = nullptr;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
        } catch (...) {
        }
        alarm(0);
        if (!result) result = c.snap(1) == normal ? kResultSame : kResultDifferent;
        std::fprintf(stderr, "%s\n", result);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
    }
    std::fflush(nullptr);
    _exit(0);
}

inline DeferOutcome classify(int status, const std::string& err)
{
    if (err.find(kStagingExhausted) != std::string::npos) return DeferOutcome::HarnessError;
    if (err.find(kDeferredRunStarted) == std::string::npos) return DeferOutcome::SetupFailed;
    if (WIFSIGNALED(status)) return WTERMSIG(status) == SIGALRM ? DeferOutcome::Hang : DeferOutcome::Crash;
    if (WIFEXITED(status) && WEXITSTATUS(status) != 0) return DeferOutcome::CudaError;
    if (err.find(kResultSame) != std::string::npos) return DeferOutcome::Same;
    if (err.find(kResultDifferent) != std::string::npos) return DeferOutcome::Different;
    if (err.find(kResultThrew) != std::string::npos) return DeferOutcome::Threw;
    return DeferOutcome::SetupFailed;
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
///        on garbage, which the alarm ends. The "threadsafe" style re-executes
///        this binary instead of forking a process that holds a CUDA context.
class TestCudaDeferredReadbackDeathTest : public ::testing::TestWithParam<std::string>
{
protected:
    void SetUp() override { GTEST_FLAG_SET(death_test_style, "threadsafe"); }
};

TEST_P(TestCudaDeferredReadbackDeathTest, MatchesNormalRun)
{
    const std::string name = GetParam();
    int status = 0;
    std::string err;
    EXPECT_EXIT(runDeferredChild(name), [&status](int s) { status = s; return true; },
                ::testing::MakeMatcher(new KeepOutput(&err)));
    const DeferOutcome outcome = classify(status, err);

    const KnownDeferFailure* known = nullptr;
    for (const auto& k : kKnownDeferFailures) if (name == k.name) known = &k;
    const std::string output = "\nChild output:\n" + err;
    if (outcome == DeferOutcome::SetupFailed || outcome == DeferOutcome::HarnessError) {
        ADD_FAILURE() << "the test itself failed, with " << outcome << output;
    } else if (!known) {
        EXPECT_EQ(DeferOutcome::Same, outcome)
            << "deferred readbacks give " << outcome << ": the case uses a device-to-host copy before synchronizing"
            << output;
    } else if (outcome == DeferOutcome::Same) {
        ADD_FAILURE() << name << " now gives the same result with deferred readbacks, so " << known->issues
                      << " looks fixed: remove its entry from kKnownDeferFailures in " << __FILE__;
    } else {
        EXPECT_EQ(known->outcome, outcome)
            << name << " fails differently with deferred readbacks than its entry in kKnownDeferFailures ("
            << known->issues << ") says: update the entry" << output;
    }
}

INSTANTIATE_TEST_SUITE_P(, TestCudaDeferredReadbackDeathTest, ::testing::ValuesIn(allCaseNames()), CaseName());

//======================================================================
// Legacy default stream
//======================================================================

/// @brief Runs a case on a created stream and returns its uses of the legacy
///        default stream, without the synchronous calls that are the design.
///        A first run is not audited, so one-time initialization is left out.
inline LegacyUses auditLegacyStream(Case& c, cudaStream_t s)
{
    c.setup(s);
    NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));
    c.run(s, 0);
    NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));
    LegacyUses uses;
    {
        AuditScope auditing;
        c.run(s, 1);
        uses = interposer().legacy;
    }
    NANOVDB_TEST_CHECK(cudaStreamSynchronize(s));
    for (const auto& d : kSynchronousByDesign) uses.erase(SiteKey(d.file, d.function, d.call));
    return uses;
}

__global__ void emptyKernel() {}

// Without this, a toolkit whose launches bypass the shim would let kernel
// launches on stream 0 pass unseen.
TEST(TestCudaLaunchShim, SeesKernelLaunches)
{
    Stream stream;
    LegacyUses uses;
    int launches = 0;
    {
        AuditScope auditing;
        emptyKernel<<<1, 1, 0, stream.stream>>>();
        emptyKernel<<<1, 1>>>();
        uses = interposer().legacy;
        launches = interposer().launches;
    }
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
    EXPECT_EQ(2, launches);
    ASSERT_EQ(1u, uses.size());
    EXPECT_EQ("kernel", std::get<0>(uses.begin()->first));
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
        const auto it = uses.find(SiteKey(k.file, k.function, k.call));
        const int sites = it == uses.end() ? 0 : int(it->second.size());
        if (sites == 0) {
            ADD_FAILURE() << k.call << " in " << k.function << " in " << k.file
                          << " no longer uses the legacy default stream, so " << k.issue
                          << " looks fixed: remove its entry from kKnownStream0Uses in " << __FILE__;
        } else if (sites != k.sites) {
            ADD_FAILURE() << k.call << " in " << k.function << " in " << k.file << " uses the legacy default stream at "
                          << sites << " sites, not " << k.sites << " as its entry in kKnownStream0Uses (" << k.issue
                          << ") says: update the entry";
        }
        if (it != uses.end()) uses.erase(it);
    }
    for (const auto& u : uses) {
        std::string lines;
        for (const int line : u.second) lines += (lines.empty() ? ":" : ",") + std::to_string(line);
        ADD_FAILURE() << std::get<2>(u.first) << " on the legacy default stream in " << std::get<1>(u.first)
                      << " at " << std::get<0>(u.first) << lines;
    }
}

INSTANTIATE_TEST_SUITE_P(, TestCudaStream0, ::testing::ValuesIn(allCaseNames()), CaseName());

} // namespace nanovdb_test
