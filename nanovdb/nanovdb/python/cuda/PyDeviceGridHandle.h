// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_CUDA_PYDEVICEGRIDHANDLE_HAS_BEEN_INCLUDED
#define NANOVDB_CUDA_PYDEVICEGRIDHANDLE_HAS_BEEN_INCLUDED

#ifdef NANOVDB_USE_CUDA

#include <nanovdb/GridHandle.h>
#include <nanovdb/HostBuffer.h>
#include <nanovdb/cuda/Buffer.h>
#include <nanovdb/cuda/DeviceResource.h>
#include <nanovdb/cuda/HandleStorage.h> // for cuda::copyTo

#include "PyCudaUtil.h"
#include "PyStream.h"
#include "../PyDeviceGrid.h"

#include <cuda_runtime_api.h>

#include <atomic> // for std::atomic
#include <cstddef> // for std::byte, size_t
#include <cstdint> // for int8_t, uint32_t, uint64_t
#include <memory> // for std::shared_ptr, std::make_shared, std::unique_ptr, std::make_unique
#include <optional> // for std::optional
#include <stdexcept> // for std::invalid_argument, std::out_of_range, std::runtime_error
#include <string>
#include <utility> // for std::move, std::swap
#include <vector> // for std::vector

namespace pynanovdb {

/// @brief Reads and checks the grid headers of the grid chain at @a data, a
///        device array of @a bytes, on @a stream, waiting for the reads.
///        Defined in PyDeviceGridHandle.cu, which can launch the parse kernel.
/// @return the offset, size and type of each grid
/// @throw std::invalid_argument naming @a caller if the array does not start
///        with a valid grid chain that fits in it
std::vector<nanovdb::GridHandleMetaData> parseDeviceGridChain(const void* data, size_t bytes, cudaStream_t stream,
                                                              const std::string& caller);

/// @brief The device side of a DeviceGridHandle: its grids in device memory,
///        either owned or a view of a caller's device array, the topology
///        counts of each grid, and the streams whose work has used it. The
///        handle shares it with the device grids, their leaf views and the
///        DLPack exports taken from it, so they keep it alive after the handle
///        is reset or replaced.
///        Owned grids are freed on the legacy default stream once the work the
///        bindings queued on them, tools and transfers, is done. Consumers of
///        the exports keep them alive until their own work on them is done.
/// @note A view does not own its array: the Python handle that made it keeps
///       the array alive, and the device grids and exports keep that handle alive.
class DeviceStorage
{
public:
    using DeviceBufferT = nanovdb::cuda::Buffer<std::byte, nanovdb::cuda::DeviceResource>;
    using ViewT = nanovdb::cuda::BufferView<std::byte>;

    /// @brief Owns @a grids, with @a counts for each, and frees them on
    ///        @a device's legacy default stream after every recorded use.
    DeviceStorage(nanovdb::GridHandle<DeviceBufferT>&& grids, int device, std::vector<GridCounts> counts)
        : mGrids(std::move(grids))
        , mDevice(device)
    {
        if (counts.size() != mGrids.gridCount())
            throw std::invalid_argument("DeviceStorage: needs the counts of each grid");
        mGrids.buffer().set_stream(cudaStream_t(0));
        this->setCounts(std::move(counts));
    }

    /// @brief Views a caller's device array on @a device, with @a counts for
    ///        each of its grids.
    DeviceStorage(ViewT view, int device, std::vector<GridCounts> counts)
        : mView(view)
        , mDevice(device)
    {
        this->setCounts(std::move(counts));
    }

    DeviceStorage(const DeviceStorage&) = delete;
    DeviceStorage& operator=(const DeviceStorage&) = delete;

    /// @brief Frees owned grids after the work that used them, with the device current.
    ~DeviceStorage()
    {
        onDevice(mDevice, [this] {
            mUses.waitOnLegacyStream();
            mGrids.reset();
        });
    }

    int  device() const { return mDevice; }
    bool isView() const { return mView.data() != nullptr; }

    void*       data() { return this->isView() ? static_cast<void*>(mView.data()) : mGrids.deviceData(); }
    const void* data() const { return this->isView() ? static_cast<const void*>(mView.data()) : mGrids.deviceData(); }

    /// @brief The owned grids; empty for a view.
    nanovdb::GridHandle<DeviceBufferT>&       grids() { return mGrids; }
    const nanovdb::GridHandle<DeviceBufferT>& grids() const { return mGrids; }

    /// @brief The topology counts of grid @a n.
    const GridCounts& counts(uint32_t n) const { return mCounts[n]; }

    /// @brief Whether grid @a n has leaves with no active voxel, once a tool has checked.
    std::optional<bool> emptyLeaves(uint32_t n) const
    {
        const int8_t known = mEmptyLeaves[n].load(std::memory_order_relaxed);
        return known < 0 ? std::nullopt : std::optional<bool>(known != 0);
    }
    void setEmptyLeaves(uint32_t n, bool empty) { mEmptyLeaves[n].store(empty ? 1 : 0, std::memory_order_relaxed); }

    /// @brief Records that the work queued so far on @a stream uses the owned
    ///        grids, so that they are freed only after it.
    void recordUse(cudaStream_t stream, const std::string& caller)
    {
        if (!this->isView()) mUses.record(stream, caller);
    }
    void recordUseNoexcept(cudaStream_t stream, const char* caller) noexcept
    {
        if (!this->isView()) mUses.recordNoexcept(stream, caller);
    }

private:
    void setCounts(std::vector<GridCounts> counts)
    {
        mCounts = std::move(counts);
        mEmptyLeaves = std::make_unique<std::atomic<int8_t>[]>(mCounts.size());
        for (size_t n = 0; n < mCounts.size(); ++n) mEmptyLeaves[n].store(-1, std::memory_order_relaxed);
    }

    nanovdb::GridHandle<DeviceBufferT> mGrids;
    ViewT                              mView;
    int                                mDevice = -1;
    std::vector<GridCounts>            mCounts;
    // Per grid: -1 until a tool checks for leaves with no active voxel, then 0 or 1.
    std::unique_ptr<std::atomic<int8_t>[]> mEmptyLeaves;
    StreamUses                             mUses;
};

/// @brief For the duration of a tools.cuda call on device grids: makes the
///        first grid's device current, and when the call ends records that
///        the work it queued on its stream uses each grid's storage.
class DeviceGridScope
{
public:
    DeviceGridScope(const DeviceGridBase& grid, const std::string& caller)
        : mGuard(grid.device, caller)
        , mCaller(caller)
        , mDevice(grid.device)
    {
        this->add(grid);
    }
    DeviceGridScope(const DeviceGridScope&) = delete;
    DeviceGridScope& operator=(const DeviceGridScope&) = delete;
    ~DeviceGridScope()
    {
        if (!mStream) return;
        for (const auto& storage : mStorages) storage->recordUseNoexcept(*mStream, mCaller.c_str());
    }

    /// @brief Adds another grid the call uses.
    void add(const DeviceGridBase& grid)
    {
        NANOVDB_ASSERT(grid.storage); // every device grid Python holds has its storage
        for (const auto& storage : mStorages)
            if (storage == grid.storage) return;
        mStorages.push_back(grid.storage);
    }

    /// @brief The call's stream, resolved for the first grid's device.
    cudaStream_t stream(StreamArg stream)
    {
        mStream = toStream(stream, mDevice, mCaller);
        return *mStream;
    }

private:
    DeviceGuard                                 mGuard;
    std::string                                 mCaller;
    int                                         mDevice;
    std::optional<cudaStream_t>                 mStream;
    std::vector<std::shared_ptr<DeviceStorage>> mStorages;
};

/// @brief The C++ object behind the Python DeviceGridHandle. It holds the same
///        grids on two sides, each possibly empty: a host side in ordinary
///        host memory, and a device side on one device. deviceUpload and
///        deviceDownload copy between them. A handle constructed from a
///        caller's pair of arrays, or from a device array alone, views them
///        instead and owns none of them.
/// @details
///   - The host side is pinned in place (cudaHostRegister) at its first
///     transfer, so later transfers are asynchronous, and a handle built or
///     read on the host that never transfers never calls CUDA.
///   - The device side is a DeviceStorage shared with the device grids, their
///     leaf views and DLPack exports taken from it, which keep it alive after the handle is
///     reset or replaced. It lives on the device where the grids were built
///     or first uploaded (for viewed arrays, the device of the device array).
///   - Transfers are queued on a stream of that device, like the tools, and
///     an event marks the latest. A transfer on another stream waits for it
///     on the device; the host waits for it only to read or release the host
///     side (grid, withHost, reset). The exports order their consumers'
///     streams after it on the device. Work on the device side orders itself
///     by stream, as the tools do.
///   - Once a side exists, later transfers copy into its storage rather than
///     reallocating it, so grids already handed to Python stay valid.
///   - CUDA errors in the handle's own calls raise std::runtime_error, except
///     while releasing storage, where they are reported on stderr. Allocating
///     a side for the first time, the first copy into it, freeing device
///     memory, and parsing the grid chain of a viewed device array go through
///     NanoVDB's cudaCheck, which exits on a CUDA error. The view checks for a
///     pending CUDA error first, so that one raises instead.
///   - Translation units compiled by the host compiler include this header,
///     so it uses only host-callable NanoVDB API.
class DeviceGridHandle
{
public:
    using DeviceBufferT = DeviceStorage::DeviceBufferT;
    using ViewT = DeviceStorage::ViewT;

    DeviceGridHandle() = default;

    /// @brief Takes grids built or read on the host.
    explicit DeviceGridHandle(nanovdb::GridHandle<nanovdb::HostBuffer>&& host)
        : mHost(std::move(host))
    {
    }

    /// @brief Takes grids that work queued on @a stream built on the device; the
    ///        host side stays empty until deviceDownload. Reads each grid's
    ///        topology counts from its headers on @a stream, waiting for the
    ///        reads. The buffer is then freed on the device's legacy default
    ///        stream, after that work, like the rest of the handle's storage.
    DeviceGridHandle(nanovdb::GridHandle<DeviceBufferT>&& device, cudaStream_t stream, const char* caller)
    {
        if (device.empty()) return;
        const int id = deviceOf(device.deviceData());
        auto counts = deviceCounts(device, stream, caller);
        mStorage = std::make_shared<DeviceStorage>(std::move(device), id, std::move(counts));
        mStorage->recordUse(stream, caller);
    }

    /// @brief Views a caller's host and device arrays of @a bytes each; the host
    ///        array must hold valid grids, and both must outlive the handle.
    /// @throw std::invalid_argument if @a bytes is zero, either array is not
    ///        aligned to NANOVDB_DATA_ALIGNMENT, the host array does not hold
    ///        valid grids, or the device array is not device memory
    DeviceGridHandle(void* hostData, void* deviceData, size_t bytes)
        : mExternalHost(externalHost(hostData, bytes))
        , mStorage(std::make_shared<DeviceStorage>(externalView(deviceData, bytes, "cuda_t"), externalDevice(deviceData),
                                                   hostCounts(mExternalHost)))
        , mExternal(true)
    {
    }

    /// @brief Views a caller's device array of @a bytes holding grids, with no
    ///        host side until deviceDownload. Reads and checks the grid headers
    ///        on @a stream, waiting for the reads. The view covers the grids,
    ///        which may end before the array does. The array must outlive the handle.
    /// @throw std::invalid_argument if @a bytes is zero, the array is not
    ///        aligned to NANOVDB_DATA_ALIGNMENT or not device memory, it does
    ///        not start with a valid grid chain, or @a stream is on another device
    DeviceGridHandle(void* deviceData, size_t bytes, const StreamArg& stream)
    {
        externalView(deviceData, bytes, "cuda_t");
        const int    device = externalDevice(deviceData);
        DeviceGuard  guard(device, where("__init__"));
        cudaStream_t s = toStream(stream, device, where("__init__"));
        check(cudaPeekAtLastError(), "__init__");
        auto         meta = parseDeviceGridChain(deviceData, bytes, s, where("__init__"));
        const auto   counts = deviceCounts(deviceData, meta, s, "DeviceGridHandle.__init__");
        const auto&  last = meta.back();
        ViewT        view(static_cast<std::byte*>(deviceData), last.offset + last.size);
        mDeviceView = nanovdb::GridHandle<ViewT>::adopt(ViewT(view), std::move(meta));
        mStorage = std::make_shared<DeviceStorage>(view, device, counts);
    }

    DeviceGridHandle(const DeviceGridHandle&) = delete;
    DeviceGridHandle& operator=(const DeviceGridHandle&) = delete;

    DeviceGridHandle(DeviceGridHandle&& other) noexcept { this->swap(other); }

    DeviceGridHandle& operator=(DeviceGridHandle&& other) noexcept
    {
        DeviceGridHandle released(std::move(other));
        this->swap(released);
        return *this;
    }

    ~DeviceGridHandle() { this->release(); }

    /// @throw std::runtime_error if the latest transfer failed
    void reset()
    {
        this->synchronize("reset");
        this->release();
    }

    /// @brief Waits for the latest transfer.
    /// @throw std::runtime_error naming @a caller if it failed
    void synchronize(const char* caller) const
    {
        if (!mTransferPending) return;
        mTransferPending = false;
        check(cudaEventSynchronize(mTransfer), caller);
    }

    /// @brief Makes work queued on @a stream from now on wait for the latest
    ///        transfer, on the device.
    void orderBefore(cudaStream_t stream, const char* caller) const
    {
        if (mTransferPending) check(cudaStreamWaitEvent(stream, mTransfer, 0), caller);
    }

private:
    // Metadata is the same on both sides, and transfers leave it alone: read it
    // from whichever side exists.
    template<typename F>
    auto meta(F&& f) const
    {
        if (mExternal) return f(mExternalHost);
        if (!mHost.empty() || !mStorage) return f(mHost);
        if (mStorage->isView()) return f(mDeviceView);
        return f(mStorage->grids());
    }

public:
    uint64_t bufferSize() const { return this->meta([](const auto& h) { return h.bufferSize(); }); }
    bool     empty() const { return this->meta([](const auto& h) { return h.empty(); }); }
    bool     isPadded() const { return this->meta([](const auto& h) { return h.isPadded(); }); }
    uint32_t gridCount() const { return this->meta([](const auto& h) { return h.gridCount(); }); }

    /// @brief CUDA device of the device side, or -1 before it exists.
    int deviceId() const { return mStorage ? mStorage->device() : -1; }

    /// @brief The device side, shared with device grids and exports; null before it exists.
    const std::shared_ptr<DeviceStorage>& deviceStorage() const { return mStorage; }

    uint64_t gridSize(uint32_t n) const
    {
        this->checkIndex(n);
        return this->meta([n](const auto& h) { return h.gridSize(n); });
    }
    nanovdb::GridType gridType(uint32_t n) const
    {
        this->checkIndex(n);
        return this->meta([n](const auto& h) { return h.gridType(n); });
    }

    /// @throw std::out_of_range if @a n is not the index of a grid in this handle
    void checkIndex(uint32_t n) const
    {
        if (n >= this->gridCount())
            throw std::out_of_range("DeviceGridHandle: grid index " + std::to_string(n) + " is out of range for " +
                                    std::to_string(this->gridCount()) + " grid(s)");
    }

    /// @brief The n'th grid on the host side, or nullptr if it has no host copy
    ///        or the grid is not of type ValueT.
    template<typename ValueT>
    nanovdb::NanoGrid<ValueT>* grid(uint32_t n)
    {
        this->synchronize("grid");
        return mExternal ? mExternalHost.template grid<ValueT>(n) : mHost.template grid<ValueT>(n);
    }

    /// @brief The n'th grid on the device side, or nullptr if it has no device
    ///        copy or the grid is not of type ValueT.
    template<typename ValueT>
    nanovdb::NanoGrid<ValueT>* deviceGrid(uint32_t n)
    {
        if (!mStorage) return nullptr;
        if (!mExternal && !mStorage->isView()) return mStorage->grids().template deviceGrid<ValueT>(n);
        if (!mExternal) {
            if (n >= mDeviceView.gridCount() || mDeviceView.gridType(n) != nanovdb::toGridType<ValueT>()) return nullptr;
            return reinterpret_cast<nanovdb::NanoGrid<ValueT>*>(static_cast<std::byte*>(mStorage->data()) +
                                                                mDeviceView.metaData()[n].offset);
        }
        const auto* hostGrid = mExternalHost.template grid<ValueT>(n);
        if (hostGrid == nullptr) return nullptr;
        const auto offset = reinterpret_cast<const std::byte*>(hostGrid) - static_cast<const std::byte*>(mExternalHost.data());
        return reinterpret_cast<nanovdb::NanoGrid<ValueT>*>(static_cast<std::byte*>(mStorage->data()) + offset);
    }

    /// @brief Start of the device side, or nullptr before it exists.
    const void* deviceData() const { return mStorage ? std::as_const(*mStorage).data() : nullptr; }
    void*       deviceData() { return mStorage ? mStorage->data() : nullptr; }

    /// @brief Calls @a f with the host-side handle, for the readers and writers of host grids.
    /// @throw std::runtime_error if there is no host copy
    template<typename F>
    auto withHost(const char* caller, F&& f) const
    {
        this->synchronize(caller);
        if (mExternal) return f(mExternalHost);
        if (mHost.empty()) {
            throw std::runtime_error(std::string("DeviceGridHandle.") + caller +
                                     ": the handle has no host copy of its grids; call deviceDownload() first");
        }
        return f(mHost);
    }

    /// @brief Queues a copy of the host side to the device side on @a stream,
    ///        allocating the device side on the current device the first time.
    /// @throw std::runtime_error if there is no host copy to upload, or on a CUDA error
    void upload(const StreamArg& stream)
    {
        if (!mExternal && mHost.empty()) throw std::runtime_error("DeviceGridHandle.deviceUpload: the handle has no host grids to upload");
        int device = this->deviceId();
        if (device < 0) check(cudaGetDevice(&device), "deviceUpload");
        DeviceGuard  guard(device, where("deviceUpload"));
        cudaStream_t s = this->beginTransfer(stream, device, "deviceUpload");
        if (mExternal) {
            check(cudaMemcpyAsync(mStorage->data(), mExternalHost.data(), mExternalHost.bufferSize(), cudaMemcpyDefault, s), "deviceUpload");
        } else {
            this->pin("deviceUpload");
            if (!mStorage) {
                mStorage = std::make_shared<DeviceStorage>(nanovdb::cuda::copyTo<DeviceBufferT>(mHost, s), device, hostCounts(mHost));
            } else {
                check(cudaMemcpyAsync(mStorage->data(), mHost.data(), mHost.bufferSize(), cudaMemcpyDefault, s), "deviceUpload");
            }
        }
        this->endTransfer(s, "deviceUpload");
    }

    /// @brief Queues a copy of the device side to the host side on @a stream.
    ///        The first download allocates the host side, and waits for its
    ///        copy unless the device side is a view of a caller's array.
    /// @throw std::runtime_error if there is no device copy, or on a CUDA error
    void download(const StreamArg& stream)
    {
        if (!mStorage) {
            throw std::runtime_error("DeviceGridHandle.deviceDownload: the handle has no device grids to download; call deviceUpload() first");
        }
        DeviceGuard  guard(mStorage->device(), where("deviceDownload"));
        cudaStream_t s = this->beginTransfer(stream, mStorage->device(), "deviceDownload");
        if (mExternal) {
            check(cudaMemcpyAsync(mExternalHost.data(), mStorage->data(), mExternalHost.bufferSize(), cudaMemcpyDefault, s), "deviceDownload");
        } else if (mHost.empty() && mStorage->isView()) {
            mHost = nanovdb::GridHandle<nanovdb::HostBuffer>::adopt(nanovdb::HostBuffer::create(mDeviceView.bufferSize()),
                                                                    mDeviceView.metaData());
            try {
                this->pin("deviceDownload");
                check(cudaMemcpyAsync(mHost.data(), mStorage->data(), mHost.bufferSize(), cudaMemcpyDefault, s), "deviceDownload");
            } catch (...) {
                // Leave no host side rather than one that never received the grids.
                if (mPinned) reportCuda(cudaHostUnregister(mHost.data()), "DeviceGridHandle.deviceDownload");
                mPinned = false;
                mHost.reset();
                throw;
            }
        } else if (mHost.empty()) {
            mHost = nanovdb::cuda::copyTo<nanovdb::HostBuffer>(mStorage->grids(), s);
        } else {
            this->pin("deviceDownload");
            check(cudaMemcpyAsync(mHost.data(), mStorage->data(), mHost.bufferSize(), cudaMemcpyDefault, s), "deviceDownload");
        }
        this->endTransfer(s, "deviceDownload");
    }

private:
    static std::string where(const char* caller) { return std::string("DeviceGridHandle.") + caller; }

    static void check(cudaError_t err, const char* caller) { checkCuda(err, where(caller)); }

    static cudaPointerAttributes attributesOf(const void* ptr)
    {
        cudaPointerAttributes attributes{};
        check(cudaPointerGetAttributes(&attributes, ptr), "DeviceGridHandle");
        return attributes;
    }

    static int deviceOf(const void* ptr) { return attributesOf(ptr).device; }

    template<typename BufferT>
    static std::vector<GridCounts> hostCounts(const nanovdb::GridHandle<BufferT>& grids)
    {
        std::vector<GridCounts> counts(grids.gridCount());
        for (uint32_t n = 0; n < counts.size(); ++n) counts[n] = GridCounts::of(grids.gridData(n));
        return counts;
    }

    // Reads the headers of each grid on the stream whose work wrote them.
    static std::vector<GridCounts> deviceCounts(const nanovdb::GridHandle<DeviceBufferT>& grids, cudaStream_t stream,
                                                const char* caller)
    {
        return deviceCounts(grids.deviceData(), grids.metaData(), stream, caller);
    }

    static std::vector<GridCounts> deviceCounts(const void* data, const std::vector<nanovdb::GridHandleMetaData>& meta,
                                                cudaStream_t stream, const char* caller)
    {
        constexpr size_t bytes = sizeof(nanovdb::GridData) + sizeof(nanovdb::TreeData);
        alignas(NANOVDB_DATA_ALIGNMENT) std::byte headers[bytes];
        std::vector<GridCounts> counts(meta.size());
        for (uint32_t n = 0; n < counts.size(); ++n) {
            const void* grid = nanovdb::util::PtrAdd(data, meta[n].offset);
            checkCuda(cudaMemcpyAsync(headers, grid, bytes, cudaMemcpyDeviceToHost, stream), caller);
            checkCuda(cudaStreamSynchronize(stream), caller);
            counts[n] = GridCounts::of(reinterpret_cast<const nanovdb::GridData*>(headers));
        }
        return counts;
    }

    static ViewT externalView(void* data, size_t bytes, const char* name)
    {
        if (bytes == 0) throw std::invalid_argument(std::string("DeviceGridHandle: ") + name + " is empty");
        if (!nanovdb::isAligned(data)) {
            throw std::invalid_argument(std::string("DeviceGridHandle: ") + name + " must be aligned to " +
                                        std::to_string(NANOVDB_DATA_ALIGNMENT) + " bytes");
        }
        return ViewT(static_cast<std::byte*>(data), bytes);
    }

    static nanovdb::GridHandle<ViewT> externalHost(void* data, size_t bytes)
    {
        auto view = externalView(data, bytes, "cpu_t");
        try {
            return nanovdb::GridHandle<ViewT>(std::move(view));
        } catch (const std::runtime_error& e) {
            throw std::invalid_argument(std::string("DeviceGridHandle: cpu_t does not hold valid grids: ") + e.what());
        }
    }

    static int externalDevice(const void* data)
    {
        const auto attributes = attributesOf(data);
        if (attributes.type != cudaMemoryTypeDevice && attributes.type != cudaMemoryTypeManaged)
            throw std::invalid_argument("DeviceGridHandle: cuda_t is not device memory");
        return attributes.device;
    }

    // Pins the host side in place, once, so that copies from and to it are asynchronous.
    void pin(const char* caller)
    {
        if (mPinned || mHost.empty()) return;
        check(cudaHostRegister(mHost.data(), mHost.bufferSize(), cudaHostRegisterDefault), caller);
        mPinned = true;
    }

    // Resolves a transfer's stream, which first waits on the device for the
    // previous transfer. Called with the transfer's device current.
    cudaStream_t beginTransfer(const StreamArg& stream, int device, const char* caller)
    {
        cudaStream_t s = toStream(stream, device, where(caller));
        if (mTransfer == nullptr) {
            check(cudaEventCreateWithFlags(&mTransfer, cudaEventDisableTiming), caller);
        } else if (mTransferPending) {
            check(cudaStreamWaitEvent(s, mTransfer, 0), caller);
        }
        return s;
    }

    // Marks the end of a transfer queued on s, which used the device side.
    void endTransfer(cudaStream_t s, const char* caller)
    {
        check(cudaEventRecord(mTransfer, s), caller);
        mTransferPending = true;
        mStorage->recordUse(s, where(caller));
    }

    void swap(DeviceGridHandle& other) noexcept
    {
        std::swap(mHost, other.mHost);
        std::swap(mExternalHost, other.mExternalHost);
        std::swap(mDeviceView, other.mDeviceView);
        std::swap(mStorage, other.mStorage);
        std::swap(mExternal, other.mExternal);
        std::swap(mPinned, other.mPinned);
        std::swap(mTransfer, other.mTransfer);
        std::swap(mTransferPending, other.mTransferPending);
    }

    // Waits for the latest transfer, unpins and frees the host side, and drops
    // this handle's share of the device side. Each step runs even if an earlier
    // one fails.
    void release() noexcept
    {
        if (mTransfer) {
            if (mTransferPending) reportCuda(cudaEventSynchronize(mTransfer), "DeviceGridHandle: releasing storage");
            reportCuda(cudaEventDestroy(mTransfer), "DeviceGridHandle: releasing storage");
            mTransfer = nullptr;
            mTransferPending = false;
        }
        if (mPinned) reportCuda(cudaHostUnregister(mHost.data()), "DeviceGridHandle: releasing storage");
        mHost.reset();
        mStorage.reset();
        mPinned = mExternal = false;
        mExternalHost.reset();
        mDeviceView.reset();
    }

    nanovdb::GridHandle<nanovdb::HostBuffer> mHost;
    nanovdb::GridHandle<ViewT>               mExternalHost;
    nanovdb::GridHandle<ViewT>               mDeviceView; // layout of a device-only view; its bytes are device memory
    std::shared_ptr<DeviceStorage>           mStorage; // the device side; null before it exists
    bool                                     mExternal = false;
    bool                                     mPinned = false; // mHost is registered with cudaHostRegister
    cudaEvent_t                              mTransfer = nullptr; // recorded after each transfer
    mutable bool                             mTransferPending = false;
};

} // namespace pynanovdb

#endif // NANOVDB_USE_CUDA

#endif // NANOVDB_CUDA_PYDEVICEGRIDHANDLE_HAS_BEEN_INCLUDED
