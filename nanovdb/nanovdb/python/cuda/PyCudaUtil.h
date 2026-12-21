// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_CUDA_PYCUDAUTIL_HAS_BEEN_INCLUDED
#define NANOVDB_CUDA_PYCUDAUTIL_HAS_BEEN_INCLUDED

#ifdef NANOVDB_USE_CUDA

// CUDA helpers for the bindings, which raise where NanoVDB's cudaCheck exits.
// Host-callable only, so host-compiled translation units may include it.

#include <nanovdb/NanoVDB.h>

#include <cuda_runtime_api.h>

#include <cstdint> // for uintptr_t
#include <cstdio> // for std::fprintf
#include <exception> // for std::exception
#include <memory> // for std::shared_ptr
#include <mutex>
#include <stdexcept> // for std::invalid_argument, std::runtime_error
#include <string>
#include <utility> // for std::move, std::pair
#include <vector>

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

/// @brief Reports a CUDA error on stderr, where nothing can raise.
inline void reportCuda(cudaError_t err, const char* what) noexcept
{
    if (err == cudaSuccess) return;
    cudaGetLastError();
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(err));
}

/// Raw handles of CUDA's default streams: 0 and kLegacyStream are the legacy
/// default stream, kPerThreadStream the per-thread one.
inline constexpr uintptr_t kLegacyStream = 1;
inline constexpr uintptr_t kPerThreadStream = 2;

/// @brief True for the legacy default stream, on which the bindings free device memory.
inline bool isLegacyStream(cudaStream_t stream)
{
    return stream == cudaStream_t(0) || stream == cudaStreamLegacy;
}

/// @brief The streams whose work uses a device allocation, so that freeing it
///        on the legacy default stream can wait for that work on the device.
/// @details One reusable event per stream handle: recording again moves it to
///          the stream's latest work. Work on the legacy default stream needs no
///          event, since the free follows it there. A stream may be destroyed
///          after recording; its event stays valid. Events whose work is done
///          are dropped when a new stream is recorded, so the list stays as short
///          as the streams with work in flight.
class StreamUses
{
public:
    StreamUses() = default;
    StreamUses(const StreamUses&) = delete;
    StreamUses& operator=(const StreamUses&) = delete;
    ~StreamUses()
    {
        for (const auto& use : mEvents) reportCuda(cudaEventDestroy(use.second), "releasing device memory");
    }

    /// @brief Records the work queued so far on @a stream, on the current device.
    void record(cudaStream_t stream, const std::string& caller)
    {
        if (isLegacyStream(stream)) return;
        std::lock_guard<std::mutex> lock(mMutex);
        auto                        it = mEvents.begin();
        while (it != mEvents.end() && it->first != stream) ++it;
        if (it != mEvents.end()) {
            // A destroyed stream's handle can be reused while its work is in
            // flight: keep that work ordered before the event moves.
            if (cudaEventQuery(it->second) == cudaErrorNotReady) {
                cudaGetLastError(); // not ready is a state, not an error
                checkCuda(cudaStreamWaitEvent(stream, it->second, 0), caller);
            }
        } else {
            this->dropFinished();
            cudaEvent_t event = nullptr;
            checkCuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), caller);
            it = mEvents.insert(mEvents.end(), {stream, event});
        }
        checkCuda(cudaEventRecord(it->second, stream), caller);
    }

    /// @brief As record, but if the event cannot be recorded, waits for @a stream instead.
    void recordNoexcept(cudaStream_t stream, const char* caller) noexcept
    {
        try {
            this->record(stream, caller);
        } catch (const std::exception&) {
            reportCuda(cudaStreamSynchronize(stream), caller);
        }
    }

    /// @brief Makes the legacy default stream wait for every recorded use; never throws.
    void waitOnLegacyStream() noexcept
    {
        std::lock_guard<std::mutex> lock(mMutex);
        for (const auto& use : mEvents) reportCuda(cudaStreamWaitEvent(cudaStream_t(0), use.second, 0), "releasing device memory");
    }

private:
    // Destroys the events whose work is done. Call with mMutex held.
    void dropFinished() noexcept
    {
        for (auto it = mEvents.begin(); it != mEvents.end();) {
            const cudaError_t state = cudaEventQuery(it->second);
            if (state == cudaSuccess) {
                reportCuda(cudaEventDestroy(it->second), "releasing device memory");
                it = mEvents.erase(it);
                continue;
            }
            if (state == cudaErrorNotReady) cudaGetLastError(); // a state, not an error
            ++it;
        }
    }

    std::mutex                                         mMutex;
    std::vector<std::pair<cudaStream_t, cudaEvent_t>> mEvents;
};

/// @brief An event recorded after the work, queued so far on a stream, that
///        produces some data, so that another stream can wait for the data on
///        the device.
class ReadyEvent
{
public:
    /// @brief Records the event on @a stream, with the stream's device current.
    ReadyEvent(cudaStream_t stream, const std::string& caller)
    {
        checkCuda(cudaEventCreateWithFlags(&mEvent, cudaEventDisableTiming), caller);
        const cudaError_t err = cudaEventRecord(mEvent, stream);
        if (err != cudaSuccess) {
            cudaEventDestroy(mEvent);
            checkCuda(err, caller);
        }
    }
    ~ReadyEvent() { reportCuda(cudaEventDestroy(mEvent), "releasing an event"); }
    ReadyEvent(const ReadyEvent&) = delete;
    ReadyEvent& operator=(const ReadyEvent&) = delete;

    /// @brief Makes work queued on @a stream from now on wait for the data.
    void orderBefore(cudaStream_t stream, const std::string& caller) const
    {
        checkCuda(cudaStreamWaitEvent(stream, mEvent, 0), caller);
    }

private:
    cudaEvent_t mEvent = nullptr;
};

/// @brief Shares @a object, whose device buffers free on the legacy default
///        stream, so that it is destroyed with @a device current and only
///        after the work queued so far on @a stream, which produced it.
template<typename T>
std::shared_ptr<T> shareOnDevice(T&& object, int device, cudaStream_t stream, const std::string& caller)
{
    struct Owned
    {
        T          object;
        StreamUses uses;
    };
    std::shared_ptr<Owned> owned(new Owned{std::move(object), {}}, [device](Owned* p) {
        onDevice(device, [p] {
            p->uses.waitOnLegacyStream();
            delete p;
        });
    });
    try {
        owned->uses.record(stream, caller);
    } catch (...) {
        // Unrecorded, the free on the legacy stream could overtake the work.
        reportCuda(cudaStreamSynchronize(stream), caller.c_str());
        throw;
    }
    return std::shared_ptr<T>(owned, &owned->object);
}

/// @brief A CUDA stream passed from Python as an int, for work on @a device.
///        0, 1 and 2 are the default streams of the current device.
/// @throw std::invalid_argument if the stream belongs to another device
///        (checked with CUDA 12.8 and later)
inline cudaStream_t toStream(uintptr_t stream, int device, const std::string& caller)
{
    const auto s = reinterpret_cast<cudaStream_t>(stream);
#if CUDART_VERSION >= 12080
    if (stream > kPerThreadStream && device >= 0) {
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

/// @brief Raises on a failed kernel launch. The work runs on asynchronously,
///        ordered on its stream.
inline void checkLaunch(const std::string& caller)
{
    checkCuda(cudaGetLastError(), caller);
}

/// @brief Raises on a failed kernel launch, then waits for @a stream, for the
///        tools.cuda functions whose results the host needs before returning.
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

} // namespace pynanovdb

#endif // NANOVDB_USE_CUDA

#endif // NANOVDB_CUDA_PYCUDAUTIL_HAS_BEEN_INCLUDED
