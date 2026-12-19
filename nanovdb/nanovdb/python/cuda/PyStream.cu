// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifdef NANOVDB_USE_CUDA

#include "PyStream.h"

#include <nanobind/eval.h>
#include <nanobind/stl/optional.h>

#include <cuda_runtime_api.h>

#include <optional>
#include <string>
#include <unordered_map>
#include <utility> // for std::move
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace pynanovdb {

namespace {

// The current stream of each device on this thread, set by nanovdb.cuda.stream.
// A device with no entry uses the legacy default stream.
thread_local std::unordered_map<int, uintptr_t> tCurrentStream;

int currentDevice(const char* caller)
{
    int device = -1;
    checkCuda(cudaGetDevice(&device), caller);
    return device;
}

// The device a stream belongs to. The default streams (0, 1 and 2), and any
// stream before CUDA 12.8, which cannot be asked, count as the current device's.
int deviceOf(uintptr_t stream, const char* caller)
{
#if CUDART_VERSION >= 12080
    if (stream > 2) {
        int device = -1;
        checkCuda(cudaStreamGetDevice(reinterpret_cast<cudaStream_t>(stream), &device), caller);
        return device;
    }
#endif
    return currentDevice(caller);
}

// Returns a Python int, or an invalid object after clearing any error.
nb::object intAttr(nb::handle src, const char* name) noexcept
{
    PyObject* attr = PyObject_GetAttrString(src.ptr(), name);
    if (!attr) {
        PyErr_Clear();
        return {};
    }
    nb::object value = nb::steal(attr);
    return PyLong_Check(value.ptr()) ? value : nb::object();
}

bool fromModule(nb::handle src, const char* prefix) noexcept
{
    PyObject* module = PyObject_GetAttrString(reinterpret_cast<PyObject*>(Py_TYPE(src.ptr())), "__module__");
    if (!module) {
        PyErr_Clear();
        return false;
    }
    const char* name = PyUnicode_Check(module) ? PyUnicode_AsUTF8(module) : nullptr;
    const bool  match = name && std::string(name).rfind(prefix, 0) == 0;
    if (!name) PyErr_Clear();
    Py_DECREF(module);
    return match;
}

/// The context manager nanovdb.cuda.stream returns: it makes a stream current
/// for its device on this thread, and restores the previous one on exit.
class StreamContext
{
public:
    StreamContext(nb::object source, StreamArg stream)
        : mSource(std::move(source))
        , mStream(stream)
    {
    }

    nb::object enter()
    {
        if (mStream.handle) {
            const int device = deviceOf(*mStream.handle, "nanovdb.cuda.stream");
            const auto it = tCurrentStream.find(device);
            mSaved.push_back({device, it == tCurrentStream.end() ? std::nullopt : std::optional<uintptr_t>(it->second)});
            tCurrentStream[device] = *mStream.handle;
        }
        return mSource;
    }

    void exit()
    {
        if (mSaved.empty()) return;
        const Saved saved = mSaved.back();
        mSaved.pop_back();
        if (saved.previous) tCurrentStream[saved.device] = *saved.previous;
        else tCurrentStream.erase(saved.device);
    }

private:
    struct Saved
    {
        int                      device;
        std::optional<uintptr_t> previous;
    };

    nb::object         mSource; // keeps the stream object alive while it may be current
    StreamArg          mStream;
    std::vector<Saved> mSaved;
};

} // namespace

uintptr_t currentStream(int device)
{
    if (device < 0) device = currentDevice("nanovdb.cuda.currentStream");
    const auto it = tCurrentStream.find(device);
    return it == tCurrentStream.end() ? 0 : it->second;
}

nb::object streamHandleOf(nb::handle src) noexcept
{
    // CUDA Python's protocol: __cuda_stream__() returns (version, handle).
    if (PyObject* attr = PyObject_GetAttrString(src.ptr(), "__cuda_stream__")) {
        nb::object protocol = nb::steal(attr);
        nb::object pair = PyCallable_Check(attr) ? nb::steal(PyObject_CallNoArgs(attr)) : protocol;
        if (!pair.is_valid()) {
            PyErr_Clear();
            return {};
        }
        if (!PyTuple_Check(pair.ptr()) || PyTuple_Size(pair.ptr()) != 2) return {};
        nb::object handle = nb::borrow(PyTuple_GET_ITEM(pair.ptr(), 1));
        return PyLong_Check(handle.ptr()) ? handle : nb::object();
    }
    PyErr_Clear();
    if (fromModule(src, "torch")) return intAttr(src, "cuda_stream");
    if (fromModule(src, "cupy")) return intAttr(src, "ptr");
    return {};
}

void defineCudaModule(nb::module_& m)
{
    m.doc() = "CUDA streams for NanoVDB's device work, mirroring C++ nanovdb::cuda. Every "
              "nanovdb.tools.cuda function takes a stream argument: an int cudaStream_t "
              "handle, a CuPy or PyTorch stream, any object with __cuda_stream__, or None. "
              "None selects the current stream of the work's device, which "
              "nanovdb.cuda.stream(s) sets on this thread for the duration of a with "
              "block. Outside any such block it is the legacy default stream, 0. Work "
              "queued on one stream runs in order. Ordering work across streams is the "
              "caller's job, with events or a synchronize, as in PyTorch and CuPy. NanoVDB "
              "frees device memory only once the work of every stream that used it is done.";

    // A typing.Protocol, so signatures name the stream objects they accept.
    nb::dict scope;
    nb::exec(R"(
import typing

@typing.runtime_checkable
class CudaStream(typing.Protocol):
    """A stream with CUDA Python's __cuda_stream__ protocol, as CuPy and PyTorch streams have."""

    def __cuda_stream__(self) -> tuple[int, int]:
        """Return (version, handle), handle being the raw cudaStream_t as an int."""
        ...
)",
             scope);
    nb::object protocol = scope["CudaStream"];
    protocol.attr("__module__") = m.attr("__name__");
    m.attr("CudaStream") = protocol;

    nb::class_<StreamContext>(m, "StreamContext",
                              "Context manager returned by nanovdb.cuda.stream: it makes a stream "
                              "current for its device on this thread, and restores the previous "
                              "current stream on exit.")
        .def("__enter__", &StreamContext::enter, nb::sig("def __enter__(self) -> int | CudaStream | None"),
             "Make the stream current; returns the stream given.")
        .def(
            "__exit__", [](StreamContext& context, nb::args) { context.exit(); },
            "Restore the previous current stream.");

    m.def(
        "stream",
        [](nb::handle stream) {
            StreamArg arg;
            if (!nb::try_cast<StreamArg>(stream, arg)) {
                throw nb::type_error("nanovdb.cuda.stream: expected None, an int stream handle, a CuPy or "
                                     "PyTorch stream, or an object with __cuda_stream__");
            }
            return StreamContext(nb::borrow(stream), arg);
        },
        "stream"_a.none(), nb::sig("def stream(stream: int | CudaStream | None) -> StreamContext"),
        "Return a context manager that makes stream current for its device on this "
        "thread: inside the with block, nanovdb.tools.cuda functions given no "
        "stream run on it. stream may be an int cudaStream_t "
        "handle, a CuPy or PyTorch stream, or any object with __cuda_stream__; None "
        "changes nothing. Before CUDA 12.8 a non-default stream is taken to belong to "
        "the current device. Blocks nest.");

    m.def(
        "currentStream",
        [](std::optional<int> device) { return currentStream(device ? *device : -1); },
        "device"_a = nb::none(),
        "The raw cudaStream_t handle, as an int, that work on device (the current "
        "device if None) uses when given no stream: the innermost nanovdb.cuda.stream "
        "block's stream for that device on this thread, else 0, the legacy default "
        "stream.");
}

} // namespace pynanovdb

#endif // NANOVDB_USE_CUDA
