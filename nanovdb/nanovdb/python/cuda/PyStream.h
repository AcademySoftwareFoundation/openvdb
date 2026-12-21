// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_CUDA_PYSTREAM_HAS_BEEN_INCLUDED
#define NANOVDB_CUDA_PYSTREAM_HAS_BEEN_INCLUDED

#ifdef NANOVDB_USE_CUDA

// The stream argument of the device bindings, and the per-thread current
// stream that nanovdb.cuda.stream sets. Host-callable only.

#include <nanobind/nanobind.h>

#include "PyCudaUtil.h"

#include <cstdint> // for uintptr_t
#include <optional>
#include <string>

namespace pynanovdb {

/// @brief A stream passed from Python, as a raw cudaStream_t handle, or unset
///        for None, which selects the current stream of the work's device.
struct StreamArg
{
    std::optional<uintptr_t> handle;
};

/// @brief The current stream of @a device on this thread: the innermost
///        nanovdb.cuda.stream entered for that device, else the legacy default
///        stream (0). A negative @a device means the current device.
uintptr_t currentStream(int device);

/// @brief Resolves @a stream for work on @a device.
/// @throw std::invalid_argument if the stream belongs to another device
inline cudaStream_t toStream(StreamArg stream, int device, const std::string& caller)
{
    return toStream(stream.handle ? *stream.handle : currentStream(device), device, caller);
}

/// @brief The raw handle of a stream object from another library, as a Python
///        int, or an invalid object if @a src is not one. Never raises.
/// @details Recognizes CUDA Python's __cuda_stream__ protocol, then PyTorch's
///          Stream.cuda_stream and CuPy's Stream.ptr.
nanobind::object streamHandleOf(nanobind::handle src) noexcept;

/// @brief Register the nanovdb.cuda submodule on @a m.
void defineCudaModule(nanobind::module_& m);

} // namespace pynanovdb

namespace nanobind::detail {

/// Converts None, a non-negative int or a stream object to a StreamArg. The
/// signature adds "| None" itself, since every stream argument defaults to None.
template<>
struct type_caster<pynanovdb::StreamArg>
{
    NB_TYPE_CASTER(pynanovdb::StreamArg, const_name("int | nanovdb.cuda.CudaStream"))

    bool from_python(handle src, uint8_t, cleanup_list*) noexcept
    {
        if (src.is_none()) {
            value.handle.reset();
            return true;
        }
        object raw = PyLong_Check(src.ptr()) ? borrow(src) : pynanovdb::streamHandleOf(src);
        if (!raw.is_valid() || PyBool_Check(raw.ptr())) return false;
        const unsigned long long h = PyLong_AsUnsignedLongLong(raw.ptr());
        if (PyErr_Occurred()) {
            PyErr_Clear();
            return false;
        }
        value.handle = uintptr_t(h);
        return true;
    }

    static handle from_cpp(const pynanovdb::StreamArg& s, rv_policy, cleanup_list*) noexcept
    {
        return s.handle ? PyLong_FromUnsignedLongLong(*s.handle) : none().release();
    }
};

} // namespace nanobind::detail

#endif // NANOVDB_USE_CUDA

#endif // NANOVDB_CUDA_PYSTREAM_HAS_BEEN_INCLUDED
