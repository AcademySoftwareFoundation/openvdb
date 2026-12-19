// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_PYGRIDHANDLE_HAS_BEEN_INCLUDED
#define NANOVDB_PYGRIDHANDLE_HAS_BEEN_INCLUDED

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <nanovdb/GridHandle.h>
#include <nanovdb/NanoVDB.h>

#include "PyBuildTypes.h"
#include "PyDeviceGrid.h"
#include "PyTyped.h"

#include <cstdint> // for uint32_t
#include <optional> // for std::optional
#include <string>
#include <type_traits> // for std::conditional_t
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace pynanovdb {

// Polymorphic `handle.grid(n)` and `handle.deviceGrid(n)`: dispatch on
// gridType(n) to the matching NanoGrid<BuildT> subclass bound in Python, or
// for deviceGrid(n) the matching DeviceGrid<BuildT> (e.g. FloatDeviceGrid).
// Returns None when n is out of range, the BuildT is not bound (see
// BuildTypes.def), or the handle holds no copy of the grid on that side, as
// C++ grid<BuildT>(n) returns nullptr. Each binding keeps the handle alive
// with nb::keep_alive<0, 1>(); a device grid also shares the handle's device
// storage. HandleT is a GridHandle or the Python DeviceGridHandle.
template<typename HandleT, bool OnDevice = false>
struct PyGridOp
{
    template<typename BuildT>
    static nb::object known(HandleT& handle, uint32_t n)
    {
        if constexpr (OnDevice) {
            auto* grid = handle.template deviceGrid<BuildT>(n);
            if (!grid) return nb::none();
            const auto& storage = handle.deviceStorage();
            return nb::cast(DeviceGrid<BuildT>(grid, handle.deviceId(), handle.gridType(n), handle.gridSize(n), n,
                                               storage->counts(n), storage));
        } else {
            auto* grid = handle.template grid<BuildT>(n);
            return grid ? nb::cast(grid, nb::rv_policy::reference) : nb::none();
        }
    }
    static nb::object unknown(HandleT&, uint32_t) { return nb::none(); }
};

// Typed as Grid | None, or DeviceGridBase | None on the device: the class
// returned is the typed subclass (FloatGrid, FloatDeviceGrid, ...) chosen by
// gridType(n), and every one derives from that base.
template<bool OnDevice>
using PyGridResult = std::optional<const std::conditional_t<OnDevice, DeviceGridBase, nanovdb::GridData>*>;

template<typename HandleT, bool OnDevice = false>
inline Typed<PyGridResult<OnDevice>> pyGrid(HandleT& handle, uint32_t n)
{
    using R = PyGridResult<OnDevice>;
    if (n >= handle.gridCount()) return asTyped<R>(nb::none());
    return asTyped<R>(callPyBuildT<PyGridOp<HandleT, OnDevice>>(handle.gridType(n), handle, n));
}

// Methods shared by GridHandle and DeviceGridHandle: emptiness, metadata and
// the sequence protocol over the typed grids.
template<typename HandleT> void defineGridHandleCommon(nb::class_<HandleT>& cls)
{
    // <nanovdb.GridHandle: 2 grids (float, Vec3f), 5547712 bytes>. Built from
    // the handle's metadata only, so it never reads grid memory.
    cls.def("__repr__",
            [](nb::handle py_self) {
                const auto&       handle = nb::cast<const HandleT&>(py_self);
                const uint32_t    count = handle.gridCount();
                std::string       r = "<" + nb::cast<std::string>(nb::inst_name(py_self));
                if (count == 0) return r + ": empty>";
                r += ": " + std::to_string(count) + (count == 1 ? " grid (" : " grids (");
                for (uint32_t n = 0; n < count; ++n) {
                    if (n == 8) { r += ", ..."; break; }
                    char str[nanovdb::strlen<nanovdb::GridType>()];
                    r += (n ? ", " : "") + std::string(nanovdb::toStr(str, handle.gridType(n)));
                }
                return r + "), " + std::to_string(handle.bufferSize()) + " bytes>";
            },
            "Grid count, the GridType of each grid, and the buffer size.");
    cls.def("reset", &HandleT::reset,
            "Drop the underlying buffer; the handle becomes empty.")
        .def("size", &HandleT::bufferSize,
            "Total byte size of the buffer backing this handle (sum of "
            "every grid plus any internal padding).")
        .def("empty", &HandleT::empty,
            "True iff the handle holds no grids.")
        .def(
            "__bool__",
            [](const HandleT& handle) { return !handle.empty(); },
            nb::is_operator(),
            "True iff the handle holds at least one grid (`not empty()`).")
        .def("grid", &pyGrid<HandleT>, nb::arg("n") = 0,
             nb::keep_alive<0, 1>(),
             "Return the n-th grid as a typed Grid subclass selected by "
             "gridType(n). Returns None if n is out of range, the BuildT is "
             "not bound in Python, or the handle has no host copy (a "
             "DeviceGridHandle before deviceDownload()). The returned grid "
             "keeps this handle alive.")
        .def("__len__", &HandleT::gridCount,
            "Number of grids stored in this handle (same as gridCount()).")
        .def(
            "__getitem__",
            [](HandleT& handle, Py_ssize_t i) {
                const Py_ssize_t count = static_cast<Py_ssize_t>(handle.gridCount());
                if (i < 0) i += count;
                if (i < 0 || i >= count)
                    throw nb::index_error("GridHandle index out of range [-gridCount(), gridCount()).");
                return pyGrid<HandleT>(handle, static_cast<uint32_t>(i));
            },
            nb::arg("i"),
            nb::keep_alive<0, 1>(),
            "handle[i] -> the i-th grid as a typed Grid subclass (same "
            "dispatch as grid(n)); negative indices count from the end. "
            "Raises IndexError when out of range, which also makes handles "
            "iterable via the sequence protocol (`for grid in handle`). "
            "Grids whose BuildT is not bound in Python, or with no host "
            "copy, are returned as None, matching grid(n).")
        .def("isPadded", &HandleT::isPadded,
            "True iff this handle's buffer is aligned past the natural "
            "GridData alignment (used by the I/O code path).")
        .def("gridCount", &HandleT::gridCount,
            "Number of grids stored in this handle.")
        .def(
            "gridSize",
            [](const HandleT& handle, uint32_t n) {
                // GridHandle::gridSize(n) is unchecked; guard so both handle types raise IndexError.
                if (n >= handle.gridCount())
                    throw nb::index_error("gridSize: grid index out of range [0, gridCount()).");
                return handle.gridSize(n);
            },
            nb::arg("n") = 0,
            "Byte size of the n-th grid (without padding).")
        .def(
            "gridType",
            [](const HandleT& handle, uint32_t n) {
                // GridHandle::gridType(n) is unchecked; guard so both handle types raise IndexError.
                if (n >= handle.gridCount())
                    throw nb::index_error("gridType: grid index out of range [0, gridCount()).");
                return handle.gridType(n);
            },
            nb::arg("n") = 0,
            "GridType enumerator of the n-th grid (e.g. GridType.Float). "
            "Cheap to query — does not require materializing the grid.");
}

// Free functions splitGrids / mergeGrids exposed at module scope, for host
// GridHandles only (see PyDeviceGridHandle.cu for why DeviceGridHandle has no
// overload).
template<typename BufferT> void defineGridHandleUtilities(nb::module_& m)
{
    using HandleT = nanovdb::GridHandle<BufferT>;
    m.def("splitGrids", [](const HandleT& handle) {
        auto handles = nanovdb::splitGrids(handle);
        nb::list out;
        for (auto& h : handles) {
            out.append(std::move(h));
        }
        return out;
    }, nb::arg("handle"),
       "Split a multi-grid handle into a list of single-grid handles, "
       "each owning a freshly-allocated buffer.");
    // mergeGrids: collect non-owning pointers to each handle and forward to
    // the borrowing nanovdb::mergeGrids overload. The vector-of-handles
    // overload is unusable from a Python list because GridHandle is move-only
    // — building the vector would move from (and silently empty) the caller's
    // Python objects.
    m.def("mergeGrids", [](nb::sequence handles) {
        std::vector<const HandleT*> sources;
        sources.reserve(nb::len(handles));
        for (nb::handle item : handles) {
            if (!nb::isinstance<HandleT>(item)) {
                throw nb::type_error(
                    "mergeGrids: every element must be a host GridHandle. To "
                    "merge DeviceGridHandles, write them together with "
                    "io.deviceWriteGrids and read every grid back with "
                    "io.readGrid(fileName, -1).");
            }
            sources.push_back(&nb::cast<const HandleT&>(item));
        }
        return nanovdb::mergeGrids<BufferT>(sources.data(), sources.size());
    }, nb::arg("handles"),
       "Combine a list of GridHandles into a single multi-grid GridHandle. "
       "Input handles are read by const reference; the new handle owns a "
       "freshly-allocated buffer and the inputs are left untouched. An "
       "empty list yields an empty handle.");
}

template<typename BufferT> nb::class_<nanovdb::GridHandle<BufferT>> defineGridHandle(nb::module_& m, const char* name)
{
    nb::class_<nanovdb::GridHandle<BufferT>> cls(m, name,
            "Owns a buffer holding one or more serialized NanoVDB grids. "
            "Construct via nanovdb.tools.create* factories or nanovdb.io.readGrid(s); "
            "access individual grids via handle.grid(n), handle[i], or iteration.");
    cls.def(nb::init<>(),
            "Construct an empty handle. Use the nanovdb.tools.create* "
            "factories or nanovdb.io.readGrid(s) instead in normal use.");
    defineGridHandleCommon(cls);
    return cls
        .def("copy",
             [](const nanovdb::GridHandle<BufferT>& handle) {
                 return handle.template copy<BufferT>();
             },
             "Return a deep copy of this GridHandle backed by a freshly-allocated buffer.")
        .def(
            "gridData",
            [](nanovdb::GridHandle<BufferT>& handle, uint32_t n) {
                // gridData(n) returns nullptr for out-of-range n, but gridSize(n)
                // below indexes mMetaData[n] unchecked — guard both here.
                if (n >= handle.gridCount())
                    throw nb::index_error("gridData: grid index out of range [0, gridCount()).");
                return nb::bytes(handle.gridData(n), handle.gridSize(n));
            },
            nb::arg("n") = 0,
            nb::rv_policy::reference_internal,
            "Raw byte contents of the n-th grid as a Python bytes object. "
            "Useful for hashing or for handing off to non-NanoVDB tooling.")
        .def("write", nb::overload_cast<const std::string&>(&nanovdb::GridHandle<BufferT>::write, nb::const_),
            nb::arg("fileName"),
            "Write every grid in this handle to the given .nvdb file.")
        .def("write", nb::overload_cast<const std::string&, uint32_t>(&nanovdb::GridHandle<BufferT>::write, nb::const_),
            nb::arg("fileName"), nb::arg("n"),
            "Write just the n-th grid in this handle to the given .nvdb file.")
        .def(
            "read", [](nanovdb::GridHandle<BufferT>& handle, const std::string& fileName) { handle.read(fileName); },
            nb::arg("fileName"),
            "Replace this handle's contents with every grid read from the "
            "given .nvdb file.")
        .def(
            "read",
            [](nanovdb::GridHandle<BufferT>& handle, const std::string& fileName, uint32_t n) { handle.read(fileName, n); },
            nb::arg("fileName"),
            nb::arg("n"),
            "Replace this handle's contents with the n-th grid read from "
            "the given .nvdb file.")
        .def(
            "read",
            [](nanovdb::GridHandle<BufferT>& handle, const std::string& fileName, const std::string& gridName) { handle.read(fileName, gridName); },
            nb::arg("fileName"),
            nb::arg("gridName"),
            "Replace this handle's contents with the grid of the given "
            "name read from the .nvdb file.");
}

void defineHostGridHandle(nb::module_& m);
#ifdef NANOVDB_USE_CUDA
void defineDeviceGridHandle(nb::module_& m);
#endif

} // namespace pynanovdb

#endif
