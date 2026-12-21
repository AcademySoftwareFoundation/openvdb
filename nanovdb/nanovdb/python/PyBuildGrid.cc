// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#include "PyBuildGrid.h"

#include <nanobind/stl/array.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/string.h>

#include <nanovdb/NanoVDB.h>
#include <nanovdb/HostBuffer.h>
#include <nanovdb/tools/CreateNanoGrid.h>
#include <nanovdb/tools/GridBuilder.h>

#include <array>
#include <atomic>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>

namespace nb = nanobind;
using namespace nb::literals;
using namespace nanovdb;

namespace pynanovdb {

namespace {

// build::Grid<BuildT>::operator() compares each value with the background,
// so C++ can only instantiate it for value types with operator!= (math::Rgba8
// has none).
template<typename T, typename = void>
struct HasNotEqual : std::false_type {};
template<typename T>
struct HasNotEqual<T, std::void_t<decltype(std::declval<const T&>() != std::declval<const T&>())>>
    : std::true_type {};

} // namespace

// Bind nanovdb::tools::build::Grid<BuildT> together with its
// ValueAccessor<BuildT> and Tree<BuildT>::WriteAccessor proxies. A build grid
// becomes a NanoGrid through nanovdb.tools.createNanoGrid, as in C++.
//
// One instantiation per scalar and vector BuildT in BuildTypes.def. All three
// classes live under the nanovdb.tools.build submodule and carry the C++
// aliases' names: nanovdb.tools.build.FloatGrid is tools::build::FloatGrid.
template<typename BuildT>
static void defineBuildGrid(nb::module_& m,
                            const char*  gridName,
                            const char*  valueAccName,
                            const char*  writeAccName)
{
    using GridT     = tools::build::Grid<BuildT>;
    using TreeT     = tools::build::Tree<BuildT>;
    using AccT      = tools::build::ValueAccessor<BuildT>;
    using WriteAccT = typename TreeT::WriteAccessor;
    using ValueT    = typename GridT::ValueType;

    // ----- build::Grid<BuildT> -----
    nb::class_<GridT> gridClass(m, gridName,
        "Mutable host-side grid builder for this BuildT. Write voxels via "
        "setValue / getAccessor / getWriteAccessor or by calling the grid "
        "with a function and a bbox, then pass it to "
        "nanovdb.tools.createNanoGrid to make a NanoGrid.");
    gridClass
        .def(nb::init<const ValueT&, const std::string&, GridClass>(),
            "background"_a,
            "name"_a      = std::string(""),
            "gridClass"_a = GridClass::Unknown,
            "Construct an empty mutable build grid. Voxels read as "
            "background until written.")
        .def("getValue",
            [](const GridT& self, const Coord& ijk) -> ValueT {
                return self.getValue(ijk);
            },
            "ijk"_a,
            "Return the value at ijk (background if no leaf covers it).")
        .def("setValue",
            [](GridT& self, const Coord& ijk, const ValueT& value) {
                self.setValue(ijk, value);
            },
            "ijk"_a, "value"_a,
            "Set the voxel value at ijk and mark the voxel active.")
        // build::Grid has no top-level isActive / setValueOn; both go through
        // a ValueAccessor. The accessor is a small stack object (a root
        // reference plus three empty cache slots), so each call costs one
        // uncached tree descent, the same as getValue / setValue above.
        .def("isActive",
            [](GridT& self, const Coord& ijk) {
                return self.getAccessor().isActive(ijk);
            },
            "ijk"_a,
            "Return True iff ijk is in an active voxel. Each call walks the "
            "tree from the root; for many nearby queries, hold one "
            "self.getAccessor() and query through it instead.")
        .def("setValueOn",
            [](GridT& self, const Coord& ijk) {
                self.getAccessor().setValueOn(ijk);
            },
            "ijk"_a,
            "Mark ijk active without changing the stored value. Each call "
            "walks the tree from the root; for many nearby writes, hold one "
            "self.getAccessor() and write through it instead.")
        .def("nodeCount",
            [](const GridT& self) -> std::array<size_t, 3> {
                return self.nodeCount();
            },
            "Return a 3-tuple (leaf_count, lower_count, upper_count).")
        .def("gridType",  &GridT::gridType,
            "Return the GridType enumerator this BuildT carries.")
        .def("gridClass", &GridT::gridClass,
            "Return the GridClass assigned at construction time.")
        .def("getName",   &GridT::getName,
            "Return the grid name (as passed at construction).")
        .def("setName",   &GridT::setName, "name"_a,
            "Replace the grid name.")
        .def("setTransform", &GridT::setTransform,
            "scale"_a       = 1.0,
            "translation"_a = Vec3d(0.0),
            "Set an affine index-to-world map from a uniform scale and "
            "translation. Replaces any prior transform.")
        .def_prop_ro("background",
            [](const GridT& self) -> ValueT {
                return self.mRoot.background();
            },
            "The background value supplied at construction.")
        .def("getAccessor", &GridT::getAccessor,
            nb::keep_alive<0, 1>(),
            "Return a ValueAccessor wired to this grid's root. Thread-safe "
            "for reads, NOT thread-safe for writes. The accessor borrows "
            "from this grid — the grid must outlive it.")
        // WriteAccessor's defaulted move constructor would leave its
        // internal ValueAccessor's `mRoot&` reference dangling (it points
        // into the moved-from WriteAccessor's own mRoot field). Bypass
        // the move path entirely by heap-allocating and handing nanobind
        // ownership — the C++ object stays at a stable address for its
        // whole lifetime.
        .def("getWriteAccessor",
            [](GridT& self) -> WriteAccT* {
                return new WriteAccT(self.mRoot, self.mMutex);
            },
            nb::rv_policy::take_ownership,
            nb::keep_alive<0, 1>(),
            "Return a WriteAccessor for thread-safe writes; the accessor "
            "buffers changes into a private root and merges them into the "
            "parent grid on destruction (or on an explicit merge() call). "
            "Held by nanobind on the heap so the accessor's internal "
            "references stay valid.");

    // C++ operator()(func, bbox) evaluates func at every voxel of bbox on
    // worker threads and inserts the values that differ from the background.
    // Each call of func takes the GIL. An exception from func stops further
    // calls and is re-raised once the workers finish: a worker thread must
    // not throw when util::forEach runs on std::thread. The C++ delta
    // parameter is unused there, so it is not bound.
    if constexpr (HasNotEqual<ValueT>::value) {
        gridClass.def("__call__",
            [](GridT& self,
               const std::function<ValueT(const Coord&)>& func,
               const CoordBBox& bbox) {
                const ValueT       background = self.mRoot.background();
                std::exception_ptr error;
                std::mutex         errorMutex;
                std::atomic<bool>  failed{false};
                self([&](const Coord& ijk) -> ValueT {
                    if (failed.load(std::memory_order_relaxed)) return background;
                    auto fail = [&](std::exception_ptr e) {
                        std::lock_guard<std::mutex> lock(errorMutex);
                        if (!error) error = e;
                        failed.store(true, std::memory_order_relaxed);
                        return background;
                    };
                    try {
                        return func(ijk);
                    } catch (const nb::cast_error&) {
                        return fail(std::make_exception_ptr(nb::type_error(
                            "func returned a value of the wrong type for this grid")));
                    } catch (...) {
                        return fail(std::current_exception());
                    }
                }, bbox);
                if (error) std::rethrow_exception(error);
            },
            nb::call_guard<nb::gil_scoped_release>(),
            "func"_a, "bbox"_a,
            "Set every voxel ijk in bbox to func(ijk), leaving voxels where "
            "func returns the background untouched. func runs on several "
            "threads, one call at a time under the GIL. If func raises, the "
            "remaining voxels are skipped and the exception is re-raised; "
            "voxels already written stay in the grid.");
    }

    // ----- build::ValueAccessor<BuildT> -----
    //
    // Move-only (copy is deleted) — returned by getAccessor(). Caches the
    // last leaf / lower / upper node it touched, so repeated access to
    // neighboring coordinates is fast.
    nb::class_<AccT>(m, valueAccName,
        "Move-only read/write accessor returned by build.Grid.getAccessor(). "
        "Caches the most recently visited tree path for fast neighbor access.")
        .def("getValue",
            [](const AccT& self, const Coord& ijk) -> ValueT {
                return self.getValue(ijk);
            },
            "ijk"_a, "Return the value at ijk (uses the cache).")
        .def("setValue",
            [](AccT& self, const Coord& ijk, const ValueT& value) {
                self.setValue(ijk, value);
            },
            "ijk"_a, "value"_a,
            "Set the value at ijk and mark it active (uses the cache).")
        .def("setValueOn",
            [](AccT& self, const Coord& ijk) { self.setValueOn(ijk); },
            "ijk"_a,
            "Mark ijk active without changing the stored value.")
        .def("isActive",
            [](const AccT& self, const Coord& ijk) {
                return self.isActive(ijk);
            },
            "ijk"_a,
            "Return True iff ijk is in an active voxel.")
        .def("isValueOn",
            [](const AccT& self, const Coord& ijk) {
                return self.isValueOn(ijk);
            },
            "ijk"_a,
            "Alias for isActive(ijk).");

    // ----- build::Tree<BuildT>::WriteAccessor -----
    //
    // Move-only. Holds its own root node + a reference to the parent root's
    // mutex; on destruction (or explicit merge()) it locks the mutex and
    // splices its buffered nodes into the parent. Designed for multi-thread
    // writes — one WriteAccessor per thread, no shared mutable state.
    nb::class_<WriteAccT>(m, writeAccName,
        "Thread-safe write accessor returned by build.Grid.getWriteAccessor(). "
        "Buffers writes into a private root and merges them into the parent "
        "grid on destruction or explicit merge().")
        .def("setValue",
            [](WriteAccT& self, const Coord& ijk, const ValueT& value) {
                self.setValue(ijk, value);
            },
            "ijk"_a, "value"_a,
            "Buffer a set into this accessor's private root.")
        .def("setValueOn",
            [](WriteAccT& self, const Coord& ijk) { self.setValueOn(ijk); },
            "ijk"_a,
            "Buffer an active-state set into this accessor's private root.")
        .def("merge", &WriteAccT::merge,
            "Lock the parent mutex and splice this accessor's buffered "
            "nodes into the parent grid. Called automatically when the "
            "accessor is destroyed; calling it explicitly is only "
            "necessary if you want the changes visible to the parent "
            "before the accessor goes out of scope.");
}

void defineBuildGridModule(nb::module_& toolsModule)
{
    nb::module_ buildModule = toolsModule.def_submodule("build");
    buildModule.doc() =
        "Mutable, voxel-by-voxel CPU grid builder mirroring "
        "nanovdb::tools::build::*. Construct a typed Grid (e.g. "
        "FloatGrid(0.0, 'mygrid')), populate it with setValue / "
        "ValueAccessor / WriteAccessor or by calling it with a function and "
        "a bbox, then convert it with nanovdb.tools.createNanoGrid.";

    // X-macro instantiation over every writable BuildT: scalars (full
    // arithmetic) and vectors. Read-only special BuildTs (Boolean, Fp*,
    // Index, Mask) and Point are deliberately excluded — they have no
    // SetValue<T> specialization and can't be built voxel-by-voxel.
#define NANOVDB_PY_FOR_EACH_SCALAR_BUILDT(T, Suffix, GridTypeEnum)            \
    defineBuildGrid<T>(buildModule, #Suffix "Grid",                           \
                       #Suffix "ValueAccessor", #Suffix "WriteAccessor");
#define NANOVDB_PY_FOR_EACH_VECTOR_BUILDT(T, Suffix, AccessorName, GridTypeEnum) \
    defineBuildGrid<T>(buildModule, #Suffix "Grid",                              \
                       #Suffix "ValueAccessor", #Suffix "WriteAccessor");
#include "BuildTypes.def"
}

} // namespace pynanovdb
