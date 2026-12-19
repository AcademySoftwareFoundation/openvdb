// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_PYTREE_HAS_BEEN_INCLUDED
#define NANOVDB_PYTREE_HAS_BEEN_INCLUDED

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>

#include <nanovdb/NanoVDB.h>
#include <nanovdb/NodeManager.h>
#include <nanovdb/HostBuffer.h>

#include "PyHalf.h"
#include "PyTyped.h"

#include <cstddef>      // size_t
#include <cstdint>      // int32_t, int64_t, uint64_t
#include <memory>       // std::unique_ptr
#include <optional>     // std::optional
#include <tuple>        // std::make_tuple
#include <type_traits>  // std::is_arithmetic_v, std::is_same_v, std::enable_if

namespace nb = nanobind;

namespace pynanovdb {

// True when the leaf carries a plain ValueT mValues[512] that NumPy can view
// directly: the arithmetic BuildTs, and Half as float16.
template<typename BuildT>
inline constexpr bool hasLeafValueArray =
    (std::is_arithmetic_v<typename nanovdb::NanoLeaf<BuildT>::ValueType> && !nanovdb::BuildTraits<BuildT>::is_special) ||
    std::is_same_v<BuildT, nanovdb::Half>;

// -------------------- NanoLeaf<BuildT> --------------------
//
// Binds the 8^3 leaf node. Methods that don't depend on whether the leaf
// stores a contiguous T[512] array are bound unconditionally; the
// zero-copy 512-element NumPy values() view is only bound when the leaf
// layout actually carries T mValues[512] (the BuildTraits<T>::is_special
// types use packed / index / mask layouts where a 512-element T view is
// either impossible or misleading).
template<typename BuildT> void defineNanoLeaf(nb::module_& m, const char* name)
{
    using LeafT = nanovdb::NanoLeaf<BuildT>;
    using ValueT = typename LeafT::ValueType;
    using CoordT = typename LeafT::CoordType;

    auto cls = nb::class_<LeafT>(m, name,
        "Leaf node — 8x8x8 voxels. Inherits stats and bbox from the same "
        "leaf-data block bound across BuildTs.");

    cls.def("origin",        &LeafT::origin,
            "Index-space origin (minimum corner) of this leaf node.")
       .def("bbox",          &LeafT::bbox,
            "Index-space bounding box of this leaf's active voxels.")
       .def("hasBBox",       &LeafT::hasBBox,
            "True iff this leaf carries a cached active bounding box.")
       .def_static("dim",    &LeafT::dim,
            "Side length of a leaf node in voxels (always 8).")
       .def_static("voxelCount", &LeafT::voxelCount,
            "Total voxel count in a leaf (always 512).")
       .def("memUsage",      &LeafT::memUsage,
            "Byte size of this leaf node.")
       .def("isActive",
            nb::overload_cast<const CoordT&>(&LeafT::isActive, nb::const_),
            nb::arg("ijk"),
            "True iff the voxel at index-space ijk is active.")
       .def("isActive",
            [](const LeafT& leaf, uint32_t n) {
                // Underlying mValueMask.isOn(n) is unchecked; release builds
                // skip the C++ NANOVDB_ASSERT and would silently read OOB.
                if (n >= LeafT::voxelCount()) {
                    throw nb::index_error(
                        "Leaf.isActive(n): n out of range [0, voxelCount)");
                }
                return leaf.isActive(n);
            },
            nb::arg("n"),
            "True iff the n-th voxel (linear index into the 512-element leaf) is active.")
       .def("getValue",
            [](const LeafT& leaf, uint32_t offset) {
                // mValues[offset] is unchecked in C++; guard the Python side.
                if (offset >= LeafT::voxelCount()) {
                    throw nb::index_error(
                        "Leaf.getValue(offset): offset out of range [0, voxelCount)");
                }
                return leaf.getValue(offset);
            },
            nb::arg("offset"),
            "Return the value at linear offset (0..511) within this leaf.")
       .def("getValue",
            nb::overload_cast<const CoordT&>(&LeafT::getValue, nb::const_),
            nb::arg("ijk"),
            "Return the value at index-space ijk; ijk must lie inside this leaf.")
       .def("getFirstValue", &LeafT::getFirstValue,
            "Value at the leaf's first voxel (linear offset 0).")
       .def("getLastValue",  &LeafT::getLastValue,
            "Value at the leaf's last voxel (linear offset 511).")
       .def("minimum",       &LeafT::minimum,
            "Minimum active value within this leaf.")
       .def("maximum",       &LeafT::maximum,
            "Maximum active value within this leaf.")
       .def("average",       &LeafT::average,
            "Average of active values within this leaf.")
       .def("stdDeviation",  &LeafT::stdDeviation,
            "Standard deviation of active values within this leaf.")
       // NOTE: variance() omitted — NanoVDB.h line 4388 uses unqualified
       // Pow2() which fails ADL for non-float ValueTs (ValueIndex /
       // ValueMask / etc.). Users can compute it as stdDeviation() ** 2.
       .def("flags",         &LeafT::flags,
            "Raw leaf flag bits.")
       .def("valueMask",     &LeafT::valueMask, nb::rv_policy::reference_internal,
            "Reference to the leaf's 512-bit active-value mask.")
       .def("probeValue",
            [](const LeafT& leaf, const CoordT& ijk) {
                ValueT v;
                bool   on = leaf.probeValue(ijk, v);
                return std::make_tuple(v, on);
            },
            nb::arg("ijk"),
            "Return (value, isActive) for the voxel at index-space ijk.");

    // Zero-copy 512-element NumPy view of mValues. Only enabled for
    // BuildTs whose ValueType is a primitive arithmetic type (float,
    // double, int*) or Half (viewed as float16). For Fp* / Index / Mask /
    // bool / Point the leaf uses
    // packed / mask / void layouts. For Vec3f / Vec3d / Vec4f / Vec4d /
    // Vec3u8 / Vec3u16 / Rgba8 the leaf carries a struct array that
    // nanobind's ndarray can't represent directly — those would need a
    // flattened (count, dim) component-typed view which a follow-up can
    // add. Users can still walk every leaf via the bound getValue().
    if constexpr (hasLeafValueArray<BuildT>) {
        cls.def("values",
            [](nb::handle py_self) -> Typed<nb::ndarray<nb::numpy, ValueT, nb::shape<512>>> {
                auto& leaf = nb::cast<LeafT&>(py_self);
                size_t shape[1] = {LeafT::voxelCount()};
                return asTyped<nb::ndarray<nb::numpy, ValueT, nb::shape<512>>>(nb::cast(
                    nb::ndarray<nb::numpy, ValueT, nb::ndim<1>, nb::c_contig, nb::device::cpu>(
                        static_cast<void*>(leaf.data()->mValues),
                        size_t(1), shape, py_self),
                    nb::rv_policy::reference));
            },
            nb::keep_alive<0, 1>(),
            "Return a zero-copy NumPy view of the 512 leaf values. The view "
            "keeps the leaf (and transitively the GridHandle that owns the "
            "underlying buffer) alive.");
    }
}

// -------------------- NanoUpper / NanoLower<BuildT> --------------------
//
// Both internal node levels share the same C++ API surface (just different
// LOG2DIM). One helper templated on the concrete InternalNode type.
template<typename InternalT>
void defineInternalNodeBase(nb::class_<InternalT>& cls)
{
    using ValueT = typename InternalT::ValueType;
    using CoordT = typename InternalT::CoordType;
    cls.def("origin",       &InternalT::origin,
            "Index-space origin (minimum corner) of this internal node.")
       .def("bbox",         &InternalT::bbox,
            "Index-space bounding box of this internal node's active voxels.")
       .def_static("dim",   &InternalT::dim,
            "Side length in voxels covered by this internal node.")
       .def_static("memUsage", []() { return InternalT::memUsage(); },
            "Byte size of an internal node.")
       .def("minimum",      &InternalT::minimum,
            "Minimum active value within this node's subtree.")
       .def("maximum",      &InternalT::maximum,
            "Maximum active value within this node's subtree.")
       .def("average",      &InternalT::average,
            "Average of active values within this node's subtree.")
       .def("stdDeviation", &InternalT::stdDeviation,
            "Standard deviation of active values within this node's subtree.")
       // variance() omitted for parity with the leaf binding; compute as
       // stdDeviation() ** 2 in Python.
       .def("valueMask",    &InternalT::valueMask, nb::rv_policy::reference_internal,
            "Reference to the node's active-tile mask.")
       .def("childMask",    &InternalT::childMask, nb::rv_policy::reference_internal,
            "Reference to the node's child-pointer mask (1 where a child node exists).")
       .def("isChild",
            [](const InternalT& node, uint32_t n) {
                // node.isChild(n) is unchecked (mChildMask.isOn(n) reads
                // mWords[n>>6] directly); release builds skip the C++
                // NANOVDB_ASSERT and would silently read OOB.
                if (n >= InternalT::SIZE) {
                    throw nb::index_error(
                        "isChild(n): n out of range [0, SIZE)");
                }
                return node.isChild(n);
            },
            nb::arg("n"),
            "True iff linear offset n (0..SIZE-1) holds a child node "
            "rather than a tile value; same bit childMask().isOn(n) reads.")
       .def("getChild",
            [](nb::handle py_self, uint32_t n) -> Typed<std::optional<const typename InternalT::ChildNodeType*>> {
                using R = std::optional<const typename InternalT::ChildNodeType*>;
                const auto& node = nb::cast<const InternalT&>(py_self);
                if (n >= InternalT::SIZE) {
                    throw nb::index_error(
                        "getChild(n): n out of range [0, SIZE)");
                }
                if (!node.isChild(n)) return asTyped<R>(nb::none());
                return asTyped<R>(nb::cast(node.getChild(n), nb::rv_policy::reference, py_self));
            },
            nb::arg("n"),
            nb::keep_alive<0, 1>(),
            "Return the child node at linear offset n (0..SIZE-1), or None "
            "if that slot holds a tile value instead (isChild(n) is "
            "False). Raises IndexError if n is out of range. The returned "
            "node keeps this node alive. Lower.getChild(n) returns a "
            "Leaf; Upper.getChild(n) returns a Lower.")
       .def("getValue",
            nb::overload_cast<const CoordT&>(&InternalT::getValue, nb::const_),
            nb::arg("ijk"),
            "Return the value at index-space ijk by descending into the subtree.")
       .def("getFirstValue", &InternalT::getFirstValue,
            "Value at the first (lowest-indexed) tile in this node.")
       .def("getLastValue",  &InternalT::getLastValue,
            "Value at the last (highest-indexed) tile in this node.")
       .def("isActive",
            nb::overload_cast<const CoordT&>(&InternalT::isActive, nb::const_),
            nb::arg("ijk"),
            "True iff the voxel at index-space ijk is active.")
       .def("probeValue",
            [](const InternalT& node, const CoordT& ijk) {
                ValueT v;
                bool   on = node.probeValue(ijk, v);
                return std::make_tuple(v, on);
            },
            nb::arg("ijk"),
            "Return (value, isActive) for the voxel at index-space ijk.");
}

template<typename BuildT> void defineNanoUpper(nb::module_& m, const char* name)
{
    using UpperT = nanovdb::NanoUpper<BuildT>;
    nb::class_<UpperT> cls(m, name,
        "Upper internal node — 32x32x32 (covers a 4096^3 region in index space).");
    defineInternalNodeBase(cls);
}

template<typename BuildT> void defineNanoLower(nb::module_& m, const char* name)
{
    using LowerT = nanovdb::NanoLower<BuildT>;
    nb::class_<LowerT> cls(m, name,
        "Lower internal node — 16x16x16 (covers a 128^3 region in index space).");
    defineInternalNodeBase(cls);
}

// -------------------- NanoRoot<BuildT> --------------------
template<typename BuildT> void defineNanoRoot(nb::module_& m, const char* name)
{
    using RootT = nanovdb::NanoRoot<BuildT>;
    using ValueT = typename RootT::ValueType;
    using CoordT = typename RootT::CoordType;

    nb::class_<RootT>(m, name, "Root node — top of the tree, holds the tile table.")
        .def("background",    &RootT::background, nb::rv_policy::reference_internal,
             "Background value returned for inactive voxels.")
        .def("tileCount",     &RootT::tileCount,
             "Number of active tiles in the root tile table.")
        .def("getTableSize",  &RootT::getTableSize,
             "Total number of entries in the root tile table.")
        .def("isEmpty",       &RootT::isEmpty,
             "True iff the root has no active tiles.")
        .def("bbox",          &RootT::bbox, nb::rv_policy::reference_internal,
             "Index-space bounding box of every active value in this tree.")
        .def("minimum",       &RootT::minimum, nb::rv_policy::reference_internal,
             "Minimum active value in the tree.")
        .def("maximum",       &RootT::maximum, nb::rv_policy::reference_internal,
             "Maximum active value in the tree.")
        .def("average",       &RootT::average, nb::rv_policy::reference_internal,
             "Average of active values in the tree.")
        .def("stdDeviation",  &RootT::stdDeviation, nb::rv_policy::reference_internal,
             "Standard deviation of active values in the tree.")
        .def("memUsage",
             nb::overload_cast<>(&RootT::memUsage, nb::const_),
             "Byte size of the root node and its tile table.")
        .def("getValue",
             nb::overload_cast<const CoordT&>(&RootT::getValue, nb::const_),
             nb::arg("ijk"),
             "Return the value at index-space ijk by walking from the root.")
        .def("isActive",
             nb::overload_cast<const CoordT&>(&RootT::isActive, nb::const_),
             nb::arg("ijk"),
             "True iff the voxel at index-space ijk is active.")
        .def("probeValue",
             [](const RootT& root, const CoordT& ijk) {
                 ValueT v;
                 bool   on = root.probeValue(ijk, v);
                 return std::make_tuple(v, on);
             },
             nb::arg("ijk"),
             "Return (value, isActive) for the voxel at index-space ijk.");
}

// -------------------- NanoTree<BuildT> --------------------
template<typename BuildT> void defineNanoTree(nb::module_& m, const char* name)
{
    using TreeT = nanovdb::NanoTree<BuildT>;
    using ValueT = typename TreeT::ValueType;
    using CoordT = typename TreeT::CoordType;

    nb::class_<TreeT>(m, name,
        "Tree — owns the root and provides bulk metadata queries "
        "(node counts, active voxel count, extrema).")
        .def("root",
             nb::overload_cast<>(&TreeT::root, nb::const_),
             nb::rv_policy::reference_internal,
             "Root node of this tree. Lifetime is anchored to the tree.")
        .def("background", &TreeT::background, nb::rv_policy::reference_internal,
             "Background value returned for inactive voxels.")
        .def("activeVoxelCount", &TreeT::activeVoxelCount,
             "Total number of active voxels in this tree.")
        // activeTileCount(level): valid range is 1..3 (lower / upper / root
        // tile counts). C++ uses NANOVDB_ASSERT(level > 0 && level <= 3)
        // which is a no-op in release builds — so guard explicitly.
        .def("activeTileCount",
             [](const TreeT& tree, uint32_t level) -> uint32_t {
                 if (level < 1 || level > 3) {
                     throw nb::value_error(
                         "Tree.activeTileCount(level): level must be 1, 2, or 3");
                 }
                 return tree.activeTileCount(level);
             },
             nb::arg("level"),
             "Number of active tiles at the given tree level (1=lower, 2=upper, 3=root).")
        // nodeCount(level): valid range is 0..2 (leaf / lower / upper).
        // C++ uses NANOVDB_ASSERT(level < 3), again no-op in release.
        // The lambda's `int level` argument disambiguates the call against
        // Tree's templated nodeCount<NodeT>() overload at the C++ level,
        // so we don't need an overload_cast / static_cast wrapper here.
        .def("nodeCount",
             [](const TreeT& tree, int level) -> uint32_t {
                 if (level < 0 || level >= 3) {
                     throw nb::value_error(
                         "Tree.nodeCount(level): level must be 0, 1, or 2");
                 }
                 return tree.nodeCount(level);
             },
             nb::arg("level"),
             "Number of nodes at the given tree level (0=leaf, 1=lower, 2=upper).")
        .def("totalNodeCount", &TreeT::totalNodeCount,
             "Sum of node counts across every tree level.")
        .def_static("memUsage", &TreeT::memUsage,
             "Byte size of a single tree structure (header only).")
        .def("getValue",
             nb::overload_cast<const CoordT&>(&TreeT::getValue, nb::const_),
             nb::arg("ijk"),
             "Return the value at index-space ijk by descending from the root.")
        .def("isActive", &TreeT::isActive, nb::arg("ijk"),
             "True iff the voxel at index-space ijk is active.")
        .def("probeValue",
             [](const TreeT& tree, const CoordT& ijk) {
                 ValueT v;
                 bool   on = tree.probeValue(ijk, v);
                 return std::make_tuple(v, on);
             },
             nb::arg("ijk"),
             "Return (value, isActive) for the voxel at index-space ijk.")
        .def("extrema",
             [](const TreeT& tree) {
                 ValueT mn, mx;
                 tree.extrema(mn, mx);
                 return std::make_tuple(mn, mx);
             },
             "Return (min, max) of the active values over the whole tree.")
        .def("getFirstLeaf",
             nb::overload_cast<>(&TreeT::getFirstLeaf, nb::const_),
             nb::rv_policy::reference_internal,
             "First leaf node in breadth-first order, or None if the tree is empty.")
        .def("getFirstLower",
             nb::overload_cast<>(&TreeT::getFirstLower, nb::const_),
             nb::rv_policy::reference_internal,
             "First lower internal node in breadth-first order, or None if none exists.")
        .def("getFirstUpper",
             nb::overload_cast<>(&TreeT::getFirstUpper, nb::const_),
             nb::rv_policy::reference_internal,
             "First upper internal node in breadth-first order, or None if none exists.");
}

// -------------------- NodeManager<BuildT> --------------------
//
// NodeManager is heap-managed by a C++ NodeManagerHandle (move-only, owns
// the underlying memory), which is deliberately NOT bound in Python. We
// bind one NodeManager class per BuildT; users get the typed NodeManager
// directly from nanovdb.createNodeManager(grid) — its lifetime is anchored
// to an internal capsule owning the node-index buffer and, via keep_alive,
// to the source grid.
template<typename BuildT> void defineNodeManager(nb::module_& m, const char* name)
{
    using NMT = nanovdb::NodeManager<BuildT>;
    nb::class_<NMT>(m, name,
        "Sequential breadth-first accessor for the leaf / lower / upper "
        "internal nodes of a NanoGrid. Construct via "
        "nanovdb.createNodeManager(grid).")
        .def("isLinear",
             nb::overload_cast<>(&NMT::isLinear, nb::const_),
             "True iff this NodeManager is laid out as a linear offset table over a breadth-first grid.")
        .def("memUsage",
             nb::overload_cast<>(&NMT::memUsage, nb::const_),
             "Byte size of this NodeManager.")
        .def("nodeCount",
             [](const NMT& nm, int level) -> uint64_t {
                 // Mirror Tree.nodeCount bounds (NodeManager forwards to Tree).
                 if (level < 0 || level >= 3) {
                     throw nb::value_error(
                         "NodeManager.nodeCount(level): level must be 0, 1, or 2");
                 }
                 return nm.nodeCount(level);
             },
             nb::arg("level"),
             "Number of nodes at the given tree level (0=leaf, 1=lower, 2=upper).")
        .def("leafCount",  &NMT::leafCount,
             "Number of leaf nodes managed by this NodeManager.")
        .def("lowerCount", &NMT::lowerCount,
             "Number of lower internal nodes managed by this NodeManager.")
        .def("upperCount", &NMT::upperCount,
             "Number of upper internal nodes managed by this NodeManager.")
        // leaf / lower / upper: NANOVDB_ASSERT(i < nodeCount(LEVEL)) in C++ is
        // no-op in release, so guard explicitly to convert OOB access into a
        // Python IndexError instead of memory corruption.
        .def("leaf",
             [](const NMT& nm, uint32_t i) -> const nanovdb::NanoLeaf<BuildT>& {
                 if (i >= nm.leafCount()) {
                     throw nb::index_error(
                         "NodeManager.leaf(i): i out of range [0, leafCount)");
                 }
                 return nm.leaf(i);
             },
             nb::rv_policy::reference_internal, nb::arg("i"),
             "Return the i-th leaf node in breadth-first order.")
        .def("lower",
             [](const NMT& nm, uint32_t i) -> const nanovdb::NanoLower<BuildT>& {
                 if (i >= nm.lowerCount()) {
                     throw nb::index_error(
                         "NodeManager.lower(i): i out of range [0, lowerCount)");
                 }
                 return nm.lower(i);
             },
             nb::rv_policy::reference_internal, nb::arg("i"),
             "Return the i-th lower internal node in breadth-first order.")
        .def("upper",
             [](const NMT& nm, uint32_t i) -> const nanovdb::NanoUpper<BuildT>& {
                 if (i >= nm.upperCount()) {
                     throw nb::index_error(
                         "NodeManager.upper(i): i out of range [0, upperCount)");
                 }
                 return nm.upper(i);
             },
             nb::rv_policy::reference_internal, nb::arg("i"),
             "Return the i-th upper internal node in breadth-first order.");
}

void defineCreateNodeManager(nb::module_& m);

// -------------------- grid.leafValues() bulk extractor --------------------
//
// For non-special BuildTs with breadth-first, fixed-size leaves, the leaf
// values can be reached as a contiguous (N_leaves, 512) array — every leaf
// occupies sizeof(NanoLeaf<T>) bytes and mValues starts at a known offset
// inside each leaf. We bind this on NanoGrid<T> as leafValues() for
// efficient bulk analytics from Python.
template<typename BuildT, typename = void>
struct PyLeafValuesBinder
{
    template<typename ClsT> static void apply(ClsT&) {}
};

template<typename BuildT>
struct PyLeafValuesBinder<BuildT,
    typename std::enable_if<
        hasLeafValueArray<BuildT>>::type>
{
    template<typename ClsT>
    static void apply(ClsT& cls)
    {
        using GridT = nanovdb::NanoGrid<BuildT>;
        using LeafT = nanovdb::NanoLeaf<BuildT>;
        using ValueT = typename LeafT::ValueType;
        static_assert(sizeof(LeafT) % sizeof(ValueT) == 0,
                      "leafValues() expresses the per-leaf stride in ValueT "
                      "units, so sizeof(NanoLeaf<BuildT>) must be a multiple "
                      "of sizeof(ValueT)");
        using ViewT = nb::ndarray<nb::numpy, ValueT, nb::shape<-1, 512>>;
        cls.def("leafValues",
            [](nb::handle py_self) -> Typed<ViewT> {
                auto& grid = nb::cast<GridT&>(py_self);
                const auto& tree = grid.tree();
                const uint32_t nLeaves = tree.template nodeCount<LeafT>();
                if (!grid.isBreadthFirst()) {
                    throw nb::value_error(
                        "leafValues() requires a breadth-first grid "
                        "layout; rebuild via "
                        "nanovdb.tools.createNanoGrid(...).");
                }
                // For an empty grid (no leaves) we still return an ndarray
                // — shape (0, 512) — so callers can iterate / np.asarray()
                // / shape-test without branching on a None sentinel.
                LeafT* first = const_cast<LeafT*>(tree.getFirstLeaf());
                size_t  shape[2]   = {nLeaves, LeafT::voxelCount()};
                int64_t strides[2] = {
                    static_cast<int64_t>(sizeof(LeafT) / sizeof(ValueT)),
                    1
                };
                // first is non-null whenever nLeaves > 0; when nLeaves == 0
                // we pass a dummy non-null aligned pointer (the grid itself)
                // so nanobind has something to base the empty array on.
                // Nothing will be read since the leading shape is 0.
                void* data = (first != nullptr)
                    ? static_cast<void*>(first->data()->mValues)
                    : static_cast<void*>(&grid);
                return asTyped<ViewT>(nb::cast(
                    nb::ndarray<nb::numpy, ValueT, nb::ndim<2>, nb::device::cpu>(
                        data, size_t(2), shape, py_self, strides),
                    nb::rv_policy::reference));
            },
            nb::keep_alive<0, 1>(),
            "Return a zero-copy (N_leaves, 512) NumPy view of every leaf's "
            "values, in breadth-first leaf order. Available only for "
            "BuildTs whose leaf layout carries T mValues[512] (i.e. not "
            "Fp*, Index, Mask, bool, or Point; Half grids give float16) "
            "and only on breadth-first "
            "grids. Returns an empty (0, 512) array for grids with no "
            "leaves. The view keeps the grid alive.");
    }
};

// -------------------- grid.leafActiveMasks() bulk extractor --------------------
//
// Every LeafData<BuildT, ...> specialization carries a fixed-size
// Mask<3> mValueMask (512 bits / 8 uint64 words) at a fixed offset,
// regardless of how (or whether) values are stored. Unlike
// leafValues(), this needs no is_special / is_arithmetic gate — it
// binds unconditionally for every BuildT.
template<typename BuildT>
struct PyLeafActiveMasksBinder
{
    template<typename ClsT>
    static void apply(ClsT& cls)
    {
        using GridT = nanovdb::NanoGrid<BuildT>;
        using LeafT = nanovdb::NanoLeaf<BuildT>;
        using MaskT = nanovdb::Mask<3>;
        static_assert(sizeof(LeafT) % sizeof(uint64_t) == 0,
                      "leafActiveMasks() expresses the per-leaf stride in "
                      "uint64 words, so sizeof(NanoLeaf<BuildT>) must be a "
                      "multiple of sizeof(uint64_t)");
        using ViewT = nb::ndarray<nb::numpy, uint64_t, nb::shape<-1, 8>>;
        cls.def("leafActiveMasks",
            [](nb::handle py_self) -> Typed<ViewT> {
                auto& grid = nb::cast<GridT&>(py_self);
                const auto& tree = grid.tree();
                const uint32_t nLeaves = tree.template nodeCount<LeafT>();
                if (!grid.isBreadthFirst()) {
                    throw nb::value_error(
                        "leafActiveMasks() requires a breadth-first grid "
                        "layout; rebuild via "
                        "nanovdb.tools.createNanoGrid(...).");
                }
                // Same empty-grid convention as leafValues(): shape
                // (0, WORD_COUNT) backed by a dummy non-null pointer.
                LeafT* first = const_cast<LeafT*>(tree.getFirstLeaf());
                size_t  shape[2]   = {nLeaves, MaskT::WORD_COUNT};
                int64_t strides[2] = {
                    static_cast<int64_t>(sizeof(LeafT) / sizeof(uint64_t)),
                    1
                };
                void* data = (first != nullptr)
                    ? static_cast<void*>(first->data()->mValueMask.words())
                    : static_cast<void*>(&grid);
                return asTyped<ViewT>(nb::cast(
                    nb::ndarray<nb::numpy, uint64_t, nb::ndim<2>, nb::device::cpu>(
                        data, size_t(2), shape, py_self, strides),
                    nb::rv_policy::reference));
            },
            nb::keep_alive<0, 1>(),
            "Return a zero-copy (N_leaves, 8) uint64 NumPy view of every "
            "leaf's 512-bit active-value mask, in breadth-first leaf "
            "order. Bit n of leaf row `r` (word r[n // 64], bit n % 64) is "
            "set iff that leaf's n-th voxel is active — this is the same "
            "bit leaf.isActive(n) reads. Available for every BuildT "
            "(including Fp*, Index, Mask, bool, and Point) since every "
            "leaf layout carries a mask regardless of value storage, but "
            "only on breadth-first grids. Returns an empty (0, 8) array "
            "for grids with no leaves. The view keeps the grid alive. "
            "NOTE: this covers only leaf-resident voxels. A grid can also "
            "carry active *tiles* on internal (non-leaf) nodes — entire "
            "constant-value regions with no backing leaf — which this "
            "view does not see; summing its popcount will then read lower "
            "than grid.activeVoxelCount(). Use activeVoxelCount() for the "
            "true total.");
    }
};

// -------------------- grid.leafOrigins() / leafFirstOffsets() --------------------
//
// The rest of what a kernel needs to walk the leaves as arrays: where each
// leaf sits, and for index grids where its values start. Origins are computed
// (a leaf stores the min corner of its active bbox), offsets are a view.
template<typename BuildT>
struct PyLeafLayoutBinder
{
    template<typename ClsT>
    static void apply(ClsT& cls)
    {
        using GridT = nanovdb::NanoGrid<BuildT>;
        using LeafT = nanovdb::NanoLeaf<BuildT>;
        using OriginsT = nb::ndarray<nb::numpy, int32_t, nb::shape<-1, 3>, nb::c_contig>;
        cls.def("leafOrigins",
            [](const GridT& grid) -> Typed<OriginsT> {
                if (!grid.isBreadthFirst()) {
                    throw nb::value_error("leafOrigins() requires a breadth-first grid "
                                          "layout; rebuild via nanovdb.tools.createNanoGrid(...).");
                }
                const uint32_t nLeaves = grid.tree().template nodeCount<LeafT>();
                std::unique_ptr<int32_t[]> data(new int32_t[size_t(nLeaves) * 3]);
                if (const LeafT* leaves = grid.tree().getFirstLeaf()) {
                    for (uint32_t i = 0; i < nLeaves; ++i) {
                        const nanovdb::Coord origin = leaves[i].origin();
                        for (int k = 0; k < 3; ++k) data[3 * size_t(i) + k] = origin[k];
                    }
                }
                nb::capsule  owner(data.get(), [](void* p) noexcept { delete[] static_cast<int32_t*>(p); });
                const size_t shape[2] = {nLeaves, 3};
                return asTyped<OriginsT>(nb::cast(OriginsT(data.release(), 2, shape, owner)));
            },
            "Return a new (N_leaves, 3) int32 NumPy array of every leaf's origin, "
            "its minimum voxel coordinate, in breadth-first leaf order, so row r "
            "locates row r of leafValues() and leafActiveMasks(). Only on "
            "breadth-first grids.");

        if constexpr (nanovdb::BuildTraits<BuildT>::is_index) {
            static_assert(sizeof(LeafT) % sizeof(uint64_t) == 0,
                          "leafFirstOffsets() expresses the per-leaf stride in uint64 words");
            using ViewT = nb::ndarray<nb::numpy, const uint64_t, nb::shape<-1>>;
            cls.def("leafFirstOffsets",
                [](nb::handle py_self) -> Typed<ViewT> {
                    auto& grid = nb::cast<GridT&>(py_self);
                    if (!grid.isBreadthFirst()) {
                        throw nb::value_error("leafFirstOffsets() requires a breadth-first grid "
                                              "layout; rebuild via nanovdb.tools.createNanoGrid(...).");
                    }
                    const LeafT* first = grid.tree().getFirstLeaf();
                    size_t       shape[1] = {grid.tree().template nodeCount<LeafT>()};
                    int64_t      strides[1] = {int64_t(sizeof(LeafT) / sizeof(uint64_t))};
                    // Same empty-grid convention as leafValues().
                    const void* data = first ? static_cast<const void*>(&first->data()->mOffset)
                                             : static_cast<const void*>(&grid);
                    return asTyped<ViewT>(nb::cast(
                        nb::ndarray<nb::numpy, const uint64_t, nb::ndim<1>, nb::device::cpu>(
                            data, size_t(1), shape, py_self, strides),
                        nb::rv_policy::reference));
                },
                nb::keep_alive<0, 1>(),
                "Return a zero-copy, read-only (N_leaves,) uint64 NumPy view of every leaf's "
                "first value index, in breadth-first leaf order. In an OnIndex grid "
                "voxel n of a leaf has value index offset + (active voxels before n "
                "in the leaf's mask), if it is active; in an Index grid, offset + n. "
                "Only on breadth-first grids. The view keeps the grid alive.");
        }
    }
};

} // namespace pynanovdb

#endif
