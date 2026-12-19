// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#include "PyVoxelBlockManager.h"
#include "PyTyped.h"

#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>

#include <nanovdb/NanoVDB.h>
#include <nanovdb/HostBuffer.h>
#include <nanovdb/tools/VoxelBlockManager.h>
#include <nanovdb/util/Util.h>

#include <memory>
#include <string>
#include <type_traits>
#include <utility>

namespace nb = nanobind;
using namespace nb::literals;
using namespace nanovdb;
using nanovdb::tools::VoxelBlockManager;
using nanovdb::tools::VoxelBlockManagerBase;
using nanovdb::tools::VoxelBlockManagerHandle;
using nanovdb::tools::buildVoxelBlockManager;

namespace pynanovdb {

// ----------------------- Log2BlockWidth dispatch --------------------------
//
// Log2BlockWidth is a compile-time template parameter on every VBM helper.
// We expose it to Python as a runtime int and dispatch via a switch that
// instantiates the four useful widths (BlockWidth = 64, 128, 256, 512).
// Larger widths are not bound by default; callers who need them can add a
// new case below.

template<typename F>
static auto dispatchLog2BlockWidth(int log2BlockWidth, F&& fn)
{
    switch (log2BlockWidth) {
        case 6: return fn(std::integral_constant<int, 6>{});
        case 7: return fn(std::integral_constant<int, 7>{});
        case 8: return fn(std::integral_constant<int, 8>{});
        case 9: return fn(std::integral_constant<int, 9>{});
        default:
            throw nb::value_error(
                "VoxelBlockManager: log2BlockWidth must be 6, 7, 8, or 9 "
                "(BlockWidth = 64, 128, 256, or 512). Larger widths are not "
                "bound in Python by default.");
    }
}

// PyVBMHandle wraps the C++ VoxelBlockManagerHandle and carries the
// log2BlockWidth the handle was built with. The C++ handle does NOT store
// log2BlockWidth itself, so without this wrapper the Python binding would
// have to ask the caller every time — which the user can lie about and
// trigger out-of-bounds reads of the metadata buffers. Storing it once at
// build time and consulting it in every accessor closes that hole.
struct PyVBMHandle
{
    VoxelBlockManagerHandle<HostBuffer> handle;
    int                                 log2BlockWidth = 6;

    PyVBMHandle() = default;
    PyVBMHandle(VoxelBlockManagerHandle<HostBuffer>&& h, int lbw) noexcept
        : handle(std::move(h)), log2BlockWidth(lbw) {}

    PyVBMHandle(const PyVBMHandle&)            = delete;
    PyVBMHandle& operator=(const PyVBMHandle&) = delete;
    PyVBMHandle(PyVBMHandle&&)                 = default;
    PyVBMHandle& operator=(PyVBMHandle&&)      = default;

    uint64_t blockCount()  const { return handle.blockCount(); }
    uint64_t firstOffset() const { return handle.firstOffset(); }
    uint64_t lastOffset()  const { return handle.lastOffset(); }
    void     reset()             { handle.reset(); }
    int      blockWidth()    const { return 1 << log2BlockWidth; }
    int      jumpMapLength() const { return 1 << (log2BlockWidth - 6); }
};

// ----------------------- decodeInverseMaps helper -------------------------
//
// Common implementation used by both the free function and the
// handle.decodeBlock(i) method. Allocates fresh leafIndex (uint32) and
// voxelOffset (uint16) NumPy arrays of length BlockWidth and fills them.
template<int Log2BlockWidth>
static nb::object pyDecodeInverseMapsImpl(const NanoGrid<ValueOnIndex>& grid,
                                          uint32_t firstLeafID,
                                          const uint64_t* jumpMap,
                                          uint64_t blockFirstOffset)
{
    constexpr int BlockWidth    = 1 << Log2BlockWidth;
    constexpr int JumpMapLength =
        VoxelBlockManagerBase<Log2BlockWidth>::JumpMapLength;

    // The C++ decodeInverseMaps iterates leafID = firstLeafID ..
    // firstLeafID + nExtraLeaves, where nExtraLeaves is the popcount of
    // this block's jumpMap (each set bit marks an additional leaf
    // boundary crossed within the block). If the jumpMap is corrupt or
    // was built against a different grid, the loop could read past
    // tree.getFirstNode<0>(). Pre-compute the upper bound and validate
    // it against grid.tree().nodeCount(0) before any allocation.
    uint32_t nExtraLeaves = 0;
    for (int i = 0; i < JumpMapLength; ++i)
        nExtraLeaves += util::countOn(jumpMap[i]);
    const uint32_t nLeaves = grid.tree().nodeCount(0);
    if (uint64_t(firstLeafID) + uint64_t(nExtraLeaves) >= nLeaves) {
        throw nb::value_error(
            "decodeInverseMaps: firstLeafID + popcount(jumpMap) would "
            "index past grid.tree().nodeCount(0) — the jumpMap is "
            "either corrupt or was paired with a different grid.");
    }

    // The C++ kernel intersects each visited leaf's active-index range with
    // the block window [blockFirstOffset, blockFirstOffset + BlockWidth) and
    // assumes the ranges overlap; a leaf that ends before the window makes
    // the intersection length underflow into a huge copy. Reject that here.
    const auto* leaves = grid.tree().template getFirstNode<0>();
    const uint64_t blockEnd = blockFirstOffset + uint64_t(BlockWidth);
    for (uint32_t leafID = firstLeafID; leafID <= firstLeafID + nExtraLeaves; ++leafID) {
        const uint64_t leafFirst = leaves[leafID].data()->firstOffset();
        if (leafFirst >= blockEnd) break;
        if (leafFirst + leaves[leafID].valueMask().countOn() <= blockFirstOffset) {
            throw nb::value_error(
                "decodeInverseMaps: blockFirstOffset lies outside the "
                "active-index range of the leaves selected by firstLeafID "
                "and jumpMap.");
        }
    }

    // Each call allocates fresh BlockWidth-sized output arrays for the
    // leaf-index and voxel-offset results. We use plain new[] (rather than
    // a numpy-allocated buffer) because the produced ndarrays are returned
    // by reference and Python owns them via the capsule deleters below —
    // when the ndarray is destroyed, the capsule's deleter runs delete[].
    //
    // The raw pointers live in std::unique_ptr until the matching capsule
    // has been constructed; that way if the second allocation, the
    // decodeInverseMaps call, or either capsule construction throws, the
    // unique_ptr unwinds the half-built state cleanly. After a capsule
    // takes ownership we release() so the unique_ptr no longer double-frees.
    std::unique_ptr<uint32_t[]> leafIndex(new uint32_t[BlockWidth]);
    std::unique_ptr<uint16_t[]> voxelOffset(new uint16_t[BlockWidth]);

    using VBM = VoxelBlockManager<Log2BlockWidth>;
    {
        // Release the GIL around the pure-C++ decode kernel — the heavy part,
        // and the only part of this helper that touches no Python objects. The
        // GIL is re-acquired on scope exit (including during exception unwind)
        // before the capsules / ndarrays below are constructed.
        nb::gil_scoped_release release;
        VBM::template decodeInverseMaps<ValueOnIndex>(
            &grid, firstLeafID, jumpMap, blockFirstOffset,
            leafIndex.get(), voxelOffset.get());
    }

    // nb::capsule wraps the raw pointer + matching delete[] so it can serve
    // as the ndarray's owner — the capsule lives as long as the ndarray and
    // its destruction runs the deleter.
    nb::capsule leafOwner(leafIndex.get(),
        [](void* p) noexcept { delete[] static_cast<uint32_t*>(p); });
    auto* leafRaw = leafIndex.release();
    nb::capsule offsetOwner(voxelOffset.get(),
        [](void* p) noexcept { delete[] static_cast<uint16_t*>(p); });
    auto* offsetRaw = voxelOffset.release();

    size_t shape[1] = {static_cast<size_t>(BlockWidth)};
    nb::ndarray<nb::numpy, uint32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>
        leafArr(leafRaw, size_t(1), shape, leafOwner);
    nb::ndarray<nb::numpy, uint16_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>
        offsetArr(offsetRaw, size_t(1), shape, offsetOwner);
    return nb::make_tuple(
        nb::cast(leafArr,   nb::rv_policy::reference),
        nb::cast(offsetArr, nb::rv_policy::reference));
}

// ------------------- VoxelBlockManagerHandle binding ----------------------

// Signature annotations: the OnIndexGrid parameter (checked by
// castOnIndexGrid), the zero-copy views and the decoded (leafIndex,
// voxelOffset) pair.
using OnIndexGridArg = TypedHandle<NanoGrid<ValueOnIndex>>;
using FirstLeafIDView = nb::ndarray<nb::numpy, uint32_t, nb::shape<-1>>;
using JumpMapView = nb::ndarray<nb::numpy, uint64_t, nb::shape<-1, -1>>;
using DecodedMaps = std::tuple<nb::ndarray<nb::numpy, uint32_t, nb::shape<-1>>,
                               nb::ndarray<nb::numpy, uint16_t, nb::shape<-1>>>;

static const NanoGrid<ValueOnIndex>* castOnIndexGrid(nb::handle py_grid,
                                                    const char* fn_name)
{
    if (!nb::isinstance<NanoGrid<ValueOnIndex>>(py_grid)) {
        std::string msg(fn_name);
        msg += ": grid must be a NanoVDB grid of build type ValueOnIndex (OnIndexGrid)";
        throw nb::type_error(msg.c_str());
    }
    return &nb::cast<const NanoGrid<ValueOnIndex>&>(py_grid);
}

static void defineHandle(nb::module_& toolsModule)
{
    nb::class_<PyVBMHandle>(toolsModule, "VoxelBlockManagerHandle",
        "Owns the firstLeafID / jumpMap metadata buffers backing a "
        "VoxelBlockManager. Constructed by nanovdb.tools.buildVoxelBlockManager.")
        .def(nb::init<>(),
             "Construct an empty VoxelBlockManagerHandle with no buffers.")
        .def("blockCount",  &PyVBMHandle::blockCount,
             "Number of voxel blocks managed by this handle.")
        .def("firstOffset", &PyVBMHandle::firstOffset,
             "Sequential voxel index of the first active voxel covered "
             "by this handle (1 by default when the handle covers the "
             "full grid).")
        .def("lastOffset",  &PyVBMHandle::lastOffset,
             "Sequential voxel index of the last active voxel covered "
             "by this handle.")
        .def("reset",       &PyVBMHandle::reset,
             "Release this handle's buffers and reset it to the empty state.")
        .def_prop_ro("log2BlockWidth", [](const PyVBMHandle& h) { return h.log2BlockWidth; },
            "The log2BlockWidth this handle was built with. The jumpMap "
            "and decodeBlock outputs derive their shapes from this value.")
        .def_prop_ro("blockWidth", &PyVBMHandle::blockWidth,
            "BlockWidth = 1 << log2BlockWidth (64, 128, 256, or 512).")
        .def_prop_ro("jumpMapLength", &PyVBMHandle::jumpMapLength,
            "JumpMapLength = BlockWidth / 64 (1, 2, 4, or 8).")
        .def(
            "__bool__",
            [](const PyVBMHandle& h) { return h.blockCount() > 0; },
            nb::is_operator())
        // Zero-copy view of the (blockCount,) firstLeafID array.
        .def("firstLeafID",
            [](nb::handle py_self) -> Typed<FirstLeafIDView> {
                auto& h = nb::cast<PyVBMHandle&>(py_self);
                size_t shape[1] = {static_cast<size_t>(h.blockCount())};
                // A default-constructed or reset() handle has a null
                // hostFirstLeafID(); we still return an empty (0,) ndarray
                // so callers don't have to branch on a None sentinel. The
                // dummy non-null pointer (the handle itself) keeps nanobind
                // happy; nothing is read since the leading shape is 0.
                uint32_t* raw = h.handle.hostFirstLeafID();
                void* data = (raw != nullptr) ? static_cast<void*>(raw)
                                              : static_cast<void*>(&h);
                return asTyped<FirstLeafIDView>(nb::cast(
                    nb::ndarray<nb::numpy, uint32_t, nb::ndim<1>,
                                nb::c_contig, nb::device::cpu>(
                        data, size_t(1), shape, py_self),
                    nb::rv_policy::reference));
            },
            nb::keep_alive<0, 1>(),
            "Return a zero-copy (blockCount,) uint32 NumPy view of the "
            "firstLeafID array. Returns an empty (0,) array on a "
            "default-constructed or reset() handle. The view keeps this "
            "handle alive.")
        // jumpMap is uint64_t[blockCount * JumpMapLength]. JumpMapLength is
        // determined by the log2BlockWidth recorded on the handle, not by
        // the caller — that way the returned view always covers exactly the
        // allocated buffer, with no risk of OOB reads.
        .def("jumpMap",
            [](nb::handle py_self) -> Typed<JumpMapView> {
                auto& h = nb::cast<PyVBMHandle&>(py_self);
                size_t shape[2] = {static_cast<size_t>(h.blockCount()),
                                   static_cast<size_t>(h.jumpMapLength())};
                // Same null-buffer guard as firstLeafID(): a
                // default-constructed / reset() handle has a null
                // hostJumpMap(); return an empty (0, jumpMapLength)
                // ndarray rather than passing nullptr to nanobind.
                uint64_t* raw = h.handle.hostJumpMap();
                void* data = (raw != nullptr) ? static_cast<void*>(raw)
                                              : static_cast<void*>(&h);
                return asTyped<JumpMapView>(nb::cast(
                    nb::ndarray<nb::numpy, uint64_t, nb::ndim<2>,
                                nb::c_contig, nb::device::cpu>(
                        data, size_t(2), shape, py_self),
                    nb::rv_policy::reference));
            },
            nb::keep_alive<0, 1>(),
            "Return a zero-copy (blockCount, jumpMapLength) uint64 NumPy "
            "view of the jumpMap. The shape is determined by the "
            "log2BlockWidth the handle was built with. Returns an empty "
            "(0, jumpMapLength) array on a default-constructed or reset() "
            "handle. The view keeps this handle alive.")
        // Decode the inverse maps for a single block of this VBM. The
        // log2BlockWidth is taken from the handle, so the caller cannot
        // request a width that doesn't match what was built.
        .def("decodeBlock",
            [](PyVBMHandle& self,
               OnIndexGridArg py_grid,
               uint64_t blockIndex) -> Typed<DecodedMaps> {
                const auto* grid = castOnIndexGrid(py_grid,
                    "VoxelBlockManagerHandle.decodeBlock");
                if (blockIndex >= self.blockCount()) {
                    throw nb::index_error(
                        "VoxelBlockManagerHandle.decodeBlock(blockIndex): "
                        "blockIndex out of range [0, blockCount).");
                }
                // A slot still holding the build's sentinel (nLeaves), or a
                // leaf id past this grid's leaves (e.g. a handle built for a
                // different grid), would index past tree.getFirstNode<0>().
                const uint32_t firstLeafID =
                    self.handle.hostFirstLeafID()[blockIndex];
                const uint32_t nLeaves = grid->tree().nodeCount(0);
                if (firstLeafID >= nLeaves) {
                    throw nb::value_error(
                        "VoxelBlockManagerHandle.decodeBlock: this block's "
                        "firstLeafID is past the grid's leaves; was the handle "
                        "built for this grid?");
                }
                return asTyped<DecodedMaps>(dispatchLog2BlockWidth(self.log2BlockWidth, [&](auto W) {
                    constexpr int LBW = decltype(W)::value;
                    constexpr int BlockWidth = 1 << LBW;
                    constexpr int JumpMapLength =
                        VoxelBlockManagerBase<LBW>::JumpMapLength;
                    const uint64_t blockFirstOffset =
                        self.firstOffset() + blockIndex * BlockWidth;
                    return pyDecodeInverseMapsImpl<LBW>(
                        *grid,
                        firstLeafID,
                        self.handle.hostJumpMap() + blockIndex * JumpMapLength,
                        blockFirstOffset);
                }));
            },
            "grid"_a, "blockIndex"_a,
            "Decode the inverse maps for the blockIndex-th block of this "
            "VBM. Returns (leaf_index, voxel_offset) uint32 / uint16 NumPy "
            "arrays of length BlockWidth = 1<<log2BlockWidth, using the "
            "log2BlockWidth the handle was built with.");
}

// ------------------- buildVoxelBlockManager binding -----------------------

static void defineBuild(nb::module_& toolsModule)
{
    toolsModule.def("buildVoxelBlockManager",
        [](OnIndexGridArg py_grid,
           int log2BlockWidth,
           uint64_t firstOffset,
           uint64_t lastOffset,
           uint64_t nBlocks) -> PyVBMHandle {
            const auto* grid = castOnIndexGrid(py_grid, "buildVoxelBlockManager");
            // The C++ implementation only NANOVDB_ASSERTs these preconditions,
            // which makes them no-ops in release builds. Validate them here
            // so Python callers get a clear error instead of UB / abort.
            if (!grid->isSequential()) {
                throw nb::value_error(
                    "buildVoxelBlockManager: grid must satisfy "
                    "grid.isSequential() (fixed-size, breadth-first node "
                    "layout). NanoVDB grids constructed via "
                    "tools.createNanoGridOnIndex satisfy this by default.");
            }
            if (!tools::isVoxelBlockManagerCompatible(grid, lastOffset)) {
                throw nb::value_error(
                    "buildVoxelBlockManager: the grid's leaves must hold its value "
                    "indices 1..lastOffset back to back, so it can have no active "
                    "tiles, no empty leaves, and no tile or stats values between "
                    "leaves. Convert a source without active tiles, such as a level "
                    "set, with tools.createNanoGridOnIndex(src, includeStats=False, "
                    "includeTiles=False).");
            }
            return dispatchLog2BlockWidth(log2BlockWidth, [&](auto W) {
                constexpr int LBW = decltype(W)::value;
                using Base = VoxelBlockManagerBase<LBW>;
                constexpr uint64_t BlockWidth    = Base::BlockWidth;
                constexpr uint64_t JumpMapLength = Base::JumpMapLength;
                // firstOffset must be 1 (mod BlockWidth). The single-arg
                // C++ helper would normalize a zero input to 1; we do the
                // same here so the in-place builder below sees a valid
                // value. Validate the nonzero case ourselves.
                if (firstOffset != 0 &&
                    ((firstOffset - 1) & (BlockWidth - 1)) != 0) {
                    throw nb::value_error(
                        "buildVoxelBlockManager: firstOffset must satisfy "
                        "firstOffset == 1 (mod BlockWidth). Pass 0 (the "
                        "default) to let the implementation use 1.");
                }
                if (firstOffset == 0) firstOffset = 1;
                if (lastOffset  == 0) lastOffset  = grid->activeVoxelCount();
                if (lastOffset < firstOffset) return PyVBMHandle();
                // Capacity must hold at least ceil((last - first + 1) /
                // BlockWidth) blocks; otherwise the handle's lastOffset
                // would advertise more coverage than blockCount allows
                // and decodeBlock would silently truncate. The formula
                // below equals the ceil() above when BlockWidth is a
                // power of two.
                const uint64_t minBlocks =
                    (lastOffset - firstOffset + BlockWidth) >> LBW;
                if (nBlocks != 0 && nBlocks < minBlocks) {
                    std::string msg(
                        "buildVoxelBlockManager: nBlocks must be at "
                        "least ceil((lastOffset - firstOffset + 1) / "
                        "BlockWidth) = ");
                    msg += std::to_string(minBlocks);
                    msg += ". Pass 0 (the default) to use the minimum "
                           "required capacity.";
                    throw nb::value_error(msg.c_str());
                }
                if (nBlocks == 0) nBlocks = minBlocks;
                // Allocate the metadata buffers ourselves so firstLeafID can be
                // prefilled with a sentinel (nLeaves) before the in-place
                // builder runs: HostBuffer::create() returns uninitialized
                // memory, and a slot the builder never wrote then trips the
                // decodeBlock guard instead of holding an arbitrary leaf id.
                auto firstLeafIDBuf = HostBuffer::create(
                    nBlocks * sizeof(uint32_t));
                auto jumpMapBuf = HostBuffer::create(
                    nBlocks * JumpMapLength * sizeof(uint64_t));
                const uint32_t nLeaves = grid->tree().nodeCount(0);
                {
                    uint32_t* slots = static_cast<uint32_t*>(
                        firstLeafIDBuf.data());
                    for (uint64_t i = 0; i < nBlocks; ++i) {
                        slots[i] = nLeaves;
                    }
                }
                VoxelBlockManagerHandle<HostBuffer> handle(
                    std::move(firstLeafIDBuf), std::move(jumpMapBuf),
                    nBlocks, firstOffset, lastOffset);
                // In-place builder zeros the jumpMap itself and only
                // touches firstLeafID slots it actually visits. Release the
                // GIL around it — it's pure C++ (touches no Python objects)
                // and may parallelize internally via util::forEach.
                {
                    nb::gil_scoped_release release;
                    buildVoxelBlockManager<LBW, HostBuffer>(grid, handle);
                }
                return PyVBMHandle(std::move(handle), LBW);
            });
        },
        "grid"_a,
        "log2BlockWidth"_a = 6,
        "firstOffset"_a = 0,
        "lastOffset"_a = 0,
        "nBlocks"_a = 0,
        "Build a host-side VoxelBlockManager from an OnIndexGrid. "
        "log2BlockWidth selects the per-block active-voxel count "
        "(6=64, 7=128, 8=256, 9=512). Pass 0 for firstOffset / "
        "lastOffset / nBlocks to use the full grid (first active "
        "voxel through grid.activeVoxelCount(), minimum block count). "
        "firstOffset, if nonzero, must satisfy firstOffset == 1 "
        "(mod BlockWidth). The grid's leaves must hold its value indices "
        "1..lastOffset back to back (no active tiles, no tile or stats "
        "values between leaves); otherwise raises ValueError.");
}

// --------------------- decodeInverseMaps binding --------------------------

static void defineDecode(nb::module_& toolsModule)
{
    toolsModule.def("decodeInverseMaps",
        [](OnIndexGridArg py_grid,
           uint32_t firstLeafID,
           nb::ndarray<const uint64_t, nb::ndim<1>,
                       nb::c_contig, nb::device::cpu> jumpMap,
           uint64_t blockFirstOffset,
           int log2BlockWidth) -> Typed<DecodedMaps> {
            const auto* grid = castOnIndexGrid(py_grid, "decodeInverseMaps");
            // The C++ helper indexes tree.getFirstNode<0>()[firstLeafID]
            // without a bounds check, so a stray firstLeafID leads to an
            // OOB read. Validate up front. (We also require isSequential();
            // getFirstNode only makes sense on a sequential tree.)
            if (!grid->isSequential()) {
                throw nb::value_error(
                    "decodeInverseMaps: grid must satisfy "
                    "grid.isSequential().");
            }
            const uint32_t nLeaves = grid->tree().nodeCount(0);
            if (firstLeafID >= nLeaves) {
                throw nb::index_error(
                    "decodeInverseMaps: firstLeafID out of range "
                    "[0, grid.tree().nodeCount(0)).");
            }
            return asTyped<DecodedMaps>(dispatchLog2BlockWidth(log2BlockWidth, [&](auto W) {
                constexpr int LBW = decltype(W)::value;
                constexpr int JumpMapLength =
                    VoxelBlockManagerBase<LBW>::JumpMapLength;
                if (jumpMap.shape(0) != JumpMapLength) {
                    std::string msg("decodeInverseMaps: jumpMap must have "
                                    "length JumpMapLength = ");
                    msg += std::to_string(JumpMapLength);
                    msg += " for log2BlockWidth=";
                    msg += std::to_string(LBW);
                    throw nb::value_error(msg.c_str());
                }
                return pyDecodeInverseMapsImpl<LBW>(
                    *grid, firstLeafID, jumpMap.data(),
                    blockFirstOffset);
            }));
        },
        "grid"_a,
        "firstLeafID"_a,
        "jumpMap"_a,
        "blockFirstOffset"_a,
        "log2BlockWidth"_a = 6,
        "Decode the inverse maps for a single voxel block of an OnIndexGrid. "
        "Returns a (leaf_index, voxel_offset) tuple of fresh NumPy arrays of "
        "length BlockWidth = 1<<log2BlockWidth. jumpMap must have length "
        "BlockWidth/64. firstLeafID must be in [0, grid.tree().nodeCount(0)).");
}

void defineVoxelBlockManagerModule(nb::module_& toolsModule)
{
    defineHandle(toolsModule);
    defineBuild(toolsModule);
    defineDecode(toolsModule);
}

} // namespace pynanovdb
