// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifdef NANOVDB_USE_CUDA

#include "PyDeviceGridChecks.h"
#include "PyCudaUtil.h"
#include "PyDeviceGridHandle.h"
#include "PyStream.h"
#include "../PyBuildTypes.h"
#include "../PyDeviceGrid.h"

#include <nanovdb/tools/cuda/GridChecksum.cuh>
#include <nanovdb/tools/cuda/GridStats.cuh>
#include <nanovdb/tools/cuda/GridValidator.cuh>

#include <string>
#include <type_traits> // for std::is_same_v

namespace nb = nanobind;
using namespace nb::literals;
// Not `using namespace nanovdb`: these tools instantiate CUB, whose host stubs
// name `cuda::std::...` unqualified, which nanovdb::cuda would make ambiguous.

namespace pynanovdb {

namespace {

// The checksum tools work on GridData, so any device grid will do.
nanovdb::GridData* gridData(const DeviceGridBase& grid)
{
    return static_cast<nanovdb::GridData*>(grid.data);
}

struct IsValidOp
{
    template<typename BuildT>
    static bool known(const DeviceGridBase& grid, nanovdb::CheckMode mode, bool verbose, cudaStream_t stream)
    {
        return nanovdb::tools::cuda::isValid<BuildT>(static_cast<const nanovdb::NanoGrid<BuildT>*>(grid.data), mode, verbose, stream);
    }
    static bool unknown(const DeviceGridBase&, nanovdb::CheckMode, bool, cudaStream_t)
    {
        throw nb::type_error("isValid: unsupported grid type");
    }
};

// Matches the host updateGridStats: the special BuildTs other than bool have no
// value statistics, so they take only StatsMode.Disable and StatsMode.BBox.
// tools::cuda::GridStats does not support Half, so Half takes only Disable.
struct UpdateGridStatsOp
{
    template<typename BuildT>
    static void known(const DeviceGridBase& grid, nanovdb::tools::StatsMode mode, cudaStream_t stream)
    {
        if constexpr (std::is_same_v<BuildT, nanovdb::Half>) {
            if (mode == nanovdb::tools::StatsMode::Disable) return;
            throw nb::value_error("updateGridStats: device statistics are not supported for Half grids; "
                                  "update the host side with nanovdb.tools.updateGridStats and deviceUpload().");
        } else if constexpr (nanovdb::BuildTraits<BuildT>::is_special && !std::is_same_v<BuildT, bool>) {
            using ValueT = typename nanovdb::NanoGrid<BuildT>::ValueType;
            if (mode == nanovdb::tools::StatsMode::Disable) return;
            if (mode != nanovdb::tools::StatsMode::BBox) {
                throw nb::value_error("updateGridStats: this grid's BuildT (quantized, index, mask or point) has "
                                      "no value statistics; only StatsMode.Disable and StatsMode.BBox are supported.");
            }
            nanovdb::tools::cuda::GridStats<BuildT, nanovdb::tools::NoopStats<ValueT>> stats;
            stats.update(static_cast<nanovdb::NanoGrid<BuildT>*>(grid.data), stream);
        } else {
            nanovdb::tools::cuda::updateGridStats<BuildT>(static_cast<nanovdb::NanoGrid<BuildT>*>(grid.data), mode, stream);
        }
    }
    static void unknown(const DeviceGridBase&, nanovdb::tools::StatsMode, cudaStream_t)
    {
        throw nb::type_error("updateGridStats: unsupported grid type");
    }
};

// Writes the grid class into the device grid's header.
__global__ void setGridClassKernel(nanovdb::GridData* grid, nanovdb::GridClass gridClass)
{
    grid->mGridClass = gridClass;
}

} // namespace

void defineDeviceGridChecks(nb::module_& m)
{
    m.def(
        "isValid",
        [](const DeviceGridBase& grid, nanovdb::CheckMode mode, bool verbose, StreamArg stream) {
            DeviceGridScope scope(grid, "isValid");
            nb::gil_scoped_release release;
            // tools::cuda::isValid allocates its scratch string on the legacy default
            // stream but writes it on the stream given, which races on a non-blocking
            // stream. The answer needs a wait anyway: wait for stream, then check on
            // the legacy default stream.
            checkCuda(cudaStreamSynchronize(scope.stream(stream)), "isValid");
            return callPyBuildT<IsValidOp>(grid.type, grid, mode, verbose, cudaStream_t(0));
        },
        "grid"_a, "mode"_a, "verbose"_a = false, "stream"_a = nb::none(),
        "Device counterpart of nanovdb.tools.isValid: True iff the device grid passes "
        "the structural checks of mode and its stored checksum matches a fresh one. "
        "A Partial checksum, the default for every builder and tool, covers the "
        "header, tree and root only, even with mode CheckMode.Full; call "
        "updateChecksum(grid, CheckMode.Full) first to have node data verified. "
        "stream is a CUDA stream: an int cudaStream_t handle, a CuPy or PyTorch "
        "stream, or None for nanovdb.cuda.currentStream(). Returns once the work "
        "is done, since the answer is read on the host.");
    m.def(
        "evalChecksum",
        [](const DeviceGridBase& grid, nanovdb::CheckMode mode, StreamArg stream) {
            DeviceGridScope scope(grid, "evalChecksum");
            nb::gil_scoped_release release;
            return nanovdb::tools::cuda::evalChecksum(gridData(grid), mode, scope.stream(stream));
        },
        "grid"_a, "mode"_a = nanovdb::CheckMode::Default, "stream"_a = nb::none(),
        "Device counterpart of nanovdb.tools.evalChecksum: the Checksum of the device "
        "grid for mode, without storing it. stream is a CUDA stream: an int "
        "cudaStream_t handle, a CuPy or PyTorch stream, or None for "
        "nanovdb.cuda.currentStream(). Returns once the work is done, since the "
        "checksum is read on the host.");
    m.def(
        "validateChecksum",
        [](const DeviceGridBase& grid, nanovdb::CheckMode mode, StreamArg stream) {
            DeviceGridScope scope(grid, "validateChecksum");
            nb::gil_scoped_release release;
            return nanovdb::tools::cuda::validateChecksum(gridData(grid), mode, scope.stream(stream));
        },
        "grid"_a, "mode"_a = nanovdb::CheckMode::Default, "stream"_a = nb::none(),
        "Device counterpart of nanovdb.tools.validateChecksum: True iff the device "
        "grid's stored checksum matches a fresh one; an empty stored checksum is valid. "
        "stream is a CUDA stream: an int cudaStream_t handle, a CuPy or PyTorch "
        "stream, or None for nanovdb.cuda.currentStream(). Returns once the work is "
        "done, since the answer is read on the host.");
    m.def(
        "updateChecksum",
        [](const DeviceGridBase& grid, nanovdb::CheckMode mode, StreamArg stream) {
            DeviceGridScope scope(grid, "updateChecksum");
            nb::gil_scoped_release release;
            const cudaStream_t s = scope.stream(stream);
            nanovdb::tools::cuda::updateChecksum(gridData(grid), mode, s);
            checkLaunch("updateChecksum");
        },
        "grid"_a, "mode"_a, "stream"_a = nb::none(),
        "Device counterpart of nanovdb.updateChecksum: recompute and store the device "
        "grid's checksum for mode, in place. In modes beyond CheckMode.Half it "
        "first waits for the work already queued on stream, since it reads the grid's "
        "header on the host; it then queues the rest and returns without waiting for "
        "it. Call deviceDownload() to refresh the handle's host side.");
    m.def(
        "updateChecksum",
        [](const DeviceGridBase& grid, StreamArg stream) {
            DeviceGridScope scope(grid, "updateChecksum");
            nb::gil_scoped_release release;
            const cudaStream_t s = scope.stream(stream);
            nanovdb::tools::cuda::updateChecksum(gridData(grid), s);
            checkLaunch("updateChecksum");
        },
        "grid"_a, "stream"_a = nb::none(),
        "Recompute and store the device grid's checksum in the CheckMode of its current "
        "checksum, in place. It first waits for the work already queued on stream, "
        "since it reads the checksum and grid header on the host; it then queues the "
        "rest and returns without waiting for it. Call deviceDownload() to refresh the "
        "handle's host side.");
    m.def(
        "setGridClass",
        [](const DeviceGridBase& grid, nanovdb::GridClass gridClass, StreamArg stream) {
            if (!nanovdb::isValid(grid.type, gridClass)) {
                throw nb::value_error(("setGridClass: GridClass " + std::to_string(int(gridClass)) +
                                       " is not valid for this grid's type").c_str());
            }
            DeviceGridScope scope(grid, "setGridClass");
            nb::gil_scoped_release release;
            const cudaStream_t s = scope.stream(stream);
            setGridClassKernel<<<1, 1, 0, s>>>(gridData(grid), gridClass);
            finish(s, "setGridClass"); // raise the kernel's errors here: updateChecksum exits on them
            nanovdb::tools::cuda::updateChecksum(gridData(grid), s); // keeps the checksum's mode
            finish(s, "setGridClass");
        },
        "grid"_a, "gridClass"_a, "stream"_a = nb::none(),
        "Set the device grid's GridClass, e.g. GridClass.LevelSet for a float grid made "
        "by indexToGrid, and refresh its checksum in the mode it already has. Raises "
        "ValueError for a class the grid's type cannot have, e.g. LevelSet on an index "
        "grid. Returns once the work is done, since refreshing the checksum reads the "
        "grid's header on the host. Call deviceDownload() to refresh the handle's host "
        "side.");
    m.def(
        "updateGridStats",
        [](const DeviceGridBase& grid, nanovdb::tools::StatsMode mode, StreamArg stream) {
            DeviceGridScope scope(grid, "updateGridStats");
            nb::gil_scoped_release release;
            const cudaStream_t s = scope.stream(stream);
            callPyBuildT<UpdateGridStatsOp>(grid.type, grid, mode, s);
            checkLaunch("updateGridStats");
        },
        "grid"_a, "mode"_a = nanovdb::tools::StatsMode::Default, "stream"_a = nb::none(),
        "Device counterpart of nanovdb.tools.updateGridStats: recompute the device "
        "grid's bounding boxes and, for value grids, its statistics, in place. The "
        "checksum is not updated; call updateChecksum(grid) if it must stay valid. "
        "It first waits for the work already queued on stream, since it sizes the "
        "node manager on the host; it then queues the rest and returns without "
        "waiting for it. Call deviceDownload() to refresh the handle's host side.");
}

} // namespace pynanovdb

#endif // NANOVDB_USE_CUDA
