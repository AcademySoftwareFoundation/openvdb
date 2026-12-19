// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#include "PySignedFloodFill.h"
#include "PyCudaUtil.h"
#include "PyDeviceGridHandle.h"
#include "PyStream.h"
#include "../PyDeviceGrid.h"

#include <cstdint> // for uintptr_t

#include <nanovdb/tools/cuda/SignedFloodFill.cuh>

namespace nb = nanobind;
using namespace nb::literals;
using namespace nanovdb;

namespace pynanovdb {

template<typename BuildT> void defineSignedFloodFill(nb::module_& m, const char* name)
{
    m.def(
        name,
        [](const DeviceGrid<BuildT>& grid, bool verbose, StreamArg stream) {
            DeviceGridScope        scope(grid, "signedFloodFill");
            nb::gil_scoped_release release;
            const cudaStream_t     s = scope.stream(stream);
            tools::cuda::signedFloodFill(grid.grid(), verbose, s);
            checkLaunch("signedFloodFill");
        },
        "grid"_a,
        "verbose"_a = false,
        "stream"_a = nb::none(),
        "Set the sign of the inactive values of a level set on the device from "
        "the active values around them, in place. stream is a CUDA stream: an int "
        "cudaStream_t handle, a CuPy or PyTorch stream, or None for "
        "nanovdb.cuda.currentStream(). Returns once the work is done, since the "
        "fill processes the root's tiles on the host. Call deviceDownload() to "
        "refresh the handle's host side.");
}

template void defineSignedFloodFill<float>(nb::module_&, const char*);
template void defineSignedFloodFill<double>(nb::module_&, const char*);

} // namespace pynanovdb
