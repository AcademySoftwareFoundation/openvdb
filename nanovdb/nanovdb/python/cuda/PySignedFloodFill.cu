// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#include "PySignedFloodFill.h"
#include "PyCudaUtil.h"
#include "PyDeviceGridHandle.h"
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
        [](const DeviceGrid<BuildT>& grid, bool verbose, uintptr_t stream) {
            DeviceGridScope        scope(grid, "signedFloodFill");
            nb::gil_scoped_release release;
            const cudaStream_t     s = toStream(stream, grid.device, "signedFloodFill");
            tools::cuda::signedFloodFill(grid.grid(), verbose, s);
            finish(s, "signedFloodFill");
        },
        "grid"_a,
        "verbose"_a = false,
        "stream"_a = 0,
        "Set the sign of the inactive values of a level set on the device from "
        "the active values around them, in place. stream is a CUDA stream "
        "handle as an int (0 for the default stream). Returns once done; call "
        "deviceDownload() to refresh the handle's host side.");
}

template void defineSignedFloodFill<float>(nb::module_&, const char*);
template void defineSignedFloodFill<double>(nb::module_&, const char*);

} // namespace pynanovdb
