// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#include "PySignedFloodFill.h"
#include "PyCudaUtil.h"
#include "../PyDeviceGrid.h"

#include <nanovdb/tools/cuda/SignedFloodFill.cuh>

namespace nb = nanobind;
using namespace nb::literals;
using namespace nanovdb;

namespace pynanovdb {

template<typename BuildT> void defineSignedFloodFill(nb::module_& m, const char* name)
{
    m.def(
        name,
        [](const DeviceGrid<BuildT>& grid, bool verbose) {
            DeviceGuard guard(grid.device, "signedFloodFill");
            tools::cuda::signedFloodFill(grid.grid(), verbose);
        },
        "grid"_a,
        "verbose"_a = false,
        "Set the sign of the inactive values of a level set on the device from "
        "the active values around them, in place. Returns once done; call "
        "deviceDownload() to refresh the handle's host side.");
}

template void defineSignedFloodFill<float>(nb::module_&, const char*);
template void defineSignedFloodFill<double>(nb::module_&, const char*);

} // namespace pynanovdb
