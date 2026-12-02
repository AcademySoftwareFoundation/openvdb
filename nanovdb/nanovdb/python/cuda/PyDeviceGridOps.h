// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_CUDA_PYDEVICEGRIDOPS_HAS_BEEN_INCLUDED
#define NANOVDB_CUDA_PYDEVICEGRIDOPS_HAS_BEEN_INCLUDED

#include <nanobind/nanobind.h>

namespace pynanovdb {

/// @brief Register the device tools that return a new DeviceGridHandle on
///        nanovdb.tools.cuda: dilateGrid, coarsenGrid, refineGrid, pruneGrid,
///        mergeGrids, addBlindData and indexToGrid.
void defineDeviceGridOps(nanobind::module_& m);

} // namespace pynanovdb

#endif
