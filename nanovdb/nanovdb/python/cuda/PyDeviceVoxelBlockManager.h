// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_CUDA_PYDEVICEVOXELBLOCKMANAGER_HAS_BEEN_INCLUDED
#define NANOVDB_CUDA_PYDEVICEVOXELBLOCKMANAGER_HAS_BEEN_INCLUDED

#include <nanobind/nanobind.h>

namespace pynanovdb {

/// @brief Register the device VoxelBlockManager on nanovdb.tools.cuda:
///        DeviceVoxelBlockManagerHandle, buildVoxelBlockManager,
///        gatherBoxStencil, gatherBoxStencilColumns and activeVoxelCoords.
void defineDeviceVoxelBlockManager(nanobind::module_& m);

} // namespace pynanovdb

#endif
