// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_CUDA_PYPOINTSTOGRID_HAS_BEEN_INCLUDED
#define NANOVDB_CUDA_PYPOINTSTOGRID_HAS_BEEN_INCLUDED

#include <nanobind/nanobind.h>

namespace nb = nanobind;

namespace pynanovdb {

/// @brief Index-space voxel coordinates to a grid of BuildT (the legacy pointsToRGBA8Grid).
template<typename BuildT> void definePointsToGrid(nb::module_& m, const char* name);

/// @brief Index-space voxel coordinates to a grid of BuildT, with a voxel size and stream.
template<typename BuildT> void defineVoxelsToGrid(nb::module_& m, const char* name);

/// @brief World-space points (float or double) to a point grid.
template<typename ScalarT> void defineWorldPointsToGrid(nb::module_& m, const char* name);

} // namespace pynanovdb

#endif
