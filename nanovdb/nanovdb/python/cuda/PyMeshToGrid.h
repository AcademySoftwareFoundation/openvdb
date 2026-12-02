// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_CUDA_PYMESHTOGRID_HAS_BEEN_INCLUDED
#define NANOVDB_CUDA_PYMESHTOGRID_HAS_BEEN_INCLUDED

#include <nanobind/nanobind.h>

namespace pynanovdb {

/// @brief Register meshToGrid, a triangle mesh to a narrow-band distance field,
///        on nanovdb.tools.cuda.
void defineMeshToGrid(nanobind::module_& m);

} // namespace pynanovdb

#endif
