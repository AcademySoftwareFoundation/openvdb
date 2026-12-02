// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_CUDA_PYINJECTDATA_HAS_BEEN_INCLUDED
#define NANOVDB_CUDA_PYINJECTDATA_HAS_BEEN_INCLUDED

#include <nanobind/nanobind.h>

namespace pynanovdb {

/// @brief Register inject, injectPredicateToMask and injectGridMask, which move
///        sidecar data and masks between OnIndex device grids, on nanovdb.tools.cuda.
void defineInjectData(nanobind::module_& m);

} // namespace pynanovdb

#endif
