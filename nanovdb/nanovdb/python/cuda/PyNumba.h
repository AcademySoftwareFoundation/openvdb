// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_CUDA_PYNUMBA_HAS_BEEN_INCLUDED
#define NANOVDB_CUDA_PYNUMBA_HAS_BEEN_INCLUDED

#ifdef NANOVDB_USE_CUDA

#include <nanobind/nanobind.h>

namespace pynanovdb {

/// @brief Defines nanovdb.numba, the Numba declarations of the device
///        functions in nanovdb_numba.ptx, which sits beside @a extension.
void defineNumbaModule(nanobind::module_& extension, nanobind::module_& m);

} // namespace pynanovdb

#endif // NANOVDB_USE_CUDA

#endif // NANOVDB_CUDA_PYNUMBA_HAS_BEEN_INCLUDED
