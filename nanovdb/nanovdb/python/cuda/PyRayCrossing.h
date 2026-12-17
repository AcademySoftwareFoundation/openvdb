// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_CUDA_PYRAYCROSSING_HAS_BEEN_INCLUDED
#define NANOVDB_CUDA_PYRAYCROSSING_HAS_BEEN_INCLUDED

#include <nanobind/nanobind.h>

namespace nb = nanobind;

namespace pynanovdb {

/// @brief Binds math::zeroCrossing and math::isoCrossing over CUDA arrays of
///        rays, one thread per ray, into tools.cuda.
void defineDeviceRayCrossing(nb::module_& m);

} // namespace pynanovdb

#endif
