// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_PYRAYCROSSING_HAS_BEEN_INCLUDED
#define NANOVDB_PYRAYCROSSING_HAS_BEEN_INCLUDED

#include <nanobind/nanobind.h>

namespace nb = nanobind;

namespace pynanovdb {

/// @brief Binds math::zeroCrossing and math::isoCrossing over arrays of rays
///        into the math submodule.
void defineRayCrossing(nb::module_& m);

} // namespace pynanovdb

#endif
