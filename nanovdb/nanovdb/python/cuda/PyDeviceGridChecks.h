// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_CUDA_PYDEVICEGRIDCHECKS_HAS_BEEN_INCLUDED
#define NANOVDB_CUDA_PYDEVICEGRIDCHECKS_HAS_BEEN_INCLUDED

#include <nanobind/nanobind.h>

namespace pynanovdb {

/// @brief Register the device validation, checksum and statistics tools
///        (isValid, evalChecksum, validateChecksum, updateChecksum,
///        setGridClass, updateGridStats) on nanovdb.tools.cuda.
void defineDeviceGridChecks(nanobind::module_& m);

} // namespace pynanovdb

#endif
