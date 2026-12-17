// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#include "PyNanoToOpenVDB.h"

#include <nanovdb/HostBuffer.h>
#include <nanobind/operators.h>
#ifdef NANOVDB_USE_OPENVDB
#include <nanovdb/tools/NanoToOpenVDB.h>
#include <nanobind/stl/shared_ptr.h>
#endif

namespace nb = nanobind;
using namespace nb::literals;
using namespace nanovdb;

namespace pynanovdb {

template<typename BufferT> void defineNanoToOpenVDB([[maybe_unused]] nb::module_& m)
{
#ifdef NANOVDB_USE_OPENVDB
    // Wrap nanoToOpenVDB into a lambda to workaround an MSVC compiler bug
    m.def(
        "nanoToOpenVDB", [](GridHandle<BufferT>& handle, uint32_t n){
            return tools::nanoToOpenVDB<BufferT>(handle, n);
        }, "handle"_a, "n"_a = 0,
        // Spelled out so the signature names the Python class: nanobind
        // otherwise renders the C++ type when openvdb is not yet imported.
        nb::sig("def nanoToOpenVDB(handle: nanovdb.GridHandle, n: int = 0) -> openvdb.GridBase"),
        "Convert the n-th grid of a GridHandle to an OpenVDB grid.");
#endif
}

template void defineNanoToOpenVDB<HostBuffer>(nb::module_&);

} // namespace pynanovdb
