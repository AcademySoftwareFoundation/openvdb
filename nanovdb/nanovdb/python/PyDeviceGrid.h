// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_PYDEVICEGRID_HAS_BEEN_INCLUDED
#define NANOVDB_PYDEVICEGRID_HAS_BEEN_INCLUDED

#include <nanovdb/NanoVDB.h>

#include <cstdint> // for uint64_t

namespace pynanovdb {

/// @brief A grid on a CUDA device as Python sees it: its device pointer and
///        what is known about it without reading device memory.
/// @details Python binds no method that reads grid memory, and only tools.cuda
///          functions take a device grid, so a device grid cannot reach host
///          code and a host grid cannot reach a kernel. Non-owning: the
///          binding that returns one keeps its DeviceGridHandle alive.
struct DeviceGridBase
{
    void*             data = nullptr;
    int               device = -1; // CUDA device that holds the grid
    nanovdb::GridType type = nanovdb::GridType::Unknown;
    uint64_t          size = 0; // bytes, without padding
};

/// @brief A device grid of known BuildT, for the tools.cuda functions that need the value type.
template<typename BuildT>
struct DeviceGrid : DeviceGridBase
{
    DeviceGrid(nanovdb::NanoGrid<BuildT>* grid, int device, nanovdb::GridType type, uint64_t size)
        : DeviceGridBase{grid, device, type, size}
    {
    }

    nanovdb::NanoGrid<BuildT>* grid() const { return static_cast<nanovdb::NanoGrid<BuildT>*>(data); }
};

} // namespace pynanovdb

#endif // NANOVDB_PYDEVICEGRID_HAS_BEEN_INCLUDED
