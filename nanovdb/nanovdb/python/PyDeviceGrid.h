// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_PYDEVICEGRID_HAS_BEEN_INCLUDED
#define NANOVDB_PYDEVICEGRID_HAS_BEEN_INCLUDED

#include <nanovdb/NanoVDB.h>

#include <cstdint> // for uint64_t
#include <memory> // for std::shared_ptr
#include <utility> // for std::move

namespace pynanovdb {

/// @brief The device side of a DeviceGridHandle (see cuda/PyDeviceGridHandle.h).
class DeviceStorage;

/// @brief A grid on a CUDA device as Python sees it: its device pointer and
///        what is known about it without reading device memory.
/// @details Python binds no method that reads grid memory, and only tools.cuda
///          functions take a device grid, so a device grid cannot reach host
///          code and a host grid cannot reach a kernel. It shares the device
///          storage of the handle it came from, so the grid stays valid after
///          that handle is reset or replaced, and tools wait for a transfer of
///          that storage left running by sync=False before using it.
struct DeviceGridBase
{
    void*                          data = nullptr; // non-const: the in-place tools write the grid
    int                            device = -1; // CUDA device that holds the grid
    nanovdb::GridType              type = nanovdb::GridType::Unknown;
    uint64_t                       size = 0; // bytes, without padding
    std::shared_ptr<DeviceStorage> storage;
};

/// @brief A device grid of known BuildT, for the tools.cuda functions that need the value type.
template<typename BuildT>
struct DeviceGrid : DeviceGridBase
{
    DeviceGrid(nanovdb::NanoGrid<BuildT>* grid, int device, nanovdb::GridType type, uint64_t size,
               std::shared_ptr<DeviceStorage> storage)
        : DeviceGridBase{grid, device, type, size, std::move(storage)}
    {
        NANOVDB_ASSERT(type == nanovdb::toGridType<BuildT>());
    }

    nanovdb::NanoGrid<BuildT>* grid() const { return static_cast<nanovdb::NanoGrid<BuildT>*>(data); }
};

} // namespace pynanovdb

#endif // NANOVDB_PYDEVICEGRID_HAS_BEEN_INCLUDED
