// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

#if defined(NANOVDB_USE_OPENVDB)

#ifndef _USE_MATH_DEFINES
#define _USE_MATH_DEFINES
#endif
#include <cmath>
#include <chrono>

#include <openvdb/openvdb.h>

#include <nanovdb/tools/NanoToOpenVDB.h>

#include "common.h"

using BufferT = nanovdb::HostBuffer; // the handle lives in host memory; the CUDA side deep-copies it to the device

openvdb::GridBase::Ptr nanoToOpenVDB(nanovdb::GridHandle<BufferT>& handle);

void runOpenVDB(nanovdb::GridHandle<BufferT>& handle, int /*numIterations*/, int /*numPoints*/, BufferT& /*positionBuffer*/, BufferT& /*velocityBuffer*/)
{
    auto srcGrid = nanovdb::tools::nanoToOpenVDB(handle);
    std::cout << "Exporting to OpenVDB grid[" << srcGrid->getName() << "]...\n";

    // Not yet implemented...
}

#endif