// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#include "PyTools.h"

#include <nanovdb/NanoVDB.h>
#include <nanovdb/HostBuffer.h>

#include "PyGridStats.h"
#include "PyCreateNanoGrid.h"
#include "PyPrimitives.h"
#include "PyGridChecksum.h"
#include "PyGridValidator.h"
#include "PyNanoToOpenVDB.h"
#ifdef NANOVDB_USE_CUDA
#include "cuda/PyPointsToGrid.h"
#include "cuda/PySampleFromVoxels.h"
#include "cuda/PyRayCrossing.h"
#include "cuda/PySignedFloodFill.h"
#include "cuda/PyDeviceGridChecks.h"
#include "cuda/PyInjectData.h"
#include "cuda/PyDeviceGridOps.h"
#include "cuda/PyMeshToGrid.h"
#include "cuda/PyDeviceVoxelBlockManager.h"
#endif

namespace nb = nanobind;
using namespace nanovdb;

namespace pynanovdb {

void defineToolsModule(nb::module_& m)
{
    defineUpdateChecksum(m);
    defineValidateGrids<HostBuffer>(m);

    defineStatsMode(m);

    defineGridStatsModule(m);
    defineGridValidatorModule(m);
    defineEvalChecksumModule(m);

    defineCreateNanoGridConversions(m);

    definePrimitives(m);

#ifdef NANOVDB_USE_OPENVDB
    defineOpenToNanoVDB<HostBuffer>(m);
    defineNanoToOpenVDB<HostBuffer>(m);
#endif

#ifdef NANOVDB_USE_CUDA
    nb::module_ cudaModule = m.def_submodule("cuda");
    cudaModule.doc() = "CUDA tools for device grids. Each function that runs GPU work takes a "
                       "stream argument (see nanovdb.cuda). Functions that write only into "
                       "grids or arrays the caller already holds queue their work on that "
                       "stream and return without waiting for it, as do zeroCrossing, "
                       "isoCrossing and buildVoxelBlockManager: the DeviceArrays they return "
                       "carry the stream through DLPack and the CUDA array interface. Functions "
                       "that return a new DeviceGridHandle or a value read on the host wait for "
                       "the work to finish, because the host needs the result's size or value. "
                       "A few in-place tools read the grid on the host partway through, so "
                       "they wait as well: signedFloodFill and setGridClass, and updateChecksum "
                       "and updateGridStats for the work queued before them. The "
                       "VoxelBlockManager tools wait once per grid, to check it for empty "
                       "leaves. Each docstring says whether it waits. The create* primitives "
                       "build their grids on the host and run no GPU work.";

    defineDeviceValidateGrids(m);

    defineDevicePrimitives(cudaModule);

    defineSignedFloodFill<float>(cudaModule, "signedFloodFill");
    defineSignedFloodFill<double>(cudaModule, "signedFloodFill");

    definePointsToGrid<math::Rgba8>(cudaModule, "pointsToRGBA8Grid");
    defineVoxelsToGrid<ValueOnIndex>(cudaModule, "voxelsToOnIndexGrid");
    defineVoxelsToGrid<ValueIndex>(cudaModule, "voxelsToIndexGrid");
    defineWorldPointsToGrid<float>(cudaModule, "pointsToGrid");
    defineWorldPointsToGrid<double>(cudaModule, "pointsToGrid");

    defineSampleFromVoxels<float>(cudaModule, "sampleFromVoxels");
    defineSampleFromVoxels<double>(cudaModule, "sampleFromVoxels");
    defineDeviceRayCrossing(cudaModule);

    defineDeviceGridChecks(cudaModule);
    defineInjectData(cudaModule);
    defineDeviceGridOps(cudaModule);
    defineMeshToGrid(cudaModule);
    defineDeviceVoxelBlockManager(cudaModule);
#endif
}

} // namespace pynanovdb
