// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifdef NANOVDB_USE_CUDA

#include "PyMeshToGrid.h"
#include "PyCudaUtil.h"
#include "PyDeviceArray.h"
#include "PyDeviceGridHandle.h"
#include "PyStream.h"

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <nanovdb/tools/cuda/MeshToGrid.cuh>

#include <algorithm> // for std::min
#include <climits> // for INT_MAX, INT_MIN
#include <cmath> // for std::isfinite
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

namespace nb = nanobind;
using namespace nb::literals;
// Not `using namespace nanovdb`: MeshToGrid instantiates CUB, whose host stubs
// name `cuda::std::...` unqualified, which nanovdb::cuda would make ambiguous.

namespace pynanovdb {

namespace {

using DeviceBufferT = DeviceGridHandle::DeviceBufferT;

// Writes the smallest and largest of @a count indices into range[0] and range[1].
__global__ void indexRangeKernel(const int32_t* indices, size_t count, int32_t* range)
{
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(blockDim.x) * gridDim.x) {
        atomicMin(&range[0], indices[i]);
        atomicMax(&range[1], indices[i]);
    }
}

// The triangles index the points on the device, so an index outside
// [0, pointCount) would read out of bounds.
void requireIndicesInRange(const int32_t* indices, size_t count, uint32_t pointCount, cudaStream_t stream)
{
    if (count == 0) return;
    DeviceBufferT   buffer(stream, 2 * sizeof(int32_t), nanovdb::cuda::noInit);
    int32_t*        range = reinterpret_cast<int32_t*>(buffer.data());
    const int32_t   initial[2] = {INT_MAX, INT_MIN};
    checkCuda(cudaMemcpyAsync(range, initial, sizeof(initial), cudaMemcpyHostToDevice, stream), "meshToGrid");
    constexpr unsigned threads = 256;
    const unsigned     blocks = unsigned(std::min<size_t>((count + threads - 1) / threads, 4096));
    indexRangeKernel<<<blocks, threads, 0, stream>>>(indices, count, range);
    int32_t result[2];
    checkCuda(cudaMemcpyAsync(result, range, sizeof(result), cudaMemcpyDeviceToHost, stream), "meshToGrid");
    finish(stream, "meshToGrid");
    if (result[0] < 0 || uint32_t(result[1]) >= pointCount) {
        throw nb::value_error(("meshToGrid: triangles must index the " + std::to_string(pointCount) +
                               " points, but they range over [" + std::to_string(result[0]) + ", " +
                               std::to_string(result[1]) + "]").c_str());
    }
}

void requirePositiveFinite(double value, const char* name)
{
    if (!(value > 0) || !std::isfinite(value))
        throw nb::value_error((std::string("meshToGrid: ") + name + " must be positive and finite").c_str());
}

} // namespace

void defineMeshToGrid(nb::module_& m)
{
    m.def(
        "meshToGrid",
        [](nb::ndarray<const float, nb::shape<-1, 3>, nb::c_contig, nb::device::cuda>   points,
           nb::ndarray<const int32_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cuda> triangles, double voxelSize,
           float halfWidth, const std::string& gridName, StreamArg stream) {
            requirePositiveFinite(voxelSize, "voxelSize");
            requirePositiveFinite(halfWidth, "halfWidth");
            if (points.device_id() != triangles.device_id())
                throw nb::value_error("meshToGrid: points and triangles must be on the same device");
            if (points.shape(0) > UINT32_MAX || triangles.shape(0) > UINT32_MAX)
                throw nb::value_error("meshToGrid: more than 2^32 - 1 points or triangles");
            const int device = points.device_id();

            // Built with the points' device current, as their events require.
            std::optional<DeviceGridHandle> handle;
            std::optional<DeviceArray>      distances;
            {
                DeviceGuard            guard(device, "meshToGrid");
                nb::gil_scoped_release release;
                const cudaStream_t     s = toStream(stream, device, "meshToGrid");
                const uint32_t         pointCount = uint32_t(points.shape(0));
                requireIndicesInRange(triangles.data(), 3 * triangles.shape(0), pointCount, s);
                nanovdb::Map map;
                map.set(voxelSize, nanovdb::Vec3d(0.0), 1.0);
                nanovdb::tools::cuda::MeshToGrid<nanovdb::ValueOnIndex> converter(
                    reinterpret_cast<const nanovdb::Vec3f*>(points.data()), pointCount,
                    reinterpret_cast<const nanovdb::Vec3i*>(triangles.data()), uint32_t(triangles.shape(0)), map, s);
                converter.setNarrowBandWidth(halfWidth);
                if (!gridName.empty()) converter.setGridName(gridName);
                converter.setChecksum(nanovdb::CheckMode::Default);
                auto result = converter.getHandleAndUDF(DeviceBufferT(), DeviceBufferT());
                finish(s, "meshToGrid");
                const size_t count = result.second.size() / sizeof(float);
                handle.emplace(std::move(result.first), s, "meshToGrid");
                distances.emplace(DeviceArray::owning<float>(std::move(result.second), {count}, device, s, "meshToGrid"));
            }
            return nb::make_tuple(std::move(*handle), std::move(*distances));
        },
        "points"_a, "triangles"_a, "voxelSize"_a = 1.0, "halfWidth"_a = 3.0, "gridName"_a = "", "stream"_a = nb::none(),
        "Rasterize a triangle mesh into a narrow band of unsigned distances on the "
        "device. points is an (N, 3) float32 CUDA array of world-space vertices and "
        "triangles an (M, 3) int32 CUDA array of vertex indices. Returns (handle, "
        "distances): a DeviceGridHandle with an OnIndex grid of the narrow band, and a "
        "float32 DeviceArray with a row per value index, row k holding the world-space "
        "distance at the voxel with index k and row 0 the background, halfWidth * "
        "voxelSize. Pass both to indexToGrid to make a float grid. voxelSize is the "
        "world size of a voxel and halfWidth the half-width of the band in voxels. "
        "stream is a CUDA stream: an int cudaStream_t handle, a CuPy or PyTorch "
        "stream, or None for nanovdb.cuda.currentStream(). Returns once the work is done.");
}

} // namespace pynanovdb

#endif // NANOVDB_USE_CUDA
