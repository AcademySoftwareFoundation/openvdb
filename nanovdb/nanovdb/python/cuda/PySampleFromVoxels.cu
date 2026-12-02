// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#include "PySampleFromVoxels.h"
#include "PyCudaUtil.h"
#include "../PyDeviceGrid.h"

#include <nanobind/ndarray.h>

#include <cstdint> // for UINT32_MAX

#include <nanovdb/NanoVDB.h>
#include <nanovdb/math/SampleFromVoxels.h>

namespace nb = nanobind;
using namespace nb::literals;
using namespace nanovdb;

namespace {

template<typename BuildT> __global__ void sampleFromVoxels(unsigned int numPoints, const BuildT* points, const NanoGrid<BuildT>* d_grid, BuildT* values)
{
    using TreeT = NanoTree<BuildT>;
    using Vec3T = math::Vec3<BuildT>;

    for (unsigned int i = threadIdx.x + blockIdx.x * blockDim.x; i < numPoints; i += blockDim.x * gridDim.x) {
        Vec3T worldPos(points[3 * i], points[3 * i + 1], points[3 * i + 2]);
        Vec3T indexPos = d_grid->worldToIndex(worldPos);

        math::SampleFromVoxels<TreeT, 1, false> sampler(d_grid->tree());
        values[i] = sampler(indexPos);
    }
}

template<typename BuildT>
__global__ void sampleFromVoxels(unsigned int numPoints, const BuildT* points, const NanoGrid<BuildT>* d_grid, BuildT* values, BuildT* gradients)
{
    using TreeT = NanoTree<BuildT>;
    using Vec3T = math::Vec3<BuildT>;

    for (unsigned int i = threadIdx.x + blockIdx.x * blockDim.x; i < numPoints; i += blockDim.x * gridDim.x) {
        Vec3T worldPos(points[3 * i], points[3 * i + 1], points[3 * i + 2]);
        Vec3T indexPos = d_grid->worldToIndex(worldPos);

        math::SampleFromVoxels<TreeT, 1, false> sampler(d_grid->tree());
        values[i] = sampler(indexPos);

        // voxelSize() returns Vec3d; explicit conversion to Vec3T preserves the existing
        // "compute reciprocal in double, then narrow to BuildT" semantics.
        Vec3T inv2Dx = Vec3T((BuildT).5 / d_grid->voxelSize());
        Vec3T gradient = Vec3T(sampler(indexPos + Vec3T(1, 0, 0)) - sampler(indexPos - Vec3T(1, 0, 0)),
                               sampler(indexPos + Vec3T(0, 1, 0)) - sampler(indexPos - Vec3T(0, 1, 0)),
                               sampler(indexPos + Vec3T(0, 0, 1)) - sampler(indexPos - Vec3T(0, 0, 1))) *
                         inv2Dx;
        gradients[3 * i] = gradient[0];
        gradients[3 * i + 1] = gradient[1];
        gradients[3 * i + 2] = gradient[2];
    }
}

} // namespace

namespace pynanovdb {

namespace {

template<typename BuildT>
using PointsT = nb::ndarray<BuildT, nb::shape<-1, 3>, nb::c_contig, nb::device::cuda>;
template<typename BuildT>
using ValuesT = nb::ndarray<BuildT, nb::shape<-1>, nb::c_contig, nb::device::cuda>;

// Checks that the outputs hold a row per point and that every array is on the
// grid's device; returns the number of points.
template<typename BuildT, typename... OutputsT>
unsigned int checkInputs(const PointsT<BuildT>& points, const DeviceGrid<BuildT>& grid, const OutputsT&... outputs)
{
    if (points.shape(0) > UINT32_MAX) throw nb::value_error("sampleFromVoxels: more than 2^32 - 1 points");
    if (((outputs.shape(0) < points.shape(0)) || ...))
        throw nb::value_error("sampleFromVoxels: values and gradients need a row per point");
    if (points.device_id() != grid.device || ((outputs.device_id() != grid.device) || ...))
        throw nb::value_error("sampleFromVoxels: the arrays must be on the grid's device");
    return static_cast<unsigned int>(points.shape(0));
}

constexpr unsigned int numThreads = 128;

unsigned int blocksFor(unsigned int numPoints) { return (numPoints + numThreads - 1) / numThreads; }

void finish()
{
    checkCuda(cudaGetLastError(), "sampleFromVoxels");
    checkCuda(cudaStreamSynchronize(0), "sampleFromVoxels");
}

} // namespace

template<typename BuildT> void defineSampleFromVoxels(nb::module_& m, const char* name)
{
    m.def(
        name,
        [](PointsT<BuildT> points, const DeviceGrid<BuildT>& grid, ValuesT<BuildT> values) {
            const unsigned int numPoints = checkInputs(points, grid, values);
            if (numPoints == 0) return;
            DeviceGuard guard(grid.device, "sampleFromVoxels");
            sampleFromVoxels<<<blocksFor(numPoints), numThreads>>>(numPoints, points.data(), grid.grid(), values.data());
            finish();
        },
        "points"_a,
        "grid"_a,
        "values"_a,
        "Trilinearly sample the device grid at each world-space point (an (N, 3) "
        "CUDA array) into values (N or more entries). Returns once done.");
    m.def(
        name,
        [](PointsT<BuildT> points, const DeviceGrid<BuildT>& grid, ValuesT<BuildT> values, PointsT<BuildT> gradients) {
            const unsigned int numPoints = checkInputs(points, grid, values, gradients);
            if (numPoints == 0) return;
            DeviceGuard guard(grid.device, "sampleFromVoxels");
            sampleFromVoxels<<<blocksFor(numPoints), numThreads>>>(numPoints, points.data(), grid.grid(), values.data(), gradients.data());
            finish();
        },
        "points"_a,
        "grid"_a,
        "values"_a,
        "gradients"_a,
        "Trilinearly sample the device grid and its world-space gradient at each "
        "world-space point into values (N or more) and gradients ((N or more, 3)). "
        "Returns once done.");
}

template void defineSampleFromVoxels<float>(nb::module_&, const char*);
template void defineSampleFromVoxels<double>(nb::module_&, const char*);

} // namespace pynanovdb
