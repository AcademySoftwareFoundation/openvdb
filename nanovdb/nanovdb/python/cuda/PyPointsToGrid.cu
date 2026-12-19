// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#include "PyPointsToGrid.h"
#include "PyCudaUtil.h"
#include "PyDeviceGridHandle.h"
#include "PyStream.h"

#include <nanobind/ndarray.h>

#include <nanovdb/tools/cuda/PointsToGrid.cuh>

#include <climits> // for INT_MAX

namespace nb = nanobind;
using namespace nb::literals;

namespace pynanovdb {

class NdArrayCoordPtr
{
    const int32_t* data;
    int64_t        stride0, stride1;

public:
    __hostdev__ NdArrayCoordPtr(const int32_t* data, int64_t stride0, int64_t stride1)
        : data(data)
        , stride0(stride0)
        , stride1(stride1)
    {
    }
    __hostdev__ inline nanovdb::Coord operator[](size_t i) const
    {
        nanovdb::Coord::ValueType x = data[i * stride0 + 0 * stride1];
        nanovdb::Coord::ValueType y = data[i * stride0 + 1 * stride1];
        nanovdb::Coord::ValueType z = data[i * stride0 + 2 * stride1];
        return nanovdb::Coord(x, y, z);
    }
    __hostdev__ inline nanovdb::Coord operator*() const
    {
        size_t                    i = 0;
        nanovdb::Coord::ValueType x = data[i * stride0 + 0 * stride1];
        nanovdb::Coord::ValueType y = data[i * stride0 + 1 * stride1];
        nanovdb::Coord::ValueType z = data[i * stride0 + 2 * stride1];
        return nanovdb::Coord(x, y, z);
    }
};

// Dereferences to the world-space Vec3 at row i of an (N, 3) array, for pointsToGrid.
template<typename ScalarT>
class NdArrayVec3Ptr
{
    const ScalarT* data;
    int64_t        stride0, stride1;

public:
    using element_type = nanovdb::math::Vec3<ScalarT>;
    __hostdev__ NdArrayVec3Ptr(const ScalarT* data, int64_t stride0, int64_t stride1)
        : data(data)
        , stride0(stride0)
        , stride1(stride1)
    {
    }
    __hostdev__ inline element_type operator[](size_t i) const
    {
        return element_type(data[i * stride0], data[i * stride0 + stride1], data[i * stride0 + 2 * stride1]);
    }
    __hostdev__ inline element_type operator*() const { return (*this)[0]; }
};

namespace {

using CoordsT = nb::ndarray<const int32_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cuda>;

// Runs on the array's device and hands the result to a DeviceGridHandle once done.
template<typename MakeT>
DeviceGridHandle build(int device, StreamArg stream, const char* caller, MakeT&& make)
{
    DeviceGuard            guard(device, caller);
    nb::gil_scoped_release release;
    const cudaStream_t     s = toStream(stream, device, caller);
    auto                   handle = make(s);
    finish(s, caller);
    return DeviceGridHandle(std::move(handle), s, caller);
}

} // namespace

template<typename BuildT> void defineVoxelsToGrid(nb::module_& m, const char* name)
{
    m.def(
        name,
        [](CoordsT voxels, double voxelSize, StreamArg stream) {
            return build(voxels.device_id(), stream, "voxelsToGrid", [&](cudaStream_t s) {
                NdArrayCoordPtr coords(voxels.data(), voxels.stride(0), voxels.stride(1));
                return nanovdb::tools::cuda::voxelsToGrid<BuildT>(coords, voxels.shape(0), voxelSize,
                                                                  DeviceGridHandle::DeviceBufferT(), s);
            });
        },
        "voxels"_a, "voxelSize"_a = 1.0, "stream"_a = nb::none(),
        "Build a grid whose active voxels are the index-space coordinates in an (N, 3) "
        "int32 CUDA array, with voxelSize as its world size of a voxel. stream is a CUDA "
        "stream: an int cudaStream_t handle, a CuPy or PyTorch stream, or None for "
        "nanovdb.cuda.currentStream(). Returns a new "
        "DeviceGridHandle with only a device side, once the work is done.");
}

template<typename ScalarT> void defineWorldPointsToGrid(nb::module_& m, const char* name)
{
    m.def(
        name,
        [](nb::ndarray<const ScalarT, nb::shape<-1, 3>, nb::c_contig, nb::device::cuda> points, double voxelSize,
           StreamArg stream) {
            if (points.shape(0) > size_t(INT_MAX)) throw nb::value_error("pointsToGrid: more than INT_MAX points");
            return build(points.device_id(), stream, "pointsToGrid", [&](cudaStream_t s) {
                NdArrayVec3Ptr<ScalarT> ptr(points.data(), points.stride(0), points.stride(1));
                return nanovdb::tools::cuda::pointsToGrid(ptr, int(points.shape(0)), voxelSize, nanovdb::PointType::Default,
                                                          DeviceGridHandle::DeviceBufferT(), s);
            });
        },
        "points"_a, "voxelSize"_a, "stream"_a = nb::none(),
        "Build a point grid (PointGrid) from the world-space positions in an (N, 3) "
        "float32 or float64 CUDA array, with voxels of size voxelSize. The points are "
        "stored as blind data. stream is a CUDA stream: an int cudaStream_t handle, a "
        "CuPy or PyTorch stream, or None for nanovdb.cuda.currentStream(). Returns a "
        "new DeviceGridHandle with only a device side, once "
        "the work is done.");
}

template<typename BuildT> void definePointsToGrid(nb::module_& m, const char* name)
{
    m.def(
        name,
        [](CoordsT tensor, StreamArg stream) {
            return build(tensor.device_id(), stream, "pointsToGrid", [&](cudaStream_t s) {
                NdArrayCoordPtr                            points(tensor.data(), tensor.stride(0), tensor.stride(1));
                nanovdb::tools::cuda::PointsToGrid<BuildT> converter(1.0, nanovdb::Vec3d(0.0), s);
                return converter.getHandle(points, tensor.shape(0), DeviceGridHandle::DeviceBufferT());
            });
        },
        "tensor"_a, "stream"_a = nb::none(),
        "Rasterize the index-space coordinates in an (N, 3) int32 CUDA array. "
        "stream is a CUDA stream: an int cudaStream_t handle, a CuPy or PyTorch "
        "stream, or None for nanovdb.cuda.currentStream(). Returns a new "
        "DeviceGridHandle with only a device side, once the work is done.");
}

template void definePointsToGrid<nanovdb::math::Rgba8>(nb::module_&, const char*);
template void defineVoxelsToGrid<nanovdb::ValueOnIndex>(nb::module_&, const char*);
template void defineVoxelsToGrid<nanovdb::ValueIndex>(nb::module_&, const char*);
template void defineWorldPointsToGrid<float>(nb::module_&, const char*);
template void defineWorldPointsToGrid<double>(nb::module_&, const char*);

} // namespace pynanovdb
