// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
//
// Device functions that read a NanoVDB grid from a Numba CUDA kernel. The
// build compiles this file to relocatable PTX (nanovdb_numba.ptx), and
// nanovdb.numba declares each function to Numba, whose kernels link the PTX.
//
// Every function follows Numba's calling convention for foreign device
// functions: the result goes through the first pointer and the return value
// is a status, 0 for success. The grid is the device address that
// DeviceGrid.data() gives. Each call checks the grid's header, so a null
// address or a grid of another type aborts the kernel, as a failed device
// assert does. Each call starts at the root of the tree.

#include "NumbaTypes.h"

#include <nanovdb/NanoVDB.h>
#include <nanovdb/math/SampleFromVoxels.h>

#include <cstdint>

namespace {

using namespace pynanovdb::numba;

__device__ const nanovdb::GridData& gridDataOf(uint64_t grid)
{
    const auto* data = reinterpret_cast<const nanovdb::GridData*>(grid);
    if (data == nullptr || !data->isValid()) __trap();
    return *data;
}

template<typename BuildT>
__device__ const nanovdb::NanoTree<BuildT>& treeOf(uint64_t grid)
{
    const auto& data = gridDataOf(grid);
    if (data.mGridType != nanovdb::toGridType<BuildT>()) __trap();
    return reinterpret_cast<const nanovdb::NanoGrid<BuildT>&>(data).tree();
}

template<typename BuildT>
__device__ int getValue(typename NumbaValueOf<BuildT>::type* ret, uint64_t grid, int i, int j, int k)
{
    *ret = NumbaValueOf<BuildT>::from(treeOf<BuildT>(grid).getValue(nanovdb::Coord(i, j, k)));
    return 0;
}

template<typename BuildT>
__device__ int isActive(bool* ret, uint64_t grid, int i, int j, int k)
{
    *ret = treeOf<BuildT>(grid).isActive(nanovdb::Coord(i, j, k));
    return 0;
}

template<typename BuildT>
__device__ int sample(typename NumbaValueOf<BuildT>::type* ret, uint64_t grid,
                      SampleCoordT<BuildT> x, SampleCoordT<BuildT> y, SampleCoordT<BuildT> z)
{
    using Vec3T = nanovdb::math::Vec3<SampleCoordT<BuildT>>;
    const auto sampler = nanovdb::math::createSampler<1, nanovdb::NanoTree<BuildT>, false>(treeOf<BuildT>(grid));
    *ret = NumbaValueOf<BuildT>::from(sampler(Vec3T(x, y, z)));
    return 0;
}

template<typename BuildT>
__device__ int gradient(typename NumbaValue<nanovdb::math::Vec3<BuildT>>::type* ret, uint64_t grid,
                        BuildT x, BuildT y, BuildT z)
{
    const auto sampler = nanovdb::math::createSampler<1, nanovdb::NanoTree<BuildT>, false>(treeOf<BuildT>(grid));
    *ret = NumbaValue<nanovdb::math::Vec3<BuildT>>::from(sampler.gradient(nanovdb::math::Vec3<BuildT>(x, y, z)));
    return 0;
}

} // namespace

// getValue and isActive for every build type with a device grid.
#define NANOVDB_NUMBA_ACCESS(T, Suffix)                                                                  \
    extern "C" __device__ int nanovdb_numba_##Suffix##_getValue(NumbaValueOf<T>::type* ret,             \
                                                                uint64_t grid, int i, int j, int k)    \
    {                                                                                                    \
        return getValue<T>(ret, grid, i, j, k);                                                          \
    }                                                                                                    \
    extern "C" __device__ int nanovdb_numba_##Suffix##_isActive(bool* ret, uint64_t grid, int i, int j, int k) \
    {                                                                                                    \
        return isActive<T>(ret, grid, i, j, k);                                                          \
    }

#define NANOVDB_PY_FOR_EACH_SCALAR_BUILDT(T, Suffix, GridTypeEnum) NANOVDB_NUMBA_ACCESS(T, Suffix)
#define NANOVDB_PY_FOR_EACH_VECTOR_BUILDT(T, Suffix, AccessorName, GridTypeEnum) NANOVDB_NUMBA_ACCESS(T, Suffix)
#define NANOVDB_PY_FOR_EACH_HALF_BUILDT(T, Suffix, GridTypeEnum) NANOVDB_NUMBA_ACCESS(T, Suffix)
#define NANOVDB_PY_FOR_EACH_POINT_BUILDT(T, Suffix, GridTypeEnum) NANOVDB_NUMBA_ACCESS(T, Suffix)
#define NANOVDB_PY_FOR_EACH_READONLY_BUILDT(T, Suffix, GridTypeEnum) NANOVDB_NUMBA_ACCESS(T, Suffix)

// sample for the types the host samplers cover.
#define NANOVDB_PY_FOR_EACH_SAMPLEABLE_BUILDT(T, Suffix)                                                 \
    extern "C" __device__ int nanovdb_numba_##Suffix##_sample(NumbaValueOf<T>::type* ret, uint64_t grid, \
                                                              SampleCoordT<T> x, SampleCoordT<T> y,      \
                                                              SampleCoordT<T> z)                         \
    {                                                                                                    \
        return sample<T>(ret, grid, x, y, z);                                                            \
    }

#include "../BuildTypes.def"

#undef NANOVDB_PY_FOR_EACH_SCALAR_BUILDT
#undef NANOVDB_PY_FOR_EACH_VECTOR_BUILDT
#undef NANOVDB_PY_FOR_EACH_HALF_BUILDT
#undef NANOVDB_PY_FOR_EACH_POINT_BUILDT
#undef NANOVDB_PY_FOR_EACH_READONLY_BUILDT
#undef NANOVDB_PY_FOR_EACH_SAMPLEABLE_BUILDT
#undef NANOVDB_NUMBA_ACCESS

// gradient for the floating-point sampleable types, as the host sampler's
// gradient(): index space, from the trilinear reconstruction.
#define NANOVDB_NUMBA_GRADIENT(T, Suffix)                                                                \
    extern "C" __device__ int nanovdb_numba_##Suffix##_gradient(                                         \
        NumbaValue<nanovdb::math::Vec3<T>>::type* ret, uint64_t grid, T x, T y, T z)                     \
    {                                                                                                    \
        return gradient<T>(ret, grid, x, y, z);                                                          \
    }

NANOVDB_NUMBA_GRADIENT(float, Float)
NANOVDB_NUMBA_GRADIENT(double, Double)

#undef NANOVDB_NUMBA_GRADIENT

// The grid's index-to-world transform, the same for every build type. The F
// variants use the transform's single-precision copy, as in C++.
extern "C" __device__ int nanovdb_numba_worldToIndex(Tuple<double, 3>* ret, uint64_t grid, double x, double y, double z)
{
    *ret = NumbaValue<nanovdb::Vec3d>::from(gridDataOf(grid).applyInverseMap(nanovdb::Vec3d(x, y, z)));
    return 0;
}

extern "C" __device__ int nanovdb_numba_indexToWorld(Tuple<double, 3>* ret, uint64_t grid, double x, double y, double z)
{
    *ret = NumbaValue<nanovdb::Vec3d>::from(gridDataOf(grid).applyMap(nanovdb::Vec3d(x, y, z)));
    return 0;
}

extern "C" __device__ int nanovdb_numba_worldToIndexF(Tuple<float, 3>* ret, uint64_t grid, float x, float y, float z)
{
    *ret = NumbaValue<nanovdb::Vec3f>::from(gridDataOf(grid).applyInverseMapF(nanovdb::Vec3f(x, y, z)));
    return 0;
}

extern "C" __device__ int nanovdb_numba_indexToWorldF(Tuple<float, 3>* ret, uint64_t grid, float x, float y, float z)
{
    *ret = NumbaValue<nanovdb::Vec3f>::from(gridDataOf(grid).applyMapF(nanovdb::Vec3f(x, y, z)));
    return 0;
}
