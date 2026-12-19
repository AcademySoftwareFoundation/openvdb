// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifdef NANOVDB_USE_CUDA

#include "PyRayCrossing.h"
#include "PyCudaUtil.h"
#include "PyDeviceArray.h"
#include "PyDeviceGridHandle.h"
#include "PyStream.h"
#include "../PyDeviceGrid.h"

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#include <nanovdb/NanoVDB.h>
#include <nanovdb/math/HDDA.h>
#include <nanovdb/math/Ray.h>

#include <algorithm> // for std::max
#include <cstdint>
#include <string>
#include <tuple>

namespace nb = nanobind;
using namespace nb::literals;

namespace pynanovdb {

namespace {

using DeviceBufferT = nanovdb::cuda::Buffer<std::byte>;
using RaysT = nb::ndarray<const float, nb::shape<-1, 3>, nb::c_contig, nb::device::cuda>;
using CrossingsT = std::tuple<DeviceArray, DeviceArray, DeviceArray, DeviceArray>;

// One thread per ray; outputs are zeroed beforehand and written only on a hit.
template<typename BuildT, bool Iso>
__global__ void crossingKernel(const nanovdb::NanoGrid<BuildT>* grid, uint64_t n, const float* o, const float* d, BuildT iso,
                               bool* hitOut, int32_t* ijkOut, BuildT* valOut, float* timOut)
{
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    auto                           acc = grid->getAccessor();
    nanovdb::math::Ray<float>      ray(nanovdb::math::Vec3f(o[3 * i], o[3 * i + 1], o[3 * i + 2]),
                                       nanovdb::math::Vec3f(d[3 * i], d[3 * i + 1], d[3 * i + 2]));
    nanovdb::Coord                 c;
    BuildT                         v = 0;
    float                          t = 0;
    bool                           h;
    if constexpr (Iso) h = nanovdb::math::isoCrossing(ray, acc, c, v, t, iso);
    else               h = nanovdb::math::zeroCrossing(ray, acc, c, v, t);
    if (!h) return;
    hitOut[i] = true;
    ijkOut[3 * i] = c[0], ijkOut[3 * i + 1] = c[1], ijkOut[3 * i + 2] = c[2];
    valOut[i] = v, timOut[i] = t;
}

// A zeroed device buffer of count elements of T (at least one byte, so even an
// empty array has storage).
template<typename T>
DeviceBufferT zeroed(size_t count, cudaStream_t stream, const char* caller)
{
    const size_t  bytes = std::max<size_t>(count * sizeof(T), 1);
    DeviceBufferT buffer(stream, bytes, nanovdb::cuda::noInit);
    checkCuda(cudaMemsetAsync(buffer.data(), 0, bytes, stream), caller);
    return buffer;
}

template<typename BuildT, bool Iso>
CrossingsT crossings(const DeviceGrid<BuildT>& grid, const RaysT& origins, const RaysT& directions, BuildT iso,
                     StreamArg stream, const char* caller)
{
    const size_t n = origins.shape(0);
    if (directions.shape(0) != n)
        throw nb::value_error((std::string(caller) + ": origins and directions need the same number of rows").c_str());
    if (origins.device_id() != grid.device || directions.device_id() != grid.device)
        throw nb::value_error((std::string(caller) + ": the arrays must be on the grid's device").c_str());
    DeviceGridScope        scope(grid, caller);
    nb::gil_scoped_release release;
    const cudaStream_t     s = scope.stream(stream);
    auto                   hit = zeroed<bool>(n, s, caller);
    auto                   ijk = zeroed<int32_t>(3 * n, s, caller);
    auto                   val = zeroed<BuildT>(n, s, caller);
    auto                   tim = zeroed<float>(n, s, caller);
    if (n > 0) {
        constexpr unsigned threads = 128;
        const uint64_t     blocks = (n + threads - 1) / threads;
        if (blocks > uint64_t(INT32_MAX)) throw nb::value_error((std::string(caller) + ": too many rays for one launch").c_str());
        crossingKernel<BuildT, Iso><<<unsigned(blocks), threads, 0, s>>>(
            grid.grid(), n, origins.data(), directions.data(), iso, reinterpret_cast<bool*>(hit.data()),
            reinterpret_cast<int32_t*>(ijk.data()), reinterpret_cast<BuildT*>(val.data()), reinterpret_cast<float*>(tim.data()));
    }
    checkLaunch(caller);
    return {DeviceArray::owning<bool>(std::move(hit), {n}, grid.device, s, caller),
            DeviceArray::owning<int32_t>(std::move(ijk), {n, 3}, grid.device, s, caller),
            DeviceArray::owning<BuildT>(std::move(val), {n}, grid.device, s, caller),
            DeviceArray::owning<float>(std::move(tim), {n}, grid.device, s, caller)};
}

constexpr const char* resultDoc =
    " origins and directions are (N, 3) float32 CUDA arrays on the grid's device, in "
    "index space, as C++ takes a math::Ray<float> in index space; a direction need not "
    "be unit length. Returns (hit, ijk, v, t) as DeviceArrays: hit is bool (N); where "
    "it is True, ijk (int32, (N, 3)) is the first active voxel past the crossing, v its "
    "value and t the ray parameter of the crossing, so origin + t * direction is the hit "
    "point. Elsewhere ijk, v and t are 0. stream is a CUDA stream: an int cudaStream_t "
    "handle, a CuPy or PyTorch stream, or None for nanovdb.cuda.currentStream(). "
    "Queues the work on stream and returns without waiting for it; the arrays' "
    "exports order their consumers after it.";

template<typename BuildT> void defineFor(nb::module_& m)
{
    m.def(
        "zeroCrossing",
        [](const DeviceGrid<BuildT>& grid, RaysT origins, RaysT directions, StreamArg stream) {
            return crossings<BuildT, false>(grid, origins, directions, BuildT(0), stream, "zeroCrossing");
        },
        "grid"_a, "origins"_a, "directions"_a, "stream"_a = nb::none(),
        (std::string("For each ray, march the device grid's tree with an HDDA and find the "
                     "first sign change between active voxels, as nanovdb::math::zeroCrossing "
                     "does for one ray, e.g. a level set's surface.") + resultDoc).c_str());
    m.def(
        "isoCrossing",
        [](const DeviceGrid<BuildT>& grid, RaysT origins, RaysT directions, BuildT iso, StreamArg stream) {
            return crossings<BuildT, true>(grid, origins, directions, iso, stream, "isoCrossing");
        },
        "grid"_a, "origins"_a, "directions"_a, "iso"_a = BuildT(0), "stream"_a = nb::none(),
        (std::string("For each ray, find the first crossing of the iso value between active "
                     "voxels of the device grid, as nanovdb::math::isoCrossing does for one ray.") + resultDoc).c_str());
}

} // namespace

void defineDeviceRayCrossing(nb::module_& m)
{
    // math::zeroCrossing and isoCrossing static_assert a floating-point value type.
    defineFor<float>(m);
    defineFor<double>(m);
}

} // namespace pynanovdb

#endif // NANOVDB_USE_CUDA
