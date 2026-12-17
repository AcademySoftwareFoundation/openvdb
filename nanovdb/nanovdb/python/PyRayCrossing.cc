// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#include "PyRayCrossing.h"

#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>

#include <nanovdb/NanoVDB.h>
#include <nanovdb/math/HDDA.h>
#include <nanovdb/math/Ray.h>
#include <nanovdb/util/ForEach.h>

#include <cstdint>
#include <memory>
#include <string>
#include <tuple>

namespace nb = nanobind;
using namespace nb::literals;
using namespace nanovdb;

namespace pynanovdb {

namespace {

// Rays are float, as nanovdb::math::zeroCrossing reports t as a float; a
// float64 NumPy array converts on the way in.
using RaysT = nb::ndarray<const float, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;

template<typename T>
using ColumnT = nb::ndarray<nb::numpy, T, nb::shape<-1>, nb::c_contig>;
using CoordsT = nb::ndarray<nb::numpy, int32_t, nb::shape<-1, 3>, nb::c_contig>;

// A NumPy array of n rows of Cols zeroed elements that owns its memory.
template<typename ArrayT, typename T, size_t Cols>
ArrayT newArray(size_t n)
{
    std::unique_ptr<T[]> data(new T[n * Cols]());
    nb::capsule          owner(data.get(), [](void* p) noexcept { delete[] static_cast<T*>(p); });
    const size_t         shape[2] = {n, Cols};
    return ArrayT(data.release(), Cols == 1 ? 1 : 2, shape, owner);
}

template<typename BuildT>
using CrossingsT = std::tuple<ColumnT<bool>, CoordsT, ColumnT<BuildT>, ColumnT<float>>;

// Runs math::isoCrossing (math::zeroCrossing when Iso is false) for each ray,
// in parallel, with the GIL released.
template<typename BuildT, bool Iso>
CrossingsT<BuildT> crossings(const NanoGrid<BuildT>& grid, const RaysT& origins, const RaysT& directions, BuildT iso,
                             const char* caller)
{
    const size_t n = origins.shape(0);
    if (directions.shape(0) != n)
        throw nb::value_error((std::string(caller) + ": origins and directions need the same number of rows").c_str());
    auto hit = newArray<ColumnT<bool>, bool, 1>(n);
    auto ijk = newArray<CoordsT, int32_t, 3>(n);
    auto val = newArray<ColumnT<BuildT>, BuildT, 1>(n);
    auto tim = newArray<ColumnT<float>, float, 1>(n);
    {
        nb::gil_scoped_release release;
        const float*           o = origins.data();
        const float*           d = directions.data();
        bool*                  hitOut = hit.data();
        int32_t*               ijkOut = ijk.data();
        BuildT*                valOut = val.data();
        float*                 timOut = tim.data();
        util::forEach(0, n, 1024, [&](const util::Range1D& r) {
            auto acc = grid.getAccessor();
            for (size_t i = r.begin(); i != r.end(); ++i) {
                math::Ray<float> ray(math::Vec3f(o[3 * i], o[3 * i + 1], o[3 * i + 2]),
                                     math::Vec3f(d[3 * i], d[3 * i + 1], d[3 * i + 2]));
                Coord  c;
                BuildT v = 0;
                float  t = 0;
                bool   h;
                if constexpr (Iso) h = math::isoCrossing(ray, acc, c, v, t, iso);
                else               h = math::zeroCrossing(ray, acc, c, v, t);
                hitOut[i] = h;
                if (h) {
                    ijkOut[3 * i] = c[0], ijkOut[3 * i + 1] = c[1], ijkOut[3 * i + 2] = c[2];
                    valOut[i] = v, timOut[i] = t;
                }
            }
        });
    }
    return {hit, ijk, val, tim};
}

constexpr const char* resultDoc =
    " origins and directions are (N, 3) float32 arrays in index space, as C++ "
    "takes a math::Ray<float> in index space; a direction need not be unit "
    "length. Returns (hit, ijk, v, t): hit is a bool array of N; where it is "
    "True, ijk (int32, (N, 3)) is the first active voxel past the crossing, v "
    "its value and t the ray parameter of the crossing, so origin + t * direction "
    "is the hit point. Elsewhere ijk, v and t are 0.";

template<typename BuildT> void defineFor(nb::module_& m)
{
    m.def(
        "zeroCrossing",
        [](const NanoGrid<BuildT>& grid, RaysT origins, RaysT directions) {
            return crossings<BuildT, false>(grid, origins, directions, BuildT(0), "zeroCrossing");
        },
        "grid"_a, "origins"_a, "directions"_a,
        (std::string("For each ray, march the grid's tree with an HDDA and find the first "
                     "sign change between active voxels, as nanovdb::math::zeroCrossing does "
                     "for one ray, e.g. a level set's surface.") + resultDoc).c_str());
    m.def(
        "isoCrossing",
        [](const NanoGrid<BuildT>& grid, RaysT origins, RaysT directions, BuildT iso) {
            return crossings<BuildT, true>(grid, origins, directions, iso, "isoCrossing");
        },
        "grid"_a, "origins"_a, "directions"_a, "iso"_a = BuildT(0),
        (std::string("For each ray, find the first crossing of the iso value between active "
                     "voxels, as nanovdb::math::isoCrossing does for one ray.") + resultDoc).c_str());
}

} // namespace

void defineRayCrossing(nb::module_& m)
{
    // math::zeroCrossing and isoCrossing static_assert a floating-point value type.
    defineFor<float>(m);
    defineFor<double>(m);
}

} // namespace pynanovdb
