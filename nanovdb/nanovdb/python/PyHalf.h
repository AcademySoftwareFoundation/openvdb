// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_PYHALF_HAS_BEEN_INCLUDED
#define NANOVDB_PYHALF_HAS_BEEN_INCLUDED

// Python conversions for nanovdb::Half, which stores raw IEEE 754 binary16
// bits. Every translation unit that binds a Half-valued API must include this
// header, so that all of them see the same type_caster specialization.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include <nanovdb/NanoVDB.h>
#include <nanovdb/math/HalfLite.h>

NAMESPACE_BEGIN(NB_NAMESPACE)
NAMESPACE_BEGIN(detail)

// Converts to and from a Python float, rounding to nearest, ties to even, as
// numpy.float16 does.
template<> struct type_caster<nanovdb::Half>
{
    NB_TYPE_CASTER(nanovdb::Half, const_name("float"))

    // Narrows with round-to-odd: truncate toward zero, then set the lowest
    // mantissa bit if any bits were dropped. FloatToHalf then rounds the double
    // once, correctly, because float keeps more than two bits beyond half.
    static float toFloatRoundToOdd(double d) noexcept
    {
        // Beyond FLT_MAX the float cast is undefined, and half overflows anyway.
        // numeric_limits, not INFINITY: MSVC defines INFINITY as (float)(1e+300),
        // which nvcc rejects as an out-of-range conversion.
        constexpr float inf = std::numeric_limits<float>::infinity();
        if (std::fabs(d) > double(FLT_MAX)) return d > 0 ? inf : -inf;
        float f = static_cast<float>(d);
        if (std::isnan(d) || double(f) == d) return f;
        if (std::fabs(double(f)) > std::fabs(d)) f = std::nextafter(f, 0.0f);
        uint32_t bits;
        std::memcpy(&bits, &f, sizeof(f));
        bits |= 1u;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    }

    // FlagsT is uint8_t before nanobind 3 and uint32_t from 3 on.
    template<typename FlagsT>
    bool from_python(handle src, FlagsT flags, cleanup_list* cleanup) noexcept
    {
        make_caster<double> caster{};
        if (!caster.from_python(src, flags, cleanup)) return false;
        value.raw = nanovdb::math::FloatToHalf(toFloatRoundToOdd(caster.value));
        return true;
    }

    static handle from_cpp(const nanovdb::Half& h, rv_policy, cleanup_list*) noexcept
    {
        return PyFloat_FromDouble(double(nanovdb::math::HalfToFloat(h.raw)));
    }
};

// Lets nb::ndarray<nanovdb::Half> views appear as numpy.float16.
template<> struct dtype_traits<nanovdb::Half>
{
    static constexpr dlpack::dtype value{(uint8_t)dlpack::dtype_code::Float, 16, 1};
    static constexpr auto          name = const_name("float16");
};

NAMESPACE_END(detail)
NAMESPACE_END(NB_NAMESPACE)

#endif
