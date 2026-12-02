// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_PYHALF_HAS_BEEN_INCLUDED
#define NANOVDB_PYHALF_HAS_BEEN_INCLUDED

// Python conversions for nanovdb::Half, which stores raw IEEE 754 binary16
// bits. Every translation unit that binds a Half-valued API must include this
// header, so that all of them see the same type_caster specialization.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <nanovdb/NanoVDB.h>
#include <nanovdb/math/HalfLite.h>

NAMESPACE_BEGIN(NB_NAMESPACE)
NAMESPACE_BEGIN(detail)

// Converts to and from a Python float. FloatToHalf rounds to nearest, ties to
// even, as NumPy's float16 does.
template<> struct type_caster<nanovdb::Half>
{
    NB_TYPE_CASTER(nanovdb::Half, const_name("float"))

    // FlagsT is uint8_t before nanobind 3 and uint32_t from 3 on.
    template<typename FlagsT>
    bool from_python(handle src, FlagsT flags, cleanup_list* cleanup) noexcept
    {
        make_caster<float> caster;
        if (!caster.from_python(src, flags, cleanup)) return false;
        value.raw = nanovdb::math::FloatToHalf(caster.value);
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
