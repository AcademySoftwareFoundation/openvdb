// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifndef NANOVDB_PYTYPED_H_HAS_BEEN_INCLUDED
#define NANOVDB_PYTYPED_H_HAS_BEEN_INCLUDED

// Type annotations for bindings that build their result as an nb::object
// (a value that may be None, or whose Python class is chosen at run time).
// Returning Typed<T> instead of nb::object changes nothing at run time; it
// makes the signature, and the generated .pyi stubs, name T rather than
// object. T only has to have a type caster name: a bound class, an
// nb::ndarray<...>, std::optional<T> (T | None), std::variant<Ts...>
// (Ts | ...), std::tuple<Ts...>, or NumpyArray below.

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>

#include <utility>

namespace pynanovdb {

// Names numpy.ndarray in a signature, for results whose dtype or shape is
// chosen at run time (blind data, point attributes).
struct NumpyArray {};

template<typename T> using Typed = nanobind::typed<nanobind::object, T>;

// A parameter that accepts any object at the call boundary (the binding
// checks and casts it itself) but is documented as T.
template<typename T> using TypedHandle = nanobind::typed<nanobind::handle, T>;

template<typename T> Typed<T> asTyped(nanobind::object o)
{
    return nanobind::steal<Typed<T>>(o.release());
}

} // namespace pynanovdb

NAMESPACE_BEGIN(NB_NAMESPACE)
NAMESPACE_BEGIN(detail)
template<> struct type_caster<pynanovdb::NumpyArray>
{
    static constexpr auto Name = const_name("numpy.ndarray");
};
NAMESPACE_END(detail)
NAMESPACE_END(NB_NAMESPACE)

#endif // NANOVDB_PYTYPED_H_HAS_BEEN_INCLUDED
