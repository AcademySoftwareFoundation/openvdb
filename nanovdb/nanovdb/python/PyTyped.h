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
//
// nanobind instantiates the std::optional or std::variant to name it, and
// libc++ and MSVC reject one over a type that cannot be destroyed. NanoVDB
// grids and nodes delete their destructors, so name them through a pointer,
// std::optional<const LeafT*>, which renders the same Python class name.
// Typed and TypedHandle check this, so libstdc++ builds catch it too.

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>

#include <optional>
#include <type_traits>
#include <utility>
#include <variant>

namespace pynanovdb {

// Names numpy.ndarray in a signature, for results whose dtype or shape is
// chosen at run time (blind data, point attributes).
struct NumpyArray {};

namespace detail {

// Matches std::optional<T> and std::variant<Ts...> by name only, so the check
// itself never instantiates them.
template<typename T> struct Annotation { using type = T; };
template<typename T> struct Annotation<std::optional<T>>
{
    static_assert(std::is_destructible_v<T>,
                  "Typed<std::optional<T>>: T cannot be destroyed; name it as const T*");
    using type = std::optional<T>;
};
template<typename... Ts> struct Annotation<std::variant<Ts...>>
{
    static_assert((std::is_destructible_v<Ts> && ...),
                  "Typed<std::variant<Ts...>>: a T cannot be destroyed; name it as const T*");
    using type = std::variant<Ts...>;
};

} // namespace detail

template<typename T>
using Typed = nanobind::typed<nanobind::object, typename detail::Annotation<T>::type>;

// A parameter that accepts any object at the call boundary (the binding
// checks and casts it itself) but is documented as T.
template<typename T>
using TypedHandle = nanobind::typed<nanobind::handle, typename detail::Annotation<T>::type>;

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
