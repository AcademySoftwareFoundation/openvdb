// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
//
// How a NanoVDB value reaches a Numba kernel. NumbaValue<V> gives, for a
// grid's value type V, the C type a device function returns, the Numba type
// that declares it, and the conversion between them. Both the device
// functions (NumbaDeviceFunctions.cu, compiled to PTX) and the nanovdb.numba
// bindings (cuda/PyNumba.cu) read it, so every declaration matches the
// function it names.

#ifndef NANOVDB_PYTHON_NUMBA_NUMBATYPES_H_HAS_BEEN_INCLUDED
#define NANOVDB_PYTHON_NUMBA_NUMBATYPES_H_HAS_BEEN_INCLUDED

#include <nanovdb/NanoVDB.h>

#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#endif

namespace pynanovdb::numba {

/// @brief A Numba UniTuple(T, N): N values of T in a C struct.
template<typename T, int N>
struct Tuple
{
    T v[N];
};

template<typename V>
struct NumbaValue;

/// @brief Values Numba represents as they are.
template<typename T, const char* Name>
struct NumbaScalar
{
    using type = T;
    static constexpr const char* name = Name;
    __hostdev__ static type from(const T& v) { return v; }
};

inline constexpr char kBoolean[] = "boolean";
inline constexpr char kUInt8[] = "uint8";
inline constexpr char kInt16[] = "int16";
inline constexpr char kUInt16[] = "uint16";
inline constexpr char kInt32[] = "int32";
inline constexpr char kUInt32[] = "uint32";
inline constexpr char kInt64[] = "int64";
inline constexpr char kUInt64[] = "uint64";
inline constexpr char kFloat32[] = "float32";
inline constexpr char kFloat64[] = "float64";

template<> struct NumbaValue<bool> : NumbaScalar<bool, kBoolean> {};
template<> struct NumbaValue<uint8_t> : NumbaScalar<uint8_t, kUInt8> {};
template<> struct NumbaValue<int16_t> : NumbaScalar<int16_t, kInt16> {};
template<> struct NumbaValue<uint16_t> : NumbaScalar<uint16_t, kUInt16> {};
template<> struct NumbaValue<int32_t> : NumbaScalar<int32_t, kInt32> {};
template<> struct NumbaValue<uint32_t> : NumbaScalar<uint32_t, kUInt32> {};
template<> struct NumbaValue<int64_t> : NumbaScalar<int64_t, kInt64> {};
template<> struct NumbaValue<uint64_t> : NumbaScalar<uint64_t, kUInt64> {};
template<> struct NumbaValue<float> : NumbaScalar<float, kFloat32> {};
template<> struct NumbaValue<double> : NumbaScalar<double, kFloat64> {};

/// @brief Half widens to float32, which holds every half value exactly.
template<>
struct NumbaValue<nanovdb::Half>
{
    using type = float;
    static constexpr const char* name = kFloat32;
#if defined(__CUDACC__)
    __device__ static type from(const nanovdb::Half& h) { return __half2float(__ushort_as_half(h.raw)); }
#endif
};

/// @brief Vectors and colors return a UniTuple of their components.
template<typename VecT, typename T, int N, const char* Name>
struct NumbaTuple
{
    static_assert(VecT::SIZE == N && nanovdb::util::is_same<typename VecT::ValueType, T>::value,
                  "NumbaTuple: N and T must match the vector's size and component type");
    using type = Tuple<T, N>;
    static constexpr const char* name = Name;
    __hostdev__ static type from(const VecT& v)
    {
        type t{};
        for (int n = 0; n < N; ++n) t.v[n] = v[n];
        return t;
    }
};

inline constexpr char kVec3f[] = "UniTuple(float32, 3)";
inline constexpr char kVec3d[] = "UniTuple(float64, 3)";
inline constexpr char kVec4f[] = "UniTuple(float32, 4)";
inline constexpr char kVec4d[] = "UniTuple(float64, 4)";
inline constexpr char kVec3u8[] = "UniTuple(uint8, 3)";
inline constexpr char kVec3u16[] = "UniTuple(uint16, 3)";
inline constexpr char kRgba8[] = "UniTuple(uint8, 4)";

template<> struct NumbaValue<nanovdb::Vec3f> : NumbaTuple<nanovdb::Vec3f, float, 3, kVec3f> {};
template<> struct NumbaValue<nanovdb::Vec3d> : NumbaTuple<nanovdb::Vec3d, double, 3, kVec3d> {};
template<> struct NumbaValue<nanovdb::Vec4f> : NumbaTuple<nanovdb::Vec4f, float, 4, kVec4f> {};
template<> struct NumbaValue<nanovdb::Vec4d> : NumbaTuple<nanovdb::Vec4d, double, 4, kVec4d> {};
template<> struct NumbaValue<nanovdb::Vec3u8> : NumbaTuple<nanovdb::Vec3u8, uint8_t, 3, kVec3u8> {};
template<> struct NumbaValue<nanovdb::Vec3u16> : NumbaTuple<nanovdb::Vec3u16, uint16_t, 3, kVec3u16> {};
template<> struct NumbaValue<nanovdb::math::Rgba8> : NumbaTuple<nanovdb::math::Rgba8, uint8_t, 4, kRgba8> {};

/// @brief The NumbaValue of the values a grid of BuildT returns.
template<typename BuildT>
using NumbaValueOf = NumbaValue<typename nanovdb::BuildToValueMap<BuildT>::Type>;

/// @brief Sample coordinates use the grid's precision: float64 for double
///        grids, float32 otherwise.
template<typename BuildT>
using SampleCoordT = typename nanovdb::util::conditional<nanovdb::util::is_same<BuildT, double>::value, double, float>::type;

} // namespace pynanovdb::numba

#endif // NANOVDB_PYTHON_NUMBA_NUMBATYPES_H_HAS_BEEN_INCLUDED
