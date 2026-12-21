// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0
#ifdef NANOVDB_USE_CUDA

#include "PyNumba.h"

#include "../numba/NumbaTypes.h"

#include <nanobind/stl/string.h>

#include <nanovdb/NanoVDB.h>

#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace pynanovdb {

namespace {

using numba::NumbaValue;
using numba::NumbaValueOf;
using numba::SampleCoordT;

constexpr const char* kPtxName = "nanovdb_numba.ptx";

/// @brief One device function in nanovdb_numba.ptx, as Python names it.
struct DeviceFunction
{
    std::string name;      // attribute name, e.g. "getValue"
    std::string symbol;    // PTX symbol, e.g. "nanovdb_numba_Float_getValue"
    std::string signature; // Numba signature, e.g. "float32(uint64, int32, int32, int32)"
    std::string doc;       // one line for the namespace's docstring
};

using Namespaces = std::map<std::string, std::vector<DeviceFunction>>;

/// @brief Three arguments of the Numba type of T, e.g. "int32, int32, int32".
template<typename T>
std::string xyz()
{
    const std::string t = NumbaValue<T>::name;
    return t + ", " + t + ", " + t;
}

/// @brief A function of (grid, @a args), the grid being its device address.
DeviceFunction deviceFunction(const std::string& prefix, const std::string& name, const std::string& result,
                              const std::string& args, const std::string& doc)
{
    return {name, "nanovdb_numba_" + prefix + name,
            result + "(" + NumbaValue<uint64_t>::name + ", " + args + ")",
            name + "(grid, " + doc + ") -> " + result};
}

template<typename BuildT>
void addAccess(Namespaces& namespaces, const std::string& suffix)
{
    auto& functions = namespaces[suffix];
    const std::string prefix = suffix + "_";
    functions.push_back(deviceFunction(prefix, "getValue", NumbaValueOf<BuildT>::name, xyz<int32_t>(), "i, j, k"));
    functions.push_back(deviceFunction(prefix, "isActive", NumbaValue<bool>::name, xyz<int32_t>(), "i, j, k"));
}

template<typename BuildT>
void addSample(Namespaces& namespaces, const std::string& suffix)
{
    auto& functions = namespaces[suffix];
    const std::string prefix = suffix + "_";
    const std::string coords = xyz<SampleCoordT<BuildT>>();
    functions.push_back(deviceFunction(prefix, "sample", NumbaValueOf<BuildT>::name, coords, "x, y, z"));
    if constexpr (nanovdb::util::is_floating_point<BuildT>::value) {
        functions.push_back(deviceFunction(prefix, "gradient", NumbaValue<nanovdb::math::Vec3<BuildT>>::name, coords,
                                           "x, y, z"));
    }
}

Namespaces buildTypeNamespaces()
{
    Namespaces namespaces;
#define NANOVDB_PY_FOR_EACH_SCALAR_BUILDT(T, Suffix, GridTypeEnum) addAccess<T>(namespaces, #Suffix);
#define NANOVDB_PY_FOR_EACH_VECTOR_BUILDT(T, Suffix, AccessorName, GridTypeEnum) addAccess<T>(namespaces, #Suffix);
#define NANOVDB_PY_FOR_EACH_HALF_BUILDT(T, Suffix, GridTypeEnum) addAccess<T>(namespaces, #Suffix);
#define NANOVDB_PY_FOR_EACH_POINT_BUILDT(T, Suffix, GridTypeEnum) addAccess<T>(namespaces, #Suffix);
#define NANOVDB_PY_FOR_EACH_READONLY_BUILDT(T, Suffix, GridTypeEnum) addAccess<T>(namespaces, #Suffix);
#define NANOVDB_PY_FOR_EACH_SAMPLEABLE_BUILDT(T, Suffix) addSample<T>(namespaces, #Suffix);
#include "../BuildTypes.def"
#undef NANOVDB_PY_FOR_EACH_SCALAR_BUILDT
#undef NANOVDB_PY_FOR_EACH_VECTOR_BUILDT
#undef NANOVDB_PY_FOR_EACH_HALF_BUILDT
#undef NANOVDB_PY_FOR_EACH_POINT_BUILDT
#undef NANOVDB_PY_FOR_EACH_READONLY_BUILDT
#undef NANOVDB_PY_FOR_EACH_SAMPLEABLE_BUILDT
    return namespaces;
}

std::vector<DeviceFunction> transforms()
{
    const std::string d = xyz<double>(), f = xyz<float>();
    return {deviceFunction("", "worldToIndex", NumbaValue<nanovdb::Vec3d>::name, d, "x, y, z"),
            deviceFunction("", "indexToWorld", NumbaValue<nanovdb::Vec3d>::name, d, "x, y, z"),
            deviceFunction("", "worldToIndexF", NumbaValue<nanovdb::Vec3f>::name, f, "x, y, z"),
            deviceFunction("", "indexToWorldF", NumbaValue<nanovdb::Vec3f>::name, f, "x, y, z")};
}

std::string listing(const std::vector<DeviceFunction>& functions)
{
    std::string text;
    for (const auto& function : functions) text += "\n    " + function.doc;
    return text;
}

/// @brief The path list a Numba kernel passes as link=.
nb::list linkFiles(nb::handle extension)
{
    const auto ptx = std::filesystem::path(nb::cast<std::string>(extension.attr("__file__"))).parent_path() / kPtxName;
    if (!std::filesystem::exists(ptx)) {
        PyErr_Format(PyExc_FileNotFoundError,
                     "nanovdb.numba: %s is missing; the build installs it beside the nanovdb module",
                     ptx.string().c_str());
        throw nb::python_error();
    }
    nb::list files;
    files.append(ptx.string());
    return files;
}

/// @brief Declares @a function to Numba on first access and caches the result
///        on @a module, so import nanovdb never imports Numba.
nb::object declare(nb::handle module, const DeviceFunction& function)
{
    nb::object cuda;
    try {
        cuda = nb::module_::import_("numba.cuda");
    } catch (nb::python_error& e) {
        nb::raise_from(e, PyExc_ImportError, "nanovdb.numba needs Numba with CUDA support (pip install numba)");
    }
    nb::object declared = cuda.attr("declare_device")(function.symbol, function.signature);
    nb::setattr(module, function.name.c_str(), declared);
    return declared;
}

/// @brief Gives @a module a __getattr__ that declares @a functions lazily, and
///        resolves "link" when @a extension is set.
void defineLazyFunctions(nb::module_& module, std::vector<DeviceFunction> functions, nb::handle extension = nb::handle())
{
    nb::handle self = module;
    module.def(
        "__getattr__",
        [self, functions, extension](const std::string& name) -> nb::object {
            if (extension.is_valid() && name == "link") return linkFiles(extension);
            for (const auto& function : functions)
                if (function.name == name) return declare(self, function);
            throw nb::attribute_error(
                ("module '" + nb::cast<std::string>(self.attr("__name__")) + "' has no attribute '" + name + "'").c_str());
        },
        "name"_a);
}

} // namespace

void defineNumbaModule(nb::module_& extension, nb::module_& m)
{
    const auto namespaces = buildTypeNamespaces();
    std::string names;
    for (const auto& [suffix, functions] : namespaces) names += (names.empty() ? "" : ", ") + suffix;

    m.doc() = ("Device functions that read a NanoVDB grid from a Numba CUDA kernel.\n\n"
               "The functions live in a PTX file built with the bindings; a kernel that calls them\n"
               "links it with @numba.cuda.jit(link=nanovdb.numba.link) and passes the grid as\n"
               "DeviceGrid.data(), the grid's device address:\n\n"
               "    @cuda.jit(link=nanovdb.numba.link)\n"
               "    def kernel(grid, ijk, out):\n"
               "        n = cuda.grid(1)\n"
               "        if n < out.size:\n"
               "            out[n] = nanovdb.numba.Float.getValue(grid, ijk[n, 0], ijk[n, 1], ijk[n, 2])\n\n"
               "    kernel.forall(len(out))(handle.deviceGrid(0).data(), ijk, out)\n\n"
               "Each build type has a namespace named as its device grid class, e.g. Float for\n"
               "FloatDeviceGrid, with getValue and isActive. As in C++, index grids return the\n"
               "value index and point grids the point offset, and vectors and colors return\n"
               "tuples. The types the host samplers cover add sample, trilinear at an index-space\n"
               "position, and the floating-point ones gradient, its index-space gradient. Each\n"
               "call starts at the root of the tree and checks the grid's header: a null address\n"
               "or a grid of another type aborts the kernel, as a failed device assert does, which\n"
               "leaves the CUDA context unusable.\n\n"
               "Namespaces: " + names + ".\n\n"
               "Transforms, the same for every grid type:" + listing(transforms()) + "\n\n"
               "link is the list of files to link, here the PTX. Numba is imported on first use\n"
               "of a device function.")
                  .c_str();
    defineLazyFunctions(m, transforms(), extension);

    for (const auto& [suffix, functions] : namespaces) {
        nb::module_ ns = m.def_submodule(suffix.c_str());
        ns.doc() = ("Device functions for " + suffix + "DeviceGrid, for Numba CUDA kernels:" + listing(functions))
                       .c_str();
        defineLazyFunctions(ns, functions);
    }
}

} // namespace pynanovdb

#endif // NANOVDB_USE_CUDA
