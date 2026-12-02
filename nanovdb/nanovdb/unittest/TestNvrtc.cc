// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

/// @file TestNvrtc.cc
/// @brief Checks that the NanoVDB headers compile with NVRTC, which runtime
///        compilers such as CuPy's RawKernel use. NVRTC has no C++ standard
///        library, so a header that includes one fails here. Compilation needs
///        no GPU.

#include <gtest/gtest.h>
#include <nvrtc.h>

#include <sstream>
#include <string>
#include <vector>

namespace {

// NANOVDB_NVRTC_INCLUDE_DIRS is a '|'-separated list from CMake: the NanoVDB
// headers and the CUDA toolkit's, which hold the libcu++ headers NVRTC reads.
std::vector<std::string> includeOptions()
{
    std::vector<std::string> options;
    std::istringstream       dirs(NANOVDB_NVRTC_INCLUDE_DIRS);
    for (std::string dir; std::getline(dirs, dir, '|');) {
        if (!dir.empty()) options.push_back("-I" + dir);
    }
    return options;
}

// Compiles @a source with NVRTC and returns its log, empty on success.
std::string compile(const char* source)
{
    nvrtcProgram program;
    if (nvrtcCreateProgram(&program, source, "nanovdb_nvrtc_test.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS)
        return "nvrtcCreateProgram failed";
    std::vector<std::string> options = includeOptions();
    options.push_back("--std=c++17");
    // NanoVDB declares some host-only functions, e.g. Map::set, without an
    // execution space, which NVRTC 13.4 rejects unless they default to __device__.
    options.push_back("-default-device");
    std::vector<const char*> pointers;
    for (const auto& option : options) pointers.push_back(option.c_str());
    const nvrtcResult result = nvrtcCompileProgram(program, int(pointers.size()), pointers.data());
    std::string log;
    size_t      logSize = 0;
    if (nvrtcGetProgramLogSize(program, &logSize) == NVRTC_SUCCESS && logSize > 1) {
        log.resize(logSize);
        nvrtcGetProgramLog(program, &log[0]);
    }
    nvrtcDestroyProgram(&program);
    if (result == NVRTC_SUCCESS) return "";
    return std::string(nvrtcGetErrorString(result)) + "\n" + log;
}

} // namespace

TEST(TestNanoVDBNvrtc, compileHeaders)
{
    // The headers that runtime-compiled kernels include to read and sample grids.
    const char* source = R"(
#include <nanovdb/NanoVDB.h>
#include <nanovdb/math/HDDA.h>
#include <nanovdb/math/Ray.h>
#include <nanovdb/math/SampleFromVoxels.h>

extern "C" __global__ void readValue(const nanovdb::NanoGrid<float>* grid, float* out)
{
    auto acc = grid->getAccessor();
    *out = acc.getValue(nanovdb::Coord(0)) + float(grid->tree().root().getTableSize());
}
)";
    const std::string log = compile(source);
    EXPECT_TRUE(log.empty()) << log;
}
