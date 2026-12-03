// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

/*!
    \file nanovdb/tools/cuda/GridValidator.cuh

    \author Ken Museth

    \date November 3, 2023

    \brief Checks the validity of an existing NanoVDB device grid.
*/

#ifndef NANOVDB_TOOLS_CUDA_GRIDVALIDATOR_CUH_HAS_BEEN_INCLUDED
#define NANOVDB_TOOLS_CUDA_GRIDVALIDATOR_CUH_HAS_BEEN_INCLUDED

#include <nanovdb/NanoVDB.h>
#include <nanovdb/tools/GridValidator.h>
#include <nanovdb/tools/cuda/GridChecksum.cuh>
#include <nanovdb/util/cuda/Util.h>

#include <iostream> // for std::cerr
#include <array> // for std::array
#include <ostream> // for std::endl

namespace nanovdb {

namespace tools::cuda {

/// @brief Return true if the specified device grid passes several validation tests.
///
/// @param d_grid Device pointer to the grid to validate
/// @param mode Defines how thorough the validation is, including the mode used to validate the checksum
/// @param verbose If true information about the first failed test is printed to std::cerr
/// @param stream CUDA stream on which the validation runs. The call synchronizes this stream before returning.
template <typename ValueT>
bool isValid(const NanoGrid<ValueT> *d_grid, CheckMode mode, bool verbose = false, cudaStream_t stream = 0)
{
    std::array<char, 100> msg{};
    util::cuda::unique_ptr<char> d_strUP(msg.size(), stream);
    char *str = msg.data(), *d_str = d_strUP.get();

    util::cuda::lambdaKernel<<<1, 1, 0, stream>>>(1, [=] __device__(size_t) {nanovdb::tools::checkGrid(d_grid, d_str, mode);});
    cudaCheckError();
    cudaCheck(cudaMemcpyAsync(str, d_str, msg.size(), cudaMemcpyDeviceToHost, stream));
    cudaCheck(cudaStreamSynchronize(stream));
    msg.back() = '\0';

    if (util::empty(str) && !cuda::validateChecksum(d_grid, mode, stream)) util::strcpy(str, "Mis-matching checksum");
    if (verbose && !util::empty(str)) std::cerr << "Validation failed: " << str << std::endl;

    return util::empty(str);
}// tools::cuda::isValid

}// namespace tools::cuda

} // namespace nanovdb

#endif // NANOVDB_TOOLS_CUDA_GRIDVALIDATOR_CUH_HAS_BEEN_INCLUDED
