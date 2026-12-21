// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

#include <nanovdb/tools/GridBuilder.h>
#include <nanovdb/tools/CreateNanoGrid.h>
#include <nanovdb/io/IO.h>

#include <iostream>
#include <math.h> // for cosf, sinf

/// @brief Creates a NanoVDB grid with custom values and access them.
///
/// @note This example only depends on NanoVDB.
int main()
{
    using namespace nanovdb;
    try {
        const float background = 5.0f;
        const int size = 500;
        auto func = [&](const Coord &ijk){
            const Vec3f p(ijk);
            float v = 40.0f + 50.0f*(cosf(p[0]*0.1f)*sinf(p[1]*0.1f) +
                                     cosf(p[1]*0.1f)*sinf(p[2]*0.1f) +
                                     cosf(p[2]*0.1f)*sinf(p[0]*0.1f));
            v = math::Max(v, Vec3f(ijk).length() - size);// CSG intersection with a sphere
            return v > background ? background : v < -background ? -background : v;// clamp value
        };
        tools::build::Grid<float> grid(background, "funny", GridClass::LevelSet);
        grid(func, CoordBBox(Coord(-size), Coord(size)));
        io::writeGrid("data/funny.nvdb", tools::createNanoGrid(grid), io::Codec::BLOSC);
    }
    catch (const std::exception& e) {
        std::cerr << "An exception occurred: \"" << e.what() << "\"" << std::endl;
    }
    return 0;
}