# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Ray-trace a level set on the GPU with a custom CUDA kernel.

GPU counterpart to ``raytrace_level_set.py`` and a Python port of the
device path of ``ex_raytrace_level_set``. The host port loops over
pixels in Python and had to approximate the C++ HDDA surface search with
sphere tracing (``math::Ray`` / ``zeroCrossing`` are not bound in
Python). Inside a ``cupy.RawKernel`` we have the FULL C++ NanoVDB API,
so this version is the faithful original: one CUDA thread per pixel,
``nanovdb::math::Ray`` clipped to the grid, ``nanovdb::math::zeroCrossing``
(HDDA) for the exact surface hit, and a central-difference gradient for
Lambert shading. The whole image renders in one launch.

The kernel compiles against the NanoVDB headers from
``nanovdb.get_include()``, or ``$NANOVDB_INCLUDE`` in a source tree, and
reads the device grid straight from ``deviceGrid(0).data()``.

Requires CuPy, a CUDA-capable GPU and the NanoVDB headers
(``nanovdb.get_include()`` or ``$NANOVDB_INCLUDE``).

Run with: python raytrace_level_set_cuda.py
"""
import os
import tempfile

import nanovdb

RES = 256
BLOCK = 16          # threads per block along x and y
FOV_DEG = 45.0
LIGHT = (0.577, 0.577, 0.577)

KERNEL_SRC = r"""
#include <nanovdb/NanoVDB.h>
#include <nanovdb/math/Ray.h>
#include <nanovdb/math/HDDA.h>

extern "C" __global__
void render_level_set(const nanovdb::NanoGrid<float>* dGrid,
                      unsigned char* image, int res, float tan_fov,
                      float eye_x, float eye_y, float eye_z,
                      float lx, float ly, float lz)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= res || y >= res) return;

    using Vec3T = nanovdb::math::Vec3f;
    using RayT = nanovdb::math::Ray<float>;

    auto acc = dGrid->tree().getAccessor();
    const float px = (2.0f * (x + 0.5f) / res - 1.0f) * tan_fov;
    const float py = (2.0f * (y + 0.5f) / res - 1.0f) * tan_fov;
    const float inv = 1.0f / sqrtf(px * px + py * py + 1.0f);

    RayT ray(Vec3T(eye_x, eye_y, eye_z),
             Vec3T(px * inv, py * inv, -inv));
    unsigned char shade = 0;
    if (ray.clip(dGrid->indexBBox())) {
        nanovdb::Coord ijk;
        float v = 0.0f, t = 0.0f;
        if (nanovdb::math::zeroCrossing(ray, acc, ijk, v, t)) {
            float gx = acc.getValue(ijk.offsetBy(1, 0, 0))
                     - acc.getValue(ijk.offsetBy(-1, 0, 0));
            float gy = acc.getValue(ijk.offsetBy(0, 1, 0))
                     - acc.getValue(ijk.offsetBy(0, -1, 0));
            float gz = acc.getValue(ijk.offsetBy(0, 0, 1))
                     - acc.getValue(ijk.offsetBy(0, 0, -1));
            const float gl = sqrtf(gx * gx + gy * gy + gz * gz);
            if (gl > 0.0f) { gx /= gl; gy /= gl; gz /= gl; }
            float s = gx * lx + gy * ly + gz * lz;
            if (s < 0.0f) s = 0.0f;
            shade = (unsigned char)(255.0f * s);
        }
    }
    image[y * res + x] = shade;
}
"""


def _nanovdb_include():
    """The directory that holds nanovdb/NanoVDB.h, or None (with a message) if there is none."""
    # An installed wheel provides get_include(); a source tree needs $NANOVDB_INCLUDE.
    candidates = [nanovdb.get_include()] if hasattr(nanovdb, "get_include") else []
    candidates.append(os.environ.get("NANOVDB_INCLUDE", ""))
    for include in candidates:
        if include and os.path.isfile(os.path.join(include, "nanovdb", "NanoVDB.h")):
            return include
    print("NanoVDB headers not found. An installed wheel provides them through "
          "nanovdb.get_include(); from a source tree, set NANOVDB_INCLUDE to the "
          "directory that contains nanovdb/NanoVDB.h. Skipping.")
    return None


def main():
    if not (nanovdb.isCudaAvailable() and nanovdb.isGpuAvailable()):
        print("This example requires a CUDA build of nanovdb and a GPU. "
              "Skipping.")
        return
    try:
        import cupy as cp
    except ImportError:
        print("This example requires CuPy. Install it with: pip install cupy")
        return

    include = _nanovdb_include()
    if include is None:
        return
    # -default-device: NanoVDB declares some host-only functions, e.g. Map::set,
    # without an execution space, which NVRTC 13.4 and later reject otherwise.
    options = ("-I" + include, "-std=c++17", "-default-device")

    # Level-set sphere built on the host and uploaded; the host side gives
    # the camera setup (index bounding box).
    handle = nanovdb.tools.cuda.createLevelSetSphere(
        nanovdb.GridType.Float, radius=100.0)
    handle.deviceUpload()
    deviceGrid = handle.deviceGrid(0)
    bbox = handle.grid(0).indexBBox()

    import math
    dim = [bbox.max[i] + 1 - bbox.min[i] for i in range(3)]
    center = [bbox.min[i] + 0.5 * dim[i] for i in range(3)]
    eye = (center[0], center[1], center[2] + 2.0 * dim[2])
    tan_fov = math.tan(math.radians(FOV_DEG) * 0.5)

    kernel = cp.RawKernel(
        KERNEL_SRC, "render_level_set", options=options, backend="nvrtc")
    image = cp.zeros(RES * RES, dtype=cp.uint8)
    block = (BLOCK, BLOCK)
    grid = ((RES + BLOCK - 1) // BLOCK,) * 2
    kernel(grid, block,
           (deviceGrid.data(), image, RES, cp.float32(tan_fov),
            cp.float32(eye[0]), cp.float32(eye[1]), cp.float32(eye[2]),
            cp.float32(LIGHT[0]), cp.float32(LIGHT[1]), cp.float32(LIGHT[2])))
    cp.cuda.runtime.deviceSynchronize()

    host_image = cp.asnumpy(image)
    lit = int((host_image > 0).sum())
    out_dir = tempfile.mkdtemp(prefix="nanovdb_")
    path = os.path.join(out_dir, "raytrace_level_set_cuda.pgm")
    with open(path, "wb") as f:
        f.write(f"P5\n{RES} {RES}\n255\n".encode("ascii"))
        f.write(host_image.tobytes())
    print(f"Rendered {RES}x{RES} level set on the GPU in one launch, "
          f"{lit} lit pixels -> {path}")
    assert lit > 0


if __name__ == "__main__":
    main()
