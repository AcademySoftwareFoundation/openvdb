# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Ray-march a fog volume on the GPU with a custom CUDA kernel.

GPU counterpart to ``raytrace_fog_volume.py`` and a Python port of the
device path of ``ex_raytrace_fog_volume``. The host port integrates
transmittance one pixel at a time in Python; here a ``cupy.RawKernel``
does one thread per pixel with the full C++ NanoVDB API: a
``nanovdb::math::Ray`` clipped to the grid, then a fixed-step march
accumulating optical depth from ``acc.getValue(Coord::Floor(...))`` — the
accessor-based sampling idiom, on the device. The whole image renders in
one launch.

The kernel compiles against the NanoVDB headers from
``nanovdb.get_include()``, or ``$NANOVDB_INCLUDE`` in a source tree.

Requires CuPy, a CUDA-capable GPU and the NanoVDB headers
(``nanovdb.get_include()`` or ``$NANOVDB_INCLUDE``).

Run with: python raytrace_fog_volume_cuda.py
"""
import os
import tempfile

import nanovdb

RES = 256
BLOCK = 16          # threads per block along x and y
FOV_DEG = 45.0
STEP = 0.5          # index-space march step
DENSITY_SCALE = 40.0  # maps fog density to optical depth

KERNEL_SRC = r"""
#include <nanovdb/NanoVDB.h>
#include <nanovdb/math/Ray.h>

extern "C" __global__
void render_fog(const nanovdb::NanoGrid<float>* dGrid,
                unsigned char* image, int res, float tan_fov,
                float eye_x, float eye_y, float eye_z,
                float step, float density_scale)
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
    float transmittance = 1.0f;
    if (ray.clip(dGrid->indexBBox())) {
        for (float t = ray.t0(); t < ray.t1(); t += step) {
            const Vec3T pos = ray(t);
            const float sigma = acc.getValue(nanovdb::Coord::Floor(pos));
            if (sigma > 0.0f)
                transmittance *= expf(-sigma * step * density_scale);
        }
    }
    // Opacity = 1 - transmittance, mapped to an 8-bit gray value.
    image[y * res + x] = (unsigned char)(255.0f * (1.0f - transmittance));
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

    handle = nanovdb.tools.cuda.createFogVolumeSphere(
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
        KERNEL_SRC, "render_fog", options=options, backend="nvrtc")
    image = cp.zeros(RES * RES, dtype=cp.uint8)
    block = (BLOCK, BLOCK)
    grid = ((RES + BLOCK - 1) // BLOCK,) * 2
    kernel(grid, block,
           (deviceGrid.data(), image, RES, cp.float32(tan_fov),
            cp.float32(eye[0]), cp.float32(eye[1]), cp.float32(eye[2]),
            cp.float32(STEP), cp.float32(DENSITY_SCALE)))
    cp.cuda.runtime.deviceSynchronize()

    host_image = cp.asnumpy(image)
    lit = int((host_image > 0).sum())
    out_dir = tempfile.mkdtemp(prefix="nanovdb_")
    path = os.path.join(out_dir, "raytrace_fog_volume_cuda.pgm")
    with open(path, "wb") as f:
        f.write(f"P5\n{RES} {RES}\n255\n".encode("ascii"))
        f.write(host_image.tobytes())
    print(f"Rendered {RES}x{RES} fog volume on the GPU in one launch, "
          f"{lit} lit pixels -> {path}")
    assert lit > 0


if __name__ == "__main__":
    main()
