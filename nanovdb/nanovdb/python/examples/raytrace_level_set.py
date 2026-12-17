# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Ray-trace a narrow-band level set on the CPU and write a PGM image.

Python port of the host path of ex_raytrace_level_set. As in C++, each
pixel's ray is moved into index space and nanovdb::math::zeroCrossing
marches it through the tree with an HDDA to the first sign change, and
the image records the distance to the surface over a checkerboard
background. nanovdb.math.zeroCrossing runs that search for every ray in
one call, so the whole image is a few NumPy operations.

Requires numpy.

Run with: python raytrace_level_set.py
"""
import math
import os
import tempfile

import nanovdb

RES = 256         # image is RES x RES pixels
FOV_DEG = 45.0


def main():
    try:
        import numpy as np
    except ImportError:
        print("This example requires numpy. Install it with: pip install numpy")
        return

    handle = nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Float, radius=100.0, name="sphere")
    grid = handle.grid()

    # Perspective camera looking down -z from in front of the grid, as in
    # the C++ RayGenOp, in world space.
    wbox = grid.worldBBox()
    center = [0.5 * (wbox.min[i] + wbox.max[i]) for i in range(3)]
    dim_z = wbox.max[2] - wbox.min[2]
    tan_fov = math.tan(math.radians(FOV_DEG) * 0.5)
    ys, xs = np.mgrid[0:RES, 0:RES]
    px = (2.0 * (xs + 0.5) / RES - 1.0) * tan_fov
    py = (2.0 * (ys + 0.5) / RES - 1.0) * tan_fov
    directions = np.stack([px, py, -np.ones_like(px)], axis=-1).reshape(-1, 3)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    # zeroCrossing works in index space, as C++ does after Ray::worldToIndexF.
    # With a uniform voxel size, dividing the world direction by it keeps the
    # ray parameter t a world-space distance.
    eye = grid.worldToIndex(nanovdb.math.Vec3d(center[0], center[1], center[2] + dim_z))
    origins = np.tile(np.array([eye[0], eye[1], eye[2]], dtype=np.float32), (RES * RES, 1))
    voxel_size = grid.voxelSize()[0]
    hit, ijk, value, t = nanovdb.math.zeroCrossing(grid, origins, directions / voxel_size)

    # Distance to the surface where a ray hits, a checkerboard elsewhere,
    # as the C++ CompositeOp writes.
    mask = 1 << 5
    background = np.where(((xs & mask) ^ (ys & mask)).ravel() != 0, 1.0, 0.5)
    image = np.where(hit, t / (2.0 * dim_z), background)

    out_dir = tempfile.mkdtemp(prefix="nanovdb_")
    path = os.path.join(out_dir, "raytrace_level_set.pgm")
    with open(path, "wb") as f:
        f.write(f"P5\n{RES} {RES}\n255\n".encode("ascii"))
        f.write((np.clip(image, 0.0, 1.0) * 255).astype(np.uint8).tobytes())
    print(f"Rendered {RES}x{RES} image, {int(hit.sum())} rays hit the surface -> {path}")
    # Every hit is on the sphere: inside the band, just past the crossing.
    assert hit.any() and np.all(value[hit] < 0.0)


if __name__ == "__main__":
    main()
