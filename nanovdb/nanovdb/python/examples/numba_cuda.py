# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Read a NanoVDB device grid from Numba CUDA kernels.

Numba cannot include the C++ NanoVDB headers, so a Numba kernel reaches a
grid in one of two ways.

Leaf arrays, for work over every voxel. Each NanoVDB leaf is a dense
8x8x8 block, and a device grid gives one row per leaf:

* ``leafValues()``: the (N, 512) voxel values, writable in place.
* ``leafActiveMasks()``: the (N, 8) uint64 words of each leaf's active
  mask; voxel ``v`` is active when bit ``v % 64`` of word ``v // 64`` is set.
* ``leafOrigins()``: the (N, 3) index-space origin of each leaf.

``leafValues()`` and ``leafActiveMasks()`` are zero-copy, strided views (the
rows sit inside the grid's leaf nodes); ``leafOrigins()`` computes a new
array. ``numba.cuda.as_cuda_array`` adopts all three as they are. Voxel
``v`` of a leaf sits at ``origin + (v >> 6, (v >> 3) & 7, v & 7)``.

``nanovdb.numba``, for lookups at arbitrary positions. It declares device
functions that NanoVDB builds from its C++ headers into a PTX file; a
kernel links that file and passes the grid as ``DeviceGrid.data()``::

    @cuda.jit(link=nanovdb.numba.link)
    def kernel(grid, ...):
        phi = nanovdb.numba.Float.sample(grid, i, j, k)

The example uses each route on a level-set sphere:

1. One CUDA block per leaf finds each leaf's active-voxel count and
   smallest active value, checked against the host copy of the grid.
2. Particles near the surface move onto it by Newton steps in index space,
   using ``worldToIndexF``, ``Float.sample``, ``Float.gradient`` and
   ``indexToWorldF``, checked with the host grid's trilinear sampler.

Requires Numba (with CUDA support) and a CUDA-capable GPU; it skips with a
message when either is missing.

Run with: python numba_cuda.py
"""
import math

import nanovdb

import numpy as np

LEAF_VOXELS = nanovdb.LeafMask.bitCount()   # 512
MASK_WORDS = nanovdb.LeafMask.wordCount()   # 8
WORD_BITS = LEAF_VOXELS // MASK_WORDS       # 64
PARTICLES = 4096


def make_kernels(cuda, float32, uint64):
    """Define the Numba kernels once Numba has been imported."""

    @cuda.jit
    def leaf_stats(values, masks, counts, minima):
        n = cuda.blockIdx.x
        v = cuda.threadIdx.x
        word = masks[n, v // WORD_BITS]
        active = (word >> uint64(v % WORD_BITS)) & uint64(1)

        smallest = cuda.shared.array(LEAF_VOXELS, float32)
        smallest[v] = values[n, v] if active else math.inf
        if v < MASK_WORDS:
            cuda.atomic.add(counts, n, cuda.popc(masks[n, v]))
        cuda.syncthreads()

        stride = LEAF_VOXELS // 2
        while stride > 0:
            if v < stride and smallest[v + stride] < smallest[v]:
                smallest[v] = smallest[v + stride]
            cuda.syncthreads()
            stride //= 2
        if v == 0:
            minima[n] = smallest[0]

    nvdb = nanovdb.numba

    @cuda.jit(link=nvdb.link)
    def project(grid, points, iterations):
        n = cuda.grid(1)
        if n < points.shape[0]:
            i, j, k = nvdb.worldToIndexF(grid, points[n, 0], points[n, 1],
                                         points[n, 2])
            for _ in range(iterations):
                # Newton step on the distance: index space keeps the units
                # consistent, with the gradient in world units per voxel.
                phi = nvdb.Float.sample(grid, i, j, k)
                gi, gj, gk = nvdb.Float.gradient(grid, i, j, k)
                g2 = gi * gi + gj * gj + gk * gk
                if g2 > 0.0:
                    i -= phi * gi / g2
                    j -= phi * gj / g2
                    k -= phi * gk / g2
            x, y, z = nvdb.indexToWorldF(grid, i, j, k)
            points[n, 0] = x
            points[n, 1] = y
            points[n, 2] = z

    return leaf_stats, project


def main():
    if not (nanovdb.isCudaAvailable() and nanovdb.isGpuAvailable()):
        print("This example requires a CUDA build of nanovdb and a GPU. "
              "Skipping.")
        return
    try:
        from numba import cuda, float32, uint64
    except ImportError:
        print("This example requires Numba (with CUDA support). Install it "
              "with: pip install numba")
        return
    if not cuda.is_available():
        print("Numba reports no CUDA device available. Skipping.")
        return
    from numba import config
    config.CUDA_LOW_OCCUPANCY_WARNINGS = False  # the demo grids are small
    leaf_stats, project = make_kernels(cuda, float32, uint64)

    radius = 10.0
    handle = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float,
                                                     radius=radius,
                                                     voxelSize=0.5)
    handle.deviceUpload()
    grid = handle.deviceGrid(0)

    # 1. Per-leaf statistics from the leaf arrays.
    values = cuda.as_cuda_array(grid.leafValues())
    masks = cuda.as_cuda_array(grid.leafActiveMasks())
    origins = cuda.as_cuda_array(grid.leafOrigins())
    leaves = values.shape[0]
    print(f"Level set: {leaves} leaves; leafValues {values.shape} with "
          f"strides {values.strides}, leafActiveMasks {masks.shape}")

    counts = cuda.to_device(np.zeros(leaves, np.int32))
    minima = cuda.device_array(leaves, np.float32)
    leaf_stats[leaves, LEAF_VOXELS](values, masks, counts, minima)
    counts = counts.copy_to_host()
    minima = minima.copy_to_host()

    deepest = int(np.argmin(minima))
    print(f"  {int(counts.sum())} active voxels (device grid reports "
          f"{grid.activeVoxelCount()}); deepest leaf at "
          f"{origins.copy_to_host()[deepest].tolist()} reaches "
          f"{minima[deepest]:.3f}")
    assert counts.sum() == grid.activeVoxelCount()

    handle.deviceDownload()
    host = handle.grid(0)
    bits = np.unpackbits(host.leafActiveMasks().view(np.uint8), axis=1,
                         bitorder="little").astype(bool)
    host_minima = np.where(bits, host.leafValues(), np.inf).min(axis=1)
    assert np.array_equal(counts, bits.sum(axis=1))
    assert np.array_equal(minima, host_minima)
    print("  Per-leaf counts and minima match the host grid")

    # 2. Particles projected onto the surface with nanovdb.numba. They start
    # within the narrow band (3 voxels = 1.5 world units), where the
    # distances are stored.
    rng = np.random.default_rng(0)
    directions = rng.normal(size=(PARTICLES, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    start = directions * rng.uniform(radius - 1.0, radius + 1.0, (PARTICLES, 1))
    points = cuda.to_device(start.astype(np.float32))
    project.forall(len(start))(grid.data(), points, 3)
    projected = points.copy_to_host()

    sampler = nanovdb.math.createTrilinearSampler(host)
    distances = np.array([sampler(host.worldToIndexF(nanovdb.math.Vec3f(*p)))
                          for p in projected.tolist()])
    off_sphere = np.abs(np.linalg.norm(projected, axis=1) - radius)
    print(f"Particles: {len(start)} moved onto the surface; max |distance| "
          f"{np.abs(distances).max():.1e} by the host sampler, "
          f"{off_sphere.max():.1e} from the exact sphere")
    assert np.abs(distances).max() < 1e-3


if __name__ == "__main__":
    main()
