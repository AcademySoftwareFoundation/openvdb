# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Change a grid's topology between NVIDIA Warp kernels.

NanoVDB grids never change shape in place. A topology tool such as
``tools.cuda.pruneGrid`` or ``tools.cuda.dilateGrid`` builds a new OnIndex
grid, ``tools.cuda.inject`` carries the values across by coordinate, and
the next kernel works on the new grid. This example runs that loop with
Warp kernels doing the per-voxel work and Warp arrays holding the device
data:

1. Build a shell of voxels around a sphere with
   ``tools.cuda.voxelsToOnIndexGrid`` and fill in its signed distance with a
   Warp kernel.
2. Narrow it: a Warp kernel marks the voxels within one voxel of the
   surface, ``tools.cuda.injectPredicateToMask`` turns that into leaf masks,
   and ``tools.cuda.pruneGrid`` builds the thin grid.
3. Widen it again: ``tools.cuda.dilateGrid`` grows the band by one voxel,
   ``inject`` copies the known distances, and a Warp kernel fills the new
   ring by solving the eikonal equation from its neighbours, sweeping a few
   times so each ring voxel settles on its smallest upwind value. It reads
   the neighbours through a ``wp.Volume`` that wraps the new grid without
   a copy. Two rounds grow the band out to three voxels along the axes.
   It stays narrower on the diagonals, because a face neighbour is a step
   along one axis.

The result is checked against the exact distance to the sphere.

Each new grid gets a new ``wp.Volume``: a ``wp.Volume`` wraps one buffer,
and a topology change makes a new one. As in warp_volume.py,
``wp.volume_lookup_index`` counts an OnIndex grid's values from 0 and
returns -1 for an inactive voxel, so ``values[index + 1]`` reads a NanoVDB
value array, whose row 0 is the background.

Requires Warp (``pip install warp-lang``) and a CUDA-capable GPU; it skips
with a message when either is missing.

Run with: python warp_topology.py
"""
import logging

import nanovdb

import numpy as np

RADIUS = 16.0
SHELL_WIDTH = 3.0      # the starting shell: |distance| <= 3 voxels
THIN_WIDTH = 1.0       # the band after pruning
DILATIONS = 2          # one-voxel rings grown back out
RING_SWEEPS = 3        # eikonal sweeps per new ring
NN_FACE = 6            # dilateGrid's face-connected neighbourhood
WORDS_PER_LEAF = 8     # a leaf mask is 512 bits
UNKNOWN = 1.0e10       # a voxel whose distance is not yet known


def make_kernels(wp):
    """Define the Warp kernels once Warp has been imported."""

    @wp.kernel
    def sphere_distance(xyz: wp.array2d(dtype=wp.int32),
                        radius: float,
                        phi: wp.array(dtype=float)):
        k = wp.tid() + 1  # row 0 is the background
        p = wp.vec3(float(xyz[k, 0]), float(xyz[k, 1]), float(xyz[k, 2]))
        phi[k] = wp.length(p) - radius

    @wp.kernel
    def near_surface(phi: wp.array(dtype=float),
                     width: float,
                     keep: wp.array(dtype=wp.bool)):
        k = wp.tid() + 1
        keep[k] = wp.abs(phi[k]) <= width

    @wp.func
    def value_at(volume: wp.uint64, phi: wp.array(dtype=float),
                 i: int, j: int, k: int):
        # Warp's index is NanoVDB's minus one, and -1 maps to the background.
        return phi[wp.volume_lookup_index(volume, i, j, k) + 1]

    @wp.func
    def nearest(a: float, b: float):
        # The neighbour closer to the surface, or UNKNOWN if neither is known.
        if wp.abs(a) < wp.abs(b):
            return a
        return b

    @wp.kernel
    def fill_ring(volume: wp.uint64,
                  xyz: wp.array2d(dtype=wp.int32),
                  known: wp.array(dtype=float),
                  phi: wp.array(dtype=float),
                  unknown: float,
                  out: wp.array(dtype=float)):
        # One Jacobi sweep: voxels carried over keep their value, and each
        # ring voxel takes the smaller of its estimate and its update.
        k = wp.tid() + 1
        if known[k] < unknown:
            out[k] = known[k]
            return
        i = xyz[k, 0]
        j = xyz[k, 1]
        l = xyz[k, 2]
        nx = nearest(value_at(volume, phi, i - 1, j, l),
                     value_at(volume, phi, i + 1, j, l))
        ny = nearest(value_at(volume, phi, i, j - 1, l),
                     value_at(volume, phi, i, j + 1, l))
        nz = nearest(value_at(volume, phi, i, j, l - 1),
                     value_at(volume, phi, i, j, l + 1))
        sign = 1.0
        if nearest(nearest(nx, ny), nz) < 0.0:
            sign = -1.0

        # First-order eikonal update |grad phi| = 1 from the known axes,
        # taken in increasing order of distance.
        lo = wp.min(wp.abs(nx), wp.abs(ny))
        hi = wp.max(wp.abs(nx), wp.abs(ny))
        a0 = wp.min(lo, wp.abs(nz))
        mid = wp.max(lo, wp.abs(nz))
        a1 = wp.min(mid, hi)
        a2 = wp.max(mid, hi)
        d = a0 + 1.0
        if d > a1:
            d = 0.5 * (a0 + a1 + wp.sqrt(2.0 - (a0 - a1) * (a0 - a1)))
            if d > a2:
                s = a0 + a1 + a2
                q = a0 * a0 + a1 * a1 + a2 * a2
                d = (s + wp.sqrt(s * s - 3.0 * (q - 1.0))) / 3.0
        out[k] = sign * wp.min(d, wp.abs(phi[k]))

    return sphere_distance, near_surface, fill_ring


def coordinates(wp, grid):
    """Each active voxel's coordinate, one row per value index."""
    xyz = wp.zeros((grid.activeVoxelCount() + 1, 3), dtype=wp.int32)
    nanovdb.tools.cuda.activeVoxelCoords(grid, xyz)
    return xyz


def main():
    if not (nanovdb.isCudaAvailable() and nanovdb.isGpuAvailable()):
        print("This example requires a CUDA build of nanovdb and a GPU. "
              "Skipping.")
        return
    try:
        import warp as wp
    except ImportError:
        print("This example requires Warp. Install it with: "
              "pip install warp-lang")
        return
    wp.config.log_level = logging.WARNING  # Warp 1.20 and later
    wp.config.quiet = True                 # earlier Warp
    wp.init()
    if not wp.is_cuda_available():
        print("Warp reports no CUDA device available. Skipping.")
        return
    sphere_distance, near_surface, fill_ring = make_kernels(wp)
    cuda = nanovdb.tools.cuda

    # 1. A shell of voxels around the sphere, with its signed distance.
    extent = int(RADIUS + SHELL_WIDTH) + 1
    r = np.arange(-extent, extent + 1)
    box = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    shell = box[np.abs(np.linalg.norm(box, axis=1) - RADIUS) <= SHELL_WIDTH]
    handle = cuda.voxelsToOnIndexGrid(wp.array(shell.astype(np.int32)))
    grid = handle.deviceGrid(0)
    n = grid.activeVoxelCount()
    phi = wp.full(n + 1, value=UNKNOWN, dtype=float)
    wp.launch(sphere_distance, dim=n, inputs=[coordinates(wp, grid), RADIUS, phi])
    print(f"Shell: {n} voxels within {SHELL_WIDTH:g} of a radius-{RADIUS:g} sphere")

    # 2. Prune to the voxels within THIN_WIDTH of the surface.
    keep = wp.zeros(n + 1, dtype=wp.bool)
    wp.launch(near_surface, dim=n, inputs=[phi, THIN_WIDTH, keep])
    masks = wp.zeros(grid.nodeCount(0) * WORDS_PER_LEAF, dtype=wp.uint64)
    cuda.injectPredicateToMask(grid, keep, masks)
    handle = cuda.pruneGrid(grid, masks)
    thin = handle.deviceGrid(0)
    thin_phi = wp.full(thin.activeVoxelCount() + 1, value=UNKNOWN, dtype=float)
    cuda.inject(grid, thin, phi, thin_phi)
    grid, phi = thin, thin_phi
    print(f"pruneGrid:  {grid.activeVoxelCount()} voxels within "
          f"{THIN_WIDTH:g} of the surface")

    # 3. Grow the band back one ring at a time, filling each ring in Warp.
    for _ in range(DILATIONS):
        handle = cuda.dilateGrid(grid, NN_FACE)
        wide = handle.deviceGrid(0)
        n = wide.activeVoxelCount()
        wide_phi = wp.full(n + 1, value=UNKNOWN, dtype=float)
        cuda.inject(grid, wide, phi, wide_phi)
        volume = wp.Volume(wp.from_dlpack(handle), copy=False)
        xyz = coordinates(wp, wide)
        current = wp.clone(wide_phi)
        filled = wp.clone(wide_phi)
        for _ in range(RING_SWEEPS):
            wp.launch(fill_ring, dim=n,
                      inputs=[volume.id, xyz, wide_phi, current, UNKNOWN,
                              filled])
            current, filled = filled, current
        grid, phi = wide, current
        print(f"dilateGrid: {n} voxels, new ring filled by a Warp kernel")

    # The rebuilt band against the exact distance.
    xyz = coordinates(wp, grid).numpy()[1:]
    exact = np.linalg.norm(xyz.astype(np.float64), axis=1) - RADIUS
    error = np.abs(phi.numpy()[1:] - exact)
    print(f"Rebuilt band vs exact distance: max |error| = {error.max():.3f} "
          f"voxels, mean {error.mean():.3f}")
    assert np.all(phi.numpy()[1:] < UNKNOWN)
    assert error.max() < 0.1


if __name__ == "__main__":
    main()
