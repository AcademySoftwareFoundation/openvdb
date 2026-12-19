# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Process a NanoVDB device grid's leaves in a Numba CUDA kernel.

Numba cannot include the C++ NanoVDB headers, so a Numba kernel reaches a
grid's voxels through the device arrays a device grid exposes. Each
NanoVDB leaf is a dense 8x8x8 block, and the leaf arrays give one row per
leaf:

* ``leafValues()``: the (N, 512) voxel values, writable in place.
* ``leafActiveMasks()``: the (N, 8) uint64 words of each leaf's active
  mask; voxel ``v`` is active when bit ``v % 64`` of word ``v // 64`` is set.
* ``leafOrigins()``: the (N, 3) index-space origin of each leaf.

The views are zero-copy and strided (the rows sit inside the grid's leaf
nodes), and ``numba.cuda.as_cuda_array`` adopts them as they are. Voxel
``v`` of a leaf sits at ``origin + (v >> 6, (v >> 3) & 7, v & 7)``.

The example runs one CUDA block per leaf and one thread per voxel to find
each leaf's active-voxel count and smallest active value, and checks both
against the host copy of the grid.

Requires Numba (with CUDA support) and a CUDA-capable GPU; it skips with a
message when either is missing.

Run with: python numba_cuda.py
"""
import math

import nanovdb

import numpy as np

LEAF_VOXELS = nanovdb.LeafMask.bitCount()   # 512
MASK_WORDS = nanovdb.LeafMask.wordCount()   # 8


def make_kernels(cuda, float32, uint64):
    """Define the Numba kernels once Numba has been imported."""

    @cuda.jit
    def leaf_stats(values, masks, counts, minima):
        n = cuda.blockIdx.x
        v = cuda.threadIdx.x
        word = masks[n, v >> 6]
        active = (word >> uint64(v & 63)) & uint64(1)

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

    return leaf_stats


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
    leaf_stats = make_kernels(cuda, float32, uint64)

    handle = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float,
                                                     radius=20.0)
    handle.deviceUpload()
    grid = handle.deviceGrid(0)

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

    # Check against the host copy of the same leaves.
    handle.deviceDownload()
    host = handle.grid(0)
    bits = np.unpackbits(host.leafActiveMasks().view(np.uint8), axis=1,
                         bitorder="little").astype(bool)
    host_minima = np.where(bits, host.leafValues(), np.inf).min(axis=1)
    assert np.array_equal(counts, bits.sum(axis=1))
    assert np.array_equal(minima, host_minima)
    print("  Per-leaf counts and minima match the host grid")


if __name__ == "__main__":
    main()
