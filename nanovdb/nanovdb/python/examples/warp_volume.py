# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Process NanoVDB device grids in NVIDIA Warp kernels.

Warp's ``wp.Volume`` is itself a NanoVDB grid, so a NanoVDB device grid
becomes a Warp volume without a copy:

    volume = wp.Volume(wp.from_dlpack(handle), copy=False)

Warp kernels then read the tree through Warp's own accessors
(``wp.volume_sample_f``, ``wp.volume_lookup_f``,
``wp.volume_lookup_index``, ...). Warp arrays also pass straight into
the ``nanovdb.tools.cuda`` functions, and a ``wp.Stream`` works as their
``stream=`` argument.

The example covers four patterns, each checked against a NanoVDB tool or
the host grid:

1. Trilinear sampling of a float level set, against
   ``tools.cuda.sampleFromVoxels``.
2. A 6-point Laplacian over an OnIndex grid and its flat value array,
   against ``tools.cuda.gatherBoxStencil``.
3. A per-leaf reduction over ``deviceGrid.leafValues()``, against the host
   copy of the grid.
4. Warp kernels and NanoVDB tools queued together on one ``wp.Stream``.

Two details differ from NanoVDB's own conventions:

* ``wp.volume_lookup_index`` counts an OnIndex grid's values from 0 and
  returns -1 for an inactive voxel. NanoVDB counts from 1 and keeps the
  background in row 0, so ``values[wp.volume_lookup_index(...) + 1]`` reads
  a NanoVDB value array correctly for active and inactive voxels alike.
* ``wp.Volume`` reads the grid at the start of the buffer it is given. To
  wrap grid ``n`` of a multi-grid handle, pass the slice of the exported
  buffer that starts at that grid's offset.

Requires Warp (``pip install warp-lang``) and a CUDA-capable GPU; it skips
with a message when either is missing.

Run with: python warp_volume.py
"""
import logging

import nanovdb

import numpy as np

# gatherBoxStencil's spoke for offset (di, dj, dk) is (di+1)*9 + (dj+1)*3 + (dk+1).
STENCIL_SIZE = 27
CENTER = 13
FACE_NEIGHBORS = (4, 22, 10, 16, 12, 14)  # -x, +x, -y, +y, -z, +z


def make_kernels(wp):
    """Define the Warp kernels once Warp has been imported."""

    @wp.kernel
    def sample(volume: wp.uint64,
               points: wp.array(dtype=wp.vec3),
               out: wp.array(dtype=float)):
        i = wp.tid()
        ijk = wp.volume_world_to_index(volume, points[i])
        out[i] = wp.volume_sample_f(volume, ijk, wp.Volume.LINEAR)

    @wp.kernel
    def ball_distance(xyz: wp.array2d(dtype=wp.int32),
                      radius: float,
                      phi: wp.array(dtype=float)):
        k = wp.tid() + 1  # row 0 is the background
        p = wp.vec3(float(xyz[k, 0]), float(xyz[k, 1]), float(xyz[k, 2]))
        phi[k] = wp.length(p) - radius

    @wp.func
    def value_at(volume: wp.uint64, phi: wp.array(dtype=float),
                 i: int, j: int, k: int):
        # Warp's index is NanoVDB's minus one, and -1 maps to the background.
        return phi[wp.volume_lookup_index(volume, i, j, k) + 1]

    @wp.kernel
    def laplacian(volume: wp.uint64,
                  xyz: wp.array2d(dtype=wp.int32),
                  phi: wp.array(dtype=float),
                  out: wp.array(dtype=float)):
        k = wp.tid() + 1
        i = xyz[k, 0]
        j = xyz[k, 1]
        l = xyz[k, 2]
        out[k] = (value_at(volume, phi, i - 1, j, l)
                  + value_at(volume, phi, i + 1, j, l)
                  + value_at(volume, phi, i, j - 1, l)
                  + value_at(volume, phi, i, j + 1, l)
                  + value_at(volume, phi, i, j, l - 1)
                  + value_at(volume, phi, i, j, l + 1)
                  - 6.0 * phi[k])

    @wp.kernel
    def leaf_min(values: wp.array2d(dtype=float), out: wp.array(dtype=float)):
        n = wp.tid()
        m = values[n, 0]
        for v in range(1, values.shape[1]):
            m = wp.min(m, values[n, v])
        out[n] = m

    return sample, ball_distance, laplacian, leaf_min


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
    sample, ball_distance, laplacian, leaf_min = make_kernels(wp)
    cuda = nanovdb.tools.cuda

    # 1. Trilinear sampling of a float level set.
    handle = cuda.createLevelSetSphere(nanovdb.GridType.Float, radius=20.0)
    handle.deviceUpload()
    grid = handle.deviceGrid(0)
    volume = wp.Volume(wp.from_dlpack(handle), copy=False)
    print(f"Level set: {grid.activeVoxelCount()} active voxels; Warp volume "
          f"shares the buffer: {volume.id == handle.deviceData()}")

    rng = np.random.default_rng(0)
    points = wp.array(rng.uniform(-25.0, 25.0, (4096, 3)).astype(np.float32),
                      dtype=wp.vec3)
    warp_samples = wp.zeros(len(points), dtype=float)
    wp.launch(sample, dim=len(points),
              inputs=[volume.id, points, warp_samples])
    nanovdb_samples = wp.zeros(len(points), dtype=float)
    cuda.sampleFromVoxels(points, grid, nanovdb_samples)
    diff = np.abs(warp_samples.numpy() - nanovdb_samples.numpy()).max()
    print(f"  Warp samples vs sampleFromVoxels: max |diff| = {diff:.2e}")
    assert diff < 1e-5

    # 2. A Laplacian over an OnIndex grid and its value array.
    radius = 12
    r = np.arange(-radius, radius + 1)
    ball = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    ball = ball[np.linalg.norm(ball, axis=1) <= radius].astype(np.int32)
    index_handle = cuda.voxelsToOnIndexGrid(wp.array(ball))
    index_grid = index_handle.deviceGrid(0)
    n = index_grid.activeVoxelCount()
    xyz = wp.zeros((n + 1, 3), dtype=wp.int32)
    cuda.activeVoxelCoords(index_grid, xyz)

    phi = wp.full(n + 1, value=3.0, dtype=float)  # row 0: outside background
    wp.launch(ball_distance, dim=n, inputs=[xyz, float(radius), phi])
    index_volume = wp.Volume(wp.from_dlpack(index_handle), copy=False)
    warp_laplacian = wp.zeros(n + 1, dtype=float)
    wp.launch(laplacian, dim=n,
              inputs=[index_volume.id, xyz, phi, warp_laplacian])

    stencil = wp.zeros((n + 1, STENCIL_SIZE), dtype=float)
    cuda.gatherBoxStencil(index_grid, phi, stencil)
    s = stencil.numpy()[1:]
    reference = s[:, FACE_NEIGHBORS].sum(axis=1) - 6.0 * s[:, CENTER]
    diff = np.abs(warp_laplacian.numpy()[1:] - reference).max()
    print(f"OnIndex ball: {n} voxels; Warp Laplacian vs gatherBoxStencil: "
          f"max |diff| = {diff:.2e}")
    assert diff < 1e-5

    # 3. A per-leaf reduction over the leaf arrays.
    leaf_values = wp.from_dlpack(grid.leafValues())
    minima = wp.zeros(leaf_values.shape[0], dtype=float)
    wp.launch(leaf_min, dim=leaf_values.shape[0], inputs=[leaf_values, minima])
    handle.deviceDownload()
    host_minima = handle.grid(0).leafValues().min(axis=1)
    inside = int((minima.numpy() < 0.0).sum())
    print(f"Leaf arrays: {leaf_values.shape[0]} leaves, {inside} hold voxels "
          f"inside the sphere; per-leaf minima match the host grid")
    assert np.array_equal(minima.numpy(), host_minima)

    # 4. Warp kernels and NanoVDB tools on one Warp stream.
    stream = wp.Stream(wp.get_cuda_device())
    with wp.ScopedStream(stream), nanovdb.cuda.stream(stream):
        wp.launch(sample, dim=len(points),
                  inputs=[volume.id, points, warp_samples])
        cuda.sampleFromVoxels(points, grid, nanovdb_samples)
    wp.synchronize_stream(stream)
    diff = np.abs(warp_samples.numpy() - nanovdb_samples.numpy()).max()
    print(f"One wp.Stream for both, one wait: max |diff| = {diff:.2e}")
    assert diff < 1e-5


if __name__ == "__main__":
    main()
