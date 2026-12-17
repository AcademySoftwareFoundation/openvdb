# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Rasterize a triangle mesh into a narrow-band unsigned distance field (UDF) on the GPU.

Python port of the device path of ``ex_mesh_to_grid_cuda``.
``nanovdb.tools.cuda.meshToGrid`` takes device arrays of mesh vertices and
triangle indices and builds, entirely on the GPU, a narrow-band ``OnIndex``
grid plus a per-value unsigned-distance-field (UDF) array. The C++ example
sources its mesh through OpenVDB; here the mesh (a closed box) is generated
with CuPy, so the example needs no OpenVDB.

The returned pieces chain naturally:

* ``handle`` — a ``DeviceGridHandle`` with the narrow-band OnIndex grid.
* ``udf`` — a ``nanovdb.DeviceArray`` of ``valueCount`` float32 unsigned
  distances in world units, indexed by the grid's per-voxel value index.
  CuPy reads it through ``__cuda_array_interface__``, and it is exactly the
  value array ``tools.cuda.indexToGrid`` consumes, so we bake the UDF into a
  Float distance grid and sample it back to verify.

Requires CuPy and a CUDA-capable GPU.

Run with: python mesh_to_grid_cuda.py
"""
import nanovdb


def _box_mesh(cp, half):
    """Return (vertices (8,3) float32, triangles (12,3) int32) for a cube."""
    corners = cp.asarray([
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
    ], dtype=cp.float32) * half
    # 12 triangles (2 per face), outward winding.
    tris = cp.asarray([
        [0, 3, 2], [0, 2, 1],  # -z
        [4, 5, 6], [4, 6, 7],  # +z
        [0, 1, 5], [0, 5, 4],  # -y
        [3, 7, 6], [3, 6, 2],  # +y
        [0, 4, 7], [0, 7, 3],  # -x
        [1, 2, 6], [1, 6, 5],  # +x
    ], dtype=cp.int32)
    return cp.ascontiguousarray(corners), cp.ascontiguousarray(tris)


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

    half = 40.0
    voxel_size = 1.0
    vertices, triangles = _box_mesh(cp, half)
    print(f"Box mesh: {vertices.shape[0]} vertices, {triangles.shape[0]} "
          f"triangles, half-extent {half:.0f}")

    # Build the narrow-band UDF on the device in one call.
    handle, udf = nanovdb.tools.cuda.meshToGrid(
        vertices, triangles, voxel_size, 3.0, "box_udf")
    index_grid = handle.deviceGrid(0)
    assert nanovdb.tools.cuda.isValid(index_grid, nanovdb.CheckMode.Default)

    handle.deviceDownload()
    # A zero-copy CuPy view of the UDF, one float32 per value index.
    udf_values = cp.asarray(udf)
    assert udf_values.shape == (handle.grid(0).valueCount(),)
    print(f"meshToGrid -> {handle.gridType(0)} grid, "
          f"{handle.grid(0).activeVoxelCount()} narrow-band voxels, "
          f"UDF range [{float(udf_values[1:].min()):.2f}, "
          f"{float(udf_values[1:].max()):.2f}] world units")

    # Bake the UDF into a Float distance grid on the device and sample it.
    dist_handle = nanovdb.tools.cuda.indexToGrid(index_grid, udf)

    # A point right on a face should read a near-zero unsigned distance.
    dist_handle.deviceDownload()
    sampler = nanovdb.math.createTrilinearSampler(dist_handle.grid(0))
    on_face = sampler(nanovdb.math.Vec3f(half, 0.0, 0.0))
    print(f"  baked UDF at a box face = {on_face:.3f} (expect near 0)")
    assert on_face < 2.0

    print("OK: built a narrow-band UDF from a triangle mesh on the device")


if __name__ == "__main__":
    main()
