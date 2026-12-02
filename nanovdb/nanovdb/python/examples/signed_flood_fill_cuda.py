# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Signed flood fill of a level set on the device.

Demonstrates ``nanovdb.tools.cuda.signedFloodFill`` — the device tool
that propagates interior/exterior sign out of a narrow band so the
inactive tiles inside the surface read as negative background and those
outside read as positive background. It runs in place on a device grid
(``FloatDeviceGrid`` or ``DoubleDeviceGrid``) and returns once done:

    tools.cuda.signedFloodFill(grid, verbose=False)

We build the narrow band of a sphere voxel by voxel, so every inactive
value starts at +background, inside and outside alike, and upload it. A
sample deep inside the sphere reads +background before the flood fill and
-background after it; a sample far outside stays +background.

Requires CuPy and a CUDA-capable GPU.

Run with: python signed_flood_fill_cuda.py
"""
import math
import os
import tempfile

import nanovdb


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

    # Only the narrow band is active; every inactive value is +background.
    radius, background = 20.0, 3.0
    builder = nanovdb.tools.build.FloatGrid(background, "sphere", nanovdb.GridClass.LevelSet)
    r = int(radius + background) + 1
    for i in range(-r, r + 1):
        for j in range(-r, r + 1):
            for k in range(-r, r + 1):
                sdf = math.sqrt(i * i + j * j + k * k) - radius
                if abs(sdf) < background:
                    builder.setValue(nanovdb.math.Coord(i, j, k), sdf)
    tmp = tempfile.NamedTemporaryFile(suffix=".nvdb", delete=False)
    tmp.close()
    try:
        nanovdb.io.writeGrid(tmp.name, nanovdb.tools.createNanoGrid(builder))
        handle = nanovdb.io.deviceReadGrid(tmp.name)
    finally:
        os.unlink(tmp.name)
    handle.deviceUpload()
    deviceGrid = handle.deviceGrid(0)

    # Deep inside (the center) and far outside, both away from the band.
    points = cp.asarray([[0.0, 0.0, 0.0], [radius + 2 * background, 0.0, 0.0]], dtype=cp.float32)
    values = cp.empty(2, dtype=cp.float32)

    def sample():
        nanovdb.tools.cuda.sampleFromVoxels(points, deviceGrid, values)
        return tuple(float(v) for v in cp.asnumpy(values))

    inside, outside = sample()
    print(f"before: center = {inside:+.3f}, outside = {outside:+.3f} (both +background)")
    assert inside == outside == background

    # Propagate the band's signs into the inactive values, on the device and in place.
    nanovdb.tools.cuda.signedFloodFill(deviceGrid)
    inside, outside = sample()
    print(f"after:  center = {inside:+.3f}, outside = {outside:+.3f}")
    assert inside == -background and outside == background

    # The flooded grid must still validate once its checksum is refreshed.
    nanovdb.tools.cuda.updateChecksum(deviceGrid, nanovdb.CheckMode.Full)
    assert nanovdb.tools.cuda.isValid(deviceGrid, nanovdb.CheckMode.Full)
    print("OK: the device signed flood fill flipped the interior to -background")


if __name__ == "__main__":
    main()
