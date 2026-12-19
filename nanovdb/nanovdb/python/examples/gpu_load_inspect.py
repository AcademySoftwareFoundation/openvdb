# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Load a NanoVDB grid onto the GPU and inspect its device buffer zero-copy.

This is the GPU counterpart to ``load_inspect.py``. It builds a grid,
writes it to disk, reads it straight onto the device with
``nanovdb.io.deviceReadGrid``, uploads it with ``deviceUpload``, and then
views the whole device buffer as a CuPy array WITHOUT copying via the
CUDA Array Interface (``cupy.asarray(handle)``).

Key facts demonstrated:

* ``handle.deviceUpload()`` queues the copy on the current stream
  (``nanovdb.cuda.currentStream()``) and returns without waiting for it;
  tools on that stream and the exports are ordered after it.
* ``handle.__cuda_array_interface__`` (and ``__dlpack__``) expose the
  whole device buffer as a 1-D ``uint8`` array; ``handle.deviceData()``
  is ``None`` until ``deviceUpload`` runs.
* ``cupy.asarray(handle)`` aliases ``handle.deviceData()`` with no copy;
  ``arr.nbytes == handle.size()``.
* A single handle exposes BOTH a host grid via ``handle.grid(n)`` (a
  ``FloatGrid`` with the full host API) and a device grid via
  ``handle.deviceGrid(n)`` (a ``FloatDeviceGrid`` with only ``data()``,
  ``device()``, ``gridType()`` and ``gridSize()``). Only
  ``nanovdb.tools.cuda`` functions take device grids, and host tools
  reject them with ``TypeError``.

Requires CuPy and a CUDA-capable GPU.

Run with: python gpu_load_inspect.py
"""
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

    # Build a small level-set sphere on the host, then write it so we can
    # read it back straight onto the device.
    host_handle = nanovdb.tools.createLevelSetSphere(
        radius=20.0, voxelSize=1.0, name="gpu_sphere")
    tmp = tempfile.NamedTemporaryFile(suffix=".nvdb", delete=False)
    tmp.close()
    nanovdb.io.writeGrid(tmp.name, host_handle)

    try:
        # deviceReadGrid returns a nanovdb.DeviceGridHandle.
        handle = nanovdb.io.deviceReadGrid(tmp.name)
    finally:
        os.unlink(tmp.name)

    print(f"Read device handle: gridCount={handle.gridCount()}, "
          f"size={handle.size()} bytes")
    print(f"  deviceData() before upload = {handle.deviceData()} "
          f"(None == not uploaded yet)")
    print(f"  deviceGrid(0) before upload = {handle.deviceGrid(0)}")

    # Queue the upload on the current stream. Tools on that stream run after
    # it, and the CuPy export below is ordered after it.
    handle.deviceUpload()
    print(f"  deviceData() after upload  = {hex(handle.deviceData())}")

    # Zero-copy view of the whole device buffer as a CuPy uint8 array.
    buf = cp.asarray(handle)
    print(f"  cupy.asarray(handle): shape={buf.shape}, dtype={buf.dtype}, "
          f"nbytes={buf.nbytes}")
    print(f"    aliases deviceData() (no copy): "
          f"{int(buf.data.ptr) == handle.deviceData()}")

    # The host grid and the device grid share the handle but are
    # different types: the host grid reads its voxels on the CPU, the
    # device grid only carries its device address for kernels and tools.
    host_grid = handle.grid(0)
    deviceGrid = handle.deviceGrid(0)
    print(f"  host grid:   {type(host_grid).__name__}, "
          f"activeVoxelCount={host_grid.activeVoxelCount()}")
    print(f"  device grid: {deviceGrid!r}")
    print(f"  deviceGrid.data() == handle.deviceData(): "
          f"{deviceGrid.data() == handle.deviceData()}")

    # The device grid is the input to nanovdb.tools.cuda.* ops. Validate
    # it entirely on the device.
    print(f"  tools.cuda.isValid(deviceGrid) = "
          f"{nanovdb.tools.cuda.isValid(deviceGrid, nanovdb.CheckMode.Default)}")

    # A host tool rejects the device grid instead of reading GPU memory on the CPU.
    bbox = host_grid.indexBBox()
    try:
        nanovdb.tools.getExtrema(deviceGrid, bbox)
    except TypeError:
        print("  tools.getExtrema(deviceGrid) raises TypeError; "
              "host tools take host_grid")
    else:
        raise AssertionError("the host getExtrema accepted a device grid")
    print(f"  tools.getExtrema(host_grid): {nanovdb.tools.getExtrema(host_grid, bbox).min():.2f} min")


if __name__ == "__main__":
    main()
