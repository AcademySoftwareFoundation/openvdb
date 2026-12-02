# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Run a custom CUDA kernel over a NanoVDB device grid with CuPy.

This shows the full "bring your own kernel" path: compile a CUDA kernel
that ``#include <nanovdb/NanoVDB.h>`` against the SAME headers the nanovdb
wheel was built with (via ``nanovdb.get_include()``), then launch it on
the device grid pointer obtained from ``deviceGrid.data()``.

Device-pointer ABI (read this before writing a kernel):

* ``handle.deviceGrid(n).data()`` is a raw DEVICE pointer (a Python int)
  to the base of a ``nanovdb::NanoGrid<BuildT>`` in GPU memory. For a
  ``FloatDeviceGrid`` that is ``const nanovdb::NanoGrid<float>*``.
* Pass it to a kernel as a plain pointer argument. With CuPy RawKernel the
  argument tuple takes the int directly (CuPy forwards it as a pointer).
* The grid layout in device memory is exactly the C++ ``NanoGrid<BuildT>``
  ABI, so the same accessor / sampler code you would write in C++ works
  inside the kernel.
* Only device grids (``FloatDeviceGrid`` and the like) have ``data()``;
  the host grids from ``grid(n)`` are a different type, so a host address
  cannot be mistaken for a device one.

``nanovdb.get_include()`` is the directory holding the NanoVDB headers.
Only an installed wheel provides it; from a source tree, set
``NANOVDB_INCLUDE`` to the directory that contains ``nanovdb/NanoVDB.h``.

Requires CuPy, a CUDA-capable GPU and the NanoVDB headers
(``nanovdb.get_include()`` or ``$NANOVDB_INCLUDE``).

Run with: python cupy_rawkernel.py
"""
import os

import nanovdb

KERNEL_SRC = r"""
#include <nanovdb/NanoVDB.h>

// dGrid is the raw device pointer from FloatDeviceGrid.data(); out is a
// 2-float device buffer that receives [value@origin, activeVoxelCount].
extern "C" __global__
void inspect_float_grid(const nanovdb::NanoGrid<float>* dGrid, float* out)
{
    auto acc = dGrid->getAccessor();
    out[0] = acc.getValue(nanovdb::Coord(0, 0, 0));
    out[1] = static_cast<float>(dGrid->activeVoxelCount());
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

    # Build a float level-set sphere on the host and upload it to the device.
    handle = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float, 20)
    handle.deviceUpload()
    deviceGrid = handle.deviceGrid(0)
    print(f"{type(deviceGrid).__name__} at {hex(deviceGrid.data())}")

    kernel = cp.RawKernel(
        KERNEL_SRC, "inspect_float_grid", options=options, backend="nvrtc")

    out = cp.zeros(2, dtype=cp.float32)
    # Launch with the raw device-grid pointer as the first argument.
    kernel((1,), (1,), (deviceGrid.data(), out.data.ptr))
    cp.cuda.runtime.deviceSynchronize()

    value, active = cp.asnumpy(out)
    print(f"  kernel read value@origin = {value}")
    print(f"  kernel read activeVoxelCount = {int(active)}")


if __name__ == "__main__":
    main()
