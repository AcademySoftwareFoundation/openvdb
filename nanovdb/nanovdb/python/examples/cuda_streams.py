# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Run NanoVDB device work on CuPy streams, the way CuPy and PyTorch run theirs.

Most device calls in ``nanovdb`` queue their work on a CUDA stream and
return without waiting for it:

* Every ``nanovdb.tools.cuda`` function that runs GPU work, ``deviceUpload``
  and ``deviceDownload`` take ``stream=``: an int, a CuPy or PyTorch stream, or
  ``None`` for ``nanovdb.cuda.currentStream()``. ``with
  nanovdb.cuda.stream(s):`` sets that current stream, like ``with s:`` in
  CuPy or ``torch.cuda.stream(s)``.
* Work on one stream runs in order. Ordering work across streams is the
  caller's job, with an event, as in CuPy and PyTorch.
* The DeviceArrays that tools return carry their stream through DLPack and
  the CUDA array interface, so CuPy reads them only after the work that
  writes them.
* Calls whose result the host needs wait: tools that return a new
  DeviceGridHandle or a host value, tools that read the grid on the host
  partway through (each docstring says so), a handle's first
  ``deviceDownload``, and ``grid(n)`` on the host side.

Here four streams each upload a sphere, cast rays at it with
``tools.cuda.zeroCrossing`` and reduce the hit distances with CuPy, with
no wait on the host until the end. Then one stream hands its results to
another through an event.

Requires CuPy and a CUDA-capable GPU.

Run with: python cuda_streams.py
"""
import time

import nanovdb


def rays_toward(cp, radius, count):
    """count rays along -z from z = 2 * radius, spread over the sphere's cap."""
    offsets = cp.linspace(-0.5 * radius, 0.5 * radius, count, dtype=cp.float32)
    origins = cp.zeros((count, 3), dtype=cp.float32)
    origins[:, 0] = offsets
    origins[:, 2] = 2.0 * radius
    directions = cp.zeros((count, 3), dtype=cp.float32)
    directions[:, 2] = -1.0
    return origins, directions


def main():
    if not (nanovdb.isCudaAvailable() and nanovdb.isGpuAvailable()):
        print("This example requires a CUDA build of nanovdb and a GPU. Skipping.")
        return
    try:
        import cupy as cp
    except ImportError:
        print("This example requires CuPy. Install it with: pip install cupy")
        return

    radii = [40.0, 60.0, 80.0, 100.0]
    count = 4096
    handles = [nanovdb.DeviceGridHandle(nanovdb.tools.createLevelSetSphere(radius=r, voxelSize=1.0))
               for r in radii]
    streams = [cp.cuda.Stream(non_blocking=True) for _ in radii]

    def queue_all():
        """Queue each stream's upload, ray cast and reduction; none of it waits."""
        jobs = []
        for radius, handle, stream in zip(radii, handles, streams):
            with stream, nanovdb.cuda.stream(stream):
                handle.deviceUpload()
                origins, directions = rays_toward(cp, radius, count)
                hit, ijk, value, t = nanovdb.tools.cuda.zeroCrossing(handle.deviceGrid(0), origins, directions)
                # cp.from_dlpack orders CuPy's stream after the crossings.
                t = cp.from_dlpack(t)
                hits = cp.from_dlpack(hit)
                depth = 2.0 * radius - t  # height of the surface above the sphere's center
                jobs.append((radius, int(hits.size), cp.where(hits, depth, 0).sum() / hits.sum()))
        return jobs

    # The first pass compiles CuPy's kernels and loads NanoVDB's, which waits.
    queue_all()
    cp.cuda.Device().synchronize()

    start = time.perf_counter()
    jobs = queue_all()
    queued = time.perf_counter() - start
    for stream in streams:
        stream.synchronize()
    total = time.perf_counter() - start
    print(f"queued {len(streams)} streams of upload + {count} rays + reduction in {queued * 1e3:.1f} ms; "
          f"all done after {total * 1e3:.1f} ms")

    for radius, rays, meanDepth in jobs:
        meanDepth = float(meanDepth)
        print(f"  radius {radius:5.1f}: {rays} rays, mean surface height {meanDepth:6.2f}")
        # The rays cover the cap within half a radius of the axis, where the
        # surface sits between 0.87 * radius and radius above the center.
        assert 0.85 * radius < meanDepth <= radius + 1.0

    # One stream hands its results to another: the producer turns hits into
    # surface points with CuPy, and a NanoVDB tool on the consumer reads them.
    # Across streams the caller orders the work, here with an event.
    producer, consumer = streams[0], streams[1]
    grid = handles[0].deviceGrid(0)
    with producer:
        origins, directions = rays_toward(cp, radii[0], count)
        crossings = nanovdb.tools.cuda.zeroCrossing(grid, origins, directions, stream=producer)
        t = cp.from_dlpack(crossings[3])
        points = origins + t[:, None] * directions  # world space: voxelSize 1, origin 0
    consumer.wait_event(producer.record())
    with consumer:
        values = cp.empty(count, dtype=cp.float32)
        nanovdb.tools.cuda.sampleFromVoxels(points, grid, values, stream=consumer)
        worst = float(cp.abs(values).max())
    print(f"consumer stream sampled the producer's surface points: max |sdf| {worst:.3f}")
    assert worst < 2.0  # each hit is the first active voxel past the surface

    # The CUDA array interface names the current stream, ordered after the work.
    with nanovdb.cuda.stream(consumer):
        assert crossings[0].__cuda_array_interface__["stream"] == consumer.ptr
    print("OK: NanoVDB device work ran on CuPy streams, ordered by stream and event")


if __name__ == "__main__":
    main()
