#!/usr/bin/env python
# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""GPU interop unit tests for the NanoVDB Python bindings.

These exercise how GPU array libraries meet the device bindings: the CUDA
array interface (version 3) and DLPack exports of DeviceGridHandle and
DeviceArray, the raw device pointers from deviceData() and
DeviceGridBase.data(), CUDA stream arguments and nanovdb.cuda.stream, the value types the
nanovdb.tools.cuda functions accept, and the nanovdb.numba device functions in
Numba kernels. TestNanoVDB.py covers the device API itself through PyTorch;
these tests use CuPy and Numba.

The module skips when the extension was built without CUDA or no
CUDA-capable GPU is present, and each test skips without the library it uses.

Run directly with: python TestGpuInterop.py -v
"""

import os
import unittest

# If on Windows, add required dll directories from our binary build tree
# (mirrors the bootstrap in TestNanoVDB.py).
if 'add_dll_directory' in dir(os):
    for p in os.environ.get('PATH', '').split(os.pathsep):
        if os.path.isdir(p):
            try:
                os.add_dll_directory(p)
            except OSError:
                pass

import nanovdb


def _require_cupy(test):
    """Skip ``test`` unless CuPy is importable; return the cupy module."""
    try:
        import cupy as cp
    except ImportError:
        test.skipTest("CuPy not installed")
    return cp


def _require_numba(test):
    """Skip ``test`` unless Numba can launch CUDA kernels; return numba.cuda."""
    try:
        from numba import cuda
    except ImportError:
        test.skipTest("Numba not installed")
    if not cuda.is_available():
        test.skipTest("Numba reports no CUDA device")
    return cuda


def _require_warp(test):
    """Skip ``test`` unless Warp is importable and sees a CUDA device; return the warp module."""
    try:
        import warp as wp
    except ImportError:
        test.skipTest("Warp not installed")
    wp.config.quiet = True
    wp.init()
    if not wp.is_cuda_available():
        test.skipTest("Warp reports no CUDA device")
    return wp


# Byte offset of TreeData's three active-tile counts: after GridData, mNodeOffset[4] and mNodeCount[3].
_TILE_COUNTS = nanovdb.Grid.memUsage() + 32 + 12


def _clear_warp_tile_counts(wp, volume):
    """Zero the active-tile counts Warp <= 1.20 wrote as node counts (NVIDIA/warp#2638, fixed in 1.21)."""
    counts = wp.array(ptr=volume.array().ptr + _TILE_COUNTS, dtype=wp.uint32, shape=(3,), device=volume.device)
    counts.zero_()


def _on_device(host_handle, wait=True):
    """A DeviceGridHandle holding host_handle's grids on both sides, ready on any stream when wait is True."""
    handle = nanovdb.DeviceGridHandle(host_handle)
    handle.deviceUpload()
    if wait:
        handle.synchronize()
    return handle


def _sphere_on_device(radius=20.0):
    return _on_device(nanovdb.tools.createLevelSetSphere(radius=radius, voxelSize=1.0))


def _onindex_from_coords(cp, coords):
    """An OnIndex device grid with one value index per voxel of coords.

    Returns (handle, grid, n, coordsByIndex): n is the active voxel count and
    coordsByIndex an (n + 1, 3) int32 CuPy array of the coordinate at each
    value index (row 0 unused).
    """
    import numpy as np
    handle = nanovdb.tools.cuda.voxelsToOnIndexGrid(cp.asarray(np.ascontiguousarray(coords, dtype=np.int32)))
    grid = handle.deviceGrid(0)
    n = grid.activeVoxelCount()
    byIndex = cp.zeros((n + 1, 3), dtype=cp.int32)
    nanovdb.tools.cuda.activeVoxelCoords(grid, byIndex)
    return handle, grid, n, byIndex


def _block(n, origin=0):
    return [(origin + i, origin + j, origin + k) for i in range(n) for j in range(n) for k in range(n)]


CUDA_REQUIRED = unittest.skipIf(
    not nanovdb.isCudaAvailable(), "nanovdb module was compiled without CUDA support")
GPU_REQUIRED = unittest.skipIf(not nanovdb.isGpuAvailable(), "No CUDA-capable GPU available")


@CUDA_REQUIRED
@GPU_REQUIRED
class TestDeviceGridHandleExports(unittest.TestCase):
    """DeviceGridHandle's device side through the CUDA array interface and DLPack."""

    def test_cuda_array_interface(self):
        cp = _require_cupy(self)
        handle = _sphere_on_device()
        cai = handle.__cuda_array_interface__
        self.assertEqual((cai["version"], cai["typestr"], cai["shape"]), (3, "|u1", (handle.size(),)))
        self.assertEqual(cai["data"][0], handle.deviceData())
        array = cp.asarray(handle)
        self.assertEqual(array.nbytes, handle.size())
        self.assertEqual(int(array.data.ptr), handle.deviceData())
        self.assertEqual(handle.deviceGrid(0).data(), handle.deviceData())

    def test_dlpack(self):
        cp = _require_cupy(self)
        handle = _sphere_on_device()
        array = cp.from_dlpack(handle)
        self.assertEqual(array.nbytes, handle.size())
        self.assertEqual(int(array.data.ptr), handle.deviceData())
        self.assertEqual(bytes(cp.asnumpy(array[: handle.gridSize(0)])), handle.gridData(0))

    def test_dlpack_accepts_protocol_stream_values(self):
        cp = _require_cupy(self)
        handle = _sphere_on_device(10.0)
        stream = cp.cuda.Stream(non_blocking=True)
        # None, the legacy default, per-thread default, no synchronization and a raw handle.
        for value in (None, 1, 2, -1, stream.ptr):
            self.assertIsNotNone(handle.__dlpack__(stream=value))
        self.assertEqual(cp.from_dlpack(handle).nbytes, handle.size())

    def test_export_waits_for_an_async_upload(self):
        cp = _require_cupy(self)
        host = nanovdb.tools.createLevelSetSphere(radius=20.0, voxelSize=1.0)
        expected = bytes(host.gridData(0))
        handle = _on_device(host, wait=False)
        # Read back on a stream not ordered after the copy, so only the export's
        # own wait for the pending transfer orders the read.
        with cp.cuda.Stream(non_blocking=True):
            got = bytes(cp.asnumpy(cp.asarray(handle)[: len(expected)]))
        self.assertEqual(got, expected)

    def test_device_grid_pointer_reads_the_grid_header(self):
        cp = _require_cupy(self)
        handle = _sphere_on_device()
        grid = handle.deviceGrid(0)
        # The first 16 bytes of a grid are its magic number and checksum.
        memory = cp.cuda.UnownedMemory(grid.data(), grid.gridSize(), handle)
        header = cp.ndarray((16,), dtype=cp.uint8, memptr=cp.cuda.MemoryPointer(memory, 0))
        self.assertEqual(bytes(cp.asnumpy(header)), handle.gridData(0)[:16])


@CUDA_REQUIRED
@GPU_REQUIRED
class TestDeviceArrayExports(unittest.TestCase):
    """DeviceArray (meshToGrid distances, VoxelBlockManager views) through CuPy."""

    def test_mesh_to_grid_distances(self):
        cp = _require_cupy(self)
        points = cp.asarray([[-8, -8, 0], [8, -8, 0], [8, 8, 0], [-8, 8, 0]], dtype=cp.float32)
        triangles = cp.asarray([[0, 1, 2], [0, 2, 3]], dtype=cp.int32)
        handle, distances = nanovdb.tools.cuda.meshToGrid(points, triangles, voxelSize=0.5)
        viewed = cp.asarray(distances)  # CUDA array interface
        imported = cp.from_dlpack(distances)
        self.assertEqual(viewed.dtype, cp.float32)
        self.assertEqual(viewed.shape, distances.shape)
        self.assertEqual(int(viewed.data.ptr), distances.data())
        self.assertEqual(int(imported.data.ptr), distances.data())
        self.assertEqual(float(viewed[0]), 1.5)  # background, halfWidth * voxelSize

    def test_voxel_block_manager_views(self):
        cp = _require_cupy(self)
        _, grid, _, _ = _onindex_from_coords(cp, _block(20))
        vbm = nanovdb.tools.cuda.buildVoxelBlockManager(grid, log2BlockWidth=7)
        firstLeafID = cp.from_dlpack(vbm.firstLeafID())
        jumpMap = cp.asarray(vbm.jumpMap())
        self.assertEqual((firstLeafID.dtype, firstLeafID.shape), (cp.uint32, (vbm.blockCount(),)))
        self.assertEqual((jumpMap.dtype, jumpMap.shape), (cp.uint64, (vbm.blockCount(), vbm.jumpMapLength)))
        self.assertEqual(int(firstLeafID.data.ptr), vbm.firstLeafID().data())
        self.assertEqual(int(jumpMap.data.ptr), vbm.jumpMap().data())
        self.assertEqual(int(firstLeafID[0]), 0)


@CUDA_REQUIRED
@GPU_REQUIRED
class TestValueTypes(unittest.TestCase):
    """The value types the tools.cuda functions take besides float32."""

    SRC = _block(4)
    DST = _block(6)  # a superset of SRC, so the intersection is SRC
    SENTINEL = 255  # differs from every encoded value, exact in each dtype

    @staticmethod
    def _encode(coords):
        return (coords[..., 0] * 6 + coords[..., 1]) * 6 + coords[..., 2]

    def test_gather_box_stencil(self):
        cp = _require_cupy(self)
        _, grid, n, _ = _onindex_from_coords(cp, _block(5))
        reference = None
        for dtype in (cp.float32, cp.float64, cp.int32, cp.uint32):
            with self.subTest(dtype=cp.dtype(dtype).name):
                values = cp.arange(n + 1, dtype=dtype)
                table = cp.empty((n + 1, 27), dtype=dtype)
                nanovdb.tools.cuda.gatherBoxStencil(grid, values, table)
                self.assertTrue(bool((table[1:, 13] == values[1:]).all()))  # the voxel itself
                self.assertTrue(bool((table[1:] == 0).any()))  # inactive neighbors read values[0]
                written = table[1:].astype(cp.int64)  # row 0 is never written
                if reference is None:
                    reference = written
                self.assertTrue(bool((written == reference).all()))

    def test_inject(self):
        cp = _require_cupy(self)
        import numpy as np
        _, srcGrid, ns, srcCoords = _onindex_from_coords(cp, self.SRC)
        _, dstGrid, nd, dstCoords = _onindex_from_coords(cp, self.DST)
        src = cp.asnumpy(srcCoords[1:]).astype(np.int64)
        dst = cp.asnumpy(dstCoords[1:]).astype(np.int64)
        expected = np.where((dst < 4).all(axis=1), self._encode(dst), self.SENTINEL)
        for dtype in (cp.float32, cp.float64, cp.int32, cp.uint32):
            with self.subTest(dtype=cp.dtype(dtype).name):
                srcValues = cp.zeros(ns + 1, dtype=dtype)
                srcValues[1:] = cp.asarray(self._encode(src), dtype=dtype)
                dstValues = cp.full(nd + 1, self.SENTINEL, dtype=dtype)
                nanovdb.tools.cuda.inject(srcGrid, dstGrid, srcValues, dstValues)
                self.assertTrue(bool((cp.asnumpy(dstValues[1:]).astype(np.int64) == expected).all()))

    def test_inject_features(self):
        cp = _require_cupy(self)
        import numpy as np
        _, srcGrid, ns, srcCoords = _onindex_from_coords(cp, self.SRC)
        _, dstGrid, nd, dstCoords = _onindex_from_coords(cp, self.DST)
        src = self._encode(cp.asnumpy(srcCoords[1:]).astype(np.int64))
        dst = self._encode(cp.asnumpy(dstCoords[1:]).astype(np.int64))
        inSrc = (cp.asnumpy(dstCoords[1:]) < 4).all(axis=1)
        for dtype in (cp.float32, cp.float64, cp.int32, cp.uint32):
            with self.subTest(dtype=cp.dtype(dtype).name):
                srcValues = cp.zeros((ns + 1, 2), dtype=dtype)
                srcValues[1:, 0] = cp.asarray(src, dtype=dtype)
                srcValues[1:, 1] = cp.asarray(src + 1000, dtype=dtype)
                dstValues = cp.full((nd + 1, 2), self.SENTINEL, dtype=dtype)
                nanovdb.tools.cuda.inject(srcGrid, dstGrid, srcValues, dstValues)
                got = cp.asnumpy(dstValues[1:]).astype(np.int64)
                self.assertTrue(bool((got[:, 0] == np.where(inSrc, dst, self.SENTINEL)).all()))
                self.assertTrue(bool((got[:, 1] == np.where(inSrc, dst + 1000, self.SENTINEL)).all()))

    def test_add_blind_data(self):
        cp = _require_cupy(self)
        import numpy as np
        _, grid, n, _ = _onindex_from_coords(cp, self.SRC)
        for dtype in (cp.float32, cp.float64, cp.int32, cp.int64, cp.uint32):
            with self.subTest(dtype=cp.dtype(dtype).name):
                data = cp.arange(n + 1, dtype=dtype) * 3
                out = nanovdb.tools.cuda.addBlindData(grid, data, nanovdb.GridBlindDataClass.ChannelArray,
                                                      nanovdb.GridBlindDataSemantic.Unknown, "labels")
                out.deviceDownload()
                stored = np.asarray(out.grid(0).getBlindData(0))
                self.assertEqual(stored.dtype, np.dtype(dtype))
                self.assertTrue(bool((stored == cp.asnumpy(data)).all()))

    def test_index_to_grid_int32(self):
        cp = _require_cupy(self)
        _, grid, n, _ = _onindex_from_coords(cp, self.SRC)
        out = nanovdb.tools.cuda.indexToGrid(grid, cp.arange(n + 1, dtype=cp.int32) * 7)
        self.assertIsInstance(out.deviceGrid(0), nanovdb.Int32DeviceGrid)
        out.deviceDownload()
        self.assertEqual(out.grid(0).activeVoxelCount(), n)


def _spin(cp, stream, milliseconds):
    """Queue a kernel on stream that keeps it busy for about milliseconds."""
    kernel = cp.RawKernel(r"""
    extern "C" __global__ void spin(long long cycles) {
        const long long start = clock64();
        while (clock64() - start < cycles) {}
    }""", "spin")
    rate = cp.cuda.Device().attributes["ClockRate"]  # kHz
    kernel((1,), (1,), (cp.int64(rate * milliseconds),), stream=stream)


@CUDA_REQUIRED
@GPU_REQUIRED
class TestStreams(unittest.TestCase):
    """Tools take a CUDA stream, or None for nanovdb.cuda.currentStream(), and
    queue their work on it: as in CuPy and PyTorch, work on one stream is
    ordered, and the caller orders work across streams."""

    def test_tools_on_a_non_blocking_stream(self):
        cp = _require_cupy(self)
        stream = cp.cuda.Stream(non_blocking=True)
        # The inputs are made on the tools' stream, so stream order alone puts the tools after them.
        with stream:
            points = cp.asarray([[0, 0, 0], [2, 2, 2]], dtype=cp.float32)
            coords = cp.asarray(_block(4), dtype=cp.int32)
        pointGrid = nanovdb.tools.cuda.pointsToGrid(points, 1.0, stream.ptr)
        self.assertEqual(pointGrid.gridType(0), nanovdb.GridType.PointIndex)
        handle = nanovdb.tools.cuda.voxelsToOnIndexGrid(coords, 1.0, stream.ptr)
        grid = handle.deviceGrid(0)
        n = grid.activeVoxelCount()
        with stream:
            values = cp.arange(n + 1, dtype=cp.float32)
            table = cp.empty((n + 1, 27), dtype=cp.float32)
        nanovdb.tools.cuda.gatherBoxStencil(grid, values, table, stream=stream.ptr)
        stream.synchronize()
        self.assertTrue(bool((table[1:, 13] == values[1:]).all()))

    def test_level_set_tools_on_a_non_blocking_stream(self):
        cp = _require_cupy(self)
        stream = cp.cuda.Stream(non_blocking=True)
        handle = _sphere_on_device()
        grid = handle.deviceGrid(0)
        nanovdb.tools.cuda.signedFloodFill(grid, stream=stream.ptr)
        with stream:
            points = cp.asarray([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [40.0, 0.0, 0.0]], dtype=cp.float32)
            values = cp.zeros(3, dtype=cp.float32)
        nanovdb.tools.cuda.sampleFromVoxels(points, grid, values, stream=stream.ptr)
        stream.synchronize()
        inside, surface, outside = cp.asnumpy(values).tolist()
        self.assertLess(inside, 0.0)
        self.assertAlmostEqual(surface, 0.0, places=4)
        self.assertGreater(outside, 0.0)

    def test_stream_objects(self):
        cp = _require_cupy(self)
        stream = cp.cuda.Stream(non_blocking=True)

        class Protocol:
            def __cuda_stream__(self):
                return (0, stream.ptr)

        self.assertIsInstance(Protocol(), nanovdb.cuda.CudaStream)
        handle = _sphere_on_device()
        grid = handle.deviceGrid(0)
        for arg in (stream, Protocol(), stream.ptr, None):
            self.assertTrue(nanovdb.tools.cuda.isValid(grid, nanovdb.CheckMode.Full, stream=arg))

    def test_torch_stream_object(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")
        stream = torch.cuda.Stream()
        handle = _sphere_on_device()
        self.assertTrue(nanovdb.tools.cuda.isValid(handle.deviceGrid(0), nanovdb.CheckMode.Full, stream=stream))
        with nanovdb.cuda.stream(stream):
            self.assertEqual(nanovdb.cuda.currentStream(), stream.cuda_stream)

    def test_invalid_streams(self):
        handle = _sphere_on_device()
        grid = handle.deviceGrid(0)
        for arg in (True, -1, "0", 1.0, object()):
            with self.assertRaises(TypeError):
                nanovdb.tools.cuda.isValid(grid, nanovdb.CheckMode.Full, stream=arg)
            with self.assertRaises(TypeError):
                nanovdb.cuda.stream(arg)
        for device in (-1, 1 << 20):
            with self.assertRaises(ValueError):
                nanovdb.cuda.currentStream(device)

    def test_current_stream(self):
        cp = _require_cupy(self)
        outer = cp.cuda.Stream(non_blocking=True)
        inner = cp.cuda.Stream(non_blocking=True)
        self.assertEqual(nanovdb.cuda.currentStream(), 0)
        with nanovdb.cuda.stream(outer) as entered:
            self.assertIs(entered, outer)
            self.assertEqual(nanovdb.cuda.currentStream(), outer.ptr)
            with nanovdb.cuda.stream(inner.ptr):
                self.assertEqual(nanovdb.cuda.currentStream(), inner.ptr)
            self.assertEqual(nanovdb.cuda.currentStream(), outer.ptr)
            with nanovdb.cuda.stream(None):
                self.assertEqual(nanovdb.cuda.currentStream(), outer.ptr)
            with self.assertRaises(RuntimeError):
                with nanovdb.cuda.stream(inner):
                    raise RuntimeError
            self.assertEqual(nanovdb.cuda.currentStream(), outer.ptr)
        self.assertEqual(nanovdb.cuda.currentStream(), 0)

    def test_current_stream_is_per_thread(self):
        import threading
        cp = _require_cupy(self)
        stream = cp.cuda.Stream(non_blocking=True)
        seen = []
        with nanovdb.cuda.stream(stream):
            thread = threading.Thread(target=lambda: seen.append(nanovdb.cuda.currentStream()))
            thread.start()
            thread.join()
        self.assertEqual(seen, [0])

    def test_tools_on_the_current_stream(self):
        cp = _require_cupy(self)
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            coords = cp.asarray(_block(4), dtype=cp.int32)
        with nanovdb.cuda.stream(stream):
            handle = nanovdb.tools.cuda.voxelsToOnIndexGrid(coords)
            grid = handle.deviceGrid(0)
            n = grid.activeVoxelCount()
            with stream:
                values = cp.arange(n + 1, dtype=cp.float32)
                table = cp.empty((n + 1, 27), dtype=cp.float32)
            nanovdb.tools.cuda.gatherBoxStencil(grid, values, table)
        stream.synchronize()
        self.assertTrue(bool((table[1:, 13] == values[1:]).all()))

    def test_grid_checks_on_a_non_blocking_stream(self):
        cp = _require_cupy(self)
        stream = cp.cuda.Stream(non_blocking=True)
        handle = _sphere_on_device()
        grid = handle.deviceGrid(0)
        tools = nanovdb.tools.cuda
        tools.updateGridStats(grid, stream=stream)
        tools.setGridClass(grid, nanovdb.GridClass.LevelSet, stream=stream)
        tools.updateChecksum(grid, nanovdb.CheckMode.Full, stream=stream)
        self.assertTrue(tools.validateChecksum(grid, nanovdb.CheckMode.Full, stream=stream))
        self.assertTrue(tools.isValid(grid, nanovdb.CheckMode.Full, stream=stream))
        checksum = tools.evalChecksum(grid, nanovdb.CheckMode.Full, stream=stream)
        handle.deviceDownload()
        self.assertEqual(checksum, handle.grid(0).checksum())

    def test_points_to_rgba8_grid_on_a_stream(self):
        cp = _require_cupy(self)
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            coords = cp.asarray([[0, 0, 0], [1, 2, 3], [40, 0, 0]], dtype=cp.int32)
        handle = nanovdb.tools.cuda.pointsToRGBA8Grid(coords, stream=stream)
        self.assertEqual(handle.deviceGrid(0).activeVoxelCount(), 3)

    def test_tools_return_before_their_work(self):
        cp = _require_cupy(self)
        stream = cp.cuda.Stream(non_blocking=True)
        handle = _sphere_on_device()
        grid = handle.deviceGrid(0)
        with stream:
            points = cp.zeros((1, 3), dtype=cp.float32)
            values = cp.full(1, 7.0, dtype=cp.float32)
        _spin(cp, stream, 300)
        nanovdb.tools.cuda.sampleFromVoxels(points, grid, values, stream=stream)
        self.assertFalse(stream.done)
        stream.synchronize()
        self.assertLess(float(values[0]), 0.0)

    def test_grid_dropped_while_its_work_is_queued(self):
        # The coordinates are written after the spin; the dropped grid's memory
        # must not be freed, and reused by the grids built below, before then.
        # Grids built on the device have no pinned host side, whose release
        # would wait for the device anyway.
        cp = _require_cupy(self)

        def block(x):  # the same topology, so the same size, wherever it is placed
            return nanovdb.tools.cuda.voxelsToOnIndexGrid(cp.asarray(_block(8, origin=x), dtype=cp.int32))

        stream = cp.cuda.Stream(non_blocking=True)
        handle = block(0)
        grid = handle.deviceGrid(0)
        n = grid.activeVoxelCount()
        with stream:
            coords = cp.zeros((n + 1, 3), dtype=cp.int32)
        nanovdb.tools.cuda.activeVoxelCoords(grid, coords, stream=stream)  # caches the grid's checks
        stream.synchronize()
        expected = cp.asnumpy(coords)
        coords[:] = 0
        _spin(cp, stream, 300)
        nanovdb.tools.cuda.activeVoxelCoords(grid, coords, stream=stream)
        del handle, grid
        others = [block(64 * (i + 1)) for i in range(4)]
        stream.synchronize()
        self.assertTrue((cp.asnumpy(coords) == expected).all())
        self.assertEqual(len(others), 4)


@CUDA_REQUIRED
@GPU_REQUIRED
class TestAsyncTransfers(unittest.TestCase):
    def setUp(self):
        self.cp = _require_cupy(self)
        self.ijk = nanovdb.math.Coord(20, 0, 0)

    def _sphere(self):
        """A host sphere whose voxel at self.ijk is 7, uploaded and settled."""
        handle = nanovdb.DeviceGridHandle(nanovdb.tools.createLevelSetSphere(radius=20.0, voxelSize=1.0))
        handle.grid().getAccessor().setVoxel(self.ijk, 7.0)
        handle.deviceUpload()
        handle.synchronize()
        return handle

    def _value(self, handle):
        return handle.grid().getAccessor()(self.ijk)

    def test_transfers_return_before_their_copy(self):
        cp = self.cp
        handle = self._sphere()
        stream = cp.cuda.Stream(non_blocking=True)
        for transfer in (handle.deviceUpload, handle.deviceDownload):
            _spin(cp, stream, 300)
            transfer(stream=stream)
            self.assertFalse(stream.done)
            handle.synchronize()
            self.assertTrue(stream.done)

    def test_tools_on_the_stream_see_the_upload(self):
        cp = self.cp
        handle = self._sphere()
        handle.grid().getAccessor().setVoxel(self.ijk, 3.0)
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            points = cp.asarray([[20.0, 0.0, 0.0]], dtype=cp.float32)
            values = cp.zeros(1, dtype=cp.float32)
        _spin(cp, stream, 200)
        handle.deviceUpload(stream=stream)
        nanovdb.tools.cuda.sampleFromVoxels(points, handle.deviceGrid(0), values, stream=stream)
        stream.synchronize()
        self.assertEqual(float(values[0]), 3.0)

    def test_a_transfer_waits_for_the_previous_one(self):
        # The download is on a stream not ordered after the upload's, so only the
        # handle's own wait stops it overwriting the host side with stale data.
        cp = self.cp
        handle = self._sphere()
        handle.grid().getAccessor().setVoxel(self.ijk, 3.0)
        first, second = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)
        _spin(cp, first, 300)
        handle.deviceUpload(stream=first)
        handle.deviceDownload(stream=second)
        self.assertEqual(self._value(handle), 3.0)

    def test_current_stream_carries_transfers(self):
        cp = self.cp
        handle = self._sphere()
        stream = cp.cuda.Stream(non_blocking=True)
        with nanovdb.cuda.stream(stream):
            _spin(cp, stream, 300)
            handle.deviceDownload()
            self.assertFalse(stream.done)
        self.assertEqual(self._value(handle), 7.0)

    def test_sync_is_not_an_argument(self):
        handle = self._sphere()
        self.assertRaises(TypeError, handle.deviceUpload, sync=True)
        self.assertRaises(TypeError, handle.deviceDownload, sync=False)


@CUDA_REQUIRED
@GPU_REQUIRED
class TestExportStreams(unittest.TestCase):
    """Exports order their consumers after the work that writes the data."""

    def setUp(self):
        self.cp = _require_cupy(self)
        handle = _sphere_on_device(100.0)
        self.handle, self.grid = handle, handle.deviceGrid(0)
        # Rays toward the sphere along -z, away from it, and past it, repeated.
        cp = self.cp
        self.origins = cp.tile(cp.asarray([[0, 0, 200], [0, 0, 200], [300, 300, 300]], dtype=cp.float32), (1000, 1))
        self.directions = cp.tile(cp.asarray([[0, 0, -1], [0, 0, 1], [0, 0, -1]], dtype=cp.float32), (1000, 1))
        self.expected = cp.asnumpy(cp.tile(cp.asarray([True, False, False]), 1000))
        # Load the kernels first: a kernel's first launch can wait for the device.
        # These rays all miss, so memory the tests reuse from them reads all False.
        _spin(cp, cp.cuda.Stream.null, 1)
        nanovdb.tools.cuda.zeroCrossing(self.grid, cp.full_like(self.origins, 300), self.directions)
        cp.cuda.Device().synchronize()

    def _crossings_behind_a_spin(self):
        stream = self.cp.cuda.Stream(non_blocking=True)
        _spin(self.cp, stream, 300)
        # Keep every result: freeing one orders the legacy stream after the work.
        self.results = nanovdb.tools.cuda.zeroCrossing(self.grid, self.origins, self.directions, stream=stream)
        self.assertFalse(stream.done)
        return self.results[0], stream

    def _assertHits(self, got):
        # A count, not a list diff: unittest's diff of long lists is very slow.
        self.assertEqual(int((got != self.expected).sum()), 0, "rays with a wrong hit")

    def test_dlpack_consumer_waits_for_the_crossings(self):
        hit, _ = self._crossings_behind_a_spin()
        self._assertHits(self.cp.asnumpy(self.cp.from_dlpack(hit)))

    def test_cuda_array_interface_consumer_waits_for_the_crossings(self):
        hit, _ = self._crossings_behind_a_spin()
        self._assertHits(self.cp.asnumpy(self.cp.asarray(hit)))

    def test_cuda_array_interface_reports_the_current_stream(self):
        hit, stream = self._crossings_behind_a_spin()
        self.assertEqual(hit.__cuda_array_interface__["stream"], 1)
        self.assertEqual(self.handle.__cuda_array_interface__["stream"], 1)
        with nanovdb.cuda.stream(stream):
            self.assertEqual(hit.__cuda_array_interface__["stream"], stream.ptr)
            self.assertEqual(self.handle.__cuda_array_interface__["stream"], stream.ptr)
        with nanovdb.cuda.stream(2):
            self.assertEqual(hit.__cuda_array_interface__["stream"], 2)

    def test_dlpack_rejects_bad_streams(self):
        hit, _ = self._crossings_behind_a_spin()
        self.assertRaises(BufferError, hit.__dlpack__, stream=0)
        self.assertRaises(BufferError, self.handle.__dlpack__, stream=0)
        self.assertRaises(BufferError, hit.__dlpack__, stream=-2)
        for stream in ("1", 1.0, True, 1 << 70):
            self.assertRaises(BufferError, hit.__dlpack__, stream=stream)

    def test_dlpack_consumer_waits_for_an_upload(self):
        # The upload and the read are on streams not ordered with each other.
        cp = self.cp
        host = nanovdb.tools.createLevelSetSphere(radius=20.0, voxelSize=1.0)
        expected = bytes(host.gridData(0))
        handle = nanovdb.DeviceGridHandle(host)
        upload, read = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)
        _spin(cp, upload, 300)
        handle.deviceUpload(stream=upload)
        with read:
            got = bytes(cp.asnumpy(cp.from_dlpack(handle)[: len(expected)]))
        self.assertTrue(got == expected, "the read saw the device side before the upload")

    def test_voxel_block_manager_returns_before_its_build(self):
        cp = self.cp
        _, grid, _, _ = _onindex_from_coords(cp, _block(20))
        reference = nanovdb.tools.cuda.buildVoxelBlockManager(grid, log2BlockWidth=7)
        expected = cp.asnumpy(cp.asarray(reference.jumpMap()))
        stream = cp.cuda.Stream(non_blocking=True)
        _spin(cp, stream, 300)
        vbm = nanovdb.tools.cuda.buildVoxelBlockManager(grid, log2BlockWidth=7, stream=stream)
        self.assertFalse(stream.done)
        got = cp.asnumpy(cp.from_dlpack(vbm.jumpMap()))
        self.assertEqual(int((got != expected).sum()), 0, "jumpMap words read before the build")


@CUDA_REQUIRED
@GPU_REQUIRED
class TestDeviceOnlyHandles(unittest.TestCase):
    """DeviceGridHandle(cuda_t) views grids already in device memory, with no host copy."""

    def test_views_device_memory(self):
        cp = _require_cupy(self)
        source = _sphere_on_device()
        array = cp.from_dlpack(source)
        handle = nanovdb.DeviceGridHandle(array)
        self.assertEqual(handle.deviceData(), int(array.data.ptr))
        self.assertEqual((handle.gridCount(), handle.size()), (1, source.size()))
        self.assertEqual(handle.gridType(0), nanovdb.GridType.Float)
        self.assertEqual(handle.deviceGrid(0).activeVoxelCount(), source.deviceGrid(0).activeVoxelCount())
        self.assertIsNone(handle.grid(0))
        self.assertRaises(RuntimeError, handle.copy)

    def test_array_may_extend_past_the_grids(self):
        cp = _require_cupy(self)
        source = _sphere_on_device(10.0)
        padded = cp.zeros(source.size() + 4096, dtype=cp.uint8)
        padded[: source.size()] = cp.from_dlpack(source)
        handle = nanovdb.DeviceGridHandle(padded.view(cp.uint32))
        self.assertEqual(handle.size(), source.size())

    def test_download_and_upload(self):
        cp = _require_cupy(self)
        source = _sphere_on_device(10.0)
        array = cp.from_dlpack(source).copy()
        handle = nanovdb.DeviceGridHandle(array)
        handle.deviceDownload()
        self.assertEqual(handle.grid(0).activeVoxelCount(), source.deviceGrid(0).activeVoxelCount())
        # Upload writes the host side back into the caller's array.
        array.fill(0)
        handle.deviceUpload()
        handle.synchronize()
        self.assertEqual(bytes(cp.asnumpy(array)), source.gridData(0))

    def test_tools_run_on_a_view(self):
        cp = _require_cupy(self)
        source = nanovdb.tools.cuda.voxelsToOnIndexGrid(cp.asarray(_block(4), dtype=cp.int32))
        view = nanovdb.DeviceGridHandle(cp.from_dlpack(source))
        dilated = nanovdb.tools.cuda.dilateGrid(view.deviceGrid(0), neighbors=6)
        self.assertEqual(dilated.deviceGrid(0).activeVoxelCount(), 4 ** 3 + 6 * 4 ** 2)

    def test_keeps_the_array_alive(self):
        import gc
        cp = _require_cupy(self)
        source = _sphere_on_device(10.0)
        expected = source.gridData(0)
        array = cp.from_dlpack(source).copy()
        handle = nanovdb.DeviceGridHandle(array)
        del array, source
        gc.collect()
        cp.zeros(handle.size(), dtype=cp.uint8)  # reuse any freed memory
        handle.deviceDownload()
        self.assertEqual(handle.gridData(0), expected)

    def test_rejects_invalid_arrays(self):
        import numpy as np
        cp = _require_cupy(self)
        source = cp.from_dlpack(_sphere_on_device(10.0))
        # A grid whose size, at byte 32 of GridData, ends before its TreeData does.
        short = source.copy()
        short[32:40] = cp.asarray(np.array([nanovdb.Grid.memUsage() + 32], dtype=np.uint64).view(np.uint8))
        for bad in (cp.zeros(1024, dtype=cp.uint8), source[1:], cp.zeros(64, dtype=cp.float32), short):
            self.assertRaises(ValueError, nanovdb.DeviceGridHandle, bad)
        self.assertRaises(TypeError, nanovdb.DeviceGridHandle, np.zeros(1024, dtype=np.uint8))


@CUDA_REQUIRED
@GPU_REQUIRED
class TestWarpVolumes(unittest.TestCase):
    """Warp and NanoVDB take turns on the same grids, built by either library."""

    def test_nanovdb_tools_on_a_warp_volume(self):
        import numpy as np
        wp = _require_warp(self)
        coords = np.asarray(_block(4), dtype=np.float32)
        volume = wp.Volume.allocate_by_voxels(wp.array(coords, dtype=wp.vec3, device="cuda"), voxel_size=1.0, device="cuda")
        _clear_warp_tile_counts(wp, volume)
        handle = nanovdb.DeviceGridHandle(volume.array())
        self.assertEqual(handle.gridType(0), nanovdb.GridType.OnIndex)
        self.assertEqual(handle.deviceGrid(0).activeVoxelCount(), len(coords))
        dilated = nanovdb.tools.cuda.dilateGrid(handle.deviceGrid(0), neighbors=6)

        @wp.kernel
        def lookup(volume: wp.uint64, ijk: wp.array(dtype=wp.vec3i), out: wp.array(dtype=wp.int32)):
            i = wp.tid()
            out[i] = wp.volume_lookup_index(volume, ijk[i][0], ijk[i][1], ijk[i][2])

        # Warp reads the grid NanoVDB built: one voxel past each face is now active.
        result = wp.Volume(wp.from_dlpack(dilated), copy=False)
        probes = wp.array([[-1, 0, 0], [4, 3, 3], [0, 0, -1], [-1, -1, 0]], dtype=wp.vec3i, device="cuda")
        out = wp.zeros(4, dtype=wp.int32, device="cuda")
        wp.launch(lookup, 4, [result.id, probes, out])
        self.assertEqual([i >= 0 for i in out.numpy()], [True, True, True, False])

    def test_interleaved_writes(self):
        import numpy as np
        wp = _require_warp(self)
        volume = wp.Volume.allocate(min=[0, 0, 0], max=[15, 15, 15], voxel_size=1.0, bg_value=0.0, device="cuda")
        handle = nanovdb.DeviceGridHandle(volume.array())
        grid = handle.deviceGrid(0)
        values = wp.from_dlpack(grid.leafValues())

        @wp.kernel
        def read(volume: wp.uint64, ijk: wp.array(dtype=wp.vec3i), out: wp.array(dtype=float)):
            i = wp.tid()
            out[i] = wp.volume_lookup_f(volume, ijk[i][0], ijk[i][1], ijk[i][2])

        @wp.kernel
        def scale(values: wp.array2d(dtype=float), factor: float):
            i, j = wp.tid()
            values[i, j] = values[i, j] * factor

        # NanoVDB's view of the leaves writes; Warp's volume reads.
        values.fill_(2.0)
        ijk = wp.array([[0, 0, 0], [15, 15, 15], [7, 8, 9]], dtype=wp.vec3i, device="cuda")
        out = wp.zeros(3, dtype=float, device="cuda")
        wp.launch(read, 3, [volume.id, ijk, out])
        self.assertEqual(out.numpy().tolist(), [2.0, 2.0, 2.0])

        # A Warp kernel writes; NanoVDB samples.
        wp.launch(scale, values.shape, [values, 1.5])
        points = wp.array([[3.25, 4.5, 5.75]], dtype=wp.vec3, device="cuda")
        sampled = wp.zeros(1, dtype=float, device="cuda")
        nanovdb.tools.cuda.sampleFromVoxels(points, grid, sampled)
        self.assertAlmostEqual(float(sampled.numpy()[0]), 3.0, places=6)


@CUDA_REQUIRED
@GPU_REQUIRED
class TestDeviceGridCounts(unittest.TestCase):
    """Grids built on the device report their counts without a download."""

    def test_index_grid(self):
        cp = _require_cupy(self)
        coords = _block(9)
        handle = nanovdb.tools.cuda.voxelsToOnIndexGrid(cp.asarray(coords, dtype=cp.int32))
        grid = handle.deviceGrid(0)
        self.assertEqual(grid.activeVoxelCount(), len(coords))
        self.assertEqual(grid.valueCount(), len(coords) + 1)
        handle.deviceDownload()
        host = handle.grid(0)
        self.assertEqual(grid.valueCount(), host.valueCount())
        for level in range(3):
            self.assertEqual(grid.nodeCount(level), host.tree().nodeCount(level))
        for level in range(1, 4):
            self.assertEqual(grid.activeTileCount(level), host.tree().activeTileCount(level))

    def test_point_grid(self):
        cp = _require_cupy(self)
        points = cp.asarray([[0, 0, 0], [0.5, 0.5, 0.5], [40, 0, 0]], dtype=cp.float32)
        grid = nanovdb.tools.cuda.pointsToGrid(points, 1.0).deviceGrid(0)
        self.assertEqual(grid.pointCount(), 3)
        self.assertFalse(hasattr(grid, "valueCount"))

    def test_derived_grids(self):
        cp = _require_cupy(self)
        handle = nanovdb.tools.cuda.voxelsToOnIndexGrid(cp.asarray(_block(4), dtype=cp.int32))
        dilated = nanovdb.tools.cuda.dilateGrid(handle.deviceGrid(0), neighbors=6).deviceGrid(0)
        # A 4^3 block grows by one voxel across each of its 6 faces.
        self.assertEqual(dilated.activeVoxelCount(), 4 ** 3 + 6 * 4 ** 2)
        self.assertEqual(dilated.valueCount(), dilated.activeVoxelCount() + 1)


@CUDA_REQUIRED
@GPU_REQUIRED
class TestDeviceLeafArrays(unittest.TestCase):
    """Device grids' leaf arrays match the host grid's, through both exports."""

    def _check_matches_host(self, cp, handle):
        import numpy as np
        grid = handle.deviceGrid(0)
        host = handle.grid(0)
        values = grid.leafValues()
        masks = grid.leafActiveMasks()
        n = grid.nodeCount(0)
        words = nanovdb.LeafMask.wordCount()
        self.assertEqual(values.shape, (n, nanovdb.LeafMask.bitCount()))
        self.assertEqual(masks.shape, (n, words))
        self.assertFalse(values.readOnly)
        self.assertTrue(masks.readOnly)
        self.assertTrue(np.array_equal(cp.asnumpy(cp.asarray(values)), host.leafValues()))
        self.assertTrue(np.array_equal(cp.asnumpy(cp.from_dlpack(values)), host.leafValues()))
        self.assertTrue(np.array_equal(cp.asnumpy(cp.asarray(masks)), host.leafActiveMasks()))
        self.assertTrue(np.array_equal(cp.asnumpy(cp.asarray(grid.leafOrigins())), host.leafOrigins()))
        # Rows are one leaf apart, in bytes.
        itemsize = cp.dtype(values.dtype).itemsize
        leafBytes = values.__cuda_array_interface__["strides"][0]
        self.assertEqual(values.__cuda_array_interface__["strides"], (leafBytes, itemsize))
        self.assertEqual(masks.__cuda_array_interface__["strides"], (leafBytes, cp.dtype(cp.uint64).itemsize))
        self.assertGreater(leafBytes, nanovdb.LeafMask.bitCount() * itemsize)
        self.assertTrue(masks.__cuda_array_interface__["data"][1])

    def test_float_grid(self):
        cp = _require_cupy(self)
        self._check_matches_host(cp, _sphere_on_device())

    def test_half_grid(self):
        cp = _require_cupy(self)
        handle = _on_device(nanovdb.tools.createNanoGridHalf(nanovdb.tools.createLevelSetSphere(radius=20.0).grid()))
        self.assertEqual(cp.asarray(handle.deviceGrid(0).leafValues()).dtype, cp.float16)
        self._check_matches_host(cp, handle)

    def test_write_through_values(self):
        cp = _require_cupy(self)
        handle = _sphere_on_device()
        values = cp.asarray(handle.deviceGrid(0).leafValues())
        values[0, 0] = 123.0
        values[-1, -1] = -7.0
        handle.deviceDownload()
        self.assertEqual(handle.grid(0).leafValues()[0, 0], 123.0)
        self.assertEqual(handle.grid(0).leafValues()[-1, -1], -7.0)

    def test_index_grid(self):
        cp = _require_cupy(self)
        import numpy as np
        coords = _block(9, origin=-3) + [(100, 0, 0)]
        handle = nanovdb.tools.cuda.voxelsToOnIndexGrid(cp.asarray(coords, dtype=cp.int32))
        grid = handle.deviceGrid(0)
        self.assertFalse(hasattr(grid, "leafValues"))
        offsets = cp.asnumpy(cp.asarray(grid.leafFirstOffsets()))
        masks = cp.asnumpy(cp.asarray(grid.leafActiveMasks()))
        origins = cp.asnumpy(cp.asarray(grid.leafOrigins()))
        # Leaf values follow the background at index 0, leaf after leaf.
        counts = np.unpackbits(masks.view(np.uint8), axis=1).sum(axis=1)
        self.assertEqual(offsets[0], 1)
        self.assertTrue(np.array_equal(offsets[1:], offsets[:-1] + counts[:-1]))
        # Origins and masks give back the active voxels.
        bits = np.unpackbits(masks.view(np.uint8), axis=1, bitorder="little")
        leaf, n = np.nonzero(bits)
        ijk = origins[leaf] + np.stack([n >> 6, (n >> 3) & 7, n & 7], axis=1)
        self.assertEqual(sorted(map(tuple, ijk.tolist())), sorted(coords))
        handle.deviceDownload()
        self.assertTrue(np.array_equal(offsets, handle.grid(0).leafFirstOffsets()))

    def test_empty_grid(self):
        cp = _require_cupy(self)
        grid = nanovdb.tools.cuda.voxelsToOnIndexGrid(cp.zeros((0, 3), dtype=cp.int32)).deviceGrid(0)
        words = nanovdb.LeafMask.wordCount()
        self.assertEqual(grid.leafActiveMasks().shape, (0, words))
        self.assertEqual(grid.leafOrigins().shape, (0, 3))
        self.assertEqual(grid.leafFirstOffsets().shape, (0,))
        self.assertEqual(cp.asarray(grid.leafActiveMasks()).shape, (0, words))

    def test_views_keep_grid_alive(self):
        cp = _require_cupy(self)
        import numpy as np
        handle = _sphere_on_device()
        expected = handle.grid(0).leafValues().copy()
        values = handle.deviceGrid(0).leafValues()
        del handle
        # Reuse the freed pool memory, if the grid was released.
        others = [_sphere_on_device(radius=30.0) for _ in range(3)]
        self.assertTrue(np.array_equal(cp.asnumpy(cp.asarray(values)), expected))
        del others

    def test_streams(self):
        cp = _require_cupy(self)
        import numpy as np
        handle = _sphere_on_device()
        stream = cp.cuda.Stream(non_blocking=True)
        origins = handle.deviceGrid(0).leafOrigins(stream=stream)
        with nanovdb.cuda.stream(stream):
            values = handle.deviceGrid(0).leafValues()
        with stream:
            self.assertTrue(np.array_equal(cp.asnumpy(cp.asarray(origins)), handle.grid(0).leafOrigins()))
            self.assertTrue(np.array_equal(cp.asnumpy(cp.asarray(values)), handle.grid(0).leafValues()))


@CUDA_REQUIRED
@GPU_REQUIRED
class TestArgumentChecks(unittest.TestCase):
    """Sizes and layouts the tools reject instead of reading out of bounds."""

    def test_short_arrays(self):
        cp = _require_cupy(self)
        _, grid, n, _ = _onindex_from_coords(cp, _block(6))
        masks = cp.zeros((n + 1) * nanovdb.LeafMask.wordCount(), dtype=cp.uint64)
        self.assertRaises(ValueError, nanovdb.tools.cuda.injectPredicateToMask,
                          grid, cp.zeros(n, dtype=cp.bool_), masks)
        self.assertRaises(ValueError, nanovdb.tools.cuda.activeVoxelCoords, grid, cp.zeros((n, 3), dtype=cp.int32))
        self.assertRaises(ValueError, nanovdb.tools.cuda.gatherBoxStencil, grid,
                          cp.zeros(n + 1, dtype=cp.float32), cp.zeros((n, 27), dtype=cp.float32))

    def test_grid_with_stats_values(self):
        cp = _require_cupy(self)
        # Per-node stats take value indices, so active voxels are not 1..n.
        sphere = nanovdb.tools.createLevelSetSphere(radius=20.0, voxelSize=1.0)
        handle = _on_device(nanovdb.tools.createNanoGridOnIndex(sphere.grid(0)))
        grid = handle.deviceGrid(0)
        handle.deviceDownload()
        rows = handle.grid(0).valueCount()
        self.assertRaises(ValueError, nanovdb.tools.cuda.gatherBoxStencil, grid,
                          cp.arange(rows, dtype=cp.int32), cp.empty((rows, 27), dtype=cp.int32))
        self.assertRaises(ValueError, nanovdb.tools.cuda.activeVoxelCoords, grid, cp.empty((rows, 3), dtype=cp.int32))


@CUDA_REQUIRED
@GPU_REQUIRED
class TestMergeGrids(unittest.TestCase):
    """tools.cuda.mergeGrids: the union of the active voxels of any number of OnIndex device grids."""

    def _grid(self, cp, coords):
        return nanovdb.tools.cuda.voxelsToOnIndexGrid(cp.asarray(coords, dtype=cp.int32))

    def _stats(self, handle):
        """(active voxels, (leaf, lower, upper) node counts, grid bytes)."""
        handle.deviceDownload()
        tree = handle.grid(0).tree()
        return (int(tree.activeVoxelCount()), (tree.nodeCount(0), tree.nodeCount(1), tree.nodeCount(2)),
                int(handle.gridSize(0)))

    def test_disjoint_union_is_the_sum(self):
        cp = _require_cupy(self)
        sets = [[[0, 0, 0], [1, 0, 0]], [[5, 0, 0]], [[0, 9, 0], [0, 10, 0]], [[4096, 0, 0]]]  # the last needs a new upper node
        handles = [self._grid(cp, s) for s in sets]
        merged = nanovdb.tools.cuda.mergeGrids([h.deviceGrid(0) for h in handles])
        self.assertEqual(self._stats(merged)[0], sum(len(s) for s in sets))

    def test_overlap_matches_merging_in_pairs(self):
        cp = _require_cupy(self)
        a = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
        b = [[2, 0, 0], [3, 0, 0]]  # shares (2, 0, 0) with a
        c = [[0, 9, 0], [4096, 0, 0]]
        handles = [self._grid(cp, s) for s in (a, b, c)]
        unique = len({tuple(p) for p in a + b + c})
        together = nanovdb.tools.cuda.mergeGrids([h.deviceGrid(0) for h in handles])
        ab = nanovdb.tools.cuda.mergeGrids([handles[0].deviceGrid(0), handles[1].deviceGrid(0)])
        inPairs = nanovdb.tools.cuda.mergeGrids([ab.deviceGrid(0), handles[2].deviceGrid(0)])
        self.assertEqual(self._stats(together)[0], unique)
        self.assertEqual(self._stats(together), self._stats(inPairs))

    def test_single_grid_is_a_copy(self):
        cp = _require_cupy(self)
        handle = self._grid(cp, [[0, 0, 0], [0, 1, 0], [0, 2, 0]])
        merged = nanovdb.tools.cuda.mergeGrids([handle.deviceGrid(0)])
        self.assertNotEqual(merged.deviceData(), handle.deviceData())
        self.assertEqual(self._stats(merged), self._stats(handle))


@CUDA_REQUIRED
@GPU_REQUIRED
class TestNumbaDeviceFunctions(unittest.TestCase):
    """nanovdb.numba's device functions in Numba kernels, against the host grid."""

    def setUp(self):
        self.cuda = _require_numba(self)
        from numba import config
        config.CUDA_LOW_OCCUPANCY_WARNINGS = False  # the test grids are small

    def _run(self, function, grid, points, width=None):
        """function(grid, *points[n]) for each row of points, as float64: an
        (N,) array, or (N, width) for functions that return a tuple."""
        import numpy as np
        cuda = self.cuda
        if width is None:
            @cuda.jit(link=nanovdb.numba.link)
            def kernel(g, p, out):
                n = cuda.grid(1)
                if n < p.shape[0]:
                    out[n] = function(g, p[n, 0], p[n, 1], p[n, 2])
            out = cuda.device_array(len(points), np.float64)
        else:
            @cuda.jit(link=nanovdb.numba.link)
            def kernel(g, p, out):
                n = cuda.grid(1)
                if n < p.shape[0]:
                    r = function(g, p[n, 0], p[n, 1], p[n, 2])
                    for c in range(width):
                        out[n, c] = r[c]
            out = cuda.device_array((len(points), width), np.float64)
        kernel.forall(len(points))(grid.data(), cuda.to_device(points), out)
        return out.copy_to_host()

    def test_import_is_lazy(self):
        import subprocess
        import sys
        code = ("import os, sys\n"
                "for p in os.environ.get('PATH', '').split(os.pathsep):\n"
                "    if hasattr(os, 'add_dll_directory') and os.path.isdir(p):\n"
                "        os.add_dll_directory(p)\n"
                "import nanovdb\n"
                "nanovdb.numba.Float, nanovdb.numba.link\n"
                "print('numba' in sys.modules)\n")
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip(), "False")

    def test_link_and_names(self):
        import os
        files = nanovdb.numba.link
        self.assertEqual(len(files), 1)
        self.assertTrue(files[0].endswith("nanovdb_numba.ptx") and os.path.isfile(files[0]))
        with self.assertRaises(AttributeError):
            nanovdb.numba.Float.nope
        with self.assertRaises(AttributeError):
            nanovdb.numba.nope

    def test_every_function_links(self):
        # Each namespace's docstring lists its functions; one kernel per
        # namespace calls them all, so a declaration that matches no PTX
        # function fails to link.
        import re
        import types
        listing = re.compile(r"^\s+(\w+)\(grid, ([^)]*)\) -> (.+)$", re.M)
        namespaces = [nanovdb.numba] + [v for v in vars(nanovdb.numba).values() if isinstance(v, types.ModuleType)]
        total = 0
        for ns in namespaces:
            functions = listing.findall(ns.__doc__)
            self.assertTrue(functions, ns.__name__)
            lines = ["def kernel(grid, out):"]
            for n, (name, args, result) in enumerate(functions):
                zero = "0" if args == "i, j, k" else "0.0"
                lines.append(f"    r{n} = ns.{name}(grid, {zero}, {zero}, {zero})")
                lines.append(f"    out[{n}] = r{n}[0]" if result.startswith("UniTuple") else f"    out[{n}] = r{n}")
            scope = {"ns": ns}
            exec("\n".join(lines), scope)
            self.cuda.jit("void(uint64, float64[:])", link=nanovdb.numba.link)(scope["kernel"])
            total += len(functions)
        # getValue and isActive for each build type, sample for the sampleable
        # types, gradient for the floating-point ones, and the transforms.
        sampleable = ("Float", "Double", "Int32", "Vec3f")
        floatingPoint = ("Float", "Double")
        transforms = ("worldToIndex", "indexToWorld", "worldToIndexF", "indexToWorldF")
        self.assertEqual([name for name, _, _ in listing.findall(nanovdb.numba.__doc__)], list(transforms))
        self.assertEqual(total, 2 * (len(namespaces) - 1) + len(sampleable) + len(floatingPoint) + len(transforms))

    def test_wrong_grid_type_aborts(self):
        # A grid of another type aborts the kernel, which leaves the CUDA
        # context unusable, so the launch runs in its own process.
        import subprocess
        import sys
        code = ("import os, sys\n"
                "for p in os.environ.get('PATH', '').split(os.pathsep):\n"
                "    if hasattr(os, 'add_dll_directory') and os.path.isdir(p):\n"
                "        os.add_dll_directory(p)\n"
                "import numpy as np, nanovdb\n"
                "from numba import cuda\n"
                "@cuda.jit(link=nanovdb.numba.link)\n"
                "def kernel(grid, out):\n"
                "    out[0] = nanovdb.numba.Float.getValue(grid, 0, 0, 0)\n"
                "handle = nanovdb.DeviceGridHandle(nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Double))\n"
                "handle.deviceUpload()\n"
                "out = cuda.device_array(1, np.float32)\n"
                "kernel[1, 1](handle.deviceGrid(0).data(), out)\n"
                "cuda.synchronize()\n"
                "print('no error')\n")
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertNotIn("no error", result.stdout)
        self.assertIn("CudaAPIError", result.stderr)

    def test_float_grid(self):
        import numpy as np
        handle = _sphere_on_device()
        grid = handle.deviceGrid(0)
        host = handle.grid(0)
        accessor = host.getAccessor()
        rng = np.random.default_rng(0)
        ijk = rng.integers(-25, 25, (2000, 3)).astype(np.int32)
        F = nanovdb.numba.Float
        self.assertTrue(np.array_equal(self._run(F.getValue, grid, ijk),
                                       [accessor.getValue(tuple(c)) for c in ijk.tolist()]))
        active = self._run(F.isActive, grid, ijk)
        self.assertTrue(np.array_equal(active, [accessor.isActive(tuple(c)) for c in ijk.tolist()]))
        self.assertTrue(0 < active.sum() < len(ijk))

        xyz = rng.uniform(-25.0, 25.0, (500, 3)).astype(np.float32)
        sampler = nanovdb.math.createTrilinearSampler(host)
        points = [nanovdb.math.Vec3f(*p) for p in xyz.tolist()]
        np.testing.assert_allclose(self._run(F.sample, grid, xyz), [sampler(p) for p in points], atol=1e-5)
        np.testing.assert_allclose(self._run(F.gradient, grid, xyz, width=3),
                                   [list(sampler.gradient(p)) for p in points], atol=1e-5)

    def test_double_grid(self):
        import numpy as np
        handle = _on_device(nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Double, radius=20.0))
        grid = handle.deviceGrid(0)
        host = handle.grid(0)
        xyz = np.random.default_rng(1).uniform(-25.0, 25.0, (500, 3))
        sampler = nanovdb.math.createTrilinearSampler(host)
        points = [nanovdb.math.Vec3d(*p) for p in xyz.tolist()]
        D = nanovdb.numba.Double
        np.testing.assert_allclose(self._run(D.sample, grid, xyz), [sampler(p) for p in points], atol=1e-12)
        np.testing.assert_allclose(self._run(D.gradient, grid, xyz, width=3),
                                   [list(sampler.gradient(p)) for p in points], atol=1e-12)

    def test_typed_values(self):
        import numpy as np
        block = [(i, j, k) for i in range(4) for j in range(4) for k in range(4)]
        probes = np.array(block + [(9, 9, 9), (-1, 0, 0)], dtype=np.int32)
        Vec3f, Vec4d = nanovdb.math.Vec3f, nanovdb.math.Vec4d
        cases = [
            (nanovdb.tools.build.Int32Grid, nanovdb.numba.Int32, -1, lambda i, j, k: 100 * i + 10 * j + k, None),
            (nanovdb.tools.build.UInt8Grid, nanovdb.numba.UInt8, 0, lambda i, j, k: 200 + i + j + k, None),
            (nanovdb.tools.build.Vec3fGrid, nanovdb.numba.Vec3f, Vec3f(0.0), lambda i, j, k: Vec3f(i, j + 0.5, -k), 3),
            (nanovdb.tools.build.Vec4dGrid, nanovdb.numba.Vec4d, Vec4d(0.0, 0.0, 0.0, 0.0),
             lambda i, j, k: Vec4d(i, j, k, 0.25), 4),
        ]
        for cls, ns, background, value, width in cases:
            with self.subTest(ns.__name__):
                build = cls(background, "", nanovdb.GridClass.Unknown)
                for ijk in block:
                    build.setValue(nanovdb.math.Coord(*ijk), value(*ijk))
                handle = _on_device(nanovdb.tools.createNanoGrid(build))
                accessor = handle.grid(0).getAccessor()
                want = [accessor.getValue(tuple(c)) for c in probes.tolist()]
                if width is not None:
                    want = [list(v) for v in want]
                got = self._run(ns.getValue, handle.deviceGrid(0), probes, width)
                self.assertTrue(np.array_equal(got, want))
                active = self._run(ns.isActive, handle.deviceGrid(0), probes)
                self.assertTrue(np.array_equal(active, [1.0] * len(block) + [0.0, 0.0]))

    def test_half_grid(self):
        import numpy as np
        handle = _on_device(nanovdb.tools.createNanoGridHalf(nanovdb.tools.createLevelSetSphere(radius=20.0).grid()))
        accessor = handle.grid(0).getAccessor()
        ijk = np.random.default_rng(2).integers(-25, 25, (2000, 3)).astype(np.int32)
        got = self._run(nanovdb.numba.Half.getValue, handle.deviceGrid(0), ijk)
        self.assertTrue(np.array_equal(got, [accessor.getValue(tuple(c)) for c in ijk.tolist()]))

    def test_index_grid(self):
        import numpy as np
        handle = _on_device(nanovdb.tools.createNanoGridOnIndex(nanovdb.tools.createLevelSetSphere(radius=20.0).grid()))
        accessor = handle.grid(0).getAccessor()
        ijk = np.random.default_rng(3).integers(-25, 25, (2000, 3)).astype(np.int32)
        got = self._run(nanovdb.numba.OnIndex.getValue, handle.deviceGrid(0), ijk)
        want = [accessor.getValue(tuple(c)) for c in ijk.tolist()]
        self.assertTrue(np.array_equal(got, want))
        self.assertTrue(0 in want and max(want) > 0)

    def test_transforms(self):
        import numpy as np
        handle = _on_device(nanovdb.tools.createLevelSetSphere(radius=10.0, voxelSize=0.5, origin=(1.0, -2.0, 3.0)))
        grid = handle.deviceGrid(0)
        host = handle.grid(0)
        xyz = np.random.default_rng(4).uniform(-10.0, 10.0, (200, 3))
        cases = [
            (nanovdb.numba.worldToIndex, host.worldToIndex, np.float64, nanovdb.math.Vec3d),
            (nanovdb.numba.indexToWorld, host.indexToWorld, np.float64, nanovdb.math.Vec3d),
            (nanovdb.numba.worldToIndexF, host.worldToIndexF, np.float32, nanovdb.math.Vec3f),
            (nanovdb.numba.indexToWorldF, host.indexToWorldF, np.float32, nanovdb.math.Vec3f),
        ]
        for function, reference, dtype, vec in cases:
            points = xyz.astype(dtype)
            want = [list(reference(vec(*p))) for p in points.tolist()]
            np.testing.assert_allclose(self._run(function, grid, points, width=3), want, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
