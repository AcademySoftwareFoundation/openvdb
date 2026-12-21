#!/usr/bin/env python
# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import os

# If on Windows, add required dll directories from our binary build tree
if 'add_dll_directory' in dir(os):
    config = os.path.basename(os.getcwd())
    os.add_dll_directory(os.getcwd() + '\\..\\..\\..\\..\\openvdb\\openvdb\\' + config)
    for p in os.environ.get('PATH', '').split(os.pathsep):
        if os.path.isdir(p):
            try:
                os.add_dll_directory(p)
            except OSError:
                pass

import nanovdb
import unittest
import gc
import tempfile


def build_nano_grid(buildGridClass, background, name, gridClass, func, bbox):
    """The C++ idiom: fill a tools::build::Grid with func over bbox, then
    convert it with tools::createNanoGrid."""
    grid = buildGridClass(background, name, gridClass)
    grid(func, bbox)
    return nanovdb.tools.createNanoGrid(grid)


class TestVersion(unittest.TestCase):
    def test_operators(self):
        currentVersion = nanovdb.Version()
        initialVersion = nanovdb.Version(1, 0, 0)
        self.assertEqual(initialVersion.getMajor(), 1)
        self.assertEqual(initialVersion.getMinor(), 0)
        self.assertEqual(initialVersion.getPatch(), 0)
        self.assertTrue(currentVersion > initialVersion)
        self.assertFalse(currentVersion < initialVersion)
        self.assertFalse(currentVersion == initialVersion)
        self.assertTrue(initialVersion.age() < 0)

        alsoCurrentVersion = nanovdb.Version(currentVersion.id())
        self.assertTrue(currentVersion == alsoCurrentVersion)
        self.assertFalse(currentVersion > alsoCurrentVersion)
        self.assertTrue(currentVersion >= alsoCurrentVersion)
        self.assertFalse(currentVersion < alsoCurrentVersion)
        self.assertTrue(currentVersion <= alsoCurrentVersion)


class TestCoord(unittest.TestCase):
    def test_operators(self):
        ijk = nanovdb.math.Coord()
        self.assertEqual(ijk[0], 0)
        self.assertEqual(ijk[1], 0)
        self.assertEqual(ijk[2], 0)
        self.assertEqual(ijk.x, 0)
        self.assertEqual(ijk.y, 0)
        self.assertEqual(ijk.z, 0)

        ijk.x = 1
        ijk[1] = 2
        ijk.z += 3
        self.assertEqual(ijk, nanovdb.math.Coord(1, 2, 3))
        self.assertNotEqual(ijk, nanovdb.math.Coord(4))

    def test_hash(self):
        self.assertEqual(0, nanovdb.math.Coord(1, 2, 3).octant())
        self.assertEqual(0, nanovdb.math.Coord(1, 9, 3).octant())
        self.assertEqual(1, nanovdb.math.Coord(-1, 2, 3).octant())
        self.assertEqual(2, nanovdb.math.Coord(1, -2, 3).octant())
        self.assertEqual(3, nanovdb.math.Coord(-1, -2, 3).octant())
        self.assertEqual(4, nanovdb.math.Coord(1, 2, -3).octant())
        self.assertEqual(5, nanovdb.math.Coord(-1, 2, -3).octant())
        self.assertEqual(6, nanovdb.math.Coord(1, -2, -3).octant())
        self.assertEqual(7, nanovdb.math.Coord(-1, -2, -3).octant())


class TestVec3dBBox(unittest.TestCase):
    def test_functions(self):
        bbox = nanovdb.math.Vec3dBBox()
        self.assertTrue(bbox.empty())

        bbox.expand(nanovdb.math.Vec3d(57.0, -31.0, 60.0))
        self.assertTrue(bbox.empty())
        self.assertEqual(nanovdb.math.Vec3d(0.0), bbox.dim())
        self.assertEqual(57.0, bbox[0][0])
        self.assertEqual(-31.0, bbox[0][1])
        self.assertEqual(60.0, bbox[0][2])
        self.assertEqual(57.0, bbox[1][0])
        self.assertEqual(-31.0, bbox[1][1])
        self.assertEqual(60.0, bbox[1][2])

        bbox.expand(nanovdb.math.Vec3d(58.0, 0.0, 62.0))
        self.assertFalse(bbox.empty())
        self.assertEqual(nanovdb.math.Vec3d(1.0, 31.0, 2.0), bbox.dim())
        self.assertEqual(57.0, bbox[0][0])
        self.assertEqual(-31.0, bbox[0][1])
        self.assertEqual(60.0, bbox[0][2])
        self.assertEqual(58.0, bbox[1][0])
        self.assertEqual(0.0, bbox[1][1])
        self.assertEqual(62.0, bbox[1][2])


class TestCoordBBox(unittest.TestCase):
    def test_functions(self):
        bbox = nanovdb.math.CoordBBox()
        self.assertTrue(bbox.empty())

        bbox.expand(nanovdb.math.Coord(57, -31, 60))
        self.assertFalse(bbox.empty())
        self.assertEqual(nanovdb.math.Coord(1), bbox.dim())
        self.assertEqual(57, bbox[0][0])
        self.assertEqual(-31, bbox[0][1])
        self.assertEqual(60, bbox[0][2])
        self.assertEqual(57, bbox[1][0])
        self.assertEqual(-31, bbox[1][1])
        self.assertEqual(60, bbox[1][2])

        bbox.expand(nanovdb.math.Coord(58, 0, 62))
        self.assertFalse(bbox.empty())
        self.assertEqual(nanovdb.math.Coord(2, 32, 3), bbox.dim())
        self.assertEqual(57, bbox[0][0])
        self.assertEqual(-31, bbox[0][1])
        self.assertEqual(60, bbox[0][2])
        self.assertEqual(58, bbox[1][0])
        self.assertEqual(0, bbox[1][1])
        self.assertEqual(62, bbox[1][2])

    def test_convert(self):
        bbox = nanovdb.math.CoordBBox(
            nanovdb.math.Coord(57, -31, 60), nanovdb.math.Coord(58, 0, 62)
        )
        bbox2 = bbox.asDouble()
        self.assertFalse(bbox2.empty())
        self.assertEqual(nanovdb.math.Vec3d(57.0, -31.0, 60.0), bbox2.min)
        self.assertEqual(nanovdb.math.Vec3d(59.0, 1.0, 63.0), bbox2.max)

    def test_iterator(self):
        bbox = nanovdb.math.CoordBBox(
            nanovdb.math.Coord(57, -31, 60), nanovdb.math.Coord(58, 0, 62)
        )
        ijk = iter(bbox)
        for i in range(bbox.min[0], bbox.max[0] + 1):
            for j in range(bbox.min[1], bbox.max[1] + 1):
                for k in range(bbox.min[2], bbox.max[2] + 1):
                    self.assertTrue(iter)
                    coord = next(ijk)
                    self.assertTrue(bbox.isInside(coord))
                    self.assertEqual(coord.x, i)
                    self.assertEqual(coord.y, j)
                    self.assertEqual(coord.z, k)

    def test_create_cube(self):
        self.assertEqual(
            nanovdb.math.Coord(-7, -7, -7),
            nanovdb.math.CoordBBox.createCube(nanovdb.math.Coord(-7), 8).min,
        )
        self.assertEqual(
            nanovdb.math.Coord(0, 0, 0),
            nanovdb.math.CoordBBox.createCube(nanovdb.math.Coord(-7), 8).max,
        )
        self.assertEqual(
            nanovdb.math.Coord(-7, -7, -7), nanovdb.math.CoordBBox.createCube(-7, 0).min
        )
        self.assertEqual(
            nanovdb.math.Coord(0, 0, 0), nanovdb.math.CoordBBox.createCube(-7, 0).max
        )


class TestVec3(unittest.TestCase):
    def test_float(self):
        a = nanovdb.math.Vec3f()
        self.assertEqual(a, nanovdb.math.Vec3f(0.0))
        b = nanovdb.math.Vec3f(1.0)
        self.assertEqual(b[0], 1.0)
        self.assertEqual(b[1], 1.0)
        self.assertEqual(b[2], 1.0)
        c = a + b
        c[0] = 2.0
        c[1] = 3.0
        c[2] = 4.0

        self.assertEqual(a + b, b)
        self.assertEqual(b - c, -nanovdb.math.Vec3f(1.0, 2.0, 3.0))
        self.assertEqual(c * 5.0, nanovdb.math.Vec3f(10.0, 15.0, 20.0))
        self.assertEqual(b.cross(c), nanovdb.math.Vec3f(1.0, -2.0, 1.0))
        self.assertEqual(c.dot(c), c.lengthSqr())

    def test_double(self):
        a = nanovdb.math.Vec3d()
        self.assertEqual(a, nanovdb.math.Vec3d(0.0))
        b = nanovdb.math.Vec3d(1.0)
        self.assertEqual(b[0], 1.0)
        self.assertEqual(b[1], 1.0)
        self.assertEqual(b[2], 1.0)
        c = a + b
        c[0] = 2.0
        c[1] = 3.0
        c[2] = 4.0

        self.assertEqual(a + b, b)
        self.assertEqual(b - c, -nanovdb.math.Vec3d(1.0, 2.0, 3.0))
        self.assertEqual(c * 5.0, nanovdb.math.Vec3d(10.0, 15.0, 20.0))
        self.assertEqual(b.cross(c), nanovdb.math.Vec3d(1.0, -2.0, 1.0))
        self.assertEqual(c.dot(c), c.lengthSqr())

    def test_scalar_on_left(self):
        for Vec3 in (nanovdb.math.Vec3f, nanovdb.math.Vec3d):
            v = Vec3(1.0, 2.0, 4.0)
            self.assertEqual(2.0 * v, Vec3(2.0, 4.0, 8.0))
            self.assertEqual(4.0 / v, Vec3(4.0, 2.0, 1.0))

    def test_rounding_range(self):
        for Vec3 in (nanovdb.math.Vec3f, nanovdb.math.Vec3d):
            v = Vec3(-1.5, 0.5, 2.25)
            self.assertEqual(v.floor(), nanovdb.math.Coord(-2, 0, 2))
            self.assertEqual(v.round(), nanovdb.math.Coord(-1, 1, 2))
            for op in ("floor", "ceil", "round"):
                self.assertRaises(ValueError, getattr(Vec3(float("nan"), 0, 0), op))
                self.assertRaises(OverflowError, getattr(Vec3(0, float("inf"), 0), op))
                self.assertRaises(OverflowError, getattr(Vec3(0, 0, 1e10), op))
        self.assertEqual(nanovdb.math.Vec3d(-2.0**31, 0, 2.0**31 - 1).floor(),
                         nanovdb.math.Coord(-2**31, 0, 2**31 - 1))
        self.assertRaises(ValueError, nanovdb.math.Coord.Floor, nanovdb.math.Vec3d(float("nan"), 0, 0))
        self.assertRaises(OverflowError, nanovdb.math.Coord.Floor, nanovdb.math.Vec3f(0, 0, 1e10))


class TestVec4(unittest.TestCase):
    def test_float(self):
        a = nanovdb.math.Vec4f()
        self.assertEqual(a, nanovdb.math.Vec4f(0.0))
        b = nanovdb.math.Vec4f(1.0)
        self.assertEqual(b[0], 1.0)
        self.assertEqual(b[1], 1.0)
        self.assertEqual(b[2], 1.0)
        self.assertEqual(b[3], 1.0)
        c = a + b
        c[0] = 2.0
        c[1] = 3.0
        c[2] = 4.0
        c[3] = 5.0

        self.assertEqual(a + b, b)
        self.assertEqual(b - c, -nanovdb.math.Vec4f(1.0, 2.0, 3.0, 4.0))
        self.assertEqual(c * 5.0, nanovdb.math.Vec4f(10.0, 15.0, 20.0, 25.0))
        self.assertEqual(c.lengthSqr(), 54.0)

    def test_double(self):
        a = nanovdb.math.Vec4d()
        self.assertEqual(a, nanovdb.math.Vec4d(0.0))
        b = nanovdb.math.Vec4d(1.0)
        self.assertEqual(b[0], 1.0)
        self.assertEqual(b[1], 1.0)
        self.assertEqual(b[2], 1.0)
        self.assertEqual(b[3], 1.0)
        c = a + b
        c[0] = 2.0
        c[1] = 3.0
        c[2] = 4.0
        c[3] = 5.0

        self.assertEqual(a + b, b)
        self.assertEqual(b - c, -nanovdb.math.Vec4d(1.0, 2.0, 3.0, 4.0))
        self.assertEqual(c * 5.0, nanovdb.math.Vec4d(10.0, 15.0, 20.0, 25.0))
        self.assertEqual(c.lengthSqr(), 54.0)

    def test_int(self):
        a = nanovdb.math.Vec4i(7, -7, 9, 0)
        self.assertEqual(a[1], -7)
        self.assertEqual(a + nanovdb.math.Vec4i(1), nanovdb.math.Vec4i(8, -6, 10, 1))
        self.assertEqual(a.lengthSqr(), 179)
        # Integer division truncates toward zero, per component.
        self.assertEqual(a / 2, nanovdb.math.Vec4i(3, -3, 4, 0))
        self.assertEqual(a.min(), -7)
        self.assertEqual(a.max(), 9)
        self.assertFalse(hasattr(a, "normalize"))
        self.assertFalse(hasattr(a, "round"))

    def test_int_checked_arithmetic(self):
        Vec4i = nanovdb.math.Vec4i
        a = Vec4i(7, -7, 9, 1)
        self.assertEqual(2 * a, Vec4i(14, -14, 18, 2))
        self.assertEqual(63 / a, Vec4i(9, -9, 7, 63))
        self.assertEqual(a / Vec4i(2, 2, -2, 1), Vec4i(3, -3, -4, 1))
        b = Vec4i(a)
        b += Vec4i(1)
        b *= 2
        b /= 4
        self.assertEqual(b, Vec4i(4, -3, 5, 1))
        self.assertRaises(ZeroDivisionError, lambda: a / Vec4i(1, 0, 1, 1))
        self.assertRaises(ZeroDivisionError, lambda: a / 0)
        self.assertRaises(ZeroDivisionError, lambda: 1 / Vec4i(0))
        lo, hi = -2**31, 2**31 - 1
        self.assertRaises(OverflowError, lambda: Vec4i(lo, 0, 0, 0) / -1)
        self.assertRaises(OverflowError, lambda: -Vec4i(lo, 0, 0, 0))
        self.assertRaises(OverflowError, lambda: Vec4i(hi) + Vec4i(1))
        self.assertRaises(OverflowError, lambda: Vec4i(50000) * Vec4i(50000))
        # Scalars beyond int32 reach the range check rather than a TypeError.
        self.assertEqual(Vec4i(0) * 2**40, Vec4i(0))
        self.assertEqual(Vec4i(5) / 2**40, Vec4i(0))
        self.assertRaises(OverflowError, lambda: Vec4i(1) * 2**40)
        self.assertRaises(OverflowError, lambda: -2**63 / Vec4i(-1))
        # dot and lengthSqr are exact, whatever their size.
        self.assertEqual(Vec4i(lo).lengthSqr(), 4 * lo * lo)
        self.assertEqual(Vec4i(50000, 0, 0, 0).dot(Vec4i(50000, 1, 1, 1)), 2500000000)

    def test_min_max(self):
        for Vec4 in (nanovdb.math.Vec4f, nanovdb.math.Vec4d):
            v = Vec4(2.0, -3.5, 7.25, 0.0)
            self.assertEqual(v.min(), -3.5)
            self.assertEqual(v.max(), 7.25)

    def test_floor_ceil_round(self):
        for Vec4 in (nanovdb.math.Vec4f, nanovdb.math.Vec4d):
            v = Vec4(1.5, -1.5, 2.25, -2.75)
            self.assertIsInstance(v.floor(), nanovdb.math.Vec4i)
            self.assertEqual(v.floor(), nanovdb.math.Vec4i(1, -2, 2, -3))
            self.assertEqual(v.ceil(), nanovdb.math.Vec4i(2, -1, 3, -2))
            # Halfway cases round toward +inf, matching Vec3.round().
            self.assertEqual(v.round(), nanovdb.math.Vec4i(2, -1, 2, -3))
            v3 = nanovdb.math.Vec3d(v[0], v[1], v[2])
            self.assertEqual([v3.round()[i] for i in range(3)], [v.round()[i] for i in range(3)])
            for op in ("floor", "ceil", "round"):
                self.assertRaises(ValueError, getattr(Vec4(0, 0, 0, float("nan")), op))
                self.assertRaises(OverflowError, getattr(Vec4(-1e10, 0, 0, 0), op))

    def test_scalar_on_left(self):
        for Vec4 in (nanovdb.math.Vec4f, nanovdb.math.Vec4d):
            v = Vec4(1.0, 2.0, 4.0, 8.0)
            self.assertEqual(2.0 * v, Vec4(2.0, 4.0, 8.0, 16.0))
            self.assertEqual(8.0 / v, Vec4(8.0, 4.0, 2.0, 1.0))


class TestRgba8(unittest.TestCase):
    def test(self):
        a = nanovdb.math.Rgba8()
        self.assertEqual(a, nanovdb.math.Rgba8(0))
        b = nanovdb.math.Rgba8(127)
        self.assertEqual(b[0], 127)
        self.assertEqual(b[1], 127)
        self.assertEqual(b[2], 127)
        self.assertEqual(b[3], 127)
        b.r = 255
        b.g = 255
        b.b = 255
        b.a = 255
        self.assertEqual(b.packed, 2**32 - 1)
        self.assertEqual(b.asFloat(0), 1.0)
        self.assertEqual(b.asFloat(1), 1.0)
        self.assertEqual(b.asFloat(2), 1.0)
        self.assertEqual(b.asFloat(3), 1.0)
        self.assertEqual(b.asVec3f(), nanovdb.math.Vec3f(1.0))
        self.assertEqual(b.asVec4f(), nanovdb.math.Vec4f(1.0))


class TestMask(unittest.TestCase):
    def test_leaf_mask(self):
        self.assertEqual(8, nanovdb.LeafMask.wordCount())
        self.assertEqual(512, nanovdb.LeafMask.bitCount())
        self.assertEqual(8 * 8, nanovdb.LeafMask.memUsage())

        mask = nanovdb.LeafMask()
        self.assertEqual(0, mask.countOn())
        self.assertTrue(mask.isOff())
        self.assertFalse(mask.isOn())
        for i in range(nanovdb.LeafMask.bitCount()):
            self.assertFalse(mask.isOn(i))
            self.assertTrue(mask.isOff(i))

        for i in range(1000):
            self.assertEqual(512, mask.findNextOn(i))
            self.assertEqual(512, mask.findPrevOn(i))
            self.assertEqual(i if i < 512 else 512, mask.findNextOff(i))
            self.assertEqual(i if i < 512 else 512, mask.findPrevOff(i))

        mask.setOn(256)
        self.assertFalse(mask.isOff())
        self.assertFalse(mask.isOn())


class TestMap(unittest.TestCase):
    def test_functions(self):
        map1 = nanovdb.Map()
        map2 = nanovdb.Map()

        self.assertEqual(nanovdb.math.Vec3d(1.0), map1.getVoxelSize())
        map1.set(1.0, nanovdb.math.Vec3d(0.0))
        self.assertEqual(nanovdb.math.Vec3d(1.0), map1.getVoxelSize())
        map2.set(2.0, nanovdb.math.Vec3d(0.0))
        self.assertEqual(nanovdb.math.Vec3d(2.0), map2.getVoxelSize())
        map1 = map2
        self.assertEqual(nanovdb.math.Vec3d(2.0), map2.getVoxelSize())
        self.assertEqual(nanovdb.math.Vec3d(2.0), map1.getVoxelSize())


class TestGrid(unittest.TestCase):
    def test_float_grid(self):
        handle = nanovdb.tools.createFogVolumeSphere()
        self.assertEqual(handle.gridCount(), 1)
        for i in range(handle.gridCount()):
            self.assertTrue(handle.gridSize(i) > 0)
            self.assertEqual(handle.gridType(i), nanovdb.GridType.Float)
            grid = handle.grid(i)
            self.assertIsNotNone(grid)
            accessor = nanovdb.FloatReadAccessor(grid)
            coord = nanovdb.math.Coord(0)
            self.assertEqual(accessor.getValue(0, 0, 0), accessor.getValue(coord))
            self.assertEqual(accessor.getValue(coord), accessor(coord))
            self.assertEqual(accessor(coord), accessor(0, 0, 0))
            self.assertTrue(accessor.isActive(coord))
            nodeInfo = accessor.getNodeInfo(coord)
            self.assertTrue(nodeInfo.bbox.isInside(coord))
            self.assertEqual(accessor.probeValue(coord), (1.0, True))

    def test_checksum(self):
        handle = nanovdb.tools.createFogVolumeTorus()
        self.assertEqual(handle.gridCount(), 1)
        for i in range(handle.gridCount()):
            self.assertTrue(handle.gridSize(i) > 0)
            self.assertEqual(handle.gridType(i), nanovdb.GridType.Float)
            grid = handle.grid(i)
            self.assertIsNotNone(grid)
            checksum = grid.checksum()
            nanovdb.tools.updateChecksum(grid, nanovdb.CheckMode.Default)
            updatedChecksum = grid.checksum()
            self.assertEqual(checksum, updatedChecksum)

    def test_update_checksum_keeps_mode(self):
        # C++ updateChecksum(gridData) recomputes with the grid's current mode.
        grid = nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Float, 20.0)[0]
        nanovdb.tools.updateChecksum(grid, nanovdb.CheckMode.Full)
        full = grid.checksum()
        nanovdb.tools.updateChecksum(grid)
        self.assertTrue(grid.checksum().isFull())
        self.assertEqual(grid.checksum(), full)

    def test_mem_usage(self):
        # GridData::memUsage is static in C++: the header size, callable on
        # the class or an instance. The whole grid is gridSize().
        grid = nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Float, 20.0)[0]
        self.assertEqual(grid.memUsage(), nanovdb.Grid.memUsage())
        self.assertEqual(grid.memUsage(), 672)
        self.assertGreater(grid.gridSize(), grid.memUsage())


class TestRootNamespace(unittest.TestCase):
    def test_math_aliases(self):
        # NanoVDB C++ declares these in namespace nanovdb as well as
        # nanovdb::math; the bindings mirror both spellings.
        for name in ("Coord", "Vec3f", "Vec3d", "Vec4f", "Vec4d", "Vec4i",
                     "CoordBBox", "Vec3dBBox"):
            self.assertIs(getattr(nanovdb, name), getattr(nanovdb.math, name))
        self.assertEqual(nanovdb.Vec3f(1.0, 2.0, 3.0)[2], 3.0)

    def test_enums_are_scoped(self):
        # The C++ enums are enum class, so their values stay inside the enum:
        # exporting them collided (nanovdb.LevelSet was a GridBlindDataSemantic,
        # nanovdb.Vec3f a GridType).
        for name in ("LevelSet", "FogVolume", "Unknown", "End", "Float",
                     "OnIndex", "PointIndex", "PointPosition", "ChannelArray"):
            self.assertFalse(hasattr(nanovdb, name), name)
        self.assertEqual(nanovdb.GridClass.LevelSet.name, "LevelSet")
        self.assertEqual(nanovdb.GridType.Vec3f.name, "Vec3f")


class TestSequenceArguments(unittest.TestCase):
    def test_tuples_convert_to_math_types(self):
        handle = nanovdb.tools.createLevelSetSphere(
            nanovdb.GridType.Float, 20.0, (1, 2, 3))
        acc = handle[0].getAccessor()
        self.assertEqual(acc.getValue((1, 2, 3)), acc.getValue(nanovdb.math.Coord(1, 2, 3)))
        self.assertEqual(acc.getValue([1, 2, 3]), acc.getValue(nanovdb.math.Coord(1, 2, 3)))
        self.assertEqual(nanovdb.math.Coord((4, 5, 6)), nanovdb.math.Coord(4, 5, 6))
        self.assertEqual(nanovdb.math.Vec3d([1, 2, 3]), nanovdb.math.Vec3d(1.0, 2.0, 3.0))
        self.assertEqual(nanovdb.math.Vec4f((1, 2, 3, 4)), nanovdb.math.Vec4f(1.0, 2.0, 3.0, 4.0))

    def test_wrong_sequences_are_rejected(self):
        acc = nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Float, 20.0)[0].getAccessor()
        self.assertRaises(TypeError, acc.getValue, (1, 2))          # wrong length
        self.assertRaises(TypeError, acc.getValue, (1.5, 2, 3))     # Coord is integral
        self.assertRaises(TypeError, nanovdb.math.Vec3f, (1, 2, 3, 4))


class TestSignatures(unittest.TestCase):
    def test_no_untyped_signatures(self):
        # Every parameter and result names a type: none falls back to the
        # untyped "object", which tells an IDE or type checker nothing.
        seen, untyped = set(), []

        def visit(obj, path):
            if id(obj) in seen:
                return
            seen.add(id(obj))
            sigs = getattr(obj, "__nb_signature__", None)
            if sigs:
                for sig in sigs:
                    if ": object" in sig[0] or "-> object" in sig[0]:
                        untyped.append(path)
            if isinstance(obj, type(nanovdb)) or isinstance(obj, type):
                for name, member in vars(obj).items():
                    if not name.startswith("__") or name in ("__init__", "__getitem__", "__call__"):
                        visit(member, path + "." + name)

        visit(nanovdb, "nanovdb")
        self.assertEqual(untyped, [])

    def test_device_tools_say_whether_they_wait(self):
        # Each tools.cuda function either queues its work on a stream argument or
        # says it waits; the create* primitives say they build on the host.
        if not hasattr(nanovdb.tools, "cuda"):
            self.skipTest("built without CUDA")
        cuda = nanovdb.tools.cuda
        for name in dir(cuda):
            fn = getattr(cuda, name)
            if name.startswith("_") or isinstance(fn, type):
                continue
            with self.subTest(name):
                doc = fn.__doc__
                if name.startswith("create"):
                    self.assertIn("Builds the grid on the host", doc)
                    self.assertNotIn("Builds the grid on the host", getattr(nanovdb.tools, name).__doc__)
                    continue
                for sig in fn.__nb_signature__:
                    self.assertIn("stream: int | nanovdb.cuda.CudaStream | None = ", sig[0])
                self.assertTrue("returns without waiting" in doc or "once the work is done" in doc)

    def test_openvdb_types_are_python_names(self):
        if not hasattr(nanovdb.tools, "openToNanoVDB"):
            self.skipTest("built without NANOVDB_USE_OPENVDB")
        for fn in (nanovdb.tools.openToNanoVDB, nanovdb.tools.nanoToOpenVDB):
            self.assertIn("openvdb.GridBase", fn.__nb_signature__[0][0])
            self.assertNotIn("::", fn.__nb_signature__[0][0])


class TestRepr(unittest.TestCase):
    def test_grid_and_handle(self):
        handle = nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Float, 20.0, name="ball")
        self.assertRegex(repr(handle[0]),
                         r"^<nanovdb\.FloatGrid 'ball': LevelSet, \d+ active voxels, index bbox .*>$")
        self.assertEqual(repr(handle),
                         "<nanovdb.GridHandle: 1 grid (float), %d bytes>" % handle.size())
        self.assertEqual(repr(nanovdb.GridHandle()), "<nanovdb.GridHandle: empty>")

    @unittest.skipIf(not nanovdb.isGpuAvailable(), "No CUDA-capable GPU available")
    def test_device_grid_is_not_read_on_the_host(self):
        handle = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float, 20.0)
        handle.deviceUpload()
        self.assertEqual(repr(handle.deviceGrid(0)),
                         "<nanovdb.FloatDeviceGrid: device 0, %d bytes>" % handle.gridSize(0))
        self.assertEqual(repr(handle), "<nanovdb.DeviceGridHandle: 1 grid (float), %d bytes>" % handle.size())



class TestGridHandle(unittest.TestCase):
    def test_bool(self):
        self.assertFalse(nanovdb.GridHandle())
        self.assertTrue(nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Float, 20))

    def test_empty(self):
        self.assertTrue(nanovdb.GridHandle().empty())
        self.assertFalse(nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Float, 20).empty())
        # Removed with the deprecated C++ GridHandle::isEmpty().
        self.assertFalse(hasattr(nanovdb.GridHandle(), "isEmpty"))


class TestGridLifetime(unittest.TestCase):
    def test_accessors_and_samplers_keep_their_grid_alive(self):
        # Each reader outlives every Python reference to its grid and handle.
        ijk = nanovdb.math.Coord(20, 0, 0)

        def sphere(value):
            handle = nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Float, 20)
            handle.grid().getAccessor().setVoxel(ijk, value)
            return handle

        accessor = sphere(7.0).copy().grid().getAccessor()
        samplers = [create(sphere(7.0).grid()) for create in (
            nanovdb.math.createNearestNeighborSampler,
            nanovdb.math.createTrilinearSampler,
            nanovdb.math.createTriquadraticSampler,
            nanovdb.math.createTricubicSampler,
        )]
        gc.collect()
        # Reuse any freed memory for grids holding a different value.
        others = [sphere(-3.0) for _ in range(8)]
        self.assertEqual(accessor(ijk), 7.0)
        for sampler in samplers:
            self.assertEqual(sampler(ijk), 7.0)
        del others


class TestGridHandleExchange(unittest.TestCase):
    def test_list_to_vector(self):
        handle = nanovdb.tools.createLevelSetTorus(nanovdb.GridType.Double)
        self.assertEqual(handle.gridCount(), 1)
        self.assertIsNotNone(handle.grid())
        handles = [handle, handle]
        dstFile = tempfile.NamedTemporaryFile(delete=False)
        dstFile.close()
        try:
            nanovdb.io.writeGrids(dstFile.name, handles)
            # Verify that both grids actually made it into the file. Previously
            # writeGrids re-opened the file per handle with std::ios::trunc, so
            # only the final grid was retained on disk.
            metadata = nanovdb.io.readGridMetaData(dstFile.name)
            self.assertEqual(len(metadata), len(handles))
            readHandles = nanovdb.io.readGrids(dstFile.name)
            self.assertEqual(len(readHandles), len(handles))
            for readHandle in readHandles:
                self.assertEqual(readHandle.gridCount(), 1)
                self.assertEqual(readHandle.gridType(0), nanovdb.GridType.Double)
                self.assertIsInstance(readHandle.grid(), nanovdb.DoubleGrid)
        finally:
            os.unlink(dstFile.name)


class TestPolymorphicGridAccess(unittest.TestCase):
    """handle.grid(n) returns the correct typed Grid subclass selected by
    gridType(n); the legacy per-type accessors (floatGrid(), etc.) are not
    bound."""

    def test_float_grid(self):
        h = nanovdb.tools.createFogVolumeSphere()
        self.assertIsInstance(h.grid(), nanovdb.FloatGrid)
        self.assertEqual(h.grid().gridType(), nanovdb.GridType.Float)

    def test_double_grid(self):
        h = nanovdb.tools.createLevelSetTorus(nanovdb.GridType.Double)
        self.assertIsInstance(h.grid(), nanovdb.DoubleGrid)
        self.assertEqual(h.grid().gridType(), nanovdb.GridType.Double)

    def test_out_of_range_returns_none(self):
        h = nanovdb.tools.createFogVolumeSphere()
        self.assertIsNone(h.grid(99))

    def test_empty_handle_returns_none(self):
        self.assertIsNone(nanovdb.GridHandle().grid())

    def test_typed_accessors_removed(self):
        # The legacy per-type accessors were replaced by handle.grid(n).
        h = nanovdb.tools.createFogVolumeSphere()
        self.assertFalse(hasattr(h, "floatGrid"))
        self.assertFalse(hasattr(h, "doubleGrid"))
        self.assertFalse(hasattr(h, "int32Grid"))
        self.assertFalse(hasattr(h, "vec3fGrid"))
        self.assertFalse(hasattr(h, "rgba8Grid"))


class TestGridBase(unittest.TestCase):
    """Methods that don't depend on BuildT (gridType, gridClass, voxelSize,
    isLevelSet/...) resolve via the Grid base class shared by every typed
    grid subclass."""

    def test_grid_base_class_name(self):
        # Typed grids inherit from a base class named "Grid" (no more "GridData").
        self.assertTrue(any(b.__name__ == "Grid" for b in nanovdb.FloatGrid.__bases__))
        self.assertFalse(hasattr(nanovdb, "GridData"))

    def test_lifted_methods_accessible_via_inheritance(self):
        h = nanovdb.tools.createFogVolumeSphere(name="probe")
        g = h.grid()
        self.assertEqual(g.gridType(), nanovdb.GridType.Float)
        self.assertEqual(g.gridClass(), nanovdb.GridClass.FogVolume)
        self.assertTrue(g.isFogVolume())
        self.assertFalse(g.isLevelSet())
        self.assertEqual(g.gridName(), "probe")
        self.assertEqual(g.shortGridName(), "probe")
        self.assertGreater(g.gridSize(), 0)
        self.assertEqual(g.gridCount(), 1)


class TestGridMetaData(unittest.TestCase):
    """nanovdb.GridMetaData is a type-erased introspector — construct from a
    Grid and query gridType/gridClass/voxelSize/etc. without knowing
    BuildT."""

    def test_constructed_from_grid(self):
        h = nanovdb.tools.createFogVolumeSphere(name="probe")
        m = nanovdb.GridMetaData(h.grid())
        self.assertEqual(m.gridType(), nanovdb.GridType.Float)
        self.assertEqual(m.gridClass(), nanovdb.GridClass.FogVolume)
        self.assertEqual(m.shortGridName(), "probe")
        self.assertTrue(m.isValid())
        self.assertTrue(m.isFogVolume())
        self.assertGreater(m.activeVoxelCount(), 0)
        self.assertEqual(m.blindDataCount(), 0)
        self.assertTrue(nanovdb.GridMetaData.safeCast(h.grid()))


class TestBlindDataEmpty(unittest.TestCase):
    """Blind data API (blindDataCount, blindMetaData, findBlindData,
    findBlindDataForSemantic, getBlindData) returns sensible None/-1
    sentinels on grids that have no blind data channels."""

    def test_no_blind_data(self):
        h = nanovdb.tools.createFogVolumeSphere()
        g = h.grid()
        self.assertEqual(g.blindDataCount(), 0)
        self.assertIsNone(g.blindMetaData(0))
        self.assertEqual(g.findBlindData("anything"), -1)
        self.assertEqual(
            g.findBlindDataForSemantic(nanovdb.GridBlindDataSemantic.PointPosition),
            -1,
        )
        self.assertIsNone(g.getBlindData(0))


class TestSplitMergeCopy(unittest.TestCase):
    """splitGrids(h) -> list of single-grid handles, mergeGrids([h1, h2])
    -> combined handle, h.copy() -> deep buffer copy. mergeGrids must not
    consume its input handles."""

    def test_split_and_merge_roundtrip(self):
        h1 = nanovdb.tools.createFogVolumeSphere(name="a")
        h2 = nanovdb.tools.createLevelSetTorus(nanovdb.GridType.Float, name="b")
        merged = nanovdb.mergeGrids([h1, h2])
        self.assertEqual(merged.gridCount(), 2)
        split = nanovdb.splitGrids(merged)
        self.assertEqual(len(split), 2)
        for s in split:
            self.assertEqual(s.gridCount(), 1)

    def test_merge_does_not_consume_inputs(self):
        # Regression: a previous mergeGrids implementation used
        # nb::cast<HandleT&&> which moved the underlying C++ handle out of
        # the Python wrapper, silently emptying h1/h2 after the call. The
        # binding now reads each handle by const reference.
        h1 = nanovdb.tools.createFogVolumeSphere(name="a")
        h2 = nanovdb.tools.createLevelSetTorus(nanovdb.GridType.Float, name="b")
        sz1, sz2 = h1.size(), h2.size()
        gc1, gc2 = h1.gridCount(), h2.gridCount()

        merged = nanovdb.mergeGrids([h1, h2])

        self.assertEqual(h1.gridCount(), gc1)
        self.assertEqual(h2.gridCount(), gc2)
        self.assertEqual(h1.size(), sz1)
        self.assertEqual(h2.size(), sz2)
        # merged still works
        self.assertEqual(merged.gridCount(), 2)
        self.assertEqual(merged.grid(0).gridName(), "a")
        self.assertEqual(merged.grid(1).gridName(), "b")

    def test_copy_is_deep(self):
        src = nanovdb.tools.createFogVolumeSphere(name="orig")
        cp = src.copy()
        self.assertIsNot(src, cp)
        self.assertEqual(cp.gridCount(), src.gridCount())
        self.assertEqual(cp.grid().gridName(), "orig")


class TestGridHandleSequenceProtocol(unittest.TestCase):
    """GridHandle supports len(), indexing (incl. negative), and iteration.
    handle[i] uses the same polymorphic dispatch as handle.grid(i) but
    raises IndexError out of range, where grid(i) returns None — that
    contract (pinned by TestPolymorphicGridAccess) is unchanged."""

    @classmethod
    def setUpClass(cls):
        h1 = nanovdb.tools.createFogVolumeSphere(name="a")
        h2 = nanovdb.tools.createLevelSetTorus(nanovdb.GridType.Double, name="b")
        cls.merged = nanovdb.mergeGrids([h1, h2])

    def test_len_matches_grid_count(self):
        self.assertEqual(len(self.merged), self.merged.gridCount())
        self.assertEqual(len(self.merged), 2)
        self.assertEqual(len(nanovdb.GridHandle()), 0)

    def test_getitem_typed_dispatch(self):
        self.assertIsInstance(self.merged[0], nanovdb.FloatGrid)
        self.assertIsInstance(self.merged[1], nanovdb.DoubleGrid)
        self.assertEqual(self.merged[0].gridName(), "a")
        self.assertEqual(self.merged[1].gridName(), "b")

    def test_negative_indices(self):
        self.assertIsInstance(self.merged[-1], nanovdb.DoubleGrid)
        self.assertEqual(self.merged[-2].gridName(), "a")

    def test_out_of_range_raises_index_error(self):
        for i in (2, 99, -3):
            with self.assertRaises(IndexError):
                self.merged[i]
        with self.assertRaises(IndexError):
            nanovdb.GridHandle()[0]

    def test_iteration(self):
        grids = list(self.merged)
        self.assertEqual(len(grids), 2)
        self.assertIsInstance(grids[0], nanovdb.FloatGrid)
        self.assertIsInstance(grids[1], nanovdb.DoubleGrid)
        self.assertEqual([g.gridName() for g in self.merged], ["a", "b"])

    def test_iteration_keeps_temporary_handle_alive(self):
        # Grids materialized by handle[i] carry a keep_alive on the handle,
        # so views harvested from a temporary handle must survive its gc.
        import gc

        grids = list(
            nanovdb.mergeGrids(
                [
                    nanovdb.tools.createFogVolumeSphere(name="tmp"),
                    nanovdb.tools.createLevelSetTorus(nanovdb.GridType.Float),
                ]
            )
        )
        for _ in range(3):
            gc.collect()
        self.assertEqual(grids[0].gridName(), "tmp")
        self.assertGreater(grids[1].activeVoxelCount(), 0)


class TestGridHandleWrapConstructor(unittest.TestCase):
    """GridHandle(t) wraps a caller-owned uint32 array without copying. The
    binding must reject misaligned memory up front (NanoVDB requires 32-byte
    aligned buffers and the C++ side only asserts it) and must keep the
    source array alive for the handle's lifetime."""

    @staticmethod
    def _grid_words(np):
        h = nanovdb.tools.createFogVolumeSphere(name="wrapped")
        return np.frombuffer(h.gridData(0), dtype=np.uint32)

    @staticmethod
    def _aligned_copy(np, words, alignment=32, offset=0):
        # Carve a view whose data pointer sits at `offset` bytes past a
        # 32-byte boundary, then fill it with the grid words.
        slack = alignment // words.itemsize
        raw = np.empty(words.size + 2 * slack, dtype=np.uint32)
        base = raw.ctypes.data % alignment
        start = ((alignment - base) % alignment + offset) // words.itemsize
        view = raw[start:start + words.size]
        assert view.ctypes.data % alignment == offset
        view[:] = words
        return view

    def setUp(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        self.np = np

    def test_aligned_array_wraps_in_place(self):
        np = self.np
        words = self._aligned_copy(np, self._grid_words(np))
        h = nanovdb.GridHandle(words)
        self.assertEqual(h.gridCount(), 1)
        self.assertEqual(h.grid().gridName(), "wrapped")
        # No copy: the grid is read in place, so editing the array's copy of
        # the GridData name field (byte offset 40) shows through the handle.
        name = words[10:10 + 64].view(np.uint8)
        self.assertEqual(bytes(name[:7]), b"wrapped")
        name[0] = ord("W")
        self.assertEqual(h.grid().gridName(), "Wrapped")

    def test_misaligned_array_raises_value_error(self):
        np = self.np
        words = self._aligned_copy(np, self._grid_words(np), offset=16)
        with self.assertRaises(ValueError) as cm:
            nanovdb.GridHandle(words)
        self.assertIn("aligned", str(cm.exception))

    def test_handle_keeps_source_array_alive(self):
        import gc
        np = self.np
        h = nanovdb.GridHandle(self._aligned_copy(np, self._grid_words(np)))
        for _ in range(3):
            gc.collect()
        # The temporary array is unreachable from Python; only the handle's
        # keep_alive link holds it. Reading through the handle must not
        # touch freed memory.
        self.assertEqual(h.grid().gridName(), "wrapped")
        self.assertGreater(h.grid().activeVoxelCount(), 0)

    def test_garbage_raises_runtime_error(self):
        np = self.np
        words = self._aligned_copy(np, np.zeros(1024, dtype=np.uint32))
        with self.assertRaises(RuntimeError):
            nanovdb.GridHandle(words)


class TestBuildTRegistrations(unittest.TestCase):
    """Every BuildT we bind exposes the right shape — a Grid class, a
    ReadAccessor, and (for arithmetic-valued scalars) a NodeInfo. Accessor
    surface depends on the type kind: scalar accessors have setVoxel +
    getNodeInfo; vector accessors have setVoxel only; read-only accessors
    (Boolean, Fp*, Index, OnIndex, Mask) have neither."""

    SCALARS = ["Int16", "Int64", "UInt8", "UInt32"]
    VECTORS = ["Vec3d", "Vec4f", "Vec4d", "Vec3u8", "Vec3u16"]
    READONLY = ["Boolean", "Fp4", "Fp8", "Fp16", "FpN", "Index", "OnIndex", "Mask"]

    def test_all_grid_classes_registered(self):
        for suffix in self.SCALARS + self.VECTORS + self.READONLY:
            cls = getattr(nanovdb, suffix + "Grid", None)
            self.assertIsNotNone(cls, f"{suffix}Grid missing")
            # All inherit from the type-erased Grid base.
            self.assertIn(nanovdb.Grid, cls.__mro__)

    def test_all_accessors_registered(self):
        for suffix in self.SCALARS + self.VECTORS + self.READONLY:
            acc = getattr(nanovdb, suffix + "ReadAccessor", None)
            self.assertIsNotNone(acc, f"{suffix}ReadAccessor missing")

    def test_scalar_accessors_have_setvoxel_and_nodeinfo(self):
        for suffix in self.SCALARS:
            acc = getattr(nanovdb, suffix + "ReadAccessor")
            self.assertTrue(hasattr(acc, "setVoxel"),
                            f"{suffix}ReadAccessor missing setVoxel")
            self.assertTrue(hasattr(acc, "getNodeInfo"),
                            f"{suffix}ReadAccessor missing getNodeInfo")
            self.assertIsNotNone(getattr(nanovdb, suffix + "NodeInfo", None),
                                 f"{suffix}NodeInfo missing")

    def test_vector_accessors_have_setvoxel_no_nodeinfo(self):
        # The newer vector accessor names follow the consistent
        # <Suffix>ReadAccessor pattern (Vec3dReadAccessor, ...); the
        # original Vec3f one is named Vec3fReadVectorAccessor for backwards
        # compatibility.
        for suffix in self.VECTORS:
            acc = getattr(nanovdb, suffix + "ReadAccessor")
            self.assertTrue(hasattr(acc, "setVoxel"))
            self.assertFalse(hasattr(acc, "getNodeInfo"))

    def test_all_grid_type_enums_reachable(self):
        # GridType enum binding must cover every BuildT we register —
        # otherwise Python users can't compare against handle.gridType(n).
        # Locks in the full set; missing entries (e.g. an unbound enumerator
        # for a freshly-added BuildT) get caught here.
        for name in ["Float", "Double", "Int16", "Int32", "Int64", "UInt8",
                     "UInt32", "Boolean", "Half", "RGBA8", "Vec3f", "Vec3d",
                     "Vec4f", "Vec4d", "Vec3u8", "Vec3u16", "Mask", "Fp4",
                     "Fp8", "Fp16", "FpN", "Index", "OnIndex", "PointIndex"]:
            self.assertTrue(hasattr(nanovdb.GridType, name),
                            f"nanovdb.GridType.{name} not bound")

    def test_readonly_accessors_have_neither_setvoxel_nor_nodeinfo(self):
        # Quantized types decode to float on read but don't bind setVoxel;
        # index types return uint64; ValueMask exposes only active-state
        # queries. All share a bare ReadAccessor.
        for suffix in self.READONLY:
            acc = getattr(nanovdb, suffix + "ReadAccessor")
            self.assertFalse(hasattr(acc, "setVoxel"),
                             f"{suffix}ReadAccessor should not have setVoxel")
            self.assertFalse(hasattr(acc, "getNodeInfo"),
                             f"{suffix}ReadAccessor should not have getNodeInfo")


class TestTreeNodeWalking(unittest.TestCase):
    """Walk a grid's tree from Python: Grid.tree(), Root/Upper/Lower/Leaf
    node access and metadata, per-leaf zero-copy values() and bulk
    grid.leafValues() NumPy views, NodeManager + createNodeManager."""

    @classmethod
    def setUpClass(cls):
        cls.h = nanovdb.tools.createFogVolumeSphere(name="probe")
        cls.g = cls.h.grid()
        cls.tree = cls.g.tree()

    def test_grid_tree_basic(self):
        self.assertIsInstance(self.tree, nanovdb.FloatTree)
        self.assertEqual(self.tree.background(), 3.0)  # halfwidth*voxelsize default
        self.assertGreater(self.tree.activeVoxelCount(), 0)
        self.assertGreaterEqual(self.tree.totalNodeCount(), self.tree.nodeCount(0))

    def test_extrema(self):
        mn, mx = self.tree.extrema()
        # FogVolumeSphere produces values in [0, 1].
        self.assertGreaterEqual(mn, 0.0)
        self.assertLessEqual(mx, 1.0)
        self.assertLessEqual(mn, mx)

    def test_first_leaf_and_node_metadata(self):
        leaf = self.tree.getFirstLeaf()
        self.assertIsInstance(leaf, nanovdb.FloatLeaf)
        self.assertEqual(nanovdb.FloatLeaf.dim(), 8)
        self.assertEqual(nanovdb.FloatLeaf.voxelCount(), 512)
        # Origin should be aligned to LeafNode dim=8.
        for c in (leaf.origin().x, leaf.origin().y, leaf.origin().z):
            self.assertEqual(c % 8, 0)

    def test_root_metadata(self):
        root = self.tree.root()
        self.assertIsInstance(root, nanovdb.FloatRoot)
        self.assertGreater(root.tileCount(), 0)
        # Root bbox covers ALL active voxels — non-empty for a fog sphere.
        bb = root.bbox()
        self.assertFalse(bb.empty())
        self.assertEqual(root.background(), self.tree.background())

    def test_leaf_values_zero_copy(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        leaf = self.tree.getFirstLeaf()
        vals = leaf.values()
        self.assertEqual(vals.shape, (512,))
        self.assertEqual(vals.dtype, np.float32)
        # Mutation through the view writes back into the grid buffer.
        original = float(vals[0])
        vals[0] = original + 1.0
        self.assertAlmostEqual(float(leaf.getValue(0)), original + 1.0)
        vals[0] = original  # restore

    def test_leaf_values_unavailable_for_special_buildts(self):
        # ValueIndex / ValueMask / bool / Fp* leaves don't carry T mValues[512],
        # so the `values` accessor is not bound for them.
        for cls_name in ("BooleanLeaf", "Fp4Leaf", "IndexLeaf", "MaskLeaf"):
            leaf_cls = getattr(nanovdb, cls_name)
            self.assertFalse(hasattr(leaf_cls, "values"),
                             f"{cls_name}.values should not be bound")

    def test_bulk_leaf_values(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        bulk = self.g.leafValues()
        self.assertEqual(bulk.shape, (self.tree.nodeCount(0), 512))
        self.assertEqual(bulk.dtype, np.float32)
        # First row should match per-leaf values().
        first_via_bulk = np.asarray(bulk[0])
        first_via_leaf = np.asarray(self.tree.getFirstLeaf().values())
        self.assertTrue(np.array_equal(first_via_bulk, first_via_leaf))

    def test_leaf_origins(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        origins = self.g.leafOrigins()
        self.assertEqual(origins.shape, (self.tree.nodeCount(0), 3))
        self.assertEqual(origins.dtype, np.int32)
        nm = nanovdb.createNodeManager(self.g)
        for r in (0, nm.leafCount() - 1):
            self.assertEqual(tuple(origins[r]), tuple(nm.leaf(r).origin()))
        self.assertFalse(hasattr(self.g, "leafFirstOffsets"))

    def test_leaf_first_offsets(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        # Without stats, which follow each leaf's values, a leaf's values
        # follow the previous leaf's, one per active voxel.
        index = nanovdb.tools.createNanoGridOnIndex(self.g, includeStats=False).grid()
        offsets = index.leafFirstOffsets()
        self.assertEqual(offsets.shape, (index.tree().nodeCount(0),))
        self.assertEqual(offsets.dtype, np.uint64)
        self.assertFalse(offsets.flags.writeable)
        counts = np.unpackbits(index.leafActiveMasks().view(np.uint8), axis=1).sum(axis=1)
        self.assertTrue(np.array_equal(offsets[1:], offsets[:-1] + counts[:-1]))
        # The first active voxel of a leaf has the leaf's first offset.
        n = int(np.flatnonzero(np.unpackbits(index.leafActiveMasks()[0].view(np.uint8), bitorder="little"))[0])
        ijk = index.leafOrigins()[0] + (n >> 6, (n >> 3) & 7, n & 7)
        self.assertEqual(index.getAccessor().getValue(nanovdb.math.Coord(*map(int, ijk))), offsets[0])

    def test_bulk_leaf_values_empty_grid_returns_empty_array(self):
        # A grid with no leaves returns an empty (0, 512) NumPy view rather
        # than None, so callers can iterate / shape-test without a sentinel.
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        empty_bbox = nanovdb.math.CoordBBox()  # default-constructed = empty
        empty_h = build_nano_grid(nanovdb.tools.build.FloatGrid, 0.0, "empty", nanovdb.GridClass.Unknown,
            lambda ijk: 0.0, empty_bbox)
        bulk = empty_h.grid().leafValues()
        self.assertEqual(bulk.shape, (0, 512))
        self.assertEqual(bulk.dtype, np.float32)

    def test_node_manager_round_trip(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        nm = nanovdb.createNodeManager(self.g)
        self.assertIsInstance(nm, nanovdb.FloatNodeManager)
        self.assertTrue(nm.isLinear())  # createNanoGrid produces breadth-first
        self.assertEqual(nm.leafCount(), self.tree.nodeCount(0))
        self.assertEqual(nm.lowerCount(), self.tree.nodeCount(1))
        self.assertEqual(nm.upperCount(), self.tree.nodeCount(2))
        # NodeManager.leaf(0) should be the same leaf as tree.getFirstLeaf()
        # (breadth-first order).
        self.assertEqual(nm.leaf(0).origin(), self.tree.getFirstLeaf().origin())
        self.assertTrue(np.array_equal(
            nm.leaf(0).values(), self.tree.getFirstLeaf().values()))


class TestBoundsChecks(unittest.TestCase):
    """Out-of-range indices on Leaf / Tree / NodeManager raise Python
    exceptions rather than falling through into raw memory access. The
    underlying C++ uses NANOVDB_ASSERT which is a no-op in release builds,
    so the Python layer guards every entry point that takes a level or
    index argument.
    """

    @classmethod
    def setUpClass(cls):
        cls.h = nanovdb.tools.createFogVolumeSphere()
        cls.g = cls.h.grid()
        cls.tree = cls.g.tree()
        cls.leaf = cls.tree.getFirstLeaf()
        cls.nm = nanovdb.createNodeManager(cls.g)

    def test_leaf_offset_bounds(self):
        n = nanovdb.FloatLeaf.voxelCount()
        with self.assertRaises(IndexError):
            self.leaf.isActive(n)
        with self.assertRaises(IndexError):
            self.leaf.isActive(n + 1000)
        with self.assertRaises(IndexError):
            self.leaf.getValue(n)
        # In-range still works.
        self.assertIsNotNone(self.leaf.getValue(0))
        self.assertIsNotNone(self.leaf.getValue(n - 1))

    def test_tree_active_tile_count_level(self):
        # activeTileCount levels are 1..3 (level 0 is leaves, not tiles).
        with self.assertRaises(ValueError):
            self.tree.activeTileCount(0)
        with self.assertRaises(ValueError):
            self.tree.activeTileCount(4)
        # In-range still works.
        self.assertGreaterEqual(self.tree.activeTileCount(3), 0)

    def test_tree_node_count_level(self):
        # nodeCount levels are 0..2 (leaf / lower / upper).
        with self.assertRaises(ValueError):
            self.tree.nodeCount(-1)
        with self.assertRaises(ValueError):
            self.tree.nodeCount(3)
        self.assertGreater(self.tree.nodeCount(0), 0)

    def test_node_manager_indexed_access(self):
        with self.assertRaises(IndexError):
            self.nm.leaf(self.nm.leafCount())
        with self.assertRaises(IndexError):
            self.nm.lower(self.nm.lowerCount())
        with self.assertRaises(IndexError):
            self.nm.upper(self.nm.upperCount())
        with self.assertRaises(ValueError):
            self.nm.nodeCount(3)
        # In-range still works.
        self.assertEqual(self.nm.leaf(0).origin(), self.leaf.origin())


class TestZeroCopyViewLifetimes(unittest.TestCase):
    """Returned typed grids, trees, leaves, NodeManagers, and zero-copy
    NumPy views must keep their backing buffers alive across the chained
    temporary expressions used at the call site (e.g.
    `nanovdb.tools.createFogVolumeSphere().grid().tree().getFirstLeaf().values()`).
    Without explicit nb::keep_alive linkages the intermediate handle gets
    GC'd between expressions and the returned object reads freed memory.
    """

    def _force_gc(self):
        import gc
        for _ in range(3):
            gc.collect()

    def test_handle_grid_temporary(self):
        g = nanovdb.tools.createFogVolumeSphere(name="probe").grid()
        self._force_gc()
        self.assertEqual(g.gridName(), "probe")

    def test_handle_grid_tree_leaf_values_chain(self):
        # nb::ndarray<nb::numpy, ...> requires numpy at runtime, so the
        # binding raises TypeError if numpy isn't installed. Skip then.
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed")
        vals = (nanovdb.tools.createFogVolumeSphere()
                .grid().tree().getFirstLeaf().values())
        self._force_gc()
        # Touching the view shouldn't crash.
        self.assertEqual(vals.shape, (512,))
        _ = float(vals[0])

    def test_grid_leaf_values_temporary(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed")
        bulk = nanovdb.tools.createFogVolumeSphere().grid().leafValues()
        self._force_gc()
        self.assertEqual(bulk.shape[1], 512)
        _ = float(bulk[0, 0])

    def test_node_manager_temporary_grid(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed")
        nm = nanovdb.createNodeManager(
            nanovdb.tools.createFogVolumeSphere().grid())
        self._force_gc()
        self.assertGreater(nm.leafCount(), 0)
        leaf0_vals = nm.leaf(0).values()
        self._force_gc()
        self.assertEqual(leaf0_vals.shape, (512,))

    def test_blind_data_temporary(self):
        # The grid has no blind data so getBlindData returns None — what we
        # care about here is that the temporary chain doesn't segfault.
        result = nanovdb.tools.createFogVolumeSphere().grid().getBlindData(0)
        self._force_gc()
        self.assertIsNone(result)


class TestVoxelBlockManager(unittest.TestCase):
    """nanovdb.tools.buildVoxelBlockManager + VoxelBlockManagerHandle +
    decodeInverseMaps.

    The VBM needs an OnIndex grid whose leaves hold its value indices back to
    back: no active tiles, and no tile or stats values between leaves. The
    fixture converts a narrow-band level set, which has no active tiles,
    without stats or tiles.
    """

    def _make_on_index_grid(self):
        src = nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Float, 20)
        return nanovdb.tools.createNanoGridOnIndex(
            src.grid(), includeStats=False, includeTiles=False)

    def _make_cube_with_active_tiles(self):
        # The fully covered 8^3 regions of a 21^3 cube become active tiles.
        bbox = nanovdb.math.CoordBBox(
            nanovdb.math.Coord(125), nanovdb.math.Coord(145))
        return build_nano_grid(nanovdb.tools.build.FloatGrid, 0.0, "cube", nanovdb.GridClass.Unknown, lambda ijk: 1.0, bbox)

    def test_build_rejects_incompatible_grids(self):
        cube = self._make_cube_with_active_tiles().grid()
        with_tiles = nanovdb.tools.createNanoGridOnIndex(
            cube, includeStats=False, includeTiles=False).grid()
        with self.assertRaises(ValueError):
            nanovdb.tools.buildVoxelBlockManager(with_tiles)
        sphere = nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Float, 20).grid()
        with_stats = nanovdb.tools.createNanoGridOnIndex(
            sphere, includeStats=True, includeTiles=False).grid()
        with self.assertRaises(ValueError):
            nanovdb.tools.buildVoxelBlockManager(with_stats)

    def test_create_on_index_grid(self):
        h = self._make_on_index_grid()
        g = h.grid()
        self.assertEqual(g.gridType(), nanovdb.GridType.OnIndex)
        self.assertEqual(g.gridClass(), nanovdb.GridClass.IndexGrid)
        self.assertGreater(g.activeVoxelCount(), 0)
        self.assertTrue(g.isSequential())

    def test_build_voxel_block_manager_handle(self):
        h = self._make_on_index_grid()
        g = h.grid()
        vbm = nanovdb.tools.buildVoxelBlockManager(g, log2BlockWidth=6)
        self.assertGreater(vbm.blockCount(), 0)
        self.assertEqual(vbm.firstOffset(), 1)
        self.assertEqual(vbm.lastOffset(), g.activeVoxelCount())
        self.assertTrue(bool(vbm))

    def test_buffers_zero_copy_shape_and_dtype(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        h = self._make_on_index_grid()
        # log2BlockWidth=6 -> JumpMapLength=1.
        vbm6 = nanovdb.tools.buildVoxelBlockManager(h.grid(), log2BlockWidth=6)
        self.assertEqual(vbm6.log2BlockWidth, 6)
        self.assertEqual(vbm6.blockWidth, 64)
        self.assertEqual(vbm6.jumpMapLength, 1)
        fl = vbm6.firstLeafID()
        self.assertEqual(fl.shape, (vbm6.blockCount(),))
        self.assertEqual(fl.dtype, np.uint32)
        jm = vbm6.jumpMap()
        self.assertEqual(jm.shape, (vbm6.blockCount(), 1))
        self.assertEqual(jm.dtype, np.uint64)
        # log2BlockWidth=7 -> JumpMapLength=2 (independent build, separate
        # allocation; the jumpMap shape comes from the handle, not the caller).
        vbm7 = nanovdb.tools.buildVoxelBlockManager(h.grid(), log2BlockWidth=7)
        self.assertEqual(vbm7.jumpMapLength, 2)
        self.assertEqual(vbm7.jumpMap().shape, (vbm7.blockCount(), 2))

    def test_decode_block_zero(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        h = self._make_on_index_grid()
        g = h.grid()
        vbm = nanovdb.tools.buildVoxelBlockManager(g, log2BlockWidth=6)
        leaf_index, voxel_offset = vbm.decodeBlock(g, 0)
        self.assertEqual(leaf_index.shape, (64,))
        self.assertEqual(leaf_index.dtype, np.uint32)
        self.assertEqual(voxel_offset.shape, (64,))
        self.assertEqual(voxel_offset.dtype, np.uint16)
        # Free function should produce the same result for the same input.
        fl = np.asarray(vbm.firstLeafID())
        jm = np.asarray(vbm.jumpMap())
        li_free, vo_free = nanovdb.tools.decodeInverseMaps(
            g, int(fl[0]), jm[0], vbm.firstOffset(), log2BlockWidth=6)
        self.assertTrue(np.array_equal(leaf_index, li_free))
        self.assertTrue(np.array_equal(voxel_offset, vo_free))

    def test_decode_block_out_of_range(self):
        h = self._make_on_index_grid()
        g = h.grid()
        vbm = nanovdb.tools.buildVoxelBlockManager(g)
        with self.assertRaises(IndexError):
            vbm.decodeBlock(g, vbm.blockCount())

    def test_log2_block_width_out_of_range(self):
        h = self._make_on_index_grid()
        g = h.grid()
        with self.assertRaises(ValueError):
            nanovdb.tools.buildVoxelBlockManager(g, log2BlockWidth=5)
        with self.assertRaises(ValueError):
            nanovdb.tools.buildVoxelBlockManager(g, log2BlockWidth=10)

    def test_build_voxel_block_manager_rejects_misaligned_first_offset(self):
        # firstOffset must satisfy firstOffset == 1 (mod BlockWidth).
        # For log2BlockWidth=6, BlockWidth=64, so 1, 65, 129, ... are valid
        # but 2 is not.
        h = self._make_on_index_grid()
        g = h.grid()
        with self.assertRaises(ValueError):
            nanovdb.tools.buildVoxelBlockManager(
                g, log2BlockWidth=6, firstOffset=2)
        # And the wider-block case: log2BlockWidth=7 -> BlockWidth=128,
        # firstOffset=65 is valid for width=6 but misaligned for width=7.
        with self.assertRaises(ValueError):
            nanovdb.tools.buildVoxelBlockManager(
                g, log2BlockWidth=7, firstOffset=65)

    def test_decode_inverse_maps_rejects_bad_first_leaf_id(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        h = self._make_on_index_grid()
        g = h.grid()
        vbm = nanovdb.tools.buildVoxelBlockManager(g, log2BlockWidth=6)
        jm0 = np.asarray(vbm.jumpMap())[0]
        n_leaves = g.tree().nodeCount(0)
        with self.assertRaises(IndexError):
            nanovdb.tools.decodeInverseMaps(
                g, n_leaves, jm0, vbm.firstOffset(), log2BlockWidth=6)

    def test_decode_inverse_maps_rejects_offset_outside_leaf_range(self):
        # A block window that starts past the selected leaf's active range
        # would make the C++ kernel's intersection length underflow.
        import numpy as np
        bbox = nanovdb.math.CoordBBox(nanovdb.math.Coord(0), nanovdb.math.Coord(0))
        src = build_nano_grid(nanovdb.tools.build.FloatGrid, 0.0, "one", nanovdb.GridClass.Unknown, lambda ijk: 1.0, bbox)
        g = nanovdb.tools.createNanoGridOnIndex(src.grid()).grid()
        with self.assertRaises(ValueError):
            nanovdb.tools.decodeInverseMaps(
                g, 0, np.zeros(1, dtype=np.uint64), 65, log2BlockWidth=6)

    def test_build_voxel_block_manager_rejects_undersized_n_blocks(self):
        # Caller-supplied nBlocks must hold at least
        # ceil((lastOffset - firstOffset + 1) / BlockWidth) blocks;
        # smaller values would silently truncate coverage.
        h = self._make_on_index_grid()
        g = h.grid()
        # The fixture has tens of thousands of active voxels, so at
        # log2BlockWidth=6 (BlockWidth=64) it needs hundreds of blocks.
        # Passing 1 must be rejected.
        with self.assertRaises(ValueError):
            nanovdb.tools.buildVoxelBlockManager(
                g, log2BlockWidth=6, nBlocks=1)

    def test_build_voxel_block_manager_rejects_non_on_index_grid(self):
        # FloatGrid is not an OnIndexGrid.
        h_float = nanovdb.tools.createFogVolumeSphere()
        with self.assertRaises(TypeError):
            nanovdb.tools.buildVoxelBlockManager(h_float.grid())

    def test_every_block_decodes(self):
        # On a compatible grid the builder writes every block's firstLeafID,
        # so no slot keeps the binding's sentinel (nLeaves).
        try:
            import numpy as np  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed")
        g = self._make_on_index_grid().grid()
        vbm = nanovdb.tools.buildVoxelBlockManager(g, log2BlockWidth=6)
        n_leaves = g.tree().nodeCount(0)
        fl = vbm.firstLeafID()
        for b in range(vbm.blockCount()):
            self.assertLess(int(fl[b]), n_leaves, f"block {b} was never written")
            li, vo = vbm.decodeBlock(g, b)
            self.assertEqual(li.shape, (64,))
            self.assertEqual(vo.shape, (64,))

    def test_default_constructed_handle_returns_empty_arrays(self):
        # A default-constructed VoxelBlockManagerHandle has null backing
        # buffers; firstLeafID() and jumpMap() should still return empty
        # ndarrays rather than crash on the null pointer.
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        vbm = nanovdb.tools.VoxelBlockManagerHandle()
        self.assertEqual(vbm.blockCount(), 0)
        self.assertFalse(bool(vbm))
        fl = np.asarray(vbm.firstLeafID())
        self.assertEqual(fl.shape, (0,))
        self.assertEqual(fl.dtype, np.uint32)
        jm = np.asarray(vbm.jumpMap())
        # Default-constructed handle uses log2BlockWidth=6 -> JumpMapLength=1.
        self.assertEqual(jm.shape, (0, 1))
        self.assertEqual(jm.dtype, np.uint64)

    def test_reset_handle_returns_empty_arrays(self):
        # Same guard but exercising reset() after a real build.
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        h = self._make_on_index_grid()
        vbm = nanovdb.tools.buildVoxelBlockManager(h.grid(), log2BlockWidth=6)
        self.assertGreater(vbm.blockCount(), 0)
        vbm.reset()
        self.assertEqual(vbm.blockCount(), 0)
        self.assertEqual(np.asarray(vbm.firstLeafID()).shape, (0,))
        self.assertEqual(np.asarray(vbm.jumpMap()).shape, (0, 1))


class TestGridMetaDataGuards(unittest.TestCase):
    """GridMetaData() constructor and safeCast() reject bad input (None, a
    Grid wrapping an invalid buffer) with a Python exception or False
    rather than asserting / null-dereferencing inside NanoVDB."""

    def test_init_rejects_none(self):
        # nanobind's type system rejects None for const GridData* before our
        # validity check runs. Either is acceptable as long as we don't
        # crash / abort.
        with self.assertRaises((TypeError, ValueError)):
            nanovdb.GridMetaData(None)

    def test_safeCast_rejects_none(self):
        with self.assertRaises((TypeError, ValueError)):
            nanovdb.GridMetaData.safeCast(None)

    def test_valid_grid_still_works(self):
        h = nanovdb.tools.createFogVolumeSphere()
        m = nanovdb.GridMetaData(h.grid())
        self.assertTrue(m.isValid())
        self.assertTrue(nanovdb.GridMetaData.safeCast(h.grid()))

    def test_level_arguments_are_range_checked(self):
        m = nanovdb.GridMetaData(nanovdb.tools.createFogVolumeSphere().grid())
        self.assertGreaterEqual(m.activeTileCount(3), 0)
        self.assertGreater(m.nodeCount(0), 0)
        for level in (0, 4):
            with self.assertRaises(ValueError):
                m.activeTileCount(level)
        for level in (3, 10**6):
            with self.assertRaises(ValueError):
                m.nodeCount(level)


class TestReadWriteGrids(unittest.TestCase):
    def setUp(self):
        self.gridName = "sphere_ls"
        sphereHandle = nanovdb.tools.createLevelSetSphere(
            nanovdb.GridType.Float, name=self.gridName
        )
        self.srcFile = tempfile.NamedTemporaryFile(delete=False)
        self.srcFile.close()
        nanovdb.io.writeGrid(self.srcFile.name, sphereHandle)
        nanovdb.io.writeGrid(self.srcFile.name, sphereHandle)
        self.dstFile = tempfile.NamedTemporaryFile(delete=False)
        self.dstFile.close()

    def tearDown(self):
        os.unlink(self.srcFile.name)
        os.unlink(self.dstFile.name)

    def test_metadata(self):
        metadataList = nanovdb.io.readGridMetaData(self.srcFile.name)
        for metadata in metadataList:
            self.assertEqual(metadata.gridName, self.gridName)
            self.assertTrue(metadata.memUsage() > 0)
            self.assertTrue(metadata.gridSize > 0)
            self.assertTrue(metadata.fileSize > 0)
            self.assertTrue(metadata.voxelCount > 0)
            self.assertEqual(metadata.gridType, nanovdb.GridType.Float)
            self.assertEqual(metadata.gridClass, nanovdb.GridClass.LevelSet)
            self.assertTrue(metadata.indexBBox.isInside(nanovdb.math.Coord(0)))
            self.assertTrue(metadata.worldBBox.isInside(nanovdb.math.Vec3d(0.0)))
            self.assertEqual(metadata.voxelSize, nanovdb.math.Vec3d(1.0))
            self.assertEqual(metadata.nameSize, len(self.gridName) + 1)
            self.assertIsInstance(metadata.nodeCount, tuple)
            self.assertIsInstance(metadata.tileCount, tuple)
            self.assertEqual(metadata.codec, nanovdb.io.Codec.NONE)
            self.assertEqual(metadata.blindDataCount, 0)
            self.assertEqual(metadata.version, nanovdb.Version())

    def test_read_write_grid(self):
        self.assertTrue(nanovdb.io.hasGrid(self.srcFile.name, self.gridName))
        handle = nanovdb.io.readGrid(self.srcFile.name)
        self.assertEqual(handle.gridCount(), 1)
        for i in range(handle.gridCount()):
            self.assertTrue(handle.gridSize(i) > 0)
            self.assertEqual(handle.gridType(i), nanovdb.GridType.Float)
            grid = handle.grid(i)
            self.assertIsNotNone(grid)
            self.assertTrue(grid.activeVoxelCount() > 0)
            self.assertTrue(grid.isSequential())
            self.assertEqual(grid.gridName(), self.gridName)

        nanovdb.io.writeGrid(self.dstFile.name, handle, nanovdb.io.Codec.NONE)
        self.assertTrue(nanovdb.io.hasGrid(self.dstFile.name, self.gridName))
        nanovdb.io.writeGrid(self.dstFile.name, handle, nanovdb.io.Codec.BLOSC)
        self.assertTrue(nanovdb.io.hasGrid(self.dstFile.name, self.gridName))
        nanovdb.io.writeGrid(self.dstFile.name, handle, nanovdb.io.Codec.ZIP)
        self.assertTrue(nanovdb.io.hasGrid(self.dstFile.name, self.gridName))

    def test_read_write_grids(self):
        handles = nanovdb.io.readGrids(self.srcFile.name)
        self.assertEqual(len(handles), 1)
        nanovdb.io.writeGrids(self.dstFile.name, handles, nanovdb.io.Codec.NONE)

        try:
            nanovdb.io.writeGrids(self.dstFile.name, handles, nanovdb.io.Codec.BLOSC)
        except RuntimeError:
            print("BLOSC compression codec not supported. Skipping...")

        try:
            nanovdb.io.writeGrids(self.dstFile.name, handles, nanovdb.io.Codec.ZIP)
        except RuntimeError:
            print("ZIP compression codec not supported. Skipping...")


@unittest.skipIf(
    not nanovdb.isCudaAvailable(), "nanovdb module was compiled without CUDA support"
)
@unittest.skipIf(
    not nanovdb.isGpuAvailable(), "No CUDA-capable GPU available"
)
class TestDeviceGridHandleSequenceProtocol(unittest.TestCase):
    """DeviceGridHandle shares the sequence protocol with GridHandle:
    len(), handle[i] (negative indices, IndexError out of range), and
    iteration. handle[i] returns the host-side typed grid view, same as
    handle.grid(i); deviceGrid(i) is unaffected."""

    def setUp(self):
        self.handle = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float)

    def test_len(self):
        self.assertEqual(len(self.handle), 1)
        self.assertEqual(len(self.handle), self.handle.gridCount())

    def test_getitem(self):
        self.assertIsInstance(self.handle[0], nanovdb.FloatGrid)
        self.assertIsInstance(self.handle[-1], nanovdb.FloatGrid)

    def test_out_of_range_raises_index_error(self):
        with self.assertRaises(IndexError):
            self.handle[1]
        with self.assertRaises(IndexError):
            self.handle[-2]

    def test_iteration(self):
        grids = list(self.handle)
        self.assertEqual(len(grids), 1)
        self.assertIsInstance(grids[0], nanovdb.FloatGrid)


@unittest.skipIf(
    not nanovdb.isCudaAvailable(), "nanovdb module was compiled without CUDA support"
)
@unittest.skipIf(
    not nanovdb.isGpuAvailable(), "No CUDA-capable GPU available"
)
class TestDeviceReadWriteGrids(unittest.TestCase):
    def setUp(self):
        self.gridName = "sphere_ls"
        sphereHandle = nanovdb.tools.cuda.createLevelSetSphere(
            nanovdb.GridType.Float, name=self.gridName
        )
        self.srcFile = tempfile.NamedTemporaryFile(delete=False)
        self.srcFile.close()
        nanovdb.io.deviceWriteGrid(self.srcFile.name, sphereHandle)
        nanovdb.io.deviceWriteGrid(self.srcFile.name, sphereHandle)
        self.dstFile = tempfile.NamedTemporaryFile(delete=False)
        self.dstFile.close()

    def tearDown(self):
        os.unlink(self.srcFile.name)
        os.unlink(self.dstFile.name)

    def test_metadata(self):
        metadataList = nanovdb.io.readGridMetaData(self.srcFile.name)
        for metadata in metadataList:
            self.assertEqual(metadata.gridName, self.gridName)
            self.assertTrue(metadata.memUsage() > 0)
            self.assertTrue(metadata.gridSize > 0)
            self.assertTrue(metadata.fileSize > 0)
            self.assertTrue(metadata.voxelCount > 0)
            self.assertEqual(metadata.gridType, nanovdb.GridType.Float)
            self.assertEqual(metadata.gridClass, nanovdb.GridClass.LevelSet)
            self.assertTrue(metadata.indexBBox.isInside(nanovdb.math.Coord(0)))
            self.assertTrue(metadata.worldBBox.isInside(nanovdb.math.Vec3d(0.0)))
            self.assertEqual(metadata.voxelSize, nanovdb.math.Vec3d(1.0))
            self.assertEqual(metadata.nameSize, len(self.gridName) + 1)
            self.assertIsInstance(metadata.nodeCount, tuple)
            self.assertIsInstance(metadata.tileCount, tuple)
            self.assertEqual(metadata.codec, nanovdb.io.Codec.NONE)
            self.assertEqual(metadata.blindDataCount, 0)
            self.assertEqual(metadata.version, nanovdb.Version())

    def test_read_write_grid(self):
        self.assertTrue(nanovdb.io.hasGrid(self.srcFile.name, self.gridName))
        handle = nanovdb.io.deviceReadGrid(self.srcFile.name)
        self.assertEqual(handle.gridCount(), 1)
        for i in range(handle.gridCount()):
            self.assertTrue(handle.gridSize(i) > 0)
            self.assertEqual(handle.gridType(i), nanovdb.GridType.Float)
            grid = handle.grid(i)
            self.assertIsNotNone(grid)
            deviceGrid = handle.deviceGrid(i)
            self.assertIsNone(deviceGrid)
            handle.deviceUpload()
            deviceGrid = handle.deviceGrid(i)
            handle.deviceDownload()
            grid = handle.grid(i)
            self.assertIsNotNone(grid)
            self.assertIsNotNone(deviceGrid)
            self.assertTrue(grid.activeVoxelCount() > 0)
            self.assertTrue(grid.isSequential())
            self.assertEqual(grid.gridName(), self.gridName)

        nanovdb.io.deviceWriteGrid(self.dstFile.name, handle, nanovdb.io.Codec.NONE)
        self.assertTrue(nanovdb.io.hasGrid(self.dstFile.name, self.gridName))
        nanovdb.io.deviceWriteGrid(self.dstFile.name, handle, nanovdb.io.Codec.BLOSC)
        self.assertTrue(nanovdb.io.hasGrid(self.dstFile.name, self.gridName))
        nanovdb.io.deviceWriteGrid(self.dstFile.name, handle, nanovdb.io.Codec.ZIP)
        self.assertTrue(nanovdb.io.hasGrid(self.dstFile.name, self.gridName))

    def test_read_write_grids(self):
        handles = nanovdb.io.deviceReadGrids(self.srcFile.name)
        self.assertEqual(len(handles), 1)
        nanovdb.io.deviceWriteGrids(self.dstFile.name, handles, nanovdb.io.Codec.NONE)

        try:
            nanovdb.io.deviceWriteGrids(
                self.dstFile.name, handles, nanovdb.io.Codec.BLOSC
            )
        except RuntimeError:
            print("BLOSC compression codec not supported. Skipping...")

        try:
            nanovdb.io.deviceWriteGrids(
                self.dstFile.name, handles, nanovdb.io.Codec.ZIP
            )
        except RuntimeError:
            print("ZIP compression codec not supported. Skipping...")

    def test_device_write_grids_multi(self):
        # Regression test for deviceWriteGrids: all grids in the list must end
        # up in the output file, not just the last one.
        handle = nanovdb.tools.cuda.createLevelSetSphere(
            nanovdb.GridType.Float, name=self.gridName
        )
        handles = [handle, handle]
        nanovdb.io.deviceWriteGrids(self.dstFile.name, handles)
        metadata = nanovdb.io.readGridMetaData(self.dstFile.name)
        self.assertEqual(len(metadata), len(handles))
        readHandles = nanovdb.io.deviceReadGrids(self.dstFile.name)
        self.assertEqual(len(readHandles), len(handles))
        for readHandle in readHandles:
            self.assertEqual(readHandle.gridCount(), 1)
            self.assertEqual(readHandle.gridType(0), nanovdb.GridType.Float)


def _deviceHandle(hostHandle):
    """A DeviceGridHandle with the grids of a host handle on both sides."""
    handle = nanovdb.DeviceGridHandle(hostHandle)
    handle.deviceUpload()
    return handle


@unittest.skipIf(
    not nanovdb.isCudaAvailable(), "nanovdb module was compiled without CUDA support"
)
@unittest.skipIf(
    not nanovdb.isGpuAvailable(), "No CUDA-capable GPU available"
)
class TestDeviceGridHandle(unittest.TestCase):
    def test_empty_handle(self):
        handle = nanovdb.DeviceGridHandle()
        self.assertFalse(handle)
        self.assertTrue(handle.empty())
        self.assertEqual(handle.gridCount(), 0)
        self.assertIsNone(handle.grid())
        self.assertIsNone(handle.deviceGrid())
        self.assertRaises(RuntimeError, handle.deviceUpload)
        self.assertRaises(RuntimeError, handle.deviceDownload)
        self.assertRaises(RuntimeError, nanovdb.tools.validateGrids, handle, nanovdb.CheckMode.Full, False)
        self.assertRaises(IndexError, handle.gridSize)
        self.assertRaises(IndexError, handle.gridData)

    def test_from_host_handle(self):
        sphere = nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Float, 20, name="sphere")
        torus = nanovdb.tools.createLevelSetTorus(nanovdb.GridType.Float, name="torus")
        source = nanovdb.mergeGrids([sphere, torus])
        handle = nanovdb.DeviceGridHandle(source)
        self.assertEqual(handle.gridCount(), 2)
        self.assertEqual(handle.size(), source.size())
        self.assertEqual([handle.grid(n).gridName() for n in range(2)], ["sphere", "torus"])
        self.assertIsNone(handle.deviceGrid())

        # A deep copy: writes to the source do not reach the handle.
        ijk = nanovdb.math.Coord(20, 0, 0)
        expected = handle.grid().getAccessor()(ijk)
        source.grid().getAccessor().setVoxel(ijk, expected + 1.0)
        self.assertEqual(handle.grid().getAccessor()(ijk), expected)

        handle.deviceUpload()
        for n in range(2):
            self.assertTrue(nanovdb.tools.cuda.isValid(handle.deviceGrid(n), nanovdb.CheckMode.Full))
        del handle
        self.assertEqual(source.grid(1).gridName(), "torus")

    def test_from_empty_host_handle(self):
        handle = nanovdb.DeviceGridHandle(nanovdb.GridHandle())
        self.assertTrue(handle.empty())
        self.assertRaises(RuntimeError, handle.deviceUpload)

    def test_from_device_handle_raises(self):
        device = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float, 20)
        self.assertRaises(TypeError, nanovdb.DeviceGridHandle, device)

    def test_download_before_upload_raises(self):
        handle = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float, 20)
        self.assertTrue(handle)
        self.assertIsNone(handle.deviceGrid())
        self.assertRaises(RuntimeError, handle.deviceDownload)

    def test_grids_stay_valid_across_transfers(self):
        handle = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float, 20)
        accessor = handle.grid().getAccessor()
        ijk = nanovdb.math.Coord(20, 0, 0)
        accessor.setVoxel(ijk, 7.0)
        handle.deviceUpload()
        handle.deviceDownload()
        handle.synchronize()
        self.assertEqual(accessor(ijk), 7.0)
        deviceGrid = handle.deviceGrid()
        self.assertIsNotNone(deviceGrid)

        # Later transfers copy into the existing storage, so grids already
        # returned to Python keep pointing at the current data. Accessors taken
        # earlier do not wait for transfers: synchronize before using them.
        handle.deviceUpload()
        handle.synchronize()
        accessor.setVoxel(ijk, 1.0)
        handle.deviceDownload()
        handle.synchronize()
        self.assertEqual(accessor(ijk), 7.0)
        nanovdb.tools.cuda.signedFloodFill(deviceGrid)

    def test_validate_grids(self):
        handle = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float, 20)
        self.assertTrue(nanovdb.tools.validateGrids(handle, nanovdb.CheckMode.Full, False))

    def test_primitives(self):
        cuda = nanovdb.tools.cuda
        cases = [
            (cuda.createLevelSetTorus, nanovdb.GridClass.LevelSet),
            (cuda.createFogVolumeSphere, nanovdb.GridClass.FogVolume),
            (cuda.createFogVolumeTorus, nanovdb.GridClass.FogVolume),
        ]
        for create, gridClass in cases:
            handle = create(nanovdb.GridType.Float)
            self.assertEqual(handle.gridCount(), 1)
            self.assertEqual(handle.grid().gridClass(), gridClass)
            handle.deviceUpload()
            self.assertIsNotNone(handle.deviceGrid())

    def test_external_arrays(self):
        try:
            import numpy as np
            import torch
        except ImportError:
            self.skipTest("PyTorch or NumPy not found")
        source = nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Float, 20)
        data = np.frombuffer(source.gridData(), dtype=np.uint32)
        # grids must be 32-byte aligned
        raw = np.empty(2 * data.size + 8, dtype=np.uint32)
        start = (-raw.ctypes.data % 32) // 4
        cpu = raw[start : start + data.size]
        cpu[:] = data
        gpu = torch.zeros(data.size, dtype=torch.uint32, device=torch.device("cuda", 0))

        handle = nanovdb.DeviceGridHandle(cpu, gpu)
        self.assertEqual(handle.gridCount(), 1)
        self.assertIsNotNone(handle.grid())
        self.assertIsNotNone(handle.deviceGrid())
        handle.deviceUpload()
        self.assertTrue(np.array_equal(gpu.cpu().numpy(), data))
        cpu[:] = 0
        handle.deviceDownload()
        self.assertTrue(np.array_equal(cpu, data))

        self.assertRaises(ValueError, nanovdb.DeviceGridHandle, cpu, gpu[:-1])
        self.assertRaises(ValueError, nanovdb.DeviceGridHandle, raw[start + 1 : start + 1 + data.size], gpu)
        self.assertRaises(TypeError, nanovdb.DeviceGridHandle, raw[start : start + 2 * data.size : 2], gpu)
        zeros = raw[start : start + data.size]
        zeros[:] = 0
        self.assertRaises(ValueError, nanovdb.DeviceGridHandle, zeros, gpu)

    def test_reset_and_read(self):
        handle = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float, 20, name="first")
        handle.deviceUpload()
        handle.reset()
        self.assertFalse(handle)
        self.assertIsNone(handle.deviceGrid())

        source = nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Float, 20, name="second")
        with tempfile.TemporaryDirectory() as tmp:
            fileName = os.path.join(tmp, "sphere.raw")
            source.write(fileName)
            handle.read(fileName)
        self.assertEqual(handle.grid().gridName(), "second")
        self.assertIsNone(handle.deviceGrid())
        handle.deviceUpload()
        self.assertIsNotNone(handle.deviceGrid())

    def test_small_handles_sharing_pages(self):
        # Small host buffers share pages; each is pinned separately.
        empty = build_nano_grid(nanovdb.tools.build.FloatGrid, 0.0, "empty", nanovdb.GridClass.Unknown, lambda ijk: 1.0, nanovdb.math.CoordBBox()
        )
        handles = [nanovdb.DeviceGridHandle(empty) for _ in range(16)]
        for handle in handles:
            handle.deviceUpload()
        for handle in handles:
            handle.deviceDownload()
            self.assertIsNotNone(handle.deviceGrid())
            self.assertEqual(handle.grid().gridName(), "empty")

    def test_device_grid_types(self):
        handle = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float, 20)
        handle.deviceUpload()
        grid = handle.deviceGrid()
        self.assertIsInstance(grid, nanovdb.FloatDeviceGrid)
        self.assertIsInstance(grid, nanovdb.DeviceGridBase)
        self.assertNotIsInstance(grid, nanovdb.FloatGrid)
        self.assertEqual(grid.gridType(), nanovdb.GridType.Float)
        self.assertEqual(grid.gridSize(), handle.gridSize(0))
        self.assertEqual(grid.device(), 0)
        self.assertNotEqual(grid.data(), 0)
        self.assertEqual(repr(grid), "<nanovdb.FloatDeviceGrid: device 0, %d bytes>" % handle.gridSize(0))
        # Nothing that would read device memory on the host is bound; the leaf
        # arrays are device arrays.
        for name in ("tree", "getAccessor", "gridName", "valueCount", "leafFirstOffsets"):
            self.assertFalse(hasattr(grid, name), name)
        self.assertIsInstance(grid.leafValues(), nanovdb.DeviceArray)
        double = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Double, 20)
        double.deviceUpload()
        self.assertIsInstance(double.deviceGrid(), nanovdb.DoubleDeviceGrid)

    def test_device_grid_counts(self):
        # Read when the grid reaches the device: from the host grids on upload,
        # from the grid headers for a grid built on the device.
        sphere = _deviceHandle(nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Float, 20))
        index = _deviceHandle(nanovdb.tools.createNanoGridOnIndex(
            sphere.grid(), includeStats=False, includeTiles=False))
        coarse = nanovdb.tools.cuda.coarsenGrid(index.deviceGrid())
        coarse.deviceDownload()
        for handle in (sphere, index, coarse):
            grid, host = handle.deviceGrid(), handle.grid()
            self.assertEqual(grid.activeVoxelCount(), host.activeVoxelCount())
            for level in range(3):
                self.assertEqual(grid.nodeCount(level), host.tree().nodeCount(level))
            for level in range(1, 4):
                self.assertEqual(grid.activeTileCount(level), host.tree().activeTileCount(level))
            self.assertRaises(ValueError, grid.nodeCount, 3)
            self.assertRaises(ValueError, grid.activeTileCount, 0)
        for handle in (index, coarse):
            self.assertEqual(handle.deviceGrid().valueCount(), handle.grid().valueCount())
        self.assertLess(coarse.deviceGrid().activeVoxelCount(), index.deviceGrid().activeVoxelCount())

    def test_host_and_device_grids_do_not_mix(self):
        handle = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float, 20)
        handle.deviceUpload()
        bbox = nanovdb.math.CoordBBox(nanovdb.math.Coord(0), nanovdb.math.Coord(1))
        # A host grid is rejected by device tools, and a device grid by host tools.
        self.assertRaises(TypeError, nanovdb.tools.cuda.signedFloodFill, handle.grid())
        self.assertRaises(TypeError, nanovdb.tools.getExtrema, handle.deviceGrid(), bbox)
        self.assertRaises(TypeError, nanovdb.tools.updateGridStats, handle.deviceGrid(), nanovdb.tools.StatsMode.All)
        # The value type must match too: signedFloodFill takes float and double grids only.
        index = _deviceHandle(nanovdb.tools.createNanoGridOnIndex(handle.grid()))
        self.assertIsInstance(index.deviceGrid(), nanovdb.OnIndexDeviceGrid)
        self.assertRaises(TypeError, nanovdb.tools.cuda.signedFloodFill, index.deviceGrid())

    def test_device_grids_outlive_their_handle(self):
        # A device grid shares its handle's device memory, so reset() or read()
        # on the handle leaves it valid, and the memory is not handed out again.
        with tempfile.TemporaryDirectory() as tmp:
            fileName = os.path.join(tmp, "sphere.raw")  # read() takes GridHandle.write's raw buffers
            nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Float, 10).write(fileName)
            for release in ("reset", "read"):
                handle = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float, 20)
                handle.deviceUpload()
                grid = handle.deviceGrid()
                checksum = nanovdb.tools.cuda.evalChecksum(grid, nanovdb.CheckMode.Full)
                if release == "reset":
                    handle.reset()
                    self.assertIsNone(handle.deviceData())
                else:
                    handle.read(fileName)
                gc.collect()
                other = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float, 20)
                other.deviceUpload()
                self.assertNotEqual(other.deviceData(), grid.data())
                self.assertEqual(nanovdb.tools.cuda.evalChecksum(grid, nanovdb.CheckMode.Full), checksum)
                self.assertTrue(nanovdb.tools.cuda.isValid(grid, nanovdb.CheckMode.Default))

    def test_dlpack_requests_it_cannot_meet(self):
        handle = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float, 20)
        handle.deviceUpload()
        self.assertRaises(BufferError, handle.__dlpack__, copy=True)
        self.assertRaises(BufferError, handle.__dlpack__, dl_device=(1, 0))
        self.assertRaises(BufferError, handle.__dlpack__, dl_device=(2, handle.deviceGrid().device() + 1))
        handle.__dlpack__(dl_device=(2, handle.deviceGrid().device()), copy=False)

    def test_device_side_exports(self):
        handle = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float, 20)
        self.assertIsNone(handle.deviceData())
        self.assertRaises(RuntimeError, handle.__dlpack_device__)
        self.assertRaises(RuntimeError, handle.__dlpack__)
        self.assertRaises(RuntimeError, getattr, handle, "__cuda_array_interface__")
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not found")

        handle.deviceUpload()
        self.assertEqual(handle.deviceData(), handle.deviceGrid().data())
        self.assertEqual(handle.__dlpack_device__(), (2, 0))
        hostBytes = handle.gridData(0)
        tensor = torch.from_dlpack(handle)  # DLPack
        self.assertEqual(tensor.dtype, torch.uint8)
        self.assertEqual(tuple(tensor.shape), (handle.size(),))
        self.assertEqual(tensor.data_ptr(), handle.deviceData())
        self.assertEqual(tensor[: len(hostBytes)].cpu().numpy().tobytes(), hostBytes)
        cai = handle.__cuda_array_interface__
        self.assertEqual((cai["shape"], cai["typestr"], cai["version"]), ((handle.size(),), "|u1", 3))
        viewed = torch.as_tensor(handle, device="cuda")  # CUDA array interface
        self.assertEqual(viewed.data_ptr(), handle.deviceData())

        # The DLPack export shares the device memory, so it outlives the handle,
        # and a new allocation cannot take that memory over.
        exported = tensor.data_ptr()
        del handle, viewed
        gc.collect()
        other = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float, 20)
        other.deviceUpload()
        self.assertNotEqual(other.deviceData(), exported)
        self.assertEqual(tensor[: len(hostBytes)].cpu().numpy().tobytes(), hostBytes)

    def test_reads_wait_for_a_pending_transfer(self):
        # Host-side reads wait for the latest transfer; device-side access does not.
        handle = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float, 20)
        ijk = nanovdb.math.Coord(20, 0, 0)
        handle.grid().getAccessor().setVoxel(ijk, 7.0)
        handle.deviceUpload()
        handle.grid().getAccessor().setVoxel(ijk, 1.0)
        handle.deviceDownload()
        self.assertEqual(handle.copy().grid().getAccessor()(ijk), 7.0)
        handle.grid().getAccessor().setVoxel(ijk, 2.0)
        handle.deviceUpload()
        self.assertIsNotNone(handle.deviceGrid())
        handle.grid().getAccessor().setVoxel(ijk, 3.0)  # grid() waits for the upload
        handle.deviceDownload()
        self.assertEqual(handle.grid().getAccessor()(ijk), 2.0)

    def test_release_with_a_pending_transfer(self):
        # A queued transfer completes before its storage is released.
        for release in ("reset", "replace", "delete"):
            handle = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float, 20)
            handle.deviceUpload()
            handle.deviceDownload()
            if release == "reset":
                handle.reset()
            elif release == "replace":
                handle = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float, 10)
                self.assertTrue(handle)
            else:
                del handle
                gc.collect()

    def test_device_only_handle(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not found")
        tensor = torch.tensor([[1, 2, 3]], dtype=torch.int32, device=torch.device("cuda", 0))
        handle = nanovdb.tools.cuda.pointsToRGBA8Grid(tensor)
        self.assertEqual(handle.gridCount(), 1)
        self.assertIsNone(handle.grid())
        with tempfile.TemporaryDirectory() as tmp:
            fileName = os.path.join(tmp, "points.nvdb")
            self.assertRaises(RuntimeError, handle.write, fileName)
            self.assertRaises(RuntimeError, nanovdb.io.deviceWriteGrid, fileName, handle)
            self.assertRaises(RuntimeError, nanovdb.io.deviceWriteGrids, fileName, [handle])
            self.assertFalse(os.path.exists(fileName))
            handle.deviceDownload()  # allocates the host side, so it waits
            handle.deviceDownload()  # queued; grid() waits for it
            self.assertIsNotNone(handle.grid())
            nanovdb.io.deviceWriteGrids(fileName, [handle])
            self.assertTrue(os.path.exists(fileName))


@unittest.skipIf(
    not nanovdb.isCudaAvailable(), "nanovdb module was compiled without CUDA support"
)
@unittest.skipIf(
    not nanovdb.isGpuAvailable(), "No CUDA-capable GPU available"
)
class TestPointsToGrid(unittest.TestCase):
    def test_points_to_grid(self):
        try:
            import torch

            tensor = torch.tensor(
                [[1, 2, 3]], dtype=torch.int32, device=torch.device("cuda", 0)
            )
            handle = nanovdb.tools.cuda.pointsToRGBA8Grid(tensor)
            deviceGrid = handle.deviceGrid()
            self.assertTrue(deviceGrid)
            grid = handle.grid()
            self.assertFalse(grid)
            handle.deviceDownload()
            grid = handle.grid()
            self.assertTrue(grid)
        except ImportError:
            print("PyTorch not found. Skipping...")
            pass


@unittest.skipIf(
    not nanovdb.isCudaAvailable(), "nanovdb module was compiled without CUDA support"
)
@unittest.skipIf(
    not nanovdb.isGpuAvailable(), "No CUDA-capable GPU available"
)
class TestSignedFloodFill(unittest.TestCase):
    def test_signed_flood_fill_float(self):
        handle = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float, 100)
        grid = handle.grid()
        self.assertIsNotNone(grid)
        accessor = grid.getAccessor()
        self.assertFalse(accessor.isActive(nanovdb.math.Coord(103, 0, 0)))
        self.assertTrue(accessor.isActive(nanovdb.math.Coord(100, 0, 0)))
        self.assertFalse(accessor.isActive(nanovdb.math.Coord(97, 0, 0)))
        self.assertEqual(3.0, accessor(103, 0, 0))
        self.assertEqual(0.0, accessor(100, 0, 0))
        self.assertEqual(-3.0, accessor(97, 0, 0))
        accessor.setVoxel(nanovdb.math.Coord(103, 0, 0), -1.0)
        accessor.setVoxel(nanovdb.math.Coord(97, 0, 0), 1.0)
        self.assertEqual(-1.0, accessor(103, 0, 0))
        self.assertEqual(0.0, accessor(100, 0, 0))
        self.assertEqual(1.0, accessor(97, 0, 0))
        handle.deviceUpload()
        deviceGrid = handle.deviceGrid(0)
        self.assertIsNotNone(deviceGrid)
        nanovdb.tools.cuda.signedFloodFill(deviceGrid)
        handle.deviceDownload()
        grid = handle.grid()
        self.assertIsNotNone(grid)
        accessor = grid.getAccessor()
        self.assertEqual(3.0, accessor(103, 0, 0))
        self.assertEqual(0.0, accessor(100, 0, 0))
        self.assertEqual(-3.0, accessor(97, 0, 0))
        # self.assertFalse(grid.isLexicographic())
        self.assertTrue(grid.isBreadthFirst())

    def test_signed_flood_fill_double(self):
        handle = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Double, 100)
        grid = handle.grid()
        self.assertIsNotNone(grid)
        accessor = grid.getAccessor()
        self.assertFalse(accessor.isActive(nanovdb.math.Coord(103, 0, 0)))
        self.assertTrue(accessor.isActive(nanovdb.math.Coord(100, 0, 0)))
        self.assertFalse(accessor.isActive(nanovdb.math.Coord(97, 0, 0)))
        self.assertEqual(3.0, accessor(103, 0, 0))
        self.assertEqual(0.0, accessor(100, 0, 0))
        self.assertEqual(-3.0, accessor(97, 0, 0))
        accessor.setVoxel(nanovdb.math.Coord(103, 0, 0), -1.0)
        accessor.setVoxel(nanovdb.math.Coord(97, 0, 0), 1.0)
        self.assertEqual(-1.0, accessor(103, 0, 0))
        self.assertEqual(0.0, accessor(100, 0, 0))
        self.assertEqual(1.0, accessor(97, 0, 0))
        handle.deviceUpload()
        deviceGrid = handle.deviceGrid(0)
        self.assertIsNotNone(deviceGrid)
        nanovdb.tools.cuda.signedFloodFill(deviceGrid)
        handle.deviceDownload()
        grid = handle.grid()
        self.assertIsNotNone(grid)
        accessor = grid.getAccessor()
        self.assertEqual(3.0, accessor(103, 0, 0))
        self.assertEqual(0.0, accessor(100, 0, 0))
        self.assertEqual(-3.0, accessor(97, 0, 0))
        # self.assertFalse(grid.isLexicographic())
        self.assertTrue(grid.isBreadthFirst())


@unittest.skipIf(
    not nanovdb.isCudaAvailable(), "nanovdb module was compiled without CUDA support"
)
@unittest.skipIf(
    not nanovdb.isGpuAvailable(), "No CUDA-capable GPU available"
)
class TestDeviceGridChecks(unittest.TestCase):
    """tools.cuda isValid, the checksum tools and updateGridStats against their host counterparts."""

    def _grids(self):
        sphere = nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Float, 20)
        return {
            "Float": sphere,
            "OnIndex": nanovdb.tools.createNanoGridOnIndex(sphere.grid()),
            "Fp16": nanovdb.tools.createNanoGridFp16(sphere.grid()),
            "Half": nanovdb.tools.createNanoGridHalf(sphere.grid()),
        }

    def test_is_valid_and_checksums_match_host(self):
        for name, host in self._grids().items():
            handle = _deviceHandle(host)
            grid = handle.deviceGrid()
            for mode in (nanovdb.CheckMode.Partial, nanovdb.CheckMode.Full):
                self.assertEqual(nanovdb.tools.cuda.isValid(grid, mode), nanovdb.tools.isValid(handle.grid(), mode), name)
                self.assertEqual(nanovdb.tools.cuda.evalChecksum(grid, mode),
                                 nanovdb.tools.evalChecksum(handle.grid(), mode), name)
            self.assertTrue(nanovdb.tools.cuda.validateChecksum(grid), name)

    def test_update_checksum(self):
        handle = _deviceHandle(self._grids()["Float"])
        grid = handle.deviceGrid()
        nanovdb.tools.cuda.updateChecksum(grid, nanovdb.CheckMode.Full)
        handle.deviceDownload()
        self.assertEqual(handle.grid().checksum().mode(), nanovdb.CheckMode.Full)
        self.assertTrue(nanovdb.tools.cuda.isValid(grid, nanovdb.CheckMode.Full))
        # Without a mode, as in C++, the checksum keeps the mode it has.
        nanovdb.tools.cuda.updateChecksum(grid)
        handle.deviceDownload()
        self.assertEqual(handle.grid().checksum().mode(), nanovdb.CheckMode.Full)
        # isValid takes a mode, as in C++.
        self.assertRaises(TypeError, nanovdb.tools.cuda.isValid, grid)

    def test_update_grid_stats(self):
        host = nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Float, 20)
        host.grid().getAccessor().setVoxel(nanovdb.math.Coord(20, 0, 0), 9.0)
        handle = _deviceHandle(host)
        nanovdb.tools.cuda.updateGridStats(handle.deviceGrid(), nanovdb.tools.StatsMode.All)
        handle.deviceDownload()
        self.assertEqual(handle.grid().tree().root().maximum(), 9.0)

    def test_update_grid_stats_modes_by_build_type(self):
        grids = self._grids()
        index = _deviceHandle(grids["OnIndex"]).deviceGrid()
        nanovdb.tools.cuda.updateGridStats(index, nanovdb.tools.StatsMode.Disable)
        nanovdb.tools.cuda.updateGridStats(index, nanovdb.tools.StatsMode.BBox)
        self.assertRaises(ValueError, nanovdb.tools.cuda.updateGridStats, index, nanovdb.tools.StatsMode.MinMax)
        half = _deviceHandle(grids["Half"]).deviceGrid()
        nanovdb.tools.cuda.updateGridStats(half, nanovdb.tools.StatsMode.Disable)
        self.assertRaises(ValueError, nanovdb.tools.cuda.updateGridStats, half, nanovdb.tools.StatsMode.BBox)

    def test_set_grid_class(self):
        handle = _deviceHandle(self._grids()["Float"])
        grid = handle.deviceGrid()
        nanovdb.tools.cuda.setGridClass(grid, nanovdb.GridClass.FogVolume)
        self.assertTrue(nanovdb.tools.cuda.isValid(grid, nanovdb.CheckMode.Partial))
        handle.deviceDownload()
        self.assertEqual(handle.grid().gridClass(), nanovdb.GridClass.FogVolume)
        index = _deviceHandle(self._grids()["OnIndex"]).deviceGrid()
        self.assertRaises(ValueError, nanovdb.tools.cuda.setGridClass, index, nanovdb.GridClass.LevelSet)

    def test_host_grids_are_rejected(self):
        host = self._grids()["Float"].grid()
        for fn in (nanovdb.tools.cuda.isValid, nanovdb.tools.cuda.evalChecksum,
                   nanovdb.tools.cuda.validateChecksum, nanovdb.tools.cuda.updateChecksum,
                   nanovdb.tools.cuda.updateGridStats):
            self.assertRaises(TypeError, fn, host)
        self.assertRaises(TypeError, nanovdb.tools.cuda.setGridClass, host, nanovdb.GridClass.LevelSet)


@unittest.skipIf(
    not nanovdb.isCudaAvailable(), "nanovdb module was compiled without CUDA support"
)
@unittest.skipIf(
    not nanovdb.isGpuAvailable(), "No CUDA-capable GPU available"
)
class TestInjectData(unittest.TestCase):
    """tools.cuda.inject, injectPredicateToMask and injectGridMask on OnIndex device grids."""

    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not found")
        self.torch = torch
        self.cuda = torch.device("cuda", 0)
        # Without stats or tile values, the active voxels hold value indices 1..activeVoxelCount.
        sphere = nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Float, 20)
        host = nanovdb.tools.createNanoGridOnIndex(sphere.grid(), includeStats=False, includeTiles=False)
        self.handle = nanovdb.DeviceGridHandle(host)
        self.handle.deviceUpload()
        self.grid = self.handle.deviceGrid()
        self.valueCount = self.handle.grid().valueCount()
        self.leafCount = self.handle.grid().tree().nodeCount(0)

    def test_inject_onto_itself_copies_every_active_value(self):
        torch = self.torch
        src = torch.arange(self.valueCount, dtype=torch.float32, device=self.cuda)
        dst = torch.full_like(src, -1.0)
        nanovdb.tools.cuda.inject(self.grid, self.grid, src, dst)
        self.assertEqual(self.valueCount, self.handle.grid().activeVoxelCount() + 1)
        self.assertTrue(torch.equal(dst[1:], src[1:]))
        self.assertEqual(dst[0].item(), -1.0)

    def test_inject_features(self):
        torch = self.torch
        src = torch.arange(self.valueCount * 3, dtype=torch.int32, device=self.cuda).reshape(-1, 3)
        dst = torch.zeros_like(src)
        nanovdb.tools.cuda.inject(self.grid, self.grid, src, dst)
        self.assertTrue(torch.equal(dst[1:], src[1:]))
        wide = torch.zeros((self.valueCount, 4), dtype=torch.int32, device=self.cuda)
        self.assertRaises(ValueError, nanovdb.tools.cuda.inject, self.grid, self.grid, src, wide)

    def test_inject_checks_its_arguments(self):
        torch = self.torch
        short = torch.zeros(self.valueCount - 1, dtype=torch.float32, device=self.cuda)
        full = torch.zeros(self.valueCount, dtype=torch.float32, device=self.cuda)
        self.assertRaises(ValueError, nanovdb.tools.cuda.inject, self.grid, self.grid, short, full)
        self.assertRaises(TypeError, nanovdb.tools.cuda.inject, self.handle.grid(), self.grid, full, full)
        floatHandle = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float, 20)
        floatHandle.deviceUpload()
        self.assertRaises(TypeError, nanovdb.tools.cuda.inject, floatHandle.deviceGrid(), self.grid, full, full)

    def test_masks_match_the_active_voxels(self):
        torch = self.torch
        predicate = torch.ones(self.valueCount, dtype=torch.bool, device=self.cuda)
        fromPredicate = torch.zeros(self.leafCount * nanovdb.LeafMask.wordCount(), dtype=torch.uint64, device=self.cuda)
        nanovdb.tools.cuda.injectPredicateToMask(self.grid, predicate, fromPredicate)
        fromGrid = torch.zeros_like(fromPredicate)
        nanovdb.tools.cuda.injectGridMask(self.grid, self.grid, fromGrid)
        self.assertTrue(torch.equal(fromPredicate, fromGrid))
        self.assertGreater(int(torch.count_nonzero(fromGrid)), 0)
        self.assertRaises(ValueError, nanovdb.tools.cuda.injectGridMask, self.grid, self.grid, fromGrid[:-1])


@unittest.skipIf(
    not nanovdb.isCudaAvailable(), "nanovdb module was compiled without CUDA support"
)
@unittest.skipIf(
    not nanovdb.isGpuAvailable(), "No CUDA-capable GPU available"
)
class TestDeviceGridOps(unittest.TestCase):
    """tools.cuda converters and the topology tools, checked on the downloaded host grids."""

    def setUp(self):
        try:
            import numpy as np
            import torch
        except ImportError:
            self.skipTest("PyTorch or NumPy not found")
        self.np, self.torch = np, torch
        self.cuda = torch.device("cuda", 0)

    def _voxels(self, coords):
        tensor = self.torch.tensor(coords, dtype=self.torch.int32, device=self.cuda)
        return nanovdb.tools.cuda.voxelsToOnIndexGrid(tensor)

    def _activeCount(self, handle):
        handle.deviceDownload()
        return handle.grid().activeVoxelCount()

    def _cube(self, n, origin=0):
        return [[origin + i, origin + j, origin + k] for i in range(n) for j in range(n) for k in range(n)]

    def test_voxels_and_points_to_grid(self):
        torch = self.torch
        coords = torch.tensor([[0, 0, 0], [1, 2, 3], [1, 2, 3], [40, 0, 0]], dtype=torch.int32, device=self.cuda)
        handle = nanovdb.tools.cuda.voxelsToOnIndexGrid(coords, voxelSize=0.5)
        self.assertIsInstance(handle.deviceGrid(), nanovdb.OnIndexDeviceGrid)
        self.assertEqual(self._activeCount(handle), 3)
        self.assertEqual(handle.grid().voxelSize()[0], 0.5)
        self.assertIsInstance(nanovdb.tools.cuda.voxelsToIndexGrid(coords).deviceGrid(), nanovdb.IndexDeviceGrid)
        self.assertRaises(ValueError, nanovdb.tools.cuda.voxelsToOnIndexGrid, coords, voxelSize=-1.0)
        for dtype in (torch.float32, torch.float64):
            points = torch.tensor([[0.1, 0.2, 0.3], [5.0, 5.0, 5.0]], dtype=dtype, device=self.cuda)
            pointGrid = nanovdb.tools.cuda.pointsToGrid(points, 0.5)
            self.assertIsInstance(pointGrid.deviceGrid(), nanovdb.PointDeviceGrid)
            pointGrid.deviceDownload()
            self.assertEqual(pointGrid.grid().pointCount(), 2)

    def test_dilate_coarsen_refine(self):
        single = self._voxels([[8, 8, 8]])
        self.assertEqual(self._activeCount(nanovdb.tools.cuda.dilateGrid(single.deviceGrid(), 6)), 7)
        self.assertEqual(self._activeCount(nanovdb.tools.cuda.dilateGrid(single.deviceGrid())), 27)
        for neighbors in (18, 7):
            self.assertRaises(ValueError, nanovdb.tools.cuda.dilateGrid, single.deviceGrid(), neighbors)
        self.assertEqual(self._activeCount(nanovdb.tools.cuda.refineGrid(single.deviceGrid())), 8)
        block = self._voxels(self._cube(2, origin=8))
        self.assertEqual(self._activeCount(nanovdb.tools.cuda.coarsenGrid(block.deviceGrid())), 1)

    def test_prune_and_merge(self):
        torch = self.torch
        a = self._voxels(self._cube(3))
        b = self._voxels(self._cube(3, origin=2))
        merged = nanovdb.tools.cuda.mergeGrids([a.deviceGrid(), b.deviceGrid()])
        self.assertEqual(self._activeCount(merged), 27 + 27 - 1)
        self.assertRaises(ValueError, nanovdb.tools.cuda.mergeGrids, [])
        a.deviceDownload()
        leaves = a.grid().tree().nodeCount(0)
        masks = torch.zeros(leaves * nanovdb.LeafMask.wordCount(), dtype=torch.uint64, device=self.cuda)
        nanovdb.tools.cuda.injectGridMask(a.deviceGrid(), a.deviceGrid(), masks)
        self.assertEqual(self._activeCount(nanovdb.tools.cuda.pruneGrid(a.deviceGrid(), masks)), 27)
        self.assertRaises(ValueError, nanovdb.tools.cuda.pruneGrid, a.deviceGrid(), masks[:-1])

    def test_index_to_grid(self):
        torch = self.torch
        index = self._voxels([[0, 0, 0], [1, 2, 3], [40, 0, 0]])
        index.deviceDownload()
        valueCount = index.grid().valueCount()
        values = torch.arange(valueCount, dtype=torch.float32, device=self.cuda)
        floats = nanovdb.tools.cuda.indexToGrid(index.deviceGrid(), values)
        self.assertIsInstance(floats.deviceGrid(), nanovdb.FloatDeviceGrid)
        floats.deviceDownload()
        ijk = nanovdb.math.Coord(1, 2, 3)
        self.assertEqual(floats.grid().getAccessor()(ijk), float(index.grid().getAccessor()(ijk)))
        vectors = torch.zeros((valueCount, 3), dtype=torch.float64, device=self.cuda)
        self.assertIsInstance(nanovdb.tools.cuda.indexToGrid(index.deviceGrid(), vectors).deviceGrid(),
                              nanovdb.Vec3dDeviceGrid)
        self.assertRaises(ValueError, nanovdb.tools.cuda.indexToGrid, index.deviceGrid(), values[:-1])

    def test_add_blind_data(self):
        torch = self.torch
        handle = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float, 20)
        handle.deviceUpload()
        data = torch.arange(10, dtype=torch.float32, device=self.cuda)
        out = nanovdb.tools.cuda.addBlindData(handle.deviceGrid(), data, name="channel")
        out.deviceDownload()
        grid = out.grid()
        self.assertEqual(grid.blindDataCount(), 1)
        self.assertEqual(grid.blindMetaData(0).name(), "channel")
        self.assertEqual(list(self.np.asarray(grid.getBlindData(0))), list(range(10)))
        self.assertRaises(ValueError, nanovdb.tools.cuda.addBlindData, handle.deviceGrid(), data, name="x" * 256)
        # World positions must be Vec3f or Vec3d.
        self.assertRaises(ValueError, nanovdb.tools.cuda.addBlindData, handle.deviceGrid(), data,
                          nanovdb.GridBlindDataClass.AttributeArray, nanovdb.GridBlindDataSemantic.PointPosition)

    def test_connected_components(self):
        np = self.np
        # Two 3^3 cubes a voxel apart, and a lone voxel touching the second at an edge only.
        coords = self._cube(3) + self._cube(3, origin=4) + [[7, 7, 3]]
        handle = self._voxels(coords)
        labels, count = nanovdb.tools.cuda.connectedComponents(handle.deviceGrid())
        self.assertEqual(count, 3)
        self.assertIsInstance(labels, nanovdb.DeviceArray)
        self.assertEqual(labels.dtype, "<u4")
        handle.deviceDownload()
        grid = handle.grid()
        self.assertEqual(labels.shape, (grid.valueCount(),))
        self.assertEqual(repr(labels), "<nanovdb.DeviceArray: shape (%d,), dtype '<u4', device 0>" % grid.valueCount())
        host = np.asarray(self.torch.from_dlpack(labels).cpu())
        acc = grid.getAccessor()
        label = lambda ijk: int(host[acc.getValue(ijk)])
        self.assertEqual(int(host[0]), 0xFFFFFFFF)
        self.assertEqual({label(ijk) for ijk in self._cube(3)}, {label((0, 0, 0))})
        self.assertEqual({label(ijk) for ijk in self._cube(3, origin=4)}, {label((4, 4, 4))})
        self.assertEqual(len({label((0, 0, 0)), label((4, 4, 4)), label((7, 7, 3))}), 3)
        self.assertEqual(sorted(set(host.tolist()) - {0xFFFFFFFF}), [0, 1, 2])

    def test_connected_components_rejects_tiles_and_stats(self):
        sphere = nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Float, 20).grid()
        withStats = _deviceHandle(nanovdb.tools.createNanoGridOnIndex(sphere, includeStats=True, includeTiles=False))
        self.assertRaises(ValueError, nanovdb.tools.cuda.connectedComponents, withStats.deviceGrid())
        bbox = nanovdb.math.CoordBBox(nanovdb.math.Coord(125), nanovdb.math.Coord(145))
        cube = build_nano_grid(nanovdb.tools.build.FloatGrid, 0.0, "cube", nanovdb.GridClass.Unknown, lambda ijk: 1.0, bbox).grid()
        withTiles = _deviceHandle(nanovdb.tools.createNanoGridOnIndex(cube, includeStats=False, includeTiles=False))
        self.assertRaises(ValueError, nanovdb.tools.cuda.connectedComponents, withTiles.deviceGrid())
        noStats = _deviceHandle(nanovdb.tools.createNanoGridOnIndex(sphere, includeStats=False, includeTiles=False))
        labels, count = nanovdb.tools.cuda.connectedComponents(noStats.deviceGrid())
        self.assertGreaterEqual(count, 1)


@unittest.skipIf(
    not nanovdb.isCudaAvailable(), "nanovdb module was compiled without CUDA support"
)
@unittest.skipIf(
    not nanovdb.isGpuAvailable(), "No CUDA-capable GPU available"
)
class TestIndexToGridHeader(unittest.TestCase):
    """The conversion runs in setUp, so only the validity check is an expected failure."""

    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not found")
        cuda = torch.device("cuda", 0)
        coords = torch.tensor([[0, 0, 0], [1, 2, 3], [40, 0, 0]], dtype=torch.int32, device=cuda)
        index = nanovdb.tools.cuda.voxelsToOnIndexGrid(coords)
        index.deviceDownload()
        values = torch.zeros(index.grid().valueCount(), dtype=torch.float32, device=cuda)
        floats = nanovdb.tools.cuda.indexToGrid(index.deviceGrid(), values)
        self.valid = nanovdb.tools.cuda.isValid(floats.deviceGrid(), nanovdb.CheckMode.Full)

    # tools::cuda::indexToGrid keeps the source's IndexGrid class and grid size
    # until #2452; drop expectedFailure once this branch includes it.
    @unittest.expectedFailure
    def test_output_is_valid(self):
        self.assertTrue(self.valid)


@unittest.skipIf(
    not nanovdb.isCudaAvailable(), "nanovdb module was compiled without CUDA support"
)
@unittest.skipIf(
    not nanovdb.isGpuAvailable(), "No CUDA-capable GPU available"
)
class TestMeshToGrid(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not found")
        self.torch = torch
        cuda = torch.device("cuda", 0)
        # A 16 x 16 square in the z = 0 plane.
        self.points = torch.tensor([[-8, -8, 0], [8, -8, 0], [8, 8, 0], [-8, 8, 0]], dtype=torch.float32, device=cuda)
        self.triangles = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32, device=cuda)

    def test_distances_are_in_world_units(self):
        torch = self.torch
        handle, distances = nanovdb.tools.cuda.meshToGrid(self.points, self.triangles, voxelSize=0.5, halfWidth=3.0)
        self.assertIsInstance(handle.deviceGrid(), nanovdb.OnIndexDeviceGrid)
        self.assertIsInstance(distances, nanovdb.DeviceArray)
        self.assertEqual(distances.dtype, "<f4")
        handle.deviceDownload()
        index = handle.grid()
        self.assertEqual(distances.shape, (index.valueCount(),))
        values = torch.from_dlpack(distances)
        self.assertEqual(values[0].item(), 1.5)  # halfWidth * voxelSize
        acc = index.getAccessor()
        for k in (0, 1, 2):
            self.assertAlmostEqual(values[acc(nanovdb.math.Coord(2, 2, k))].item(), 0.5 * k)
        # Baked into a float grid through indexToGrid, which reads the DeviceArray through DLPack.
        floats = nanovdb.tools.cuda.indexToGrid(handle.deviceGrid(), distances)
        floats.deviceDownload()
        self.assertAlmostEqual(floats.grid().getAccessor()(nanovdb.math.Coord(2, 2, 2)), 1.0)

    def test_device_array_exports(self):
        torch = self.torch
        handle, distances = nanovdb.tools.cuda.meshToGrid(self.points, self.triangles)
        first = torch.from_dlpack(distances)
        second = torch.from_dlpack(distances)  # exportable more than once, unlike a bare capsule
        viewed = torch.as_tensor(distances, device="cuda")  # CUDA array interface
        self.assertEqual(first.data_ptr(), distances.data())
        self.assertEqual(viewed.data_ptr(), distances.data())
        self.assertEqual(distances.__dlpack_device__(), (2, distances.device()))
        self.assertFalse(distances.readOnly)
        self.assertRaises(BufferError, distances.__dlpack__, copy=True)
        self.assertRaises(BufferError, distances.__dlpack__, dl_device=(1, 0))
        expected = second.cpu()
        del handle, distances, second, viewed
        gc.collect()
        self.assertTrue(torch.equal(first.cpu(), expected))

    def test_checks_its_arguments(self):
        torch = self.torch
        for bad in ([[0, 1, 4]], [[0, 1, -1]]):
            triangles = torch.tensor(bad, dtype=torch.int32, device=self.points.device)
            self.assertRaises(ValueError, nanovdb.tools.cuda.meshToGrid, self.points, triangles)
        self.assertRaises(ValueError, nanovdb.tools.cuda.meshToGrid, self.points, self.triangles, voxelSize=0.0)
        self.assertRaises(ValueError, nanovdb.tools.cuda.meshToGrid, self.points, self.triangles, halfWidth=float("nan"))


@unittest.skipIf(
    not nanovdb.isCudaAvailable(), "nanovdb module was compiled without CUDA support"
)
@unittest.skipIf(
    not nanovdb.isGpuAvailable(), "No CUDA-capable GPU available"
)
class TestDeviceVoxelBlockManager(unittest.TestCase):
    def setUp(self):
        try:
            import numpy as np
            import torch
        except ImportError:
            self.skipTest("PyTorch or NumPy not found")
        self.np, self.torch = np, torch
        cuda = torch.device("cuda", 0)
        # A narrow-band shell of voxels: several leaves, partly filled.
        sphere = nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Float, 12).grid()
        acc = sphere.getAccessor()
        coords = [[i, j, k] for i in range(-15, 16) for j in range(-15, 16) for k in range(-15, 16)
                  if acc.isActive(nanovdb.math.Coord(i, j, k))]
        self.handle = nanovdb.tools.cuda.voxelsToOnIndexGrid(torch.tensor(coords, dtype=torch.int32, device=cuda))
        self.handle.deviceDownload()
        self.grid = self.handle.deviceGrid()
        self.host = self.handle.grid()
        self.valueCount = self.host.valueCount()
        self.cuda = cuda

    def _toNumpy(self, deviceArray):
        return self.torch.from_dlpack(deviceArray).cpu().numpy()

    def test_matches_the_host_build(self):
        np = self.np
        for width in (6, 7, 9):
            device = nanovdb.tools.cuda.buildVoxelBlockManager(self.grid, log2BlockWidth=width)
            host = nanovdb.tools.buildVoxelBlockManager(self.host, log2BlockWidth=width)
            self.assertEqual((device.blockCount(), device.firstOffset(), device.lastOffset()),
                             (host.blockCount(), host.firstOffset(), host.lastOffset()))
            self.assertEqual(device.jumpMapLength, host.jumpMapLength)
            self.assertTrue(np.array_equal(self._toNumpy(device.firstLeafID()), np.asarray(host.firstLeafID())))
            self.assertTrue(np.array_equal(self._toNumpy(device.jumpMap()), np.asarray(host.jumpMap())))

    def test_views_outlive_reset(self):
        np = self.np
        vbm = nanovdb.tools.cuda.buildVoxelBlockManager(self.grid)
        view = vbm.firstLeafID()
        self.assertTrue(view.readOnly)
        self.assertTrue(view.__cuda_array_interface__["data"][1])
        expected = self._toNumpy(view)
        vbm.reset()
        self.assertFalse(vbm)
        self.assertEqual(vbm.firstLeafID().shape, (0,))
        gc.collect()
        # The view still holds the arrays, so a new build of the same size gets other memory.
        other = nanovdb.tools.cuda.buildVoxelBlockManager(self.grid)
        self.assertNotEqual(other.firstLeafID().data(), view.data())
        self.assertTrue(np.array_equal(self._toNumpy(view), expected))

    def test_box_stencil_columns_match_the_full_stencil(self):
        np, torch = self.np, self.torch
        values = torch.arange(self.valueCount, dtype=torch.float32, device=self.cuda)
        full = torch.zeros((self.valueCount, 27), dtype=torch.float32, device=self.cuda)
        nanovdb.tools.cuda.gatherBoxStencil(self.grid, values, full)
        spokes = np.array([4, 22, 10, 16, 12, 14, 13], dtype=np.int32)
        table = torch.zeros((self.valueCount, len(spokes)), dtype=torch.float32, device=self.cuda)
        nanovdb.tools.cuda.gatherBoxStencilColumns(self.grid, values, table, spokes)
        self.assertTrue(torch.equal(table, full[:, torch.as_tensor(spokes, dtype=torch.long, device=self.cuda)]))
        columns = nanovdb.tools.cuda.gatherBoxStencilColumns
        self.assertRaises(ValueError, columns, self.grid, values, table[:, :6].contiguous(), spokes)
        self.assertRaises(ValueError, columns, self.grid, values, table, np.array([0, 1, 2, 3, 4, 5, 27], dtype=np.int32))
        self.assertRaises(ValueError, columns, self.grid, values, table[:-1], spokes)
        # values must not alias out
        self.assertRaises(ValueError, columns, self.grid, table.view(-1)[: self.valueCount], table, spokes)
        self.assertRaises(ValueError, nanovdb.tools.cuda.gatherBoxStencil, self.grid, full.view(-1)[: self.valueCount], full)

    def test_checks_its_arguments(self):
        build = nanovdb.tools.cuda.buildVoxelBlockManager
        active = self.host.activeVoxelCount()
        self.assertRaises(ValueError, build, self.grid, nBlocks=1)
        self.assertRaises(ValueError, build, self.grid, nBlocks=2**31)
        self.assertRaises(ValueError, build, self.grid, firstOffset=2)
        self.assertRaises(ValueError, build, self.grid, log2BlockWidth=5)
        self.assertRaises(ValueError, build, self.grid, lastOffset=active + 1)
        self.assertRaises(ValueError, build, self.grid, firstOffset=65, lastOffset=10)
        self.assertEqual(build(self.grid, lastOffset=active).lastOffset(), active)
        # Per-node stats take value indices of their own.
        sphere = nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Float, 12)
        withStats = nanovdb.tools.createNanoGridOnIndex(sphere.grid(), includeStats=True)
        self.assertRaises(ValueError, build, _deviceHandle(withStats).deviceGrid())

    def test_rejects_empty_leaves(self):
        np, torch = self.np, self.torch
        # Clear the first leaf's value mask and prefix sum in a copy of the grid,
        # leaving its header counts alone. GridData is 672 bytes; the first field
        # of the TreeData after it is the offset from the tree to the first leaf,
        # whose value mask (64 bytes) starts 16 bytes in and is followed by
        # mOffset and mPrefixSum.
        raw = np.frombuffer(self.handle.gridData(0), dtype=np.uint8).copy()
        tree = 672
        leaf = tree + int(raw[tree : tree + 8].view(np.int64)[0])
        raw[leaf + 16 : leaf + 80] = 0
        raw[leaf + 88 : leaf + 96] = 0
        words = raw.size // 4
        backing = np.empty(words + 8, dtype=np.uint32)  # leaves room to align to 32 bytes
        start = (-backing.ctypes.data % 32) // 4
        host = backing[start : start + words]
        host.view(np.uint8)[:] = raw
        device = torch.from_numpy(host.copy()).to(self.cuda)
        handle = nanovdb.DeviceGridHandle(host, device)
        with self.assertRaisesRegex(ValueError, "leaves with no active voxels"):
            nanovdb.tools.cuda.buildVoxelBlockManager(handle.deviceGrid())
        # The handle's storage keeps the answer for every device grid taken from it.
        coords = torch.zeros((self.valueCount, 3), dtype=torch.int32, device=self.cuda)
        with self.assertRaisesRegex(ValueError, "leaves with no active voxels"):
            nanovdb.tools.cuda.activeVoxelCoords(handle.deviceGrid(), coords)

    def test_active_voxel_coords_and_box_stencil(self):
        torch = self.torch
        coords = torch.zeros((self.valueCount, 3), dtype=torch.int32, device=self.cuda)
        nanovdb.tools.cuda.activeVoxelCoords(self.grid, coords)
        values = torch.arange(self.valueCount, dtype=torch.float32, device=self.cuda)
        table = torch.zeros((self.valueCount, 27), dtype=torch.float32, device=self.cuda)
        nanovdb.tools.cuda.gatherBoxStencil(self.grid, values, table)
        coords, table = coords.cpu().tolist(), table.cpu()
        acc = self.host.getAccessor()
        for k in range(1, self.valueCount, 97):
            ijk = nanovdb.math.Coord(*coords[k])
            self.assertEqual(acc(ijk), k)
            self.assertEqual(table[k, 13].item(), k)  # the voxel itself
            plusX = nanovdb.math.Coord(coords[k][0] + 1, coords[k][1], coords[k][2])
            self.assertEqual(table[k, 22].item(), acc(plusX) if acc.isActive(plusX) else 0)
        self.assertRaises(ValueError, nanovdb.tools.cuda.gatherBoxStencil, self.grid, values[:-1], table.cuda())


@unittest.skipIf(
    not nanovdb.isCudaAvailable(), "nanovdb module was compiled without CUDA support"
)
@unittest.skipIf(
    not nanovdb.isGpuAvailable(), "No CUDA-capable GPU available"
)
class TestSampleFromPoints(unittest.TestCase):
    def test_sample_from_points_checks_arrays(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not found")
        handle = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float, 20)
        handle.deviceUpload()
        grid = handle.deviceGrid()
        cuda = torch.device("cuda", 0)
        points = torch.zeros((4, 3), dtype=torch.float32, device=cuda)
        self.assertRaises(ValueError, nanovdb.tools.cuda.sampleFromVoxels,
                          points, grid, torch.zeros(3, dtype=torch.float32, device=cuda))
        self.assertRaises(ValueError, nanovdb.tools.cuda.sampleFromVoxels,
                          points, grid, torch.zeros(4, dtype=torch.float32, device=cuda),
                          torch.zeros((3, 3), dtype=torch.float32, device=cuda))
        self.assertRaises(TypeError, nanovdb.tools.cuda.sampleFromVoxels,
                          points, handle.grid(), torch.zeros(4, dtype=torch.float32, device=cuda))
        # No points is a no-op rather than an invalid launch.
        nanovdb.tools.cuda.sampleFromVoxels(
            torch.zeros((0, 3), dtype=torch.float32, device=cuda), grid,
            torch.zeros(0, dtype=torch.float32, device=cuda))

    def test_sample_from_points_float(self):
        try:
            import torch

            radius = 100.0
            world_space_pos = nanovdb.math.Vec3f(radius)
            voxelSize = 0.5
            halfWidth = 5.0
            value = halfWidth * voxelSize
            handle = nanovdb.tools.cuda.createLevelSetSphere(
                nanovdb.GridType.Float,
                radius=radius,
                halfWidth=halfWidth,
                voxelSize=voxelSize,
            )
            handle.deviceUpload()
            grid = handle.deviceGrid()
            self.assertIsNotNone(grid)

            points = torch.tensor(
                [
                    [10.0, 0.0, 0.0],  # interior point outside the narrow band
                    [100.0, 0.0, 0.0],  # on the boundary
                    [0.0, 0.0, 99.0],  # interior point inside the narrow band
                    [0.0, 101.0, 0.0],  # exterior point inside the narrow band
                    [110.0, 0.0, 0.0],  # exterior point ouside the narrow band
                ],
                dtype=torch.float32,
                device=torch.device("cuda", 0),
            )
            values = torch.zeros(
                [5], dtype=torch.float32, device=torch.device("cuda", 0)
            )
            gradients = torch.zeros(
                [5, 3], dtype=torch.float32, device=torch.device("cuda", 0)
            )
            expected_values = torch.tensor(
                [-value, 0.0, -1.0, 1.0, value], dtype=torch.float32
            )
            expected_gradients = torch.tensor(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0],
                ],
                dtype=torch.float32,
                device=torch.device("cuda", 0),
            )
            nanovdb.tools.cuda.sampleFromVoxels(points, grid, values, gradients)
            for i in range(5):
                self.assertEqual(values[i], expected_values[i])
            for i in range(5):
                for j in range(3):
                    self.assertEqual(gradients[i][j], expected_gradients[i][j])

        except ImportError:
            print("PyTorch not found. Skipping...")
            pass

    def test_sample_from_points_double(self):
        try:
            import torch

            radius = 100.0
            world_space_pos = nanovdb.math.Vec3d(radius)
            voxelSize = 0.5
            halfWidth = 5.0
            value = halfWidth * voxelSize
            handle = nanovdb.tools.cuda.createLevelSetSphere(
                nanovdb.GridType.Double,
                radius=radius,
                halfWidth=halfWidth,
                voxelSize=voxelSize,
            )
            handle.deviceUpload()
            grid = handle.deviceGrid()
            self.assertIsNotNone(grid)

            points = torch.tensor(
                [
                    [10.0, 0.0, 0.0],
                    [100.0, 0.0, 0.0],
                    [0.0, 0.0, 99.0],
                    [0.0, 101.0, 0.0],
                    [110.0, 0.0, 0.0],
                ],
                dtype=torch.float64,
                device=torch.device("cuda", 0),
            )
            values = torch.zeros(
                [5], dtype=torch.float64, device=torch.device("cuda", 0)
            )
            expected_values = torch.tensor(
                [-value, 0.0, -1.0, 1.0, value], dtype=torch.float64
            )
            nanovdb.tools.cuda.sampleFromVoxels(points, grid, values)
            for i in range(5):
                self.assertEqual(values[i], expected_values[i])

        except ImportError:
            print("PyTorch not found. Skipping...")
            pass


class TestRayCrossing(unittest.TestCase):
    """math.zeroCrossing / isoCrossing: nanovdb::math::zeroCrossing over arrays of index-space rays."""

    def setUp(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy not found")
        self.np = np
        self.grid = nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Float, radius=100.0).grid()
        # Toward the sphere along -z, away from it, and past it.
        self.origins = np.array([[0, 0, 200], [0, 0, 200], [300, 300, 300]], dtype=np.float32)
        self.directions = np.array([[0, 0, -1], [0, 0, 1], [0, 0, -1]], dtype=np.float32)

    def test_zero_crossing(self):
        hit, ijk, value, t = nanovdb.math.zeroCrossing(self.grid, self.origins, self.directions)
        self.assertEqual(hit.tolist(), [True, False, False])
        self.assertEqual(ijk[0].tolist(), [0, 0, 99])  # the first voxel inside the surface
        self.assertLess(value[0], 0.0)
        self.assertAlmostEqual(float(t[0]), 100.0, places=2)
        self.assertEqual((ijk[1:].tolist(), value[1:].tolist(), t[1:].tolist()), ([[0, 0, 0]] * 2, [0.0] * 2, [0.0] * 2))
        # The direction need not be unit length; t scales with it.
        t2 = nanovdb.math.zeroCrossing(self.grid, self.origins, 2 * self.directions)[3]
        self.assertAlmostEqual(float(t2[0]), 50.0, places=2)

    def test_iso_crossing(self):
        self.assertAlmostEqual(float(nanovdb.math.isoCrossing(self.grid, self.origins, self.directions)[3][0]), 100.0, places=2)
        hit, ijk, value, t = nanovdb.math.isoCrossing(self.grid, self.origins, self.directions, iso=1.0)
        self.assertTrue(hit[0])
        self.assertAlmostEqual(float(t[0]), 99.0, places=2)
        self.assertLess(value[0], 1.0)

    def test_double_grid_and_float64_rays(self):
        grid = nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Double, radius=100.0).grid()
        hit, ijk, value, t = nanovdb.math.zeroCrossing(grid, self.origins.astype(self.np.float64), self.directions)
        self.assertEqual(value.dtype, self.np.float64)
        self.assertEqual(t.dtype, self.np.float32)
        self.assertTrue(hit[0])

    def test_rejects_bad_arguments(self):
        np = self.np
        self.assertRaises(ValueError, nanovdb.math.zeroCrossing, self.grid, self.origins, self.directions[:2])
        self.assertRaises(TypeError, nanovdb.math.zeroCrossing, self.grid, self.origins[:, :2], self.directions[:, :2])
        index = nanovdb.tools.createNanoGridOnIndex(self.grid).grid()
        self.assertRaises(TypeError, nanovdb.math.zeroCrossing, index, self.origins, self.directions)
        empty = np.zeros((0, 3), dtype=np.float32)
        self.assertEqual([a.shape[0] for a in nanovdb.math.zeroCrossing(self.grid, empty, empty)], [0] * 4)

    @unittest.skipIf(not nanovdb.isCudaAvailable() or not nanovdb.isGpuAvailable(), "No CUDA-capable GPU available")
    def test_device_matches_host(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not found")
        np = self.np
        handle = nanovdb.tools.cuda.createLevelSetSphere(nanovdb.GridType.Float, radius=100.0)
        handle.deviceUpload()
        grid = handle.deviceGrid()
        rng = np.random.default_rng(1)
        origins = np.tile(np.array([0, 0, 250], dtype=np.float32), (1000, 1))
        directions = np.column_stack([rng.uniform(-0.5, 0.5, (1000, 2)), -np.ones(1000)]).astype(np.float32)
        cuda = torch.device("cuda", 0)
        for name, args in (("zeroCrossing", ()), ("isoCrossing", (2.0,))):
            host = getattr(nanovdb.math, name)(handle.grid(), origins, directions, *args)
            device = getattr(nanovdb.tools.cuda, name)(
                grid, torch.from_numpy(origins).to(cuda), torch.from_numpy(directions).to(cuda), *args)
            self.assertIsInstance(device[0], nanovdb.DeviceArray)
            self.assertEqual(device[0].dtype, "|b1")
            for h, d in zip(host, device):
                np.testing.assert_array_equal(h, torch.from_dlpack(d).cpu().numpy(), name)
            self.assertGreater(int(host[0].sum()), 0)
        self.assertRaises(TypeError, nanovdb.tools.cuda.zeroCrossing, handle.grid(), origins, directions)
        self.assertRaises(TypeError, nanovdb.math.zeroCrossing, grid, origins, directions)


class TestSampler(unittest.TestCase):
    def test_float_sampler(self):
        radius = 100.0
        world_space_pos = nanovdb.math.Vec3f(radius)
        voxelSize = 0.1
        halfWidth = 5.0
        value = halfWidth * voxelSize

        handle = nanovdb.tools.createLevelSetSphere(
            nanovdb.GridType.Float,
            radius=radius,
            halfWidth=halfWidth,
            voxelSize=voxelSize,
        )
        grid = handle.grid()
        xform = grid.map()
        index_space_pos = xform.applyInverseMap(world_space_pos)
        sampler = nanovdb.math.createNearestNeighborSampler(grid)
        self.assertEqual(value, sampler(index_space_pos))

        sampler = nanovdb.math.createTrilinearSampler(grid)
        self.assertEqual(value, sampler(index_space_pos))

        sampler = nanovdb.math.createTriquadraticSampler(grid)
        self.assertEqual(value, sampler(index_space_pos))

        sampler = nanovdb.math.createTricubicSampler(grid)
        self.assertEqual(value, sampler(index_space_pos))

    def test_double_sampler(self):
        radius = 100.0
        world_space_pos = nanovdb.math.Vec3d(radius)
        voxelSize = 0.1
        halfWidth = 5.0
        value = halfWidth * voxelSize

        handle = nanovdb.tools.createLevelSetSphere(
            nanovdb.GridType.Double,
            radius=radius,
            halfWidth=halfWidth,
            voxelSize=voxelSize,
        )
        grid = handle.grid()
        xform = grid.map()
        index_space_pos = xform.applyInverseMap(world_space_pos)
        sampler = nanovdb.math.createNearestNeighborSampler(grid)
        self.assertEqual(value, sampler(index_space_pos))

        sampler = nanovdb.math.createTrilinearSampler(grid)
        self.assertEqual(value, sampler(index_space_pos))

        sampler = nanovdb.math.createTriquadraticSampler(grid)
        self.assertEqual(value, sampler(index_space_pos))

        sampler = nanovdb.math.createTricubicSampler(grid)
        self.assertEqual(value, sampler(index_space_pos))


class TestCreateNanoGrid(unittest.TestCase):
    def test_build_grid_call_skips_background(self):
        g = nanovdb.tools.build.FloatGrid(0.0, "half", nanovdb.GridClass.FogVolume)
        g(lambda ijk: 2.0 if ijk.x < 2 else 0.0,
          nanovdb.math.CoordBBox((0, 0, 0), (3, 3, 3)))
        self.assertEqual(g.getValue((1, 3, 3)), 2.0)
        self.assertFalse(g.isActive((2, 0, 0)))
        ng = nanovdb.tools.createNanoGrid(g).grid()
        self.assertEqual(ng.activeVoxelCount(), 2 * 4 * 4)
        self.assertEqual(ng.gridName(), "half")
        self.assertEqual(ng.gridClass(), nanovdb.GridClass.FogVolume)

    def test_build_grid_call_reraises(self):
        def func(ijk):
            if ijk == nanovdb.math.Coord(5, 5, 5):
                raise ValueError("bad voxel")
            return 1.0
        g = nanovdb.tools.build.FloatGrid(0.0)
        with self.assertRaisesRegex(ValueError, "bad voxel"):
            g(func, nanovdb.math.CoordBBox((0, 0, 0), (15, 15, 15)))
        with self.assertRaises(TypeError):
            g(lambda ijk: "not a float", nanovdb.math.CoordBBox((0, 0, 0), (1, 1, 1)))

    def test_create_nano_grid_from_nano_grid(self):
        src = nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Double, radius=10.0).grid()
        copy = nanovdb.tools.createNanoGrid(src, cMode=nanovdb.CheckMode.Full).grid()
        self.assertIsInstance(copy, nanovdb.DoubleGrid)
        self.assertEqual(copy.activeVoxelCount(), src.activeVoxelCount())
        self.assertEqual(copy.indexBBox(), src.indexBBox())
        acc_src, acc_copy = src.getAccessor(), copy.getAccessor()
        for ijk in [(0, 0, 10), (3, -4, 8), (20, 20, 20)]:
            self.assertEqual(acc_copy.getValue(ijk), acc_src.getValue(ijk))

    def test_create_nano_grid_keeps_build_value_type(self):
        g = nanovdb.tools.build.Vec4dGrid(nanovdb.math.Vec4d(0.0))
        g.setValue((1, 2, 3), nanovdb.math.Vec4d(1.0, 2.0, 3.0, 4.0))
        ng = nanovdb.tools.createNanoGrid(g).grid()
        self.assertEqual(ng.gridType(), nanovdb.GridType.Vec4d)
        self.assertEqual(ng.getAccessor().getValue((1, 2, 3)),
                         nanovdb.math.Vec4d(1.0, 2.0, 3.0, 4.0))
        with self.assertRaises(TypeError):
            nanovdb.tools.createNanoGrid(None)

    def test_python_only_constructors_are_gone(self):
        # C++ has build::Grid::operator() and tools::createNanoGrid only.
        for name in ("createFloatGrid", "createDoubleGrid", "createInt32Grid", "createVec3fGrid"):
            self.assertFalse(hasattr(nanovdb.tools, name), name)
        self.assertFalse(hasattr(nanovdb.tools.build.FloatGrid, "toNanoVDB"))

    def test_create_float_nano_grid(self):
        bbox = nanovdb.math.CoordBBox(
            nanovdb.math.Coord(0), nanovdb.math.Coord(2 * 4 - 1)
        )
        handle = build_nano_grid(nanovdb.tools.build.FloatGrid, 0.0, "test_float", nanovdb.GridClass.Unknown, lambda ijk: 1.0, bbox
        )
        self.assertEqual(handle.gridCount(), 1)
        for i in range(handle.gridCount()):
            self.assertTrue(handle.gridSize(i) > 0)
            self.assertEqual(handle.gridType(i), nanovdb.GridType.Float)
            grid = handle.grid(i)
            self.assertIsNotNone(grid)
            self.assertTrue(grid.activeVoxelCount() > 0)
            self.assertTrue(grid.isSequential())
            self.assertEqual(grid.gridName(), "test_float")
            self.assertEqual(grid.gridClass(), nanovdb.GridClass.Unknown)

    def test_create_double_nano_grid(self):
        bbox = nanovdb.math.CoordBBox(
            nanovdb.math.Coord(0), nanovdb.math.Coord(2 * 4 - 1)
        )
        handle = build_nano_grid(nanovdb.tools.build.DoubleGrid, 0.0, "test_double", nanovdb.GridClass.Unknown, lambda ijk: 1.0, bbox
        )
        self.assertEqual(handle.gridCount(), 1)
        for i in range(handle.gridCount()):
            self.assertTrue(handle.gridSize(i) > 0)
            self.assertEqual(handle.gridType(i), nanovdb.GridType.Double)
            grid = handle.grid(i)
            self.assertIsNotNone(grid)
            self.assertTrue(grid.activeVoxelCount() > 0)
            self.assertTrue(grid.isSequential())
            self.assertEqual(grid.gridName(), "test_double")
            self.assertEqual(grid.gridClass(), nanovdb.GridClass.Unknown)

    def test_create_int_nano_grid(self):
        bbox = nanovdb.math.CoordBBox(
            nanovdb.math.Coord(0), nanovdb.math.Coord(2 * 4 - 1)
        )
        handle = build_nano_grid(nanovdb.tools.build.Int32Grid, 0, "test_int", nanovdb.GridClass.Unknown, lambda ijk: 1, bbox
        )
        self.assertEqual(handle.gridCount(), 1)
        for i in range(handle.gridCount()):
            self.assertTrue(handle.gridSize(i) > 0)
            self.assertEqual(handle.gridType(i), nanovdb.GridType.Int32)
            grid = handle.grid(i)
            self.assertIsNotNone(grid)
            self.assertTrue(grid.activeVoxelCount() > 0)
            self.assertTrue(grid.isSequential())
            self.assertEqual(grid.gridName(), "test_int")
            self.assertEqual(grid.gridClass(), nanovdb.GridClass.Unknown)

    def test_create_vec3f_nano_grid(self):
        bbox = nanovdb.math.CoordBBox(
            nanovdb.math.Coord(0), nanovdb.math.Coord(2 * 4 - 1)
        )
        handle = build_nano_grid(nanovdb.tools.build.Vec3fGrid, nanovdb.math.Vec3f(0.0),
            "test_vec3f",
            nanovdb.GridClass.Unknown,
            lambda ijk: nanovdb.math.Vec3f(1.0),
            bbox,
        )
        self.assertEqual(handle.gridCount(), 1)
        for i in range(handle.gridCount()):
            self.assertTrue(handle.gridSize(i) > 0)
            self.assertEqual(handle.gridType(i), nanovdb.GridType.Vec3f)
            grid = handle.grid(i)
            self.assertIsNotNone(grid)
            self.assertTrue(grid.activeVoxelCount() > 0)
            self.assertTrue(grid.isSequential())
            self.assertEqual(grid.gridName(), "test_vec3f")
            self.assertEqual(grid.gridClass(), nanovdb.GridClass.Unknown)


class TestNewPrimitives(unittest.TestCase):
    """Phase 5a: the 9 host primitives that didn't ship in Phase 0."""

    def test_create_level_set_box(self):
        h = nanovdb.tools.createLevelSetBox(width=10.0, height=15.0, depth=20.0)
        self.assertEqual(h.gridCount(), 1)
        self.assertEqual(h.gridType(0), nanovdb.GridType.Float)
        self.assertGreater(h.grid().activeVoxelCount(), 0)
        self.assertEqual(h.grid().gridClass(), nanovdb.GridClass.LevelSet)

    def test_create_level_set_box_double(self):
        h = nanovdb.tools.createLevelSetBox(
            gridType=nanovdb.GridType.Double, width=10.0)
        self.assertEqual(h.gridType(0), nanovdb.GridType.Double)

    def test_create_level_set_bbox(self):
        h = nanovdb.tools.createLevelSetBBox(
            width=40.0, height=40.0, depth=40.0, thickness=5.0)
        self.assertEqual(h.gridType(0), nanovdb.GridType.Float)
        self.assertGreater(h.grid().activeVoxelCount(), 0)

    def test_create_level_set_octahedron(self):
        h = nanovdb.tools.createLevelSetOctahedron(scale=20.0)
        self.assertEqual(h.gridType(0), nanovdb.GridType.Float)
        self.assertGreater(h.grid().activeVoxelCount(), 0)

    def test_create_fog_volume_box(self):
        h = nanovdb.tools.createFogVolumeBox(width=10.0)
        self.assertEqual(h.gridType(0), nanovdb.GridType.Float)
        self.assertEqual(h.grid().gridClass(), nanovdb.GridClass.FogVolume)
        self.assertGreater(h.grid().activeVoxelCount(), 0)

    def test_create_fog_volume_octahedron(self):
        h = nanovdb.tools.createFogVolumeOctahedron(scale=20.0)
        self.assertEqual(h.grid().gridClass(), nanovdb.GridClass.FogVolume)

    def test_create_point_sphere(self):
        h = nanovdb.tools.createPointSphere(pointsPerVoxel=2, radius=10.0)
        self.assertEqual(h.gridCount(), 1)
        # PointGrid stores point counts as UInt32 sequential indices.
        self.assertEqual(h.gridType(0), nanovdb.GridType.UInt32)
        self.assertEqual(h.grid().gridClass(), nanovdb.GridClass.PointData)
        self.assertGreater(h.grid().activeVoxelCount(), 0)

    def test_create_point_torus(self):
        h = nanovdb.tools.createPointTorus(
            pointsPerVoxel=1, majorRadius=10.0, minorRadius=3.0)
        self.assertEqual(h.gridType(0), nanovdb.GridType.UInt32)
        self.assertGreater(h.grid().activeVoxelCount(), 0)

    def test_create_point_box(self):
        # Box must be large enough to enclose at least one active voxel
        # for createPointScatter's internal "ActiveVoxelCount is required"
        # precondition to pass.
        h = nanovdb.tools.createPointBox(
            pointsPerVoxel=1, width=40.0, height=40.0, depth=40.0)
        self.assertEqual(h.gridType(0), nanovdb.GridType.UInt32)
        self.assertGreater(h.grid().activeVoxelCount(), 0)

    def test_create_point_scatter(self):
        # Source level set, then scatter points into it.
        sphere = nanovdb.tools.createLevelSetSphere(radius=10.0).grid()
        h = nanovdb.tools.createPointScatter(sphere, pointsPerVoxel=2)
        self.assertEqual(h.gridType(0), nanovdb.GridType.UInt32)
        self.assertGreater(h.grid().activeVoxelCount(), 0)

    def test_create_point_scatter_rejects_non_float_source(self):
        # The binding accepts NanoGrid<float> only — other source types
        # should raise TypeError at the conversion boundary.
        h_double = nanovdb.tools.createLevelSetSphere(
            gridType=nanovdb.GridType.Double, radius=10.0)
        with self.assertRaises(TypeError):
            nanovdb.tools.createPointScatter(h_double.grid())

    def test_create_point_scatter_rejects_fog_volume(self):
        # createPointScatter's C++ implementation requires the source to
        # pass srcGrid.isLevelSet(); fog volumes raise RuntimeError.
        h_fog = nanovdb.tools.createFogVolumeSphere(radius=10.0)
        with self.assertRaises(RuntimeError):
            nanovdb.tools.createPointScatter(h_fog.grid())


class TestCreateNanoGridQuantized(unittest.TestCase):
    """Phase 5b: tools.createNanoGridFp4 / Fp8 / Fp16 / FpN with AbsDiff/RelDiff."""

    def _float_sphere(self):
        return nanovdb.tools.createLevelSetSphere(radius=10.0).grid()

    def test_quantize_fp4(self):
        h = nanovdb.tools.createNanoGridFp4(self._float_sphere())
        self.assertEqual(h.gridType(0), nanovdb.GridType.Fp4)
        self.assertGreater(h.grid().activeVoxelCount(), 0)

    def test_quantize_fp8(self):
        h = nanovdb.tools.createNanoGridFp8(self._float_sphere())
        self.assertEqual(h.gridType(0), nanovdb.GridType.Fp8)

    def test_quantize_fp16(self):
        h = nanovdb.tools.createNanoGridFp16(self._float_sphere())
        self.assertEqual(h.gridType(0), nanovdb.GridType.Fp16)

    def test_quantize_fpn_absdiff(self):
        oracle = nanovdb.tools.AbsDiff(0.05)
        self.assertAlmostEqual(oracle.getTolerance(), 0.05, places=5)
        self.assertTrue(bool(oracle))
        h = nanovdb.tools.createNanoGridFpN(self._float_sphere(), oracle)
        self.assertEqual(h.gridType(0), nanovdb.GridType.FpN)

    def test_quantize_fpn_reldiff(self):
        oracle = nanovdb.tools.RelDiff(0.1)
        self.assertAlmostEqual(oracle.getTolerance(), 0.1, places=5)
        h = nanovdb.tools.createNanoGridFpN(self._float_sphere(), oracle)
        self.assertEqual(h.gridType(0), nanovdb.GridType.FpN)

    def test_oracle_default_tolerance(self):
        # Default-constructed oracle has tolerance == -1, which means
        # "uninitialized"; the operator bool() detects that.
        a = nanovdb.tools.AbsDiff()
        self.assertEqual(a.getTolerance(), -1.0)
        self.assertFalse(bool(a))
        a.setTolerance(0.5)
        self.assertEqual(a.getTolerance(), 0.5)
        self.assertTrue(bool(a))

    def test_quantize_rejects_double_source(self):
        # The C++ Fp{4,8,16,N} preProcess static-asserts SrcValueT == float;
        # Python must surface this as a TypeError at the conversion boundary.
        h_double = nanovdb.tools.createLevelSetSphere(
            gridType=nanovdb.GridType.Double, radius=5.0)
        with self.assertRaises(TypeError):
            nanovdb.tools.createNanoGridFp16(h_double.grid())
        with self.assertRaises(TypeError):
            nanovdb.tools.createNanoGridFpN(
                h_double.grid(), nanovdb.tools.AbsDiff(0.05))

    def test_quantize_from_build_grid(self):
        # Phase 5c: build::FloatGrid accepted as quantization source.
        bg = nanovdb.tools.build.FloatGrid(0.0)
        for i in range(5):
            bg.setValue(nanovdb.math.Coord(i, 0, 0), float(i + 1))
        h = nanovdb.tools.createNanoGridFp16(bg)
        self.assertEqual(h.gridType(0), nanovdb.GridType.Fp16)
        self.assertEqual(h.grid().activeVoxelCount(), 5)


class TestHalfGrid(unittest.TestCase):
    """NanoGrid<Half>: IEEE 754 half precision, converted from float or double grids."""

    def setUp(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        self.np = np
        self.src = nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Float, 20).grid()
        self.handle = nanovdb.tools.createNanoGridHalf(self.src)
        self.grid = self.handle.grid()

    def test_convert(self):
        self.assertIsInstance(self.grid, nanovdb.HalfGrid)
        self.assertIsInstance(self.handle[0], nanovdb.HalfGrid)
        self.assertEqual(self.handle.gridType(0), nanovdb.GridType.Half)
        self.assertEqual(self.grid.activeVoxelCount(), self.src.activeVoxelCount())
        double = nanovdb.tools.createLevelSetSphere(nanovdb.GridType.Double, 20).grid()
        self.assertIsInstance(nanovdb.tools.createNanoGridHalf(double).grid(), nanovdb.HalfGrid)
        self.assertRaises(TypeError, nanovdb.tools.createNanoGridHalf, self.handle)

    def test_values_match_numpy_float16(self):
        np = self.np
        values = self.grid.leafValues()
        self.assertEqual(values.dtype, np.float16)
        expected = self.src.leafValues().astype(np.float16)
        self.assertTrue(np.array_equal(values.view(np.uint16), expected.view(np.uint16)))

    def test_accessor(self):
        np = self.np
        acc = self.grid.getAccessor()
        ijk = nanovdb.math.Coord(20, 0, 0)
        self.assertTrue(acc.isActive(ijk))
        self.assertEqual(acc.probeValue(ijk), (acc.getValue(ijk), True))
        # setVoxel rounds like numpy.float16: ties to even, subnormals kept,
        # overflow to infinity. 1 + 2**-11 + 2**-40 sits just above a tie that
        # rounding through float32 would land on.
        for v in (0.1, -2.5e-3, 1.0e-6, 6.0e-8, 65519.0, 70000.0, 1e300, -1e300,
                  1 + 2**-11 + 2**-40, 1 + 2**-11, -(1 + 3 * 2**-11)):
            acc.setVoxel(ijk, v)
            with np.errstate(over="ignore"):
                expected = float(np.float16(v))
            self.assertEqual(acc(ijk), expected)
        # leafValues() views the same memory the accessor writes.
        values = self.grid.leafValues()
        before = values.copy()
        acc.setVoxel(ijk, 0.5)
        changed = np.argwhere(values != before)
        self.assertEqual(len(changed), 1)
        self.assertEqual(values[tuple(changed[0])], np.float16(0.5))

    def test_extrema(self):
        np = self.np
        e = nanovdb.tools.getExtrema(self.grid, self.grid.indexBBox())
        self.assertIsInstance(e, nanovdb.tools.HalfExtrema)
        f = nanovdb.tools.getExtrema(self.src, self.src.indexBBox())
        self.assertEqual(e.min(), float(np.float16(f.min())))
        self.assertEqual(e.max(), float(np.float16(f.max())))

    def test_stats(self):
        s = nanovdb.tools.HalfStats()
        for v in (0.5, 1.5, 2.5):
            s.add(v)
        self.assertEqual(s.size(), 3)
        self.assertEqual((s.min(), s.max()), (0.5, 2.5))
        self.assertAlmostEqual(s.avg(), 1.5)
        nanovdb.tools.updateGridStats(self.grid, nanovdb.tools.StatsMode.All)
        self.assertGreater(self.grid.tree().root().stdDeviation(), 0.0)

    def test_checksum_validate_and_io(self):
        self.assertTrue(nanovdb.tools.validateChecksum(self.grid))
        self.assertTrue(nanovdb.tools.validateGrids(self.handle, nanovdb.CheckMode.Full, False))
        ijk = nanovdb.math.Coord(20, 0, 0)
        expected = self.grid.getAccessor()(ijk)
        with tempfile.TemporaryDirectory() as tmp:
            fileName = os.path.join(tmp, "half.nvdb")
            nanovdb.io.writeGrid(fileName, self.handle)
            read = nanovdb.io.readGrid(fileName).grid()
        self.assertIsInstance(read, nanovdb.HalfGrid)
        self.assertEqual(read.getAccessor()(ijk), expected)


class TestCreateNanoGridIndex(unittest.TestCase):
    """Phase 5b/5c: tools.createNanoGridIndex / OnIndex with broad source set."""

    def test_index_from_float_nanogrid(self):
        sphere = nanovdb.tools.createLevelSetSphere(radius=10.0).grid()
        h = nanovdb.tools.createNanoGridIndex(sphere)
        self.assertEqual(h.gridType(0), nanovdb.GridType.Index)

    def test_on_index_from_float_nanogrid(self):
        sphere = nanovdb.tools.createLevelSetSphere(radius=10.0).grid()
        h = nanovdb.tools.createNanoGridOnIndex(sphere)
        self.assertEqual(h.gridType(0), nanovdb.GridType.OnIndex)

    def test_index_from_double_nanogrid(self):
        sphere = nanovdb.tools.createLevelSetSphere(
            gridType=nanovdb.GridType.Double, radius=10.0).grid()
        h = nanovdb.tools.createNanoGridIndex(sphere)
        self.assertEqual(h.gridType(0), nanovdb.GridType.Index)

    def test_index_from_int32_build(self):
        # Phase 5c source: build::Int32Grid is accepted by the index path.
        bg = nanovdb.tools.build.Int32Grid(0)
        bg.setValue(nanovdb.math.Coord(0, 0, 0), 42)
        bg.setValue(nanovdb.math.Coord(1, 0, 0), -7)
        h = nanovdb.tools.createNanoGridOnIndex(bg)
        self.assertEqual(h.gridType(0), nanovdb.GridType.OnIndex)
        self.assertEqual(h.grid().activeVoxelCount(), 2)

    def test_index_from_vec3f_build(self):
        bv = nanovdb.tools.build.Vec3fGrid(nanovdb.math.Vec3f(0.0))
        bv.setValue(nanovdb.math.Coord(0, 0, 0), nanovdb.math.Vec3f(1, 2, 3))
        h = nanovdb.tools.createNanoGridOnIndex(bv)
        self.assertEqual(h.gridType(0), nanovdb.GridType.OnIndex)

    def test_index_rejects_none(self):
        # The conversion functions accept either a NanoGrid or a
        # build::Grid; None matches neither and is rejected at the
        # isinstance dispatch.
        with self.assertRaises(TypeError):
            nanovdb.tools.createNanoGridOnIndex(None)

    def test_index_rejects_unsupported_buildt(self):
        # The Phase 5 index conversion accepts float / double / int32 /
        # Vec3f sources (NanoGrid or build::Grid). A Vec3d build::Grid
        # is a structurally valid grid but a BuildT outside that set —
        # the try-each-SrcBuildT chain falls through and raises.
        bv = nanovdb.tools.build.Vec3dGrid(nanovdb.math.Vec3d(0.0))
        bv.setValue(nanovdb.math.Coord(0, 0, 0), nanovdb.math.Vec3d(1, 2, 3))
        with self.assertRaises(TypeError):
            nanovdb.tools.createNanoGridOnIndex(bv)


class TestGridStats(unittest.TestCase):
    """nanovdb.tools.Extrema*, Stats*, updateGridStats, getExtrema."""

    def test_rgba8_extrema_orders_by_length(self):
        # Squared lengths of Rgba8 lie in [0, 3]; they must not be truncated
        # to the uint8_t channel type, which would make every value tie.
        e = nanovdb.tools.RGBA8Extrema()
        for c in ((10, 10, 10, 255), (200, 0, 0, 255), (100, 100, 100, 255)):
            e.add(nanovdb.math.Rgba8(*c))
        self.assertEqual([e.min()[i] for i in range(4)], [10, 10, 10, 255])
        self.assertEqual([e.max()[i] for i in range(4)], [200, 0, 0, 255])

    def _five_voxel_float_grid(self):
        g = nanovdb.tools.build.FloatGrid(0.0, "stats", nanovdb.GridClass.FogVolume)
        for i in range(5):
            g.setValue(nanovdb.math.Coord(i, 0, 0), float(i + 1))
        return nanovdb.tools.createNanoGrid(g, sMode=nanovdb.tools.StatsMode.All)

    def test_extrema_default_and_add(self):
        ex = nanovdb.tools.FloatExtrema()
        self.assertFalse(bool(ex))
        ex.add(2.5)
        ex.add(1.0)
        ex.add(7.0)
        self.assertTrue(bool(ex))
        self.assertEqual(ex.min(), 1.0)
        self.assertEqual(ex.max(), 7.0)
        # Extrema doesn't compute averages or std deviation.
        self.assertTrue(nanovdb.tools.FloatExtrema.hasMinMax())
        self.assertFalse(nanovdb.tools.FloatExtrema.hasAverage())
        self.assertFalse(nanovdb.tools.FloatExtrema.hasStdDeviation())

    def test_stats_default_and_accumulate(self):
        st = nanovdb.tools.FloatStats()
        for v in (1.0, 2.0, 3.0, 4.0, 5.0):
            st.add(v)
        self.assertEqual(st.size(), 5)
        self.assertEqual(st.min(), 1.0)
        self.assertEqual(st.max(), 5.0)
        self.assertAlmostEqual(st.avg(), 3.0)
        self.assertAlmostEqual(st.mean(), 3.0)
        # Population variance of 1..5 = (((-2)^2 + (-1)^2 + 0 + 1 + 4) / 5) = 2
        self.assertAlmostEqual(st.var(), 2.0)
        self.assertAlmostEqual(st.std() ** 2, 2.0)
        self.assertTrue(nanovdb.tools.FloatStats.hasAverage())
        self.assertTrue(nanovdb.tools.FloatStats.hasStdDeviation())

    def test_get_extrema_strictly_inside_active_region(self):
        # Pick a bbox strictly inside the root's active bbox so the C++
        # implementation takes the recursive-traversal branch (the
        # "bbox contains root.bbox()" branch unconditionally adds the
        # background value, which would muddy this assertion). With
        # only the three active voxels at (1,0,0)..(3,0,0) sampled, the
        # extrema should be exactly their min and max.
        h = self._five_voxel_float_grid()
        ng = h.grid()
        ex = nanovdb.tools.getExtrema(
            ng, nanovdb.math.CoordBBox(
                nanovdb.math.Coord(1, 0, 0), nanovdb.math.Coord(3, 0, 0)))
        self.assertTrue(bool(ex))
        self.assertEqual(ex.min(), 2.0)
        self.assertEqual(ex.max(), 4.0)

    def test_update_grid_stats_polymorphic(self):
        # Building with StatsMode.Disable leaves stats uncomputed; calling
        # tools.updateGridStats on the resulting handle should populate
        # them in-place. Asserting "no exception" is the round-trip we
        # care about — the actual stats live inside the grid's nodes.
        g = nanovdb.tools.build.FloatGrid(0.0)
        for i in range(3):
            g.setValue(nanovdb.math.Coord(i, 0, 0), float(i + 10))
        h = nanovdb.tools.createNanoGrid(g, sMode=nanovdb.tools.StatsMode.Disable)
        ng = h.grid()
        nanovdb.tools.updateGridStats(ng, nanovdb.tools.StatsMode.All)
        # checkGrid still passes after writing stats.
        ok, msg = nanovdb.tools.checkGrid(ng, nanovdb.CheckMode.Full)
        self.assertTrue(ok, msg)

    def test_update_grid_stats_on_index_grid(self):
        # OnIndexGrid is a special BuildT — MinMax and All raise because
        # Stats<uint64> isn't meaningful, but BBox (NoopStats) is still
        # accepted because it only touches node bounding boxes.
        bbox = nanovdb.math.CoordBBox(
            nanovdb.math.Coord(0), nanovdb.math.Coord(4))
        h_float = build_nano_grid(nanovdb.tools.build.FloatGrid, 0.0, "src", nanovdb.GridClass.Unknown, lambda ijk: 1.0, bbox)
        h_index = nanovdb.tools.createNanoGridOnIndex(h_float.grid())
        ng = h_index.grid()
        with self.assertRaises(ValueError):
            nanovdb.tools.updateGridStats(ng, nanovdb.tools.StatsMode.MinMax)
        with self.assertRaises(ValueError):
            nanovdb.tools.updateGridStats(ng, nanovdb.tools.StatsMode.All)
        # BBox mode is a NoopStats path — must succeed.
        nanovdb.tools.updateGridStats(ng, nanovdb.tools.StatsMode.BBox)
        # And Disable is a true no-op.
        nanovdb.tools.updateGridStats(ng, nanovdb.tools.StatsMode.Disable)


class TestGridValidate(unittest.TestCase):
    """nanovdb.tools.validateGrid, checkGrid, isValid."""

    def _good_handle(self):
        bbox = nanovdb.math.CoordBBox(
            nanovdb.math.Coord(0), nanovdb.math.Coord(3))
        return build_nano_grid(nanovdb.tools.build.FloatGrid, 0.0, "v", nanovdb.GridClass.Unknown, lambda ijk: 1.0, bbox)

    def test_checkGrid_on_valid_grid(self):
        h = self._good_handle()
        ok, msg = nanovdb.tools.checkGrid(h.grid(), nanovdb.CheckMode.Full)
        self.assertTrue(ok)
        self.assertEqual(msg, "")

    def test_isValid_on_valid_grid(self):
        h = self._good_handle()
        self.assertTrue(nanovdb.tools.isValid(h.grid(), nanovdb.CheckMode.Default))

    def test_validateGrid_on_valid_handle(self):
        h = self._good_handle()
        self.assertTrue(nanovdb.tools.validateGrid(h, 0, nanovdb.CheckMode.Default, False))
        # validateGrid with out-of-range gridID returns False, never raises.
        self.assertFalse(nanovdb.tools.validateGrid(h, 99, nanovdb.CheckMode.Default, False))

    def test_validateGrid_disable_mode_always_true(self):
        h = self._good_handle()
        self.assertTrue(
            nanovdb.tools.validateGrid(h, 99, nanovdb.CheckMode.Disable, False))

    @unittest.skipIf(
        not nanovdb.isCudaAvailable(),
        "nanovdb module was compiled without CUDA support",
    )
    @unittest.skipIf(
        not nanovdb.isGpuAvailable(),
        "No CUDA-capable GPU available at runtime",
    )
    def test_validateGrid_on_device_handle(self):
        # validateGrid is bound for both host and device handles. The
        # device overload routes through the same callNanoGrid dispatch
        # against the host-resident copy of the grid metadata.
        h = nanovdb.tools.cuda.createLevelSetSphere()
        self.assertTrue(nanovdb.tools.validateGrid(h, 0, nanovdb.CheckMode.Default, False))
        # Out-of-range gridID returns False (without raising); Disable
        # mode short-circuits to True even on an out-of-range gridID.
        self.assertFalse(nanovdb.tools.validateGrid(h, 99, nanovdb.CheckMode.Default, False))
        self.assertTrue(
            nanovdb.tools.validateGrid(h, 99, nanovdb.CheckMode.Disable, False))
        # Disable needs no host copy; the other modes do.
        empty = nanovdb.DeviceGridHandle()
        self.assertTrue(nanovdb.tools.validateGrid(empty, 0, nanovdb.CheckMode.Disable, False))
        self.assertRaises(RuntimeError, nanovdb.tools.validateGrid, empty, 0,
                          nanovdb.CheckMode.Default, False)


class TestGridChecksum(unittest.TestCase):
    """nanovdb.tools.evalChecksum and validateChecksum."""

    def _handle(self):
        bbox = nanovdb.math.CoordBBox(
            nanovdb.math.Coord(0), nanovdb.math.Coord(3))
        return build_nano_grid(nanovdb.tools.build.FloatGrid, 0.0, "cs", nanovdb.GridClass.Unknown, lambda ijk: 1.0, bbox)

    def test_eval_then_update_then_validate(self):
        h = self._handle()
        ng = h.grid()
        cs1 = nanovdb.tools.evalChecksum(ng, nanovdb.CheckMode.Full)
        nanovdb.tools.updateChecksum(ng, nanovdb.CheckMode.Full)
        cs2 = nanovdb.tools.evalChecksum(ng, nanovdb.CheckMode.Full)
        # Recomputing on an unchanged grid gives the same checksum.
        self.assertEqual(cs1, cs2)
        self.assertTrue(
            nanovdb.tools.validateChecksum(ng, nanovdb.CheckMode.Full))

    def test_validate_empty_stored_returns_true(self):
        # A grid with no stored checksum is considered valid by the C++
        # rule (Checksum.isEmpty() short-circuit).
        h = self._handle()
        self.assertTrue(
            nanovdb.tools.validateChecksum(h.grid(), nanovdb.CheckMode.Default))

    def test_full_check_only_covers_stored_partial_checksum(self):
        # Builders store a Partial checksum by default. Validating it with
        # CheckMode.Full compares only the header/tree/root CRC, so a
        # corrupted leaf value goes unnoticed until the grid carries a
        # Full checksum.
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed")
        ng = nanovdb.tools.createLevelSetSphere(radius=10.0, voxelSize=1.0).grid()
        self.assertTrue(ng.checksum().isHalf())
        vals = ng.leafValues()
        vals[0, 0] += 1.0
        self.assertTrue(nanovdb.tools.validateChecksum(ng, nanovdb.CheckMode.Full))
        self.assertTrue(nanovdb.tools.isValid(ng, nanovdb.CheckMode.Full))

        nanovdb.tools.updateChecksum(ng, nanovdb.CheckMode.Full)
        self.assertTrue(ng.checksum().isFull())
        self.assertTrue(nanovdb.tools.validateChecksum(ng, nanovdb.CheckMode.Full))
        vals[0, 0] += 1.0
        self.assertFalse(nanovdb.tools.validateChecksum(ng, nanovdb.CheckMode.Full))
        self.assertFalse(nanovdb.tools.isValid(ng, nanovdb.CheckMode.Full))
        # A Partial request still passes: leaf data is outside its scope.
        self.assertTrue(nanovdb.tools.validateChecksum(ng, nanovdb.CheckMode.Partial))


class TestBuildGrid(unittest.TestCase):
    """nanovdb.tools.build.* — mutable voxel-by-voxel CPU grid builder."""

    def test_constructor_defaults_and_metadata(self):
        g = nanovdb.tools.build.FloatGrid(0.0)
        self.assertEqual(g.getName(), "")
        self.assertEqual(g.gridClass(), nanovdb.GridClass.Unknown)
        self.assertEqual(g.gridType(), nanovdb.GridType.Float)
        self.assertEqual(g.background, 0.0)
        self.assertEqual(g.nodeCount(), [0, 0, 0])
        g.setName("renamed")
        self.assertEqual(g.getName(), "renamed")

    def test_set_get_value_marks_active(self):
        g = nanovdb.tools.build.FloatGrid(0.0, "demo")
        ijk = nanovdb.math.Coord(1, 2, 3)
        self.assertFalse(g.isActive(ijk))
        self.assertEqual(g.getValue(ijk), 0.0)
        g.setValue(ijk, 4.5)
        self.assertTrue(g.isActive(ijk))
        self.assertEqual(g.getValue(ijk), 4.5)
        # An untouched voxel is still background-valued and inactive.
        self.assertEqual(g.getValue(nanovdb.math.Coord(10, 0, 0)), 0.0)
        self.assertFalse(g.isActive(nanovdb.math.Coord(10, 0, 0)))

    def test_set_value_on_keeps_background_value(self):
        g = nanovdb.tools.build.FloatGrid(-1.0, "demo")
        ijk = nanovdb.math.Coord(5, 6, 7)
        g.setValueOn(ijk)
        self.assertTrue(g.isActive(ijk))
        # setValueOn does not change the stored value — still background.
        self.assertEqual(g.getValue(ijk), -1.0)

    def test_value_accessor_parity_with_grid(self):
        g = nanovdb.tools.build.FloatGrid(0.0)
        acc = g.getAccessor()
        ijk = nanovdb.math.Coord(100, 200, 300)
        acc.setValue(ijk, 7.5)
        self.assertEqual(g.getValue(ijk), 7.5)
        self.assertEqual(acc.getValue(ijk), 7.5)
        self.assertTrue(acc.isActive(ijk))
        # isValueOn is an alias for isActive.
        self.assertEqual(acc.isValueOn(ijk), acc.isActive(ijk))

    def test_write_accessor_explicit_merge(self):
        g = nanovdb.tools.build.FloatGrid(0.0)
        ijk = nanovdb.math.Coord(50, 50, 50)
        wa = g.getWriteAccessor()
        wa.setValue(ijk, 9.0)
        # Before merge, the parent grid hasn't seen the change yet.
        self.assertEqual(g.getValue(ijk), 0.0)
        wa.merge()
        self.assertEqual(g.getValue(ijk), 9.0)
        self.assertTrue(g.isActive(ijk))

    def test_write_accessor_reusable_after_merge(self):
        # merge() hands the accessor's private leaves to the parent, or
        # deletes them when the parent already owns that leaf. Writes after
        # an explicit merge must not go through those stale cached nodes.
        g = nanovdb.tools.build.FloatGrid(0.0)
        a, b, c = (nanovdb.math.Coord(1, 1, 1), nanovdb.math.Coord(2, 2, 2),
                   nanovdb.math.Coord(3, 3, 3))
        wa = g.getWriteAccessor()
        wa.setValue(a, 1.0)
        g.setValue(b, 2.0)  # parent already owns the leaf covering a, b, c
        wa.merge()
        wa.setValue(c, 3.0)
        wa.merge()
        self.assertEqual([g.getValue(p) for p in (a, b, c)], [1.0, 2.0, 3.0])

    def test_write_accessor_merges_on_destruction(self):
        # When the Python wrapper for a WriteAccessor is collected, the
        # C++ destructor runs merge() automatically. Force collection by
        # dropping the only reference and running the GC.
        import gc
        g = nanovdb.tools.build.FloatGrid(0.0)
        ijk = nanovdb.math.Coord(60, 60, 60)
        wa = g.getWriteAccessor()
        wa.setValue(ijk, 3.5)
        self.assertEqual(g.getValue(ijk), 0.0)
        del wa
        gc.collect()
        self.assertEqual(g.getValue(ijk), 3.5)
        self.assertTrue(g.isActive(ijk))

    def test_create_nano_grid_roundtrip(self):
        g = nanovdb.tools.build.FloatGrid(0.0, "trip", nanovdb.GridClass.FogVolume)
        g.setValue(nanovdb.math.Coord(0, 0, 0), 1.0)
        g.setValue(nanovdb.math.Coord(1, 0, 0), 2.0)
        g.setValue(nanovdb.math.Coord(2, 0, 0), 3.0)
        h = nanovdb.tools.createNanoGrid(g)
        self.assertEqual(h.gridCount(), 1)
        ng = h.grid()
        self.assertEqual(ng.gridType(), nanovdb.GridType.Float)
        self.assertEqual(ng.gridClass(), nanovdb.GridClass.FogVolume)
        self.assertEqual(ng.gridName(), "trip")
        self.assertEqual(ng.activeVoxelCount(), 3)

    def test_create_nano_grid_does_not_consume_source(self):
        # Source build::Grid must remain usable after createNanoGrid.
        g = nanovdb.tools.build.FloatGrid(0.0)
        g.setValue(nanovdb.math.Coord(0, 0, 0), 1.0)
        _ = nanovdb.tools.createNanoGrid(g)
        g.setValue(nanovdb.math.Coord(1, 0, 0), 2.0)
        h2 = nanovdb.tools.createNanoGrid(g)
        self.assertEqual(h2.grid().activeVoxelCount(), 2)

    def test_int32_build_grid(self):
        g = nanovdb.tools.build.Int32Grid(0, "ints", nanovdb.GridClass.Unknown)
        g.setValue(nanovdb.math.Coord(0, 0, 0), 42)
        g.setValue(nanovdb.math.Coord(1, 1, 1), -7)
        self.assertEqual(g.getValue(nanovdb.math.Coord(0, 0, 0)), 42)
        self.assertEqual(g.getValue(nanovdb.math.Coord(1, 1, 1)), -7)
        h = nanovdb.tools.createNanoGrid(g)
        self.assertEqual(h.grid().gridType(), nanovdb.GridType.Int32)
        self.assertEqual(h.grid().activeVoxelCount(), 2)

    def test_vec3f_build_grid(self):
        g = nanovdb.tools.build.Vec3fGrid(
            nanovdb.math.Vec3f(0.0), "v", nanovdb.GridClass.Unknown)
        v = nanovdb.math.Vec3f(1.0, 2.0, 3.0)
        g.setValue(nanovdb.math.Coord(0, 0, 0), v)
        self.assertEqual(g.getValue(nanovdb.math.Coord(0, 0, 0)), v)
        h = nanovdb.tools.createNanoGrid(g)
        self.assertEqual(h.grid().gridType(), nanovdb.GridType.Vec3f)

    def test_set_transform(self):
        g = nanovdb.tools.build.FloatGrid(0.0)
        g.setTransform(scale=0.5, translation=nanovdb.math.Vec3d(1.0, 2.0, 3.0))
        g.setValue(nanovdb.math.Coord(0, 0, 0), 1.0)
        h = nanovdb.tools.createNanoGrid(g)
        ng = h.grid()
        vs = ng.voxelSize()
        self.assertAlmostEqual(vs[0], 0.5)
        self.assertAlmostEqual(vs[1], 0.5)
        self.assertAlmostEqual(vs[2], 0.5)
        # Index (0,0,0) mapped through (scale=0.5, translation=(1,2,3))
        # lands at world-space (1, 2, 3).
        w = ng.map().applyMap(nanovdb.math.Vec3d(0.0, 0.0, 0.0))
        self.assertAlmostEqual(w[0], 1.0)
        self.assertAlmostEqual(w[1], 2.0)
        self.assertAlmostEqual(w[2], 3.0)


class TestNanoToOpenVDB(unittest.TestCase):
    def test_function(self):
        handle = nanovdb.tools.createLevelSetSphere()
        try:
            import openvdb

            sphere = nanovdb.tools.nanoToOpenVDB(handle)
            self.assertEqual(sphere.name, "sphere_ls")
            self.assertFalse(sphere.empty())
        except ImportError:
            print("openvdb not found. Skipping...")
            pass


class TestOpenToNanoVDB(unittest.TestCase):
    def test_function(self):
        try:
            import openvdb

            sphere = openvdb.createLevelSetSphere(100.0)
            sphere.name = "test_sphere"
            handle = nanovdb.tools.openToNanoVDB(sphere)
            self.assertEqual(handle.gridCount(), 1)
            for i in range(handle.gridCount()):
                self.assertTrue(handle.gridSize(i) > 0)
                self.assertEqual(handle.gridType(i), nanovdb.GridType.Float)
                grid = handle.grid(i)
                self.assertIsNotNone(grid)
                self.assertTrue(grid.activeVoxelCount() > 0)
                self.assertTrue(grid.isSequential())
                self.assertEqual(grid.gridName(), "test_sphere")
                self.assertEqual(grid.gridClass(), nanovdb.GridClass.LevelSet)
        except ImportError:
            print("openvdb not found. Skipping...")
            pass


class TestGridTransformAliases(unittest.TestCase):
    """worldToIndex / indexToWorld and friends are aliases of the apply*
    transform family, mirroring the C++ Grid<TreeT> convenience names."""

    def setUp(self):
        self.handle = nanovdb.tools.createLevelSetSphere(
            nanovdb.GridType.Float, radius=10.0, voxelSize=0.5
        )
        self.grid = self.handle.grid()

    def test_world_index_point_aliases(self):
        p = nanovdb.math.Vec3d(1.5, -2.0, 3.25)
        self.assertEqual(self.grid.worldToIndex(p), self.grid.applyInverseMap(p))
        self.assertEqual(self.grid.indexToWorld(p), self.grid.applyMap(p))
        roundtrip = self.grid.indexToWorld(self.grid.worldToIndex(p))
        for i in range(3):
            self.assertAlmostEqual(roundtrip[i], p[i], places=12)

    def test_direction_and_gradient_aliases(self):
        d = nanovdb.math.Vec3d(0.25, 1.0, -0.5)
        self.assertEqual(self.grid.worldToIndexDir(d), self.grid.applyInverseJacobian(d))
        self.assertEqual(self.grid.indexToWorldDir(d), self.grid.applyJacobian(d))
        self.assertEqual(self.grid.indexToWorldGrad(d), self.grid.applyIJT(d))

    def test_single_precision_aliases(self):
        p = nanovdb.math.Vec3f(1.5, -2.0, 3.25)
        self.assertEqual(self.grid.worldToIndexF(p), self.grid.applyInverseMapF(p))
        self.assertEqual(self.grid.indexToWorldF(p), self.grid.applyMapF(p))
        self.assertEqual(self.grid.worldToIndexDirF(p), self.grid.applyInverseJacobianF(p))
        self.assertEqual(self.grid.indexToWorldDirF(p), self.grid.applyJacobianF(p))
        self.assertEqual(self.grid.indexToWorldGradF(p), self.grid.applyIJTF(p))


class TestGridValuePointCount(unittest.TestCase):
    """valueCount() on Index/OnIndex grids and pointCount() on PointGrid,
    mirroring the SFINAE-gated C++ Grid methods."""

    def setUp(self):
        self.src = nanovdb.tools.createLevelSetSphere(
            nanovdb.GridType.Float, radius=5.0, voxelSize=1.0
        )

    def test_on_index_value_count(self):
        handle = nanovdb.tools.createNanoGridOnIndex(self.src.grid())
        grid = handle.grid()
        self.assertIsInstance(grid, nanovdb.OnIndexGrid)
        self.assertGreaterEqual(grid.valueCount(), self.src.grid().activeVoxelCount())

    def test_index_value_count(self):
        handle = nanovdb.tools.createNanoGridIndex(self.src.grid())
        grid = handle.grid()
        self.assertIsInstance(grid, nanovdb.IndexGrid)
        self.assertGreaterEqual(grid.valueCount(), self.src.grid().activeVoxelCount())

    def test_point_count_bound_on_point_grid(self):
        # pointCount() lives on NanoGrid<Point> (GridType.PointIndex). The
        # point primitives bake UInt32 PointData grids, so only the binding's
        # presence can be verified host-side without an OpenVDB conversion.
        self.assertIn("pointCount", dir(nanovdb.PointGrid))
        self.assertNotIn("valueCount", dir(nanovdb.PointGrid))
        point_data_grid = nanovdb.tools.createPointSphere(
            pointsPerVoxel=2, radius=5.0, voxelSize=1.0
        ).grid()
        self.assertIsInstance(point_data_grid, nanovdb.UInt32Grid)
        self.assertFalse(hasattr(point_data_grid, "pointCount"))

    def test_gated_to_matching_buildts(self):
        float_grid = self.src.grid()
        self.assertFalse(hasattr(float_grid, "valueCount"))
        self.assertFalse(hasattr(float_grid, "pointCount"))
        on_index_grid = nanovdb.tools.createNanoGridOnIndex(float_grid).grid()
        self.assertFalse(hasattr(on_index_grid, "pointCount"))


class TestSamplerGradient(unittest.TestCase):
    """gradient() on the trilinear sampler and zeroCrossing() on the
    trilinear + triquadratic samplers, for floating-point grids only."""

    def setUp(self):
        self.radius = 10.0
        self.voxelSize = 0.5
        self.handle = nanovdb.tools.createLevelSetSphere(
            nanovdb.GridType.Float, radius=self.radius, voxelSize=self.voxelSize
        )
        self.grid = self.handle.grid()
        # Index-space position on the sphere surface, on the +x axis.
        self.surface = self.grid.worldToIndex(nanovdb.math.Vec3d(self.radius, 0.0, 0.0))

    def test_trilinear_gradient_points_outward(self):
        sampler = nanovdb.math.createTrilinearSampler(self.grid)
        surface_f = nanovdb.math.Vec3f(
            self.surface[0], self.surface[1], self.surface[2]
        )
        g = sampler.gradient(surface_f)
        # An SDF in world units sampled on an index-space lattice changes by
        # ~voxelSize per index step along the outward normal (+x here). The
        # tangential components pick up the sphere's curvature across the
        # stencil cell, so they are small but not zero.
        self.assertAlmostEqual(g[0], self.voxelSize, places=3)
        self.assertAlmostEqual(g[1], 0.0, delta=0.05)
        self.assertAlmostEqual(g[2], 0.0, delta=0.05)
        # The Vec3d overload agrees.
        gd = sampler.gradient(nanovdb.math.Vec3d(self.surface))
        for i in range(3):
            self.assertAlmostEqual(g[i], gd[i], places=5)

    def test_zero_crossing(self):
        # Probe just inside the surface: an exactly-zero stencil corner is
        # not a strict sign change, so the on-surface lattice point (20,0,0)
        # itself does not count as a crossing.
        inside = nanovdb.math.Vec3d(self.surface[0] - 0.5, 0.0, 0.0)
        for make in (
            nanovdb.math.createTrilinearSampler,
            nanovdb.math.createTriquadraticSampler,
        ):
            sampler = make(self.grid)
            self.assertTrue(abs(sampler(inside)) < self.voxelSize)
            self.assertTrue(sampler.zeroCrossing(inside))
            # Deep inside the narrow band there is no crossing.
            self.assertFalse(sampler.zeroCrossing(nanovdb.math.Vec3d(0.0, 0.0, 0.0)))

    def test_gated_to_matching_orders_and_buildts(self):
        nn = nanovdb.math.createNearestNeighborSampler(self.grid)
        self.assertFalse(hasattr(nn, "gradient"))
        self.assertFalse(hasattr(nn, "zeroCrossing"))
        tq = nanovdb.math.createTriquadraticSampler(self.grid)
        self.assertFalse(hasattr(tq, "gradient"))
        tc = nanovdb.math.createTricubicSampler(self.grid)
        self.assertFalse(hasattr(tc, "gradient"))
        self.assertFalse(hasattr(tc, "zeroCrossing"))
        bbox = nanovdb.math.CoordBBox(nanovdb.math.Coord(0), nanovdb.math.Coord(7))
        int_grid = build_nano_grid(nanovdb.tools.build.Int32Grid, 0, "ints", nanovdb.GridClass.Unknown, lambda ijk: 1, bbox
        ).grid()
        int_sampler = nanovdb.math.createTrilinearSampler(int_grid)
        self.assertFalse(hasattr(int_sampler, "gradient"))
        self.assertFalse(hasattr(int_sampler, "zeroCrossing"))


class TestChecksumMethods(unittest.TestCase):
    def test_mode_queries(self):
        handle = nanovdb.tools.createLevelSetSphere(
            nanovdb.GridType.Float, radius=5.0, voxelSize=1.0
        )
        grid = handle.grid()
        stored = grid.checksum()
        self.assertFalse(stored.isEmpty())
        self.assertNotEqual(stored.mode(), nanovdb.CheckMode.Disable)
        self.assertEqual(stored.isFull(), stored.mode() == nanovdb.CheckMode.Full)
        self.assertEqual(stored.isHalf(), stored.mode() == nanovdb.CheckMode.Partial)
        disabled = nanovdb.tools.evalChecksum(grid, nanovdb.CheckMode.Disable)
        self.assertTrue(disabled.isEmpty())
        self.assertEqual(disabled.mode(), nanovdb.CheckMode.Disable)


class TestCreateNanoGridClass(unittest.TestCase):
    """tools.CreateNanoGrid converter: bake with authored blind-data
    channels, filled through the writable getBlindData() NumPy view."""

    def _build_source(self):
        g = nanovdb.tools.build.FloatGrid(0.0, "blind_src", nanovdb.GridClass.Unknown)
        for i in range(8):
            g.setValue(nanovdb.math.Coord(i, 0, 0), float(i + 1))
        return g

    def test_bake_without_blind_data(self):
        src = self._build_source()
        handle = nanovdb.tools.CreateNanoGrid(src).getHandle()
        grid = handle.grid()
        self.assertIsInstance(grid, nanovdb.FloatGrid)
        acc = grid.getAccessor()
        for i in range(8):
            self.assertEqual(acc.getValue(nanovdb.math.Coord(i, 0, 0)), float(i + 1))
        self.assertEqual(grid.blindDataCount(), 0)

    def test_author_float_channel(self):
        import numpy as np

        conv = nanovdb.tools.CreateNanoGrid(self._build_source())
        channel = conv.addBlindData("uv", count=100)
        self.assertEqual(channel, 0)
        handle = conv.getHandle()
        grid = handle.grid()
        self.assertEqual(grid.blindDataCount(), 1)
        n = grid.findBlindData("uv")
        self.assertEqual(n, 0)
        meta = grid.blindMetaData(n)
        self.assertEqual(meta.valueCount, 100)
        self.assertEqual(meta.valueSize, 4)
        self.assertEqual(meta.dataType, nanovdb.GridType.Float)
        self.assertTrue(meta.isValid())
        view = grid.getBlindData(n)
        self.assertEqual(view.shape, (100,))
        self.assertTrue(np.all(view == 0.0))
        view[:] = np.arange(100, dtype=np.float32)
        again = grid.getBlindData(n)
        self.assertTrue(np.array_equal(again, np.arange(100, dtype=np.float32)))

    def test_full_checksum_covers_zeroed_channel(self):
        # The authored channel is zero-filled after the C++ converter has
        # already computed the checksum, so it must be recomputed. Bake
        # repeatedly and dirty each channel so recycled allocations are
        # likely to hand back nonzero memory.
        src = self._build_source()
        for _ in range(20):
            conv = nanovdb.tools.CreateNanoGrid(src)
            conv.addBlindData("uv", count=4096)
            conv.setChecksum(nanovdb.CheckMode.Full)
            grid = conv.getHandle().grid()
            self.assertTrue(
                nanovdb.tools.validateChecksum(grid, nanovdb.CheckMode.Full))
            grid.getBlindData(0)[:] = 7.0

    def test_author_vec3f_channel_with_semantic(self):
        conv = nanovdb.tools.CreateNanoGrid(self._build_source())
        conv.addBlindData(
            "N",
            count=10,
            dataType=nanovdb.GridType.Vec3f,
            dataSemantic=nanovdb.GridBlindDataSemantic.PointNormal,
        )
        grid = conv.getHandle().grid()
        n = grid.findBlindDataForSemantic(nanovdb.GridBlindDataSemantic.PointNormal)
        self.assertEqual(n, 0)
        self.assertEqual(grid.blindMetaData(n).valueSize, 12)
        self.assertEqual(grid.getBlindData(n).shape, (10, 3))

    def test_multiple_channels_from_nanogrid_source(self):
        src = nanovdb.tools.createLevelSetSphere(
            nanovdb.GridType.Float, radius=5.0, voxelSize=1.0
        )
        conv = nanovdb.tools.CreateNanoGrid(src.grid())
        self.assertEqual(conv.addBlindData("a", count=4), 0)
        self.assertEqual(
            conv.addBlindData("b", count=4, dataType=nanovdb.GridType.Int32), 1
        )
        grid = conv.getHandle().grid()
        self.assertEqual(grid.blindDataCount(), 2)
        self.assertEqual(grid.findBlindData("a"), 0)
        self.assertEqual(grid.findBlindData("b"), 1)
        # The baked grid still carries the source's values.
        self.assertEqual(grid.activeVoxelCount(), src.grid().activeVoxelCount())

    def test_rejects_invalid_specs(self):
        conv = nanovdb.tools.CreateNanoGrid(self._build_source())
        with self.assertRaises(ValueError):
            conv.addBlindData("x" * 300, count=1)
        with self.assertRaises(ValueError):
            conv.addBlindData(
                "bad", count=1, dataClass=nanovdb.GridBlindDataClass.GridName
            )
        with self.assertRaises(ValueError):
            conv.addBlindData("opaque", count=1, dataType=nanovdb.GridType.Unknown)
        # Unknown dataType is allowed when the element size is explicit.
        conv.addBlindData(
            "opaque", count=16, dataType=nanovdb.GridType.Unknown, size=1
        )
        self.assertEqual(conv.getHandle().grid().blindDataCount(), 1)

    def test_rejects_unsupported_source(self):
        src = nanovdb.tools.createLevelSetSphere(
            nanovdb.GridType.Float, radius=5.0, voxelSize=1.0
        )
        on_index = nanovdb.tools.createNanoGridOnIndex(src.grid()).grid()
        with self.assertRaises(TypeError):
            nanovdb.tools.CreateNanoGrid(on_index)
        with self.assertRaises(TypeError):
            nanovdb.tools.CreateNanoGrid(None)


class TestChannelAccessor(unittest.TestCase):
    """ChannelAccessor reads an Index/OnIndex grid's blind-data channel by
    Coord; createChannelAccessor dispatches on the channel's dataType."""

    def setUp(self):
        self.src = nanovdb.tools.createLevelSetSphere(
            nanovdb.GridType.Float, radius=5.0, voxelSize=1.0
        )
        self.surface = nanovdb.math.Coord(5, 0, 0)

    def test_factory_reads_channel_values(self):
        handle = nanovdb.tools.createNanoGridIndex(self.src.grid(), channels=1)
        grid = handle.grid()
        acc = nanovdb.createChannelAccessor(grid, 0)
        self.assertIsInstance(acc, nanovdb.IndexFloatChannelAccessor)
        self.assertTrue(bool(acc))
        self.assertEqual(acc.valueCount(), grid.valueCount())
        src_acc = self.src.grid().getAccessor()
        for ijk in (self.surface, nanovdb.math.Coord(0, 5, 0), nanovdb.math.Coord(0, 0, 5)):
            self.assertEqual(acc.getValue(ijk), src_acc.getValue(ijk))
            self.assertEqual(acc(ijk), src_acc(ijk))
        self.assertEqual(
            acc(self.surface.x, self.surface.y, self.surface.z),
            src_acc(self.surface),
        )
        self.assertTrue(acc.isActive(self.surface))
        value, is_on = acc.probeValue(self.surface)
        self.assertEqual(value, src_acc.getValue(self.surface))
        self.assertTrue(is_on)
        self.assertGreater(acc.getIndex(self.surface), 0)
        self.assertEqual(
            acc.getIndex(self.surface),
            acc.idx(self.surface.x, self.surface.y, self.surface.z),
        )

    def test_on_index_factory(self):
        handle = nanovdb.tools.createNanoGridOnIndex(self.src.grid(), channels=1)
        acc = nanovdb.createChannelAccessor(handle.grid())
        self.assertIsInstance(acc, nanovdb.OnIndexFloatChannelAccessor)
        src_acc = self.src.grid().getAccessor()
        self.assertEqual(acc.getValue(self.surface), src_acc.getValue(self.surface))

    def test_direct_constructor_and_set_channel(self):
        handle = nanovdb.tools.createNanoGridIndex(self.src.grid(), channels=2)
        grid = handle.grid()
        acc = nanovdb.IndexFloatChannelAccessor(grid, 1)
        self.assertTrue(bool(acc))
        acc.setChannel(0)
        self.assertTrue(bool(acc))
        with self.assertRaises(IndexError):
            acc.setChannel(2)

    def test_errors(self):
        handle = nanovdb.tools.createNanoGridIndex(self.src.grid(), channels=1)
        grid = handle.grid()
        with self.assertRaises(IndexError):
            nanovdb.createChannelAccessor(grid, 1)
        with self.assertRaises(TypeError):
            nanovdb.IndexDoubleChannelAccessor(grid, 0)
        with self.assertRaises(TypeError):
            nanovdb.createChannelAccessor(self.src.grid(), 0)
        bare = nanovdb.tools.createNanoGridIndex(self.src.grid(), channels=0)
        with self.assertRaises(IndexError):
            nanovdb.createChannelAccessor(bare.grid(), 0)


if __name__ == "__main__":
    unittest.main()
