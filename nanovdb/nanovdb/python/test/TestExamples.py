#!/usr/bin/env python
# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Smoke test: run every example script and require a clean exit.

The examples are self-contained and degrade gracefully (exit 0 with a
skip message) when an optional dependency such as NumPy or OpenVDB is
missing, so a non-zero exit or an uncaught exception always indicates
a real breakage — typically the bindings drifting under the examples.

The script list is deliberately explicit rather than a glob so that a
missing listed example fails loudly and unrelated files placed under
examples/ are not executed. The GPU examples skip themselves without a
CUDA build, a GPU or their GPU library (CuPy, Numba, Triton with PyTorch,
cuda.tile, Warp), and the ones that compile kernels against the NanoVDB
headers skip without them (an in-tree build has none; set
NANOVDB_INCLUDE).
"""

import os
import subprocess
import sys
import tempfile
import unittest

EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            os.pardir, "examples")

EXAMPLE_SCRIPTS = [
    "build_grid.py",
    "bulk_leaf_numpy.py",
    "collide_level_set.py",
    "index_grid_channels.py",
    "io_roundtrip.py",
    "load_inspect.py",
    "make_funny_nanovdb.py",
    "make_typed_grids.py",
    "node_manager.py",
    "openvdb_interop.py",
    "quantize.py",
    "raytrace_fog_volume.py",
    "raytrace_level_set.py",
    "tree_stats.py",
    "validate.py",
    # GPU examples
    "collide_level_set_cuda.py",
    "cuda_streams.py",
    "cupy_rawkernel.py",
    "device_topology_ops.py",
    "gpu_load_inspect.py",
    "index_to_grid_cuda.py",
    ("levelset_filter.py", "cupy"),
    ("levelset_filter.py", "rawkernel"),
    ("levelset_filter.py", "cutile"),
    "mesh_to_grid_cuda.py",
    "numba_cuda.py",
    "raytrace_fog_volume_cuda.py",
    "raytrace_level_set_cuda.py",
    "sample_from_voxels_cuda.py",
    "signed_flood_fill_cuda.py",
    "triton_kernel.py",
    "validate_cuda.py",
    "voxels_to_grid_cuda.py",
    "warp_topology.py",
    "warp_volume.py",
]


class TestExamples(unittest.TestCase):
    pass


def _make_test(script_name, args):
    def test(self):
        script = os.path.join(EXAMPLES_DIR, script_name)
        self.assertTrue(os.path.isfile(script),
                        f"example script is missing: {script}")
        command = [sys.executable, script, *args]
        env = os.environ.copy()
        # Preserve output up to a native crash and ask Python to report the
        # active frame for fatal signals and Windows exceptions.
        env["PYTHONFAULTHANDLER"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        if hasattr(os, "add_dll_directory"):
            # Match TestNanoVDB.py's in-tree OpenVDB DLL lookup. The child
            # starts in a temporary directory, so resolve this while the
            # parent is still in the CMake configuration directory.
            config = os.path.basename(os.getcwd())
            openvdb_dll_directory = os.path.abspath(os.path.join(
                os.getcwd(), os.pardir, os.pardir, os.pardir, os.pardir,
                "openvdb", "openvdb", config))
            dll_directories = [openvdb_dll_directory]
            cuda_root = env.get("CUDA_PATH")
            if cuda_root:
                dll_directories.append(os.path.join(cuda_root, "bin"))
            env["NANOVDB_TEST_DLL_DIRECTORIES"] = os.pathsep.join(
                dll_directories)
            # Python imports sitecustomize during startup. Add this test
            # directory to the child's module path so sitecustomize.py can
            # register only the required OpenVDB and CUDA DLL directories
            # before the example imports nanovdb, while still running the
            # example as a normal script.
            test_directory = os.path.dirname(os.path.abspath(__file__))
            env["PYTHONPATH"] = os.pathsep.join(
                (test_directory, env.get("PYTHONPATH", "")))
        # A fresh cwd per run keeps any output files out of the source
        # tree (the examples themselves also write to tempdirs).
        result = subprocess.run(
            command,
            cwd=tempfile.mkdtemp(prefix="nanovdb_example_"),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(
            result.returncode, 0,
            f"{script_name} exited with {result.returncode}\n"
            f"--- stdout ---\n{result.stdout}\n"
            f"--- stderr ---\n{result.stderr}")

    return test


# An entry is a script name, or a (script name, argument, ...) tuple.
for _entry in EXAMPLE_SCRIPTS:
    _name, *_args = (_entry,) if isinstance(_entry, str) else _entry
    _test_name = "_".join(["test_" + _name.replace(".py", ""), *_args])
    assert not hasattr(TestExamples, _test_name), f"two example entries map to {_test_name}"
    setattr(TestExamples, _test_name, _make_test(_name, _args))


if __name__ == "__main__":
    unittest.main()
