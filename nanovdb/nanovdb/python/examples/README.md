# NanoVDB Python Examples

Runnable `.py` scripts demonstrating the NanoVDB Python bindings.
Each script is self-contained, builds its own input data, and prints
a small summary to stdout.

Run any example with:

```bash
python load_inspect.py
```

When working from the source tree, the `nanovdb` module needs to be
on `PYTHONPATH` (e.g. via the build output directory):

```bash
cd <build>/nanovdb/nanovdb/python
PYTHONPATH=. python /path/to/<example>.py
```

## Examples

| Script | What it shows |
| --- | --- |
| [`load_inspect.py`](load_inspect.py) | Polymorphic `handle.grid(n)` access, `GridMetaData` type-erased introspection, mixed-type handles via `mergeGrids`. |
| [`build_grid.py`](build_grid.py) | Voxel-by-voxel construction with `nanovdb.tools.build.FloatGrid`, the cached `ValueAccessor`, the thread-safe `WriteAccessor`, and `tools.createNanoGrid` to convert into a host `GridHandle`. |
| [`bulk_leaf_numpy.py`](bulk_leaf_numpy.py) | Zero-copy `(N_leaves, 512)` NumPy view of every leaf's mValues via `grid.leafValues()`. Includes a global-stats reduction and an in-place mutation that propagates back into the grid. Requires NumPy. |
| [`quantize.py`](quantize.py) | Quantize a `NanoGrid<float>` through `nanovdb.tools.createNanoGridFp{4,8,16,N}`. Shows fixed-width quantization with dithering, variable-width `FpN` with both `AbsDiff` and `RelDiff` oracles, and IEEE half precision through `createNanoGridHalf`. |
| [`validate.py`](validate.py) | `nanovdb.tools.validateGrid` / `validateGrids`, `checkGrid`, `isValid`, and the `evalChecksum` / `validateChecksum` / `updateChecksum` round-trip. |
| [`io_roundtrip.py`](io_roundtrip.py) | `nanovdb.io` write/read round-trip over five primitives: `writeGrids` with codec fallback, `readGridMetaData`, `hasGrid`, `readGrid` by name, `splitGrids`, and zero-copy point positions via `getBlindData`. Port of `ex_write_nanovdb_grids` + `ex_read_nanovdb_sphere_accessor`. |
| [`make_funny_nanovdb.py`](make_funny_nanovdb.py) | Functor-based construction: calling a `tools.build.FloatGrid` with `(func, bbox)` evaluates a Python callback at every voxel, then `tools.createNanoGrid` converts it. Port of `ex_make_funny_nanovdb` on a reduced domain. |
| [`make_typed_grids.py`](make_typed_grids.py) | One solid sphere per value type via `tools.build.{Float,Double,Int16,Int32,Int64,UInt32,Vec3f}Grid`, written to a single file and re-read with polymorphic `handle.grid()` dispatch. Port of `ex_make_typed_grids`. |
| [`raytrace_level_set.py`](raytrace_level_set.py) | CPU level-set render to PGM: one `math.zeroCrossing` call finds every pixel's surface hit with the HDDA, and the image records the distance. Port of `ex_raytrace_level_set` (host path). Requires numpy. |
| [`raytrace_fog_volume.py`](raytrace_fog_volume.py) | CPU transmittance ray-march of a fog volume to PGM using a `ReadAccessor` and `Coord.Floor` — the accessor-based sampling idiom. Port of `ex_raytrace_fog_volume` (host path). |
| [`collide_level_set.py`](collide_level_set.py) | Particles colliding with a level set: `worldToIndexF`, `tree.isActive` narrow-band test, accessor distance reads, and `sampler.gradient()` collision normals. Port of `ex_collide_level_set` (host path). |
| [`index_grid_channels.py`](index_grid_channels.py) | `tools.createNanoGridOnIndex(src, channels=1)`, `grid.valueCount()`, coordinate reads through `createChannelAccessor`, and blind-data authoring with `tools.CreateNanoGrid.addBlindData` + the writable `getBlindData` view. Extends the host half of `ex_index_grid_cuda`. Requires NumPy for the authoring section. |
| [`node_manager.py`](node_manager.py) | Linearized node iteration with `createNodeManager` (returns the typed NodeManager directly): per-level counts, `leaf(i)` / `lower(i)` access, node origins, masks, and stats. Port of the host half of `ex_nodemanager_cuda`. |
| [`tree_stats.py`](tree_stats.py) | Real top-down tree walk via `Upper.getChild(n)` / `Lower.getChild(n)` and `isChild(n)` — pretty-prints per-upper lower-child counts and per-lower leaf-child counts, unlike `node_manager.py`'s flat per-level lists. |
| [`openvdb_interop.py`](openvdb_interop.py) | `tools.openToNanoVDB` / `nanoToOpenVDB` round-trip with accessor comparison on both sides. Self-skips unless built with `NANOVDB_USE_OPENVDB` and `openvdb` is importable. Port of `ex_openvdb_to_nanovdb_accessor`. |

### GPU examples

These require a CUDA build of `nanovdb` and a CUDA-capable GPU; each
skips with a printed message when the build, the GPU, or the GPU
library it uses is unavailable. Most device calls queue their work on a
CUDA stream and return without waiting, as CuPy and PyTorch calls do;
[`cuda_streams.py`](cuda_streams.py) shows the model.

| Script | What it shows |
| --- | --- |
| [`cuda_streams.py`](cuda_streams.py) | The stream model: four CuPy streams each upload a grid, cast rays with `tools.cuda.zeroCrossing` and reduce the hits with CuPy, all queued without a host wait under `with stream, nanovdb.cuda.stream(stream):`; then one stream's CuPy output feeds `tools.cuda.sampleFromVoxels` on another, ordered by an event. Requires CuPy. |
| [`gpu_load_inspect.py`](gpu_load_inspect.py) | `nanovdb.io.deviceReadGrid` → `handle.deviceUpload()` → zero-copy `cupy.asarray(handle)` view of the device buffer; the host `grid(n)` (a `FloatGrid`) vs the device `deviceGrid(n)` (a `FloatDeviceGrid`), and a host tool rejecting the device grid. Requires CuPy. |
| [`cupy_rawkernel.py`](cupy_rawkernel.py) | A `cupy.RawKernel` that `#include <nanovdb/NanoVDB.h>` (compiled against `nanovdb.get_include()`) and reads a `const nanovdb::NanoGrid<float>*` straight from `deviceGrid.data()`. Documents the device-pointer ABI. Requires CuPy + NanoVDB headers. |
| [`numba_cuda.py`](numba_cuda.py) | Numba kernels reading a device grid both ways: one CUDA block per leaf over `leafValues()`, `leafActiveMasks()` and `leafOrigins()` (adopted zero-copy with `numba.cuda.as_cuda_array`), and particles projected onto a level set with the `nanovdb.numba` device functions (`worldToIndexF`, `Float.sample`, `Float.gradient`), linked with `@cuda.jit(link=nanovdb.numba.link)`. Requires Numba. |
| [`triton_kernel.py`](triton_kernel.py) | Handing a NanoVDB device buffer to a Triton kernel via a zero-copy `torch.from_dlpack` tensor. Requires Triton + PyTorch. |
| [`warp_topology.py`](warp_topology.py) | Topology changes between Warp kernels: a Warp kernel marks voxels near a sphere's surface, `injectPredicateToMask` and `pruneGrid` build a thinner grid, then `dilateGrid` grows it out again one ring at a time. `inject` carries the distances to each new grid, and a Warp kernel fills each new ring by solving the eikonal equation through a `wp.Volume` over the new grid. Checked against the exact distance. Requires Warp. |
| [`warp_volume.py`](warp_volume.py) | A device grid as a zero-copy `wp.Volume` (`wp.Volume(wp.from_dlpack(handle), copy=False)`), read in Warp kernels with `wp.volume_sample_f` and `wp.volume_lookup_index`: trilinear samples checked against `tools.cuda.sampleFromVoxels`, a Laplacian over an OnIndex grid's value array checked against `gatherBoxStencil`, a per-leaf reduction over `leafValues()`, and Warp kernels and NanoVDB tools on one `wp.Stream`. Requires Warp. |
| [`voxels_to_grid_cuda.py`](voxels_to_grid_cuda.py) | Build a grid on the GPU from a CuPy coordinate array with `tools.cuda.voxelsToOnIndexGrid` and `tools.cuda.pointsToGrid` — construction entirely on the device (no host tree). GPU counterpart to `build_grid.py`; port of `ex_voxels_to_grid_cuda`. Requires CuPy. |
| [`device_topology_ops.py`](device_topology_ops.py) | `tools.cuda.dilateGrid` / `coarsenGrid` / `refineGrid` / `mergeGrids` / `pruneGrid` on a device OnIndex grid. Ports the device path of `ex_{dilate,coarsen,refine,merge}_nanovdb_cuda` (OpenVDB-free: the source grid is built on the device). Requires CuPy. |
| [`sample_from_voxels_cuda.py`](sample_from_voxels_cuda.py) | `tools.cuda.sampleFromVoxels` — batched trilinear samples plus analytic gradients at device query points; the device analog of `createTrilinearSampler`, cross-checked against the host sampler. Requires CuPy. |
| [`index_to_grid_cuda.py`](index_to_grid_cuda.py) | `tools.cuda.indexToGrid` bakes a CuPy-computed value array onto an index grid on the device, with `tools.cuda.activeVoxelCoords` recovering each value slot's coordinate. Device half of `ex_index_grid_cuda`. Requires CuPy. |
| [`signed_flood_fill_cuda.py`](signed_flood_fill_cuda.py) | `tools.cuda.signedFloodFill` propagates interior/exterior sign of a level set in place on the device: a sphere's band built voxel by voxel reads +background at its center until the flood fill makes it -background, checked with `tools.cuda.sampleFromVoxels`. Requires CuPy. |
| [`validate_cuda.py`](validate_cuda.py) | Device quality control: `tools.cuda.isValid`, `evalChecksum` / `updateChecksum` / `validateChecksum`, and `updateGridStats`, all in place on a device grid. GPU counterpart to `validate.py`. |
| [`collide_level_set_cuda.py`](collide_level_set_cuda.py) | GPU counterpart to `collide_level_set.py`: a whole particle set collided against a level set via one `tools.cuda.sampleFromVoxels` call (distances + gradients), with the reflection response as vectorized CuPy. Port of the device path of `ex_collide_level_set`. Requires CuPy. |
| [`raytrace_level_set_cuda.py`](raytrace_level_set_cuda.py) | GPU counterpart to `raytrace_level_set.py`: one CUDA thread per pixel in a `cupy.RawKernel`, using `nanovdb::math::Ray`, the HDDA `zeroCrossing` surface search and gradient shading in one kernel (`tools.cuda.zeroCrossing` gives the hits alone without a kernel). Port of the device path of `ex_raytrace_level_set`. Requires CuPy + NanoVDB headers. |
| [`raytrace_fog_volume_cuda.py`](raytrace_fog_volume_cuda.py) | GPU counterpart to `raytrace_fog_volume.py`: per-pixel transmittance ray-march in a `cupy.RawKernel` over the device grid accessor. Port of the device path of `ex_raytrace_fog_volume`. Requires CuPy + NanoVDB headers. |
| [`mesh_to_grid_cuda.py`](mesh_to_grid_cuda.py) | `tools.cuda.meshToGrid` rasterizes a triangle mesh into a narrow band of unsigned distances on the device (an OnIndex grid plus a `DeviceArray` of world-space distances), then `indexToGrid` bakes it into a Float distance grid. Port of `ex_mesh_to_grid_cuda` (OpenVDB-free: the mesh is generated in CuPy). Requires CuPy. |

The examples that compile kernels against the NanoVDB headers find them
through `nanovdb.get_include()`, which an installed wheel provides. From
a source tree, set `NANOVDB_INCLUDE` to the directory that contains
`nanovdb/NanoVDB.h`.

#### One level-set filter, three compute backends

[`levelset_filter.py`](levelset_filter.py) is the runnable driver for one GPU
level-set filter — a Laplacian deform, a first-order Godunov reinit and a
narrow-band retrack, driven by the device VoxelBlockManager — with the
per-voxel stencil math supplied by one of three backends:

```bash
python levelset_filter.py {rawkernel|cupy|cutile}  in.nvdb out.nvdb [outer_iters]
python levelset_filter.py {rawkernel|cupy|cutile}                  # self-test
```

Everything that is not backend-specific (reading a FloatGrid or an
OnIndex grid with an SDF channel, writing the output in the input's style,
and the retrack `dilateGrid` → `inject` → the backend's extrapolate stencil →
`injectPredicateToMask` → `pruneGrid` → `inject`) is shared; the backends
differ only in how the dense per-voxel math is computed. The driver needs
NumPy. Each backend file also runs standalone
(`python levelset_filter_<backend>.py`) as a stencil-only smoke test.

| Backend | How the stencils are computed |
| --- | --- |
| [`levelset_filter_rawkernel.py`](levelset_filter_rawkernel.py) | A hand-written CUDA kernel: `decodeInverseMaps` / `computeBoxStencil` fused with the update in a `cupy.RawModule` (nvcc backend), using the VoxelBlockManager's `firstLeafID().data()` / `jumpMap().data()` pointers. Requires CuPy + nvcc + NanoVDB headers. |
| [`levelset_filter_cupy.py`](levelset_filter_cupy.py) | Kernel-free: `gatherBoxStencil` → dense `(N, 6)` face values, then all per-voxel math as plain CuPy array ops. Requires only CuPy. |
| [`levelset_filter_cutile.py`](levelset_filter_cutile.py) | The same dense arrays, with the per-voxel stencils as NVIDIA cuTile (`cuda.tile`) tile kernels. Requires CuPy + `cuda-tile`. |

Scripts that produce files write them to a fresh temporary directory
and print its path, so the source tree stays clean. The whole set is
smoke-tested by [`../test/TestExamples.py`](../test/TestExamples.py)
(ctest name `pytest_nanovdb_examples`) when the module is configured
with `NANOVDB_BUILD_PYTHON_UNITTESTS=ON`.

For full API signatures and per-argument docstrings, use Python's
`help()` on any symbol — e.g. `help(nanovdb.tools.createNanoGridFpN)`.
The bindings ship `.pyi` type stubs for IDE / type-checker support.
