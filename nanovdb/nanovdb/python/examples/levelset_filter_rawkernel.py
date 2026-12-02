# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""levelset_filter compiled-CUDA-kernel backend -- one fused cupy.RawModule.

The hand-written-CUDA-kernel backend for levelset_filter.py: each stencil is a
`cupy.RawModule` (nvcc) kernel that fuses the VoxelBlockManager decode
(`decodeInverseMaps`) + 3x3x3 neighbour gather (`computeBoxStencil`) + the
per-voxel update into a single launch -- no dense `gatherBoxStencil` array. Run
the full file->file filter through the driver:

    python levelset_filter.py rawkernel  input.nvdb output.nvdb [outer_iterations]

Running this file directly executes a stencil-only smoke test (the deform +
renorm kernels on a sphere, no input files and no narrow-band retrack):

    python levelset_filter_rawkernel.py

This is the fastest of the three backends (the gather is fused into the compute,
no `(n, 27)` array is materialised) and the most code -- compare the kernel-free
levelset_filter_cupy.py / cuTile levelset_filter_cutile.py for the same math.
Requires CuPy, a CUDA-capable GPU, nvcc (CuPy honours the NVCC env var) and
the NanoVDB headers (``nanovdb.get_include()`` or ``$NANOVDB_INCLUDE``).
"""
import os

import nanovdb

import levelset_filter as lsf


LOG2_BLOCK_WIDTH = lsf.LOG2_BLOCK_WIDTH
BLOCK_WIDTH = 1 << LOG2_BLOCK_WIDTH
SENTINEL = lsf.SENTINEL                       # "value not yet known" marker

# The kernels take the block width, the sentinel and the face order from
# levelset_filter.py through the #define prelude in _source(), so the backends agree.
# computeBoxStencil spoke ids: spoke = (di+1)*9 + (dj+1)*3 + (dk+1), centre 13.
KERNEL_SRC = r"""
#include <nanovdb/tools/cuda/VoxelBlockManager.cuh>

using namespace nanovdb;
using VBM = nanovdb::tools::cuda::VoxelBlockManager<LOG2_BLOCK_WIDTH>;
static constexpr int BLOCK_WIDTH     = 1 << LOG2_BLOCK_WIDTH;
static constexpr int JUMP_MAP_LENGTH = VBM::JumpMapLength;
static constexpr float SENTINEL      = SENTINEL_VALUE;

__device__ static unsigned long long
decodeBlock(const NanoGrid<ValueOnIndex>* grid,
            const uint32_t* firstLeafID, const uint64_t* jumpMap,
            uint64_t firstOffset,
            uint32_t* smem_leafIndex, uint16_t* smem_voxelOffset)
{
    const int blockID = blockIdx.x;
    const uint64_t blockFirstOffset =
        firstOffset + (uint64_t)blockID * BLOCK_WIDTH;
    VBM::decodeInverseMaps<ValueOnIndex>(
        grid, firstLeafID[blockID],
        &jumpMap[(uint64_t)blockID * JUMP_MAP_LENGTH],
        blockFirstOffset, smem_leafIndex, smem_voxelOffset);
    return blockFirstOffset;   // decodeInverseMaps ends in __syncthreads()
}

__device__ static inline float
readNbr(const float* v, uint64_t spoke, float vc, float background)
{
    return (spoke == 0) ? copysignf(background, vc) : v[spoke];
}

extern "C" __global__
void decode_coords(const NanoGrid<ValueOnIndex>* grid,
                   const uint32_t* firstLeafID, const uint64_t* jumpMap,
                   uint64_t firstOffset, int* coords)
{
    __shared__ uint32_t smem_leafIndex[BLOCK_WIDTH];
    __shared__ uint16_t smem_voxelOffset[BLOCK_WIDTH];
    decodeBlock(grid, firstLeafID, jumpMap, firstOffset,
                smem_leafIndex, smem_voxelOffset);
    const int tID = threadIdx.x;
    if (smem_leafIndex[tID] == VBM::UnusedLeafIndex) return;
    const auto& leaf = grid->tree().getFirstNode<0>()[smem_leafIndex[tID]];
    const uint16_t off = smem_voxelOffset[tID];
    const Coord c = leaf.offsetToGlobalCoord(off);
    const uint64_t idx = leaf.getValue(off);
    coords[idx * 3 + 0] = c[0];
    coords[idx * 3 + 1] = c[1];
    coords[idx * 3 + 2] = c[2];
}

// One Laplacian-flow iteration (OpenVDB LevelSetFilter::laplacianImpl).
extern "C" __global__
void laplacian_step(const NanoGrid<ValueOnIndex>* grid,
                    const uint32_t* firstLeafID, const uint64_t* jumpMap,
                    uint64_t firstOffset, float background,
                    const float* vin, float* vout)
{
    __shared__ uint32_t smem_leafIndex[BLOCK_WIDTH];
    __shared__ uint16_t smem_voxelOffset[BLOCK_WIDTH];
    decodeBlock(grid, firstLeafID, jumpMap, firstOffset,
                smem_leafIndex, smem_voxelOffset);
    const int tID = threadIdx.x;
    if (smem_leafIndex[tID] == VBM::UnusedLeafIndex) return;

    uint64_t st[27];
    VBM::computeBoxStencil<ValueOnIndex>(
        grid, smem_leafIndex[tID], smem_voxelOffset[tID], st);

    const uint64_t c = st[13];
    const float vc = vin[c];
    const float sum6 = readNbr(vin, st[22], vc, background)
                     + readNbr(vin, st[4],  vc, background)
                     + readNbr(vin, st[16], vc, background)
                     + readNbr(vin, st[10], vc, background)
                     + readNbr(vin, st[14], vc, background)
                     + readNbr(vin, st[12], vc, background);
    vout[c] = vc + (sum6 - 6.0f * vc) / 6.0f;
}

// One Godunov reinitialisation iteration: phi -= dt*S(phi)*(|grad phi| - 1).
extern "C" __global__
void godunov_step(const NanoGrid<ValueOnIndex>* grid,
                  const uint32_t* firstLeafID, const uint64_t* jumpMap,
                  uint64_t firstOffset, float dx, float dt, float background,
                  const float* vin, float* vout)
{
    __shared__ uint32_t smem_leafIndex[BLOCK_WIDTH];
    __shared__ uint16_t smem_voxelOffset[BLOCK_WIDTH];
    decodeBlock(grid, firstLeafID, jumpMap, firstOffset,
                smem_leafIndex, smem_voxelOffset);
    const int tID = threadIdx.x;
    if (smem_leafIndex[tID] == VBM::UnusedLeafIndex) return;

    uint64_t st[27];
    VBM::computeBoxStencil<ValueOnIndex>(
        grid, smem_leafIndex[tID], smem_voxelOffset[tID], st);

    const uint64_t c = st[13];
    const float vc = vin[c];
    const float xm = readNbr(vin, st[4],  vc, background);
    const float xp = readNbr(vin, st[22], vc, background);
    const float ym = readNbr(vin, st[10], vc, background);
    const float yp = readNbr(vin, st[16], vc, background);
    const float zm = readNbr(vin, st[12], vc, background);
    const float zp = readNbr(vin, st[14], vc, background);

    const float Dxm = (vc - xm) / dx, Dxp = (xp - vc) / dx;
    const float Dym = (vc - ym) / dx, Dyp = (yp - vc) / dx;
    const float Dzm = (vc - zm) / dx, Dzp = (zp - vc) / dx;

    const float s = vc / sqrtf(vc * vc + dx * dx);   // smoothed sign
    float gx, gy, gz;
    if (s > 0.0f) {
        gx = fmaxf(powf(fmaxf(Dxm, 0.0f), 2), powf(fminf(Dxp, 0.0f), 2));
        gy = fmaxf(powf(fmaxf(Dym, 0.0f), 2), powf(fminf(Dyp, 0.0f), 2));
        gz = fmaxf(powf(fmaxf(Dzm, 0.0f), 2), powf(fminf(Dzp, 0.0f), 2));
    } else {
        gx = fmaxf(powf(fminf(Dxm, 0.0f), 2), powf(fmaxf(Dxp, 0.0f), 2));
        gy = fmaxf(powf(fminf(Dym, 0.0f), 2), powf(fmaxf(Dyp, 0.0f), 2));
        gz = fmaxf(powf(fminf(Dzm, 0.0f), 2), powf(fmaxf(Dzp, 0.0f), 2));
    }
    const float grad = sqrtf(gx + gy + gz);
    vout[c] = vc - dt * s * (grad - 1.0f);
}

// Fill freshly-dilated (sentinel) voxels by SDF extrapolation from their
// nearest in-band face neighbour: phi = phi_nbr + sign(phi_nbr)*dx.
extern "C" __global__
void extrapolate(const NanoGrid<ValueOnIndex>* grid,
                 const uint32_t* firstLeafID, const uint64_t* jumpMap,
                 uint64_t firstOffset, float dx, const float* vin, float* vout)
{
    __shared__ uint32_t smem_leafIndex[BLOCK_WIDTH];
    __shared__ uint16_t smem_voxelOffset[BLOCK_WIDTH];
    decodeBlock(grid, firstLeafID, jumpMap, firstOffset,
                smem_leafIndex, smem_voxelOffset);
    const int tID = threadIdx.x;
    if (smem_leafIndex[tID] == VBM::UnusedLeafIndex) return;

    uint64_t st[27];
    VBM::computeBoxStencil<ValueOnIndex>(
        grid, smem_leafIndex[tID], smem_voxelOffset[tID], st);

    const uint64_t c = st[13];
    const float vc = vin[c];
    if (vc != SENTINEL) { vout[c] = vc; return; }      // already known
    const int faces[6] = {FACE_SPOKES};               // levelset_filter.FACES
    float best = SENTINEL;
    for (int f = 0; f < 6; f++) {
        const uint64_t ni = st[faces[f]];
        if (ni != 0) {                                 // active neighbour
            const float v = vin[ni];
            if (v != SENTINEL && fabsf(v) < fabsf(best)) best = v;
        }
    }
    vout[c] = (best != SENTINEL) ? best + copysignf(dx, best) : vc;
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


def _options(include):
    """nvcc options: the headers, and --extended-lambda, which the device
    lambdas VoxelBlockManager.cuh pulls in need."""
    return ("-I" + include, "-std=c++17", "--extended-lambda")


def _source():
    """KERNEL_SRC after a prelude that defines the constants shared with
    levelset_filter.py (a prelude rather than -D options, which nvcc splits at commas)."""
    return (f"#define LOG2_BLOCK_WIDTH {LOG2_BLOCK_WIDTH}\n"
            f"#define SENTINEL_VALUE {SENTINEL!r}f\n"
            f"#define FACE_SPOKES {', '.join(str(spoke) for spoke in lsf.FACES)}\n" + KERNEL_SRC)


def make_backend():
    if not (nanovdb.isCudaAvailable() and nanovdb.isGpuAvailable()):
        print("This backend requires a CUDA build of nanovdb and a GPU. Skipping.")
        return None
    try:
        import cupy as cp
    except ImportError:
        print("This backend requires CuPy (plus nvcc on PATH or $NVCC). Skipping.")
        return None
    include = _nanovdb_include()
    if include is None:
        return None
    return Backend(cp, _options(include))


class Backend:
    """Per-voxel stencils as fused cupy.RawModule CUDA kernels that decode the VBM
    and gather the 3x3x3 neighbourhood in-kernel (no dense gatherBoxStencil), so
    this backend keeps its own VBM bookkeeping in the `g` context."""

    NAME = "rawkernel"

    def __init__(self, cp, options):
        self.cp = cp
        self.tc = nanovdb.tools.cuda
        m = cp.RawModule(code=_source(), backend="nvcc", options=options)
        self.k_decode = m.get_function("decode_coords")
        self.k_laplacian = m.get_function("laplacian_step")
        self.k_godunov = m.get_function("godunov_step")
        self.k_extrapolate = m.get_function("extrapolate")

    def setup(self, handle):
        """Device OnIndex grid + VBM pointers; decode value-indexed coords once."""
        cp = self.cp
        grid = handle.deviceGrid(0)
        if grid is None:
            handle.deviceUpload()
            grid = handle.deviceGrid(0)
        vbm = self.tc.buildVoxelBlockManager(grid, log2BlockWidth=LOG2_BLOCK_WIDTH)
        n, bc = int(vbm.lastOffset()), int(vbm.blockCount())
        # The VBM's arrays as raw device pointers; the context keeps vbm alive.
        fid, jmp = vbm.firstLeafID().data(), vbm.jumpMap().data()
        coords = cp.zeros((n + 1, 3), dtype=cp.int32)
        self.k_decode((bc,), (BLOCK_WIDTH,),
                      (grid.data(), fid, jmp, cp.uint64(vbm.firstOffset()), coords))
        cp.cuda.runtime.deviceSynchronize()
        return dict(handle=handle, grid=grid, vbm=vbm, n=n, bc=bc,
                    fo=cp.uint64(vbm.firstOffset()),
                    fid=fid, jmp=jmp, gptr=grid.data(), coords=coords)

    def active_coords(self, g):
        return g["coords"]                            # decoded in setup()

    def _vbm(self, g):
        return (g["gptr"], g["fid"], g["jmp"], g["fo"])

    def laplacian(self, g, phi, half_width):
        cp = self.cp
        out = cp.empty_like(phi)
        self.k_laplacian((g["bc"],), (BLOCK_WIDTH,),
                         (*self._vbm(g), cp.float32(half_width), phi, out))
        out[0] = SENTINEL
        return out

    def godunov(self, g, phi, vx, half_width):
        cp = self.cp
        out = cp.empty_like(phi)
        self.k_godunov((g["bc"],), (BLOCK_WIDTH,),
                       (*self._vbm(g), cp.float32(vx), cp.float32(lsf.CFL * vx),
                        cp.float32(half_width), phi, out))
        out[0] = SENTINEL
        return out

    def extrapolate(self, g, phi, vx):
        cp = self.cp
        out = cp.empty_like(phi)
        self.k_extrapolate((g["bc"],), (BLOCK_WIDTH,),
                           (*self._vbm(g), cp.float32(vx), phi, out))
        out[0] = SENTINEL
        return out


if __name__ == "__main__":
    backend = make_backend()
    if backend is not None:
        lsf.stencil_demo(backend)
