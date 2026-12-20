# Roadmap and SVT-AV1 reference map

The live verified / untested / missing tracker is `docs/STATUS.md`; this file maps each stage to the
SVT-AV1 sources to read (paths under `Source/Lib/Codec/`) and what "done" means for it.

Reference encoder: SVT-AV1 (BSD-3-Clause-Clear + AOM patent license). If you copy code
(CDF tables, transforms), keep its license header and attribution. Conformance oracle: dav1d / aomdec.
Paths below are under `SVT-AV1/Source/Lib/Codec/`.

| Stage | Work | GPU / CPU | SVT-AV1 reference | Done when |
|---|---|---|---|---|
| 0 | C API, CLI, Y4M in, CPU+CUDA backend switch, OBU headers | CPU | `Source/App/`, `packetization_process.c` | **done**, headers accepted by dav1d |
| 1 | Intra frame: transform, quant, recon | CPU closed loop (GPU kernels written, untested) | `transforms.c`, `inv_transforms.c` | **done for luma 8x8 DC_PRED**: integer inverse DCT is bit-exact. Still needed: 4x4/16x16/32x32/64x64, ADST/identity, all intra modes (directional, smooth, Paeth, CfL, palette), RDO |
| 2 | Entropy coder, default CDFs, frame/tile OBUs, `.ivf` writer | CPU | `entropy_coding.c`, `bitstream_unit.c`, `md_rate_estimation.c` | **done for the current tool set**: dav1d output equals encoder recon bit-for-bit on 90/90 stress configs (5 sizes x 3 contents x 6 q), CDF adaptation on. Still needed: chroma coefficients (chroma is predicted-only, so non-gray video decodes with flat chroma), tiles, multi-tile threading |
| 3 | Inter: GPU hierarchical ME, subpel, ref buffers, MV coding | GPU ME (CUDA path untested) + CPU | `motion_estimation.c`, `enc_inter_prediction.c`, `adaptive_mv_pred.c` | **done for single-reference 8x8 blocks, full-pel search**: dav1d bit-exact on 360 stress configs. See docs/STATUS.md for what remains (sub-pel search, larger blocks, multi-ref, chroma residual) |
| 4 | Deblock, CDEF, loop restoration | GPU | `deblocking_filter.c`, `enc_cdef.c`, `restoration_pick.c` | recon matches decoder with filters on |
| 5 | Rate control, lookahead, scene cut | GPU analysis + CPU | `rc_process.c`, `pic_decision_*` | hits target bitrate within a few % |

## Delivery layers
1. CLI: `tools/av1cuda_cli.c`, done as far as stage 1.
2. FFmpeg: `libavcodec/av1cuda.c` wrapping `av1c_*`, after stage 2 gives packets. Needs an `AV_PIX_FMT_CUDA` path so NVDEC frames stay on-GPU.
3. Python: `python/av1cuda.py` (ctypes, host arrays); add device-pointer input once the API takes GPU frames.

## Rules to keep it testable
- Every GPU kernel has a CPU twin in `kernels_ref.c`; `tests/test_kernels.c` diffs them.
- Encoder recon must equal decoder output. If it drifts, fix it before adding tools.
- Gate each stage on a dav1d decode of the output, not on PSNR alone.

## Status and findings (stage 2)
- Verification: `tests/stress_dav1d.py` encodes a matrix of configs and checks that dav1d (via PyAV) decodes
  exactly what the encoder reconstructed. Run it after every change; it is the real gate.
- Adaptation on: streams ~30-40% smaller than with fixed default CDFs.
- **GPU design constraint found here:** intra prediction depends on reconstructed neighbours, so closed-loop
  recon is sequential within a tile. The GPU-friendly split is (a) open-loop analysis on the GPU
  (candidate intra modes, SATD costs, lookahead, later motion search, which only read source pixels),
  and (b) closed-loop transform/quant/recon on the CPU, or on the GPU as a wavefront across 8x8/16x16
  blocks (anti-diagonals are independent) once multiple tiles/frames give enough parallel work.
  Inter frames are friendlier: prediction reads *reference* frames, so recon parallelises well.
- Float forward DCT is fine (encoder-only). Only the inverse must be bit-exact; that is `src/invtx.c`.

## Target hardware
Primary reference is Pascal (GTX 10-series, sm_61), which has no hardware AV1 encode and no tensor cores,
so everything here uses plain CUDA cores and `__syncthreads` only (no warp-level independent-scheduling
assumptions). Newer consumer GPUs (Turing/Ampere/Ada) are built via extra `CMAKE_CUDA_ARCHITECTURES`.
Pascal needs a CUDA 12.x-or-older toolkit as far as I know; confirm for your toolkit version.

See `docs/STATUS.md` for the live verified / untested / not-implemented tracker.
