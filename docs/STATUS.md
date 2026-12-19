# av1cuda status tracker

## INFRASTRUCTURE (done)
- Linux build: CMake project with install rules, relocatable pkg-config file, `scripts/build.sh`, sanitizer option.
- Local git repository with per-topic commits; CI workflow (`.github/workflows/ci.yml`) ready for when it is pushed.
- README, `docs/ARCHITECTURE.md`, `docs/GPU_TESTING.md`, `NOTICE`/`LICENSE`/`PATENTS.md`.
- Test gates: unit tests, dav1d bit-exact matrix (also run under ASan+UBSan), compile-only CUDA CI job, `scripts/gpu_selftest.sh`.

Gate for everything marked VERIFIED: `python3 tests/stress_dav1d.py` (216 configs: 6 sizes x 3 contents x 4 q
x {motion search, random MVs, periodic keyframes}, 5 frames each) must report all configs bit-exact against
dav1d, i.e. dav1d's output == the encoder's own reconstruction. Run it after every change.

## VERIFIED (bit-exact vs dav1d)
- Headers (sequence, key and inter frame), OBU framing, IVF output.
- Range coder + CDF adaptation, default CDFs (generated from SVT-AV1), partition tree incl. frame-edge cases.
- Luma: 8x8 DC_PRED intra, 8x8 DCT_DCT, coefficient coding up to the Golomb escape, integer inverse transform.
- Inter (single reference LAST, error-resilient frames): MV candidate stack + mode contexts, NEWMV/NEARESTMV/GLOBALMV,
  MV coding, sub-pel luma MC (8-tap, quarter-pel via random MVs), off-frame references, inter tx type, skip.
- Motion search through the backend interface, CPU implementation. Real motion: 64% smaller than all-intra.
- C API + CLI + Python wrapper (struct sizes checked at import via `av1c_abi_size`).

## WRITTEN BUT NEVER RUN (no GPU/nvcc in the dev sandbox)
- `src/kernels.cu`: motion-search kernel (`k_me_sad16`, used when `use_cuda=1`) and an 8x8 DCT/quant kernel
  (not on the encode path yet). Only syntax-checked (as C++ against stub CUDA declarations). Procedure:
  `scripts/gpu_selftest.sh` (see docs/GPU_TESTING.md). Search range must stay <= 127 (packed sort key).
- Pascal-specific: nothing assumed beyond `__syncthreads`; profile occupancy/shared-memory use on a real GTX 10xx.

## NOT IMPLEMENTED YET (rough priority)
1. Chroma residual: chroma is predicted only (intra: flat DC; inter: MC of the reference chroma). Real colour video
   decodes with poor chroma. Needs 4x4 chroma transform/coef coding (intra DC pred + inter residual).
   NOTE: chroma MC (4-tap, odd phases) is implemented but only exercised on flat chroma, so it is UNVERIFIED
   until chroma coding lands; add a chroma comparison to `tests/cmp_dav1d.py` at the same time.
2. Block sizes 16/32/64 (skip-only first: cheap, big win on static areas), other transform sizes/types.
3. Intra modes beyond DC (directional, smooth, Paeth, CfL, palette) and intra blocks inside inter frames
   (then re-check the MV-stack "extra search", which is skipped today because every candidate is LAST).
4. Inter tools: sub-pel motion search, NEARMV/drl>0, multiple references, bidirectional/compound, order hints,
   temporal MVs, OBMC/warped motion, switchable interp filters.
5. In-loop filters: deblocking, CDEF, loop restoration (all disabled; frame header says so).
6. RDO/mode decision, rate control, lookahead, scene-cut; multi-tile and threading.
7. GPU residency: keep source/recon frames on the device; GPU wavefront recon; move analysis (SATD, mode costs) to CUDA.
8. FFmpeg encoder (`libavcodec`), CUDA-frame input (AV_PIX_FMT_CUDA); Python: device-pointer input, 10-bit.

## Known limitations / assumptions
- 8-bit 4:2:0, even MVs only (allow_high_precision_mv = 0), error-resilient inter frames (no CDF carry-over between frames).
- Frame width/height >= 16. qindex 1..255 (lossless not supported).
- Float forward DCT (encoder-side only); the inverse is the bit-exact integer one.
