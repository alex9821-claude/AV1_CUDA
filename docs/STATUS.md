# av1cuda status tracker

## INFRASTRUCTURE (done)
- Linux build: CMake project with install rules, relocatable pkg-config file, `scripts/build.sh`, sanitizer option.
- Local git repository with per-topic commits; CI workflow (`.github/workflows/ci.yml`) ready for when it is pushed.
- README, `docs/ARCHITECTURE.md`, `docs/GPU_TESTING.md`, `NOTICE`/`LICENSE`/`PATENTS.md`.
- Test gates: unit tests, dav1d bit-exact matrix (also run under ASan+UBSan), compile-only CUDA CI job, `scripts/gpu_selftest.sh`.

Gate for everything marked VERIFIED: `python3 tests/stress_dav1d.py` (600 configs: 6 sizes x 5 contents x 4 q
x {motion search, random MVs, periodic keyframes}, 5 frames each) must report all configs bit-exact against
dav1d, i.e. dav1d's output == the encoder's own reconstruction. Run it after every change.

## VERIFIED (bit-exact vs dav1d)
- Headers (sequence, key and inter frame), OBU framing, IVF output.
- Range coder + CDF adaptation, default CDFs (generated from SVT-AV1), partition tree incl. frame-edge cases.
- Intra luma modes DC, V, H, SMOOTH, SMOOTH_V, SMOOTH_H, PAETH (V/H at angle delta 0, so no edge filtering), chosen by Hadamard SATD +
  actual adaptive-CDF signalling cost (lambda = 1.0*ac_q, tuned with scripts/bdrate.py: -11% on edge content, -3% on sub-pel, ~0% on smooth/static).
- Luma 8x8 and chroma 4x4: DC_PRED chroma, DCT_DCT, DCT_DCT, coefficient coding up to the Golomb escape, integer inverse transform (idct4/idct8).
- Inter (single reference LAST, error-resilient frames): MV candidate stack + mode contexts, NEWMV/NEARESTMV/GLOBALMV,
  MV coding, sub-pel MC (luma 8-tap quarter-pel; chroma 4-tap at 1/8-pel positions, forced by the half-pel chroma motion in the test clips), off-frame references, inter tx type, skip.
- Coded 32x32 blocks, intra and inter (32-point integer inverse DCT ported mechanically from SVT and unit-tested against float; dequantization
  shift >>1 and Dequant clip; 1024-entry scan; 11-symbol EOB CDF and 32x32 context offsets from the table generator; 2-type inter transform set,
  intra DCT-only so no tx type is coded; 16x16 chroma transforms; 32-sample smooth weights): chosen where one 32x32 transform is estimated cheaper
  than four 16x16 ones (inter: only where the four 16x16 vectors agree; intra bias 0.7 tuned: 0.8 regressed the edges key frames +4%). BD-rate vs
  16x16-max coding: inter static -21.2%, sub-pel -22.7%, smooth -9.5%, edges -8.3%; key frames static -30.9%, sub-pel -24.2%, smooth -12.5%, edges -0.7%.
- Intra 16x16 blocks (same predictors at 16x16 incl. 16-sample smooth weights, chroma DC at 8x8, 16x16 transform): chosen when one 16x16 transform of
  the 16x16 prediction is estimated cheaper than four 8x8 transforms (x0.8 bias towards 8x8, tuned: 1.0 regressed the edges clip +5%). Key-frame BD-rate
  vs 8x8-only intra: static -36.9%, sub-pel -30.8%, smooth -17.8%, edges -0.4%.
- Coded 16x16 inter blocks (one MV, 16x16 luma DCT, 8x8 chroma DCT; tx-type sets DTT9_IDTX_1DDCT/DTT4_IDTX, 9-symbol EOB CDF, 16-point integer
  inverse DCT unit-tested against float): chosen where the four 8x8 motion vectors agree and the estimated residual bits of one transform beat four
  (plus overhead). Random-MV mode forces them at random. BD-rate vs 8x8-only coding: smooth -13.7%, edges -1.8%, sub-pel -1.5%, static -0.4%.
- Large inter blocks (16x16, 32x32, 64x64, no residual): chosen only when one MV predicts the block so well that all its 8x8/4x4
  transform blocks quantize to zero. MV stack exercised at all sizes (random-MV mode forces them). ~48% smaller on static-background content.
- NEARMV and NEWMV with DRL predictor selection (stack entries 0..3), MV classification/rate estimate, quarter-pel refinement
  (1/2 then 1/4 pel, 8 neighbours) around the best candidate: 21% smaller on sub-pixel motion at higher PSNR. Random-MV mode picks arbitrary
  stack entries/predictors so the DRL syntax is exercised.
- ME v2 (open-loop, hierarchical): source-vs-source search through `me_push`/`me_run`; one pass yields best full-pel MV+SAD for every 8/16/32/64
  block (per-candidate SAD aggregation). CPU reference checked against brute force at all levels; encoder uses the 8x8 and 16x16 vectors as candidates
  for coded blocks and the matching level for 16/32/64 skip blocks. BD-rate vs the old closed-loop 16x16 search: busy clip -16%, static/smooth ~0%,
  sub-pel +2%; CPU search 2x faster. Previous source stays resident in the backend (one upload per frame).
- Motion search through the backend interface, CPU implementation. Real motion: 64% smaller than all-intra.
- FFmpeg encoder `libav1cuda` (patch in ffmpeg/, scripts/test_ffmpeg.sh): packets byte-identical to the CLI, dav1d-exact decode of IVF/MP4/MKV,
  av1C extradata, -g semantics, odd sizes, scale filter in front. CPU backend only.
- Deblocking filter (4/6/8/14-tap, edge/size rules, chroma 6-tap): per-frame level search per plane against the source, applied in place before
  the frame becomes a reference; luma-off disables chroma as the syntax requires. dav1d bit-exact incl. 64x64 blocks. BD-rate vs off: -19..-25% on
  smooth/static/sub-pel clips, -2% on the busy edges clip (synthetic content). Each pass is data parallel (GPU port is a backlog item).
- CDEF: one strength set per frame (cdef_bits = 0, so block syntax is unchanged): direction/variance search per 8x8, adjusted primary strength, secondary
  taps, filter-region availability by the padded mi grid, skip rule (all four mi skipped). Greedy per-frame strength search (primary then secondary,
  luma then chroma) against the source on a sample of 64x64 blocks; damping = 3 + (q>>6). dav1d bit-exact on 600 configs incl. odd sizes.
  BD-rate vs deblocking only: -9.4% static, -6.0% smooth, -5.0% sub-pel, -23.6% edges (synthetic). ~12 ms/frame at 320x192 on the CPU;
  per-8x8 filtering is data parallel (GPU port is a backlog item), as is a per-64x64 strength index (cdef_bits > 0).
- Loop restoration, Wiener filter (spec 7.17): per-plane frame type WIENER with per-64x64..256x256 unit on/off flags (`use_wiener`) and
  reference-relative sub-exponential coefficient coding; 7-tap separable symmetric filter, intermediate clamp and 3/11-bit rounding, 64-row
  stripes offset by 8 rows (rows beyond a stripe edge come from the DEBLOCKED, pre-CDEF frame, max 2 rows away), unit grid offset by 8 luma rows
  with the last unit absorbing the remainder, chroma unit-size shift. Encoder: least-squares separable coefficient estimate per plane, real
  integer filter run over the plane, per-unit decision by SSE gain against a ~14-bit rate term. Needs the syntax at superblock starts, which
  depends on the finished frame: solved by the symbol log (tile_begin / tile_finish). dav1d bit-exact on 600 configs (random mode cycles all
  unit sizes and the chroma shift). BD-rate vs without: smooth -10.1% inter / -5.9% key, sub-pel -4.9% / -3.5%, static +0.1%, edges -0.2%.
- Dead-zone quantizer: zero/one decision at 0.75 (offset 0.25), higher levels round at 0.48 (was a flat 0.42). Swept with scripts/bdrate.py; a single
  wider offset helped smooth content but hurt the busy clip, the split removes most of that. Inter: static -5.0%, smooth -7.9%, sub-pel -8.2%, edges +0.7%;
  key frames: -1.9% / -7.6% / -3.4% / +1.7%. (Real RDOQ with actual rate estimates is a backlog item.)
- Motion decision lambda acq/16 (was acq/8): inter static -2.6%, sub-pel -3.8%, no regression. Key-frame quantizer offsets in fixed-q mode were tried and
  gave no consistent gain on short GOPs, so they are not implemented (rate-control mode already codes key frames 6 steps finer).
- Rate control (average bitrate): per-frame quantizer from inter-frame bit feedback with GOP budgeting and a 30-frame drift repayment; key frames at
  q-6. Within ~2% of target on smooth/sub-pel/static clips at 150-1000 kbps (320x192), <=10% worst reachable case; unreachable targets (noise floor,
  q at its limit) saturate instead of oscillating. Decode stays bit-exact with the changing quantizer. Also via FFmpeg `-b:v`.
- C API + CLI + Python wrapper (struct sizes checked at import via `av1c_abi_size`).

## GPU
- `src/kernels.cu` hierarchical ME (`k_pad`, `k_me_hier`): `scripts/gpu_selftest.sh` PASSED on a real GPU (CUDA vs CPU identical at every block size and tie
  case, CPU/CUDA encodes byte-identical, dav1d bit-exact with `--cuda`). Stage 3 (600 configs) was slow because each config started a process and so a
  CUDA context; it now runs in-process and the self-test prints the start-up cost and per-stage times.
- NOT yet run on a GPU: the FFmpeg `-cuda 1` leg (`AV1C_FFMPEG_CUDA=1 scripts/test_ffmpeg.sh`), and anything after the ME rewrite is CPU-side (loop filters,
  larger blocks) and unaffected by the GPU path.
- Untuned: one thread per 8x8 block with global-memory loads; next steps are shared-memory tiles, byte-packed SADs, an HME pyramid and multi-reference
  (see docs/REFERENCES.md). The 8x8 DCT/quant kernel exists for the kernel test only. Search range must stay <= 127 (packed sort key).

## NOT IMPLEMENTED YET (rough priority)
1. Coded 64x64 blocks (64-point transform, only 32x32 coefficients coded) and rectangular blocks/transforms, ADST/identity transform types, tx-size selection/splitting inside a block.
2. Directional intra modes (with edge filter/upsampling, angle deltas), chroma modes beyond DC, CfL, palette, and intra blocks inside inter frames (the block syntax,
   y-mode CDFs by block-size group and the MV-stack 'extra search' are needed first)
   (then re-check the MV-stack "extra search", which is skipped today because every candidate is LAST).
3. Inter tools: multiple references, bidirectional/compound, order hints,
   temporal MVs, OBMC/warped motion, switchable interp filters.
4. Self-guided restoration (SGRPROJ) and switchable restoration; per-64x64 CDEF strength indices. Deblocking, CDEF and Wiener restoration are done.
5. Full RDO (current decisions are SATD/SAD heuristics), lookahead and scene-cut, CRF and two-pass modes, VBV constraints; multi-tile and threading.
6. GPU residency: keep source/recon frames on the device; GPU wavefront recon; move analysis (SATD, mode costs) to CUDA.
7. CUDA-frame input to the FFmpeg encoder (AV_PIX_FMT_CUDA); Python: device-pointer input, 10-bit; upstreaming the FFmpeg patch.

## Known limitations / assumptions
- 8-bit 4:2:0, even MVs only (allow_high_precision_mv = 0), error-resilient inter frames (no CDF carry-over between frames).
- Chroma: DC prediction only (no CfL), 4x4 DCT only.
- Large (16/32/64) blocks only use zero/nearest/ME vectors and no residual; sub-pel refinement is CPU-side.
- Frame width/height >= 16. qindex 1..255 (lossless not supported).
- Float forward DCT (encoder-side only); the inverse is the bit-exact integer one.
