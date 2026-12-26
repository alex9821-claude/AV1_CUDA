# Architecture notes

## Per-frame flow (`av1c_encode_frame`)

1. **Frame type**: first frame (or every `keyint`) is a key frame, otherwise an inter frame whose only reference
   (`LAST`, slot 0) is the previous reconstruction.
2. **Motion search**: every source frame is pushed to the backend (`me_push`); for inter frames `me_run` searches it against the previously
   pushed *source* (open-loop, so it needs no reconstruction and can run ahead of the coding loop) and returns the best full-pel MV and SAD
   for every 8/16/32/64 block. This is the stage that runs on the GPU when `use_cuda` is set; the reference picture stays resident on the device.
3. **Tile coding** (`tile_encode`): one tile, 64x64 superblocks. In inter frames each 16/32/64 node first tries a single
   residual-free block (`decide_large`); otherwise it splits down to 8x8. For each 8x8 block, in coding order:
   predict (intra DC or motion compensated) -> residual -> forward DCT (float) -> quantize -> **bit-exact integer
   inverse** -> reconstruct, and write all syntax elements through the range coder. Reconstruction feeds the next
   block's prediction, which is why this loop is sequential.
3b. **Deblocking** (`deblock.c`): after the tile is coded, per-plane filter levels are searched against the source and the filter is applied
   in place to the reconstruction. Intra prediction inside the frame used the unfiltered pixels; the filtered frame becomes the reference.
3c. **CDEF** (`cdef.c`): on the deblocked frame, per-8x8 direction/variance, then one strength set per frame is searched against the source and
   the filter applied. Neighbouring pixels are read from the deblocked (unfiltered-by-CDEF) frame, so filtering needs separate in/out buffers.
3d. **Loop restoration** (`lr.c`): from the CDEF output and the saved deblocked frame, a least-squares Wiener filter per plane is fitted, run
   over the plane, and kept per unit where it reduces error by more than its rate. Because the unit flags and coefficients are coded at the START of
   each superblock but depend on the finished frame, `tile_begin` records the tile's symbols in a log and `tile_finish` range-codes it,
   inserting the restoration syntax at the superblock markers.
4. **Packaging** (`obu.c`): temporal delimiter, sequence header on key frames, one OBU_FRAME with header + tile data.
5. **Reference update**: the reconstruction is copied to the reference buffer.

## The mirror principle

An AV1 decoder is the specification. Everything the encoder writes must be paired with an encoder-side
computation that yields **the same pixels the decoder will produce**, otherwise predictions drift and the
decoder desynchronises. Concretely:

* The forward transform may be floating point (the decoder never sees it) but the inverse used for
  reconstruction is `invtx.c`, a bit-exact integer port.
* Every context derivation (partition, skip, is_inter, reference, MV mode, coefficients) must match the spec
  exactly. They are ported from SVT-AV1 (see `NOTICE`) and validated by decoding with dav1d.
* Motion compensation clamps reference coordinates to the *true* frame size, not the 8-aligned padded size.

## Invariants the current code relies on

* All motion vectors are even (1/4 pel) because `allow_high_precision_mv = 0`; this makes precision-lowering a no-op.
* Inter frames use `error_resilient_mode = 1`: CDFs reset to defaults every frame, no state carried between frames.
* Every inter block uses reference `LAST`. This is why the "extra search" step of the MV candidate list is omitted;
  it must be implemented before intra blocks or additional references appear in inter frames.
* Each coded block (8x8 or 16x16) carries one square luma transform and two half-size chroma transforms (DCT_DCT only; chroma
  transform type is implied, luma's is signalled). The block `skip` flag is set only if all three planes quantize to zero.
* Intra chroma uses `UV_DC_PRED` (no CfL); inter chroma is motion compensated from the reference chroma planes.
* Frame dimensions need not be multiples of 8, but the coded area is padded to 8; the encoder replicates edge
  pixels of the source into the padding.

## Adding a coding tool (checklist)

1. Read the spec section and the corresponding SVT-AV1 code (`Source/Lib/Codec/`).
2. Add the syntax *and* its encoder-side reconstruction in the same change.
3. If it needs default CDFs or constant tables, add them to `tools/gen_cdf_tables.py` rather than typing numbers.
4. Extend `tests/stress_dav1d.py` if the tool introduces a new mode, and make a debug switch that forces the
   tool to be used often (like `--random-mv`) so rare syntax paths are exercised.
5. `ctest` must pass, including under `-DAV1C_SANITIZE=ON`. Commit with a message saying what was verified.

## GPU/CPU split and what comes next

The closed prediction loop is sequential inside a tile, so the GPU is used for *open-loop* work that reads only
source (and previous reconstruction) pixels: motion search today; candidate intra modes, SATD costs, lookahead
and scene-cut detection next. Closed-loop reconstruction can move to the GPU as a wavefront (blocks on the same
anti-diagonal are independent) or per tile once multi-tile is supported. Inter frames parallelise best because
prediction reads reference frames rather than neighbouring reconstruction.

`kernel_backend` (`src/kernels.h`) is the seam: each GPU stage has a CPU twin in `kernels_ref.c`, and
`tests/test_kernels.c` requires them to agree exactly.
