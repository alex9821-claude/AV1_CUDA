# Lessons from reference projects

Notes from reading two projects (Dec 2026). They are inspiration and cross-checks, not dependencies; any code
derived from them is attributed in `NOTICE`.

## svt-av1-gpu-me (SVT-AV1 fork with CUDA motion estimation) — https://github.com/DatPat/svt-av1-gpu-me

The closest prior art for this project's GPU side. What it does and what we take from it:

| Idea in the fork | Status here |
|---|---|
| **Quality over speed.** Open-loop ME is only ~4-13% of encoder CPU time, so the GPU's value on cards with no AV1 hardware encoder is a much wider, exhaustive search (+/-96 hierarchical plus dual full-pel windows, including a zero-MV window), which gave ~20% smaller files at equal speed. | Direction for the GPU backend: widen the search, do not chase speed alone. |
| **Open-loop ME: source vs source.** References are the original pictures, so ME depends on no reconstruction and the GPU can run ahead of the CPU coding loop (lookahead, pipelining, prefetch). | **Adopted (ME v2).** Our v1 searched against the previous *reconstruction*, which serialised GPU and CPU. |
| **One fused kernel per 64x64 returning best SAD+MV for all 85 sub-blocks** (1x64, 4x32, 16x16, 64x8x8), so partition decisions get every block size from one pass. | **Adopted (ME v2):** 8/16/32/64 hierarchy via per-candidate SAD aggregation. |
| 3-level pyramid (HME L0 full search at 1/16 area, L1 refine, full-pel refine); byte-packed `__vsadu4` SADs; shared-memory tiles; warp-synchronous aggregation. | Pyramid and SIMD SADs not yet implemented (see backlog). |
| GPU frame pool keyed by picture number, per-picture result cache, pinned host staging, prefetch worker threads on independent CUDA streams, lock-free result handles. | Frames now stay resident between calls (previous source reused as reference). Streams/prefetch: backlog. |
| **SAD-gated partition pruning:** only strengthen depth pruning on superblocks where a single 64x64 MV already matches the sum of the best 8x8 MVs within 5%; the ungated version hurt. | Our large-block decision is already exact (quantize-to-zero test); the SAD tree gives it a better MV per block size and a cheap pre-filter. |
| Reuse ME for temporal filtering (alt-ref denoising). | Backlog (needs multi-reference / hidden frames). |
| Caveats: 8-bit only, no resize, struct-layout pitfalls when a build flag changes a shared struct. | Same limits; we avoid the layout pitfall by checking ABI sizes (`av1c_abi_size`). |

## rav1e — https://github.com/xiph/rav1e

A compact Rust encoder whose modules map one-to-one onto the spec, making it a good cross-reference.

* **Deblocking (`deblock.rs`)**: used to cross-check our implementation (levels, edge/size selection, the 4/6/8/14-tap kernels). Done.
* **CDEF (`cdef.rs`) and loop restoration (`lrf.rs`)**: CDEF is done and was cross-checked against `cdef.rs`; loop restoration (Wiener) is done and was cross-checked against `lrf.rs`; the self-guided filter is next. Both pick
  strengths per frame by SSE against the source, exactly the approach used for our deblock levels.
* **Speed presets (`SpeedSettings`)**: bundles multi-reference, segmentation level, CDEF/LRF on/off, scene-detection mode, RDO lookahead depth,
  partition range, TX options (reduced tx set, tx-domain distortion/rate, RDO tx decision, inter tx split) and motion options (SATD sub-pel,
  include near MVs, full-search ME). We should expose presets rather than loose knobs once there are enough tools to trade.
* **Rate control (`rate.rs`)**: two-pass, reservoir with a frame-delay window, max-fullness respect; frame-type quantizer offsets. Our controller
  is single-pass ABR; two-pass and VBV are backlog items.
* **Segmentation (`segmentation.rs`) / activity masking (`activity.rs`)**: perceptual adaptive quantization.
* **Tiling (`tiling/`)**: multi-tile encoding for threading and for bounding per-tile contexts; also the route to GPU wavefront/parallel recon.
* **Lookahead and scene change (`api/lookahead.rs`)**: needed for GOP placement, key-frame insertion and rate-control.
* **Stream-level use cases we do not cover yet**: 10/12-bit, 4:2:2/4:4:4/monochrome, colour description and HDR metadata, film grain
  / photon-noise synthesis, still pictures (reduced header), full-range video, switch frames and error-resilient streams, odd dimensions
  (supported), dynamic resolution.

## Backlog derived from the above (priority order)

1. **ME v2 (done, GPU run pending):** open-loop source-vs-source, 8/16/32/64 SAD hierarchy, device-resident reference. Next: HME pyramid and wider
   search, `__vsadu4`/shared-memory tuning, multi-reference in one launch, multi-stream prefetch.
2. **Self-guided restoration / switchable** (Wiener done), per-64x64 CDEF strength indices; port deblock/CDEF/LR analysis to the GPU (data parallel); per-64x64 CDEF strength indices.
3. Coded blocks and transforms above 8x8; directional intra with edge filtering; intra blocks in inter frames.
4. Multi-reference and bidirectional prediction with hidden (alt-ref) frames, temporal filtering using ME results.
5. Presets, segmentation/AQ, scene-change and lookahead, two-pass and VBV rate control.
6. Multi-tile and threading; 10-bit; non-4:2:0; colour/HDR signalling; film grain.
