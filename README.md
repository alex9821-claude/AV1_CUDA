# av1cuda

An AV1 encoder built around a CUDA-accelerated analysis stage. A small C library does the work; a
command-line tool, a Python wrapper, and (planned) an FFmpeg encoder sit on top of it.

The design goal is a **hybrid** encoder: the parts of AV1 that are naturally parallel run on the GPU
(starting with motion estimation), while the inherently serial parts (the arithmetic coder and the
closed prediction loop) stay on the CPU. The first hardware target is **NVIDIA Pascal (GTX 10-series, sm_61)**,
which has no hardware AV1 encoder, and newer consumer GPUs.

> **Status: early but verified.** The bitstreams are real AV1: every stream this encoder produces is
> checked to decode in [dav1d](https://code.videolan.org/videolan/dav1d) to *exactly* the picture the encoder
> reconstructed, across a 600-configuration stress matrix. Coverage of AV1's toolset is still narrow, so
> compression efficiency is far from production encoders. See [`docs/STATUS.md`](docs/STATUS.md).

## What works today

| Area | State |
|---|---|
| Bitstream (sequence/frame headers, OBUs, range coder, CDF adaptation, IVF output) | verified vs dav1d |
| Intra frames: luma DC/V/H/Paeth/Smooth(3) prediction (8x8, 16x16 and 32x32 blocks) chosen by SATD + true signalling cost, chroma DC | verified |
| Inter frames: single reference, 8x8, 16x16 and 32x32 coded blocks plus 16/32/64 skip blocks, NEWMV/NEARESTMV/NEARMV/GLOBALMV, quarter-pel luma and 1/8-pel chroma MC, full-pel GPU/CPU search + CPU quarter-pel refinement, NEARMV/DRL | verified |
| Motion search on the GPU (CUDA), open-loop hierarchical 8/16/32/64 | verified on a real GPU: CUDA output identical to the CPU, stream bit-exact in dav1d ([`docs/GPU_TESTING.md`](docs/GPU_TESTING.md)); kernel not yet tuned |
| FFmpeg encoder (`libav1cuda`, IVF/MP4/MKV) | verified on the CPU backend; CUDA path untested |
| Deblocking filter (levels searched per plane/frame against the source) | verified; -19% to -25% bits at equal PSNR on smooth/static/sub-pel clips |
| CDEF (direction search, primary/secondary strengths searched per frame) | verified; a further -5% to -24% bits at equal PSNR on top of deblocking |
| Loop restoration (Wiener, per-unit on/off, stripe-aware) | verified; -10% (smooth) / -5% (sub-pel) on top of CDEF, ~0 on static/edges |
| Average-bitrate rate control (`--bitrate`, `-b:v`) | verified: within ~2% on smooth/sub-pel/static content, ~10% worst reachable case |
| Directional intra, coded 64x64 blocks and rectangular blocks, self-guided restoration, multi-reference | not implemented |

On a clip with global motion, inter coding is ~64% smaller than all-intra at slightly higher PSNR.
Chroma is coded (4x4 transforms per 8x8 luma block) and checked against dav1d in all three planes.

## Build (Linux)

Requirements: a C11 compiler, CMake >= 3.18. Optional: CUDA toolkit (for the GPU backend),
Python 3 with `av` and `numpy` (for the dav1d bit-exact test).

```sh
scripts/build.sh --no-cuda          # CPU only: configure, build, run all tests
scripts/build.sh                    # also builds the CUDA backend if nvcc is found
scripts/build.sh --install ~/.local # ... and installs library, CLI, header, pkg-config file
```

or by hand:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

CMake options: `AV1C_WITH_CUDA` (default ON, falls back to CPU if no CUDA compiler),
`AV1C_BUILD_TESTS`, `AV1C_SANITIZE` (ASan+UBSan), and `-DCMAKE_CUDA_ARCHITECTURES=...`
(default `61;75;86;89` = Pascal, Turing, Ampere, Ada). CUDA 13 dropped Pascal, so use CUDA 12.x for GTX 10-series.

## Usage

### Command line

```sh
build/av1cuda in.y4m -q 100 -o out.ivf             # 8-bit 4:2:0 Y4M in, IVF out
build/av1cuda in.y4m -q 100 --cuda --range 32 -o out.ivf
```

| option | meaning |
|---|---|
| `-q N` | quantizer index 1..255 (AV1 `base_q_idx`; lower = better quality) |
| `--cuda` | use the CUDA backend for motion search (falls back to CPU if unavailable) |
| `--range N` | motion search range in pixels, default 16, max 127 |
| `--keyint N` | key frame every N frames (0 = only the first) |
| `--no-deblock` | turn the deblocking filter off (on by default; levels are searched per frame) |
| `--no-cdef` | turn CDEF off (on by default; one strength set is searched per frame) |
| `--no-lr` | turn loop restoration (Wiener) off (on by default; per-unit decisions) |
| `--bitrate KBPS` | average-bitrate mode: the quantizer is adapted per frame to hit the target (`-q` is the starting point) |
| `-o file.ivf` | write an IVF file |
| `--recon file.yuv` | dump the encoder's reconstruction (used by the tests) |
| `--random-mv` | test mode: random motion vectors, to exercise the inter syntax |

The CLI prints per-frame size, PSNR, timing and (for inter frames) the block-mode mix.
Play or decode the result with any AV1 decoder, e.g. `ffplay out.ivf` or `dav1d -i out.ivf -o out.y4m`.

### C library

```c
#include <av1cuda.h>

av1c_config cfg = { .width = 1280, .height = 720, .fps_num = 30, .fps_den = 1,
                    .qindex = 100, .use_cuda = 1, .keyint = 60, .me_range = 32,
                    .bitrate = 4000000 /* optional: 4 Mbit/s average; 0 = fixed quantizer */ };
av1c_encoder *enc = av1c_create(&cfg);

av1c_frame f = { .plane = { y, u, v }, .stride = { 1280, 640, 640 } };   // 8-bit 4:2:0
av1c_stats st;
if (av1c_encode_frame(enc, &f, &st) == AV1C_OK) {
    uint8_t *pkt; size_t n;
    av1c_receive_packet(enc, &pkt, &n);       // one temporal unit of OBUs (IVF payload)
    fwrite(pkt, 1, n, out);  av1c_free(pkt);
}
av1c_destroy(enc);
```

Link with `pkg-config --cflags --libs av1cuda`. Each packet is a complete temporal unit (key frames
carry the sequence header).

### Python

```python
import numpy as np, av1cuda            # needs libav1cuda on LD_LIBRARY_PATH or AV1CUDA_LIB=/path/libav1cuda.so
enc = av1cuda.Encoder(1280, 720, qindex=100, cuda=True, keyint=60, me_range=32, bitrate=0)   # bitrate in bit/s, 0 = fixed qindex
r = enc.encode_frame(y, u, v)          # uint8 arrays: (720,1280), (360,640), (360,640)
r["packet"], r["key"], r["qindex"], r["psnr_y"], r["psnr_u"], r["psnr_v"], r["me_ms"]
```

The wrapper checks at import that its ctypes structs match the C header's sizes.

### FFmpeg

`ffmpeg/` contains a `libav1cuda` encoder for FFmpeg (a patch against current FFmpeg master). Once applied:

```sh
ffmpeg -i in.mp4 -c:v libav1cuda -qp 90 -g 120 out.mkv
```

IVF, MP4 and Matroska output are supported (with a proper `av1C` record). See [`ffmpeg/README.md`](ffmpeg/README.md);
`scripts/test_ffmpeg.sh` builds FFmpeg and verifies the integration end to end.

## Testing

```sh
ctest --test-dir build --output-on-failure
```

* `kernels`: unit tests for the CPU reference kernels; with CUDA built, also compares the CUDA motion search with the CPU one (must be identical).
* `dav1d_bitexact`: encodes a matrix of sizes, contents, quantizers and modes (motion search, random MVs, periodic key frames, all-intra, rate-controlled),
  decodes each with dav1d (via PyAV) and requires all three decoded planes to equal the encoder's reconstruction exactly, frame by frame.
  This is the real correctness gate: any mistake in a syntax element, context or prediction desynchronises the decoder and fails it.
* `scripts/gpu_selftest.sh`: the GPU validation procedure, see [`docs/GPU_TESTING.md`](docs/GPU_TESTING.md).

CI (`.github/workflows/ci.yml`) runs the CPU build with and without sanitizers, and a compile-only CUDA build for sm_61/75/86/89.

## Measuring compression changes

Bit-exactness says the encoder and decoder agree; it says nothing about whether a change *helps*. `scripts/bdrate.py`
encodes a clip at several quantizers with two builds and prints the BD-rate (negative = new build needs fewer bits at equal quality):

```sh
git worktree add /tmp/base HEAD~1 && cmake -S /tmp/base -B /tmp/base/build && cmake --build /tmp/base/build
python3 tests/make_clip.py 320 192 1 clip.y4m edges
python3 scripts/bdrate.py /tmp/base/build/av1cuda build/av1cuda clip.y4m
```

Use several content kinds (`smooth`, `edges`, `noise`, `static`, `subpel`): a tweak that wins on one and loses on another is common.

## How it is organised

```
include/av1cuda.h     public C API
src/encoder.c         frame loop: reference buffers, frame type, motion search, packet assembly
src/tile.c            partition tree, mode decision, prediction/residual loop, all block syntax
src/rangecoder.c      AV1 range coder + CDF adaptation
src/obu.c             sequence / frame headers, OBU framing      src/bitwriter.c  bit packing
src/invtx.c           bit-exact integer inverse DCT (ported from SVT-AV1)
src/deblock.c         deblocking filter (spec 7.14; kernels cross-checked against rav1e)
src/cdef.c            CDEF (spec 7.15; direction search/filter cross-checked against rav1e)
src/lr.c              loop restoration: Wiener filter, search and unit syntax (spec 7.17)
src/mc.c              motion compensation (spec 7.11.3)
src/kernels_ref.c     CPU reference kernels (incl. hierarchical ME)   src/kernels.cu  CUDA kernels (same interface, must match exactly)
src/*_tables.h        generated from SVT-AV1 by tools/gen_cdf_tables.py
tools/av1cuda_cli.c   command-line tool             python/av1cuda.py  ctypes wrapper
tests/                unit tests, dav1d stress test, clip generator
```

More detail, including the invariants to preserve when adding coding tools, is in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Which SVT-AV1 sources to read for each upcoming stage is in [`docs/ROADMAP.md`](docs/ROADMAP.md).

## Limitations

8-bit 4:2:0 only; frame size >= 16x16; coded blocks are 8x8, 16x16 or 32x32 (64x64 blocks are skip-only), DCT only; one reference frame;
no in-loop filters, rate control or multi-threading. Not a drop-in replacement for libaom/SVT-AV1/NVENC yet.

## License and credits

BSD 3-Clause Clear plus the AOM Patent License 1.0 (`LICENSE`, `PATENTS.md`), matching SVT-AV1.
Parts of this code and its default probability/quantizer/filter tables are derived from SVT-AV1 and
libaom; see `NOTICE`. The AV1 specification is the normative reference.
