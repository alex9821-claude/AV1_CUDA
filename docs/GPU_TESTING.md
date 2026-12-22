# GPU testing guide

The CUDA code (`src/kernels.cu`) has been written and syntax-checked but **never executed on a GPU**.
This guide is the procedure for doing that, and for reporting what happens.

## Prerequisites

* NVIDIA driver + CUDA toolkit with `nvcc` on `PATH`. For GTX 10-series (Pascal, sm_61) use **CUDA 12.x**
  (CUDA 13 no longer builds for Pascal). Newer GPUs work with any recent toolkit.
* `cmake >= 3.18`, a C compiler, Python 3. For the bit-exact stage: `pip install av numpy`.

## One command

```sh
scripts/gpu_selftest.sh
```

It builds for exactly your GPU's compute capability and runs four stages, logging to `gpu_selftest.log`:

| stage | what it checks | pass criterion |
|---|---|---|
| 1 kernel tests | CUDA hierarchical motion search vs the CPU reference at ranges 4, 8, 16, 32 on a natural and a tie-heavy picture (all four block sizes: SAD, MV, tie-breaks); CUDA DCT/quant vs CPU | every `cuda me ...` line says `identical to cpu`; DCT within 1 level |
| 2 encode equivalence | encodes a clip with and without `--cuda` | output files byte-identical (the GPU path must not change the bitstream) |
| 3 dav1d stress | the full 600-config matrix with `--cuda` | every config bit-exact |
| 4 timing | 720p, range 32, per-frame motion-search ms, CPU vs CUDA | informational |

If stage 2 fails but stage 1 passes, the likely culprit is data transfer (strides/padding) in `cu_me_sad16`;
if stage 1 fails, the first suspects are the existence rules for partial blocks at the frame edge and the key packing in `k_me_hier` (`range` must stay <= 127); the `tie-heavy` picture isolates tie-break differences from SAD differences.

## FFmpeg with the GPU backend (optional)

```sh
AV1C_CMAKE_ARGS="-DAV1C_WITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61" AV1C_FFMPEG_CUDA=1 scripts/test_ffmpeg.sh
```

builds FFmpeg against a CUDA-enabled av1cuda and additionally requires `-cuda 1` output to equal the CPU output.

## Manual steps

```sh
cmake -S . -B build-cuda -DCMAKE_CUDA_ARCHITECTURES=61      # your sm_XX
cmake --build build-cuda -j && ctest --test-dir build-cuda --output-on-failure
./build-cuda/av1cuda clip.y4m -q 80 --cuda --range 32 -o out.ivf
```

The CLI line for each inter frame ends with `... ms (motion search X ms)`; compare with and without `--cuda`.

## What to expect and what is unfinished

* Only motion search runs on the GPU today, and each frame is uploaded once (the previous source stays on the device as the reference), so the
  speedup at small sizes may be small or negative. The point of this test is *correctness* first.
  Profile with `nsys profile ./build-cuda/av1cuda clip.y4m --cuda ...` and `ncu --kernel-name k_me_hier ...`
  to see occupancy and memory behaviour; `k_me_hier` is a straightforward full search with one thread per 8x8 block and global-memory loads; it has not been tuned (the reference GPU-ME project uses shared-memory tiles and byte-packed SADs).
* The DCT/quant kernel is tested but not yet on the encode path.
* Pascal specifics: no tensor cores or independent thread scheduling are assumed; kernels use only
  `__syncthreads`. If you see warp-divergence slowness in the SAD loops, that is expected for this first version.

## Reporting

Keep `gpu_selftest.log`. It records the GPU, driver, toolkit, each stage's result and timings, which is
everything needed to diagnose a failure.
