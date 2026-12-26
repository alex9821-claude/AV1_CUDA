# FFmpeg integration

`libav1cuda` is an FFmpeg video encoder wrapping the av1cuda library, in the style of `libsvtav1`/`libkvazaar`.
It is shipped as a patch (`0001-avcodec-add-libav1cuda-encoder.patch`, which adds `libavcodec/libav1cuda.c` and
registers it in `configure`, `allcodecs.c` and the `Makefile`) so it can be applied to any recent FFmpeg checkout.
`libav1cuda.c` is also kept here as a plain file for reading.

Tested against FFmpeg master (`9.1.git`, December 2026). Older releases may need small adjustments to the codec
registration macros (`CODEC_PIXFMTS`, `FF_CODEC_ENCODE_CB`).

## Build

```sh
# 1. install av1cuda (provides av1cuda.pc)
cmake -S . -B build && cmake --build build -j && cmake --install build --prefix $HOME/.local

# 2. patch and build FFmpeg
git clone --depth 1 https://github.com/FFmpeg/FFmpeg.git && cd FFmpeg
git apply /path/to/av1cuda/ffmpeg/0001-avcodec-add-libav1cuda-encoder.patch
PKG_CONFIG_PATH=$HOME/.local/lib/pkgconfig ./configure --enable-libav1cuda   # plus your usual options
make -j
```

`scripts/test_ffmpeg.sh` does all of this in a scratch directory with a minimal FFmpeg configuration and then
runs the checks listed below. Run it after any change to the library API.

## Use

```sh
ffmpeg -i in.mp4 -c:v libav1cuda -qp 90 -g 120 out.mp4
ffmpeg -i in.y4m -c:v libav1cuda -qp 70 -me-range 32 out.mkv      # fixed quantizer
ffmpeg -i in.mp4 -c:v libav1cuda -b:v 2M -g 120 out.mp4           # average bitrate
```

| option | meaning |
|---|---|
| `-qp N` | base quantizer index 1..255 (default 100); lower is better quality; the starting point when `-b:v` is set |
| `-b:v RATE` | average-bitrate mode (per-frame quantizer control) |
| `-me-range N` | motion search range in pixels (default 16, max 127) |
| `-deblock 0/1`, `-cdef 0/1`, `-lr 0/1` | in-loop filters (all on by default; levels/strengths/units are searched per frame) |
| `-cuda 0/1` | use the CUDA backend for motion search (default 1; falls back to the CPU if unavailable) |
| `-g N` | key frame interval: `0` intra only, negative = never re-key, default FFmpeg's 12 |

Input must be 8-bit `yuv420p` (FFmpeg inserts a conversion otherwise), limited range, at least 16x16.
MP4 and Matroska get a proper `av1C` configuration record via `AV_CODEC_FLAG_GLOBAL_HEADER`.

## What is verified (CPU backend)

* packets produced through FFmpeg are byte-identical to the `av1cuda` CLI's for the same clip and `-qp`;
* dav1d decodes the IVF, MP4 and Matroska outputs to exactly the encoder's reconstruction;
* `-g 0` gives all key frames, `-g 3` gives a key frame every 3rd frame; odd frame sizes (321x193) and a
  `scale` filter in front of the encoder work.

Not verified: the `-cuda 1` path on a real GPU, and input from CUDA hardware frames (`AV_PIX_FMT_CUDA`), which is not supported yet.
