#!/usr/bin/env bash
# Build FFmpeg with the libav1cuda encoder (from ffmpeg/*.patch) and test it end to end.
# Usage: scripts/test_ffmpeg.sh [WORKDIR]     (default: build-ffmpeg/). Needs git, a C compiler, cmake; python3+av+numpy for decode checks.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); work=${1:-$root/build-ffmpeg}; mkdir -p "$work"; work=$(cd "$work" && pwd)
prefix=$work/prefix; jobs=${JOBS:-$(nproc)}
echo "== av1cuda library"
cmake -S "$root" -B "$work/av1cuda" -DAV1C_BUILD_TESTS=OFF ${AV1C_CMAKE_ARGS:-} >/dev/null
cmake --build "$work/av1cuda" -j"$jobs" >/dev/null && cmake --install "$work/av1cuda" --prefix "$prefix" >/dev/null
echo "== FFmpeg source"
[ -d "$work/FFmpeg/.git" ] || git clone -q --depth 1 https://github.com/FFmpeg/FFmpeg.git "$work/FFmpeg"
cd "$work/FFmpeg"
if [ ! -f libavcodec/libav1cuda.c ]; then git apply "$root/ffmpeg/0001-avcodec-add-libav1cuda-encoder.patch"; fi
cp "$root/ffmpeg/libav1cuda.c" libavcodec/libav1cuda.c            # keep in sync with the repo copy
export PKG_CONFIG_PATH=$prefix/lib/pkgconfig
echo "== configure + build (minimal FFmpeg: libav1cuda encoder, ivf/mp4/matroska muxers, y4m input)"
./configure --prefix="$work/ffinst" --disable-everything --disable-doc --disable-ffplay --disable-ffprobe --disable-autodetect \
  --disable-x86asm --enable-libav1cuda --enable-encoder=libav1cuda --enable-muxer=ivf,mp4,matroska --enable-demuxer=yuv4mpegpipe \
  --enable-decoder=rawvideo --enable-protocol=file --enable-parser=av1 --enable-filter=buffer,buffersink,format,scale,null \
  --extra-ldflags="-L$prefix/lib -Wl,-rpath,$prefix/lib" >/dev/null
make -j"$jobs" >"$work/ffmpeg-build.log" 2>&1 || { tail -30 "$work/ffmpeg-build.log"; echo "FFmpeg build failed"; exit 1; }
FF=$work/FFmpeg/ffmpeg; CLI=$prefix/bin/av1cuda
echo "== tests"
python3 "$root/tests/make_clip.py" 320 192 6 "$work/clip.y4m" smooth
$FF -hide_banner -loglevel warning -y -i "$work/clip.y4m" -c:v libav1cuda -qp 80 -g -1 -cuda 0 -an "$work/ff.ivf"
$CLI "$work/clip.y4m" -q 80 -o "$work/cli.ivf" --recon "$work/cli.yuv" >/dev/null
python3 - "$work" <<'PY'
import struct, sys
w = sys.argv[1]
def frames(p):
    d = open(p, 'rb').read(); i = struct.unpack('<H', d[6:8])[0]; out = []
    while i < len(d):
        n = struct.unpack('<I', d[i:i + 4])[0]; out.append(d[i + 12:i + 12 + n]); i += 12 + n
    return out
ok = frames(w + '/ff.ivf') == frames(w + '/cli.ivf')
print("packets identical to the CLI:", ok); sys.exit(0 if ok else 1)
PY
if [ -n "${AV1C_FFMPEG_CUDA:-}" ]; then      # GPU leg: set AV1C_CMAKE_ARGS="-DAV1C_WITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=<sm>" too
  $FF -hide_banner -loglevel warning -y -i "$work/clip.y4m" -c:v libav1cuda -qp 80 -g -1 -cuda 1 -an "$work/ffgpu.ivf"
  cmp -s <(python3 - "$work/ff.ivf" <<'PY'
import struct, sys
d = open(sys.argv[1], 'rb').read(); i = struct.unpack('<H', d[6:8])[0]
while i < len(d):
    n = struct.unpack('<I', d[i:i + 4])[0]; sys.stdout.buffer.write(d[i + 12:i + 12 + n]); i += 12 + n
PY
) <(python3 - "$work/ffgpu.ivf" <<'PY'
import struct, sys
d = open(sys.argv[1], 'rb').read(); i = struct.unpack('<H', d[6:8])[0]
while i < len(d):
    n = struct.unpack('<I', d[i:i + 4])[0]; sys.stdout.buffer.write(d[i + 12:i + 12 + n]); i += 12 + n
PY
) && echo "CUDA backend through FFmpeg: packets identical to CPU" || { echo "FAIL: CUDA packets differ from CPU"; exit 1; }
fi
if python3 -c "import av, numpy" 2>/dev/null; then
  for ext in ivf mp4 mkv; do
    $FF -hide_banner -loglevel error -y -i "$work/clip.y4m" -c:v libav1cuda -qp 80 -g -1 -cuda 0 -an "$work/o.$ext"
    python3 - "$work/o.$ext" "$work/cli.yuv" "$root/tests" <<'PY'
import sys; sys.path.insert(0, sys.argv[3])
from dav1d_check import check
n, worst = check(sys.argv[1], sys.argv[2], 320, 192)
print(f"{sys.argv[1].rsplit('.',1)[1]}: decoded {n} frames, max diff vs encoder reconstruction {worst}")
sys.exit(0 if worst == 0 and n == 6 else 1)
PY
  done
else echo "decode checks skipped (pip install av numpy)"; fi
# regression: FFmpeg's default bit_rate (200k) must NOT switch on rate control; an explicit -b:v must
$FF -hide_banner -loglevel error -y -i "$work/clip.y4m" -c:v libav1cuda -qp 80 -g -1 -cuda 0 -b:v 100k -an "$work/rc.ivf"
if cmp -s "$work/rc.ivf" "$work/ff.ivf"; then echo "FAIL: -b:v had no effect"; exit 1; else echo "explicit -b:v engages rate control, default does not"; fi
echo "RESULT: FFmpeg integration OK"
