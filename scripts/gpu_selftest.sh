#!/usr/bin/env bash
# One-command GPU validation. Builds with CUDA for the installed GPU, then checks:
#   1. CUDA kernels == CPU reference (test_kernels)
#   2. CUDA encode output is byte-identical to the CPU encode of the same clip
#   3. (if python 'av'+'numpy' installed) CUDA streams decode bit-exact in dav1d (stress matrix, --cuda)
#   4. timing: motion-search ms per frame, CPU vs CUDA, at 720p
# Everything is logged to gpu_selftest.log: please keep it, it is the test report.
set -uo pipefail
cd "$(dirname "$0")/.."
exec > >(tee gpu_selftest.log) 2>&1
fail=0
echo "== environment =="; date; uname -sr
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv || { echo "nvidia-smi not found"; exit 1; }
nvcc --version | tail -2 || { echo "nvcc not found (install the CUDA toolkit)"; exit 1; }
cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
echo "compute capability -> sm_${cap}"

echo; echo "== build (sm_${cap}) =="
rm -rf build-cuda
cmake -S . -B build-cuda -DAV1C_WITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${cap}" 2>&1 | tail -4
grep -q "CUDA backend ON" <(cmake -S . -B build-cuda 2>&1) || { echo "FAIL: CMake did not enable the CUDA backend"; exit 1; }
cmake --build build-cuda -j"$(nproc)" 2>&1 | tail -3 || { echo "FAIL: build"; exit 1; }

echo; echo "== 0. CUDA start-up cost (one process, 2 tiny frames) =="
tmp0=$(mktemp -d); python3 tests/make_clip.py 64 64 2 "$tmp0/t.y4m" smooth 2>/dev/null && {
  t=$(date +%s.%N); ./build-cuda/av1cuda "$tmp0/t.y4m" -q 80 >/dev/null; t1=$(date +%s.%N)
  ./build-cuda/av1cuda "$tmp0/t.y4m" -q 80 --cuda >/dev/null; t2=$(date +%s.%N)
  echo "cpu: $(python3 -c "print(round($t1 - $t, 2))") s    cuda: $(python3 -c "print(round($t2 - $t1, 2))") s   (the difference is paid once per process: driver + context + allocations)"; }
stage_t=$SECONDS

echo; echo "== 1. kernel tests =="
LD_LIBRARY_PATH=build-cuda ./build-cuda/test_kernels || fail=1

echo "   (stage 1 took $((SECONDS - stage_t)) s)"; stage_t=$SECONDS
echo; echo "== 2. CPU vs CUDA encode, byte-identical output =="
tmp=$(mktemp -d); python3 tests/make_clip.py 640 360 6 "$tmp/c.y4m" smooth 2>/dev/null || echo "(numpy needed for clips: pip install numpy)"
if [ -f "$tmp/c.y4m" ]; then
  for q in 40 120; do
    ./build-cuda/av1cuda "$tmp/c.y4m" -q $q -o "$tmp/cpu.ivf" > "$tmp/cpu.log"
    ./build-cuda/av1cuda "$tmp/c.y4m" -q $q --cuda -o "$tmp/gpu.ivf" > "$tmp/gpu.log"
    grep -q "cuda backend" "$tmp/gpu.log" || { echo "FAIL: --cuda did not select the CUDA backend"; fail=1; }
    if cmp -s "$tmp/cpu.ivf" "$tmp/gpu.ivf"; then echo "q=$q: identical ($(stat -c%s "$tmp/gpu.ivf") bytes)"; else echo "q=$q: FAIL outputs differ"; fail=1; fi
  done
fi

echo "   (stage 2 took $((SECONDS - stage_t)) s)"; stage_t=$SECONDS
echo; echo "== 3. dav1d bit-exact, CUDA backend (in-process: one CUDA context for all configs) =="
if python3 -c "import av, numpy" 2>/dev/null; then
  AV1C_INPROC=1 AV1CUDA_LIB="$PWD/build-cuda/libav1cuda.so" AV1C_FLAGS=--cuda python3 tests/stress_dav1d.py || fail=1
else echo "skipped (pip install av numpy)"; fi

echo "   (stage 3 took $((SECONDS - stage_t)) s)"; stage_t=$SECONDS
echo; echo "== 4. timing, 1280x720, 4 frames, motion range 32 =="
if python3 tests/make_clip.py 1280 720 4 "$tmp/hd.y4m" smooth 2>/dev/null; then
  for mode in "" "--cuda"; do
    echo "-- ${mode:-cpu}"; ./build-cuda/av1cuda "$tmp/hd.y4m" -q 80 --range 32 $mode | grep INTER | sed 's/, PSNR.*dB, \([0-9.]* ms (motion search [0-9.]* ms)\)/ \1/'
  done
fi
echo; [ $fail = 0 ] && echo "RESULT: ALL GPU CHECKS PASSED" || echo "RESULT: FAILURES (see above)"
exit $fail
