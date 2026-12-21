#!/usr/bin/env python3
"""Encode a matrix of configs and check that dav1d (via PyAV) decodes exactly what the encoder
reconstructed, for every frame. Covers intra + inter, random-MV and motion-search modes."""
import subprocess, os, sys, tempfile, numpy as np, av
rng = np.random.default_rng(7)
CLI = os.environ.get("AV1C_CLI", "./build/av1cuda")
EXTRA = os.environ.get("AV1C_FLAGS", "").split()      # e.g. AV1C_FLAGS=--cuda to stress the GPU backend
ENV = dict(os.environ, LD_LIBRARY_PATH=os.environ.get("AV1C_LIBDIR", "build"))

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_clip import make as _make
from dav1d_check import check
def make(w, h, kind, path, n): _make(w, h, n, path, kind, seed=7)

def main():
    tmp = tempfile.mkdtemp(prefix='av1c_')
    Y4M, IVF, YUV = (os.path.join(tmp, n) for n in ('s.y4m', 's.ivf', 's.yuv'))
    sizes = [(64, 64), (100, 70), (200, 130), (72, 40), (136, 200), (320, 192)]
    fails = total = 0
    for (w, h) in sizes:
        for kind in ('smooth', 'edges', 'noise', 'static', 'subpel'):
            for q in (1, 30, 100, 220):
                for flags in ([], ['--random-mv'], ['--keyint', '3'], ['--keyint', '1'], ['--bitrate', '250', '--keyint', '4']):
                    make(w, h, kind, Y4M, 5)
                    r = subprocess.run([CLI, Y4M, '-q', str(q), '-o', IVF, '--recon', YUV] + EXTRA + flags,
                                       env=ENV, capture_output=True, text=True)
                    total += 1
                    if r.returncode: fails += 1; print("ENCODE FAIL", w, h, kind, q, flags, r.stderr[:80]); continue
                    try: n, worst = check(IVF, YUV, w, h)
                    except Exception as ex: n, worst = 0, 999; print("DECODE ERROR", ex)
                    if n != 5 or worst:
                        fails += 1; print(f"MISMATCH {w}x{h} {kind} q={q} {flags}: frames={n} max_diff={worst}")
    print(f"{total - fails}/{total} configs bit-exact")
    return fails
sys.exit(1 if main() else 0)
