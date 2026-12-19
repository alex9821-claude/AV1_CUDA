#!/usr/bin/env python3
"""Encode a matrix of configs and check that dav1d (via PyAV) decodes exactly what the encoder
reconstructed, for every frame. Covers intra + inter, random-MV and motion-search modes."""
import subprocess, os, sys, tempfile, numpy as np, av
rng = np.random.default_rng(7)
CLI = os.environ.get("AV1C_CLI", "./build/av1cuda_cli")
EXTRA = os.environ.get("AV1C_FLAGS", "").split()      # e.g. AV1C_FLAGS=--cuda to stress the GPU backend
ENV = dict(os.environ, LD_LIBRARY_PATH=os.environ.get("AV1C_LIBDIR", "build"))

def make(w, h, kind, path, n):
    cw, ch = (w + 1) // 2, (h + 1) // 2
    x, y = np.meshgrid(np.arange(w + 64), np.arange(h + 64))
    base = {'smooth': 128 + 90 * np.sin(x * 0.07) * np.cos(y * 0.05) + rng.normal(0, 3, x.shape),
            'edges': ((x // 13 + y // 9) % 2) * 200 + 20 + rng.integers(0, 6, x.shape),
            'noise': rng.integers(0, 256, x.shape)}[kind]
    with open(path, 'wb') as f:
        f.write(f"YUV4MPEG2 W{w} H{h} F30:1 Ip A1:1 C420jpeg\n".encode())
        for k in range(n):
            Y = np.roll(base, (-2 * k, -3 * k), (0, 1))[:h, :w]       # global motion of (3,2) px per frame
            if kind == 'noise' and k % 2: Y = rng.integers(0, 256, (h, w))   # uncorrelated frames too
            f.write(b"FRAME\n" + np.clip(Y, 0, 255).astype(np.uint8).tobytes() + bytes([128]) * (2 * cw * ch))

def check(ivf, yuv, w, h):
    raw = np.fromfile(yuv, np.uint8); fsz = w * h + 2 * ((w + 1) // 2) * ((h + 1) // 2)
    worst = 0; n = 0
    for i, fr in enumerate(av.open(ivf).decode(video=0)):
        p = fr.planes[0]; a = np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[:h, :w]
        e = raw[i * fsz:i * fsz + w * h].reshape(h, w)
        worst = max(worst, int(np.abs(a.astype(int) - e.astype(int)).max())); n += 1
    return n, worst

def main():
    tmp = tempfile.mkdtemp(prefix='av1c_')
    Y4M, IVF, YUV = (os.path.join(tmp, n) for n in ('s.y4m', 's.ivf', 's.yuv'))
    sizes = [(64, 64), (100, 70), (200, 130), (72, 40), (136, 200), (320, 192)]
    fails = total = 0
    for (w, h) in sizes:
        for kind in ('smooth', 'edges', 'noise'):
            for q in (1, 30, 100, 220):
                for flags in ([], ['--random-mv'], ['--keyint', '3']):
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
