#!/usr/bin/env python3
"""Encode a matrix of configs and check that dav1d (via PyAV) decodes exactly what the encoder
reconstructed, for every frame. Covers intra + inter, random-MV and motion-search modes."""
import subprocess, os, sys, tempfile, numpy as np, av
rng = np.random.default_rng(7)
CLI = os.environ.get("AV1C_CLI", "./build/av1cuda")
EXTRA = os.environ.get("AV1C_FLAGS", "").split()      # e.g. AV1C_FLAGS=--cuda to stress the GPU backend
INPROC = os.environ.get("AV1C_INPROC", "") == "1"      # encode through the Python wrapper in this process (no per-config process start)
ENV = dict(os.environ, LD_LIBRARY_PATH=os.environ.get("AV1C_LIBDIR", "build"))

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_clip import make as _make
from dav1d_check import check
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'python'))
def make(w, h, kind, path, n): _make(w, h, n, path, kind, seed=7)

def read_y4m(path):
    d = open(path, 'rb').read(); hdr, rest = d.split(b'\n', 1)
    w = int([t[1:] for t in hdr.split() if t[:1] == b'W'][0]); h = int([t[1:] for t in hdr.split() if t[:1] == b'H'][0])
    cw, ch = (w + 1) // 2, (h + 1) // 2; fsz = w * h + 2 * cw * ch; frames = []; i = 0
    while i < len(rest):
        i = rest.index(b'\n', i) + 1                      # "FRAME\n"
        a = np.frombuffer(rest[i:i + fsz], np.uint8)
        frames.append((a[:w * h].reshape(h, w), a[w * h:w * h + cw * ch].reshape(ch, cw), a[w * h + cw * ch:].reshape(ch, cw))); i += fsz
    return w, h, frames

def encode_inproc(y4m, ivf, yuv, q, flags):
    """Same as running the CLI with `flags`, but through the Python wrapper in this process (one CUDA context for the whole run)."""
    import struct, av1cuda
    kw = dict(qindex=q, cuda=('--cuda' in EXTRA), keyint=0, bitrate=0, random_mv=False)
    it = iter(flags)
    for f in it:
        if f == '--random-mv': kw['random_mv'] = True
        elif f == '--keyint': kw['keyint'] = int(next(it))
        elif f == '--bitrate': kw['bitrate'] = int(next(it)) * 1000
    w, h, frames = read_y4m(y4m); enc = av1cuda.Encoder(w, h, **kw); pk = []; rec = bytearray()
    for (y, u, v) in frames:
        pk.append(enc.encode_frame(y, u, v)['packet'])
        for pl in enc.recon(): rec += pl.tobytes()
    enc.close()
    with open(ivf, 'wb') as f:
        f.write(b'DKIF' + struct.pack('<HH4sHHIIII', 0, 32, b'AV01', w, h, 30, 1, len(pk), 0))
        for i, p in enumerate(pk): f.write(struct.pack('<IQ', len(p), i) + p)
    open(yuv, 'wb').write(bytes(rec))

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
                    total += 1
                    if INPROC:
                        try: encode_inproc(Y4M, IVF, YUV, q, flags)
                        except Exception as ex: fails += 1; print("ENCODE FAIL", w, h, kind, q, flags, ex); continue
                    else:
                        r = subprocess.run([CLI, Y4M, '-q', str(q), '-o', IVF, '--recon', YUV] + EXTRA + flags,
                                           env=ENV, capture_output=True, text=True)
                        if r.returncode: fails += 1; print("ENCODE FAIL", w, h, kind, q, flags, r.stderr[:80]); continue
                    try: n, worst = check(IVF, YUV, w, h)
                    except Exception as ex: n, worst = 0, 999; print("DECODE ERROR", ex)
                    if n != 5 or worst:
                        fails += 1; print(f"MISMATCH {w}x{h} {kind} q={q} {flags}: frames={n} max_diff={worst}")
    print(f"{total - fails}/{total} configs bit-exact")
    return fails
sys.exit(1 if main() else 0)
