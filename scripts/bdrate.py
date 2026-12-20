#!/usr/bin/env python3
"""bdrate.py OLD_BIN NEW_BIN clip.y4m [-q 40,60,...] [extra CLI flags...]
Bjontegaard delta-rate of NEW vs OLD on one clip (negative = NEW needs fewer bits at equal quality).
Quality is the frame-averaged (6*Y + U + V) / 8 PSNR parsed from the CLI output; rate is total bytes."""
import re, subprocess, sys, numpy as np

def run(binary, clip, q, extra):
    out = subprocess.run([binary, clip, '-q', str(q)] + extra, capture_output=True, text=True, check=True).stdout
    total, ps = 0, []
    for m in re.finditer(r"(\d+) bytes, PSNR Y/U/V ([\d.]+)/([\d.]+)/([\d.]+) dB", out):
        total += int(m.group(1)); y, u, v = map(float, m.groups()[1:]); ps.append((6 * y + u + v) / 8)
    return total, float(np.mean(ps))

def bd_rate(a, b):
    """a, b: lists of (bytes, psnr). Cubic fit of log-rate vs PSNR, integrated over the common PSNR range."""
    ra, pa = np.log([x[0] for x in a]), [x[1] for x in a]; rb, pb = np.log([x[0] for x in b]), [x[1] for x in b]
    ca, cb = np.polyfit(pa, ra, 3), np.polyfit(pb, rb, 3)
    lo, hi = max(min(pa), min(pb)), min(max(pa), max(pb))
    ia, ib = np.polyint(ca), np.polyint(cb)
    avg = ((np.polyval(ib, hi) - np.polyval(ib, lo)) - (np.polyval(ia, hi) - np.polyval(ia, lo))) / (hi - lo)
    return (np.exp(avg) - 1) * 100

if __name__ == '__main__':
    args = sys.argv[1:]; old, new, clip = args[:3]; rest = args[3:]
    qs = [30, 50, 70, 90, 110, 130]
    if rest[:1] == ['-q']: qs = [int(x) for x in rest[1].split(',')]; rest = rest[2:]
    A = [run(old, clip, q, rest) for q in qs]; B = [run(new, clip, q, rest) for q in qs]
    for q, a, b in zip(qs, A, B): print(f"q={q:3d}  old {a[0]:7d} B {a[1]:.2f} dB   new {b[0]:7d} B {b[1]:.2f} dB")
    print(f"BD-rate: {bd_rate(A, B):+.1f}%")
