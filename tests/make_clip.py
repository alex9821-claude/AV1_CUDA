#!/usr/bin/env python3
"""make_clip.py W H FRAMES OUT.y4m [smooth|edges|noise]: synthetic 4:2:0 clip with global motion (3,2 px/frame)."""
import sys, numpy as np
w, h, n, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
kind = sys.argv[5] if len(sys.argv) > 5 else 'smooth'
rng = np.random.default_rng(1); cw, ch = (w + 1) // 2, (h + 1) // 2
x, y = np.meshgrid(np.arange(w + 64), np.arange(h + 64))
base = {'smooth': 128 + 90 * np.sin(x * 0.07) * np.cos(y * 0.05) + rng.normal(0, 3, x.shape),
        'edges': ((x // 13 + y // 9) % 2) * 200 + 20 + rng.integers(0, 6, x.shape),
        'noise': rng.integers(0, 256, x.shape)}[kind]
with open(out, 'wb') as f:
    f.write(f"YUV4MPEG2 W{w} H{h} F30:1 Ip A1:1 C420jpeg\n".encode())
    for k in range(n):
        Y = np.clip(np.roll(base, (-2 * k, -3 * k), (0, 1))[:h, :w], 0, 255).astype(np.uint8)
        f.write(b"FRAME\n" + Y.tobytes() + bytes([128]) * (2 * cw * ch))
