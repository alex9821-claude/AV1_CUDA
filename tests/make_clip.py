#!/usr/bin/env python3
"""make_clip.py W H FRAMES OUT.y4m [smooth|edges|noise|static|subpel]
Synthetic 4:2:0 clip with textured chroma and global motion of (3,2) luma px per frame, i.e. (1.5,1) chroma px
per frame, so chroma motion compensation uses fractional (half-pel) positions."""
import sys, numpy as np

def _base(w, h, kind, rng):
    x, y = np.meshgrid(np.arange(w + 64), np.arange(h + 64))
    if kind == 'smooth':
        return (128 + 90 * np.sin(x * 0.07) * np.cos(y * 0.05) + rng.normal(0, 3, x.shape),
                128 + 70 * np.sin(x * 0.04 + 0.5) * np.sin(y * 0.06) + rng.normal(0, 2, x.shape),
                128 + 70 * np.cos(x * 0.05) * np.sin(y * 0.03 + 1) + rng.normal(0, 2, x.shape))
    if kind == 'edges':
        blk = ((x // 13 + y // 9) % 2)
        return (blk * 200 + 20 + rng.integers(0, 6, x.shape), ((x // 11 + y // 17) % 2) * 120 + 70 + rng.integers(0, 4, x.shape),
                ((x // 7 + y // 5) % 2) * 100 + 80 + rng.integers(0, 4, x.shape))
    if kind == 'subpel':      # analytic content: make() samples it at fractional offsets (motion 1.25, 0.5 px/frame)
        return None
    if kind == 'static':      # clean smooth background; a moving object is added per frame in make()
        return (110 + 60 * np.sin(x * 0.02) * np.cos(y * 0.015), 128 + 30 * np.sin(x * 0.01), 128 + 30 * np.cos(y * 0.012))
    return tuple(rng.integers(0, 256, x.shape) for _ in range(3))

def make(w, h, n, out, kind='smooth', seed=1):
    rng = np.random.default_rng(seed); cw, ch = (w + 1) // 2, (h + 1) // 2
    if kind != 'subpel':
        by, bu, bv = _base(w, h, kind, rng)
    with open(out, 'wb') as f:
        f.write(f"YUV4MPEG2 W{w} H{h} F30:1 Ip A1:1 C420jpeg\n".encode())
        for k in range(n):
            if kind == 'subpel':
                dx, dy = 1.25 * k, 0.5 * k
                x, y = np.meshgrid(np.arange(w) - dx, np.arange(h) - dy)
                Y = 128 + 80 * np.sin(x * 0.09) * np.cos(y * 0.07) + 20 * np.sin((x + y) * 0.21)
                xc, yc = np.meshgrid((np.arange(cw) * 2 + 0.5) - dx, (np.arange(ch) * 2 + 0.5) - dy)
                U = 128 + 50 * np.sin(xc * 0.05) * np.cos(yc * 0.06); V = 128 + 50 * np.cos(xc * 0.04 + 1) * np.sin(yc * 0.05)
                f.write(b"FRAME\n")
                for pl in (Y, U, V): f.write(np.clip(np.rint(pl), 0, 255).astype(np.uint8).tobytes())
                continue
            sh = (0, 0) if kind == 'static' else (-2 * k, -3 * k)
            Y = np.roll(by, sh, (0, 1))[:h, :w]
            if kind == 'noise' and k % 2: Y = rng.integers(0, 256, (h, w))          # uncorrelated frames too
            def sub(b):
                a = np.roll(b, sh, (0, 1))[:2 * ch, :2 * cw]
                return a.reshape(ch, 2, cw, 2).mean((1, 3))
            U, V = sub(bu), sub(bv)
            if kind == 'static':                      # 24x24 object moving (3,2) px/frame, own colour
                ox, oy = (8 + 3 * k) % max(1, w - 24), (8 + 2 * k) % max(1, h - 24)
                Y = Y.copy(); Y[oy:oy + 24, ox:ox + 24] = 235
                U = U.copy(); V = V.copy(); U[oy // 2:oy // 2 + 12, ox // 2:ox // 2 + 12] = 90; V[oy // 2:oy // 2 + 12, ox // 2:ox // 2 + 12] = 200
            f.write(b"FRAME\n")
            for pl in (Y, U, V):
                f.write(np.clip(np.rint(pl), 0, 255).astype(np.uint8).tobytes())

if __name__ == '__main__':
    make(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else 'smooth')
