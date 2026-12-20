import numpy as np, av

def check(ivf, yuv, w, h):
    """Decode with dav1d and compare all three planes with the encoder's reconstruction, frame by frame."""
    cw, ch = (w + 1) // 2, (h + 1) // 2
    raw = np.fromfile(yuv, np.uint8); fsz = w * h + 2 * cw * ch
    worst = 0; n = 0
    for i, fr in enumerate(av.open(ivf).decode(video=0)):
        off = i * fsz
        for pi, (pw, ph) in enumerate(((w, h), (cw, ch), (cw, ch))):
            p = fr.planes[pi]; a = np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[:ph, :pw]
            e = raw[off:off + pw * ph].reshape(ph, pw); off += pw * ph
            worst = max(worst, int(np.abs(a.astype(int) - e.astype(int)).max()))
        n += 1
    return n, worst
