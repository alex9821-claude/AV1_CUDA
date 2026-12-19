import av, sys, numpy as np
ivf, yuv, w, h = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
raw = np.fromfile(yuv, np.uint8); fsz = w*h + 2*((w+1)//2)*((h+1)//2)
c = av.open(ivf); ok = True
for i, fr in enumerate(c.decode(video=0)):
    p = fr.planes[0]; a = np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[:h, :w]
    e = raw[i*fsz:i*fsz+w*h].reshape(h, w)
    d = np.abs(a.astype(int) - e.astype(int))
    print(f"frame {i}: max|dec-enc recon| = {d.max()}, mismatching px = {(d>0).sum()}/{w*h}")
    ok &= d.max() == 0
print("BIT-EXACT" if ok else "MISMATCH")
