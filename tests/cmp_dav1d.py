#!/usr/bin/env python3
"""cmp_dav1d.py out.ivf recon.yuv W H : compare dav1d output (all planes) with the encoder reconstruction."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dav1d_check import check
n, worst = check(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
print(f"frames={n} max|dec-enc|={worst}", "BIT-EXACT" if worst == 0 else "MISMATCH")
sys.exit(0 if worst == 0 else 1)
