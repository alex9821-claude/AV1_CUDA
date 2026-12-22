/* Deblocking filter (spec 7.14). Edge selection follows the spec's edge loop; the narrow/wide filter
 * kernels and mask/flatness tests follow the spec definitions as written out in rav1e (src/deblock.rs,
 * BSD-2-Clause + AOM Patent License 1.0; see NOTICE).
 * Each pass is data parallel: edges are far enough apart that no filter reads pixels another edge modifies. */
#include "deblock.h"
#include <stdlib.h>

static int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }
static int mx(int a, int b) { return a > b ? a : b; }

/* ptr points at q0; step is the distance between samples across the edge. size: 4, 6, 8 or 16 (14-tap). */
static void filter_line(uint8_t *ptr, int step, int size, int lvl) {
    const int limit = mx(1, lvl), blimit = 2 * (lvl + 2) + limit, thresh = lvl >> 4;
    int p[7] = { 0 }, q[7] = { 0 };
    const int taps = size == 16 ? 7 : size == 8 ? 4 : size == 6 ? 3 : 2;
    for (int i = 0; i < taps; i++) { p[i] = ptr[-(i + 1) * step]; q[i] = ptr[i * step]; }
    int m = mx(abs(p[1] - p[0]), abs(q[1] - q[0])) <= limit && abs(p[0] - q[0]) * 2 + abs(p[1] - q[1]) / 2 <= blimit;
    if (m && size >= 6) m = abs(p[2] - p[1]) <= limit && abs(q[2] - q[1]) <= limit;
    if (m && size >= 8) m = abs(p[3] - p[2]) <= limit && abs(q[3] - q[2]) <= limit;
    if (!m) return;
    int hev = mx(abs(p[1] - p[0]), abs(q[1] - q[0])) > thresh;
    int flat = 0, flat2 = 0;
    if (size >= 6) {
        flat = abs(p[1] - p[0]) <= 1 && abs(q[1] - q[0]) <= 1 && abs(p[2] - p[0]) <= 1 && abs(q[2] - q[0]) <= 1;
        if (flat && size >= 8) flat = abs(p[3] - p[0]) <= 1 && abs(q[3] - q[0]) <= 1;
    }
    if (flat && size == 16)
        flat2 = abs(p[4] - p[0]) <= 1 && abs(q[4] - q[0]) <= 1 && abs(p[5] - p[0]) <= 1 && abs(q[5] - q[0]) <= 1 &&
                abs(p[6] - p[0]) <= 1 && abs(q[6] - q[0]) <= 1;
#define P(i) ptr[-((i) + 1) * step]
#define Q(i) ptr[(i) * step]
    if (size == 4 || !flat) {                                         /* narrow filter */
        if (hev) {
            int f0 = clampi(p[1] - q[1], -128, 127);
            int f1 = clampi(f0 + 3 * (q[0] - p[0]) + 4, -128, 127) >> 3, f2 = clampi(f0 + 3 * (q[0] - p[0]) + 3, -128, 127) >> 3;
            P(0) = (uint8_t)clampi(p[0] + f2, 0, 255); Q(0) = (uint8_t)clampi(q[0] - f1, 0, 255);
        } else {
            int f1 = clampi(3 * (q[0] - p[0]) + 4, -128, 127) >> 3, f2 = clampi(3 * (q[0] - p[0]) + 3, -128, 127) >> 3, f3 = (f1 + 1) >> 1;
            P(1) = (uint8_t)clampi(p[1] + f3, 0, 255); P(0) = (uint8_t)clampi(p[0] + f2, 0, 255);
            Q(0) = (uint8_t)clampi(q[0] - f1, 0, 255); Q(1) = (uint8_t)clampi(q[1] - f3, 0, 255);
        }
    } else if (size == 6) {                                           /* chroma wide filter */
        int p2 = p[2], p1 = p[1], p0 = p[0], q0 = q[0], q1 = q[1], q2 = q[2];
        P(1) = (uint8_t)((p2 * 3 + p1 * 2 + p0 * 2 + q0 + 4) >> 3);
        P(0) = (uint8_t)((p2 + p1 * 2 + p0 * 2 + q0 * 2 + q1 + 4) >> 3);
        Q(0) = (uint8_t)((p1 + p0 * 2 + q0 * 2 + q1 * 2 + q2 + 4) >> 3);
        Q(1) = (uint8_t)((p0 + q0 * 2 + q1 * 2 + q2 * 3 + 4) >> 3);
    } else if (size == 8 || !flat2) {                                 /* 8-tap wide filter */
        int p3 = p[3], p2 = p[2], p1 = p[1], p0 = p[0], q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3];
        P(2) = (uint8_t)((p3 * 3 + p2 * 2 + p1 + p0 + q0 + 4) >> 3);
        P(1) = (uint8_t)((p3 * 2 + p2 + p1 * 2 + p0 + q0 + q1 + 4) >> 3);
        P(0) = (uint8_t)((p3 + p2 + p1 + p0 * 2 + q0 + q1 + q2 + 4) >> 3);
        Q(0) = (uint8_t)((p2 + p1 + p0 + q0 * 2 + q1 + q2 + q3 + 4) >> 3);
        Q(1) = (uint8_t)((p1 + p0 + q0 + q1 * 2 + q2 + q3 * 2 + 4) >> 3);
        Q(2) = (uint8_t)((p0 + q0 + q1 + q2 * 2 + q3 * 3 + 4) >> 3);
    } else {                                                          /* 14-tap wide filter */
        int p6 = p[6], p5 = p[5], p4 = p[4], p3 = p[3], p2 = p[2], p1 = p[1], p0 = p[0];
        int q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3], q4 = q[4], q5 = q[5], q6 = q[6];
        P(5) = (uint8_t)((p6 * 7 + p5 * 2 + p4 * 2 + p3 + p2 + p1 + p0 + q0 + 8) >> 4);
        P(4) = (uint8_t)((p6 * 5 + p5 * 2 + p4 * 2 + p3 * 2 + p2 + p1 + p0 + q0 + q1 + 8) >> 4);
        P(3) = (uint8_t)((p6 * 4 + p5 + p4 * 2 + p3 * 2 + p2 * 2 + p1 + p0 + q0 + q1 + q2 + 8) >> 4);
        P(2) = (uint8_t)((p6 * 3 + p5 + p4 + p3 * 2 + p2 * 2 + p1 * 2 + p0 + q0 + q1 + q2 + q3 + 8) >> 4);
        P(1) = (uint8_t)((p6 * 2 + p5 + p4 + p3 + p2 * 2 + p1 * 2 + p0 * 2 + q0 + q1 + q2 + q3 + q4 + 8) >> 4);
        P(0) = (uint8_t)((p6 + p5 + p4 + p3 + p2 + p1 * 2 + p0 * 2 + q0 * 2 + q1 + q2 + q3 + q4 + q5 + 8) >> 4);
        Q(0) = (uint8_t)((p5 + p4 + p3 + p2 + p1 + p0 * 2 + q0 * 2 + q1 * 2 + q2 + q3 + q4 + q5 + q6 + 8) >> 4);
        Q(1) = (uint8_t)((p4 + p3 + p2 + p1 + p0 + q0 * 2 + q1 * 2 + q2 * 2 + q3 + q4 + q5 + q6 * 2 + 8) >> 4);
        Q(2) = (uint8_t)((p3 + p2 + p1 + p0 + q0 + q1 * 2 + q2 * 2 + q3 * 2 + q4 + q5 + q6 * 3 + 8) >> 4);
        Q(3) = (uint8_t)((p2 + p1 + p0 + q0 + q1 + q2 * 2 + q3 * 2 + q4 * 2 + q5 + q6 * 4 + 8) >> 4);
        Q(4) = (uint8_t)((p1 + p0 + q0 + q1 + q2 + q3 * 2 + q4 * 2 + q5 * 2 + q6 * 5 + 8) >> 4);
        Q(5) = (uint8_t)((p0 + q0 + q1 + q2 + q3 + q4 * 2 + q5 * 2 + q6 * 7 + 8) >> 4);
    }
#undef P
#undef Q
}

void deblock_plane(uint8_t *pl, int stride, int plane, const DbInfo *in, int lvl_v, int lvl_h) {
    const int s = plane ? 1 : 0, txmax = plane ? 32 : 64;
    const int pw = (in->mi_cols * 4) >> s, ph = (in->mi_rows * 4) >> s;
    for (int pass = 0; pass < 2; pass++) {
        const int lvl = pass ? lvl_h : lvl_v;
        if (!lvl) continue;
        for (int yP = 0; yP < ph; yP += 4) for (int xP = 0; xP < pw; xP += 4) {
            const int x = xP << s, y = yP << s;                         /* luma coordinates of the unit */
            if (x >= in->width || y >= in->height) continue;
            if (pass == 0 ? xP == 0 : yP == 0) continue;
            const int row = (y >> 2) | s, col = (x >> 2) | s;
            const int prow = pass ? row - (1 << s) : row, pcol = pass ? col : col - (1 << s);
            const size_t cur = (size_t)row * in->mi_cols + col, prv = (size_t)prow * in->mi_cols + pcol;
            int bs = (4 << (pass ? in->hlog2[cur] : in->wlog2[cur])) >> s; if (bs < 4) bs = 4;
            int pbs = (4 << (pass ? in->hlog2[prv] : in->wlog2[prv])) >> s; if (pbs < 4) pbs = 4;
            const int txw = bs < txmax ? bs : txmax, ptxw = pbs < txmax ? pbs : txmax;
            const int pos = pass ? yP : xP;
            if (pos % txw) continue;                                    /* not a transform edge */
            const int block_edge = pos % bs == 0;
            if (!(block_edge || !in->skip[cur] || !in->skip[prv] || !in->inter[cur] || !in->inter[prv])) continue;
            const int base = txw < ptxw ? txw : ptxw;
            int size = plane ? (base < 8 ? base : 8) : (base < 16 ? base : 16);
            if (plane && size == 8) size = 6;
            for (int i = 0; i < 4; i++) {
                uint8_t *q0 = pass ? pl + (size_t)yP * stride + xP + i : pl + (size_t)(yP + i) * stride + xP;
                filter_line(q0, pass ? stride : 1, size, lvl);
            }
        }
    }
}
