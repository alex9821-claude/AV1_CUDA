/* CDEF, spec 7.15. Direction search, strength adjustment, tap sets and rounding follow the spec and were
 * cross-checked against rav1e (src/cdef.rs, BSD-2-Clause + AOM Patent License 1.0; see NOTICE). */
#include "cdef.h"
#include <stdlib.h>

static const int div_table[9] = { 0, 840, 420, 280, 210, 168, 140, 120, 105 };
static const int dirs_tab[8][2][2] = {      /* [dir][k] = {dy, dx} */
    { { -1, 1 }, { -2, 2 } }, { { 0, 1 }, { -1, 2 } }, { { 0, 1 }, { 0, 2 } }, { { 0, 1 }, { 1, 2 } },
    { { 1, 1 }, { 2, 2 } }, { { 1, 0 }, { 2, 1 } }, { { 1, 0 }, { 2, 0 } }, { { 1, 0 }, { 2, -1 } } };
static const int pri_taps[2][2] = { { 4, 2 }, { 3, 3 } }, sec_taps[2][2] = { { 2, 1 }, { 2, 1 } };

static int floorlog2(unsigned v) { int n = 0; while (v >>= 1) n++; return n; }
static int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

static int find_dir(const uint8_t *img, int stride, int32_t *var_out) {
    int cost[8] = { 0 }, partial[8][15] = { { 0 } };
    for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) {
        int x = (int)img[i * stride + j] - 128;
        partial[0][i + j] += x; partial[1][i + j / 2] += x; partial[2][i] += x; partial[3][3 + i - j / 2] += x;
        partial[4][7 + i - j] += x; partial[5][3 - i / 2 + j] += x; partial[6][j] += x; partial[7][i / 2 + j] += x;
    }
    for (int i = 0; i < 8; i++) { cost[2] += partial[2][i] * partial[2][i]; cost[6] += partial[6][i] * partial[6][i]; }
    cost[2] *= div_table[8]; cost[6] *= div_table[8];
    for (int i = 0; i < 7; i++) {
        cost[0] += (partial[0][i] * partial[0][i] + partial[0][14 - i] * partial[0][14 - i]) * div_table[i + 1];
        cost[4] += (partial[4][i] * partial[4][i] + partial[4][14 - i] * partial[4][14 - i]) * div_table[i + 1];
    }
    cost[0] += partial[0][7] * partial[0][7] * div_table[8]; cost[4] += partial[4][7] * partial[4][7] * div_table[8];
    for (int i = 1; i < 8; i += 2) {
        for (int j = 0; j < 5; j++) cost[i] += partial[i][3 + j] * partial[i][3 + j];
        cost[i] *= div_table[8];
        for (int j = 0; j < 3; j++) cost[i] += (partial[i][j] * partial[i][j] + partial[i][10 - j] * partial[i][10 - j]) * div_table[2 * j + 2];
    }
    int best = 0, bc = cost[0];
    for (int d = 1; d < 8; d++) if (cost[d] > bc) { bc = cost[d]; best = d; }      /* first maximum */
    *var_out = (bc - cost[(best + 4) & 7]) >> 10;
    return best;
}

int cdef_analyze(const uint8_t *luma, int stride, const DbInfo *in, CdefDirs *d) {
    d->bw8 = in->mi_cols / 2; d->bh8 = in->mi_rows / 2;
    d->dir = calloc((size_t)d->bw8 * d->bh8, 1); d->var = calloc((size_t)d->bw8 * d->bh8, 4);
    if (!d->dir || !d->var) { cdef_dirs_free(d); return -1; }
    for (int by = 0; by < d->bh8; by++) for (int bx = 0; bx < d->bw8; bx++) {
        size_t i = (size_t)by * d->bw8 + bx;
        d->dir[i] = (uint8_t)find_dir(luma + (size_t)by * 8 * stride + bx * 8, stride, &d->var[i]);
    }
    return 0;
}
void cdef_dirs_free(CdefDirs *d) { free(d->dir); free(d->var); d->dir = NULL; d->var = NULL; }

/* constrain() with the damping shift precomputed (shift = max(0, damping - floorlog2(threshold))) */
static inline int constrain_s(int diff, int threshold, int shift) {
    if (!threshold) return 0;
    int ad = abs(diff), m = threshold - (ad >> shift); m = m < 0 ? 0 : m > ad ? ad : m;
    return diff < 0 ? -m : m;
}

/* filter one n x n block (n = 8 luma, 4 chroma) at plane position (x0,y0); pw/ph = padded plane size */
static void filter_block(uint8_t *out, const uint8_t *in, int stride, int pw, int ph, int x0, int y0, int n,
                         int pri, int sec, int damping, int dir) {
    const int *pt = pri_taps[pri & 1], *st = sec_taps[pri & 1];
    const int pshift = pri ? (damping - floorlog2((unsigned)pri) > 0 ? damping - floorlog2((unsigned)pri) : 0) : 0;
    const int sshift = sec ? (damping - floorlog2((unsigned)sec) > 0 ? damping - floorlog2((unsigned)sec) : 0) : 0;
    const int interior = x0 >= 2 && y0 >= 2 && x0 + n + 2 <= pw && y0 + n + 2 <= ph;   /* every tap is inside the plane */
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
        const int x = in[(size_t)(y0 + i) * stride + x0 + j];
        int sum = 0, mx = x, mn = x;
        for (int k = 0; k < 2; k++) for (int sgn = -1; sgn <= 1; sgn += 2) {
            for (int t = 0; t < 3; t++) {
                const int dd = t == 0 ? dir : t == 1 ? (dir + 2) & 7 : (dir + 6) & 7;
                const int yy = y0 + i + sgn * dirs_tab[dd][k][0], xx = x0 + j + sgn * dirs_tab[dd][k][1];
                if (!interior && (yy < 0 || yy >= ph || xx < 0 || xx >= pw)) continue;    /* outside the filter region: unavailable */
                const int p = in[(size_t)yy * stride + xx];
                sum += (t == 0 ? pt[k] * constrain_s(p - x, pri, pshift) : st[k] * constrain_s(p - x, sec, sshift));
                if (p > mx) mx = p;
                if (p < mn) mn = p;
            }
        }
        out[(size_t)(y0 + i) * stride + x0 + j] = (uint8_t)clampi(x + ((8 + sum - (sum < 0)) >> 4), mn, mx);
    }
}

void cdef_fb(uint8_t *const out[3], const uint8_t *const in[3], const int stride[3], const DbInfo *info,
             const CdefDirs *d, int fbx, int fby, const CdefParams *p, int plane_mask) {
    for (int by = fby * 8; by < fby * 8 + 8 && by < d->bh8; by++) for (int bx = fbx * 8; bx < fbx * 8 + 8 && bx < d->bw8; bx++) {
        const size_t m00 = (size_t)(by * 2) * info->mi_cols + bx * 2;
        if (info->skip[m00] && info->skip[m00 + 1] && info->skip[m00 + info->mi_cols] && info->skip[m00 + info->mi_cols + 1]) continue;
        const size_t bi = (size_t)by * d->bw8 + bx;
        const int ydir = d->dir[bi], var = d->var[bi];
        for (int pl = 0; pl < 3; pl++) {
            if (!(plane_mask >> pl & 1)) continue;
            const int s = pl > 0, n = 8 >> s, pw = (info->mi_cols * 4) >> s, ph = (info->mi_rows * 4) >> s;
            int pri, sec, dir, damping;
            if (pl == 0) {
                pri = p->y_pri; sec = p->y_sec; dir = pri == 0 ? 0 : ydir; damping = p->damping;
                int vs = (var >> 6) ? (floorlog2((unsigned)(var >> 6)) < 12 ? floorlog2((unsigned)(var >> 6)) : 12) : 0;
                pri = var ? (pri * (4 + vs) + 8) >> 4 : 0;
            } else {
                pri = p->uv_pri; sec = p->uv_sec; dir = pri == 0 ? 0 : ydir; damping = p->damping - 1;
            }
            if (!pri && !sec) continue;
            filter_block(out[pl], in[pl], stride[pl], pw, ph, (bx * 8) >> s, (by * 8) >> s, n, pri, sec, damping, dir);
        }
    }
}
