/* Loop restoration, Wiener filter. Stripe geometry, sample fetch rules and rounding follow spec 7.17 and were
 * cross-checked against rav1e (src/lrf.rs, BSD-2-Clause + AOM Patent License 1.0; see NOTICE). */
#include "lr.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const int tap_min[3] = { -5, -23, -17 }, tap_max[3] = { 10, 8, 46 }, tap_mid[3] = { 3, -7, 15 }, tap_k[3] = { 1, 2, 3 };

static int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }
static int count_units(int size, int frame) { int n = (frame + (size >> 1)) / size; return n > 0 ? n : 1; }

int lr_plan_init(LrPlan *lp, int w, int h, int unit_shift, int uv_shift) {
    memset(lp, 0, sizeof *lp);
    lp->w = w; lp->h = h; lp->unit_shift = unit_shift; lp->uv_shift = uv_shift;
    for (int p = 0; p < 3; p++) {
        const int s = p > 0, pw = (w + s) >> s, ph = (h + s) >> s;
        lp->size[p] = (64 << unit_shift) >> (p ? uv_shift : 0);
        lp->cols[p] = count_units(lp->size[p], pw); lp->rows[p] = count_units(lp->size[p], ph);
        size_t n = (size_t)lp->cols[p] * lp->rows[p];
        lp->use[p] = calloc(n, 1); lp->coef[p] = calloc(n, sizeof *lp->coef[p]);
        if (!lp->use[p] || !lp->coef[p]) { lr_plan_free(lp); return -1; }
    }
    return 0;
}
void lr_plan_free(LrPlan *lp) {
    for (int p = 0; p < 3; p++) { free(lp->use[p]); free(lp->coef[p]); lp->use[p] = NULL; lp->coef[p] = NULL; }
}

/* ---- the filter ---- */
/* Filters rows [y0,y1) x columns [x0,x1) of one plane that lie in one stripe (stripe rows stripe_start..stripe_end in
 * plane coordinates; stripe 0 starts above the frame). cdef = CDEF output, deb = deblocked frame. Sample fetch (7.17.6):
 * clamp to the true plane, then rows above/below the stripe come from the deblocked frame, at most 2 rows away. */
static void wiener_region(const uint8_t *cdef, const uint8_t *deb, int stride, int pw, int ph, int x0, int x1, int y0, int y1,
                          int stripe_start, int stripe_end, const int8_t c[2][3], uint8_t *out, int ostride, int32_t *inter) {
    int vf[7], hf[7];
    for (int i = 0; i < 3; i++) { vf[i] = vf[6 - i] = c[0][i]; hf[i] = hf[6 - i] = c[1][i]; }
    vf[3] = 128 - 2 * (c[0][0] + c[0][1] + c[0][2]); hf[3] = 128 - 2 * (c[1][0] + c[1][1] + c[1][2]);
    const int w = x1 - x0, rows = (y1 - y0) + 6;
    for (int r = 0; r < rows; r++) {
        int y = clampi(y0 - 3 + r, 0, ph - 1); const uint8_t *src;
        if (y < stripe_start) { y = y > stripe_start - 2 ? y : stripe_start - 2; src = deb; }
        else if (y > stripe_end) { y = y < stripe_end + 2 ? y : stripe_end + 2; src = deb; }
        else src = cdef;
        const uint8_t *row = src + (size_t)y * stride;
        for (int x = 0; x < w; x++) {
            int sum = 0;
            for (int t = 0; t < 7; t++) sum += hf[t] * row[clampi(x0 + x + t - 3, 0, pw - 1)];
            inter[r * w + x] = clampi((sum + 4) >> 3, -2048, 6143);          /* InterRound0 = 3, clip to [-offset, limit - offset] */
        }
    }
    for (int y = 0; y < y1 - y0; y++) for (int x = 0; x < w; x++) {
        int sum = 0;
        for (int t = 0; t < 7; t++) sum += vf[t] * inter[(y + t) * w + x];
        out[(size_t)(y0 + y) * ostride + x0 + x] = (uint8_t)clampi((sum + 1024) >> 11, 0, 255);   /* InterRound1 = 11 */
    }
}

static void unit_rect(const LrPlan *lp, int p, int ur, int uc, int *x0, int *x1, int *y0, int *y1) {
    const int s = p > 0, size = lp->size[p], pw = (lp->w + s) >> s, ph = (lp->h + s) >> s, voff = 8 >> s;
    *x0 = uc * size; *x1 = uc == lp->cols[p] - 1 ? pw : (uc + 1) * size;
    *y0 = ur == 0 ? 0 : ur * size - voff; *y1 = ur == lp->rows[p] - 1 ? ph : (ur + 1) * size - voff;
}

/* filter a whole plane with one coefficient set (used by the search) or, with coefs == NULL, per unit as decided in lp */
static void wiener_plane(const LrPlan *lp, int p, const uint8_t *deb, const uint8_t *cdef, int stride, uint8_t *out,
                         int ostride, const int8_t (*coefs)[3], int32_t *inter) {
    const int s = p > 0, pw = (lp->w + s) >> s, ph = (lp->h + s) >> s, size = lp->size[p], cols = lp->cols[p];
    for (int n = 0;; n++) {
        const int start = (-8 + 64 * n) >> s, end = start + (64 >> s) - 1;
        const int y0 = start > 0 ? start : 0, y1 = end + 1 < ph ? end + 1 : ph;
        if (y0 >= ph) break;
        const int ur = (y0 + (8 >> s)) / size < lp->rows[p] - 1 ? (y0 + (8 >> s)) / size : lp->rows[p] - 1;
        for (int uc = 0; uc < cols; uc++) {
            const int ui = ur * cols + uc;
            if (!coefs && !lp->use[p][ui]) continue;
            const int x0 = uc * size, x1 = uc == cols - 1 ? pw : (uc + 1) * size;
            wiener_region(cdef, deb, stride, pw, ph, x0, x1, y0, y1, start, end, coefs ? (const int8_t(*)[3])coefs : (const int8_t(*)[3])lp->coef[p][ui], out, ostride, inter);
        }
    }
}

/* ---- encoder: least-squares Wiener estimation (separable, symmetric, applied horizontally then vertically) ---- */
static void solve(double A[3][3], double b[3], int n, double x[3]) {                 /* n = 2 or 3, tiny Gaussian elimination */
    double M[3][4];
    for (int i = 0; i < n; i++) { for (int j = 0; j < n; j++) M[i][j] = A[i][j]; M[i][i] += 1e-3 * (A[i][i] + 1.0); M[i][n] = b[i]; }
    for (int i = 0; i < n; i++) {
        int piv = i; for (int r = i + 1; r < n; r++) if (fabs(M[r][i]) > fabs(M[piv][i])) piv = r;
        if (piv != i) for (int j = 0; j <= n; j++) { double t = M[i][j]; M[i][j] = M[piv][j]; M[piv][j] = t; }
        if (fabs(M[i][i]) < 1e-12) { for (int k = 0; k < 3; k++) x[k] = 0; return; }
        for (int r = i + 1; r < n; r++) { double f = M[r][i] / M[i][i]; for (int j = i; j <= n; j++) M[r][j] -= f * M[i][j]; }
    }
    for (int i = n - 1; i >= 0; i--) { double v = M[i][n]; for (int j = i + 1; j < n; j++) v -= M[i][j] * x[j]; x[i] = v / M[i][i]; }
    for (int i = n; i < 3; i++) x[i] = 0;
}

static void estimate(const uint8_t *cdef, int stride, const uint8_t *src, int sstride, int pw, int ph, int chroma, int8_t out[2][3]) {
    const int nk = chroma ? 2 : 3;                                                    /* chroma: outermost tap fixed to 0 */
    double A[3][3] = { { 0 } }, b[3] = { 0 }, sol[3];
    float *u = malloc((size_t)pw * ph * sizeof *u); if (!u) { memset(out, 0, 6); return; }
    int8_t q[3];
    for (int pass = 1; pass >= 0; pass--) {                                           /* horizontal first, then vertical on its output */
        memset(A, 0, sizeof A); memset(b, 0, sizeof b);
        for (int y = 0; y < ph; y++) for (int x = 0; x < pw; x++) {
            double base = pass ? cdef[(size_t)y * stride + x] : u[(size_t)y * pw + x], f[3];
            for (int k = 1; k <= 3; k++) {
                double a, bb;
                if (pass) { a = cdef[(size_t)y * stride + clampi(x + k, 0, pw - 1)]; bb = cdef[(size_t)y * stride + clampi(x - k, 0, pw - 1)]; }
                else      { a = u[(size_t)clampi(y + k, 0, ph - 1) * pw + x]; bb = u[(size_t)clampi(y - k, 0, ph - 1) * pw + x]; }
                f[k - 1] = a + bb - 2 * base;
            }
            double r = src[(size_t)y * sstride + x] - base;
            for (int i = 0; i < nk; i++) { b[i] += r * f[i]; for (int j = 0; j < nk; j++) A[i][j] += f[i] * f[j]; }
        }
        solve(A, b, nk, sol);
        /* sol[k-1] * 128 is the tap at distance k; out taps are ordered outermost first: [0] = dist 3, [1] = dist 2, [2] = dist 1 */
        int8_t t[3]; for (int k = 0; k < 3; k++) t[2 - k] = (int8_t)clampi((int)lrint(sol[k] * 128.0), tap_min[2 - k], tap_max[2 - k]);
        if (chroma) t[0] = 0;
        memcpy(q, t, 3); memcpy(out[pass], t, 3);
        if (pass) {                                                                   /* u = horizontally filtered cdef */
            for (int y = 0; y < ph; y++) for (int x = 0; x < pw; x++) {
                double base = cdef[(size_t)y * stride + x], acc = 0;
                for (int k = 1; k <= 3; k++)
                    acc += t[3 - k] * (cdef[(size_t)y * stride + clampi(x + k, 0, pw - 1)] + cdef[(size_t)y * stride + clampi(x - k, 0, pw - 1)] - 2 * base);
                u[(size_t)y * pw + x] = (float)(base + acc / 128.0);
            }
        }
    }
    free(u);
}

static double region_sse(const uint8_t *a, int as, const uint8_t *b, int bs, int x0, int x1, int y0, int y1) {
    double se = 0;
    for (int y = y0; y < y1; y++) for (int x = x0; x < x1; x++) { double d = (double)a[(size_t)y * as + x] - b[(size_t)y * bs + x]; se += d * d; }
    return se;
}

void lr_search_apply(LrPlan *lp, const uint8_t *const deb[3], uint8_t *const cdef[3], const int stride[3],
                     const uint8_t *const src[3], const int src_stride[3], int acq) {
    /* per-unit rate term: ~14 bits (flag + coefficients) at lambda = 0.002 * acq^2 per bit; 5..60 bits/unit were swept with
     * scripts/bdrate.py and 14 gave the best balance across smooth/sub-pel/static/edges content */
    const double thr = 0.002 * acq * acq * 14.0;                                       /* ~14 bits per unit at lambda = 0.002 * acq^2 per bit */
    for (int p = 0; p < 3; p++) {
        const int s = p > 0, pw = (lp->w + s) >> s, ph = (lp->h + s) >> s;
        lp->type[p] = 0;
        int8_t cf[2][3]; estimate(cdef[p], stride[p], src[p], src_stride[p], pw, ph, p > 0, cf);
        if (!cf[0][0] && !cf[0][1] && !cf[0][2] && !cf[1][0] && !cf[1][1] && !cf[1][2]) continue;
        uint8_t *tmp = malloc((size_t)stride[p] * ph); int32_t *inter = malloc((size_t)(64 + 8) * pw * sizeof *inter);
        if (!tmp || !inter) { free(tmp); free(inter); continue; }
        memcpy(tmp, cdef[p], (size_t)stride[p] * ph);
        wiener_plane(lp, p, deb[p], cdef[p], stride[p], tmp, stride[p], (const int8_t(*)[3])cf, inter);
        int any = 0;
        for (int ur = 0; ur < lp->rows[p]; ur++) for (int uc = 0; uc < lp->cols[p]; uc++) {
            int x0, x1, y0, y1; unit_rect(lp, p, ur, uc, &x0, &x1, &y0, &y1);
            const double sn = region_sse(cdef[p], stride[p], src[p], src_stride[p], x0, x1, y0, y1);
            const double sf = region_sse(tmp, stride[p], src[p], src_stride[p], x0, x1, y0, y1);
            const int ui = ur * lp->cols[p] + uc, use = sf + thr < sn;
            lp->use[p][ui] = (uint8_t)use; memcpy(lp->coef[p][ui], cf, sizeof cf); any |= use;
            if (use) for (int y = y0; y < y1; y++) memcpy(cdef[p] + (size_t)y * stride[p] + x0, tmp + (size_t)y * stride[p] + x0, (size_t)(x1 - x0));
        }
        lp->type[p] = any ? 2 : 0;
        free(tmp); free(inter);
    }
}

/* ---- syntax ---- */
static int floor_log2(int v) { int n = 0; while (v >>= 1) n++; return n; }
static int recenter_nonneg(int r, int v) { return v > (r << 1) ? v : v >= r ? (v - r) << 1 : ((r - v) << 1) - 1; }
static int recenter_finite_nonneg(int n, int r, int v) { return (r << 1) <= n ? recenter_nonneg(r, v) : recenter_nonneg(n - 1 - r, n - 1 - v); }
static void write_quniform(ec_enc *ec, int n, int v) {
    if (n <= 1) return;
    int l = floor_log2(n) + 1, m = (1 << l) - n;
    if (v < m) ec_literal(ec, (uint32_t)v, l - 1);
    else { ec_literal(ec, (uint32_t)(m + ((v - m) >> 1)), l - 1); ec_literal(ec, (uint32_t)((v - m) & 1), 1); }
}
static void write_subexpfin(ec_enc *ec, int n, int k, int v) {
    int i = 0, mk = 0;
    for (;;) {
        int b = i ? k + i - 1 : k, a = 1 << b;
        if (n <= mk + 3 * a) { write_quniform(ec, n - mk, v - mk); return; }
        int t = v >= mk + a; ec_literal(ec, (uint32_t)t, 1);
        if (t) { i++; mk += a; } else { ec_literal(ec, (uint32_t)(v - mk), b); return; }
    }
}

void lr_syntax_init(LrSyntax *st) {
    static const uint16_t def_use_wiener[3] = { 32768 - 11570, 0, 0 };                /* SVT-AV1 default_wiener_restore_cdf = AOM_CDF2(11570) */
    memcpy(st->use_wiener, def_use_wiener, sizeof def_use_wiener);
    for (int p = 0; p < 3; p++) for (int pass = 0; pass < 2; pass++) for (int j = 0; j < 3; j++) st->ref[p][pass][j] = (int8_t)tap_mid[j];
}

void lr_write_sb(ec_enc *ec, LrSyntax *st, const LrPlan *lp, int r, int c) {           /* spec read_lr for a 64x64 superblock */
    for (int p = 0; p < 3; p++) {
        if (!lp->type[p]) continue;
        const int s = p > 0, size = lp->size[p], unit4 = 4 >> s;
        const int r0 = (r * unit4 + size - 1) / size, r1 = lp->rows[p] < ((r + 16) * unit4 + size - 1) / size ? lp->rows[p] : ((r + 16) * unit4 + size - 1) / size;
        const int c0 = (c * unit4 + size - 1) / size, c1 = lp->cols[p] < ((c + 16) * unit4 + size - 1) / size ? lp->cols[p] : ((c + 16) * unit4 + size - 1) / size;
        for (int ur = r0; ur < r1; ur++) for (int uc = c0; uc < c1; uc++) {
            const int ui = ur * lp->cols[p] + uc, use = lp->use[p][ui];
            ec_symbol(ec, use, st->use_wiener, 2);                                    /* use_wiener */
            if (!use) continue;
            for (int pass = 0; pass < 2; pass++) for (int j = p ? 1 : 0; j < 3; j++) {
                const int v = lp->coef[p][ui][pass][j];
                const int n = tap_max[j] + 1 - tap_min[j];
                write_subexpfin(ec, n, tap_k[j], recenter_finite_nonneg(n, st->ref[p][pass][j] - tap_min[j], v - tap_min[j]));
                st->ref[p][pass][j] = (int8_t)v;
            }
        }
    }
}
