/* Tile writer: partition tree, intra mode info, residual. Mirrors spec 5.11 decode_tile and
 * SVT-AV1 entropy_coding.c. Current tool set: 8x8 blocks, DC_PRED, TX_8X8 DCT_DCT luma
 * (closed-loop, bit-exact recon); chroma predicted only (coded as all-zero residual). */
#include "tile.h"
#include "rangecoder.h"
#include "cdf_tables.h"
#include "qtables.h"
#include "invtx.h"
#include "mc.h"
#include "lr.h"
#include "../include/av1cuda.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { PART_NONE = 0, PART_HORZ, PART_VERT, PART_SPLIT, PART_HORZ_A, PART_HORZ_B, PART_VERT_A, PART_VERT_B,
       PART_HORZ_4, PART_VERT_4 };
static const uint8_t intra_mode_context[INTRA_MODES] = { 0, 1, 2, 3, 4, 4, 4, 4, 3, 0, 1, 2, 0 };
/* av1_nz_map_ctx_offset_8x8 (SVT coefficients.c) */
static const int8_t nz_off8[64] = {
    0, 1, 6, 6, 21, 21, 21, 21, 1, 6, 6, 21, 21, 21, 21, 21, 6, 6, 21, 21, 21, 21, 21, 21, 6, 21, 21, 21, 21, 21, 21, 21,
    21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21 };
/* av1_nz_map_ctx_offset_4x4 (SVT coefficients.c) */
static const int8_t nz_off4[16] = { 0, 1, 6, 6, 1, 6, 6, 21, 6, 6, 21, 21, 6, 21, 21, 21 };
static const int eob_group_start[12] = { 0, 1, 2, 3, 5, 9, 17, 33, 65, 129, 257, 513 };

typedef struct { int16_t r, c; uint8_t inter, newmv; } MiMv;       /* per-mi motion info (ref is always LAST) */
typedef struct { int16_t r, c; int w; } Cand;
typedef struct { Cand s[8]; int n; int newmv_ctx, zero_ctx, ref_ctx; } MvStack;

typedef struct {
    int mi_rows, mi_cols, qctx, dcq, acq;
    MiMv *mvi; uint32_t rng;
    AomCdfProb intra_inter[INTRA_INTER_CONTEXTS][CDF_SIZE(2)];
    AomCdfProb single_ref[REF_CONTEXTS][SINGLE_REFS - 1][CDF_SIZE(2)];
    AomCdfProb newmv[NEWMV_MODE_CONTEXTS][CDF_SIZE(2)], zeromv[GLOBALMV_MODE_CONTEXTS][CDF_SIZE(2)];
    AomCdfProb refmv[REFMV_MODE_CONTEXTS][CDF_SIZE(2)], drl[DRL_MODE_CONTEXTS][CDF_SIZE(2)];
    AomCdfProb inter_ext_tx[EXT_TX_SETS_INTER][EXT_TX_SIZES][CDF_SIZE(TX_TYPES)];
    NmvContext nmv;
    uint8_t *skip, *ymode, *wlog2, *hlog2;                 /* per-mi */
    uint8_t *above_lvl[3], *above_dc[3], *left_lvl[3], *left_dc[3];   /* 4x4-unit contexts */
    ec_enc ec;
    uint16_t scan32[1024], scan16[256], scan8[64], scan4[16];
    AomCdfProb eob1024[PLANE_TYPES][2][CDF_SIZE(11)];
    AomCdfProb eob256[PLANE_TYPES][2][CDF_SIZE(9)];
    AomCdfProb eob16[PLANE_TYPES][2][CDF_SIZE(5)];
    AomCdfProb angle_delta[DIRECTIONAL_MODES][CDF_SIZE(2 * MAX_ANGLE_DELTA + 1)];
    AomCdfProb partition[PARTITION_CONTEXTS][CDF_SIZE(EXT_PARTITION_TYPES)];
    AomCdfProb kf_y[KF_MODE_CONTEXTS][KF_MODE_CONTEXTS][CDF_SIZE(INTRA_MODES)];
    AomCdfProb uv[CFL_ALLOWED_TYPES][INTRA_MODES][CDF_SIZE(UV_INTRA_MODES)];
    AomCdfProb skipc[SKIP_CONTEXTS][CDF_SIZE(2)];
    AomCdfProb ext_tx[EXT_TX_SETS_INTRA][EXT_TX_SIZES][INTRA_MODES][CDF_SIZE(TX_TYPES)];
    AomCdfProb txb_skip[TX_SIZES][TXB_SKIP_CONTEXTS][CDF_SIZE(2)];
    AomCdfProb eob_extra[TX_SIZES][PLANE_TYPES][EOB_COEF_CONTEXTS][CDF_SIZE(2)];
    AomCdfProb eob64[PLANE_TYPES][2][CDF_SIZE(7)];
    AomCdfProb base_eob[TX_SIZES][PLANE_TYPES][SIG_COEF_CONTEXTS_EOB][CDF_SIZE(3)];
    AomCdfProb base[TX_SIZES][PLANE_TYPES][SIG_COEF_CONTEXTS][CDF_SIZE(4)];
    AomCdfProb br[TX_32X32 + 1][PLANE_TYPES][LEVEL_CONTEXTS][CDF_SIZE(BR_CDF_SIZE)];
    AomCdfProb dc_sign[PLANE_TYPES][DC_SIGN_CONTEXTS][CDF_SIZE(2)];
    tile_job *job;
} T;

#define MI(arr, r, c) (arr)[(size_t)(r) * t->mi_cols + (c)]
#define COPYQ(dst, tbl, q) do { _Static_assert(sizeof(dst) == sizeof((tbl)[0]), "cdf size"); memcpy(dst, (tbl)[q], sizeof(dst)); } while (0)

static AomCdfProb elem_prob(const AomCdfProb *icdf, int i) { return (i > 0 ? icdf[i - 1] : CDF_PROB_TOP) - icdf[i]; }

static void write_partition(T *t, int r, int c, int n4, int part) {
    int bsl = 0; while ((1 << bsl) < n4) bsl++;                 /* 8x8 -> 1 ... 64x64 -> 4 */
    int half = n4 >> 1;
    int has_rows = (r + half) < t->mi_rows, has_cols = (c + half) < t->mi_cols;
    int above = r > 0 && MI(t->wlog2, r - 1, c) < bsl;
    int left  = c > 0 && MI(t->hlog2, r, c - 1) < bsl;
    AomCdfProb *cdf = t->partition[(bsl - 1) * 4 + left * 2 + above];
    if (bsl == 1)               ec_symbol(&t->ec, PART_NONE, cdf, 4);
    else if (has_rows && has_cols) ec_symbol(&t->ec, part, cdf, 10);          /* NONE or SPLIT */
    else if (has_cols) {        /* split_or_horz: derived from "vert-alike" mass (matches SVT) */
        AomCdfProb p = elem_prob(cdf, PART_VERT) + elem_prob(cdf, PART_SPLIT) + elem_prob(cdf, PART_HORZ_A) +
                       elem_prob(cdf, PART_VERT_A) + elem_prob(cdf, PART_VERT_B) + elem_prob(cdf, PART_VERT_4);
        AomCdfProb d[3] = { p, 0, 0 }; ec_symbol(&t->ec, 1, d, 2);
    } else if (has_rows) {      /* split_or_vert */
        AomCdfProb p = elem_prob(cdf, PART_HORZ) + elem_prob(cdf, PART_SPLIT) + elem_prob(cdf, PART_HORZ_A) +
                       elem_prob(cdf, PART_HORZ_B) + elem_prob(cdf, PART_VERT_A) + elem_prob(cdf, PART_HORZ_4);
        AomCdfProb d[3] = { p, 0, 0 }; ec_symbol(&t->ec, 1, d, 2);
    }                           /* else: implicit SPLIT */
}

/* ---- forward transform (float; encoder-side only, need not be bit-exact) ---- */
static float DCTM[4][32][32]; static int dct_ready;           /* [0..3] = 4, 8, 16, 32-point */
static void init_dct(void) {
    if (dct_ready) return;
    for (int m = 0; m < 4; m++) {
        int n = 4 << m;
        for (int k = 0; k < n; k++) for (int i = 0; i < n; i++)
            DCTM[m][k][i] = (float)((k ? 1.0 : sqrt(0.5)) * sqrt(2.0 / n) * cos((2 * i + 1) * k * M_PI / (2.0 * n)));
    }
    dct_ready = 1;
}
/* Output is 8x the orthonormal transform: AV1's quantizer-domain coefficient scale for every size (32x32 dequantizes with an extra >>1). */
static void fdct(const int16_t *res, int n, float *out) {
    const float (*D)[32] = DCTM[n == 32 ? 3 : n == 16 ? 2 : n == 8 ? 1 : 0];
    float tmp[1024];
    for (int y = 0; y < n; y++) for (int k = 0; k < n; k++) {
        float s = 0; for (int i = 0; i < n; i++) s += D[k][i] * res[y * n + i]; tmp[y * n + k] = s; }
    for (int k = 0; k < n; k++) for (int l = 0; l < n; l++) {
        float s = 0; for (int i = 0; i < n; i++) s += D[l][i] * tmp[i * n + k]; out[l * n + k] = 8.f * s; }
}

static void gen_scan(uint16_t *out, int n) {                    /* default scan for square tx (spec 5.11.41) */
    int idx = 0;
    for (int d = 0; d < 2 * n - 1; d++) {
        int rlo = d > n - 1 ? d - (n - 1) : 0, rhi = d < n - 1 ? d : n - 1;
        if (d & 1) for (int r = rlo; r <= rhi; r++) out[idx++] = (uint16_t)(r * n + (d - r));
        else       for (int r = rhi; r >= rlo; r--) out[idx++] = (uint16_t)(r * n + (d - r));
    }
}

/* quantized transform block: levels (row-major, row = vertical frequency), dequantized values, eob */
typedef struct { int32_t lv[1024], dq[1024]; int eob; } Q;

static void quantize(T *t, const int16_t *res, int n, Q *q) {
    float co[1024]; fdct(res, n, co);
    const uint16_t *scan = n == 32 ? t->scan32 : n == 16 ? t->scan16 : n == 8 ? t->scan8 : t->scan4;
    memset(q, 0, sizeof *q);
    for (int i = 0; i < n * n; i++) {
        int qq = i == 0 ? t->dcq : t->acq;
        /* Dead-zone quantizer: the zero/one decision is made at 0.75 (rounding offset 0.25) so isolated small coefficients are dropped,
         * higher levels round at 0.48. Tuned with scripts/bdrate.py (a single 0.42 offset: -5..-8% on smooth/static/sub-pel here,
         * +0.7% on the busy edges clip). */
        const float v_ = fabsf(co[i]) / qq;
        int l = v_ < 0.75f ? 0 : (int)floorf(v_ + 0.48f);
        if (l > 0xFFFFF) l = 0xFFFFF;
        q->lv[i] = co[i] < 0 ? -l : l;
        int64_t m = ((int64_t)l * qq) & 0xFFFFFF; if (n == 32) m >>= 1;                 /* dqDenom: 32x32 dequantizes with >> 1 */
        q->dq[i] = co[i] < 0 ? -(int32_t)(m > 32768 ? 32768 : m) : (int32_t)(m > 32767 ? 32767 : m);   /* Dequant clip to 8+bd bits */
    }
    for (int k = n * n - 1; k >= 0; k--) if (q->lv[scan[k]]) { q->eob = k + 1; break; }
}

/* ---- coefficient syntax (spec 5.11.39), mirrors SVT av1_write_coeffs_txb_1d for DCT_DCT 4x4 / 8x8 ---- */
static void write_golomb(ec_enc *e, int level) {
    int x = level + 1, len = 0; while ((x >> len) > 1) len++; len++;
    ec_literal(e, 0, len - 1); ec_literal(e, (uint32_t)x, len);
}

/* Writes one transform block. plane 0 = luma 8x8, plane 1/2 = chroma 4x4. az_ctx is the all_zero context
 * (0 for a luma block the size of its transform, 7 + neighbours for chroma). */
static void write_txb(T *t, int plane, int n, const Q *q, int dc_ctx, int az_ctx, int is_inter, int ymode, int *cul_out, int *dccat_out) {
    const int tx = n == 32 ? 3 : n == 16 ? 2 : n == 8 ? 1 : 0, pt = plane > 0, bwl = n == 32 ? 5 : n == 16 ? 4 : n == 8 ? 3 : 2, npos = n * n, eob = q->eob;
    const uint16_t *scan = n == 32 ? t->scan32 : n == 16 ? t->scan16 : n == 8 ? t->scan8 : t->scan4;
    const int8_t *nzo = n == 32 ? nz_off32 : n == 16 ? nz_off16 : n == 8 ? nz_off8 : nz_off4;
    const int32_t *lv = q->lv;
    int av[1024], cul = 0;
    for (int i = 0; i < npos; i++) av[i] = abs(lv[i]);
    if (eob == 0) { ec_symbol(&t->ec, 1, t->txb_skip[tx][az_ctx], 2); *cul_out = 0; *dccat_out = 0; return; }
    ec_symbol(&t->ec, 0, t->txb_skip[tx][az_ctx], 2);                      /* all_zero = 0 */
    if (plane == 0) {                                                      /* chroma tx type is implied (DCT_DCT) */
        if (n == 32) {
            if (is_inter) ec_symbol(&t->ec, 1, t->inter_ext_tx[3][3], 2);   /* DCT_DCT = symbol 1 of set DCT_IDTX; intra 32x32 is DCT only: nothing coded */
        } else if (n == 16) {
            if (is_inter) ec_symbol(&t->ec, 3, t->inter_ext_tx[2][2], 12); /* DCT_DCT = symbol 3 of set DTT9_IDTX_1DDCT */
            else          ec_symbol(&t->ec, 1, t->ext_tx[2][2][ymode], 5); /* DCT_DCT = symbol 1 of set DTT4_IDTX */
        } else if (is_inter) ec_symbol(&t->ec, 7, t->inter_ext_tx[1][1], 16);   /* DCT_DCT = symbol 7 of set ALL16 */
        else                 ec_symbol(&t->ec, 1, t->ext_tx[1][1][ymode], 7);   /* DCT_DCT = symbol 1 of set DTT4_IDTX_1DDCT, cdf by intra mode */
    }
    int g = 1; while (g < 11 && eob >= eob_group_start[g + 1]) g++;        /* eobPt */
    int extra = eob - eob_group_start[g];
    if (n == 32)     ec_symbol(&t->ec, g - 1, t->eob1024[pt][0], 11);
    else if (n == 16) ec_symbol(&t->ec, g - 1, t->eob256[pt][0], 9);
    else if (n == 8) ec_symbol(&t->ec, g - 1, t->eob64[pt][0], 7);
    else             ec_symbol(&t->ec, g - 1, t->eob16[pt][0], 5);
    if (g > 2) {
        int cnt = g - 3;
        ec_symbol(&t->ec, (extra >> cnt) & 1, t->eob_extra[tx][pt][cnt], 2);
        ec_literal(&t->ec, (uint32_t)extra, cnt);
    }
    for (int c = eob - 1; c >= 0; c--) {
        int pos = scan[c], row = pos >> bwl, col = pos & (n - 1), level = av[pos];
        if (c == eob - 1) {
            int ctx = c == 0 ? 0 : c <= npos / 8 ? 1 : c <= npos / 4 ? 2 : 3;
            ec_symbol(&t->ec, (level < 3 ? level : 3) - 1, t->base_eob[tx][pt][ctx], 3);
        } else {
            static const int dr[5] = { 0, 1, 1, 0, 2 }, dcl[5] = { 1, 0, 1, 2, 0 };
            int mag = 0;
            for (int k = 0; k < 5; k++) {
                int rr = row + dr[k], cc = col + dcl[k];
                if (rr < n && cc < n) { int v = av[rr * n + cc]; mag += v < 3 ? v : 3; }
            }
            int ctx = pos == 0 ? 0 : ((mag + 1) >> 1 < 4 ? (mag + 1) >> 1 : 4) + nzo[pos];
            ec_symbol(&t->ec, level < 3 ? level : 3, t->base[tx][pt][ctx], 4);
        }
        if (level > 2) {
            int mag = 0;
            const int dr[3] = { 0, 1, 1 }, dcl[3] = { 1, 0, 1 };
            for (int k = 0; k < 3; k++) {
                int rr = row + dr[k], cc = col + dcl[k];
                if (rr < n && cc < n) { int v = av[rr * n + cc]; mag += v < 15 ? v : 15; }
            }
            mag = (mag + 1) >> 1; if (mag > 6) mag = 6;
            int ctx = pos == 0 ? mag : (row < 2 && col < 2) ? mag + 7 : mag + 14;
            int base_range = level - 3;
            for (int idx = 0; idx < 12; idx += 3) {
                int k = base_range - idx < 3 ? base_range - idx : 3;
                ec_symbol(&t->ec, k, t->br[tx][pt][ctx], 4);
                if (k < 3) break;
            }
        }
    }
    for (int c = 0; c < eob; c++) {
        int pos = scan[c], level = av[pos];
        if (!level) continue;
        int neg = lv[pos] < 0;
        if (c == 0) ec_symbol(&t->ec, neg, t->dc_sign[pt][dc_ctx], 2);
        else ec_literal(&t->ec, (uint32_t)neg, 1);
        if (level > 14) write_golomb(&t->ec, level - 15);
    }
    for (int i = 0; i < npos; i++) cul += av[i];
    *cul_out = cul > 63 ? 63 : cul;
    *dccat_out = lv[0] < 0 ? 1 : lv[0] > 0 ? 2 : 0;
}

/* ---- shared residual path for intra and inter blocks (recon planes already hold the prediction) ---- */
static int dc_pred(const uint8_t *rec, int rs, int n, int have_a, int have_l) {   /* spec 7.11.2.5 */
    int sum = 0, lg = n == 32 ? 5 : n == 16 ? 4 : n == 8 ? 3 : 2;
    if (have_a) for (int i = 0; i < n; i++) sum += rec[-rs + i];
    if (have_l) for (int i = 0; i < n; i++) sum += rec[i * rs - 1];
    if (have_a && have_l) return (sum + n) >> (lg + 1);
    if (have_a || have_l) return (sum + (n >> 1)) >> lg;
    return 128;
}

/* quantize all three planes of the n4*4 square block at mi (r,c) against the prediction held in recon (luma n4*4,
 * chroma n4*2); no side effects. Returns 1 if every plane quantizes to zero (the block could be skipped). */
static int residual_quant(T *t, int r, int c, int n4, Q q[3]) {
    tile_job *j = t->job;
    for (int p = 0; p < 3; p++) {
        int n = p ? n4 * 2 : n4 * 4, rs = j->recon_stride[p];
        int px = (c * 4) >> (p > 0), py = (r * 4) >> (p > 0);
        int pw = p ? (j->width + 1) >> 1 : j->width, ph = p ? (j->height + 1) >> 1 : j->height;
        const uint8_t *rec = j->recon[p] + (size_t)py * rs + px;
        int16_t res[1024];
        for (int yy = 0; yy < n; yy++) for (int xx = 0; xx < n; xx++) {
            int sx = px + xx < pw ? px + xx : pw - 1, sy = py + yy < ph ? py + yy : ph - 1;
            res[yy * n + xx] = (int16_t)(j->src[p][sy * j->src_stride[p] + sx] - rec[yy * rs + xx]);
        }
        quantize(t, res, n, &q[p]);
    }
    return !(q[0].eob || q[1].eob || q[2].eob);
}

/* quantize and, unless the block is skipped, add the residual into recon; returns the skip flag */
static int do_residual(T *t, int r, int c, int n4, Q q[3]) {
    tile_job *j = t->job;
    int skip = residual_quant(t, r, c, n4, q);
    if (!skip) for (int p = 0; p < 3; p++) if (q[p].eob) {
        int n = p ? n4 * 2 : n4 * 4, rs = j->recon_stride[p];
        uint8_t *rec = j->recon[p] + (size_t)((r * 4) >> (p > 0)) * rs + ((c * 4) >> (p > 0));
        inv_dct_add(q[p].dq, n, rec, rs);
        for (int i = 0; i < n * n; i++) j->nonzero += q[p].lv[i] != 0;
    }
    return skip;
}

/* residual() syntax for one block (luma n4*4 square tx, chroma n4*2) and above/left context update */
static void write_residual(T *t, int r, int c, int n4, const Q q[3], int skip, int is_inter, int ymode) {
    int cul[3] = { 0, 0, 0 }, dcc[3] = { 0, 0, 0 };
    static const int sg[3] = { 0, -1, 1 };
    const int c4 = n4 / 2;                                       /* chroma units */
    if (!skip) {
        int dsum = 0;
        for (int i = 0; i < n4; i++) dsum += sg[t->above_dc[0][c + i]] + sg[t->left_dc[0][r + i]];
        write_txb(t, 0, n4 * 4, &q[0], dsum > 0 ? 2 : dsum < 0 ? 1 : 0, 0, is_inter, ymode, &cul[0], &dcc[0]);
        for (int p = 1; p < 3; p++) {
            int cx = c >> 1, cy = r >> 1, ab = 0, lf = 0, ds = 0;
            for (int i = 0; i < c4; i++) {
                ab |= t->above_lvl[p][cx + i] | t->above_dc[p][cx + i]; lf |= t->left_lvl[p][cy + i] | t->left_dc[p][cy + i];
                ds += sg[t->above_dc[p][cx + i]] + sg[t->left_dc[p][cy + i]];
            }
            write_txb(t, p, n4 * 2, &q[p], ds > 0 ? 2 : ds < 0 ? 1 : 0, 7 + (ab != 0) + (lf != 0), is_inter, 0, &cul[p], &dcc[p]);
        }
    }
    for (int i = 0; i < n4; i++) {
        t->above_lvl[0][c + i] = (uint8_t)cul[0]; t->above_dc[0][c + i] = (uint8_t)dcc[0];
        t->left_lvl[0][r + i] = (uint8_t)cul[0];  t->left_dc[0][r + i] = (uint8_t)dcc[0];
    }
    for (int p = 1; p < 3; p++) for (int i = 0; i < c4; i++) {
        t->above_lvl[p][(c >> 1) + i] = (uint8_t)cul[p]; t->above_dc[p][(c >> 1) + i] = (uint8_t)dcc[p];
        t->left_lvl[p][(r >> 1) + i] = (uint8_t)cul[p];  t->left_dc[p][(r >> 1) + i] = (uint8_t)dcc[p];
    }
}

/* ---- intra luma modes: DC, V, H, SMOOTH, SMOOTH_V, SMOOTH_H, PAETH at 8x8 and 16x16 (V/H with angle delta 0) ---- */
enum { P_DC = 0, P_V = 1, P_H = 2, P_SMOOTH = 9, P_SMOOTH_V = 10, P_SMOOTH_H = 11, P_PAETH = 12 };
static const uint8_t sm_w8[8] = { 255, 197, 146, 105, 73, 50, 37, 32 };
static const uint8_t sm_w32[32] = { 255, 240, 225, 210, 196, 182, 169, 157, 145, 133, 122, 111, 101, 92, 83, 74, 66, 59, 52, 45, 39, 34, 29, 25, 21, 17, 14, 12, 10, 9, 8, 8 };
static const uint8_t sm_w16[16] = { 255, 225, 196, 170, 145, 123, 102, 84, 68, 54, 43, 33, 26, 20, 17, 16 };

/* Hadamard SATD of (source - pred) over an n x n block, as the sum over 8x8 tiles; pred is n*n with stride n. */
static int satd_n(T *t, int x, int y, int n, const uint8_t *pred) {
    tile_job *j = t->job; int total = 0;
    for (int ty = 0; ty < n; ty += 8) for (int tx = 0; tx < n; tx += 8) {
        int m[64];
        for (int yy = 0; yy < 8; yy++) for (int xx = 0; xx < 8; xx++) {
            int sx = x + tx + xx < j->width ? x + tx + xx : j->width - 1, sy = y + ty + yy < j->height ? y + ty + yy : j->height - 1;
            m[yy * 8 + xx] = (int)j->src[0][sy * j->src_stride[0] + sx] - pred[(ty + yy) * n + tx + xx];
        }
        for (int pass = 0; pass < 2; pass++)
            for (int i = 0; i < 8; i++) {
                int *v[8]; for (int k = 0; k < 8; k++) v[k] = pass ? &m[k * 8 + i] : &m[i * 8 + k];
                for (int len = 1; len < 8; len <<= 1)
                    for (int k = 0; k < 8; k += 2 * len) for (int u = k; u < k + len; u++) {
                        int a = *v[u], b = *v[u + len]; *v[u] = a + b; *v[u + len] = a - b; }
            }
        for (int k = 0; k < 64; k++) total += abs(m[k]);
    }
    return total;
}
/* cost in bits of coding `sym` with an inverse-CDF (current adaptive state) */
static float sym_bits(const AomCdfProb *icdf, int sym) {
    int p = (sym ? icdf[sym - 1] : CDF_PROB_TOP) - icdf[sym]; if (p < 1) p = 1;
    return -log2f((float)p / CDF_PROB_TOP);
}

/* Edge arrays per spec 7.11.2: ab[0] = AboveRow[-1], ab[1+i] = AboveRow[i]; left[i] = LeftCol[i] (n samples). */
static void intra_edges(const uint8_t *rec, int rs, int have_a, int have_l, int n, int *ab, int *left) {
    for (int i = 0; i < n; i++) {
        ab[1 + i] = have_a ? rec[-rs + i] : have_l ? rec[-1] : 127;
        left[i] = have_l ? rec[i * rs - 1] : have_a ? rec[-rs] : 129;
    }
    ab[0] = (have_a && have_l) ? rec[-rs - 1] : have_a ? rec[-rs] : have_l ? rec[-1] : 128;
}

static void intra_pred(int mode, int n, const int *ab, const int *left, uint8_t *dst, int ds) {
    const uint8_t *w = n == 32 ? sm_w32 : n == 16 ? sm_w16 : sm_w8;
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
        int v;
        switch (mode) {
        case P_V: v = ab[1 + j]; break;
        case P_H: v = left[i]; break;
        case P_SMOOTH: v = (w[i] * ab[1 + j] + (256 - w[i]) * left[n - 1] + w[j] * left[i] + (256 - w[j]) * ab[n] + 256) >> 9; break;
        case P_SMOOTH_V: v = (w[i] * ab[1 + j] + (256 - w[i]) * left[n - 1] + 128) >> 8; break;
        case P_SMOOTH_H: v = (w[j] * left[i] + (256 - w[j]) * ab[n] + 128) >> 8; break;
        default: {                                              /* PAETH */
            int base = ab[1 + j] + left[i] - ab[0];
            int pl = abs(base - left[i]), pt = abs(base - ab[1 + j]), ptl = abs(base - ab[0]);
            v = (pl <= pt && pl <= ptl) ? left[i] : (pt <= ptl) ? ab[1 + j] : ab[0];
        }
        }
        dst[i * ds + j] = (uint8_t)v;
    }
}

/* Mode decision: Hadamard SATD of the residual + lambda * actual signalling cost. lambda = 1.0 * ac_q was tuned
 * with scripts/bdrate.py on edge/smooth/static/sub-pel clips. Writes the chosen prediction (n*n, stride n) to pred. */
static int choose_intra_mode(T *t, int r, int c, int n, uint8_t *pred) {
    tile_job *j = t->job;
    const int have_a = r > 0, have_l = c > 0, rs0 = j->recon_stride[0], x = c * 4, y = r * 4;
    const uint8_t *rec0 = j->recon[0] + (size_t)y * rs0 + x;
    int ab[33], left[32]; intra_edges(rec0, rs0, have_a, have_l, n, ab, left);
    static const int cand[7] = { P_DC, P_V, P_H, P_SMOOTH, P_SMOOTH_V, P_SMOOTH_H, P_PAETH };
    const float lam = 1.0f * t->acq + 1.f;
    int ctx_a = intra_mode_context[r > 0 ? MI(t->ymode, r - 1, c) : 0], ctx_l = intra_mode_context[c > 0 ? MI(t->ymode, r, c - 1) : 0];
    int ymode = P_DC; float best = 1e30f; uint8_t tmp[1024];
    for (int k = 0; k < 7; k++) {
        if (cand[k] == P_DC) { int pv = dc_pred(rec0, rs0, n, have_a, have_l); memset(tmp, pv, (size_t)n * n); }
        else intra_pred(cand[k], n, ab, left, tmp, n);
        float bits = sym_bits(t->kf_y[ctx_a][ctx_l], cand[k]) + ((cand[k] == P_V || cand[k] == P_H) ? sym_bits(t->angle_delta[cand[k] - 1], 3) : 0.f);
        float cost = satd_n(t, x, y, n, tmp) / 8.f + lam * bits;
        if (cost < best) { best = cost; ymode = cand[k]; memcpy(pred, tmp, (size_t)n * n); }
    }
    return ymode;
}

static void code_block(T *t, int r, int c, int n4) {
    tile_job *j = t->job;
    const int n = n4 * 4, have_a = r > 0, have_l = c > 0;
    for (int p = 1; p < 3; p++) {                               /* chroma: DC prediction */
        int rs = j->recon_stride[p], cn = n4 * 2;
        uint8_t *rec = j->recon[p] + (size_t)(r * 2) * rs + (c * 2);
        int pv = dc_pred(rec, rs, cn, have_a, have_l);
        for (int yy = 0; yy < cn; yy++) memset(rec + (size_t)yy * rs, pv, (size_t)cn);
    }
    uint8_t pred[1024]; int ymode = choose_intra_mode(t, r, c, n, pred);
    const int rs0 = j->recon_stride[0]; uint8_t *rec0 = j->recon[0] + (size_t)(r * 4) * rs0 + c * 4;
    for (int yy = 0; yy < n; yy++) memcpy(rec0 + (size_t)yy * rs0, pred + yy * n, (size_t)n);
    Q q[3]; int skip = do_residual(t, r, c, n4, q);

    int sctx = (r > 0 ? MI(t->skip, r - 1, c) : 0) + (c > 0 ? MI(t->skip, r, c - 1) : 0);
    ec_symbol(&t->ec, skip, t->skipc[sctx], 2);
    int a = intra_mode_context[r > 0 ? MI(t->ymode, r - 1, c) : 0];
    int l = intra_mode_context[c > 0 ? MI(t->ymode, r, c - 1) : 0];
    ec_symbol(&t->ec, ymode, t->kf_y[a][l], INTRA_MODES);
    if (ymode == P_V || ymode == P_H) ec_symbol(&t->ec, 3, t->angle_delta[ymode - 1], 7);   /* angle_delta_y = 0 */
    ec_symbol(&t->ec, 0 /* UV_DC_PRED */, t->uv[1][ymode], UV_INTRA_MODES);               /* CfL allowed up to 32x32 */
    write_residual(t, r, c, n4, q, skip, 0, ymode);
    const int lg = n4 == 8 ? 3 : n4 == 4 ? 2 : 1;
    for (int dr = 0; dr < n4; dr++) for (int dc = 0; dc < n4; dc++) {
        MI(t->skip, r + dr, c + dc) = (uint8_t)skip; MI(t->ymode, r + dr, c + dc) = (uint8_t)ymode;
        MI(t->wlog2, r + dr, c + dc) = (uint8_t)lg; MI(t->hlog2, r + dr, c + dc) = (uint8_t)lg;
    }
}

/* ===================== inter: MV candidate stack (spec 7.10.2, single ref, no temporal/global) ===================== */
#define MVAT(rr, cc) t->mvi[(size_t)(rr) * t->mi_cols + (cc)]
#define REF_CAT_LEVEL 640
static int bw4_at(T *t, int rr, int cc) { return 1 << MI(t->wlog2, rr, cc); }
static int bh4_at(T *t, int rr, int cc) { return 1 << MI(t->hlog2, rr, cc); }

static void add_cand(T *t, MvStack *st, int rr, int cc, int len, int weight, int *match, int *newc) {
    const MiMv *m = &MVAT(rr, cc);
    if (!m->inter) return;
    int i;
    for (i = 0; i < st->n; i++)
        if (st->s[i].r == m->r && st->s[i].c == m->c) { st->s[i].w += weight * len; break; }
    if (i == st->n && st->n < 8) { st->s[i].r = m->r; st->s[i].c = m->c; st->s[i].w = weight * len; st->n++; }
    if (m->newmv && newc) ++*newc;
    ++*match;
}

static void scan_row(T *t, MvStack *st, int r, int c, int bw4, int row_off, int max_row_off, int *processed,
                     int *match, int *newc) {
    int end_mi = bw4 < t->mi_cols - c ? bw4 : t->mi_cols - c; if (end_mi > 16) end_mi = 16;
    int col_off = 0;
    if (abs(row_off) > 1) { col_off = 1; if ((c & 1) && bw4 < 2) col_off--; }
    int step16 = bw4 >= 16;
    for (int i = 0; i < end_mi;) {
        int cc = c + col_off + i, rr = r + row_off;
        if (cc >= t->mi_cols) break;
        int n8w = bw4_at(t, rr, cc), len = bw4 < n8w ? bw4 : n8w;
        if (step16) { len = len > 4 ? len : 4; } else if (abs(row_off) > 1) { len = len > 2 ? len : 2; }
        int weight = 2;
        if (bw4 >= 2 && bw4 <= n8w) {
            int inc = -max_row_off + row_off + 1, bh = bh4_at(t, rr, cc); if (bh < inc) inc = bh;
            if (inc > weight) weight = inc;
            *processed = inc - row_off - 1;
        }
        add_cand(t, st, rr, cc, len, weight, match, newc);
        i += len;
    }
}

static void scan_col(T *t, MvStack *st, int r, int c, int bh4, int col_off, int max_col_off, int *processed,
                     int *match, int *newc) {
    int end_mi = bh4 < t->mi_rows - r ? bh4 : t->mi_rows - r; if (end_mi > 16) end_mi = 16;
    int row_off = 0;
    if (abs(col_off) > 1) { row_off = 1; if ((r & 1) && bh4 < 2) row_off--; }
    int step16 = bh4 >= 16;
    for (int i = 0; i < end_mi;) {
        int rr = r + row_off + i, cc = c + col_off;
        if (rr >= t->mi_rows) break;
        int n8h = bh4_at(t, rr, cc), len = bh4 < n8h ? bh4 : n8h;
        if (step16) { len = len > 4 ? len : 4; } else if (abs(col_off) > 1) { len = len > 2 ? len : 2; }
        int weight = 2;
        if (bh4 >= 2 && bh4 <= n8h) {
            int inc = -max_col_off + col_off + 1, bw = bw4_at(t, rr, cc); if (bw < inc) inc = bw;
            if (inc > weight) weight = inc;
            *processed = inc - col_off - 1;
        }
        add_cand(t, st, rr, cc, len, weight, match, newc);
        i += len;
    }
}

static void scan_blk(T *t, MvStack *st, int r, int c, int ro, int co, int *match, int *newc) {
    int rr = r + ro, cc = c + co;
    if (rr < 0 || cc < 0 || rr >= t->mi_rows || cc >= t->mi_cols) return;     /* is_inside(tile) */
    add_cand(t, st, rr, cc, 2, 2, match, newc);
}

static int has_top_right(int r, int c, int bs) {            /* square blocks, 64x64 superblocks */
    if (bs > 16) return 0;
    int mask_row = r & 15, mask_col = c & 15;
    int has_tr = !((mask_row & bs) && (mask_col & bs));
    while (bs < 16) {
        if (mask_col & bs) { if ((mask_col & (2 * bs)) && (mask_row & (2 * bs))) { has_tr = 0; break; } }
        else break;
        bs <<= 1;
    }
    return has_tr;
}

static int clampi_(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

static void find_mv_stack(T *t, int r, int c, int bw4, int bh4, MvStack *st) {
    memset(st, 0, sizeof *st);
    int bs = bw4 > bh4 ? bw4 : bh4, has_tr = has_top_right(r, c, bs);
    int row_adj = bh4 < 2 && (r & 1), col_adj = bw4 < 2 && (c & 1);
    int max_row = 0, max_col = 0;
    if (r > 0) { max_row = -6 + row_adj; if (bh4 < 2) max_row = -4 + row_adj; max_row = clampi_(max_row, -r, t->mi_rows - r - 1); }
    if (c > 0) { max_col = -6 + col_adj; if (bw4 < 2) max_col = -4 + col_adj; max_col = clampi_(max_col, -c, t->mi_cols - c - 1); }
    int proc_r = 0, proc_c = 0, row_match = 0, col_match = 0, newc = 0, dummy = 0;
    if (abs(max_row) >= 1) scan_row(t, st, r, c, bw4, -1, max_row, &proc_r, &row_match, &newc);
    if (abs(max_col) >= 1) scan_col(t, st, r, c, bh4, -1, max_col, &proc_c, &col_match, &newc);
    if (has_tr) scan_blk(t, st, r, c, -1, bw4, &row_match, &newc);
    int nearest_match = (row_match > 0) + (col_match > 0);
    for (int i = 0; i < st->n; i++) st->s[i].w += REF_CAT_LEVEL;
    scan_blk(t, st, r, c, -1, -1, &row_match, &dummy);
    for (int idx = 2; idx <= 3; idx++) {
        int ro = -(idx << 1) + 1 + row_adj, co = -(idx << 1) + 1 + col_adj;
        if (abs(ro) <= abs(max_row) && abs(ro) > proc_r) scan_row(t, st, r, c, bw4, ro, max_row, &proc_r, &row_match, &dummy);
        if (abs(co) <= abs(max_col) && abs(co) > proc_c) scan_col(t, st, r, c, bh4, co, max_col, &proc_c, &col_match, &dummy);
    }
    int total = (row_match > 0) + (col_match > 0), ctx = 0;
    switch (nearest_match) {
    case 0: if (total >= 1) ctx |= 1; if (total == 1) ctx |= 1 << 4; else if (total >= 2) ctx |= 2 << 4; break;
    case 1: ctx |= newc > 0 ? 2 : 3; if (total == 1) ctx |= 3 << 4; else if (total >= 2) ctx |= 4 << 4; break;
    default: ctx |= newc >= 1 ? 4 : 5; ctx |= 5 << 4; break;
    }
    st->newmv_ctx = ctx & 7; st->zero_ctx = (ctx >> 3) & 1; st->ref_ctx = (ctx >> 4) & 15;
    for (int len = st->n; len > 0;) {                          /* bubble sort by weight, stable like SVT/libaom */
        int nr = 0;
        for (int i = 1; i < len; i++)
            if (st->s[i - 1].w < st->s[i].w) { Cand tmp = st->s[i - 1]; st->s[i - 1] = st->s[i]; st->s[i] = tmp; nr = i; }
        len = nr;
    }
    /* (libaom's single-ref "extra search" adds only MVs not yet in the stack; with a single reference
     *  and no intra neighbours every candidate is already present, so it is a no-op here.) */
    int bw = bw4 * 4, bh = bh4 * 4;
    int l = -(c * 4 * 8) - bw * 8 - 128, rt = (t->mi_cols - bw4 - c) * 4 * 8 + bw * 8 + 128;
    int tp = -(r * 4 * 8) - bh * 8 - 128, bt = (t->mi_rows - bh4 - r) * 4 * 8 + bh * 8 + 128;
    for (int i = 0; i < st->n; i++) { st->s[i].c = (int16_t)clampi_(st->s[i].c, l, rt); st->s[i].r = (int16_t)clampi_(st->s[i].r, tp, bt); }
}

/* ===================== inter: MV syntax ===================== */
static void write_mv_comp(T *t, NmvComponent *cc, int v) {
    int sign = v < 0, z = abs(v) - 1;                           /* v is even and nonzero: hp bit is implied 1 */
    int cls = z < 16 ? 0 : (31 - __builtin_clz((unsigned)z)) - 3;
    int offset = z - (cls ? (8 << cls) : 0), d = offset >> 3, fr = (offset >> 1) & 3;
    ec_symbol(&t->ec, sign, cc->sign_cdf, 2);
    ec_symbol(&t->ec, cls, cc->classes_cdf, MV_CLASSES);
    if (cls == 0) ec_symbol(&t->ec, d, cc->class0_cdf, CLASS0_SIZE);
    else for (int i = 0; i < cls; i++) ec_symbol(&t->ec, (d >> i) & 1, cc->bits_cdf[i], 2);
    ec_symbol(&t->ec, fr, cls == 0 ? cc->class0_fp_cdf[d] : cc->fp_cdf, MV_FP_SIZE);
}

static void write_mv_diff(T *t, int dr, int dc) {
    int joint = dr == 0 ? (dc == 0 ? 0 : 1) : (dc == 0 ? 2 : 3);   /* ZERO, HNZVZ, HZVNZ, HNZVNZ */
    ec_symbol(&t->ec, joint, t->nmv.joints_cdf, MV_JOINTS);
    if (joint == 2 || joint == 3) write_mv_comp(t, &t->nmv.comps[0], dr);
    if (joint == 1 || joint == 3) write_mv_comp(t, &t->nmv.comps[1], dc);
}

static uint32_t rnd(T *t) { t->rng = t->rng * 1664525u + 1013904223u; return t->rng >> 8; }

static int sad_n(T *t, int x, int y, int n, const uint8_t *pred) {
    tile_job *j = t->job; int s = 0;
    for (int yy = 0; yy < n; yy++) for (int xx = 0; xx < n; xx++) {
        int sx = x + xx < j->width ? x + xx : j->width - 1, sy = y + yy < j->height ? y + yy : j->height - 1;
        s += abs((int)j->src[0][sy * j->src_stride[0] + sx] - pred[yy * n + xx]);
    }
    return s;
}

static int mv_bits(int dr, int dc) {                            /* rough rate proxy for mode decision */
    int b = 2;
    if (dr) b += 3 + 2 * (32 - __builtin_clz((unsigned)abs(dr) >> 2 | 1));
    if (dc) b += 3 + 2 * (32 - __builtin_clz((unsigned)abs(dc) >> 2 | 1));
    return b;
}

enum { M_NEW, M_GLOBAL, M_NEAREST, M_NEAR };
static int drl_ctx(const MvStack *st, int idx) {         /* av1_drl_ctx */
    int a = st->s[idx].w >= REF_CAT_LEVEL, b = st->s[idx + 1].w >= REF_CAT_LEVEL;
    return (a && b) ? 0 : a ? 1 : !b ? 2 : 0;
}
/* inter_frame_mode_info() for a single-reference inter block: skip, is_inter, reference, mode, MV. */
static void write_inter_mode_info(T *t, int r, int c, int skip, const MvStack *st, int mode, int ref_idx, int mvr, int mvc) {
    /* ---- syntax: inter_frame_mode_info ---- */
    int sctx = (r > 0 ? MI(t->skip, r - 1, c) : 0) + (c > 0 ? MI(t->skip, r, c - 1) : 0);
    ec_symbol(&t->ec, skip, t->skipc[sctx], 2);
    int au = r > 0, al = c > 0, ai = au && !MVAT(r - 1, c).inter, li = al && !MVAT(r, c - 1).inter;
    int ictx = (au && al) ? ((li && ai) ? 3 : (li || ai)) : (au || al) ? 2 * (au ? ai : li) : 0;
    ec_symbol(&t->ec, 1, t->intra_inter[ictx], 2);                                    /* is_inter */
    int nlast = (au && !ai) + (al && !li), rctx = nlast > 0 ? 2 : 1;                  /* ref_count_ctx(n, 0) */
    ec_symbol(&t->ec, 0, t->single_ref[rctx][0], 2);                                  /* single_ref_p1 = 0 (LAST..GOLDEN) */
    ec_symbol(&t->ec, 0, t->single_ref[rctx][2], 2);                                  /* single_ref_p3 = 0 (LAST/LAST2) */
    ec_symbol(&t->ec, 0, t->single_ref[rctx][3], 2);                                  /* single_ref_p4 = 0 (LAST) */
    ec_symbol(&t->ec, mode == M_NEW ? 0 : 1, t->newmv[st->newmv_ctx], 2);
    if (mode != M_NEW) {
        ec_symbol(&t->ec, mode == M_GLOBAL ? 0 : 1, t->zeromv[st->zero_ctx], 2);
        if (mode != M_GLOBAL) {
            ec_symbol(&t->ec, mode == M_NEAR ? 1 : 0, t->refmv[st->ref_ctx], 2);       /* NEARESTMV / NEARMV */
            if (mode == M_NEAR) for (int idx = 1; idx < 3; idx++) if (st->n > idx + 1) {   /* drl_mode: RefMvIdx 1..3 */
                ec_symbol(&t->ec, ref_idx > idx, t->drl[drl_ctx(st, idx)], 2);
                if (ref_idx == idx) break;
            }
        }
    } else {
        for (int idx = 0; idx < 2; idx++) if (st->n > idx + 1) {                       /* drl_mode: RefMvIdx 0..2 */
            ec_symbol(&t->ec, ref_idx > idx, t->drl[drl_ctx(st, idx)], 2);
            if (ref_idx == idx) break;
        }
        int pr = ref_idx < st->n ? st->s[ref_idx].r : 0, pc = ref_idx < st->n ? st->s[ref_idx].c : 0;
        write_mv_diff(t, mvr - pr, mvc - pc);
    }
}

/* Classify an MV against the candidate stack: picks the cheapest way to signal it and returns a rate estimate (bits). */
static int classify_mv(const MvStack *st, int mvr, int mvc, int *mode, int *ref_idx) {
    if (mvr == 0 && mvc == 0) { *mode = M_GLOBAL; *ref_idx = 0; return 1; }
    for (int k = 0; k < st->n && k < 4; k++)
        if (st->s[k].r == mvr && st->s[k].c == mvc) { *ref_idx = k; *mode = k ? M_NEAR : M_NEAREST; return k ? 3 + k : 2; }
    int best = 1 << 30, bi = 0, lim = st->n < 3 ? st->n : 3; if (lim < 1) lim = 1;
    for (int k = 0; k < lim; k++) {
        int pr = k < st->n ? st->s[k].r : 0, pc = k < st->n ? st->s[k].c : 0;
        int b = mv_bits(mvr - pr, mvc - pc) + k;
        if (b < best) { best = b; bi = k; }
    }
    *mode = M_NEW; *ref_idx = bi; return 6 + best;
}

static void code_block_inter(T *t, int r, int c, int n4) {
    tile_job *j = t->job;
    const int sz = n4 * 4, lg = n4 == 8 ? 3 : n4 == 4 ? 2 : 1;
    const int x = c * 4, y = r * 4, rs = j->recon_stride[0];
    uint8_t *rec = j->recon[0] + (size_t)y * rs + x;
    MvStack st; find_mv_stack(t, r, c, n4, n4, &st);
    int mvr = 0, mvc = 0, mode = M_GLOBAL, ref_idx = 0;
    const int nlim = st.n < 4 ? st.n : 4;
    if (j->debug_random_mv) {                       /* test mode: arbitrary MVs, stack entries and predictors */
        uint32_t k = rnd(t) % 10;
        if (k < 2) { mvr = mvc = 0; }
        else if (k < 5 && nlim) { int i = (int)(rnd(t) % (uint32_t)nlim); mvr = st.s[i].r; mvc = st.s[i].c; }
        else { int rg = k < 8 ? 40 : 300; mvr = ((int)(rnd(t) % (2 * rg + 1)) - rg) * 2; mvc = ((int)(rnd(t) % (2 * rg + 1)) - rg) * 2; }
        classify_mv(&st, mvr, mvc, &mode, &ref_idx);
        if (mode == M_NEW && st.n) ref_idx = (int)(rnd(t) % (uint32_t)(st.n < 3 ? st.n : 3));   /* any predictor is legal */
    } else {
        int cr[10], cc[10], nc = 0;                 /* candidates: zero, stack entries, full-pel motion search */
        cr[nc] = 0; cc[nc++] = 0;
        for (int k = 0; k < nlim; k++) { cr[nc] = st.s[k].r; cc[nc++] = st.s[k].c; }
        if (j->me_mvx[0]) {                         /* open-loop motion: this 8x8 and its 16x16 parent */
            for (int lv = lg - 1; lv < lg + 1; lv++) {         /* this block's size and its parent */
                int bn4 = 2 << lv, bi = (r / bn4) * j->me_gw[lv] + (c / bn4);
                cr[nc] = j->me_mvy[lv][bi] * 8; cc[nc++] = j->me_mvx[lv][bi] * 8;
            }
        }
        const int lam = t->acq / 16 + 1;           /* SAD units per estimated bit; acq/8 over-weighted vector cost (acq/16: static -2.5%, sub-pel -4.4%, no regressions) */
        int best = 1 << 30;
        uint8_t p8[1024];
#define EVAL(R, C) do { int m_, i_; int bits_ = classify_mv(&st, (R), (C), &m_, &i_); \
            mc_block(j->ref[0], j->ref_stride[0], j->width, j->height, x, y, sz, sz, (R), (C), 0, 0, p8, sz); \
            int cost_ = sad_n(t, x, y, sz, p8) + lam * bits_; \
            if (cost_ < best) { best = cost_; mvr = (R); mvc = (C); } } while (0)
        for (int k = 0; k < nc; k++) EVAL(cr[k], cc[k]);
        for (int step = 4; step >= 2; step >>= 1) {     /* quarter-pel refinement: 1/2 pel then 1/4 pel, 8 neighbours */
            int br = mvr, bc = mvc;
            for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
                if (!dy && !dx) continue;
                int R = br + dy * step, C = bc + dx * step;
                if (abs(R) < 8000 && abs(C) < 8000) EVAL(R, C);
            }
        }
#undef EVAL
        classify_mv(&st, mvr, mvc, &mode, &ref_idx);
    }
    /* prediction: luma into recon, chroma into recon (chroma residual is not coded yet) */
    mc_block(j->ref[0], j->ref_stride[0], j->width, j->height, x, y, sz, sz, mvr, mvc, 0, 0, rec, rs);
    for (int p = 1; p < 3; p++)
        mc_block(j->ref[p], j->ref_stride[p], (j->width + 1) >> 1, (j->height + 1) >> 1, x >> 1, y >> 1, sz / 2, sz / 2, mvr, mvc, 1, 1,
                 j->recon[p] + (size_t)(y >> 1) * j->recon_stride[p] + (x >> 1), j->recon_stride[p]);
    Q q[3]; int skip = do_residual(t, r, c, n4, q);

    write_inter_mode_info(t, r, c, skip, &st, mode, ref_idx, mvr, mvc);
    write_residual(t, r, c, n4, q, skip, 1, 0);
    for (int dr = 0; dr < n4; dr++) for (int dc = 0; dc < n4; dc++) {
        MI(t->skip, r + dr, c + dc) = (uint8_t)skip; MI(t->ymode, r + dr, c + dc) = 0;
        MI(t->wlog2, r + dr, c + dc) = (uint8_t)lg; MI(t->hlog2, r + dr, c + dc) = (uint8_t)lg;
        MiMv *m = &MVAT(r + dr, c + dc); m->inter = 1; m->r = (int16_t)mvr; m->c = (int16_t)mvc; m->newmv = mode == M_NEW;
    }
    j->inter_blocks++; j->skip_blocks += skip;
    j->newmv_blocks += mode == M_NEW; j->nearest_blocks += mode == M_NEAREST || mode == M_NEAR; j->zero_blocks += mode == M_GLOBAL;
}

/* ===================== large (16/32/64) inter blocks without residual ===================== */
static void reset_ctx(T *t, int r, int c, int n4) {            /* reset_block_context for a skipped block */
    for (int i = 0; i < n4; i++) {
        t->above_lvl[0][c + i] = t->above_dc[0][c + i] = 0; t->left_lvl[0][r + i] = t->left_dc[0][r + i] = 0; }
    for (int p = 1; p < 3; p++) for (int i = 0; i < n4 / 2; i++) {
        t->above_lvl[p][(c >> 1) + i] = t->above_dc[p][(c >> 1) + i] = 0;
        t->left_lvl[p][(r >> 1) + i] = t->left_dc[p][(r >> 1) + i] = 0; }
}

typedef struct { int ok, mvr, mvc; MvStack st; } LargeDec;

static void predict_inter(T *t, int x, int y, int w, int h, int mvr, int mvc) {      /* luma + chroma into recon */
    tile_job *j = t->job;
    mc_block(j->ref[0], j->ref_stride[0], j->width, j->height, x, y, w, h, mvr, mvc, 0, 0,
             j->recon[0] + (size_t)y * j->recon_stride[0] + x, j->recon_stride[0]);
    for (int p = 1; p < 3; p++)
        mc_block(j->ref[p], j->ref_stride[p], (j->width + 1) >> 1, (j->height + 1) >> 1, x >> 1, y >> 1, w >> 1, h >> 1, mvr, mvc, 1, 1,
                 j->recon[p] + (size_t)(y >> 1) * j->recon_stride[p] + (x >> 1), j->recon_stride[p]);
}

/* Decide whether the n4 x n4 block at (r,c) can be one inter block with no residual: a single motion vector
 * must predict it so well that every 8x8 transform block would quantize to zero anyway (so quality is
 * unchanged). On success the prediction is left in recon. */
static LargeDec decide_large(T *t, int r, int c, int n4) {
    tile_job *j = t->job; LargeDec d; memset(&d, 0, sizeof d);
    if (!j->is_inter || r + n4 > t->mi_rows || c + n4 > t->mi_cols) return d;
    find_mv_stack(t, r, c, n4, n4, &d.st);
    const int x = c * 4, y = r * 4, size = n4 * 4;
    if (j->debug_random_mv) {                                   /* test mode: random MV, residual dropped */
        if (rnd(t) % 3) return d;
        uint32_t k = rnd(t) % 4;
        if (k == 0) { d.mvr = d.mvc = 0; }
        else if (k == 1 && d.st.n) { d.mvr = d.st.s[0].r; d.mvc = d.st.s[0].c; }
        else { d.mvr = ((int)(rnd(t) % 161) - 80) * 2; d.mvc = ((int)(rnd(t) % 161) - 80) * 2; }
        predict_inter(t, x, y, size, size, d.mvr, d.mvc); d.ok = 1; return d;
    }
    int cr[3], cc[3], nc = 0;
    cr[nc] = 0; cc[nc++] = 0;
    if (d.st.n) { cr[nc] = d.st.s[0].r; cc[nc++] = d.st.s[0].c; }
    if (j->me_mvx[0]) {                                         /* open-loop motion measured at this block size */
        int lv = 0; while ((2 << lv) < n4) lv++;                /* n4 4/8/16 -> level 1/2/3 */
        int bi = (r / n4) * j->me_gw[lv] + (c / n4);
        cr[nc] = j->me_mvy[lv][bi] * 8; cc[nc++] = j->me_mvx[lv][bi] * 8;
    }
    for (int k = 0; k < nc; k++) {
        predict_inter(t, x, y, size, size, cr[k], cc[k]);
        int zero = 1;
        for (int rr = r; rr < r + n4 && zero; rr += 2) for (int c2 = c; c2 < c + n4 && zero; c2 += 2) {
            Q q[3]; zero = residual_quant(t, rr, c2, 2, q);
        }
        if (zero) { d.mvr = cr[k]; d.mvc = cc[k]; d.ok = 1; return d; }
    }
    return d;
}

static void emit_large(T *t, int r, int c, int n4, const LargeDec *d) {
    int pr = d->st.n ? d->st.s[0].r : 0, pc = d->st.n ? d->st.s[0].c : 0;
    int mode = (d->mvr == 0 && d->mvc == 0) ? M_GLOBAL : (d->st.n && d->mvr == pr && d->mvc == pc) ? M_NEAREST : M_NEW;
    write_inter_mode_info(t, r, c, 1, &d->st, mode, 0, d->mvr, d->mvc);
    reset_ctx(t, r, c, n4);
    int lg = 0; while ((1 << lg) < n4) lg++;
    for (int dr = 0; dr < n4; dr++) for (int dc = 0; dc < n4; dc++) {
        MI(t->skip, r + dr, c + dc) = 1; MI(t->ymode, r + dr, c + dc) = 0;
        MI(t->wlog2, r + dr, c + dc) = (uint8_t)lg; MI(t->hlog2, r + dr, c + dc) = (uint8_t)lg;
        MiMv *m = &MVAT(r + dr, c + dc); m->inter = 1; m->r = (int16_t)d->mvr; m->c = (int16_t)d->mvc; m->newmv = mode == M_NEW;
    }
    tile_job *j = t->job;
    j->inter_blocks++; j->skip_blocks++; j->large_blocks++;
    j->newmv_blocks += mode == M_NEW; j->nearest_blocks += mode == M_NEAREST || mode == M_NEAR; j->zero_blocks += mode == M_GLOBAL;
}

/* rough bit estimate of a quantized transform block, used to compare one 16x16 transform against four 8x8 ones */
static float est_bits(const Q *q, int n) {
    if (!q->eob) return 1.f;
    float b = 4.f + log2f((float)q->eob + 1.f);
    for (int i = 0; i < n * n; i++) if (q->lv[i]) b += 2.f + 2.f * log2f(1.f + (float)abs(q->lv[i]));
    return b;
}

/* Code the n4 x n4 block at (r,c) as ONE inter block (one MV, one square luma transform, half-size chroma transforms) instead of
 * splitting? Only where the motion is uniform (all four half-size children carry this block's vector), so the split path would use
 * the same MV and the comparison of estimated residual bits (one transform vs four, plus per-block overhead) is fair. */
static int prefer_coded_n(T *t, int r, int c, int n4) {
    tile_job *j = t->job;
    if (!j->is_inter || r + n4 > t->mi_rows || c + n4 > t->mi_cols) return 0;
    if (j->debug_random_mv) return rnd(t) % 3 == 0;                 /* test mode: exercise the syntax often */
    const int lv = n4 == 8 ? 2 : 1, h4 = n4 / 2;                    /* level of this block size; children are one level down */
    if (!j->me_mvx[lv]) return 0;
    const int bi = (r / n4) * j->me_gw[lv] + (c / n4), mx = j->me_mvx[lv][bi], my = j->me_mvy[lv][bi];
    for (int i = 0; i < 2; i++) for (int k = 0; k < 2; k++) {
        int b0 = (r / h4 + i) * j->me_gw[lv - 1] + (c / h4 + k);
        if (j->me_mvx[lv - 1][b0] != mx || j->me_mvy[lv - 1][b0] != my) return 0;
    }
    predict_inter(t, c * 4, r * 4, n4 * 4, n4 * 4, my * 8, mx * 8);
    Q qb[3], qs[3]; residual_quant(t, r, c, n4, qb);
    float bb = 8.f, bs = 4 * 8.f;
    for (int p = 0; p < 3; p++) bb += est_bits(&qb[p], p ? n4 * 2 : n4 * 4);
    for (int i = 0; i < 2; i++) for (int k = 0; k < 2; k++) {
        residual_quant(t, r + i * h4, c + k * h4, h4, qs);
        for (int p = 0; p < 3; p++) bs += est_bits(&qs[p], p ? h4 * 2 : h4 * 4);
    }
    return bb < bs;
}

/* residual of the luma n x n block at (x,y) against a prediction buffer (stride ps), quantized */
static void quant_from_pred(T *t, int x, int y, int n, const uint8_t *pred, int ps, Q *q) {
    tile_job *j = t->job; int16_t res[1024];
    for (int yy = 0; yy < n; yy++) for (int xx = 0; xx < n; xx++) {
        int sx = x + xx < j->width ? x + xx : j->width - 1, sy = y + yy < j->height ? y + yy : j->height - 1;
        res[yy * n + xx] = (int16_t)(j->src[0][sy * j->src_stride[0] + sx] - pred[yy * ps + xx]);
    }
    quantize(t, res, n, q);
}

/* Intra frames: code the n4 x n4 block as one block (one transform) instead of four half-size blocks? Compared with the SAME
 * prediction, so only the transform size differs: estimated residual bits of one transform against four, plus per-block overhead.
 * The split path can also choose per-block modes, which this estimate ignores, so it is favoured by a tuned factor. */
static int prefer_intra_n(T *t, int r, int c, int n4) {
    tile_job *j = t->job;
    if (j->is_inter || r + n4 > t->mi_rows || c + n4 > t->mi_cols) return 0;
    if (j->debug_random_mv) return rnd(t) % 3 == 0;                 /* test mode: exercise the syntax often */
    const int n = n4 * 4, h = n / 2;
    uint8_t pred[1024]; choose_intra_mode(t, r, c, n, pred);
    Q *qb = malloc(sizeof(Q)), *qs = malloc(sizeof(Q));
    if (!qb || !qs) { free(qb); free(qs); return 0; }
    quant_from_pred(t, c * 4, r * 4, n, pred, n, qb);
    float b_big = 10.f + est_bits(qb, n), b_small = 4 * 10.f;
    for (int i = 0; i < 2; i++) for (int k = 0; k < 2; k++) {
        quant_from_pred(t, c * 4 + k * h, r * 4 + i * h, h, pred + i * h * n + k * h, n, qs);
        b_small += est_bits(qs, h);
    }
    free(qb); free(qs);
    /* factors tuned with scripts/bdrate.py: 16x16 vs 8x8 at 0.8; 32x32 vs 16x16 at 0.7 (0.8 gained more on smooth content but
     * regressed the busy edges clip by 4%, 0.65 gave up too much) */
    return b_big < b_small * (n == 32 ? 0.7f : 0.8f);
}

static void decode_partition(T *t, int r, int c, int n4) {
    if (r >= t->mi_rows || c >= t->mi_cols) return;
    if (n4 > 2) {
        LargeDec d = decide_large(t, r, c, n4);
        if (d.ok) { write_partition(t, r, c, n4, PART_NONE); emit_large(t, r, c, n4, &d); return; }
    }
    if (n4 == 4 || n4 == 8) {                                   /* one coded block with a 16x16 / 32x32 transform instead of splitting */
        if (prefer_intra_n(t, r, c, n4)) { write_partition(t, r, c, n4, PART_NONE); code_block(t, r, c, n4); return; }
        if (prefer_coded_n(t, r, c, n4)) { write_partition(t, r, c, n4, PART_NONE); code_block_inter(t, r, c, n4); return; }
    }
    write_partition(t, r, c, n4, n4 == 2 ? PART_NONE : PART_SPLIT);
    if (n4 == 2) { if (t->job->is_inter) code_block_inter(t, r, c, 2); else code_block(t, r, c, 2); return; }
    int h = n4 >> 1;
    decode_partition(t, r, c, h); decode_partition(t, r, c + h, h);
    decode_partition(t, r + h, c, h); decode_partition(t, r + h, c + h, h);
}

struct tile_ctx { ec_log log; int adapt; };

int tile_begin(tile_job *j, tile_ctx **outctx) {
    init_dct();
    T *t = calloc(1, sizeof *t); if (!t) return AV1C_ERR_ALLOC;
    t->job = j; t->mi_cols = 2 * ((j->width + 7) >> 3); t->mi_rows = 2 * ((j->height + 7) >> 3);
    size_t n = (size_t)t->mi_rows * t->mi_cols;
    t->skip = calloc(n, 4); t->ymode = t->skip + n; t->wlog2 = t->ymode + n; t->hlog2 = t->wlog2 + n;
    t->mvi = calloc(n, sizeof(MiMv)); t->rng = j->seed * 2654435761u + 12345u;
    for (int p = 0; p < 3; p++) {
        t->above_lvl[p] = calloc(t->mi_cols + 2, 1); t->above_dc[p] = calloc(t->mi_cols + 2, 1);
        t->left_lvl[p] = calloc(t->mi_rows + 2, 1);  t->left_dc[p] = calloc(t->mi_rows + 2, 1);
    }
    t->qctx = j->qindex <= 20 ? 0 : j->qindex <= 60 ? 1 : j->qindex <= 120 ? 2 : 3;
    t->dcq = dc_qlookup[j->qindex]; t->acq = ac_qlookup[j->qindex];
    gen_scan(t->scan32, 32); gen_scan(t->scan16, 16); gen_scan(t->scan8, 8); gen_scan(t->scan4, 4);
    memcpy(t->partition, default_partition_cdf, sizeof t->partition);
    memcpy(t->kf_y, default_kf_y_mode_cdf, sizeof t->kf_y);
    memcpy(t->uv, default_uv_mode_cdf, sizeof t->uv);
    memcpy(t->skipc, default_skip_cdfs, sizeof t->skipc);
    memcpy(t->angle_delta, default_angle_delta_cdf, sizeof t->angle_delta);
    memcpy(t->ext_tx, default_intra_ext_tx_cdf, sizeof t->ext_tx);
    memcpy(t->intra_inter, default_intra_inter_cdf, sizeof t->intra_inter);
    memcpy(t->single_ref, default_single_ref_cdf, sizeof t->single_ref);
    memcpy(t->newmv, default_newmv_cdf, sizeof t->newmv); memcpy(t->zeromv, default_zeromv_cdf, sizeof t->zeromv);
    memcpy(t->refmv, default_refmv_cdf, sizeof t->refmv); memcpy(t->drl, default_drl_cdf, sizeof t->drl);
    memcpy(t->inter_ext_tx, default_inter_ext_tx_cdf, sizeof t->inter_ext_tx);
    t->nmv = default_nmv_context;
    int q = t->qctx;
    COPYQ(t->txb_skip, av1_default_txb_skip_cdfs, q);
    COPYQ(t->eob_extra, av1_default_eob_extra_cdfs, q);
    COPYQ(t->eob64, av1_default_eob_multi64_cdfs, q);
    COPYQ(t->eob16, av1_default_eob_multi16_cdfs, q);
    COPYQ(t->eob256, av1_default_eob_multi256_cdfs, q);
    COPYQ(t->eob1024, av1_default_eob_multi1024_cdfs, q);
    COPYQ(t->base_eob, av1_default_coeff_base_eob_multi_cdfs, q);
    COPYQ(t->base, av1_default_coeff_base_multi_cdfs, q);
    COPYQ(t->br, av1_default_coeff_lps_multi_cdfs, q);
    COPYQ(t->dc_sign, av1_default_dc_sign_cdfs, q);
    tile_ctx *tc = calloc(1, sizeof *tc);
    if (!tc || ec_init(&t->ec, 16)) { free(tc); free(t->mvi); free(t->skip); free(t); return AV1C_ERR_ALLOC; }
    tc->adapt = j->adapt;
    t->ec.log = &tc->log;                                        /* record symbols; they are range-coded by tile_finish */
    t->ec.adapt = j->adapt; j->nonzero = 0; j->inter_blocks = j->skip_blocks = j->newmv_blocks = j->nearest_blocks = j->zero_blocks = j->large_blocks = 0;
    for (int sr = 0; sr < t->mi_rows; sr += 16)
        for (int sc = 0; sc < t->mi_cols; sc += 16) { ec_log_marker(&t->ec, sr, sc); decode_partition(t, sr, sc, 16); }
    j->out_mi = malloc(n * 4);
    if (j->out_mi) {
        memcpy(j->out_mi, t->wlog2, n); memcpy(j->out_mi + n, t->hlog2, n); memcpy(j->out_mi + 2 * n, t->skip, n);
        for (size_t i = 0; i < n; i++) j->out_mi[3 * n + i] = t->mvi[i].inter;
    }
    int err = t->ec.err ? AV1C_ERR_ALLOC : 0;
    free(t->ec.pre);
    for (int p = 0; p < 3; p++) { free(t->above_lvl[p]); free(t->above_dc[p]); free(t->left_lvl[p]); free(t->left_dc[p]); }
    free(t->mvi); free(t->skip); free(t);
    if (err) { ec_log_free(&tc->log); free(tc); return err; }
    *outctx = tc; return 0;
}

void tile_abort(tile_ctx *tc) { if (tc) { ec_log_free(&tc->log); free(tc); } }

typedef struct { ec_enc *ec; LrSyntax st; const LrPlan *lp; } LrMarker;
static void lr_marker(void *u, int r, int c) { LrMarker *m = u; lr_write_sb(m->ec, &m->st, m->lp, r, c); }

int tile_finish(tile_ctx *tc, const struct LrPlan *lr, uint8_t **out, size_t *size) {
    ec_enc ec;
    if (ec_init(&ec, tc->log.n * 4 + 4096)) { tile_abort(tc); return AV1C_ERR_ALLOC; }
    ec.adapt = tc->adapt;
    LrMarker mk; memset(&mk, 0, sizeof mk); mk.ec = &ec; mk.lp = lr; lr_syntax_init(&mk.st);
    const int has_lr = lr && (lr->type[0] || lr->type[1] || lr->type[2]);
    ec_replay(&ec, &tc->log, has_lr ? lr_marker : NULL, &mk);
    *out = ec_finish(&ec, size);
    tile_abort(tc);
    return *out ? 0 : AV1C_ERR_ALLOC;
}

int tile_encode(tile_job *j, uint8_t **out, size_t *size) {
    tile_ctx *tc; int r = tile_begin(j, &tc);
    return r ? r : tile_finish(tc, NULL, out, size);
}
