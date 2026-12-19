/* Tile writer: partition tree, intra mode info, residual. Mirrors spec 5.11 decode_tile and
 * SVT-AV1 entropy_coding.c. Current tool set: 8x8 blocks, DC_PRED, TX_8X8 DCT_DCT luma
 * (closed-loop, bit-exact recon); chroma predicted only (coded as all-zero residual). */
#include "tile.h"
#include "rangecoder.h"
#include "cdf_tables.h"
#include "qtables.h"
#include "invtx.h"
#include "mc.h"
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
    uint8_t scan8[64];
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

static void write_partition(T *t, int r, int c, int n4) {
    int bsl = 0; while ((1 << bsl) < n4) bsl++;                 /* 8x8 -> 1 ... 64x64 -> 4 */
    int half = n4 >> 1;
    int has_rows = (r + half) < t->mi_rows, has_cols = (c + half) < t->mi_cols;
    int above = r > 0 && MI(t->wlog2, r - 1, c) < bsl;
    int left  = c > 0 && MI(t->hlog2, r, c - 1) < bsl;
    AomCdfProb *cdf = t->partition[(bsl - 1) * 4 + left * 2 + above];
    if (bsl == 1)               ec_symbol(&t->ec, PART_NONE, cdf, 4);
    else if (has_rows && has_cols) ec_symbol(&t->ec, PART_SPLIT, cdf, 10);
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
static float DCT8[8][8]; static int dct_ready;
static void init_dct(void) {
    if (dct_ready) return;
    for (int k = 0; k < 8; k++) for (int n = 0; n < 8; n++)
        DCT8[k][n] = (float)((k ? 1.0 : sqrt(0.5)) * 0.5 * cos((2 * n + 1) * k * M_PI / 16.0));
    dct_ready = 1;
}
/* Output scaled x8 vs orthonormal: that is AV1's coefficient scale for 8x8 (see ROADMAP notes). */
static void fdct8(const int16_t *res, float *out) {
    float tmp[64];
    for (int y = 0; y < 8; y++) for (int k = 0; k < 8; k++) {
        float s = 0; for (int n = 0; n < 8; n++) s += DCT8[k][n] * res[y * 8 + n]; tmp[y * 8 + k] = s; }
    for (int k = 0; k < 8; k++) for (int l = 0; l < 8; l++) {
        float s = 0; for (int n = 0; n < 8; n++) s += DCT8[l][n] * tmp[n * 8 + k]; out[l * 8 + k] = 8.f * s; }
}

/* ---- coefficient syntax (spec 5.11.39), mirrors SVT av1_write_coeffs_txb_1d for 8x8 luma DCT_DCT ---- */
static void write_golomb(ec_enc *e, int level) {
    int x = level + 1, len = 0; while ((x >> len) > 1) len++; len++;
    ec_literal(e, 0, len - 1); ec_literal(e, (uint32_t)x, len);
}

static int write_luma_txb(T *t, const int32_t *lv, int eob, int dc_ctx, int is_inter, int *cul_out, int *dccat_out) {
    const int tx = 1, pt = 0, bwl = 3;                   /* TX_8X8: txSzCtx 1, luma, 8 wide */
    int av[64], cul = 0;
    for (int i = 0; i < 64; i++) av[i] = abs(lv[i]);
    ec_symbol(&t->ec, 0, t->txb_skip[tx][0], 2);          /* all_zero = 0 (ctx 0: block == tx size) */
    if (is_inter) ec_symbol(&t->ec, 7, t->inter_ext_tx[1][1], 16);   /* inter_tx_type: DCT_DCT is symbol 7 of set ALL16 */
    else          ec_symbol(&t->ec, 1, t->ext_tx[1][1][0], 7);       /* intra_tx_type: DCT_DCT is symbol 1 of set DTT4_IDTX_1DDCT */
    int g = 1; while (g < 11 && eob >= eob_group_start[g + 1]) g++;     /* eobPt */
    int extra = eob - eob_group_start[g];
    ec_symbol(&t->ec, g - 1, t->eob64[pt][0], 7);
    if (g > 2) {
        int cnt = g - 3;
        ec_symbol(&t->ec, (extra >> cnt) & 1, t->eob_extra[tx][pt][cnt], 2);
        ec_literal(&t->ec, (uint32_t)extra, cnt);
    }
    for (int c = eob - 1; c >= 0; c--) {
        int pos = t->scan8[c], row = pos >> bwl, col = pos & 7, level = av[pos];
        if (c == eob - 1) {
            int ctx = c == 0 ? 0 : c <= 8 ? 1 : c <= 16 ? 2 : 3;
            ec_symbol(&t->ec, (level < 3 ? level : 3) - 1, t->base_eob[tx][pt][ctx], 3);
        } else {
            static const int dr[5] = { 0, 1, 1, 0, 2 }, dcl[5] = { 1, 0, 1, 2, 0 };
            int mag = 0;
            for (int k = 0; k < 5; k++) {
                int rr = row + dr[k], cc = col + dcl[k];
                if (rr < 8 && cc < 8) { int v = av[rr * 8 + cc]; mag += v < 3 ? v : 3; }
            }
            int ctx = pos == 0 ? 0 : ((mag + 1) >> 1 < 4 ? (mag + 1) >> 1 : 4) + nz_off8[pos];
            ec_symbol(&t->ec, level < 3 ? level : 3, t->base[tx][pt][ctx], 4);
        }
        if (level > 2) {
            int mag = 0;
            const int dr[3] = { 0, 1, 1 }, dcl[3] = { 1, 0, 1 };
            for (int k = 0; k < 3; k++) {
                int rr = row + dr[k], cc = col + dcl[k];
                if (rr < 8 && cc < 8) { int v = av[rr * 8 + cc]; mag += v < 15 ? v : 15; }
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
        int pos = t->scan8[c], level = av[pos];
        if (!level) continue;
        int neg = lv[pos] < 0;
        if (c == 0) ec_symbol(&t->ec, neg, t->dc_sign[pt][dc_ctx], 2);
        else ec_literal(&t->ec, (uint32_t)neg, 1);
        if (level > 14) write_golomb(&t->ec, level - 15);
    }
    for (int i = 0; i < 64; i++) cul += av[i];
    *cul_out = cul > 63 ? 63 : cul;
    *dccat_out = lv[0] < 0 ? 1 : lv[0] > 0 ? 2 : 0;
    return 0;
}

static void code_block(T *t, int r, int c) {
    tile_job *j = t->job;
    const int x = c * 4, y = r * 4, rs = j->recon_stride[0];
    uint8_t *rec = j->recon[0] + (size_t)y * rs + x;
    int have_a = r > 0, have_l = c > 0;
    /* DC_PRED (spec 7.11.2.5) from reconstructed neighbours */
    int sum = 0, pv;
    if (have_a) for (int i = 0; i < 8; i++) sum += rec[-rs + i];
    if (have_l) for (int i = 0; i < 8; i++) sum += rec[i * rs - 1];
    pv = (have_a && have_l) ? (sum + 8) >> 4 : (have_a || have_l) ? (sum + 4) >> 3 : 128;
    int16_t res[64]; float co[64]; int32_t lv[64] = { 0 }, dq[64] = { 0 };
    for (int yy = 0; yy < 8; yy++) for (int xx = 0; xx < 8; xx++) {
        int sx = x + xx < j->width ? x + xx : j->width - 1, sy = y + yy < j->height ? y + yy : j->height - 1;
        res[yy * 8 + xx] = (int16_t)(j->src[0][sy * j->src_stride[0] + sx] - pv);
    }
    fdct8(res, co);
    int eob = 0;
    for (int i = 0; i < 64; i++) {
        int q = i == 0 ? t->dcq : t->acq;
        int l = (int)floorf(fabsf(co[i]) / q + 0.42f);
        if (l > 0xFFFFF) l = 0xFFFFF;
        lv[i] = co[i] < 0 ? -l : l;
        dq[i] = (int32_t)(((int64_t)l * q) & 0xFFFFFF) * (co[i] < 0 ? -1 : 1);
    }
    for (int k = 63; k >= 0; k--) if (lv[t->scan8[k]]) { eob = k + 1; break; }
    int skip = eob == 0;
    for (int yy = 0; yy < 8; yy++) memset(rec + (size_t)yy * rs, pv, 8);       /* prediction */
    if (!skip) { inv_dct_add(dq, 8, rec, rs); for (int i = 0; i < 64; i++) j->nonzero += lv[i] != 0; }

    int sctx = (r > 0 ? MI(t->skip, r - 1, c) : 0) + (c > 0 ? MI(t->skip, r, c - 1) : 0);
    ec_symbol(&t->ec, skip, t->skipc[sctx], 2);
    int a = intra_mode_context[r > 0 ? MI(t->ymode, r - 1, c) : 0];
    int l = intra_mode_context[c > 0 ? MI(t->ymode, r, c - 1) : 0];
    ec_symbol(&t->ec, 0 /* DC_PRED */, t->kf_y[a][l], INTRA_MODES);
    ec_symbol(&t->ec, 0 /* UV_DC_PRED */, t->uv[1][0], UV_INTRA_MODES);   /* CfL allowed for 8x8 */

    int cul = 0, dcc = 0;
    if (!skip) {
        int dsum = 0; static const int sg[3] = { 0, -1, 1 };
        for (int i = 0; i < 2; i++) dsum += sg[t->above_dc[0][c + i]] + sg[t->left_dc[0][r + i]];
        write_luma_txb(t, lv, eob, dsum > 0 ? 2 : dsum < 0 ? 1 : 0, 0, &cul, &dcc);
        for (int p = 1; p < 3; p++) {                       /* chroma 4x4: all_zero = 1 */
            int cx = c >> 1, cy = r >> 1;
            int ab = t->above_lvl[p][cx] | t->above_dc[p][cx], lf = t->left_lvl[p][cy] | t->left_dc[p][cy];
            ec_symbol(&t->ec, 1, t->txb_skip[0][7 + (ab != 0) + (lf != 0)], 2);
        }
    }
    for (int i = 0; i < 2; i++) {                           /* context update / reset_block_context */
        t->above_lvl[0][c + i] = (uint8_t)cul; t->above_dc[0][c + i] = (uint8_t)dcc;
        t->left_lvl[0][r + i] = (uint8_t)cul;  t->left_dc[0][r + i] = (uint8_t)dcc;
    }
    for (int p = 1; p < 3; p++) {
        t->above_lvl[p][c >> 1] = t->above_dc[p][c >> 1] = 0; t->left_lvl[p][r >> 1] = t->left_dc[p][r >> 1] = 0; }
    for (int dr = 0; dr < 2; dr++) for (int dc = 0; dc < 2; dc++) {
        MI(t->skip, r + dr, c + dc) = (uint8_t)skip; MI(t->ymode, r + dr, c + dc) = 0;
        MI(t->wlog2, r + dr, c + dc) = 1; MI(t->hlog2, r + dr, c + dc) = 1;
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

static int sad8(T *t, int x, int y, const uint8_t *pred) {
    tile_job *j = t->job; int s = 0;
    for (int yy = 0; yy < 8; yy++) for (int xx = 0; xx < 8; xx++) {
        int sx = x + xx < j->width ? x + xx : j->width - 1, sy = y + yy < j->height ? y + yy : j->height - 1;
        s += abs((int)j->src[0][sy * j->src_stride[0] + sx] - pred[yy * 8 + xx]);
    }
    return s;
}

static int mv_bits(int dr, int dc) {                            /* rough rate proxy for mode decision */
    int b = 2;
    if (dr) b += 3 + 2 * (32 - __builtin_clz((unsigned)abs(dr) >> 2 | 1));
    if (dc) b += 3 + 2 * (32 - __builtin_clz((unsigned)abs(dc) >> 2 | 1));
    return b;
}

static void code_block_inter(T *t, int r, int c) {
    tile_job *j = t->job;
    const int x = c * 4, y = r * 4, rs = j->recon_stride[0];
    uint8_t *rec = j->recon[0] + (size_t)y * rs + x;
    MvStack st; find_mv_stack(t, r, c, 2, 2, &st);
    int pr = st.n ? st.s[0].r : 0, pc = st.n ? st.s[0].c : 0;
    /* candidate MVs (1/8 pel, all even): zero, nearest, motion-search result; test mode picks randomly */
    int cr[4], cc[4], nc = 0;
    cr[nc] = 0; cc[nc++] = 0;
    if (st.n) { cr[nc] = pr; cc[nc++] = pc; }
    if (j->me_mvx) { int bi = (r >> 2) * j->me_bw + (c >> 2); cr[nc] = j->me_mvy[bi] * 8; cc[nc++] = j->me_mvx[bi] * 8; }
    int mvr = 0, mvc = 0;
    if (j->debug_random_mv) {
        uint32_t k = rnd(t) % 10;
        if (k < 2) { mvr = mvc = 0; }
        else if (k < 4 && st.n) { mvr = pr; mvc = pc; }
        else { int rg = k < 8 ? 40 : 300; mvr = ((int)(rnd(t) % (2 * rg + 1)) - rg) * 2; mvc = ((int)(rnd(t) % (2 * rg + 1)) - rg) * 2; }
    } else {
        int best = 1 << 30; uint8_t p8[64];
        int lam = t->acq / 8 + 1;
        for (int k = 0; k < nc; k++) {
            mc_block(j->ref[0], j->ref_stride[0], j->width, j->height, x, y, 8, 8, cr[k], cc[k], 0, 0, p8, 8);
            int cost = sad8(t, x, y, p8) + lam * ((cr[k] == 0 && cc[k] == 0) ? 1 : (st.n && cr[k] == pr && cc[k] == pc) ? 2 : mv_bits(cr[k] - pr, cc[k] - pc));
            if (cost < best) { best = cost; mvr = cr[k]; mvc = cc[k]; }
        }
    }
    enum { M_NEW, M_GLOBAL, M_NEAREST };
    int mode = (mvr == 0 && mvc == 0) ? M_GLOBAL : (st.n && mvr == pr && mvc == pc) ? M_NEAREST : M_NEW;
    /* prediction: luma into recon, chroma into recon (chroma residual is not coded yet) */
    mc_block(j->ref[0], j->ref_stride[0], j->width, j->height, x, y, 8, 8, mvr, mvc, 0, 0, rec, rs);
    for (int p = 1; p < 3; p++)
        mc_block(j->ref[p], j->ref_stride[p], (j->width + 1) >> 1, (j->height + 1) >> 1, x >> 1, y >> 1, 4, 4, mvr, mvc, 1, 1,
                 j->recon[p] + (size_t)(y >> 1) * j->recon_stride[p] + (x >> 1), j->recon_stride[p]);
    int16_t res[64]; float co[64]; int32_t lv[64] = { 0 }, dq[64] = { 0 };
    for (int yy = 0; yy < 8; yy++) for (int xx = 0; xx < 8; xx++) {
        int sx = x + xx < j->width ? x + xx : j->width - 1, sy = y + yy < j->height ? y + yy : j->height - 1;
        res[yy * 8 + xx] = (int16_t)(j->src[0][sy * j->src_stride[0] + sx] - rec[yy * rs + xx]);
    }
    fdct8(res, co);
    int eob = 0;
    for (int i = 0; i < 64; i++) {
        int q = i == 0 ? t->dcq : t->acq;
        int l = (int)floorf(fabsf(co[i]) / q + 0.42f); if (l > 0xFFFFF) l = 0xFFFFF;
        lv[i] = co[i] < 0 ? -l : l;
        dq[i] = (int32_t)(((int64_t)l * q) & 0xFFFFFF) * (co[i] < 0 ? -1 : 1);
    }
    for (int k = 63; k >= 0; k--) if (lv[t->scan8[k]]) { eob = k + 1; break; }
    int skip = eob == 0;
    if (!skip) { inv_dct_add(dq, 8, rec, rs); for (int i = 0; i < 64; i++) j->nonzero += lv[i] != 0; }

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
    ec_symbol(&t->ec, mode == M_NEW ? 0 : 1, t->newmv[st.newmv_ctx], 2);
    if (mode != M_NEW) {
        ec_symbol(&t->ec, mode == M_GLOBAL ? 0 : 1, t->zeromv[st.zero_ctx], 2);
        if (mode != M_GLOBAL) ec_symbol(&t->ec, 0, t->refmv[st.ref_ctx], 2);          /* NEARESTMV */
    } else {
        if (st.n > 1) {                                                               /* drl_mode = 0: RefMvIdx 0 */
            int w0 = st.s[0].w, w1 = st.s[1].w;
            int dctx = (w0 >= REF_CAT_LEVEL && w1 >= REF_CAT_LEVEL) ? 0 : (w0 >= REF_CAT_LEVEL) ? 1 : (w1 < REF_CAT_LEVEL) ? 2 : 0;
            ec_symbol(&t->ec, 0, t->drl[dctx], 2);
        }
        write_mv_diff(t, mvr - pr, mvc - pc);
    }
    int cul = 0, dcc = 0;
    if (!skip) {
        int dsum = 0; static const int sg[3] = { 0, -1, 1 };
        for (int i = 0; i < 2; i++) dsum += sg[t->above_dc[0][c + i]] + sg[t->left_dc[0][r + i]];
        write_luma_txb(t, lv, eob, dsum > 0 ? 2 : dsum < 0 ? 1 : 0, 1, &cul, &dcc);
        for (int p = 1; p < 3; p++) {
            int cx = c >> 1, cy = r >> 1;
            int ab = t->above_lvl[p][cx] | t->above_dc[p][cx], lf = t->left_lvl[p][cy] | t->left_dc[p][cy];
            ec_symbol(&t->ec, 1, t->txb_skip[0][7 + (ab != 0) + (lf != 0)], 2);
        }
    }
    for (int i = 0; i < 2; i++) {
        t->above_lvl[0][c + i] = (uint8_t)cul; t->above_dc[0][c + i] = (uint8_t)dcc;
        t->left_lvl[0][r + i] = (uint8_t)cul;  t->left_dc[0][r + i] = (uint8_t)dcc;
    }
    for (int p = 1; p < 3; p++) { t->above_lvl[p][c >> 1] = t->above_dc[p][c >> 1] = 0; t->left_lvl[p][r >> 1] = t->left_dc[p][r >> 1] = 0; }
    for (int dr = 0; dr < 2; dr++) for (int dc = 0; dc < 2; dc++) {
        MI(t->skip, r + dr, c + dc) = (uint8_t)skip; MI(t->ymode, r + dr, c + dc) = 0;
        MI(t->wlog2, r + dr, c + dc) = 1; MI(t->hlog2, r + dr, c + dc) = 1;
        MiMv *m = &MVAT(r + dr, c + dc); m->inter = 1; m->r = (int16_t)mvr; m->c = (int16_t)mvc; m->newmv = mode == M_NEW;
    }
    j->inter_blocks++; j->skip_blocks += skip;
    j->newmv_blocks += mode == M_NEW; j->nearest_blocks += mode == M_NEAREST; j->zero_blocks += mode == M_GLOBAL;
}

static void decode_partition(T *t, int r, int c, int n4) {
    if (r >= t->mi_rows || c >= t->mi_cols) return;
    write_partition(t, r, c, n4);
    if (n4 == 2) { if (t->job->is_inter) code_block_inter(t, r, c); else code_block(t, r, c); return; }
    int h = n4 >> 1;                                            /* always SPLIT above 8x8 */
    decode_partition(t, r, c, h); decode_partition(t, r, c + h, h);
    decode_partition(t, r + h, c, h); decode_partition(t, r + h, c + h, h);
}

int tile_encode(tile_job *j, uint8_t **out, size_t *size) {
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
    int idx = 0;                                                /* default scan, square tx (spec 5.11.41) */
    for (int d = 0; d < 15; d++) {
        int rlo = d > 7 ? d - 7 : 0, rhi = d < 7 ? d : 7;
        if (d & 1) for (int r = rlo; r <= rhi; r++) t->scan8[idx++] = (uint8_t)(r * 8 + (d - r));
        else       for (int r = rhi; r >= rlo; r--) t->scan8[idx++] = (uint8_t)(r * 8 + (d - r));
    }
    memcpy(t->partition, default_partition_cdf, sizeof t->partition);
    memcpy(t->kf_y, default_kf_y_mode_cdf, sizeof t->kf_y);
    memcpy(t->uv, default_uv_mode_cdf, sizeof t->uv);
    memcpy(t->skipc, default_skip_cdfs, sizeof t->skipc);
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
    COPYQ(t->base_eob, av1_default_coeff_base_eob_multi_cdfs, q);
    COPYQ(t->base, av1_default_coeff_base_multi_cdfs, q);
    COPYQ(t->br, av1_default_coeff_lps_multi_cdfs, q);
    COPYQ(t->dc_sign, av1_default_dc_sign_cdfs, q);
    if (ec_init(&t->ec, n * 256 + 4096)) { free(t->mvi); free(t->skip); free(t); return AV1C_ERR_ALLOC; }
    t->ec.adapt = j->adapt; j->nonzero = 0; j->inter_blocks = j->skip_blocks = j->newmv_blocks = j->nearest_blocks = j->zero_blocks = 0;
    for (int p = 1; p < 3; p++) if (j->recon[p] && !j->is_inter) {   /* intra chroma: DC-predicted from flat 128 */
        int ph = (t->mi_rows * 4) >> 1, pw = (t->mi_cols * 4) >> 1;
        for (int y = 0; y < ph; y++) memset(j->recon[p] + (size_t)y * j->recon_stride[p], 128, (size_t)pw);
    }
    for (int sr = 0; sr < t->mi_rows; sr += 16)
        for (int sc = 0; sc < t->mi_cols; sc += 16) decode_partition(t, sr, sc, 16);
    *out = ec_finish(&t->ec, size);
    int err = *out ? 0 : AV1C_ERR_ALLOC;
    for (int p = 0; p < 3; p++) { free(t->above_lvl[p]); free(t->above_dc[p]); free(t->left_lvl[p]); free(t->left_dc[p]); }
    free(t->mvi); free(t->skip); free(t); return err;
}
