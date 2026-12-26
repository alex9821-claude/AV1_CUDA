#include "av1cuda.h"
#include "kernels.h"
#include "obu.h"
#include "tile.h"
#include "deblock.h"
#include "cdef.h"
#include "lr.h"
#include "qtables.h"
#include <math.h>
#include <time.h>
#include <stdlib.h>
#include <string.h>

static double now_ms(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6; }

struct av1c_encoder {
    av1c_config cfg;
    const kernel_backend *be;
    void *ctx;
    int mi_cols, mi_rows, frame_count, adapt;
    uint8_t *recon[3];
    int recon_stride[3];
    uint8_t *pkt; size_t pkt_size;     /* pending packet */
    uint8_t *deb[3];                   /* deblocked frame kept for loop restoration (stripe boundaries read it) */
    uint8_t *ref[3]; int have_ref;     /* previous reconstruction (LAST), padded like recon */
    me_hier_out me;                    /* open-loop motion results (see kernels.h) */
    double rc_q, kf_bits, total_budget, total_spent;   /* rate control state */
};

/* ---- deblocking: per-plane level search against the source, applied in place to the reconstruction ---- */
static double plane_sse(const uint8_t *a, int as, const uint8_t *b, int bs, int w, int h) {
    double se = 0;
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { double d = (double)a[(size_t)y * as + x] - b[(size_t)y * bs + x]; se += d * d; }
    return se;
}
static int deblock_search(av1c_encoder *e, const DbInfo *info, int p, const uint8_t *src, int src_stride) {
    const int s = p > 0, w = s ? (e->cfg.width + 1) >> 1 : e->cfg.width, h = s ? (e->cfg.height + 1) >> 1 : e->cfg.height;
    const int stride = e->recon_stride[p], rows = (e->mi_rows * 4) >> s;
    uint8_t *tmp = malloc((size_t)stride * rows); if (!tmp) return 0;
    static const int coarse[] = { 0, 4, 8, 12, 16, 24, 32, 48 };
    int best = 0; double best_sse = 1e300;
#define EVAL(L) do { memcpy(tmp, e->recon[p], (size_t)stride * rows); if (L) deblock_plane(tmp, stride, p, info, L, L); \
        double v_ = plane_sse(tmp, stride, src, src_stride, w, h); if (v_ < best_sse) { best_sse = v_; best = (L); } } while (0)
    for (size_t i = 0; i < sizeof coarse / sizeof *coarse; i++) EVAL(coarse[i]);
    for (int step = 2; step >= 1; step--) { int c = best; if (c - step >= 0) EVAL(c - step); if (c + step <= 63) EVAL(c + step); }
#undef EVAL
    free(tmp);
    if (best) deblock_plane(e->recon[p], stride, p, info, best, best);
    return best;
}

/* ---- CDEF: one strength set per frame, searched on a sample of 64x64 filter blocks against the source ---- */
static double fb_sse(const uint8_t *a, int as, const uint8_t *b, int bs, int x0, int y0, int x1, int y1) {
    double se = 0;
    for (int y = y0; y < y1; y++) for (int x = x0; x < x1; x++) { double d = (double)a[(size_t)y * as + x] - b[(size_t)y * bs + x]; se += d * d; }
    return se;
}
static void cdef_search_apply(av1c_encoder *e, const DbInfo *info, const av1c_frame *f, int damping, CdefParams *best) {
    memset(best, 0, sizeof *best); best->damping = damping;
    CdefDirs d; if (cdef_analyze(e->recon[0], e->recon_stride[0], info, &d)) return;
    uint8_t *tmp[3]; size_t psz[3]; int ok = 1;
    for (int p = 0; p < 3; p++) {
        psz[p] = (size_t)e->recon_stride[p] * ((e->mi_rows * 4) >> (p > 0));
        tmp[p] = malloc(psz[p]); if (!tmp[p]) ok = 0; else memcpy(tmp[p], e->recon[p], psz[p]);
    }
    if (ok) {
        const int nfx = (e->mi_cols + 15) / 16, nfy = (e->mi_rows + 15) / 16, nfb = nfx * nfy;
        const int nsamp = nfb < 24 ? nfb : 24;
        const uint8_t *in[3] = { e->recon[0], e->recon[1], e->recon[2] };
        uint8_t *out[3] = { tmp[0], tmp[1], tmp[2] };
        int stride[3] = { e->recon_stride[0], e->recon_stride[1], e->recon_stride[2] };
#define EVAL_SSE(MASK, P, RES) do { double se_ = 0; \
            for (int k_ = 0; k_ < nsamp; k_++) { int fb_ = (int)((long long)k_ * nfb / nsamp), fx_ = fb_ % nfx, fy_ = fb_ / nfx; \
                cdef_fb(out, in, stride, info, &d, fx_, fy_, (P), (MASK)); \
                for (int pl_ = 0; pl_ < 3; pl_++) if ((MASK) >> pl_ & 1) { int s_ = pl_ > 0; \
                    int x1_ = ((fx_ + 1) * 64) >> s_, y1_ = ((fy_ + 1) * 64) >> s_, pw_ = s_ ? (e->cfg.width + 1) >> 1 : e->cfg.width, ph_ = s_ ? (e->cfg.height + 1) >> 1 : e->cfg.height; \
                    if (x1_ > pw_) { x1_ = pw_; } \
                    if (y1_ > ph_) { y1_ = ph_; } \
                    se_ += fb_sse(out[pl_], stride[pl_], f->plane[pl_], f->stride[pl_], (fx_ * 64) >> s_, (fy_ * 64) >> s_, x1_, y1_); } } \
            (RES) = se_; } while (0)
        /* greedy: primary strength first (secondary off), then secondary given the best primary; same for chroma */
        static const int ypri[] = { 0, 2, 4, 6, 8, 12 }, ysec[] = { 0, 1, 2, 4 }, cpri[] = { 0, 2, 4, 8 }, csec[] = { 0, 1, 2 };
        CdefParams t = *best; double bs;
        EVAL_SSE(1, &t, bs);
        for (size_t i = 1; i < sizeof ypri / sizeof *ypri; i++) {
            t = *best; t.y_pri = ypri[i]; double v; EVAL_SSE(1, &t, v);
            if (v < bs) { bs = v; best->y_pri = ypri[i]; }
        }
        for (size_t k = 1; k < sizeof ysec / sizeof *ysec; k++) {
            t = *best; t.y_sec = ysec[k]; double v; EVAL_SSE(1, &t, v);
            if (v < bs) { bs = v; best->y_sec = ysec[k]; }
        }
        double bc; t = *best; t.uv_pri = t.uv_sec = 0; EVAL_SSE(6, &t, bc);
        for (size_t i = 1; i < sizeof cpri / sizeof *cpri; i++) {
            t = *best; t.uv_pri = cpri[i]; double v; EVAL_SSE(6, &t, v);
            if (v < bc) { bc = v; best->uv_pri = cpri[i]; }
        }
        for (size_t k = 1; k < sizeof csec / sizeof *csec; k++) {
            t = *best; t.uv_sec = csec[k]; double v; EVAL_SSE(6, &t, v);
            if (v < bc) { bc = v; best->uv_sec = csec[k]; }
        }
#undef EVAL_SSE
        if (best->y_pri || best->y_sec || best->uv_pri || best->uv_sec) {          /* apply to the whole frame */
            for (int p = 0; p < 3; p++) memcpy(tmp[p], e->recon[p], psz[p]);
            for (int fy = 0; fy < nfy; fy++) for (int fx = 0; fx < nfx; fx++) cdef_fb(out, in, stride, info, &d, fx, fy, best, 7);
            for (int p = 0; p < 3; p++) memcpy(e->recon[p], tmp[p], psz[p]);
        }
    }
    for (int p = 0; p < 3; p++) free(tmp[p]);
    cdef_dirs_free(&d);
}

/* ---- rate control (average bitrate) ----
 * Inter frames steer the quantizer: dq = 20 * log2(bits / target). The inter-frame target is the GOP budget minus
 * what the key frame consumed, spread over the remaining frames, plus a drift term that repays accumulated
 * over/undershoot over ~30 frames. Key frames are coded 6 index steps finer than the current quantizer. */
static int clamp_q(double q) { return q < 1 ? 1 : q > 255 ? 255 : (int)lround(q); }
static int rc_pick_q(const av1c_encoder *e, int is_key) {
    if (e->cfg.bitrate <= 0) return e->cfg.qindex;
    int q = clamp_q(e->rc_q);
    return is_key ? clamp_q(q - 6) : q;
}
static void rc_update(av1c_encoder *e, int is_key, double bits) {
    if (e->cfg.bitrate <= 0) return;
    double fps = (double)e->cfg.fps_num / (e->cfg.fps_den > 0 ? e->cfg.fps_den : 1);
    double per_frame = e->cfg.bitrate / (fps > 0 ? fps : 30.0);
    e->total_budget += per_frame; e->total_spent += bits;
    if (is_key) { e->kf_bits = bits; return; }
    double target = per_frame;
    if (e->cfg.keyint > 1) target = (per_frame * e->cfg.keyint - e->kf_bits) / (e->cfg.keyint - 1);
    target += (e->total_budget - e->total_spent) / 30.0;
    if (target < 0.3 * per_frame) target = 0.3 * per_frame;
    double dq = 20.0 * log2((bits > 1 ? bits : 1) / target);
    dq = dq < -10 ? -10 : dq > 10 ? 10 : dq;
    e->rc_q += dq; if (e->rc_q < 1) e->rc_q = 1; if (e->rc_q > 255) e->rc_q = 255;
}

av1c_encoder *av1c_create(const av1c_config *cfg) {
    if (!cfg || cfg->width < 16 || cfg->height < 16 || cfg->qindex < 1 || cfg->qindex > 255 || cfg->bitrate < 0) return NULL;
    av1c_encoder *e = calloc(1, sizeof *e);
    if (!e) return NULL;
    e->cfg = *cfg; e->be = &backend_cpu;
#ifdef AV1C_HAVE_CUDA
    if (cfg->use_cuda) {
        void *c = backend_cuda.create(cfg->width, cfg->height);
        if (c) { e->be = &backend_cuda; e->ctx = c; }
    }
#endif
    if (!e->ctx) e->ctx = e->be->create(cfg->width, cfg->height);
    e->mi_cols = 2 * ((cfg->width + 7) >> 3); e->mi_rows = 2 * ((cfg->height + 7) >> 3);
    for (int p = 0; p < 3; p++) {
        e->recon_stride[p] = (e->mi_cols * 4) >> (p > 0);
        e->recon[p] = calloc((size_t)e->recon_stride[p] * ((e->mi_rows * 4) >> (p > 0)), 1);
        if (!e->recon[p]) { av1c_destroy(e); return NULL; }
    }
    for (int p = 0; p < 3; p++) {
        e->ref[p] = calloc((size_t)e->recon_stride[p] * ((e->mi_rows * 4) >> (p > 0)), 1);
        e->deb[p] = calloc((size_t)e->recon_stride[p] * ((e->mi_rows * 4) >> (p > 0)), 1);
        if (!e->ref[p] || !e->deb[p]) { av1c_destroy(e); return NULL; }
    }
    if (me_out_alloc(&e->me, cfg->width, cfg->height)) { av1c_destroy(e); return NULL; }
    if (e->cfg.me_range <= 0) e->cfg.me_range = 16;
    if (e->cfg.me_range > 127) e->cfg.me_range = 127;
    e->adapt = 1; e->rc_q = cfg->qindex;
    if (!e->ctx) { av1c_destroy(e); return NULL; }
    return e;
}

void av1c_destroy(av1c_encoder *e) {
    if (!e) return;
    if (e->ctx) e->be->destroy(e->ctx);
    for (int p = 0; p < 3; p++) { free(e->recon[p]); free(e->ref[p]); free(e->deb[p]); }
    me_out_free(&e->me);
    free(e->pkt); free(e);
}

int av1c_encode_frame(av1c_encoder *e, const av1c_frame *f, av1c_stats *out) {
    if (!e || !f || !f->plane[0]) return AV1C_ERR_PARAM;
    double t0 = now_ms(), me_ms = 0;
    int is_key = !e->have_ref || (e->cfg.keyint > 0 && e->frame_count % e->cfg.keyint == 0);
    const int fq = rc_pick_q(e, is_key);
    tile_job j = { .width = e->cfg.width, .height = e->cfg.height, .qindex = fq, .adapt = e->adapt,
                   .is_inter = !is_key, .debug_random_mv = e->cfg.debug_random_mv, .seed = (uint32_t)e->frame_count + 1 };
    for (int p = 0; p < 3; p++) {
        j.src[p] = f->plane[p]; j.src_stride[p] = f->stride[p];
        j.recon[p] = e->recon[p]; j.recon_stride[p] = e->recon_stride[p];
        j.ref[p] = e->ref[p]; j.ref_stride[p] = e->recon_stride[p];
    }
    {   /* open-loop motion search on the backend (GPU when available): the source picture becomes the current frame,
         * the previously pushed source the reference; both stay resident in the backend. */
        double tm = now_ms();
        int r = e->be->me_push(e->ctx, f->plane[0], f->stride[0]);
        if (r) return r;
        if (!is_key) {
            r = e->be->me_run(e->ctx, e->cfg.me_range, &e->me);
            if (r) return r;
            for (int l = 0; l < 4; l++) { j.me_mvx[l] = e->me.mvx[l]; j.me_mvy[l] = e->me.mvy[l]; j.me_gw[l] = e->me.gw[l]; }
        }
        me_ms = now_ms() - tm;
    }
    uint8_t *tile; size_t tsz;
    tile_ctx *tc; int r = tile_begin(&j, &tc); if (r) return r;
    int lf[4] = { 0, 0, 0, 0 };
    if (!e->cfg.disable_deblock && j.out_mi) {
        const size_t n = (size_t)e->mi_rows * e->mi_cols;
        DbInfo info = { e->mi_rows, e->mi_cols, e->cfg.width, e->cfg.height, j.out_mi, j.out_mi + n, j.out_mi + 2 * n, j.out_mi + 3 * n };
        lf[0] = lf[1] = deblock_search(e, &info, 0, f->plane[0], f->stride[0]);
        if (lf[0]) { lf[2] = deblock_search(e, &info, 1, f->plane[1], f->stride[1]); lf[3] = deblock_search(e, &info, 2, f->plane[2], f->stride[2]); }
    }
    if (!e->cfg.disable_lr)                                         /* loop restoration reads the deblocked, pre-CDEF frame */
        for (int p = 0; p < 3; p++) memcpy(e->deb[p], e->recon[p], (size_t)e->recon_stride[p] * ((e->mi_rows * 4) >> (p > 0)));
    CdefParams cdp; memset(&cdp, 0, sizeof cdp); cdp.damping = 3 + (fq >> 6);
    if (!e->cfg.disable_cdef && j.out_mi) {
        const size_t n = (size_t)e->mi_rows * e->mi_cols;
        DbInfo info = { e->mi_rows, e->mi_cols, e->cfg.width, e->cfg.height, j.out_mi, j.out_mi + n, j.out_mi + 2 * n, j.out_mi + 3 * n };
        cdef_search_apply(e, &info, f, cdp.damping, &cdp);
    }
    const int cdefv[5] = { cdp.damping, cdp.y_pri, cdp.y_sec, cdp.uv_pri, cdp.uv_sec };
    LrPlan lrp; memset(&lrp, 0, sizeof lrp); int lrv[5] = { 0, 0, 0, 0, 0 }, lr_ok = 0;
    if (!e->cfg.disable_lr) {
        const int area = e->cfg.width * e->cfg.height;
        int us = area >= 1280 * 720 ? 2 : area >= 640 * 360 ? 1 : 0, uvs = 0;
        if (e->cfg.debug_random_mv) { us = e->frame_count % 3; uvs = us > 0 ? (e->frame_count / 3) & 1 : 0; }   /* test mode: cover every unit size */
        if (lr_plan_init(&lrp, e->cfg.width, e->cfg.height, us, uvs) == 0) {
            lr_ok = 1;
            const uint8_t *deb[3] = { e->deb[0], e->deb[1], e->deb[2] }, *src[3] = { f->plane[0], f->plane[1], f->plane[2] };
            uint8_t *cd[3] = { e->recon[0], e->recon[1], e->recon[2] };
            const int st[3] = { e->recon_stride[0], e->recon_stride[1], e->recon_stride[2] }, ss[3] = { f->stride[0], f->stride[1], f->stride[2] };
            lr_search_apply(&lrp, deb, cd, st, src, ss, ac_qlookup[fq]);
            for (int i = 0; i < 3; i++) lrv[i] = lrp.type[i];
            if (lrv[0] || lrv[1] || lrv[2]) { lrv[3] = us; lrv[4] = lrv[1] || lrv[2] ? uvs : 0; }
        }
    }
    free(j.out_mi); j.out_mi = NULL;
    r = tile_finish(tc, lr_ok ? &lrp : NULL, &tile, &tsz); lr_plan_free(&lrp); if (r) return r;
    uint8_t *frame; size_t fsz;
    r = obu_write_frame(e->cfg.width, e->cfg.height, fq, !e->adapt, is_key, lf, cdefv, lrv, tile, tsz, &frame, &fsz);
    free(tile); if (r) return AV1C_ERR_ALLOC;
    uint8_t *pkt = malloc(fsz + 64); if (!pkt) { free(frame); return AV1C_ERR_ALLOC; }
    size_t n = (size_t)obu_write_td(pkt);
    if (is_key) n += (size_t)obu_write_seq(e->cfg.width, e->cfg.height, pkt + n);
    memcpy(pkt + n, frame, fsz); n += fsz; free(frame);
    free(e->pkt); e->pkt = pkt; e->pkt_size = n; e->frame_count++;
    rc_update(e, is_key, 8.0 * (double)n);
    for (int p = 0; p < 3; p++)        /* this reconstruction becomes LAST for the next frame */
        memcpy(e->ref[p], e->recon[p], (size_t)e->recon_stride[p] * ((e->mi_rows * 4) >> (p > 0)));
    e->have_ref = 1;
    if (out) {
        double ps[3];
        for (int p = 0; p < 3; p++) {
            int pw = p ? (e->cfg.width + 1) >> 1 : e->cfg.width, ph = p ? (e->cfg.height + 1) >> 1 : e->cfg.height;
            double se = 0;
            for (int y = 0; y < ph; y++) for (int x = 0; x < pw; x++) {
                double d = (double)f->plane[p][y * f->stride[p] + x] - e->recon[p][y * e->recon_stride[p] + x]; se += d * d; }
            ps[p] = se == 0 ? 99.0 : 10.0 * log10(255.0 * 255.0 * pw * ph / se);
        }
        out->psnr_y = ps[0]; out->psnr_u = ps[1]; out->psnr_v = ps[2];
        out->nonzero_coeffs = j.nonzero; out->backend = e->be->name; out->bytes = n; out->is_key = is_key; out->qindex = fq; for (int i = 0; i < 4; i++) out->lf_level[i] = lf[i]; for (int i = 0; i < 5; i++) out->cdef[i] = cdefv[i]; for (int i = 0; i < 5; i++) out->lr[i] = lrv[i]; out->me_ms = me_ms; out->enc_ms = now_ms() - t0;
        out->inter_blocks = j.inter_blocks; out->skip_blocks = j.skip_blocks; out->newmv_blocks = j.newmv_blocks;
        out->nearest_blocks = j.nearest_blocks; out->zero_blocks = j.zero_blocks; out->large_blocks = j.large_blocks;
    }
    return AV1C_OK;
}

int av1c_get_headers(av1c_encoder *e, uint8_t **d, size_t *n) {
    return e ? obu_write_headers(e->cfg.width, e->cfg.height, d, n) : AV1C_ERR_PARAM;
}

int av1c_get_extradata(av1c_encoder *e, uint8_t **d, size_t *n) {
    if (!e || !d || !n) return AV1C_ERR_PARAM;
    uint8_t seq[64]; int m = obu_write_seq(e->cfg.width, e->cfg.height, seq);
    if (m < 0) return AV1C_ERR_ALLOC;
    uint8_t *buf = malloc((size_t)m + 4); if (!buf) return AV1C_ERR_ALLOC;
    buf[0] = 0x81;                                  /* marker = 1, version = 1 */
    buf[1] = (uint8_t)((0 << 5) | AV1C_SEQ_LEVEL_IDX);   /* seq_profile 0, level */
    buf[2] = 0x0C;                                  /* tier 0, 8-bit, colour, 4:2:0, chroma position unknown */
    buf[3] = 0;                                     /* no initial presentation delay */
    memcpy(buf + 4, seq, (size_t)m);
    *d = buf; *n = (size_t)m + 4; return AV1C_OK;
}

int av1c_receive_packet(av1c_encoder *e, uint8_t **d, size_t *n) {
    if (!e || !e->pkt) return AV1C_ERR_PARAM;
    *d = e->pkt; *n = e->pkt_size; e->pkt = NULL; e->pkt_size = 0; return AV1C_OK;
}
void av1c_free(void *p) { free(p); }

const uint8_t *av1c_get_recon(const av1c_encoder *e, int plane, int *stride) {
    if (!e || plane < 0 || plane > 2) return NULL;
    if (stride) *stride = e->recon_stride[plane];
    return e->recon[plane];
}

size_t av1c_abi_size(int which) {
    switch (which) { case 0: return sizeof(av1c_config); case 1: return sizeof(av1c_frame); case 2: return sizeof(av1c_stats); }
    return 0;
}
