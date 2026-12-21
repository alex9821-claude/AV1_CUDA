#include "av1cuda.h"
#include "kernels.h"
#include "obu.h"
#include "tile.h"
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
    uint8_t *ref[3]; int have_ref;     /* previous reconstruction (LAST), padded like recon */
    int16_t *me_mvx, *me_mvy; uint32_t *me_sad; int me_bw, me_bh;
    double rc_q, kf_bits, total_budget, total_spent;   /* rate control state */
};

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
        if (!e->ref[p]) { av1c_destroy(e); return NULL; }
    }
    e->me_bw = (cfg->width + 15) / 16; e->me_bh = (cfg->height + 15) / 16;
    e->me_mvx = calloc((size_t)e->me_bw * e->me_bh, 2); e->me_mvy = calloc((size_t)e->me_bw * e->me_bh, 2);
    e->me_sad = calloc((size_t)e->me_bw * e->me_bh, 4);
    if (!e->me_mvx || !e->me_mvy || !e->me_sad) { av1c_destroy(e); return NULL; }
    if (e->cfg.me_range <= 0) e->cfg.me_range = 16;
    if (e->cfg.me_range > 127) e->cfg.me_range = 127;
    e->adapt = 1; e->rc_q = cfg->qindex;
    if (!e->ctx) { av1c_destroy(e); return NULL; }
    return e;
}

void av1c_destroy(av1c_encoder *e) {
    if (!e) return;
    if (e->ctx) e->be->destroy(e->ctx);
    for (int p = 0; p < 3; p++) { free(e->recon[p]); free(e->ref[p]); }
    free(e->me_mvx); free(e->me_mvy); free(e->me_sad);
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
    if (!is_key) {      /* motion search on the backend (GPU when available): full-pel, 16x16 */
        double tm = now_ms();
        int r = e->be->me_sad16(e->ctx, f->plane[0], f->stride[0], e->ref[0], e->recon_stride[0], e->cfg.me_range,
                                e->me_mvx, e->me_mvy, e->me_sad);
        if (r) return r;
        me_ms = now_ms() - tm;
        j.me_mvx = e->me_mvx; j.me_mvy = e->me_mvy; j.me_bw = e->me_bw;
    }
    uint8_t *tile; size_t tsz;
    int r = tile_encode(&j, &tile, &tsz); if (r) return r;
    uint8_t *frame; size_t fsz;
    r = obu_write_frame(e->cfg.width, e->cfg.height, fq, !e->adapt, is_key, tile, tsz, &frame, &fsz);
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
        out->nonzero_coeffs = j.nonzero; out->backend = e->be->name; out->bytes = n; out->is_key = is_key; out->qindex = fq; out->me_ms = me_ms; out->enc_ms = now_ms() - t0;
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
