/* CPU reference kernels. These define the expected output for the CUDA versions.
 * NOTE: float DCT is fine for the encoder's forward path, but the *inverse* used
 * for reconstruction must become AV1's integer butterflies (spec 7.13) in stage 2
 * so the encoder recon matches a conformant decoder bit-for-bit.
 * Reference for the real transforms: SVT-AV1 Source/Lib/Codec/{transforms,inv_transforms}.c */
#include "kernels.h"
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

static float DCT8[8][8];
static int dct_ready;
static void init_dct(void) {
    if (dct_ready) return;
    for (int k = 0; k < 8; k++)
        for (int n = 0; n < 8; n++)
            DCT8[k][n] = (float)((k ? 1.0 : sqrt(0.5)) * 0.5 * cos((2 * n + 1) * k * M_PI / 16.0));
    dct_ready = 1;
}

typedef struct { int w, h; } cpu_ctx;

static int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

static int cpu_fdct_quant_recon(void *vc, const uint8_t *src, int stride, float qstep,
                                uint8_t *recon, uint64_t *nz) {
    cpu_ctx *c = vc; uint64_t count = 0;
    for (int by = 0; by < c->h; by += 8)
    for (int bx = 0; bx < c->w; bx += 8) {
        float blk[8][8], tmp[8][8], co[8][8];
        for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++)
            blk[y][x] = (float)src[clampi(by + y, 0, c->h - 1) * stride + clampi(bx + x, 0, c->w - 1)] - 128.f;
        for (int y = 0; y < 8; y++) for (int k = 0; k < 8; k++) {   /* rows */
            float s = 0; for (int n = 0; n < 8; n++) s += DCT8[k][n] * blk[y][n]; tmp[y][k] = s; }
        for (int k = 0; k < 8; k++) for (int l = 0; l < 8; l++) {   /* cols */
            float s = 0; for (int n = 0; n < 8; n++) s += DCT8[l][n] * tmp[n][k]; co[l][k] = s; }
        for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) {
            float q = rintf(co[i][j] / qstep); if (q != 0) count++; co[i][j] = q * qstep; }
        for (int y = 0; y < 8; y++) for (int n = 0; n < 8; n++) {   /* inverse cols */
            float s = 0; for (int k = 0; k < 8; k++) s += DCT8[k][y] * co[k][n]; tmp[y][n] = s; }
        for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) {   /* inverse rows */
            float s = 0; for (int k = 0; k < 8; k++) s += DCT8[k][x] * tmp[y][k];
            if (by + y < c->h && bx + x < c->w)
                recon[(by + y) * c->w + bx + x] = (uint8_t)clampi((int)lrintf(s + 128.f), 0, 255); }
    }
    *nz = count; return 0;
}

/* ---- hierarchical open-loop motion estimation (CPU reference; the CUDA kernel must match it exactly) ---- */
#define MEPAD 136                       /* >= 127 (max range) + 7 (block overhang) + 2 */
int me_out_alloc(me_hier_out *o, int w, int h) {
    for (int l = 0; l < 4; l++) {
        int sz = 8 << l; o->gw[l] = (w + sz - 1) / sz; o->gh[l] = (h + sz - 1) / sz;
        size_t n = (size_t)o->gw[l] * o->gh[l];
        o->mvx[l] = calloc(n, 2); o->mvy[l] = calloc(n, 2); o->sad[l] = calloc(n, 4);
        if (!o->mvx[l] || !o->mvy[l] || !o->sad[l]) { me_out_free(o); return -1; }
    }
    return 0;
}
void me_out_free(me_hier_out *o) {
    for (int l = 0; l < 4; l++) { free(o->mvx[l]); free(o->mvy[l]); free(o->sad[l]); o->mvx[l] = o->mvy[l] = NULL; o->sad[l] = NULL; }
}

typedef struct { int w, h, pw, ph; uint8_t *pad[2]; int cur, frames; } me_cpu;

static void *cpu_me_create(int w, int h) {
    me_cpu *m = calloc(1, sizeof *m); if (!m) return NULL;
    m->w = w; m->h = h; m->pw = w + 2 * MEPAD; m->ph = h + 2 * MEPAD;
    for (int i = 0; i < 2; i++) { m->pad[i] = malloc((size_t)m->pw * m->ph); if (!m->pad[i]) { free(m->pad[0]); free(m); return NULL; } }
    return m;
}
static void cpu_me_destroy(void *vm) { me_cpu *m = vm; if (!m) return; free(m->pad[0]); free(m->pad[1]); free(m); }

static int cpu_me_push(void *vm, const uint8_t *src, int stride) {
    me_cpu *m = vm; m->cur ^= 1; uint8_t *d = m->pad[m->cur];
    for (int y = 0; y < m->ph; y++) {
        const uint8_t *row = src + (size_t)clampi(y - MEPAD, 0, m->h - 1) * stride;
        for (int x = 0; x < m->pw; x++) d[(size_t)y * m->pw + x] = row[clampi(x - MEPAD, 0, m->w - 1)];
    }
    m->frames++; return 0;
}

static void me_decode(const unsigned long long *key, int side, int range, int16_t *mx, int16_t *my, uint32_t *sad, size_t n) {
    for (size_t i = 0; i < n; i++) {
        int c = (int)(key[i] & 0xffff);
        mx[i] = (int16_t)(c % side - range); my[i] = (int16_t)(c / side - range); sad[i] = (uint32_t)(key[i] >> 32);
    }
}

static int cpu_me_run(void *vm, int range, me_hier_out *o) {
    me_cpu *m = vm;
    if (m->frames < 2 || range < 1 || range > 127) return -1;
    const uint8_t *cur = m->pad[m->cur], *ref = m->pad[m->cur ^ 1];
    const int side = 2 * range + 1, ncand = side * side, pw = m->pw;
    const int gw8 = o->gw[0], gh8 = o->gh[0];
    unsigned long long *best[4]; uint32_t *s[4];
    for (int l = 0; l < 4; l++) {
        size_t n = (size_t)o->gw[l] * o->gh[l];
        best[l] = malloc(n * 8); s[l] = malloc(n * 4);
        for (size_t i = 0; i < n; i++) best[l][i] = ~0ull;
    }
    for (int c = 0; c < ncand; c++) {
        const int dx = c % side - range, dy = c / side - range;
        const unsigned long long tail = ((unsigned long long)(abs(dx) + abs(dy)) << 16) | (unsigned)c;
        for (int by = 0; by < gh8; by++) for (int bx = 0; bx < gw8; bx++) {
            const size_t off = (size_t)(by * 8 + MEPAD) * pw + bx * 8 + MEPAD;
            const uint8_t *cp = cur + off, *rp = ref + off + (ptrdiff_t)dy * pw + dx;
            uint32_t sad = 0;
            for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) sad += (uint32_t)abs((int)cp[y * pw + x] - (int)rp[y * pw + x]);
            s[0][by * gw8 + bx] = sad;
        }
        for (int l = 1; l < 4; l++)                                   /* aggregate existing children */
            for (int by = 0; by < o->gh[l]; by++) for (int bx = 0; bx < o->gw[l]; bx++) {
                uint32_t sum = 0;
                for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) {
                    int cy = by * 2 + i, cx = bx * 2 + j;
                    if (cy < o->gh[l - 1] && cx < o->gw[l - 1]) sum += s[l - 1][cy * o->gw[l - 1] + cx];
                }
                s[l][by * o->gw[l] + bx] = sum;
            }
        for (int l = 0; l < 4; l++) for (size_t i = 0; i < (size_t)o->gw[l] * o->gh[l]; i++) {
            unsigned long long k = ((unsigned long long)s[l][i] << 32) | tail;
            if (k < best[l][i]) best[l][i] = k;
        }
    }
    for (int l = 0; l < 4; l++) {
        me_decode(best[l], side, range, o->mvx[l], o->mvy[l], o->sad[l], (size_t)o->gw[l] * o->gh[l]);
        free(best[l]); free(s[l]);
    }
    return 0;
}

/* The backend context holds both the (unused-by-ME) plane size and the ME state; create/destroy wrap both. */
typedef struct { cpu_ctx base; void *me; } cpu_full;
static void *cpu_create_full(int w, int h) {
    cpu_full *f = calloc(1, sizeof *f); if (!f) return NULL;
    f->base.w = w; f->base.h = h; init_dct(); f->me = cpu_me_create(w, h);
    if (!f->me) { free(f); return NULL; }
    return f;
}
static void cpu_destroy_full(void *v) { cpu_full *f = v; if (!f) return; cpu_me_destroy(f->me); free(f); }
static int cpu_fdct_full(void *v, const uint8_t *src, int stride, float qs, uint8_t *rec, uint64_t *nz) { return cpu_fdct_quant_recon(&((cpu_full *)v)->base, src, stride, qs, rec, nz); }
static int cpu_push_full(void *v, const uint8_t *src, int stride) { return cpu_me_push(((cpu_full *)v)->me, src, stride); }
static int cpu_run_full(void *v, int range, me_hier_out *o) { return cpu_me_run(((cpu_full *)v)->me, range, o); }

const kernel_backend backend_cpu = { "cpu", cpu_create_full, cpu_destroy_full, cpu_fdct_full, cpu_push_full, cpu_run_full };
