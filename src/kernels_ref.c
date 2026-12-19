/* CPU reference kernels. These define the expected output for the CUDA versions.
 * NOTE: float DCT is fine for the encoder's forward path, but the *inverse* used
 * for reconstruction must become AV1's integer butterflies (spec 7.13) in stage 2
 * so the encoder recon matches a conformant decoder bit-for-bit.
 * Reference for the real transforms: SVT-AV1 Source/Lib/Codec/{transforms,inv_transforms}.c */
#include "kernels.h"
#include <math.h>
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
static void *cpu_create(int w, int h) { init_dct(); cpu_ctx *c = malloc(sizeof *c); c->w = w; c->h = h; return c; }
static void cpu_destroy(void *c) { free(c); }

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

static int cpu_me_sad16(void *vc, const uint8_t *cur, int cstride, const uint8_t *ref, int rstride, int range,
                        int16_t *mvx, int16_t *mvy, uint32_t *best) {
    cpu_ctx *c = vc; int bw = (c->w + 15) / 16, bh = (c->h + 15) / 16;
    for (int by = 0; by < bh; by++) for (int bx = 0; bx < bw; bx++) {
        uint32_t bs = 0xffffffffu; int bdx = 0, bdy = 0;
        for (int dy = -range; dy <= range; dy++) for (int dx = -range; dx <= range; dx++) {
            uint32_t s = 0;
            for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x++) {
                int cx = clampi(bx * 16 + x, 0, c->w - 1), cy = clampi(by * 16 + y, 0, c->h - 1);
                int rx = clampi(cx + dx, 0, c->w - 1), ry = clampi(cy + dy, 0, c->h - 1);
                s += abs((int)cur[cy * cstride + cx] - (int)ref[ry * rstride + rx]);
            }
            if (s < bs || (s == bs && abs(dx) + abs(dy) < abs(bdx) + abs(bdy))) { bs = s; bdx = dx; bdy = dy; }
        }
        int i = by * bw + bx; mvx[i] = bdx; mvy[i] = bdy; best[i] = bs;
    }
    return 0;
}

const kernel_backend backend_cpu = { "cpu", cpu_create, cpu_destroy, cpu_fdct_quant_recon, cpu_me_sad16 };
