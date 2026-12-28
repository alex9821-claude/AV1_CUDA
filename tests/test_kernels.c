/* Kernel tests: CPU reference sanity and brute-force checks; with CUDA built, CUDA vs CPU must be identical. */
#include "../src/kernels.h"
#include "../src/invtx.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }
static int run(const kernel_backend *be, const uint8_t *img, int w, int h, float qs, uint8_t *rec, uint64_t *nz) {
    void *c = be->create(w, h); if (!c) return -1;
    int r = be->fdct_quant_recon(c, img, w, qs, rec, nz); be->destroy(c); return r;
}
static double psnr(const uint8_t *a, const uint8_t *b, int n) {
    double se = 0; for (int i = 0; i < n; i++) { double d = (double)a[i] - b[i]; se += d * d; }
    return se == 0 ? 99 : 10 * log10(255.0 * 255.0 * n / se);
}
/* direct SAD of the size x size block at (bx*size, by*size) displaced by (dx,dy), edge-replicated, existing 8x8 units only */
static uint32_t brute_sad(const uint8_t *cur, const uint8_t *ref, int w, int h, int size, int bx, int by, int dx, int dy) {
    uint32_t s = 0;
    for (int y8 = by * size; y8 < (by + 1) * size && y8 < ((h + 7) / 8) * 8; y8 += 8) {
        if (y8 >= h) break;
        for (int x8 = bx * size; x8 < (bx + 1) * size; x8 += 8) {
            if (x8 >= w) break;
            for (int y = y8; y < y8 + 8; y++) for (int x = x8; x < x8 + 8; x++)
                s += (uint32_t)abs((int)cur[clampi(y, 0, h - 1) * w + clampi(x, 0, w - 1)] - (int)ref[clampi(y + dy, 0, h - 1) * w + clampi(x + dx, 0, w - 1)]);
        }
    }
    return s;
}
static int same_out(const me_hier_out *a, const me_hier_out *b) {
    int bad = 0;
    for (int l = 0; l < 4; l++) for (int i = 0; i < a->gw[l] * a->gh[l]; i++)
        bad += a->mvx[l][i] != b->mvx[l][i] || a->mvy[l][i] != b->mvy[l][i] || a->sad[l][i] != b->sad[l][i];
    return bad;
}

int main(void) {
    int w = 83, h = 67, fails = 0;          /* odd size exercises edge clamping */
    uint8_t *img = malloc(w * h), *rec = malloc(w * h);
    srand(1);
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++)
        img[y * w + x] = (uint8_t)(128 + 90 * sin(x * 0.11) * cos(y * 0.07) + (rand() % 5));
    uint64_t nz;
    float steps[] = { 1.f, 8.f, 32.f }; double prev = 1e9;
    for (int i = 0; i < 3; i++) {
        run(&backend_cpu, img, w, h, steps[i], rec, &nz);
        double p = psnr(img, rec, w * h);
        printf("cpu qstep %5.1f: PSNR %.2f dB, nz %llu\n", steps[i], p, (unsigned long long)nz);
        if (!(p < prev)) { printf("FAIL: PSNR should drop as qstep rises\n"); fails++; }
        prev = p;
    }
    run(&backend_cpu, img, w, h, 0.05f, rec, &nz);
    if (psnr(img, rec, w * h) < 45) { printf("FAIL: near-lossless roundtrip too lossy\n"); fails++; }
    free(img); free(rec);

    /* ---- integer inverse DCT vs floating point: dequantized coefficients are 8x the orthonormal transform (4x at 32x32, where
     * dequantization shifts right by one) ---- */
    for (int n = 4; n <= 32; n *= 2) {
        int worst = 0;
        for (int trial = 0; trial < 40; trial++) {
            int32_t co[1024] = { 0 }; double ref[1024];
            int nz = trial == 0 ? 1 : 1 + rand() % 12;                              /* trial 0: DC only */
            for (int k = 0; k < nz; k++) { int i = trial == 0 ? 0 : rand() % (n * n); co[i] = (rand() % 2001) - 1000; }
            for (int y = 0; y < n; y++) for (int x = 0; x < n; x++) {
                double sum = 0;
                for (int v = 0; v < n; v++) for (int u = 0; u < n; u++) if (co[v * n + u])
                    sum += (co[v * n + u] / (n == 32 ? 4.0 : 8.0)) * (v ? 1.0 : sqrt(0.5)) * (u ? 1.0 : sqrt(0.5)) * (2.0 / n) *
                           cos((2 * y + 1) * v * M_PI / (2.0 * n)) * cos((2 * x + 1) * u * M_PI / (2.0 * n));
                ref[y * n + x] = sum;
            }
            uint8_t px[1024]; memset(px, 128, sizeof px);
            inv_dct_add(co, n, px, n);
            for (int i = 0; i < n * n; i++) {
                double e = ref[i] + 128; e = e < 0 ? 0 : e > 255 ? 255 : e;           /* the add clips like the decoder */
                int d = abs((int)lround(e) - (int)px[i]); if (d > worst) worst = d;
            }
        }
        printf("inverse DCT %2dx%-2d vs float reference: worst difference %d level(s)\n", n, n, worst);
        if (worst > 2) { printf("FAIL: inverse DCT %d\n", n); fails++; }
    }

    /* ---- hierarchical motion search: reference picture R, current picture C(x,y) = R(x+3, y-2) + sparse noise ---- */
    int W = 200, H = 136;
    uint8_t *R = malloc(W * H), *C = malloc(W * H);
    for (int i = 0; i < W * H; i++) R[i] = (uint8_t)(rand() & 255);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++)
        C[y * W + x] = (uint8_t)(R[clampi(y - 2, 0, H - 1) * W + clampi(x + 3, 0, W - 1)] ^ (rand() % 7 == 0));
    /* C(x,y) = R(x+3,y-2) means cur(x,y) ~ ref(x+dx,y+dy) with (dx,dy) = (3,-2) */
    me_hier_out cpu, gpu; memset(&gpu, 0, sizeof gpu);
    if (me_out_alloc(&cpu, W, H)) return 1;
    void *cc = backend_cpu.create(W, H);
    backend_cpu.me_push(cc, R, W); backend_cpu.me_push(cc, C, W);
    if (backend_cpu.me_run(cc, 6, &cpu)) { printf("FAIL: cpu me_run\n"); return 1; }
    for (int l = 0; l < 4; l++) {                       /* interior blocks must find (3,-2); every SAD must equal brute force */
        int sz = 8 << l, ok = 0, tot = 0, sad_bad = 0;
        for (int by = 0; by < cpu.gh[l]; by++) for (int bx = 0; bx < cpu.gw[l]; bx++) {
            int i = by * cpu.gw[l] + bx;
            sad_bad += brute_sad(C, R, W, H, sz, bx, by, cpu.mvx[l][i], cpu.mvy[l][i]) != cpu.sad[l][i];
            if (bx * sz >= 16 && by * sz >= 16 && (bx + 1) * sz + 16 <= W && (by + 1) * sz + 16 <= H) { tot++; ok += cpu.mvx[l][i] == 3 && cpu.mvy[l][i] == -2; }
        }
        printf("cpu me level %d (%2dx%-2d): %d/%d interior blocks found (3,-2), %d SAD mismatches vs brute force\n", l, sz, sz, ok, tot, sad_bad);
        if (ok != tot || sad_bad) fails++;
    }
    for (int l = 1; l < 4; l++)                         /* a larger block's best SAD cannot beat the sum of its children's best SADs */
        for (int by = 0; by < cpu.gh[l]; by++) for (int bx = 0; bx < cpu.gw[l]; bx++) {
            uint32_t kids = 0;
            for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) {
                int cy = by * 2 + i, cx = bx * 2 + j;
                if (cy < cpu.gh[l - 1] && cx < cpu.gw[l - 1]) kids += cpu.sad[l - 1][cy * cpu.gw[l - 1] + cx];
            }
            if (cpu.sad[l][by * cpu.gw[l] + bx] < kids) { printf("FAIL: level %d SAD below sum of children\n", l); fails++; by = cpu.gh[l]; break; }
        }
#ifdef AV1C_HAVE_CUDA
    {   /* CUDA must match the CPU reference exactly (same SADs, same tie-breaks) at every level and several ranges */
        uint8_t *a = malloc(W * H);
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) a[y * W + x] = (uint8_t)((x / 16 + y / 16) % 3 == 0 ? 100 : 100 + (rand() % 2));   /* many ties */
        if (me_out_alloc(&gpu, W, H)) return 1;
        void *gc = backend_cuda.create(W, H);
        if (!gc) { printf("FAIL: cuda context creation\n"); fails++; }
        else {
            for (int pass = 0; pass < 2; pass++) {
                const uint8_t *p0 = pass ? a : R, *p1 = pass ? R : C;
                backend_cpu.me_push(cc, p0, W); backend_cpu.me_push(cc, p1, W);
                backend_cuda.me_push(gc, p0, W); backend_cuda.me_push(gc, p1, W);
                for (int range = 4; range <= 32; range *= 2) {
                    backend_cpu.me_run(cc, range, &cpu);
                    int r = backend_cuda.me_run(gc, range, &gpu), bad = r != 0 ? 1 : same_out(&cpu, &gpu);
                    printf("cuda me (%s picture) range %2d: %s\n", pass ? "tie-heavy" : "natural", range, bad ? "MISMATCH" : "identical to cpu");
                    if (bad) fails++;
                }
            }
            backend_cuda.destroy(gc);
        }
        free(a); me_out_free(&gpu);
        uint8_t *img2 = malloc(w * h), *rc = malloc(w * h), *rg = malloc(w * h); uint64_t nzc, nzg;
        for (int i = 0; i < w * h; i++) img2[i] = (uint8_t)(rand() & 255);
        run(&backend_cpu, img2, w, h, 8.f, rc, &nzc);
        if (run(&backend_cuda, img2, w, h, 8.f, rg, &nzg)) { printf("FAIL: cuda fdct run\n"); fails++; }
        else { int d = 0; for (int i = 0; i < w * h; i++) d += abs(rc[i] - rg[i]) > 1; printf("cuda dct vs cpu: %d px differ by >1\n", d); if (d) fails++; }
        free(img2); free(rc); free(rg);
    }
#endif
    backend_cpu.destroy(cc); me_out_free(&cpu); free(R); free(C);
    printf(fails ? "FAILED\n" : "all passed\n");
    return fails;
}
