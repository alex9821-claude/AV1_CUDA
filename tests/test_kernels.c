/* Checks CPU reference sanity; when built with CUDA, also diffs CUDA vs CPU. */
#include "../src/kernels.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int run(const kernel_backend *be, const uint8_t *img, int w, int h, float qs,
               uint8_t *rec, uint64_t *nz) {
    void *c = be->create(w, h); if (!c) return -1;
    int r = be->fdct_quant_recon(c, img, w, qs, rec, nz); be->destroy(c); return r;
}
static double psnr(const uint8_t *a, const uint8_t *b, int n) {
    double se = 0; for (int i = 0; i < n; i++) { double d = (double)a[i] - b[i]; se += d * d; }
    return se == 0 ? 99 : 10 * log10(255.0 * 255.0 * n / se);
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
#ifdef AV1C_HAVE_CUDA
    uint8_t *rc = malloc(w * h); uint64_t nzc;
    run(&backend_cpu, img, w, h, 8.f, rec, &nz);
    if (run(&backend_cuda, img, w, h, 8.f, rc, &nzc)) { printf("FAIL: cuda run\n"); fails++; }
    else {
        int diff = 0; for (int i = 0; i < w * h; i++) diff += abs(rec[i] - rc[i]) > 1;
        printf("cuda vs cpu: %d px differ by >1, nz %llu vs %llu\n", diff, (unsigned long long)nzc, (unsigned long long)nz);
        if (diff) fails++;
    }
#endif
    /* ME: shift an image by (3,-2); search should recover that vector away from borders. */
    uint8_t *ref = malloc(w * h);
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        int sx = x + 3 < w ? x + 3 : w - 1, sy = y - 2 >= 0 ? y - 2 : 0;
        ref[y * w + x] = img[sy * w + sx]; }
    int bw = (w + 15) / 16, bh = (h + 15) / 16; int16_t mx[64], my[64]; uint32_t sad[64];
    void *c = backend_cpu.create(w, h);
    backend_cpu.me_sad16(c, img, w, ref, w, 6, mx, my, sad); backend_cpu.destroy(c);
    int ok = 0, tot = 0;
    for (int by = 1; by < bh - 1; by++) for (int bx = 1; bx < bw - 1; bx++) { tot++; ok += mx[by * bw + bx] == 3 && my[by * bw + bx] == -2 ? 0 : 0; }
    /* cur(x,y)=img; ref(x,y)=img(x+3,y-2) -> cur(x,y)=ref(x-3,y+2) -> mv=(-3,+2) */
    ok = 0; for (int by = 1; by < bh - 1; by++) for (int bx = 1; bx < bw - 1; bx++) ok += mx[by * bw + bx] == -3 && my[by * bw + bx] == 2;
    printf("me: %d/%d interior blocks recovered mv (-3,+2)\n", ok, tot);
    if (ok != tot) fails++;
#ifdef AV1C_HAVE_CUDA
    {   /* CUDA motion search must match the CPU reference exactly (same SAD, same tie-breaks) */
        int W = 200, H = 136; uint8_t *a = malloc(W * H), *b = malloc(W * H);
        for (int i = 0; i < W * H; i++) { a[i] = (uint8_t)(rand() & 255); }
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++)
            b[y * W + x] = (x > 5 && y > 4) ? a[(y - 4) * W + (x - 5)] ^ (rand() % 3 == 0) : (uint8_t)(rand() & 255);
        int nb = ((W + 15) / 16) * ((H + 15) / 16);
        int16_t *cx = malloc(nb * 2), *cy = malloc(nb * 2), *gx = malloc(nb * 2), *gy = malloc(nb * 2);
        uint32_t *cs = malloc(nb * 4), *gs = malloc(nb * 4);
        void *cc = backend_cpu.create(W, H), *gc = backend_cuda.create(W, H);
        if (!gc) { printf("FAIL: cuda context creation\n"); fails++; }
        else {
            for (int range = 4; range <= 32; range *= 2) {
                backend_cpu.me_sad16(cc, a, W, b, W, range, cx, cy, cs);
                int r = backend_cuda.me_sad16(gc, a, W, b, W, range, gx, gy, gs), bad = r != 0;
                for (int i = 0; i < nb && !r; i++) bad += cx[i] != gx[i] || cy[i] != gy[i] || cs[i] != gs[i];
                printf("cuda me range %2d: %s\n", range, bad ? "MISMATCH" : "identical to cpu");
                if (bad) fails++;
            }
            backend_cuda.destroy(gc);
        }
        backend_cpu.destroy(cc);
        free(a); free(b); free(cx); free(cy); free(gx); free(gy); free(cs); free(gs);
    }
#endif
    free(img); free(rec); free(ref);
    printf(fails ? "FAILED\n" : "all passed\n");
    return fails;
}
