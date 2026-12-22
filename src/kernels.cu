// CUDA backend. Same interface and tie-breaking as the CPU reference (kernels_ref.c); tests/test_kernels.c
// requires the results to be identical. Written for Pascal (sm_61) and newer: only __syncthreads and shared
// memory are used (no warp intrinsics, no independent-scheduling assumptions).
#include "kernels.h"
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define CK(x) do { if ((x) != cudaSuccess) return -3; } while (0)
#define MEPAD 136

__constant__ float cDCT8[8][8];

// ---- 8x8 DCT/quant/recon (kept for the kernel test; not on the encode path) ----
__global__ void k_fdct_quant_recon(const uint8_t *src, int sstride, uint8_t *recon,
                                   int w, int h, float qstep, unsigned long long *nz) {
    __shared__ float blk[8][8], tmp[8][8];
    int tx = threadIdx.x & 7, ty = threadIdx.x >> 3;
    int x = min((int)(blockIdx.x * 8 + tx), w - 1), y = min((int)(blockIdx.y * 8 + ty), h - 1);
    blk[ty][tx] = (float)src[y * sstride + x] - 128.f;
    __syncthreads();
    float s = 0; for (int n = 0; n < 8; n++) s += cDCT8[tx][n] * blk[ty][n];
    tmp[ty][tx] = s; __syncthreads();
    s = 0; for (int n = 0; n < 8; n++) s += cDCT8[ty][n] * tmp[n][tx];
    float q = rintf(s / qstep);
    if (q != 0.f) atomicAdd(nz, 1ull);
    blk[ty][tx] = q * qstep; __syncthreads();
    s = 0; for (int k = 0; k < 8; k++) s += cDCT8[k][ty] * blk[k][tx];
    tmp[ty][tx] = s; __syncthreads();
    s = 0; for (int k = 0; k < 8; k++) s += cDCT8[k][tx] * tmp[ty][k];
    int px = blockIdx.x * 8 + tx, py = blockIdx.y * 8 + ty;
    if (px < w && py < h) recon[py * w + px] = (uint8_t)min(255, max(0, __float2int_rn(s + 128.f)));
}

// ---- open-loop hierarchical motion estimation ----
// Replicated-border padding of a picture (the semantics of "pixels beyond the frame").
__global__ void k_pad(const uint8_t *raw, int w, int h, uint8_t *dst, int pw, int ph) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= pw || y >= ph) return;
    int sx = min(max(x - MEPAD, 0), w - 1), sy = min(max(y - MEPAD, 0), h - 1);
    dst[(size_t)y * pw + x] = raw[(size_t)sy * w + sx];
}

struct MeArgs {
    const uint8_t *cur, *ref;
    int pw, gw0, gh0, gw1, gh1, gw2, gh2, gw3;
    int range, side, ncand;
    unsigned long long *key0, *key1, *key2, *key3;
};

// One CUDA block = one 64x64 region; thread t = the 8x8 block (t&7, t>>3) inside it.
// For every candidate vector the 8x8 SADs are summed through shared memory to 16x16, 32x32 and 64x64 and each
// level keeps the minimum of key = (sad << 32) | (|dx|+|dy| << 16) | candidate-index  (same order as the CPU).
__global__ void k_me_hier(MeArgs a) {
    __shared__ unsigned s8[64], s16[16], s32[4];
    const int t = threadIdx.x, tx = t & 7, ty = t >> 3;
    const int bx8 = blockIdx.x * 8 + tx, by8 = blockIdx.y * 8 + ty;
    const bool ex8 = bx8 < a.gw0 && by8 < a.gh0;
    // existence of the 16x16 (t<16) and 32x32 (t<4) block owned by this thread
    const int qy1 = t >> 2, qx1 = t & 3, qy2 = t >> 1, qx2 = t & 1;
    const bool ex16 = t < 16 && (int)(blockIdx.x * 4 + qx1) < a.gw1 && (int)(blockIdx.y * 4 + qy1) < a.gh1;
    const bool ex32 = t < 4 && (int)(blockIdx.x * 2 + qx2) < a.gw2 && (int)(blockIdx.y * 2 + qy2) < a.gh2;
    unsigned long long b8 = ~0ull, b16 = ~0ull, b32 = ~0ull, b64 = ~0ull;
    const size_t off = (size_t)(by8 * 8 + MEPAD) * a.pw + bx8 * 8 + MEPAD;
    const uint8_t *cp = a.cur + off;
    for (int c = 0; c < a.ncand; c++) {
        const int dx = c % a.side - a.range, dy = c / a.side - a.range;
        const unsigned long long tail = ((unsigned long long)(abs(dx) + abs(dy)) << 16) | (unsigned)c;
        unsigned sad = 0;
        if (ex8) {
            const uint8_t *rp = a.ref + off + (ptrdiff_t)dy * a.pw + dx;
            for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) sad += (unsigned)abs((int)cp[y * a.pw + x] - (int)rp[y * a.pw + x]);
            unsigned long long k = ((unsigned long long)sad << 32) | tail; if (k < b8) b8 = k;
        }
        s8[t] = sad; __syncthreads();
        if (t < 16) {                                       // non-existent 8x8 blocks contributed 0
            unsigned sum = 0;
            for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) sum += s8[(qy1 * 2 + i) * 8 + qx1 * 2 + j];
            s16[t] = sum;
            if (ex16) { unsigned long long k = ((unsigned long long)sum << 32) | tail; if (k < b16) b16 = k; }
        }
        __syncthreads();
        if (t < 4) {
            unsigned sum = s16[(qy2 * 2) * 4 + qx2 * 2] + s16[(qy2 * 2) * 4 + qx2 * 2 + 1] +
                           s16[(qy2 * 2 + 1) * 4 + qx2 * 2] + s16[(qy2 * 2 + 1) * 4 + qx2 * 2 + 1];
            s32[t] = sum;
            if (ex32) { unsigned long long k = ((unsigned long long)sum << 32) | tail; if (k < b32) b32 = k; }
        }
        __syncthreads();
        if (t == 0) {
            unsigned sum = s32[0] + s32[1] + s32[2] + s32[3];
            unsigned long long k = ((unsigned long long)sum << 32) | tail; if (k < b64) b64 = k;
        }
        __syncthreads();                                    // s8 is rewritten next iteration
    }
    if (ex8) a.key0[(size_t)by8 * a.gw0 + bx8] = b8;
    if (ex16) a.key1[(size_t)(blockIdx.y * 4 + qy1) * a.gw1 + blockIdx.x * 4 + qx1] = b16;
    if (ex32) a.key2[(size_t)(blockIdx.y * 2 + qy2) * a.gw2 + blockIdx.x * 2 + qx2] = b32;
    if (t == 0) a.key3[(size_t)blockIdx.y * a.gw3 + blockIdx.x] = b64;
}

struct cuda_ctx {
    int w, h, pw, ph, gw[4], gh[4];
    uint8_t *d_raw, *d_pad[2];
    int cur, frames;
    unsigned long long *d_key[4], *h_key[4];
    uint8_t *d_src, *d_rec; unsigned long long *d_nz;            // fdct test buffers
};

static void *cu_create(int w, int h) {
    float m[8][8];
    for (int k = 0; k < 8; k++) for (int n = 0; n < 8; n++)
        m[k][n] = (float)((k ? 1.0 : sqrt(0.5)) * 0.5 * cos((2 * n + 1) * k * M_PI / 16.0));
    if (cudaMemcpyToSymbol(cDCT8, m, sizeof m) != cudaSuccess) return NULL;
    cuda_ctx *c = (cuda_ctx *)calloc(1, sizeof *c); if (!c) return NULL;
    c->w = w; c->h = h; c->pw = w + 2 * MEPAD; c->ph = h + 2 * MEPAD;
    bool ok = cudaMalloc(&c->d_raw, (size_t)w * h) == cudaSuccess;
    for (int i = 0; i < 2; i++) ok = ok && cudaMalloc(&c->d_pad[i], (size_t)c->pw * c->ph) == cudaSuccess;
    for (int l = 0; l < 4; l++) {
        int sz = 8 << l; c->gw[l] = (w + sz - 1) / sz; c->gh[l] = (h + sz - 1) / sz;
        size_t n = (size_t)c->gw[l] * c->gh[l] * 8;
        ok = ok && cudaMalloc(&c->d_key[l], n) == cudaSuccess; c->h_key[l] = (unsigned long long *)malloc(n); ok = ok && c->h_key[l];
    }
    ok = ok && cudaMalloc(&c->d_src, (size_t)w * h) == cudaSuccess && cudaMalloc(&c->d_rec, (size_t)w * h) == cudaSuccess && cudaMalloc(&c->d_nz, 8) == cudaSuccess;
    if (!ok) { free(c); return NULL; }
    return c;
}
static void cu_destroy(void *vc) {
    cuda_ctx *c = (cuda_ctx *)vc; if (!c) return;
    cudaFree(c->d_raw); cudaFree(c->d_pad[0]); cudaFree(c->d_pad[1]); cudaFree(c->d_src); cudaFree(c->d_rec); cudaFree(c->d_nz);
    for (int l = 0; l < 4; l++) { cudaFree(c->d_key[l]); free(c->h_key[l]); }
    free(c);
}

static int cu_fdct_quant_recon(void *vc, const uint8_t *src, int stride, float qstep, uint8_t *recon, uint64_t *nz) {
    cuda_ctx *c = (cuda_ctx *)vc;
    CK(cudaMemcpy2D(c->d_src, c->w, src, stride, c->w, c->h, cudaMemcpyHostToDevice));
    CK(cudaMemset(c->d_nz, 0, 8));
    dim3 grid((c->w + 7) / 8, (c->h + 7) / 8);
    k_fdct_quant_recon<<<grid, 64>>>(c->d_src, c->w, c->d_rec, c->w, c->h, qstep, c->d_nz);
    CK(cudaGetLastError());
    CK(cudaMemcpy(recon, c->d_rec, (size_t)c->w * c->h, cudaMemcpyDeviceToHost));
    unsigned long long n; CK(cudaMemcpy(&n, c->d_nz, 8, cudaMemcpyDeviceToHost));
    *nz = n; return 0;
}

// Upload one picture (once) and build its padded copy; the previous picture's padded copy stays on the device.
static int cu_me_push(void *vc, const uint8_t *src, int stride) {
    cuda_ctx *c = (cuda_ctx *)vc;
    CK(cudaMemcpy2D(c->d_raw, c->w, src, stride, c->w, c->h, cudaMemcpyHostToDevice));
    c->cur ^= 1;
    dim3 blk(32, 8), grid((c->pw + 31) / 32, (c->ph + 7) / 8);
    k_pad<<<grid, blk>>>(c->d_raw, c->w, c->h, c->d_pad[c->cur], c->pw, c->ph);
    CK(cudaGetLastError());
    c->frames++; return 0;
}

static int cu_me_run(void *vc, int range, me_hier_out *o) {
    cuda_ctx *c = (cuda_ctx *)vc;
    if (c->frames < 2 || range < 1 || range > 127) return -1;
    MeArgs a;
    a.cur = c->d_pad[c->cur]; a.ref = c->d_pad[c->cur ^ 1]; a.pw = c->pw;
    a.gw0 = c->gw[0]; a.gh0 = c->gh[0]; a.gw1 = c->gw[1]; a.gh1 = c->gh[1]; a.gw2 = c->gw[2]; a.gh2 = c->gh[2]; a.gw3 = c->gw[3];
    a.range = range; a.side = 2 * range + 1; a.ncand = a.side * a.side;
    a.key0 = c->d_key[0]; a.key1 = c->d_key[1]; a.key2 = c->d_key[2]; a.key3 = c->d_key[3];
    k_me_hier<<<dim3(c->gw[3], c->gh[3]), 64>>>(a);
    CK(cudaGetLastError());
    for (int l = 0; l < 4; l++) {
        size_t n = (size_t)c->gw[l] * c->gh[l];
        CK(cudaMemcpy(c->h_key[l], c->d_key[l], n * 8, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; i++) {
            int cand = (int)(c->h_key[l][i] & 0xffff);
            o->mvx[l][i] = (int16_t)(cand % a.side - range); o->mvy[l][i] = (int16_t)(cand / a.side - range);
            o->sad[l][i] = (uint32_t)(c->h_key[l][i] >> 32);
        }
    }
    return 0;
}

extern "C" const kernel_backend backend_cuda = { "cuda", cu_create, cu_destroy, cu_fdct_quant_recon, cu_me_push, cu_me_run };
