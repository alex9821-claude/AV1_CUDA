// CUDA backend. UNTESTED: written without access to nvcc/GPU. Validate against
// backend_cpu using tests/test_kernels.c on a CUDA machine before relying on it.
#include "kernels.h"
#include <cuda_runtime.h>
#include <math.h>
#include <stdlib.h>

#define CK(x) do { if ((x) != cudaSuccess) return -3; } while (0)

__constant__ float cDCT8[8][8];

// One block per 8x8 tile, 64 threads (one per coefficient / pixel).
__global__ void k_fdct_quant_recon(const uint8_t *src, int sstride, uint8_t *recon,
                                   int w, int h, float qstep, unsigned long long *nz) {
    __shared__ float blk[8][8], tmp[8][8];
    int tx = threadIdx.x & 7, ty = threadIdx.x >> 3;
    int x = min((int)(blockIdx.x * 8 + tx), w - 1), y = min((int)(blockIdx.y * 8 + ty), h - 1);
    blk[ty][tx] = (float)src[y * sstride + x] - 128.f;
    __syncthreads();
    float s = 0; for (int n = 0; n < 8; n++) s += cDCT8[tx][n] * blk[ty][n];        // rows
    tmp[ty][tx] = s; __syncthreads();
    s = 0; for (int n = 0; n < 8; n++) s += cDCT8[ty][n] * tmp[n][tx];              // cols
    float q = rintf(s / qstep);
    if (q != 0.f) atomicAdd(nz, 1ull);
    blk[ty][tx] = q * qstep; __syncthreads();
    s = 0; for (int k = 0; k < 8; k++) s += cDCT8[k][ty] * blk[k][tx];              // inv cols
    tmp[ty][tx] = s; __syncthreads();
    s = 0; for (int k = 0; k < 8; k++) s += cDCT8[k][tx] * tmp[ty][k];              // inv rows
    int px = blockIdx.x * 8 + tx, py = blockIdx.y * 8 + ty;
    if (px < w && py < h) recon[py * w + px] = (uint8_t)min(255, max(0, __float2int_rn(s + 128.f)));
}

// One block per 16x16 tile; each thread evaluates candidates strided over the
// search window, then a block reduction picks the minimum SAD (ties -> smaller |mv|).
__global__ void k_me_sad16(const uint8_t *cur, const uint8_t *ref, int stride, int w, int h,
                           int range, int16_t *mvx, int16_t *mvy, uint32_t *best, int bw) {
    int side = 2 * range + 1, ncand = side * side;
    unsigned long long mine = ~0ull;
    for (int c = threadIdx.x; c < ncand; c += blockDim.x) {
        int dx = c % side - range, dy = c / side - range;
        uint32_t s = 0;
        for (int yy = 0; yy < 16; yy++) for (int xx = 0; xx < 16; xx++) {
            int cx = min((int)(blockIdx.x * 16 + xx), w - 1), cy = min((int)(blockIdx.y * 16 + yy), h - 1);
            int rx = min(max(cx + dx, 0), w - 1), ry = min(max(cy + dy, 0), h - 1);
            s += abs((int)cur[cy * stride + cx] - (int)ref[ry * stride + rx]);
        }
        unsigned long long key = ((unsigned long long)s << 32) | ((abs(dx) + abs(dy)) << 16) | (unsigned)c;
        if (key < mine) mine = key;
    }
    __shared__ unsigned long long red[256];
    red[threadIdx.x] = mine; __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o && red[threadIdx.x + o] < red[threadIdx.x]) red[threadIdx.x] = red[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        int c = (int)(red[0] & 0xffff), i = blockIdx.y * bw + blockIdx.x;
        mvx[i] = (int16_t)(c % side - range); mvy[i] = (int16_t)(c / side - range);
        best[i] = (uint32_t)(red[0] >> 32);
    }
}

struct cuda_ctx { int w, h; uint8_t *d_src, *d_ref, *d_rec; unsigned long long *d_nz; };

static void *cu_create(int w, int h) {
    float m[8][8];
    for (int k = 0; k < 8; k++) for (int n = 0; n < 8; n++)
        m[k][n] = (float)((k ? 1.0 : sqrt(0.5)) * 0.5 * cos((2 * n + 1) * k * M_PI / 16.0));
    if (cudaMemcpyToSymbol(cDCT8, m, sizeof m) != cudaSuccess) return NULL;
    cuda_ctx *c = (cuda_ctx *)calloc(1, sizeof *c); c->w = w; c->h = h;
    if (cudaMalloc(&c->d_src, (size_t)w * h) || cudaMalloc(&c->d_ref, (size_t)w * h) ||
        cudaMalloc(&c->d_rec, (size_t)w * h) || cudaMalloc(&c->d_nz, 8)) { free(c); return NULL; }
    return c;
}
static void cu_destroy(void *vc) {
    cuda_ctx *c = (cuda_ctx *)vc; if (!c) return;
    cudaFree(c->d_src); cudaFree(c->d_ref); cudaFree(c->d_rec); cudaFree(c->d_nz); free(c);
}

static int cu_fdct_quant_recon(void *vc, const uint8_t *src, int stride, float qstep,
                               uint8_t *recon, uint64_t *nz) {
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

static int cu_me_sad16(void *vc, const uint8_t *cur, int cstride, const uint8_t *ref, int rstride, int range,
                       int16_t *mvx, int16_t *mvy, uint32_t *best) {
    cuda_ctx *c = (cuda_ctx *)vc; int bw = (c->w + 15) / 16, bh = (c->h + 15) / 16, nb = bw * bh;
    int16_t *dx, *dy; uint32_t *db;
    CK(cudaMemcpy2D(c->d_src, c->w, cur, cstride, c->w, c->h, cudaMemcpyHostToDevice));
    CK(cudaMemcpy2D(c->d_ref, c->w, ref, rstride, c->w, c->h, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dx, nb * 2)); CK(cudaMalloc(&dy, nb * 2)); CK(cudaMalloc(&db, nb * 4));
    k_me_sad16<<<dim3(bw, bh), 256>>>(c->d_src, c->d_ref, c->w, c->w, c->h, range, dx, dy, db, bw);
    CK(cudaGetLastError());
    CK(cudaMemcpy(mvx, dx, nb * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(mvy, dy, nb * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(best, db, nb * 4, cudaMemcpyDeviceToHost));
    cudaFree(dx); cudaFree(dy); cudaFree(db); return 0;
}

extern "C" const kernel_backend backend_cuda = { "cuda", cu_create, cu_destroy, cu_fdct_quant_recon, cu_me_sad16 };
