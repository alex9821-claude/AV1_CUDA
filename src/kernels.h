#ifndef KERNELS_H
#define KERNELS_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Backend interface. Every stage that moves to the GPU gets a function here
 * with a CPU reference implementation, so GPU output can be diffed against it. */
typedef struct kernel_backend {
    const char *name;
    void *(*create)(int w, int h);
    void  (*destroy)(void *ctx);
    /* 8x8 forward DCT -> quantize -> dequantize -> inverse DCT, whole luma plane.
     * recon is written, returns count of nonzero quantized coeffs via *nz. */
    int   (*fdct_quant_recon)(void *ctx, const uint8_t *src, int stride,
                              float qstep, uint8_t *recon, uint64_t *nz);
    /* Full-search 16x16 SAD motion estimation, +-range pixels (<=127). mv = (dx,dy) with cur(x,y) ~ ref(x+dx,y+dy). */
    int   (*me_sad16)(void *ctx, const uint8_t *cur, int cur_stride, const uint8_t *ref, int ref_stride,
                      int range, int16_t *mv_x, int16_t *mv_y, uint32_t *best_sad);
} kernel_backend;

extern const kernel_backend backend_cpu;
#ifdef AV1C_HAVE_CUDA
extern const kernel_backend backend_cuda;
#endif
#ifdef __cplusplus
}
#endif
#endif
