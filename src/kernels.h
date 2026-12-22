#ifndef KERNELS_H
#define KERNELS_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Hierarchical motion-search results for block sizes 8, 16, 32, 64 (level 0..3). Block grids are
 * ceil(w / size) x ceil(h / size); entries are raster order. mv = (dx,dy) full-pel with
 * cur(x,y) ~ ref(x+dx, y+dy). A block exists if its top-left corner is inside the frame; pixels beyond the
 * frame are the edge-replicated image (so overhanging blocks and out-of-frame displacements are well defined). */
typedef struct me_hier_out {
    int16_t *mvx[4], *mvy[4];
    uint32_t *sad[4];
    int gw[4], gh[4];
} me_hier_out;
int  me_out_alloc(me_hier_out *o, int w, int h);       /* returns 0 on success */
void me_out_free(me_hier_out *o);

/* Backend interface. Every stage that moves to the GPU gets a function here with a CPU reference
 * implementation, so GPU output can be diffed against it. */
typedef struct kernel_backend {
    const char *name;
    void *(*create)(int w, int h);
    void  (*destroy)(void *ctx);
    /* 8x8 forward DCT -> quantize -> dequantize -> inverse DCT, whole luma plane.
     * recon is written, returns count of nonzero quantized coeffs via *nz. */
    int   (*fdct_quant_recon)(void *ctx, const uint8_t *src, int stride,
                              float qstep, uint8_t *recon, uint64_t *nz);
    /* Open-loop motion estimation. me_push makes `src` the current picture and the previously pushed picture
     * the reference (the backend keeps both resident: each frame is transferred once). me_run then searches
     * current vs reference, full search +-range pixels (<= 127), all four block sizes in one pass.
     * Ties: smaller SAD, then smaller |dx|+|dy|, then earlier in raster order of (dy,dx). Needs two pushes. */
    int   (*me_push)(void *ctx, const uint8_t *src, int stride);
    int   (*me_run)(void *ctx, int range, me_hier_out *out);
} kernel_backend;

extern const kernel_backend backend_cpu;
#ifdef AV1C_HAVE_CUDA
extern const kernel_backend backend_cuda;
#endif
#ifdef __cplusplus
}
#endif
#endif
