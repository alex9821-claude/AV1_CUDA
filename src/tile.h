#ifndef TILE_H
#define TILE_H
#include <stddef.h>
#include <stdint.h>
typedef struct {
    int width, height, qindex;
    int adapt;                      /* CDF adaptation on (must match disable_cdf_update in header) */
    const uint8_t *src[3]; int src_stride[3];
    uint8_t *recon[3];              /* padded planes: (mi_cols*4 x mi_rows*4), chroma half */
    int recon_stride[3];
    uint64_t nonzero;               /* out: nonzero quantized luma coefficients */
    uint8_t *out_mi;                /* out (malloc'd): 4 planes of mi_rows*mi_cols bytes: wlog2, hlog2, skip, inter (caller frees) */
    /* inter frames (single reference LAST) */
    int is_inter;
    const uint8_t *ref[3]; int ref_stride[3];       /* previous reconstruction, padded planes */
    const int16_t *me_mvx[4], *me_mvy[4]; int me_gw[4];   /* open-loop full-pel motion per 8/16/32/64 block (px), NULL = none */
    int debug_random_mv; uint32_t seed;             /* test mode: pick MVs at random to exercise all syntax paths */
    uint64_t inter_blocks, skip_blocks, newmv_blocks, nearest_blocks, zero_blocks, large_blocks;   /* out: stats */
} tile_job;
typedef struct tile_ctx tile_ctx;
struct LrPlan;
/* Two-step tile coding. tile_begin codes the whole tile (decisions, prediction, reconstruction) and records the syntax
 * symbols in a log; the in-loop filters can then run on the reconstruction, and tile_finish range-codes the log, inserting
 * loop-restoration syntax (from `lr`, may be NULL) at each superblock. tile_abort discards a begun tile. */
int  tile_begin(tile_job *j, tile_ctx **ctx);
int  tile_finish(tile_ctx *ctx, const struct LrPlan *lr, uint8_t **out, size_t *size);
void tile_abort(tile_ctx *ctx);
/* Encodes the single tile of an intra frame. Writes recon[]. Returns 0 or negative AV1C_ERR. */
int tile_encode(tile_job *j, uint8_t **out, size_t *size);
#endif
