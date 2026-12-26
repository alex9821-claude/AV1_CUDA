#ifndef LR_H
#define LR_H
#include <stdint.h>
#include "rangecoder.h"
/* Loop restoration (spec 7.17), Wiener filter only (frame restoration type WIENER, coded per unit by use_wiener).
 * 8-bit 4:2:0, no superres, one tile. */
typedef struct LrPlan {
    int w, h;                       /* luma frame size */
    int type[3];                    /* FrameRestorationType per plane: 0 = NONE, 2 = WIENER */
    int unit_shift, uv_shift;       /* lr_unit_shift (luma unit = 64 << unit_shift) and lr_uv_shift */
    int size[3], rows[3], cols[3];  /* unit size in plane samples, unit grid */
    uint8_t *use[3];                /* per unit: 1 = filter applied */
    int8_t (*coef[3])[2][3];        /* per unit: [pass][tap], pass 0 = vertical filter, pass 1 = horizontal */
} LrPlan;

int  lr_plan_init(LrPlan *lp, int w, int h, int unit_shift, int uv_shift);   /* all planes NONE; returns 0 on success */
void lr_plan_free(LrPlan *lp);

/* Encoder search + application. deb: deblocked frame (before CDEF), cdef: CDEF output, modified in place for the units
 * that use the filter. src: source frame. acq: quantizer step proxy for the rate term. Sets lp->type/use/coef. */
void lr_search_apply(LrPlan *lp, const uint8_t *const deb[3], uint8_t *const cdef[3], const int stride[3],
                     const uint8_t *const src[3], const int src_stride[3], int acq);

/* Syntax: state that lives for one tile (reference coefficients, adaptive CDF) and the per-superblock writer. */
typedef struct { uint16_t use_wiener[3]; int8_t ref[3][2][3]; } LrSyntax;
void lr_syntax_init(LrSyntax *st);
void lr_write_sb(ec_enc *ec, LrSyntax *st, const LrPlan *lp, int r, int c);   /* r, c: superblock origin in 4x4 units */
#endif
