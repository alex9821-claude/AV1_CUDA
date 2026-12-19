#ifndef MC_H
#define MC_H
#include <stdint.h>
/* Block inter prediction for one plane, non-scaled reference, EIGHTTAP (regular) filter,
 * single (non-compound) prediction, 8-bit. Follows spec 7.11.3.3/7.11.3.4:
 *  x,y: block position in the plane; mv_r/mv_c: luma MV in 1/8 pel; subx/suby: plane subsampling.
 *  plane_w/h: true (unpadded) plane size; reference reads are clamped to it. */
void mc_block(const uint8_t *ref, int ref_stride, int plane_w, int plane_h,
              int x, int y, int w, int h, int mv_r, int mv_c, int subx, int suby,
              uint8_t *dst, int dst_stride);
#endif
