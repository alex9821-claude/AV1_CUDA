#ifndef DEBLOCK_H
#define DEBLOCK_H
#include <stdint.h>
/* AV1 deblocking (loop) filter, spec 7.14, for 8-bit 4:2:0, sharpness 0, no delta/segment adjustments. */
typedef struct {
    int mi_rows, mi_cols, width, height;       /* mi grid (4x4 units, padded to 8 pixels) and true frame size */
    const uint8_t *wlog2, *hlog2;              /* per-mi block width/height, log2 in mi units (8x8 -> 1) */
    const uint8_t *skip, *inter;               /* per-mi skip flag and is_inter */
} DbInfo;

/* Filters one plane in place. plane: 0 luma, 1/2 chroma. lvl_v / lvl_h: loop_filter_level for vertical /
 * horizontal edges (0 = that pass is skipped). The plane buffer is the padded reconstruction. */
void deblock_plane(uint8_t *pl, int stride, int plane, const DbInfo *info, int lvl_v, int lvl_h);
#endif
