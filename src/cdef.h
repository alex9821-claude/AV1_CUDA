#ifndef CDEF_H
#define CDEF_H
#include <stdint.h>
#include "deblock.h"
/* Constrained directional enhancement filter (spec 7.15), 8-bit 4:2:0, one strength set per frame (cdef_bits = 0). */
typedef struct {
    int damping;                    /* 3..6 (cdef_damping_minus_3 + 3) */
    int y_pri, y_sec;               /* luma primary 0..15, secondary 0,1,2,4 */
    int uv_pri, uv_sec;             /* chroma, same ranges */
} CdefParams;

typedef struct { uint8_t *dir; int32_t *var; int bw8, bh8; } CdefDirs;

/* Direction and variance of every 8x8 luma block that will be filtered (non-skip); input = deblocked luma. */
int  cdef_analyze(const uint8_t *luma, int stride, const DbInfo *info, CdefDirs *d);
void cdef_dirs_free(CdefDirs *d);
/* Filters the 64x64 filter block (fbx, fby) of the planes selected by plane_mask (bit p), reading `in` and writing
 * only the filtered 8x8 blocks of `out` (blocks whose four mi are all skip are left untouched). */
void cdef_fb(uint8_t *const out[3], const uint8_t *const in[3], const int stride[3], const DbInfo *info,
             const CdefDirs *d, int fbx, int fby, const CdefParams *p, int plane_mask);
#endif
