#include "mc.h"
#include <stddef.h>
#include "interp_tables.h"

static int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

void mc_block(const uint8_t *ref, int rs, int pw, int ph, int x, int y, int w, int h,
              int mv_r, int mv_c, int subx, int suby, uint8_t *dst, int ds) {
    /* position in 1/16 sample units: luma uses 2*mv (1/8 -> 1/16), 4:2:0 chroma uses mv directly */
    int px = 16 * x + (subx ? mv_c : 2 * mv_c), py = 16 * y + (suby ? mv_r : 2 * mv_r);
    int ix = px >> 4, iy = py >> 4, fx = px & 15, fy = py & 15;
    const int16_t (*kx)[8] = w <= 4 ? sub_pel_filters_4 : sub_pel_filters_8;   /* filter family by block size */
    const int16_t (*ky)[8] = h <= 4 ? sub_pel_filters_4 : sub_pel_filters_8;
    int mid[(64 + 7) * 64];
    for (int r = 0; r < h + 7; r++) {
        const uint8_t *row = ref + (size_t)clampi(iy + r - 3, 0, ph - 1) * rs;
        for (int c = 0; c < w; c++) {
            int s = 0;
            for (int t = 0; t < 8; t++) s += kx[fx][t] * row[clampi(ix + c + t - 3, 0, pw - 1)];
            mid[r * 64 + c] = (s + 4) >> 3;                       /* InterRound0 = 3 */
        }
    }
    for (int r = 0; r < h; r++) for (int c = 0; c < w; c++) {
        int s = 0;
        for (int t = 0; t < 8; t++) s += ky[fy][t] * mid[(r + t) * 64 + c];
        int v = (s + 1024) >> 11;                                 /* InterRound1 = 11 (non-compound) */
        dst[r * ds + c] = (uint8_t)clampi(v, 0, 255);
    }
}
