#ifndef INVTX_H
#define INVTX_H
#include <stdint.h>
/* Bit-exact AV1 inverse DCT_DCT (8-bit): coef is row-major n*n (row = vertical freq),
 * result is added to dst (prediction) with clipping. n = 4, 8, 16 or 32. */
void inv_dct_add(const int32_t *coef, int n, uint8_t *dst, int stride);
#endif
