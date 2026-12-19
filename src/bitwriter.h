#ifndef BITWRITER_H
#define BITWRITER_H
#include <stddef.h>
#include <stdint.h>
typedef struct { uint8_t *buf; size_t cap, nbits; } bitwriter;
int  bw_init(bitwriter *w, size_t cap);
void bw_put(bitwriter *w, uint32_t v, int nbits);   /* MSB first */
void bw_trailing(bitwriter *w);                      /* AV1 trailing_bits */
size_t bw_bytes(const bitwriter *w);
size_t leb128_write(uint8_t *dst, uint64_t v);
#endif
