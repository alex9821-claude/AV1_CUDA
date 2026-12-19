#include "bitwriter.h"
#include <stdlib.h>
#include <string.h>
int bw_init(bitwriter *w, size_t cap) {
    w->buf = calloc(cap, 1); w->cap = cap; w->nbits = 0;
    return w->buf ? 0 : -1;
}
void bw_put(bitwriter *w, uint32_t v, int n) {
    for (int i = n - 1; i >= 0; i--) {
        if ((w->nbits >> 3) >= w->cap) return;
        if ((v >> i) & 1) w->buf[w->nbits >> 3] |= 0x80 >> (w->nbits & 7);
        w->nbits++;
    }
}
void bw_trailing(bitwriter *w) {
    bw_put(w, 1, 1);
    while (w->nbits & 7) bw_put(w, 0, 1);
}
size_t bw_bytes(const bitwriter *w) { return (w->nbits + 7) >> 3; }
size_t leb128_write(uint8_t *dst, uint64_t v) {
    size_t n = 0;
    do { uint8_t b = v & 0x7f; v >>= 7; if (v) b |= 0x80; dst[n++] = b; } while (v);
    return n;
}
