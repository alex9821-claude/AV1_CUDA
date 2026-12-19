#ifndef RANGECODER_H
#define RANGECODER_H
#include <stddef.h>
#include <stdint.h>
/* AV1 multi-symbol range encoder (mirror of spec 8.2 decoder; algorithm as in libaom
 * entenc.c / SVT-AV1 bitstream_unit.c). CDFs are inverse CDFs with trailing counter. */
typedef struct {
    uint16_t *pre;      /* pre-carry bytes (each holds 8 bits + possible carry) */
    size_t    cap, offs;
    uint64_t  low;
    uint32_t  rng;
    int       cnt;
    int       err;
    int       adapt;    /* 1 = update CDFs after each symbol */
} ec_enc;

int    ec_init(ec_enc *e, size_t cap_bytes);
void   ec_symbol(ec_enc *e, int s, uint16_t *icdf, int nsyms);   /* adapts icdf if e->adapt */
void   ec_literal(ec_enc *e, uint32_t v, int nbits);              /* equiprobable bits, MSB first */
/* Returns malloc'd byte buffer; frees internal state. */
uint8_t *ec_finish(ec_enc *e, size_t *size);
#endif
