#ifndef RANGECODER_H
#define RANGECODER_H
#include <stddef.h>
#include <stdint.h>
/* AV1 multi-symbol range encoder (mirror of spec 8.2 decoder; algorithm as in libaom
 * entenc.c / SVT-AV1 bitstream_unit.c). CDFs are inverse CDFs with trailing counter. */
/* Optional symbol log: when ec_enc.log is set, symbols/literals are recorded (with a copy of the CDF as it was when the
 * symbol was coded) instead of being range-coded, and adaptation still happens immediately. ec_replay() later codes the
 * log, optionally inserting extra syntax at marker entries. This lets a syntax element that depends on the finished
 * frame (loop restoration) be written at an earlier position in the stream. */
typedef struct { uint16_t cdf[18]; uint8_t nsyms, sym, kind; int32_t val; } ec_log_entry;   /* kind: 0 symbol, 1 literal, 2 marker */
typedef struct { ec_log_entry *e; size_t n, cap; } ec_log;

typedef struct ec_enc_s {
    ec_log   *log;
    uint16_t *pre;      /* pre-carry bytes (each holds 8 bits + possible carry) */
    size_t    cap, offs;
    uint64_t  low;
    uint32_t  rng;
    int       cnt;
    int       err;
    int       adapt;    /* 1 = update CDFs after each symbol */
} ec_enc;
struct ec_enc_s;

int    ec_init(ec_enc *e, size_t cap_bytes);
void   ec_symbol(ec_enc *e, int s, uint16_t *icdf, int nsyms);   /* adapts icdf if e->adapt */
void   ec_literal(ec_enc *e, uint32_t v, int nbits);              /* equiprobable bits, MSB first */
void   ec_log_marker(struct ec_enc_s *e, int r, int c);
/* Codes every entry of `log` into `dst` (no adaptation: CDFs are the recorded copies). At marker entries `marker(user, r, c)`
 * is called and may code more symbols into dst. */
int    ec_replay(struct ec_enc_s *dst, const ec_log *log, void (*marker)(void *user, int r, int c), void *user);
void   ec_log_free(ec_log *log);
/* Returns malloc'd byte buffer; frees internal state. */
uint8_t *ec_finish(ec_enc *e, size_t *size);
#endif
