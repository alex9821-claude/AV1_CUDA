#include "rangecoder.h"
#include <stdlib.h>
#include <string.h>

int ec_init(ec_enc *e, size_t cap) {
    e->log = NULL;
    e->pre = malloc(cap * sizeof *e->pre); e->cap = cap; e->offs = 0;
    e->low = 0; e->rng = 0x8000; e->cnt = -9; e->err = e->pre ? 0 : 1; e->adapt = 0;
    return e->err;
}

static int ilog_nz(uint32_t x) { return 32 - __builtin_clz(x); }

static void normalize(ec_enc *e, uint64_t low, uint32_t rng) {
    int c = e->cnt, d = 16 - ilog_nz(rng), s = c + d;
    if (s >= 0) {
        if (e->offs + 2 > e->cap) { e->err = 1; return; }
        c += 16;
        uint64_t m = ((uint64_t)1 << c) - 1;
        if (s >= 8) { e->pre[e->offs++] = (uint16_t)(low >> c); low &= m; c -= 8; m >>= 8; }
        e->pre[e->offs++] = (uint16_t)(low >> c);
        s = c + d - 24;
        low &= m;
    }
    e->low = low << d; e->rng = rng << d; e->cnt = s;
}

static void encode_q15(ec_enc *e, unsigned fl, unsigned fh, int s, int nsyms) {
    uint64_t l = e->low; uint32_t r = e->rng; int N = nsyms - 1;
    if (fl < 32768) {
        uint32_t u = (((r >> 8) * (fl >> 6)) >> 1) + 4 * (N - (s - 1));
        uint32_t v = (((r >> 8) * (fh >> 6)) >> 1) + 4 * (N - s);
        l += r - u; r = u - v;
    } else {
        r -= (((r >> 8) * (fh >> 6)) >> 1) + 4 * (N - s);
    }
    normalize(e, l, r);
}

/* CDF adaptation, spec 8.3.? (icdf form as in libaom update_cdf). */
static void adapt(uint16_t *icdf, int s, int nsyms) {
    int count = icdf[nsyms];
    int rate = 3 + (count > 15) + (count > 31) + (nsyms > 3 ? 2 : 1);   /* Min(FloorLog2(N),2) */
    for (int i = 0; i < nsyms - 1; i++) {
        if (i < s) icdf[i] += (uint16_t)((32768 - icdf[i]) >> rate);
        else       icdf[i] -= (uint16_t)(icdf[i] >> rate);
    }
    icdf[nsyms] += (count < 32);
}

static ec_log_entry *log_push(ec_log *l) {
    if (l->n == l->cap) {
        size_t nc = l->cap ? l->cap * 2 : 4096; ec_log_entry *ne = realloc(l->e, nc * sizeof *ne);
        if (!ne) return NULL;
        l->e = ne; l->cap = nc;
    }
    return &l->e[l->n++];
}

void ec_symbol(ec_enc *e, int s, uint16_t *icdf, int nsyms) {
    if (e->log) {
        ec_log_entry *g = log_push(e->log); if (!g) { e->err = 1; return; }
        memcpy(g->cdf, icdf, (size_t)(nsyms + 1) * sizeof(uint16_t)); g->nsyms = (uint8_t)nsyms; g->sym = (uint8_t)s; g->kind = 0; g->val = 0;
        if (e->adapt) adapt(icdf, s, nsyms);
        return;
    }
    encode_q15(e, s > 0 ? icdf[s - 1] : 32768, icdf[s], s, nsyms);
    if (e->adapt) adapt(icdf, s, nsyms);
}

void ec_log_marker(ec_enc *e, int r, int c) {
    if (!e->log) return;
    ec_log_entry *g = log_push(e->log); if (!g) { e->err = 1; return; }
    g->kind = 2; g->val = (r << 16) | c; g->nsyms = 0; g->sym = 0;
}

void ec_literal(ec_enc *e, uint32_t v, int nbits) {
    if (e->log) {
        ec_log_entry *g = log_push(e->log); if (!g) { e->err = 1; return; }
        g->kind = 1; g->nsyms = (uint8_t)nbits; g->val = (int32_t)v; g->sym = 0;
        return;
    }
    static const uint16_t half[2] = { 16384, 0 };
    for (int i = nbits - 1; i >= 0; i--) {
        int b = (v >> i) & 1;
        encode_q15(e, b ? half[0] : 32768, b ? half[1] : half[0], b, 2);
    }
}

int ec_replay(ec_enc *dst, const ec_log *log, void (*marker)(void *, int, int), void *user) {
    int saved_adapt = dst->adapt; dst->adapt = 0; ec_log *saved_log = dst->log; dst->log = NULL;
    for (size_t i = 0; i < log->n; i++) {
        const ec_log_entry *g = &log->e[i];
        if (g->kind == 0) { uint16_t cdf[18]; memcpy(cdf, g->cdf, sizeof cdf); ec_symbol(dst, g->sym, cdf, g->nsyms); }
        else if (g->kind == 1) ec_literal(dst, (uint32_t)g->val, g->nsyms);
        else if (marker) { dst->adapt = saved_adapt; marker(user, g->val >> 16, g->val & 0xffff); dst->adapt = 0; }   /* extra syntax adapts as usual */
    }
    dst->adapt = saved_adapt; dst->log = saved_log;
    return dst->err;
}
void ec_log_free(ec_log *log) { free(log->e); log->e = NULL; log->n = log->cap = 0; }

uint8_t *ec_finish(ec_enc *e, size_t *size) {
    uint64_t l = e->low; int c = e->cnt, s = 10; uint64_t m = 0x3FFF;
    uint64_t en = ((l + m) & ~m) | (m + 1);
    s += c;
    size_t offs = e->offs;
    if (s > 0 && offs + 4 < e->cap) {
        uint64_t n = ((uint64_t)1 << (c + 16)) - 1;
        do { e->pre[offs++] = (uint16_t)(en >> (c + 16)); en &= n; s -= 8; c -= 8; n >>= 8; } while (s > 0);
    }
    uint8_t *out = malloc(offs ? offs : 1);
    if (!out || e->err) { free(out); free(e->pre); return NULL; }
    unsigned carry = 0;
    for (size_t i = offs; i-- > 0;) { carry += e->pre[i]; out[i] = (uint8_t)carry; carry >>= 8; }
    free(e->pre); *size = offs;
    return out;
}
