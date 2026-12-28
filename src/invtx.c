/* Inverse DCT 4/8 and the 2D driver, ported from SVT-AV1 inv_transforms.c
 * (svt_av1_idct4_new / idct8_new / inv_txfm2d_add_c), specialised to DCT_DCT, bd=8, cos_bit=12.
 * Copyright (c) 2021, Alliance for Open Media. BSD-3-Clause-Clear + AOM Patent License 1.0. */
#include "invtx.h"
#include <math.h>
#include <stdint.h>

#define COS_BIT 12
#define RANGE 16                              /* stage range for bd=8, row and col */
static int32_t cospi[64]; static int ready;
static void init(void) {
    if (ready) return;
    for (int i = 0; i < 64; i++) cospi[i] = (int32_t)lround(4096.0 * cos(M_PI * i / 128.0));
    ready = 1;
}
static int32_t rshift(int64_t v, int bit) { return (int32_t)((v + ((int64_t)1 << (bit - 1))) >> bit); }
static int32_t hb(int32_t w0, int32_t i0, int32_t w1, int32_t i1) { return rshift((int64_t)w0 * i0 + (int64_t)w1 * i1, COS_BIT); }
static int32_t clampb(int64_t v, int bit) {
    int64_t mx = ((int64_t)1 << (bit - 1)) - 1, mn = -((int64_t)1 << (bit - 1));
    return (int32_t)(v < mn ? mn : v > mx ? mx : v);
}
#define CL(x) clampb((x), RANGE)

static void idct4(const int32_t *in, int32_t *out) {
    int32_t b[4] = { in[0], in[2], in[1], in[3] }, s[4];
    s[0] = hb(cospi[32], b[0], cospi[32], b[1]);
    s[1] = hb(cospi[32], b[0], -cospi[32], b[1]);
    s[2] = hb(cospi[48], b[2], -cospi[16], b[3]);
    s[3] = hb(cospi[16], b[2], cospi[48], b[3]);
    out[0] = CL(s[0] + s[3]); out[1] = CL(s[1] + s[2]); out[2] = CL(s[1] - s[2]); out[3] = CL(s[0] - s[3]);
}

static void idct8(const int32_t *in, int32_t *out) {
    int32_t b[8] = { in[0], in[4], in[2], in[6], in[1], in[5], in[3], in[7] }, s[8], o[8];
    s[0] = b[0]; s[1] = b[1]; s[2] = b[2]; s[3] = b[3];
    s[4] = hb(cospi[56], b[4], -cospi[8], b[7]);
    s[5] = hb(cospi[24], b[5], -cospi[40], b[6]);
    s[6] = hb(cospi[40], b[5], cospi[24], b[6]);
    s[7] = hb(cospi[8], b[4], cospi[56], b[7]);
    o[0] = hb(cospi[32], s[0], cospi[32], s[1]);
    o[1] = hb(cospi[32], s[0], -cospi[32], s[1]);
    o[2] = hb(cospi[48], s[2], -cospi[16], s[3]);
    o[3] = hb(cospi[16], s[2], cospi[48], s[3]);
    o[4] = CL(s[4] + s[5]); o[5] = CL(s[4] - s[5]); o[6] = CL(-s[6] + s[7]); o[7] = CL(s[6] + s[7]);
    s[0] = CL(o[0] + o[3]); s[1] = CL(o[1] + o[2]); s[2] = CL(o[1] - o[2]); s[3] = CL(o[0] - o[3]);
    s[4] = o[4];
    s[5] = hb(-cospi[32], o[5], cospi[32], o[6]);
    s[6] = hb(cospi[32], o[5], cospi[32], o[6]);
    s[7] = o[7];
    out[0] = CL(s[0] + s[7]); out[1] = CL(s[1] + s[6]); out[2] = CL(s[2] + s[5]); out[3] = CL(s[3] + s[4]);
    out[4] = CL(s[3] - s[4]); out[5] = CL(s[2] - s[5]); out[6] = CL(s[1] - s[6]); out[7] = CL(s[0] - s[7]);
}


static void idct16(const int32_t *in, int32_t *out) {
    int32_t a[16], b[16];
    static const int idx[16] = { 0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15 };
    for (int i = 0; i < 16; i++) a[i] = in[idx[i]];
    for (int i = 0; i < 8; i++) b[i] = a[i];                                           /* stage 2 */
    b[8]  = hb(cospi[60], a[8], -cospi[4], a[15]);   b[9]  = hb(cospi[28], a[9], -cospi[36], a[14]);
    b[10] = hb(cospi[44], a[10], -cospi[20], a[13]); b[11] = hb(cospi[12], a[11], -cospi[52], a[12]);
    b[12] = hb(cospi[52], a[11], cospi[12], a[12]);  b[13] = hb(cospi[20], a[10], cospi[44], a[13]);
    b[14] = hb(cospi[36], a[9], cospi[28], a[14]);   b[15] = hb(cospi[4], a[8], cospi[60], a[15]);
    a[0] = b[0]; a[1] = b[1]; a[2] = b[2]; a[3] = b[3];                                /* stage 3 */
    a[4] = hb(cospi[56], b[4], -cospi[8], b[7]);  a[5] = hb(cospi[24], b[5], -cospi[40], b[6]);
    a[6] = hb(cospi[40], b[5], cospi[24], b[6]);  a[7] = hb(cospi[8], b[4], cospi[56], b[7]);
    a[8] = CL(b[8] + b[9]);   a[9] = CL(b[8] - b[9]);   a[10] = CL(-b[10] + b[11]); a[11] = CL(b[10] + b[11]);
    a[12] = CL(b[12] + b[13]); a[13] = CL(b[12] - b[13]); a[14] = CL(-b[14] + b[15]); a[15] = CL(b[14] + b[15]);
    b[0] = hb(cospi[32], a[0], cospi[32], a[1]);  b[1] = hb(cospi[32], a[0], -cospi[32], a[1]);   /* stage 4 */
    b[2] = hb(cospi[48], a[2], -cospi[16], a[3]); b[3] = hb(cospi[16], a[2], cospi[48], a[3]);
    b[4] = CL(a[4] + a[5]); b[5] = CL(a[4] - a[5]); b[6] = CL(-a[6] + a[7]); b[7] = CL(a[6] + a[7]);
    b[8] = a[8]; b[9] = hb(-cospi[16], a[9], cospi[48], a[14]); b[10] = hb(-cospi[48], a[10], -cospi[16], a[13]); b[11] = a[11];
    b[12] = a[12]; b[13] = hb(-cospi[16], a[10], cospi[48], a[13]); b[14] = hb(cospi[48], a[9], cospi[16], a[14]); b[15] = a[15];
    a[0] = CL(b[0] + b[3]); a[1] = CL(b[1] + b[2]); a[2] = CL(b[1] - b[2]); a[3] = CL(b[0] - b[3]);   /* stage 5 */
    a[4] = b[4]; a[5] = hb(-cospi[32], b[5], cospi[32], b[6]); a[6] = hb(cospi[32], b[5], cospi[32], b[6]); a[7] = b[7];
    a[8] = CL(b[8] + b[11]); a[9] = CL(b[9] + b[10]); a[10] = CL(b[9] - b[10]); a[11] = CL(b[8] - b[11]);
    a[12] = CL(-b[12] + b[15]); a[13] = CL(-b[13] + b[14]); a[14] = CL(b[13] + b[14]); a[15] = CL(b[12] + b[15]);
    b[0] = CL(a[0] + a[7]); b[1] = CL(a[1] + a[6]); b[2] = CL(a[2] + a[5]); b[3] = CL(a[3] + a[4]);   /* stage 6 */
    b[4] = CL(a[3] - a[4]); b[5] = CL(a[2] - a[5]); b[6] = CL(a[1] - a[6]); b[7] = CL(a[0] - a[7]);
    b[8] = a[8]; b[9] = a[9]; b[10] = hb(-cospi[32], a[10], cospi[32], a[13]); b[11] = hb(-cospi[32], a[11], cospi[32], a[12]);
    b[12] = hb(cospi[32], a[11], cospi[32], a[12]); b[13] = hb(cospi[32], a[10], cospi[32], a[13]); b[14] = a[14]; b[15] = a[15];
    for (int i = 0; i < 8; i++) { out[i] = CL(b[i] + b[15 - i]); out[15 - i] = CL(b[i] - b[15 - i]); }   /* stage 7 */
}

static void idct32(const int32_t *input, int32_t *output) {
    int32_t *bf0, *bf1;
    int32_t  step[32];
    bf1     = output;
    bf1[0]  = input[0];
    bf1[1]  = input[16];
    bf1[2]  = input[8];
    bf1[3]  = input[24];
    bf1[4]  = input[4];
    bf1[5]  = input[20];
    bf1[6]  = input[12];
    bf1[7]  = input[28];
    bf1[8]  = input[2];
    bf1[9]  = input[18];
    bf1[10] = input[10];
    bf1[11] = input[26];
    bf1[12] = input[6];
    bf1[13] = input[22];
    bf1[14] = input[14];
    bf1[15] = input[30];
    bf1[16] = input[1];
    bf1[17] = input[17];
    bf1[18] = input[9];
    bf1[19] = input[25];
    bf1[20] = input[5];
    bf1[21] = input[21];
    bf1[22] = input[13];
    bf1[23] = input[29];
    bf1[24] = input[3];
    bf1[25] = input[19];
    bf1[26] = input[11];
    bf1[27] = input[27];
    bf1[28] = input[7];
    bf1[29] = input[23];
    bf1[30] = input[15];
    bf1[31] = input[31];
    bf0     = output;
    bf1     = step;
    bf1[0]  = bf0[0];
    bf1[1]  = bf0[1];
    bf1[2]  = bf0[2];
    bf1[3]  = bf0[3];
    bf1[4]  = bf0[4];
    bf1[5]  = bf0[5];
    bf1[6]  = bf0[6];
    bf1[7]  = bf0[7];
    bf1[8]  = bf0[8];
    bf1[9]  = bf0[9];
    bf1[10] = bf0[10];
    bf1[11] = bf0[11];
    bf1[12] = bf0[12];
    bf1[13] = bf0[13];
    bf1[14] = bf0[14];
    bf1[15] = bf0[15];
    bf1[16] = hb(cospi[62], bf0[16], -cospi[2], bf0[31]);
    bf1[17] = hb(cospi[30], bf0[17], -cospi[34], bf0[30]);
    bf1[18] = hb(cospi[46], bf0[18], -cospi[18], bf0[29]);
    bf1[19] = hb(cospi[14], bf0[19], -cospi[50], bf0[28]);
    bf1[20] = hb(cospi[54], bf0[20], -cospi[10], bf0[27]);
    bf1[21] = hb(cospi[22], bf0[21], -cospi[42], bf0[26]);
    bf1[22] = hb(cospi[38], bf0[22], -cospi[26], bf0[25]);
    bf1[23] = hb(cospi[6], bf0[23], -cospi[58], bf0[24]);
    bf1[24] = hb(cospi[58], bf0[23], cospi[6], bf0[24]);
    bf1[25] = hb(cospi[26], bf0[22], cospi[38], bf0[25]);
    bf1[26] = hb(cospi[42], bf0[21], cospi[22], bf0[26]);
    bf1[27] = hb(cospi[10], bf0[20], cospi[54], bf0[27]);
    bf1[28] = hb(cospi[50], bf0[19], cospi[14], bf0[28]);
    bf1[29] = hb(cospi[18], bf0[18], cospi[46], bf0[29]);
    bf1[30] = hb(cospi[34], bf0[17], cospi[30], bf0[30]);
    bf1[31] = hb(cospi[2], bf0[16], cospi[62], bf0[31]);
    bf0     = step;
    bf1     = output;
    bf1[0]  = bf0[0];
    bf1[1]  = bf0[1];
    bf1[2]  = bf0[2];
    bf1[3]  = bf0[3];
    bf1[4]  = bf0[4];
    bf1[5]  = bf0[5];
    bf1[6]  = bf0[6];
    bf1[7]  = bf0[7];
    bf1[8]  = hb(cospi[60], bf0[8], -cospi[4], bf0[15]);
    bf1[9]  = hb(cospi[28], bf0[9], -cospi[36], bf0[14]);
    bf1[10] = hb(cospi[44], bf0[10], -cospi[20], bf0[13]);
    bf1[11] = hb(cospi[12], bf0[11], -cospi[52], bf0[12]);
    bf1[12] = hb(cospi[52], bf0[11], cospi[12], bf0[12]);
    bf1[13] = hb(cospi[20], bf0[10], cospi[44], bf0[13]);
    bf1[14] = hb(cospi[36], bf0[9], cospi[28], bf0[14]);
    bf1[15] = hb(cospi[4], bf0[8], cospi[60], bf0[15]);
    bf1[16] = CL(bf0[16] + bf0[17]);
    bf1[17] = CL(bf0[16] - bf0[17]);
    bf1[18] = CL(-bf0[18] + bf0[19]);
    bf1[19] = CL(bf0[18] + bf0[19]);
    bf1[20] = CL(bf0[20] + bf0[21]);
    bf1[21] = CL(bf0[20] - bf0[21]);
    bf1[22] = CL(-bf0[22] + bf0[23]);
    bf1[23] = CL(bf0[22] + bf0[23]);
    bf1[24] = CL(bf0[24] + bf0[25]);
    bf1[25] = CL(bf0[24] - bf0[25]);
    bf1[26] = CL(-bf0[26] + bf0[27]);
    bf1[27] = CL(bf0[26] + bf0[27]);
    bf1[28] = CL(bf0[28] + bf0[29]);
    bf1[29] = CL(bf0[28] - bf0[29]);
    bf1[30] = CL(-bf0[30] + bf0[31]);
    bf1[31] = CL(bf0[30] + bf0[31]);
    bf0     = output;
    bf1     = step;
    bf1[0]  = bf0[0];
    bf1[1]  = bf0[1];
    bf1[2]  = bf0[2];
    bf1[3]  = bf0[3];
    bf1[4]  = hb(cospi[56], bf0[4], -cospi[8], bf0[7]);
    bf1[5]  = hb(cospi[24], bf0[5], -cospi[40], bf0[6]);
    bf1[6]  = hb(cospi[40], bf0[5], cospi[24], bf0[6]);
    bf1[7]  = hb(cospi[8], bf0[4], cospi[56], bf0[7]);
    bf1[8]  = CL(bf0[8] + bf0[9]);
    bf1[9]  = CL(bf0[8] - bf0[9]);
    bf1[10] = CL(-bf0[10] + bf0[11]);
    bf1[11] = CL(bf0[10] + bf0[11]);
    bf1[12] = CL(bf0[12] + bf0[13]);
    bf1[13] = CL(bf0[12] - bf0[13]);
    bf1[14] = CL(-bf0[14] + bf0[15]);
    bf1[15] = CL(bf0[14] + bf0[15]);
    bf1[16] = bf0[16];
    bf1[17] = hb(-cospi[8], bf0[17], cospi[56], bf0[30]);
    bf1[18] = hb(-cospi[56], bf0[18], -cospi[8], bf0[29]);
    bf1[19] = bf0[19];
    bf1[20] = bf0[20];
    bf1[21] = hb(-cospi[40], bf0[21], cospi[24], bf0[26]);
    bf1[22] = hb(-cospi[24], bf0[22], -cospi[40], bf0[25]);
    bf1[23] = bf0[23];
    bf1[24] = bf0[24];
    bf1[25] = hb(-cospi[40], bf0[22], cospi[24], bf0[25]);
    bf1[26] = hb(cospi[24], bf0[21], cospi[40], bf0[26]);
    bf1[27] = bf0[27];
    bf1[28] = bf0[28];
    bf1[29] = hb(-cospi[8], bf0[18], cospi[56], bf0[29]);
    bf1[30] = hb(cospi[56], bf0[17], cospi[8], bf0[30]);
    bf1[31] = bf0[31];
    bf0     = step;
    bf1     = output;
    bf1[0]  = hb(cospi[32], bf0[0], cospi[32], bf0[1]);
    bf1[1]  = hb(cospi[32], bf0[0], -cospi[32], bf0[1]);
    bf1[2]  = hb(cospi[48], bf0[2], -cospi[16], bf0[3]);
    bf1[3]  = hb(cospi[16], bf0[2], cospi[48], bf0[3]);
    bf1[4]  = CL(bf0[4] + bf0[5]);
    bf1[5]  = CL(bf0[4] - bf0[5]);
    bf1[6]  = CL(-bf0[6] + bf0[7]);
    bf1[7]  = CL(bf0[6] + bf0[7]);
    bf1[8]  = bf0[8];
    bf1[9]  = hb(-cospi[16], bf0[9], cospi[48], bf0[14]);
    bf1[10] = hb(-cospi[48], bf0[10], -cospi[16], bf0[13]);
    bf1[11] = bf0[11];
    bf1[12] = bf0[12];
    bf1[13] = hb(-cospi[16], bf0[10], cospi[48], bf0[13]);
    bf1[14] = hb(cospi[48], bf0[9], cospi[16], bf0[14]);
    bf1[15] = bf0[15];
    bf1[16] = CL(bf0[16] + bf0[19]);
    bf1[17] = CL(bf0[17] + bf0[18]);
    bf1[18] = CL(bf0[17] - bf0[18]);
    bf1[19] = CL(bf0[16] - bf0[19]);
    bf1[20] = CL(-bf0[20] + bf0[23]);
    bf1[21] = CL(-bf0[21] + bf0[22]);
    bf1[22] = CL(bf0[21] + bf0[22]);
    bf1[23] = CL(bf0[20] + bf0[23]);
    bf1[24] = CL(bf0[24] + bf0[27]);
    bf1[25] = CL(bf0[25] + bf0[26]);
    bf1[26] = CL(bf0[25] - bf0[26]);
    bf1[27] = CL(bf0[24] - bf0[27]);
    bf1[28] = CL(-bf0[28] + bf0[31]);
    bf1[29] = CL(-bf0[29] + bf0[30]);
    bf1[30] = CL(bf0[29] + bf0[30]);
    bf1[31] = CL(bf0[28] + bf0[31]);
    bf0     = output;
    bf1     = step;
    bf1[0]  = CL(bf0[0] + bf0[3]);
    bf1[1]  = CL(bf0[1] + bf0[2]);
    bf1[2]  = CL(bf0[1] - bf0[2]);
    bf1[3]  = CL(bf0[0] - bf0[3]);
    bf1[4]  = bf0[4];
    bf1[5]  = hb(-cospi[32], bf0[5], cospi[32], bf0[6]);
    bf1[6]  = hb(cospi[32], bf0[5], cospi[32], bf0[6]);
    bf1[7]  = bf0[7];
    bf1[8]  = CL(bf0[8] + bf0[11]);
    bf1[9]  = CL(bf0[9] + bf0[10]);
    bf1[10] = CL(bf0[9] - bf0[10]);
    bf1[11] = CL(bf0[8] - bf0[11]);
    bf1[12] = CL(-bf0[12] + bf0[15]);
    bf1[13] = CL(-bf0[13] + bf0[14]);
    bf1[14] = CL(bf0[13] + bf0[14]);
    bf1[15] = CL(bf0[12] + bf0[15]);
    bf1[16] = bf0[16];
    bf1[17] = bf0[17];
    bf1[18] = hb(-cospi[16], bf0[18], cospi[48], bf0[29]);
    bf1[19] = hb(-cospi[16], bf0[19], cospi[48], bf0[28]);
    bf1[20] = hb(-cospi[48], bf0[20], -cospi[16], bf0[27]);
    bf1[21] = hb(-cospi[48], bf0[21], -cospi[16], bf0[26]);
    bf1[22] = bf0[22];
    bf1[23] = bf0[23];
    bf1[24] = bf0[24];
    bf1[25] = bf0[25];
    bf1[26] = hb(-cospi[16], bf0[21], cospi[48], bf0[26]);
    bf1[27] = hb(-cospi[16], bf0[20], cospi[48], bf0[27]);
    bf1[28] = hb(cospi[48], bf0[19], cospi[16], bf0[28]);
    bf1[29] = hb(cospi[48], bf0[18], cospi[16], bf0[29]);
    bf1[30] = bf0[30];
    bf1[31] = bf0[31];
    bf0     = step;
    bf1     = output;
    bf1[0]  = CL(bf0[0] + bf0[7]);
    bf1[1]  = CL(bf0[1] + bf0[6]);
    bf1[2]  = CL(bf0[2] + bf0[5]);
    bf1[3]  = CL(bf0[3] + bf0[4]);
    bf1[4]  = CL(bf0[3] - bf0[4]);
    bf1[5]  = CL(bf0[2] - bf0[5]);
    bf1[6]  = CL(bf0[1] - bf0[6]);
    bf1[7]  = CL(bf0[0] - bf0[7]);
    bf1[8]  = bf0[8];
    bf1[9]  = bf0[9];
    bf1[10] = hb(-cospi[32], bf0[10], cospi[32], bf0[13]);
    bf1[11] = hb(-cospi[32], bf0[11], cospi[32], bf0[12]);
    bf1[12] = hb(cospi[32], bf0[11], cospi[32], bf0[12]);
    bf1[13] = hb(cospi[32], bf0[10], cospi[32], bf0[13]);
    bf1[14] = bf0[14];
    bf1[15] = bf0[15];
    bf1[16] = CL(bf0[16] + bf0[23]);
    bf1[17] = CL(bf0[17] + bf0[22]);
    bf1[18] = CL(bf0[18] + bf0[21]);
    bf1[19] = CL(bf0[19] + bf0[20]);
    bf1[20] = CL(bf0[19] - bf0[20]);
    bf1[21] = CL(bf0[18] - bf0[21]);
    bf1[22] = CL(bf0[17] - bf0[22]);
    bf1[23] = CL(bf0[16] - bf0[23]);
    bf1[24] = CL(-bf0[24] + bf0[31]);
    bf1[25] = CL(-bf0[25] + bf0[30]);
    bf1[26] = CL(-bf0[26] + bf0[29]);
    bf1[27] = CL(-bf0[27] + bf0[28]);
    bf1[28] = CL(bf0[27] + bf0[28]);
    bf1[29] = CL(bf0[26] + bf0[29]);
    bf1[30] = CL(bf0[25] + bf0[30]);
    bf1[31] = CL(bf0[24] + bf0[31]);
    bf0     = output;
    bf1     = step;
    bf1[0]  = CL(bf0[0] + bf0[15]);
    bf1[1]  = CL(bf0[1] + bf0[14]);
    bf1[2]  = CL(bf0[2] + bf0[13]);
    bf1[3]  = CL(bf0[3] + bf0[12]);
    bf1[4]  = CL(bf0[4] + bf0[11]);
    bf1[5]  = CL(bf0[5] + bf0[10]);
    bf1[6]  = CL(bf0[6] + bf0[9]);
    bf1[7]  = CL(bf0[7] + bf0[8]);
    bf1[8]  = CL(bf0[7] - bf0[8]);
    bf1[9]  = CL(bf0[6] - bf0[9]);
    bf1[10] = CL(bf0[5] - bf0[10]);
    bf1[11] = CL(bf0[4] - bf0[11]);
    bf1[12] = CL(bf0[3] - bf0[12]);
    bf1[13] = CL(bf0[2] - bf0[13]);
    bf1[14] = CL(bf0[1] - bf0[14]);
    bf1[15] = CL(bf0[0] - bf0[15]);
    bf1[16] = bf0[16];
    bf1[17] = bf0[17];
    bf1[18] = bf0[18];
    bf1[19] = bf0[19];
    bf1[20] = hb(-cospi[32], bf0[20], cospi[32], bf0[27]);
    bf1[21] = hb(-cospi[32], bf0[21], cospi[32], bf0[26]);
    bf1[22] = hb(-cospi[32], bf0[22], cospi[32], bf0[25]);
    bf1[23] = hb(-cospi[32], bf0[23], cospi[32], bf0[24]);
    bf1[24] = hb(cospi[32], bf0[23], cospi[32], bf0[24]);
    bf1[25] = hb(cospi[32], bf0[22], cospi[32], bf0[25]);
    bf1[26] = hb(cospi[32], bf0[21], cospi[32], bf0[26]);
    bf1[27] = hb(cospi[32], bf0[20], cospi[32], bf0[27]);
    bf1[28] = bf0[28];
    bf1[29] = bf0[29];
    bf1[30] = bf0[30];
    bf1[31] = bf0[31];
    bf0     = step;
    bf1     = output;
    bf1[0]  = CL(bf0[0] + bf0[31]);
    bf1[1]  = CL(bf0[1] + bf0[30]);
    bf1[2]  = CL(bf0[2] + bf0[29]);
    bf1[3]  = CL(bf0[3] + bf0[28]);
    bf1[4]  = CL(bf0[4] + bf0[27]);
    bf1[5]  = CL(bf0[5] + bf0[26]);
    bf1[6]  = CL(bf0[6] + bf0[25]);
    bf1[7]  = CL(bf0[7] + bf0[24]);
    bf1[8]  = CL(bf0[8] + bf0[23]);
    bf1[9]  = CL(bf0[9] + bf0[22]);
    bf1[10] = CL(bf0[10] + bf0[21]);
    bf1[11] = CL(bf0[11] + bf0[20]);
    bf1[12] = CL(bf0[12] + bf0[19]);
    bf1[13] = CL(bf0[13] + bf0[18]);
    bf1[14] = CL(bf0[14] + bf0[17]);
    bf1[15] = CL(bf0[15] + bf0[16]);
    bf1[16] = CL(bf0[15] - bf0[16]);
    bf1[17] = CL(bf0[14] - bf0[17]);
    bf1[18] = CL(bf0[13] - bf0[18]);
    bf1[19] = CL(bf0[12] - bf0[19]);
    bf1[20] = CL(bf0[11] - bf0[20]);
    bf1[21] = CL(bf0[10] - bf0[21]);
    bf1[22] = CL(bf0[9] - bf0[22]);
    bf1[23] = CL(bf0[8] - bf0[23]);
    bf1[24] = CL(bf0[7] - bf0[24]);
    bf1[25] = CL(bf0[6] - bf0[25]);
    bf1[26] = CL(bf0[5] - bf0[26]);
    bf1[27] = CL(bf0[4] - bf0[27]);
    bf1[28] = CL(bf0[3] - bf0[28]);
    bf1[29] = CL(bf0[2] - bf0[29]);
    bf1[30] = CL(bf0[1] - bf0[30]);
    bf1[31] = CL(bf0[0] - bf0[31]);
}

void inv_dct_add(const int32_t *coef, int n, uint8_t *dst, int stride) {
    init();
    int32_t buf[1024], tin[32], tout[32];
    int row_shift = n >= 16 ? 2 : n == 8 ? 1 : 0, col_shift = 4;      /* inv_shift_{4x4,8x8,16x16,32x32} = {0,-4}, {-1,-4}, {-2,-4}, {-2,-4} */
    for (int r = 0; r < n; r++) {                            /* rows */
        for (int c = 0; c < n; c++) tin[c] = clampb(coef[r * n + c], 16);   /* bd + 8 */
        if (n == 32) idct32(tin, tout); else if (n == 16) idct16(tin, tout); else if (n == 8) idct8(tin, tout); else idct4(tin, tout);
        for (int c = 0; c < n; c++) buf[r * n + c] = row_shift ? rshift(tout[c], row_shift) : tout[c];
    }
    for (int c = 0; c < n; c++) {                            /* columns */
        for (int r = 0; r < n; r++) tin[r] = clampb(buf[r * n + c], 16);    /* max(bd + 6, 16) */
        if (n == 32) idct32(tin, tout); else if (n == 16) idct16(tin, tout); else if (n == 8) idct8(tin, tout); else idct4(tin, tout);
        for (int r = 0; r < n; r++) {
            int v = dst[r * stride + c] + rshift(tout[r], col_shift);
            dst[r * stride + c] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
        }
    }
}
