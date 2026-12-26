/* av1cuda_cli in.y4m [-q qindex] [--cuda] [--keyint N] [--range px] [--random-mv] [-o out.ivf] [--recon out.yuv]
 * First frame is a key frame; later frames are single-reference inter frames (keyint 0 = never re-key). */
#include "av1cuda.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void le16(FILE *f, unsigned v) { fputc(v & 255, f); fputc((v >> 8) & 255, f); }
static void le32(FILE *f, unsigned v) { le16(f, v & 0xffff); le16(f, v >> 16); }
static void ivf_header(FILE *f, int w, int h, int fn, int fd, unsigned frames) {
    fwrite("DKIF", 1, 4, f); le16(f, 0); le16(f, 32); fwrite("AV01", 1, 4, f);
    le16(f, w); le16(f, h); le32(f, fn); le32(f, fd); le32(f, frames); le32(f, 0);
}

static int read_line(FILE *f, char *b, int n) {
    int i = 0, c; while (i < n - 1 && (c = fgetc(f)) != EOF) { if (c == '\n') break; b[i++] = (char)c; }
    b[i] = 0; return i > 0 || c == '\n';
}

int main(int argc, char **argv) {
    const char *in = NULL, *outp = NULL, *reconp = NULL; int q = 100, cuda = 0, keyint = 0, range = 16, rmv = 0, kbps = 0, nodb = 0, nocdef = 0, nolr = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-q") && i + 1 < argc) q = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cuda")) cuda = 1;
        else if (!strcmp(argv[i], "--keyint") && i + 1 < argc) keyint = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--range") && i + 1 < argc) range = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--random-mv")) rmv = 1;
        else if (!strcmp(argv[i], "--no-deblock")) nodb = 1;
        else if (!strcmp(argv[i], "--no-cdef")) nocdef = 1;
        else if (!strcmp(argv[i], "--no-lr")) nolr = 1;
        else if (!strcmp(argv[i], "--bitrate") && i + 1 < argc) kbps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-o") && i + 1 < argc) outp = argv[++i];
        else if (!strcmp(argv[i], "--recon") && i + 1 < argc) reconp = argv[++i];
        else in = argv[i];
    }
    if (!in) { fprintf(stderr, "usage: %s in.y4m [-q 1..255] [--cuda] [--range px] [--keyint N] [--bitrate kbps] [--no-deblock] [--no-cdef] [--no-lr] [-o out.ivf] [--recon out.yuv] [--random-mv]\n", argv[0]); return 2; }
    FILE *f = fopen(in, "rb"); if (!f) { perror(in); return 1; }
    char line[1024]; int w = 0, h = 0, fn = 30, fd = 1;
    if (!read_line(f, line, sizeof line) || strncmp(line, "YUV4MPEG2", 9)) { fprintf(stderr, "not a Y4M file\n"); return 1; }
    for (char *t = strtok(line + 9, " "); t; t = strtok(NULL, " ")) {
        if (t[0] == 'W') w = atoi(t + 1); else if (t[0] == 'H') h = atoi(t + 1);
        else if (t[0] == 'F') sscanf(t + 1, "%d:%d", &fn, &fd);
        else if (t[0] == 'C' && strncmp(t + 1, "420", 3)) { fprintf(stderr, "only 4:2:0 supported\n"); return 1; }
    }
    av1c_config cfg = { w, h, fn, fd, q, cuda, keyint, range, rmv, kbps * 1000, nodb, nocdef, nolr };
    av1c_encoder *e = av1c_create(&cfg); if (!e) { fprintf(stderr, "encoder init failed\n"); return 1; }
    size_t cw = (w + 1) / 2, ch = (h + 1) / 2, fsz = (size_t)w * h + 2 * cw * ch;
    uint8_t *buf = malloc(fsz); int n = 0; double sum = 0, total_bytes = 0;
    FILE *fo = outp ? fopen(outp, "wb") : NULL;
    if (outp && !fo) { perror(outp); return 1; }
    if (fo) ivf_header(fo, w, h, fn, fd, 0);
    while (read_line(f, line, sizeof line) && !strncmp(line, "FRAME", 5)) {
        if (fread(buf, 1, fsz, f) != fsz) break;
        av1c_frame fr = {{buf, buf + (size_t)w * h, buf + (size_t)w * h + cw * ch}, {w, (int)cw, (int)cw}};
        av1c_stats st; int r = av1c_encode_frame(e, &fr, &st);
        if (r) { fprintf(stderr, "frame %d failed: %d\n", n, r); return 1; }
        printf("frame %d %s: q%d %s backend, %zu bytes, PSNR Y/U/V %.2f/%.2f/%.2f dB, %.1f ms (motion search %.1f ms), lf %d/%d/%d cdef %d/%d/%d/%d lr %d%d%d", n, st.is_key ? "KEY  " : "INTER", st.qindex, st.backend, st.bytes, st.psnr_y, st.psnr_u, st.psnr_v, st.enc_ms, st.me_ms, st.lf_level[0], st.lf_level[2], st.lf_level[3], st.cdef[1], st.cdef[2], st.cdef[3], st.cdef[4], st.lr[0] / 2, st.lr[1] / 2, st.lr[2] / 2);
        if (!st.is_key) printf("  [%llu blocks: %llu zero, %llu nearest, %llu newmv, %llu skip, %llu large]", (unsigned long long)st.inter_blocks,
                               (unsigned long long)st.zero_blocks, (unsigned long long)st.nearest_blocks, (unsigned long long)st.newmv_blocks, (unsigned long long)st.skip_blocks, (unsigned long long)st.large_blocks);
        printf("\n");
        if (fo) {
            uint8_t *pk; size_t pn;
            if (av1c_receive_packet(e, &pk, &pn)) { fprintf(stderr, "no packet\n"); return 1; }
            le32(fo, (unsigned)pn); le32(fo, (unsigned)n); le32(fo, 0); fwrite(pk, 1, pn, fo); av1c_free(pk);
        }
        if (reconp) {   /* raw I420 of the encoder reconstruction, cropped */
            FILE *fr2 = fopen(reconp, n ? "ab" : "wb");
            for (int p = 0; p < 3; p++) { int st2; const uint8_t *rp = av1c_get_recon(e, p, &st2);
                int pw = p ? (int)cw : w, ph = p ? (int)ch : h;
                for (int y = 0; y < ph; y++) fwrite(rp + (size_t)y * st2, 1, pw, fr2); }
            fclose(fr2);
        }
        sum += st.psnr_y; total_bytes += (double)st.bytes; n++;
    }
    if (n) { printf("avg Y-PSNR %.2f dB over %d frames", sum / n, n); if (total_bytes) printf(", %.1f kbps at %.2f fps", total_bytes * 8.0 / 1000.0 * ((double)fn / fd) / n, (double)fn / fd); printf("\n"); }
    if (fo) { fseek(fo, 24, SEEK_SET); le32(fo, (unsigned)n); fclose(fo); }
    av1c_destroy(e); free(buf); fclose(f); return 0;
}
