/* OBU framing + sequence header (AV1 spec 5.3, 5.5). Profile 0, 8-bit 4:2:0,
 * intra-capable tool set, CDEF/restoration advertised but unused until stage 4.
 * NOTE: not yet verified against dav1d/aomdec -- do that before trusting it. */
#include "obu.h"
#include "bitwriter.h"
#include <stdlib.h>
#include <string.h>

enum { OBU_SEQ_HDR = 1, OBU_TD = 2 };

static int bits_for(int v) { int n = 1; while ((1 << n) <= v) n++; return n; }

static size_t put_obu(uint8_t *dst, int type, const uint8_t *payload, size_t len) {
    size_t n = 0;
    dst[n++] = (uint8_t)((type << 3) | 0x02);     /* has_size_field = 1 */
    n += leb128_write(dst + n, len);
    if (len) memcpy(dst + n, payload, len);
    return n + len;
}

static int seq_payload(int width, int height, bitwriter *wp) {
    bitwriter w = {0};
    if (bw_init(&w, 64)) return -1;
    int wb = bits_for(width - 1), hb = bits_for(height - 1);

    bw_put(&w, 0, 3);            /* seq_profile */
    bw_put(&w, 0, 1);            /* still_picture */
    bw_put(&w, 0, 1);            /* reduced_still_picture_header */
    bw_put(&w, 0, 1);            /* timing_info_present_flag */
    bw_put(&w, 0, 1);            /* initial_display_delay_present_flag */
    bw_put(&w, 0, 5);            /* operating_points_cnt_minus_1 */
    bw_put(&w, 0, 12);           /* operating_point_idc[0] */
    int level = AV1C_SEQ_LEVEL_IDX;   /* 5.1: generous default */
    bw_put(&w, level, 5);        /* seq_level_idx[0] */
    if (level > 7) bw_put(&w, 0, 1);  /* seq_tier[0] */
    bw_put(&w, wb - 1, 4);       /* frame_width_bits_minus_1 */
    bw_put(&w, hb - 1, 4);       /* frame_height_bits_minus_1 */
    bw_put(&w, width - 1, wb);   /* max_frame_width_minus_1 */
    bw_put(&w, height - 1, hb);  /* max_frame_height_minus_1 */
    bw_put(&w, 0, 1);            /* frame_id_numbers_present_flag */
    bw_put(&w, 0, 1);            /* use_128x128_superblock (64x64) */
    bw_put(&w, 0, 1);            /* enable_filter_intra */
    bw_put(&w, 1, 1);            /* enable_intra_edge_filter */
    bw_put(&w, 0, 1);            /* enable_interintra_compound */
    bw_put(&w, 0, 1);            /* enable_masked_compound */
    bw_put(&w, 0, 1);            /* enable_warped_motion */
    bw_put(&w, 0, 1);            /* enable_dual_filter */
    bw_put(&w, 0, 1);            /* enable_order_hint */
    bw_put(&w, 0, 1);            /* seq_choose_screen_content_tools */
    bw_put(&w, 0, 1);            /* seq_force_screen_content_tools = 0 */
    bw_put(&w, 0, 1);            /* enable_superres */
    bw_put(&w, 1, 1);            /* enable_cdef */
    bw_put(&w, 1, 1);            /* enable_restoration */
    /* color_config */
    bw_put(&w, 0, 1);            /* high_bitdepth */
    bw_put(&w, 0, 1);            /* mono_chrome */
    bw_put(&w, 0, 1);            /* color_description_present_flag */
    bw_put(&w, 0, 1);            /* color_range (limited) */
    bw_put(&w, 0, 2);            /* chroma_sample_position */
    bw_put(&w, 0, 1);            /* separate_uv_delta_q */
    bw_put(&w, 0, 1);            /* film_grain_params_present */
    bw_trailing(&w);
    *wp = w;
    return 0;
}

int obu_write_td(uint8_t *dst) { return (int)put_obu(dst, OBU_TD, NULL, 0); }

int obu_write_seq(int width, int height, uint8_t *dst) {
    bitwriter w; if (seq_payload(width, height, &w)) return -1;
    int n = (int)put_obu(dst, OBU_SEQ_HDR, w.buf, bw_bytes(&w));
    free(w.buf); return n;
}

int obu_write_headers(int width, int height, uint8_t **out, size_t *size) {
    uint8_t *buf = malloc(64); if (!buf) return -1;
    int n = obu_write_td(buf), m = obu_write_seq(width, height, buf + n);
    if (m < 0) { free(buf); return -1; }
    *out = buf; *size = (size_t)(n + m); return 0;
}

static int tile_log2(int blk, int target) { int k = 0; while ((blk << k) < target) k++; return k; }

/* Uncompressed header for our fixed tool set (spec 5.9): key frame, shown, 64x64 SBs,
 * single tile, no segmentation/delta-q/loop-filter/cdef/restoration, TX_MODE_LARGEST. */
int obu_write_frame(int width, int height, int base_q_idx, int disable_cdf_update, int is_key, const int lf[4], const int cdef[5], const int lr[5],
                    const uint8_t *tile, size_t tile_size, uint8_t **out, size_t *size) {
    bitwriter w; if (bw_init(&w, 64)) return -1;
    int mi_cols = 2 * ((width + 7) >> 3), mi_rows = 2 * ((height + 7) >> 3);
    int sb_cols = (mi_cols + 15) >> 4, sb_rows = (mi_rows + 15) >> 4;

    bw_put(&w, 0, 1);                 /* show_existing_frame */
    bw_put(&w, is_key ? 0 : 1, 2);    /* frame_type: KEY_FRAME or INTER_FRAME */
    bw_put(&w, 1, 1);                 /* show_frame */
    if (!is_key) bw_put(&w, 1, 1);    /* error_resilient_mode = 1: default CDFs, no ref-context state */
    bw_put(&w, disable_cdf_update, 1);
    bw_put(&w, 0, 1);                 /* frame_size_override_flag */
    if (!is_key) {
        bw_put(&w, 0x01, 8);          /* refresh_frame_flags: refresh slot 0 only */
        for (int i = 0; i < 7; i++) bw_put(&w, 0, 3);   /* ref_frame_idx[i] = slot 0 */
    }
    bw_put(&w, 0, 1);                 /* render_and_frame_size_different */
    if (!is_key) {
        bw_put(&w, 0, 1);             /* allow_high_precision_mv = 0 (MVs are multiples of 1/4 pel) */
        bw_put(&w, 0, 1);             /* is_filter_switchable = 0 */
        bw_put(&w, 0, 2);             /* interpolation_filter = EIGHTTAP */
        bw_put(&w, 0, 1);             /* is_motion_mode_switchable = 0 */
    }
    if (!disable_cdf_update) bw_put(&w, 1, 1);   /* disable_frame_end_update_cdf */
    /* tile_info: uniform spacing, 1 tile */
    int max_tile_w_sb = 4096 >> 6, max_tile_area_sb = (4096 * 2304) >> 12;
    int min_log2_cols = tile_log2(max_tile_w_sb, sb_cols);
    int max_log2_cols = tile_log2(1, sb_cols < 64 ? sb_cols : 64);
    int max_log2_rows = tile_log2(1, sb_rows < 64 ? sb_rows : 64);
    int min_log2_tiles = min_log2_cols; { int t = tile_log2(max_tile_area_sb, sb_rows * sb_cols); if (t > min_log2_tiles) min_log2_tiles = t; }
    bw_put(&w, 1, 1);                 /* uniform_tile_spacing_flag */
    if (min_log2_cols < max_log2_cols) bw_put(&w, 0, 1);          /* increment_tile_cols_log2 = 0 */
    int min_log2_rows = min_log2_tiles - min_log2_cols; if (min_log2_rows < 0) min_log2_rows = 0;
    if (min_log2_rows < max_log2_rows) bw_put(&w, 0, 1);          /* increment_tile_rows_log2 = 0 */
    /* quantization_params */
    bw_put(&w, base_q_idx, 8);
    bw_put(&w, 0, 1);                 /* DeltaQYDc delta_coded */
    bw_put(&w, 0, 1);                 /* DeltaQUDc */
    bw_put(&w, 0, 1);                 /* DeltaQUAc */
    bw_put(&w, 0, 1);                 /* using_qmatrix */
    bw_put(&w, 0, 1);                 /* segmentation_enabled */
    if (base_q_idx > 0) bw_put(&w, 0, 1);   /* delta_q_present */
    /* loop_filter_params: luma vertical/horizontal levels, chroma levels only if luma is filtered, sharpness 0, no deltas */
    bw_put(&w, lf[0], 6); bw_put(&w, lf[1], 6);
    if (lf[0] || lf[1]) { bw_put(&w, lf[2], 6); bw_put(&w, lf[3], 6); }
    bw_put(&w, 0, 3); bw_put(&w, 0, 1);
    /* cdef_params: one strength set (cdef_bits = 0): damping-3, then luma pri/sec and chroma pri/sec (sec 4 is coded as 3) */
    bw_put(&w, cdef[0] - 3, 2); bw_put(&w, 0, 2);
    bw_put(&w, cdef[1], 4); bw_put(&w, cdef[2] == 4 ? 3 : cdef[2], 2);
    bw_put(&w, cdef[3], 4); bw_put(&w, cdef[4] == 4 ? 3 : cdef[4], 2);
    /* lr_params: lr_type per plane (2 bits: 0 NONE, 2 WIENER), then unit size shift, then the chroma shift if chroma is restored */
    for (int i = 0; i < 3; i++) bw_put(&w, lr[i], 2);
    if (lr[0] || lr[1] || lr[2]) {
        bw_put(&w, lr[3] > 0, 1); if (lr[3] > 0) bw_put(&w, lr[3] - 1, 1);       /* lr_unit_shift / lr_unit_extra_shift (64x64 superblocks) */
        if (lr[1] || lr[2]) bw_put(&w, lr[4], 1);                                  /* lr_uv_shift */
    }
    bw_put(&w, 0, 1);                 /* tx_mode_select = 0 -> TX_MODE_LARGEST */
    if (!is_key) bw_put(&w, 0, 1);    /* reference_select = 0: single reference only */
    bw_put(&w, 0, 1);                 /* reduced_tx_set */
    if (!is_key) for (int i = 0; i < 7; i++) bw_put(&w, 0, 1);   /* is_global = 0 for each reference */
    while (w.nbits & 7) bw_put(&w, 0, 1);   /* byte_alignment (frame header -> tile group) */
    size_t hlen = bw_bytes(&w);

    size_t total = 1 + 10 + hlen + tile_size;
    uint8_t *buf = malloc(total);
    if (!buf) { free(w.buf); return -1; }
    size_t n = 0;
    buf[n++] = (uint8_t)((6 << 3) | 0x02);                      /* OBU_FRAME, has_size_field */
    n += leb128_write(buf + n, hlen + tile_size);
    memcpy(buf + n, w.buf, hlen); n += hlen;
    memcpy(buf + n, tile, tile_size); n += tile_size;
    free(w.buf); *out = buf; *size = n; return 0;
}
