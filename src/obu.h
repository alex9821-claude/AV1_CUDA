#ifndef OBU_H
#define OBU_H
#include <stddef.h>
#include <stdint.h>
#define AV1C_SEQ_LEVEL_IDX 13      /* seq_level_idx written in the sequence header (5.1); also used for the av1C record */
int obu_write_headers(int width, int height, uint8_t **out, size_t *size);          /* TD + seq hdr */
/* OBU_FRAME: shown key frame or single-reference inter frame (LAST = slot 0), 1 tile. */
int obu_write_td(uint8_t *dst);                                                      /* returns bytes */
int obu_write_seq(int width, int height, uint8_t *dst);                              /* returns bytes */
int obu_write_frame(int width, int height, int base_q_idx, int disable_cdf_update, int is_key, const int lf[4], const int cdef[5], const int lr[5],
                    const uint8_t *tile, size_t tile_size, uint8_t **out, size_t *size);
#endif
