#ifndef OBU_H
#define OBU_H
#include <stddef.h>
#include <stdint.h>
int obu_write_headers(int width, int height, uint8_t **out, size_t *size);          /* TD + seq hdr */
/* OBU_FRAME: shown key frame or single-reference inter frame (LAST = slot 0), 1 tile. */
int obu_write_td(uint8_t *dst);                                                      /* returns bytes */
int obu_write_seq(int width, int height, uint8_t *dst);                              /* returns bytes */
int obu_write_frame(int width, int height, int base_q_idx, int disable_cdf_update, int is_key,
                    const uint8_t *tile, size_t tile_size, uint8_t **out, size_t *size);
#endif
