/* av1cuda public C API. One core library; CLI, FFmpeg encoder and Python
 * bindings are thin wrappers over this header. */
#ifndef AV1CUDA_H
#define AV1CUDA_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define AV1C_OK            0
#define AV1C_ERR_PARAM    (-1)
#define AV1C_ERR_ALLOC    (-2)
#define AV1C_ERR_CUDA     (-3)
#define AV1C_ERR_UNIMPL   (-4)  /* stage not implemented yet (see docs/ROADMAP.md) */

typedef struct av1c_config {
    int width, height;          /* luma size */
    int fps_num, fps_den;
    int qindex;                 /* 0..255, AV1 base_q_idx */
    int use_cuda;               /* 1 = request CUDA backend, falls back to CPU */
    int keyint;                 /* key frame every N frames; 0 = only the first frame is a key frame */
    int me_range;               /* motion search range in pixels (default 16, max 127) */
    int debug_random_mv;        /* test mode: random MVs to exercise inter syntax; hurts quality */
    int bitrate;                /* target bits per second; 0 = constant quantizer (qindex). With a target, qindex is
                                   only the starting point and the quantizer is adapted frame by frame. */
    int disable_deblock;        /* 1 = turn the deblocking filter off (default 0: on, levels chosen per frame) */
    int disable_cdef;           /* 1 = turn CDEF off (default 0: on, one strength set chosen per frame) */
    int disable_lr;             /* 1 = turn loop restoration (Wiener) off (default 0: on, per-unit decisions) */
} av1c_config;

typedef struct av1c_frame {     /* 8-bit 4:2:0 planar */
    const uint8_t *plane[3];
    int stride[3];
} av1c_frame;

typedef struct av1c_stats {
    double psnr_y;              /* recon vs source, after transform+quant */
    double psnr_u, psnr_v;      /* chroma PSNR (dB) */
    uint64_t nonzero_coeffs;
    size_t bytes;               /* size of the packet produced for this frame */
    int is_key;
    int qindex;                 /* quantizer index used for this frame */
    int lf_level[4];            /* deblocking levels: luma vertical, luma horizontal, U, V */
    int cdef[5];                /* CDEF: damping, luma primary, luma secondary, chroma primary, chroma secondary */
    int lr[5];                  /* restoration: type Y/U/V (0 none, 2 Wiener), unit-size shift, chroma shift */
    uint64_t inter_blocks, skip_blocks, newmv_blocks, nearest_blocks, zero_blocks, large_blocks;
    double me_ms, enc_ms;       /* wall time: motion search only / whole av1c_encode_frame */
    const char *backend;        /* "cpu" or "cuda" */
} av1c_stats;

typedef struct av1c_encoder av1c_encoder;

av1c_encoder *av1c_create(const av1c_config *cfg);
void          av1c_destroy(av1c_encoder *e);

/* Runs the pipeline stages implemented so far on one intra frame. */
int av1c_encode_frame(av1c_encoder *e, const av1c_frame *f, av1c_stats *out);

/* Temporal delimiter + sequence header OBUs. Caller frees with av1c_free. */
int av1c_get_headers(av1c_encoder *e, uint8_t **data, size_t *size);

/* AV1CodecConfigurationRecord ("av1C" box payload: 4 bytes + sequence header OBU) for MP4/Matroska extradata.
 * Caller frees with av1c_free. */
int av1c_get_extradata(av1c_encoder *e, uint8_t **data, size_t *size);

/* Takes the packet for the last encoded frame (TD + [seq hdr] + frame OBU). Caller frees. */
int av1c_receive_packet(av1c_encoder *e, uint8_t **data, size_t *size);

/* Encoder-side reconstruction of the last frame (padded to a multiple of 8). */
const uint8_t *av1c_get_recon(const av1c_encoder *e, int plane, int *stride);

/* sizeof() of public structs for ABI checks by language bindings: 0=config 1=frame 2=stats. */
size_t av1c_abi_size(int which);

void av1c_free(void *p);

#ifdef __cplusplus
}
#endif
#endif
