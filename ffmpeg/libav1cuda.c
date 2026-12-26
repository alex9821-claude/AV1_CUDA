/*
 * AV1 encoding via the av1cuda library (https://github.com/ -- see README of the av1cuda project)
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

#include <av1cuda.h>

#include <limits.h>

#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/rational.h"

#include "avcodec.h"
#include "codec_internal.h"
#include "encode.h"

typedef struct Av1CudaContext {
    const AVClass *class;
    av1c_encoder  *enc;
    int qp;           /* AV1 base_q_idx, 1..255 */
    int me_range;     /* motion search range in pixels */
    int use_cuda;     /* request the CUDA backend (falls back to the CPU) */
    int deblock;      /* deblocking filter */
    int cdef;         /* constrained directional enhancement filter */
    int lr;           /* loop restoration */
} Av1CudaContext;

static av_cold int av1cuda_init(AVCodecContext *avctx)
{
    Av1CudaContext *s = avctx->priv_data;
    av1c_config cfg = { 0 };
    AVRational fr;

    if (avctx->width < 16 || avctx->height < 16) {
        av_log(avctx, AV_LOG_ERROR, "libav1cuda needs at least 16x16 pixels, got %dx%d\n", avctx->width, avctx->height);
        return AVERROR(EINVAL);
    }
    fr = avctx->framerate.num > 0 ? avctx->framerate : av_inv_q(avctx->time_base);
    cfg.width    = avctx->width;
    cfg.height   = avctx->height;
    cfg.fps_num  = fr.num > 0 ? fr.num : 30;
    cfg.fps_den  = fr.den > 0 ? fr.den : 1;
    cfg.qindex   = s->qp;
    cfg.use_cuda = s->use_cuda;
    cfg.disable_deblock = !s->deblock;
    cfg.disable_cdef = !s->cdef;
    cfg.disable_lr = !s->lr;
    /* FFmpeg convention: gop_size 0 = intra only, <0 = unlimited. av1cuda: keyint 1 = intra only, 0 = unlimited. */
    cfg.keyint   = avctx->gop_size < 0 ? 0 : avctx->gop_size == 0 ? 1 : avctx->gop_size;
    cfg.me_range = s->me_range;
    cfg.bitrate  = avctx->bit_rate > 0 ? (int)FFMIN(avctx->bit_rate, INT_MAX) : 0;   /* -b:v: average-bitrate mode */

    s->enc = av1c_create(&cfg);
    if (!s->enc) {
        av_log(avctx, AV_LOG_ERROR, "av1c_create failed (check qp 1..255 and frame size)\n");
        return AVERROR(EINVAL);
    }

    if (avctx->flags & AV_CODEC_FLAG_GLOBAL_HEADER) {      /* av1C record for MP4 / Matroska */
        uint8_t *rec = NULL; size_t n = 0;
        if (av1c_get_extradata(s->enc, &rec, &n) != AV1C_OK)
            return AVERROR_EXTERNAL;
        avctx->extradata = av_mallocz(n + AV_INPUT_BUFFER_PADDING_SIZE);
        if (!avctx->extradata) {
            av1c_free(rec);
            return AVERROR(ENOMEM);
        }
        memcpy(avctx->extradata, rec, n);
        avctx->extradata_size = n;
        av1c_free(rec);
    }
    return 0;
}

static int av1cuda_encode(AVCodecContext *avctx, AVPacket *pkt, const AVFrame *frame, int *got_packet)
{
    Av1CudaContext *s = avctx->priv_data;
    av1c_frame f;
    av1c_stats st;
    uint8_t *data = NULL;
    size_t size = 0;
    int ret;

    if (!frame)                         /* no delayed frames: nothing to flush */
        return 0;

    for (int i = 0; i < 3; i++) {
        f.plane[i]  = frame->data[i];
        f.stride[i] = frame->linesize[i];
    }
    ret = av1c_encode_frame(s->enc, &f, &st);
    if (ret != AV1C_OK) {
        av_log(avctx, AV_LOG_ERROR, "av1c_encode_frame failed: %d\n", ret);
        return AVERROR_EXTERNAL;
    }
    if (av1c_receive_packet(s->enc, &data, &size) != AV1C_OK)
        return AVERROR_EXTERNAL;

    ret = ff_get_encode_buffer(avctx, pkt, size, 0);
    if (ret < 0) {
        av1c_free(data);
        return ret;
    }
    memcpy(pkt->data, data, size);
    av1c_free(data);

    pkt->pts = pkt->dts = frame->pts;
    if (st.is_key)
        pkt->flags |= AV_PKT_FLAG_KEY;
    *got_packet = 1;
    return 0;
}

static av_cold int av1cuda_close(AVCodecContext *avctx)
{
    Av1CudaContext *s = avctx->priv_data;
    av1c_destroy(s->enc);
    s->enc = NULL;
    return 0;
}

#define OFFSET(x) offsetof(Av1CudaContext, x)
#define VE AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_ENCODING_PARAM
static const AVOption options[] = {
    { "qp",       "Base quantizer index (1-255, lower is better quality); starting point when -b:v is set", OFFSET(qp),       AV_OPT_TYPE_INT,  { .i64 = 100 }, 1, 255, VE },
    { "me-range", "Motion search range in pixels",                         OFFSET(me_range), AV_OPT_TYPE_INT,  { .i64 = 16  }, 1, 127, VE },
    { "cuda",     "Use the CUDA backend for motion search if available",   OFFSET(use_cuda), AV_OPT_TYPE_BOOL, { .i64 = 1   }, 0, 1,   VE },
    { "deblock",  "Enable the deblocking filter",                          OFFSET(deblock),  AV_OPT_TYPE_BOOL, { .i64 = 1   }, 0, 1,   VE },
    { "cdef",     "Enable CDEF (constrained directional enhancement)",     OFFSET(cdef),     AV_OPT_TYPE_BOOL, { .i64 = 1   }, 0, 1,   VE },
    { "lr",       "Enable loop restoration (Wiener filter)",              OFFSET(lr),       AV_OPT_TYPE_BOOL, { .i64 = 1   }, 0, 1,   VE },
    { NULL },
};

/* FFmpeg's generic default bit_rate is 200 kb/s: without this every encode would silently use rate control. */
static const FFCodecDefault av1cuda_defaults[] = {
    { "b", "0" },
    { NULL },
};

static const AVClass class = {
    .class_name = "libav1cuda",
    .item_name  = av_default_item_name,
    .option     = options,
    .version    = LIBAVUTIL_VERSION_INT,
};

const FFCodec ff_libav1cuda_encoder = {
    .p.name         = "libav1cuda",
    CODEC_LONG_NAME("av1cuda AV1 encoder (CUDA-assisted)"),
    .p.type         = AVMEDIA_TYPE_VIDEO,
    .p.id           = AV_CODEC_ID_AV1,
    .p.capabilities = AV_CODEC_CAP_DR1,
    .priv_data_size = sizeof(Av1CudaContext),
    .defaults       = av1cuda_defaults,
    .p.priv_class   = &class,
    .init           = av1cuda_init,
    FF_CODEC_ENCODE_CB(av1cuda_encode),
    .close          = av1cuda_close,
    .caps_internal  = FF_CODEC_CAP_INIT_CLEANUP,
    CODEC_PIXFMTS(AV_PIX_FMT_YUV420P),
    .color_ranges   = AVCOL_RANGE_MPEG,
    .p.wrapper_name = "libav1cuda",
};
