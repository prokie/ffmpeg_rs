#include <errno.h>
#include <libavcodec/avcodec.h>
#include <libavcodec/bsf.h>
#include <libavutil/avutil.h>
#include <libavutil/buffer.h>
#include <libavutil/dict.h>
#include <libavutil/error.h>
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_drm.h>
#ifdef _WIN32
#include <libavutil/hwcontext_d3d11va.h>
#endif
#include <libavutil/imgutils.h>
#include <libavutil/log.h>
#include <libavutil/opt.h>
#include <libavutil/pixfmt.h>
#include <libswscale/swscale.h>

/* Portable across FFmpeg <= 7 (#define) and FFmpeg >= 8 (enum SwsFlags). */
static const int FFMPEG_RS_SWS_FAST_BILINEAR = SWS_FAST_BILINEAR;
static const int FFMPEG_RS_SWS_BILINEAR = SWS_BILINEAR;
static const int FFMPEG_RS_SWS_AREA = SWS_AREA;
static const int FFMPEG_RS_SWS_ACCURATE_RND = SWS_ACCURATE_RND;
static const int FFMPEG_RS_SWS_FULL_CHR_H_INT = SWS_FULL_CHR_H_INT;
static const int FFMPEG_RS_SWS_FULL_CHR_H_INP = SWS_FULL_CHR_H_INP;
