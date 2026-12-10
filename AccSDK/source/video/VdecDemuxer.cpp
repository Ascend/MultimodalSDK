/*
 * -------------------------------------------------------------------------
 *  This file is part of the MultimodalSDK project.
 * Copyright (c) 2025 Huawei Technologies Co.,Ltd.
 *
 * MultimodalSDK is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *
 *           http://license.coscl.org.cn/MulanPSL2
 *
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 * -------------------------------------------------------------------------
 * Description: FFmpeg C API demux + AVCC->Annex-B + SPS/PPS implementation.
 * Author: ACC SDK
 * Create: 2025
 * History: NA
 */
#include "acc/video/VdecDemuxer.h"

#include <cerrno>
#include <cstring>
#include <stdexcept>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/dict.h>
}

namespace Acc {
namespace vdec {

// ---- AVCC -> Annex-B ----

std::vector<uint8_t> avccToAnnexB(const uint8_t* data, size_t size, int length_sz) {
    std::vector<uint8_t> result;
    // Guard against an invalid/zero NALU length-prefix size, which would make
    // the loop below never advance and spin forever.
    if (!data || size == 0 || length_sz <= 0 || length_sz > 4) return result;
    size_t i = 0;
    while (i + length_sz <= size) {
        // Read big-endian NALU length.
        uint32_t nlen = 0;
        for (int b = 0; b < length_sz; ++b) {
            nlen = (nlen << 8) | data[i + b];
        }
        i += length_sz;
        if (i + nlen > size) break;
        result.insert(result.end(), START_CODE, START_CODE + 4);
        result.insert(result.end(), data + i, data + i + nlen);
        i += nlen;
    }
    return result;
}

// ---- SPS/PPS extraction (H.264 AVCC) ----

std::vector<uint8_t> extractSpsPps(const uint8_t* extradata, size_t size) {
    std::vector<uint8_t> result;
    if (!extradata || size < 7) return result;

    size_t offset = 5;
    // num_sps
    if (offset >= size) return result;
    uint8_t num_sps = extradata[offset] & 0x1f;
    offset += 1;

    for (uint8_t s = 0; s < num_sps; ++s) {
        if (offset + 2 > size) break;
        uint16_t sps_len = (extradata[offset] << 8) | extradata[offset + 1];
        offset += 2;
        if (offset + sps_len > size) break;
        result.insert(result.end(), START_CODE, START_CODE + 4);
        result.insert(result.end(), extradata + offset, extradata + offset + sps_len);
        offset += sps_len;
    }

    if (offset >= size) return result;
    uint8_t num_pps = extradata[offset];
    offset += 1;

    for (uint8_t p = 0; p < num_pps; ++p) {
        if (offset + 2 > size) break;
        uint16_t pps_len = (extradata[offset] << 8) | extradata[offset + 1];
        offset += 2;
        if (offset + pps_len > size) break;
        result.insert(result.end(), START_CODE, START_CODE + 4);
        result.insert(result.end(), extradata + offset, extradata + offset + pps_len);
        offset += pps_len;
    }
    return result;
}

// ---- SPS/PPS extraction (HEVC hvcC) ----

std::vector<uint8_t> extractHevcSpsPps(const uint8_t* extradata, size_t size) {
    std::vector<uint8_t> result;
    if (!extradata || size < 23 || extradata[0] != 1) return result;

    size_t offset = 22;
    if (offset >= size) return result;
    uint8_t num_arrays = extradata[offset];
    offset += 1;

    for (uint8_t a = 0; a < num_arrays; ++a) {
        if (offset + 3 > size) break;
        offset += 1;  // array type
        uint16_t num_nalus = (extradata[offset] << 8) | extradata[offset + 1];
        offset += 2;
        for (uint16_t n = 0; n < num_nalus; ++n) {
            if (offset + 2 > size) break;
            uint16_t nalu_len = (extradata[offset] << 8) | extradata[offset + 1];
            offset += 2;
            if (offset + nalu_len > size) break;
            result.insert(result.end(), START_CODE, START_CODE + 4);
            result.insert(result.end(), extradata + offset, extradata + offset + nalu_len);
            offset += nalu_len;
        }
    }
    return result;
}

// ---- enType mapping ----

int32_t getEnType(const std::string& codec_name, int32_t profile) {
    if (codec_name == "h264") {
        // FF_PROFILE_H264_BASELINE=66, CONSTRAINED_BASELINE=578, MAIN=77, HIGH=100
        if (profile == 66 || profile == 578) return EN_TYPE_H264_BASE;
        if (profile == 77) return EN_TYPE_H264_MAIN;
        if (profile == 100) return EN_TYPE_H264_HIGH;
        return EN_TYPE_H264_HIGH;  // default
    }
    if (codec_name == "hevc" || codec_name == "h265") {
        // FF_PROFILE_HEVC_MAIN=1
        return EN_TYPE_H265_MAIN;
    }
    throw std::invalid_argument("Unsupported codec: " + codec_name);
}

// ---- Streaming demux (open / read-next-packet / close) ----
//
// Lets the caller convert + submit packets to VDEC one at a time, overlapping
// AVCC→Annex-B with hardware decode instead of running the whole conversion as
// a serial prefix (which kept the VDEC engine idle).

struct DemuxContext {
    AVFormatContext* fmt_ctx = nullptr;
    AVPacket* pkt = nullptr;
    int video_idx = -1;
    int length_sz = 4;
    std::vector<uint8_t> sps_pps;
    bool first_packet = true;
    bool eof = false;
};

namespace {
// Estimate the video frame count from container metadata, mirroring the CPU
// path (nb_frames, else duration * fps). Returns -1 when it cannot be derived.
int64_t estimateNumFrames(AVStream* stream) {
    int64_t totalFrames = stream->nb_frames;
    double originFps = 0;
    if (stream->avg_frame_rate.den > 0) originFps = av_q2d(stream->avg_frame_rate);
    if (originFps > 0 && totalFrames > 0) return totalFrames;
    if (totalFrames <= 0) {
        double durationSec = (stream->duration != AV_NOPTS_VALUE) ? stream->duration * av_q2d(stream->time_base) : 0;
        if (durationSec > 0 && originFps > 0) return static_cast<int64_t>(durationSec * originFps);
        return -1;
    }
    return totalFrames;
}

// Extract metadata + SPS/PPS from an already-opened format context (no read).
// @return 0 on success, negative on failure (no exception escapes).
int32_t demuxExtractMeta(DemuxContext& c, DemuxResult& result) {
    AVStream* stream = c.fmt_ctx->streams[c.video_idx];
    AVCodecParameters* codecpar = stream->codecpar;

    result.width = codecpar->width;
    result.height = codecpar->height;
    result.ws = alignUp(result.width, 16);
    result.hs = alignUp(result.height, 2);
    result.colorspace = codecpar->color_space;
    result.color_range = codecpar->color_range;

    std::string codec_name;
    if (codecpar->codec_id == AV_CODEC_ID_H264) {
        codec_name = "h264";
    } else if (codecpar->codec_id == AV_CODEC_ID_HEVC) {
        codec_name = "hevc";
    } else {
        return AVERROR(EINVAL);
    }
    result.en_type = getEnType(codec_name, codecpar->profile);

    if (stream->avg_frame_rate.den > 0) {
        result.metadata.average_fps = av_q2d(stream->avg_frame_rate);
    } else {
        result.metadata.average_fps = 25.0;
    }
    if (stream->duration > 0 && stream->time_base.den > 0) {
        result.metadata.duration_seconds = static_cast<double>(stream->duration) * av_q2d(stream->time_base);
    } else if (c.fmt_ctx->duration > 0) {
        result.metadata.duration_seconds = static_cast<double>(c.fmt_ctx->duration) / AV_TIME_BASE;
    }
    result.metadata.codec = codec_name;
    result.metadata.width = result.width;
    result.metadata.height = result.height;

    if (codecpar->extradata && codecpar->extradata_size > 0) {
        if (codec_name == "hevc") {
            c.sps_pps = extractHevcSpsPps(codecpar->extradata, codecpar->extradata_size);
        } else {
            c.sps_pps = extractSpsPps(codecpar->extradata, codecpar->extradata_size);
        }
    }
    result.sps_pps = c.sps_pps;

    c.length_sz = 4;
    if (codecpar->extradata && codecpar->extradata_size >= 5 && codec_name == "h264") {
        c.length_sz = (codecpar->extradata[4] & 0x03) + 1;
    }
    if (codecpar->extradata && codecpar->extradata_size >= 22 && codec_name == "hevc") {
        c.length_sz = (codecpar->extradata[21] & 0x03) + 1;
    }
    // Frame count — same source/fallbacks as the CPU path (GetFramesAndFPS),
    // so indices can be validated before any packet is read.
    int64_t num_frames = estimateNumFrames(stream);
    if (num_frames < 0) return AVERROR_INVALIDDATA;
    result.metadata.num_frames = num_frames;
    return 0;
}
}  // namespace

int32_t demuxVideoOpen(const std::string& path, DemuxContext** ctx, DemuxResult& meta) {
    *ctx = nullptr;
    AVFormatContext* fmt_ctx = nullptr;
    int ret = avformat_open_input(&fmt_ctx, path.c_str(), nullptr, nullptr);
    if (ret < 0) return ret;
    ret = avformat_find_stream_info(fmt_ctx, nullptr);
    if (ret < 0) {
        avformat_close_input(&fmt_ctx);
        return ret;
    }
    int video_idx = -1;
    for (unsigned i = 0; i < fmt_ctx->nb_streams; ++i) {
        if (fmt_ctx->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
            video_idx = static_cast<int>(i);
            break;
        }
    }
    if (video_idx < 0) {
        avformat_close_input(&fmt_ctx);
        return AVERROR(EINVAL);
    }
    auto* c = new DemuxContext();
    c->fmt_ctx = fmt_ctx;
    c->video_idx = video_idx;
    c->pkt = av_packet_alloc();
    if (!c->pkt) {
        demuxVideoClose(c);
        return AVERROR(ENOMEM);
    }
    ret = demuxExtractMeta(*c, meta);
    if (ret < 0) {
        demuxVideoClose(c);
        return ret;
    }
    *ctx = c;
    return 0;
}

int32_t demuxVideoReadPacket(DemuxContext* c, NalPacket& pkt) {
    if (!c) return AVERROR(EINVAL);
    if (c->eof) return 1;
    AVStream* stream = c->fmt_ctx->streams[c->video_idx];
    int frame_ret = 0;
    while ((frame_ret = av_read_frame(c->fmt_ctx, c->pkt)) >= 0) {
        if (c->pkt->stream_index != c->video_idx) {
            av_packet_unref(c->pkt);
            continue;
        }
        if (c->pkt->dts == AV_NOPTS_VALUE) {
            av_packet_unref(c->pkt);
            continue;
        }
        std::vector<uint8_t> nal = avccToAnnexB(c->pkt->data, c->pkt->size, c->length_sz);
        double pts = 0.0;
        if (c->pkt->pts != AV_NOPTS_VALUE && stream->time_base.den > 0) {
            pts = static_cast<double>(c->pkt->pts) * av_q2d(stream->time_base);
        }
        av_packet_unref(c->pkt);
        if (nal.empty()) continue;
        if (c->first_packet && !c->sps_pps.empty()) {
            std::vector<uint8_t> combined;
            combined.reserve(c->sps_pps.size() + nal.size());
            combined = c->sps_pps;
            combined.insert(combined.end(), nal.begin(), nal.end());
            nal = std::move(combined);
            c->first_packet = false;
        }
        pkt.data = std::move(nal);
        pkt.pts_seconds = pts;
        return 0;
    }
    c->eof = true;
    // Distinguish clean end-of-stream (AVERROR_EOF) from a real read error.
    return (frame_ret == AVERROR_EOF) ? 1 : frame_ret;
}

void demuxVideoClose(DemuxContext* c) {
    if (!c) return;
    if (c->pkt) av_packet_free(&c->pkt);
    if (c->fmt_ctx) avformat_close_input(&c->fmt_ctx);
    delete c;
}

// ---- Full demux ----

int32_t demuxVideo(const std::string& path, DemuxResult& result) {
    AVFormatContext* fmt_ctx = nullptr;

    // 1. Open input file.
    int ret = avformat_open_input(&fmt_ctx, path.c_str(), nullptr, nullptr);
    if (ret < 0) return ret;

    // 2. Retrieve stream information.
    ret = avformat_find_stream_info(fmt_ctx, nullptr);
    if (ret < 0) {
        avformat_close_input(&fmt_ctx);
        return ret;
    }

    // 3. Find the video stream.
    int video_idx = -1;
    for (unsigned i = 0; i < fmt_ctx->nb_streams; ++i) {
        if (fmt_ctx->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
            video_idx = static_cast<int>(i);
            break;
        }
    }
    if (video_idx < 0) {
        avformat_close_input(&fmt_ctx);
        return AVERROR(EINVAL);
    }

    AVStream* stream = fmt_ctx->streams[video_idx];
    AVCodecParameters* codecpar = stream->codecpar;

    // 4. Extract metadata.
    result.width = codecpar->width;
    result.height = codecpar->height;
    result.ws = alignUp(result.width, 16);
    result.hs = alignUp(result.height, 2);
    result.colorspace = codecpar->color_space;
    result.color_range = codecpar->color_range;

    // Codec name + enType.
    std::string codec_name;
    if (codecpar->codec_id == AV_CODEC_ID_H264) {
        codec_name = "h264";
    } else if (codecpar->codec_id == AV_CODEC_ID_HEVC) {
        codec_name = "hevc";
    } else {
        avformat_close_input(&fmt_ctx);
        return AVERROR(EINVAL);
    }
    result.en_type = getEnType(codec_name, codecpar->profile);

    // Average FPS.
    if (stream->avg_frame_rate.den > 0) {
        result.metadata.average_fps = av_q2d(stream->avg_frame_rate);
    } else {
        result.metadata.average_fps = 25.0;
    }

    // Duration.
    if (stream->duration > 0 && stream->time_base.den > 0) {
        result.metadata.duration_seconds = static_cast<double>(stream->duration) * av_q2d(stream->time_base);
    } else if (fmt_ctx->duration > 0) {
        result.metadata.duration_seconds = static_cast<double>(fmt_ctx->duration) / AV_TIME_BASE;
    }

    result.metadata.codec = codec_name;
    result.metadata.width = result.width;
    result.metadata.height = result.height;

    // 5. Extract SPS/PPS from extradata.
    if (codecpar->extradata && codecpar->extradata_size > 0) {
        if (codec_name == "hevc") {
            result.sps_pps = extractHevcSpsPps(codecpar->extradata, codecpar->extradata_size);
        } else {
            result.sps_pps = extractSpsPps(codecpar->extradata, codecpar->extradata_size);
        }
    }

    // 6. Determine NALU length size from extradata (AVCC: byte 4 & 0x03 + 1).
    int length_sz = 4;
    if (codecpar->extradata && codecpar->extradata_size >= 5 && codec_name == "h264") {
        length_sz = (codecpar->extradata[4] & 0x03) + 1;
    }
    // HEVC hvcC: byte 21 & 0x03 + 1.
    if (codecpar->extradata && codecpar->extradata_size >= 22 && codec_name == "hevc") {
        length_sz = (codecpar->extradata[21] & 0x03) + 1;
    }

    // 7. Demux all packets.
    AVPacket* pkt = av_packet_alloc();
    if (!pkt) {
        avformat_close_input(&fmt_ctx);
        return AVERROR(ENOMEM);
    }
    bool first_packet = true;

    while (av_read_frame(fmt_ctx, pkt) >= 0) {
        if (pkt->stream_index != video_idx) {
            av_packet_unref(pkt);
            continue;
        }
        if (pkt->dts == AV_NOPTS_VALUE) {
            av_packet_unref(pkt);
            continue;
        }

        // AVCC -> Annex-B.
        std::vector<uint8_t> nal = avccToAnnexB(pkt->data, pkt->size, length_sz);
        if (nal.empty()) {
            av_packet_unref(pkt);
            continue;
        }

        // Prepend SPS/PPS to the first packet.
        if (first_packet && !result.sps_pps.empty()) {
            std::vector<uint8_t> combined;
            combined.reserve(result.sps_pps.size() + nal.size());
            combined = result.sps_pps;
            combined.insert(combined.end(), nal.begin(), nal.end());
            nal = std::move(combined);
            first_packet = false;
        }

        // PTS in seconds.
        double pts = 0.0;
        if (pkt->pts != AV_NOPTS_VALUE && stream->time_base.den > 0) {
            pts = static_cast<double>(pkt->pts) * av_q2d(stream->time_base);
        }

        NalPacket np;
        np.data = std::move(nal);
        np.pts_seconds = pts;
        result.packets.push_back(std::move(np));

        av_packet_unref(pkt);
    }

    // Keep num_frames semantics identical to the streaming path (container
    // estimate: nb_frames, else duration * fps); fall back to the actual packet
    // count only when the estimate is unavailable.
    int64_t num_frames = estimateNumFrames(stream);
    result.metadata.num_frames = (num_frames >= 0) ? num_frames : static_cast<int64_t>(result.packets.size());

    av_packet_free(&pkt);
    avformat_close_input(&fmt_ctx);
    return 0;
}

}  // namespace vdec
}  // namespace Acc
