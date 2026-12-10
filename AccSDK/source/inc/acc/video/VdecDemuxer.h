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
 * Description: FFmpeg C API demux + AVCC->Annex-B conversion + SPS/PPS
 *              extraction for VDEC hardware decode.
 * Author: ACC SDK
 * Create: 2025
 * History: NA
 */
#ifndef ACC_VDEC_DEMUXER_H
#define ACC_VDEC_DEMUXER_H

#include <cstdint>
#include <string>
#include <vector>

#include "acc/video/VdecTypes.h"

// Forward declarations for FFmpeg types (avoid polluting header).
struct AVFormatContext;

namespace Acc {
namespace vdec {

/// A demuxed NAL packet in Annex-B format, with its PTS.
struct NalPacket {
    std::vector<uint8_t> data;  ///< Annex-B NAL bytes (with SPS/PPS prepended on first)
    double pts_seconds = 0.0;
};

/// Result of demuxing a video file.
struct DemuxResult {
    std::vector<NalPacket> packets;
    VideoStreamMetadata metadata;
    int32_t en_type = 0;      ///< VDEC enType
    int32_t colorspace = 2;   ///< FFmpeg AVColorSpace
    int32_t color_range = 0;  ///< FFmpeg AVColorRange
    int32_t width = 0;
    int32_t height = 0;
    int32_t ws = 0;                ///< width stride
    int32_t hs = 0;                ///< height stride
    std::vector<uint8_t> sps_pps;  ///< SPS/PPS in Annex-B (to prepend)
};

/// AVCC -> Annex-B: replace length-prefixed NALUs with start-code-prefixed.
/// @param data      AVCC packet data (length-prefixed NALUs).
/// @param size      Data size in bytes.
/// @param length_sz NALU length prefix size (bytes), typically 4.
/// @return Annex-B bytes.
std::vector<uint8_t> avccToAnnexB(const uint8_t* data, size_t size, int length_sz = 4);

/// Extract SPS/PPS from H.264 AVCC extradata (AVCDecoderConfigurationRecord).
std::vector<uint8_t> extractSpsPps(const uint8_t* extradata, size_t size);

/// Extract SPS/PPS from HEVC hvcC extradata.
std::vector<uint8_t> extractHevcSpsPps(const uint8_t* extradata, size_t size);

/// Map FFmpeg codec name + profile to VDEC enType.
int32_t getEnType(const std::string& codec_name, int32_t profile);

/// Opaque streaming-demux handle.  Holds the open AVFormatContext, the current
/// AVPacket, and per-video conversion state (length_sz, SPS/PPS, first flag) so
/// packets can be yielded one at a time — allowing AVCC→Annex-B conversion to
/// overlap with VDEC hardware decode instead of running as a serial prefix.
struct DemuxContext;

/// Open the video and extract metadata + SPS/PPS (no per-packet read yet).
/// This is the unavoidable serial prefix (avformat_open_input +
/// avformat_find_stream_info).  After this, num_frames is known so the caller
/// can validate frame indices before reading any packet.
/// @return 0 on success, negative FFmpeg error code on failure.
int32_t demuxVideoOpen(const std::string& path, DemuxContext** ctx, DemuxResult& meta);

/// Read and convert the next video packet (AVCC→Annex-B, SPS/PPS prepended on
/// the first packet).
/// @return 0 = a packet was read; 1 = end of stream; <0 = FFmpeg error code
///         (e.g. AVERROR_INVALIDDATA / IO error on corrupt or truncated input).
int32_t demuxVideoReadPacket(DemuxContext* ctx, NalPacket& pkt);

/// Close and free the handle.  Safe to call with a null ctx.
void demuxVideoClose(DemuxContext* ctx);

/// Demux a video file: open with FFmpeg, extract metadata + SPS/PPS,
/// convert all packets to Annex-B.
/// @param path   Video file path.
/// @param result Output: packets, metadata, SPS/PPS, enType.
/// @return 0 on success, non-zero ACL/FFmpeg error code.
int32_t demuxVideo(const std::string& path, DemuxResult& result);

}  // namespace vdec
}  // namespace Acc

#endif  // ACC_VDEC_DEMUXER_H
