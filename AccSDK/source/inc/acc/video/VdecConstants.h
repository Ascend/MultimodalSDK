/*
* -------------------------------------------------------------------------
*  This file is part of the MultimodalSDK project.
* Copyright (c) 2026 Huawei Technologies Co.,Ltd.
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
 * Description: Constants for VDEC hardware video decode (aclvdec C API).
 *              Values match aclvdecEnType / acldvppPixelFormat / FFmpeg
 *              color enums so output is bit-compatible with the reference
 *              implementation.
 * Author: ACC SDK
 * Create: 2025
 * History: NA
 */
#ifndef ACC_VDEC_CONSTANTS_H
#define ACC_VDEC_CONSTANTS_H

#include <cstdint>

namespace Acc {
namespace vdec {

// ---- VDEC codec types (aclvdec enType) ----
//   Matches aclvdecEnType enum in acl/ops/acl_dvpp.h.
constexpr int32_t EN_TYPE_H265_MAIN = 0;
constexpr int32_t EN_TYPE_H264_BASE = 1;
constexpr int32_t EN_TYPE_H264_MAIN = 2;
constexpr int32_t EN_TYPE_H264_HIGH = 3;

// ---- DVPP pixel format ----
//   PIXEL_FORMAT_YUV_SEMIPLANAR_420 == 1 in acl/ops/acl_dvpp.h.
constexpr int32_t FORMAT_YUV_SEMIPLANAR_420 = 1;

// ---- AVColorSpace (FFmpeg enum) ----
//   1=BT709, 2=unspecified, 5=BT470BG, 6=SMPTE170M(BT601), 9=BT2020NCL
constexpr int32_t CS_BT709 = 1;
constexpr int32_t CS_UNSPEC = 2;
constexpr int32_t CS_BT470BG = 5;
constexpr int32_t CS_SMPTE170M = 6;
constexpr int32_t CS_BT2020NCL = 9;

// ---- AVColorRange (FFmpeg enum) ----
//   0=unspecified, 1=MPEG(limited), 2=JPEG(full)
constexpr int32_t CR_UNSPEC = 0;
constexpr int32_t CR_MPEG = 1;
constexpr int32_t CR_JPEG = 2;

// H.264 / H.265 Annex-B start code.
constexpr uint8_t START_CODE[4] = {0x00, 0x00, 0x00, 0x01};

// ---- Channel / concurrency limits ----
constexpr int32_t MAX_CHANNEL_ID = 16;
constexpr int32_t DEFAULT_MAX_CONCURRENT = 8;
constexpr int32_t DEFAULT_MAX_CHANNEL_W = 1920;
constexpr int32_t DEFAULT_MAX_CHANNEL_H = 1920;
constexpr int64_t DEFAULT_HBM_RESERVE_MB = 512;

}  // namespace vdec
}  // namespace Acc

#endif  // ACC_VDEC_CONSTANTS_H
