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
 * Description: YUV420SP (NV12) -> RGB conversion (host, C++).
 *              Uses the same pre-computed int32 fixed-point coefficients
 *              (Q16.16) and the same shift-then-sum truncation order as
 *              FFmpeg swscale, producing bit-compatible output.
 * Author: ACC SDK
 * Create: 2025
 * History: NA
 */
#ifndef ACC_VDEC_COLOR_CONVERT_H
#define ACC_VDEC_COLOR_CONVERT_H

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "acc/video/VdecConstants.h"

namespace Acc {
namespace vdec {

/// YUV->RGB fixed-point coefficients (Q16.16).
struct YuvRgbParams {
    int32_t cy;     ///< Y gain
    int32_t y_off;  ///< Y offset (16 for limited, 0 for full)
    int32_t crv;    ///< V->R coefficient
    int32_t cgu;    ///< U->G coefficient (negative)
    int32_t cgv;    ///< V->G coefficient (negative)
    int32_t cbu;    ///< U->B coefficient
};

/// Map FFmpeg colorspace/color_range enums to coefficient set name.
/// Unspecified (and other unrecognized) colorspaces resolve to BT.601,
/// matching the FFmpeg swscale default matrix used by the CPU baseline.
/// @return pair of (cs_name, range_name) e.g. ("bt709", "limited").
std::pair<std::string, std::string> resolveCsCr(int32_t colorspace, int32_t color_range);

/// Get the pre-computed fixed-point coefficients for a given cs/range combo.
const YuvRgbParams& getYuvRgbParams(const std::string& cs_name, const std::string& range_name);

/// Convert YUV420SP (NV12) raw bytes to interleaved RGB [H,W,3] uint8 (host).
///
/// @param raw         YUV420SP bytes (ws*hs*3/2 bytes).
/// @param ws,hs       Width/height stride (padded).
/// @param w,h         Actual width/height (cropped from padded).
/// @param colorspace  FFmpeg AVColorSpace.
/// @param color_range FFmpeg AVColorRange.
/// @return RGB bytes in [H, W, 3] layout (row-major, H*W*3 bytes).
std::vector<uint8_t> yuv420spNv12ToRgb(const uint8_t* raw, int32_t ws, int32_t hs, int32_t w, int32_t h,
                                       int32_t colorspace, int32_t color_range);

}  // namespace vdec
}  // namespace Acc

#endif  // ACC_VDEC_COLOR_CONVERT_H
