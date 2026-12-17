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
 * Description: YUV420SP (NV12) -> RGB conversion (host, C++).
 *              Delegates to FFmpeg swscale (planar YUV420P -> RGB24) with the
 *              same setup as the CPU baseline in VideoUtils.cpp, so the NPU
 *              path produces the same pixels as the CPU path.
 * Author: ACC SDK
 * Create: 2026
 * History: NA
 */
#ifndef ACC_VDEC_COLOR_CONVERT_H
#define ACC_VDEC_COLOR_CONVERT_H

#include <cstdint>
#include <vector>

namespace Acc {
namespace vdec {

/// Convert YUV420SP (NV12) raw bytes to interleaved RGB [H,W,3] uint8 (host).
///
/// Uses FFmpeg swscale (SWS_BICUBIC, planar YUV420P -> RGB24) with the same
/// setup as the CPU baseline in VideoUtils.cpp, so the output is bit-identical
/// on both paths. The interleaved NV12 chroma plane is deinterleaved into
/// planar U/V first: swscale takes a different SIMD fast path for packed NV12
/// input whose rounding differs from the planar branch the CPU baseline uses.
///
/// @param raw         YUV420SP bytes (ws*hs*3/2 bytes).
/// @param ws,hs       Width/height stride (padded).
/// @param w,h         Actual width/height (cropped from padded).
/// @param colorspace  FFmpeg AVColorSpace (ignored: the CPU baseline uses the
///                    swscale default matrix, BT.601 limited, regardless of the
///                    stream metadata; kept for signature compatibility).
/// @param color_range FFmpeg AVColorRange (ignored, see above).
/// @return RGB bytes in [H, W, 3] layout (row-major, H*W*3 bytes).
/// @throw std::invalid_argument when raw is null or the geometry is invalid.
std::vector<uint8_t> yuv420spNv12ToRgb(const uint8_t* raw, int32_t ws, int32_t hs, int32_t w, int32_t h,
                                       int32_t colorspace, int32_t color_range);

}  // namespace vdec
}  // namespace Acc

#endif  // ACC_VDEC_COLOR_CONVERT_H
