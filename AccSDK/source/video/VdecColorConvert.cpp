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
 * Description: YUV420SP (NV12) -> RGB conversion implementation (host, C++).
 *              Uses pre-computed int32 fixed-point coefficients (Q16.16)
 *              and the same shift-then-sum truncation order as FFmpeg
 *              swscale.
 * Author: ACC SDK
 * Create: 2025
 * History: NA
 */
#include "acc/video/VdecColorConvert.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

namespace Acc {
namespace vdec {

// ---- Pre-computed fixed-point coefficients ----

static const YuvRgbParams BT709_LIMITED = {76310, 16, 117489, -13975, -34925, 138438};
static const YuvRgbParams BT601_LIMITED = {76310, 16, 104597, -25675, -53279, 132201};
static const YuvRgbParams BT2020_LIMITED = {76310, 16, 110014, -12277, -42626, 140363};
static const YuvRgbParams BT709_FULL = {65536, 0, 103206, -12276, -30679, 121609};
static const YuvRgbParams BT601_FULL = {65536, 0, 91881, -22553, -46802, 116130};
static const YuvRgbParams BT2020_FULL = {65536, 0, 96639, -10784, -37444, 123299};

std::pair<std::string, std::string> resolveCsCr(int32_t colorspace, int32_t color_range) {
    std::string cs_name;
    switch (colorspace) {
        case CS_BT709:
            cs_name = "bt709";
            break;
        case CS_BT470BG:
        case CS_SMPTE170M:
            cs_name = "bt601";
            break;
        case CS_BT2020NCL:
            cs_name = "bt2020";
            break;
        default:
            // Unspecified/unrecognized: fall back to BT.601 to match the FFmpeg
            // swscale default matrix used by the CPU baseline (see header).
            cs_name = "bt601";
            break;
    }
    std::string range_name = (color_range == CR_JPEG) ? "full" : "limited";
    return {cs_name, range_name};
}

const YuvRgbParams& getYuvRgbParams(const std::string& cs_name, const std::string& range_name) {
    if (cs_name == "bt709") {
        return (range_name == "full") ? BT709_FULL : BT709_LIMITED;
    } else if (cs_name == "bt601") {
        return (range_name == "full") ? BT601_FULL : BT601_LIMITED;
    } else if (cs_name == "bt2020") {
        return (range_name == "full") ? BT2020_FULL : BT2020_LIMITED;
    }
    return BT709_LIMITED;  // fallback
}

// ---- YUV420SP (NV12) -> interleaved RGB [H,W,3] ----
//
// Optimisation (L-3): process 2x2 pixel blocks to halve UV reads and improve
// cache locality.  In NV12, each 2x2 luma block shares a single (U,V) pair,
// so we read U/V once per block instead of once per pixel.  The shift-then-sum
// truncation order is unchanged, so output is bit-identical to the previous
// scalar version (and to swscale NEON).
//
// __restrict__ qualifiers help the compiler auto-vectorise the inner loop
// (GCC 13+ and Clang generate SSE2/AVX2 code for the 2-pixel wide row
// remainder without changing the truncation semantics).

std::vector<uint8_t> yuv420spNv12ToRgb(const uint8_t* raw, int32_t ws, int32_t hs, int32_t w, int32_t h,
                                       int32_t colorspace, int32_t color_range) {
    if (raw == nullptr) {
        throw std::invalid_argument("yuv420spNv12ToRgb: raw buffer is null");
    }
    if (w <= 0 || h <= 0 || ws < w || hs < h) {
        throw std::invalid_argument(
            "yuv420spNv12ToRgb: invalid dimensions/strides (require w,h > 0 and ws >= w, hs >= h)");
    }
    auto [cs_name, range_name] = resolveCsCr(colorspace, color_range);
    const auto& p = getYuvRgbParams(cs_name, range_name);

    const int32_t y_size = hs * ws;
    const uint8_t* __restrict__ Y_plane = raw;
    const uint8_t* __restrict__ UV_plane = raw + y_size;

    std::vector<uint8_t> rgb(static_cast<size_t>(h) * w * 3);

    // Process pairs of rows (row, row+1) that share the same UV row.
    int32_t row = 0;
    for (; row + 1 < h; row += 2) {
        const int32_t uv_row = row / 2;
        const uint8_t* __restrict__ Y_top = Y_plane + row * ws;
        const uint8_t* __restrict__ Y_bot = Y_plane + (row + 1) * ws;
        const uint8_t* __restrict__ UV = UV_plane + uv_row * ws;
        uint8_t* __restrict__ out_top = rgb.data() + (static_cast<size_t>(row) * w) * 3;
        uint8_t* __restrict__ out_bot = rgb.data() + (static_cast<size_t>(row + 1) * w) * 3;

        // Process pairs of columns that share the same (U,V) sample.
        int32_t col = 0;
        for (; col + 1 < w; col += 2) {
            const int32_t uv_off = col;  // UV is interleaved [U0,V0,U1,V1,...]
            const int32_t U = UV[uv_off] - 128;
            const int32_t V = UV[uv_off + 1] - 128;

            const int32_t U_R = (U * p.cgu) >> 16;
            const int32_t U_B = (U * p.cbu) >> 16;
            const int32_t V_R = (V * p.crv) >> 16;
            const int32_t V_G = (V * p.cgv) >> 16;
            const int32_t uv_R = V_R;
            const int32_t uv_G = U_R + V_G;
            const int32_t uv_B = U_B;

            // 4 pixels in the 2x2 block: (top-left, top-right, bot-left, bot-right)
            for (int32_t dy = 0; dy < 2; ++dy) {
                const uint8_t* Y_row = (dy == 0) ? Y_top : Y_bot;
                uint8_t* out_row = (dy == 0) ? out_top : out_bot;
                for (int32_t dx = 0; dx < 2; ++dx) {
                    const int32_t Y16 = Y_row[col + dx] - p.y_off;
                    const int32_t Y_term = (Y16 * p.cy) >> 16;
                    const int32_t R = Y_term + uv_R;
                    const int32_t G = Y_term + uv_G;
                    const int32_t B = Y_term + uv_B;
                    const size_t idx = (static_cast<size_t>(col + dx)) * 3;
                    out_row[idx] = static_cast<uint8_t>(std::clamp(R, 0, 255));
                    out_row[idx + 1] = static_cast<uint8_t>(std::clamp(G, 0, 255));
                    out_row[idx + 2] = static_cast<uint8_t>(std::clamp(B, 0, 255));
                }
            }
        }
        // Handle odd column remainder (single pixel, same UV row).
        if (col < w) {
            const int32_t U = UV[col] - 128;
            const int32_t V = UV[col + 1] - 128;
            for (int32_t dy = 0; dy < 2; ++dy) {
                const uint8_t* Y_row = (dy == 0) ? Y_top : Y_bot;
                uint8_t* out_row = (dy == 0) ? out_top : out_bot;
                const int32_t Y16 = Y_row[col] - p.y_off;
                const int32_t Y_term = (Y16 * p.cy) >> 16;
                const size_t idx = (static_cast<size_t>(col)) * 3;
                out_row[idx] = static_cast<uint8_t>(std::clamp(Y_term + ((V * p.crv) >> 16), 0, 255));
                out_row[idx + 1] =
                    static_cast<uint8_t>(std::clamp(Y_term + ((U * p.cgu) >> 16) + ((V * p.cgv) >> 16), 0, 255));
                out_row[idx + 2] = static_cast<uint8_t>(std::clamp(Y_term + ((U * p.cbu) >> 16), 0, 255));
            }
        }
    }
    // Handle odd row remainder (single row).
    if (row < h) {
        const int32_t uv_row = row / 2;
        const uint8_t* __restrict__ Y_cur = Y_plane + row * ws;
        const uint8_t* __restrict__ UV = UV_plane + uv_row * ws;
        uint8_t* __restrict__ out_cur = rgb.data() + (static_cast<size_t>(row) * w) * 3;
        for (int32_t col = 0; col < w; ++col) {
            const int32_t uv_off = (col / 2) * 2;
            const int32_t U = UV[uv_off] - 128;
            const int32_t V = UV[uv_off + 1] - 128;
            const int32_t Y16 = Y_cur[col] - p.y_off;
            const int32_t Y_term = (Y16 * p.cy) >> 16;
            const size_t idx = (static_cast<size_t>(col)) * 3;
            out_cur[idx] = static_cast<uint8_t>(std::clamp(Y_term + ((V * p.crv) >> 16), 0, 255));
            out_cur[idx + 1] =
                static_cast<uint8_t>(std::clamp(Y_term + ((U * p.cgu) >> 16) + ((V * p.cgv) >> 16), 0, 255));
            out_cur[idx + 2] = static_cast<uint8_t>(std::clamp(Y_term + ((U * p.cbu) >> 16), 0, 255));
        }
    }
    return rgb;
}

}  // namespace vdec
}  // namespace Acc
