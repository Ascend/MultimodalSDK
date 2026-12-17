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
 * Description: YUV420SP (NV12) -> RGB conversion implementation (host, C++).
 *              Delegates to FFmpeg swscale exactly like the CPU baseline in
 *              VideoUtils.cpp, so both decode paths produce the same pixels.
 * Author: ACC SDK
 * Create: 2026
 * History: NA
 */
#include "acc/video/VdecColorConvert.h"

#include <cstring>
#include <stdexcept>
#include <vector>

extern "C" {
#include <libavutil/pixfmt.h>
#include <libswscale/swscale.h>
}

namespace Acc {
namespace vdec {

namespace {
/// Single-entry per-thread cache: consecutive frames of the same video on the
/// same worker thread reuse the SwsContext instead of rebuilding the bicubic
/// filter tables on every call. The scratch buffers (deinterleaved chroma and
/// the padded swscale destination) live here too, so a 1080p frame no longer
/// allocates ~7 MB per conversion; they only grow when a larger frame arrives.
struct SwsCache {
    int32_t w = 0;
    int32_t h = 0;
    SwsContext* ctx = nullptr;
    std::vector<uint8_t> planes;  ///< planar U/V scratch (ceil(w/2) * ceil(h/2) * 2)
    std::vector<uint8_t> padded;  ///< swscale destination (64B-aligned pitch * h + tail guard)

    SwsCache() = default;
    SwsCache(const SwsCache&) = delete;
    SwsCache& operator=(const SwsCache&) = delete;
    SwsCache(SwsCache&&) = delete;
    SwsCache& operator=(SwsCache&&) = delete;

    ~SwsCache() {
        if (ctx != nullptr) {
            sws_freeContext(ctx);
        }
    }
};

SwsCache& getOrCreateSwsCache(int32_t w, int32_t h) {
    static thread_local SwsCache cache;
    if (cache.ctx != nullptr && cache.w == w && cache.h == h) {
        return cache;
    }
    if (cache.ctx != nullptr) {
        sws_freeContext(cache.ctx);
        cache.ctx = nullptr;
    }
    // Same setup as the CPU baseline (VideoUtils.cpp): SWS_BICUBIC and no
    // explicit sws_setColorspaceDetails call, i.e. swscale's default matrix
    // (BT.601 limited). Stream colorspace/color_range metadata is ignored on
    // both paths, which is what keeps them identical.
    //
    // Input is AV_PIX_FMT_YUV420P (planar), NOT NV12: swscale takes a different
    // SIMD fast path for packed NV12 input whose rounding differs from the
    // planar branch the CPU baseline goes through. The caller deinterleaves NV12
    // into planar buffers so both paths run the identical conversion.
    cache.ctx =
        sws_getContext(w, h, AV_PIX_FMT_YUV420P, w, h, AV_PIX_FMT_RGB24, SWS_BICUBIC, nullptr, nullptr, nullptr);
    if (cache.ctx != nullptr) {
        cache.w = w;
        cache.h = h;
    }
    return cache;
}
}  // namespace

std::vector<uint8_t> yuv420spNv12ToRgb(const uint8_t* raw, int32_t ws, int32_t hs, int32_t w, int32_t h,
                                       int32_t colorspace, int32_t color_range) {
    if (raw == nullptr) {
        throw std::invalid_argument("yuv420spNv12ToRgb: raw buffer is null");
    }
    if (w <= 0 || h <= 0 || ws < w || hs < h) {
        throw std::invalid_argument(
            "yuv420spNv12ToRgb: invalid dimensions/strides (require w,h > 0 and ws >= w, hs >= h)");
    }
    // colorspace/color_range are intentionally ignored: the CPU baseline never
    // sets colorspace details on its sws context, so swscale always applies its
    // default (BT.601 limited) regardless of the stream metadata.
    (void)colorspace;
    (void)color_range;

    SwsCache& cache = getOrCreateSwsCache(w, h);
    SwsContext* ctx = cache.ctx;
    if (ctx == nullptr) {
        throw std::runtime_error("yuv420spNv12ToRgb: sws_getContext failed");
    }

    const size_t ySize = static_cast<size_t>(ws) * static_cast<size_t>(hs);

    // The Y plane is read in place (stride-cropped); the interleaved UV plane is
    // deinterleaved into planar U and V so swscale runs the same planar
    // conversion branch as the CPU baseline.
    //
    // 4:2:0 chroma geometry follows swscale's ceil semantics: the plane is
    // ceil(w/2) x ceil(h/2) samples. Truncating with w/2 / h/2 dropped the last
    // chroma column and row for odd sizes, and — because the deinterleaved
    // planes are packed at that same width — desynchronised the row stride from
    // the buffer, shifting every following chroma row.
    const size_t cW = (static_cast<size_t>(w) + 1) / 2;
    const size_t cH = (static_cast<size_t>(h) + 1) / 2;
    // The device NV12 buffer holds ws*hs bytes of Y plus a chroma plane of
    // ws*hs/2 bytes, i.e. hs/2 rows of ws bytes; both ceils above fit in it
    // because ws is 16-aligned and hs is even, but reject callers that hand over
    // a tighter buffer than the padding-free layout.
    if (static_cast<size_t>(hs) / 2 < cH || static_cast<size_t>(ws) / 2 < cW) {
        throw std::invalid_argument("yuv420spNv12ToRgb: strides too small for the chroma plane");
    }
    // Scratch buffers are reused per thread (see SwsCache) instead of being
    // allocated per frame: a 1080p frame used to allocate ~1 MB for the chroma
    // planes plus ~6.2 MB for the padded destination on every conversion, which
    // multiplied by maxInflight conversions dominated peak memory.
    cache.planes.resize(cW * cH * 2);
    uint8_t* uPlane = cache.planes.data();
    uint8_t* vPlane = cache.planes.data() + cW * cH;
    const uint8_t* uv = raw + ySize;
    for (size_t row = 0; row < cH; ++row) {
        const uint8_t* src = uv + row * static_cast<size_t>(ws);
        uint8_t* dstU = uPlane + row * cW;
        uint8_t* dstV = vPlane + row * cW;
        size_t col = 0;
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
        // Two UV pairs per 32-bit load (bytes U0 V0 U1 V1), written back as a
        // 16-bit U pair and a 16-bit V pair: half as many loads and stores as
        // the byte-by-byte deinterleave.
        for (; col + 1 < cW; col += 2) {
            uint32_t uv_pair = 0;
            std::memcpy(&uv_pair, src + 2 * col, sizeof(uv_pair));
            const uint16_t u_pair = static_cast<uint16_t>((uv_pair & 0x000000FFu) | ((uv_pair >> 8) & 0x0000FF00u));
            const uint16_t v_pair =
                static_cast<uint16_t>(((uv_pair >> 8) & 0x000000FFu) | ((uv_pair >> 16) & 0x0000FF00u));
            std::memcpy(dstU + col, &u_pair, sizeof(u_pair));
            std::memcpy(dstV + col, &v_pair, sizeof(v_pair));
        }
#endif
        for (; col < cW; ++col) {
            dstU[col] = src[2 * col];
            dstV[col] = src[2 * col + 1];
        }
    }

    // swscale's SIMD paths may write a few bytes past the logical end of each
    // output row; when the destination stride equals the row size exactly (w*3)
    // the LAST row overruns the buffer and corrupts the adjacent heap chunk
    // (observed: glibc "corrupted size vs. prev_size" -> SIGABRT inside this
    // function). Use a padded, aligned stride plus a tail guard, then copy the
    // logical w*3 bytes of each row into an exactly-sized result.
    const size_t dstRow = static_cast<size_t>(w) * 3;
    const size_t dstPitch = (dstRow + 63) & ~static_cast<size_t>(63);  // 64B aligned
    cache.padded.resize(dstPitch * static_cast<size_t>(h) + 64);
    uint8_t* padded = cache.padded.data();
    const uint8_t* srcData[4] = {raw, uPlane, vPlane, nullptr};
    const int srcStride[4] = {ws, static_cast<int>(cW), static_cast<int>(cW), 0};
    uint8_t* dstData[4] = {padded, nullptr, nullptr, nullptr};
    const int dstStride[4] = {static_cast<int>(dstPitch), 0, 0, 0};

    // A failed conversion must fail the frame, not return an all-zero (black)
    // image that the caller would treat as valid. The CPU baseline
    // (VideoUtils.cpp) fails on a negative return as well.
    const int scaled = sws_scale(ctx, srcData, srcStride, 0, h, dstData, dstStride);
    if (scaled < 0) {
        throw std::runtime_error("yuv420spNv12ToRgb: sws_scale failed");
    }

    std::vector<uint8_t> rgb(dstRow * static_cast<size_t>(h));
    for (int32_t row = 0; row < h; ++row) {
        std::memcpy(rgb.data() + static_cast<size_t>(row) * dstRow, padded + static_cast<size_t>(row) * dstPitch,
                    dstRow);
    }
    return rgb;
}

}  // namespace vdec
}  // namespace Acc
