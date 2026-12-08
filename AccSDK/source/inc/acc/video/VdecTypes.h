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
 * Description: Data types for VDEC hardware video decode.
 * Author: ACC SDK
 * Create: 2025
 * History: NA
 */
#ifndef ACC_VDEC_TYPES_H
#define ACC_VDEC_TYPES_H

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "acc/ErrorCode.h"
#include "acc/video/VdecConstants.h"

namespace Acc {
namespace vdec {

/// Video stream metadata.
struct VideoStreamMetadata {
    int64_t num_frames = 0;
    double duration_seconds = 0.0;
    double average_fps = 25.0;
    std::string codec;  ///< "h264" or "hevc"
    int32_t width = 0;
    int32_t height = 0;
};

/// A decoded frame copied to host (YUV420SP raw bytes + metadata).
struct HostFrame {
    std::vector<uint8_t> data;  ///< YUV420SP (NV12) raw bytes
    int32_t width = 0;
    int32_t height = 0;
    int32_t ws = 0;
    int32_t hs = 0;
    int32_t colorspace = CS_BT709;
    int32_t color_range = CR_MPEG;
    double pts_seconds = 0.0;
};

/// NPU device resources are busy (concurrency slots / channels exhausted).
class NPUResourceBusy : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// NPU HBM memory is insufficient for the decode operation.
class NPUHBMExhausted : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// One decoded output frame copied to host.
struct DecodedOutput {
    std::vector<uint8_t> host_data;  ///< YUV420SP (NV12) bytes
    bool valid = false;              ///< false = decode error/timeout
};

/// Convenience: align a value up to the next multiple of `a` (a <= 0 is a no-op).
inline int32_t alignUp(int32_t x, int32_t a) { return a > 0 ? ((x + a - 1) / a) * a : x; }

}  // namespace vdec
}  // namespace Acc

#endif  // ACC_VDEC_TYPES_H
