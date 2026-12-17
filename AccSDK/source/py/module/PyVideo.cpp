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
 * Description: video file for python.
 * Author: ACC SDK
 * Create: 2025
 * History: NA
 */

// clang-format off
// Python.h must be included before any system header.
#include <Python.h>

#include "PyVideo.h"

#include "acc/ErrorCode.h"
#include "acc/image/Image.h"
#include "acc/video/Video.h"
// clang-format on

namespace PyAcc {

namespace {
// Release the GIL for the duration of a blocking native call and restore it on
// every exit path (including exceptions). Without this the calling Python
// thread keeps the GIL while it blocks in the C++ decode (e.g. joining the
// YUV->RGB collector thread), which prevents VDEC worker threads from taking
// the GIL to run the log callback and deadlocks/hangs the decode.
class ScopedGilRelease {
public:
    ScopedGilRelease() : state_(PyEval_SaveThread()) {}
    ~ScopedGilRelease() { PyEval_RestoreThread(state_); }
    ScopedGilRelease(const ScopedGilRelease&) = delete;
    ScopedGilRelease& operator=(const ScopedGilRelease&) = delete;
    ScopedGilRelease(ScopedGilRelease&&) = delete;
    ScopedGilRelease& operator=(ScopedGilRelease&&) = delete;

private:
    PyThreadState* state_;
};
}  // namespace

std::vector<Image> video_decode(const char* path, const char* device, const std::set<uint32_t>& frameIndices,
                                int sampleNum) {
    std::vector<Acc::Image> accImageResult;
    Acc::ErrorCode ret;
    {
        ScopedGilRelease allowThreads;
        ret = Acc::VideoDecode(path, device, accImageResult, frameIndices, sampleNum);
    }
    if (ret != 0) {
        throw std::runtime_error("Failed to decode video, please see above log for detail.");
    }

    std::vector<Image> result;
    result.reserve(accImageResult.size());
    for (auto& accImage : accImageResult) {
        Image pyImage;
        pyImage.SetImage(accImage);
        result.push_back(std::move(pyImage));
    }
    return result;
}

VideoInfo video_info(const char* path) {
    Acc::VideoInfo accVideoInfo{};
    auto ret = Acc::GetVideoInfo(path, accVideoInfo);
    if (ret != 0) {
        throw std::runtime_error("Failed to get video info, please see above log for detail.");
    }

    VideoInfo result{};
    result.fps = accVideoInfo.fps;
    result.nFrames = accVideoInfo.nFrames;
    result.durationSec = accVideoInfo.durationSec;
    return result;
}

}  // namespace PyAcc
