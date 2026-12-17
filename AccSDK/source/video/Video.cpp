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
 * Description: Processing of the video.
 * Author: ACC SDK
 * Create: 2025
 * History: NA
 */
#include "acc/video/Video.h"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <exception>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <variant>
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/imgutils.h>
#include <libswscale/swscale.h>
}

#include "acc/ErrorCode.h"
#include "acc/utils/ErrorCodeUtils.h"
#include "acc/utils/FileUtils.h"
#include "acc/utils/LogImpl.h"
#include "acc/utils/ThreadPool.h"
#include "acc/utils/VideoUtils.h"
#include "acc/video/VdecColorConvert.h"
#include "acc/video/VdecDemuxer.h"
#include "acc/video/VdecEngine.h"
#include "acc/video/VdecTypes.h"
#include "acl/acl.h"
namespace {
using namespace Acc;

// decode constraints
constexpr uint32_t MAX_VIDEO_DECODE_CHANNELS = 4;  // Max video decode chn num
constexpr uint32_t DISPLAY_FRAME_NUM = 2;          // Number of display frames [0, 16]
constexpr uint32_t REF_FRAME_NUM = 8;              // Number of reference frames [0, 16]
constexpr uint32_t OUTPUT_RGB_CHANNELS = 3;        // Output frame chn num
constexpr uint32_t OUTPUT_BUFFER_NUM = 8;          // Number of output buffer for each chn
constexpr uint32_t OUTPUT_WIDTH = 0;               // Output image width, support resize, 0 for not resize
constexpr uint32_t OUTPUT_HEIGHT = 0;              // Output image height, support resize, 0 for not resize
constexpr uint32_t TIMEOUT = 1000;                 // Default timeout
constexpr uint32_t OUT_FRAME_FLAG_0 = 0;           // Decode success
constexpr uint32_t OUT_FRAME_FLAG_1 = 1;           // Decode failed
constexpr uint32_t OUT_FRAME_FLAG_2 = 2;           // Decode success but no picture
constexpr uint32_t OUT_FRAME_FLAG_3 = 3;           // Decode failed, ref frame num error
constexpr uint32_t OUT_FRAME_FLAG_4 = 4;           // Decode failed, frame buf size error
constexpr float_t BUF_SIZE_WEIGHT = 1.5;           // Weight for buf size, 1.5 means 3 / 2
constexpr auto GET_AVAILABLE_CHN_TIMEOUT = std::chrono::seconds(15);  // Max waiting time for get available chnId

// NPU decode constraints
constexpr int32_t VDEC_FRAME_TIMEOUT_MS = 5000;    // Max waiting time for one decoded output
constexpr int32_t VDEC_TOTAL_TIMEOUT_MS = 300000;  // Max total decode time for one video
constexpr int32_t VDEC_MAX_INVALID_FRAMES = 3;     // Max consecutive invalid frames before aborting

/**
 * @description: Parses an integer environment variable with range check, falling back to the default value.
 * @param name: Environment variable name
 * @param defaultValue: Value used when the variable is absent or illegal
 * @param minValue: Inclusive lower bound
 * @param maxValue: Inclusive upper bound
 * @param value: Parsed result, always assigned (illegal input yields defaultValue)
 * @return bool: true when absent or parsed successfully, false when the default value was used
 */
bool ParseEnvInt(const char* name, int32_t defaultValue, int32_t minValue, int32_t maxValue, int32_t& value) {
    value = defaultValue;
    const char* raw = getenv(name);
    if (raw == nullptr) {
        return true;
    }
    if (raw[0] == '\0') {
        LogWarn << "Empty value for " << name << ", fallback to " << defaultValue << ".";
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0' || parsed < minValue || parsed > maxValue) {
        LogWarn << "Illegal value '" << raw << "' for " << name << ", fallback to " << defaultValue << ".";
        return false;
    }
    value = static_cast<int32_t>(parsed);
    return true;
}

/**
 * @description: Joins a std::thread on scope exit, so no exception path leaves a joinable thread behind.
 */
class ThreadJoiner {
public:
    explicit ThreadJoiner(std::thread& thread) : thread_(thread) {}

    ~ThreadJoiner() { join(); }

    void join() {
        if (thread_.joinable()) {
            thread_.join();
        }
    }

    ThreadJoiner(const ThreadJoiner&) = delete;
    ThreadJoiner& operator=(const ThreadJoiner&) = delete;
    ThreadJoiner(ThreadJoiner&&) = delete;
    ThreadJoiner& operator=(ThreadJoiner&&) = delete;

private:
    std::thread& thread_;
};

/**
 * @description: Checks whether the frame idx set is valid and fills it when it's empty.
 * @param nFrames: Total frames count
 * @param frameIndices: Set of frame index
 * @return int: Error code
 */
ErrorCode CheckTargetFrameIndices(uint32_t nFrames, std::set<uint32_t>& frameIndices, int sampleNum) {
    if (nFrames == 0) {
        LogError << "The frame number for decoding video must be greater than zero." << GetErrorInfo(ERR_OUT_OF_RANGE);
        return ERR_OUT_OF_RANGE;
    }
    if (frameIndices.empty() && sampleNum == -1) {
        LogError << "the target frame indices or target frame number must be set." << GetErrorInfo(ERR_INVALID_PARAM);
        return ERR_INVALID_PARAM;
    }
    if (!frameIndices.empty()) {
        uint32_t minFrameId = *frameIndices.begin();
        uint32_t maxFrameId = *frameIndices.rbegin();
        if (maxFrameId >= nFrames) {
            LogError << "Target frame idx must be in the range of [0, " << nFrames << "), but get idx in the range of ["
                     << minFrameId << ", " << maxFrameId << "]" << GetErrorInfo(ERR_OUT_OF_RANGE);
            return ERR_OUT_OF_RANGE;
        }
        return SUCCESS;
    }
    if (static_cast<uint32_t>(sampleNum) > nFrames || sampleNum < 1) {
        LogError << "the target frame number must be less than " << nFrames << " and greater than 1"
                 << GetErrorInfo(ERR_OUT_OF_RANGE);
        return ERR_OUT_OF_RANGE;
    }
    if (sampleNum == 1) {
        frameIndices.insert(0);
        return SUCCESS;
    }
    uint32_t validSampleNum = static_cast<uint32_t>(sampleNum);
    for (uint32_t i = 0; i < validSampleNum; i++) {
        uint32_t idx = static_cast<uint32_t>(i * (nFrames - 1) / (validSampleNum - 1));
        frameIndices.insert(idx);
    }
    return SUCCESS;
}

ErrorCode CheckVideoResolution(AVStream* videoStream) {
    if (videoStream == nullptr) {
        LogError << "CheckVideo resolution failed, AVStream is nullptr." << GetErrorInfo(ERR_INVALID_POINTER);
        return ERR_INVALID_POINTER;
    }
    uint32_t width = static_cast<uint32_t>(videoStream->codecpar->width);
    uint32_t height = static_cast<uint32_t>(videoStream->codecpar->height);
    if (width < MIN_STREAM_WIDTH || width > MAX_STREAM_WIDTH || height < MIN_STREAM_HEIGHT ||
        height > MAX_STREAM_HEIGHT) {
        LogError << "Input Video resolution is invalid. Width and height must be in the range of [" << MIN_STREAM_WIDTH
                 << ", " << MIN_STREAM_HEIGHT << "] to [" << MAX_STREAM_WIDTH << ", " << MAX_STREAM_HEIGHT
                 << "], but get [" << width << ", " << height << "]" << GetErrorInfo(ERR_INVALID_PARAM);
        return ERR_INVALID_PARAM;
    }
    return SUCCESS;
}

ErrorCode InitVideoInfo(const char* path, std::set<uint32_t>& targetIndices, int sampleNum, VideoAuxInfo& videoAuxInfo,
                        std::vector<int>& targetKeyframeIndices) {
    AVFormatContext* formatCtx = nullptr;

    // open video file
    if (avformat_open_input(&formatCtx, path, nullptr, nullptr) != SUCCESS) {
        LogError << "Cannot open video file, please ensure that the input video is legal."
                 << GetErrorInfo(ERR_FFMPEG_COMMON_FAILURE);
        return ERR_FFMPEG_COMMON_FAILURE;
    }
    if (avformat_find_stream_info(formatCtx, nullptr) < 0) {
        avformat_close_input(&formatCtx);
        LogError << "Cannot find video stream information, please ensure that the input video is legal."
                 << GetErrorInfo(ERR_FFMPEG_COMMON_FAILURE);
        return ERR_FFMPEG_COMMON_FAILURE;
    }

    int videoStreamIdx = FindVideoStream(formatCtx);
    if (videoStreamIdx == -1) {
        avformat_close_input(&formatCtx);
        LogError << "No video stream found, please ensure that the input video is legal."
                 << GetErrorInfo(ERR_FFMPEG_COMMON_FAILURE);
        return ERR_FFMPEG_COMMON_FAILURE;
    }

    AVStream* videoStream = formatCtx->streams[videoStreamIdx];
    ErrorCode ret = CheckVideoResolution(videoStream);
    if (ret != SUCCESS) {
        avformat_close_input(&formatCtx);
        return ret;
    }

    double originFps = 0;
    int64_t totalFrames = 0;
    ret = GetFramesAndFPS(videoStream, originFps, totalFrames);
    if (ret != SUCCESS) {
        avformat_close_input(&formatCtx);
        LogError << "Cannot determine video frame count or FPS, may caused by input video which is broken."
                 << GetErrorInfo(ret);
        return ret;
    }
    ret = CheckTargetFrameIndices(totalFrames, targetIndices, sampleNum);
    if (ret != SUCCESS) {
        avformat_close_input(&formatCtx);
        return ret;
    }
    ret = ConstructVideoAuxInfo(formatCtx, videoStreamIdx, targetIndices, videoAuxInfo);
    if (ret != SUCCESS) {
        avformat_close_input(&formatCtx);
        return ret;
    }
    // close formatCtx, open in the parallel decode threads later
    avformat_close_input(&formatCtx);
    // get keyframes indices
    targetKeyframeIndices = videoAuxInfo.GetTargetKeyframeIndices();

    return SUCCESS;
}

ErrorCode DecodeKeyframesParallel(const char* path, VideoAuxInfo& videoAuxInfo,
                                  const std::vector<int>& targetKeyframeIndices, std::map<int, AVFrame*>& results) {
    ThreadPool& pool = ThreadPool::GetInstance();
    std::atomic<bool> errorOccurred(false);
    std::mutex resultsMutex;
    std::vector<std::future<void>> futures;

    for (size_t i = 0; i < targetKeyframeIndices.size(); i++) {
        // any errors, terminate the task early
        if (errorOccurred.load()) {
            break;
        }
        futures.push_back(
            pool.Submit([i, &targetKeyframeIndices, &videoAuxInfo, path, &results, &errorOccurred, &resultsMutex]() {
                std::map<int, AVFrame*> threadResult;
                auto ret = VideoDecodeSeek(path, targetKeyframeIndices[i], videoAuxInfo, threadResult);
                if (ret != SUCCESS) {
                    errorOccurred.store(true);
                    throw std::runtime_error("VideoDecodeSeek failed with code: " + std::to_string(ret));
                }
                std::lock_guard<std::mutex> lock(resultsMutex);
                for (auto& [index, frame] : threadResult) {
                    results[index] = frame;
                }
            }));
    }
    ErrorCode finalStatus = SUCCESS;
    for (auto& future : futures) {
        try {
            future.get();
        } catch (const std::exception& e) {
            LogError << "Thread terminated with exception." << GetErrorInfo(ERR_FFMPEG_COMMON_FAILURE);
            finalStatus = ERR_FFMPEG_COMMON_FAILURE;
        }
    }
    if (finalStatus != SUCCESS) {
        for (auto& [index, frame] : results) {
            av_frame_free(&frame);
        }
        results.clear();
    }
    return finalStatus;
}

ErrorCode ConvertFramesToImage(const std::map<int, AVFrame*>& results, const std::set<uint32_t>& targetIndices,
                               std::vector<Image>& frames) {
    std::vector<AVFrame*> rgbFrames;
    rgbFrames.reserve(targetIndices.size());
    for (int index : targetIndices) {
        auto it = results.find(index);
        rgbFrames.push_back(it != results.end() ? it->second : nullptr);
    }

    frames.reserve(rgbFrames.size());
    const char* device = "cpu";
    ErrorCode ret = SUCCESS;
    for (AVFrame* rgbFrame : rgbFrames) {
        if (!rgbFrame || rgbFrame->format != AV_PIX_FMT_RGB24) {
            LogError << "The decoded frame is nullptr or not rgb24, may caused by raw input video"
                     << GetErrorInfo(ERR_FFMPEG_COMMON_FAILURE);
            av_frame_free(&rgbFrame);
            ret = ERR_FFMPEG_COMMON_FAILURE;
            continue;
        }
        std::vector<size_t> imSize = {static_cast<size_t>(rgbFrame->width), static_cast<size_t>(rgbFrame->height)};
        std::shared_ptr<uint8_t> framePtr(rgbFrame->data[0], [](uint8_t* ptr) {
            if (ptr) {
                av_free(ptr);
            }
        });
        Image img(framePtr, imSize, ImageFormat::RGB, DataType::UINT8, device);
        rgbFrame->buf[0] = nullptr;
        frames.push_back(img);
        av_frame_free(&rgbFrame);
    }
    if (ret != SUCCESS) {
        frames.clear();
    }
    return ret;
}

}  // namespace

namespace Acc {
/**
 * @description: Video decode by cpu
 * @param path: Input video path for mp4
 * @param frames: Decoded output frames
 * @param targetIndices: Target frame indices
 * @return int: Error code
 */
ErrorCode VideoDecodeCpu(const char* path, std::vector<Image>& frames, const std::set<uint32_t>& targetIndices,
                         int sampleNum) {
    frames.clear();
    VideoAuxInfo videoAuxInfo;
    std::vector<int> targetKeyframeIndices;

    std::set<uint32_t> checkedTargetIndices = targetIndices;
    auto ret = InitVideoInfo(path, checkedTargetIndices, sampleNum, videoAuxInfo, targetKeyframeIndices);
    if (ret != SUCCESS) {
        return ret;
    }

    std::map<int, AVFrame*> results;
    ret = DecodeKeyframesParallel(path, videoAuxInfo, targetKeyframeIndices, results);
    if (ret != SUCCESS) {
        return ret;
    }

    return ConvertFramesToImage(results, checkedTargetIndices, frames);
}

/**
 * @description: Video decode by NPU (Ascend VDEC hardware decode)
 * @param path: Input video path for mp4
 * @param frames: Decoded output frames
 * @param targetIndices: Target frame indices
 * @param sampleNum: Target frame number (used when targetIndices is empty)
 * @return int: Error code
 */
ErrorCode VideoDecodeNpu(const char* path, std::vector<Image>& frames, const std::set<uint32_t>& targetIndices,
                         int sampleNum) {
    using namespace vdec;
    frames.clear();

    // 1. Open the video and extract metadata + SPS/PPS (no per-packet read yet).
    //    Streaming demux: packets are read + AVCC->Annex-B converted one at a
    //    time inside the send loop (step 7), so the per-packet conversion
    //    overlaps VDEC hardware decode instead of running as a serial prefix
    //    that leaves the engine idle.
    DemuxResult demux;
    DemuxContext* dctx = nullptr;
    int32_t demuxRet = 0;
    try {
        demuxRet = demuxVideoOpen(path, &dctx, demux);
    } catch (const std::exception& e) {
        LogError << "VDEC demux failed: " << e.what() << GetErrorInfo(ERR_FFMPEG_COMMON_FAILURE);
        return ERR_FFMPEG_COMMON_FAILURE;
    }
    // Close the demux handle on every exit path below, early returns included.
    const std::unique_ptr<DemuxContext, void (*)(DemuxContext*)> dctxGuard(dctx, &demuxVideoClose);
    if (demuxRet != 0 || dctx == nullptr) {
        LogError << "VDEC demux failed for video: " << path << GetErrorInfo(ERR_FFMPEG_COMMON_FAILURE);
        return ERR_FFMPEG_COMMON_FAILURE;
    }

    // 2. Check video resolution.
    uint32_t width = static_cast<uint32_t>(demux.width);
    uint32_t height = static_cast<uint32_t>(demux.height);
    if (width < MIN_STREAM_WIDTH || width > MAX_STREAM_WIDTH || height < MIN_STREAM_HEIGHT ||
        height > MAX_STREAM_HEIGHT) {
        LogError << "VDEC video resolution is invalid. Width and height must be in the range of [" << MIN_STREAM_WIDTH
                 << ", " << MIN_STREAM_HEIGHT << "] to [" << MAX_STREAM_WIDTH << ", " << MAX_STREAM_HEIGHT
                 << "], but get [" << width << ", " << height << "]" << GetErrorInfo(ERR_INVALID_PARAM);
        return ERR_INVALID_PARAM;
    }

    // 3. Check target frame indices (reuse the shared validation logic).
    //    In streaming mode the frame count can only come from the container
    //    metadata (nb_frames, else duration*fps), which can exceed the frames
    //    actually fed to VDEC for VFR / fragmented mp4. The collector keeps
    //    consuming until the packet stream is drained, so an over-estimate
    //    cannot stall the decode; an index beyond the real packet count is
    //    reported as ERR_OUT_OF_RANGE once the stream is drained (step 7).
    uint32_t nFrames = static_cast<uint32_t>(demux.metadata.num_frames);
    std::set<uint32_t> checkedTargetIndices = targetIndices;
    auto ret = CheckTargetFrameIndices(nFrames, checkedTargetIndices, sampleNum);
    if (ret != SUCCESS) {
        return ret;
    }

    // 4. Resolve NPU device id (default 0, overridable via env), bounded by the visible device count.
    uint32_t deviceCount = 0;
    int32_t maxDeviceId = 0;
    if (aclrtGetDeviceCount(&deviceCount) == ACL_SUCCESS && deviceCount > 0) {
        maxDeviceId = static_cast<int32_t>(deviceCount) - 1;
    } else {
        LogWarn << "Cannot query NPU device count, ACC_VIDEO_NPU_DEVICE_ID is only checked to be non-negative.";
        maxDeviceId = std::numeric_limits<int32_t>::max();
    }
    int32_t deviceId = 0;
    ParseEnvInt("ACC_VIDEO_NPU_DEVICE_ID", 0, 0, maxDeviceId, deviceId);

    // 5. Get or create a VDEC engine from the thread-local pool. Any failure here (busy slot or an
    //    unavailable/unusable NPU device) degrades to CPU decode instead of aborting the call.
    std::shared_ptr<vdec::VdecEngine> engine;
    try {
        engine = EnginePool::instance().get(deviceId);
    } catch (const std::exception& e) {
        LogWarn << "VDEC engine init failed: " << e.what() << ", fallback to CPU decode.";
        return VideoDecodeCpu(path, frames, targetIndices, sampleNum);
    }
    if (!engine) {
        // EnginePool::get() contract: nullptr means NPU is busy, so fall back to CPU decode.
        LogWarn << "VDEC engine unavailable, NPU device " << deviceId << " is busy, fallback to CPU decode.";
        return VideoDecodeCpu(path, frames, targetIndices, sampleNum);
    }

    try {
        // 6. Create or reset the VDEC channel.
        // The channel buffer is created once at the configured max resolution
        // (default 1920x1920) so subsequent smaller videos can reuse it. The
        // per-video width/height/stride MUST then be applied via resetChannel
        // before sending frames — otherwise sendFrameAsync emits the output
        // pic-desc at the channel-max stride while the YUV->RGB pass reads at
        // the stream stride, producing a stride mismatch (D-1). resetChannel is
        // a fast path when the codec is unchanged and the stream resolution does
        // not exceed the channel buffer (no destroy/create).
        if (!engine->channelCreated()) {
            // Illegal env values fall back to the default max resolution instead of failing createChannel.
            int32_t maxW = DEFAULT_MAX_CHANNEL_W;
            int32_t maxH = DEFAULT_MAX_CHANNEL_H;
            ParseEnvInt("MOVA2_VDEC_MAX_CHANNEL_WIDTH", DEFAULT_MAX_CHANNEL_W, static_cast<int32_t>(MIN_STREAM_WIDTH),
                        static_cast<int32_t>(MAX_STREAM_WIDTH), maxW);
            ParseEnvInt("MOVA2_VDEC_MAX_CHANNEL_HEIGHT", DEFAULT_MAX_CHANNEL_H, static_cast<int32_t>(MIN_STREAM_HEIGHT),
                        static_cast<int32_t>(MAX_STREAM_HEIGHT), maxH);
            engine->createChannel(demux.en_type, maxW, maxH, FORMAT_YUV_SEMIPLANAR_420, demux.colorspace,
                                  demux.color_range);
        }
        engine->resetChannel(demux.en_type, static_cast<int32_t>(width), static_cast<int32_t>(height),
                             FORMAT_YUV_SEMIPLANAR_420, demux.colorspace, demux.color_range);
        engine->setSource(path);

        // Streaming demux: the frame count is only known from the header up
        // front, so the real packet stream is tracked while sending (sentCount /
        // sendDone) and the collector below consumes exactly the frames that
        // were sent.
        std::atomic<int32_t> sentCount{0};
        std::atomic<bool> sendDone{false};

        // 7. Decode all frames (mid-stream EOS corrupts frames), converting only
        //    the requested indices to RGB. Both a per-frame timeout and an
        //    overall deadline are enforced, so a stuck VDEC cannot block the
        //    caller for (remaining frames * per-frame timeout).
        //
        //    YUV->RGB is by far the most expensive stage of the NPU path (a
        //    scalar pass is ~4 ms/frame at 720p and ~9 ms/frame at 1080p, i.e.
        //    ~85-90% of end-to-end time), so each requested frame is handed to
        //    the shared worker pool as soon as VDEC returns it. That overlaps
        //    colour conversion with hardware decode instead of serialising the
        //    whole conversion pass after `collector.join()`.
        std::set<int32_t> needed(checkedTargetIndices.begin(), checkedTargetIndices.end());
        std::atomic<bool> stopFlag(false);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(VDEC_TOTAL_TIMEOUT_MS);

        std::exception_ptr collectorError;

        // Bound the number of decoded YUV frames waiting for conversion, so the
        // in-flight staging stays at ~maxInflight buffers (720p: 1.4 MB each,
        // 1080p: 3.1 MB each) instead of one buffer per frame. The converted
        // result set itself is inherently bounded by the API contract, which
        // returns all requested frames at once:
        //   peak = maxInflight * ws*hs*3/2
        //        + K * width*height*3
        //        + T * (ceil(w/2)*ceil(h/2)*2 + align64(w*3)*h + 64)
        // where K = number of requested frames (1080p RGB is ~5.9 MB/frame,
        // i.e. 2x the YUV420SP staging) and T = number of conversion worker
        // threads, each holding the reusable thread_local chroma + padded
        // swscale scratch in SwsCache (~7 MB at 1080p for the worst-case
        // thread). Capping the result set below K frames would require a
        // batched-output interface, which is out of scope here.
        const size_t hwThreads = std::max(1u, std::thread::hardware_concurrency());
        const size_t maxInflight = std::min<size_t>(32, std::max<size_t>(4, hwThreads));
        std::deque<std::future<void>> inflight;

        // Conversion results sink. Workers capture `sink` by value, so a task
        // that outlives this call (abandoned on conversion-budget exhaustion)
        // can never dangle into VideoDecodeNpu's stack frame.
        struct ConvertSink {
            std::map<int32_t, std::vector<uint8_t>> frames;
            std::mutex mutex;
            std::atomic<bool> failed{false};
        };
        auto sink = std::make_shared<ConvertSink>();

        // Reclaim one finished conversion. Returns false once the conversion
        // budget (deadline) is exhausted: pending tasks are abandoned and
        // flagged as failed. Abandonment is reference-safe — every worker
        // capture is by value — and the caller never sees partial results
        // because `failed` is checked before any frame is wrapped.
        auto reclaimOne = [&](std::chrono::steady_clock::time_point budgetEnd) {
            if (inflight.empty()) {
                return true;
            }
            auto& fut = inflight.front();
            if (fut.wait_until(budgetEnd) != std::future_status::ready) {
                sink->failed.store(true);
                LogWarn << "VDEC YUV->RGB conversion budget exhausted, abandoning " << inflight.size()
                        << " pending conversion(s) for video: " << path << ".";
                inflight.clear();
                return false;
            }
            try {
                fut.get();
            } catch (const std::exception& e) {
                sink->failed.store(true);
                LogWarn << "VDEC YUV->RGB conversion failed: " << e.what();
            }
            inflight.pop_front();
            return true;
        };
        auto drainAll = [&](std::chrono::steady_clock::time_point budgetEnd) {
            while (!inflight.empty()) {
                if (!reclaimOne(budgetEnd)) {
                    return false;
                }
            }
            return true;
        };

        std::thread collector([&]() {
            try {
                ThreadPool& pool = ThreadPool::GetInstance();
                int32_t invalidFrames = 0;
                for (int32_t received = 0; !stopFlag.load(); ++received) {
                    // Exit once the packet stream is fully sent and every sent
                    // frame has been consumed: the header estimate (nFrames) is
                    // only used for index validation, so a mismatch between it
                    // and the actual stream neither truncates nor stalls.
                    if (sendDone.load(std::memory_order_acquire) &&
                        received >= sentCount.load(std::memory_order_acquire)) {
                        break;
                    }
                    const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                                               deadline - std::chrono::steady_clock::now())
                                               .count();
                    if (remaining <= 0) {
                        LogWarn << "VDEC decode timed out after " << VDEC_TOTAL_TIMEOUT_MS << " ms for video: " << path
                                << ", frames received: " << received << ".";
                        stopFlag = true;
                        break;
                    }
                    // The producer calls wakeResultWaiter() as soon as the packet
                    // stream is closed, so a wait that outlives the last sent
                    // frame returns immediately (see the sendDone check above)
                    // instead of sitting out the full per-frame timeout. Polling
                    // with a short timeout here would instead count every poll as
                    // a decode failure and trip VDEC_MAX_INVALID_FRAMES.
                    const int32_t waitMs = static_cast<int32_t>(std::min<int64_t>(VDEC_FRAME_TIMEOUT_MS, remaining));
                    auto out = engine->getResult(waitMs);
                    if (out.valid) {
                        invalidFrames = 0;
                        if (needed.count(received)) {
                            // Convert this frame in the shared worker pool while VDEC keeps decoding.
                            auto yuv = std::make_shared<std::vector<uint8_t>>(std::move(out.host_data));
                            inflight.push_back(pool.Submit([sink, yuv, received, ws = demux.ws, hs = demux.hs,
                                                            width = demux.width, height = demux.height,
                                                            colorspace = demux.colorspace,
                                                            color_range = demux.color_range]() {
                                try {
                                    std::vector<uint8_t> rgb =
                                        yuv420spNv12ToRgb(yuv->data(), ws, hs, width, height, colorspace, color_range);
                                    std::lock_guard<std::mutex> lock(sink->mutex);
                                    sink->frames[received] = std::move(rgb);
                                } catch (const std::exception&) {
                                    sink->failed.store(true);
                                }
                            }));
                            while (inflight.size() > maxInflight) {
                                reclaimOne(deadline);
                            }
                        }
                        continue;
                    }
                    ++invalidFrames;
                    if (needed.count(received)) {
                        LogWarn << "VDEC frame " << received << " decode failed for video: " << path;
                    }
                    if (invalidFrames >= VDEC_MAX_INVALID_FRAMES) {
                        LogWarn << "VDEC decode aborted after " << invalidFrames
                                << " consecutive invalid frames for video: " << path << ".";
                        stopFlag = true;
                        break;
                    }
                }
            } catch (const std::exception& e) {
                stopFlag = true;
                collectorError = std::current_exception();
                LogError << "VDEC collector failed: " << e.what() << " for video: " << path
                         << GetErrorInfo(ERR_VDEC_DECODE_FAILURE);
            } catch (...) {
                stopFlag = true;
                collectorError = std::current_exception();
                LogError << "VDEC collector failed with an unknown exception for video: " << path
                         << GetErrorInfo(ERR_VDEC_DECODE_FAILURE);
            }
        });

        // The joiner guarantees the collector is joined on every exit path below.
        ThreadJoiner joiner(collector);
        bool sendFailed = false;
        bool streamDrained = false;
        try {
            // Stream packets to VDEC as they are read + AVCC->Annex-B converted,
            // so reading the next packet overlaps the current hardware decode.
            // sendFrameAsync copies each NAL to the device before returning, so
            // pkt.data can be released at the next iteration.
            NalPacket pkt;
            int32_t readRet = 0;
            while (!stopFlag.load() && (readRet = demuxVideoReadPacket(dctx, pkt)) == 0) {
                engine->sendFrameAsync(pkt.data.data(), pkt.data.size());
                sentCount.fetch_add(1, std::memory_order_release);
            }
            // readRet == 1 is demux EOF: every packet of the stream was fed to
            // VDEC, so sentCount is the authoritative frame count. Any other
            // exit (read error, collector abort) is handled as a failure below.
            streamDrained = (readRet == 1);
            if (readRet < 0) {
                // A read error mid-stream means the input is corrupt/truncated;
                // fail the call instead of returning a partial result.
                sendFailed = true;
                stopFlag = true;
                LogWarn << "VDEC demux read failed: ret=" << readRet << ", frames sent: " << sentCount.load()
                        << " for video: " << path;
            }
            if (!stopFlag.load()) {
                engine->sendEos();
            }
            sendDone.store(true, std::memory_order_release);
            // Publish the wake-up after sendDone: a collector already blocked in
            // getResult() for a frame that will never arrive re-evaluates the
            // exit condition right away instead of sleeping out the per-frame
            // timeout. Publishing it before sendDone would only cost one
            // spurious poll.
            engine->wakeResultWaiter();
        } catch (const std::exception& e) {
            sendFailed = true;
            stopFlag = true;
            sendDone.store(true, std::memory_order_release);
            engine->wakeResultWaiter();
            LogWarn << "VDEC send_frame_async failed: " << e.what() << " for video: " << path;
        }
        joiner.join();
        drainAll(deadline);

        if (sentCount.load() != static_cast<int32_t>(nFrames)) {
            LogWarn << "VDEC frame count mismatch for video: " << path << ", metadata " << nFrames << ", packets sent "
                    << sentCount.load() << ".";
        }

        // Any conversion failure — a worker exception or an abandoned task —
        // fails the whole call here, before any frame is wrapped, so partial
        // results are never returned.
        if (sendFailed || collectorError || sink->failed.load()) {
            LogError << "VDEC decode failed for video: " << path << GetErrorInfo(ERR_VDEC_DECODE_FAILURE);
            EnginePool::instance().clear();
            return ERR_VDEC_DECODE_FAILURE;
        }

        // CheckTargetFrameIndices validated against the header estimate, which
        // can exceed the packets actually fed to VDEC (VFR / fragmented mp4).
        // Now that the real packet count is known, an index beyond it is an
        // out-of-range request — the same contract the CPU path reports — not a
        // decode failure of a frame that never existed.
        const int32_t actualFrames = sentCount.load(std::memory_order_acquire);
        if (streamDrained && !checkedTargetIndices.empty() &&
            static_cast<int64_t>(*checkedTargetIndices.rbegin()) >= actualFrames) {
            LogError << "Target frame idx must be in the range of [0, " << actualFrames << "), but get idx "
                     << *checkedTargetIndices.rbegin() << " for video: " << path << GetErrorInfo(ERR_OUT_OF_RANGE);
            EnginePool::instance().clear();
            return ERR_OUT_OF_RANGE;
        }

        // 8. Wrap the requested RGB frames in Image objects.
        frames.reserve(checkedTargetIndices.size());
        ret = SUCCESS;
        for (uint32_t idx : checkedTargetIndices) {
            auto it = sink->frames.find(static_cast<int32_t>(idx));
            if (it == sink->frames.end() || it->second.empty()) {
                LogError << "VDEC expected frame " << idx << " was not decoded."
                         << GetErrorInfo(ERR_VDEC_DECODE_FAILURE);
                ret = ERR_VDEC_DECODE_FAILURE;
                continue;
            }
            const size_t expectedSize = static_cast<size_t>(demux.width) * static_cast<size_t>(demux.height) * 3;
            if (it->second.size() != expectedSize) {
                LogError << "VDEC frame " << idx << " RGB buffer size " << it->second.size()
                         << " does not match the expected RGB size " << expectedSize << " for video: " << path
                         << GetErrorInfo(ERR_VDEC_DECODE_FAILURE);
                ret = ERR_VDEC_DECODE_FAILURE;
                continue;
            }
            // Wrap the vector in a shared_ptr<void> that owns it (aliasing ctor:
            // points to data, controls vector lifetime).
            auto* vecOwner = new std::vector<uint8_t>(std::move(it->second));
            std::shared_ptr<void> framePtr(std::shared_ptr<std::vector<uint8_t>>(vecOwner), vecOwner->data());
            std::vector<size_t> imSize = {static_cast<size_t>(demux.width), static_cast<size_t>(demux.height)};
            Image img(framePtr, imSize, ImageFormat::RGB, DataType::UINT8, "cpu");
            frames.push_back(std::move(img));
        }

        if (ret != SUCCESS) {
            frames.clear();
            EnginePool::instance().clear();
            return ret;
        }

        // 9. Return engine to pool for thread-local reuse.
        engine->releaseConcurrencySlot();
        EnginePool::instance().store(engine);
    } catch (const NPUResourceBusy& e) {
        LogError << "VDEC resource busy: " << e.what() << GetErrorInfo(ERR_VDEC_RESOURCE_BUSY);
        EnginePool::instance().clear();
        return ERR_VDEC_RESOURCE_BUSY;
    } catch (const NPUHBMExhausted& e) {
        LogError << "VDEC HBM exhausted: " << e.what() << GetErrorInfo(ERR_VDEC_DECODE_FAILURE);
        EnginePool::instance().clear();
        return ERR_VDEC_DECODE_FAILURE;
    } catch (const std::exception& e) {
        LogError << "VDEC decode failed: " << e.what() << GetErrorInfo(ERR_VDEC_DECODE_FAILURE);
        EnginePool::instance().clear();
        return ERR_VDEC_DECODE_FAILURE;
    }
    return SUCCESS;
}

ErrorCode VideoDecode(const char* path, const char* device, std::vector<Image>& frames,
                      const std::set<uint32_t>& frameIndices, int sampleNum) {
    if (!device) {
        LogError << "Illegal device. device is nullptr." << GetErrorInfo(ERR_UNSUPPORTED_TYPE);
        return ERR_UNSUPPORTED_TYPE;
    }
    if (strcmp(device, "cpu") != 0 && strcmp(device, "npu") != 0) {
        LogError << "Illegal device. Only 'cpu' and 'npu' are supported now." << GetErrorInfo(ERR_UNSUPPORTED_TYPE);
        return ERR_UNSUPPORTED_TYPE;
    }
    // check video path
    if (!IsFileValid(path)) {
        LogError << "Video decode failed, video path is invalid." << GetErrorInfo(ERR_INVALID_PARAM);
        return ERR_INVALID_PARAM;
    }

    ErrorCode ret = SUCCESS;
    // check video suffix, only support 'mp4', 'MP4'
    if (!CheckFileExtension(path, "mp4")) {
        LogError << "Video decode failed, invalid video suffix, only support 'mp4', 'MP4'."
                 << GetErrorInfo(ERR_INVALID_PARAM);
        return ERR_INVALID_PARAM;
    }
    if (strcmp(device, "npu") == 0) {
        // npu video decode (Ascend VDEC hardware decode)
        ret = VideoDecodeNpu(path, frames, frameIndices, sampleNum);
    } else {
        // cpu video decode
        ret = VideoDecodeCpu(path, frames, frameIndices, sampleNum);
    }
    if (ret != SUCCESS) {
        LogError << "Video decode failed.";
    }
    return ret;
}

ErrorCode GetVideoInfo(const char* path, VideoInfo& info) {
    if (path == nullptr) {
        LogError << "Get video info failed, path is nullptr." << GetErrorInfo(ERR_INVALID_POINTER);
        return ERR_INVALID_POINTER;
    }
    if (!IsFileValid(path)) {
        LogError << "Get video info failed, video path is invalid." << GetErrorInfo(ERR_INVALID_PARAM);
        return ERR_INVALID_PARAM;
    }
    if (!CheckFileExtension(path, "mp4")) {
        LogError << "Get video info failed, invalid video suffix, only support 'mp4', 'MP4'."
                 << GetErrorInfo(ERR_INVALID_PARAM);
        return ERR_INVALID_PARAM;
    }

    AVFormatContext* formatCtx = nullptr;
    if (avformat_open_input(&formatCtx, path, nullptr, nullptr) != SUCCESS) {
        LogError << "Cannot open video file, please ensure that the input video is legal."
                 << GetErrorInfo(ERR_FFMPEG_COMMON_FAILURE);
        return ERR_FFMPEG_COMMON_FAILURE;
    }
    if (avformat_find_stream_info(formatCtx, nullptr) < 0) {
        avformat_close_input(&formatCtx);
        LogError << "Cannot find video stream information, please ensure that the input video is legal."
                 << GetErrorInfo(ERR_FFMPEG_COMMON_FAILURE);
        return ERR_FFMPEG_COMMON_FAILURE;
    }
    int videoStreamIdx = FindVideoStream(formatCtx);
    if (videoStreamIdx == -1) {
        avformat_close_input(&formatCtx);
        LogError << "No video stream found, please ensure that the input video is legal."
                 << GetErrorInfo(ERR_FFMPEG_COMMON_FAILURE);
        return ERR_FFMPEG_COMMON_FAILURE;
    }

    AVStream* videoStream = formatCtx->streams[videoStreamIdx];
    double originFps = 0;
    int64_t totalFrames = 0;
    ErrorCode ret = GetFramesAndFPS(videoStream, originFps, totalFrames);
    if (ret != SUCCESS) {
        avformat_close_input(&formatCtx);
        LogError << "Cannot determine video frame count or FPS, may caused by input video which is broken."
                 << GetErrorInfo(ret);
        return ret;
    }
    // duration: stream duration first (matches the PyAV baseline: stream.duration * time_base),
    // container duration as fallback (formatCtx->duration / AV_TIME_BASE)
    double durationSec = 0;
    if (videoStream->duration != AV_NOPTS_VALUE) {
        durationSec = videoStream->duration * av_q2d(videoStream->time_base);
    }
    // guard against NaN/Inf from a broken stream time_base, then fall back to container duration
    if (!std::isfinite(durationSec) || durationSec <= 0) {
        durationSec = 0;
    }
    if (durationSec <= 0 && formatCtx->duration != AV_NOPTS_VALUE) {
        durationSec = static_cast<double>(formatCtx->duration) / static_cast<double>(AV_TIME_BASE);
    }
    avformat_close_input(&formatCtx);

    info.fps = originFps;
    info.nFrames = totalFrames;
    info.durationSec = durationSec;
    return SUCCESS;
}
}  // namespace Acc
