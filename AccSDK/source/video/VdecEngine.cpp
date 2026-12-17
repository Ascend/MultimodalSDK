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
 * Description: VDEC hardware decode engine implementation via CANN aclvdec
 *              C API. The callback thread is a native std::thread looping
 *              aclrtProcessReport.
 * Author: ACC SDK
 * Create: 2026
 * History: NA
 */
#include "acc/video/VdecEngine.h"

#include <pthread.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <future>
#include <string>
#include <thread>

#include "acc/utils/LogImpl.h"
#include "acc/video/VdecChannelAlloc.h"

// CANN headers — VDEC + DVPP APIs are both in acl_dvpp.h.
// Must define ENABLE_DVPP_INTERFACE before including acl_dvpp.h.
#define ENABLE_DVPP_INTERFACE
#include "acl/acl.h"
#include "acl/ops/acl_dvpp.h"

namespace Acc {
namespace vdec {

// =====================================================================
// Logging helpers (route to AccSDK logger)
// =====================================================================
namespace {
void logWarn(const std::string& msg) { LogWarn << msg; }
void logInfo(const std::string& msg) { LogInfo << msg; }
void logError(const std::string& msg) { LogError << msg; }

std::string envOr(const char* name, const char* def) {
    const char* v = getenv(name);
    return v ? v : def;
}

// Thread-local pinned host staging buffer reused across callbacks on one
// thread. The destructor frees the pinned buffer when the thread exits, so
// engines created/destroyed across threads do not accumulate pinned host memory.
class PinnedHostStage {
public:
    PinnedHostStage() = default;
    ~PinnedHostStage() { release(); }
    PinnedHostStage(const PinnedHostStage&) = delete;
    PinnedHostStage& operator=(const PinnedHostStage&) = delete;
    PinnedHostStage(PinnedHostStage&&) = delete;
    PinnedHostStage& operator=(PinnedHostStage&&) = delete;

    void* get(size_t bytes) {
        if (size_ < bytes) {
            release();
            void* fresh = nullptr;
            if (aclrtMallocHost(&fresh, bytes) == ACL_SUCCESS && fresh != nullptr) {
                data_ = fresh;
                size_ = bytes;
            }
        }
        return data_;
    }

private:
    void release() {
        if (data_ != nullptr) {
            aclrtFreeHost(data_);
            data_ = nullptr;
        }
        size_ = 0;
    }

    void* data_ = nullptr;
    size_t size_ = 0;
};
}  // namespace

// =====================================================================
// Constructor / Destructor
// =====================================================================

VdecEngine::VdecEngine(int32_t device_id, int32_t channel_id, int32_t max_retries)
    : device_id_(device_id), channel_id_(channel_id), auto_channel_(channel_id < 0), max_create_retries_(max_retries) {
    // Acquire concurrency slot.
    if (!VdecChannelAlloc::acquireConcurrencySlot(device_id_, 30.0)) {
        throw NPUResourceBusy("NPU device " + std::to_string(device_id) + " busy (" +
                              std::to_string(VdecChannelAlloc::getMaxConcurrent()) + " slots occupied)");
    }
    semaphore_acquired_ = true;

    // Allocate channel id.
    if (auto_channel_) {
        channel_id_ = VdecChannelAlloc::allocateChannelId(device_id);
    }

    initAcl();
}

VdecEngine::~VdecEngine() {
    try {
        close();
    } catch (...) {
    }
}

// =====================================================================
// ACL initialization
// =====================================================================

void VdecEngine::initAcl() {
    aclError ret = aclInit(nullptr);
    // ACL_ERROR_REPEAT_INITIALIZE: ACL already initialized by another component
    // (e.g. torch_npu); ACL_ERROR_INVALID_PARAM is also tolerated to keep the
    // previous behavior across CANN versions.
    if (ret != ACL_SUCCESS && ret != ACL_ERROR_INVALID_PARAM && ret != ACL_ERROR_REPEAT_INITIALIZE) {
        cleanupResources();
        throw std::runtime_error("aclInit failed: " + std::to_string(ret));
    }

    ret = aclrtSetDevice(device_id_);
    if (ret != ACL_SUCCESS) {
        cleanupResources();
        throw std::runtime_error("aclrtSetDevice failed: " + std::to_string(ret));
    }

    // Reuse current context if one exists (e.g., from torch_npu).
    ret = aclrtGetCurrentContext(&ctx_);
    if (ret != ACL_SUCCESS || ctx_ == nullptr) {
        ret = aclrtCreateContext(&ctx_, device_id_);
        if (ret != ACL_SUCCESS) {
            cleanupResources();
            throw std::runtime_error("aclrtCreateContext failed: " + std::to_string(ret));
        }
    }

    // Create a dedicated stream for D2H copies.  Using a separate stream
    // (rather than the default stream) ensures the memcpy is properly ordered
    // relative to the VDEC hardware's writes.  The previous synchronous
    // aclrtMemcpy on the default stream could race with DVPP buffer reuse,
    // causing the first row of each frame to be non-deterministic across
    // repeated decodes (L-2).  With aclrtMemcpyAsync + aclrtSynchronizeStream,
    // the copy is guaranteed to complete before we free the DVPP output buffer.
    ret = aclrtCreateStream(&d2h_stream_);
    if (ret != ACL_SUCCESS) {
        d2h_stream_ = nullptr;  // fallback: synchronous path will still work
        logWarn("aclrtCreateStream failed (ret=" + std::to_string(ret) + "), falling back to synchronous D2H");
    }

    initialized_ = true;
}

void VdecEngine::cleanupResources() {
    try {
        if (auto_channel_ && channel_id_ >= 0) {
            VdecChannelAlloc::releaseChannelId(device_id_, channel_id_);
        }
    } catch (...) {
    }
    if (semaphore_acquired_) {
        VdecChannelAlloc::releaseSemaphore(device_id_);
        semaphore_acquired_ = false;
    }
}

// =====================================================================
// Callback thread
// =====================================================================

void VdecEngine::startCallbackThread() {
    if (cb_thread_.joinable()) return;  // already started

    auto promise_id = std::make_shared<std::promise<uint64_t>>();
    auto future_id = promise_id->get_future();

    run_flag_ = true;
    cb_thread_ = std::thread([this, promise_id]() {
        // The callback thread must set the ACL context before processing
        // reports.  Use the main thread's context (already created in initAcl).
        aclrtSetCurrentContext(ctx_);

        // Report our native pthread_t back to the main thread.
        // aclvdecSetChannelDescThreadId expects the pthread_t of the thread
        // that will call aclrtProcessReport.
        uint64_t tid = static_cast<uint64_t>(pthread_self());
        promise_id->set_value(tid);

        // Signal that the callback thread has started.
        {
            std::lock_guard<std::mutex> lk(cb_start_mu_);
            cb_started_ = true;
        }
        cb_start_cv_.notify_one();

        // Loop: process VDEC callbacks.
        while (run_flag_.load()) {
            aclrtProcessReport(100);
        }
    });

    // Wait for the thread ID (pthread_t of the callback thread).
    cb_thread_id_ = future_id.get();

    // Wait for the thread to signal started.
    {
        std::unique_lock<std::mutex> lk(cb_start_mu_);
        cb_start_cv_.wait(lk, [this]() { return cb_started_; });
    }
}

// =====================================================================
// Static callback trampoline
// =====================================================================

void VdecEngine::vdecCallback(acldvppStreamDesc* input, acldvppPicDesc* output, void* user_data) {
    auto* self = static_cast<VdecEngine*>(user_data);
    self->handleCallback(input, output);
}

void VdecEngine::handleCallback(acldvppStreamDesc* input, acldvppPicDesc* output) {
    // A frame callback always carries an output pic desc; the EOS/control
    // callback passes a null one. Both pointers are guarded: dereferencing a
    // null desc here used to fault at channel flush/teardown.
    if (input == nullptr && output == nullptr) {
        return;
    }

    DecodedOutput out;
    if (output != nullptr) {
        void* pic_data = acldvppGetPicDescData(output);
        uint32_t pic_size = acldvppGetPicDescSize(output);
        int32_t ret_code = acldvppGetPicDescRetCode(output);

        if (ret_code == 0 && pic_data != nullptr && pic_size > 0) {
            // Copy to host (bit-exact path — avoids DVPP buffer reuse races).
            //
            // Use a dedicated stream (d2h_stream_) with aclrtMemcpyAsync +
            // aclrtSynchronizeStream to guarantee the copy completes before
            // the DVPP output buffer is freed.  The previous synchronous
            // aclrtMemcpy on the default stream could race with the VDEC
            // hardware reusing the buffer for the next frame, causing the
            // first row of each decoded frame to vary between repeated
            // decodes of the same input (L-2 non-determinism).
            //
            // The staging buffer is thread-local and grown on demand instead of
            // aclrtMallocHost/aclrtFreeHost per frame: pinning + unpinning host
            // memory on every frame serialised the single VDEC callback thread
            // and cost ~0.3 ms/frame at 1080p.
            //
            // Data path per frame is two copies: (1) D2H into the pinned staging
            // (aclrtMemcpyAsync on d2h_stream_, or aclrtMemcpy when the stream is
            // unavailable), (2) assign() — a plain memcpy with no zero-init pass —
            // from the staging into host_data. The staging exists because the
            // callback thread's pinned buffer is reused across frames; handing
            // its ownership to the consumer instead (shared_ptr + a custom
            // deleter returning it to a pool) would remove copy (2), but that
            // changes the DecodedOutput contract and is out of scope here.
            static thread_local PinnedHostStage stage;
            void* stage_ptr = stage.get(pic_size);
            if (stage_ptr == nullptr) {
                logWarn("VDEC aclrtMallocHost failed: " + std::to_string(pic_size) + " bytes, source=" + source());
            }
            if (stage_ptr != nullptr) {
                aclError cpy_ret;
                if (d2h_stream_ != nullptr) {
                    // Async copy on dedicated stream, then synchronise.
                    cpy_ret = aclrtMemcpyAsync(stage_ptr, pic_size, pic_data, pic_size, ACL_MEMCPY_DEVICE_TO_HOST,
                                               d2h_stream_);
                    if (cpy_ret == ACL_SUCCESS) {
                        aclrtSynchronizeStream(d2h_stream_);
                    }
                } else {
                    // Fallback: synchronous copy (no dedicated stream available).
                    cpy_ret = aclrtMemcpy(stage_ptr, pic_size, pic_data, pic_size, ACL_MEMCPY_DEVICE_TO_HOST);
                }
                if (cpy_ret == ACL_SUCCESS) {
                    const uint8_t* bytes = static_cast<const uint8_t*>(stage_ptr);
                    out.host_data.assign(bytes, bytes + pic_size);
                    out.valid = true;
                } else {
                    logWarn("VDEC D2H copy failed: ret=" + std::to_string(cpy_ret) +
                            ", channel_id=" + std::to_string(channel_id_) +
                            ", device_id=" + std::to_string(device_id_) + ", source=" + source());
                    out.valid = false;
                }
            }
        } else {
            logWarn("VDEC decode callback failed (ret_code=" + std::to_string(ret_code) +
                    ", channel_id=" + std::to_string(channel_id_) + ", device_id=" + std::to_string(device_id_) +
                    ", source=" + source() + ")");
            out.valid = false;
        }

        // Free the DVPP output buffer on both success and failure paths.
        if (pic_data != nullptr) acldvppFree(pic_data);
        acldvppDestroyPicDesc(output);
    }

    // Input stream desc: for a normal frame it owns the NAL buffer allocated by
    // sendFrameAsync with aclrtMalloc, so it must be freed with aclrtFree (NOT
    // acldvppFree). EOS descriptors are owned by the engine (kept in
    // eos_descs_ until teardown), and the descriptor itself is the only place
    // that reliably carries that flag: comparing against a single "current EOS"
    // pointer is not enough because a previous EOS may still have a callback in
    // flight after a new one was sent. Identifying EOS via acldvppGetStreamDescEos
    // keeps the callback from destroying a descriptor the engine still owns.
    if (input != nullptr && acldvppGetStreamDescEos(input) == 0) {
        void* in_data = acldvppGetStreamDescData(input);
        if (in_data != nullptr) {
            aclrtFree(in_data);
        }
        acldvppDestroyStreamDesc(input);
    }

    // Only a frame callback (output != nullptr) produces a result; the EOS
    // callback must not enqueue a bogus frame.
    if (output != nullptr) {
        {
            std::lock_guard<std::mutex> lk(out_mu_);
            out_queue_.push(std::move(out));
        }
        out_cv_.notify_one();
    }

    // Every callback — frame or EOS — retires exactly one in-flight descriptor
    // (sendFrameAsync/sendEos count one per successful aclvdecSendFrame), so
    // destroyChannel()'s drain covers the EOS callback as well before it
    // destroys the channel and releases the EOS descriptor.
    if (inflight_frames_.fetch_sub(1, std::memory_order_acq_rel) - 1 <= 0) {
        std::lock_guard<std::mutex> lk(drain_mu_);
        drain_cv_.notify_all();
    }
}

// =====================================================================
// Channel creation / reset / destroy
// =====================================================================

void VdecEngine::createChannel(int32_t en_type, int32_t width, int32_t height, int32_t out_format, int32_t colorspace,
                               int32_t color_range) {
    en_type_ = en_type;
    width_ = width;
    height_ = height;
    out_format_ = out_format;
    colorspace_ = colorspace;
    color_range_ = color_range;
    ws_ = alignUp(width, 16);
    hs_ = alignUp(height, 2);
    channel_ws_ = ws_;
    channel_hs_ = hs_;

    // Start callback thread once (reused across channels).
    if (!cb_thread_.joinable()) {
        startCallbackThread();
    }

    // Poll until channel is created (wait for hardware resources).
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    bool created = false;

    while (std::chrono::steady_clock::now() < deadline) {
        ch_desc_ = aclvdecCreateChannelDesc();
        if (ch_desc_ == nullptr) {
            throw std::runtime_error("aclvdecCreateChannelDesc failed");
        }
        aclvdecSetChannelDescChannelId(ch_desc_, channel_id_);
        aclvdecSetChannelDescThreadId(ch_desc_, cb_thread_id_);
        aclvdecSetChannelDescCallback(ch_desc_, &VdecEngine::vdecCallback);
        aclvdecSetChannelDescEnType(ch_desc_, static_cast<acldvppStreamFormat>(en_type));
        aclvdecSetChannelDescOutPicFormat(ch_desc_, static_cast<acldvppPixelFormat>(out_format));
        aclvdecSetChannelDescOutMode(ch_desc_, 0);

        aclError ret = aclvdecCreateChannel(ch_desc_);
        if (ret == ACL_SUCCESS) {
            created = true;
            break;
        }

        logWarn("vdec_create_channel failed (channel_id=" + std::to_string(channel_id_) +
                ", device_id=" + std::to_string(device_id_) + "): ret=" + std::to_string(ret) + ", waiting...");

        aclvdecDestroyChannelDesc(ch_desc_);
        ch_desc_ = nullptr;

        // Release channel_id + semaphore so other processes can proceed.
        if (auto_channel_) VdecChannelAlloc::releaseChannelId(device_id_, channel_id_);
        if (semaphore_acquired_) {
            VdecChannelAlloc::releaseSemaphore(device_id_);
            semaphore_acquired_ = false;
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(100));

        // Re-acquire.
        if (!VdecChannelAlloc::acquireConcurrencySlot(device_id_, 2.0)) {
            throw NPUResourceBusy("NPU device " + std::to_string(device_id_) + " busy on retry");
        }
        semaphore_acquired_ = true;
        if (auto_channel_) channel_id_ = VdecChannelAlloc::allocateChannelId(device_id_);
    }

    if (!created) {
        throw std::runtime_error("vdec_create_channel failed after 120s timeout");
    }

    frame_config_ = aclvdecCreateFrameConfig();
    if (frame_config_ == nullptr) {
        throw std::runtime_error("aclvdecCreateFrameConfig failed");
    }

    channel_created_ = true;
    // A wake-up left over from a previous video would short-circuit the first
    // getResult() of the next one; a fresh channel cannot have a pending one.
    {
        std::lock_guard<std::mutex> lk(out_mu_);
        wake_pending_ = false;
    }
    logInfo("VDEC channel created: channel_id=" + std::to_string(channel_id_) +
            ", device_id=" + std::to_string(device_id_) + ", en_type=" + std::to_string(en_type) + ", " +
            std::to_string(width) + "x" + std::to_string(height));
}

void VdecEngine::resetChannel(int32_t en_type, int32_t width, int32_t height, int32_t out_format, int32_t colorspace,
                              int32_t color_range) {
    if (!channel_created_) {
        createChannel(en_type, width, height, out_format, colorspace, color_range);
        return;
    }

    // Re-acquire concurrency slot if released.
    if (!semaphore_acquired_) {
        if (!VdecChannelAlloc::acquireConcurrencySlot(device_id_, 30.0)) {
            throw NPUResourceBusy("NPU device " + std::to_string(device_id_) + " busy on reset_channel");
        }
        semaphore_acquired_ = true;
    }

    int32_t new_ws = alignUp(width, 16);
    int32_t new_hs = alignUp(height, 2);

    // Recreate only if codec type changes or resolution exceeds buffer.
    bool needs_recreate = (en_type != en_type_) || (new_ws > channel_ws_) || (new_hs > channel_hs_);
    if (needs_recreate) {
        destroyChannel();
        // Channel buffer must cover both the configured max and the current
        // video, otherwise a video larger than the env limit would rebuild on
        // every resetChannel call (the condition would never converge).
        int32_t max_w = std::max(std::stoi(envOr("MOVA2_VDEC_MAX_CHANNEL_WIDTH", "1920")), width);
        int32_t max_h = std::max(std::stoi(envOr("MOVA2_VDEC_MAX_CHANNEL_HEIGHT", "1920")), height);
        createChannel(en_type, max_w, max_h, out_format, colorspace, color_range);
        // createChannel set channel_ws_/channel_hs_ to the aligned max; only the
        // per-video dimensions are overridden here.
        width_ = width;
        height_ = height;
        ws_ = new_ws;
        hs_ = new_hs;
        return;
    }

    aclrtSetCurrentContext(ctx_);

    // Drain leftover frames.
    {
        std::lock_guard<std::mutex> lk(out_mu_);
        std::queue<DecodedOutput> empty;
        std::swap(out_queue_, empty);
        wake_pending_ = false;
    }

    // Update per-video params.
    en_type_ = en_type;
    width_ = width;
    height_ = height;
    ws_ = new_ws;
    hs_ = new_hs;
    out_format_ = out_format;
    colorspace_ = colorspace;
    color_range_ = color_range;
}

void VdecEngine::destroyChannel() {
    if (!channel_created_) return;
    channel_created_ = false;

    logInfo("destroy_channel: channel_id=" + std::to_string(channel_id_) + ", device_id=" + std::to_string(device_id_) +
            ", source=" + source());

    if (ctx_) aclrtSetCurrentContext(ctx_);

    try {
        sendEos();
    } catch (...) {
    }

    // Wait for in-flight frame callbacks (including the EOS flush) to be
    // delivered before tearing the channel down; otherwise a late callback runs
    // against a destroyed channel/descriptors (use-after-free). Bounded wait.
    {
        std::unique_lock<std::mutex> lk(drain_mu_);
        if (!drain_cv_.wait_for(lk, std::chrono::milliseconds(5000),
                                [this]() { return inflight_frames_.load() <= 0; })) {
            logWarn("destroy_channel: drain timeout, inflight=" + std::to_string(inflight_frames_.load()));
        }
    }

    if (ch_desc_ != nullptr) {
        aclError ret = aclvdecDestroyChannel(ch_desc_);
        if (ret != ACL_SUCCESS) {
            logWarn("vdec_destroy_channel failed: ret=" + std::to_string(ret));
        }
        // aclvdecCreateChannelDesc/aclvdecDestroyChannelDesc are a pair; the
        // descriptor must be released here too, not just the channel.
        aclvdecDestroyChannelDesc(ch_desc_);
        ch_desc_ = nullptr;
    }
    if (frame_config_) {
        aclvdecDestroyFrameConfig(frame_config_);
        frame_config_ = nullptr;
    }

    // The channel is gone, so VDEC no longer references the EOS descriptors that
    // sendEos kept alive. If the drain above timed out, a late callback may still
    // be running: leave the descriptors to close(), which joins the callback
    // thread before releasing them.
    if (inflight_frames_.load(std::memory_order_acquire) <= 0) {
        releaseEosDescs();
    }
}

// =====================================================================
// Send frame / EOS
// =====================================================================

void VdecEngine::sendFrameAsync(const uint8_t* nal_bytes, size_t nal_size, int32_t max_retries) {
    // At least one attempt must be made; fall back to the constructor default.
    if (max_retries <= 0) {
        max_retries = (max_create_retries_ > 0) ? max_create_retries_ : 1;
    }

    // Bind this thread to the engine context before any ACL call (the caller
    // thread may differ from the one that created the channel).
    aclError ctx_ret = aclrtSetCurrentContext(ctx_);
    if (ctx_ret != ACL_SUCCESS) {
        throw std::runtime_error("aclrtSetCurrentContext failed: ret=" + std::to_string(ctx_ret));
    }

    uint32_t out_pic_size = static_cast<uint32_t>(ws_) * hs_ * 3 / 2;
    int64_t needed = static_cast<int64_t>(nal_size) + out_pic_size;

    if (!VdecChannelAlloc::checkHbmAvailable(device_id_, needed)) {
        throw NPUHBMExhausted("HBM insufficient for VDEC: needed=" + std::to_string(needed / (1024 * 1024)) + " MB");
    }

    // Copy NAL to device.
    void* host_ptr = nullptr;
    aclError ret = aclrtMallocHost(&host_ptr, nal_size);
    if (ret != ACL_SUCCESS || !host_ptr) {
        throw std::runtime_error("aclrtMallocHost failed: ret=" + std::to_string(ret));
    }
    std::memcpy(host_ptr, nal_bytes, nal_size);

    void* dev_ptr = nullptr;
    ret = aclrtMalloc(&dev_ptr, nal_size, ACL_MEM_MALLOC_NORMAL_ONLY);
    if (ret != ACL_SUCCESS || !dev_ptr) {
        aclrtFreeHost(host_ptr);
        throw std::runtime_error("aclrtMalloc failed: ret=" + std::to_string(ret));
    }
    ret = aclrtMemcpy(dev_ptr, nal_size, host_ptr, nal_size, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtFreeHost(host_ptr);
    if (ret != ACL_SUCCESS) {
        aclrtFree(dev_ptr);
        throw std::runtime_error("aclrtMemcpy(H2D) failed: ret=" + std::to_string(ret));
    }

    // Create stream desc.
    acldvppStreamDesc* stream_desc = acldvppCreateStreamDesc();
    if (stream_desc == nullptr) {
        aclrtFree(dev_ptr);
        throw std::runtime_error("acldvppCreateStreamDesc failed");
    }
    acldvppSetStreamDescData(stream_desc, dev_ptr);
    acldvppSetStreamDescSize(stream_desc, nal_size);

    // Allocate output buffer.
    void* out_buf = nullptr;
    ret = acldvppMalloc(&out_buf, out_pic_size);
    if (ret != ACL_SUCCESS || !out_buf) {
        logError("acldvppMalloc failed: ret=" + std::to_string(ret));
        aclrtFree(dev_ptr);
        acldvppDestroyStreamDesc(stream_desc);
        throw std::runtime_error("acldvppMalloc failed: ret=" + std::to_string(ret));
    }

    // Create output pic desc.
    acldvppPicDesc* pic_desc = acldvppCreatePicDesc();
    if (pic_desc == nullptr) {
        aclrtFree(dev_ptr);
        acldvppDestroyStreamDesc(stream_desc);
        acldvppFree(out_buf);
        throw std::runtime_error("acldvppCreatePicDesc failed");
    }
    acldvppSetPicDescData(pic_desc, out_buf);
    acldvppSetPicDescSize(pic_desc, out_pic_size);
    acldvppSetPicDescFormat(pic_desc, static_cast<acldvppPixelFormat>(out_format_));
    acldvppSetPicDescWidth(pic_desc, width_);
    acldvppSetPicDescHeight(pic_desc, height_);
    acldvppSetPicDescWidthStride(pic_desc, ws_);
    acldvppSetPicDescHeightStride(pic_desc, hs_);

    // Send with retries.
    aclError last_ret = 0;
    for (int32_t retry = 0; retry < max_retries; ++retry) {
        ret = aclvdecSendFrame(ch_desc_, stream_desc, pic_desc, frame_config_, this);
        if (ret == ACL_SUCCESS) {
            // Count the frame as in flight until its callback is delivered, so
            // destroyChannel() can wait for the callback thread to drain.
            inflight_frames_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        last_ret = ret;
        logWarn("vdec_send_frame retry " + std::to_string(retry + 1) + "/" + std::to_string(max_retries) +
                " failed: ret=" + std::to_string(ret) + ", source=" + source());
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }

    // Cleanup on failure.
    acldvppDestroyStreamDesc(stream_desc);
    acldvppDestroyPicDesc(pic_desc);
    aclrtFree(dev_ptr);
    acldvppFree(out_buf);

    throw std::runtime_error("vdec_send_frame failed after " + std::to_string(max_retries) +
                             " retries: ret=" + std::to_string(last_ret));
}

void VdecEngine::sendEos() {
    // The EOS descriptor must stay alive while the channel may still reference
    // it: destroying it right after the async aclvdecSendFrame was a
    // use-after-free. Every EOS descriptor is appended to eos_descs_ before the
    // send (the callback can fire as soon as, or even before, aclvdecSendFrame
    // returns) and is released in destroyChannel()/close() once no callback can
    // reference it any more. In particular, a second sendEos() must not free the
    // previous descriptor: its callback may still be in flight, and would then
    // operate on freed memory.
    acldvppStreamDesc* eos_stream = acldvppCreateStreamDesc();
    if (eos_stream == nullptr) {
        throw std::runtime_error("acldvppCreateStreamDesc failed");
    }
    acldvppSetStreamDescEos(eos_stream, 1);

    {
        std::lock_guard<std::mutex> lk(eos_mu_);
        eos_descs_.push_back(eos_stream);
    }

    // Count EOS like a frame so destroyChannel()'s drain also waits for the EOS
    // callback, which is the last user of the descriptor.
    inflight_frames_.fetch_add(1, std::memory_order_relaxed);

    aclError ret = aclvdecSendFrame(ch_desc_, eos_stream, nullptr, frame_config_, this);
    if (ret != ACL_SUCCESS) {
        logWarn("vdec_send_eos failed: ret=" + std::to_string(ret));
        // A rejected send is documented not to deliver a callback, but the
        // descriptor is deliberately kept in eos_descs_ instead of being freed
        // here: if the frame was in fact queued, freeing it now would race the
        // callback. It is reclaimed together with the other EOS descriptors at
        // teardown. Undo the in-flight count.
        if (inflight_frames_.fetch_sub(1, std::memory_order_acq_rel) - 1 <= 0) {
            std::lock_guard<std::mutex> lk(drain_mu_);
            drain_cv_.notify_all();
        }
    }
}

void VdecEngine::releaseEosDescs() {
    std::vector<acldvppStreamDesc*> eos_descs;
    {
        std::lock_guard<std::mutex> lk(eos_mu_);
        eos_descs.swap(eos_descs_);
    }
    for (acldvppStreamDesc* desc : eos_descs) {
        if (desc != nullptr) {
            acldvppDestroyStreamDesc(desc);
        }
    }
}

// =====================================================================
// Get result / output queue
// =====================================================================

DecodedOutput VdecEngine::getResult(int32_t timeout_ms) {
    std::unique_lock<std::mutex> lk(out_mu_);
    auto ready = [this]() { return !out_queue_.empty() || wake_pending_; };
    if (out_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), ready)) {
        if (!out_queue_.empty()) {
            DecodedOutput out = std::move(out_queue_.front());
            out_queue_.pop();
            return out;
        }
        // Consume the wake-up instead of leaving it set, otherwise every later
        // call would return immediately and the consumer would spin. The caller
        // re-checks its own termination condition and calls getResult() again if
        // it is still waiting.
        wake_pending_ = false;
    }
    DecodedOutput timeout;
    timeout.valid = false;
    return timeout;
}

void VdecEngine::wakeResultWaiter() {
    {
        std::lock_guard<std::mutex> lk(out_mu_);
        wake_pending_ = true;
    }
    out_cv_.notify_all();
}

// =====================================================================
// Cleanup
// =====================================================================

void VdecEngine::releaseConcurrencySlot() {
    if (semaphore_acquired_) {
        VdecChannelAlloc::releaseSemaphore(device_id_);
        semaphore_acquired_ = false;
    }
}

void VdecEngine::close() {
    if (!initialized_) return;
    initialized_ = false;

    destroyChannel();

    run_flag_ = false;
    if (cb_thread_.joinable()) {
        cb_thread_.join();
    }

    // No callback can arrive now; release every EOS descriptor retained by
    // sendEos() (destroyChannel already released them on the normal path, this
    // covers the drain-timeout / early-return / failure paths).
    releaseEosDescs();

    // Destroy the dedicated D2H stream.
    if (d2h_stream_ != nullptr) {
        aclrtDestroyStream(d2h_stream_);
        d2h_stream_ = nullptr;
    }

    if (semaphore_acquired_) {
        VdecChannelAlloc::releaseSemaphore(device_id_);
        semaphore_acquired_ = false;
    }

    // Release the auto-allocated channel id (finite 0~15 cross-process
    // resource); otherwise every engine lifecycle leaks one channel number.
    if (auto_channel_ && channel_id_ >= 0) {
        VdecChannelAlloc::releaseChannelId(device_id_, channel_id_);
        channel_id_ = -1;
    }
}

// =====================================================================
// EnginePool (thread-local engine reuse)
// =====================================================================

thread_local std::shared_ptr<VdecEngine> EnginePool::tls_engine_;

EnginePool& EnginePool::instance() {
    static EnginePool pool;
    return pool;
}

std::shared_ptr<VdecEngine> EnginePool::get(int32_t device_id) {
    if (tls_engine_ && tls_engine_->channelCreated() && tls_engine_->deviceId() == device_id) {
        return tls_engine_;
    }
    // A cached engine bound to a different device must not be reused.
    if (tls_engine_) {
        try {
            tls_engine_->close();
        } catch (...) {
        }
        tls_engine_.reset();
    }
    try {
        tls_engine_ = std::make_shared<VdecEngine>(device_id);
        return tls_engine_;
    } catch (const NPUResourceBusy&) {
        return nullptr;
    }
}

void EnginePool::store(std::shared_ptr<VdecEngine> engine) {
    // Pooled (idle) engines must not hold a global concurrency slot; the slot
    // is re-acquired by resetChannel() when the engine is reused.
    if (engine) {
        engine->releaseConcurrencySlot();
    }
    tls_engine_ = engine;
}

void EnginePool::clear() {
    if (tls_engine_) {
        try {
            tls_engine_->destroyChannel();
        } catch (...) {
        }
    }
    tls_engine_.reset();
}

}  // namespace vdec
}  // namespace Acc
