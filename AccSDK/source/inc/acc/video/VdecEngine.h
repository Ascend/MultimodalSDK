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
 * Description: VDEC hardware decode engine using CANN aclvdec C API.
 *              The callback thread is a native std::thread looping
 *              aclrtProcessReport (no GIL, no Python thread constraint).
 *              The engine owns a callback thread, a VDEC channel
 *              (aclvdecChannelDesc), and a thread-safe output queue.
 *              Cross-process channel-id allocation + concurrency semaphore
 *              are handled by VdecChannelAlloc (see VdecChannelAlloc.h).
 * Author: ACC SDK
 * Create: 2026
 * History: NA
 */
#ifndef ACC_VDEC_ENGINE_H
#define ACC_VDEC_ENGINE_H

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "acc/video/VdecConstants.h"
#include "acc/video/VdecTypes.h"

// Forward declarations for CANN types.
struct aclvdecChannelDesc;
struct acldvppStreamDesc;
struct acldvppPicDesc;
struct aclvdecFrameConfig;
using aclrtStream = void*;

namespace Acc {
namespace vdec {

/// VDEC hardware decode engine.
class VdecEngine {
public:
    /// Construct and acquire NPU concurrency slot.
    /// @param device_id  NPU device id (logical, mapped by ASCEND_RT_VISIBLE_DEVICES).
    /// @param channel_id VDEC channel id; -1 = auto-allocate via file lock.
    /// @throws NPUResourceBusy if device slots are full.
    explicit VdecEngine(int32_t device_id = 0, int32_t channel_id = -1, int32_t max_retries = 3);

    /// Destructor: calls close().
    ~VdecEngine();

    VdecEngine(const VdecEngine&) = delete;
    VdecEngine& operator=(const VdecEngine&) = delete;
    VdecEngine(VdecEngine&&) = delete;
    VdecEngine& operator=(VdecEngine&&) = delete;

    /// Create (or recreate) the VDEC channel at a fixed max resolution.
    /// Subsequent videos with smaller resolution reuse the channel buffer
    /// (VDEC writes to top-left, remainder is padding).
    void createChannel(int32_t en_type, int32_t width, int32_t height, int32_t out_format = FORMAT_YUV_SEMIPLANAR_420,
                       int32_t colorspace = CS_BT709, int32_t color_range = CR_MPEG);

    /// Reset channel for a new video without destroy/create (fast path).
    /// Falls back to destroy+create only if codec type changes or new
    /// resolution exceeds the channel buffer.
    void resetChannel(int32_t en_type, int32_t width, int32_t height, int32_t out_format = FORMAT_YUV_SEMIPLANAR_420,
                      int32_t colorspace = CS_BT709, int32_t color_range = CR_MPEG);

    /// Destroy the VDEC channel but keep the callback thread alive for reuse.
    void destroyChannel();

    /// Send one NAL packet (Annex-B) to VDEC for async decode.
    /// @throws NPUHBMExhausted, std::runtime_error on failure.
    void sendFrameAsync(const uint8_t* nal_bytes, size_t nal_size, int32_t max_retries = 3);

    /// Send end-of-stream marker. VDEC flushes remaining reordered frames.
    void sendEos();

    /// Pop one decoded output from the queue (blocking with timeout).
    /// @param timeout_ms  Max wait in milliseconds.
    /// @return DecodedOutput; .valid==false on timeout or decode error.
    DecodedOutput getResult(int32_t timeout_ms = 30000);

    /// Wake a thread blocked in getResult() without enqueuing a result.
    /// Lets the consumer re-evaluate its own termination condition (e.g. "all
    /// sent frames consumed and the stream is closed") immediately instead of
    /// blocking until the per-frame timeout expires. Does not affect ordering:
    /// a queued output is still returned before the wake-up is observed.
    void wakeResultWaiter();

    /// Release the concurrency semaphore slot (keep channel alive for TLS reuse).
    void releaseConcurrencySlot();

    /// Full cleanup: destroy channel, stop callback thread, release semaphore.
    void close();

    // ---- Accessors ----
    bool channelCreated() const { return channel_created_; }
    int32_t deviceId() const { return device_id_; }
    void setSource(const std::string& s) {
        std::lock_guard<std::mutex> lk(src_mu_);
        source_ = s;
    }

private:
    // ---- ACL resources ----
    void* ctx_ = nullptr;               ///< aclrtContext
    aclrtStream d2h_stream_ = nullptr;  ///< dedicated stream for D2H copy (ensures deterministic ordering)
    aclvdecChannelDesc* ch_desc_ = nullptr;
    aclvdecFrameConfig* frame_config_ = nullptr;
    /// Every EOS descriptor sent to VDEC. They are owned by the engine and
    /// released only once no callback can reference them any more (channel
    /// teardown with the in-flight count at zero, or close() after the callback
    /// thread has been joined). A second sendEos() must NOT free the previous
    /// descriptor: its callback may still be in flight.
    std::mutex eos_mu_;
    std::vector<acldvppStreamDesc*> eos_descs_;
    bool channel_created_ = false;
    bool initialized_ = false;

    // ---- Callback thread ----
    std::thread cb_thread_;
    std::atomic<bool> run_flag_{true};
    uint64_t cb_thread_id_ = 0;
    std::mutex cb_start_mu_;
    std::condition_variable cb_start_cv_;
    bool cb_started_ = false;

    // ---- In-flight frame accounting (sent but callback not yet delivered) ----
    std::atomic<int> inflight_frames_{0};
    std::mutex drain_mu_;
    std::condition_variable drain_cv_;

    // ---- Output queue (thread-safe) ----
    std::mutex out_mu_;
    std::condition_variable out_cv_;
    std::queue<DecodedOutput> out_queue_;
    bool wake_pending_ = false;  ///< set by wakeResultWaiter(), consumed by getResult()

    // ---- Decode parameters ----
    int32_t device_id_ = 0;
    int32_t channel_id_ = -1;
    bool auto_channel_ = true;
    int32_t en_type_ = 0;
    int32_t width_ = 0;
    int32_t height_ = 0;
    int32_t ws_ = 0;          ///< per-video width stride
    int32_t hs_ = 0;          ///< per-video height stride
    int32_t channel_ws_ = 0;  ///< channel-level (max) width stride
    int32_t channel_hs_ = 0;  ///< channel-level (max) height stride
    int32_t out_format_ = FORMAT_YUV_SEMIPLANAR_420;
    int32_t colorspace_ = CS_BT709;
    int32_t color_range_ = CR_MPEG;
    int32_t max_create_retries_ = 3;
    std::string source_;
    mutable std::mutex src_mu_;  ///< guards source_ (set from caller, read in callbacks)

    // ---- Concurrency management ----
    bool semaphore_acquired_ = false;

    void initAcl();
    void startCallbackThread();
    static void vdecCallback(acldvppStreamDesc* input, acldvppPicDesc* output, void* user_data);
    void handleCallback(acldvppStreamDesc* input, acldvppPicDesc* output);
    void cleanupResources();
    /// Destroy all EOS descriptors retained by sendEos(). Must only be called
    /// when no callback can still reference them.
    void releaseEosDescs();
    std::string source() const {
        std::lock_guard<std::mutex> lk(src_mu_);
        return source_;
    }
};

/// Thread-local engine pool. Each decode thread keeps its own VdecEngine,
/// reused across videos.
class EnginePool {
public:
    static EnginePool& instance();
    /// Get or create a thread-local engine for the given device.
    /// Returns nullptr if NPU is busy (caller falls back to CPU).
    std::shared_ptr<VdecEngine> get(int32_t device_id);
    /// Store an engine back to the pool for reuse (releases semaphore slot).
    void store(std::shared_ptr<VdecEngine> engine);
    /// Clear the thread-local engine (broken engine).
    void clear();

private:
    static thread_local std::shared_ptr<VdecEngine> tls_engine_;
};

}  // namespace vdec
}  // namespace Acc

#endif  // ACC_VDEC_ENGINE_H
