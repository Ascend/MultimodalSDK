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
 * Description: Cross-process VDEC resource management — channel-id
 *              allocation (file locks), concurrency semaphore, and HBM
 *              availability check.  All methods are static and
 *              process-safe via flock-based mutual exclusion.
 * Author: ACC SDK
 * Create: 2026
 * History: NA
 */
#ifndef ACC_VDEC_CHANNEL_ALLOC_H
#define ACC_VDEC_CHANNEL_ALLOC_H

#include <cstdint>
#include <string>

#include "acc/video/VdecTypes.h"

namespace Acc {
namespace vdec {

/// Cross-process VDEC resource allocation (channel IDs + concurrency slots).
/// State and lock files live in a per-user private directory (0700) and are
/// protected by flock for mutual exclusion across processes.
///
/// Ownership: a channel/slot is owned by the pid (and process start time) that
/// allocated it and must be released by that same process.  A child created by
/// fork() does not own its parent's records; the parent must release before
/// forking, or each child must allocate its own resources after fork.
///
/// Device-key consistency: when ACL is initialized the key is the resolved
/// physical device id, so processes agree even if some set
/// ASCEND_RT_VISIBLE_DEVICES and others do not.  If ACL cannot resolve the
/// device, the raw ASCEND_*_VISIBLE_DEVICES token is used and all participating
/// processes must use the same visible-device form.
class VdecChannelAlloc {
public:
    /// Resolve a physical device key from ASCEND_RT_VISIBLE_DEVICES (range
    /// notation such as "0-7" is expanded before indexing) or, when no
    /// visible-device list is set, from the ACL physical device id.  Returns an
    /// empty string if the physical device cannot be determined; never falls
    /// back to the logical id, to avoid mixing key namespaces.
    static std::string physicalDeviceKey(int32_t device_id);

    /// Allocate a free VDEC channel ID (0~15) via cross-process file lock.
    /// @throws NPUResourceBusy on timeout or when the state cannot be persisted.
    static int32_t allocateChannelId(int32_t device_id, double timeout_s = 120.0);

    /// Release a previously allocated channel ID.
    static void releaseChannelId(int32_t device_id, int32_t channel_id);

    /// Acquire a concurrency slot (file-based semaphore, default 8 slots).
    /// Each successful call accounts for one slot; matching calls to
    /// releaseSemaphore() release exactly one of them.
    /// @return true on success, false on timeout or state error.
    static bool acquireConcurrencySlot(int32_t device_id, double timeout_s = 30.0);

    /// Release one concurrency slot held by this process.
    static void releaseSemaphore(int32_t device_id);

    /// Check that sufficient HBM is available on the given device.
    /// @return false if the device query fails or available HBM is below the
    ///         larger of needed_bytes and MOVA2_VDEC_HBM_RESERVE_MB.
    static bool checkHbmAvailable(int32_t device_id, int64_t needed_bytes);

    /// Get the max concurrent decode slots (env MOVA2_VDEC_MAX_CONCURRENT, default 8).
    static int32_t getMaxConcurrent();
};

}  // namespace vdec
}  // namespace Acc

#endif  // ACC_VDEC_CHANNEL_ALLOC_H
