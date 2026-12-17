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
 * Description: Cross-process VDEC resource management implementation.
 *              Channel-id allocation and concurrency semaphore use file
 *              locks under a per-user private directory for cross-process
 *              mutual exclusion.  State files are replaced atomically and
 *              lock fds are released on every path (RAII).
 * Author: ACC SDK
 * Create: 2026
 * History: NA
 */
#include "acc/video/VdecChannelAlloc.h"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "acc/utils/LogImpl.h"

// VdecTypes.h comes from the VDEC infrastructure change; fall back when absent.
#if defined(__has_include)
#if __has_include("acc/video/VdecTypes.h")
#include "acc/video/VdecTypes.h"
#define ACC_VDEC_HAS_TYPES_H 1
#endif
#endif
#ifndef ACC_VDEC_HAS_TYPES_H
namespace Acc {
namespace vdec {
using NPUResourceBusy = std::runtime_error;
constexpr int32_t MAX_CHANNEL_ID = 16;
constexpr int32_t DEFAULT_MAX_CONCURRENT = 8;
constexpr int64_t DEFAULT_HBM_RESERVE_MB = 512;
}  // namespace vdec
}  // namespace Acc
#endif

// CANN headers — needed for checkHbmAvailable (aclrtGetMemInfo).
#define ENABLE_DVPP_INTERFACE
#include "acl/acl.h"

// Compatibility: aclrtGetPhyDevIdByLogicDevId is missing from older CANN
// headers. Declare it weak (if the header already declares it, this adds the
// weak attribute) so such toolchains still compile; physicalDeviceKey() checks
// the symbol for null and falls back to the visible-device token when the
// runtime library does not export it either.
#if defined(__GNUC__)
extern "C" aclError aclrtGetPhyDevIdByLogicDevId(const int32_t logicDevId, int32_t* const phyDevId)
    __attribute__((weak));
#endif

namespace Acc {
namespace vdec {

namespace {

constexpr int64_t MIN_LOCK_BACKOFF_MS = 10;
constexpr int64_t MAX_LOCK_BACKOFF_MS = 500;
constexpr int32_t MAX_CONCURRENT_LIMIT = 4096;
constexpr int64_t MAX_HBM_RESERVE_MB = 1024 * 1024;

void logWarn(const std::string& msg) { LogWarn << msg; }

bool parseLong(const std::string& str, long& out) {
    if (str.empty()) return false;
    errno = 0;
    char* end = nullptr;
    long value = std::strtol(str.c_str(), &end, 10);
    if (errno == ERANGE || end == str.c_str() || *end != '\0') return false;
    out = value;
    return true;
}

bool parseInt32(const std::string& str, int32_t& out) {
    long value = 0;
    if (!parseLong(str, value)) return false;
    if (value < std::numeric_limits<int32_t>::min() || value > std::numeric_limits<int32_t>::max()) return false;
    out = static_cast<int32_t>(value);
    return true;
}

bool parseUInt64(const std::string& str, uint64_t& out) {
    if (str.empty() || str[0] == '-') return false;
    errno = 0;
    char* end = nullptr;
    unsigned long long value = std::strtoull(str.c_str(), &end, 10);
    if (errno == ERANGE || end == str.c_str() || *end != '\0') return false;
    out = static_cast<uint64_t>(value);
    return true;
}

std::string trimLine(std::string line) {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t')) {
        line.pop_back();
    }
    return line;
}

// Keep only filename-safe characters from externally supplied device tokens.
std::string sanitizeKeyToken(const std::string& token) {
    constexpr size_t MAX_KEY_TOKEN_LEN = 64;
    std::string result;
    for (char c : token) {
        unsigned char uc = static_cast<unsigned char>(c);
        if (std::isalnum(uc) || c == '-' || c == '_' || c == '.') {
            result.push_back(c);
        }
        if (result.size() >= MAX_KEY_TOKEN_LEN) break;
    }
    return result;
}

// Expand "0-7" and "0,1,2" style lists into one entry per device.  Only comma
// and whitespace separate entries: ':' is part of PCIe BDF device ids such as
// "0000:81:00.0" and must be preserved, not treated as a separator.
std::vector<std::string> expandVisibleDevices(const std::string& raw) {
    std::vector<std::string> tokens;
    std::string token;
    auto flushToken = [&]() {
        if (!token.empty()) {
            tokens.push_back(token);
            token.clear();
        }
    };
    for (char c : raw) {
        if (c == ',' || std::isspace(static_cast<unsigned char>(c))) {
            flushToken();
        } else {
            token += c;
        }
    }
    flushToken();
    auto allDigits = [](const std::string& value) {
        return !value.empty() &&
               std::all_of(value.begin(), value.end(), [](unsigned char ch) { return std::isdigit(ch) != 0; });
    };
    std::vector<std::string> parts;
    for (const auto& part : tokens) {
        auto dash = part.find('-');
        if (dash != std::string::npos && dash > 0 && dash + 1 < part.size()) {
            const std::string lhs = part.substr(0, dash);
            const std::string rhs = part.substr(dash + 1);
            long start = 0;
            long end = 0;
            if (allDigits(lhs) && allDigits(rhs) && parseLong(lhs, start) && parseLong(rhs, end) && start >= 0 &&
                end >= start && end - start <= MAX_CONCURRENT_LIMIT) {
                for (long id = start; id <= end; ++id) parts.push_back(std::to_string(id));
                continue;
            }
        }
        parts.push_back(part);
    }
    return parts;
}

struct LockDirInfo {
    bool ok = false;
    std::string path;
};

LockDirInfo buildLockDirInfo() {
    LockDirInfo result;
    // Prefer the per-user runtime dir provided by systemd/logind
    // (/run/user/<uid>): it is stable across login environments for the same
    // uid, unlike XDG_RUNTIME_DIR/TMPDIR which may differ between a shell and a
    // user service and would silently split the flock/state namespace.
    std::string base;
    const std::string run_user = "/run/user/" + std::to_string(static_cast<long>(geteuid()));
    struct stat run_st {};
    if (lstat(run_user.c_str(), &run_st) == 0 && S_ISDIR(run_st.st_mode) && run_st.st_uid == geteuid()) {
        base = run_user;
    } else {
        const char* runtime_dir = getenv("XDG_RUNTIME_DIR");
        const char* tmp_dir = getenv("TMPDIR");
        if (runtime_dir != nullptr && *runtime_dir != '\0') {
            base = runtime_dir;
        } else if (tmp_dir != nullptr && *tmp_dir != '\0') {
            base = tmp_dir;
        } else {
            base = "/tmp";
        }
    }
    if (!base.empty() && base.back() == '/') base.pop_back();
    std::string dir = base + "/multimodal-vdec-" + std::to_string(static_cast<long>(geteuid()));
    if (mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) {
        logWarn("Cannot create VDEC state dir " + dir + ": " + std::strerror(errno));
        return result;
    }
    struct stat st {};
    if (lstat(dir.c_str(), &st) != 0) {
        logWarn("Cannot stat VDEC state dir " + dir + ": " + std::strerror(errno));
        return result;
    }
    if (!S_ISDIR(st.st_mode) || st.st_uid != geteuid()) {
        logWarn("Refusing to use VDEC state dir " + dir + ": not a directory owned by current user");
        return result;
    }
    if ((st.st_mode & 0777) != 0700 && chmod(dir.c_str(), 0700) != 0) {
        logWarn("Cannot chmod VDEC state dir " + dir + ": " + std::strerror(errno));
        return result;
    }
    result.ok = true;
    result.path = dir;
    return result;
}

LockDirInfo lockDirInfo() {
    // Cache only a successful resolution.  A transient failure (e.g. the dir
    // could not be created yet) is retried on the next call instead of being
    // cached as ok=false for the whole process lifetime.
    static std::mutex mutex;
    static LockDirInfo cached;
    std::lock_guard<std::mutex> guard(mutex);
    if (!cached.ok) {
        cached = buildLockDirInfo();
    }
    return cached;
}

std::string statePath(const char* prefix, int32_t device_id) {
    LockDirInfo info = lockDirInfo();
    if (!info.ok) return std::string();
    std::string key = VdecChannelAlloc::physicalDeviceKey(device_id);
    if (key.empty()) return std::string();
    return info.path + "/" + prefix + "_" + key;
}

uint64_t readPidStartTime(int32_t pid) {
    if (pid <= 0) return 0;
    std::ifstream stat_file("/proc/" + std::to_string(pid) + "/stat");
    std::string line;
    if (!std::getline(stat_file, line)) return 0;
    // Field 2 (comm) may contain spaces/parentheses, so parse after the last ')'.
    auto rparen = line.rfind(')');
    if (rparen == std::string::npos) return 0;
    std::istringstream rest(line.substr(rparen + 1));
    std::string token;
    int field = 2;
    while (rest >> token) {
        ++field;
        if (field == 22) {  // starttime
            uint64_t value = 0;
            return parseUInt64(token, value) ? value : 0;
        }
    }
    return 0;
}

uint64_t currentStartTime() {
    // Do not cache across fork(): a child inherits the parent's start time but
    // has a different pid.  Cache pid + start time together and refresh
    // whenever getpid() changes so the state file always records this
    // process's own identity.
    // thread_local avoids a data race on the cache when several threads call
    // the resource APIs concurrently; each thread caches this process's id.
    static thread_local int32_t cached_pid = 0;
    static thread_local uint64_t cached_start = 0;
    const int32_t pid = static_cast<int32_t>(getpid());
    if (pid != cached_pid) {
        cached_start = readPidStartTime(pid);
        cached_pid = pid;
    }
    return cached_start;
}

bool isProcessAlive(int32_t pid, uint64_t start_time) {
    if (pid <= 0) return false;
    if (access(("/proc/" + std::to_string(pid)).c_str(), F_OK) != 0) return false;
    uint64_t actual = readPidStartTime(pid);
    if (actual == 0 || start_time == 0) return true;  // unknown start time: fall back to pid
    return actual == start_time;
}

int openLockFile(const std::string& path) {
    if (path.empty()) return -1;
    int fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return -1;
    struct stat st {};
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != geteuid()) {
        ::close(fd);
        return -1;
    }
    return fd;
}

class ScopedFileLock {
public:
    explicit ScopedFileLock(int fd) : fd_(fd) {}
    ~ScopedFileLock() {
        unlock();
        if (fd_ >= 0) ::close(fd_);
    }
    ScopedFileLock(const ScopedFileLock&) = delete;
    ScopedFileLock& operator=(const ScopedFileLock&) = delete;
    ScopedFileLock(ScopedFileLock&&) = delete;
    ScopedFileLock& operator=(ScopedFileLock&&) = delete;
    bool tryLock() {
        if (fd_ < 0) return false;
        int ret = 0;
        do {
            ret = flock(fd_, LOCK_EX | LOCK_NB);
        } while (ret != 0 && errno == EINTR);
        if (ret == 0) {
            locked_ = true;
            return true;
        }
        return false;
    }
    // Bounded blocking lock: never block a release path indefinitely.  Polls
    // non-blocking flock with exponential backoff until the deadline.
    bool lockBlocking(int64_t timeout_ms = 2000) {
        if (fd_ < 0) return false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        int64_t backoff = MIN_LOCK_BACKOFF_MS;
        while (true) {
            if (tryLock()) return true;
            if (std::chrono::steady_clock::now() >= deadline) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(backoff));
            backoff = std::min(backoff * 2, MAX_LOCK_BACKOFF_MS);
        }
    }
    void unlock() {
        if (fd_ >= 0 && locked_) {
            int ret = 0;
            do {
                ret = flock(fd_, LOCK_UN);
            } while (ret != 0 && errno == EINTR);
            locked_ = false;
        }
    }

private:
    int fd_;
    bool locked_ = false;
};

bool readStateFile(const std::string& path, std::string& out) {
    out.clear();
    if (path.empty()) return false;
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) {
        if (errno == ENOENT) return true;  // no state yet
        return false;
    }
    struct stat st {};
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != geteuid()) {
        ::close(fd);
        return false;
    }
    char buffer[4096];
    while (true) {
        ssize_t n = ::read(fd, buffer, sizeof(buffer));
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            return false;
        }
        if (n == 0) break;
        out.append(buffer, static_cast<size_t>(n));
    }
    ::close(fd);
    return true;
}

bool writeStateFile(const std::string& path, const std::string& content) {
    if (path.empty()) return false;
    std::string tmpl = path + ".tmp.XXXXXX";
    std::vector<char> name(tmpl.begin(), tmpl.end());
    name.push_back('\0');
    int fd = mkstemp(name.data());
    if (fd < 0) return false;
    std::string tmp_path(name.data());
    bool ok = (fcntl(fd, F_SETFD, FD_CLOEXEC) == 0);
    if (ok) ok = (fchmod(fd, 0600) == 0);
    size_t written = 0;
    while (ok && written < content.size()) {
        ssize_t n = ::write(fd, content.data() + written, content.size() - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            ok = false;
            break;
        }
        written += static_cast<size_t>(n);
    }
    if (ok) ok = (fsync(fd) == 0);
    ::close(fd);
    if (!ok || rename(tmp_path.c_str(), path.c_str()) != 0) {
        unlink(tmp_path.c_str());
        return false;
    }
    return true;
}

struct ChannelEntry {
    int32_t channel = 0;
    int32_t pid = 0;
    uint64_t start_time = 0;
};

bool readAllocations(const std::string& path, std::vector<ChannelEntry>& entries) {
    entries.clear();
    std::string data;
    if (!readStateFile(path, data)) return false;
    std::istringstream stream(data);
    std::string line;
    while (std::getline(stream, line)) {
        line = trimLine(line);
        if (line.empty()) continue;
        auto first = line.find(',');
        if (first == std::string::npos) continue;
        auto second = line.find(',', first + 1);
        if (second == std::string::npos) continue;
        ChannelEntry entry;
        if (!parseInt32(line.substr(0, first), entry.channel)) continue;
        if (!parseInt32(line.substr(first + 1, second - first - 1), entry.pid)) continue;
        if (!parseUInt64(line.substr(second + 1), entry.start_time)) continue;
        if (entry.channel < 0 || entry.channel >= MAX_CHANNEL_ID || entry.pid <= 0) continue;
        entries.push_back(entry);
    }
    return true;
}

bool writeAllocations(const std::string& path, const std::vector<ChannelEntry>& entries) {
    std::ostringstream out;
    for (const auto& entry : entries) {
        out << entry.channel << ',' << entry.pid << ',' << entry.start_time << '\n';
    }
    return writeStateFile(path, out.str());
}

struct SemEntry {
    int32_t pid = 0;
    uint64_t start_time = 0;
    int32_t count = 1;
};

bool readSemEntries(const std::string& path, std::vector<SemEntry>& entries) {
    entries.clear();
    std::string data;
    if (!readStateFile(path, data)) return false;
    std::istringstream stream(data);
    std::string line;
    while (std::getline(stream, line)) {
        line = trimLine(line);
        if (line.empty()) continue;
        auto first = line.find(',');
        if (first == std::string::npos) continue;
        auto second = line.find(',', first + 1);
        if (second == std::string::npos) continue;
        SemEntry entry;
        if (!parseInt32(line.substr(0, first), entry.pid)) continue;
        if (!parseUInt64(line.substr(first + 1, second - first - 1), entry.start_time)) continue;
        if (!parseInt32(line.substr(second + 1), entry.count)) continue;
        if (entry.pid <= 0 || entry.count <= 0) continue;
        entries.push_back(entry);
    }
    return true;
}

bool writeSemEntries(const std::string& path, const std::vector<SemEntry>& entries) {
    std::ostringstream out;
    for (const auto& entry : entries) {
        out << entry.pid << ',' << entry.start_time << ',' << entry.count << '\n';
    }
    return writeStateFile(path, out.str());
}

int64_t lockBackoffSleep(int64_t backoff_ms) {
    std::this_thread::sleep_for(std::chrono::milliseconds(backoff_ms));
    return std::min(backoff_ms * 2, MAX_LOCK_BACKOFF_MS);
}

int64_t hbmReserveBytes() {
    long reserve_mb = DEFAULT_HBM_RESERVE_MB;
    const char* raw = getenv("MOVA2_VDEC_HBM_RESERVE_MB");
    if (raw != nullptr && *raw != '\0') {
        long value = 0;
        if (parseLong(raw, value) && value >= 0 && value <= MAX_HBM_RESERVE_MB) {
            reserve_mb = value;
        } else {
            logWarn("Invalid MOVA2_VDEC_HBM_RESERVE_MB=" + std::string(raw) + ", using default " +
                    std::to_string(DEFAULT_HBM_RESERVE_MB));
        }
    }
    return static_cast<int64_t>(reserve_mb) * 1024LL * 1024;
}

}  // namespace

int32_t VdecChannelAlloc::getMaxConcurrent() {
    const char* raw = getenv("MOVA2_VDEC_MAX_CONCURRENT");
    if (raw == nullptr || *raw == '\0') return DEFAULT_MAX_CONCURRENT;
    long value = 0;
    if (!parseLong(raw, value) || value < 1 || value > MAX_CONCURRENT_LIMIT) {
        logWarn("Invalid MOVA2_VDEC_MAX_CONCURRENT=" + std::string(raw) + ", using default " +
                std::to_string(DEFAULT_MAX_CONCURRENT));
        return DEFAULT_MAX_CONCURRENT;
    }
    return static_cast<int32_t>(value);
}

std::string VdecChannelAlloc::physicalDeviceKey(int32_t device_id) {
    if (device_id < 0) return std::string();
    // Resolve to the physical device id first: this keeps a single key
    // namespace whether or not the process sets ASCEND_RT_VISIBLE_DEVICES, so
    // two processes that map the same physical NPU agree on the state/lock
    // file.  (aclrtGetPhyDevIdByLogicDevId treats device_id as a logical index
    // relative to the visible-device list, matching the env parsing below.)
    int32_t physical_id = -1;
#if defined(__GNUC__)
    if (aclrtGetPhyDevIdByLogicDevId != nullptr &&
        aclrtGetPhyDevIdByLogicDevId(device_id, &physical_id) == ACL_SUCCESS && physical_id >= 0) {
        return "npu" + std::to_string(physical_id);
    }
#endif
    // ACL not initialized: fall back to the visible-device token (physical
    // ids/UUIDs, independent of the logical index).  All participating
    // processes must then use the same ASCEND_*_VISIBLE_DEVICES form.
    for (const char* env_name : {"ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES"}) {
        const char* raw_value = getenv(env_name);
        if (raw_value == nullptr || *raw_value == '\0') continue;
        std::vector<std::string> parts = expandVisibleDevices(raw_value);
        if (static_cast<size_t>(device_id) >= parts.size()) {
            logWarn("Device index " + std::to_string(device_id) + " is out of range for " + env_name + "=" +
                    std::string(raw_value));
            return std::string();
        }
        std::string token = sanitizeKeyToken(parts[device_id]);
        if (token.empty()) {
            logWarn("Invalid device token in " + std::string(env_name) + ": " + parts[device_id]);
            return std::string();
        }
        return "npu" + token;
    }
    // Never fall back to the logical id (that creates a second key namespace).
    logWarn("Cannot resolve physical VDEC device id for logical device " + std::to_string(device_id) +
            "; set ASCEND_RT_VISIBLE_DEVICES or initialize ACL first");
    return std::string();
}

int32_t VdecChannelAlloc::allocateChannelId(int32_t device_id, double timeout_s) {
    const std::string alloc_path = statePath("channel_alloc", device_id);
    const std::string lock_path = statePath("channel_lock", device_id);
    if (alloc_path.empty() || lock_path.empty()) {
        throw NPUResourceBusy("Cannot resolve VDEC state path on device " + std::to_string(device_id) +
                              " (check state directory or physical device key)");
    }
    int fd = openLockFile(lock_path);
    if (fd < 0) {
        throw NPUResourceBusy("Cannot open VDEC channel lock on device " + std::to_string(device_id) + ": " +
                              std::strerror(errno));
    }
    ScopedFileLock lock(fd);
    auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(static_cast<int64_t>(timeout_s * 1000));
    const int32_t my_pid = getpid();
    const uint64_t my_start = currentStartTime();
    int64_t backoff = MIN_LOCK_BACKOFF_MS;
    while (std::chrono::steady_clock::now() < deadline) {
        if (!lock.tryLock()) {
            backoff = lockBackoffSleep(backoff);
            continue;
        }
        std::vector<ChannelEntry> entries;
        if (!readAllocations(alloc_path, entries)) {
            logWarn("Cannot read VDEC channel allocation file for device " + std::to_string(device_id));
            lock.unlock();
            throw NPUResourceBusy("Cannot read VDEC channel allocation state on device " + std::to_string(device_id));
        }
        entries.erase(std::remove_if(entries.begin(), entries.end(),
                                     [](const ChannelEntry& e) { return !isProcessAlive(e.pid, e.start_time); }),
                      entries.end());
        std::set<int32_t> used;
        for (const auto& entry : entries) used.insert(entry.channel);
        bool allocated = false;
        int32_t channel_id = -1;
        for (int32_t ch = 0; ch < MAX_CHANNEL_ID; ++ch) {
            if (used.find(ch) != used.end()) continue;
            entries.push_back({ch, my_pid, my_start});
            if (writeAllocations(alloc_path, entries)) {
                allocated = true;
                channel_id = ch;
            } else {
                entries.pop_back();
                logWarn("Failed to persist VDEC channel allocation for device " + std::to_string(device_id) +
                        " (channel " + std::to_string(ch) + ")");
            }
            break;
        }
        lock.unlock();
        if (allocated) return channel_id;
        // Either no free channel or the state could not be persisted; retry.
        backoff = lockBackoffSleep(backoff);
    }
    throw NPUResourceBusy("Timeout waiting for free VDEC channel on device " + std::to_string(device_id));
}

void VdecChannelAlloc::releaseChannelId(int32_t device_id, int32_t channel_id) {
    const std::string alloc_path = statePath("channel_alloc", device_id);
    const std::string lock_path = statePath("channel_lock", device_id);
    if (alloc_path.empty() || lock_path.empty()) return;
    int fd = openLockFile(lock_path);
    if (fd < 0) {
        logWarn("Cannot open VDEC channel lock on release, device " + std::to_string(device_id));
        return;
    }
    ScopedFileLock lock(fd);
    if (!lock.lockBlocking()) {
        logWarn("Cannot acquire VDEC channel lock on release, device " + std::to_string(device_id));
        return;
    }
    std::vector<ChannelEntry> entries;
    if (!readAllocations(alloc_path, entries)) {
        logWarn("Cannot read VDEC channel allocation file on release, device " + std::to_string(device_id));
        return;
    }
    const int32_t my_pid = getpid();
    const uint64_t my_start = currentStartTime();
    size_t before = entries.size();
    entries.erase(std::remove_if(entries.begin(), entries.end(),
                                 [&](const ChannelEntry& e) {
                                     return e.channel == channel_id && e.pid == my_pid &&
                                            (my_start == 0 || e.start_time == my_start);
                                 }),
                  entries.end());
    if (entries.size() != before && !writeAllocations(alloc_path, entries)) {
        logWarn("Failed to persist VDEC channel release, device " + std::to_string(device_id));
    }
}

// ---- Device semaphore (concurrency slot) ----

bool VdecChannelAlloc::acquireConcurrencySlot(int32_t device_id, double timeout_s) {
    const std::string sem_path = statePath("sem", device_id);
    const std::string lock_path = statePath("sem_lock", device_id);
    if (sem_path.empty() || lock_path.empty()) {
        logWarn("Cannot resolve VDEC state path on device " + std::to_string(device_id));
        return false;
    }
    int fd = openLockFile(lock_path);
    if (fd < 0) {
        logWarn("Cannot open VDEC semaphore lock on device " + std::to_string(device_id));
        return false;
    }
    ScopedFileLock lock(fd);
    auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(static_cast<int64_t>(timeout_s * 1000));
    const int32_t my_pid = getpid();
    const uint64_t my_start = currentStartTime();
    const int32_t max_concurrent = getMaxConcurrent();
    int64_t backoff = MIN_LOCK_BACKOFF_MS;
    while (std::chrono::steady_clock::now() < deadline) {
        if (!lock.tryLock()) {
            backoff = lockBackoffSleep(backoff);
            continue;
        }
        std::vector<SemEntry> entries;
        if (!readSemEntries(sem_path, entries)) {
            logWarn("Cannot read VDEC semaphore state for device " + std::to_string(device_id));
            lock.unlock();
            return false;
        }
        entries.erase(std::remove_if(entries.begin(), entries.end(),
                                     [](const SemEntry& e) { return !isProcessAlive(e.pid, e.start_time); }),
                      entries.end());
        int64_t held = 0;
        for (const auto& entry : entries) held += entry.count;
        bool acquired = false;
        if (held < max_concurrent) {
            bool merged = false;
            for (auto& entry : entries) {
                if (entry.pid == my_pid && (my_start == 0 || entry.start_time == my_start)) {
                    entry.count += 1;
                    merged = true;
                    break;
                }
            }
            if (!merged) entries.push_back({my_pid, my_start, 1});
            if (writeSemEntries(sem_path, entries)) {
                acquired = true;
            } else {
                logWarn("Failed to persist VDEC semaphore acquire for device " + std::to_string(device_id));
            }
        }
        lock.unlock();
        if (acquired) return true;
        backoff = lockBackoffSleep(backoff);
    }
    logWarn("Timeout waiting for device slot (device=" + std::to_string(device_id) + ")");
    return false;
}

void VdecChannelAlloc::releaseSemaphore(int32_t device_id) {
    const std::string sem_path = statePath("sem", device_id);
    const std::string lock_path = statePath("sem_lock", device_id);
    if (sem_path.empty() || lock_path.empty()) return;
    int fd = openLockFile(lock_path);
    if (fd < 0) {
        logWarn("Cannot open VDEC semaphore lock on release, device " + std::to_string(device_id));
        return;
    }
    ScopedFileLock lock(fd);
    if (!lock.lockBlocking()) {
        logWarn("Cannot acquire VDEC semaphore lock on release, device " + std::to_string(device_id));
        return;
    }
    std::vector<SemEntry> entries;
    if (!readSemEntries(sem_path, entries)) {
        logWarn("Cannot read VDEC semaphore state on release, device " + std::to_string(device_id));
        return;
    }
    const int32_t my_pid = getpid();
    const uint64_t my_start = currentStartTime();
    bool changed = false;
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->pid != my_pid || (my_start != 0 && it->start_time != my_start)) continue;
        if (it->count > 1) {
            it->count -= 1;
        } else {
            entries.erase(it);
        }
        changed = true;
        break;  // release exactly one slot for this process
    }
    if (changed && !writeSemEntries(sem_path, entries)) {
        logWarn("Failed to persist VDEC semaphore release, device " + std::to_string(device_id));
    }
}

// ---- HBM availability check ----

bool VdecChannelAlloc::checkHbmAvailable(int32_t device_id, int64_t needed_bytes) {
    // aclrtSetDevice changes process-wide ACL device state, so serialize the
    // switch/query/restore sequence and always restore the caller's device on
    // every return path (RAII guard below).
    static std::mutex hbm_mutex;
    std::lock_guard<std::mutex> guard(hbm_mutex);

    int32_t previous_device = -1;
    bool previous_valid = (aclrtGetDevice(&previous_device) == ACL_SUCCESS);
    bool switched = false;
    if (!previous_valid || previous_device != device_id) {
        if (aclrtSetDevice(device_id) != ACL_SUCCESS) {
            logWarn("HBM check: aclrtSetDevice failed, device_id=" + std::to_string(device_id));
            return false;
        }
        switched = true;
    }
    struct DeviceRestore {
        bool active;
        int32_t device;
        DeviceRestore(const DeviceRestore&) = delete;
        DeviceRestore& operator=(const DeviceRestore&) = delete;
        DeviceRestore(DeviceRestore&&) = delete;
        DeviceRestore& operator=(DeviceRestore&&) = delete;
        ~DeviceRestore() {
            if (active && aclrtSetDevice(device) != ACL_SUCCESS) {
                logWarn("HBM check: failed to restore ACL device " + std::to_string(device));
            }
        }
    } restore{switched && previous_valid, previous_device};

    size_t free_mem = 0;
    size_t total = 0;
    aclError ret = aclrtGetMemInfo(ACL_HBM_MEM, &free_mem, &total);
    if (ret != ACL_SUCCESS) {
        // Fail closed on query errors instead of risking a later OOM.
        logWarn("HBM check failed (ret=" + std::to_string(ret) + "), device_id=" + std::to_string(device_id));
        return false;
    }
    int64_t threshold = std::max(needed_bytes, hbmReserveBytes());
    if (static_cast<int64_t>(free_mem) < threshold) {
        logWarn("HBM low: free=" + std::to_string(free_mem / (1024 * 1024)) + " MB, needed=" +
                std::to_string(needed_bytes / (1024 * 1024)) + " MB, device_id=" + std::to_string(device_id));
        return false;
    }
    return true;
}

}  // namespace vdec
}  // namespace Acc
