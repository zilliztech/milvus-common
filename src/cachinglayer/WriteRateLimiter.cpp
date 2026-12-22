// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "cachinglayer/WriteRateLimiter.h"

#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <thread>

#include "common/EasyAssert.h"
#include "log/Log.h"

namespace milvus::cachinglayer {
namespace io {

WriteRateLimiter&
WriteRateLimiter::GetInstance() {
    static WriteRateLimiter instance;
    return instance;
}

void
WriteRateLimiter::ValidateConfig(int64_t refill_period_us, int64_t avg_bps, int64_t max_burst_bps) {
    if (refill_period_us <= 0 || avg_bps <= 0 || max_burst_bps <= 0 || avg_bps > max_burst_bps) {
        // The host supplies deployment settings. Preserve ConfigInvalid for its error handling.
        ThrowInfo(ErrorCode::ConfigInvalid,
                  "All parameters must be positive, but got: "
                  "refill_period_us: {}, "
                  "avg_bps: {}, max_burst_bps: {}",
                  refill_period_us, avg_bps, max_burst_bps);
    }
}

void
WriteRateLimiter::Configure(int64_t refill_period_us, int64_t avg_bps, int64_t max_burst_bps,
                            int32_t high_priority_ratio, int32_t middle_priority_ratio, int32_t low_priority_ratio) {
    ValidateConfig(refill_period_us, avg_bps, max_burst_bps);
    refill_period_us = std::max<int64_t>(1000, refill_period_us);
    const auto refill_bytes = std::max<int64_t>(1, avg_bps * refill_period_us / 1000000);
    const auto expire_periods = std::max<int64_t>(1, max_burst_bps * refill_period_us / 1000000 / refill_bytes);
    const std::array<int32_t, 3> ratios = {high_priority_ratio, middle_priority_ratio, low_priority_ratio};

    std::lock_guard lock(mutex_);
    // Pool resizes and watcher registration also apply the limiter settings.
    if (refill_period_us_ == refill_period_us && refill_bytes_per_period_ == refill_bytes &&
        expire_periods_ == expire_periods && std::equal(ratios.begin(), ratios.end(), priority_ratio_.begin())) {
        return;
    }
    refill_period_us_ = refill_period_us;
    refill_bytes_per_period_ = refill_bytes;
    expire_periods_ = expire_periods;
    available_bytes_ = 0;
    last_refill_time_ = std::chrono::steady_clock::now();
    for (size_t i = 0; i < ratios.size(); ++i) {
        priority_ratio_[i].store(ratios[i], std::memory_order_relaxed);
    }
    LOG_INFO(
        "Disk rate limiter configured with refill_period_us: {}, "
        "refill_bytes_per_period: {},avg_bps: {}, max_burst_bps: {}, "
        "expire_periods: {}, high_priority_ratio: {}, "
        "middle_priority_ratio: {}, low_priority_ratio: {}",
        refill_period_us_, refill_bytes_per_period_, avg_bps, max_burst_bps, expire_periods_, high_priority_ratio,
        middle_priority_ratio, low_priority_ratio);
}

size_t
WriteRateLimiter::Acquire(size_t bytes, size_t alignment_bytes, Priority priority) {
    // Disabled priorities read no bucket state. Recheck under the lock
    // before consuming credit from a possibly reconfigured bucket.
    const auto& ratio = priority_ratio_[static_cast<size_t>(priority)];
    if (ratio.load(std::memory_order_relaxed) <= 0) {
        return bytes;
    }

    std::lock_guard lock(mutex_);
    const auto amplification_ratio = ratio.load(std::memory_order_relaxed);
    if (amplification_ratio <= 0) {
        return bytes;
    }

    // calculate the available bytes by delta periods
    std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
    // steady_clock is monotonic, so the time delta is always >= 0
    auto delta_periods = static_cast<int>(
        std::chrono::duration_cast<std::chrono::microseconds>(now - last_refill_time_).count() / refill_period_us_);
    // early return if the time delta is less than the refill period and
    // the available bytes is less than the alignment bytes
    if (delta_periods == 0 && available_bytes_ < alignment_bytes) {
        return 0;
    }
    if (delta_periods > expire_periods_) {
        available_bytes_ += expire_periods_ * refill_bytes_per_period_;
    } else {
        available_bytes_ += delta_periods * refill_bytes_per_period_;
    }
    // keep the available bytes in the range of [0, refill_bytes_per_period_ *
    // expire_periods_]
    available_bytes_ = std::min(available_bytes_, static_cast<size_t>(refill_bytes_per_period_ * expire_periods_));

    // calculate the allowed bytes with amplification ratio
    auto ret = std::min(bytes, available_bytes_ * amplification_ratio);
    // align the allowed bytes to the alignment bytes
    ret = (ret / alignment_bytes) * alignment_bytes;
    // update available_bytes_ by removing the amplification ratio, the updated
    // value is always >= 0
    available_bytes_ -= ret / amplification_ratio;

    // update the last refill time only if delta_periods > 0
    if (delta_periods > 0) {
        last_refill_time_ = now;
    }

    return ret;
}

size_t
WriteRateLimiter::GetRateLimitPeriod() const {
    std::lock_guard lock(mutex_);
    return refill_period_us_;
}

}  // namespace io

namespace {

constexpr int MAX_EMPTY_LOOPS = 20;
constexpr int64_t MAX_WAIT_US = 5000000;  // 5s

bool
PWriteAll(int fd, const void* data, size_t nbyte, size_t file_offset) {
    const char* src = static_cast<const char*>(data);
    size_t left = nbyte;

    while (left != 0) {
        ssize_t done = pwrite(fd, src, left, file_offset);
        if (done < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (done == 0) {
            errno = EIO;
            return false;
        }
        left -= done;
        file_offset += done;
        src += done;
    }

    return true;
}

}  // namespace

void
PositionedWriteWithRateLimit(int fd, const std::string& filename, io::WriteRateLimiter& rate_limiter,
                             io::Priority priority, size_t alignment_bytes, const void* data, size_t nbyte,
                             size_t file_offset) {
    size_t bytes_to_write = nbyte;
    int32_t empty_loops = 0;
    int64_t total_wait_us = 0;
    while (bytes_to_write != 0) {
        auto allowed_bytes = rate_limiter.Acquire(bytes_to_write, alignment_bytes, priority);
        if (allowed_bytes == 0) {
            ++empty_loops;
            if (empty_loops > MAX_EMPTY_LOOPS || total_wait_us > MAX_WAIT_US) {
                allowed_bytes = bytes_to_write;
                empty_loops = 0;
                total_wait_us = 0;
            } else {
                int64_t wait_us = (1 << (empty_loops / 10)) * rate_limiter.GetRateLimitPeriod();
                std::this_thread::sleep_for(std::chrono::microseconds(wait_us));
                total_wait_us += wait_us;
                continue;
            }
        }
        if (!PWriteAll(fd, data, allowed_bytes, file_offset)) {
            ThrowInfo(ErrorCode::FileWriteFailed, "Failed to write to file: {}, error: {}", filename, strerror(errno));
        }
        file_offset += allowed_bytes;
        bytes_to_write -= allowed_bytes;
        data = static_cast<const char*>(data) + allowed_bytes;
    }
}

}  // namespace milvus::cachinglayer
