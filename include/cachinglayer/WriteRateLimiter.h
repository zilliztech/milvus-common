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

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>

namespace milvus::cachinglayer {

namespace io {

// Disk write priorities are independent of load scheduling priorities.
enum class Priority { HIGH = 0, MIDDLE = 1, LOW = 2, NR_PRIORITY = 3 };

class WriteRateLimiter {
 public:
    // Hosts and translators using the same shared library share one limiter.
    static WriteRateLimiter&
    GetInstance();

    // Validates rate settings without changing shared limiter state.
    static void
    ValidateConfig(int64_t refill_period_us, int64_t avg_bps, int64_t max_burst_bps);

    // Rates are bytes per second. A nonpositive ratio bypasses limiting for that priority.
    void
    Configure(int64_t refill_period_us, int64_t avg_bps, int64_t max_burst_bps, int32_t high_priority_ratio,
              int32_t middle_priority_ratio, int32_t low_priority_ratio);

    // Returns the granted bytes immediately, possibly zero. Disabled priorities get the full request.
    // Use HIGH, MIDDLE or LOW and a positive alignment in bytes.
    size_t
    Acquire(size_t bytes, size_t alignment_bytes = 1, Priority priority = Priority::MIDDLE);

    // Returns the configured refill period in microseconds.
    size_t
    GetRateLimitPeriod() const;

    WriteRateLimiter(const WriteRateLimiter&) = delete;
    WriteRateLimiter&
    operator=(const WriteRateLimiter&) = delete;

    ~WriteRateLimiter() = default;

 private:
    WriteRateLimiter() = default;

    // All priorities bypass the limiter until the host configures positive ratios.
    int64_t refill_period_us_ = 100000;                       // 100ms
    int64_t refill_bytes_per_period_ = 1024ll * 1024 * 1024;  // 1GB
    int64_t expire_periods_ = 10;                             // 10 periods
    std::chrono::steady_clock::time_point last_refill_time_ = std::chrono::steady_clock::now();
    size_t available_bytes_ = 0;
    std::array<std::atomic<int32_t>, 3> priority_ratio_ = {-1, -1, -1};
    mutable std::mutex mutex_;
};

}  // namespace io

// Synchronously writes to a borrowed descriptor at a byte offset. The caller keeps fd and data
// valid until return. Use a positive alignment (1 for buffered I/O) and HIGH, MIDDLE or LOW.
// After repeated empty grants or excessive waiting, the remaining bytes bypass the limit.
// A write failure throws SegcoreError(FileWriteFailed) and may leave a partially written range.
void
PositionedWriteWithRateLimit(int fd, const std::string& filename, io::WriteRateLimiter& rate_limiter,
                             io::Priority priority, size_t alignment_bytes, const void* data, size_t nbyte,
                             size_t file_offset);

}  // namespace milvus::cachinglayer
