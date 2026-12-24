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

#include "cachinglayer/PositionedWrite.h"

#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>

#include "common/EasyAssert.h"

namespace milvus::cachinglayer {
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
