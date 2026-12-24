// Copyright (C) 2019-2025 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under the License

#include <unistd.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <future>
#include <string>
#include <thread>
#include <vector>

#include "cachinglayer/PositionedWrite.h"
#include "cachinglayer/WriteRateLimiter.h"
#include "common/EasyAssert.h"
#include "folly/File.h"
#include "gtest/gtest.h"

namespace milvus::cachinglayer {
namespace {

using io::Priority;
using io::WriteRateLimiter;

class WriteRateLimiterTest : public testing::Test {
 protected:
    void
    TearDown() override {
        limiter.Configure(100000, 8192 * 10, 8192 * 40, -1, -1, -1);
    }

    WriteRateLimiter& limiter = WriteRateLimiter::GetInstance();
};

TEST_F(WriteRateLimiterTest, InvalidDiskConfigDoesNotPublishState) {
    limiter.Configure(50000, 1024, 2048, -1, -1, -1);
    for (const auto& [period, avg, burst] : std::vector<std::array<int64_t, 3>>{
             {0, 1024, 2048}, {-1, 1024, 2048}, {100000, 0, 2048}, {100000, 1024, 0}, {100000, 2048, 1024}}) {
        try {
            limiter.Configure(period, avg, burst, 1, 1, 1);
            FAIL() << "Accepted invalid rate settings";
        } catch (const SegcoreError& error) {
            EXPECT_EQ(error.get_error_code(), ErrorCode::ConfigInvalid);
        }
        EXPECT_EQ(limiter.GetRateLimitPeriod(), 50000u);
        EXPECT_EQ(limiter.Acquire(8192), 8192u);
    }
}

TEST_F(WriteRateLimiterTest, RateLimiterAlignmentAndPeriods) {
    limiter.Configure(100000, 8192 * 10, 8192 * 40, 1, 1, 1);
    std::this_thread::sleep_for(std::chrono::milliseconds(120));

    // Reapplying identical limits must preserve the accrued credits.
    limiter.Configure(100000, 8192 * 10, 8192 * 40, 1, 1, 1);
    EXPECT_EQ(limiter.Acquire(8191, 4096, Priority::MIDDLE), 4096u);
}

TEST_F(WriteRateLimiterTest, RateLimiterPriorityRatioEffect) {
    // Cap accumulated credit at one period so a slow test host cannot skew the comparison.
    limiter.Configure(1000, 8192 * 1000, 8192 * 1000, 2, 1, 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    EXPECT_EQ(limiter.Acquire(32768, 4096, Priority::LOW), 32768u);
    EXPECT_EQ(limiter.Acquire(32768, 4096, Priority::MIDDLE), 8192u);
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    EXPECT_EQ(limiter.Acquire(32768, 4096, Priority::HIGH), 16384u);
}

TEST_F(WriteRateLimiterTest, RateLimitedWritePreservesOffsetAndContents) {
    // One 4 KiB grant per period forces the writer to advance both the buffer and the file offset.
    limiter.Configure(1000, 4096 * 1000, 4096 * 1000, 1, 1, 1);
    const auto file = folly::File::temporary();
    std::string data(12 * 4096, '\0');
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<char>(i % 251);
    }
    // An existing range on either side of a fill must survive, even when the write needs multiple grants.
    ASSERT_EQ(::write(file.fd(), "abc", 3), 3);
    ASSERT_EQ(::pwrite(file.fd(), "xyz", 3, 3 + data.size()), 3);
    PositionedWriteWithRateLimit(file.fd(), "temporary", limiter, Priority::MIDDLE, 1, data.data(), data.size(), 3);
    EXPECT_EQ(::lseek(file.fd(), 0, SEEK_CUR), 3);
    std::string actual(data.size() + 6, '\0');
    ASSERT_EQ(::pread(file.fd(), actual.data(), actual.size(), 0), static_cast<ssize_t>(actual.size()));
    EXPECT_EQ(actual, "abc" + data + "xyz");
}

TEST_F(WriteRateLimiterTest, AlignedWriteMakesProgressWhenCreditNeverReachesAlignment) {
    // The burst cap is one byte. Milvus eventually lets the write through after repeated empty grants.
    limiter.Configure(1000, 1000, 1000, 1, 1, 1);
    const auto file = folly::File::temporary();
    const std::string data(4096, 'a');
    PositionedWriteWithRateLimit(file.fd(), "temporary", limiter, Priority::LOW, 4096, data.data(), data.size(), 0);
    EXPECT_EQ(::lseek(file.fd(), 0, SEEK_END), 4096);
}

TEST_F(WriteRateLimiterTest, WritePropagatesFailureWithWriteLimit) {
    limiter.Configure(1000, 8192 * 1000, 8192 * 1000, 1, 1, 1);
    try {
        PositionedWriteWithRateLimit(-1, "invalid-fd", limiter, Priority::MIDDLE, 1, "x", 1, 0);
        FAIL() << "Write to an invalid descriptor succeeded";
    } catch (const SegcoreError& error) {
        EXPECT_EQ(error.get_error_code(), ErrorCode::FileWriteFailed);
        EXPECT_NE(std::string(error.what()).find("invalid-fd"), std::string::npos);
    }
}

TEST_F(WriteRateLimiterTest, ConcurrentWritesToDisjointOffsets) {
    limiter.Configure(1000, 4096 * 1000, 4096 * 1000, 1, 1, 1);
    const auto file = folly::File::temporary();
    const std::string first(8192, 'a');
    const std::string second(8192, 'b');
    auto tail = std::async(std::launch::async, [&] {
        PositionedWriteWithRateLimit(file.fd(), "temporary", limiter, Priority::LOW, 1, second.data(), second.size(),
                                     first.size());
    });
    PositionedWriteWithRateLimit(file.fd(), "temporary", limiter, Priority::HIGH, 1, first.data(), first.size(), 0);
    tail.get();
    std::string actual(first.size() + second.size(), '\0');
    ASSERT_EQ(::pread(file.fd(), actual.data(), actual.size(), 0), static_cast<ssize_t>(actual.size()));
    EXPECT_EQ(actual, first + second);
}

}  // namespace
}  // namespace milvus::cachinglayer
