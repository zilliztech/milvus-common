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

#include <gtest/gtest.h>

#include "../../src/cachinglayer/LoadPressure.h"

namespace milvus::cachinglayer::internal {
using namespace std::chrono_literals;
TEST(LoadPressure, MeasuresLocalDeltaAndRejectsDiscontinuities) {
    PressureCounters a{"/qn", 100, 10, 3, 1888, 30, 10, 500};
    PressureCounters b{"/qn", 300100, 20010, 10003, 101888, 40, 15, 50500};
    auto pressure = MeasurePressure(a, b, 1s);
    ASSERT_TRUE(pressure);
    EXPECT_DOUBLE_EQ(pressure->cpu_some, 0.3);
    EXPECT_DOUBLE_EQ(pressure->memory_some, 0.02);
    EXPECT_DOUBLE_EQ(pressure->memory_full, 0.01);
    EXPECT_DOUBLE_EQ(pressure->io_some, 0.1);
    EXPECT_DOUBLE_EQ(pressure->throttled_periods, 0.5);
    EXPECT_DOUBLE_EQ(pressure->throttled_time, 0.05);
    EXPECT_FALSE(MeasurePressure(a, b, 0s));
    EXPECT_FALSE(MeasurePressure(a, b, 3s));
    EXPECT_FALSE(MeasurePressure(b, a, 1s));
    b.group = "/other";
    EXPECT_FALSE(MeasurePressure(a, b, 1s));
    auto idle = MeasurePressure(a, a, 1s);
    ASSERT_TRUE(idle);
    EXPECT_EQ(idle->throttled_periods, 0);
}

TEST(LoadPressure, LimitsDecreaseIndependentlyAndRecoverOnlyWithDemand) {
    PacingWindow bytes, slots;
    size_t b = 1024 << 20, s = 16;
    const auto sample = [&](LoadPressure pressure, bool demand) {
        bytes.Update(b, 1024 << 20, 32 << 20, pressure.MemoryBusy(), pressure.MemoryIdle(), demand);
        slots.Update(s, 16, 1, pressure.SlotsBusy(), pressure.SlotsIdle(), demand);
    };
    LoadPressure cpu{.cpu_some = 0.25, .throttled_periods = 0.4, .throttled_time = 0.05};
    sample(cpu, true);
    EXPECT_EQ(s, 16);
    sample(cpu, true);
    EXPECT_EQ(s, 12);
    EXPECT_EQ(b, 1024 << 20);
    for (int i = 0; i < 2; ++i) sample({.memory_some = 0.1}, true);
    EXPECT_EQ(s, 12);
    EXPECT_EQ(b, 768 << 20);
    for (int i = 0; i < 6; ++i) sample({}, false);
    EXPECT_EQ(s, 12);
    EXPECT_EQ(b, 768 << 20);
    for (int i = 0; i < 5; ++i) sample({}, true);
    EXPECT_EQ(s, 13);
    EXPECT_EQ(b, 832 << 20);
    for (int i = 0; i < 8; ++i) sample({.io_some = 0.5}, true);
    EXPECT_EQ(s, 13);
}

TEST(LoadPressure, ZeroLimitsStayUnlimitedAndSmallLimitsStayPositive) {
    PacingWindow window;
    for (auto cap : {0u, 1u, 8u}) {
        size_t limit = cap;
        for (int i = 0; i < 20; ++i) window.Update(limit, cap, 32 << 20, true, false, true);
        EXPECT_EQ(limit, cap);
    }
}
TEST(LoadPressure, StopsAtConfiguredCapacityAndProtectsCooldown) {
    PacingWindow window;
    size_t slots = 8;
    const auto busy = [&] { window.Update(slots, 8, 1, true, false, true); };
    busy();
    busy();
    EXPECT_EQ(slots, 6);
    busy();
    busy();
    EXPECT_EQ(slots, 6);
    busy();
    EXPECT_EQ(slots, 4);
    for (int i = 0; i < 40; ++i) {
        window.Update(slots, 8, 1, false, true, true);
    }
    EXPECT_EQ(slots, 8);
}
}  // namespace milvus::cachinglayer::internal
