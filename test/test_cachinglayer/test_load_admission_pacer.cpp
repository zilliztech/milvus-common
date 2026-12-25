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

#include <folly/ScopeGuard.h>
#include <folly/coro/BlockingWait.h>
#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

#include "../../src/cachinglayer/LoadPressure.h"
#include "cachinglayer/LoadAdmissionController.h"
#include "cachinglayer/LoadAdmissionMetrics.h"

namespace milvus::cachinglayer {
namespace {
using namespace std::chrono_literals;
constexpr auto high = LoadSchedulingPriority::High;

TEST(LoadAdmissionPacer, ModeChangesKeepConfiguredCapacity) {
    auto& controller = LoadAdmissionController::GetInstance();
    controller.SetCapacityBytes(1024);
    controller.SetCapacitySlots(8);
    auto reset = folly::makeGuard([&] {
        controller.SetPacingMode(LoadPacingMode::Disabled);
        controller.SetCapacityBytes(0);
        controller.SetCapacitySlots(0);
    });
    for (auto mode : {LoadPacingMode::Observe, LoadPacingMode::Enforce, LoadPacingMode::Disabled}) {
        controller.SetPacingMode(mode);
        EXPECT_EQ(controller.CapacityBytes(), 1024);
        EXPECT_EQ(controller.CapacitySlots(), 8);
        controller.UpdateMetrics();
        EXPECT_EQ(monitor::internal_load_admission_target_slots.Value(), 8);
        EXPECT_EQ(monitor::internal_load_admission_target_bytes.Value(), 1024);
    }
}
#ifdef __linux__
TEST(LoadAdmissionPacer, CgroupPressureAndLiveAdmissions) {
    namespace fs = std::filesystem;
    char temp[] = "/tmp/mcl-pressure-XXXXXX";
    ASSERT_NE(mkdtemp(temp), nullptr);
    const fs::path root = temp;
    auto cleanup = folly::makeGuard([&] { fs::remove_all(root); });
    const auto group = root / "qn";
    fs::create_directory(group);
    const auto membership = root / "cgroup";
    std::ofstream(membership) << "0::/qn\n";
    const auto set = [](const char* key, const fs::path& value) {
        const auto* old = std::getenv(key);
        std::optional<std::string> previous;
        if (old) {
            previous = old;
        }
        setenv(key, value.c_str(), 1);
        return folly::makeGuard([key, previous] {
            if (previous) {
                setenv(key, previous->c_str(), 1);
            } else {
                unsetenv(key);
            }
        });
    };
    auto cg = set("MCL_CGROUP_ROOT", root);
    auto proc = set("MCL_PROC_CGROUP", membership);
    std::ofstream(group / "cpu.stat") << "usage_usec 12345\n";
    std::ofstream(group / "cpu.pressure") << "some avg10=0.02 total=10000\n";
    std::ofstream(group / "io.pressure") << "some total=0\n";
    const auto publish = [&](int64_t total) {
        std::ofstream(group / "next") << "some total=" << total << "\nfull total=" << total << "\n";
        fs::rename(group / "next", group / "memory.pressure");
    };
    publish(0);
    ASSERT_TRUE(internal::ReadPressureCounters());
    std::ofstream(group / "cpu.stat") << "usage_usec 10\nnr_periods 2\nnr_periods 6\nthrottled_usec 0\n";
    EXPECT_FALSE(internal::ReadPressureCounters());
    std::ofstream(group / "cpu.stat") << "usage_usec 22\nnr_periods 6\n";
    EXPECT_FALSE(internal::ReadPressureCounters());
    std::ofstream(group / "cpu.stat") << "usage_usec 22\nnr_periods 6\nnr_throttled 3\nthrottled_usec 3000\n";
    const auto counters = internal::ReadPressureCounters();
    ASSERT_TRUE(counters);
    EXPECT_EQ(counters->throttled, 3);
    EXPECT_EQ(counters->throttled_us, 3000);

    auto& controller = LoadAdmissionController::GetInstance();
    constexpr size_t mib = 1 << 20;
    controller.SetCapacityBytes(128 * mib);
    controller.SetCapacitySlots(8);
    auto reset = folly::makeGuard([&] {
        controller.SetPacingMode(LoadPacingMode::Disabled);
        controller.SetCapacityBytes(0);
        controller.SetCapacitySlots(0);
    });
    const auto start = std::chrono::steady_clock::now();
    const auto pressure_time = [&] {
        const auto delta = std::chrono::steady_clock::now() - start;
        return std::chrono::duration_cast<std::chrono::microseconds>(delta).count() / 10;
    };
    for (auto mode : {LoadPacingMode::Observe, LoadPacingMode::Enforce}) {
        auto lease = folly::coro::blockingWait(controller.AcquireAsync({96 * mib, 6}, high));
        controller.SetPacingMode(mode);
        const auto shrink_deadline = std::chrono::steady_clock::now() + 8s;
        do {
            publish(pressure_time());
            std::this_thread::sleep_for(40ms);
            controller.UpdateMetrics();
        } while (monitor::internal_load_admission_target_slots.Value() == 8 &&
                 std::chrono::steady_clock::now() < shrink_deadline);
        ASSERT_EQ(monitor::internal_load_admission_target_slots.Value(), 6);
        ASSERT_EQ(monitor::internal_load_admission_target_bytes.Value(), 96 * mib);
        EXPECT_EQ(controller.CapacityBytes(), 128 * mib);
        EXPECT_EQ(controller.CapacitySlots(), 8);
        for (auto req : {LoadAdmissionRequest{1, 0}, LoadAdmissionRequest{0, 1}}) {
            bool ok = controller.TryAcquire(req, high);
            EXPECT_EQ(ok, mode == LoadPacingMode::Observe);
            if (ok) {
                controller.Release(req);
            }
        }
        if (mode == LoadPacingMode::Enforce) {
            lease.Release();
            ASSERT_TRUE(controller.TryAcquire({110 * mib, 8}, high));
            controller.Release({110 * mib, 8});
            EXPECT_FALSE(controller.TryAcquire({1, 9}, high));
            lease = folly::coro::blockingWait(controller.AcquireAsync({96 * mib, 6}, high));

            // Keep the original lease throughout recovery. No retries or releases
            // should be needed for the controller to notice outstanding demand.
            auto queued = controller.AcquireAsync({1, 1}, high);
            // The first interval after enqueue is still busy.
            publish(pressure_time() + 50000);
            ASSERT_FALSE(queued.isReady());
            const auto deadline = std::chrono::steady_clock::now() + 9s;
            while (!queued.isReady() && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(50ms);
            }
            ASSERT_TRUE(queued.isReady());
            auto recovered = folly::coro::blockingWait(std::move(queued));
            controller.UpdateMetrics();
            EXPECT_EQ(monitor::internal_load_admission_target_slots.Value(), 7);
            EXPECT_EQ(monitor::internal_load_admission_target_bytes.Value(), 104 * mib);
        }
        if (mode == LoadPacingMode::Observe) {
            fs::remove(group / "cpu.pressure");
            const auto deadline = std::chrono::steady_clock::now() + 4s;
            do {
                std::this_thread::sleep_for(50ms);
                controller.UpdateMetrics();
            } while (monitor::internal_load_admission_target_slots.Value() != 8 &&
                     std::chrono::steady_clock::now() < deadline);
            EXPECT_EQ(monitor::internal_load_admission_pacing_sample_valid.Value(), 0);
            EXPECT_EQ(monitor::internal_load_admission_target_slots.Value(), 8);
            EXPECT_EQ(monitor::internal_load_admission_target_bytes.Value(), 128 * mib);
            std::ofstream(group / "cpu.pressure") << "some total=10000\n";
        }
        auto waiting = controller.AcquireAsync({10 * mib, 2}, high);
        EXPECT_EQ(waiting.isReady(), mode == LoadPacingMode::Observe);
        controller.SetPacingMode(LoadPacingMode::Disabled);
        ASSERT_TRUE(waiting.isReady());
        auto next = folly::coro::blockingWait(std::move(waiting));
    }
}
#endif
}  // namespace
}  // namespace milvus::cachinglayer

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
