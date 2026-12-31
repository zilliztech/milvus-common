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

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <future>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "cachinglayer/LoadAdmissionController.h"
#include "cachinglayer/LoadOverheadController.h"
#include "cachinglayer/LoadScheduling.h"
#include "cachinglayer/LoadingUnit.h"
#include "cachinglayer/Manager.h"
#include "cachinglayer/lrucache/DList.h"
#include "common/OpContext.h"
#include "common/PrometheusClient.h"
#include "folly/CancellationToken.h"
#include "folly/OperationCancelled.h"
#include "folly/ScopeGuard.h"
#include "folly/coro/BlockingWait.h"
#include "folly/coro/Promise.h"
#include "folly/coro/Task.h"
#include "folly/coro/WithCancellation.h"
#include "folly/executors/ManualExecutor.h"
#include "gtest/gtest.h"
#include "syncpoint/sync_point.h"

namespace milvus::cachinglayer {
namespace {

using AsyncAcquireReturn =
    decltype(std::declval<LoadAdmissionController&>().AcquireAsync({1, 1}, LoadSchedulingPriority::High));

static_assert(std::is_same_v<AsyncAcquireReturn, folly::coro::Future<LoadAdmissionLease>>);

folly::coro::Task<LoadAdmissionLease>
AwaitAdmission(folly::coro::Future<LoadAdmissionLease> admission) {
    co_return co_await std::move(admission);
}

std::string
ScrapeAdmissionMetrics() {
    LoadAdmissionController::GetInstance().UpdateMetrics();
    return milvus::monitor::getPrometheusClient().GetMetrics();
}

// Finds a sample independently of the serializer's label ordering.
std::optional<double>
FindAdmissionSample(const std::string& text, std::string_view suffix,
                    std::initializer_list<std::string_view> labels = {}) {
    const std::string name = "internal_load_admission_" + std::string(suffix);
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) {
        if (!line.starts_with(name) || line.size() <= name.size() ||
            (line[name.size()] != ' ' && line[name.size()] != '{')) {
            continue;
        }
        if (std::all_of(labels.begin(), labels.end(),
                        [&](auto label) { return line.find(label) != std::string::npos; })) {
            return std::stod(line.substr(line.find_last_of(' ') + 1));
        }
    }
    return std::nullopt;
}

class LoadAdmissionControllerAsyncTest : public testing::Test {
 protected:
    static void
    SetUpTestSuite() {
        Manager::ConfigureTieredStorage({}, CacheLimit{100000, 100000, 100000, 100000, 100000, 100000}, false, false,
                                        {}, std::chrono::milliseconds(0));
    }

    void
    SetUp() override {
        ASSERT_TRUE(budget_.ConfigureOverhead(true, 0));
        budget_.SetCapacityBytes(0);
        budget_.SetCapacitySlots(0);
    }

    void
    TearDown() override {
        budget_.SetSchedulingWeights({32, 8, 1});
        budget_.SetCapacityBytes(0);
        budget_.SetCapacitySlots(0);
        EXPECT_TRUE(budget_.ConfigureOverhead(false, 0));
    }

    LoadAdmissionController& budget_ = LoadAdmissionController::GetInstance();
};

TEST_F(LoadAdmissionControllerAsyncTest, SharedOverheadFollowsAdmissionLimits) {
    using namespace cachinglayer;
    const auto memory = LoadMemoryOverheadController::GetInstance().GetOrCreate();
    const auto file = LoadFileOverheadController::GetInstance().GetOrCreate();
    const LoadingOverheadConfig config{LoadingOverheadGroupBinding{memory, 100}, LoadingOverheadGroupBinding{file, 50}};
    // All operations on these singleton groups are sequential in this test.
    internal::DList list(false, {100000, 100000}, {}, {}, {});
    list.BindLoadingOverheadGroups(config);
    auto unbind = folly::makeGuard([&] { list.UnbindLoadingOverheadGroups(config); });
    const ResourceUsage overhead{1000, 500};
    const auto check = [&](ResourceUsage expected) {
        const auto result =
            list.ReserveLoadingResourceWithTimeout({{}, {}, overhead}, &config, std::chrono::milliseconds(0)).get();
        ASSERT_TRUE(result.success);
        EXPECT_EQ(result.reserved, expected);
        EXPECT_EQ(list.ReleaseLoadingResource({{}, {}, overhead}, &config), expected);
        EXPECT_EQ(LoadMemoryOverheadController::GetInstance().GetOrCreate(), memory);
        EXPECT_EQ(LoadFileOverheadController::GetInstance().GetOrCreate(), file);
    };

    check({1000, 500});  // Both limits disabled: preserve full request overhead.
    budget_.SetCapacitySlots(3);
    check({300, 150});
    budget_.SetCapacityBytes(400);
    check({400, 150});  // Memory uses bytes; file overhead uses slots.
    budget_.SetCapacityBytes(80);
    check({100, 150});  // One oversized runtime unit must still fit.
    budget_.SetCapacitySlots(2);
    check({100, 100});
    budget_.SetCapacityBytes(0);
    check({200, 100});  // Disabling bytes uses the latest slot capacity.

    budget_.SetCapacitySlots(5);
    check({500, 250});
    auto lease = folly::coro::blockingWait(budget_.AcquireAsync({1, 5}, LoadSchedulingPriority::High));
    budget_.SetCapacitySlots(2);
    check({500, 250});  // Shrinking must still cover all five admitted slots.
    budget_.SetCapacitySlots(3);
    check({500, 250});  // Expanding again cannot erase that in-flight bound.
    lease.Release();
    check({300, 150});  // Once drained, the latest configured limit applies.
    budget_.SetCapacitySlots(0);
    check({1000, 500});
    budget_.SetCapacitySlots(std::numeric_limits<size_t>::max());
    check({1000, 500});  // The policy conversion must not overflow.
}

TEST_F(LoadAdmissionControllerAsyncTest, RejectedSlotExpansionKeepsAdmissionBound) {
    using namespace cachinglayer;
    const LoadingOverheadConfig incomplete{
        LoadingOverheadGroupBinding{LoadMemoryOverheadController::GetInstance().GetOrCreate(), std::nullopt},
        std::nullopt};
    internal::DList list(false, {100000, 100000}, {}, {}, {});
    list.BindLoadingOverheadGroups(incomplete);
    auto unbind = folly::makeGuard([&] { list.UnbindLoadingOverheadGroups(incomplete); });

    // A missing runtime bound is legal for Passthrough but rejects slot policy.
    // Tightening admission first is safe even when the policy update fails.
    budget_.SetCapacitySlots(1);
    EXPECT_EQ(budget_.CapacitySlots(), 1);
    budget_.SetCapacitySlots(2);
    EXPECT_EQ(budget_.CapacitySlots(), 1);
    auto lease = folly::coro::blockingWait(budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High));
    EXPECT_FALSE(budget_.TryAcquire({1, 1}, LoadSchedulingPriority::High));
    lease.Release();

    list.UnbindLoadingOverheadGroups(incomplete);
    unbind.dismiss();
    budget_.SetCapacitySlots(2);
    EXPECT_EQ(budget_.CapacitySlots(), 2);
    lease = folly::coro::blockingWait(budget_.AcquireAsync({1, 2}, LoadSchedulingPriority::High));
}

TEST_F(LoadAdmissionControllerAsyncTest, RejectedSlotShrinkRetriesAfterRelease) {
    using namespace cachinglayer;
    auto memory = LoadMemoryOverheadController::GetInstance().GetOrCreate();
    auto file = LoadFileOverheadController::GetInstance().GetOrCreate();
    const LoadingOverheadConfig incomplete{LoadingOverheadGroupBinding{memory, std::nullopt}, std::nullopt};
    internal::DList list(false, {100000, 100000}, {}, {}, {});
    list.BindLoadingOverheadGroups(incomplete);
    auto unbind_incomplete = folly::makeGuard([&] { list.UnbindLoadingOverheadGroups(incomplete); });
    budget_.SetCapacitySlots(1);
    EXPECT_EQ(budget_.CapacitySlots(), 1);
    list.UnbindLoadingOverheadGroups(incomplete);
    unbind_incomplete.dismiss();
    const LoadingOverheadConfig complete{LoadingOverheadGroupBinding{memory, 100},
                                         LoadingOverheadGroupBinding{file, 50}};
    list.BindLoadingOverheadGroups(complete);
    auto unbind = folly::makeGuard([&] { list.UnbindLoadingOverheadGroups(complete); });
    auto lease = folly::coro::blockingWait(budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High));
    lease.Release();
    const ResourceUsage demand{1000, 500};
    const ResourceUsage expected{100, 50};
    const auto result =
        list.ReserveLoadingResourceWithTimeout({{}, {}, demand}, &complete, std::chrono::milliseconds(0)).get();
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.reserved, expected);
    EXPECT_EQ(list.ReleaseLoadingResource({{}, {}, demand}, &complete), expected);
}

#ifdef ENABLE_SYNCPOINT
TEST_F(LoadAdmissionControllerAsyncTest, FailedSlotPolicyRefreshStillNotifiesWaiter) {
    auto* sync = SyncPoint::GetInstance();
    int attempts = 0;
    const char* refresh_point = "LoadAdmissionController::RefreshSlotPolicy";
    sync->SetCallBack(refresh_point, [&](void* fail_refresh) { *static_cast<bool*>(fail_refresh) = attempts++ == 0; });
    sync->EnableProcessing();
    auto reset_sync = folly::makeGuard([&] {
        sync->DisableProcessing();
        sync->ClearCallBack(refresh_point);
    });

    budget_.SetCapacitySlots(2);
    budget_.Acquire({0, 2}, LoadSchedulingPriority::High);
    budget_.SetCapacitySlots(1);
    auto waiting = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High);
    ASSERT_FALSE(waiting.isReady());

    ASSERT_NO_THROW(budget_.Release({0, 2}));
    ASSERT_TRUE(waiting.isReady());
    auto lease = folly::coro::blockingWait(std::move(waiting));
    EXPECT_EQ(attempts, 1);
    lease.Release();
    EXPECT_EQ(attempts, 2);
    ASSERT_TRUE(budget_.TryAcquire({0, 1}, LoadSchedulingPriority::High));
    budget_.Release({0, 1});
}
#endif

TEST_F(LoadAdmissionControllerAsyncTest, MetricsExposeReservationsAndCapacity) {
    budget_.SetCapacityBytes(10);
    budget_.SetCapacitySlots(3);
    auto lease = folly::coro::blockingWait(budget_.AcquireAsync({4, 2}, LoadSchedulingPriority::High));
    auto metrics = ScrapeAdmissionMetrics();
    EXPECT_EQ(FindAdmissionSample(metrics, "reserved_bytes"), 4);
    EXPECT_EQ(FindAdmissionSample(metrics, "capacity_bytes"), 10);
    EXPECT_EQ(FindAdmissionSample(metrics, "reserved_slots"), 2);
    EXPECT_EQ(FindAdmissionSample(metrics, "capacity_slots"), 3);

    // A shrink does not revoke reservations, and zero is the unlimited value.
    budget_.SetCapacitySlots(1);
    budget_.SetCapacityBytes(0);
    metrics = ScrapeAdmissionMetrics();
    EXPECT_EQ(FindAdmissionSample(metrics, "reserved_bytes"), 4);
    EXPECT_EQ(FindAdmissionSample(metrics, "capacity_bytes"), 0);
    EXPECT_EQ(FindAdmissionSample(metrics, "reserved_slots"), 2);
    EXPECT_EQ(FindAdmissionSample(metrics, "capacity_slots"), 1);
    lease.Release();
    metrics = ScrapeAdmissionMetrics();
    EXPECT_EQ(FindAdmissionSample(metrics, "reserved_bytes"), 0);
    EXPECT_EQ(FindAdmissionSample(metrics, "reserved_slots"), 0);
    EXPECT_EQ(FindAdmissionSample(metrics, "pending_requests", {"priority=\"high\""}), 0);
    EXPECT_EQ(FindAdmissionSample(metrics, "oldest_wait_seconds", {"priority=\"high\""}), 0);
}

TEST_F(LoadAdmissionControllerAsyncTest, MetricsTrackQueueAgeAndOutcomes) {
    budget_.SetCapacitySlots(1);
    const auto before = ScrapeAdmissionMetrics();
    auto running = folly::coro::blockingWait(budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High));
    folly::CancellationSource cancellation;
    auto urgent_cancelled = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::Urgent, cancellation.getToken());
    auto high_cancelled = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High, cancellation.getToken());
    auto urgent_admitted = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::Urgent);
    // Distinct queue lengths make a swapped priority label observable.
    const auto partial = ScrapeAdmissionMetrics();
    EXPECT_EQ(FindAdmissionSample(partial, "pending_requests", {"priority=\"urgent\""}), 2);
    EXPECT_EQ(FindAdmissionSample(partial, "pending_requests", {"priority=\"high\""}), 1);
    EXPECT_EQ(FindAdmissionSample(partial, "pending_requests", {"priority=\"low\""}), 0);
    EXPECT_EQ(FindAdmissionSample(partial, "oldest_wait_seconds", {"priority=\"low\""}), 0);

    auto low_cancelled = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::Low, cancellation.getToken());
    auto high_admitted = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High);
    auto low_admitted = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::Low);
    const auto queued = ScrapeAdmissionMetrics();
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    const auto aged = ScrapeAdmissionMetrics();
    for (const auto priority : {"priority=\"urgent\"", "priority=\"high\"", "priority=\"low\""}) {
        EXPECT_EQ(FindAdmissionSample(queued, "pending_requests", {priority}), 2);
        const auto first = FindAdmissionSample(queued, "oldest_wait_seconds", {priority});
        const auto second = FindAdmissionSample(aged, "oldest_wait_seconds", {priority});
        EXPECT_TRUE(first.has_value() && second.has_value() && *second > *first);
    }
    cancellation.requestCancellation();
    EXPECT_THROW(folly::coro::blockingWait(std::move(urgent_cancelled)), folly::OperationCancelled);
    EXPECT_THROW(folly::coro::blockingWait(std::move(high_cancelled)), folly::OperationCancelled);
    EXPECT_THROW(folly::coro::blockingWait(std::move(low_cancelled)), folly::OperationCancelled);
    running.Release();
    auto urgent_lease = folly::coro::blockingWait(std::move(urgent_admitted));
    EXPECT_FALSE(high_admitted.isReady());
    urgent_lease.Release();
    auto high_lease = folly::coro::blockingWait(std::move(high_admitted));
    EXPECT_FALSE(low_admitted.isReady());
    high_lease.Release();
    auto low_lease = folly::coro::blockingWait(std::move(low_admitted));
    low_lease.Release();

    const auto after = ScrapeAdmissionMetrics();
    for (const auto priority : {"priority=\"urgent\"", "priority=\"high\"", "priority=\"low\""}) {
        EXPECT_EQ(FindAdmissionSample(after, "pending_requests", {priority}), 0);
        EXPECT_EQ(FindAdmissionSample(after, "oldest_wait_seconds", {priority}), 0);
        for (const auto outcome : {"outcome=\"admitted\"", "outcome=\"cancelled\""}) {
            const auto start = FindAdmissionSample(before, "queue_wait_seconds_count", {priority, outcome});
            const auto end = FindAdmissionSample(after, "queue_wait_seconds_count", {priority, outcome});
            EXPECT_TRUE(start.has_value() && end.has_value() && *end == *start + 1);
            const auto start_sum = FindAdmissionSample(before, "queue_wait_seconds_sum", {priority, outcome});
            const auto end_sum = FindAdmissionSample(after, "queue_wait_seconds_sum", {priority, outcome});
            EXPECT_TRUE(start_sum.has_value() && end_sum.has_value() && *end_sum > *start_sum);
            EXPECT_EQ(FindAdmissionSample(after, "queue_wait_seconds_bucket", {priority, outcome, "le=\"+Inf\""}), end);
        }
    }
}

TEST_F(LoadAdmissionControllerAsyncTest, MetricsExcludeRequestsThatNeverQueue) {
    budget_.SetCapacitySlots(1);
    const auto before = ScrapeAdmissionMetrics();
    for (const auto priority : {LoadSchedulingPriority::High, LoadSchedulingPriority::Low}) {
        budget_.Acquire({1, 1}, priority);
        EXPECT_FALSE(budget_.TryAcquire({1, 1}, priority));
        budget_.Release({1, 1});
        ASSERT_TRUE(budget_.TryAcquire({1, 1}, priority));
        budget_.Release({1, 1});
        auto lease = folly::coro::blockingWait(budget_.AcquireAsync({1, 1}, priority));
        folly::CancellationSource cancellation;
        cancellation.requestCancellation();
        EXPECT_FALSE(budget_.AcquireUntil({1, 1}, priority, cancellation.getToken()));
        EXPECT_THROW(folly::coro::blockingWait(budget_.AcquireAsync({1, 1}, priority, cancellation.getToken())),
                     folly::OperationCancelled);
        lease.Release();
    }
    const auto after = ScrapeAdmissionMetrics();
    for (const auto priority : {"priority=\"high\"", "priority=\"low\""}) {
        for (const auto outcome : {"outcome=\"admitted\"", "outcome=\"cancelled\""}) {
            const auto start = FindAdmissionSample(before, "queue_wait_seconds_count", {priority, outcome});
            ASSERT_TRUE(start.has_value());
            EXPECT_EQ(FindAdmissionSample(after, "queue_wait_seconds_count", {priority, outcome}), start);
        }
    }
}

TEST_F(LoadAdmissionControllerAsyncTest, MetricsCountBlockingQueueOutcomes) {
    budget_.SetCapacitySlots(1);
    const auto before = ScrapeAdmissionMetrics();
    for (const bool cancel : {false, true}) {
        auto running = folly::coro::blockingWait(budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High));
        folly::CancellationSource cancellation;
        auto waiter = std::async(std::launch::async, [&] {
            const bool admitted = budget_.AcquireUntil({1, 1}, LoadSchedulingPriority::High, cancellation.getToken());
            if (admitted) {
                budget_.Release({1, 1});
            }
            return admitted;
        });
        bool queued = false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (std::chrono::steady_clock::now() < deadline) {
            if (FindAdmissionSample(ScrapeAdmissionMetrics(), "pending_requests", {"priority=\"high\""}) == 1) {
                queued = true;
                break;
            }
            std::this_thread::yield();
        }
        if (cancel || !queued) {
            cancellation.requestCancellation();
        } else {
            budget_.SetCapacitySlots(2);
        }
        EXPECT_TRUE(queued);
        EXPECT_EQ(waiter.get(), !cancel && queued);
        running.Release();
        budget_.SetCapacitySlots(1);
    }
    const auto after = ScrapeAdmissionMetrics();
    for (const auto outcome : {"outcome=\"admitted\"", "outcome=\"cancelled\""}) {
        const auto start = FindAdmissionSample(before, "queue_wait_seconds_count", {"priority=\"high\"", outcome});
        const auto end = FindAdmissionSample(after, "queue_wait_seconds_count", {"priority=\"high\"", outcome});
        EXPECT_TRUE(start.has_value() && end.has_value() && *end == *start + 1);
    }
}

TEST_F(LoadAdmissionControllerAsyncTest, SlotsLimitAdmissionWithUnlimitedBytes) {
    budget_.SetCapacitySlots(1);
    auto first = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High);
    auto lease = folly::coro::blockingWait(std::move(first));
    auto waiting = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High);
    EXPECT_FALSE(waiting.isReady());
    lease.Release();
    ASSERT_TRUE(waiting.isReady());
    auto next = folly::coro::blockingWait(std::move(waiting));
    next.Release();
    budget_.SetCapacitySlots(0);
}

TEST_F(LoadAdmissionControllerAsyncTest, SlotLeaseReleasesWhenBytesAreZero) {
    budget_.SetCapacitySlots(1);
    {
        auto lease = folly::coro::blockingWait(budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High));
        EXPECT_FALSE(budget_.TryAcquire({0, 1}, LoadSchedulingPriority::High));
    }
    ASSERT_TRUE(budget_.TryAcquire({0, 1}, LoadSchedulingPriority::High));
    budget_.Release({0, 1});
}

TEST_F(LoadAdmissionControllerAsyncTest, MoveTransfersBothResourcesExactlyOnce) {
    budget_.SetCapacityBytes(10);
    budget_.SetCapacitySlots(2);
    auto first = folly::coro::blockingWait(budget_.AcquireAsync({4, 1}, LoadSchedulingPriority::High));
    auto second = folly::coro::blockingWait(budget_.AcquireAsync({6, 1}, LoadSchedulingPriority::High));
    LoadAdmissionLease moved(std::move(first));
    first.Release();
    EXPECT_FALSE(budget_.TryAcquire({0, 1}, LoadSchedulingPriority::High));
    second = std::move(moved);
    moved.Release();
    ASSERT_TRUE(budget_.TryAcquire({6, 1}, LoadSchedulingPriority::High));
    budget_.Release({6, 1});
    second.Release();
    second.Release();
    ASSERT_TRUE(budget_.TryAcquire({10, 2}, LoadSchedulingPriority::High));
    budget_.Release({10, 2});
}

TEST_F(LoadAdmissionControllerAsyncTest, ByteWaiterDoesNotReserveSlots) {
    budget_.SetCapacityBytes(10);
    budget_.SetCapacitySlots(2);
    auto running = folly::coro::blockingWait(budget_.AcquireAsync({10, 1}, LoadSchedulingPriority::High));
    folly::CancellationSource cancellation;
    auto waiting = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::Low, cancellation.getToken());
    ASSERT_FALSE(waiting.isReady());
    // High priority may bypass the low waiter and use the remaining slot.
    ASSERT_TRUE(budget_.TryAcquire({0, 1}, LoadSchedulingPriority::High));
    budget_.Release({0, 1});
    cancellation.requestCancellation();
    EXPECT_THROW(folly::coro::blockingWait(std::move(waiting)), folly::OperationCancelled);
}

TEST_F(LoadAdmissionControllerAsyncTest, SlotWaiterDoesNotReserveBytes) {
    budget_.SetCapacityBytes(10);
    budget_.SetCapacitySlots(1);
    auto running = folly::coro::blockingWait(budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High));
    folly::CancellationSource cancellation;
    auto waiting = budget_.AcquireAsync({9, 1}, LoadSchedulingPriority::Low, cancellation.getToken());
    ASSERT_FALSE(waiting.isReady());
    ASSERT_TRUE(budget_.TryAcquire({9, 0}, LoadSchedulingPriority::High));
    budget_.Release({9, 0});
    cancellation.requestCancellation();
    EXPECT_THROW(folly::coro::blockingWait(std::move(waiting)), folly::OperationCancelled);
}

TEST_F(LoadAdmissionControllerAsyncTest, OversizedBytesCannotBypassSlots) {
    budget_.SetCapacityBytes(10);
    budget_.SetCapacitySlots(1);
    auto running = folly::coro::blockingWait(budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High));
    auto oversized = budget_.AcquireAsync({11, 1}, LoadSchedulingPriority::High);
    EXPECT_FALSE(oversized.isReady());
    running.Release();
    ASSERT_TRUE(oversized.isReady());
    auto lease = folly::coro::blockingWait(std::move(oversized));
    EXPECT_FALSE(budget_.TryAcquire({1, 0}, LoadSchedulingPriority::High));
}

TEST_F(LoadAdmissionControllerAsyncTest, CapacityUpdatesRespectBothDimensions) {
    budget_.SetCapacityBytes(1);
    budget_.SetCapacitySlots(1);
    auto running = folly::coro::blockingWait(budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High));
    auto waiting = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High);
    budget_.SetCapacityBytes(2);
    EXPECT_FALSE(waiting.isReady());
    budget_.SetCapacitySlots(2);
    EXPECT_EQ(budget_.CapacitySlots(), 2);
    ASSERT_TRUE(waiting.isReady());
    auto lease = folly::coro::blockingWait(std::move(waiting));
}

TEST_F(LoadAdmissionControllerAsyncTest, ShrinkingSlotsWaitsForInflightWork) {
    budget_.SetCapacitySlots(0);
    auto first = folly::coro::blockingWait(budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High));
    auto second = folly::coro::blockingWait(budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High));
    budget_.SetCapacitySlots(1);
    auto waiting = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High);
    EXPECT_FALSE(waiting.isReady());
    first.Release();
    EXPECT_FALSE(waiting.isReady());
    second.Release();
    ASSERT_TRUE(waiting.isReady());
    auto lease = folly::coro::blockingWait(std::move(waiting));
}

TEST_F(LoadAdmissionControllerAsyncTest, DisablingSlotsWakesWaiters) {
    budget_.SetCapacitySlots(1);
    auto running = folly::coro::blockingWait(budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High));
    auto waiting = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High);
    ASSERT_FALSE(waiting.isReady());
    budget_.SetCapacitySlots(0);
    ASSERT_TRUE(waiting.isReady());
    auto lease = folly::coro::blockingWait(std::move(waiting));
}

TEST_F(LoadAdmissionControllerAsyncTest, CancellingSlotQueueHeadPreservesFifo) {
    budget_.SetCapacitySlots(2);
    auto running = folly::coro::blockingWait(budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High));
    folly::CancellationSource cancellation;
    auto head = budget_.AcquireAsync({1, 2}, LoadSchedulingPriority::High, cancellation.getToken());
    auto next = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High);
    auto low = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::Low);
    EXPECT_FALSE(next.isReady());
    EXPECT_FALSE(low.isReady());
    cancellation.requestCancellation();
    EXPECT_THROW(folly::coro::blockingWait(std::move(head)), folly::OperationCancelled);
    ASSERT_TRUE(next.isReady());
    EXPECT_FALSE(low.isReady());
    auto next_lease = folly::coro::blockingWait(std::move(next));
    next_lease.Release();
    ASSERT_TRUE(low.isReady());
    auto low_lease = folly::coro::blockingWait(std::move(low));
}

TEST_F(LoadAdmissionControllerAsyncTest, WeightedSlotsWaitForSufficientCapacity) {
    budget_.SetCapacitySlots(1);
    auto waiting = budget_.AcquireAsync({1, 2}, LoadSchedulingPriority::High);
    EXPECT_FALSE(waiting.isReady());
    budget_.SetCapacitySlots(2);
    ASSERT_TRUE(waiting.isReady());
    auto lease = folly::coro::blockingWait(std::move(waiting));
    EXPECT_FALSE(budget_.TryAcquire({0, 1}, LoadSchedulingPriority::High));
}

TEST_F(LoadAdmissionControllerAsyncTest, AcquiresAndReleasesWithLease) {
    budget_.SetCapacityBytes(1);

    auto first = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High);
    ASSERT_TRUE(first.isReady());
    auto first_lease = folly::coro::blockingWait(std::move(first));

    auto waiting = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::Low);
    EXPECT_FALSE(waiting.isReady());

    first_lease.Release();
    ASSERT_TRUE(waiting.isReady());
    auto waiting_lease = folly::coro::blockingWait(std::move(waiting));
    waiting_lease.Release();
}

TEST_F(LoadAdmissionControllerAsyncTest, LeaseDestructorReleasesBudget) {
    budget_.SetCapacityBytes(1);

    {
        auto acquired = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High);
        auto lease = folly::coro::blockingWait(std::move(acquired));
        EXPECT_FALSE(budget_.TryAcquire({1, 1}, LoadSchedulingPriority::High));
    }

    EXPECT_TRUE(budget_.TryAcquire({1, 1}, LoadSchedulingPriority::High));
    budget_.Release({1, 1});
}

TEST_F(LoadAdmissionControllerAsyncTest, WeightedRoundsIncludeUrgent) {
    budget_.SetCapacitySlots(1);
    auto running = folly::coro::blockingWait(budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High));

    const auto restore = folly::makeGuard([] { SetLoadSchedulingWeights(32, 8, 1); });
    constexpr std::array priorities{LoadSchedulingPriority::Urgent, LoadSchedulingPriority::High,
                                    LoadSchedulingPriority::Low};
    for (const auto weights :
         {std::array<size_t, 3>{32, 8, 1}, std::array<size_t, 3>{2, 3, 1}, std::array<size_t, 3>{1, 1, 1}}) {
        SetLoadSchedulingWeights(weights[0], weights[1], weights[2]);
        std::array<std::vector<AsyncAcquireReturn>, 3> pending;
        for (size_t priority = 0; priority < 3; ++priority) {
            for (size_t i = 0; i < weights[priority] * 2; ++i) {
                pending[priority].push_back(budget_.AcquireAsync({0, 1}, priorities[priority], {}, i + 1));
            }
        }
        std::array<size_t, 3> next{};
        running.Release();
        for (int round = 0; round < 2; ++round) {
            for (size_t priority = 0; priority < 3; ++priority) {
                for (size_t i = 0; i < weights[priority]; ++i) {
                    for (size_t other = 0; other < 3; ++other) {
                        if (next[other] < pending[other].size()) {
                            ASSERT_EQ(pending[other][next[other]].isReady(), other == priority);
                        }
                    }
                    running = folly::coro::blockingWait(std::move(pending[priority][next[priority]++]));
                    if (round != 1 || priority != 2 || i != weights[2] - 1) {
                        running.Release();
                    }
                }
            }
        }
    }
}

TEST_F(LoadAdmissionControllerAsyncTest, CancelDoesNotSpendUrgentQuota) {
    budget_.SetSchedulingWeights({1, 1, 1});

    budget_.SetCapacitySlots(1);
    auto running = folly::coro::blockingWait(budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High));
    folly::CancellationSource cancel;
    auto cancelled = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Urgent, cancel.getToken(), 1);
    auto urgent = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Urgent, {}, 2);
    auto high = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High);
    cancel.requestCancellation();
    EXPECT_THROW(folly::coro::blockingWait(std::move(cancelled)), folly::OperationCancelled);
    running.Release();
    EXPECT_TRUE(urgent.isReady());
    EXPECT_FALSE(high.isReady());
    folly::coro::blockingWait(std::move(urgent)).Release();
    EXPECT_TRUE(high.isReady());
    folly::coro::blockingWait(std::move(high)).Release();
}

TEST_F(LoadAdmissionControllerAsyncTest, CancellingLastWaiterRestoresFullUrgentQuota) {
    budget_.SetCapacitySlots(1);
    budget_.SetSchedulingWeights({2, 1, 1});
    auto running = folly::coro::blockingWait(budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High));
    auto first = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Urgent);
    folly::CancellationSource cancel;
    auto last = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Urgent, cancel.getToken());

    // Spend one Urgent turn, then empty the queue without freeing the slot.
    running.Release();
    ASSERT_TRUE(first.isReady());
    auto lease = folly::coro::blockingWait(std::move(first));
    ASSERT_FALSE(last.isReady());
    cancel.requestCancellation();
    ASSERT_TRUE(last.isReady());
    EXPECT_THROW(folly::coro::blockingWait(std::move(last)), folly::OperationCancelled);

    // Queue the whole burst before releasing the slot so no idle admission can reset the round.
    auto high = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High);
    auto u1 = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Urgent);
    auto u2 = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Urgent);
    auto u3 = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Urgent);
    lease.Release();
    ASSERT_TRUE(u1.isReady());
    folly::coro::blockingWait(std::move(u1)).Release();
    ASSERT_TRUE(u2.isReady());
    EXPECT_FALSE(high.isReady());
    folly::coro::blockingWait(std::move(u2)).Release();
    ASSERT_TRUE(high.isReady());
    EXPECT_FALSE(u3.isReady());
    folly::coro::blockingWait(std::move(high)).Release();
    ASSERT_TRUE(u3.isReady());
    folly::coro::blockingWait(std::move(u3)).Release();
}

TEST_F(LoadAdmissionControllerAsyncTest, SelectedHeadRetainsTurnUntilCapacityOrCancellation) {
    budget_.SetSchedulingWeights({1, 1, 1});

    budget_.SetCapacitySlots(2);
    budget_.SetCapacityBytes(10);
    auto running = folly::coro::blockingWait(budget_.AcquireAsync({10, 1}, LoadSchedulingPriority::High));
    folly::CancellationSource cancel;
    auto urgent = budget_.AcquireAsync({1, 2}, LoadSchedulingPriority::Urgent, cancel.getToken(), 1);
    auto high = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High);
    budget_.NotifyCapacityUpdated();
    EXPECT_FALSE(urgent.isReady());
    EXPECT_FALSE(high.isReady());
    EXPECT_FALSE(budget_.TryAcquire({0, 1}, LoadSchedulingPriority::Low));
    // Cancelling the resource-blocked selected head makes another class runnable.
    cancel.requestCancellation();
    EXPECT_THROW(folly::coro::blockingWait(std::move(urgent)), folly::OperationCancelled);
    EXPECT_TRUE(high.isReady());
    auto high_lease = folly::coro::blockingWait(std::move(high));
    auto low = budget_.AcquireAsync({11, 2}, LoadSchedulingPriority::Low);
    running.Release();
    EXPECT_FALSE(low.isReady());  // Oversize bytes still obey the joint slot limit.
    high_lease.Release();
    EXPECT_TRUE(low.isReady());
    folly::coro::blockingWait(std::move(low)).Release();
}

TEST_F(LoadAdmissionControllerAsyncTest, UrgentSequenceAndFifoSurviveCancellation) {
    budget_.SetCapacitySlots(1);
    auto running = folly::coro::blockingWait(budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High));
    auto later = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Urgent, {}, 20);
    auto first = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Urgent, {}, 10);
    folly::CancellationSource cancel;
    auto cancelled = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Urgent, cancel.getToken(), 10);
    auto tie = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Urgent, {}, 10);
    auto unspecified = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Urgent);
    cancel.requestCancellation();
    EXPECT_THROW(folly::coro::blockingWait(std::move(cancelled)), folly::OperationCancelled);
    running.Release();
    EXPECT_TRUE(first.isReady());
    EXPECT_FALSE(tie.isReady());
    folly::coro::blockingWait(std::move(first)).Release();
    EXPECT_TRUE(tie.isReady());
    EXPECT_FALSE(later.isReady());
    folly::coro::blockingWait(std::move(tie)).Release();
    EXPECT_TRUE(later.isReady());
    EXPECT_FALSE(unspecified.isReady());
    folly::coro::blockingWait(std::move(later)).Release();
    EXPECT_TRUE(unspecified.isReady());
    folly::coro::blockingWait(std::move(unspecified)).Release();
}

TEST_F(LoadAdmissionControllerAsyncTest, EmptyUrgentClassKeepsHighLowShares) {
    budget_.SetCapacitySlots(1);
    // A zero weight restores the default 8:1 split between High and Low.
    budget_.SetSchedulingWeights({2, 0, 3});
    auto running = folly::coro::blockingWait(budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High));
    std::vector<AsyncAcquireReturn> high;
    for (int i = 0; i < 9; ++i) {
        high.push_back(budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High));
    }
    auto low = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Low);
    running.Release();
    for (int i = 0; i < 8; ++i) {
        EXPECT_TRUE(high[i].isReady());
        EXPECT_FALSE(low.isReady());
        folly::coro::blockingWait(std::move(high[i])).Release();
    }
    EXPECT_TRUE(low.isReady());
    EXPECT_FALSE(high[8].isReady());
    folly::coro::blockingWait(std::move(low)).Release();
    folly::coro::blockingWait(std::move(high[8])).Release();
}

TEST_F(LoadAdmissionControllerAsyncTest, NewArrivalsCannotStealPendingClassTurns) {
    budget_.SetCapacitySlots(1);
    budget_.SetSchedulingWeights({1, 1, 1});

    auto running = folly::coro::blockingWait(budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High));
    auto u1 = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Urgent, {}, 1);
    auto u2 = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Urgent, {}, 2);
    auto h1 = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High, {}, 1);
    auto h2 = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High, {}, 20);
    auto l1 = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Low, {}, 1);
    auto l2 = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Low, {}, 2);
    running.Release();
    for (int i = 0; i < 100; ++i) {
        // Zero-slot probes fit, but cannot bypass numbered pending work or steal a turn.
        EXPECT_FALSE(budget_.TryAcquire({0, 0}, LoadSchedulingPriority::Urgent));
        EXPECT_FALSE(budget_.TryAcquire({0, 0}, LoadSchedulingPriority::Low));
    }
    auto new_urgent = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Urgent);
    auto new_high = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High, {}, 10);
    const std::array order{&u1, &h1, &l1, &u2, &new_high, &l2, &new_urgent, &h2};
    for (size_t i = 0; i < order.size(); ++i) {
        for (size_t j = i; j < order.size(); ++j) {
            EXPECT_EQ(order[j]->isReady(), i == j);
        }
        folly::coro::blockingWait(std::move(*order[i])).Release();
    }
}

TEST_F(LoadAdmissionControllerAsyncTest, ImmediateAdmissionWakesNextQuotaClass) {
    budget_.SetCapacitySlots(1);
    budget_.SetSchedulingWeights({1, 1, 1});

    folly::CancellationSource cancel;
    auto blocked = budget_.AcquireAsync({0, 2}, LoadSchedulingPriority::Urgent, cancel.getToken(), 2);
    auto high = budget_.AcquireAsync({0, 0}, LoadSchedulingPriority::High);
    EXPECT_FALSE(high.isReady());
    // Older same-class work may bypass the newer resource-blocked head. Spending
    // the last Urgent credit must wake High without waiting for this lease to release.
    auto older = budget_.AcquireAsync({0, 0}, LoadSchedulingPriority::Urgent, {}, 1);
    EXPECT_TRUE(older.isReady());
    EXPECT_TRUE(high.isReady());
    folly::coro::blockingWait(std::move(high)).Release();
    folly::coro::blockingWait(std::move(older)).Release();
    cancel.requestCancellation();
    EXPECT_THROW(folly::coro::blockingWait(std::move(blocked)), folly::OperationCancelled);
}

TEST(LoadSchedulingPriorityTest, RuntimeValuesMatchHighLowAndUrgent) {
    EXPECT_EQ(static_cast<int>(LoadSchedulingPriority::High), 0);
    EXPECT_EQ(static_cast<int>(LoadSchedulingPriority::Low), 1);
    EXPECT_EQ(static_cast<int>(LoadSchedulingPriority::Urgent), 2);
}

TEST(LoadSchedulingPriorityTest, ResolvePriorityUsesFallbackOnlyWithoutRuntimePriority) {
    using Priority = LoadSchedulingPriority;
    EXPECT_EQ(LoadAdmissionController::ResolvePriority(nullptr), Priority::High);
    EXPECT_EQ(LoadAdmissionController::ResolvePriority(nullptr, Priority::Low), Priority::Low);

    OpContext ctx;
    EXPECT_EQ(LoadAdmissionController::ResolvePriority(&ctx), Priority::High);
    EXPECT_EQ(LoadAdmissionController::ResolvePriority(&ctx, Priority::Low), Priority::Low);
    ctx.runtime_load_priority = LoadSchedulingPriority::High;
    EXPECT_EQ(LoadAdmissionController::ResolvePriority(&ctx, Priority::Low), Priority::High);
    ctx.runtime_load_priority = LoadSchedulingPriority::Low;
    EXPECT_EQ(LoadAdmissionController::ResolvePriority(&ctx), Priority::Low);
    ctx.runtime_load_priority = LoadSchedulingPriority::Urgent;
    EXPECT_EQ(LoadAdmissionController::ResolvePriority(&ctx, Priority::Low), Priority::Urgent);
}

TEST_F(LoadAdmissionControllerAsyncTest, OpContextDispatchesPriorityAndSequence) {
    budget_.SetCapacitySlots(1);
    auto running = folly::coro::blockingWait(budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High));
    OpContext low_ctx({}, 1);
    low_ctx.runtime_load_priority = LoadSchedulingPriority::Low;
    OpContext high_ctx({}, 20);
    high_ctx.runtime_load_priority = LoadSchedulingPriority::High;
    const OpContext default_ctx({}, 10);
    OpContext urgent_ctx({}, 30);
    urgent_ctx.runtime_load_priority = LoadSchedulingPriority::Urgent;

    auto low = budget_.AcquireAsync({0, 1}, &low_ctx);
    auto unsequenced = budget_.AcquireAsync({0, 1}, nullptr);
    auto high = budget_.AcquireAsync({0, 1}, &high_ctx);
    auto middle = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High, {}, 15);
    auto earlier = budget_.AcquireAsync({0, 1}, &default_ctx);
    auto urgent = budget_.AcquireAsync({0, 1}, &urgent_ctx);

    running.Release();
    for (auto* next : {&urgent, &earlier, &middle, &high, &unsequenced, &low}) {
        ASSERT_TRUE(next->isReady());
        folly::coro::blockingWait(std::move(*next)).Release();
    }
}

TEST_F(LoadAdmissionControllerAsyncTest, OpContextForwardsCancellationWithoutRetainingContext) {
    budget_.SetCapacityBytes(1);
    auto running = folly::coro::blockingWait(budget_.AcquireAsync({1, 1}, nullptr));
    folly::CancellationSource cancel;
    auto waiting = [&] {
        const OpContext ctx(cancel.getToken());
        return budget_.AcquireAsync({1, 1}, &ctx);
    }();
    ASSERT_FALSE(waiting.isReady());
    cancel.requestCancellation();
    ASSERT_TRUE(waiting.isReady());
    EXPECT_THROW(folly::coro::blockingWait(std::move(waiting)), folly::OperationCancelled);

    running.Release();
    const OpContext cancelled(cancel.getToken());
    EXPECT_THROW(folly::coro::blockingWait(budget_.AcquireAsync({1, 1}, &cancelled)), folly::OperationCancelled);
}

TEST_F(LoadAdmissionControllerAsyncTest, OrdersSequencesAndCancelsSortedWaiter) {
    budget_.SetCapacityBytes(1);
    auto running = folly::coro::blockingWait(budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High));
    auto low = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::Low, {}, 1);
    auto newer = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High, {}, 30);
    folly::CancellationSource cancel;
    auto cancelled = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High, cancel.getToken(), 20);
    auto older = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High, {}, 10);
    auto equal = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High, {}, 10);
    auto unspecified = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High);
    cancel.requestCancellation();
    EXPECT_THROW(folly::coro::blockingWait(std::move(cancelled)), folly::OperationCancelled);
    running.Release();
    EXPECT_TRUE(older.isReady());
    EXPECT_FALSE(equal.isReady());
    EXPECT_FALSE(newer.isReady());
    EXPECT_FALSE(low.isReady());
    folly::coro::blockingWait(std::move(older)).Release();
    EXPECT_TRUE(equal.isReady());
    EXPECT_FALSE(newer.isReady());
    folly::coro::blockingWait(std::move(equal)).Release();
    EXPECT_TRUE(newer.isReady());
    EXPECT_FALSE(unspecified.isReady());
    folly::coro::blockingWait(std::move(newer)).Release();
    EXPECT_TRUE(unspecified.isReady());
    EXPECT_FALSE(low.isReady());
    folly::coro::blockingWait(std::move(unspecified)).Release();
    EXPECT_TRUE(low.isReady());
    folly::coro::blockingWait(std::move(low)).Release();
}

TEST_F(LoadAdmissionControllerAsyncTest, OlderSequenceCanUseAvailableCapacity) {
    budget_.SetCapacitySlots(1);
    folly::CancellationSource cancel;
    auto newer = budget_.AcquireAsync({0, 2}, LoadSchedulingPriority::High, cancel.getToken(), 20);
    // A newer, oversized waiter must not block an older load that can run now.
    auto older = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High, {}, 10);
    EXPECT_TRUE(older.isReady());
    EXPECT_FALSE(newer.isReady());
    cancel.requestCancellation();
    EXPECT_THROW(folly::coro::blockingWait(std::move(newer)), folly::OperationCancelled);
    folly::coro::blockingWait(std::move(older)).Release();
}

TEST_F(LoadAdmissionControllerAsyncTest, GrantsHighPriorityBeforeLowPriority) {
    budget_.SetCapacityBytes(1);

    auto running = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::Low);
    auto running_lease = folly::coro::blockingWait(std::move(running));
    auto low_waiting = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::Low);
    auto high_waiting = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High);

    running_lease.Release();
    EXPECT_TRUE(high_waiting.isReady());
    EXPECT_FALSE(low_waiting.isReady());

    auto high_lease = folly::coro::blockingWait(std::move(high_waiting));
    high_lease.Release();
    ASSERT_TRUE(low_waiting.isReady());
    auto low_lease = folly::coro::blockingWait(std::move(low_waiting));
    low_lease.Release();
}

TEST_F(LoadAdmissionControllerAsyncTest, CancelsPendingAdmission) {
    budget_.SetCapacityBytes(1);

    auto running = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High);
    auto running_lease = folly::coro::blockingWait(std::move(running));
    folly::CancellationSource cancellation_source;
    auto waiting = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High, cancellation_source.getToken());
    ASSERT_FALSE(waiting.isReady());

    cancellation_source.requestCancellation();

    ASSERT_TRUE(waiting.isReady());
    EXPECT_THROW(folly::coro::blockingWait(std::move(waiting)), folly::OperationCancelled);
    running_lease.Release();
}

TEST_F(LoadAdmissionControllerAsyncTest, RejectsPreCancelledAdmission) {
    folly::CancellationSource cancellation_source;
    cancellation_source.requestCancellation();

    auto cancelled = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High, cancellation_source.getToken());

    ASSERT_TRUE(cancelled.isReady());
    EXPECT_THROW(folly::coro::blockingWait(std::move(cancelled)), folly::OperationCancelled);
    EXPECT_TRUE(budget_.TryAcquire({1, 1}, LoadSchedulingPriority::High));
    budget_.Release({1, 1});
}

TEST_F(LoadAdmissionControllerAsyncTest, RejectsPreCancelledBlockingAdmissionWithAvailableCapacity) {
    budget_.SetCapacitySlots(1);
    folly::CancellationSource cancellation;
    cancellation.requestCancellation();

    EXPECT_FALSE(budget_.AcquireUntil({0, 1}, LoadSchedulingPriority::High, cancellation.getToken()));
    ASSERT_TRUE(budget_.TryAcquire({0, 1}, LoadSchedulingPriority::High));
    budget_.Release({0, 1});
}

TEST_F(LoadAdmissionControllerAsyncTest, UnconsumedImmediateFutureReleasesReservation) {
    budget_.SetCapacitySlots(1);
    folly::CancellationSource cancellation;
    {
        auto future = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High, cancellation.getToken());
        ASSERT_TRUE(future.isReady());
        cancellation.requestCancellation();
        EXPECT_FALSE(budget_.TryAcquire({0, 1}, LoadSchedulingPriority::High));
    }
    ASSERT_TRUE(budget_.TryAcquire({0, 1}, LoadSchedulingPriority::High));
    budget_.Release({0, 1});
}

TEST_F(LoadAdmissionControllerAsyncTest, BlockingAdmissionRacesWithCancellationAndRelease) {
    budget_.SetCapacitySlots(1);
    for (size_t i = 0; i < 100; ++i) {
        auto running = folly::coro::blockingWait(budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High));
        folly::CancellationSource cancellation;
        std::barrier start(3);
        auto waiter = std::async(std::launch::async, [&] {
            start.arrive_and_wait();
            const bool admitted = budget_.AcquireUntil({0, 1}, LoadSchedulingPriority::High, cancellation.getToken());
            if (admitted) {
                budget_.Release({0, 1});
            }
            return admitted;
        });
        std::thread cancel_thread([&] {
            start.arrive_and_wait();
            cancellation.requestCancellation();
        });
        start.arrive_and_wait();
        running.Release();
        cancel_thread.join();

        ASSERT_EQ(waiter.wait_for(std::chrono::seconds(2)), std::future_status::ready);
        waiter.get();
        ASSERT_TRUE(budget_.TryAcquire({0, 1}, LoadSchedulingPriority::High));
        budget_.Release({0, 1});
    }
}

TEST_F(LoadAdmissionControllerAsyncTest, SlotExpansionWakesBlockingAdmission) {
    budget_.SetCapacitySlots(1);
    auto running = folly::coro::blockingWait(budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High));
    folly::CancellationSource cancellation;
    auto waiter = std::async(std::launch::async, [&] {
        const bool admitted = budget_.AcquireUntil({0, 2}, LoadSchedulingPriority::High, cancellation.getToken());
        if (admitted) {
            budget_.Release({0, 2});
        }
        return admitted;
    });
    bool queued = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < deadline) {
        if (!budget_.TryAcquire({0, 0}, LoadSchedulingPriority::Low)) {
            queued = true;
            break;
        }
        budget_.Release({0, 0});
        std::this_thread::yield();
    }

    budget_.SetCapacitySlots(3);
    const auto status = waiter.wait_for(std::chrono::seconds(2));
    if (status != std::future_status::ready) {
        cancellation.requestCancellation();
    }
    ASSERT_EQ(waiter.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    EXPECT_TRUE(waiter.get());
    EXPECT_EQ(status, std::future_status::ready);
    EXPECT_TRUE(queued);
    running.Release();
    ASSERT_TRUE(budget_.TryAcquire({0, 3}, LoadSchedulingPriority::High));
    budget_.Release({0, 3});
}

TEST_F(LoadAdmissionControllerAsyncTest, CancellingQueueHeadAdmitsNextRequest) {
    budget_.SetCapacityBytes(10);

    auto running = budget_.AcquireAsync({5, 1}, LoadSchedulingPriority::High);
    auto running_lease = folly::coro::blockingWait(std::move(running));
    folly::CancellationSource cancellation_source;
    auto blocked_head = budget_.AcquireAsync({10, 1}, LoadSchedulingPriority::High, cancellation_source.getToken());
    auto fitting_next = budget_.AcquireAsync({5, 1}, LoadSchedulingPriority::High);
    ASSERT_FALSE(blocked_head.isReady());
    ASSERT_FALSE(fitting_next.isReady());

    cancellation_source.requestCancellation();

    ASSERT_TRUE(blocked_head.isReady());
    EXPECT_THROW(folly::coro::blockingWait(std::move(blocked_head)), folly::OperationCancelled);
    ASSERT_TRUE(fitting_next.isReady());
    auto fitting_lease = folly::coro::blockingWait(std::move(fitting_next));
    fitting_lease.Release();
    running_lease.Release();
}

TEST_F(LoadAdmissionControllerAsyncTest, ConsumerCancellationRemovesPendingQueueHead) {
    budget_.SetCapacityBytes(10);

    auto running = budget_.AcquireAsync({5, 1}, LoadSchedulingPriority::High);
    auto running_lease = folly::coro::blockingWait(std::move(running));
    auto blocked_head = budget_.AcquireAsync({10, 1}, LoadSchedulingPriority::High);
    auto fitting_next = budget_.AcquireAsync({5, 1}, LoadSchedulingPriority::High);
    ASSERT_FALSE(blocked_head.isReady());
    ASSERT_FALSE(fitting_next.isReady());

    folly::CancellationSource cancellation_source;
    folly::ManualExecutor executor;
    auto consumer = std::move(folly::coro::co_withCancellation(cancellation_source.getToken(),
                                                               AwaitAdmission(std::move(blocked_head))))
                        .semi()
                        .via(folly::getKeepAliveToken(&executor));
    executor.drain();
    ASSERT_FALSE(consumer.isReady());

    cancellation_source.requestCancellation();
    executor.drain();

    ASSERT_TRUE(consumer.isReady());
    EXPECT_THROW(std::move(consumer).get(), folly::OperationCancelled);
    executor.drain();
    ASSERT_TRUE(fitting_next.isReady());
    auto fitting_lease = folly::coro::blockingWait(std::move(fitting_next));
    fitting_lease.Release();
    running_lease.Release();
}

TEST_F(LoadAdmissionControllerAsyncTest, ConsumerCancellationAndReleaseRaceResolvesOnce) {
    budget_.SetCapacityBytes(0);
    budget_.SetCapacitySlots(1);

    for (size_t i = 0; i < 100; ++i) {
        auto running = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High);
        auto running_lease = folly::coro::blockingWait(std::move(running));
        auto waiting = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High);
        folly::CancellationSource cancellation_source;
        folly::ManualExecutor executor;
        auto consumer = std::move(folly::coro::co_withCancellation(cancellation_source.getToken(),
                                                                   AwaitAdmission(std::move(waiting))))
                            .semi()
                            .via(folly::getKeepAliveToken(&executor));
        executor.drain();
        ASSERT_FALSE(consumer.isReady());

        std::thread cancel_thread([&cancellation_source]() { cancellation_source.requestCancellation(); });
        running_lease.Release();
        cancel_thread.join();
        executor.drain();

        ASSERT_TRUE(consumer.isReady());
        try {
            auto waiting_lease = std::move(consumer).get();
            waiting_lease.Release();
        } catch (const folly::OperationCancelled&) {
        }
        executor.drain();

        ASSERT_TRUE(budget_.TryAcquire({1, 1}, LoadSchedulingPriority::High));
        budget_.Release({1, 1});
    }
}

TEST_F(LoadAdmissionControllerAsyncTest, ReleaseAndCancellationRaceResolvesOnce) {
    budget_.SetCapacityBytes(0);
    budget_.SetCapacitySlots(1);

    const auto before = ScrapeAdmissionMetrics();
    for (size_t i = 0; i < 100; ++i) {
        auto running = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High);
        auto running_lease = folly::coro::blockingWait(std::move(running));
        folly::CancellationSource cancellation_source;
        auto waiting = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High, cancellation_source.getToken());

        std::thread cancel_thread([&cancellation_source]() { cancellation_source.requestCancellation(); });
        running_lease.Release();
        cancel_thread.join();

        ASSERT_TRUE(waiting.isReady());
        try {
            auto waiting_lease = folly::coro::blockingWait(std::move(waiting));
            waiting_lease.Release();
        } catch (const folly::OperationCancelled&) {
        }

        ASSERT_TRUE(budget_.TryAcquire({1, 1}, LoadSchedulingPriority::High));
        budget_.Release({1, 1});
    }
    const auto after = ScrapeAdmissionMetrics();
    double resolved = 0;
    for (const auto outcome : {"outcome=\"admitted\"", "outcome=\"cancelled\""}) {
        const auto start = FindAdmissionSample(before, "queue_wait_seconds_count", {"priority=\"high\"", outcome});
        const auto end = FindAdmissionSample(after, "queue_wait_seconds_count", {"priority=\"high\"", outcome});
        ASSERT_TRUE(start.has_value());
        ASSERT_TRUE(end.has_value());
        resolved += *end - *start;
    }
    EXPECT_EQ(resolved, 100);
}

TEST_F(LoadAdmissionControllerAsyncTest, CapacityUpdateWakesPendingAdmission) {
    budget_.SetCapacityBytes(1);

    auto running = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High);
    auto running_lease = folly::coro::blockingWait(std::move(running));
    auto waiting = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High);
    ASSERT_FALSE(waiting.isReady());

    budget_.SetCapacityBytes(2);

    ASSERT_TRUE(waiting.isReady());
    auto waiting_lease = folly::coro::blockingWait(std::move(waiting));
    waiting_lease.Release();
    running_lease.Release();
}

TEST_F(LoadAdmissionControllerAsyncTest, ZeroCapacityIsUnlimited) {
    budget_.SetCapacityBytes(0);
    budget_.SetCapacitySlots(0);

    auto high = budget_.AcquireAsync({100, 1}, LoadSchedulingPriority::High);
    auto low = budget_.AcquireAsync({100, 1}, LoadSchedulingPriority::Low);

    ASSERT_TRUE(high.isReady());
    ASSERT_TRUE(low.isReady());
    auto high_lease = folly::coro::blockingWait(std::move(high));
    auto low_lease = folly::coro::blockingWait(std::move(low));
    high_lease.Release();
    low_lease.Release();
}

TEST_F(LoadAdmissionControllerAsyncTest, OversizedRequestRunsExclusively) {
    budget_.SetCapacityBytes(10);

    auto oversized = budget_.AcquireAsync({11, 1}, LoadSchedulingPriority::Low);
    ASSERT_TRUE(oversized.isReady());
    auto oversized_lease = folly::coro::blockingWait(std::move(oversized));
    auto waiting = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High);
    EXPECT_FALSE(waiting.isReady());

    oversized_lease.Release();
    ASSERT_TRUE(waiting.isReady());
    auto waiting_lease = folly::coro::blockingWait(std::move(waiting));
    waiting_lease.Release();
}

TEST_F(LoadAdmissionControllerAsyncTest, PromotionKeepsBatchFifoBehindExistingUrgentTies) {
    budget_.SetCapacitySlots(1);
    for (uint64_t sequence : {10, 0}) {
        auto held = folly::coro::blockingWait(budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High));
        auto urgent = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Urgent, {}, sequence);
        auto unsequenced = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Urgent);
        internal::LoadingUnit load(nullptr);
        auto promotion = load.Claim();
        auto binding = load.Bind();
        auto first = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Low, {}, sequence);
        auto second = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Low, {}, sequence);
        auto last = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Low);
        promotion->Promote();
        held.Release();
        ASSERT_TRUE(urgent.isReady());
        folly::coro::blockingWait(std::move(urgent)).Release();
        if (sequence == 0) {
            ASSERT_TRUE(unsequenced.isReady());
            folly::coro::blockingWait(std::move(unsequenced)).Release();
        }
        ASSERT_TRUE(first.isReady());
        EXPECT_FALSE(second.isReady());
        folly::coro::blockingWait(std::move(first)).Release();
        ASSERT_TRUE(second.isReady());
        folly::coro::blockingWait(std::move(second)).Release();
        if (sequence != 0) {
            ASSERT_TRUE(unsequenced.isReady());
            folly::coro::blockingWait(std::move(unsequenced)).Release();
        }
        ASSERT_TRUE(last.isReady());
        folly::coro::blockingWait(std::move(last)).Release();
    }
}

TEST_F(LoadAdmissionControllerAsyncTest, PromotionPreservesBlockedHeadTurn) {
    budget_.SetCapacityBytes(10);
    auto held = folly::coro::blockingWait(budget_.AcquireAsync({5, 0}, LoadSchedulingPriority::High));
    auto extra = folly::coro::blockingWait(budget_.AcquireAsync({2, 0}, LoadSchedulingPriority::High));
    internal::LoadingUnit load(nullptr);
    auto promotion = load.Claim();
    auto first = [&] {
        auto binding = load.Bind();
        return budget_.AcquireAsync({5, 0}, LoadSchedulingPriority::Low);
    }();
    auto next = budget_.AcquireAsync({10, 0}, LoadSchedulingPriority::Low);
    budget_.NotifyCapacityUpdated();  // Select Low with only three bytes free.
    promotion->Promote();
    extra.Release();
    EXPECT_TRUE(first.isReady());
    EXPECT_FALSE(next.isReady());
    held.Release();
}

TEST_F(LoadAdmissionControllerAsyncTest, CancellingTransferredHeadKeepsOriginalTurn) {
    budget_.SetCapacitySlots(1);
    auto held = folly::coro::blockingWait(budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High));
    folly::CancellationSource cancel;
    internal::LoadingUnit load(nullptr);
    auto promotion = load.Claim();
    auto first = [&] {
        auto binding = load.Bind();
        return budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Low, cancel.getToken());
    }();
    auto next = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Low);
    budget_.NotifyCapacityUpdated();
    promotion->Promote();
    auto urgent = budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::Urgent);
    cancel.requestCancellation();
    EXPECT_THROW(folly::coro::blockingWait(std::move(first)), folly::OperationCancelled);
    held.Release();
    ASSERT_TRUE(next.isReady());
    EXPECT_FALSE(urgent.isReady());
    folly::coro::blockingWait(std::move(next)).Release();
    EXPECT_TRUE(urgent.isReady());
}

TEST_F(LoadAdmissionControllerAsyncTest, BlockingAdmissionMovesOnceOnRepeatedPromotion) {
    budget_.SetCapacitySlots(1);
    auto held = folly::coro::blockingWait(budget_.AcquireAsync({0, 1}, LoadSchedulingPriority::High));
    internal::LoadingUnit load(nullptr);
    auto promotion = load.Claim();
    auto worker = std::async(std::launch::async, [&] {
        auto binding = load.Bind();
        return budget_.AcquireUntil({0, 1}, LoadSchedulingPriority::Low, {});
    });
    const auto pending = [](const char* label) {
        return FindAdmissionSample(ScrapeAdmissionMetrics(), "pending_requests", {label});
    };
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (pending("priority=\"low\"") != 1 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    EXPECT_EQ(pending("priority=\"low\""), 1);
    promotion->Promote();
    promotion->Promote();
    EXPECT_EQ(pending("priority=\"urgent\""), 1);
    EXPECT_EQ(pending("priority=\"low\""), 0);
    held.Release();
    ASSERT_TRUE(worker.get());
    budget_.Release({0, 1});
}

TEST_F(LoadAdmissionControllerAsyncTest, LegacyTryAcquireCannotBypassGrantedAsyncWaiter) {
    budget_.SetCapacityBytes(1);

    auto running = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::Low);
    auto running_lease = folly::coro::blockingWait(std::move(running));
    auto waiting = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High);
    ASSERT_FALSE(waiting.isReady());

    running_lease.Release();

    ASSERT_TRUE(waiting.isReady());
    EXPECT_FALSE(budget_.TryAcquire({1, 1}, LoadSchedulingPriority::High));
    auto waiting_lease = folly::coro::blockingWait(std::move(waiting));
    waiting_lease.Release();
    EXPECT_TRUE(budget_.TryAcquire({1, 1}, LoadSchedulingPriority::High));
    budget_.Release({1, 1});
}

TEST_F(LoadAdmissionControllerAsyncTest, HighPriorityLegacyAdmissionBypassesQueuedLowWaiter) {
    budget_.SetCapacityBytes(2);

    auto running = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::Low);
    auto running_lease = folly::coro::blockingWait(std::move(running));
    auto low_waiting = budget_.AcquireAsync({2, 1}, LoadSchedulingPriority::Low);
    ASSERT_FALSE(low_waiting.isReady());

    folly::CancellationToken token;
    EXPECT_TRUE(budget_.AcquireUntil({1, 1}, LoadSchedulingPriority::High, token));
    budget_.Release({1, 1});
    running_lease.Release();

    ASSERT_TRUE(low_waiting.isReady());
    auto low_lease = folly::coro::blockingWait(std::move(low_waiting));
    low_lease.Release();
}

TEST_F(LoadAdmissionControllerAsyncTest, LowPriorityLegacyAdmissionCannotBypassQueuedLowWaiter) {
    budget_.SetCapacityBytes(2);

    auto running = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::Low);
    auto running_lease = folly::coro::blockingWait(std::move(running));
    auto low_waiting = budget_.AcquireAsync({2, 1}, LoadSchedulingPriority::Low);
    ASSERT_FALSE(low_waiting.isReady());

    EXPECT_FALSE(budget_.TryAcquire({1, 1}, LoadSchedulingPriority::Low));
    running_lease.Release();

    ASSERT_TRUE(low_waiting.isReady());
    auto low_lease = folly::coro::blockingWait(std::move(low_waiting));
    low_lease.Release();
}

TEST_F(LoadAdmissionControllerAsyncTest, QueuedHighLegacyAdmissionBlocksNewLowAsyncAdmission) {
    budget_.SetCapacityBytes(2);

    auto running = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::Low);
    auto running_lease = folly::coro::blockingWait(std::move(running));
    folly::CancellationSource cancellation_source;
    auto high_legacy = std::async(std::launch::async, [&, token = cancellation_source.getToken()]() {
        return budget_.AcquireUntil({2, 1}, LoadSchedulingPriority::High, token);
    });

    bool high_registered = false;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < deadline) {
        if (!budget_.TryAcquire({1, 1}, LoadSchedulingPriority::Low)) {
            high_registered = true;
            break;
        }
        budget_.Release({1, 1});
        std::this_thread::yield();
    }
    if (!high_registered) {
        cancellation_source.requestCancellation();
        ASSERT_EQ(high_legacy.wait_for(std::chrono::seconds(2)), std::future_status::ready);
        EXPECT_FALSE(high_legacy.get());
        FAIL() << "high-priority legacy waiter was not tracked";
    }

    auto low_waiting = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::Low);
    ASSERT_FALSE(low_waiting.isReady());
    running_lease.Release();

    auto high_status = high_legacy.wait_for(std::chrono::seconds(2));
    bool high_won = high_status == std::future_status::ready;
    if (!high_won && low_waiting.isReady()) {
        auto low_lease = folly::coro::blockingWait(std::move(low_waiting));
        low_lease.Release();
        high_status = high_legacy.wait_for(std::chrono::seconds(2));
    }

    ASSERT_EQ(high_status, std::future_status::ready);
    EXPECT_TRUE(high_legacy.get());
    budget_.Release({2, 1});
    EXPECT_TRUE(high_won);

    if (high_won) {
        ASSERT_TRUE(low_waiting.isReady());
        auto low_lease = folly::coro::blockingWait(std::move(low_waiting));
        low_lease.Release();
    }
}

TEST_F(LoadAdmissionControllerAsyncTest, BlockingAndAsyncAdmissionsShareSlotPriorityQueue) {
    budget_.SetCapacitySlots(2);

    auto running = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::Low);
    auto running_lease = folly::coro::blockingWait(std::move(running));
    folly::CancellationSource cancellation_source;
    auto high_legacy = std::async(std::launch::async, [&, token = cancellation_source.getToken()]() {
        return budget_.AcquireUntil({0, 2}, LoadSchedulingPriority::High, token);
    });

    bool high_registered = false;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < deadline) {
        if (!budget_.TryAcquire({1, 1}, LoadSchedulingPriority::Low)) {
            high_registered = true;
            break;
        }
        budget_.Release({1, 1});
        std::this_thread::yield();
    }
    if (!high_registered) {
        cancellation_source.requestCancellation();
        ASSERT_EQ(high_legacy.wait_for(std::chrono::seconds(2)), std::future_status::ready);
        EXPECT_FALSE(high_legacy.get());
        FAIL() << "high-priority legacy waiter was not tracked";
    }

    auto low_waiting = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::Low);
    ASSERT_FALSE(low_waiting.isReady());
    running_lease.Release();

    auto high_status = high_legacy.wait_for(std::chrono::seconds(2));
    bool high_won = high_status == std::future_status::ready;
    if (!high_won && low_waiting.isReady()) {
        auto low_lease = folly::coro::blockingWait(std::move(low_waiting));
        low_lease.Release();
        high_status = high_legacy.wait_for(std::chrono::seconds(2));
    }

    ASSERT_EQ(high_status, std::future_status::ready);
    EXPECT_TRUE(high_legacy.get());
    budget_.Release({0, 2});
    EXPECT_TRUE(high_won);

    if (high_won) {
        ASSERT_TRUE(low_waiting.isReady());
        auto low_lease = folly::coro::blockingWait(std::move(low_waiting));
        low_lease.Release();
    }
}

TEST_F(LoadAdmissionControllerAsyncTest, QueuedHighLegacyAdmissionBlocksLaterHighAdmissions) {
    budget_.SetCapacityBytes(2);

    auto running = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::Low);
    auto running_lease = folly::coro::blockingWait(std::move(running));
    folly::CancellationSource cancellation_source;
    auto high_legacy = std::async(std::launch::async, [&, token = cancellation_source.getToken()]() {
        return budget_.AcquireUntil({2, 1}, LoadSchedulingPriority::High, token);
    });

    bool high_registered = false;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < deadline) {
        if (!budget_.TryAcquire({1, 1}, LoadSchedulingPriority::Low)) {
            high_registered = true;
            break;
        }
        budget_.Release({1, 1});
        std::this_thread::yield();
    }
    if (!high_registered) {
        cancellation_source.requestCancellation();
        ASSERT_EQ(high_legacy.wait_for(std::chrono::seconds(2)), std::future_status::ready);
        EXPECT_FALSE(high_legacy.get());
        FAIL() << "high-priority legacy waiter was not tracked";
    }

    bool try_acquire_overtook = budget_.TryAcquire({1, 1}, LoadSchedulingPriority::High);
    if (try_acquire_overtook) {
        budget_.Release({1, 1});
    }
    auto high_async = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::High);
    bool async_overtook = high_async.isReady();
    if (async_overtook) {
        auto async_lease = folly::coro::blockingWait(std::move(high_async));
        async_lease.Release();
    }

    running_lease.Release();
    ASSERT_EQ(high_legacy.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    EXPECT_TRUE(high_legacy.get());
    budget_.Release({2, 1});

    EXPECT_FALSE(try_acquire_overtook);
    EXPECT_FALSE(async_overtook);
    if (!async_overtook) {
        ASSERT_TRUE(high_async.isReady());
        auto async_lease = folly::coro::blockingWait(std::move(high_async));
        async_lease.Release();
    }
}

TEST_F(LoadAdmissionControllerAsyncTest, CancellingHighLegacyAdmissionUnblocksLowAsyncAdmission) {
    budget_.SetCapacityBytes(2);

    auto running = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::Low);
    auto running_lease = folly::coro::blockingWait(std::move(running));
    folly::CancellationSource cancellation_source;
    auto high_legacy = std::async(std::launch::async, [&, token = cancellation_source.getToken()]() {
        return budget_.AcquireUntil({2, 1}, LoadSchedulingPriority::High, token);
    });

    bool high_registered = false;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < deadline) {
        if (!budget_.TryAcquire({1, 1}, LoadSchedulingPriority::Low)) {
            high_registered = true;
            break;
        }
        budget_.Release({1, 1});
        std::this_thread::yield();
    }
    if (!high_registered) {
        cancellation_source.requestCancellation();
        ASSERT_EQ(high_legacy.wait_for(std::chrono::seconds(2)), std::future_status::ready);
        EXPECT_FALSE(high_legacy.get());
        FAIL() << "high-priority legacy waiter was not tracked";
    }

    auto low_waiting = budget_.AcquireAsync({1, 1}, LoadSchedulingPriority::Low);
    ASSERT_FALSE(low_waiting.isReady());
    cancellation_source.requestCancellation();

    ASSERT_EQ(high_legacy.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    EXPECT_FALSE(high_legacy.get());
    ASSERT_TRUE(low_waiting.isReady());
    auto low_lease = folly::coro::blockingWait(std::move(low_waiting));
    low_lease.Release();
    running_lease.Release();
}

}  // namespace
}  // namespace milvus::cachinglayer
