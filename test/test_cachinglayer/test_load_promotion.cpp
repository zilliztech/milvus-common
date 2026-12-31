// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <folly/OperationCancelled.h>
#include <folly/ScopeGuard.h>
#include <folly/coro/Baton.h>
#include <folly/coro/BlockingWait.h>
#include <folly/executors/ManualExecutor.h>
#include <gtest/gtest.h>

#include <barrier>
#include <future>
#include <thread>

#include "cachinglayer/CacheSlot.h"
#include "cachinglayer/LoadAdmissionController.h"
#include "cachinglayer/LoadScheduling.h"
#include "cachinglayer_test_utils.h"
#include "syncpoint/sync_point.h"

namespace milvus::cachinglayer {
namespace {
using namespace std::chrono_literals;

struct Cell {
    ResourceUsage
    CellByteSize() const {
        return {100, 0};
    }
};

class PromotionTranslator : public Translator<Cell> {
 public:
    using Results = std::vector<std::pair<cid_t, std::unique_ptr<Cell>>>;
    size_t
    num_cells() const override {
        return 2;
    }
    cid_t
    cell_id_of(uid_t uid) const override {
        return uid;
    }
    LoadingResourceUsage
    estimated_loading_usage(const std::vector<cid_t>& ids) const override {
        return {{100 * static_cast<int64_t>(ids.size()), 0}, {}, {}};
    }
    const std::string&
    key() const override {
        return key_;
    }
    Meta*
    meta() override {
        return &meta_;
    }
    int64_t
    cells_storage_bytes(const std::vector<cid_t>&) const override {
        return 100;
    }
    Results
    get_cells(OpContext*, const std::vector<cid_t>& ids) override {
        Results result;
        result.reserve(ids.size());
        for (auto id : ids) {
            result.emplace_back(id, std::make_unique<Cell>());
        }
        return result;
    }

    folly::coro::Task<Results>
    get_cells_async(OpContext* ctx, const std::vector<cid_t>& ids) override {
        ++loads;
        if (use_admission) {
            auto executor = ResolveLoadExecutor({}, LoadSchedulingPriority::Low, ctx->sequence_id);
            co_await folly::coro::co_withExecutor(std::move(executor), WaitForSlot(ctx));
        }
        co_return get_cells(ctx, ids);
    }

    folly::coro::Task<void>
    WaitForSlot(OpContext* ctx) {
        auto& budget = LoadAdmissionController::GetInstance();
        co_await start;
        auto waiting = budget.AcquireAsync({0, 1}, LoadSchedulingPriority::Low, ctx->cancellation_token,
                                           GetLoadSequence(co_await folly::coro::co_current_executor));
        queued.set_value();
        auto lease = co_await std::move(waiting);
        co_await finish;
    }

    folly::coro::Baton start;
    bool use_admission = false;
    int loads = 0;
    std::promise<void> queued;
    folly::coro::Baton finish;

 private:
    const std::string key_ = "promotion";
    Meta meta_{StorageType::MEMORY, CellIdMappingMode::IDENTICAL, CellDataType::OTHER,
               CacheWarmupPolicy::CacheWarmupPolicy_Disable, true};
};

class LoadPromotionTest : public testing::Test {
 protected:
    void
    SetUp() override {
        auto loader = std::make_unique<PromotionTranslator>();
        translator = loader.get();
        slot = std::make_shared<CacheSlot<Cell>>(std::move(loader), list.get(), true, true, true, 10s, 10s);
        low.runtime_load_priority = LoadSchedulingPriority::Low;
        search.runtime_load_priority = LoadSchedulingPriority::Urgent;
    }
    OpContext low, search;
    folly::ManualExecutor executor;
    const ResourceUsage capacity{1000, 0};
    std::shared_ptr<internal::DList> list =
        std::make_shared<internal::DList>(true, capacity, capacity, capacity, EvictionConfig{0, false, 600});
    PromotionTranslator* translator = nullptr;
    std::shared_ptr<CacheSlot<Cell>> slot;
};

TEST_F(LoadPromotionTest, UrgentOwnerBindsPriorityWithoutAPromotionSignal) {
    ASSERT_TRUE(list->ReserveLoadingResourceWithTimeout(capacity, 0ms).get());
    auto other = list->ReserveLoadingResourceWithTimeout({200, 0}, 5s).via(&executor);
    auto owner = [&] {
        internal::LoadingUnit load(&search);
        EXPECT_EQ(load.Claim(), nullptr);
        auto binding = load.Bind();
        return list->ReserveLoadingResourceWithTimeout({200, 0}, 10s).via(&executor);
    }();
    list->ReleaseLoadingResource({200, 0});
    EXPECT_TRUE(owner.wait(1s).isReady());
    EXPECT_FALSE(other.isReady());
    list->ReleaseLoadingResource({800, 0});
    EXPECT_TRUE(std::move(owner).get());
    EXPECT_TRUE(std::move(other).get());
    list->ReleaseLoadingResource({400, 0});
}

TEST_F(LoadPromotionTest, RequestLocalReservationsHonorPromotionBeforeAndAfterEnqueue) {
    for (bool before : {true, false}) {
        ASSERT_TRUE(list->ReserveLoadingResourceWithTimeout(capacity, 0ms).get());
        auto other = list->ReserveLoadingResourceWithTimeout({200, 0}, 5s).via(&executor);
        internal::LoadingUnit load(&low);
        auto promotion = load.Claim();
        auto binding = load.Bind();
        if (before) {
            promotion->Promote();
        }
        auto owner = list->ReserveLoadingResourceWithTimeout({200, 0}, 10s).via(&executor);
        if (!before) {
            promotion->Promote();
        }
        list->ReleaseLoadingResource({200, 0});
        EXPECT_TRUE(owner.wait(1s).isReady());
        EXPECT_FALSE(other.isReady());
        list->ReleaseLoadingResource({800, 0});
        EXPECT_TRUE(std::move(owner).get());
        EXPECT_TRUE(std::move(other).get());
        list->ReleaseLoadingResource({400, 0});
    }
}

TEST_F(LoadPromotionTest, SearchPromotesSharedReservationAheadOfEarlierDeadline) {
    ASSERT_TRUE(list->ReserveLoadingResourceWithTimeout(capacity, 0ms).get());
    auto other =
        list->ReserveLoadingResourceWithTimeout({200, 0}, 5s).via(&executor).thenValue([](bool ok) { return ok; });
    auto owner = slot->PinCells(&low, {0, 1}).via(&executor);
    executor.drain();
    EXPECT_EQ(internal::DListTestFriend::get_waiting_request_count(*list), 2);
    auto join = slot->PinCells(&search, {1}).via(&executor);
    executor.drain();
    list->ReleaseLoadingResource({200, 0});
    while (!other.isReady() && !join.isReady()) {
        executor.drive();
    }
    EXPECT_TRUE(join.isReady());
    EXPECT_FALSE(other.isReady());
    list->ReleaseLoadingResource({800, 0});
    EXPECT_TRUE(std::move(other).getVia(&executor));
    list->ReleaseLoadingResource({200, 0});
    auto a = std::move(owner).getVia(&executor);
    auto b = std::move(join).getVia(&executor);
    EXPECT_EQ(a->get_ith_cell(1), b->get_ith_cell(1));
    EXPECT_EQ(translator->loads, 1);
}

TEST_F(LoadPromotionTest, BlockedPromotionStillAllowsFittingEarlierDeadline) {
    ASSERT_TRUE(list->ReserveLoadingResourceWithTimeout(capacity, 0ms).get());
    auto other = list->ReserveLoadingResourceWithTimeout({100, 0}, 5s).via(&executor);
    auto owner = slot->PinAllCells(&low).via(&executor);
    executor.drain();
    auto join = slot->PinCells(&search, {1}).via(&executor);
    executor.drain();
    // A 200-byte promotion must not make an earlier 100-byte request time out.
    list->ReleaseLoadingResource({100, 0});
    EXPECT_TRUE(other.wait(1s).isReady());
    list->ReleaseLoadingResource({900, 0});
    EXPECT_TRUE(std::move(other).get());
    list->ReleaseLoadingResource({100, 0});
    EXPECT_NE(std::move(owner).getVia(&executor), nullptr);
    EXPECT_NE(std::move(join).getVia(&executor), nullptr);
}

TEST_F(LoadPromotionTest, ReservationArrivingDuringPromotionKeepsDeadlineOrder) {
    ASSERT_TRUE(list->ReserveLoadingResourceWithTimeout(capacity, 0ms).get());
    internal::LoadingUnit load(&low);
    auto promotion = load.Claim();
    auto binding = load.Bind();
    auto first = list->ReserveLoadingResourceWithTimeout({200, 0}, 5s).via(&executor);
    std::optional<folly::Future<bool>> second;
    // Submit after the batch becomes urgent but while DList callbacks are still running.
    folly::CancellationCallback submit(promotion->token(), [&] {
        second.emplace(list->ReserveLoadingResourceWithTimeout({200, 0}, 10s).via(&executor));
        list->ReleaseLoadingResource({200, 0});
        EXPECT_TRUE(first.wait(1s).isReady());
        EXPECT_FALSE(second->isReady());
    });
    promotion->Promote();
    list->ReleaseLoadingResource({800, 0});
    EXPECT_TRUE(std::move(first).get());
    ASSERT_TRUE(second.has_value());
    EXPECT_TRUE(std::move(*second).get());
    list->ReleaseLoadingResource({400, 0});
}

#ifdef ENABLE_SYNCPOINT
TEST_F(LoadPromotionTest, PromotionPublishesAllReservationsBeforeRetry) {
    ASSERT_TRUE(list->ReserveLoadingResourceWithTimeout(capacity, 0ms).get());
    internal::LoadingUnit load(&low);
    auto promotion = load.Claim();
    auto binding = load.Bind();
    auto first = list->ReserveLoadingResourceWithTimeout({200, 0}, 5s).via(&executor);
    auto second = list->ReserveLoadingResourceWithTimeout({200, 0}, 10s).via(&executor);
    auto* sync = SyncPoint::GetInstance();
    sync->Reset();
    bool released = false;
    auto reset = folly::makeGuard([&] { sync->Reset(); });
    sync->SetCallBack("DList::AfterPromotion", [&](void*) {
        if (!std::exchange(released, true)) {
            list->ReleaseLoadingResource({200, 0});
            EXPECT_TRUE(first.wait(1s).isReady());
            EXPECT_FALSE(second.isReady());
        }
    });
    sync->EnableProcessing();
    promotion->Promote();
    EXPECT_TRUE(released);
    list->ReleaseLoadingResource({800, 0});
    EXPECT_TRUE(std::move(first).get());
    EXPECT_TRUE(std::move(second).get());
    list->ReleaseLoadingResource({400, 0});
}

TEST_F(LoadPromotionTest, QueueClearIncludesDetachedWaiters) {
    ASSERT_TRUE(list->ReserveLoadingResourceWithTimeout(capacity, 0ms).get());
    auto waiting = list->ReserveLoadingResourceWithTimeout({200, 0}, -1ms, &search).via(&executor);
    const auto worker = internal::DListTestFriend::background_thread_id(*list);
    auto* sync = SyncPoint::GetInstance();
    sync->Reset();
    auto reset = folly::makeGuard([&] { sync->Reset(); });
    sync->SetCallBack("DList::WaitingBatchComplete", [&](void* more) {
        if (std::this_thread::get_id() == worker && *static_cast<bool*>(more)) {
            internal::DListTestFriend::test_clear_waiting_queue(list.get());
        }
    });
    sync->EnableProcessing();
    list->ReleaseLoadingResource({0, 0});
    ASSERT_TRUE(waiting.wait(1s).isReady());
    EXPECT_FALSE(std::move(waiting).get());
    list->ReleaseLoadingResource(capacity);
}

TEST_F(LoadPromotionTest, FailedSubscriptionRollsBackWaiterAndBatch) {
    ASSERT_TRUE(list->ReserveLoadingResourceWithTimeout(capacity, 0ms).get());
    internal::LoadingUnit load(&low);
    auto promotion = load.Claim();
    auto binding = load.Bind();
    auto* sync = SyncPoint::GetInstance();
    sync->Reset();
    auto reset = folly::makeGuard([&] { sync->Reset(); });
    sync->SetCallBack("DList::BeforePromotionSubscription", [](void* fail) { *static_cast<bool*>(fail) = true; });
    sync->EnableProcessing();
    EXPECT_THROW(list->ReserveLoadingResourceWithTimeout({200, 0}, 5s, &low), std::bad_alloc);
    EXPECT_EQ(internal::DListTestFriend::get_waiting_request_count(*list), 0);
    EXPECT_EQ(internal::DListTestFriend::waiting_queue_size(*list), 0);
    sync->Reset();
    auto retry = list->ReserveLoadingResourceWithTimeout({200, 0}, 10s).via(&executor);
    promotion->Promote();
    list->ReleaseLoadingResource({200, 0});
    EXPECT_TRUE(retry.wait(1s).isReady());
    list->ReleaseLoadingResource({800, 0});
    EXPECT_TRUE(std::move(retry).get());
    list->ReleaseLoadingResource({200, 0});
    EXPECT_EQ(internal::DListTestFriend::get_loading_memory(*list), ResourceUsage{});
}

TEST_F(LoadPromotionTest, ExpiredPromotionWakesOrdinaryWaiter) {
    ASSERT_TRUE(list->ReserveLoadingResourceWithTimeout(capacity, 0ms).get());
    auto tail = list->ReserveLoadingResourceWithTimeout({500, 0}, -1ms).via(&executor);
    internal::LoadingUnit load(&low);
    auto promotion = load.Claim();
    auto binding = load.Bind();
    auto head = list->ReserveLoadingResourceWithTimeout({800, 0}, 30s);
    const auto worker = internal::DListTestFriend::background_thread_id(*list);
    bool promoted = false;
    auto* sync = SyncPoint::GetInstance();
    sync->Reset();
    auto reset = folly::makeGuard([&] { sync->Reset(); });
    sync->SetCallBack("DList::WaitingBatchComplete", [&](void* more) {
        if (std::this_thread::get_id() == worker && !*static_cast<bool*>(more) && !promoted) {
            promoted = true;
            promotion->Promote();
        }
    });
    sync->SetCallBack("DList::BeforeDeadlineCheck", [&](void* now) {
        if (std::this_thread::get_id() == worker && promoted) {
            *static_cast<std::chrono::steady_clock::time_point*>(now) += 1min;
        }
    });
    sync->EnableProcessing();
    list->ReleaseLoadingResource({500, 0});
    EXPECT_FALSE(std::move(head).get(2s));
    EXPECT_TRUE(tail.wait(1s).isReady());
    list->ReleaseLoadingResource({500, 0});
    EXPECT_TRUE(std::move(tail).get());
    list->ReleaseLoadingResource({500, 0});
}

TEST_F(LoadPromotionTest, CancellationDoesNotRestartUrgentRetries) {
    const ResourceUsage limit{1000, 1};
    auto queue = std::make_shared<internal::DList>(true, limit, limit, limit, EvictionConfig{0, false, 600});
    ASSERT_TRUE(queue->ReserveLoadingResourceWithTimeout(limit, 0ms).get());
    std::vector<folly::SemiFuture<bool>> files;
    files.reserve(64);
    for (int i = 0; i < 64; ++i) {
        files.push_back(queue->ReserveLoadingResourceWithTimeout({0, 1}, -1ms, &search));
    }
    auto ordinary = queue->ReserveLoadingResourceWithTimeout({500, 0}, -1ms).via(&executor);
    folly::CancellationSource cancel;
    OpContext ctx(cancel.getToken());
    auto other = queue->ReserveLoadingResourceWithTimeout({800, 0}, -1ms, &ctx);
    const auto worker = internal::DListTestFriend::background_thread_id(*queue);
    int attempts = 0;
    std::promise<int> first_success;
    bool done = false;
    auto* sync = SyncPoint::GetInstance();
    sync->Reset();
    auto reset = folly::makeGuard([&] { sync->Reset(); });
    sync->SetCallBack("DList::ReserveResourceInternal", [&](void*) {
        if (std::this_thread::get_id() == worker) {
            ++attempts;
        }
    });
    sync->SetCallBack("DList::WaitingBatchComplete", [&](void*) {
        if (std::this_thread::get_id() != worker || done) {
            return;
        }
        if (!cancel.isCancellationRequested()) {
            cancel.requestCancellation();
            EXPECT_FALSE(std::move(other).get(2s));
        } else if (internal::DListTestFriend::get_loading_memory(*queue) == limit) {
            done = true;
            first_success.set_value(attempts);
        }
    });
    sync->EnableProcessing();
    queue->ReleaseLoadingResource({500, 0});
    auto count = first_success.get_future();
    ASSERT_EQ(count.wait_for(2s), std::future_status::ready);
    EXPECT_EQ(count.get(), 65);
    EXPECT_TRUE(std::move(ordinary).get());
    queue->ReleaseLoadingResource(limit);
}

TEST_F(LoadPromotionTest, PublishedReservationIsAlreadySubscribed) {
    for (bool inline_promotion : {false, true}) {
        ASSERT_TRUE(list->ReserveLoadingResourceWithTimeout(capacity, 0ms).get());
        auto ordinary = list->ReserveLoadingResourceWithTimeout({200, 0}, 5s).via(&executor);
        internal::LoadingUnit load(&low);
        auto promotion = load.Claim();
        auto binding = load.Bind();
        auto* sync = SyncPoint::GetInstance();
        sync->Reset();
        auto reset = folly::makeGuard([&] { sync->Reset(); });
        if (inline_promotion) {
            sync->SetCallBack("DList::BeforePromotionSubscription", [&](void*) { promotion->Promote(); });
        }
        sync->SetCallBack("DList::BatchPublished", [&](void*) {
            if (!inline_promotion) {
                promotion->Promote();
            }
            list->ReleaseLoadingResource({200, 0});
            const auto until = std::chrono::steady_clock::now() + 2s;
            while (internal::DListTestFriend::get_waiting_request_count(*list) > 1 &&
                   std::chrono::steady_clock::now() < until) {
                std::this_thread::yield();
            }
        });
        sync->EnableProcessing();
        auto owner = list->ReserveLoadingResourceWithTimeout({200, 0}, -1ms).via(&executor);
        EXPECT_TRUE(owner.wait(1s).isReady());
        EXPECT_FALSE(ordinary.isReady());
        list->ReleaseLoadingResource({800, 0});
        EXPECT_TRUE(std::move(owner).get());
        EXPECT_TRUE(std::move(ordinary).get());
        list->ReleaseLoadingResource({400, 0});
    }
}

TEST_F(LoadPromotionTest, FullRetryReconsidersUrgentWaitersBeforeOrdinaryWork) {
    ASSERT_TRUE(list->ReserveLoadingResourceWithTimeout(capacity, 0ms).get());
    std::vector<folly::Future<bool>> urgent;
    urgent.reserve(64);
    for (int i = 0; i < 64; ++i) {
        urgent.push_back(list->ReserveLoadingResourceWithTimeout({1, 0}, -1ms, &search).via(&executor));
    }
    auto ordinary = list->ReserveLoadingResourceWithTimeout({2, 0}, -1ms);
    const auto worker = internal::DListTestFriend::background_thread_id(*list);
    auto* sync = SyncPoint::GetInstance();
    sync->Reset();
    std::atomic<bool> released{false};
    auto reset = folly::makeGuard([&] { sync->Reset(); });
    sync->SetCallBack("DList::WaitingBatchComplete", [&](void* more) {
        if (std::this_thread::get_id() == worker && *static_cast<bool*>(more) && !released.exchange(true)) {
            list->ReleaseLoadingResource({2, 0});
        }
    });
    sync->EnableProcessing();
    list->ReleaseLoadingResource({0, 0});
    EXPECT_TRUE(urgent.front().wait(2s).isReady());
    EXPECT_TRUE(released);
    EXPECT_FALSE(ordinary.isReady());
    list->ReleaseLoadingResource({998, 0});
    EXPECT_TRUE(std::move(ordinary).get());
    for (auto& future : urgent) {
        EXPECT_TRUE(std::move(future).get());
    }
    list->ReleaseLoadingResource({66, 0});
}

TEST_F(LoadPromotionTest, UrgentDeadlineCanTightenBetweenPromotionBatches) {
    const ResourceUsage limit{1000, 1};
    auto queue = std::make_shared<internal::DList>(true, limit, limit, limit, EvictionConfig{0, false, 600});
    ASSERT_TRUE(queue->ReserveLoadingResourceWithTimeout(limit, 0ms).get());
    auto ordinary = queue->ReserveLoadingResourceWithTimeout({800, 0}, 5s);
    internal::LoadingUnit load(&low);
    auto promotion = load.Claim();
    auto binding = load.Bind();
    std::vector<folly::SemiFuture<bool>> files;
    files.reserve(64);
    for (int i = 0; i < 64; ++i) {
        files.push_back(queue->ReserveLoadingResourceWithTimeout({0, 1}, -1ms));
    }
    auto memory = queue->ReserveLoadingResourceWithTimeout({500, 0}, -1ms);
    const auto worker = internal::DListTestFriend::background_thread_id(*queue);
    std::optional<folly::SemiFuture<bool>> urgent;
    std::promise<void> complete;
    bool started = false, done = false;
    auto* sync = SyncPoint::GetInstance();
    sync->Reset();
    auto reset = folly::makeGuard([&] { sync->Reset(); });
    sync->SetCallBack("DList::WaitingBatchComplete", [&](void* more) {
        if (std::this_thread::get_id() != worker || done) {
            return;
        }
        if (!started && !*static_cast<bool*>(more)) {
            // The earlier ordinary deadline blocked the entire batch.
            started = true;
            promotion->Promote();
        } else if (started && !urgent && *static_cast<bool*>(more)) {
            urgent.emplace(queue->ReserveLoadingResourceWithTimeout({800, 0}, 10s, &search));
        } else if (urgent && !*static_cast<bool*>(more)) {
            done = true;
            complete.set_value();
        }
    });
    sync->EnableProcessing();
    queue->ReleaseLoadingResource({500, 0});
    ASSERT_EQ(complete.get_future().wait_for(5s), std::future_status::ready);
    EXPECT_EQ(internal::DListTestFriend::get_loading_memory(*queue), (ResourceUsage{500, 1}));
    queue->ReleaseLoadingResource({500, 1});
}

TEST_F(LoadPromotionTest, CancelledReservationsDropPromotionSubscriptionBehindBlockedHead) {
    ASSERT_TRUE(list->ReserveLoadingResourceWithTimeout(capacity, 0ms).get());
    auto head = list->ReserveLoadingResourceWithTimeout({100, 0}, 5s);
    internal::LoadingUnit load(&low);
    auto promotion = load.Claim();
    auto binding = load.Bind();
    int callbacks = 0;
    auto* sync = SyncPoint::GetInstance();
    sync->Reset();
    auto reset = folly::makeGuard([&] { sync->Reset(); });
    sync->SetCallBack("DList::AfterPromotion", [&](void*) { ++callbacks; });
    sync->EnableProcessing();
    for (int i = 0; i < 3; ++i) {
        folly::CancellationSource cancel;
        OpContext ctx(cancel.getToken());
        auto tail = list->ReserveLoadingResourceWithTimeout({100, 0}, -1ms, &ctx);
        cancel.requestCancellation();
        EXPECT_FALSE(std::move(tail).get(2s));
    }
    promotion->Promote();
    EXPECT_EQ(callbacks, 0);
    list->ReleaseLoadingResource(capacity);
    EXPECT_TRUE(std::move(head).get());
    list->ReleaseLoadingResource({100, 0});
}

TEST_F(LoadPromotionTest, CapacityChangeInterruptsPromotionScan) {
    ASSERT_TRUE(list->ReserveLoadingResourceWithTimeout(capacity, 0ms).get());
    auto urgent = list->ReserveLoadingResourceWithTimeout({1, 0}, -1ms, &search).via(&executor);
    auto* sync = SyncPoint::GetInstance();
    sync->Reset();
    const auto worker = internal::DListTestFriend::background_thread_id(*list);
    std::promise<void> idle, resume;
    auto proceed = resume.get_future();
    bool paused = false;
    std::atomic<bool> released{false};
    auto reset = folly::makeGuard([&] { sync->Reset(); });
    sync->SetCallBack("DList::WaitingBatchComplete", [&](void* more) {
        if (std::this_thread::get_id() != worker) {
            return;
        }
        if (!paused && !*static_cast<bool*>(more)) {
            paused = true;
            idle.set_value();
            proceed.wait();
        } else if (paused && *static_cast<bool*>(more) && !released.exchange(true)) {
            list->ReleaseLoadingResource({2, 0});
        }
    });
    sync->EnableProcessing();
    list->ReleaseLoadingResource({0, 0});
    EXPECT_EQ(idle.get_future().wait_for(5s), std::future_status::ready);
    internal::LoadingUnit load(&low);
    auto promotion = load.Claim();
    auto binding = load.Bind();
    std::vector<folly::SemiFuture<bool>> waiting;
    waiting.reserve(65);
    for (int i = 0; i < 65; ++i) {
        waiting.push_back(list->ReserveLoadingResourceWithTimeout({2, 0}, -1ms));
    }
    promotion->Promote();
    resume.set_value();
    EXPECT_TRUE(urgent.wait(2s).isReady());
    EXPECT_TRUE(released);
    list->ReleaseLoadingResource({998, 0});
    EXPECT_TRUE(std::move(urgent).get());
    for (auto& future : waiting) {
        EXPECT_TRUE(std::move(future).get());
    }
    list->ReleaseLoadingResource({131, 0});
}

TEST_F(LoadPromotionTest, PromotionOnlyRetriesNewlyUrgentReservations) {
    ASSERT_TRUE(list->ReserveLoadingResourceWithTimeout(capacity, 0ms).get());
    auto ordinary = list->ReserveLoadingResourceWithTimeout({100, 0}, -1ms);
    auto urgent = list->ReserveLoadingResourceWithTimeout({100, 0}, -1ms, &search);
    internal::LoadingUnit load(&low);
    auto promotion = load.Claim();
    auto binding = load.Bind();
    auto owner = list->ReserveLoadingResourceWithTimeout({100, 0}, -1ms);

    const auto worker = internal::DListTestFriend::background_thread_id(*list);
    std::atomic<int> attempts{0};
    std::promise<void> retried;
    auto* sync = SyncPoint::GetInstance();
    sync->Reset();
    auto reset = folly::makeGuard([&] { sync->Reset(); });
    sync->SetCallBack("DList::ReserveResourceInternal", [&](void*) {
        if (std::this_thread::get_id() == worker) {
            ++attempts;
        }
    });
    bool done = false;
    sync->SetCallBack("DList::WaitingBatchComplete", [&](void* more) {
        if (std::this_thread::get_id() == worker && !done && attempts > 0 && !*static_cast<bool*>(more)) {
            done = true;
            retried.set_value();
        }
    });
    sync->EnableProcessing();
    promotion->Promote();
    EXPECT_EQ(retried.get_future().wait_for(5s), std::future_status::ready);
    EXPECT_EQ(attempts.load(), 1);
    sync->Reset();
    list->ReleaseLoadingResource(capacity);
    EXPECT_TRUE(std::move(owner).get());
    EXPECT_TRUE(std::move(urgent).get());
    EXPECT_TRUE(std::move(ordinary).get());
    list->ReleaseLoadingResource({300, 0});
}

TEST_F(LoadPromotionTest, SearchCanPromoteWhileWorkerHasDetachedReservation) {
    ASSERT_TRUE(list->ReserveLoadingResourceWithTimeout(capacity, 0ms).get());
    auto owner = slot->PinAllCells(&low).via(&executor);
    executor.drain();
    std::promise<void> detached, resume;
    auto proceed = resume.get_future();
    auto* sync = SyncPoint::GetInstance();
    sync->Reset();
    auto worker = internal::DListTestFriend::background_thread_id(*list);
    bool paused = false;
    auto reset = folly::makeGuard([&] { sync->Reset(); });
    sync->SetCallBack("DList::WaitingBatchComplete", [&](void* more) {
        if (std::this_thread::get_id() == worker && !paused && *static_cast<bool*>(more) &&
            internal::DListTestFriend::waiting_queue_size(*list) == 0) {
            paused = true;
            detached.set_value();
            proceed.wait();
        }
    });
    sync->EnableProcessing();
    list->ReleaseLoadingResource({0, 0});
    EXPECT_EQ(detached.get_future().wait_for(5s), std::future_status::ready);
    auto other =
        list->ReserveLoadingResourceWithTimeout({200, 0}, 5s).via(&executor).thenValue([](bool ok) { return ok; });
    auto join = slot->PinCells(&search, {0}).via(&executor);
    executor.drain();
    list->ReleaseLoadingResource({200, 0});
    resume.set_value();
    while (!other.isReady() && !join.isReady()) {
        executor.drive();
    }
    EXPECT_TRUE(join.isReady());
    list->ReleaseLoadingResource({800, 0});
    EXPECT_TRUE(std::move(other).getVia(&executor));
    list->ReleaseLoadingResource({200, 0});
    EXPECT_NE(std::move(owner).getVia(&executor), nullptr);
    EXPECT_NE(std::move(join).getVia(&executor), nullptr);
}
#endif

class AdmissionPromotionTest : public LoadPromotionTest {
 protected:
    void
    SetUp() override {
        LoadPromotionTest::SetUp();
        translator->use_admission = true;
        budget.SetCapacitySlots(1);
        held = folly::coro::blockingWait(budget.AcquireAsync({0, 1}, LoadSchedulingPriority::High));
    }
    void
    TearDown() override {
        held.Release();
        budget.SetCapacitySlots(previous);
        LoadPromotionTest::TearDown();
    }
    void
    CheckSearchJoin(OpContext* owner_ctx) {
        translator->start.post();
        auto owner = std::async(std::launch::async, [&] { return slot->PinOneCellDirect(owner_ctx, 0); });
        EXPECT_EQ(translator->queued.get_future().wait_for(5s), std::future_status::ready);
        auto other = budget.AcquireAsync({0, 1}, LoadSchedulingPriority::High);
        auto join = slot->PinCells(&search, {0}).via(&executor);
        auto second = slot->PinCells(&search, {0}).via(&executor);
        executor.drain();
        held.Release();
        EXPECT_FALSE(other.isReady());
        translator->finish.post();
        folly::coro::blockingWait(std::move(other)).Release();
        auto a = owner.get();
        auto b = std::move(join).getVia(&executor);
        auto c = std::move(second).getVia(&executor);
        EXPECT_EQ(a->get_ith_cell(0), b->get_ith_cell(0));
        EXPECT_EQ(a->get_ith_cell(0), c->get_ith_cell(0));
        EXPECT_EQ(translator->loads, 1);
    }

    LoadAdmissionController& budget = LoadAdmissionController::GetInstance();
    const size_t previous = budget.CapacitySlots();
    LoadAdmissionLease held;
};

TEST_F(AdmissionPromotionTest, UrgentOwnerKeepsPriorityAcrossExecutorSwitchAndJoin) {
    CheckSearchJoin(&search);
}

TEST_F(AdmissionPromotionTest, SearchPromotesPendingAdmissionAcrossExecutorSwitch) {
    CheckSearchJoin(&low);
}

TEST_F(AdmissionPromotionTest, OrdinaryJoinLeavesBackgroundWarmupAtLowPriority) {
    auto prefetch = std::make_shared<folly::CPUThreadPoolExecutor>(1);
    translator->meta()->cache_warmup_policy = CacheWarmupPolicy::CacheWarmupPolicy_Async;
    translator->start.post();
    folly::coro::blockingWait(slot->Warmup(nullptr, prefetch));
    EXPECT_EQ(translator->queued.get_future().wait_for(5s), std::future_status::ready);
    auto join = slot->PinCells(nullptr, {1}).via(&executor);
    executor.drain();
    auto high = budget.AcquireAsync({0, 1}, LoadSchedulingPriority::High);
    held.Release();
    EXPECT_TRUE(high.isReady());
    translator->finish.post();
    folly::coro::blockingWait(std::move(high)).Release();
    EXPECT_NE(std::move(join).getVia(&executor), nullptr);
    prefetch->join();
    EXPECT_EQ(translator->loads, 1);
}

TEST_F(AdmissionPromotionTest, PromotionBeforeEnqueueIsScopedToBatchAndPreservesSequence) {
    auto sibling = budget.AcquireAsync({0, 1}, LoadSchedulingPriority::Low, {}, low.sequence_id);
    auto owner = slot->PinAllCells(&low).via(&executor);
    executor.drain();
    auto join = slot->PinCells(&search, {1}).via(&executor);
    executor.drain();
    translator->start.post();
    EXPECT_EQ(translator->queued.get_future().wait_for(5s), std::future_status::ready);
    auto later = budget.AcquireAsync({0, 1}, LoadSchedulingPriority::Urgent, {}, search.sequence_id);
    held.Release();
    EXPECT_FALSE(sibling.isReady());
    EXPECT_FALSE(later.isReady());
    EXPECT_EQ(low.runtime_load_priority, LoadSchedulingPriority::Low);
    translator->finish.post();
    // Remove the limit before draining even if a regression changed the order.
    budget.SetCapacitySlots(0);
    folly::coro::blockingWait(std::move(later)).Release();
    folly::coro::blockingWait(std::move(sibling)).Release();
    EXPECT_NE(std::move(owner).getVia(&executor), nullptr);
    EXPECT_NE(std::move(join).getVia(&executor), nullptr);
    EXPECT_EQ(translator->loads, 1);
}

TEST_F(AdmissionPromotionTest, CancellationRacingWithSearchCompletesBothPinsAndAllowsRetry) {
    folly::CancellationSource cancel;
    low.cancellation_token = cancel.getToken();
    translator->start.post();
    auto owner = slot->PinCells(&low, {0}).via(&executor);
    executor.drain();
    EXPECT_EQ(translator->queued.get_future().wait_for(5s), std::future_status::ready);
    auto join = slot->PinCells(&search, {0}).via(&executor);
    // Only the manual executor can publish the failure, so both pins see the same load.
    std::barrier race(2);
    std::thread cancelling([&] {
        race.arrive_and_wait();
        cancel.requestCancellation();
    });
    race.arrive_and_wait();
    executor.drain();
    cancelling.join();
    EXPECT_THROW(std::move(owner).getVia(&executor), folly::OperationCancelled);
    EXPECT_THROW(std::move(join).getVia(&executor), folly::OperationCancelled);
    held.Release();
    ASSERT_TRUE(budget.TryAcquire({0, 1}, LoadSchedulingPriority::Low));
    budget.Release({0, 1});
    EXPECT_EQ(internal::DListTestFriend::get_loading_memory(*list), ResourceUsage{});
    translator->use_admission = false;
    EXPECT_NE(slot->PinOneCellDirect(nullptr, 0), nullptr);
}

TEST_F(LoadPromotionTest, CancellingPromotedReservationUnblocksOtherWaiter) {
    ASSERT_TRUE(list->ReserveLoadingResourceWithTimeout(capacity, 0ms).get());
    folly::CancellationSource cancel;
    low.cancellation_token = cancel.getToken();
    auto owner = slot->PinAllCells(&low).via(&executor);
    executor.drain();
    auto join = slot->PinCells(&search, {1}).via(&executor);
    executor.drain();
    auto other = list->ReserveLoadingResourceWithTimeout({100, 0}, 5s);
    cancel.requestCancellation();
    list->ReleaseLoadingResource({100, 0});
    for (auto* pin : {&owner, &join}) {
        try {
            (void)std::move(*pin).getVia(&executor);
            ADD_FAILURE() << "Expected reservation failure";
        } catch (const SegcoreError& error) {
            EXPECT_EQ(error.get_error_code(), ErrorCode::InsufficientResource);
        }
    }
    EXPECT_TRUE(std::move(other).get());
    list->ReleaseLoadingResource(capacity);
    EXPECT_EQ(internal::DListTestFriend::get_waiting_request_count(*list), 0);
    EXPECT_EQ(translator->loads, 0);
}

}  // namespace
}  // namespace milvus::cachinglayer
