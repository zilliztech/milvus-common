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

#include <array>
#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include "cachinglayer/AsyncLoadExecutor.h"
#include "cachinglayer/LoadScheduling.h"
#include "cachinglayer/LocalFileIOPool.h"

#ifdef __linux__
#include <sys/resource.h>
#endif

#include "common/EasyAssert.h"
#include "common/OpContext.h"
#include "folly/ScopeGuard.h"
#include "folly/coro/Baton.h"
#include "folly/coro/BlockingWait.h"
#include "folly/coro/Task.h"
#include "folly/executors/ManualExecutor.h"
#include "folly/executors/thread_factory/NamedThreadFactory.h"
#include "folly/futures/Future.h"
#include "folly/io/async/Request.h"
#include "gtest/gtest.h"

namespace milvus::cachinglayer {
namespace {

TEST(AsyncLoadExecutorTest, LocalPrioritySurvivesLegacyRebinding) {
    folly::ManualExecutor custom;
    auto urgent = ResolveLoadExecutor(folly::getKeepAliveToken(&custom), LoadSchedulingPriority::Urgent, 42);
    EXPECT_EQ(ResolveLoadSchedulingPriority(urgent.get(), LoadSchedulingPriority::Low), LoadSchedulingPriority::Urgent);
    EXPECT_EQ(GetLoadSequence(urgent.get()), 42);
    auto rebound = ResolveLoadExecutor(urgent.copy(), nullptr, LoadSchedulingPriority::High);
    EXPECT_EQ(ResolveLoadSchedulingPriority(rebound.get(), LoadSchedulingPriority::High),
              LoadSchedulingPriority::Urgent);
    EXPECT_EQ(GetLoadSequence(rebound.get()), 42);
    auto high = ResolveLoadExecutor(folly::getKeepAliveToken(&custom), LoadSchedulingPriority::High);
    EXPECT_EQ(ResolveLoadSchedulingPriority(high.get(), LoadSchedulingPriority::High), LoadSchedulingPriority::High);
    auto demoted = ResolveLoadExecutor(high.copy(), nullptr, LoadSchedulingPriority::Low);
    EXPECT_EQ(ResolveLoadSchedulingPriority(demoted.get(), LoadSchedulingPriority::Low), LoadSchedulingPriority::Low);
    auto explicit_demotion = ResolveLoadExecutor(urgent.copy(), LoadSchedulingPriority::Low);
    EXPECT_EQ(ResolveLoadSchedulingPriority(explicit_demotion.get(), LoadSchedulingPriority::Low),
              LoadSchedulingPriority::Low);
    EXPECT_EQ(ResolveLoadSchedulingPriority(nullptr, LoadSchedulingPriority::Low), LoadSchedulingPriority::Low);
}

TEST(AsyncLoadExecutorTest, OperationContextBindsSequenceAndUrgentOverride) {
    folly::ManualExecutor custom;
    OpContext ctx;
    ctx.runtime_load_priority = LoadSchedulingPriority::Urgent;
    auto bound = ResolveLoadExecutor(folly::getKeepAliveToken(&custom), &ctx, LoadSchedulingPriority::Low);
    EXPECT_EQ(GetLoadSequence(bound.get()), ctx.sequence_id);
    EXPECT_EQ(ResolveLoadSchedulingPriority(bound.get(), LoadSchedulingPriority::Low), LoadSchedulingPriority::Urgent);
}

#ifdef __linux__
TEST(AsyncLoadExecutorTest, DefaultWorkersUseNice19ForBothPriorities) {
    const int caller_nice = getpriority(PRIO_PROCESS, 0);
    auto worker_nice = [](folly::Executor::KeepAlive<> executor) {
        std::promise<int> result;
        auto value = result.get_future();
        executor->add([&]() { result.set_value(getpriority(PRIO_PROCESS, 0)); });
        return value.get();
    };
    for (const auto priority : {LoadSchedulingPriority::High, LoadSchedulingPriority::Low}) {
        EXPECT_EQ(worker_nice(ResolveLoadExecutor({}, priority)), 19);
    }
    EXPECT_EQ(getpriority(PRIO_PROCESS, 0), caller_nice);

    folly::CPUThreadPoolExecutor custom(1);
    EXPECT_EQ(worker_nice(ResolveLoadExecutor(folly::getKeepAliveToken(&custom), LoadSchedulingPriority::High)),
              caller_nice);
}
#endif

TEST(AsyncLoadExecutorTest, ResizesExistingExecutorWithQueuedWork) {
    const int previous = GetAsyncLoadThreadPoolSize();
    auto restore = folly::makeGuard([&]() { SetAsyncLoadThreadPoolSize(previous); });
    SetAsyncLoadThreadPoolSize(1);
    auto executor = ResolveLoadExecutor({}, LoadSchedulingPriority::High);
    auto pool = GetDefaultAsyncLoadExecutor();
    std::promise<void> release;
    auto released = release.get_future().share();
    std::promise<void> first_started;
    std::promise<void> second_started;
    std::promise<void> first_done;
    std::promise<void> second_done;
    auto first_completion = first_done.get_future();
    auto second_completion = second_done.get_future();
    bool first_submitted = false;
    bool second_submitted = false;
    auto unblock = folly::makeGuard([&]() {
        release.set_value();
        if (first_submitted && first_completion.valid()) {
            first_completion.wait();
        }
        if (second_submitted && second_completion.valid()) {
            second_completion.wait();
        }
    });
    executor->add([&]() {
#ifdef __linux__
        EXPECT_EQ(getpriority(PRIO_PROCESS, 0), 19);
#endif
        first_started.set_value();
        released.wait();
        first_done.set_value();
    });
    first_submitted = true;
    EXPECT_EQ(first_started.get_future().wait_for(std::chrono::seconds(2)), std::future_status::ready);
    executor->add([&]() {
#ifdef __linux__
        EXPECT_EQ(getpriority(PRIO_PROCESS, 0), 19);
#endif
        second_started.set_value();
        released.wait();
        second_done.set_value();
    });
    second_submitted = true;
    auto second_start = second_started.get_future();
    EXPECT_EQ(second_start.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);

    SetAsyncLoadThreadPoolSize(2);
    EXPECT_EQ(GetAsyncLoadThreadPoolSize(), 2);
    EXPECT_EQ(second_start.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    release.set_value();
    unblock.dismiss();
    first_completion.get();
    second_completion.get();

    SetAsyncLoadThreadPoolSize(1);
    EXPECT_EQ(GetAsyncLoadThreadPoolSize(), 1);
    EXPECT_EQ(GetDefaultAsyncLoadExecutor().get(), pool.get());
    // A keep-alive acquired before resizing still submits to the same pool.
    std::promise<void> after_resize;
    auto completion = after_resize.get_future();
    executor->add([&]() { after_resize.set_value(); });
    EXPECT_EQ(completion.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    completion.get();
}

TEST(AsyncLoadExecutorTest, InvalidSizePreservesConfiguration) {
    const int previous = GetAsyncLoadThreadPoolSize();
    for (const int value : {0, -1}) {
        EXPECT_THROW(SetAsyncLoadThreadPoolSize(value), milvus::SegcoreError);
        EXPECT_EQ(GetAsyncLoadThreadPoolSize(), previous);
    }
}

TEST(AsyncLoadExecutorTest, OrdersPriorityThenSequenceWithStableTies) {
    const int previous = GetAsyncLoadThreadPoolSize();
    auto restore = folly::makeGuard([&] { SetAsyncLoadThreadPoolSize(previous); });
    SetAsyncLoadThreadPoolSize(1);
    std::promise<void> blocked, release, finished;
    auto released = release.get_future().share();
    auto executor = ResolveLoadExecutor({}, LoadSchedulingPriority::High);
    executor->add([&] {
        blocked.set_value();
        released.wait();
    });
    blocked.get_future().get();
    auto unblock = folly::makeGuard([&] { release.set_value(); });
    std::vector<int> order;
    order.reserve(6);
    const auto record = [&](int id) {
        order.push_back(id);
        if (order.size() == 6) {
            finished.set_value();
        }
    };
    const auto submit = [&](LoadSchedulingPriority priority, uint64_t sequence, int id) {
        ResolveLoadExecutor({}, priority, sequence)->add([&, id] { record(id); });
    };
    const OpContext low;
    const OpContext older;
    const OpContext newer;
    submit(LoadSchedulingPriority::Low, low.sequence_id, 5);
    auto bound = ResolveLoadExecutor({}, LoadSchedulingPriority::Low, newer.sequence_id);
    auto rebound = ResolveLoadExecutor(std::move(bound), LoadSchedulingPriority::High);
    EXPECT_EQ(GetLoadSequence(rebound.get()), newer.sequence_id);
    rebound->add([&] { record(2); });
    submit(LoadSchedulingPriority::High, 0, 4);
    submit(LoadSchedulingPriority::High, older.sequence_id, 1);
    submit(LoadSchedulingPriority::Low, 0, 6);
    submit(LoadSchedulingPriority::High, newer.sequence_id, 3);
    release.set_value();
    unblock.dismiss();
    finished.get_future().get();
    EXPECT_EQ(order, (std::vector<int>{1, 2, 3, 4, 5, 6}));
}

TEST(AsyncLoadExecutorTest, QueuedTaskKeepsBoundExecutorAlive) {
    folly::ManualExecutor base;
    auto bound = ResolveLoadExecutor(folly::getKeepAliveToken(&base), LoadSchedulingPriority::High, 42);
    auto* executor = bound.get();
    bool ran = false;
    bound->add([&] {
        EXPECT_EQ(GetLoadSequence(executor), 42);
        ran = true;
    });
    bound.reset();
    base.drain();
    EXPECT_TRUE(ran);
}

// Draining a group must release callable captures even while its adapter lives.
TEST(AsyncLoadExecutorTest, DrainedGroupReleasesTaskCaptures) {
    auto pool = MakeLoadPriorityExecutor({1, 1}, std::make_shared<folly::NamedThreadFactory>("load-lifetime"));
    auto bound = ResolveLoadExecutor(folly::getKeepAliveToken(pool.get()), LoadSchedulingPriority::High, 42);
    for (int round = 0; round < 2; ++round) {
        std::promise<void> started, release, drained;
        auto gate = release.get_future().share();
        bound->add([&] {
            started.set_value();
            gate.wait();
        });
        started.get_future().wait();
        auto unblock = folly::makeGuard([&] { release.set_value(); });
        auto payload = std::make_shared<int>(round);
        std::weak_ptr<int> released = payload;
        for (int i = 0; i < 64; ++i) {
            bound->add([payload] {});
        }
        payload.reset();
        EXPECT_FALSE(released.expired());
        bound->add([&] { drained.set_value(); });
        release.set_value();
        unblock.dismiss();
        drained.get_future().wait();
        EXPECT_TRUE(released.expired());
        EXPECT_EQ(GetLoadSequence(bound.get()), 42);
    }
    bound.reset();
    pool->join();
}

// One worker makes task reservations observable in execution order. Keep all
// classes backlogged for two complete rounds, then verify empty-class skipping.
TEST(AsyncLoadExecutorTest, WeightedPrioritiesKeepSequenceAndMakeProgress) {
    const int previous = GetAsyncLoadThreadPoolSize();
    auto restore = folly::makeGuard([&] {
        SetAsyncLoadThreadPoolSize(previous);
        SetLoadSchedulingWeights(32, 8, 1);
    });
    SetAsyncLoadThreadPoolSize(1);
    for (const auto weights :
         {std::array{1, 1, 1}, std::array{32, 8, 1}, std::array{8, 2, 1}, std::array{0, 1, 1}, std::array{-1, 1, 1}}) {
        SetLoadSchedulingWeights(weights[0], weights[1], weights[2]);
        const auto effective = weights[0] > 0 ? weights : std::array{32, 8, 1};
        for (int burst = 0; burst < 2; ++burst) {
            std::promise<void> blocked, release, finished;
            auto released = release.get_future().share();
            ResolveLoadExecutor({}, LoadSchedulingPriority::High)->add([&] {
                blocked.set_value();
                released.wait();
            });
            blocked.get_future().get();
            auto unblock = folly::makeGuard([&] { release.set_value(); });
            std::vector<std::pair<int, int>> order;
            order.reserve(192);
            const std::array priorities{LoadSchedulingPriority::Urgent, LoadSchedulingPriority::High,
                                        LoadSchedulingPriority::Low};
            // Enqueue later loads first, so sequence ordering is tested separately
            // from both priority selection and enqueue order.
            for (int cls = 2; cls >= 0; --cls) {
                for (int seq : {2, 1}) {
                    auto executor = ResolveLoadExecutor({}, priorities[cls], seq);
                    for (int n = 0; n < 32; ++n) {
                        executor->add([&, cls, seq, n] {
                            order.emplace_back(cls, (seq - 1) * 32 + n);
                            if (order.size() == 192)
                                finished.set_value();
                        });
                    }
                }
            }
            release.set_value();
            unblock.dismiss();
            finished.get_future().get();
            size_t pos = 0;
            for (int round = 0; round < 2; ++round) {
                for (int cls = 0; cls < 3; ++cls) {
                    const int quota = effective[cls];
                    for (int n = 0; n < quota; ++n) {
                        EXPECT_EQ(order[pos++].first, cls);
                    }
                }
            }
            std::array<int, 3> seen{};
            for (const auto& [cls, ordinal] : order) {
                EXPECT_EQ(ordinal, seen[cls]++);
            }
            EXPECT_EQ(seen, (std::array{64, 64, 64}));
        }
    }
}

TEST(AsyncLoadExecutorTest, WeightedPrioritySurvivesCoroutineResumption) {
    const int previous = GetAsyncLoadThreadPoolSize();
    auto restore = folly::makeGuard([&] { SetAsyncLoadThreadPoolSize(previous); });
    SetAsyncLoadThreadPoolSize(1);
    folly::coro::Baton resume;
    std::promise<void> suspended, blocked, release, done;
    auto released = release.get_future().share();
    std::vector<int> order;
    auto urgent = [&]() -> folly::coro::Task<void> {
        suspended.set_value();
        co_await resume;
        EXPECT_EQ(GetLoadSequence(co_await folly::coro::co_current_executor), 9);
        order.push_back(0);
    };
    auto task =
        folly::coro::co_withExecutor(ResolveLoadExecutor({}, LoadSchedulingPriority::Urgent, 9), urgent()).start();
    suspended.get_future().get();
    ResolveLoadExecutor({}, LoadSchedulingPriority::High)->add([&] {
        blocked.set_value();
        released.wait();
    });
    blocked.get_future().get();
    auto unblock = folly::makeGuard([&] { release.set_value(); });
    ResolveLoadExecutor({}, LoadSchedulingPriority::High, 1)->add([&] {
        order.push_back(1);
        done.set_value();
    });
    resume.post();
    release.set_value();
    unblock.dismiss();
    std::move(task).get();
    done.get_future().get();
    EXPECT_EQ(order, (std::vector<int>{0, 1}));
}

TEST(AsyncLoadExecutorTest, CoroutineResumeAndExecutorSwitchRetainSequence) {
    const int previous = GetAsyncLoadThreadPoolSize();
    auto restore = folly::makeGuard([&] { SetAsyncLoadThreadPoolSize(previous); });
    SetAsyncLoadThreadPoolSize(1);
    folly::CPUThreadPoolExecutor other(1);
    folly::coro::Baton resume;
    std::promise<void> suspended, blocked, release, later_done;
    auto released = release.get_future().share();
    std::vector<int> order;
    order.reserve(2);
    auto old_load = [&]() -> folly::coro::Task<void> {
        EXPECT_EQ(GetLoadSequence(co_await folly::coro::co_current_executor), 10);
        auto on_other = [&]() -> folly::coro::Task<void> {
            EXPECT_EQ(GetLoadSequence(co_await folly::coro::co_current_executor), 10);
            co_return;
        };
        co_await folly::coro::co_withExecutor(
            ResolveLoadExecutor(folly::getKeepAliveToken(&other), LoadSchedulingPriority::High,
                                GetLoadSequence(co_await folly::coro::co_current_executor)),
            on_other());
        suspended.set_value();
        co_await resume;
        order.push_back(1);
    };
    auto old_result = std::async(std::launch::async, [&] {
        folly::coro::blockingWait(
            folly::coro::co_withExecutor(ResolveLoadExecutor({}, LoadSchedulingPriority::High, 10), old_load()));
    });
    suspended.get_future().get();
    auto executor = ResolveLoadExecutor({}, LoadSchedulingPriority::High);
    executor->add([&] {
        blocked.set_value();
        released.wait();
    });
    blocked.get_future().get();
    auto unblock = folly::makeGuard([&] { release.set_value(); });
    ResolveLoadExecutor({}, LoadSchedulingPriority::High, 20)->add([&] {
        order.push_back(2);
        later_done.set_value();
    });
    // The producer has no load context; the resuming executor must supply it.
    resume.post();
    release.set_value();
    unblock.dismiss();
    old_result.get();
    later_done.get_future().get();
    EXPECT_EQ(order, (std::vector<int>{1, 2}));
}

TEST(AsyncLoadExecutorTest, ConcurrentSubmissionsAndGroupReactivation) {
    const int previous = GetAsyncLoadThreadPoolSize();
    auto restore = folly::makeGuard([&] { SetAsyncLoadThreadPoolSize(previous); });
    SetAsyncLoadThreadPoolSize(8);
    constexpr size_t producers = 8;
    constexpr size_t per_producer = 2048;
    constexpr size_t total = producers * per_producer;
    std::vector<folly::Executor::KeepAlive<>> executors;
    executors.reserve(producers);
    // Several independently created adapters share the same load and priority.
    for (size_t i = 0; i < producers; ++i) {
        executors.push_back(
            ResolveLoadExecutor({}, i < 4 ? LoadSchedulingPriority::High : LoadSchedulingPriority::Low, 100 + i % 2));
    }
    for (int round = 0; round < 8; ++round) {
        std::vector<std::atomic<int>> seen(total);
        std::atomic<size_t> remaining{total};
        std::promise<void> done;
        auto completion = done.get_future();
        std::vector<std::thread> threads;
        threads.reserve(producers);
        for (size_t producer = 0; producer < producers; ++producer) {
            threads.emplace_back([&, producer] {
                for (size_t i = 0; i < per_producer; ++i) {
                    const auto id = producer * per_producer + i;
                    executors[producer]->add([&, id] {
                        seen[id].fetch_add(1, std::memory_order_relaxed);
                        if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                            done.set_value();
                        }
                    });
                    if (i % 32 == 0) {
                        std::this_thread::yield();
                    }
                }
            });
        }
        for (auto& thread : threads) {
            thread.join();
        }
        EXPECT_EQ(completion.wait_for(std::chrono::seconds(30)), std::future_status::ready);
        // Keep captured state alive if a failure leaves callbacks running.
        completion.get();
        for (const auto& count : seen) {
            EXPECT_EQ(count.load(std::memory_order_relaxed), 1);
        }
    }
}

TEST(AsyncLoadExecutorTest, RecreatedBindingsKeepEqualSequenceFifo) {
    const int previous = GetAsyncLoadThreadPoolSize();
    auto restore = folly::makeGuard([&] { SetAsyncLoadThreadPoolSize(previous); });
    SetAsyncLoadThreadPoolSize(1);
    std::promise<void> started, release, done;
    auto released = release.get_future().share();
    auto first = ResolveLoadExecutor({}, LoadSchedulingPriority::High, 10);
    first->add([&] {
        started.set_value();
        released.wait();
    });
    started.get_future().get();
    auto unblock = folly::makeGuard([&] { release.set_value(); });
    std::vector<int> seen;
    constexpr int count = 1024;
    seen.reserve(count);
    for (int i = 0; i < count; ++i) {
        ResolveLoadExecutor({}, LoadSchedulingPriority::High, 10)->add([&, i] {
            seen.push_back(i);
            if (seen.size() == count) {
                done.set_value();
            }
        });
    }
    first.reset();
    release.set_value();
    unblock.dismiss();
    done.get_future().get();
    ASSERT_EQ(seen.size(), count);
    for (int i = 0; i < count; ++i) {
        EXPECT_EQ(seen[i], i);
    }
}

TEST(AsyncLoadExecutorTest, LocalFileIOPoolOrdersByPriorityAndSequence) {
    auto& pool = LocalFileIOPool::GetInstance();
    pool.Configure(1);
    auto restore = folly::makeGuard([&] { pool.Configure(0); });
    auto io_executor = pool.GetExecutor();
    ASSERT_TRUE(io_executor);

    std::promise<void> release, started;
    auto gate = release.get_future().share();
    auto blocker = folly::via(io_executor.get(), [&] {
        started.set_value();
        gate.wait();
    });
    auto unblock = folly::makeGuard([&] { release.set_value(); });
    started.get_future().wait();

    std::vector<int> order;
    std::vector<folly::SemiFuture<folly::Unit>> work;
    auto run_io = [](std::vector<int>* out, int id, LoadSchedulingPriority fallback) -> folly::coro::Task<void> {
        co_await RunLocalFileIOAsync([out, id] { out->push_back(id); }, fallback);
    };
    auto submit = [&](LoadSchedulingPriority priority, uint64_t seq, LoadSchedulingPriority fallback, int id) {
        auto source = ResolveLoadExecutor({}, priority, seq);
        work.push_back(folly::coro::co_withExecutor(source.copy(), run_io(&order, id, fallback)).start());
    };
    submit(LoadSchedulingPriority::Low, 5, LoadSchedulingPriority::Low, 50);
    submit(LoadSchedulingPriority::High, 0, LoadSchedulingPriority::High, 40);
    submit(LoadSchedulingPriority::High, 20, LoadSchedulingPriority::High, 30);
    submit(LoadSchedulingPriority::High, 10, LoadSchedulingPriority::High, 20);
    submit(LoadSchedulingPriority::High, 10, LoadSchedulingPriority::High, 21);
    // Bound Urgent must survive RunLocalFileIOAsync even with LOW fallback.
    submit(LoadSchedulingPriority::Urgent, 99, LoadSchedulingPriority::Low, 10);

    // Wait for all 6 submissions to be queued behind the blocker.
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    auto* cpu_pool = dynamic_cast<folly::CPUThreadPoolExecutor*>(io_executor.get());
    ASSERT_NE(cpu_pool, nullptr);
    while (cpu_pool->getPendingTaskCount() < 6 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(cpu_pool->getPendingTaskCount(), 6);

    release.set_value();
    unblock.dismiss();
    std::move(blocker).get();
    for (auto& f : work) std::move(f).get();
    EXPECT_EQ(order, (std::vector<int>{10, 20, 21, 30, 40, 50}));
}

TEST(AsyncLoadExecutorTest, LocalFileIOPoolUsesIndependentWeightedRoundsAndUpdates) {
    auto& pool = LocalFileIOPool::GetInstance();
    pool.Configure(1);
    auto restore = folly::makeGuard([&] {
        SetLoadSchedulingWeights(32, 8, 1);
        pool.Configure(0);
    });
    auto io_executor = pool.GetExecutor();
    ASSERT_TRUE(io_executor);

    for (auto weights : {std::array<int, 3>{32, 8, 1}, std::array<int, 3>{2, 1, 1}}) {
        std::promise<void> release, started;
        auto gate = release.get_future().share();
        auto blocker = folly::via(io_executor.get(), [&] {
            started.set_value();
            gate.wait();
        });
        auto unblock = folly::makeGuard([&] { release.set_value(); });
        started.get_future().wait();

        SetLoadSchedulingWeights(weights[0], weights[1], weights[2]);
        std::vector<int> order;
        std::vector<folly::Future<folly::Unit>> work;
        for (int cls = 2; cls >= 0; --cls) {
            auto priority = std::array{LoadSchedulingPriority::Urgent, LoadSchedulingPriority::High,
                                       LoadSchedulingPriority::Low}[cls];
            auto executor = ResolveLoadExecutor(io_executor.copy(), priority, 7);
            for (int i = 0; i < weights[cls] * 2; ++i) {
                work.push_back(folly::via(executor.get(), [&order, cls] { order.push_back(cls); }));
            }
        }
        // Consuming ASYNC_LOAD must not consume LocalFileIOPool's quotas.
        folly::via(ResolveLoadExecutor({}, LoadSchedulingPriority::Urgent, 7).get(), [] {}).get();
        release.set_value();
        unblock.dismiss();
        std::move(blocker).get();
        for (auto& f : work) std::move(f).get();
        std::vector<int> expected;
        for (int round = 0; round < 2; ++round)
            for (int cls = 0; cls < 3; ++cls) expected.insert(expected.end(), weights[cls], cls);
        EXPECT_EQ(order, expected);
    }
}

TEST(AsyncLoadExecutorTest, ReusesMatchingRequestContextAndRebindsOnMismatch) {
    auto exec_same = ResolveLoadExecutor({}, LoadSchedulingPriority::High, 42);
    auto exec_diff_seq = ResolveLoadExecutor({}, LoadSchedulingPriority::High, 43);
    milvus::OpContext ctx_same({}, 42);
    auto other = MakeLoadPriorityExecutor({1, 1}, std::make_shared<folly::NamedThreadFactory>("load-context"), 1);
    auto exec_other =
        ResolveLoadExecutor(folly::getKeepAliveToken(other.get()), &ctx_same, LoadSchedulingPriority::High);

    const folly::RequestContext* initial_ctx = nullptr;
    const folly::RequestContext* reused_ctx = nullptr;
    const folly::RequestContext* diff_seq_ctx = nullptr;
    const folly::RequestContext* diff_pool_ctx = nullptr;

    std::promise<void> initial_done, reused_done, diff_seq_done, diff_pool_done;
    auto initial_future = initial_done.get_future();
    auto reused_future = reused_done.get_future();
    auto diff_seq_future = diff_seq_done.get_future();
    auto diff_pool_future = diff_pool_done.get_future();

    exec_same->add([&] {
        initial_ctx = folly::RequestContext::try_get();
        exec_same->add([&] {
            reused_ctx = folly::RequestContext::try_get();
            reused_done.set_value();
        });
        exec_diff_seq->add([&] {
            diff_seq_ctx = folly::RequestContext::try_get();
            diff_seq_done.set_value();
        });
        exec_other->add([&] {
            diff_pool_ctx = folly::RequestContext::try_get();
            diff_pool_done.set_value();
        });
        initial_done.set_value();
    });
    initial_future.get();
    reused_future.get();
    diff_seq_future.get();
    diff_pool_future.get();

    ASSERT_NE(initial_ctx, nullptr);
    EXPECT_EQ(reused_ctx, initial_ctx);
    EXPECT_NE(diff_seq_ctx, initial_ctx);
    EXPECT_NE(diff_pool_ctx, initial_ctx);
}

TEST(AsyncLoadExecutorTest, LocalPoolCreationAndWeightUpdatesStayConsistent) {
    auto& pool = LocalFileIOPool::GetInstance();
    pool.Configure(0);
    auto restore = folly::makeGuard([&] {
        SetLoadSchedulingWeights(32, 8, 1);
        pool.Configure(0);
    });
    SetLoadSchedulingWeights(2, 1, 1);
    EXPECT_FALSE(pool.GetExecutor());

    // Exercise both lazy creation and creation racing the shared configuration.
    for (const bool concurrent : {false, true}) {
        if (concurrent) {
            auto creator = std::async(std::launch::async, [&] {
                for (int i = 0; i < 32; ++i) {
                    pool.Configure(0);
                    pool.Configure(1);
                }
            });
            auto updater = std::async(std::launch::async, [] {
                for (int i = 0; i < 32; ++i) {
                    SetLoadSchedulingWeights(1, 1, 1);
                    SetLoadSchedulingWeights(2, 1, 1);
                }
            });
            creator.get();
            updater.get();
        } else {
            pool.Configure(1);
        }
        auto executor = pool.GetExecutor();
        ASSERT_TRUE(executor);
        std::promise<void> started, release;
        auto gate = release.get_future().share();
        auto blocker = folly::via(executor.get(), [&] {
            started.set_value();
            gate.wait();
        });
        auto unblock = folly::makeGuard([&] { release.set_value(); });
        started.get_future().wait();
        std::vector<int> order;
        std::vector<folly::Future<folly::Unit>> work;
        for (int cls = 2; cls >= 0; --cls) {
            const auto priority = std::array{LoadSchedulingPriority::Urgent, LoadSchedulingPriority::High,
                                             LoadSchedulingPriority::Low}[cls];
            auto bound = ResolveLoadExecutor(executor.copy(), priority, 7);
            for (int i = 0; i < (cls == 0 ? 4 : 2); ++i) {
                work.push_back(folly::via(bound.get(), [&order, cls] { order.push_back(cls); }));
            }
        }
        release.set_value();
        unblock.dismiss();
        std::move(blocker).get();
        for (auto& future : work) {
            std::move(future).get();
        }
        EXPECT_EQ(order, (std::vector<int>{0, 0, 1, 2, 0, 0, 1, 2}));
    }
}

// Freeze the worker so order depends on the selected queue, not execution races.
TEST(AsyncLoadExecutorTest, QueueImplementationIsFixedAtPoolCreation) {
    auto restore = folly::makeGuard([] { SetLoadSequenceQueueEnabled(true); });
    for (const bool enabled : {false, true}) {
        for (const uint8_t priorities : {uint8_t{1}, uint8_t{2}}) {
            SCOPED_TRACE(enabled);
            SCOPED_TRACE(priorities);
            SetLoadSequenceQueueEnabled(enabled);
            auto pool = MakeLoadPriorityExecutor({1, 1}, std::make_shared<folly::NamedThreadFactory>("queue-choice"),
                                                 priorities);
            EXPECT_EQ(pool->getNumPriorities(), enabled ? 3 : priorities);
            // Changing startup configuration cannot mutate an existing pool.
            SetLoadSequenceQueueEnabled(!enabled);
            SetLoadPriorityExecutorWeights(*pool, {32, 8, 1});
            std::promise<void> started, release;
            auto gate = release.get_future().share();
            auto blocker = folly::via(pool.get(), [&] {
                started.set_value();
                gate.wait();
            });
            auto unblock = folly::makeGuard([&] { release.set_value(); });
            started.get_future().wait();
            std::vector<int> order;
            std::vector<folly::Future<folly::Unit>> work;
            work.reserve(5);
            auto submit = [&](LoadSchedulingPriority priority, uint64_t sequence, int id) {
                auto bound = ResolveLoadExecutor(folly::getKeepAliveToken(pool.get()), priority, sequence);
                EXPECT_EQ(GetLoadSequence(bound.get()), sequence);
                EXPECT_EQ(ResolveLoadSchedulingPriority(bound.get(), priority == LoadSchedulingPriority::Low
                                                                         ? LoadSchedulingPriority::Low
                                                                         : LoadSchedulingPriority::High),
                          priority);
                work.push_back(folly::via(bound.get(), [&order, id] { order.push_back(id); }));
            };
            submit(LoadSchedulingPriority::Low, 10, 1);
            submit(LoadSchedulingPriority::High, 20, 2);
            submit(LoadSchedulingPriority::Urgent, 30, 3);
            submit(LoadSchedulingPriority::High, 10, 4);
            submit(LoadSchedulingPriority::Low, 5, 5);
            release.set_value();
            unblock.dismiss();
            std::move(blocker).get();
            for (auto& task : work) std::move(task).get();
            const auto expected = enabled           ? std::vector<int>{3, 4, 2, 5, 1}
                                  : priorities == 1 ? std::vector<int>{1, 2, 3, 4, 5}
                                                    : std::vector<int>{2, 3, 4, 1, 5};
            EXPECT_EQ(order, expected);
            pool->join();
        }
    }
}

TEST(AsyncLoadExecutorTest, WeightUpdateRejectsAnUnrelatedQueue) {
    folly::CPUThreadPoolExecutor unrelated(1);
    EXPECT_THROW(SetLoadPriorityExecutorWeights(unrelated, {2, 1, 1}), milvus::SegcoreError);
}

}  // namespace
}  // namespace milvus::cachinglayer
