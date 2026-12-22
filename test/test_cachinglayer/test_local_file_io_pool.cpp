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

#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "cachinglayer/LocalFileIOPool.h"
#include "common/EasyAssert.h"
#include "folly/ScopeGuard.h"
#include "folly/coro/BlockingWait.h"
#include "folly/coro/WithCancellation.h"
#include "folly/futures/Future.h"
#include "folly/system/ThreadName.h"
#include "gtest/gtest.h"

namespace milvus::cachinglayer {
namespace {

class LocalFileIOPoolTest : public testing::Test {
 protected:
    void
    TearDown() override {
        LocalFileIOPool::GetInstance().Configure(0);
    }
};

TEST_F(LocalFileIOPoolTest, LocalFileIOPoolUsesPriorityWorkerExecutor) {
    auto& pool = LocalFileIOPool::GetInstance();
    pool.Configure(1);
    auto executor = pool.GetExecutor();
    ASSERT_TRUE(executor);
    auto promise = std::make_shared<folly::Promise<std::string>>();
    auto future = promise->getSemiFuture();

    executor->add([promise]() { promise->setValue(folly::getCurrentThreadName().value_or("")); });

    auto thread_name = std::move(future).get();
    EXPECT_EQ(thread_name.rfind("MILVUS_LF_IO_", 0), 0);
    EXPECT_EQ(executor->getNumPriorities(), 3);
}

TEST_F(LocalFileIOPoolTest, SameWorkerCountDoesNotReplaceActiveExecutor) {
    auto& pool = LocalFileIOPool::GetInstance();
    pool.Configure(1);
    auto executor = pool.GetExecutor();
    ASSERT_TRUE(executor);
    auto* original_executor = executor.get();
    auto task_started_promise = std::make_shared<std::promise<void>>();
    auto task_started = task_started_promise->get_future();
    auto release_task_promise = std::make_shared<std::promise<void>>();
    auto release_task = release_task_promise->get_future().share();
    bool task_released = false;
    auto release_guard = folly::makeGuard([&]() {
        if (!task_released) {
            release_task_promise->set_value();
        }
    });
    executor->add([task_started_promise, release_task]() {
        task_started_promise->set_value();
        release_task.wait();
    });
    ASSERT_EQ(task_started.wait_for(std::chrono::seconds(2)), std::future_status::ready);

    auto configure = std::async(std::launch::async, [&pool]() { pool.Configure(1); });
    auto configure_status = configure.wait_for(std::chrono::seconds(2));
    if (configure_status != std::future_status::ready) {
        release_task_promise->set_value();
        task_released = true;
        release_guard.dismiss();
        configure.get();
        FAIL() << "same-size configuration waited for the active executor";
    }
    configure.get();
    EXPECT_EQ(pool.GetExecutor().get(), original_executor);

    release_task_promise->set_value();
    task_released = true;
    release_guard.dismiss();
}

TEST_F(LocalFileIOPoolTest, ShrinkingLocalFileIOPoolDrainsQueuedTasks) {
    auto& pool = LocalFileIOPool::GetInstance();
    pool.Configure(2);
    auto executor = pool.GetExecutor();
    ASSERT_TRUE(executor);
    auto release_tasks_promise = std::make_shared<std::promise<void>>();
    auto release_tasks = release_tasks_promise->get_future().share();
    bool tasks_released = false;
    auto release_guard = folly::makeGuard([&]() {
        if (!tasks_released) {
            release_tasks_promise->set_value();
        }
    });
    auto first_started_promise = std::make_shared<std::promise<void>>();
    auto first_started = first_started_promise->get_future();
    auto second_started_promise = std::make_shared<std::promise<void>>();
    auto second_started = second_started_promise->get_future();
    executor->add([first_started_promise, release_tasks]() {
        first_started_promise->set_value();
        release_tasks.wait();
    });
    executor->add([second_started_promise, release_tasks]() {
        second_started_promise->set_value();
        release_tasks.wait();
    });
    ASSERT_EQ(first_started.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    ASSERT_EQ(second_started.wait_for(std::chrono::seconds(2)), std::future_status::ready);

    auto completed = std::make_shared<std::atomic<size_t>>(0);
    std::vector<std::future<void>> queued;
    for (size_t i = 0; i < 4; ++i) {
        auto promise = std::make_shared<std::promise<void>>();
        queued.push_back(promise->get_future());
        executor->add([completed, promise]() {
            completed->fetch_add(1);
            promise->set_value();
        });
    }

    auto configure = std::async(std::launch::async, [&pool]() { pool.Configure(1); });
    EXPECT_EQ(configure.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout);

    release_tasks_promise->set_value();
    tasks_released = true;
    release_guard.dismiss();
    configure.get();
    for (auto& future : queued) {
        EXPECT_NO_THROW(future.get());
    }
    EXPECT_EQ(completed->load(), queued.size());
}

TEST_F(LocalFileIOPoolTest, InvalidLocalFileIOConfiguration) {
    // Test with zero threads
    EXPECT_NO_THROW(LocalFileIOPool::GetInstance().Configure(0));

    // Test with negative number of threads
    EXPECT_NO_THROW(LocalFileIOPool::GetInstance().Configure(-1));
}

// Test local file I/O configuration changes
TEST_F(LocalFileIOPoolTest, LocalFileIOConfigurationChanges) {
    // Set initial executor
    LocalFileIOPool::GetInstance().Configure(2);

    // Change local file I/O configuration
    LocalFileIOPool::GetInstance().Configure(4);

    EXPECT_EQ(LocalFileIOPool::GetInstance().GetWorkerCount(), 4);
}

TEST_F(LocalFileIOPoolTest, DisabledPoolUsesDefaultAsyncLoadWorker) {
    auto& pool = LocalFileIOPool::GetInstance();
    pool.Configure(0);
    EXPECT_FALSE(pool.GetExecutor());
    EXPECT_EQ(pool.GetWorkerCount(), 0);
    std::string worker;
    folly::coro::blockingWait(RunLocalFileIOAsync([&] { worker = folly::getCurrentThreadName().value_or(""); },
                                                  LoadSchedulingPriority::High));
    EXPECT_TRUE(worker.starts_with("MILVUS_ASYNC_")) << worker;
}

TEST_F(LocalFileIOPoolTest, CancellationDrainsOperationAndPreservesWriteError) {
    LocalFileIOPool::GetInstance().Configure(1);
    folly::CancellationSource source;
    std::promise<void> started, release;
    auto gate = release.get_future().share();
    auto io = RunLocalFileIOAsync(
        [&] {
            started.set_value();
            gate.wait();
            throw SegcoreError(ErrorCode::FileWriteFailed, "write failed");
        },
        LoadSchedulingPriority::Low);
    auto result = std::async(std::launch::async, [&] {
        folly::coro::blockingWait(folly::coro::co_withCancellation(source.getToken(), std::move(io)));
    });
    auto unblock = folly::makeGuard([&] { release.set_value(); });
    ASSERT_EQ(started.get_future().wait_for(std::chrono::seconds(2)), std::future_status::ready);
    source.requestCancellation();
    EXPECT_EQ(result.wait_for(std::chrono::milliseconds(0)), std::future_status::timeout);
    release.set_value();
    unblock.dismiss();
    try {
        result.get();
        FAIL() << "expected the file operation to fail";
    } catch (const SegcoreError& error) {
        EXPECT_EQ(error.get_error_code(), ErrorCode::FileWriteFailed);
    }
}

}  // namespace
}  // namespace milvus::cachinglayer
