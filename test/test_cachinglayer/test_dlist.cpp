#include <folly/CancellationToken.h>
#include <folly/ScopeGuard.h>
#include <folly/executors/InlineExecutor.h>
#include <folly/executors/ManualExecutor.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <future>
#include <limits>
#include <map>
#include <memory>
#include <thread>
#include <vector>

#include "cachinglayer/Utils.h"
#include "cachinglayer/lrucache/DList.h"
#include "cachinglayer_test_utils.h"
#include "common/EasyAssert.h"
#include "mock_list_node.h"
#include "syncpoint/sync_point.h"

using milvus::cachinglayer::cid_t;
using milvus::cachinglayer::EvictionConfig;
using milvus::cachinglayer::LoadingOverheadConfig;
using milvus::cachinglayer::LoadingOverheadDimension;
using milvus::cachinglayer::LoadingOverheadGroupBinding;
using milvus::cachinglayer::LoadingOverheadGroupHandle;
using milvus::cachinglayer::LoadingOverheadPolicy;
using milvus::cachinglayer::LoadingOverheadUpdateResult;
using milvus::cachinglayer::LoadingResourceUsage;
using milvus::cachinglayer::ResourceUsage;
using milvus::cachinglayer::internal::DList;
using milvus::cachinglayer::internal::DListTestFriend;
using milvus::cachinglayer::internal::ListNode;
using milvus::cachinglayer::internal::MockListNode;
using ::testing::StrictMock;
using DLF = DListTestFriend;

namespace {

// Observe asynchronous delivery without consuming a SemiFuture.
template <typename Future>
bool
WaitUntilReady(const Future& future) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!future.isReady() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return future.isReady();
}

}  // namespace

class DListTest : public ::testing::Test {
 protected:
    ResourceUsage initial_limit{100, 50};
    // Set watermarks relative to the limit
    ResourceUsage low_watermark{80, 40};   // 80%
    ResourceUsage high_watermark{90, 45};  // 90%
    // Use a very long interval to disable background eviction for most tests
    EvictionConfig eviction_config_{10,    // cache_touch_window (10 ms)
                                    true,  // enable background eviction
                                    100};  // eviction_interval (100 ms)

    std::shared_ptr<DList> dlist;
    // Keep track of nodes to prevent them from being deleted prematurely
    std::vector<std::shared_ptr<MockListNode>> managed_nodes;
    // Keep track of nodes that are loading
    std::map<std::shared_ptr<MockListNode>, ResourceUsage> loading_nodes;

    DListTest() = default;

    void
    SetUp() override {
        dlist = std::make_shared<DList>(true, initial_limit, low_watermark, high_watermark, eviction_config_);
        managed_nodes.clear();
        loading_nodes.clear();
    }

    void
    TearDown() override {
        managed_nodes.clear();
        loading_nodes.clear();
        dlist.reset();
    }

    // Helper method to reserve memory with a large timeout for testing
    // This simulates the old synchronous reserveMemory behavior
    bool
    reserveLoadingMemorySync(const ResourceUsage& size,
                             std::chrono::milliseconds timeout = std::chrono::milliseconds(100)) {
        // Use 1 hour timeout for tests
        auto future = dlist->ReserveLoadingResourceWithTimeout(size, timeout);
        return std::move(future).get();
    }

    void
    releaseLoadingMemory(const ResourceUsage& size) {
        dlist->ReleaseLoadingResource(size);
    }

    LoadingOverheadGroupHandle
    CreateMemoryGroup(LoadingOverheadPolicy policy) {
        return dlist->CreateLoadingOverheadGroup(LoadingOverheadDimension::kMemory, std::move(policy));
    }

    // Helper to create a mock node, simulate loading it, and add it to the list.
    // Returns a raw pointer, but ownership is managed by the shared_ptr in managed_nodes.
    MockListNode*
    add_and_load_node(ResourceUsage size, const std::string& key = "key", cid_t cid = 0, int pin_count = 0) {
        // reserve 3x the size for loading
        ResourceUsage loading_size = 3 * size;
        // Check if adding this node would exceed capacity before creating/adding it.
        // We want to use add_and_load_node to create a DList in valid state.
        ResourceUsage current_usage = get_using_memory();
        ResourceUsage limit = DLF::get_max_memory(*dlist);
        if (!limit.CanHold(current_usage + loading_size)) {
            throw std::invalid_argument("Adding this node would exceed capacity");
        }

        auto reserve_result = reserveLoadingMemorySync(loading_size);
        if (!reserve_result) {
            throw std::invalid_argument("Failed to reserve loading memory");
        }
        auto node_ptr = std::make_shared<StrictMock<MockListNode>>(dlist.get(), key, cid);
        managed_nodes.push_back(node_ptr);
        MockListNode* node = node_ptr.get();
        releaseLoadingMemory(loading_size);

        node->test_set_state(ListNode::State::LOADED);
        node->test_set_loaded_size(size);
        node->test_set_pin_count(pin_count);

        // Manually adjust used memory and list pointers
        DLF::test_add_used_memory(dlist.get(), size);
        DLF::test_push_head(dlist.get(), node);
        node->test_set_state(ListNode::State::CACHED);

        if (pin_count == 0) {
            DLF::test_add_evictable_memory(dlist.get(), size);
        }

        return node;
    }

    [[nodiscard]] ResourceUsage
    get_using_memory() const {
        return DLF::get_using_memory(*dlist);
    }

    [[nodiscard]] ResourceUsage
    get_used_memory() const {
        return DLF::get_used_memory(*dlist);
    }

    [[nodiscard]] ResourceUsage
    get_loading_memory() const {
        return DLF::get_loading_memory(*dlist);
    }
};

TEST_F(DListTest, Initialization) {
    EXPECT_TRUE(dlist->IsEmpty());
    EXPECT_EQ(get_used_memory(), ResourceUsage{});
    EXPECT_EQ(get_loading_memory(), ResourceUsage{});
    EXPECT_EQ(DLF::get_head(*dlist), nullptr);
    EXPECT_EQ(DLF::get_tail(*dlist), nullptr);
}

TEST(DListNotificationTest, CachedUnpinDoesNotWaitForListLock) {
    EvictionConfig config;
    config.cache_touch_window = std::chrono::hours(1);
    auto dlist =
        std::make_shared<DList>(true, ResourceUsage{100, 0}, ResourceUsage{80, 0}, ResourceUsage{90, 0}, config);
    ::testing::NiceMock<MockListNode> node(dlist.get());
    node.test_set_loaded_size({20, 0});
    node.test_set_state(ListNode::State::CACHED);
    dlist->ChargeLoadedResource({20, 0});
    dlist->touchItem(&node, true, ResourceUsage{20, 0});
    auto [need_load, pin] = node.pin();
    ASSERT_FALSE(need_load);

    auto lock = DLF::test_lock_list(dlist.get());
    auto unpin = std::async(std::launch::async, [pin = std::get<ListNode::NodePin>(std::move(pin))]() mutable {
        auto held = std::move(pin);
    });
    EXPECT_EQ(unpin.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    lock.unlock();
    unpin.get();
    EXPECT_EQ(node.test_get_pin_count(), 0);
}

TEST(DListNotificationTest, ReservationExitsRestoreNotificationState) {
    for (const bool group_aware : {false, true}) {
        SCOPED_TRACE(group_aware);
        auto dlist = std::make_shared<DList>(true, ResourceUsage{100, 0}, ResourceUsage{80, 0}, ResourceUsage{90, 0},
                                             EvictionConfig{});
        auto reserve = [&](int64_t size, std::chrono::milliseconds timeout) {
            return group_aware ? dlist->ReserveLoadingResourceWithTimeout({{size, 0}, {}, {}}, nullptr, timeout)
                                     .deferValue([](auto result) { return result.success; })
                               : dlist->ReserveLoadingResourceWithTimeout({size, 0}, timeout);
        };
        ASSERT_TRUE(std::move(reserve(100, std::chrono::milliseconds(0))).get());
        EXPECT_FALSE(DLF::test_notifications_needed(*dlist));
        EXPECT_FALSE(std::move(reserve(101, std::chrono::milliseconds(-1))).get());
        EXPECT_FALSE(DLF::test_notifications_needed(*dlist));
        EXPECT_FALSE(std::move(reserve(1, std::chrono::milliseconds(0))).get());
        EXPECT_FALSE(DLF::test_notifications_needed(*dlist));
        if (group_aware) {
            LoadingOverheadConfig invalid{LoadingOverheadGroupBinding{nullptr, 1}, std::nullopt};
            EXPECT_THROW(dlist->ReserveLoadingResourceWithTimeout({{}, {}, {}}, &invalid, std::chrono::milliseconds(0)),
                         milvus::SegcoreError);
            EXPECT_FALSE(DLF::test_notifications_needed(*dlist));
        }

        auto pending = reserve(1, std::chrono::milliseconds(-1));
        EXPECT_TRUE(DLF::test_notifications_needed(*dlist));
        EXPECT_FALSE(std::move(reserve(1, std::chrono::milliseconds(0))).get());
        EXPECT_TRUE(DLF::test_notifications_needed(*dlist));
        DLF::test_clear_waiting_queue(dlist.get());
        EXPECT_FALSE(std::move(pending).get());
        EXPECT_FALSE(DLF::test_notifications_needed(*dlist));
        dlist->ReleaseLoadingResource({100, 0});
    }
}

#ifdef ENABLE_SYNCPOINT
TEST(DListNotificationTest, UnpinDuringReservationDoesNotLoseNotification) {
    for (const bool group_aware : {false, true}) {
        for (const auto* point : {"DList::Reserve:BeforeAttempt", "DList::Reserve:BeforeEnqueue"}) {
            SCOPED_TRACE(group_aware);
            SCOPED_TRACE(point);
            EvictionConfig config;
            config.cache_touch_window = std::chrono::hours(1);
            auto dlist = std::make_shared<DList>(true, ResourceUsage{100, 0}, ResourceUsage{80, 0},
                                                 ResourceUsage{90, 0}, config);
            ::testing::NiceMock<MockListNode> node(dlist.get());
            node.test_set_loaded_size({100, 0});
            node.test_set_state(ListNode::State::CACHED);
            dlist->ChargeLoadedResource({100, 0});
            dlist->touchItem(&node, true, ResourceUsage{100, 0});
            auto [need_load, pin] = node.pin();
            ASSERT_FALSE(need_load);

            auto* sync = milvus::SyncPoint::GetInstance();
            sync->Reset();
            auto reset = folly::makeGuard([&] { sync->Reset(); });
            std::promise<void> reached;
            auto reached_future = reached.get_future();
            std::promise<void> resume;
            auto resume_future = resume.get_future();
            sync->SetCallBack(point, [&](void*) {
                reached.set_value();
                resume_future.wait();
            });
            sync->EnableProcessing();
            auto reserve = std::async(std::launch::async, [&] {
                auto pending = group_aware
                                   ? dlist
                                         ->ReserveLoadingResourceWithTimeout({{40, 0}, {}, {}}, nullptr,
                                                                             std::chrono::milliseconds(-1))
                                         .deferValue([](auto result) { return result.success; })
                                   : dlist->ReserveLoadingResourceWithTimeout({40, 0}, std::chrono::milliseconds(-1));
                return std::move(pending).via(&folly::InlineExecutor::instance());
            });
            EXPECT_EQ(reached_future.wait_for(std::chrono::seconds(1)), std::future_status::ready);
            EXPECT_TRUE(DLF::test_notifications_needed(*dlist));
            auto unpin = std::async(std::launch::async, [pin = std::get<ListNode::NodePin>(std::move(pin))]() mutable {
                auto held = std::move(pin);
            });
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
            while (node.test_get_pin_count() != 0 && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::yield();
            }
            EXPECT_EQ(node.test_get_pin_count(), 0);
            // A reservation is active even though it has not enqueued anything yet.
            EXPECT_EQ(unpin.wait_for(std::chrono::seconds(1)), std::future_status::ready);
            resume.set_value();
            auto pending = reserve.get();
            unpin.get();
            EXPECT_TRUE(WaitUntilReady(pending));
            if (!pending.isReady()) {
                DLF::test_clear_waiting_queue(dlist.get());
            }
            EXPECT_TRUE(std::move(pending).get());
            EXPECT_FALSE(DLF::test_notifications_needed(*dlist));
            dlist->ReleaseLoadingResource({40, 0});
        }
    }
}
#endif

// Inline callbacks probe lock release; they do not require recursive notification scheduling.
TEST(DListInlineCompletionTest, NotificationsAllowReentry) {
    enum class Trigger { Release, Cancel, Timeout, Clear, Shrink };
    for (const bool group_aware : {false, true}) {
        for (const auto trigger :
             {Trigger::Release, Trigger::Cancel, Trigger::Timeout, Trigger::Clear, Trigger::Shrink}) {
            SCOPED_TRACE(group_aware);
            SCOPED_TRACE(static_cast<int>(trigger));
            auto dlist = std::make_shared<DList>(true, ResourceUsage{100, 0}, ResourceUsage{5, 0}, ResourceUsage{10, 0},
                                                 EvictionConfig{});
            ASSERT_TRUE(
                std::move(dlist->ReserveLoadingResourceWithTimeout({100, 0}, std::chrono::milliseconds(0))).get());
            folly::CancellationSource cancellation;
            milvus::OpContext ctx(cancellation.getToken());
            auto timeout = trigger == Trigger::Timeout ? std::chrono::milliseconds(10) : std::chrono::milliseconds(-1);
            auto reservation =
                group_aware
                    ? dlist->ReserveLoadingResourceWithTimeout({{30, 0}, {}, {10, 0}}, nullptr, timeout, &ctx)
                          .deferValue([](auto result) {
                              EXPECT_EQ(result.reserved, (result.success ? ResourceUsage{40, 0} : ResourceUsage{}));
                              return result.success;
                          })
                    : dlist->ReserveLoadingResourceWithTimeout({40, 0}, timeout, &ctx);
            auto result = std::move(reservation).via(&folly::InlineExecutor::instance()).thenValue([&](bool success) {
                EXPECT_TRUE(dlist->IsEmpty());
                EXPECT_EQ(DLF::get_waiting_request_count(*dlist), 0);
                if (success) {
                    if (group_aware) {
                        dlist->ReleaseLoadingResource({{30, 0}, {}, {10, 0}}, nullptr);
                    } else {
                        dlist->ReleaseLoadingResource({40, 0});
                    }
                }
                return success;
            });
            switch (trigger) {
                case Trigger::Release:
                    dlist->ReleaseLoadingResource({100, 0});
                    break;
                case Trigger::Cancel:
                    cancellation.requestCancellation();
                    break;
                case Trigger::Timeout:
                    break;
                case Trigger::Clear:
                    DLF::test_clear_waiting_queue(dlist.get());
                    break;
                case Trigger::Shrink:
                    DLF::test_sub_loading_memory(dlist.get(), {100, 0});
                    ASSERT_TRUE(dlist->UpdateMaxLimit({20, 0}));
                    break;
            }
            EXPECT_EQ(std::move(result).get(std::chrono::seconds(2)), trigger == Trigger::Release);
            if (trigger != Trigger::Release && trigger != Trigger::Shrink) {
                dlist->ReleaseLoadingResource({100, 0});
            }
            EXPECT_EQ(DLF::get_loading_memory(*dlist), ResourceUsage{});
        }
    }
}

TEST(DListNotificationTest, QueuedLoadsRunOnWaitingExecutor) {
    for (const bool group_aware : {false, true}) {
        SCOPED_TRACE(group_aware);
        constexpr int kLoads = 64;
        const ResourceUsage capacity{2 * kLoads, 0};
        const ResourceUsage loaded{1, 0};
        const ResourceUsage overhead{kLoads, 0};
        auto dlist = std::make_shared<DList>(true, capacity, capacity, capacity, EvictionConfig{});
        ASSERT_TRUE(std::move(dlist->ReserveLoadingResourceWithTimeout(capacity, std::chrono::milliseconds(0))).get());

        folly::ManualExecutor executor;
        int completed = 0;
        std::vector<folly::Future<folly::Unit>> loads;
        loads.reserve(kLoads);
        for (int i = 0; i < kLoads; ++i) {
            auto reservation = group_aware ? dlist
                                                 ->ReserveLoadingResourceWithTimeout({loaded, {}, overhead}, nullptr,
                                                                                     std::chrono::milliseconds(-1))
                                                 .deferValue([&](auto result) {
                                                     EXPECT_EQ(result.reserved, loaded + overhead);
                                                     return result.success;
                                                 })
                                           : dlist->ReserveLoadingResourceWithTimeout(loaded + overhead,
                                                                                      std::chrono::milliseconds(-1));
            loads.push_back(std::move(reservation).via(&executor).thenValue([&](bool success) {
                ASSERT_TRUE(success);
                ++completed;
                // Keep resident data charged: releasing temporary overhead alone must drain the queue.
                dlist->ChargeLoadedResource(loaded);
                if (group_aware) {
                    dlist->ReleaseLoadingResource({loaded, {}, overhead}, nullptr);
                } else {
                    dlist->ReleaseLoadingResource(loaded + overhead);
                }
            }));
        }
        ASSERT_EQ(DLF::get_waiting_request_count(*dlist), kLoads);
        dlist->ReleaseLoadingResource(capacity);
        EXPECT_EQ(completed, 0);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (completed < kLoads && std::chrono::steady_clock::now() < deadline) {
            executor.drain();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        for (auto& load : loads) {
            ASSERT_TRUE(WaitUntilReady(load));
            EXPECT_NO_THROW(std::move(load).get());
        }
        EXPECT_EQ(completed, kLoads);
        EXPECT_EQ(DLF::get_waiting_request_count(*dlist), 0);
        EXPECT_EQ(DLF::get_loading_memory(*dlist), ResourceUsage{});
        EXPECT_EQ(DLF::get_used_memory(*dlist), (ResourceUsage{kLoads, 0}));
        dlist->RefundLoadedResource({kLoads, 0});
    }
}

TEST(DListNotificationTest, QueueClearCompletesAfterListDestruction) {
    const ResourceUsage capacity{100, 0};
    auto dlist = std::make_shared<DList>(true, capacity, capacity, capacity, EvictionConfig{});
    ASSERT_TRUE(std::move(dlist->ReserveLoadingResourceWithTimeout(capacity, std::chrono::milliseconds(0))).get());
    const std::weak_ptr<DList> weak_dlist = dlist;
    folly::CancellationSource cancellation;
    milvus::OpContext ctx(cancellation.getToken());
    folly::ManualExecutor executor;
    int completed = 0;
    std::vector<folly::Future<folly::Unit>> waiters;
    waiters.reserve(2);
    for (const bool group_aware : {false, true}) {
        auto reservation = group_aware
                               ? dlist
                                     ->ReserveLoadingResourceWithTimeout({{1, 0}, {}, {}}, nullptr,
                                                                         std::chrono::milliseconds(-1), &ctx)
                                     .deferValue([](auto result) { return result.success; })
                               : dlist->ReserveLoadingResourceWithTimeout({1, 0}, std::chrono::milliseconds(-1), &ctx);
        waiters.push_back(std::move(reservation).via(&executor).thenValue([&, group_aware](bool success) {
            EXPECT_FALSE(success);
            EXPECT_TRUE(weak_dlist.expired());
            ++completed;
            if (!group_aware) {
                throw std::runtime_error("notification consumer failed");
            }
        }));
    }
    DLF::test_clear_waiting_queue(dlist.get());
    dlist->ReleaseLoadingResource(capacity);
    dlist.reset();
    EXPECT_EQ(completed, 0);
    executor.drain();
    ASSERT_TRUE(waiters[0].isReady());
    ASSERT_TRUE(waiters[1].isReady());
    EXPECT_THROW(std::move(waiters[0]).get(), std::runtime_error);
    EXPECT_NO_THROW(std::move(waiters[1]).get());
    EXPECT_EQ(completed, 2);
}

TEST(DListInlineCompletionTest, CancellationNotifiesBeforeRequestLeavesQueue) {
    auto dlist = std::make_shared<DList>(true, ResourceUsage{100, 0}, ResourceUsage{80, 0}, ResourceUsage{90, 0},
                                         EvictionConfig{});
    ASSERT_TRUE(std::move(dlist->ReserveLoadingResourceWithTimeout({100, 0}, std::chrono::milliseconds(0))).get());
    auto head = dlist->ReserveLoadingResourceWithTimeout({40, 0}, std::chrono::seconds(10));
    folly::CancellationSource cancellation;
    milvus::OpContext ctx(cancellation.getToken());
    auto tail = dlist->ReserveLoadingResourceWithTimeout({20, 0}, std::chrono::milliseconds(-1), &ctx)
                    .via(&folly::InlineExecutor::instance())
                    .thenValue([&](bool success) {
                        EXPECT_TRUE(dlist->IsEmpty());
                        EXPECT_EQ(DLF::get_waiting_request_count(*dlist), 1);
                        return success;
                    });
    ASSERT_FALSE(head.isReady());
    ASSERT_FALSE(tail.isReady());
    // The blocked head has an earlier deadline, so handling cancellation cannot pop the tail.
    cancellation.requestCancellation();
    EXPECT_FALSE(std::move(tail).get(std::chrono::seconds(2)));
    EXPECT_FALSE(head.isReady());
    dlist->ReleaseLoadingResource({100, 0});
    EXPECT_TRUE(std::move(head).get());
    dlist->ReleaseLoadingResource({40, 0});
    EXPECT_EQ(DLF::get_waiting_request_count(*dlist), 0);
    EXPECT_EQ(DLF::get_loading_memory(*dlist), ResourceUsage{});
}

TEST(DListInlineCompletionTest, BonusLeavesClaimToOwner) {
    struct Node : MockListNode {
        using ListNode::mark_loaded;
        using ListNode::set_error;
        using MockListNode::MockListNode;
    };
    auto dlist = std::make_shared<DList>(true, ResourceUsage{100, 0}, ResourceUsage{80, 0}, ResourceUsage{90, 0},
                                         EvictionConfig{});
    ::testing::NiceMock<Node> node(dlist.get());
    auto claim = [&] {
        return std::get<folly::SemiFuture<ListNode::NodePin>>(node.pin().second)
            .via(&folly::InlineExecutor::instance());
    };
    auto owner = claim();
    auto waiter = claim();
    node.mark_loaded([] { ADD_FAILURE() << "bonus replaced a claimed load"; }, false);
    EXPECT_FALSE(owner.isReady());
    EXPECT_FALSE(waiter.isReady());
    node.set_error(folly::make_exception_wrapper<std::runtime_error>("estimate failed"));
    ASSERT_TRUE(owner.isReady());
    ASSERT_TRUE(waiter.isReady());
    EXPECT_THROW(std::move(owner).get(), std::runtime_error);
    EXPECT_THROW(std::move(waiter).get(), std::runtime_error);
}

TEST(DListInlineCompletionTest, BonusPublicationNotifiesAfterNodeUnlock) {
    class BonusNode : public MockListNode {
     public:
        using MockListNode::MockListNode;
        void
        LoadBonus(DList& dlist) {
            mark_loaded(
                [&] {
                    loaded_size_ = {20, 0};
                    dlist.ChargeLoadedResource(loaded_size_);
                },
                false);
        }
    };
    auto dlist = std::make_shared<DList>(true, ResourceUsage{100, 0}, ResourceUsage{80, 0}, ResourceUsage{90, 0},
                                         EvictionConfig{});
    ::testing::NiceMock<BonusNode> node(dlist.get());
    ASSERT_TRUE(std::move(dlist->ReserveLoadingResourceWithTimeout({100, 0}, std::chrono::milliseconds(0))).get());
    auto pending = dlist->ReserveLoadingResourceWithTimeout({20, 0}, std::chrono::milliseconds(-1))
                       .via(&folly::InlineExecutor::instance())
                       .thenValue([&](bool success) {
                           EXPECT_TRUE(success);
                           EXPECT_FALSE(node.is_loaded_or_cached());
                           dlist->ReleaseLoadingResource({20, 0});
                       });
    ASSERT_FALSE(pending.isReady());
    // Make room for the bonus without notifying waiters before it is published.
    DLF::test_sub_loading_memory(dlist.get(), {20, 0});
    node.LoadBonus(*dlist);
    ASSERT_TRUE(WaitUntilReady(pending));
    EXPECT_NO_THROW(std::move(pending).get());
    dlist->ReleaseLoadingResource({80, 0});
    EXPECT_EQ(DLF::get_using_memory(*dlist), ResourceUsage{});
}

TEST_F(DListTest, LoadingOverheadGroupNeedsNoSeparateTracker) {
    auto group = CreateMemoryGroup(LoadingOverheadPolicy::Executor(1));
    ASSERT_NE(group, nullptr);

    LoadingOverheadConfig config{
        LoadingOverheadGroupBinding{group, 10},
        std::nullopt,
    };
    EXPECT_NO_THROW(dlist->BindLoadingOverheadGroups(config));
    dlist->UnbindLoadingOverheadGroups(config);
}

TEST_F(DListTest, PrivateOverheadIsReservedPerRequestEvenWhenGroupsAreFull) {
    LoadingOverheadConfig binding{
        LoadingOverheadGroupBinding{CreateMemoryGroup(LoadingOverheadPolicy::Budget(30)), 0},
        LoadingOverheadGroupBinding{
            dlist->CreateLoadingOverheadGroup(LoadingOverheadDimension::kFile, LoadingOverheadPolicy::Budget(5)), 0}};
    dlist->BindLoadingOverheadGroups(binding);
    const LoadingResourceUsage usage{{10, 3}, {20, 7}, {100, 50}};

    auto reserve = [&] {
        return std::move(dlist->ReserveLoadingResourceWithTimeout(usage, &binding, std::chrono::milliseconds(0))).get();
    };
    auto first = reserve();
    ASSERT_TRUE(first.success);
    EXPECT_EQ(first.reserved, (ResourceUsage{60, 15}));
    auto second = reserve();
    ASSERT_TRUE(second.success);
    EXPECT_EQ(second.reserved, (ResourceUsage{30, 10}));
    EXPECT_EQ(get_loading_memory(), (ResourceUsage{90, 25}));

    // A capped shared delta cannot make the third request's private allocations free.
    EXPECT_FALSE(reserve().success);
    EXPECT_EQ(get_loading_memory(), (ResourceUsage{90, 25}));
    EXPECT_EQ(dlist->ReleaseLoadingResource(usage, &binding), (ResourceUsage{30, 10}));
    EXPECT_EQ(dlist->ReleaseLoadingResource(usage, &binding), (ResourceUsage{60, 15}));
    EXPECT_EQ(get_loading_memory(), ResourceUsage{});
    dlist->UnbindLoadingOverheadGroups(binding);
}

TEST_F(DListTest, QueuedPrivateOverheadSurvivesPolicyRefresh) {
    auto group = CreateMemoryGroup(LoadingOverheadPolicy::Budget(30));
    LoadingOverheadConfig binding{LoadingOverheadGroupBinding{group, 0}, std::nullopt};
    dlist->BindLoadingOverheadGroups(binding);
    const LoadingResourceUsage first{{10, 1}, {40, 4}, {30, 0}};
    const LoadingResourceUsage next{{10, 2}, {30, 3}, {30, 0}};
    ASSERT_TRUE(std::move(dlist->ReserveLoadingResourceWithTimeout(first, &binding, std::chrono::milliseconds(0)))
                    .get()
                    .success);
    auto waiter = dlist->ReserveLoadingResourceWithTimeout(next, &binding, std::chrono::seconds(5));
    ASSERT_FALSE(waiter.isReady());
    ASSERT_EQ(dlist->UpdateLoadingOverheadGroup(group, LoadingOverheadPolicy::Budget(20)),
              LoadingOverheadUpdateResult::kApplied);
    EXPECT_FALSE(waiter.isReady());
    dlist->ReleaseLoadingResource(first, &binding);
    auto result = std::move(waiter).get(std::chrono::seconds(2));
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.reserved, (ResourceUsage{60, 5}));
    EXPECT_EQ(get_loading_memory(), (ResourceUsage{60, 5}));
    EXPECT_EQ(dlist->ReleaseLoadingResource(next, &binding), (ResourceUsage{60, 5}));
    EXPECT_EQ(get_loading_memory(), ResourceUsage{});
    dlist->UnbindLoadingOverheadGroups(binding);
}

TEST_F(DListTest, PrivateOverheadCannotWaitWhenRequestLocalMinimumExceedsCapacity) {
    LoadingOverheadConfig binding{LoadingOverheadGroupBinding{CreateMemoryGroup(LoadingOverheadPolicy::Executor(0)), 0},
                                  std::nullopt};
    dlist->BindLoadingOverheadGroups(binding);
    const LoadingResourceUsage usage{{10, 0}, {91, 0}, {100, 0}};
    auto result = dlist->ReserveLoadingResourceWithTimeout(usage, &binding, std::chrono::milliseconds(-1));
    ASSERT_TRUE(WaitUntilReady(result));
    EXPECT_FALSE(std::move(result).get().success);
    EXPECT_EQ(DLF::get_waiting_request_count(*dlist), 0);
    EXPECT_EQ(get_loading_memory(), ResourceUsage{});
    dlist->UnbindLoadingOverheadGroups(binding);
}

TEST_F(DListTest, CancelledOrTimedOutPrivateOverheadDoesNotLeakReservations) {
    for (bool cancel : {false, true}) {
        SCOPED_TRACE(cancel);
        LoadingOverheadConfig binding{
            LoadingOverheadGroupBinding{CreateMemoryGroup(LoadingOverheadPolicy::Budget(20)), 0}, std::nullopt};
        dlist->BindLoadingOverheadGroups(binding);
        ASSERT_TRUE(std::move(dlist->ReserveLoadingResourceWithTimeout({100, 0}, std::chrono::milliseconds(0))).get());
        const LoadingResourceUsage usage{{10, 1}, {30, 2}, {50, 3}};
        folly::CancellationSource cancellation;
        milvus::OpContext ctx(cancellation.getToken());
        auto pending = dlist->ReserveLoadingResourceWithTimeout(usage, &binding,
                                                                std::chrono::milliseconds(cancel ? -1 : 20), &ctx);
        ASSERT_FALSE(pending.isReady());
        if (cancel) {
            cancellation.requestCancellation();
        }
        EXPECT_FALSE(std::move(pending).get(std::chrono::seconds(2)).success);
        dlist->ReleaseLoadingResource({100, 0});
        EXPECT_EQ(get_loading_memory(), ResourceUsage{});
        auto retry =
            std::move(dlist->ReserveLoadingResourceWithTimeout(usage, &binding, std::chrono::milliseconds(0))).get();
        ASSERT_TRUE(retry.success);
        EXPECT_EQ(retry.reserved, (ResourceUsage{60, 6}));
        dlist->ReleaseLoadingResource(usage, &binding);
        EXPECT_EQ(get_loading_memory(), ResourceUsage{});
        dlist->UnbindLoadingOverheadGroups(binding);
    }
}

TEST_F(DListTest, PolicyTighteningDrainsExistingReservationWithInflightWork) {
    auto group = CreateMemoryGroup(LoadingOverheadPolicy::Passthrough());
    ASSERT_NE(group, nullptr);

    LoadingOverheadConfig binding{
        LoadingOverheadGroupBinding{group, 50},
        std::nullopt,
    };
    dlist->BindLoadingOverheadGroups(binding);
    auto reservation =
        std::move(dlist->ReserveLoadingResourceWithTimeout({{}, {}, {100, 0}}, &binding, std::chrono::milliseconds(0)))
            .get();
    ASSERT_TRUE(reservation.success);
    EXPECT_EQ(reservation.reserved, (ResourceUsage{100, 0}));

    auto waiter = dlist->ReserveLoadingResourceWithTimeout({50, 0}, std::chrono::seconds(1));
    EXPECT_FALSE(waiter.isReady());

    EXPECT_EQ(dlist->UpdateLoadingOverheadGroup(group, LoadingOverheadPolicy::Executor(1)),
              LoadingOverheadUpdateResult::kApplied);
    EXPECT_EQ(get_loading_memory(), (ResourceUsage{100, 0}));
    EXPECT_FALSE(waiter.isReady());

    EXPECT_EQ(dlist->ReleaseLoadingResource({{}, {}, {100, 0}}, &binding), (ResourceUsage{100, 0}));
    EXPECT_TRUE(std::move(waiter).get());
    EXPECT_EQ(get_loading_memory(), (ResourceUsage{50, 0}));
    dlist->ReleaseLoadingResource({50, 0});
    EXPECT_EQ(get_loading_memory(), ResourceUsage{});
}

TEST_F(DListTest, PolicyDependentRequirementAboveCapacityWaitsForShrink) {
    auto group = CreateMemoryGroup(LoadingOverheadPolicy::Budget(60));
    ASSERT_NE(group, nullptr);
    LoadingOverheadConfig binding{
        LoadingOverheadGroupBinding{group, 0},
        std::nullopt,
    };
    dlist->BindLoadingOverheadGroups(binding);

    auto waiter =
        dlist->ReserveLoadingResourceWithTimeout({{60, 0}, {}, {60, 0}}, &binding, std::chrono::milliseconds(1000));
    ASSERT_FALSE(waiter.isReady());

    ASSERT_EQ(dlist->UpdateLoadingOverheadGroup(group, LoadingOverheadPolicy::Budget(30)),
              LoadingOverheadUpdateResult::kApplied);
    auto result = std::move(waiter).get();
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.reserved, (ResourceUsage{90, 0}));
    EXPECT_EQ(dlist->ReleaseLoadingResource({{60, 0}, {}, {60, 0}}, &binding), (ResourceUsage{90, 0}));
    dlist->UnbindLoadingOverheadGroups(binding);
    EXPECT_EQ(get_loading_memory(), ResourceUsage{});
}

TEST_F(DListTest, QueuedRequirementAboveCapacityWaitsForLaterShrink) {
    ASSERT_TRUE(std::move(dlist->ReserveLoadingResourceWithTimeout({100, 0}, std::chrono::milliseconds(0))).get());

    auto group = CreateMemoryGroup(LoadingOverheadPolicy::Budget(20));
    ASSERT_NE(group, nullptr);
    LoadingOverheadConfig binding{
        LoadingOverheadGroupBinding{group, 0},
        std::nullopt,
    };
    dlist->BindLoadingOverheadGroups(binding);

    auto waiter =
        dlist->ReserveLoadingResourceWithTimeout({{60, 0}, {}, {60, 0}}, &binding, std::chrono::milliseconds(-1));
    ASSERT_FALSE(waiter.isReady());

    ASSERT_EQ(dlist->UpdateLoadingOverheadGroup(group, LoadingOverheadPolicy::Budget(60)),
              LoadingOverheadUpdateResult::kApplied);
    ASSERT_FALSE(waiter.isReady());
    ASSERT_EQ(dlist->UpdateLoadingOverheadGroup(group, LoadingOverheadPolicy::Budget(30)),
              LoadingOverheadUpdateResult::kApplied);
    dlist->ReleaseLoadingResource({90, 0});

    auto result = std::move(waiter).get();
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.reserved, (ResourceUsage{90, 0}));
    EXPECT_EQ(dlist->ReleaseLoadingResource({{60, 0}, {}, {60, 0}}, &binding), (ResourceUsage{90, 0}));
    dlist->ReleaseLoadingResource({10, 0});
    dlist->UnbindLoadingOverheadGroups(binding);
    EXPECT_EQ(get_loading_memory(), ResourceUsage{});
}

TEST_F(DListTest, AggregateOverflowDuringWaiterRetryFailsCleanly) {
    auto no_background_eviction = eviction_config_;
    no_background_eviction.background_eviction_enabled = false;
    auto local_dlist =
        std::make_shared<DList>(true, initial_limit, low_watermark, high_watermark, no_background_eviction);

    ASSERT_TRUE(std::move(local_dlist->ReserveLoadingResourceWithTimeout(
                              /*size=*/{100, 0}, std::chrono::milliseconds(0)))
                    .get());

    auto group =
        local_dlist->CreateLoadingOverheadGroup(LoadingOverheadDimension::kMemory, LoadingOverheadPolicy::Executor(0));
    ASSERT_NE(group, nullptr);
    LoadingOverheadConfig binding{
        LoadingOverheadGroupBinding{group, 0},
        std::nullopt,
    };
    local_dlist->BindLoadingOverheadGroups(binding);

    auto deferred_peer = local_dlist->ReserveLoadingResourceWithTimeout(
        /*size=*/{1, 0}, std::chrono::milliseconds(-1));
    auto overflow_waiter =
        local_dlist->ReserveLoadingResourceWithTimeout({{2, 0}, {}, {10, 0}}, &binding, std::chrono::milliseconds(-1))
            .via(&folly::InlineExecutor::instance())
            .thenValue([&](auto result) {
                EXPECT_TRUE(local_dlist->IsEmpty());
                return result;
            });
    ASSERT_FALSE(deferred_peer.isReady());
    ASSERT_FALSE(overflow_waiter.isReady());

    constexpr auto kLargeOverhead = std::numeric_limits<int64_t>::max() - 5;
    auto large_reservation = std::move(local_dlist->ReserveLoadingResourceWithTimeout(
                                           {{}, {}, {kLargeOverhead, 0}}, &binding, std::chrono::milliseconds(0)))
                                 .get();
    ASSERT_TRUE(large_reservation.success);
    ASSERT_EQ(large_reservation.reserved, ResourceUsage{});

    ASSERT_NO_THROW(EXPECT_EQ(local_dlist->UpdateLoadingOverheadGroup(group, LoadingOverheadPolicy::Executor(0)),
                              LoadingOverheadUpdateResult::kApplied));
    ASSERT_TRUE(WaitUntilReady(overflow_waiter));
    EXPECT_FALSE(std::move(overflow_waiter).get().success);
    EXPECT_FALSE(deferred_peer.isReady());

    EXPECT_EQ(local_dlist->ReleaseLoadingResource({{}, {}, {kLargeOverhead, 0}}, &binding), ResourceUsage{});
    local_dlist->ReleaseLoadingResource({100, 0});
    ASSERT_TRUE(WaitUntilReady(deferred_peer));
    EXPECT_TRUE(std::move(deferred_peer).get());
    local_dlist->ReleaseLoadingResource({1, 0});
    local_dlist->UnbindLoadingOverheadGroups(binding);
    EXPECT_EQ(DLF::get_loading_memory(*local_dlist), ResourceUsage{});
}

TEST_F(DListTest, UnbindingLargestRuntimeUnitWakesWaiters) {
    ASSERT_TRUE(std::move(dlist->ReserveLoadingResourceWithTimeout({50, 0}, std::chrono::milliseconds(0))).get());

    auto group = CreateMemoryGroup(LoadingOverheadPolicy::Executor(1));
    ASSERT_NE(group, nullptr);
    LoadingOverheadConfig large_binding{
        LoadingOverheadGroupBinding{group, 100},
        std::nullopt,
    };
    LoadingOverheadConfig small_binding{
        LoadingOverheadGroupBinding{group, 20},
        std::nullopt,
    };
    dlist->BindLoadingOverheadGroups(large_binding);
    dlist->BindLoadingOverheadGroups(small_binding);

    auto waiter =
        dlist->ReserveLoadingResourceWithTimeout({{}, {}, {100, 0}}, &small_binding, std::chrono::milliseconds(-1));
    ASSERT_FALSE(waiter.isReady());

    dlist->UnbindLoadingOverheadGroups(large_binding);
    ASSERT_TRUE(WaitUntilReady(waiter));

    auto result = std::move(waiter).get();
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.reserved, (ResourceUsage{20, 0}));
    EXPECT_EQ(dlist->ReleaseLoadingResource({{}, {}, {100, 0}}, &small_binding), (ResourceUsage{20, 0}));
    dlist->ReleaseLoadingResource({50, 0});
    dlist->UnbindLoadingOverheadGroups(small_binding);
    EXPECT_EQ(get_loading_memory(), ResourceUsage{});
}

TEST_F(DListTest, PolicyExpansionReconcilesOnNextReserveAndRollsBackFailure) {
    auto group = CreateMemoryGroup(LoadingOverheadPolicy::Executor(1));
    ASSERT_NE(group, nullptr);

    LoadingOverheadConfig binding{
        LoadingOverheadGroupBinding{group, 50},
        std::nullopt,
    };
    dlist->BindLoadingOverheadGroups(binding);
    auto reservation =
        std::move(dlist->ReserveLoadingResourceWithTimeout({{}, {}, {500, 0}}, &binding, std::chrono::milliseconds(0)))
            .get();
    ASSERT_TRUE(reservation.success);
    EXPECT_EQ(reservation.reserved, (ResourceUsage{50, 0}));

    EXPECT_EQ(dlist->UpdateLoadingOverheadGroup(group, LoadingOverheadPolicy::Executor(3)),
              LoadingOverheadUpdateResult::kApplied);
    EXPECT_EQ(get_loading_memory(), (ResourceUsage{50, 0}));

    auto failed =
        std::move(dlist->ReserveLoadingResourceWithTimeout({{}, {}, {1, 0}}, &binding, std::chrono::milliseconds(0)))
            .get();
    EXPECT_FALSE(failed.success);
    EXPECT_EQ(get_loading_memory(), (ResourceUsage{50, 0}));

    EXPECT_EQ(dlist->ReleaseLoadingResource({{}, {}, {500, 0}}, &binding), (ResourceUsage{50, 0}));
}

TEST_F(DListTest, PolicyGrowthReheapsIndefiniteWaiters) {
    ASSERT_TRUE(std::move(dlist->ReserveLoadingResourceWithTimeout({100, 0}, std::chrono::milliseconds(0))).get());

    auto group = CreateMemoryGroup(LoadingOverheadPolicy::Budget(5));
    ASSERT_NE(group, nullptr);
    LoadingOverheadConfig binding{
        LoadingOverheadGroupBinding{group, 0},
        std::nullopt,
    };
    dlist->BindLoadingOverheadGroups(binding);

    auto growing = dlist->ReserveLoadingResourceWithTimeout({{}, {}, {20, 0}}, &binding, std::chrono::milliseconds(-1));
    auto smaller = dlist->ReserveLoadingResourceWithTimeout({8, 0}, std::chrono::milliseconds(-1));
    ASSERT_FALSE(growing.isReady());
    ASSERT_FALSE(smaller.isReady());

    ASSERT_EQ(dlist->UpdateLoadingOverheadGroup(group, LoadingOverheadPolicy::Budget(20)),
              LoadingOverheadUpdateResult::kApplied);
    dlist->ReleaseLoadingResource({10, 0});

    EXPECT_TRUE(WaitUntilReady(smaller));
    EXPECT_FALSE(growing.isReady());

    dlist->ReleaseLoadingResource({90, 0});
    EXPECT_TRUE(std::move(smaller).get());
    auto growing_result = std::move(growing).get();
    ASSERT_TRUE(growing_result.success);
    dlist->ReleaseLoadingResource({8, 0});
    EXPECT_EQ(dlist->ReleaseLoadingResource({{}, {}, {20, 0}}, &binding), (ResourceUsage{20, 0}));
    dlist->UnbindLoadingOverheadGroups(binding);
    EXPECT_EQ(get_loading_memory(), ResourceUsage{});
}

TEST_F(DListTest, PolicyShrinkRechecksNonTopIndefiniteWaiter) {
    ASSERT_TRUE(std::move(dlist->ReserveLoadingResourceWithTimeout({100, 0}, std::chrono::milliseconds(0))).get());

    auto blocking_group = CreateMemoryGroup(LoadingOverheadPolicy::Budget(10));
    auto shrinking_group = CreateMemoryGroup(LoadingOverheadPolicy::Budget(20));
    ASSERT_NE(blocking_group, nullptr);
    ASSERT_NE(shrinking_group, nullptr);
    LoadingOverheadConfig blocking_binding{
        LoadingOverheadGroupBinding{blocking_group, 0},
        std::nullopt,
    };
    LoadingOverheadConfig shrinking_binding{
        LoadingOverheadGroupBinding{shrinking_group, 0},
        std::nullopt,
    };
    dlist->BindLoadingOverheadGroups(blocking_binding);
    dlist->BindLoadingOverheadGroups(shrinking_binding);

    auto blocking =
        dlist->ReserveLoadingResourceWithTimeout({{}, {}, {100, 0}}, &blocking_binding, std::chrono::milliseconds(-1));
    auto shrinking =
        dlist->ReserveLoadingResourceWithTimeout({{}, {}, {100, 0}}, &shrinking_binding, std::chrono::milliseconds(-1));
    ASSERT_FALSE(blocking.isReady());
    ASSERT_FALSE(shrinking.isReady());

    ASSERT_EQ(dlist->UpdateLoadingOverheadGroup(shrinking_group, LoadingOverheadPolicy::Budget(5)),
              LoadingOverheadUpdateResult::kApplied);
    dlist->ReleaseLoadingResource({8, 0});

    EXPECT_TRUE(WaitUntilReady(shrinking));
    EXPECT_FALSE(blocking.isReady());

    dlist->ReleaseLoadingResource({92, 0});
    auto shrinking_result = std::move(shrinking).get();
    auto blocking_result = std::move(blocking).get();
    ASSERT_TRUE(shrinking_result.success);
    ASSERT_TRUE(blocking_result.success);
    EXPECT_EQ(dlist->ReleaseLoadingResource({{}, {}, {100, 0}}, &shrinking_binding), (ResourceUsage{5, 0}));
    EXPECT_EQ(dlist->ReleaseLoadingResource({{}, {}, {100, 0}}, &blocking_binding), (ResourceUsage{10, 0}));
    dlist->UnbindLoadingOverheadGroups(shrinking_binding);
    dlist->UnbindLoadingOverheadGroups(blocking_binding);
    EXPECT_EQ(get_loading_memory(), ResourceUsage{});
}

TEST_F(DListTest, FailedReserveRollsBackActiveDemand) {
    auto group = CreateMemoryGroup(LoadingOverheadPolicy::Executor(1));
    ASSERT_NE(group, nullptr);

    ASSERT_TRUE(std::move(dlist->ReserveLoadingResourceWithTimeout({50, 0}, std::chrono::milliseconds(0))).get());
    LoadingOverheadConfig failed_binding{
        LoadingOverheadGroupBinding{group, 80},
        std::nullopt,
    };
    dlist->BindLoadingOverheadGroups(failed_binding);
    auto failed = std::move(dlist->ReserveLoadingResourceWithTimeout({{}, {}, {500, 0}}, &failed_binding,
                                                                     std::chrono::milliseconds(0)))
                      .get();
    EXPECT_FALSE(failed.success);
    dlist->ReleaseLoadingResource({50, 0});

    LoadingOverheadConfig admitted_binding{
        LoadingOverheadGroupBinding{group, 10},
        std::nullopt,
    };
    dlist->BindLoadingOverheadGroups(admitted_binding);
    auto admitted = std::move(dlist->ReserveLoadingResourceWithTimeout({{}, {}, {500, 0}}, &admitted_binding,
                                                                       std::chrono::milliseconds(0)))
                        .get();
    ASSERT_TRUE(admitted.success);
    // Runtime-unit bounds follow attached bindings, so the failed binding's
    // 80-byte bound remains while its CacheSlot is bound.
    EXPECT_EQ(admitted.reserved, (ResourceUsage{80, 0}));
    EXPECT_EQ(dlist->ReleaseLoadingResource({{}, {}, {500, 0}}, &admitted_binding), (ResourceUsage{80, 0}));
}

TEST_F(DListTest, GroupsAreDimensionIndependent) {
    auto memory_group = CreateMemoryGroup(LoadingOverheadPolicy::Passthrough());
    auto file_group =
        dlist->CreateLoadingOverheadGroup(LoadingOverheadDimension::kFile, LoadingOverheadPolicy::Executor(1));
    ASSERT_NE(memory_group, nullptr);
    ASSERT_NE(file_group, nullptr);

    LoadingOverheadConfig binding{
        LoadingOverheadGroupBinding{memory_group, 50},
        LoadingOverheadGroupBinding{file_group, 10},
    };
    dlist->BindLoadingOverheadGroups(binding);
    auto reservation =
        std::move(dlist->ReserveLoadingResourceWithTimeout({{}, {}, {100, 50}}, &binding, std::chrono::milliseconds(0)))
            .get();
    ASSERT_TRUE(reservation.success);
    EXPECT_EQ(reservation.reserved, (ResourceUsage{100, 10}));

    EXPECT_EQ(dlist->UpdateLoadingOverheadGroup(memory_group, LoadingOverheadPolicy::Executor(1)),
              LoadingOverheadUpdateResult::kApplied);
    EXPECT_EQ(dlist->UpdateLoadingOverheadGroup(file_group, LoadingOverheadPolicy::Passthrough()),
              LoadingOverheadUpdateResult::kApplied);
    EXPECT_EQ(get_loading_memory(), (ResourceUsage{100, 10}));

    EXPECT_EQ(dlist->ReleaseLoadingResource({{}, {}, {100, 50}}, &binding), (ResourceUsage{100, 10}));
    EXPECT_EQ(get_loading_memory(), ResourceUsage{});
}

TEST_F(DListTest, FractionalLoadingFactorScalesGroupDelta) {
    auto scaled_config = eviction_config_;
    scaled_config.loading_resource_factor = 1.5F;
    auto scaled_dlist = std::make_shared<DList>(true, initial_limit, low_watermark, high_watermark, scaled_config);

    auto group =
        scaled_dlist->CreateLoadingOverheadGroup(LoadingOverheadDimension::kMemory, LoadingOverheadPolicy::Executor(1));
    ASSERT_NE(group, nullptr);

    LoadingOverheadConfig binding{
        LoadingOverheadGroupBinding{group, 1},
        std::nullopt,
    };
    scaled_dlist->BindLoadingOverheadGroups(binding);
    auto reservation = std::move(scaled_dlist->ReserveLoadingResourceWithTimeout({{}, {}, {2, 0}}, &binding,
                                                                                 std::chrono::milliseconds(0)))
                           .get();
    ASSERT_TRUE(reservation.success);
    EXPECT_EQ(reservation.reserved, (ResourceUsage{1, 0}));
    EXPECT_EQ(DLF::get_loading_memory(*scaled_dlist), (ResourceUsage{2, 0}));

    ASSERT_EQ(scaled_dlist->UpdateLoadingOverheadGroup(group, LoadingOverheadPolicy::Passthrough()),
              LoadingOverheadUpdateResult::kApplied);
    EXPECT_EQ(DLF::get_loading_memory(*scaled_dlist), (ResourceUsage{2, 0}));

    ASSERT_EQ(scaled_dlist->UpdateLoadingOverheadGroup(group, LoadingOverheadPolicy::Executor(0)),
              LoadingOverheadUpdateResult::kApplied);
    EXPECT_EQ(DLF::get_loading_memory(*scaled_dlist), (ResourceUsage{2, 0}));

    EXPECT_EQ(scaled_dlist->ReleaseLoadingResource({{}, {}, {2, 0}}, &binding), (ResourceUsage{1, 0}));
    EXPECT_EQ(DLF::get_loading_memory(*scaled_dlist), ResourceUsage{});
}

TEST_F(DListTest, FractionalLoadingFactorKeepsGroupAggregateAdditive) {
    auto scaled_config = eviction_config_;
    scaled_config.loading_resource_factor = 1.5F;
    auto scaled_dlist = std::make_shared<DList>(true, initial_limit, low_watermark, high_watermark, scaled_config);

    auto group =
        scaled_dlist->CreateLoadingOverheadGroup(LoadingOverheadDimension::kMemory, LoadingOverheadPolicy::Budget(2));
    ASSERT_NE(group, nullptr);
    LoadingOverheadConfig binding{
        LoadingOverheadGroupBinding{group, 0},
        std::nullopt,
    };
    scaled_dlist->BindLoadingOverheadGroups(binding);

    auto first = std::move(scaled_dlist->ReserveLoadingResourceWithTimeout({{}, {}, {1, 0}}, &binding,
                                                                           std::chrono::milliseconds(0)))
                     .get();
    auto second = std::move(scaled_dlist->ReserveLoadingResourceWithTimeout({{}, {}, {2, 0}}, &binding,
                                                                            std::chrono::milliseconds(0)))
                      .get();
    ASSERT_TRUE(first.success);
    ASSERT_TRUE(second.success);
    EXPECT_EQ(DLF::get_loading_memory(*scaled_dlist), (ResourceUsage{3, 0}));

    EXPECT_EQ(scaled_dlist->ReleaseLoadingResource({{}, {}, {1, 0}}, &binding), ResourceUsage{});
    EXPECT_EQ(DLF::get_loading_memory(*scaled_dlist), (ResourceUsage{3, 0}));
    EXPECT_EQ(scaled_dlist->ReleaseLoadingResource({{}, {}, {2, 0}}, &binding), (ResourceUsage{2, 0}));
    EXPECT_EQ(DLF::get_loading_memory(*scaled_dlist), ResourceUsage{});
    scaled_dlist->UnbindLoadingOverheadGroups(binding);
}

TEST_F(DListTest, FractionalLoadingFactorScalesRequestLocalAndGroupSeparately) {
    auto scaled_config = eviction_config_;
    scaled_config.loading_resource_factor = 1.5F;
    auto scaled_dlist = std::make_shared<DList>(true, initial_limit, low_watermark, high_watermark, scaled_config);

    auto group =
        scaled_dlist->CreateLoadingOverheadGroup(LoadingOverheadDimension::kMemory, LoadingOverheadPolicy::Budget(1));
    ASSERT_NE(group, nullptr);
    LoadingOverheadConfig binding{
        LoadingOverheadGroupBinding{group, 0},
        std::nullopt,
    };
    scaled_dlist->BindLoadingOverheadGroups(binding);

    auto first = std::move(scaled_dlist->ReserveLoadingResourceWithTimeout({{1, 0}, {1, 0}, {1, 0}}, &binding,
                                                                           std::chrono::milliseconds(0)))
                     .get();
    auto second = std::move(scaled_dlist->ReserveLoadingResourceWithTimeout({{}, {}, {1, 0}}, &binding,
                                                                            std::chrono::milliseconds(0)))
                      .get();
    ASSERT_TRUE(first.success);
    ASSERT_TRUE(second.success);
    EXPECT_EQ(DLF::get_loading_memory(*scaled_dlist), (ResourceUsage{5, 0}));

    EXPECT_EQ(scaled_dlist->ReleaseLoadingResource({{1, 0}, {1, 0}, {1, 0}}, &binding), (ResourceUsage{2, 0}));
    EXPECT_EQ(DLF::get_loading_memory(*scaled_dlist), (ResourceUsage{2, 0}));
    EXPECT_EQ(scaled_dlist->ReleaseLoadingResource({{}, {}, {1, 0}}, &binding), (ResourceUsage{1, 0}));
    EXPECT_EQ(DLF::get_loading_memory(*scaled_dlist), ResourceUsage{});
    scaled_dlist->UnbindLoadingOverheadGroups(binding);
}

TEST_F(DListTest, BindingChangesSerializeWithAdmissionTransactions) {
    auto group = CreateMemoryGroup(LoadingOverheadPolicy::Executor(1));
    ASSERT_NE(group, nullptr);

    LoadingOverheadConfig binding{
        LoadingOverheadGroupBinding{group, 10},
        std::nullopt,
    };
    dlist->BindLoadingOverheadGroups(binding);

    auto expect_serialized = [&](auto&& operation) {
        auto list_lock = DLF::test_lock_list(dlist.get());
        std::promise<void> operation_started;
        auto operation_started_future = operation_started.get_future();
        auto operation_future = std::async(std::launch::async, [&]() {
            operation_started.set_value();
            operation();
        });
        operation_started_future.wait();
        EXPECT_EQ(operation_future.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout);

        list_lock.unlock();
        operation_future.get();
    };

    expect_serialized([&]() { dlist->UnbindLoadingOverheadGroups(binding); });

    expect_serialized([&]() { dlist->BindLoadingOverheadGroups(binding); });
    dlist->UnbindLoadingOverheadGroups(binding);
}

TEST_F(DListTest, GroupReconfigurationReprocessesWaitersWithNewBound) {
    auto group = CreateMemoryGroup(LoadingOverheadPolicy::Passthrough());
    ASSERT_NE(group, nullptr);
    LoadingOverheadConfig binding{
        LoadingOverheadGroupBinding{group, 0},
        std::nullopt,
    };
    dlist->BindLoadingOverheadGroups(binding);

    auto active =
        std::move(dlist->ReserveLoadingResourceWithTimeout({{}, {}, {80, 0}}, &binding, std::chrono::milliseconds(0)))
            .get();
    ASSERT_TRUE(active.success);
    auto waiter = dlist->ReserveLoadingResourceWithTimeout({{}, {}, {30, 0}}, &binding, std::chrono::milliseconds(-1));
    ASSERT_FALSE(waiter.isReady());

    EXPECT_EQ(dlist->UpdateLoadingOverheadGroup(group, LoadingOverheadPolicy::Budget(80)),
              LoadingOverheadUpdateResult::kApplied);
    EXPECT_TRUE(WaitUntilReady(waiter));
    const auto waiter_result = std::move(waiter).get();
    EXPECT_TRUE(waiter_result.success);
    EXPECT_EQ(waiter_result.reserved, ResourceUsage{});

    EXPECT_EQ(dlist->ReleaseLoadingResource({{}, {}, {30, 0}}, &binding), ResourceUsage{});
    EXPECT_EQ(dlist->ReleaseLoadingResource({{}, {}, {80, 0}}, &binding), (ResourceUsage{80, 0}));
}

TEST_F(DListTest, UpdateMaxLimitIncrease) {
    MockListNode* node1 = add_and_load_node({10, 5});
    EXPECT_EQ(get_used_memory(), node1->loaded_size());

    ResourceUsage new_limit{200, 100};
    EXPECT_TRUE(dlist->UpdateMaxLimit(new_limit));

    EXPECT_EQ(get_used_memory(), node1->loaded_size());
    DLF::verify_list(dlist.get(), {node1});
    EXPECT_EQ(get_loading_memory(), ResourceUsage{});
}

TEST_F(DListTest, UpdateMaxLimitIncreaseReprocessesWaiters) {
    ASSERT_TRUE(reserveLoadingMemorySync({80, 0}));

    auto waiter = dlist->ReserveLoadingResourceWithTimeout({50, 0}, std::chrono::milliseconds(-1));
    ASSERT_FALSE(waiter.isReady());

    ASSERT_TRUE(dlist->UpdateMaxLimit({150, 50}));
    ASSERT_TRUE(WaitUntilReady(waiter));
    EXPECT_TRUE(std::move(waiter).get());
    EXPECT_EQ(get_loading_memory(), (ResourceUsage{130, 0}));
    dlist->ReleaseLoadingResource({50, 0});
    dlist->ReleaseLoadingResource({80, 0});
}

TEST_F(DListTest, UpdateMaxLimitDecreaseNoEviction) {
    MockListNode* node1 = add_and_load_node({10, 5});
    ResourceUsage current_usage = node1->loaded_size();
    ASSERT_EQ(get_used_memory(), current_usage);

    ResourceUsage new_limit{50, 25};
    dlist->UpdateLowWatermark({40, 20});
    dlist->UpdateHighWatermark({50, 25});
    EXPECT_TRUE(dlist->UpdateMaxLimit(new_limit));

    EXPECT_EQ(get_used_memory(), current_usage);
    DLF::verify_list(dlist.get(), {node1});
}

TEST_F(DListTest, UpdateMaxLimitDecreaseWithEvictionLRU) {
    MockListNode* node1 = add_and_load_node({30, 10}, "key1");
    MockListNode* node2 = add_and_load_node({20, 10}, "key2");
    ResourceUsage usage_node1 = node1->loaded_size();
    ResourceUsage usage_node2 = node2->loaded_size();
    DLF::verify_list(dlist.get(), {node1, node2});
    EXPECT_EQ(get_used_memory(), usage_node1 + usage_node2);

    // Expect node1 to be evicted
    EXPECT_CALL(*node1, unload()).Times(1);
    EXPECT_CALL(*node2, unload()).Times(0);

    ResourceUsage new_limit{20, 10};
    dlist->UpdateLowWatermark({16, 8});
    dlist->UpdateHighWatermark({20, 10});
    EXPECT_TRUE(dlist->UpdateMaxLimit(new_limit));

    EXPECT_EQ(get_used_memory(), usage_node2);
    DLF::verify_list(dlist.get(), {node2});
    EXPECT_FALSE(dlist->IsEmpty());
}

TEST_F(DListTest, UpdateMaxLimitDecreaseWithEvictionMultiple) {
    MockListNode* node1 = add_and_load_node({20, 10}, "key1");
    MockListNode* node2 = add_and_load_node({20, 10}, "key2");
    MockListNode* node3 = add_and_load_node({20, 10}, "key3");
    ResourceUsage usage_node1 = node1->loaded_size();
    ResourceUsage usage_node2 = node2->loaded_size();
    ResourceUsage usage_node3 = node3->loaded_size();
    DLF::verify_list(dlist.get(), {node1, node2, node3});
    ASSERT_EQ(get_used_memory(), usage_node1 + usage_node2 + usage_node3);

    EXPECT_CALL(*node1, unload()).Times(1);
    EXPECT_CALL(*node2, unload()).Times(1);
    EXPECT_CALL(*node3, unload()).Times(0);

    ResourceUsage new_limit{20, 10};
    dlist->UpdateLowWatermark({16, 8});
    dlist->UpdateHighWatermark({20, 10});
    EXPECT_TRUE(dlist->UpdateMaxLimit(new_limit));

    EXPECT_EQ(get_used_memory(), usage_node3);
    DLF::verify_list(dlist.get(), {node3});
}

TEST_F(DListTest, UpdateMaxLimitSkipsPinned) {
    MockListNode* node1 = add_and_load_node({33, 15}, "key1", 0, 1);
    MockListNode* node2 = add_and_load_node({20, 10}, "key2");
    ResourceUsage usage_node1 = node1->loaded_size();
    ResourceUsage usage_node2 = node2->loaded_size();
    DLF::verify_list(dlist.get(), {node1, node2});
    ASSERT_EQ(get_used_memory(), usage_node1 + usage_node2);

    EXPECT_CALL(*node1, unload()).Times(0);
    EXPECT_CALL(*node2, unload()).Times(1);

    ResourceUsage new_limit{33, 15};
    dlist->UpdateLowWatermark({26, 12});
    dlist->UpdateHighWatermark({33, 15});
    EXPECT_TRUE(dlist->UpdateMaxLimit(new_limit));

    EXPECT_EQ(get_used_memory(), usage_node1);
    DLF::verify_list(dlist.get(), {node1});
}

TEST_F(DListTest, UpdateMaxLimitToZero) {
    MockListNode* node1 = add_and_load_node({10, 0});
    MockListNode* node2 = add_and_load_node({0, 5});
    EXPECT_CALL(*node1, unload()).Times(1);
    EXPECT_CALL(*node2, unload()).Times(1);

    dlist->UpdateLowWatermark({0, 0});
    dlist->UpdateHighWatermark({1, 1});
    EXPECT_TRUE(dlist->UpdateMaxLimit({1, 1}));

    EXPECT_EQ(get_used_memory(), ResourceUsage{});
    EXPECT_TRUE(dlist->IsEmpty());
}

TEST_F(DListTest, UpdateMaxLimitInvalid) {
    EXPECT_THROW(dlist->UpdateMaxLimit({-10, 0}), milvus::SegcoreError);
    EXPECT_THROW(dlist->UpdateMaxLimit({0, -5}), milvus::SegcoreError);
}

TEST_F(DListTest, ReserveResourceSufficient) {
    ResourceUsage size{20, 10};
    EXPECT_TRUE(reserveLoadingMemorySync(size));
    EXPECT_EQ(get_loading_memory(), size);
}

TEST_F(DListTest, ReserveResourceRequiresEviction) {
    MockListNode* node1 = add_and_load_node({30, 15}, "key1");
    MockListNode* node2 = add_and_load_node({20, 10}, "key2");
    ResourceUsage usage_node1 = node1->loaded_size();
    ResourceUsage usage_node2 = node2->loaded_size();
    DLF::verify_list(dlist.get(), {node1, node2});

    ASSERT_EQ(get_used_memory(), usage_node1 + usage_node2);

    EXPECT_CALL(*node1, unload()).Times(1);
    EXPECT_CALL(*node2, unload()).Times(0);

    // Limit: 100, 50, current usage: 50, 25, reserve: 60, 30
    // Potential total: 110, 55. Need to free to low watermark 80, 40.
    // Evicting node1 ({30, 15}) is sufficient.
    // After eviction, usage: 20, 10, loading: 60, 30.
    ResourceUsage reserve_size{60, 30};
    EXPECT_TRUE(reserveLoadingMemorySync(reserve_size));

    // Reserved resources accounted in loading, used remains from survivors
    EXPECT_EQ(get_used_memory(), usage_node2);
    EXPECT_EQ(get_loading_memory(), reserve_size);
    DLF::verify_list(dlist.get(), {node2});
}

TEST_F(DListTest, ReserveResourceEvictPinnedSkipped) {
    MockListNode* node_pinned = add_and_load_node({33, 15}, "key_pinned", 0, 1);
    MockListNode* node_evict = add_and_load_node({20, 10}, "key_evict");
    ResourceUsage usage_pinned = node_pinned->loaded_size();
    ResourceUsage usage_evict = node_evict->loaded_size();
    DLF::verify_list(dlist.get(), {node_pinned, node_evict});

    ASSERT_EQ(get_used_memory(), usage_pinned + usage_evict);

    EXPECT_CALL(*node_pinned, unload()).Times(0);
    EXPECT_CALL(*node_evict, unload()).Times(1);

    ResourceUsage reserve_size{60, 35};
    EXPECT_TRUE(reserveLoadingMemorySync(reserve_size));

    EXPECT_EQ(get_used_memory(), usage_pinned);
    EXPECT_EQ(get_loading_memory(), reserve_size);
    DLF::verify_list(dlist.get(), {node_pinned});
}

TEST(DListBackgroundSchedulingTest, RetriesAfterReadLockContention) {
    const ResourceUsage capacity{100, 0};
    auto dlist = std::make_shared<DList>(true, capacity, capacity, capacity, EvictionConfig{0, false, 20});
    ::testing::NiceMock<MockListNode> node(dlist.get());
    node.test_set_loaded_size(capacity);
    node.test_set_state(ListNode::State::CACHED);
    dlist->ChargeLoadedResource(capacity);
    dlist->touchItem(&node, true, capacity);

    // Like IsCached(), this reader drops the lock without notifying DList.
    std::shared_lock reader(node.test_get_mutex());
    auto pending = std::async(std::launch::async, [&] {
                       return dlist->ReserveLoadingResourceWithTimeout({1, 0}, std::chrono::seconds(2));
                   }).get();
    ASSERT_FALSE(pending.isReady());
    reader.unlock();
    ASSERT_TRUE(std::move(pending).get());
    dlist->ReleaseLoadingResource({1, 0});
    EXPECT_EQ(DLF::get_using_memory(*dlist), ResourceUsage{});
}

TEST_F(DListTest, ReserveResourceEvictLockedSkipped) {
    MockListNode* node_locked = add_and_load_node({33, 15}, "key_locked");
    MockListNode* node_evict = add_and_load_node({20, 10}, "key_evict");
    ResourceUsage usage_locked = node_locked->loaded_size();
    ResourceUsage usage_evict = node_evict->loaded_size();
    DLF::verify_list(dlist.get(), {node_locked, node_evict});

    ASSERT_EQ(get_used_memory(), usage_locked + usage_evict);

    EXPECT_CALL(*node_locked, unload()).Times(0);
    EXPECT_CALL(*node_evict, unload()).Times(1);

    // Simulate locking the node during eviction attempt
    std::unique_lock locked_node_lock(node_locked->test_get_mutex());

    ResourceUsage reserve_size{60, 35};
    EXPECT_TRUE(reserveLoadingMemorySync(reserve_size));

    locked_node_lock.unlock();

    EXPECT_EQ(get_used_memory(), usage_locked);
    EXPECT_EQ(get_loading_memory(), reserve_size);
    DLF::verify_list(dlist.get(), {node_locked});
}

TEST_F(DListTest, ReserveResourceInsufficientEvenWithEviction) {
    MockListNode* node1 = add_and_load_node({10, 5});
    ResourceUsage usage_node1 = node1->loaded_size();
    ASSERT_EQ(get_used_memory(), usage_node1);

    ResourceUsage reserve_size{200, 100};

    EXPECT_FALSE(reserveLoadingMemorySync(reserve_size));

    EXPECT_EQ(get_used_memory(), usage_node1);
    EXPECT_FALSE(dlist->IsEmpty());
}

TEST_F(DListTest, TouchItemMovesToHead) {
    MockListNode* node1 = add_and_load_node({10, 0}, "key1");
    MockListNode* node2 = add_and_load_node({10, 0}, "key2");
    MockListNode* node3 = add_and_load_node({10, 0}, "key3");

    DLF::verify_list(dlist.get(), {node1, node2, node3});

    {
        std::unique_lock node_lock(node1->test_get_mutex());
        dlist->touchItem(node1, true);
    }

    DLF::verify_list(dlist.get(), {node2, node3, node1});
}

TEST_F(DListTest, TouchItemRefreshWindow) {
    MockListNode* node1 = add_and_load_node({10, 0}, "key1");
    MockListNode* node2 = add_and_load_node({10, 0}, "key2");

    DLF::verify_list(dlist.get(), {node1, node2});

    {
        std::unique_lock node_lock(node1->test_get_mutex());
        dlist->touchItem(node1, true);
    }
    DLF::verify_list(dlist.get(), {node2, node1});

    {
        std::unique_lock node_lock(node1->test_get_mutex());
        dlist->touchItem(node1, true);
    }
    DLF::verify_list(dlist.get(), {node2, node1});

    // Use eviction_config from dlist
    std::this_thread::sleep_for(dlist->eviction_config().cache_touch_window + std::chrono::milliseconds(10));

    {
        std::unique_lock node_lock(node1->test_get_mutex());
        dlist->touchItem(node1, true);
    }
    DLF::verify_list(dlist.get(), {node2, node1});

    // Use eviction_config from dlist
    std::this_thread::sleep_for(dlist->eviction_config().cache_touch_window + std::chrono::milliseconds(10));

    {
        std::unique_lock node_lock(node2->test_get_mutex());
        dlist->touchItem(node2, true);
    }
    DLF::verify_list(dlist.get(), {node1, node2});
}

TEST_F(DListTest, ReleaseLoadingResource) {
    ResourceUsage initial_size{30, 15};
    DLF::test_add_used_memory(dlist.get(), initial_size);
    ASSERT_EQ(get_used_memory(), initial_size);

    ResourceUsage failed_load_size{10, 5};
    // Reserve and then release loading resource
    EXPECT_TRUE(reserveLoadingMemorySync(failed_load_size));
    EXPECT_EQ(get_loading_memory(), failed_load_size);
    dlist->ReleaseLoadingResource(failed_load_size);

    EXPECT_EQ(get_used_memory(), initial_size);
    EXPECT_EQ(get_loading_memory(), ResourceUsage{});
}

TEST_F(DListTest, ReserveResourceEvictOnlyMemoryNeeded) {
    MockListNode* node_disk_only = add_and_load_node({0, 10}, "disk_only");
    MockListNode* node_mixed = add_and_load_node({25, 5}, "mixed");
    ResourceUsage usage_disk = node_disk_only->loaded_size();
    ResourceUsage usage_mixed = node_mixed->loaded_size();
    DLF::verify_list(dlist.get(), {node_disk_only, node_mixed});
    ASSERT_EQ(get_used_memory(), usage_disk + usage_mixed);

    EXPECT_CALL(*node_disk_only, unload()).Times(0);
    EXPECT_CALL(*node_mixed, unload()).Times(1);

    // node_disk_only is at tail, but it contains no memory, and disk usage is below low watermark,
    // thus evicting it does not help. We need to evict node_mixed to free up memory.
    ResourceUsage reserve_size{80, 0};
    EXPECT_TRUE(reserveLoadingMemorySync(reserve_size));

    EXPECT_EQ(get_used_memory(), usage_disk);
    EXPECT_EQ(get_loading_memory(), reserve_size);
    DLF::verify_list(dlist.get(), {node_disk_only});
}

TEST_F(DListTest, ReserveResourceEvictOnlyDiskNeeded) {
    MockListNode* node_memory_only = add_and_load_node({30, 0}, "memory_only");
    MockListNode* node_mixed = add_and_load_node({20, 15}, "mixed");
    ResourceUsage usage_memory = node_memory_only->loaded_size();
    ResourceUsage usage_mixed = node_mixed->loaded_size();
    DLF::verify_list(dlist.get(), {node_memory_only, node_mixed});
    ASSERT_EQ(get_used_memory(), usage_memory + usage_mixed);

    EXPECT_CALL(*node_memory_only, unload()).Times(0);
    EXPECT_CALL(*node_mixed, unload()).Times(1);

    // node_memory_only is at tail, but it contains no disk, and memory usage is below low watermark,
    // thus evicting it does not help. We need to evict node_mixed to free up disk.
    ResourceUsage reserve_size{0, 40};
    EXPECT_TRUE(reserveLoadingMemorySync(reserve_size));

    EXPECT_EQ(get_used_memory(), usage_memory);
    EXPECT_EQ(get_loading_memory(), reserve_size);
    DLF::verify_list(dlist.get(), {node_memory_only});
}

TEST_F(DListTest, ReserveResourceEvictBothNeeded) {
    MockListNode* node1 = add_and_load_node({20, 5}, "node1");
    MockListNode* node2 = add_and_load_node({10, 10}, "node2");
    MockListNode* node3 = add_and_load_node({20, 5}, "node3");
    ResourceUsage usage1 = node1->loaded_size();
    ResourceUsage usage2 = node2->loaded_size();
    ResourceUsage usage3 = node3->loaded_size();
    DLF::verify_list(dlist.get(), {node1, node2, node3});
    ASSERT_EQ(get_used_memory(), usage1 + usage2 + usage3);

    EXPECT_CALL(*node1, unload()).Times(1);
    EXPECT_CALL(*node2, unload()).Times(1);
    EXPECT_CALL(*node3, unload()).Times(0);

    ResourceUsage reserve_size{60, 20};
    EXPECT_TRUE(reserveLoadingMemorySync(reserve_size));

    EXPECT_EQ(get_used_memory(), usage3);
    EXPECT_EQ(get_loading_memory(), reserve_size);
    DLF::verify_list(dlist.get(), {node3});
}

TEST_F(DListTest, ReserveToAboveLowWatermarkNoEviction) {
    // initial 40, 20
    MockListNode* node1 = add_and_load_node({30, 5}, "node1");
    MockListNode* node2 = add_and_load_node({10, 15}, "node2");
    ResourceUsage usage1 = node1->loaded_size();
    ResourceUsage usage2 = node2->loaded_size();
    DLF::verify_list(dlist.get(), {node1, node2});
    ASSERT_EQ(get_used_memory(), usage1 + usage2);

    // after reserve, stay below max limit; no eviction
    ResourceUsage reserve_size{20, 10};
    EXPECT_TRUE(reserveLoadingMemorySync(reserve_size));

    EXPECT_EQ(get_used_memory(), usage1 + usage2);
    EXPECT_EQ(get_loading_memory(), reserve_size);
    DLF::verify_list(dlist.get(), {node1, node2});
}

TEST_F(DListTest, ReserveToAboveHighWatermarkNoEvictionThenAutoEviction) {
    // initial 40, 20
    MockListNode* node1 = add_and_load_node({30, 15}, "node1");
    MockListNode* node2 = add_and_load_node({10, 5}, "node2");
    ResourceUsage usage1 = node1->loaded_size();
    ResourceUsage usage2 = node2->loaded_size();
    DLF::verify_list(dlist.get(), {node1, node2});
    ASSERT_EQ(get_used_memory(), usage1 + usage2);

    // after reserve, 55, 26, end up in 95, 46, above high watermark, no eviction
    ResourceUsage reserve_size{55, 26};
    EXPECT_TRUE(reserveLoadingMemorySync(reserve_size));

    EXPECT_EQ(get_used_memory(), usage1 + usage2);
    EXPECT_EQ(get_loading_memory(), reserve_size);
    DLF::verify_list(dlist.get(), {node1, node2});

    // wait for background eviction to run, current usage 95, 46, above high watermark.
    // reserved 55, 26 is considered pinned, thus evict node 1, resulting in 65, 31, below low watermark
    EXPECT_CALL(*node1, unload()).Times(1);
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (get_used_memory() != usage2 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    EXPECT_EQ(get_used_memory(), usage2);
    EXPECT_EQ(get_loading_memory(), reserve_size);
    DLF::verify_list(dlist.get(), {node2});
}

TEST_F(DListTest, ReserveResourceFailsAllPinned) {
    MockListNode* node1 = add_and_load_node({30, 15}, "key1", 0, 1);
    MockListNode* node2 = add_and_load_node({20, 10}, "key2", 0, 1);
    ResourceUsage usage_node1 = node1->loaded_size();
    ResourceUsage usage_node2 = node2->loaded_size();
    DLF::verify_list(dlist.get(), {node1, node2});
    ASSERT_EQ(get_used_memory(), usage_node1 + usage_node2);

    EXPECT_CALL(*node1, unload()).Times(0);
    EXPECT_CALL(*node2, unload()).Times(0);

    ResourceUsage reserve_size{55, 30};
    EXPECT_FALSE(reserveLoadingMemorySync(reserve_size));

    EXPECT_EQ(get_used_memory(), usage_node1 + usage_node2);
    DLF::verify_list(dlist.get(), {node1, node2});
}

TEST_F(DListTest, ReserveResourceFailsAllLocked) {
    MockListNode* node1 = add_and_load_node({30, 15}, "key1");
    MockListNode* node2 = add_and_load_node({20, 10}, "key2");
    ResourceUsage usage_node1 = node1->loaded_size();
    ResourceUsage usage_node2 = node2->loaded_size();
    DLF::verify_list(dlist.get(), {node1, node2});
    ASSERT_EQ(get_used_memory(), usage_node1 + usage_node2);

    std::unique_lock lock1(node1->test_get_mutex());
    std::unique_lock lock2(node2->test_get_mutex());

    EXPECT_CALL(*node1, unload()).Times(0);
    EXPECT_CALL(*node2, unload()).Times(0);

    ResourceUsage reserve_size{55, 30};
    EXPECT_FALSE(reserveLoadingMemorySync(reserve_size));

    lock1.unlock();
    lock2.unlock();

    EXPECT_EQ(get_used_memory(), usage_node1 + usage_node2);
    DLF::verify_list(dlist.get(), {node1, node2});
}

TEST_F(DListTest, ReserveResourceFailsSpecificPinned) {
    MockListNode* node_evict = add_and_load_node({30, 15}, "evict_candidate", 0, 1);
    MockListNode* node_small = add_and_load_node({20, 10}, "small");
    ResourceUsage usage_evict = node_evict->loaded_size();
    ResourceUsage usage_small = node_small->loaded_size();
    DLF::verify_list(dlist.get(), {node_evict, node_small});
    ASSERT_EQ(get_used_memory(), usage_evict + usage_small);

    EXPECT_CALL(*node_evict, unload()).Times(0);
    EXPECT_CALL(*node_small, unload()).Times(0);

    ResourceUsage reserve_size{75, 10};
    EXPECT_FALSE(reserveLoadingMemorySync(reserve_size));

    EXPECT_EQ(get_used_memory(), usage_evict + usage_small);
    DLF::verify_list(dlist.get(), {node_evict, node_small});
}

TEST_F(DListTest, ReserveResourceFailsSpecificLocked) {
    MockListNode* node_evict = add_and_load_node({30, 15}, "evict_candidate");
    MockListNode* node_small = add_and_load_node({20, 10}, "small");
    ResourceUsage usage_evict = node_evict->loaded_size();
    ResourceUsage usage_small = node_small->loaded_size();
    DLF::verify_list(dlist.get(), {node_evict, node_small});
    ASSERT_EQ(get_used_memory(), usage_evict + usage_small);

    std::unique_lock lock_evict(node_evict->test_get_mutex());

    EXPECT_CALL(*node_evict, unload()).Times(0);
    EXPECT_CALL(*node_small, unload()).Times(0);

    ResourceUsage reserve_size{75, 10};
    EXPECT_FALSE(reserveLoadingMemorySync(reserve_size));

    lock_evict.unlock();

    EXPECT_EQ(get_used_memory(), usage_evict + usage_small);
    DLF::verify_list(dlist.get(), {node_evict, node_small});
}

TEST_F(DListTest, TouchItemHeadOutsideWindow) {
    MockListNode* node1 = add_and_load_node({10, 0}, "key1");
    MockListNode* node2 = add_and_load_node({10, 0}, "key2");
    DLF::verify_list(dlist.get(), {node1, node2});

    // Use eviction_config from dlist
    std::this_thread::sleep_for(dlist->eviction_config().cache_touch_window + std::chrono::milliseconds(10));

    {
        std::unique_lock node_lock(node2->test_get_mutex());
        dlist->touchItem(node2, true);
    }

    DLF::verify_list(dlist.get(), {node1, node2});
}

TEST_F(DListTest, RemoveItemFromList) {
    MockListNode* node1 = add_and_load_node({10, 0}, "key1");
    MockListNode* node2 = add_and_load_node({10, 0}, "key2");
    DLF::verify_list(dlist.get(), {node1, node2});

    {
        std::unique_lock node_lock(node1->test_get_mutex());
        // dlist->removeItem() only removes the node from the list, does not update used_resources_
        dlist->removeItem(node1, node1->loaded_size());
    }

    DLF::verify_list(dlist.get(), {node2});
    EXPECT_EQ(get_used_memory(), node1->loaded_size() + node2->loaded_size());
}

TEST_F(DListTest, PopItemNotPresent) {
    MockListNode* node1 = add_and_load_node({10, 0}, "key1");
    MockListNode* node2 = add_and_load_node({10, 0}, "key2");
    ResourceUsage initial_usage = get_used_memory();
    DLF::verify_list(dlist.get(), {node1, node2});

    auto orphan_node_ptr = std::make_unique<StrictMock<MockListNode>>(dlist.get(), "orphan", 0);
    MockListNode* orphan_node = orphan_node_ptr.get();

    {
        std::unique_lock node_lock(orphan_node->test_get_mutex());
        EXPECT_NO_THROW(DLF::test_pop_item(dlist.get(), orphan_node));
    }

    DLF::verify_list(dlist.get(), {node1, node2});
    EXPECT_EQ(get_used_memory(), initial_usage);
}

TEST_F(DListTest, UpdateMaxLimitIncreaseMemDecreaseDisk) {
    MockListNode* node1 = add_and_load_node({30, 15}, "node1");
    MockListNode* node2 = add_and_load_node({20, 10}, "node2");
    ResourceUsage usage1 = node1->loaded_size();
    ResourceUsage usage2 = node2->loaded_size();
    DLF::verify_list(dlist.get(), {node1, node2});
    ASSERT_EQ(get_used_memory(), usage1 + usage2);

    EXPECT_CALL(*node1, unload()).Times(1);
    EXPECT_CALL(*node2, unload()).Times(0);

    ResourceUsage new_limit{200, 24};
    dlist->UpdateLowWatermark({90, 20});
    dlist->UpdateHighWatermark({90, 20});
    EXPECT_TRUE(dlist->UpdateMaxLimit(new_limit));

    EXPECT_EQ(get_used_memory(), usage2);
    DLF::verify_list(dlist.get(), {node2});
    EXPECT_EQ(DLF::get_max_memory(*dlist), new_limit);
}

TEST_F(DListTest, EvictedNodeDestroyed) {
    MockListNode* node1 = add_and_load_node({30, 15}, "node1");
    MockListNode* node2 = add_and_load_node({20, 10}, "node2");
    ResourceUsage usage1 = node1->loaded_size();
    ResourceUsage usage2 = node2->loaded_size();
    DLF::verify_list(dlist.get(), {node1, node2});
    ASSERT_EQ(managed_nodes.size(), 2);
    ASSERT_EQ(get_used_memory(), usage1 + usage2);

    EXPECT_CALL(*node1, unload()).Times(1);
    EXPECT_CALL(*node2, unload()).Times(0);
    ResourceUsage new_limit{70, 24};
    dlist->UpdateLowWatermark({56, 20});
    dlist->UpdateHighWatermark({70, 20});
    EXPECT_TRUE(dlist->UpdateMaxLimit(new_limit));
    DLF::verify_list(dlist.get(), {node2});
    ResourceUsage memory_after_eviction = get_used_memory();
    ASSERT_EQ(memory_after_eviction, usage2);

    // destroy node1 by removing its shared_ptr
    // node1's destructor should not decrement used_resources_ again
    auto it =
        std::find_if(managed_nodes.begin(), managed_nodes.end(), [&](const auto& ptr) { return ptr.get() == node1; });
    ASSERT_NE(it, managed_nodes.end());
    managed_nodes.erase(it);

    EXPECT_EQ(get_used_memory(), memory_after_eviction);
    DLF::verify_list(dlist.get(), {node2});
}

TEST_F(DListTest, NodeInListDestroyed) {
    MockListNode* node1 = add_and_load_node({30, 15}, "node1");
    MockListNode* node2 = add_and_load_node({20, 10}, "node2");
    ResourceUsage usage1 = node1->loaded_size();
    ResourceUsage usage2 = node2->loaded_size();
    DLF::verify_list(dlist.get(), {node1, node2});
    ASSERT_EQ(managed_nodes.size(), 2);
    ResourceUsage memory_before_destroy = get_used_memory();
    ASSERT_EQ(memory_before_destroy, usage1 + usage2);

    // destroy node1 by removing its shared_ptr
    // node1's destructor should decrement used_resources_ by node1->size() and remove node1 from the list
    auto it =
        std::find_if(managed_nodes.begin(), managed_nodes.end(), [&](const auto& ptr) { return ptr.get() == node1; });
    ASSERT_NE(it, managed_nodes.end());
    managed_nodes.erase(it);

    EXPECT_EQ(get_used_memory(), memory_before_destroy - usage1);
    DLF::verify_list(dlist.get(), {node2});
}

// New tests for watermark updates
TEST_F(DListTest, UpdateWatermarksValid) {
    ResourceUsage new_low{70, 30};
    ResourceUsage new_high{85, 40};

    // Check initial watermarks (optional, could use friend class if needed)
    // EXPECT_EQ(DLF::get_low_watermark(*dlist), low_watermark);
    // EXPECT_EQ(DLF::get_high_watermark(*dlist), high_watermark);

    EXPECT_NO_THROW(dlist->UpdateLowWatermark(new_low));
    EXPECT_NO_THROW(dlist->UpdateHighWatermark(new_high));

    // Verify new watermarks (requires friend class accessors)
    // EXPECT_EQ(DLF::get_low_watermark(*dlist), new_low);
    // EXPECT_EQ(DLF::get_high_watermark(*dlist), new_high);

    // Verify no change in list state or usage
    EXPECT_TRUE(dlist->IsEmpty());
    EXPECT_EQ(get_used_memory(), ResourceUsage{});
}

TEST_F(DListTest, UpdateWatermarksInvalid) {
    EXPECT_THROW(dlist->UpdateLowWatermark({-10, 0}), milvus::SegcoreError);
    EXPECT_THROW(dlist->UpdateLowWatermark({0, -5}), milvus::SegcoreError);
    EXPECT_THROW(dlist->UpdateHighWatermark({-10, 0}), milvus::SegcoreError);
    EXPECT_THROW(dlist->UpdateHighWatermark({0, -5}), milvus::SegcoreError);
}

TEST_F(DListTest, ReserveResourceUsesLowWatermark) {
    // Set up: Limit 100/100, Low 80/80, High 90/90
    initial_limit = {100, 100};
    low_watermark = {80, 80};
    high_watermark = {90, 90};
    EXPECT_TRUE(dlist->UpdateMaxLimit(initial_limit));
    dlist->UpdateHighWatermark(high_watermark);
    dlist->UpdateLowWatermark(low_watermark);

    // Add nodes totaling 95/95 usage (above high watermark)
    MockListNode* node1 = add_and_load_node({30, 30}, "node1");  // Tail
    MockListNode* node2 = add_and_load_node({20, 20}, "node2");  // Head
    ResourceUsage usage1 = node1->loaded_size();
    ResourceUsage usage2 = node2->loaded_size();
    DLF::verify_list(dlist.get(), {node1, node2});
    ASSERT_EQ(get_used_memory(), usage1 + usage2);  // 95, 95

    EXPECT_CALL(*node1, unload()).Times(1);  // Evict node1 to get below low watermark
    EXPECT_CALL(*node2, unload()).Times(0);

    // Reserve 55/55. Current usage 50/50. New potential usage 105/105.
    // Max limit 100/100. Min eviction needed: 5/5.
    // Expected eviction (target low watermark): 50/50 + 55/55 - 80/80 = 25/25.
    // Evicting node1 (30/30) satisfies both min and expected.
    ResourceUsage reserve_size{55, 55};
    EXPECT_TRUE(reserveLoadingMemorySync(reserve_size));

    // Expected usage: usage2 + reserve_size = (50,50) + (10,10) = (60,60)
    EXPECT_EQ(get_used_memory(), usage2);
    EXPECT_EQ(get_loading_memory(), reserve_size);
    DLF::verify_list(dlist.get(), {node2});
}

TEST_F(DListTest, ReserveWithCancellationTokenImmediateSuccess) {
    // If reservation succeeds immediately, cancellation token should not affect the result
    folly::CancellationSource cancel_source;
    auto cancel_token = cancel_source.getToken();
    auto op_ctx = std::make_unique<milvus::OpContext>(cancel_token);

    ResourceUsage size{20, 10};
    auto future = dlist->ReserveLoadingResourceWithTimeout(size, std::chrono::milliseconds(1000), op_ctx.get());
    EXPECT_TRUE(std::move(future).get());
    EXPECT_EQ(get_loading_memory(), size);
}

TEST_F(DListTest, ReserveWithCancellationTokenCancelledWhileWaiting) {
    // Fill up the cache so new requests must wait
    MockListNode* node1 = add_and_load_node({30, 15}, "key1", 0, 1);  // Pinned, cannot evict
    MockListNode* node2 = add_and_load_node({20, 10}, "key2", 0, 1);  // Pinned, cannot evict
    ResourceUsage usage = node1->loaded_size() + node2->loaded_size();
    ASSERT_EQ(get_used_memory(), usage);

    EXPECT_CALL(*node1, unload()).Times(0);
    EXPECT_CALL(*node2, unload()).Times(0);

    folly::CancellationSource cancel_source;
    auto cancel_token = cancel_source.getToken();
    auto op_ctx = std::make_unique<milvus::OpContext>(cancel_token);

    // Request size that exceeds available capacity (all nodes pinned)
    ResourceUsage reserve_size{50, 30};
    auto future = dlist->ReserveLoadingResourceWithTimeout(reserve_size, std::chrono::milliseconds(5000), op_ctx.get());

    // Cancel the request
    cancel_source.requestCancellation();

    // The future should return false due to cancellation
    EXPECT_FALSE(std::move(future).get());
    EXPECT_EQ(get_loading_memory(), ResourceUsage{});
}

TEST_F(DListTest, TimeoutOfHeadWaiterReprocessesFollowingRequest) {
    auto config = eviction_config_;
    config.eviction_interval = std::chrono::milliseconds(60000);
    dlist = std::make_shared<DList>(true, initial_limit, low_watermark, high_watermark, config);

    ASSERT_TRUE(reserveLoadingMemorySync({70, 0}));
    ASSERT_TRUE(reserveLoadingMemorySync({30, 0}));

    auto head = dlist->ReserveLoadingResourceWithTimeout({80, 0}, std::chrono::milliseconds(50));
    auto following = dlist->ReserveLoadingResourceWithTimeout({20, 0}, std::chrono::milliseconds(-1));
    dlist->ReleaseLoadingResource({30, 0});
    ASSERT_FALSE(following.isReady());

    EXPECT_FALSE(std::move(head).get());
    for (int i = 0; i < 50 && !following.isReady(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ASSERT_TRUE(WaitUntilReady(following));
    EXPECT_TRUE(std::move(following).get());
    dlist->ReleaseLoadingResource({20, 0});
    dlist->ReleaseLoadingResource({70, 0});
}

TEST_F(DListTest, CancellationOfHeadWaiterReprocessesFollowingRequest) {
    auto config = eviction_config_;
    config.eviction_interval = std::chrono::milliseconds(60000);
    dlist = std::make_shared<DList>(true, initial_limit, low_watermark, high_watermark, config);

    ASSERT_TRUE(reserveLoadingMemorySync({70, 0}));
    ASSERT_TRUE(reserveLoadingMemorySync({30, 0}));

    folly::CancellationSource cancel_source;
    auto op_ctx = std::make_unique<milvus::OpContext>(cancel_source.getToken());
    auto head = dlist->ReserveLoadingResourceWithTimeout({80, 0}, std::chrono::seconds(5), op_ctx.get());
    auto following = dlist->ReserveLoadingResourceWithTimeout({20, 0}, std::chrono::milliseconds(-1));
    dlist->ReleaseLoadingResource({30, 0});
    ASSERT_FALSE(following.isReady());

    cancel_source.requestCancellation();
    EXPECT_FALSE(std::move(head).get());
    for (int i = 0; i < 50 && !following.isReady(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ASSERT_TRUE(WaitUntilReady(following));
    EXPECT_TRUE(std::move(following).get());
    dlist->ReleaseLoadingResource({20, 0});
    dlist->ReleaseLoadingResource({70, 0});
}

TEST_F(DListTest, ReserveWithCancellationTokenSucceedsBeforeCancel) {
    // Test that if reservation succeeds before cancellation, it returns true
    folly::CancellationSource cancel_source;
    auto cancel_token = cancel_source.getToken();
    auto op_ctx = std::make_unique<milvus::OpContext>(cancel_token);

    ResourceUsage size{20, 10};
    auto future = dlist->ReserveLoadingResourceWithTimeout(size, std::chrono::milliseconds(1000), op_ctx.get());

    // Request succeeds immediately, so get should return true
    bool result = std::move(future).get();
    EXPECT_TRUE(result);

    // Cancel after success (should have no effect)
    cancel_source.requestCancellation();

    EXPECT_EQ(get_loading_memory(), size);
}

TEST_F(DListTest, ReserveWithCancellationTokenMultipleRequests) {
    // Fill up the cache so new requests must wait
    MockListNode* node1 = add_and_load_node({30, 15}, "key1", 0, 1);  // Pinned
    MockListNode* node2 = add_and_load_node({20, 10}, "key2", 0, 1);  // Pinned
    EXPECT_CALL(*node1, unload()).Times(0);
    EXPECT_CALL(*node2, unload()).Times(0);

    folly::CancellationSource cancel_source1;
    folly::CancellationSource cancel_source2;
    auto cancel_token1 = cancel_source1.getToken();
    auto cancel_token2 = cancel_source2.getToken();
    auto op_ctx1 = std::make_unique<milvus::OpContext>(cancel_token1);
    auto op_ctx2 = std::make_unique<milvus::OpContext>(cancel_token2);

    // Both requests will wait
    ResourceUsage reserve_size{50, 30};
    auto future1 =
        dlist->ReserveLoadingResourceWithTimeout(reserve_size, std::chrono::milliseconds(5000), op_ctx1.get());
    auto future2 =
        dlist->ReserveLoadingResourceWithTimeout(reserve_size, std::chrono::milliseconds(5000), op_ctx2.get());

    // Cancel only the first request
    cancel_source1.requestCancellation();

    // First request should fail
    EXPECT_FALSE(std::move(future1).get());

    // Cancel the second request too
    cancel_source2.requestCancellation();
    EXPECT_FALSE(std::move(future2).get());

    EXPECT_EQ(get_loading_memory(), ResourceUsage{});
}

TEST_F(DListTest, ReserveWithNullCancellationToken) {
    // Test that null cancellation token works correctly (no cancellation)
    ResourceUsage size{20, 10};
    auto op_ctx = std::make_unique<milvus::OpContext>();
    auto future = dlist->ReserveLoadingResourceWithTimeout(size, std::chrono::milliseconds(1000), op_ctx.get());
    EXPECT_TRUE(std::move(future).get());
    EXPECT_EQ(get_loading_memory(), size);
}

TEST_F(DListTest, ReserveWithCancellationTokenResourceFreedAfterCancel) {
    // Fill up cache
    MockListNode* node1 = add_and_load_node({30, 15}, "key1", 0, 1);  // Pinned
    MockListNode* node2 = add_and_load_node({20, 10}, "key2", 0, 1);  // Pinned
    EXPECT_CALL(*node1, unload()).Times(0);
    EXPECT_CALL(*node2, unload()).Times(0);

    folly::CancellationSource cancel_source;
    auto cancel_token = cancel_source.getToken();
    auto op_ctx = std::make_unique<milvus::OpContext>(cancel_token);

    ResourceUsage reserve_size{50, 30};
    auto future = dlist->ReserveLoadingResourceWithTimeout(reserve_size, std::chrono::milliseconds(5000), op_ctx.get());

    // Cancel the request
    cancel_source.requestCancellation();
    EXPECT_FALSE(std::move(future).get());

    // Resource should not be reserved after cancellation
    EXPECT_EQ(get_loading_memory(), ResourceUsage{});

    // Now a new request should be able to succeed if there is space
    ResourceUsage small_size{10, 5};
    EXPECT_TRUE(reserveLoadingMemorySync(small_size));
    EXPECT_EQ(get_loading_memory(), small_size);
}

TEST_F(DListTest, ReserveWithCancellationTokenTimeoutBeforeCancel) {
    // Test that timeout happens before cancellation
    MockListNode* node1 = add_and_load_node({30, 15}, "key1", 0, 1);  // Pinned
    MockListNode* node2 = add_and_load_node({20, 10}, "key2", 0, 1);  // Pinned
    EXPECT_CALL(*node1, unload()).Times(0);
    EXPECT_CALL(*node2, unload()).Times(0);

    folly::CancellationSource cancel_source;
    auto cancel_token = cancel_source.getToken();
    auto op_ctx = std::make_unique<milvus::OpContext>(cancel_token);

    // Very short timeout
    ResourceUsage reserve_size{50, 30};
    auto future = dlist->ReserveLoadingResourceWithTimeout(reserve_size, std::chrono::milliseconds(50), op_ctx.get());

    // Wait for timeout (don't cancel)
    EXPECT_FALSE(std::move(future).get());
    EXPECT_EQ(get_loading_memory(), ResourceUsage{});
}

TEST_F(DListTest, ReserveWithCancellationTokenSucceedsWhenResourcesFreed) {
    // Start with full cache (unpinned nodes that can be evicted)
    MockListNode* node1 = add_and_load_node({30, 15}, "key1");
    MockListNode* node2 = add_and_load_node({20, 10}, "key2");
    ASSERT_EQ(get_used_memory(), node1->loaded_size() + node2->loaded_size());

    // Expect node1 to be evicted when we try to reserve more
    EXPECT_CALL(*node1, unload()).Times(1);
    EXPECT_CALL(*node2, unload()).Times(0);

    folly::CancellationSource cancel_source;
    auto cancel_token = cancel_source.getToken();
    auto op_ctx = std::make_unique<milvus::OpContext>(cancel_token);

    // Reserve size that requires eviction but should succeed
    ResourceUsage reserve_size{60, 30};
    auto future = dlist->ReserveLoadingResourceWithTimeout(reserve_size, std::chrono::milliseconds(1000), op_ctx.get());

    // Should succeed after eviction
    EXPECT_TRUE(std::move(future).get());
    EXPECT_EQ(get_loading_memory(), reserve_size);
    EXPECT_EQ(get_used_memory(), node2->loaded_size());
}

TEST_F(DListTest, ReserveWithCancellationTokenCancelledQuickly) {
    // This test verifies that cancellation actually works and doesn't just timeout.
    // The bug was using isCancellationRequested() instead of canBeCancelled(),
    // which meant the callback was never registered if the token wasn't already cancelled.

    // Fill up the cache so new requests must wait
    MockListNode* node1 = add_and_load_node({30, 15}, "key1", 0, 1);  // Pinned, cannot evict
    MockListNode* node2 = add_and_load_node({20, 10}, "key2", 0, 1);  // Pinned, cannot evict
    ResourceUsage usage = node1->loaded_size() + node2->loaded_size();
    ASSERT_EQ(get_used_memory(), usage);

    EXPECT_CALL(*node1, unload()).Times(0);
    EXPECT_CALL(*node2, unload()).Times(0);

    folly::CancellationSource cancel_source;
    auto cancel_token = cancel_source.getToken();
    auto op_ctx = std::make_unique<milvus::OpContext>(cancel_token);

    // Request size that exceeds available capacity (all nodes pinned)
    // Use a very long timeout so we can verify cancellation is fast
    ResourceUsage reserve_size{50, 30};
    auto future =
        dlist->ReserveLoadingResourceWithTimeout(reserve_size, std::chrono::milliseconds(60000), op_ctx.get());

    auto start = std::chrono::steady_clock::now();

    // Cancel the request
    cancel_source.requestCancellation();

    // The future should return false due to cancellation
    EXPECT_FALSE(std::move(future).get());

    auto duration = std::chrono::steady_clock::now() - start;

    // Cancellation should be fast (well under the 60s timeout)
    // Allow up to 1 second for event base thread scheduling
    EXPECT_LT(duration, std::chrono::seconds(1))
        << "Cancellation took too long (" << std::chrono::duration_cast<std::chrono::milliseconds>(duration).count()
        << "ms). This suggests the cancellation callback was not registered.";

    EXPECT_EQ(get_loading_memory(), ResourceUsage{});
}

TEST_F(DListTest, ReserveWithAlreadyCancelledToken) {
    // Test that a pre-cancelled token returns false quickly without waiting for timeout.
    // This specifically catches the bug where isCancellationRequested() was used instead
    // of canBeCancelled() - with that bug, a pre-cancelled token would still register
    // the callback (since isCancellationRequested() returns true), but a token cancelled
    // AFTER the reserve call would not.

    // Fill up the cache so new requests must wait
    MockListNode* node1 = add_and_load_node({30, 15}, "key1", 0, 1);  // Pinned, cannot evict
    MockListNode* node2 = add_and_load_node({20, 10}, "key2", 0, 1);  // Pinned, cannot evict
    ASSERT_EQ(get_used_memory(), node1->loaded_size() + node2->loaded_size());

    EXPECT_CALL(*node1, unload()).Times(0);
    EXPECT_CALL(*node2, unload()).Times(0);

    // Cancel BEFORE making the reserve call
    folly::CancellationSource cancel_source;
    cancel_source.requestCancellation();
    auto cancel_token = cancel_source.getToken();
    auto op_ctx = std::make_unique<milvus::OpContext>(cancel_token);

    auto start = std::chrono::steady_clock::now();

    // Request size that exceeds available capacity (all nodes pinned)
    ResourceUsage reserve_size{50, 30};
    auto future =
        dlist->ReserveLoadingResourceWithTimeout(reserve_size, std::chrono::milliseconds(60000), op_ctx.get());

    // The future should return false due to cancellation
    EXPECT_FALSE(std::move(future).get());

    auto duration = std::chrono::steady_clock::now() - start;

    // Should return quickly since token was already cancelled
    EXPECT_LT(duration, std::chrono::seconds(1))
        << "Pre-cancelled token took too long ("
        << std::chrono::duration_cast<std::chrono::milliseconds>(duration).count()
        << "ms). The cancellation callback should fire synchronously during emplace().";

    EXPECT_EQ(get_loading_memory(), ResourceUsage{});
}

TEST_F(DListTest, ReserveWithNegativeTimeoutImmediateSuccess) {
    // Test that negative timeout works for immediate reservation (no waiting needed)
    ResourceUsage size{20, 10};
    auto future = dlist->ReserveLoadingResourceWithTimeout(size, std::chrono::milliseconds(-1));
    EXPECT_TRUE(std::move(future).get());
    EXPECT_EQ(get_loading_memory(), size);
}

TEST_F(DListTest, ReserveWithNegativeTimeoutWaitsIndefinitelyUntilCancelled) {
    // Test that negative timeout means no timeout callback is scheduled.
    // The request will wait indefinitely until cancelled or resources become available.

    // Fill up the cache so new requests must wait
    MockListNode* node1 = add_and_load_node({30, 15}, "key1", 0, 1);  // Pinned, cannot evict
    MockListNode* node2 = add_and_load_node({20, 10}, "key2", 0, 1);  // Pinned, cannot evict
    ASSERT_EQ(get_used_memory(), node1->loaded_size() + node2->loaded_size());

    EXPECT_CALL(*node1, unload()).Times(0);
    EXPECT_CALL(*node2, unload()).Times(0);

    folly::CancellationSource cancel_source;
    auto cancel_token = cancel_source.getToken();
    auto op_ctx = std::make_unique<milvus::OpContext>(cancel_token);

    // Request with negative timeout (no timeout scheduled, wait indefinitely)
    ResourceUsage reserve_size{50, 30};
    auto future = dlist->ReserveLoadingResourceWithTimeout(reserve_size, std::chrono::milliseconds(-1), op_ctx.get());

    auto start = std::chrono::steady_clock::now();

    // Cancel the request after a short delay
    std::thread cancel_thread([&cancel_source]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        cancel_source.requestCancellation();
    });

    // The future should return false due to cancellation (not timeout)
    EXPECT_FALSE(std::move(future).get());

    auto duration = std::chrono::steady_clock::now() - start;

    // Should complete around 100ms (when we cancelled), not immediately
    EXPECT_GE(duration, std::chrono::milliseconds(100));
    // But should not wait too long either
    EXPECT_LT(duration, std::chrono::milliseconds(500));

    cancel_thread.join();
    EXPECT_EQ(get_loading_memory(), ResourceUsage{});
}

TEST_F(DListTest, ReserveWithNegativeTimeoutSucceedsWhenResourcesFreed) {
    // Test that negative timeout request succeeds when resources become available

    // Fill up the cache with an unpinned node that can be evicted
    MockListNode* node1 = add_and_load_node({30, 15}, "key1");        // Unpinned, can evict
    MockListNode* node2 = add_and_load_node({20, 10}, "key2", 0, 1);  // Pinned
    ASSERT_EQ(get_used_memory(), node1->loaded_size() + node2->loaded_size());

    EXPECT_CALL(*node1, unload()).Times(1);  // Will be evicted
    EXPECT_CALL(*node2, unload()).Times(0);

    // Request with negative timeout - should succeed after evicting node1
    ResourceUsage reserve_size{60, 30};
    auto future = dlist->ReserveLoadingResourceWithTimeout(reserve_size, std::chrono::milliseconds(-1));

    EXPECT_TRUE(std::move(future).get());
    EXPECT_EQ(get_loading_memory(), reserve_size);
    EXPECT_EQ(get_used_memory(), node2->loaded_size());
}

// Regression test: verifies that resource release happening concurrently with
// reserve does not cause the reserve request to miss the notification.
// Before the fix, there was a race window between reserve failure and enqueue:
// the lock was released and re-acquired, so a concurrent ReleaseLoadingResource
// could call handleWaitingRequests() before the request was in the queue.
TEST_F(DListTest, ReserveDoesNotMissResourceReleaseNotification) {
    const int kIterations = 200;
    for (int iter = 0; iter < kIterations; ++iter) {
        // Reset DList for each iteration
        managed_nodes.clear();
        loading_nodes.clear();
        dlist.reset();
        dlist = std::make_shared<DList>(true, initial_limit, low_watermark, high_watermark, eviction_config_);

        // Fill all capacity with loading resources so reserve will fail initially
        ResourceUsage fill_size{100, 50};
        ASSERT_TRUE(reserveLoadingMemorySync(fill_size));

        ResourceUsage reserve_size{10, 5};

        // Launch reserve in a background thread - it should enter the waiting queue
        std::atomic<bool> reserve_done{false};
        std::atomic<bool> reserve_result{false};
        std::thread reserve_thread([&]() {
            auto future = dlist->ReserveLoadingResourceWithTimeout(reserve_size, std::chrono::milliseconds(5000));
            reserve_result = std::move(future).get();
            reserve_done = true;
        });

        // Yield to give the reserve thread a chance to enter the waiting queue.
        // The race window (if the bug existed) is between the failed reserveResourceInternal
        // and the enqueue; releasing here tries to hit that exact window.
        std::this_thread::yield();

        // Release enough resources so the waiting request can be satisfied
        dlist->ReleaseLoadingResource(fill_size);

        // Wait for reserve to complete
        reserve_thread.join();

        EXPECT_TRUE(reserve_done.load()) << "iteration " << iter;
        EXPECT_TRUE(reserve_result.load()) << "Reserve timed out on iteration " << iter
                                           << ". This suggests the request missed the resource release notification.";

        // Clean up: release the reserved loading resource
        dlist->ReleaseLoadingResource(reserve_size);
    }
}

TEST_F(DListTest, ReserveWithZeroTimeoutImmediateSuccess) {
    // Zero timeout should still succeed if resources are available
    ResourceUsage size{20, 10};
    auto future = dlist->ReserveLoadingResourceWithTimeout(size, std::chrono::milliseconds(0));
    EXPECT_TRUE(std::move(future).get());
    EXPECT_EQ(get_loading_memory(), size);
}

TEST_F(DListTest, ReserveWithZeroTimeoutImmediateFailure) {
    // Fill up the cache with pinned nodes so reservation must fail
    MockListNode* node1 = add_and_load_node({30, 15}, "key1", 0, 1);  // Pinned, cannot evict
    MockListNode* node2 = add_and_load_node({20, 10}, "key2", 0, 1);  // Pinned, cannot evict
    ASSERT_EQ(get_used_memory(), node1->loaded_size() + node2->loaded_size());

    EXPECT_CALL(*node1, unload()).Times(0);
    EXPECT_CALL(*node2, unload()).Times(0);

    auto start = std::chrono::steady_clock::now();

    // Zero timeout: should fail immediately without entering the queue
    ResourceUsage reserve_size{60, 30};
    auto future = dlist->ReserveLoadingResourceWithTimeout(reserve_size, std::chrono::milliseconds(0));
    EXPECT_FALSE(std::move(future).get());

    auto duration = std::chrono::steady_clock::now() - start;

    // Should return almost instantly (no queuing, no waiting)
    EXPECT_LT(duration, std::chrono::milliseconds(50));
    EXPECT_EQ(get_loading_memory(), ResourceUsage{});
}

TEST_F(DListTest, ReserveWithZeroTimeoutEvictsAndSucceeds) {
    // Add evictable (unpinned) nodes
    MockListNode* node1 = add_and_load_node({30, 15}, "key1", 0, 0);  // Unpinned, can evict
    MockListNode* node2 = add_and_load_node({20, 10}, "key2", 0, 0);  // Unpinned, can evict
    ASSERT_EQ(get_used_memory(), node1->loaded_size() + node2->loaded_size());

    // Eviction should happen for the unpinned nodes
    EXPECT_CALL(*node1, unload()).Times(1);
    EXPECT_CALL(*node2, unload()).Times(testing::AtMost(1));

    // Need more than available headroom, but eviction can free enough space
    ResourceUsage reserve_size{60, 30};
    auto future = dlist->ReserveLoadingResourceWithTimeout(reserve_size, std::chrono::milliseconds(0));
    EXPECT_TRUE(std::move(future).get());
    EXPECT_EQ(get_loading_memory(), reserve_size);

    dlist->ReleaseLoadingResource(reserve_size);
}

TEST(DListBackgroundSchedulingTest, ReleaseDoesNotWaitForListLockWithQueuedRequest) {
    auto dlist = std::make_shared<DList>(true, ResourceUsage{100, 0}, ResourceUsage{80, 0}, ResourceUsage{90, 0},
                                         EvictionConfig{});
    ASSERT_TRUE(std::move(dlist->ReserveLoadingResourceWithTimeout({100, 0}, std::chrono::milliseconds(0))).get());
    auto pending = dlist->ReserveLoadingResourceWithTimeout({40, 0}, std::chrono::milliseconds(-1));
    ASSERT_FALSE(pending.isReady());
    auto lock = DLF::test_lock_list(dlist.get());
    auto release = std::async(std::launch::async, [&] { dlist->ReleaseLoadingResource({100, 0}); });
    EXPECT_EQ(release.wait_for(std::chrono::milliseconds(200)), std::future_status::ready);
    lock.unlock();
    release.get();
    EXPECT_TRUE(std::move(pending).get(std::chrono::seconds(2)));
    dlist->ReleaseLoadingResource({40, 0});
}

TEST(DListBackgroundSchedulingTest, DisabledEvictionStillRetriesAfterRelease) {
    auto dlist = std::make_shared<DList>(false, ResourceUsage{0, 100}, ResourceUsage{0, 80}, ResourceUsage{0, 90},
                                         EvictionConfig{});
    ASSERT_TRUE(std::move(dlist->ReserveLoadingResourceWithTimeout({0, 100}, std::chrono::milliseconds(0))).get());
    auto pending = dlist->ReserveLoadingResourceWithTimeout({0, 30}, std::chrono::milliseconds(-1));
    ASSERT_FALSE(pending.isReady());
    dlist->ReleaseLoadingResource({0, 100});
    EXPECT_TRUE(std::move(pending).get(std::chrono::seconds(2)));
    EXPECT_EQ(DLF::get_loading_memory(*dlist), (ResourceUsage{0, 30}));
    dlist->ReleaseLoadingResource({0, 30});
}

TEST(DListBackgroundSchedulingTest, DisabledEvictionHandlesTimeoutCancellationAndShutdown) {
    auto dlist = std::make_shared<DList>(false, ResourceUsage{0, 100}, ResourceUsage{0, 80}, ResourceUsage{0, 90},
                                         EvictionConfig{});
    ASSERT_TRUE(std::move(dlist->ReserveLoadingResourceWithTimeout({0, 100}, std::chrono::milliseconds(0))).get());

    auto timed = dlist->ReserveLoadingResourceWithTimeout({0, 30}, std::chrono::milliseconds(20));
    EXPECT_FALSE(std::move(timed).get(std::chrono::seconds(2)));

    folly::CancellationSource cancellation;
    milvus::OpContext ctx(cancellation.getToken());
    auto cancelled = dlist->ReserveLoadingResourceWithTimeout({0, 30}, std::chrono::milliseconds(-1), &ctx);
    ASSERT_FALSE(cancelled.isReady());
    cancellation.requestCancellation();
    EXPECT_FALSE(std::move(cancelled).get(std::chrono::seconds(2)));

    auto pending = dlist->ReserveLoadingResourceWithTimeout({0, 30}, std::chrono::milliseconds(-1));
    ASSERT_FALSE(pending.isReady());
    dlist.reset();
    EXPECT_FALSE(std::move(pending).get(std::chrono::seconds(2)));
}

#ifdef ENABLE_SYNCPOINT
TEST(DListBackgroundSchedulingTest, DisabledEvictionDoesNotEvictFromReservationsOrPeriodicChecks) {
    auto dlist = std::make_shared<DList>(false, ResourceUsage{0, 100}, ResourceUsage{0, 80}, ResourceUsage{0, 90},
                                         EvictionConfig{0, true, 20});
    ::testing::NiceMock<MockListNode> node(dlist.get(), "evictable");
    node.test_set_loaded_size({0, 100});
    node.test_set_state(ListNode::State::CACHED);
    dlist->ChargeLoadedResource({0, 100});
    dlist->touchItem(&node, true, ResourceUsage{0, 100});
    EXPECT_CALL(node, unload()).Times(0);

    // The global switch must override the periodic eviction setting and on-demand eviction.
    EXPECT_FALSE(std::move(dlist->ReserveLoadingResourceWithTimeout({0, 1}, std::chrono::milliseconds(0))).get());
    const auto worker = DLF::background_thread_id(*dlist);
    std::promise<void> checked;
    auto future = checked.get_future();
    int ticks = 0;
    auto* sync = milvus::SyncPoint::GetInstance();
    sync->Reset();
    auto reset = folly::makeGuard([&] { sync->Reset(); });
    sync->SetCallBack("DList::WaitingBatchComplete", [&](void*) {
        if (std::this_thread::get_id() == worker && ++ticks == 2) {
            checked.set_value();
        }
    });
    sync->EnableProcessing();
    EXPECT_EQ(future.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    sync->Reset();
    EXPECT_EQ(DLF::get_used_memory(*dlist), (ResourceUsage{0, 100}));
}

TEST(DListBackgroundSchedulingTest, PeriodicRetriesOnlyForPhysicalBlockers) {
    for (const bool physical : {false, true}) {
        SCOPED_TRACE(physical);
        auto dlist = std::make_shared<DList>(true, ResourceUsage{100, 0}, ResourceUsage{80, 0}, ResourceUsage{90, 0},
                                             EvictionConfig{});
        const auto worker = DLF::background_thread_id(*dlist);
        std::atomic<int64_t> used{physical ? 95 : 0};
        std::atomic<int> attempts{0};
        int ticks = 0;
        std::promise<void> ticked;
        auto ticked_future = ticked.get_future();
        auto* sync = milvus::SyncPoint::GetInstance();
        sync->Reset();
        auto reset = folly::makeGuard([&] { sync->Reset(); });
        sync->SetCallBack("DList::PhysicalMemoryInfo", [&](void* value) {
            *static_cast<milvus::cachinglayer::internal::SystemResourceInfo*>(value) = {physical ? 100 : 1000,
                                                                                        used.load()};
        });
        sync->SetCallBack("DList::ReserveResourceInternal", [&](void*) {
            if (std::this_thread::get_id() == worker) {
                ++attempts;
            }
        });
        sync->SetCallBack("DList::WaitingBatchComplete", [&](void*) {
            if (std::this_thread::get_id() == worker && ++ticks == 2) {
                ticked.set_value();
            }
        });
        sync->EnableProcessing();
        if (!physical) {
            ASSERT_TRUE(
                std::move(dlist->ReserveLoadingResourceWithTimeout({100, 0}, std::chrono::milliseconds(0))).get());
        }
        auto pending = dlist->ReserveLoadingResourceWithTimeout({1, 0}, std::chrono::milliseconds(-1));
        ASSERT_FALSE(pending.isReady());
        used = 0;
        EXPECT_EQ(ticked_future.wait_for(std::chrono::seconds(4)), std::future_status::ready);
        if (physical) {
            EXPECT_TRUE(std::move(pending).get(std::chrono::seconds(1)));
            EXPECT_EQ(attempts, 1);
        } else {
            EXPECT_FALSE(pending.isReady());
            EXPECT_EQ(attempts, 0);
            dlist->ReleaseLoadingResource({100, 0});
            EXPECT_TRUE(std::move(pending).get(std::chrono::seconds(1)));
        }
        sync->Reset();
        dlist->ReleaseLoadingResource({1, 0});
    }
}

TEST(DListBackgroundSchedulingTest, CombinedLimitFailureRetriesAfterPhysicalRecovery) {
    for (const bool background_eviction : {false, true}) {
        SCOPED_TRACE(background_eviction);
        EvictionConfig config{0, background_eviction, 20};
        auto dlist =
            std::make_shared<DList>(true, ResourceUsage{100, 0}, ResourceUsage{80, 0}, ResourceUsage{90, 0}, config);
        std::atomic<int64_t> used{930};
        auto* sync = milvus::SyncPoint::GetInstance();
        sync->Reset();
        auto reset = folly::makeGuard([&] { sync->Reset(); });
        sync->SetCallBack("DList::PhysicalMemoryInfo", [&](void* value) {
            *static_cast<milvus::cachinglayer::internal::SystemResourceInfo*>(value) = {1000, used.load()};
        });
        sync->EnableProcessing();

        // 60 bytes are in use and cannot be evicted; another 20 are evictable.
        // No load is in progress, and usage is below the periodic eviction watermark.
        dlist->ChargeLoadedResource({60, 0});
        ::testing::NiceMock<MockListNode> node(dlist.get(), "evictable");
        node.test_set_loaded_size({20, 0});
        node.test_set_state(ListNode::State::CACHED);
        dlist->ChargeLoadedResource({20, 0});
        dlist->touchItem(&node, true, ResourceUsage{20, 0});
        EXPECT_CALL(node, unload()).Times(1);

        // Logical capacity needs 10 bytes freed, but the physical deficit is over 20.
        // The first attempt therefore cannot evict anything and must wait.
        auto pending = dlist->ReserveLoadingResourceWithTimeout({30, 0}, std::chrono::milliseconds(-1));
        EXPECT_FALSE(pending.isReady());
        EXPECT_EQ(DLF::get_used_memory(*dlist), (ResourceUsage{80, 0}));
        EXPECT_EQ(DLF::get_loading_memory(*dlist), ResourceUsage{});

        // Simulate another part of the process freeing memory, without notifying DList.
        // A periodic retry must evict the node and admit the request.
        used = 800;
        const bool ready = WaitUntilReady(pending);
        EXPECT_TRUE(ready);
        if (ready) {
            EXPECT_TRUE(std::move(pending).get());
            EXPECT_EQ(DLF::get_used_memory(*dlist), (ResourceUsage{60, 0}));
            EXPECT_EQ(DLF::get_loading_memory(*dlist), (ResourceUsage{30, 0}));
            dlist->ReleaseLoadingResource({30, 0});
        }
        sync->Reset();
    }
}

TEST(DListBackgroundSchedulingTest, DeferredRequestsAreRestoredInBatches) {
    auto dlist = std::make_shared<DList>(true, ResourceUsage{100, 0}, ResourceUsage{80, 0}, ResourceUsage{90, 0},
                                         EvictionConfig{});
    ASSERT_TRUE(std::move(dlist->ReserveLoadingResourceWithTimeout({100, 0}, std::chrono::milliseconds(0))).get());
    std::vector<folly::SemiFuture<bool>> pending;
    pending.reserve(130);
    for (int i = 0; i < 130; ++i) {
        pending.push_back(dlist->ReserveLoadingResourceWithTimeout({1, 0}, std::chrono::milliseconds(-1)));
    }
    auto* sync = milvus::SyncPoint::GetInstance();
    sync->Reset();
    auto reset = folly::makeGuard([&] { sync->Reset(); });
    const auto worker = DLF::background_thread_id(*dlist);
    size_t previous_size = 130;
    int restore_batches = 0;
    std::promise<void> finished;
    auto finish = finished.get_future();
    bool completed = false;
    sync->SetCallBack("DList::WaitingBatchComplete", [&](void* value) {
        if (std::this_thread::get_id() != worker || completed) {
            return;
        }
        // Taking the lock here also verifies that the worker releases it between batches.
        const auto size = DLF::waiting_queue_size(*dlist);
        if (size > previous_size) {
            EXPECT_LE(size - previous_size, 64);
            ++restore_batches;
        }
        previous_size = size;
        if (!*static_cast<bool*>(value)) {
            completed = true;
            finished.set_value();
        }
    });
    sync->EnableProcessing();
    dlist->ReleaseLoadingResource({0, 0});
    EXPECT_EQ(finish.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    sync->Reset();
    EXPECT_EQ(restore_batches, 3);
    EXPECT_EQ(DLF::waiting_queue_size(*dlist), 130);
}

TEST(DListBackgroundSchedulingTest, PhysicalEvictionRechecksLiveUsage) {
    auto dlist = std::make_shared<DList>(true, ResourceUsage{100, 0}, ResourceUsage{80, 0}, ResourceUsage{90, 0},
                                         EvictionConfig{});
    auto* sync = milvus::SyncPoint::GetInstance();
    sync->Reset();
    auto reset = folly::makeGuard([&] { sync->Reset(); });
    int reads = 0;
    sync->SetCallBack("DList::PhysicalMemoryInfo", [&](void* value) {
        ++reads;
        *static_cast<milvus::cachinglayer::internal::SystemResourceInfo*>(value) = {100, reads == 1 ? 95 : 75};
    });
    sync->EnableProcessing();
    ::testing::NiceMock<MockListNode> node(dlist.get(), "node");
    node.test_set_loaded_size({20, 0});
    node.test_set_state(ListNode::State::CACHED);
    dlist->ChargeLoadedResource({20, 0});
    dlist->touchItem(&node, true, ResourceUsage{20, 0});
    EXPECT_CALL(node, unload()).Times(1);
    EXPECT_TRUE(std::move(dlist->ReserveLoadingResourceWithTimeout({1, 0}, std::chrono::milliseconds(0))).get());
    EXPECT_EQ(reads, 2);
    dlist->ReleaseLoadingResource({1, 0});
    sync->Reset();
}

TEST(DListBackgroundSchedulingTest, PhysicalEvictionRetriesAtMostTwice) {
    for (const int rounds_needed : {2, 3, 4}) {
        SCOPED_TRACE(rounds_needed);
        auto dlist = std::make_shared<DList>(true, ResourceUsage{100, 0}, ResourceUsage{80, 0}, ResourceUsage{90, 0},
                                             EvictionConfig{});
        auto* sync = milvus::SyncPoint::GetInstance();
        sync->Reset();
        auto reset = folly::makeGuard([&] { sync->Reset(); });
        int reads = 0;
        sync->SetCallBack("DList::PhysicalMemoryInfo", [&](void* value) {
            ++reads;
            *static_cast<milvus::cachinglayer::internal::SystemResourceInfo*>(value) = {
                100, reads <= rounds_needed ? 95 : 75};
        });
        sync->EnableProcessing();
        const int expected_evictions = std::min(rounds_needed, 3);
        std::vector<std::unique_ptr<::testing::NiceMock<MockListNode>>> nodes;
        nodes.reserve(4);
        for (int i = 0; i < 4; ++i) {
            auto node = std::make_unique<::testing::NiceMock<MockListNode>>(dlist.get(), std::to_string(i));
            node->test_set_loaded_size({20, 0});
            node->test_set_state(ListNode::State::CACHED);
            dlist->ChargeLoadedResource({20, 0});
            dlist->touchItem(node.get(), true, ResourceUsage{20, 0});
            EXPECT_CALL(*node, unload()).Times(i < expected_evictions ? 1 : 0);
            nodes.push_back(std::move(node));
        }

        // Even a non-waiting caller can succeed on a retry. If a fourth round would be needed,
        // stop after three rounds although another evictable node remains.
        const bool success =
            std::move(dlist->ReserveLoadingResourceWithTimeout({1, 0}, std::chrono::milliseconds(0))).get();
        EXPECT_EQ(success, rounds_needed <= 3);
        EXPECT_EQ(reads, expected_evictions + 1);
        if (success) {
            dlist->ReleaseLoadingResource({1, 0});
        }
        sync->Reset();
    }
}

TEST(DListBackgroundSchedulingTest, TimeoutRunsBetweenBackgroundBatches) {
    auto dlist = std::make_shared<DList>(true, ResourceUsage{1000, 0}, ResourceUsage{800, 0}, ResourceUsage{900, 0},
                                         EvictionConfig{});
    ASSERT_TRUE(std::move(dlist->ReserveLoadingResourceWithTimeout({1000, 0}, std::chrono::milliseconds(0))).get());
    auto* sync = milvus::SyncPoint::GetInstance();
    sync->Reset();
    auto reset = folly::makeGuard([&] { sync->Reset(); });
    std::promise<void> reached;
    auto reached_future = reached.get_future();
    std::promise<void> resume;
    auto resume_future = resume.get_future();
    auto unblock = folly::makeGuard([&] { resume.set_value(); });
    std::atomic<bool> paused{false};
    sync->SetCallBack("DList::WaitingBatchComplete", [&](void* value) {
        if (*static_cast<bool*>(value) && !paused.exchange(true)) {
            reached.set_value();
            resume_future.wait();
        }
    });
    sync->EnableProcessing();
    folly::CancellationSource cancellation;
    milvus::OpContext ctx(cancellation.getToken());
    auto cancelled = dlist->ReserveLoadingResourceWithTimeout({1, 0}, std::chrono::milliseconds(-1), &ctx);
    std::vector<folly::SemiFuture<bool>> pending;
    pending.reserve(130);
    for (int i = 0; i < 130; ++i) {
        pending.push_back(dlist->ReserveLoadingResourceWithTimeout({2, 0}, std::chrono::milliseconds(-1)));
    }
    dlist->ReleaseLoadingResource({0, 0});
    const auto status = reached_future.wait_for(std::chrono::seconds(2));
    EXPECT_EQ(status, std::future_status::ready);
    if (status == std::future_status::ready) {
        auto timed = dlist->ReserveLoadingResourceWithTimeout({1, 0}, std::chrono::milliseconds(20));
        // The background scan is paused; EventBase must still handle timeout and
        // cancellation, including a request temporarily removed from the heap.
        cancellation.requestCancellation();
        EXPECT_FALSE(std::move(cancelled).get(std::chrono::seconds(1)));
        EXPECT_FALSE(std::move(timed).get(std::chrono::seconds(1)));
    }
    resume.set_value();
    unblock.dismiss();
    dlist->ReleaseLoadingResource({1000, 0});
    for (auto& request : pending) {
        EXPECT_TRUE(std::move(request).get(std::chrono::seconds(2)));
        dlist->ReleaseLoadingResource({2, 0});
    }
    sync->Reset();
    EXPECT_EQ(DLF::get_waiting_request_count(*dlist), 0);
}
#endif

TEST(DListBackgroundSchedulingTest, CompletionCanReleaseLastOwner) {
    auto dlist = std::make_shared<DList>(true, ResourceUsage{100, 0}, ResourceUsage{80, 0}, ResourceUsage{90, 0},
                                         EvictionConfig{});
    ASSERT_TRUE(std::move(dlist->ReserveLoadingResourceWithTimeout({100, 0}, std::chrono::milliseconds(0))).get());
    const std::weak_ptr<DList> weak = dlist;
    std::promise<void> released;
    auto released_future = released.get_future();
    auto result = dlist->ReserveLoadingResourceWithTimeout({1, 0}, std::chrono::milliseconds(-1))
                      .via(&folly::InlineExecutor::instance())
                      .thenValue([owner = dlist, &released_future](bool success) mutable {
                          released_future.wait();
                          owner.reset();
                          return success;
                      });
    dlist->ReleaseLoadingResource({100, 0});
    dlist.reset();
    released.set_value();
    EXPECT_TRUE(std::move(result).get(std::chrono::seconds(2)));
    EXPECT_TRUE(weak.expired());
}

#ifdef ENABLE_SYNCPOINT
TEST(DListPhysicalMemoryTest, EachReservationReadsCurrentUsage) {
    for (const bool group_aware : {false, true}) {
        SCOPED_TRACE(group_aware);
        // Usage changes must be visible on the next reservation without waiting for a periodic check.
        auto dlist = std::make_shared<DList>(false, ResourceUsage{1000, 1000}, ResourceUsage{800, 800},
                                             ResourceUsage{900, 900}, EvictionConfig{});
        auto reserve = [&] {
            return group_aware
                       ? std::move(dlist->ReserveLoadingResourceWithTimeout({{150, 0}, {}, {}}, nullptr,
                                                                            std::chrono::milliseconds(0)))
                             .get()
                             .success
                       : std::move(dlist->ReserveLoadingResourceWithTimeout({150, 0}, std::chrono::milliseconds(0)))
                             .get();
        };
        auto release = [&] {
            if (group_aware) {
                dlist->ReleaseLoadingResource({{150, 0}, {}, {}}, nullptr);
            } else {
                dlist->ReleaseLoadingResource({150, 0});
            }
        };
        auto* sync = milvus::SyncPoint::GetInstance();
        sync->Reset();
        auto reset = folly::makeGuard([&] { sync->Reset(); });
        int64_t used = 700;
        sync->SetCallBack("DList::PhysicalMemoryInfo", [&](void* value) {
            *static_cast<milvus::cachinglayer::internal::SystemResourceInfo*>(value) = {1000, used};
        });
        sync->EnableProcessing();
        // Disk residency must not consume physical-memory headroom.
        dlist->ChargeLoadedResource({0, 500});
        ASSERT_TRUE(reserve());
        dlist->ChargeLoadedResource({150, 0});
        used = 850;
        release();
        EXPECT_EQ(DLF::get_loading_memory(*dlist), ResourceUsage{});
        const bool admitted = reserve();
        EXPECT_FALSE(admitted);
        if (admitted) {
            release();
        }
        dlist->RefundLoadedResource({150, 500});
        const bool admitted_before_sample = reserve();
        EXPECT_FALSE(admitted_before_sample);
        if (admitted_before_sample) {
            release();
        }
        used = 700;
        EXPECT_TRUE(reserve());
        release();
    }
}

#endif
