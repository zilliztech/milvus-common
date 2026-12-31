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
#pragma once

#include <folly/CancellationToken.h>
#include <folly/container/IntrusiveList.h>
#include <folly/futures/Future.h>
#include <folly/futures/SharedPromise.h>
#include <folly/io/async/EventBase.h>
#include <folly/io/async/ScopedEventBaseThread.h>
#include <folly/system/ThreadName.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <set>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "cachinglayer/LoadingOverhead.h"
#include "cachinglayer/Metrics.h"
#include "cachinglayer/Utils.h"
#include "cachinglayer/lrucache/ListNode.h"
#include "common/OpContext.h"
#include "log/Log.h"

namespace milvus::cachinglayer::internal {

struct LoadingResourceReservationResult {
    // Explicit because a successful policy-derived reservation may be zero.
    bool success{false};
    // Unscaled request reservation corresponding to the applied transition.
    ResourceUsage reserved;
};

class DList : public std::enable_shared_from_this<DList> {
 public:
    DList(bool eviction_enabled, ResourceUsage max_memory, ResourceUsage low_watermark, ResourceUsage high_watermark,
          EvictionConfig eviction_config)
        : max_resource_limit_(max_memory),
          low_watermark_(low_watermark),
          high_watermark_(high_watermark),
          eviction_enabled_(eviction_enabled),
          eviction_config_(eviction_config),
          next_request_id_(1) {
        if (eviction_enabled_) {
            AssertInfo(low_watermark.AllGEZero(), "[MCL] low watermark must be greater than or equal to 0");
            AssertInfo((high_watermark - low_watermark).AllGEZero(),
                       "[MCL] high watermark must be greater than low watermark");
            AssertInfo((max_memory - high_watermark).AllGEZero(),
                       "[MCL] max memory must be greater than high watermark");

            monitor::cache_capacity_bytes(StorageType::MEMORY).Set(max_memory.memory_bytes);
            monitor::cache_capacity_bytes(StorageType::DISK).Set(max_memory.file_bytes);
            monitor::cache_high_watermark_bytes(StorageType::MEMORY).Set(high_watermark.memory_bytes);
            monitor::cache_high_watermark_bytes(StorageType::DISK).Set(high_watermark.file_bytes);
            monitor::cache_low_watermark_bytes(StorageType::MEMORY).Set(low_watermark.memory_bytes);
            monitor::cache_low_watermark_bytes(StorageType::DISK).Set(low_watermark.file_bytes);
        }

        // Reservations can wait even when eviction is disabled. Always start both threads:
        // the worker retries reservations, and EventBase handles results, timeouts, and cancellation.
        event_base_thread_ = std::make_unique<folly::ScopedEventBaseThread>("cache-eb");

        background_worker_ = std::thread(&DList::backgroundLoop, this);
    }

    void
    BindLoadingOverheadGroups(const LoadingOverheadConfig& config);

    void
    UnbindLoadingOverheadGroups(const LoadingOverheadConfig& config);

    // Creates one Group independently before Translator bindings reference it.
    LoadingOverheadGroupHandle
    CreateLoadingOverheadGroup(LoadingOverheadDimension dimension, LoadingOverheadPolicy policy);

    // Replaces an existing Group policy. The next Reserve or Release reconciles
    // its reservation with the new target. The caller must follow Manager's
    // serialized owner and Budget/TP ordering contract.
    LoadingOverheadUpdateResult
    UpdateLoadingOverheadGroup(const LoadingOverheadGroupHandle& group, LoadingOverheadPolicy policy);

    ~DList() {
        // Stop the producer before clearing requests and draining result delivery on EventBase.
        {
            std::lock_guard lock(background_mtx_);
            stop_background_worker_ = true;
        }
        background_cv_.notify_one();
        if (background_worker_.joinable()) {
            background_worker_.join();
        }
        clearWaitingQueue();

        if (event_base_thread_) {
            auto* eb = event_base_thread_->getEventBase();
            if (eb->isInEventBaseThread()) {
                // Being destroyed from a callback on our own event base thread (e.g., a
                // weak_self.lock() callback held the last shared_ptr<DList>).  We cannot
                // drain or join the thread from itself — that causes EDEADLK.  Move the
                // ScopedEventBaseThread to a detached thread that will join it after the
                // current callback finishes and the event loop exits.
                auto eb_thread = std::move(event_base_thread_);
                eb_thread->getEventBase()->terminateLoopSoon();
                std::thread([eb_thread = std::move(eb_thread)]() mutable { eb_thread.reset(); }).detach();
            } else {
                // Normal path: drain pending callbacks, then destroy.
                eb->runInEventBaseThreadAndWait([]() {});
                event_base_thread_.reset();
            }
        }
    }

    // Returns false and preserves the limit if unpinned cells cannot reclaim enough.
    // Successful reclamations remain effective even if another cell fails to release.
    // Will throw if new_limit is negative.
    bool
    UpdateMaxLimit(const ResourceUsage& new_limit);

    // Updating a watermark schedules queued reservations for retry in the background.
    // Validation failure is reported by exception.
    void
    UpdateLowWatermark(const ResourceUsage& new_low_watermark);

    void
    UpdateHighWatermark(const ResourceUsage& new_high_watermark);

    // True if no nodes in the list.
    bool
    IsEmpty() const;

    // Reserve loading resource with timeout, called before loading a cell.
    // When timeout > 0, the request will wait up to the specified duration.
    // When timeout == 0, the request will fail immediately without entering the
    //   waiting queue (best-effort mode, used for warmup scenarios).
    // When timeout < 0, the request will wait indefinitely (no timeout).
    //   Note: negative timeout requests use time_point::max() as their deadline,
    //   so finite deadlines come first within each priority.
    // Consume reservation futures with blockingWait or a queued executor; inline
    // continuations that recursively reserve/release resources are not supported.
    folly::SemiFuture<bool>
    ReserveLoadingResourceWithTimeout(const ResourceUsage& size, std::chrono::milliseconds timeout,
                                      OpContext* ctx = nullptr);

    // Reserve with loading-overhead Group integration.
    // Only shared overhead is capped across the bound Group before the
    // request total is scaled by loading_resource_factor.
    // A successful reservation may reserve zero bytes, so success is explicit.
    // The same timeout and executor requirements apply as for the overload above.
    folly::SemiFuture<LoadingResourceReservationResult>
    ReserveLoadingResourceWithTimeout(const LoadingResourceUsage& usage, const LoadingOverheadConfig* config,
                                      std::chrono::milliseconds timeout, OpContext* ctx = nullptr);

    // Release with loading-overhead Group integration.
    // Pass the original admitted estimate, not the reservation's Group delta.
    // Returns the actual unscaled size released (request-local resource + Group delta).
    ResourceUsage
    ReleaseLoadingResource(const LoadingResourceUsage& usage, const LoadingOverheadConfig* config);

    // Release resource used for loading, called after loading a cell.
    void
    ReleaseLoadingResource(const ResourceUsage& loading_size);

    // Called when a cell is loaded.
    void
    ChargeLoadedResource(const ResourceUsage& size);

    // Called only when a cell is manually released, eviction handle it internally, so it should not call this.
    void
    RefundLoadedResource(const ResourceUsage& size);

    // Caller must guarantee that the current thread holds the lock of list_node->mtx_.
    // A final unpin or publication of an unpinned bonus adds its size to the evictable total.
    // force_touch is used to force a DList touch event, mainly for testing.
    //
    // If the item is really touched by DList, its last_touch_ time will be updated.
    // The caller must notifyWaitingRequests after releasing the node lock when size is added.
    void
    touchItem(ListNode* list_node, bool force_touch = false, std::optional<ResourceUsage> size = std::nullopt);

    // Caller must guarantee that the current thread holds the lock of list_node->mtx_.
    // Removes the node from the list and updates used_resources_.
    void
    removeItem(ListNode* list_node, ResourceUsage size);

    // Called when a cell is frozen, i.e. the cell is pinned and will not be evicted.
    void
    freezeItem(ListNode* list_node [[maybe_unused]], ResourceUsage size);

    const EvictionConfig&
    eviction_config() const {
        return eviction_config_;
    }

 private:
    friend class DListTestFriend;
    friend class ListNode;

    struct WaitingBatch;

    // Waiting request for timeout-based memory reservation
    struct WaitingRequest {
        ResourceUsage required_size;  // initial policy-derived scaled requirement used for queue ordering
        LoadingResourceUsage usage;   // original estimate, retained for Group-aware retries
        // Queued requests own a copy so they never retain a pointer into Translator Meta.
        std::optional<LoadingOverheadConfig> loading_overhead_config;
        std::chrono::steady_clock::time_point deadline;
        folly::Promise<bool> bool_promise;
        folly::Promise<LoadingResourceReservationResult> resource_promise;
        bool use_resource_promise{false};
        uint64_t request_id;
        std::optional<folly::CancellationCallback> cancel_cb{std::nullopt};
        std::shared_ptr<WaitingBatch> batch;
        folly::IntrusiveListHook batch_hook;
        bool urgent{false};

        auto
        order() const {
            auto size = static_cast<uint64_t>(std::max(required_size.memory_bytes, int64_t{0})) +
                        static_cast<uint64_t>(std::max(required_size.file_bytes, int64_t{0}));
            return std::tuple{deadline, size, request_id};
        }

        // Request-local constructor.
        WaitingRequest(ResourceUsage size, std::chrono::steady_clock::time_point dl, folly::Promise<bool> p,
                       uint64_t id)
            : required_size(size),
              deadline(dl),
              bool_promise(std::move(p)),
              resource_promise(folly::Promise<LoadingResourceReservationResult>::makeEmpty()),
              request_id(id) {
        }

        // Group-aware constructor.
        WaitingRequest(ResourceUsage required_size, LoadingResourceUsage usage, const LoadingOverheadConfig* config,
                       std::chrono::steady_clock::time_point dl, folly::Promise<LoadingResourceReservationResult> p,
                       uint64_t id)
            : required_size(required_size),
              usage(usage),
              loading_overhead_config(config ? std::make_optional(*config) : std::nullopt),
              deadline(dl),
              bool_promise(folly::Promise<bool>::makeEmpty()),
              resource_promise(std::move(p)),
              use_resource_promise(true),
              request_id(id) {
        }

        const LoadingOverheadConfig*
        loadingOverheadConfig() const {
            return loading_overhead_config ? &loading_overhead_config.value() : nullptr;
        }
    };

    // One subscription per batch per DList. Waiters retain it through retirement
    // so unregistering a callback never waits under list_mtx_.
    struct WaitingBatch {
        std::shared_ptr<LoadPromotion> promotion;
        folly::IntrusiveList<WaitingRequest, &WaitingRequest::batch_hook> requests;
        std::optional<folly::CancellationCallback> callback;
        // The second of registration and notification performs the promotion.
        std::atomic_flag ready;
    };

    // Own a claimed result and any retired request until notification outside list_mtx_.
    struct WaitingRequestCompletion {
        std::shared_ptr<WaitingRequest> retired;
        folly::Promise<bool> bool_promise{folly::Promise<bool>::makeEmpty()};
        folly::Promise<LoadingResourceReservationResult> resource_promise{
            folly::Promise<LoadingResourceReservationResult>::makeEmpty()};
        LoadingResourceReservationResult result;

        // Claim a result without running the waiting caller under list_mtx_.
        void
        SetResult(WaitingRequest& request, bool success, ResourceUsage actual = {}) noexcept {
            result = {success, success ? actual : ResourceUsage{}};
            bool_promise = std::move(request.bool_promise);
            resource_promise = std::move(request.resource_promise);
        }
    };

    struct LoadingResourceReservationAttempt {
        LoadingResourceReservationResult result;
        ResourceUsage required_size;
    };

    struct LoadingOverheadDelta {
        ResourceUsage unscaled_delta;
        ResourceUsage scaled_group_delta;
    };

    struct WaitingRequestComparator {
        bool
        operator()(const std::shared_ptr<WaitingRequest>& a, const std::shared_ptr<WaitingRequest>& b) const {
            return a->order() < b->order();
        }
    };
    using WaitingQueue = std::set<std::shared_ptr<WaitingRequest>, WaitingRequestComparator>;

    // Caller holds list_mtx_ through registration and publication.
    void
    enqueueWaitingRequest(const std::shared_ptr<WaitingRequest>& request, std::chrono::milliseconds timeout,
                          OpContext* ctx);

    void
    promoteWaitingBatchLocked(WaitingBatch& batch);

    void
    unlinkWaitingRequest(WaitingRequest& request);

    // reserveResource without taking lock, must be called with lock held.
    bool
    reserveResourceInternal(const ResourceUsage& size);

    // Common implementation for resource reservation with eviction.
    // Returns {success, scaled_size_reserved}.
    std::pair<bool, ResourceUsage>
    reserveResourceInternalImpl(const ResourceUsage& size, std::function<void()> rollback);

    void
    validateLoadingOverheadBinding(const std::optional<LoadingOverheadGroupBinding>& binding,
                                   LoadingOverheadDimension dimension) const;

    LoadingOverheadDelta
    reserveLoadingOverhead(const LoadingOverheadConfig& config, const ResourceUsage& overhead);

    void
    rollbackLoadingOverhead(const LoadingOverheadConfig& config, const ResourceUsage& overhead,
                            const ResourceUsage& reserved) noexcept;

    LoadingOverheadDelta
    releaseLoadingOverhead(const LoadingOverheadConfig& config, const ResourceUsage& overhead);

    // Reserve with Groups under lock using the factor-adjusted target transition.
    // Returns the explicit result and the checked scaled requirement attempted.
    LoadingResourceReservationAttempt
    reserveResourceInternalWithOverhead(const LoadingResourceUsage& usage, const LoadingOverheadConfig* config);

    // Retry waiting reservations and perform periodic eviction when enabled.
    void
    backgroundLoop();

    // Try to evict some items so that the resources of evicted items are larger than expected_eviction.
    // If we cannot achieve the goal, but we can evict min_eviction, we will still perform eviction.
    // Returns zero if candidates cannot cover min_eviction. Reclamation failures
    // can produce a smaller nonzero result; callers must recheck actual usage.
    // Must be called under the lock of list_mtx_.
    // Returns the logical amount of resources that are evicted. 0 means no eviction happened.
    ResourceUsage
    tryEvict(const ResourceUsage& expected_eviction, const ResourceUsage& min_eviction,
             const bool evict_expired_items = false);

    // A stronger reason subsumes weaker ones. Only capacity changes can
    // make a previously attempted, detached reservation fit.
    enum class RetryReason { None, Promotion, Cleanup, Capacity };

    // Coalesce retry notifications without taking list_mtx_; safe while holding it or node locks.
    void
    notifyWaitingRequests(RetryReason reason = RetryReason::Capacity);

    // Process at most one batch under list_mtx_. Deferred peers stay owned by the background
    // loop across batches so a blocked queue prefix cannot starve later equal-deadline requests.
    // Returns true when another batch remains in this scan.
    bool
    handleWaitingRequests(std::vector<WaitingRequestCompletion>& completions,
                          std::vector<WaitingQueue::node_type>& deferred_requests,
                          std::optional<std::chrono::steady_clock::time_point>& blocked_deadline, bool promotions_only);

    // Fail one queued request and schedule retries for requests behind it.
    // Must be called with list_mtx_ held; completions must outlive the lock.
    void
    failWaitingRequest(uint64_t request_id, const char* reason, std::vector<WaitingRequestCompletion>& completions);

    // Publish claimed results outside list_mtx_, including when a scope guard unwinds.
    static void
    completeWaitingRequests(std::vector<WaitingRequestCompletion>& completions);

    // Clear all waiting requests (used in destructor)
    void
    clearWaitingQueue();

    // Must be called under the lock of list_mtx_ and list_node->mtx_.
    // ListNode is guaranteed to be not in the list.
    void
    pushHead(ListNode* list_node);

    // Must be called under the lock of list_mtx_ and list_node->mtx_.
    // If ListNode is not in the list, this function does nothing.
    // Returns true if ListNode is in the list and popped, false otherwise.
    bool
    popItem(ListNode* list_node);

    std::string
    usageInfo() const;

    // Physical memory limit check, used to check if the memory usage will exceed the physical memory limit.
    // Must be called with list_mtx_ held, which also serializes the process memory reader.
    // Returns the amount of memory that needs to be evicted to satisfy physical memory limit.
    // Returns 0 if no eviction needed, positive value if eviction needed.
    ResourceUsage
    checkPhysicalMemoryLimit(const ResourceUsage& size) const;

    // not thread safe, use for debug only
    std::string
    chainString() const;

    // head_ is the most recently used item, tail_ is the least recently used item.
    // tail_ -> next -> ... -> head_
    // tail_ <- prev <- ... <- head_
    ListNode* head_ = nullptr;
    ListNode* tail_ = nullptr;

    // TODO(tiered storage 3): benchmark folly::DistributedMutex for this usecase.
    mutable std::mutex list_mtx_;
    ProcessMemoryReader process_memory_reader_;  // Protected by list_mtx_.
    std::atomic<ResourceUsage> max_resource_limit_;
    std::atomic<ResourceUsage> low_watermark_;
    std::atomic<ResourceUsage> high_watermark_;
    const bool eviction_enabled_;
    const EvictionConfig eviction_config_;

    bool deferred_urgent_{false};        // Protected by list_mtx_, reset after restoration.
    bool periodic_retry_needed_{false};  // Protected by list_mtx_.

    std::thread background_worker_;
    std::mutex background_mtx_;
    std::condition_variable background_cv_;
    bool stop_background_worker_{false};
    RetryReason pending_retry_{RetryReason::None};  // Protected by background_mtx_.

    // Waiting queue for timeout-based memory reservation
    WaitingQueue waiting_queue_;
    WaitingQueue urgent_queue_;
    // Subset of urgent waiters awaiting their first retry after promotion.
    // Each request belongs to just one set, so transferring nodes never allocates.
    WaitingQueue promoted_queue_;

    WaitingQueue&
    queueFor(const WaitingRequest& request) {
        return request.urgent ? urgent_queue_ : waiting_queue_;
    }
    // Set under list_mtx_ before checking resources, and kept set while requests remain queued.
    // Sequential consistency pairs the notification check with resource publication and reservation reads.
    std::atomic<bool> reservation_notifications_needed_{false};

    // Quick lookup map for waiting requests (for timeout handling)
    std::unordered_map<uint64_t, std::shared_ptr<WaitingRequest>> waiting_requests_map_;
    std::unordered_map<LoadPromotion*, std::shared_ptr<WaitingBatch>> waiting_batches_;

    // Counter for generating unique request IDs
    std::atomic<uint64_t> next_request_id_;

    // Total size of nodes that are loaded and unpinned, used for eviction.
    std::atomic<ResourceUsage> evictable_size_{};

    // Total size of nodes that are loading and loaded, used for memory reservation.
    std::atomic<ResourceUsage> total_loading_size_{};
    std::atomic<ResourceUsage> total_loaded_size_{};

    // Delivers reservation results and handles timeouts and cancellation.
    std::unique_ptr<folly::ScopedEventBaseThread> event_base_thread_;
};

}  // namespace milvus::cachinglayer::internal
