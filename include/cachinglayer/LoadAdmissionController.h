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

#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>

#include "common/LoadSchedulingPriority.h"
#include "folly/CancellationToken.h"
#include "folly/coro/Promise.h"
#include "folly/synchronization/Baton.h"

namespace milvus {
struct OpContext;
}  // namespace milvus

namespace milvus::cachinglayer {

// Resources reserved together for one load operation. All current production
// callers request one slot per window, batch, or stream slice.
struct LoadAdmissionRequest {
    size_t transient_bytes{0};
    size_t slots{0};
};

enum class LoadPacingMode { Disabled = 0, Observe = 1, Enforce = 2 };

class LoadAdmissionController;

// Owns both resource reservations and returns them to the controller on
// destruction. A moved-from or default-constructed lease owns no reservation.
class LoadAdmissionLease {
 public:
    LoadAdmissionLease() = default;
    LoadAdmissionLease(const LoadAdmissionLease&) = delete;
    LoadAdmissionLease&
    operator=(const LoadAdmissionLease&) = delete;
    LoadAdmissionLease(LoadAdmissionLease&& other) noexcept;
    LoadAdmissionLease&
    operator=(LoadAdmissionLease&& other) noexcept;
    ~LoadAdmissionLease();

    // Releases the reservation early; repeated calls are no-ops.
    void
    Release();

 private:
    friend class LoadAdmissionController;

    LoadAdmissionLease(LoadAdmissionController* controller, LoadAdmissionRequest request)
        : controller_(controller), request_(request) {
    }

    LoadAdmissionController* controller_{nullptr};
    LoadAdmissionRequest request_;
};

// Jointly admits transient bytes and slots held by submitted load work. Zero
// capacity disables that dimension's limit. Oversized byte requests may run
// when no other bytes are reserved, but must still satisfy the slot limit.
// Any priority supplied directly or through OpContext must be High, Low or Urgent.
// Urgent/High/Low use weighted request-count rounds (default 32:8:1).
// Within each class, numbered requests are admitted in sequence order with FIFO ties,
// followed by unsequenced requests. Empty classes forfeit their remaining quota.
// If the head cannot fit, its class keeps the turn. An earlier sequence in that
// class can still use the turn, so individual requests may starve.
// Waiters reserve neither resource.
// A weighted request above the total slot capacity waits for a capacity increase
// or cancellation; callers must size requests to permit progress.
class LoadAdmissionController {
 public:
    // Returns the process-wide controller shared by all load paths.
    [[nodiscard]] static LoadAdmissionController&
    GetInstance();

    // Updates the process-wide load budget and wakes newly admissible waiters.
    static void
    SetLoadTransientBudgetBytes(size_t bytes);

    // Use the fallback only when the context or its runtime priority is absent.
    [[nodiscard]] static LoadSchedulingPriority
    ResolvePriority(const OpContext* ctx, LoadSchedulingPriority fallback = LoadSchedulingPriority::High) noexcept;

    // Asynchronously waits for a cancellable RAII reservation. A zero sequence
    // ID places the request after numbered loads in the same priority class.
    [[nodiscard]] folly::coro::Future<LoadAdmissionLease>
    AcquireAsync(LoadAdmissionRequest request, LoadSchedulingPriority priority,
                 const folly::CancellationToken& cancellation_token = {}, uint64_t sequence_id = 0);

    // Reads priority, cancellation and sequence during the call. A null context
    // submits an unsequenced High request with no caller cancellation token.
    [[nodiscard]] folly::coro::Future<LoadAdmissionLease>
    AcquireAsync(LoadAdmissionRequest request, const OpContext* ctx);

    // Blocks until the requested reservation is admitted. The caller must not
    // hold inflight work whose completion is needed to release budget.
    void
    Acquire(LoadAdmissionRequest request, LoadSchedulingPriority priority);

    // Blocks until admitted or cancelled. False means neither resource was reserved.
    [[nodiscard]] bool
    AcquireUntil(LoadAdmissionRequest request, LoadSchedulingPriority priority,
                 const folly::CancellationToken& cancellation_token);

    // Attempts immediate admission without waiting; refill loops use this to
    // avoid blocking while they still own inflight work.
    [[nodiscard]] bool
    TryAcquire(LoadAdmissionRequest request, LoadSchedulingPriority priority);

    // Releases exactly the request associated with a successful blocking or
    // TryAcquire admission. Never release a reservation also owned by a lease.
    void
    Release(LoadAdmissionRequest request);

    // Returns the configured capacity in bytes; zero means unlimited.
    [[nodiscard]] size_t
    CapacityBytes() const;

    // Updates this budget and its load-overhead controller consistently. An
    // expansion rejected by the controller leaves both capacities unchanged.
    void
    SetCapacityBytes(size_t bytes);

    // Returns the configured slot capacity; zero means unlimited.
    [[nodiscard]] size_t
    CapacitySlots() const;

    // Updates slot-based overhead policies before expanding admission and after
    // restricting it. A rejected expansion leaves capacity unchanged. Shrinking
    // retains accounting for already admitted slots until they drain.
    void
    SetCapacitySlots(size_t slots);

    /// Start, switch or synchronously stop the pressure sampler. Disabled by default.
    /// Observe only reports targets. Enforce applies them to new work without changing
    /// CapacityBytes(), CapacitySlots() or the shared overhead policies.
    /// Call from a host configuration thread, never from a load continuation. Disable
    /// before host teardown. Stopping can join the sampler and resume waiters inline.
    void
    SetPacingMode(LoadPacingMode mode);

    // Selects the source of the shared loading-overhead limits. Call only
    // while loading is quiescent. When use_admission_limits is false, the caller
    // supplies the synchronous executor's worker count. A rejected update keeps
    // the previous policy and source.
    [[nodiscard]] bool
    ConfigureOverhead(bool use_admission_limits, size_t executor_slots);

    // Set Urgent, High and Low weights and restart the round. Zero in any
    // position restores the defaults. Call NotifyCapacityUpdated after
    // releasing host configuration locks, since waiters may resume inline.
    void
    SetSchedulingWeights(std::array<size_t, 3> weights);

    // Re-evaluates pending admissions after an external capacity change.
    void
    NotifyCapacityUpdated();

    // Publishes one resource/queue snapshot without holding mu_ during metric
    // updates. The scrape boundary must serialize publication and collection.
    void
    UpdateMetrics() const;

 private:
    class Pacer;

    using Clock = std::chrono::steady_clock;
    struct PendingAdmission;
    using PendingQueue = std::multimap<uint64_t, std::shared_ptr<PendingAdmission>>;

    struct PendingAdmission {
        enum class State {
            Pending,
            Admitted,
            Cancelled,
        };

        LoadAdmissionRequest request;
        folly::coro::Promise<LoadAdmissionLease> promise;
        std::unique_ptr<folly::CancellationCallback> cancellation_callback;
        State state{State::Pending};
        bool is_blocking_waiter{false};
        // The terminal-state winner posts once, even if wait has not started.
        folly::Baton<> ready;
        // Queue membership and this iterator are protected by mu_.
        PendingQueue* queue{nullptr};
        PendingQueue::iterator queue_position{};
        // Initialized only on enqueue, then immutable until resolution.
        Clock::time_point queued_at{};
        LoadSchedulingPriority priority{LoadSchedulingPriority::High};
    };

    struct PendingResolution {
        PendingQueue admitted;
        Clock::time_point admitted_at{};
    };

    LoadAdmissionController() = default;

    // Applies both group policies for a quiescent mode transition.
    [[nodiscard]] static bool
    ConfigureOverheadGroups(size_t slots, size_t memory_budget_bytes);

    // Retries a deferred policy reduction once inflight slots fit the limit.
    // On failure, leave the reduction pending so admission can still complete.
    void
    RefreshSlotPolicy() noexcept;

    // Methods suffixed with Locked require mu_ to be held by the caller.
    struct PacingDemand {
        bool bytes = false;
        bool slots = false;
    };

    // Includes requests that stayed queued without issuing another acquisition.
    [[nodiscard]] PacingDemand
    TakePacingDemandLocked();

    // Records which targets block this request and returns whether either does.
    bool
    RecordPacingDemandLocked(LoadAdmissionRequest request);

    [[nodiscard]] bool
    CheckCapacityLocked(LoadAdmissionRequest request);

    [[nodiscard]] bool
    CanAdmitImmediatelyLocked(LoadSchedulingPriority priority, LoadAdmissionRequest request,
                              uint64_t sequence_id = std::numeric_limits<uint64_t>::max());

    // Includes an optional immediate candidate; returns 3 when all queues are empty.
    size_t
    SelectPriorityLocked(size_t candidate = 3);

    // Returns true when all queues are empty and the round was reset.
    bool
    ResetRoundIfIdleLocked();

    // Transfers the single node prepared outside mu_ into its priority queue.
    void
    EnqueuePendingLocked(PendingQueue& prepared, LoadSchedulingPriority priority);

    // Accounts for resources after the caller has checked joint capacity.
    void
    ReserveLocked(LoadAdmissionRequest request) noexcept;

    void
    MarkAdmittedLocked(PendingAdmission& pending);

    [[nodiscard]] PendingResolution
    TakeAdmittedLocked();

    // Resolves one admission after it is removed from a protected queue.
    void
    FulfillAdmission(std::shared_ptr<PendingAdmission> pending);

    // Completes promises and posts blocking waiters without holding mu_.
    void
    ResolvePending(PendingResolution resolution);

    // Only for a waiter that actually entered a queue and reached a terminal
    // state. Histogram updates must run outside mu_.
    static void
    ObserveQueueWait(const PendingAdmission& pending, Clock::time_point finished_at);

    // Cancels a pending waiter and then admits any newly unblocked work.
    void
    CancelPending(std::shared_ptr<PendingAdmission> pending);

    std::mutex capacity_update_mutex_;
    bool use_admission_limits_for_overhead_{false};  // Guarded by capacity_update_mutex_.
    mutable std::mutex mu_;
    size_t inflight_bytes_{0};
    size_t inflight_slots_{0};
    size_t capacity_bytes_{0};
    size_t capacity_slots_{0};
    LoadPacingMode pacing_mode_{LoadPacingMode::Disabled};
    LoadAdmissionRequest target_{};
    PacingDemand demand_{};
    bool slot_policy_update_pending_{false};
    // Queues and weights follow LoadSchedulingPriority (High, Low, Urgent).
    // The initial state uses High. Idle and weight resets start a round at Urgent.
    static_assert(static_cast<size_t>(LoadSchedulingPriority::High) == 0);
    static_assert(static_cast<size_t>(LoadSchedulingPriority::Low) == 1);
    static_assert(static_cast<size_t>(LoadSchedulingPriority::Urgent) == 2);
    static constexpr std::array<size_t, 3> kDefaultWeights{8, 1, 32};
    std::array<PendingQueue, 3> pending_;
    std::array<size_t, 3> weights_ = kDefaultWeights;
    LoadSchedulingPriority next_priority_{LoadSchedulingPriority::High};
    size_t remaining_{weights_.front()};
};

}  // namespace milvus::cachinglayer
