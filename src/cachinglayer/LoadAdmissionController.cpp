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

#include "cachinglayer/LoadAdmissionController.h"

#include <glog/raw_logging.h>

#include <algorithm>
#include <atomic>
#include <exception>
#include <utility>

#include "cachinglayer/LoadAdmissionMetrics.h"
#include "cachinglayer/LoadOverheadController.h"
#include "common/EasyAssert.h"
#include "common/OpContext.h"
#include "folly/OperationCancelled.h"
#include "log/Log.h"
#include "syncpoint/sync_point.h"

namespace milvus::cachinglayer {

struct LoadAdmissionController::Batch {
    // Only promotion requests update this floor. A translator can still supply
    // a higher priority for an individual admission.
    std::atomic<LoadSchedulingPriority> floor{LoadSchedulingPriority::Low};
    folly::SafeIntrusiveList<PendingAdmission, &PendingAdmission::batch_hook> waiting;  // guarded by mu_
};

namespace {

using Priority = LoadSchedulingPriority;

Priority
Higher(Priority a, Priority b) {
    // Wire enum values are not ordered by urgency.
    if (a == Priority::Urgent || b == Priority::Urgent) {
        return Priority::Urgent;
    }
    return a == Priority::High || b == Priority::High ? Priority::High : Priority::Low;
}

struct BatchData final : folly::RequestData {
    explicit BatchData(LoadAdmissionController::BatchPtr value) : batch(std::move(value)) {
    }
    bool
    hasCallback() override {
        return false;
    }
    LoadAdmissionController::BatchPtr batch;
};

const folly::RequestToken&
BatchKey() {
    static const folly::RequestToken key("milvus.cache.admission.batch");
    return key;
}

LoadAdmissionController::BatchPtr
CurrentBatch() {
    auto* ctx = folly::RequestContext::try_get();
    auto* data = ctx ? static_cast<BatchData*>(ctx->getContextData(BatchKey())) : nullptr;
    return data ? data->batch : nullptr;
}

bool
UpdateLoadOverheadControllers(const size_t slots) {
    // All current Group bindings provide max_runtime_unit, so both policy
    // updates should succeed. If that invariant is violated and only one
    // update succeeds, SetCapacitySlots's ordering keeps admission
    // conservative: expansion stops before admitting more work, while
    // shrinking restricts admission before updating the policies.
    const auto memory_updated = LoadMemoryOverheadController::GetInstance().UpdateConcurrencyLimit(slots);
    const auto file_updated = LoadFileOverheadController::GetInstance().UpdateConcurrencyLimit(slots);
    if (memory_updated != file_updated) {
        LOG_ERROR(
            "Load overhead controllers were updated partially, "
            "memory_updated:{}, file_updated:{}, slots:{}",
            memory_updated, file_updated, slots);
    }
    return memory_updated && file_updated;
}

}  // namespace

LoadAdmissionLease::LoadAdmissionLease(LoadAdmissionLease&& other) noexcept
    : controller_(std::exchange(other.controller_, nullptr)), request_(std::exchange(other.request_, {})) {
}

LoadAdmissionLease&
LoadAdmissionLease::operator=(LoadAdmissionLease&& other) noexcept {
    if (this != &other) {
        Release();
        controller_ = std::exchange(other.controller_, nullptr);
        request_ = std::exchange(other.request_, {});
    }
    return *this;
}

LoadAdmissionLease::~LoadAdmissionLease() {
    Release();
}

void
LoadAdmissionLease::Release() {
    if (controller_ == nullptr) {
        return;
    }
    auto* const controller = std::exchange(controller_, nullptr);
    const auto request = std::exchange(request_, {});
    controller->Release(request);
}

LoadAdmissionController&
LoadAdmissionController::GetInstance() {
    static LoadAdmissionController instance;
    return instance;
}

void
LoadAdmissionController::SetLoadTransientBudgetBytes(const size_t bytes) {
    GetInstance().SetCapacityBytes(bytes);
}

LoadAdmissionController::BatchPtr
LoadAdmissionController::NewBatch() {
    return std::make_shared<Batch>();
}

folly::ShallowCopyRequestContextScopeGuard
LoadAdmissionController::BindBatch(const BatchPtr& batch) {
    return folly::ShallowCopyRequestContextScopeGuard(BatchKey(), std::make_unique<BatchData>(batch));
}

void
LoadAdmissionController::Promote(const BatchPtr& batch, Priority priority) {
    if (!batch) {
        return;
    }
    auto floor = batch->floor.load();
    if (Higher(floor, priority) == floor) {
        return;
    }
    PendingResolution resolution;
    {
        std::lock_guard lock(mu_);
        auto previous = batch->floor.load();
        if (Higher(previous, priority) == previous) {
            return;
        }
        batch->floor.store(priority);
        bool moved = false;
        for (auto& pending : batch->waiting) {
            if (Higher(pending.priority, priority) == pending.priority) {
                continue;
            }
            auto& target = pending_[static_cast<size_t>(priority)];
            // Node transfer preserves sequence, the original wait timestamp and
            // cancellation ownership. No reservation or quota changes here.
            auto node = pending.queue->extract(pending.queue_position);
            pending.queue_position = target.insert(std::move(node));
            pending.queue = &target;
            pending.priority = priority;
            moved = true;
        }
        if (moved) {
            resolution = TakeAdmittedLocked();
        }
    }
    ResolvePending(std::move(resolution));
}

LoadSchedulingPriority
LoadAdmissionController::ResolvePriority(const OpContext* ctx, LoadSchedulingPriority fallback) noexcept {
    return ctx ? ctx->runtime_load_priority.value_or(fallback) : fallback;
}

folly::coro::Future<LoadAdmissionLease>
LoadAdmissionController::AcquireAsync(const LoadAdmissionRequest request, const OpContext* ctx) {
    const auto priority = ResolvePriority(ctx);
    if (ctx == nullptr) {
        return AcquireAsync(request, priority);
    }
    return AcquireAsync(request, priority, ctx->cancellation_token, ctx->sequence_id);
}

folly::coro::Future<LoadAdmissionLease>
LoadAdmissionController::AcquireAsync(const LoadAdmissionRequest request, const LoadSchedulingPriority priority,
                                      const folly::CancellationToken& cancellation_token, uint64_t sequence_id) {
    if (sequence_id == 0) {
        sequence_id = std::numeric_limits<uint64_t>::max();
    }
    auto batch = CurrentBatch();
    auto [promise, future] = folly::coro::makePromiseContract<LoadAdmissionLease>();
    PendingResolution resolution;
    bool admitted = false;
    bool cancelled = false;
    {
        std::lock_guard lock(mu_);
        cancelled = cancellation_token.isCancellationRequested();
        auto effective = batch ? Higher(priority, batch->floor.load()) : priority;
        if (!cancelled && CanAdmitImmediatelyLocked(effective, request, sequence_id)) {
            ReserveLocked(request);
            resolution = TakeAdmittedLocked();
            admitted = true;
        }
    }
    if (cancelled) {
        promise.trySetException(folly::OperationCancelled{});
        return std::move(future);
    }
    if (admitted) {
        promise.trySetValue(LoadAdmissionLease(this, request));
        ResolvePending(std::move(resolution));
        return std::move(future);
    }

    // The returned future has not escaped yet, so only the explicit token
    // can cancel the fast path. Register both sources before queueing below.
    auto pending = std::make_shared<PendingAdmission>();
    pending->promise = std::move(promise);
    pending->request = request;
    PendingQueue prepared{{sequence_id, pending}};

    const auto merged_cancellation_token =
        folly::cancellation_token_merge(cancellation_token, pending->promise.getCancellationToken());
    if (merged_cancellation_token.canBeCancelled()) {
        const std::weak_ptr<PendingAdmission> weak_pending = pending;
        pending->cancellation_callback =
            std::make_unique<folly::CancellationCallback>(merged_cancellation_token, [this, weak_pending]() {
                if (auto admission = weak_pending.lock()) {
                    CancelPending(std::move(admission));
                }
            });
    }

    {
        std::lock_guard lock(mu_);
        if (pending->state != PendingAdmission::State::Cancelled) {
            // Capacity, queue order and cancellation may have changed while
            // the waiter and callback were being prepared outside the lock.
            // A reader may have joined while the callback was being installed.
            auto effective = batch ? Higher(priority, batch->floor.load()) : priority;
            if (CanAdmitImmediatelyLocked(effective, request, sequence_id)) {
                MarkAdmittedLocked(*pending);
                resolution = TakeAdmittedLocked();
                admitted = true;
            } else {
                EnqueuePendingLocked(prepared, effective);
                if (batch && effective != Priority::Urgent) {
                    pending->batch = std::move(batch);
                    pending->batch->waiting.push_back(*pending);
                }
            }
        }
    }

    if (admitted) {
        FulfillAdmission(std::move(pending));
        ResolvePending(std::move(resolution));
    }
    return std::move(future);
}

void
LoadAdmissionController::Acquire(const LoadAdmissionRequest request, const LoadSchedulingPriority priority) {
    const bool admitted = AcquireUntil(request, priority, {});
    AssertInfo(admitted, "Blocking load admission was not admitted");
}

bool
LoadAdmissionController::AcquireUntil(const LoadAdmissionRequest request, const LoadSchedulingPriority priority,
                                      const folly::CancellationToken& cancellation_token) {
    PendingResolution resolution;
    bool admitted = false;
    {
        std::lock_guard lock(mu_);
        if (cancellation_token.isCancellationRequested()) {
            return false;
        }
        if (CanAdmitImmediatelyLocked(priority, request)) {
            ReserveLocked(request);
            resolution = TakeAdmittedLocked();
            admitted = true;
        }
    }

    if (admitted) {
        ResolvePending(std::move(resolution));
        return true;
    }

    auto pending = std::make_shared<PendingAdmission>();
    pending->request = request;
    pending->is_blocking_waiter = true;
    PendingQueue prepared{{std::numeric_limits<uint64_t>::max(), pending}};
    if (cancellation_token.canBeCancelled()) {
        const std::weak_ptr<PendingAdmission> weak_pending = pending;
        pending->cancellation_callback =
            std::make_unique<folly::CancellationCallback>(cancellation_token, [this, weak_pending]() {
                if (auto admission = weak_pending.lock()) {
                    CancelPending(std::move(admission));
                }
            });
    }

    {
        std::lock_guard lock(mu_);
        if (pending->state != PendingAdmission::State::Cancelled) {
            if (CanAdmitImmediatelyLocked(priority, request)) {
                MarkAdmittedLocked(*pending);
                resolution = TakeAdmittedLocked();
                admitted = true;
            } else {
                EnqueuePendingLocked(prepared, priority);
            }
        }
    }

    if (admitted) {
        FulfillAdmission(pending);
        ResolvePending(std::move(resolution));
    }
    // Always pair the terminal-state winner's post with one wait, including
    // cancellation during callback construction and admission before wait.
    pending->ready.wait();
    pending->cancellation_callback.reset();
    // The terminal state is immutable and published by the Baton handoff.
    return pending->state == PendingAdmission::State::Admitted;
}

bool
LoadAdmissionController::TryAcquire(const LoadAdmissionRequest request, const LoadSchedulingPriority priority) {
    PendingResolution resolution;
    {
        std::lock_guard lock(mu_);
        if (!CanAdmitImmediatelyLocked(priority, request)) {
            return false;
        }
        ReserveLocked(request);
        resolution = TakeAdmittedLocked();
    }
    ResolvePending(std::move(resolution));
    return true;
}

void
LoadAdmissionController::Release(const LoadAdmissionRequest request) {
    PendingResolution resolution;
    bool refresh_slot_policy;
    {
        std::lock_guard lock(mu_);
        AssertInfo(request.transient_bytes <= inflight_bytes_ && request.slots <= inflight_slots_,
                   "Load admission over-release: release ({}, {}), inflight ({}, {})", request.transient_bytes,
                   request.slots, inflight_bytes_, inflight_slots_);
        inflight_bytes_ -= request.transient_bytes;
        inflight_slots_ -= request.slots;
        resolution = TakeAdmittedLocked();
        refresh_slot_policy = slot_policy_update_pending_ && inflight_slots_ <= capacity_slots_;
    }
    if (refresh_slot_policy) {
        RefreshSlotPolicy();
    }
    ResolvePending(std::move(resolution));
}

size_t
LoadAdmissionController::CapacityBytes() const {
    std::lock_guard lock(mu_);
    return CapacityBytesLocked();
}

void
LoadAdmissionController::SetCapacityBytes(const size_t bytes) {
    PendingResolution resolution;
    {
        std::lock_guard update_lock(capacity_update_mutex_);
        const auto old_capacity = CapacityBytes();
        const bool expanding = old_capacity != 0 && (bytes == 0 || bytes > old_capacity);
        auto& overhead_controller = LoadMemoryOverheadController::GetInstance();
        if (use_admission_limits_for_overhead_ && expanding && !overhead_controller.UpdateBudgetBytes(bytes)) {
            return;
        }
        {
            std::lock_guard lock(mu_);
            capacity_bytes_ = bytes;
            resolution = TakeAdmittedLocked();
        }
        if (use_admission_limits_for_overhead_ && !expanding) {
            // Byte-budget changes are rare, so publish reductions while admitted bytes drain.
            overhead_controller.UpdateBudgetBytes(bytes);
        }
    }
    ResolvePending(std::move(resolution));
}

size_t
LoadAdmissionController::CapacitySlots() const {
    std::lock_guard lock(mu_);
    return capacity_slots_;
}

void
LoadAdmissionController::SetCapacitySlots(const size_t slots) {
    PendingResolution resolution;
    {
        std::lock_guard update_lock(capacity_update_mutex_);
        const auto old_capacity = CapacitySlots();
        const bool expanding = old_capacity != 0 && (slots == 0 || slots > old_capacity);
        size_t effective_slots;
        {
            std::lock_guard lock(mu_);
            effective_slots = slots == 0 ? 0 : std::max(slots, inflight_slots_);
        }
        if (use_admission_limits_for_overhead_ && expanding && !UpdateLoadOverheadControllers(effective_slots)) {
            return;
        }
        {
            std::lock_guard lock(mu_);
            capacity_slots_ = slots;
            // For a reduction from unlimited admission, sample inflight only
            // after restricting new work under the same lock.
            if (!expanding) {
                effective_slots = slots == 0 ? 0 : std::max(slots, inflight_slots_);
            }
            slot_policy_update_pending_ = use_admission_limits_for_overhead_ && effective_slots > slots;
            resolution = TakeAdmittedLocked();
        }
        if (use_admission_limits_for_overhead_ && !expanding && !UpdateLoadOverheadControllers(effective_slots)) {
            std::lock_guard lock(mu_);
            slot_policy_update_pending_ = true;
        }
    }
    // Work may have drained between the snapshot and policy publication.
    RefreshSlotPolicy();
    ResolvePending(std::move(resolution));
}

void
LoadAdmissionController::RefreshSlotPolicy() noexcept try {
    std::lock_guard update_lock(capacity_update_mutex_);
    size_t slots;
    {
        std::lock_guard lock(mu_);
        if (!slot_policy_update_pending_ || inflight_slots_ > capacity_slots_) {
            return;
        }
        slots = capacity_slots_;
    }
#ifdef ENABLE_SYNCPOINT
    bool fail_refresh = false;
    TEST_SYNC_POINT_CALLBACK("LoadAdmissionController::RefreshSlotPolicy", &fail_refresh);
    if (fail_refresh) {
        ThrowInfo(ErrorCode::UnexpectedError, "Injected slot policy refresh failure");
    }
#endif
    if (UpdateLoadOverheadControllers(slots)) {
        std::lock_guard lock(mu_);
        slot_policy_update_pending_ = false;
    }
} catch (const std::exception& error) {
    RAW_LOG(ERROR, "Failed to refresh load overhead slot policy: %s", error.what());
} catch (...) {
    RAW_LOG(ERROR, "Failed to refresh load overhead slot policy: unknown exception");
}

bool
LoadAdmissionController::ConfigureOverhead(bool use_admission_limits, size_t executor_slots) {
    std::lock_guard update_lock(capacity_update_mutex_);
    const auto slots = use_admission_limits ? CapacitySlots() : executor_slots;
    const auto bytes = use_admission_limits ? CapacityBytes() : 0;
    if (!ConfigureOverheadGroups(slots, bytes)) {
        return false;
    }
    use_admission_limits_for_overhead_ = use_admission_limits;
    std::lock_guard lock(mu_);
    slot_policy_update_pending_ = false;
    return true;
}

void
LoadAdmissionController::SetSchedulingWeights(std::array<size_t, 3> weights) {
    const auto [urgent, high, low] = weights;
    std::lock_guard lock(mu_);
    weights_ = urgent != 0 && high != 0 && low != 0 ? std::array{high, low, urgent} : kDefaultWeights;
    next_priority_ = LoadSchedulingPriority::Urgent;
    remaining_ = weights_.back();
}

void
LoadAdmissionController::NotifyCapacityUpdated() {
    PendingResolution resolution;
    {
        std::lock_guard lock(mu_);
        resolution = TakeAdmittedLocked();
    }
    ResolvePending(std::move(resolution));
}

void
LoadAdmissionController::UpdateMetrics() const {
    struct Snapshot {
        size_t reserved_bytes;
        size_t capacity_bytes;
        size_t reserved_slots;
        size_t capacity_slots;
        size_t high_pending;
        size_t low_pending;
        size_t urgent_pending;
        double high_oldest_wait;
        double low_oldest_wait;
        double urgent_oldest_wait;
    } snapshot;
    {
        std::lock_guard lock(mu_);
        const auto now = Clock::now();
        const auto oldest_wait = [now](const PendingQueue& queue) {
            auto oldest = now;
            for (const auto& [sequence, pending] : queue) {
                oldest = std::min(oldest, pending->queued_at);
            }
            return std::chrono::duration<double>(now - oldest).count();
        };
        const auto& [high, low, urgent] = pending_;
        snapshot = {inflight_bytes_, capacity_bytes_, inflight_slots_,   capacity_slots_,  high.size(),
                    low.size(),      urgent.size(),   oldest_wait(high), oldest_wait(low), oldest_wait(urgent)};
    }
    using namespace monitor;
    internal_load_admission_reserved_bytes.Set(snapshot.reserved_bytes);
    internal_load_admission_capacity_bytes.Set(snapshot.capacity_bytes);
    internal_load_admission_reserved_slots.Set(snapshot.reserved_slots);
    internal_load_admission_capacity_slots.Set(snapshot.capacity_slots);
    internal_load_admission_pending_requests_high.Set(snapshot.high_pending);
    internal_load_admission_pending_requests_low.Set(snapshot.low_pending);
    internal_load_admission_pending_requests_urgent.Set(snapshot.urgent_pending);
    internal_load_admission_oldest_wait_seconds_high.Set(snapshot.high_oldest_wait);
    internal_load_admission_oldest_wait_seconds_low.Set(snapshot.low_oldest_wait);
    internal_load_admission_oldest_wait_seconds_urgent.Set(snapshot.urgent_oldest_wait);
}

size_t
LoadAdmissionController::CapacityBytesLocked() const {
    return capacity_bytes_;
}

bool
LoadAdmissionController::CanAcquireCapacityLocked(const LoadAdmissionRequest request) const {
    if (capacity_slots_ != 0 &&
        (inflight_slots_ > capacity_slots_ || request.slots > capacity_slots_ - inflight_slots_)) {
        return false;
    }
    const auto bytes = request.transient_bytes;
    const auto capacity_bytes = CapacityBytesLocked();
    if (capacity_bytes == 0) {
        return true;
    }
    if (bytes > capacity_bytes) {
        return inflight_bytes_ == 0;
    }
    return inflight_bytes_ <= capacity_bytes && bytes <= capacity_bytes - inflight_bytes_;
}

bool
LoadAdmissionController::ResetRoundIfIdleLocked() {
    if (pending_[0].empty() && pending_[1].empty() && pending_[2].empty()) {
        next_priority_ = LoadSchedulingPriority::Urgent;
        remaining_ = weights_.back();
        return true;
    }
    return false;
}

size_t
LoadAdmissionController::SelectPriorityLocked(size_t candidate) {
    auto index = static_cast<size_t>(next_priority_);
    for (size_t i = 0; i < pending_.size() + 1; ++i) {
        if (remaining_ != 0 && (!pending_[index].empty() || index == candidate)) {
            return index;
        }
        index = (index + 1) % pending_.size();
        next_priority_ = static_cast<LoadSchedulingPriority>(index);
        remaining_ = weights_[index];
    }
    return pending_.size();
}

bool
LoadAdmissionController::CanAdmitImmediatelyLocked(const LoadSchedulingPriority priority,
                                                   const LoadAdmissionRequest request, const uint64_t sequence_id) {
    if (!CanAcquireCapacityLocked(request)) {
        return false;
    }
    if (ResetRoundIfIdleLocked()) {
        return true;
    }
    const auto index = static_cast<size_t>(priority);
    auto& queue = pending_[index];
    if (SelectPriorityLocked(index) != index || (!queue.empty() && queue.begin()->first <= sequence_id)) {
        return false;
    }
    --remaining_;
    return true;
}

void
LoadAdmissionController::EnqueuePendingLocked(PendingQueue& prepared, const LoadSchedulingPriority priority) {
    auto& queue = pending_[static_cast<size_t>(priority)];
    const auto position = prepared.begin();
    const auto pending = position->second;
    pending->queued_at = Clock::now();
    pending->priority = priority;
    const auto inserted = queue.insert(prepared.extract(position));
    pending->queue = &queue;
    pending->queue_position = inserted;
}

void
LoadAdmissionController::ReserveLocked(const LoadAdmissionRequest request) noexcept {
    inflight_bytes_ += request.transient_bytes;
    inflight_slots_ += request.slots;
}

void
LoadAdmissionController::MarkAdmittedLocked(PendingAdmission& pending) {
    pending.state = PendingAdmission::State::Admitted;
    ReserveLocked(pending.request);
}

LoadAdmissionController::PendingResolution
LoadAdmissionController::TakeAdmittedLocked() {
    PendingResolution resolution;
    // Cancellation may have removed the last waiter partway through a round.
    if (ResetRoundIfIdleLocked()) {
        return resolution;
    }

    while (true) {
        const auto priority = SelectPriorityLocked();
        if (priority == pending_.size()) {
            ResetRoundIfIdleLocked();
            break;
        }
        auto& queue = pending_[priority];
        auto& pending = *queue.begin()->second;
        // Keep the selected class's turn without spending quota. An earlier
        // sequence in this class can still use the turn.
        if (!CanAcquireCapacityLocked(pending.request)) {
            break;
        }
        --remaining_;
        if (pending.batch) {
            pending.batch->waiting.erase(pending.batch->waiting.iterator_to(pending));
        }
        pending.queue = nullptr;
        MarkAdmittedLocked(pending);
        auto node = queue.extract(queue.begin());
        node.key() = resolution.admitted.size();
        resolution.admitted.insert(resolution.admitted.end(), std::move(node));
    }
    if (!resolution.admitted.empty()) {
        // Timestamp the batch decision under mu_, excluding notification and
        // coroutine resumption. Empty releases do not read the clock.
        resolution.admitted_at = Clock::now();
    }
    return resolution;
}

void
LoadAdmissionController::FulfillAdmission(std::shared_ptr<PendingAdmission> pending) {
    if (pending->is_blocking_waiter) {
        // AcquireUntil owns and clears the callback after its wait completes.
        pending->ready.post();
        return;
    }
    pending->cancellation_callback.reset();
    auto lease = LoadAdmissionLease(this, pending->request);
    pending->promise.trySetValue(std::move(lease));
}

void
LoadAdmissionController::ResolvePending(PendingResolution resolution) {
    for (auto& [sequence, pending] : resolution.admitted) {
        ObserveQueueWait(*pending, resolution.admitted_at);
        FulfillAdmission(std::move(pending));
    }
}

void
LoadAdmissionController::ObserveQueueWait(const PendingAdmission& pending, const Clock::time_point finished_at) {
    using namespace monitor;
    const bool high = pending.priority == LoadSchedulingPriority::High;
    const bool admitted = pending.state == PendingAdmission::State::Admitted;
    auto& histogram = pending.priority == LoadSchedulingPriority::Urgent
                          ? (admitted ? internal_load_admission_queue_wait_seconds_urgent_admitted
                                      : internal_load_admission_queue_wait_seconds_urgent_cancelled)
                      : high ? (admitted ? internal_load_admission_queue_wait_seconds_high_admitted
                                         : internal_load_admission_queue_wait_seconds_high_cancelled)
                             : (admitted ? internal_load_admission_queue_wait_seconds_low_admitted
                                         : internal_load_admission_queue_wait_seconds_low_cancelled);
    histogram.Observe(std::chrono::duration<double>(finished_at - pending.queued_at).count());
}

void
LoadAdmissionController::CancelPending(std::shared_ptr<PendingAdmission> pending) {
    PendingResolution resolution;
    PendingQueue removed;
    Clock::time_point cancelled_at{};
    bool cancelled = false;
    {
        std::lock_guard lock(mu_);
        if (pending->state == PendingAdmission::State::Pending) {
            pending->state = PendingAdmission::State::Cancelled;
            if (pending->queue != nullptr) {
                cancelled_at = Clock::now();
                removed.insert(pending->queue->extract(pending->queue_position));
                if (pending->batch) {
                    pending->batch->waiting.erase(pending->batch->waiting.iterator_to(*pending));
                }
                pending->queue = nullptr;
            }
            cancelled = true;
            resolution = TakeAdmittedLocked();
        }
    }
    if (cancelled) {
        // Cancellation before enqueue is not a queue-wait sample.
        if (!removed.empty()) {
            ObserveQueueWait(*pending, cancelled_at);
        }
        if (pending->is_blocking_waiter) {
            pending->ready.post();
        } else {
            pending->promise.trySetException(folly::OperationCancelled{});
        }
        ResolvePending(std::move(resolution));
    }
}

}  // namespace milvus::cachinglayer
