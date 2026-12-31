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

#pragma once

#include <folly/CancellationToken.h>
#include <folly/io/async/Request.h>

#include <atomic>
#include <memory>
#include <utility>

#include "cachinglayer/LoadAdmissionController.h"
#include "common/OpContext.h"

namespace milvus::cachinglayer::internal {

// One admission FIFO per batch. DList subscribes separately so the two queue
// locks are never nested and load cancellation stays independent.
class LoadPromotion {
 public:
    bool
    urgent() const {
        return urgent_.load(std::memory_order_relaxed);
    }

    void
    Promote() {
        LoadAdmissionController::GetInstance().PromotePending(*this);
    }

    folly::CancellationToken
    token() const {
        return signal_.getToken();
    }

 private:
    friend class milvus::cachinglayer::LoadAdmissionController;
    using Admission = LoadAdmissionController::PendingAdmission;
    // Only the controller accesses this list, under its mutex.
    folly::IntrusiveList<Admission, &Admission::batch_hook> waiters_;
    std::atomic<bool> urgent_{false};
    folly::CancellationSource signal_;
};

class LoadingUnit {
 public:
    explicit LoadingUnit(const OpContext* ctx)
        : urgent_(ctx && ctx->runtime_load_priority == LoadSchedulingPriority::Urgent) {
    }

    bool
    urgent() const {
        return urgent_;
    }

    // Only a non-urgent miss needs a signal that later pins can promote.
    std::shared_ptr<LoadPromotion>
    Claim() {
        if (!urgent_ && !promotion_) {
            promotion_ = std::make_shared<LoadPromotion>();
        }
        return promotion_;
    }

    // A nested load gets its own binding even when it shares the parent's sequence.
    folly::ShallowCopyRequestContextScopeGuard
    Bind() const {
        return {key_, std::make_unique<PromotionData>(*this)};
    }

    // Initial urgency is immutable. A later promotion must be checked under each queue lock.
    static std::pair<LoadSchedulingPriority, std::shared_ptr<LoadPromotion>>
    Resolve(LoadSchedulingPriority priority) {
        if (priority == LoadSchedulingPriority::Urgent) {
            return {priority, nullptr};
        }
        const auto* ctx = folly::RequestContext::try_get();
        const auto* data = ctx ? dynamic_cast<const PromotionData*>(ctx->getContextData(key_)) : nullptr;
        if (!data) {
            return {priority, nullptr};
        }
        const auto& load = data->value();
        return {load.urgent_ ? LoadSchedulingPriority::Urgent : priority, load.promotion_};
    }

 private:
    using PromotionData = folly::ImmutableRequestData<LoadingUnit>;
    static const folly::RequestToken key_;

    const bool urgent_;
    std::shared_ptr<LoadPromotion> promotion_;
};

}  // namespace milvus::cachinglayer::internal
