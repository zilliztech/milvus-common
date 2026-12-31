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

#include <memory>

#include "common/OpContext.h"

namespace milvus::cachinglayer::internal {

// One signal per claimed batch. Folly provides race-safe one-shot subscription,
// including late subscribers. This signal is never merged with load cancellation.
class LoadingUnit {
 public:
    explicit LoadingUnit(const OpContext* ctx)
        : urgent_(ctx && ctx->runtime_load_priority == LoadSchedulingPriority::Urgent) {
    }

    bool
    urgent() const {
        return urgent_;
    }

    // Only the first miss allocates state. Resident hits do not need a signal.
    folly::CancellationSource
    Claim() {
        if (!promotion_.canBeCancelled()) {
            promotion_ = folly::CancellationSource();
            if (urgent_) {
                promotion_.requestCancellation();
            }
        }
        return promotion_;
    }

    // A nested load gets its own signal even when it shares the parent's sequence.
    folly::ShallowCopyRequestContextScopeGuard
    Bind() const {
        return {key_, std::make_unique<PromotionData>(promotion_.getToken())};
    }

    static folly::CancellationToken
    CurrentPromotion() {
        const auto* ctx = folly::RequestContext::try_get();
        const auto* data = ctx ? dynamic_cast<const PromotionData*>(ctx->getContextData(key_)) : nullptr;
        return data ? data->value() : folly::CancellationToken{};
    }

 private:
    using PromotionData = folly::ImmutableRequestData<folly::CancellationToken>;
    static const folly::RequestToken key_;

    const bool urgent_;
    folly::CancellationSource promotion_ = folly::CancellationSource::invalid();
};

}  // namespace milvus::cachinglayer::internal
