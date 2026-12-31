// Copyright (C) 2019-2020 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under the License
#include "cachinglayer/lrucache/ListNode.h"

#include <fmt/format.h>
#include <folly/ExceptionWrapper.h>
#include <folly/ScopeGuard.h>
#include <folly/futures/Future.h>
#include <folly/futures/SharedPromise.h>

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>

#include "cachinglayer/Utils.h"
#include "cachinglayer/lrucache/DList.h"
#include "common/EasyAssert.h"
#include "log/Log.h"

namespace milvus::cachinglayer::internal {

const folly::RequestToken LoadingUnit::key_("milvus.common.load_promotion");

ListNode::NodePin::NodePin(ListNode* node) : node_(node) {
    // The node increments pin_count_ before constructing a pin.
}

ListNode::NodePin::~NodePin() {
    if (node_) {
        node_->unpin();
    }
}

ListNode::NodePin::NodePin(NodePin&& other) noexcept : NodePin(nullptr) {
    std::swap(node_, other.node_);
}

ListNode::NodePin&
ListNode::NodePin::operator=(NodePin&& other) noexcept {
    std::swap(node_, other.node_);
    return *this;
}

ListNode::ListNode(DList* dlist, bool evictable)
    : last_touch_(dlist ? (std::chrono::steady_clock::now() - 2 * dlist->eviction_config().cache_touch_window)
                        : std::chrono::steady_clock::now()),
      dlist_(dlist),
      evictable_(evictable) {
}

ListNode::~ListNode() {
    // mark_unload() should be called in child class's destructor, e.g. CacheCell::~CacheCell()
}

bool
ListNode::manual_evict() {
    // Resident readers may bypass pinning and retain borrowed cell pointers.
    if (!evictable_) {
        return false;
    }
    std::unique_lock<std::shared_mutex> lock(mtx_);
    switch (state_) {
        case State::CACHED:
        case State::LOADED: {
            if (pin_count_.load() > 0) {
                LOG_ERROR(
                    "[MCL] manual_evict() called on a LOADED and pinned cell "
                    "{}, "
                    "aborting eviction.",
                    key());
                return false;
            }
            if (!try_release()) {
                return false;
            }
            if (state_ == State::CACHED) {
                dlist_->removeItem(this, loaded_size_);
            }
            auto saved_loaded_size = loaded_size_;
            unload();
            lock.unlock();
            dlist_->RefundLoadedResource(saved_loaded_size);
            return true;
        }
        case State::LOADING: {
            LOG_ERROR("[MCL] manual_evict() called on a {} cell {}", state_to_string(state_), key());
            return false;
        }
        default: {
            return false;
        }
    }
}

const ResourceUsage&
ListNode::loaded_size() const {
    return loaded_size_;
}

bool
ListNode::is_loaded_or_cached() const {
    std::shared_lock<std::shared_mutex> lock(mtx_);
    return state_ == State::LOADED || state_ == State::CACHED;
}

std::pair<bool, std::variant<ListNode::NodePin, folly::SemiFuture<ListNode::NodePin>>>
ListNode::pin() {
    LoadingUnit load(nullptr);
    return pin(load);
}

std::pair<bool, std::variant<ListNode::NodePin, folly::SemiFuture<ListNode::NodePin>>>
ListNode::pin(LoadingUnit& load) {
    // Promotion may resume a waiter inline. Never signal under the node lock.
    std::shared_ptr<LoadPromotion> promotion;
    auto promote = folly::makeGuard([&] {
        if (promotion) {
            promotion->Promote();
        }
    });
    // must be called with lock acquired, and state must not be NOT_LOADED.
    auto read_op = [&]() -> std::pair<bool, std::variant<NodePin, folly::SemiFuture<NodePin>>> {
        switch (state_) {
            case State::CACHED:
            case State::LOADED: {
                const auto old_pin_count = pin_count_.fetch_add(1);
                if (state_ == State::CACHED && old_pin_count == 0) {
                    dlist_->freezeItem(this, loaded_size_);
                }
                return std::make_pair(false, NodePin(this));
            }
            case State::LOADING: {
                // Pin now to avoid taking the lock again in deferValue.
                pin_count_.fetch_add(1);
                if (load.urgent() && load_promise_->promotion && !load_promise_->promotion->urgent()) {
                    promotion = load_promise_->promotion;
                }
                auto p = NodePin(this);
                return std::make_pair(false, load_promise_->result.getSemiFuture().deferValue(
                                                 [p = std::move(p)](auto&&) mutable { return std::move(p); }));
            }
            default:
                ThrowInfo(ErrorCode::UnexpectedError, "Programming error: read_op called on a {} cell",
                          state_to_string(state_));
        }
    };

    {
        std::shared_lock<std::shared_mutex> lock(mtx_);
        if (state_ != State::NOT_LOADED) {
            return read_op();
        }
    }

    std::unique_lock<std::shared_mutex> lock(mtx_);
    if (state_ != State::NOT_LOADED) {
        return read_op();
    }

    // need to load. state_ == State::NOT_LOADED
    load_promise_ = std::make_unique<LoadingPromise>(load);
    state_ = State::LOADING;

    // pin the cell now so that we can avoid taking the lock again in deferValue.
    pin_count_.fetch_add(1);
    auto p = NodePin(this);
    return std::make_pair(true, load_promise_->result.getSemiFuture().deferValue(
                                    [p = std::move(p)](auto&&) mutable { return std::move(p); }));
}

void
ListNode::set_error(folly::exception_wrapper error) {
    std::unique_ptr<LoadingPromise> promise;
    {
        std::unique_lock<std::shared_mutex> lock(mtx_);
        switch (state_) {
            case State::LOADING: {
                state_ = State::NOT_LOADED;
                if (load_promise_) {
                    promise = std::move(load_promise_);
                }
                break;
            }
            case State::CACHED:
            case State::LOADED: {
                // A batch can fail after publishing some of its cells.
                return;
            }
            default:
                ThrowInfo(ErrorCode::UnexpectedError, "Programming error: set_error() called on a {} cell",
                          state_to_string(state_));
        }
    }
    // Notify waiting threads about the error
    // setException may call continuation of bound futures inline, and those continuation may also need to acquire the
    // lock, which may cause deadlock. So we release the lock before calling setException.
    if (promise) {
        promise->result.setException(std::move(error));
    }
}

std::string
ListNode::state_to_string(State state) {
    switch (state) {
        case State::NOT_LOADED:
            return "NOT_LOADED";
        case State::LOADING:
            return "LOADING";
        case State::LOADED:
            return "LOADED";
        case State::CACHED:
            return "CACHED";
    }
    throw std::invalid_argument("Invalid state");
}

void
ListNode::unpin() {
    bool made_evictable = false;
    {
        std::unique_lock<std::shared_mutex> lock(mtx_);
        if (pin_count_.fetch_sub(1) == 1 && evictable_ && (state_ == State::LOADED || state_ == State::CACHED)) {
            touch_to_dlist();
            made_evictable = true;
        }
    }
    if (made_evictable) {
        notify_waiting_requests();
    }
}

void
ListNode::notify_waiting_requests() {
    dlist_->notifyWaitingRequests();
}

// ListNode::touch_to_dlist() should only be called when evictable_ is true
void
ListNode::touch_to_dlist() {
    dlist_->touchItem(this, false, loaded_size_);
    state_ = State::CACHED;
}

void
ListNode::unload() {
    switch (state_) {
        case State::CACHED:
        case State::LOADED: {
            // data cleanup should be handled in child class's unload() method, e.g. CacheCell::unload()
            state_ = State::NOT_LOADED;
            break;
        }
        // dlist_ should not call unload() while a node is loading or not_loaded, something must be wrong
        default: {
            ThrowInfo(ErrorCode::UnexpectedError, "[MCL] ListNode unloaded in unexpected state: {}",
                      state_to_string(state_));
        }
    }
}

// mark_unload() should only be called in child class's destructor, e.g. CacheCell::~CacheCell()
void
ListNode::mark_unload(std::function<void()> cb) {
    std::unique_lock<std::shared_mutex> lock(mtx_);
    switch (state_) {
        case State::CACHED: {
            dlist_->removeItem(this, loaded_size_);
            // fall through
        }
        case State::LOADED: {
            cb();
            state_ = State::NOT_LOADED;
            break;
        }
        case State::LOADING: {
            // NOTE:
            // The LOADING state occurs during pin() and set_cell(), while LoadingResource +/- is handled in RunLoad().
            // We believe RunLoad() will handle all situations, including exceptions, so there's no need to handle
            // LoadingResource here.
            // If that edge case actually occurs, it shouldn't be the fault of ~ListNode() - the system must have bugs.
            LOG_ERROR("[MCL] ListNode destroyed while loading");
            if (load_promise_) {
                // NOTE: it should not happen, but if it does, we should not make the program deadlock.
                auto promise = std::move(load_promise_);
                lock.unlock();
                // Wrap a typed SegcoreError (internal invariant, not a
                // cancellation): a bare runtime_error rethrown from this
                // promise cannot be recognized at the cgo boundary.
                promise->result.setException(folly::exception_wrapper(milvus::SegcoreError(
                    milvus::ErrorCode::UnexpectedError, "ListNode destroyed while loading, this should not happen")));
            }
            break;
        }
        default:;  // do nothing
    }
}

}  // namespace milvus::cachinglayer::internal
