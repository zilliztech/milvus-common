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

#include <folly/ExceptionWrapper.h>
#include <folly/futures/Future.h>
#include <folly/futures/SharedPromise.h>

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <variant>

#include "cachinglayer/LoadingUnit.h"
#include "cachinglayer/Utils.h"
#include "common/EasyAssert.h"

namespace milvus::cachinglayer::internal {

class DList;

// ListNode is not movable/copyable.
class ListNode {
 public:
    // RAII class to unpin the node.
    class NodePin {
     public:
        // NodePin is movable but not copyable.
        NodePin(NodePin&&) noexcept;
        NodePin&
        operator=(NodePin&&) noexcept;
        NodePin(const NodePin&) = delete;
        NodePin&
        operator=(const NodePin&) = delete;
        ~NodePin();

     private:
        explicit NodePin(ListNode* node);
        friend class ListNode;
        ListNode* node_;
    };
    ListNode() = default;
    ListNode(DList* dlist, bool evictable);
    virtual ~ListNode();

    // ListNode is not movable/copyable because it contains a shared_mutex.
    // ListNode also should not be movable/copyable because that would make
    // all NodePin::node_ dangling pointers.
    ListNode(const ListNode&) = delete;
    ListNode&
    operator=(const ListNode&) = delete;
    ListNode(ListNode&&) = delete;
    ListNode&
    operator=(ListNode&&) = delete;

    // Pin immediately, even while waiting for a load. Only the first caller on an unloaded cell
    // gets true and must complete the shared promise with mark_loaded() or set_error().
    std::pair<bool, std::variant<NodePin, folly::SemiFuture<NodePin>>>
    pin();

    // Borrow one unit across cells claimed together. Standalone pins pass nullptr and skip promotion.
    std::pair<bool, std::variant<NodePin, folly::SemiFuture<NodePin>>>
    pin(LoadingUnit* load);

    const ResourceUsage&
    loaded_size() const;

    [[nodiscard]] bool
    is_loaded_or_cached() const;

    // Manually evicts an evictable, loaded and unpinned cell.
    // Returns true only when the payload is released.
    bool
    manual_evict();

    // State transition diagram:
    // +------------+           +---------+
    // | NOT_LOADED | <-------> | LOADING |
    // +------------+           +---------+
    //      ^   ^                   |
    //      |   |                   v
    //      |   |               +---------+
    //      |   +-------------- | LOADED  |
    //      |                   +---------+
    //      |                        |
    //      |                        v
    //      |                 +---------------------------+
    //      +---------------> | CACHED && pin_count == 0  |
    //                        +---------------------------+
    //                               ^        |
    //                               |        v
    //                        +---------------------------+
    //                        | CACHED && pin_count != 0  |
    //                        +---------------------------+
    // NOT_LOADED: The cell is not loaded.
    // LOADING: The cell is loading.
    // LOADED: The cell is loaded but not cached in the LRU list, typically used when the cell is non-evictable.
    // CACHED: The cell is loaded and cached in the LRU list. `pin_count == 0` means the cell can be evicted.
    enum class State { NOT_LOADED, LOADING, LOADED, CACHED };

 protected:
    // Called with the node locked and unpinned. Failure retains the node and
    // its resource charge; success is immediately followed by unload().
    virtual bool
    try_release() noexcept {
        return true;
    }

    // called by DList during eviction. must be called under the lock of mtx_.
    // Made virtual for mock testing.
    virtual void
    unload();

    virtual std::string
    key() const = 0;

    template <typename Fn>
    void
    mark_loaded(Fn&& cb, bool requesting_thread) {
        std::unique_ptr<LoadingPromise> promise;
        bool made_evictable = false;
        {
            std::unique_lock<std::shared_mutex> lock(mtx_);
            if (requesting_thread) {
                if (state_ == State::LOADED || state_ == State::CACHED) {
                    // Only the owner can transition from LOADING to LOADED, taking load_promise_ under this lock.
                    return;
                }
                if (state_ != State::LOADING) {
                    ThrowInfo(ErrorCode::UnexpectedError,
                              "Programming error: mark_loaded(requesting_thread=true) called on a {} cell",
                              state_to_string(state_));
                }
            } else if (state_ != State::NOT_LOADED) {
                // A claimed cell is already pinned. Charging a bonus could block its owner's reservation forever.
                return;
            }

            cb();
            state_ = State::LOADED;
            if (requesting_thread) {
                promise = std::move(load_promise_);
            } else if (evictable_ && pin_count_ == 0) {
                touch_to_dlist();
                made_evictable = true;
            }
        }
        if (made_evictable) {
            notify_waiting_requests();
        }
        if (promise) {
            promise->result.setValue(folly::Unit());
        }
    }

    void
    mark_unload(std::function<void()> cb);

    void
    set_error(folly::exception_wrapper error);

    State state_{State::NOT_LOADED};

    static std::string
    state_to_string(State state);

    // loaded_size_ must be set to the real size of the cell when the state is transferred to LOADED/CACHED.
    ResourceUsage loaded_size_{};

 private:
    friend class DList;
    friend class NodePin;

    friend class MockListNode;
    friend class DListTest;
    friend class DListTestFriend;
    friend class ListNodeTestFriend;
    friend class ListNodeTest;

    void
    unpin();

    // must be called under the lock of mtx_.
    void
    touch_to_dlist();

    // May run inline continuations; must be called outside mtx_.
    void
    notify_waiting_requests();

    mutable std::shared_mutex mtx_;
    // if a ListNode is in a DList, last_touch_ is the time when the node was lastly pushed
    // to the head of the DList. Thus all ListNodes in a DList are sorted by last_touch_.
    // last_touch_ should only be updated by DList::touchItem, except for the initialization case.
    std::chrono::steady_clock::time_point last_touch_;
    // a nullptr dlist_ means this node is not in any DList, and is not prone to cache management.
    DList* dlist_;
    ListNode* prev_ = nullptr;
    ListNode* next_ = nullptr;
    std::atomic<int> pin_count_{0};

    struct LoadingPromise {
        explicit LoadingPromise(LoadingUnit* load) : promotion(load ? load->Claim() : nullptr) {
        }
        folly::SharedPromise<folly::Unit> result;
        std::shared_ptr<LoadPromotion> promotion;
    };
    std::unique_ptr<LoadingPromise> load_promise_;
    bool evictable_{false};
};

}  // namespace milvus::cachinglayer::internal
