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

#include <array>
#include <cstdint>
#include <memory>
#include <utility>

#include "common/LoadSchedulingPriority.h"
#include "folly/Executor.h"
#include "folly/executors/CPUThreadPoolExecutor.h"

namespace milvus::cachinglayer {

// Startup-only selection for subsequently created pools; existing pools never change.
// Configure before creating load pools. Admission scheduling is unaffected.
void
SetLoadSequenceQueueEnabled(bool enabled);

// An independent pool using the startup-selected queue. The caller owns its
// worker factory, sizing, metrics and lifetime.
[[nodiscard]] std::unique_ptr<folly::CPUThreadPoolExecutor>
MakeLoadPriorityExecutor(std::pair<size_t, size_t> threads, std::shared_ptr<folly::ThreadFactory> thread_factory,
                         uint8_t default_num_priorities = 2);

// Requires an executor returned by MakeLoadPriorityExecutor and positive weights
// in Urgent, High, Low order. Folly's default queues ignore weights.
void
SetLoadPriorityExecutorWeights(folly::CPUThreadPoolExecutor& executor, std::array<size_t, 3> weights);

// Updates existing default-pool weights and the defaults for newly created pools.
// Weights are task counts in Urgent, High, Low order. A zero restores 32:8:1.
void
SetLoadExecutorWeights(std::array<size_t, 3> weights);

// Reads the sequence on a bound executor. An unbound executor returns zero.
[[nodiscard]] uint64_t
GetLoadSequence(const folly::Executor* executor) noexcept;

// Preserves a bound Urgent priority; otherwise uses the supplied fallback.
[[nodiscard]] LoadSchedulingPriority
ResolveLoadSchedulingPriority(const folly::Executor* executor, LoadSchedulingPriority fallback) noexcept;

// Binds priority and sequence to submissions and coroutine resumptions. An empty
// executor uses the process-wide pool. Sequence zero preserves an existing
// binding; otherwise unspecified loads follow numbered loads within a priority.
[[nodiscard]] folly::Executor::KeepAlive<>
ResolveLoadExecutor(folly::Executor::KeepAlive<> executor, LoadSchedulingPriority priority, uint64_t sequence_id = 0);

// Sets a positive worker limit without eagerly creating the pool. Resizes the
// existing pool in place; call from a configuration thread, since shrink can wait.
void
SetAsyncLoadThreadPoolSize(int threads);

// Returns the configured worker limit, including before first use. The initial
// limit is one worker until the host configures the pool.
[[nodiscard]] int
GetAsyncLoadThreadPoolSize();

}  // namespace milvus::cachinglayer
