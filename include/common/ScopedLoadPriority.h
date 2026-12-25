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

#include <cstdint>
#include <optional>

namespace milvus {

// Scoped to synchronous calls on this thread. Copy Current() into work
// scheduled on another thread instead of retaining the caller's OpContext.
class ScopedLoadPriority {
 public:
    // milvus-proto common.LoadPriority
    static constexpr int32_t High = 0;
    static constexpr int32_t Low = 1;

    explicit ScopedLoadPriority(std::optional<int32_t> load_priority) noexcept;
    ~ScopedLoadPriority();
    ScopedLoadPriority(const ScopedLoadPriority&) = delete;
    ScopedLoadPriority&
    operator=(const ScopedLoadPriority&) = delete;

    // Defined in the shared library so segcore and Cardinal see the same value.
    [[nodiscard]] static std::optional<int32_t>
    Current() noexcept;

 private:
    std::optional<int32_t> previous_;
};

}  // namespace milvus
