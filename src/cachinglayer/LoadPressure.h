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

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace milvus::cachinglayer::internal {

// Cgroup v2 cumulative microseconds and CFS bandwidth periods for one process group.
struct PressureCounters {
    std::string group;
    uint64_t cpu_some{}, memory_some{}, memory_full{}, io_some{};
    uint64_t periods{}, throttled{}, throttled_us{};
};

struct LoadPressure {
    double cpu_some{}, memory_some{}, memory_full{}, io_some{}, throttled_periods{}, throttled_time{};

    [[nodiscard]] bool
    MemoryBusy() const {
        return memory_some >= 0.05 || memory_full >= 0.01;
    }
    [[nodiscard]] bool
    MemoryIdle() const {
        return memory_some < 0.01 && memory_full < 0.001;
    }
    [[nodiscard]] bool
    SlotsBusy() const {
        return memory_full >= 0.01 || cpu_some >= 0.50 ||
               (cpu_some >= 0.20 && throttled_periods >= 0.20 && throttled_time >= 0.01);
    }
    // Device waits alone cannot distinguish efficient I/O overlap from congestion.
    [[nodiscard]] bool
    SlotsIdle() const {
        return cpu_some < 0.10 && throttled_periods < 0.10 && io_some < 0.20 && MemoryIdle();
    }
};

// Consecutive one-second observations for a single admission dimension.
class PacingWindow {
 public:
    void
    Update(size_t& target, size_t capacity, size_t floor, bool busy, bool healthy, bool demand);

 private:
    unsigned busy_{}, healthy_{}, cooldown_{};
    bool demand_{};
};

std::optional<PressureCounters>
ReadPressureCounters();

std::optional<LoadPressure>
MeasurePressure(const PressureCounters& before, const PressureCounters& after, std::chrono::microseconds elapsed);

}  // namespace milvus::cachinglayer::internal
