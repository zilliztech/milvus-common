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

#include "LoadPressure.h"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <string_view>

namespace milvus::cachinglayer::internal {
namespace {
#ifdef __linux__
bool
ParseCount(std::string_view value, uint64_t& count) {
    const auto end = value.data() + value.size();
    const auto [ptr, error] = std::from_chars(value.data(), end, count);
    return error == std::errc{} && ptr == end;
}

bool
ReadPSI(const std::string& path, uint64_t& some, uint64_t* full = nullptr) {
    std::ifstream file(path);
    bool have_some = false;
    for (std::string line; std::getline(file, line);) {
        constexpr std::string_view prefix = " total=";
        const auto pos = line.find(prefix);
        if (pos == std::string::npos) {
            return false;
        }
        const auto value = std::string_view(line).substr(pos + prefix.size());
        if (line.starts_with("some ")) {
            have_some = ParseCount(value, some);
            if (!full) {
                return have_some;
            }
        } else if (full && line.starts_with("full ")) {
            return have_some && ParseCount(value, *full);
        }
    }
    return false;
}

bool
ReadCPUStat(PressureCounters& counters) {
    std::ifstream file(counters.group + "/cpu.stat");
    bool usage = false, periods = false, throttled = false, duration = false;
    for (std::string line; std::getline(file, line);) {
        const auto split = line.find(' ');
        if (split == std::string::npos) {
            return false;
        }
        const auto key = std::string_view(line).substr(0, split);
        const auto value = std::string_view(line).substr(split + 1);
        uint64_t count;
        if (!ParseCount(value, count)) {
            return false;
        }
        if (key == "usage_usec") {
            usage = true;
        } else if (key == "nr_periods") {
            periods = true;
            counters.periods = count;
        } else if (key == "nr_throttled") {
            throttled = true;
            counters.throttled = count;
        } else if (key == "throttled_usec") {
            duration = true;
            counters.throttled_us = count;
        }
    }
    // With no CPU controller, the kernel omits all three bandwidth counters.
    return file.eof() && usage && periods == throttled && periods == duration;
}
#endif
}  // namespace

std::optional<PressureCounters>
ReadPressureCounters() {
#ifdef __linux__
    const char* root = "/sys/fs/cgroup";
    const char* membership = "/proc/self/cgroup";
#ifdef MCL_ENABLE_TEST_CGROUP_OVERRIDE
    if (const auto* path = std::getenv("MCL_CGROUP_ROOT")) {
        root = path;
    }
    if (const auto* path = std::getenv("MCL_PROC_CGROUP")) {
        membership = path;
    }
#endif
    std::ifstream groups(membership);
    for (std::string line; std::getline(groups, line);) {
        if (!line.starts_with("0::/")) {
            continue;
        }
        PressureCounters result;
        result.group = root + line.substr(3);
        if (result.group.find("/../") == std::string::npos && !result.group.ends_with("/..") &&
            ReadPSI(result.group + "/cpu.pressure", result.cpu_some) &&
            ReadPSI(result.group + "/memory.pressure", result.memory_some, &result.memory_full) &&
            ReadPSI(result.group + "/io.pressure", result.io_some) && ReadCPUStat(result)) {
            return result;
        }
        break;
    }
#endif
    return std::nullopt;
}

std::optional<LoadPressure>
MeasurePressure(const PressureCounters& before, const PressureCounters& after, std::chrono::microseconds elapsed) {
    using namespace std::chrono_literals;
    if (before.group != after.group || elapsed < 500ms || elapsed > 1500ms || after.cpu_some < before.cpu_some ||
        after.io_some < before.io_some || after.memory_some < before.memory_some ||
        after.memory_full < before.memory_full || after.periods < before.periods ||
        after.throttled < before.throttled || after.throttled_us < before.throttled_us) {
        return std::nullopt;
    }
    const double us = elapsed.count();
    const double periods = after.periods - before.periods;
    return LoadPressure{(after.cpu_some - before.cpu_some) / us,
                        (after.memory_some - before.memory_some) / us,
                        (after.memory_full - before.memory_full) / us,
                        (after.io_some - before.io_some) / us,
                        periods > 0 ? (after.throttled - before.throttled) / periods : 0.0,
                        (after.throttled_us - before.throttled_us) / us};
}

void
PacingWindow::Update(size_t& target, size_t capacity, size_t floor, bool busy, bool healthy, bool demand) {
    if (capacity <= floor) {
        *this = {};
        return;
    }
    if (cooldown_ > 0) {
        --cooldown_;
    }
    busy_ = busy ? busy_ + 1 : 0;
    healthy_ = healthy ? healthy_ + 1 : 0;
    demand_ = healthy && (demand_ || demand);
    if (busy_ >= 2 && cooldown_ == 0) {
        target = std::max(floor, target / 4 * 3 + target % 4 * 3 / 4);
        cooldown_ = 3;
        busy_ = 0;
    }
    if (healthy_ >= 5) {
        if (demand_) {
            target += std::min(capacity - target, std::max(size_t{1}, capacity / 16));
        }
        healthy_ = 0;
        demand_ = false;
    }
}

}  // namespace milvus::cachinglayer::internal
