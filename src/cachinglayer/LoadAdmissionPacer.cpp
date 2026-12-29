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

#include <folly/executors/FunctionScheduler.h>

#include <utility>

#include "LoadPressure.h"
#include "cachinglayer/LoadAdmissionController.h"
#include "cachinglayer/LoadAdmissionMetrics.h"

namespace milvus::cachinglayer {
namespace {
using namespace std::chrono_literals;

void
ReportPressure(const std::optional<internal::LoadPressure>& sample) {
    const auto p = sample.value_or(internal::LoadPressure{});
    monitor::internal_load_admission_pacing_sample_valid.Set(sample.has_value());
    monitor::internal_load_admission_cpu_stall_ratio.Set(p.cpu_some);
    monitor::internal_load_admission_memory_stall_ratio.Set(p.memory_some);
    monitor::internal_load_admission_memory_full_ratio.Set(p.memory_full);
    monitor::internal_load_admission_io_stall_ratio.Set(p.io_some);
    monitor::internal_load_admission_throttled_period_ratio.Set(p.throttled_periods);
    monitor::internal_load_admission_throttled_seconds_per_second.Set(p.throttled_time);
}
}  // namespace

// Only the sampler reads cgroup files. The controller's mutex protects
// admission targets, so capacity changes and permits see one consistent pair.
class LoadAdmissionController::Pacer {
 public:
    explicit Pacer(LoadAdmissionController& controller) : controller_(controller) {
        scheduler_.setThreadName("SEGC_PACER");
        scheduler_.addFunction([this] { Tick(); }, 1s, "load-pressure");
    }

    void
    Configure(LoadPacingMode mode) {
        bool wake;
        {
            std::lock_guard guard(config_mu_);
            const auto previous = controller_.pacing_mode_;
            if (mode == previous) {
                return;
            }
            // Join outside the admission lock. A tick can wake load continuations.
            if (mode == LoadPacingMode::Disabled) {
                scheduler_.shutdown();
                previous_.reset();
                ReportPressure(std::nullopt);
            }
            std::lock_guard lock(controller_.mu_);
            if (previous == LoadPacingMode::Disabled) {
                // Publish the new mode only if the sampler starts successfully.
                scheduler_.start();
            }
            ResetLocked();
            controller_.pacing_mode_ = mode;
            wake = previous == LoadPacingMode::Enforce;
        }
        if (wake) {
            controller_.NotifyCapacityUpdated();
        }
    }

 private:
    void
    ResetLocked() {
        bytes_ = slots_ = {};
        controller_.target_ = {controller_.capacity_bytes_, controller_.capacity_slots_};
        controller_.demand_ = {};
    }

    void
    Tick() {
        using std::chrono::steady_clock;
        bool active;
        {
            std::lock_guard lock(controller_.mu_);
            active = (controller_.capacity_bytes_ || controller_.capacity_slots_) &&
                     (controller_.inflight_bytes_ || controller_.inflight_slots_ || controller_.demand_.bytes ||
                      controller_.demand_.slots);
            if (!active) {
                ResetLocked();
            }
        }
        if (!active) {
            previous_.reset();
            ReportPressure(std::nullopt);
            return;
        }
        auto counters = internal::ReadPressureCounters();
        const auto now = steady_clock::now();
        std::optional<internal::LoadPressure> sample;
        if (previous_ && counters) {
            sample = internal::MeasurePressure(*previous_, *counters,
                                               std::chrono::duration_cast<std::chrono::microseconds>(now - last_));
        }
        previous_ = std::move(counters);
        last_ = now;
        ReportPressure(sample);

        bool expanded;
        {
            std::lock_guard lock(controller_.mu_);
            auto& [bytes, slots] = controller_.target_;
            const auto old = controller_.target_;
            if (!sample) {
                ResetLocked();
            } else {
                const auto demand = controller_.TakePacingDemandLocked();
                bytes_.Update(bytes, controller_.capacity_bytes_, 32 << 20, sample->MemoryBusy(), sample->MemoryIdle(),
                              demand.bytes);
                slots_.Update(slots, controller_.capacity_slots_, 1, sample->SlotsBusy(), sample->SlotsIdle(),
                              demand.slots);
            }
            expanded = controller_.pacing_mode_ == LoadPacingMode::Enforce &&
                       (bytes > old.transient_bytes || slots > old.slots);
        }
        if (expanded) {
            controller_.NotifyCapacityUpdated();
        }
    }

    LoadAdmissionController& controller_;
    std::mutex config_mu_;
    internal::PacingWindow bytes_, slots_;
    std::optional<internal::PressureCounters> previous_;
    std::chrono::steady_clock::time_point last_;
    folly::FunctionScheduler scheduler_;
};

void
LoadAdmissionController::SetPacingMode(LoadPacingMode mode) {
    static Pacer pacer(*this);
    pacer.Configure(mode);
}
}  // namespace milvus::cachinglayer
