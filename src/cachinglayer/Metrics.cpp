#include "cachinglayer/Metrics.h"

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace milvus::cachinglayer::monitor {

DEFINE_LABEL_MAP_WITH_DATA_TYPE_AND_LOCATION(vector_field, memory);
DEFINE_LABEL_MAP_WITH_DATA_TYPE_AND_LOCATION(vector_index, memory);
DEFINE_LABEL_MAP_WITH_DATA_TYPE_AND_LOCATION(scalar_field, memory);
DEFINE_LABEL_MAP_WITH_DATA_TYPE_AND_LOCATION(scalar_index, memory);
DEFINE_LABEL_MAP_WITH_DATA_TYPE_AND_LOCATION(other, memory);
DEFINE_LABEL_MAP_WITH_DATA_TYPE_AND_LOCATION(vector_field, disk);
DEFINE_LABEL_MAP_WITH_DATA_TYPE_AND_LOCATION(vector_index, disk);
DEFINE_LABEL_MAP_WITH_DATA_TYPE_AND_LOCATION(scalar_field, disk);
DEFINE_LABEL_MAP_WITH_DATA_TYPE_AND_LOCATION(scalar_index, disk);
DEFINE_LABEL_MAP_WITH_DATA_TYPE_AND_LOCATION(other, disk);
DEFINE_LABEL_MAP_WITH_DATA_TYPE_AND_LOCATION(vector_field, mixed);
DEFINE_LABEL_MAP_WITH_DATA_TYPE_AND_LOCATION(vector_index, mixed);
DEFINE_LABEL_MAP_WITH_DATA_TYPE_AND_LOCATION(scalar_field, mixed);
DEFINE_LABEL_MAP_WITH_DATA_TYPE_AND_LOCATION(scalar_index, mixed);
DEFINE_LABEL_MAP_WITH_DATA_TYPE_AND_LOCATION(other, mixed);

DEFINE_LABEL_MAP_WITH_LOCATION(memory);
DEFINE_LABEL_MAP_WITH_LOCATION(disk);
DEFINE_LABEL_MAP_WITH_LOCATION(mixed);

/* Metrics for Cache Resource Usage */
DEFINE_PROMETHEUS_GAUGE_METRIC_WITH_LOCATION(internal_cache_capacity_bytes, "[cpp]cache capacity bytes");
DEFINE_PROMETHEUS_GAUGE_METRIC_WITH_LOCATION(internal_cache_high_watermark_bytes, "[cpp]cache high watermark bytes");
DEFINE_PROMETHEUS_GAUGE_METRIC_WITH_LOCATION(internal_cache_low_watermark_bytes, "[cpp]cache low watermark bytes");
DEFINE_PROMETHEUS_GAUGE_METRIC_WITH_DATA_TYPE_AND_LOCATION(internal_cache_slot_count, "[cpp]cache slot count");
DEFINE_PROMETHEUS_GAUGE_METRIC_WITH_DATA_TYPE_AND_LOCATION(internal_cache_cell_count, "[cpp]cache cell count");
DEFINE_PROMETHEUS_GAUGE_METRIC_WITH_DATA_TYPE_AND_LOCATION(internal_cache_loaded_bytes, "[cpp]cache loaded bytes");
DEFINE_PROMETHEUS_GAUGE_METRIC_WITH_DATA_TYPE_AND_LOCATION(
    internal_cache_loading_bytes, "[cpp]estimated resource bytes held by active cache load requests");
DEFINE_PROMETHEUS_GAUGE_METRIC_WITH_DATA_TYPE_AND_LOCATION(internal_cache_cell_loading_count,
                                                           "[cpp]cache cell loading count");
DEFINE_PROMETHEUS_GAUGE_METRIC_WITH_DATA_TYPE_AND_LOCATION(internal_cache_cell_loaded_count,
                                                           "[cpp]cache cell loaded count");
DEFINE_PROMETHEUS_GAUGE_FAMILY(internal_cache_shard_disk_usage_bytes,
                               "[cpp]attributed cache-slot loaded disk usage bytes by shard");
DEFINE_PROMETHEUS_GAUGE_FAMILY(internal_cache_shard_memory_usage_bytes,
                               "[cpp]attributed cache-slot loaded memory usage bytes by shard");

/* Metrics for Cache Cell Access */
DEFINE_PROMETHEUS_COUNTER_METRIC_WITH_DATA_TYPE_AND_LOCATION(internal_cache_access_event_total,
                                                             "[cpp]cache access event total");
DEFINE_PROMETHEUS_COUNTER_METRIC_WITH_DATA_TYPE_AND_LOCATION(internal_cache_cell_access_hit_bytes_total,
                                                             "[cpp]cache cell access hit bytes total");
DEFINE_PROMETHEUS_COUNTER_METRIC_WITH_DATA_TYPE_AND_LOCATION(internal_cache_cell_access_miss_bytes_total,
                                                             "[cpp]cache cell access miss bytes total");

/* Metrics for Cache Cell Loading */
DEFINE_PROMETHEUS_COUNTER_METRIC_WITH_DATA_TYPE_AND_LOCATION(internal_cache_load_event_fail_total,
                                                             "[cpp]cache load event fail total");
DEFINE_PROMETHEUS_HISTOGRAM_METRIC_WITH_DATA_TYPE_AND_LOCATION(internal_cache_load_latency_microseconds,
                                                               milvus::monitor::secondsBuckets,
                                                               "[cpp]cache load latency microseconds");

/* Metrics for Cache Cell Eviction */
DEFINE_PROMETHEUS_COUNTER_METRIC_WITH_LOCATION(internal_cache_eviction_event_total, "[cpp]cache eviction event total");
DEFINE_PROMETHEUS_COUNTER_METRIC_WITH_LOCATION(internal_cache_evicted_bytes_total, "[cpp]cache evicted bytes total");
DEFINE_PROMETHEUS_HISTOGRAM_METRIC_WITH_DATA_TYPE_AND_LOCATION(internal_cache_cell_lifetime_seconds,
                                                               milvus::monitor::secondsBuckets,
                                                               "[cpp]cache cell lifetime seconds");

namespace {

struct ShardUsageMetricKey {
    CellDataType cell_data_type;
    std::string shard;

    bool
    operator<(const ShardUsageMetricKey& other) const {
        if (cell_data_type != other.cell_data_type) {
            return static_cast<int>(cell_data_type) < static_cast<int>(other.cell_data_type);
        }
        return shard < other.shard;
    }
};

struct ShardUsageMetricValue {
    std::weak_ptr<CacheShardUsageMetricEntry> entry;
    prometheus::Gauge* gauge{nullptr};
};

std::mutex shard_usage_mutex;
std::map<StorageType, std::map<ShardUsageMetricKey, ShardUsageMetricValue>> shard_usage_metrics;
std::map<CellDataType, prometheus::Gauge*> aggregate_shard_disk_usage_gauges;
std::atomic<bool> aggregate_shard_disk_usage{false};
// Protected by shard_usage_mutex; the first disk handle also freezes the mode.
bool shard_disk_usage_mode_initialized = false;

const char*
CellDataTypeLabel(CellDataType type) {
    switch (type) {
        case CellDataType::VECTOR_FIELD:
            return "vector_field";
        case CellDataType::VECTOR_INDEX:
            return "vector_index";
        case CellDataType::SCALAR_FIELD:
            return "scalar_field";
        case CellDataType::SCALAR_INDEX:
            return "scalar_index";
        case CellDataType::OTHER:
            return "other";
    }
    ThrowInfo(ErrorCode::UnexpectedError, "Unknown CellDataType");
}

ShardUsageMetricKey
MakeShardUsageMetricKey(CellDataType type, const std::string& shard) {
    static_cast<void>(CellDataTypeLabel(type));
    return {type, shard};
}

std::map<std::string, std::string>
MakeShardUsageLabels(const ShardUsageMetricKey& key) {
    return {{"data_type", CellDataTypeLabel(key.cell_data_type)}, {"shard", key.shard}};
}

prometheus::Family<prometheus::Gauge>*
GetShardUsageMetricFamily(StorageType storage_type) {
    if (storage_type == StorageType::MEMORY) {
        return &internal_cache_shard_memory_usage_bytes_family;
    }
    if (storage_type == StorageType::DISK) {
        return &internal_cache_shard_disk_usage_bytes_family;
    }
    return nullptr;
}

}  // namespace

struct CacheShardUsageMetricEntry {
    CacheShardUsageMetricEntry(ShardUsageMetricKey key, StorageType storage_type, prometheus::Gauge* gauge,
                               bool aggregate)
        : key(std::move(key)), storage_type(storage_type), gauge(gauge), aggregate(aggregate) {
    }

    ShardUsageMetricKey key;
    StorageType storage_type;
    prometheus::Gauge* gauge{nullptr};
    const bool aggregate;
    std::atomic<double> bytes{0};
    // Aggregate business ownership must not include temporary snapshot refs.
    // Protected by shard_usage_mutex.
    size_t handles{0};
};

CacheShardUsageMetricHandle::CacheShardUsageMetricHandle(std::shared_ptr<CacheShardUsageMetricEntry> entry)
    : entry_(std::move(entry)) {
    if (entry_->aggregate) {
        ++entry_->handles;
    }
}

CacheShardUsageMetricHandle::~CacheShardUsageMetricHandle() {
    if (!entry_->aggregate) {
        return;
    }
    std::lock_guard<std::mutex> lock(shard_usage_mutex);
    if (--entry_->handles != 0) {
        return;
    }
    // CacheCell normally refunds all bytes before its handle is destroyed.
    // Retire any remaining contribution without resetting the shared Gauge.
    entry_->gauge->Decrement(entry_->bytes.exchange(0, std::memory_order_relaxed));
    auto bucket = shard_usage_metrics.find(entry_->storage_type);
    if (bucket != shard_usage_metrics.end()) {
        const auto it = bucket->second.find(entry_->key);
        if (it != bucket->second.end() && it->second.entry.lock() == entry_) {
            bucket->second.erase(it);
        }
    }
}

void
CacheShardUsageMetricHandle::Increment(double value) {
    entry_->bytes.fetch_add(value, std::memory_order_relaxed);
    entry_->gauge->Increment(value);
}

void
CacheShardUsageMetricHandle::Decrement(double value) {
    entry_->bytes.fetch_sub(value, std::memory_order_relaxed);
    entry_->gauge->Decrement(value);
}

double
CacheShardUsageMetricHandle::Value() const {
    return entry_->bytes.load(std::memory_order_relaxed);
}

bool
set_cache_shard_disk_usage_metrics_mode(bool aggregate) {
    std::lock_guard<std::mutex> lock(shard_usage_mutex);
    if (shard_disk_usage_mode_initialized && aggregate_shard_disk_usage.load() != aggregate) {
        return false;
    }
    aggregate_shard_disk_usage.store(aggregate);
    shard_disk_usage_mode_initialized = true;
    return true;
}

bool
cache_shard_disk_usage_metrics_aggregate() {
    return aggregate_shard_disk_usage.load();
}

std::unique_ptr<CacheShardUsageMetricHandle>
create_cache_shard_usage_metric_handle(CellDataType type, const std::string& shard, StorageType storage_type) {
    auto* family = GetShardUsageMetricFamily(storage_type);
    if (shard.empty() || family == nullptr) {
        return nullptr;
    }
    auto key = MakeShardUsageMetricKey(type, shard);

    std::lock_guard<std::mutex> lock(shard_usage_mutex);
    const bool aggregate = storage_type == StorageType::DISK && aggregate_shard_disk_usage.load();
    if (storage_type == StorageType::DISK) {
        shard_disk_usage_mode_initialized = true;
    }
    auto& metrics = shard_usage_metrics[storage_type];
    auto it = metrics.find(key);
    if (it != metrics.end()) {
        if (auto entry = it->second.entry.lock()) {
            return std::unique_ptr<CacheShardUsageMetricHandle>(new CacheShardUsageMetricHandle(entry));
        }
        if (!aggregate) {
            family->Remove(it->second.gauge);
        }
        metrics.erase(it);
    }

    prometheus::Gauge* gauge;
    if (aggregate) {
        auto& shared_gauge = aggregate_shard_disk_usage_gauges[type];
        if (shared_gauge == nullptr) {
            shared_gauge = &family->Add({{"data_type", CellDataTypeLabel(type)}, {"shard", "all"}});
        }
        gauge = shared_gauge;
    } else {
        gauge = &family->Add(MakeShardUsageLabels(key));
    }
    auto entry = std::make_shared<CacheShardUsageMetricEntry>(key, storage_type, gauge, aggregate);
    metrics.emplace(std::move(key), ShardUsageMetricValue{entry, gauge});
    return std::unique_ptr<CacheShardUsageMetricHandle>(new CacheShardUsageMetricHandle(std::move(entry)));
}

std::vector<CacheShardUsageStats>
collect_cache_shard_usage_stats() {
    std::lock_guard<std::mutex> lock(shard_usage_mutex);

    std::vector<CacheShardUsageStats> stats;
    for (auto& [storage_type, metrics] : shard_usage_metrics) {
        auto* family = GetShardUsageMetricFamily(storage_type);
        const bool aggregate = storage_type == StorageType::DISK && aggregate_shard_disk_usage.load();
        for (auto it = metrics.begin(); it != metrics.end();) {
            auto entry = it->second.entry.lock();
            if (entry == nullptr) {
                if (!aggregate) {
                    family->Remove(it->second.gauge);
                }
                it = metrics.erase(it);
                continue;
            }
            stats.push_back(CacheShardUsageStats{entry->key.cell_data_type, entry->key.shard, storage_type,
                                                 entry->bytes.load(std::memory_order_relaxed)});
            ++it;
        }
    }
    return stats;
}

std::optional<double>
cache_shard_usage_bytes_value(CellDataType type, const std::string& shard, StorageType storage_type) {
    auto* family = GetShardUsageMetricFamily(storage_type);
    if (shard.empty() || family == nullptr) {
        return std::nullopt;
    }
    auto key = MakeShardUsageMetricKey(type, shard);
    std::lock_guard<std::mutex> lock(shard_usage_mutex);
    auto bucket = shard_usage_metrics.find(storage_type);
    if (bucket == shard_usage_metrics.end()) {
        return std::nullopt;
    }
    auto& metrics = bucket->second;
    auto it = metrics.find(key);
    if (it == metrics.end()) {
        return std::nullopt;
    }
    auto entry = it->second.entry.lock();
    if (entry == nullptr) {
        const bool aggregate = storage_type == StorageType::DISK && aggregate_shard_disk_usage.load();
        if (!aggregate) {
            family->Remove(it->second.gauge);
        }
        metrics.erase(it);
        return std::nullopt;
    }
    return entry->bytes.load(std::memory_order_relaxed);
}

std::vector<CacheShardDiskUsageStats>
collect_cache_shard_disk_usage_stats() {
    auto usage_stats = collect_cache_shard_usage_stats();
    std::vector<CacheShardDiskUsageStats> stats;
    stats.reserve(usage_stats.size());
    for (auto& usage : usage_stats) {
        if (usage.storage_type == StorageType::DISK) {
            stats.push_back(CacheShardDiskUsageStats{usage.cell_data_type, std::move(usage.shard), usage.usage_bytes});
        }
    }
    return stats;
}

}  // namespace milvus::cachinglayer::monitor
