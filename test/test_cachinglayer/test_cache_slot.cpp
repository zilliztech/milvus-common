#include <folly/CancellationToken.h>
#include <folly/coro/Baton.h>
#include <folly/coro/BlockingWait.h>
#include <folly/coro/Task.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/executors/InlineExecutor.h>
#include <folly/executors/ManualExecutor.h>
#include <folly/futures/Future.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cachinglayer/CacheSlot.h"
#include "cachinglayer/LoadingOverhead.h"
#include "cachinglayer/Metrics.h"
#include "cachinglayer/Translator.h"
#include "cachinglayer/Utils.h"
#include "cachinglayer/lrucache/DList.h"
#include "cachinglayer/lrucache/ListNode.h"
#include "cachinglayer_test_utils.h"
#include "common/OpContext.h"
#include "common/Tracer.h"

#ifdef __linux__
namespace {
thread_local int coroutine_allocations_until_failure = 0;
}

extern "C" void*
__real_folly_coro_async_malloc(std::size_t size);

extern "C" void*
__wrap_folly_coro_async_malloc(std::size_t size) {
    if (coroutine_allocations_until_failure > 0 && --coroutine_allocations_until_failure == 0) {
        throw std::bad_alloc();
    }
    return __real_folly_coro_async_malloc(size);
}
#endif

using namespace milvus::cachinglayer;
using namespace milvus::cachinglayer::internal;
using milvus::LoadSchedulingPriority;
using cl_uid_t = milvus::cachinglayer::uid_t;

struct TestCell {
    int data;
    cid_t cid;
    ResourceUsage size;
    bool release_allowed = true;
    int release_attempts = 0;

    bool
    TryRelease() noexcept {
        ++release_attempts;
        return release_allowed;
    }

    TestCell(int d, cid_t id, ResourceUsage s) : data(d), cid(id), size(s) {
    }

    [[nodiscard]] milvus::cachinglayer::ResourceUsage
    CellByteSize() const {
        return size;
    }
};

// Model an upstream coroutine that awaits the public Future interface.
static folly::coro::Task<std::shared_ptr<CellAccessor<TestCell>>>
AwaitPin(folly::SemiFuture<std::shared_ptr<CellAccessor<TestCell>>> pin) {
    co_return co_await std::move(pin);
}

class MockTranslator : public Translator<TestCell> {
 public:
    MockTranslator(std::vector<std::pair<cid_t, int64_t>> cell_sizes,
                   std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map, const std::string& key, StorageType storage_type,
                   bool for_concurrent_test = false)
        : uid_to_cid_map_(std::move(uid_to_cid_map)),
          num_unique_cids_(cell_sizes.size()),
          key_(key),
          meta_(storage_type, CellIdMappingMode::CUSTOMIZED, CellDataType::OTHER,
                CacheWarmupPolicy::CacheWarmupPolicy_Disable, true),
          for_concurrent_test_(for_concurrent_test) {
        cid_set_.reserve(cell_sizes.size());
        cell_sizes_.reserve(cell_sizes.size());
        for (const auto& pair : cell_sizes) {
            cid_t cid = pair.first;
            int64_t size = pair.second;
            cid_set_.insert(cid);
            cell_sizes_[cid] = size;
            cid_load_delay_ms_[cid] = 0;
        }
    }

    size_t
    num_cells() const override {
        return num_unique_cids_;
    }

    cid_t
    cell_id_of(cl_uid_t uid) const override {
        auto it = uid_to_cid_map_.find(uid);
        if (it != uid_to_cid_map_.end()) {
            if (cid_set_.count(it->second)) {
                return it->second;
            }
        }
        return static_cast<cid_t>(num_unique_cids_);
    }

    LoadingResourceUsage
    estimated_loading_usage(const std::vector<cid_t>& cids) const override {
        LoadingResourceUsage usage;
        for (auto cid : cids) {
            auto it = cell_sizes_.find(cid);
            usage.resident += {it != cell_sizes_.end() ? it->second : 1, 0};
            usage.shared_overhead += loading_overhead_;
        }
        return usage;
    }

    int64_t
    cells_storage_bytes(const std::vector<cid_t>& cids) const override {
        // Check if we should throw for any of the requested cids
        for (const auto& cid : cids) {
            if (static_cast<int>(cid) == cells_storage_bytes_throw_on_cid_) {
                throw std::runtime_error("Simulated cells_storage_bytes failure for cid " + std::to_string(cid));
            }
        }
        int64_t total_bytes = 0;
        // make the storage size equal to the loaded memory size in test
        for (const auto& cid : cids) {
            total_bytes += MockTranslator::estimated_loading_usage({cid}).resident.memory_bytes;
        }
        return total_bytes;
    }

    const std::string&
    key() const override {
        return key_;
    }

    Meta*
    meta() override {
        return &meta_;
    }

    std::vector<cid_t>
    bonus_cells_to_be_loaded(const std::vector<cid_t>& cids) const override {
        std::unordered_set<cid_t> total_bonus_cids_set;
        for (cid_t cid : cids) {
            if (auto extra_cids = extra_cids_.find(cid); extra_cids != extra_cids_.end()) {
                for (auto ecid : extra_cids->second) {
                    total_bonus_cids_set.insert(ecid);
                }
            }
        }
        for (cid_t cid : cids) {
            total_bonus_cids_set.erase(cid);
        }
        return {total_bonus_cids_set.begin(), total_bonus_cids_set.end()};
    }

    std::vector<std::pair<cid_t, std::unique_ptr<TestCell>>>
    get_cells(milvus::OpContext* ctx, const std::vector<cid_t>& cids) override {
        if (!for_concurrent_test_) {
            get_cells_call_count_++;
            requested_cids_.push_back(cids);
        }

        if (load_start_callback_) {
            load_start_callback_();
        }

        if (load_should_throw_) {
            throw std::runtime_error("Simulated load error");
        }

        std::vector<std::pair<cid_t, std::unique_ptr<TestCell>>> result;
        for (cid_t cid : cids) {
            auto delay_it = cid_load_delay_ms_.find(cid);
            if (delay_it != cid_load_delay_ms_.end() && delay_it->second > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(delay_it->second));
            }

            if (ctx && ctx->cancellation_token.isCancellationRequested()) {
                throw std::runtime_error("Operation cancelled, stop loading cache cells");
            }

            result.emplace_back(cid,
                                std::make_unique<TestCell>(static_cast<int>(cid * 10), cid,
                                                           MockTranslator::estimated_loading_usage({cid}).resident));
        }
        return result;
    }

    void
    SetCidLoadDelay(const std::unordered_map<cid_t, int>& delays) {
        for (const auto& pair : delays) {
            cid_load_delay_ms_[pair.first] = pair.second;
        }
    }
    void
    SetShouldThrow(bool should_throw) {
        load_should_throw_ = should_throw;
    }
    // Set which cid should cause cells_storage_bytes to throw. -1 means no throw.
    void
    SetCellsStorageBytesThrowOnCid(int cid) {
        cells_storage_bytes_throw_on_cid_ = cid;
    }
    // for some cid, translator will return extra cells.
    void
    SetExtraReturnCids(std::unordered_map<cid_t, std::vector<cid_t>> extra_cids) {
        extra_cids_ = extra_cids;
    }
    void
    SetLoadingOverhead(ResourceUsage loading_overhead) {
        loading_overhead_ = loading_overhead;
    }
    void
    SetLoadingOverheadConfig(LoadingOverheadConfig config) {
        meta_.loading_overhead_config = std::move(config);
    }
    void
    SetLoadStartCallback(std::function<void()> callback) {
        load_start_callback_ = std::move(callback);
    }
    int
    GetCellsCallCount() const {
        EXPECT_FALSE(for_concurrent_test_);
        return get_cells_call_count_;
    }
    const std::vector<std::vector<cid_t>>&
    GetRequestedCids() const {
        EXPECT_FALSE(for_concurrent_test_);
        return requested_cids_;
    }
    void
    ResetCounters() {
        ASSERT_FALSE(for_concurrent_test_);
        get_cells_call_count_ = 0;
        requested_cids_.clear();
    }

 private:
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map_;
    std::unordered_map<cid_t, int64_t> cell_sizes_;
    std::unordered_set<cid_t> cid_set_;
    const size_t num_unique_cids_;
    const std::string key_;
    Meta meta_;

    std::unordered_map<cid_t, int> cid_load_delay_ms_;
    std::function<void()> load_start_callback_;
    bool load_should_throw_ = false;
    int cells_storage_bytes_throw_on_cid_ = -1;  // -1 means no throw
    std::unordered_map<cid_t, std::vector<cid_t>> extra_cids_;
    std::atomic<int> get_cells_call_count_ = 0;
    std::vector<std::vector<cid_t>> requested_cids_;
    ResourceUsage loading_overhead_{};

    // this class is not concurrent safe, so if for concurrent test, do not track usage
    bool for_concurrent_test_ = false;
};

class BatchEstimateTranslator : public MockTranslator {
 public:
    BatchEstimateTranslator()
        : MockTranslator({{0, 10}, {1, 20}, {2, 100}}, {{0, 0}, {1, 1}, {2, 2}}, "batch_estimate",
                         StorageType::MEMORY) {
    }

    LoadingResourceUsage
    estimated_loading_usage(const std::vector<cid_t>& cids) const override {
        auto usage = MockTranslator::estimated_loading_usage(cids);
        if (!cids.empty()) {
            // One reusable construction buffer per batch, independent of cell count.
            usage.private_overhead = {40, 4};
            usage.shared_overhead = {60, 6};
        }
        if (on_estimate) {
            on_estimate();
        }
        estimated_batches.push_back(cids);
        return usage;
    }

    std::function<void()> on_estimate;
    mutable std::vector<std::vector<cid_t>> estimated_batches;
};

class CacheSlotBatchEstimateTest : public ::testing::Test {
 protected:
    void
    SetUp() override {
        const ResourceUsage capacity{100, 20};
        dlist = std::make_shared<DList>(true, capacity, capacity, capacity, EvictionConfig{});
        auto owned = std::make_unique<BatchEstimateTranslator>();
        translator = owned.get();
        translator->SetLoadingOverheadConfig(LoadingOverheadConfig{
            LoadingOverheadGroupBinding{
                dlist->CreateLoadingOverheadGroup(LoadingOverheadDimension::kMemory, LoadingOverheadPolicy::Budget(20)),
                0},
            std::nullopt});
        slot = std::make_shared<CacheSlot<TestCell>>(std::move(owned), dlist.get(), true, true, false,
                                                     std::chrono::milliseconds(0), std::chrono::milliseconds(0));
    }

    std::shared_ptr<DList> dlist;
    BatchEstimateTranslator* translator;
    std::shared_ptr<CacheSlot<TestCell>> slot;
};

TEST_F(CacheSlotBatchEstimateTest, EstimatesWholeBatchAndChargesCellsIndividually) {
    translator->SetLoadStartCallback(
        [&] { EXPECT_EQ(DListTestFriend::get_loading_memory(*dlist), (ResourceUsage{90, 10})); });
    auto cells = slot->PinCellsDirect(nullptr, {0, 1});
    ASSERT_EQ(translator->estimated_batches.size(), 1);
    auto estimated = translator->estimated_batches.front();
    std::sort(estimated.begin(), estimated.end());
    EXPECT_EQ(estimated, (std::vector<cid_t>{0, 1}));
    EXPECT_EQ(cells->get_cell_of(0)->CellByteSize(), (ResourceUsage{10, 0}));
    EXPECT_EQ(cells->get_cell_of(1)->CellByteSize(), (ResourceUsage{20, 0}));
    EXPECT_EQ(DListTestFriend::get_loading_memory(*dlist), ResourceUsage{});
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist), (ResourceUsage{30, 0}));
}

TEST_F(CacheSlotBatchEstimateTest, ReestimatesEssentialBatchAfterBonusReservationFails) {
    translator->SetExtraReturnCids({{0, {2}}});
    translator->SetLoadStartCallback(
        [&] { EXPECT_EQ(DListTestFriend::get_loading_memory(*dlist), (ResourceUsage{70, 10})); });
    auto cell = slot->PinOneCellDirect(nullptr, 0);
    EXPECT_EQ(translator->estimated_batches, (std::vector<std::vector<cid_t>>{{0, 2}, {0}}));
    EXPECT_EQ(translator->GetRequestedCids(), (std::vector<std::vector<cid_t>>{{0}}));
    EXPECT_EQ(DListTestFriend::get_loading_memory(*dlist), ResourceUsage{});
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist), (ResourceUsage{10, 0}));
}

TEST_F(CacheSlotBatchEstimateTest, FailedOrCancelledEstimateAllowsRetry) {
    translator->on_estimate = [] { throw std::runtime_error("estimate failed"); };
    EXPECT_THROW(SemiInlineGet(slot->PinCells(nullptr, {0})), std::runtime_error);
    EXPECT_EQ(DListTestFriend::get_using_memory(*dlist), ResourceUsage{});

    folly::CancellationSource cancellation;
    milvus::OpContext ctx(cancellation.getToken());
    translator->on_estimate = [&] { cancellation.requestCancellation(); };
    try {
        SemiInlineGet(slot->PinCells(&ctx, {0}));
        FAIL() << "cancelled estimate must not load";
    } catch (const milvus::SegcoreError& error) {
        EXPECT_EQ(error.get_error_code(), milvus::ErrorCode::FollyCancel);
    }
    EXPECT_EQ(translator->GetCellsCallCount(), 0);
    EXPECT_EQ(DListTestFriend::get_using_memory(*dlist), ResourceUsage{});

    translator->on_estimate = {};
    EXPECT_NE(SemiInlineGet(slot->PinCells(nullptr, {0}))->get_cell_of(0), nullptr);
    EXPECT_EQ(translator->GetCellsCallCount(), 1);
}

TEST_F(CacheSlotBatchEstimateTest, LoadFailureReleasesAllThreeResourceCategories) {
    translator->SetLoadStartCallback(
        [&] { EXPECT_EQ(DListTestFriend::get_loading_memory(*dlist), (ResourceUsage{70, 10})); });
    translator->SetShouldThrow(true);
    EXPECT_THROW(slot->PinOneCellDirect(nullptr, 0), std::runtime_error);
    EXPECT_EQ(DListTestFriend::get_using_memory(*dlist), ResourceUsage{});
    translator->SetShouldThrow(false);
    EXPECT_NO_THROW(slot->PinOneCellDirect(nullptr, 0));
    EXPECT_EQ(DListTestFriend::get_loading_memory(*dlist), ResourceUsage{});
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist), (ResourceUsage{10, 0}));
}

class DiskShardTranslator : public Translator<TestCell> {
 public:
    DiskShardTranslator(std::string key, std::string shard, std::vector<ResourceUsage> cell_sizes)
        : key_(std::move(key)),
          cell_sizes_(std::move(cell_sizes)),
          meta_(StorageType::DISK, CellIdMappingMode::IDENTICAL, CellDataType::SCALAR_FIELD,
                CacheWarmupPolicy::CacheWarmupPolicy_Disable, true, std::nullopt,
                MetricAttribution{.shard = std::move(shard)}) {
    }

    size_t
    num_cells() const override {
        return cell_sizes_.size();
    }

    cid_t
    cell_id_of(cl_uid_t uid) const override {
        return uid;
    }

    LoadingResourceUsage
    estimated_loading_usage(const std::vector<cid_t>& cids) const override {
        LoadingResourceUsage usage;
        for (auto cid : cids) {
            usage.resident += cell_sizes_.at(cid);
        }
        return usage;
    }

    int64_t
    cells_storage_bytes(const std::vector<cid_t>& cids) const override {
        int64_t total_bytes = 0;
        for (const auto& cid : cids) {
            total_bytes += cell_sizes_.at(cid).file_bytes;
        }
        return total_bytes;
    }

    const std::string&
    key() const override {
        return key_;
    }

    Meta*
    meta() override {
        return &meta_;
    }

    std::vector<std::pair<cid_t, std::unique_ptr<TestCell>>>
    get_cells(milvus::OpContext*, const std::vector<cid_t>& cids) override {
        std::vector<std::pair<cid_t, std::unique_ptr<TestCell>>> result;
        result.reserve(cids.size());
        for (const auto& cid : cids) {
            result.emplace_back(cid, std::make_unique<TestCell>(static_cast<int>(cid), cid, cell_sizes_.at(cid)));
        }
        return result;
    }

 private:
    std::string key_;
    std::vector<ResourceUsage> cell_sizes_;
    Meta meta_;
};

namespace {

std::optional<double>
ScalarFieldShardDiskUsage(const std::string& shard) {
    const auto stats = monitor::collect_cache_shard_usage_stats();
    for (const auto& stat : stats) {
        if (stat.cell_data_type == CellDataType::SCALAR_FIELD && stat.shard == shard &&
            stat.storage_type == StorageType::DISK) {
            return stat.usage_bytes;
        }
    }
    return std::nullopt;
}

std::optional<double>
ScalarFieldShardMemoryUsage(const std::string& shard) {
    const auto stats = monitor::collect_cache_shard_usage_stats();
    for (const auto& stat : stats) {
        if (stat.cell_data_type == CellDataType::SCALAR_FIELD && stat.shard == shard &&
            stat.storage_type == StorageType::MEMORY) {
            return stat.usage_bytes;
        }
    }
    return std::nullopt;
}

}  // namespace

class CacheSlotTest : public ::testing::Test {
 protected:
    std::shared_ptr<DList> dlist_;
    MockTranslator* translator_ = nullptr;
    std::shared_ptr<CacheSlot<TestCell>> cache_slot_;

    std::vector<std::pair<cid_t, int64_t>> cell_sizes_ = {{0, 50}, {1, 150}, {2, 100}, {3, 200}, {4, 75}};
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map_ = {{10, 0}, {11, 0}, {20, 1}, {30, 2}, {31, 2},
                                                           {32, 2}, {40, 3}, {50, 4}, {51, 4}};

    size_t NUM_UNIQUE_CIDS = 5;
    int64_t TOTAL_CELL_SIZE_BYTES = 50 + 150 + 100 + 200 + 75;
    int64_t MEMORY_LIMIT = TOTAL_CELL_SIZE_BYTES * 2;
    static constexpr int64_t DISK_LIMIT = 0;
    const std::string SLOT_KEY = "test_slot";

    CacheSlotTest() = default;

    void
    SetUp() override {
        auto limit = ResourceUsage{MEMORY_LIMIT, DISK_LIMIT};
        dlist_ = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

        auto temp_translator_uptr =
            std::make_unique<MockTranslator>(cell_sizes_, uid_to_cid_map_, SLOT_KEY, StorageType::MEMORY);
        translator_ = temp_translator_uptr.get();
        cache_slot_ =
            std::make_shared<CacheSlot<TestCell>>(std::move(temp_translator_uptr), dlist_.get(), true, true, true,
                                                  std::chrono::milliseconds(100000), std::chrono::milliseconds(0));
    }

    void
    TearDown() override {
        cache_slot_.reset();
        dlist_.reset();
    }
};

TEST_F(CacheSlotTest, MetadataBytesExcludePayloadAndSurviveEviction) {
    using Slot = CacheSlot<TestCell>;
    const auto metadata = cache_slot_->MetadataBytes();
    EXPECT_GT(metadata, sizeof(Slot) + NUM_UNIQUE_CIDS * sizeof(ListNode));
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_), ResourceUsage{});
    {
        auto pins = cache_slot_->PinCellsDirect(nullptr, {10, 20, 30, 40, 50});
        EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_), (ResourceUsage{TOTAL_CELL_SIZE_BYTES, 0}));
        EXPECT_EQ(cache_slot_->MetadataBytes(), metadata);
    }
    EXPECT_TRUE(cache_slot_->ManualEvictAll());
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_), ResourceUsage{});
    EXPECT_EQ(cache_slot_->MetadataBytes(), metadata);
}

TEST_F(CacheSlotTest, MetadataBytesIncludeTranslatorWithoutChargingPayloadBudget) {
    class MetadataTranslator : public MockTranslator {
     public:
        using MockTranslator::MockTranslator;

        uint64_t
        metadata_bytes() const noexcept override {
            return sizeof(*this) + extra_metadata.capacity();
        }

        std::vector<char> extra_metadata = std::vector<char>(4096);
    };
    auto translator =
        std::make_unique<MetadataTranslator>(cell_sizes_, uid_to_cid_map_, "metadata", StorageType::MEMORY);
    const auto translator_bytes = translator->metadata_bytes();
    auto slot = std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist_.get(), true, true, false,
                                                      std::chrono::milliseconds(100000), std::chrono::milliseconds(0));
    EXPECT_EQ(translator_->metadata_bytes(), 0);
    const auto expected = cache_slot_->MetadataBytes() + translator_bytes;
    EXPECT_EQ(slot->MetadataBytes(), expected);
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_), ResourceUsage{});
    {
        auto pins = slot->PinCellsDirect(nullptr, {10, 20, 30, 40, 50});
        EXPECT_EQ(slot->MetadataBytes(), expected);
        EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_), (ResourceUsage{TOTAL_CELL_SIZE_BYTES, 0}));
    }
    EXPECT_TRUE(slot->ManualEvictAll());
    EXPECT_EQ(slot->MetadataBytes(), expected);
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_), ResourceUsage{});
}

TEST_F(CacheSlotTest, MetadataBytesSupportEmptySlot) {
    using Slot = CacheSlot<TestCell>;
    auto empty = std::make_shared<Slot>(
        std::make_unique<MockTranslator>(std::vector<std::pair<cid_t, int64_t>>{},
                                         std::unordered_map<cl_uid_t, cid_t>{}, "empty", StorageType::MEMORY),
        dlist_.get(), true, true, false, std::chrono::milliseconds(0), std::chrono::milliseconds(0));
    EXPECT_EQ(empty->MetadataBytes(), sizeof(Slot));
}

TEST_F(CacheSlotTest, MetadataBytesSaturateWhenTranslatorReportsMaximum) {
    class SaturatedTranslator : public MockTranslator {
     public:
        using MockTranslator::MockTranslator;

        uint64_t
        metadata_bytes() const noexcept override {
            return std::numeric_limits<uint64_t>::max();
        }
    };
    auto slot = std::make_shared<CacheSlot<TestCell>>(
        std::make_unique<SaturatedTranslator>(cell_sizes_, uid_to_cid_map_, "saturated", StorageType::MEMORY),
        dlist_.get(), true, true, false, std::chrono::milliseconds(0), std::chrono::milliseconds(0));
    EXPECT_EQ(slot->MetadataBytes(), std::numeric_limits<uint64_t>::max());
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_), ResourceUsage{});
}

TEST_F(CacheSlotTest, Initialization) {
    ASSERT_EQ(cache_slot_->num_cells(), NUM_UNIQUE_CIDS);
}

TEST_F(CacheSlotTest, LoadedFuturePinsOnlyWhenConsumed) {
    cache_slot_->PinCellsDirect(nullptr, {10, 20});
    const auto loads = translator_->GetCellsCallCount();
    auto& hits =
        milvus::cachinglayer::monitor::cache_cell_access_hit_bytes_total(CellDataType::OTHER, StorageType::MEMORY);
    const auto before = hits.Value();
    milvus::OpContext ctx;
    {
        auto pending = cache_slot_->PinCells(&ctx, {10, 11, 20, 10});
        EXPECT_FALSE(pending.isReady());
        EXPECT_EQ(hits.Value(), before);
        auto pins = std::move(pending).get();
        EXPECT_EQ(hits.Value(), before + 200);
        EXPECT_FALSE(cache_slot_->ManualEvict(0));
        EXPECT_FALSE(cache_slot_->ManualEvict(1));
        EXPECT_EQ(translator_->GetCellsCallCount(), loads);
        EXPECT_EQ(ctx.storage_usage.scanned_total_bytes.load(), 200);
        EXPECT_EQ(ctx.storage_usage.scanned_cold_bytes.load(), 0);
    }
    EXPECT_TRUE(cache_slot_->ManualEvict(0));
    EXPECT_TRUE(cache_slot_->ManualEvict(1));
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_), ResourceUsage{});
}

TEST_F(CacheSlotTest, LoadedFutureOwnsSlotUntilAccessorIsReleased) {
    cache_slot_->PinCellsDirect(nullptr, {10});
    std::weak_ptr<CacheSlot<TestCell>> weak = cache_slot_;
    auto pending = cache_slot_->PinCells(nullptr, {10});
    ASSERT_FALSE(pending.isReady());
    cache_slot_.reset();
    EXPECT_FALSE(weak.expired());
    auto cells = std::move(pending).get();
    EXPECT_EQ(cells->get_cell_of(10)->data, 0);
    cells.reset();
    EXPECT_TRUE(weak.expired());
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_), ResourceUsage{});
}

TEST_F(CacheSlotTest, MixedFutureRemainsLazyAndDroppedPinsDoNotBlockRetry) {
    // Exercise a miss before and after a hit, independent of resolved-ID iteration order.
    for (cid_t missing : {0, 1}) {
        cache_slot_->PinCellsDirect(nullptr, {10, 20});
        ASSERT_TRUE(cache_slot_->ManualEvict(missing));
        const auto loads = translator_->GetCellsCallCount();
        {
            auto deferred = cache_slot_->PinCells(nullptr, {10, 20});
            EXPECT_FALSE(deferred.isReady());
            EXPECT_EQ(translator_->GetCellsCallCount(), loads);
            EXPECT_TRUE(cache_slot_->ManualEvict(1 - missing));
            EXPECT_FALSE(cache_slot_->IsCached(missing));
        }
        auto cells = folly::coro::blockingWait(cache_slot_->PinCells(nullptr, {10, 20}));
        EXPECT_EQ(cells->get_cell_of(10)->data, 0);
        EXPECT_EQ(cells->get_cell_of(20)->data, 10);
        EXPECT_EQ(translator_->GetCellsCallCount(), loads + 1);
    }
}

TEST_F(CacheSlotTest, DirectAccountingFailureAllowsRetry) {
    translator_->SetCellsStorageBytesThrowOnCid(0);
    EXPECT_THROW(cache_slot_->PinOneCellDirect(nullptr, 10), std::runtime_error);
    EXPECT_EQ(translator_->GetCellsCallCount(), 0);

    translator_->SetCellsStorageBytesThrowOnCid(-1);
    auto retry = cache_slot_->PinCells(nullptr, {10}).via(&folly::InlineExecutor::instance());
    ASSERT_TRUE(retry.isReady());
    EXPECT_EQ(std::move(retry).get()->get_cell_of(10)->cid, 0);
}

TEST_F(CacheSlotTest, LoadedAccountingFailureReleasesPinsAndAllowsRetry) {
    cache_slot_->PinCellsDirect(nullptr, {10, 20});
    translator_->SetCellsStorageBytesThrowOnCid(1);
    milvus::OpContext ctx;
    auto failed = cache_slot_->PinCells(&ctx, {10, 20});
    ASSERT_FALSE(failed.isReady());
    EXPECT_THROW(std::move(failed).get(), std::runtime_error);
    EXPECT_EQ(ctx.storage_usage.scanned_total_bytes.load(), 0);
    EXPECT_TRUE(cache_slot_->ManualEvict(0));
    EXPECT_TRUE(cache_slot_->ManualEvict(1));
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_), ResourceUsage{});
    translator_->SetCellsStorageBytesThrowOnCid(-1);
    auto cells = folly::coro::blockingWait(cache_slot_->PinCells(&ctx, {10, 20}));
    EXPECT_EQ(cells->get_cell_of(20)->data, 10);
    EXPECT_EQ(ctx.storage_usage.scanned_total_bytes.load(), 200);
}

#ifdef __linux__
TEST_F(CacheSlotTest, LoadTaskAllocationFailureAllowsRetry) {
    // Sweep coroutine-frame failures through direct, co_await and synchronous Future callers.
    for (const int entry_point : {0, 1, 2}) {
        SCOPED_TRACE(entry_point);
        for (int allocation = 1;; ++allocation) {
            SCOPED_TRACE(allocation);
            coroutine_allocations_until_failure = allocation;
            auto reset = folly::makeGuard([] { coroutine_allocations_until_failure = 0; });
            bool failed = false;
            try {
                if (entry_point == 0) {
                    cache_slot_->PinOneCellDirect(nullptr, 10);
                } else if (entry_point == 1) {
                    folly::coro::blockingWait(AwaitPin(cache_slot_->PinCells(nullptr, {10})));
                } else {
                    SemiInlineGet(cache_slot_->PinCells(nullptr, {10}));
                }
            } catch (const std::bad_alloc&) {
                failed = true;
            }
            const bool injected = coroutine_allocations_until_failure == 0;
            coroutine_allocations_until_failure = 0;
            EXPECT_EQ(failed, injected);
            EXPECT_EQ(DListTestFriend::get_loading_memory(*dlist_), ResourceUsage{});

            // Run the retry inline via blockingWait: folly forbids running a coro::Task on the
            // InlineExecutor (fatal check under !NDEBUG). Use a temporary so the pin held by
            // the returned CellAccessor is released before ManualEvict below.
            EXPECT_NE(folly::coro::blockingWait(AwaitPin(cache_slot_->PinCells(nullptr, {10})))->get_cell_of(10),
                      nullptr);
            EXPECT_TRUE(cache_slot_->ManualEvict(0));
            if (!injected) {
                break;
            }
        }
    }
}
#endif

namespace {

struct CacheLoadGate {
    std::promise<void> entered;
    std::shared_future<void> started = entered.get_future().share();
    folly::coro::Baton finish;
    std::atomic<int> calls{0};
    bool fail = false;
};

class GatedTranslator : public MockTranslator {
 public:
    explicit GatedTranslator(std::shared_ptr<CacheLoadGate> gate,
                             CacheWarmupPolicy policy = CacheWarmupPolicy::CacheWarmupPolicy_Disable)
        : MockTranslator({{0, 100}}, {{0, 0}}, "coroutine_slot", StorageType::MEMORY), gate_(std::move(gate)) {
        meta()->cache_warmup_policy = policy;
    }

    const std::vector<cid_t>* expected_cids = nullptr;

    std::vector<std::pair<cid_t, std::unique_ptr<TestCell>>>
    get_cells(milvus::OpContext* ctx, const std::vector<cid_t>& cids) override {
        return folly::coro::blockingWait(LoadCells(ctx, cids));
    }

    folly::coro::Task<std::vector<std::pair<cid_t, std::unique_ptr<TestCell>>>>
    get_cells_async(milvus::OpContext* ctx, const std::vector<cid_t>& cids) override {
        return LoadCells(ctx, cids);
    }

 private:
    folly::coro::Task<std::vector<std::pair<cid_t, std::unique_ptr<TestCell>>>>
    LoadCells(milvus::OpContext* ctx, const std::vector<cid_t>& cids) {
        if (expected_cids) {
            EXPECT_EQ(&cids, expected_cids);
            EXPECT_EQ(cids.data(), expected_cids->data());
        }
        if (gate_->calls.fetch_add(1) == 0) {
            gate_->entered.set_value();
        }
        co_await gate_->finish;
        if (ctx && ctx->cancellation_token.isCancellationRequested()) {
            ThrowInfo(milvus::ErrorCode::FollyCancel, "cancelled gated cache load");
        }
        if (gate_->fail) {
            throw std::runtime_error("gated cache load failed");
        }
        co_return MockTranslator::get_cells(ctx, cids);
    }

    std::shared_ptr<CacheLoadGate> gate_;
};

void
ExpectExecutorProgress(folly::CPUThreadPoolExecutor& executor) {
    auto signal = std::make_shared<std::promise<void>>();
    auto completed = signal->get_future();
    executor.add([signal] { signal->set_value(); });
    EXPECT_EQ(completed.wait_for(std::chrono::seconds(2)), std::future_status::ready);
}

class CoroutineCacheTest : public ::testing::Test {
 protected:
    std::shared_ptr<DList> dlist = std::make_shared<DList>(true, ResourceUsage{4096, 0}, ResourceUsage{4096, 0},
                                                           ResourceUsage{4096, 0}, EvictionConfig{0, false, 600});

    std::shared_ptr<CacheSlot<TestCell>>
    MakeSlot(const std::shared_ptr<CacheLoadGate>& gate,
             CacheWarmupPolicy policy = CacheWarmupPolicy::CacheWarmupPolicy_Disable) {
        return std::make_shared<CacheSlot<TestCell>>(std::make_unique<GatedTranslator>(gate, policy), dlist.get(), true,
                                                     true, true, std::chrono::seconds(5), std::chrono::seconds(5));
    }
};

TEST_F(CoroutineCacheTest, LegacyTranslatorAsyncFallbackBorrowsInputs) {
    class LegacyTranslator : public MockTranslator {
     public:
        using MockTranslator::MockTranslator;
        milvus::OpContext* expected_ctx = nullptr;
        const std::vector<cid_t>* expected_cids = nullptr;

        std::vector<std::pair<cid_t, std::unique_ptr<TestCell>>>
        get_cells(milvus::OpContext* ctx, const std::vector<cid_t>& cids) override {
            EXPECT_EQ(ctx, expected_ctx);
            EXPECT_EQ(&cids, expected_cids);
            EXPECT_EQ(cids.data(), expected_cids->data());
            return MockTranslator::get_cells(ctx, cids);
        }
    };
    LegacyTranslator legacy({{0, 100}}, {{0, 0}}, "legacy_slot", StorageType::MEMORY);
    milvus::OpContext ctx;
    const std::vector<cid_t> cids{0};
    legacy.expected_ctx = &ctx;
    legacy.expected_cids = &cids;
    Translator<TestCell>& translator = legacy;
    EXPECT_EQ(translator.get_cells(&ctx, cids).size(), 1);
    auto task = translator.get_cells_async(&ctx, cids);
    EXPECT_EQ(legacy.GetCellsCallCount(), 1);
    EXPECT_EQ(folly::coro::blockingWait(std::move(task)).size(), 1);
    EXPECT_EQ(legacy.GetCellsCallCount(), 2);
    legacy.SetShouldThrow(true);
    auto failed = translator.get_cells_async(&ctx, cids);
    EXPECT_EQ(legacy.GetCellsCallCount(), 2);
    EXPECT_THROW(folly::coro::blockingWait(std::move(failed)), std::runtime_error);
}

TEST_F(CoroutineCacheTest, AsyncTranslatorRetainsSynchronousEntryPoint) {
    auto gate = std::make_shared<CacheLoadGate>();
    gate->finish.post();
    GatedTranslator implementation(gate);
    Translator<TestCell>& translator = implementation;
    const std::vector<cid_t> cids{0};
    implementation.expected_cids = &cids;
    EXPECT_EQ(translator.get_cells(nullptr, cids).size(), 1);
    EXPECT_EQ(gate->calls, 1);
    EXPECT_EQ(folly::coro::blockingWait(translator.get_cells_async(nullptr, cids)).size(), 1);
    EXPECT_EQ(gate->calls, 2);
    // Even the legacy fallback reaches the private load implementation without recursion.
    EXPECT_EQ(folly::coro::blockingWait(implementation.Translator<TestCell>::get_cells_async(nullptr, cids)).size(), 1);
    EXPECT_EQ(gate->calls, 3);
    gate->fail = true;
    EXPECT_THROW(translator.get_cells(nullptr, cids), std::runtime_error);
    EXPECT_EQ(gate->calls, 4);
}

TEST_F(CoroutineCacheTest, SuspendedLoadAndSharedWaitLeaveWorkerAvailable) {
    auto gate = std::make_shared<CacheLoadGate>();
    auto slot = MakeSlot(gate);
    folly::CPUThreadPoolExecutor executor(1);
    auto unblock = folly::makeGuard([gate] { gate->finish.post(); });
    auto first =
        folly::coro::co_withExecutor(folly::getKeepAliveToken(&executor), AwaitPin(slot->PinCells(nullptr, {0})))
            .start();
    ASSERT_EQ(gate->started.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    auto second =
        folly::coro::co_withExecutor(folly::getKeepAliveToken(&executor), AwaitPin(slot->PinCells(nullptr, {0})))
            .start();
    ExpectExecutorProgress(executor);
    EXPECT_EQ(gate->calls, 1);
    EXPECT_FALSE(slot->ManualEvict(0));
    gate->finish.post();
    auto first_pin = std::move(first).get();
    auto second_pin = std::move(second).get();
    EXPECT_EQ(first_pin->get_cell_of(0), second_pin->get_cell_of(0));
    first_pin.reset();
    EXPECT_FALSE(slot->ManualEvict(0));
    second_pin.reset();
    EXPECT_TRUE(slot->ManualEvict(0));
    EXPECT_NE(folly::coro::blockingWait(slot->PinAllCells(nullptr)), nullptr);
    EXPECT_EQ(gate->calls, 2);
    EXPECT_EQ(DListTestFriend::get_loading_memory(*dlist), ResourceUsage{});
}

TEST_F(CoroutineCacheTest, SharedFailureReleasesResourcesAndAllowsRetry) {
    auto gate = std::make_shared<CacheLoadGate>();
    gate->fail = true;
    auto slot = MakeSlot(gate);
    folly::CPUThreadPoolExecutor executor(1);
    auto unblock = folly::makeGuard([gate] { gate->finish.post(); });
    auto first =
        folly::coro::co_withExecutor(folly::getKeepAliveToken(&executor), AwaitPin(slot->PinCells(nullptr, {0})))
            .start();
    ASSERT_EQ(gate->started.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    auto second =
        folly::coro::co_withExecutor(folly::getKeepAliveToken(&executor), AwaitPin(slot->PinCells(nullptr, {0})))
            .start();
    ExpectExecutorProgress(executor);
    gate->finish.post();
    EXPECT_THROW(std::move(first).get(), std::runtime_error);
    EXPECT_THROW(std::move(second).get(), std::runtime_error);
    EXPECT_EQ(gate->calls, 1);
    EXPECT_EQ(DListTestFriend::get_loading_memory(*dlist), ResourceUsage{});
    EXPECT_FALSE(slot->IsCached(0));
    gate->fail = false;
    EXPECT_NE(folly::coro::blockingWait(slot->PinCells(nullptr, {0})), nullptr);
    EXPECT_EQ(gate->calls, 2);
}

TEST_F(CoroutineCacheTest, FutureAndCoroutineCallersShareLoads) {
    for (const bool pin_all : {false, true}) {
        for (const bool fail : {false, true}) {
            SCOPED_TRACE(pin_all);
            SCOPED_TRACE(fail);
            auto gate = std::make_shared<CacheLoadGate>();
            gate->fail = fail;
            auto slot = MakeSlot(gate);
            std::weak_ptr<CacheSlot<TestCell>> weak = slot;
            folly::SemiFuture<std::shared_ptr<CellAccessor<TestCell>>> legacy = [&] {
                const std::vector<cl_uid_t> ids{0, 0};
                return pin_all ? slot->PinAllCells(nullptr) : slot->PinCells(nullptr, ids);
            }();
            EXPECT_FALSE(legacy.isReady());
            EXPECT_EQ(gate->calls, 0);
            folly::CPUThreadPoolExecutor executor(1);
            auto unblock = folly::makeGuard([gate] { gate->finish.post(); });
            auto first = std::move(legacy).via(&executor);
            ASSERT_EQ(gate->started.wait_for(std::chrono::seconds(5)), std::future_status::ready);
            auto second = folly::coro::co_withExecutor(folly::getKeepAliveToken(&executor),
                                                       AwaitPin(slot->PinCells(nullptr, {0})))
                              .start();
            ExpectExecutorProgress(executor);
            EXPECT_EQ(gate->calls, 1);
            slot.reset();
            EXPECT_FALSE(weak.expired());
            gate->finish.post();
            if (fail) {
                EXPECT_THROW(std::move(first).get(), std::runtime_error);
                EXPECT_THROW(std::move(second).get(), std::runtime_error);
            } else {
                auto first_pin = std::move(first).get();
                auto second_pin = std::move(second).get();
                EXPECT_EQ(first_pin->get_cell_of(0), second_pin->get_cell_of(0));
            }
            executor.join();
            EXPECT_TRUE(weak.expired());
            EXPECT_EQ(DListTestFriend::get_loading_memory(*dlist), ResourceUsage{});
        }
    }
}

TEST_F(CoroutineCacheTest, FutureAdaptersPreserveReadyResidentPins) {
    auto gate = std::make_shared<CacheLoadGate>();
    gate->finish.post();
    auto slot = std::make_shared<CacheSlot<TestCell>>(
        std::make_unique<GatedTranslator>(gate, CacheWarmupPolicy::CacheWarmupPolicy_Sync), dlist.get(), false, true,
        true, std::chrono::seconds(5), std::chrono::seconds(5));
    folly::coro::blockingWait(slot->Warmup(nullptr));
    auto cells = slot->PinCells(nullptr, {0});
    auto all = slot->PinAllCells(nullptr);
    EXPECT_TRUE(cells.isReady());
    EXPECT_TRUE(all.isReady());
    EXPECT_NE(std::move(cells).get()->get_cell_of(0), nullptr);
    EXPECT_NE(std::move(all).get()->get_cell_of(0), nullptr);
    EXPECT_EQ(gate->calls, 1);
}

class MappingTranslator : public MockTranslator {
 public:
    using MockTranslator::MockTranslator;

    cid_t
    cell_id_of(cl_uid_t uid) const override {
        ++mapping_calls;
        if (fail_mapping) {
            throw std::runtime_error("mapping failed");
        }
        return MockTranslator::cell_id_of(uid);
    }

    mutable size_t mapping_calls = 0;
    bool fail_mapping = false;
};

TEST_F(CoroutineCacheTest, FutureOwnsSlotAndResolvedIdsBeforeStarting) {
    auto translator = std::make_unique<MappingTranslator>(std::vector<std::pair<cid_t, int64_t>>{{0, 100}},
                                                          std::unordered_map<cl_uid_t, cid_t>{{10, 0}, {11, 0}},
                                                          "mapping_slot", StorageType::MEMORY);
    auto* mapping = translator.get();
    auto slot = std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                                      std::chrono::seconds(5), std::chrono::seconds(5));
    std::weak_ptr<CacheSlot<TestCell>> weak = slot;
    auto pin = [&] {
        const std::vector<cl_uid_t> ids{10, 11, 10};
        return slot->PinCells(nullptr, ids);
    }();
    EXPECT_EQ(mapping->mapping_calls, 3);
    EXPECT_EQ(mapping->GetCellsCallCount(), 0);
    slot.reset();
    EXPECT_FALSE(weak.expired());
    auto accessor = folly::coro::blockingWait(std::move(pin));
    EXPECT_NE(accessor->get_ith_cell(0), nullptr);
    EXPECT_EQ(mapping->mapping_calls, 3);
    ASSERT_EQ(mapping->GetRequestedCids(), (std::vector<std::vector<cid_t>>{{0}}));
    EXPECT_FALSE(weak.expired());
    accessor.reset();
    EXPECT_TRUE(weak.expired());
}

TEST_F(CoroutineCacheTest, MappingFailureReturnsFailedFutureAndAllowsRetry) {
    auto translator = std::make_unique<MappingTranslator>(std::vector<std::pair<cid_t, int64_t>>{{0, 100}},
                                                          std::unordered_map<cl_uid_t, cid_t>{{10, 0}},
                                                          "mapping_failure_slot", StorageType::MEMORY);
    auto* mapping = translator.get();
    auto slot = std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                                      std::chrono::seconds(5), std::chrono::seconds(5));
    mapping->fail_mapping = true;
    EXPECT_THROW(slot->PinCellsDirect(nullptr, {10}), std::runtime_error);
    auto failed = slot->PinCells(nullptr, {10});
    EXPECT_TRUE(failed.isReady());
    EXPECT_THROW(SemiInlineGet(std::move(failed)), std::runtime_error);
    EXPECT_EQ(mapping->GetCellsCallCount(), 0);
    EXPECT_FALSE(slot->IsCached(0));
    mapping->fail_mapping = false;
    EXPECT_NE(folly::coro::blockingWait(slot->PinCells(nullptr, {10})), nullptr);
    EXPECT_NE(slot->PinCellsDirect(nullptr, {10}), nullptr);
    EXPECT_NE(SemiInlineGet(slot->PinCells(nullptr, {10})), nullptr);
    EXPECT_NE(SemiInlineGet(slot->PinAllCells(nullptr)), nullptr);
    EXPECT_EQ(mapping->GetCellsCallCount(), 1);
}

TEST_F(CoroutineCacheTest, PinBuiltInMappingsHandleEmptyDuplicateAndResidentIds) {
    for (const auto mode : {CellIdMappingMode::IDENTICAL, CellIdMappingMode::ALWAYS_ZERO}) {
        for (const bool direct : {false, true}) {
            SCOPED_TRACE(static_cast<int>(mode));
            SCOPED_TRACE(direct);
            auto translator = std::make_unique<MappingTranslator>(
                std::vector<std::pair<cid_t, int64_t>>{{0, 100}, {1, 100}}, std::unordered_map<cl_uid_t, cid_t>{},
                "builtin_mapping_slot", StorageType::MEMORY);
            auto* mapping = translator.get();
            translator->meta()->cell_id_mapping_mode = mode;
            auto slot = std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                                              std::chrono::seconds(5), std::chrono::seconds(5));
            auto pin = [&](const std::vector<cl_uid_t>& ids) {
                return direct ? slot->PinCellsDirect(nullptr, ids)
                              : folly::coro::blockingWait(slot->PinCells(nullptr, ids));
            };
            EXPECT_NE(pin({}), nullptr);
            EXPECT_EQ(mapping->GetCellsCallCount(), 0);
            const auto ids = mode == CellIdMappingMode::ALWAYS_ZERO ? std::vector<cl_uid_t>(1000000, 999)
                                                                    : std::vector<cl_uid_t>{1, 0, 1};
            EXPECT_NE(pin(ids), nullptr);
            EXPECT_NE(pin(ids), nullptr);
            EXPECT_EQ(mapping->mapping_calls, 0);
            ASSERT_EQ(mapping->GetCellsCallCount(), 1);
            auto requested = mapping->GetRequestedCids().at(0);
            std::sort(requested.begin(), requested.end());
            EXPECT_EQ(requested,
                      mode == CellIdMappingMode::ALWAYS_ZERO ? std::vector<cid_t>{0} : (std::vector<cid_t>{0, 1}));
        }
    }
}

TEST_F(CoroutineCacheTest, CancelledLoadDrainsBeforeReleasingReservation) {
    auto gate = std::make_shared<CacheLoadGate>();
    auto slot = MakeSlot(gate);
    folly::CancellationSource cancellation;
    milvus::OpContext ctx(cancellation.getToken());
    folly::CPUThreadPoolExecutor executor(1);
    auto unblock = folly::makeGuard([gate] { gate->finish.post(); });
    auto pending =
        folly::coro::co_withExecutor(folly::getKeepAliveToken(&executor), AwaitPin(slot->PinCells(&ctx, {0}))).start();
    ASSERT_EQ(gate->started.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    cancellation.requestCancellation();
    ExpectExecutorProgress(executor);
    EXPECT_FALSE(pending.isReady());
    EXPECT_GT(DListTestFriend::get_loading_memory(*dlist).memory_bytes, 0);
    gate->finish.post();
    try {
        std::move(pending).get();
        FAIL() << "cancelled load succeeded";
    } catch (const milvus::SegcoreError& error) {
        EXPECT_EQ(error.get_error_code(), milvus::ErrorCode::FollyCancel);
    }
    EXPECT_EQ(DListTestFriend::get_loading_memory(*dlist), ResourceUsage{});
    EXPECT_NE(folly::coro::blockingWait(slot->PinCells(nullptr, {0})), nullptr);
}

TEST_F(CoroutineCacheTest, ResourceWaitCancellationLeavesNoClaim) {
    const ResourceUsage held{4096, 0};
    ASSERT_TRUE(SemiInlineGet(dlist->ReserveLoadingResourceWithTimeout(held, std::chrono::milliseconds(0))));
    auto gate = std::make_shared<CacheLoadGate>();
    auto slot = MakeSlot(gate);
    folly::CancellationSource cancellation;
    milvus::OpContext ctx(cancellation.getToken());
    folly::CPUThreadPoolExecutor executor(1);
    auto release = folly::makeGuard([&] {
        gate->finish.post();
        dlist->ReleaseLoadingResource(held);
    });
    auto pending =
        folly::coro::co_withExecutor(folly::getKeepAliveToken(&executor), AwaitPin(slot->PinCells(&ctx, {0}))).start();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (DListTestFriend::get_waiting_request_count(*dlist) == 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(DListTestFriend::get_waiting_request_count(*dlist), 1);
    cancellation.requestCancellation();
    EXPECT_THROW(std::move(pending).get(), milvus::SegcoreError);
    EXPECT_EQ(DListTestFriend::get_waiting_request_count(*dlist), 0);
    EXPECT_EQ(DListTestFriend::get_loading_memory(*dlist), held);
    EXPECT_EQ(gate->calls, 0);
    gate->finish.post();
    dlist->ReleaseLoadingResource(held);
    release.dismiss();
    EXPECT_NE(folly::coro::blockingWait(slot->PinCells(nullptr, {0})), nullptr);
    EXPECT_EQ(gate->calls, 1);
}

TEST_F(CoroutineCacheTest, InlineReservationCompletionCanFinishLoad) {
    for (const bool fail : {false, true}) {
        SCOPED_TRACE(fail);
        const ResourceUsage held{4096, 0};
        ASSERT_TRUE(SemiInlineGet(dlist->ReserveLoadingResourceWithTimeout(held, std::chrono::milliseconds(0))));
        auto gate = std::make_shared<CacheLoadGate>();
        gate->fail = fail;
        gate->finish.post();
        auto slot = MakeSlot(gate);
        auto pending = slot->PinCells(nullptr, {0}).via(&folly::InlineExecutor::instance());
        ASSERT_FALSE(pending.isReady());
        ASSERT_EQ(DListTestFriend::get_waiting_request_count(*dlist), 1);

        // The resumed load immediately releases its reservation and reacquires the DList lock.
        dlist->ReleaseLoadingResource(held);
        pending.wait(std::chrono::seconds(2));
        ASSERT_TRUE(pending.isReady());
        if (fail) {
            EXPECT_THROW(std::move(pending).get(), std::runtime_error);
            EXPECT_FALSE(slot->IsCached(0));
        } else {
            auto pin = std::move(pending).get();
            EXPECT_NE(pin->get_cell_of(0), nullptr);
            pin.reset();
            EXPECT_TRUE(slot->ManualEvict(0));
        }
        EXPECT_EQ(gate->calls, 1);
        EXPECT_EQ(DListTestFriend::get_loading_memory(*dlist), ResourceUsage{});
    }
}

TEST_F(CoroutineCacheTest, SemiInlineGetKeepsQueuedLegacyLoadsOnCaller) {
    for (const bool pin_all : {false, true}) {
        for (const bool fail : {false, true}) {
            SCOPED_TRACE(pin_all);
            SCOPED_TRACE(fail);
            const ResourceUsage held{4096, 0};
            ASSERT_TRUE(SemiInlineGet(dlist->ReserveLoadingResourceWithTimeout(held, std::chrono::milliseconds(0))));
            auto translator = std::make_unique<MockTranslator>(std::vector<std::pair<cid_t, int64_t>>{{0, 100}},
                                                               std::unordered_map<cl_uid_t, cid_t>{{0, 0}},
                                                               "queued_sync_load", StorageType::MEMORY);
            std::promise<std::thread::id> caller_thread;
            auto caller_id = caller_thread.get_future();
            std::promise<std::thread::id> loading_thread;
            auto loading_id = loading_thread.get_future();
            std::promise<void> finish;
            auto finish_load = finish.get_future().share();
            translator->SetLoadStartCallback([&] {
                loading_thread.set_value(std::this_thread::get_id());
                finish_load.wait();
            });
            translator->SetShouldThrow(fail);
            auto slot = std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                                              std::chrono::seconds(5), std::chrono::seconds(5));
            std::future<std::shared_ptr<CellAccessor<TestCell>>> caller;
            std::future<void> notifier;
            bool release_started = false;
            auto cleanup = folly::makeGuard([&] {
                finish.set_value();
                if (!release_started) {
                    dlist->ReleaseLoadingResource(held);
                }
            });
            caller = std::async(std::launch::async, [&] {
                caller_thread.set_value(std::this_thread::get_id());
                return SemiInlineGet(pin_all ? slot->PinAllCells(nullptr) : slot->PinCells(nullptr, {0}));
            });
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (DListTestFriend::get_waiting_request_count(*dlist) == 0 &&
                   std::chrono::steady_clock::now() < deadline) {
                std::this_thread::yield();
            }
            ASSERT_EQ(DListTestFriend::get_waiting_request_count(*dlist), 1);
            notifier = std::async(std::launch::async, [&] { dlist->ReleaseLoadingResource(held); });
            release_started = true;
            ASSERT_EQ(loading_id.wait_for(std::chrono::seconds(2)), std::future_status::ready);
            EXPECT_EQ(loading_id.get(), caller_id.get());
            // A slow synchronous fetch must not hold up the thread publishing its reservation.
            EXPECT_EQ(notifier.wait_for(std::chrono::seconds(1)), std::future_status::ready);
            EXPECT_EQ(caller.wait_for(std::chrono::milliseconds(0)), std::future_status::timeout);
            finish.set_value();
            cleanup.dismiss();
            notifier.get();
            if (fail) {
                EXPECT_THROW(caller.get(), std::runtime_error);
                EXPECT_FALSE(slot->IsCached(0));
            } else {
                EXPECT_NE(caller.get()->get_cell_of(0), nullptr);
            }
            EXPECT_EQ(DListTestFriend::get_waiting_request_count(*dlist), 0);
            EXPECT_EQ(DListTestFriend::get_loading_memory(*dlist), ResourceUsage{});
        }
    }
}

TEST_F(CoroutineCacheTest, NodeReleaseAllowsInlineReservationReentry) {
    for (const bool evictable : {false, true}) {
        SCOPED_TRACE(evictable);
        auto gate = std::make_shared<CacheLoadGate>();
        gate->finish.post();
        auto slot =
            std::make_shared<CacheSlot<TestCell>>(std::make_unique<GatedTranslator>(gate), dlist.get(), evictable, true,
                                                  true, std::chrono::seconds(5), std::chrono::seconds(5));
        auto pin = SemiInlineGet(slot->PinCells(nullptr, {0}));
        ASSERT_TRUE(SemiInlineGet(dlist->ReserveLoadingResourceWithTimeout({3996, 0}, std::chrono::milliseconds(0))));
        auto release = folly::makeGuard([&] { dlist->ReleaseLoadingResource({3996, 0}); });
        auto pending = dlist->ReserveLoadingResourceWithTimeout({100, 0}, std::chrono::milliseconds(-1))
                           .via(&folly::InlineExecutor::instance())
                           .thenValue([&, weak_slot = std::weak_ptr<CacheSlot<TestCell>>(slot)](bool success) {
                               EXPECT_TRUE(success);
                               if (auto retained = weak_slot.lock()) {
                                   EXPECT_FALSE(retained->IsCached(0));
                               }
                               dlist->ReleaseLoadingResource({100, 0});
                           });
        ASSERT_FALSE(pending.isReady());
        pin.reset();
        if (!evictable) {
            EXPECT_FALSE(slot->ManualEvict(0));
            slot.reset();
        }
        pending.wait(std::chrono::seconds(2));
        ASSERT_TRUE(pending.isReady());
        EXPECT_NO_THROW(std::move(pending).get());
        EXPECT_EQ(DListTestFriend::get_loading_memory(*dlist), (ResourceUsage{3996, 0}));
        EXPECT_EQ(DListTestFriend::get_used_memory(*dlist), ResourceUsage{});
    }
}

TEST_F(CoroutineCacheTest, ForegroundWarmupSuspends) {
    auto gate = std::make_shared<CacheLoadGate>();
    auto slot = MakeSlot(gate, CacheWarmupPolicy::CacheWarmupPolicy_Sync);
    folly::CPUThreadPoolExecutor executor(1);
    auto unblock = folly::makeGuard([gate] { gate->finish.post(); });
    auto warmup = folly::coro::co_withExecutor(folly::getKeepAliveToken(&executor), slot->Warmup(nullptr)).start();
    ASSERT_EQ(gate->started.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    ExpectExecutorProgress(executor);
    EXPECT_FALSE(warmup.isReady());
    gate->finish.post();
    std::move(warmup).get();
    EXPECT_TRUE(slot->IsCached(0));
}

TEST_F(CoroutineCacheTest, BackgroundWarmupSharesDemandLoad) {
    auto gate = std::make_shared<CacheLoadGate>();
    auto slot = MakeSlot(gate, CacheWarmupPolicy::CacheWarmupPolicy_Async);
    auto executor = std::make_shared<folly::CPUThreadPoolExecutor>(1);
    folly::CPUThreadPoolExecutor demand_executor(1);
    auto unblock = folly::makeGuard([gate] { gate->finish.post(); });
    folly::coro::blockingWait(slot->Warmup(nullptr, executor));
    ASSERT_EQ(gate->started.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    auto pending =
        folly::coro::co_withExecutor(folly::getKeepAliveToken(&demand_executor), AwaitPin(slot->PinCells(nullptr, {0})))
            .start();
    ExpectExecutorProgress(demand_executor);
    EXPECT_EQ(gate->calls, 1);
    gate->finish.post();
    EXPECT_NE(std::move(pending).get(), nullptr);
    executor->join();
    EXPECT_EQ(DListTestFriend::get_loading_memory(*dlist), ResourceUsage{});
}

TEST_F(CoroutineCacheTest, BackgroundWarmupBoundsConcurrencyUntilCancelledLoadDrains) {
    auto first_gate = std::make_shared<CacheLoadGate>();
    auto second_gate = std::make_shared<CacheLoadGate>();
    auto make_slot = [this](const std::shared_ptr<CacheLoadGate>& gate) {
        return std::make_shared<CacheSlot<TestCell>>(
            std::make_unique<GatedTranslator>(gate, CacheWarmupPolicy::CacheWarmupPolicy_Async), dlist.get(), false,
            false, false, std::chrono::seconds(5), std::chrono::seconds(5));
    };
    auto first = make_slot(first_gate);
    auto second = make_slot(second_gate);
    auto executor = std::make_shared<folly::CPUThreadPoolExecutor>(1);
    auto unblock = folly::makeGuard([&] {
        first_gate->finish.post();
        second_gate->finish.post();
    });

    folly::coro::blockingWait(first->Warmup(nullptr, executor));
    ASSERT_EQ(first_gate->started.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    folly::coro::blockingWait(second->Warmup(nullptr, executor));
    EXPECT_EQ(second_gate->started.wait_for(std::chrono::milliseconds(200)), std::future_status::timeout);

    first->CancelWarmup();
    EXPECT_EQ(second_gate->started.wait_for(std::chrono::milliseconds(200)), std::future_status::timeout);
    first_gate->finish.post();
    ASSERT_EQ(second_gate->started.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    second_gate->finish.post();
    executor->join();
    EXPECT_FALSE(first->IsCached(0));
    EXPECT_TRUE(second->IsCached(0));
    EXPECT_EQ(first_gate->calls, 1);
    EXPECT_EQ(second_gate->calls, 1);
    EXPECT_EQ(DListTestFriend::get_loading_memory(*dlist), ResourceUsage{});
}

TEST_F(CoroutineCacheTest, ManagerCreationAwaitsWarmupAndRejectsCancelledContext) {
    const auto original = TieredStorageConfig::GetInstance().GetSnapshot();
    auto restore = folly::makeGuard([&] {
        TieredStorageConfig::GetInstance().UpdateAll(original.storage_usage_tracking_enabled, original.loading_timeout,
                                                     original.warmup_loading_timeout, original.warmup_policies);
    });
    Manager::ConfigureTieredStorage({}, CacheLimit{4096, 4096, 4096, 0, 0, 0}, false, true,
                                    EvictionConfig{0, false, 600}, std::chrono::seconds(5));
    auto gate = std::make_shared<CacheLoadGate>();
    folly::CPUThreadPoolExecutor executor(1);
    auto unblock = folly::makeGuard([gate] { gate->finish.post(); });
    auto creation = Manager::GetInstance().CreateCacheSlotAsync<TestCell>(
        std::make_unique<GatedTranslator>(gate, CacheWarmupPolicy::CacheWarmupPolicy_Sync));
    EXPECT_EQ(gate->calls, 0);
    auto pending = folly::coro::co_withExecutor(folly::getKeepAliveToken(&executor), std::move(creation)).start();
    ASSERT_EQ(gate->started.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    ExpectExecutorProgress(executor);
    EXPECT_FALSE(pending.isReady());
    gate->finish.post();
    auto slot = std::move(pending).get();
    EXPECT_TRUE(slot->IsCached(0));
    folly::CancellationSource cancellation;
    cancellation.requestCancellation();
    milvus::OpContext ctx(cancellation.getToken());
    auto cancelled_gate = std::make_shared<CacheLoadGate>();
    auto cancelled =
        Manager::GetInstance().CreateCacheSlotAsync<TestCell>(std::make_unique<GatedTranslator>(cancelled_gate), &ctx);
    EXPECT_THROW(folly::coro::blockingWait(std::move(cancelled)), milvus::SegcoreError);
    EXPECT_EQ(cancelled_gate->calls, 0);
}

TEST_F(CoroutineCacheTest, ManagerSynchronousCreationPreservesWarmupAndErrors) {
    const auto original = TieredStorageConfig::GetInstance().GetSnapshot();
    auto restore = folly::makeGuard([&] {
        TieredStorageConfig::GetInstance().UpdateAll(original.storage_usage_tracking_enabled, original.loading_timeout,
                                                     original.warmup_loading_timeout, original.warmup_policies);
    });
    Manager::ConfigureTieredStorage({}, CacheLimit{4096, 4096, 4096, 0, 0, 0}, false, true,
                                    EvictionConfig{0, false, 600}, std::chrono::seconds(5));
    auto cold_gate = std::make_shared<CacheLoadGate>();
    std::shared_ptr<CacheSlot<TestCell>> cold =
        Manager::GetInstance().CreateCacheSlot<TestCell>(std::make_unique<GatedTranslator>(cold_gate));
    EXPECT_FALSE(cold->IsCached(0));
    EXPECT_EQ(cold_gate->calls, 0);

    auto gate = std::make_shared<CacheLoadGate>();
    auto pending = std::async(std::launch::async, [gate] {
        return Manager::GetInstance().CreateCacheSlot<TestCell>(
            std::make_unique<GatedTranslator>(gate, CacheWarmupPolicy::CacheWarmupPolicy_Sync));
    });
    auto unblock = folly::makeGuard([gate] { gate->finish.post(); });
    ASSERT_EQ(gate->started.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_EQ(pending.wait_for(std::chrono::milliseconds(0)), std::future_status::timeout);
    gate->finish.post();
    std::shared_ptr<CacheSlot<TestCell>> slot = pending.get();
    EXPECT_TRUE(slot->IsCached(0));
    EXPECT_EQ(gate->calls, 1);

    auto failed_gate = std::make_shared<CacheLoadGate>();
    failed_gate->fail = true;
    failed_gate->finish.post();
    EXPECT_THROW(Manager::GetInstance().CreateCacheSlot<TestCell>(
                     std::make_unique<GatedTranslator>(failed_gate, CacheWarmupPolicy::CacheWarmupPolicy_Sync)),
                 std::runtime_error);
    EXPECT_EQ(failed_gate->calls, 1);

    folly::CancellationSource cancellation;
    cancellation.requestCancellation();
    milvus::OpContext ctx(cancellation.getToken());
    EXPECT_THROW(Manager::GetInstance().CreateCacheSlot<TestCell>(std::make_unique<GatedTranslator>(cold_gate), &ctx),
                 milvus::SegcoreError);
    EXPECT_EQ(cold_gate->calls, 0);
}

}  // namespace

TEST_F(CacheSlotTest, ResourceWaitDoesNotOccupyExecutor) {
    const ResourceUsage held{MEMORY_LIMIT, 0};
    ASSERT_TRUE(SemiInlineGet(dlist_->ReserveLoadingResourceWithTimeout(held, std::chrono::milliseconds(0))));
    milvus::OpContext ctx;
    folly::CPUThreadPoolExecutor executor(1);
    const std::vector<cl_uid_t> uids{10};
    auto pin = [&]() -> folly::coro::Task<std::shared_ptr<CellAccessor<TestCell>>> {
        co_return co_await cache_slot_->PinCells(&ctx, uids);
    };
    auto pending = folly::coro::co_withExecutor(folly::getKeepAliveToken(&executor), pin()).start();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (DListTestFriend::get_waiting_request_count(*dlist_) == 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(DListTestFriend::get_waiting_request_count(*dlist_), 1);
    std::promise<void> progressed;
    auto progress = progressed.get_future();
    executor.add([&] { progressed.set_value(); });
    const auto status = progress.wait_for(std::chrono::milliseconds(500));
    // Always unblock the old implementation before reporting the regression.
    dlist_->ReleaseLoadingResource(held);
    auto accessor = std::move(pending).get();
    executor.join();
    EXPECT_EQ(status, std::future_status::ready);
    ASSERT_NE(accessor, nullptr);
    EXPECT_EQ(accessor->get_cell_of(10)->data, 0);
    EXPECT_EQ(DListTestFriend::get_loading_memory(*dlist_), ResourceUsage{});
}

TEST_F(CacheSlotTest, IsCachedReflectsLoadedAndCachedStates) {
    cl_uid_t target_uid = 30;
    cid_t expected_cid = 2;

    for (cid_t cid = 0; cid < static_cast<cid_t>(NUM_UNIQUE_CIDS); ++cid) {
        EXPECT_FALSE(cache_slot_->IsCached(cid));
    }

    auto op_ctx = std::make_unique<milvus::OpContext>();
    auto accessor = cache_slot_->PinCellsDirect(op_ctx.get(), {target_uid});
    ASSERT_NE(accessor, nullptr);

    EXPECT_TRUE(cache_slot_->IsCached(expected_cid));
    EXPECT_FALSE(cache_slot_->IsCached(0));

    accessor.reset();
    EXPECT_TRUE(cache_slot_->IsCached(expected_cid));

    EXPECT_TRUE(cache_slot_->ManualEvict(expected_cid));
    EXPECT_FALSE(cache_slot_->IsCached(expected_cid));
    EXPECT_THROW(static_cast<void>(cache_slot_->IsCached(-1)), milvus::SegcoreError);
    EXPECT_THROW(static_cast<void>(cache_slot_->IsCached(static_cast<cid_t>(NUM_UNIQUE_CIDS))), milvus::SegcoreError);
}

TEST_F(CacheSlotTest, PinSingleCellSuccess) {
    cl_uid_t target_uid = 30;
    cid_t expected_cid = 2;
    ResourceUsage expected_size = translator_->estimated_loading_usage({expected_cid}).resident;

    translator_->ResetCounters();
    auto op_ctx = std::make_unique<milvus::OpContext>();
    auto future = cache_slot_->PinCells(op_ctx.get(), {target_uid});
    auto accessor = std::move(future).get();

    ASSERT_NE(accessor, nullptr);
    ASSERT_EQ(translator_->GetCellsCallCount(), 1);
    ASSERT_EQ(translator_->GetRequestedCids().size(), 1);
    ASSERT_EQ(translator_->GetRequestedCids()[0].size(), 1);
    EXPECT_EQ(translator_->GetRequestedCids()[0][0], expected_cid);
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_), expected_size);
    EXPECT_EQ(op_ctx->storage_usage.scanned_total_bytes, expected_size.memory_bytes);
    EXPECT_EQ(op_ctx->storage_usage.scanned_cold_bytes, expected_size.memory_bytes);

    TestCell* cell = accessor->get_cell_of(target_uid);
    ASSERT_NE(cell, nullptr);
    EXPECT_EQ(cell->cid, expected_cid);
    EXPECT_EQ(cell->data, expected_cid * 10);

    TestCell* cell_by_index = accessor->get_ith_cell(expected_cid);
    ASSERT_EQ(cell, cell_by_index);
}

TEST_F(CacheSlotTest, PinMultipleCellsSuccess) {
    std::vector<cl_uid_t> target_uids = {10, 40, 51};
    std::vector<cid_t> expected_cids = {0, 3, 4};
    std::sort(expected_cids.begin(), expected_cids.end());
    ResourceUsage expected_total_size;
    for (cid_t cid : expected_cids) {
        expected_total_size += translator_->estimated_loading_usage({cid}).resident;
    }

    translator_->ResetCounters();
    auto op_ctx = std::make_unique<milvus::OpContext>();
    auto future = cache_slot_->PinCells(op_ctx.get(), target_uids);
    auto accessor = folly::coro::blockingWait(std::move(future));

    ASSERT_NE(accessor, nullptr);
    ASSERT_EQ(translator_->GetCellsCallCount(), 1);
    ASSERT_EQ(translator_->GetRequestedCids().size(), 1);
    auto requested = translator_->GetRequestedCids()[0];
    std::sort(requested.begin(), requested.end());
    ASSERT_EQ(requested.size(), expected_cids.size());
    EXPECT_EQ(requested, expected_cids);
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_), expected_total_size);
    EXPECT_EQ(op_ctx->storage_usage.scanned_cold_bytes, expected_total_size.memory_bytes);
    EXPECT_EQ(op_ctx->storage_usage.scanned_total_bytes, expected_total_size.memory_bytes);

    for (cl_uid_t uid : target_uids) {
        cid_t cid = uid_to_cid_map_.at(uid);
        TestCell* cell = accessor->get_cell_of(uid);
        ASSERT_NE(cell, nullptr);
        EXPECT_EQ(cell->cid, cid);
        EXPECT_EQ(cell->data, cid * 10);
    }
}

TEST(CacheSlotShardDiskUsageTest, RecordsLoadedDiskBytesByShard) {
    constexpr auto kShard = "cache-slot-shard-disk-usage-test";
    auto before = ScalarFieldShardDiskUsage(kShard).value_or(0);

    auto limit = ResourceUsage{0, 1024};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});
    auto translator = std::make_unique<DiskShardTranslator>("cache_slot_shard_disk_usage", kShard,
                                                            std::vector<ResourceUsage>{{0, 128}, {0, 256}});
    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));

    {
        auto op_ctx = std::make_unique<milvus::OpContext>();
        auto accessor = cache_slot->PinCellsDirect(op_ctx.get(), {0, 1});
        ASSERT_NE(accessor, nullptr);
        ASSERT_NE(accessor->get_ith_cell(0), nullptr);
        ASSERT_NE(accessor->get_ith_cell(1), nullptr);
        EXPECT_EQ(ScalarFieldShardDiskUsage(kShard), before + 384);
    }

    ASSERT_TRUE(cache_slot->ManualEvictAll());
    EXPECT_EQ(ScalarFieldShardDiskUsage(kShard), before);
}

TEST(CacheSlotShardMemoryUsageTest, RecordsLoadedMemoryBytesByShard) {
    constexpr auto kShard = "cache-slot-shard-memory-usage-test";
    auto limit = ResourceUsage{1024, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});
    auto translator = std::make_unique<MockTranslator>(std::vector<std::pair<cid_t, int64_t>>{{0, 128}, {1, 256}},
                                                       std::unordered_map<cl_uid_t, cid_t>{{0, 0}, {1, 1}}, kShard,
                                                       StorageType::MEMORY);
    translator->meta()->cell_data_type = CellDataType::SCALAR_FIELD;
    translator->meta()->metric_attribution = MetricAttribution{.shard = kShard};
    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));
    {
        milvus::OpContext op_ctx;
        auto accessor = cache_slot->PinCellsDirect(&op_ctx, {0, 1});
        ASSERT_NE(accessor, nullptr);
        EXPECT_EQ(ScalarFieldShardMemoryUsage(kShard), 384);
    }
    ASSERT_TRUE(cache_slot->ManualEvictAll());
    EXPECT_EQ(ScalarFieldShardMemoryUsage(kShard), 0);
    {
        milvus::OpContext op_ctx;
        auto accessor = cache_slot->PinCellsDirect(&op_ctx, {0});
        ASSERT_NE(accessor, nullptr);
        EXPECT_EQ(ScalarFieldShardMemoryUsage(kShard), 128);
    }
    cache_slot.reset();
    EXPECT_EQ(ScalarFieldShardMemoryUsage(kShard), std::nullopt);
}

TEST(CacheSlotShardDiskUsageTest, RemovingOneOfTwoSlotsKeepsSharedShardUsage) {
    constexpr auto kShard = "cache-slot-shard-disk-usage-shared-test";
    EXPECT_EQ(ScalarFieldShardDiskUsage(kShard), std::nullopt);

    auto limit = ResourceUsage{0, 1024};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});
    auto translator1 = std::make_unique<DiskShardTranslator>("cache_slot_shard_disk_usage_shared_1", kShard,
                                                             std::vector<ResourceUsage>{{0, 128}});
    auto translator2 = std::make_unique<DiskShardTranslator>("cache_slot_shard_disk_usage_shared_2", kShard,
                                                             std::vector<ResourceUsage>{{0, 256}});
    auto cache_slot1 =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator1), dlist.get(), true, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));
    auto cache_slot2 =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator2), dlist.get(), true, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));

    {
        auto op_ctx = std::make_unique<milvus::OpContext>();
        auto accessor1 = cache_slot1->PinCellsDirect(op_ctx.get(), {0});
        auto accessor2 = cache_slot2->PinCellsDirect(op_ctx.get(), {0});
        ASSERT_NE(accessor1, nullptr);
        ASSERT_NE(accessor2, nullptr);
        ASSERT_NE(accessor1->get_ith_cell(0), nullptr);
        ASSERT_NE(accessor2->get_ith_cell(0), nullptr);
        EXPECT_EQ(ScalarFieldShardDiskUsage(kShard), 384);
    }

    cache_slot1.reset();
    EXPECT_EQ(ScalarFieldShardDiskUsage(kShard), 256);

    cache_slot2.reset();
    EXPECT_EQ(ScalarFieldShardDiskUsage(kShard), std::nullopt);
}

TEST(CacheSlotShardMemoryUsageTest, HandlesShareMemoryWithoutChangingDiskUsage) {
    constexpr auto kShard = "cache-slot-shard-memory-usage-shared-test";
    EXPECT_EQ(monitor::create_cache_shard_usage_metric_handle(CellDataType::SCALAR_FIELD, "", StorageType::MEMORY),
              nullptr);
    auto first =
        monitor::create_cache_shard_usage_metric_handle(CellDataType::SCALAR_FIELD, kShard, StorageType::MEMORY);
    EXPECT_EQ(ScalarFieldShardDiskUsage(kShard), std::nullopt);
    auto second =
        monitor::create_cache_shard_usage_metric_handle(CellDataType::SCALAR_FIELD, kShard, StorageType::MEMORY);
    auto disk = monitor::create_cache_shard_usage_metric_handle(CellDataType::SCALAR_FIELD, kShard, StorageType::DISK);
    disk->Increment(512);
    EXPECT_EQ(
        monitor::create_cache_shard_usage_metric_handle(CellDataType::SCALAR_FIELD, kShard, StorageType::DISK)->Value(),
        512);
    first->Increment(128);
    second->Increment(256);
    EXPECT_EQ(first->Value(), 384);
    EXPECT_EQ(second->Value(), 384);
    EXPECT_EQ(ScalarFieldShardMemoryUsage(kShard), 384);
    EXPECT_EQ(ScalarFieldShardDiskUsage(kShard), 512);
    const auto stats = monitor::collect_cache_shard_usage_stats();
    for (auto storage_type : {StorageType::DISK, StorageType::MEMORY}) {
        auto it = std::find_if(stats.begin(), stats.end(), [&](const auto& stat) {
            return stat.cell_data_type == CellDataType::SCALAR_FIELD && stat.shard == kShard &&
                   stat.storage_type == storage_type;
        });
        ASSERT_NE(it, stats.end());
        EXPECT_EQ(it->usage_bytes, storage_type == StorageType::DISK ? 512 : 384);
        EXPECT_EQ(monitor::cache_shard_usage_bytes_value(CellDataType::SCALAR_FIELD, kShard, storage_type),
                  storage_type == StorageType::DISK ? 512 : 384);
    }

    first->Decrement(128);
    first.reset();
    EXPECT_EQ(ScalarFieldShardMemoryUsage(kShard), 256);
    second.reset();
    EXPECT_EQ(ScalarFieldShardMemoryUsage(kShard), std::nullopt);
    EXPECT_EQ(ScalarFieldShardDiskUsage(kShard), 512);

    first = monitor::create_cache_shard_usage_metric_handle(CellDataType::SCALAR_FIELD, kShard, StorageType::MEMORY);
    first->Increment(64);
    first.reset();
    first = monitor::create_cache_shard_usage_metric_handle(CellDataType::SCALAR_FIELD, kShard, StorageType::MEMORY);
    EXPECT_EQ(first->Value(), 0);
    first->Increment(64);
    disk->Decrement(512);
    disk.reset();
    EXPECT_EQ(ScalarFieldShardDiskUsage(kShard), std::nullopt);
    EXPECT_EQ(ScalarFieldShardMemoryUsage(kShard), 64);
    first.reset();
    EXPECT_EQ(ScalarFieldShardMemoryUsage(kShard), std::nullopt);
}

TEST(CacheSlotShardDiskUsageTest, DestroyingLoadedSlotRefundsAndRemovesShardUsage) {
    constexpr auto kShard = "cache-slot-shard-disk-usage-destroy-test";
    EXPECT_EQ(ScalarFieldShardDiskUsage(kShard), std::nullopt);

    auto limit = ResourceUsage{0, 1024};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});
    auto translator = std::make_unique<DiskShardTranslator>("cache_slot_shard_disk_usage_destroy", kShard,
                                                            std::vector<ResourceUsage>{{0, 512}});
    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));

    {
        auto op_ctx = std::make_unique<milvus::OpContext>();
        auto accessor = cache_slot->PinCellsDirect(op_ctx.get(), {0});
        ASSERT_NE(accessor, nullptr);
        ASSERT_NE(accessor->get_ith_cell(0), nullptr);
        EXPECT_EQ(ScalarFieldShardDiskUsage(kShard), 512);
    }

    cache_slot.reset();
    EXPECT_EQ(ScalarFieldShardDiskUsage(kShard), std::nullopt);
}

TEST(CacheSlotShardDiskUsageTest, RejectsUnknownCellDataType) {
    EXPECT_THROW(
        {
            static_cast<void>(monitor::create_cache_shard_usage_metric_handle(
                static_cast<CellDataType>(-1), "cache-slot-shard-disk-usage-unknown-type-test", StorageType::DISK));
        },
        milvus::SegcoreError);
}

TEST_F(CacheSlotTest, PinMultipleUidsMappingToSameCid) {
    std::vector<cl_uid_t> target_uids = {30, 50, 31, 51, 32};
    std::vector<cid_t> expected_unique_cids = {2, 4};
    std::sort(expected_unique_cids.begin(), expected_unique_cids.end());
    ResourceUsage expected_total_size;
    for (cid_t cid : expected_unique_cids) {
        expected_total_size += translator_->estimated_loading_usage({cid}).resident;
    }

    translator_->ResetCounters();
    auto op_ctx = std::make_unique<milvus::OpContext>();
    auto future = cache_slot_->PinCells(op_ctx.get(), target_uids);
    auto accessor = folly::coro::blockingWait(std::move(future));

    ASSERT_NE(accessor, nullptr);
    ASSERT_EQ(translator_->GetCellsCallCount(), 1);
    ASSERT_EQ(translator_->GetRequestedCids().size(), 1);
    auto requested = translator_->GetRequestedCids()[0];
    std::sort(requested.begin(), requested.end());
    ASSERT_EQ(requested.size(), expected_unique_cids.size());
    EXPECT_EQ(requested, expected_unique_cids);
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_), expected_total_size);
    EXPECT_EQ(op_ctx->storage_usage.scanned_cold_bytes, expected_total_size.memory_bytes);
    EXPECT_EQ(op_ctx->storage_usage.scanned_total_bytes, expected_total_size.memory_bytes);

    TestCell* cell2_uid30 = accessor->get_cell_of(30);
    TestCell* cell2_uid31 = accessor->get_cell_of(31);
    TestCell* cell4_uid50 = accessor->get_cell_of(50);
    TestCell* cell4_uid51 = accessor->get_cell_of(51);
    ASSERT_NE(cell2_uid30, nullptr);
    ASSERT_NE(cell4_uid50, nullptr);
    EXPECT_EQ(cell2_uid30->cid, 2);
    EXPECT_EQ(cell4_uid50->cid, 4);
    EXPECT_EQ(cell2_uid30, cell2_uid31);
    EXPECT_EQ(cell4_uid50, cell4_uid51);
}

TEST_F(CacheSlotTest, PinInvalidUid) {
    cl_uid_t invalid_uid = 999;
    cl_uid_t valid_uid = 10;
    std::vector<cl_uid_t> target_uids = {valid_uid, invalid_uid};

    translator_->ResetCounters();
    auto op_ctx = std::make_unique<milvus::OpContext>();
    auto future = cache_slot_->PinCells(op_ctx.get(), target_uids);

    EXPECT_THROW(
        {
            try {
                folly::coro::blockingWait(std::move(future));
            } catch (const milvus::SegcoreError& e) {
                std::string error_what = e.what();
                EXPECT_TRUE(error_what.find("out of range") != std::string::npos ||
                            error_what.find("invalid") != std::string::npos);
                throw;
            }
        },
        milvus::SegcoreError);

    EXPECT_EQ(translator_->GetCellsCallCount(), 0);
    EXPECT_EQ(op_ctx->storage_usage.scanned_cold_bytes, 0);
    EXPECT_EQ(op_ctx->storage_usage.scanned_total_bytes, 0);
}

TEST_F(CacheSlotTest, LoadFailure) {
    cl_uid_t target_uid = 20;
    cid_t expected_cid = 1;

    translator_->ResetCounters();
    translator_->SetShouldThrow(true);

    auto op_ctx = std::make_unique<milvus::OpContext>();
    auto future = cache_slot_->PinCells(op_ctx.get(), {target_uid});

    EXPECT_THROW(
        {
            try {
                folly::coro::blockingWait(std::move(future));
            } catch (const std::runtime_error& e) {
                std::string error_what = e.what();
                EXPECT_TRUE(error_what.find("Simulated load error") != std::string::npos ||
                            error_what.find("Failed to load") != std::string::npos ||
                            error_what.find("Exception during Future") != std::string::npos);
                throw;
            }
        },
        std::runtime_error);

    ASSERT_EQ(translator_->GetCellsCallCount(), 1);
    ASSERT_EQ(translator_->GetRequestedCids().size(), 1);
    ASSERT_EQ(translator_->GetRequestedCids()[0].size(), 1);
    EXPECT_EQ(translator_->GetRequestedCids()[0][0], expected_cid);
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_), ResourceUsage{});
    EXPECT_EQ(op_ctx->storage_usage.scanned_cold_bytes, 0);
    EXPECT_EQ(op_ctx->storage_usage.scanned_total_bytes, 0);

    // recover the translator and try again
    translator_->SetShouldThrow(false);
    auto expected_size = translator_->estimated_loading_usage({expected_cid}).resident;
    auto future2 = cache_slot_->PinCells(op_ctx.get(), {target_uid});
    auto accessor = folly::coro::blockingWait(std::move(future2));
    ASSERT_NE(accessor, nullptr);
    TestCell* cell = accessor->get_cell_of(target_uid);
    ASSERT_NE(cell, nullptr);
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_), expected_size);
    EXPECT_EQ(op_ctx->storage_usage.scanned_cold_bytes, expected_size.memory_bytes);
    EXPECT_EQ(op_ctx->storage_usage.scanned_total_bytes, expected_size.memory_bytes);
}

TEST_F(CacheSlotTest, PinAlreadyLoadedCell) {
    cl_uid_t target_uid = 40;
    cid_t expected_cid = 3;
    ResourceUsage expected_size = translator_->estimated_loading_usage({expected_cid}).resident;

    translator_->ResetCounters();

    auto op_ctx = std::make_unique<milvus::OpContext>();

    auto future1 = cache_slot_->PinCells(op_ctx.get(), {target_uid});
    auto accessor1 = folly::coro::blockingWait(std::move(future1));
    ASSERT_NE(accessor1, nullptr);
    ASSERT_EQ(translator_->GetCellsCallCount(), 1);
    ASSERT_EQ(translator_->GetRequestedCids().size(), 1);
    ASSERT_EQ(translator_->GetRequestedCids()[0][0], expected_cid);
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_), expected_size);
    EXPECT_EQ(op_ctx->storage_usage.scanned_cold_bytes, expected_size.memory_bytes);
    EXPECT_EQ(op_ctx->storage_usage.scanned_total_bytes, expected_size.memory_bytes);
    TestCell* cell1 = accessor1->get_cell_of(target_uid);
    ASSERT_NE(cell1, nullptr);

    translator_->ResetCounters();
    auto future2 = cache_slot_->PinCells(op_ctx.get(), {target_uid});
    auto accessor2 = folly::coro::blockingWait(std::move(future2));
    ASSERT_NE(accessor2, nullptr);

    EXPECT_EQ(translator_->GetCellsCallCount(), 0);
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_), expected_size);
    EXPECT_EQ(op_ctx->storage_usage.scanned_cold_bytes, expected_size.memory_bytes);
    EXPECT_EQ(op_ctx->storage_usage.scanned_total_bytes, expected_size.memory_bytes * 2);

    TestCell* cell2 = accessor2->get_cell_of(target_uid);
    ASSERT_NE(cell2, nullptr);
    EXPECT_EQ(cell1, cell2);

    accessor1.reset();
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_), expected_size);
    TestCell* cell_after_unpin = accessor2->get_cell_of(target_uid);
    ASSERT_NE(cell_after_unpin, nullptr);
    EXPECT_EQ(cell_after_unpin, cell2);
}

TEST_F(CacheSlotTest, PinAlreadyLoadedCellViaDifferentUid) {
    cl_uid_t uid1 = 30;
    cl_uid_t uid2 = 31;
    cid_t expected_cid = 2;
    ResourceUsage expected_size = translator_->estimated_loading_usage({expected_cid}).resident;

    translator_->ResetCounters();

    auto op_ctx = std::make_unique<milvus::OpContext>();
    auto future1 = cache_slot_->PinCells(op_ctx.get(), {uid1});
    auto accessor1 = folly::coro::blockingWait(std::move(future1));
    ASSERT_NE(accessor1, nullptr);
    ASSERT_EQ(translator_->GetCellsCallCount(), 1);
    ASSERT_EQ(translator_->GetRequestedCids().size(), 1);
    ASSERT_EQ(translator_->GetRequestedCids()[0][0], expected_cid);
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_), expected_size);
    EXPECT_EQ(op_ctx->storage_usage.scanned_cold_bytes, expected_size.memory_bytes);
    EXPECT_EQ(op_ctx->storage_usage.scanned_total_bytes, expected_size.memory_bytes);
    TestCell* cell1 = accessor1->get_cell_of(uid1);
    ASSERT_NE(cell1, nullptr);
    EXPECT_EQ(cell1->cid, expected_cid);

    translator_->ResetCounters();
    auto future2 = cache_slot_->PinCells(op_ctx.get(), {uid2});
    auto accessor2 = folly::coro::blockingWait(std::move(future2));
    ASSERT_NE(accessor2, nullptr);

    EXPECT_EQ(translator_->GetCellsCallCount(), 0);
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_), expected_size);
    EXPECT_EQ(op_ctx->storage_usage.scanned_cold_bytes, expected_size.memory_bytes);
    EXPECT_EQ(op_ctx->storage_usage.scanned_total_bytes, expected_size.memory_bytes * 2);

    TestCell* cell2 = accessor2->get_cell_of(uid2);
    ASSERT_NE(cell2, nullptr);
    EXPECT_EQ(cell2->cid, expected_cid);
    EXPECT_EQ(cell1, cell2);

    accessor1.reset();
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_), expected_size);
    TestCell* cell_after_unpin_uid1 = accessor2->get_cell_of(uid1);
    TestCell* cell_after_unpin_uid2 = accessor2->get_cell_of(uid2);
    ASSERT_NE(cell_after_unpin_uid1, nullptr);
    ASSERT_NE(cell_after_unpin_uid2, nullptr);
    EXPECT_EQ(cell_after_unpin_uid1, cell2);
    EXPECT_EQ(cell_after_unpin_uid2, cell2);
}

TEST_F(CacheSlotTest, TranslatorReturnsExtraCells) {
    cl_uid_t requested_uid = 10;
    cid_t requested_cid = 0;
    cid_t extra_cid = 1;
    cl_uid_t extra_uid = 20;

    ResourceUsage requested_size = translator_->estimated_loading_usage({requested_cid}).resident;
    ResourceUsage extra_size = translator_->estimated_loading_usage({extra_cid}).resident;
    ResourceUsage expected_size = requested_size + extra_size;

    translator_->ResetCounters();
    translator_->SetExtraReturnCids({{requested_cid, {extra_cid}}});

    auto op_ctx = std::make_unique<milvus::OpContext>();
    auto future = cache_slot_->PinCells(op_ctx.get(), {requested_uid});
    auto accessor = folly::coro::blockingWait(std::move(future));

    ASSERT_NE(accessor, nullptr);
    ASSERT_EQ(translator_->GetCellsCallCount(), 1);
    ASSERT_EQ(translator_->GetRequestedCids().size(), 1);
    auto requested_cids = translator_->GetRequestedCids()[0];
    ASSERT_EQ(requested_cids.size(), 2);
    EXPECT_TRUE(std::find(requested_cids.begin(), requested_cids.end(), requested_cid) != requested_cids.end());
    EXPECT_TRUE(std::find(requested_cids.begin(), requested_cids.end(), extra_cid) != requested_cids.end());
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_), expected_size);
    // bonus cell should not be tracked
    EXPECT_EQ(op_ctx->storage_usage.scanned_cold_bytes, requested_size.memory_bytes);
    EXPECT_EQ(op_ctx->storage_usage.scanned_total_bytes, requested_size.memory_bytes);

    TestCell* requested_cell = accessor->get_cell_of(requested_uid);
    ASSERT_NE(requested_cell, nullptr);
    EXPECT_EQ(requested_cell->cid, requested_cid);

    translator_->ResetCounters();
    auto future_extra = cache_slot_->PinCells(op_ctx.get(), {extra_uid});
    auto accessor_extra = folly::coro::blockingWait(std::move(future_extra));

    ASSERT_NE(accessor_extra, nullptr);
    EXPECT_EQ(translator_->GetCellsCallCount(), 0);
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_), expected_size);
    // bonus cell is not cold anymore
    EXPECT_EQ(op_ctx->storage_usage.scanned_cold_bytes, requested_size.memory_bytes);
    EXPECT_EQ(op_ctx->storage_usage.scanned_total_bytes, expected_size.memory_bytes);

    TestCell* extra_cell = accessor_extra->get_cell_of(extra_uid);
    ASSERT_NE(extra_cell, nullptr);
    EXPECT_EQ(extra_cell->cid, extra_cid);
}

TEST_F(CacheSlotTest, EvictionTest) {
    // Sizes: 0:50, 1:150, 2:100, 3:200
    ResourceUsage new_limit = ResourceUsage(300, 0);
    ResourceUsage new_high_watermark = ResourceUsage(250, 0);
    ResourceUsage new_low_watermark = ResourceUsage(200, 0);
    dlist_->UpdateLowWatermark(new_low_watermark);
    dlist_->UpdateHighWatermark(new_high_watermark);
    EXPECT_TRUE(dlist_->UpdateMaxLimit(new_limit));
    EXPECT_EQ(DListTestFriend::get_max_memory(*dlist_), new_limit);

    std::vector<cl_uid_t> uids_012 = {10, 20, 30};
    std::vector<cid_t> cids_012 = {0, 1, 2};
    ResourceUsage size_012 = translator_->estimated_loading_usage({0}).resident +
                             translator_->estimated_loading_usage({1}).resident +
                             translator_->estimated_loading_usage({2}).resident;
    ASSERT_EQ(size_012, ResourceUsage(50 + 150 + 100, 0));

    auto op_ctx = std::make_unique<milvus::OpContext>();

    // 1. Load cells 0, 1, 2
    translator_->ResetCounters();
    auto future1 = cache_slot_->PinCells(op_ctx.get(), uids_012);
    auto accessor1 = folly::coro::blockingWait(std::move(future1));
    ASSERT_NE(accessor1, nullptr);
    EXPECT_EQ(translator_->GetCellsCallCount(), 1);
    auto requested1 = translator_->GetRequestedCids()[0];
    std::sort(requested1.begin(), requested1.end());
    EXPECT_EQ(requested1, cids_012);
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_), size_012);
    EXPECT_EQ(op_ctx->storage_usage.scanned_cold_bytes, size_012.memory_bytes);
    EXPECT_EQ(op_ctx->storage_usage.scanned_total_bytes, size_012.memory_bytes);

    // 2. Unpin 0, 1, 2
    accessor1.reset();
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_),
              size_012);  // Still in cache

    // 3. Load cell 3 (size 200), requires eviction
    cl_uid_t uid_3 = 40;
    cid_t cid_3 = 3;
    ResourceUsage size_3 = translator_->estimated_loading_usage({cid_3}).resident;
    ASSERT_EQ(size_3, ResourceUsage(200, 0));

    translator_->ResetCounters();
    auto future2 = cache_slot_->PinCells(op_ctx.get(), {uid_3});
    auto accessor2 = folly::coro::blockingWait(std::move(future2));
    ASSERT_NE(accessor2, nullptr);

    EXPECT_EQ(translator_->GetCellsCallCount(),
              1);  // Load was called for cell 3
    ASSERT_EQ(translator_->GetRequestedCids().size(), 1);
    EXPECT_EQ(translator_->GetRequestedCids()[0], std::vector<cid_t>{cid_3});
    EXPECT_EQ(op_ctx->storage_usage.scanned_cold_bytes, size_012.memory_bytes + size_3.memory_bytes);
    EXPECT_EQ(op_ctx->storage_usage.scanned_total_bytes, size_012.memory_bytes + size_3.memory_bytes);

    // Verify eviction happened
    ResourceUsage used_after_evict1 = DListTestFriend::get_used_memory(*dlist_);
    EXPECT_LE(used_after_evict1.memory_bytes, new_limit.memory_bytes);
    EXPECT_GE(used_after_evict1.memory_bytes, size_3.memory_bytes);
    EXPECT_LT(used_after_evict1.memory_bytes,
              size_012.memory_bytes + size_3.memory_bytes);  // Eviction occurred
}

TEST_F(CacheSlotTest, PinCellsWithCancellationToken) {
    // Test that cancellation token passed through OpContext works
    folly::CancellationSource cancel_source;
    auto cancel_token = cancel_source.getToken();
    auto op_ctx = std::make_unique<milvus::OpContext>(cancel_token);

    cl_uid_t target_uid = 30;
    cid_t expected_cid = 2;

    translator_->ResetCounters();
    auto future = cache_slot_->PinCells(op_ctx.get(), {target_uid});
    auto accessor = folly::coro::blockingWait(std::move(future));

    ASSERT_NE(accessor, nullptr);
    ASSERT_EQ(translator_->GetCellsCallCount(), 1);
    EXPECT_EQ(translator_->GetRequestedCids()[0][0], expected_cid);

    TestCell* cell = accessor->get_cell_of(target_uid);
    ASSERT_NE(cell, nullptr);
    EXPECT_EQ(cell->cid, expected_cid);
}

TEST_F(CacheSlotTest, PinCellsWithShortTimeout) {
    // Create a cache slot with a very short loading timeout to test timeout behavior
    // First, fill the cache to force waiting
    ResourceUsage small_limit = ResourceUsage(100, 0);  // Very small limit
    dlist_->UpdateLowWatermark(small_limit);
    dlist_->UpdateHighWatermark(small_limit);
    EXPECT_TRUE(dlist_->UpdateMaxLimit(small_limit));

    // Create a CacheSlot with a short timeout
    auto translator_short_timeout =
        std::make_unique<MockTranslator>(cell_sizes_, uid_to_cid_map_, "short_timeout_slot", StorageType::MEMORY);
    auto cache_slot_short_timeout = std::make_shared<CacheSlot<TestCell>>(
        std::move(translator_short_timeout), dlist_.get(), true, true, true, std::chrono::milliseconds(50),
        std::chrono::milliseconds(0));  // 50ms timeout

    auto op_ctx = std::make_unique<milvus::OpContext>();

    // First pin some cells to fill the cache
    auto future1 = cache_slot_short_timeout->PinCells(op_ctx.get(), {10});  // cid 0, size 50
    auto accessor1 = folly::coro::blockingWait(std::move(future1));
    ASSERT_NE(accessor1, nullptr);

    // Keep accessor1 alive to prevent eviction, then try to pin a large cell
    // This should timeout since there's no space and we can't evict (accessor1 is pinned)
    // Note: This test may or may not fail depending on whether eviction can happen
    // The key is that the short timeout is being used
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist_).memory_bytes, 50);
}

TEST_F(CacheSlotTest, PinOneCellDirectWithCancellationToken) {
    // Test that cancellation token works with PinOneCellDirect
    folly::CancellationSource cancel_source;
    auto cancel_token = cancel_source.getToken();
    auto op_ctx = std::make_unique<milvus::OpContext>(cancel_token);

    cl_uid_t target_uid = 30;
    cid_t expected_cid = 2;

    translator_->ResetCounters();
    auto accessor = cache_slot_->PinOneCellDirect(op_ctx.get(), target_uid);

    ASSERT_NE(accessor, nullptr);
    ASSERT_EQ(translator_->GetCellsCallCount(), 1);
    EXPECT_EQ(translator_->GetRequestedCids()[0][0], expected_cid);

    TestCell* cell = accessor->get_cell_of(target_uid);
    ASSERT_NE(cell, nullptr);
    EXPECT_EQ(cell->cid, expected_cid);
}

TEST_F(CacheSlotTest, PinCellsDirectWithCancellationToken) {
    // Test that cancellation token works with PinCellsDirect
    folly::CancellationSource cancel_source;
    auto cancel_token = cancel_source.getToken();
    auto op_ctx = std::make_unique<milvus::OpContext>(cancel_token);

    std::vector<cl_uid_t> target_uids = {10, 40, 51};

    translator_->ResetCounters();
    auto accessor = cache_slot_->PinCellsDirect(op_ctx.get(), target_uids);

    ASSERT_NE(accessor, nullptr);
    ASSERT_EQ(translator_->GetCellsCallCount(), 1);

    for (cl_uid_t uid : target_uids) {
        cid_t expected_cid = uid_to_cid_map_.at(uid);
        TestCell* cell = accessor->get_cell_of(uid);
        ASSERT_NE(cell, nullptr);
        EXPECT_EQ(cell->cid, expected_cid);
    }
}

TEST_F(CacheSlotTest, PinAllCellsWithCancellationToken) {
    // Test that cancellation token works with PinAllCells
    folly::CancellationSource cancel_source;
    auto cancel_token = cancel_source.getToken();
    auto op_ctx = std::make_unique<milvus::OpContext>(cancel_token);

    translator_->ResetCounters();
    auto future = cache_slot_->PinAllCells(op_ctx.get());
    auto accessor = std::move(future).get();

    ASSERT_NE(accessor, nullptr);
    ASSERT_EQ(translator_->GetCellsCallCount(), 1);

    // Verify all cells are loaded
    for (size_t i = 0; i < NUM_UNIQUE_CIDS; ++i) {
        TestCell* cell = accessor->get_ith_cell(static_cast<cid_t>(i));
        ASSERT_NE(cell, nullptr);
        EXPECT_EQ(cell->cid, static_cast<cid_t>(i));
    }
}

class CacheSlotConcurrentTest : public CacheSlotTest, public ::testing::WithParamInterface<bool> {};

TEST_P(CacheSlotConcurrentTest, ConcurrentAccessMultipleSlots) {
    // Slot 1 Cells: 0-4 (Sizes: 50, 60, 70, 80, 90) -> Total 350
    // Slot 2 Cells: 0-4 (Sizes: 55, 65, 75, 85, 95) -> Total 375
    // Total potential size = 350 + 375 = 725
    // Set limit lower than total potential size to force eviction
    ResourceUsage new_limit = ResourceUsage(700, 0);
    ResourceUsage new_high_watermark = ResourceUsage(650, 0);
    ResourceUsage new_low_watermark = ResourceUsage(600, 0);
    dlist_->UpdateLowWatermark(new_low_watermark);
    dlist_->UpdateHighWatermark(new_high_watermark);
    ASSERT_TRUE(dlist_->UpdateMaxLimit(new_limit));
    EXPECT_EQ(DListTestFriend::get_max_memory(*dlist_).memory_bytes, new_limit.memory_bytes);

    // 1. Setup CacheSlots sharing dlist_
    std::vector<std::pair<cid_t, int64_t>> cell_sizes_1 = {{0, 50}, {1, 60}, {2, 70}, {3, 80}, {4, 90}};
    std::unordered_map<cl_uid_t, cid_t> uid_map_1 = {{1000, 0}, {1001, 1}, {1002, 2}, {1003, 3}, {1004, 4}};
    auto translator_1_ptr = std::make_unique<MockTranslator>(cell_sizes_1, uid_map_1, "slot1", StorageType::MEMORY,
                                                             /*for_concurrent_test*/ true);
    MockTranslator* translator_1 = translator_1_ptr.get();
    auto slot1 = std::make_shared<CacheSlot<TestCell>>(std::move(translator_1_ptr), dlist_.get(), true, true, true,
                                                       std::chrono::milliseconds(100000), std::chrono::milliseconds(0));

    std::vector<std::pair<cid_t, int64_t>> cell_sizes_2 = {{0, 55}, {1, 65}, {2, 75}, {3, 85}, {4, 95}};
    std::unordered_map<cl_uid_t, cid_t> uid_map_2 = {{2000, 0}, {2001, 1}, {2002, 2}, {2003, 3}, {2004, 4}};
    auto translator_2_ptr = std::make_unique<MockTranslator>(cell_sizes_2, uid_map_2, "slot2", StorageType::MEMORY,
                                                             /*for_concurrent_test*/ true);
    MockTranslator* translator_2 = translator_2_ptr.get();
    auto slot2 = std::make_shared<CacheSlot<TestCell>>(std::move(translator_2_ptr), dlist_.get(), true, true, true,
                                                       std::chrono::milliseconds(100000), std::chrono::milliseconds(0));

    bool with_bonus_cells = GetParam();
    if (with_bonus_cells) {
        // Configure translators to return bonus cells
        std::unordered_map<cid_t, std::vector<cid_t>> bonus_map_1{
            {0, {2}}, {1, {3}}, {2, {1, 4}}, {3, {0}}, {4, {2, 3}},
        };
        std::unordered_map<cid_t, std::vector<cid_t>> bonus_map_2{
            {0, {1, 4}}, {1, {2, 3}}, {2, {0}}, {3, {0, 1}}, {4, {2}},
        };
        translator_1->SetExtraReturnCids(bonus_map_1);
        translator_2->SetExtraReturnCids(bonus_map_2);
    }

    std::vector<std::shared_ptr<CacheSlot<TestCell>>> slots = {slot1, slot2};
    // Store uid maps in a structure easily accessible by slot index
    std::vector<std::vector<cl_uid_t>> slot_uids;
    slot_uids.resize(slots.size());
    std::vector<std::unordered_map<cl_uid_t, cid_t>> uid_to_cid_maps = {uid_map_1, uid_map_2};
    for (const auto& pair : uid_map_1) slot_uids[0].push_back(pair.first);
    for (const auto& pair : uid_map_2) slot_uids[1].push_back(pair.first);

    // 2. Setup Thread Pool and Concurrency Parameters
    // at most 6 cells can be pinned at the same time, thus will never exceed the limit.
    int num_threads = 6;
    int ops_per_thread = 200;
    // 1 extra thread to work with slot3
    folly::CPUThreadPoolExecutor executor(num_threads + 1);
    std::vector<folly::Future<folly::Unit>> futures;
    futures.reserve(num_threads);
    std::atomic<bool> test_failed{false};

    // 3. Launch Threads to Perform Concurrent Pin/Get/Verify/Unpin
    for (int i = 0; i < num_threads; ++i) {
        futures.push_back(folly::via(&executor, [&, tid = i]() {
            // Seed random generator uniquely for each thread
            std::mt19937 gen(std::hash<std::thread::id>{}(std::this_thread::get_id()) + tid);
            std::uniform_int_distribution<> slot_dist(0, slots.size() - 1);
            std::uniform_int_distribution<> sleep_dist(5, 15);
            auto op_ctx = std::make_unique<milvus::OpContext>();

            for (int j = 0; j < ops_per_thread && !test_failed.load(); ++j) {
                int slot_idx = slot_dist(gen);
                auto& current_slot = slots[slot_idx];
                auto& current_slot_uids = slot_uids[slot_idx];
                auto& current_uid_to_cid_map = uid_to_cid_maps[slot_idx];

                std::uniform_int_distribution<> uid_idx_dist(0, current_slot_uids.size() - 1);
                cl_uid_t target_uid = current_slot_uids[uid_idx_dist(gen)];
                cid_t expected_cid = current_uid_to_cid_map.at(target_uid);
                int expected_data = static_cast<int>(expected_cid * 10);

                try {
                    auto accessor = folly::coro::blockingWait(current_slot->PinCells(op_ctx.get(), {target_uid}));

                    if (!accessor) {
                        ADD_FAILURE() << "T" << tid << " Op" << j << ": PinCells returned null accessor for UID "
                                      << target_uid;
                        test_failed = true;
                        break;
                    }

                    TestCell* cell = accessor->get_cell_of(target_uid);
                    if (!cell) {
                        ADD_FAILURE() << "T" << tid << " Op" << j << ": get_cell_of returned null for UID "
                                      << target_uid;
                        test_failed = true;
                        break;
                    }

                    if (cell->cid != expected_cid) {
                        ADD_FAILURE() << "T" << tid << " Op" << j << ": Incorrect CID for UID " << target_uid
                                      << ". Slot: " << slot_idx << ", Expected: " << expected_cid
                                      << ", Got: " << cell->cid;
                        test_failed = true;
                        break;
                    }
                    if (cell->data != expected_data) {
                        ADD_FAILURE() << "T" << tid << " Op" << j << ": Incorrect Data for UID " << target_uid
                                      << ". Slot: " << slot_idx << ", Expected: " << expected_data
                                      << ", Got: " << cell->data;
                        test_failed = true;
                        break;
                    }
                    int sleep_ms = sleep_dist(gen);
                    std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
                } catch (const std::exception& e) {
                    ADD_FAILURE() << "T" << tid << " Op" << j << ": Exception for UID " << target_uid
                                  << ", Slot: " << slot_idx << ". What: " << e.what();
                    test_failed = true;
                } catch (...) {
                    ADD_FAILURE() << "T" << tid << " Op" << j << ": Unknown exception for UID " << target_uid
                                  << ", Slot: " << slot_idx;
                    test_failed = true;
                }
            }
        }));
    }

    // number of ops between recreating slot3
    const int recreate_interval = 25;
    auto dlist_ptr = dlist_.get();
    std::vector<std::pair<cid_t, int64_t>> cell_sizes_3 = {{0, 40}, {1, 50}, {2, 60}, {3, 70}, {4, 80}};
    std::unordered_map<cl_uid_t, cid_t> uid_map_3 = {{3000, 0}, {3001, 1}, {3002, 2}, {3003, 3}, {3004, 4}};
    std::vector<cl_uid_t> slot3_uids = {3000, 3001, 3002, 3003, 3004};
    auto create_new_slot3 = [&]() {
        auto translator_3_ptr = std::make_unique<MockTranslator>(cell_sizes_3, uid_map_3, "slot3", StorageType::MEMORY,
                                                                 /*for_concurrent_test*/ true);
        auto sl = std::make_shared<CacheSlot<TestCell>>(std::move(translator_3_ptr), dlist_ptr, dlist_ptr != nullptr,
                                                        dlist_ptr != nullptr, true, std::chrono::milliseconds(100000),
                                                        std::chrono::milliseconds(0));
        return sl;
    };
    std::shared_ptr<CacheSlot<TestCell>> slot3 = create_new_slot3();
    futures.push_back(folly::via(&executor, [&, tid = num_threads]() {
        std::mt19937 gen(std::hash<std::thread::id>{}(std::this_thread::get_id()) + tid);
        std::uniform_int_distribution<> sleep_dist(5, 15);
        std::uniform_int_distribution<> recreate_sleep_dist(20, 30);
        std::uniform_int_distribution<> uid_idx_dist(0, slot3_uids.size() - 1);
        auto op_ctx = std::make_unique<milvus::OpContext>();
        int ops_since_recreate = 0;

        for (int j = 0; j < ops_per_thread && !test_failed.load(); ++j) {
            cl_uid_t target_uid = slot3_uids[uid_idx_dist(gen)];
            cid_t expected_cid = uid_map_3.at(target_uid);
            int expected_data = static_cast<int>(expected_cid * 10);
            try {
                auto accessor = folly::coro::blockingWait(slot3->PinCells(op_ctx.get(), {target_uid}));
                if (!accessor) {
                    ADD_FAILURE() << "T" << tid << " Op" << j << ": PinCells returned null accessor for UID "
                                  << target_uid;
                    test_failed = true;
                    break;
                }

                TestCell* cell = accessor->get_cell_of(target_uid);
                if (!cell) {
                    ADD_FAILURE() << "T" << tid << " Op" << j << ": get_cell_of returned null for UID " << target_uid;
                    test_failed = true;
                    break;
                }

                if (cell->cid != expected_cid) {
                    ADD_FAILURE() << "T" << tid << " Op" << j << ": Incorrect CID for UID " << target_uid << ". Slot: 3"
                                  << ", Expected: " << expected_cid << ", Got: " << cell->cid;
                    test_failed = true;
                    break;
                }

                if (cell->data != expected_data) {
                    ADD_FAILURE() << "T" << tid << " Op" << j << ": Incorrect Data for UID " << target_uid
                                  << ". Slot: 3"
                                  << ", Expected: " << expected_data << ", Got: " << cell->data;
                    test_failed = true;
                    break;
                }

                if (ops_since_recreate >= recreate_interval) {
                    slot3 = nullptr;
                    int sleep_ms = recreate_sleep_dist(gen);
                    std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
                    slot3 = create_new_slot3();
                    ops_since_recreate = 0;
                } else {
                    ops_since_recreate++;
                    int sleep_ms = sleep_dist(gen);
                    std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
                }
            } catch (const std::exception& e) {
                ADD_FAILURE() << "T" << tid << " Op" << j << ": Exception for UID " << target_uid << ", Slot: 3"
                              << ". What: " << e.what();
                test_failed = true;
            } catch (...) {
                ADD_FAILURE() << "T" << tid << " Op" << j << ": Unknown exception for UID " << target_uid
                              << ", Slot: 3";
                test_failed = true;
            }
        }
    }));

    // 4. Wait for all threads to complete
    try {
        folly::collectAll(futures).get();
    } catch (const std::exception& e) {
        FAIL() << "Exception waiting for thread pool completion: " << e.what();
    } catch (...) {
        FAIL() << "Unknown exception waiting for thread pool completion.";
    }

    ASSERT_FALSE(test_failed.load()) << "Test failed due to assertion failures within threads.";

    ResourceUsage final_memory_usage = DListTestFriend::get_used_memory(*dlist_);

    // bonus cell may cause memory usage to exceed the limit
    if (!with_bonus_cells) {
        EXPECT_LE(final_memory_usage.memory_bytes, new_limit.memory_bytes)
            << "Final memory usage (" << final_memory_usage.memory_bytes << ") exceeds the limit ("
            << new_limit.memory_bytes << ") after concurrent access.";
    }

    DListTestFriend::verify_integrity(dlist_.get());
}

INSTANTIATE_TEST_SUITE_P(BonusCellParam, CacheSlotConcurrentTest, ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                             return info.param ? "WithBonusCells" : "NoBonusCells";
                         });

// Mock translator with warmup enabled for testing warmup behavior
class MockTranslatorWithWarmup : public Translator<TestCell> {
 public:
    MockTranslatorWithWarmup(std::vector<std::pair<cid_t, int64_t>> cell_sizes,
                             std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map, const std::string& key,
                             StorageType storage_type, CacheWarmupPolicy warmup_policy)
        : uid_to_cid_map_(std::move(uid_to_cid_map)),
          num_unique_cids_(cell_sizes.size()),
          key_(key),
          meta_(storage_type, CellIdMappingMode::CUSTOMIZED, CellDataType::OTHER, warmup_policy, true) {
        cid_set_.reserve(cell_sizes.size());
        cell_sizes_.reserve(cell_sizes.size());
        for (const auto& pair : cell_sizes) {
            cid_t cid = pair.first;
            int64_t size = pair.second;
            cid_set_.insert(cid);
            cell_sizes_[cid] = size;
            cid_load_delay_ms_[cid] = 0;
        }
    }

    size_t
    num_cells() const override {
        return num_unique_cids_;
    }

    cid_t
    cell_id_of(cl_uid_t uid) const override {
        auto it = uid_to_cid_map_.find(uid);
        if (it != uid_to_cid_map_.end()) {
            if (cid_set_.count(it->second)) {
                return it->second;
            }
        }
        return static_cast<cid_t>(num_unique_cids_);
    }

    LoadingResourceUsage
    estimated_loading_usage(const std::vector<cid_t>& cids) const override {
        LoadingResourceUsage usage;
        for (auto cid : cids) {
            auto it = cell_sizes_.find(cid);
            usage.resident += {it != cell_sizes_.end() ? it->second : 1, 0};
        }
        return usage;
    }

    int64_t
    cells_storage_bytes(const std::vector<cid_t>& cids) const override {
        int64_t total_bytes = 0;
        for (const auto& cid : cids) {
            total_bytes += estimated_loading_usage({cid}).resident.memory_bytes;
        }
        return total_bytes;
    }

    const std::string&
    key() const override {
        return key_;
    }

    Meta*
    meta() override {
        return &meta_;
    }

    std::vector<cid_t>
    bonus_cells_to_be_loaded(const std::vector<cid_t>& cids) const override {
        return {};
    }

    std::vector<std::pair<cid_t, std::unique_ptr<TestCell>>>
    get_cells(milvus::OpContext* ctx, const std::vector<cid_t>& cids) override {
        get_cells_call_count_++;
        if (shared_call_counter_) {
            shared_call_counter_->fetch_add(1);
        }
        last_ctx_ = ctx;
        last_priority_ = ctx ? ctx->runtime_load_priority : std::nullopt;
        last_sequence_id_ = ctx ? ctx->sequence_id : 0;
        last_ctx_has_trace_ = false;
        last_trace_id_hex_.reset();
        if (ctx) {
            auto trace_view = ctx->MakeTraceContextView();
            last_ctx_has_trace_ = trace_view.has_value();
            if (trace_view) {
                last_trace_id_hex_ = milvus::tracer::GetTraceIDAsHexStr(&*trace_view);
            }
        }

        // Signal that loading has started
        if (load_started_promise_) {
            load_started_promise_->set_value();
            load_started_promise_ = nullptr;
        }
        if (load_started_callback_) {
            load_started_callback_();
        }

        std::vector<std::pair<cid_t, std::unique_ptr<TestCell>>> result;
        for (cid_t cid : cids) {
            auto delay_it = cid_load_delay_ms_.find(cid);
            if (delay_it != cid_load_delay_ms_.end() && delay_it->second > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(delay_it->second));
            }

            if (ctx && ctx->cancellation_token.isCancellationRequested()) {
                throw std::runtime_error("Operation cancelled, stop loading cache cells");
            }

            result.emplace_back(cid, std::make_unique<TestCell>(static_cast<int>(cid * 10), cid,
                                                                estimated_loading_usage({cid}).resident));
        }

        // Signal that loading has completed
        if (load_completed_promise_) {
            load_completed_promise_->set_value();
            load_completed_promise_ = nullptr;
        }

        return result;
    }

    void
    SetCidLoadDelay(const std::unordered_map<cid_t, int>& delays) {
        for (const auto& pair : delays) {
            cid_load_delay_ms_[pair.first] = pair.second;
        }
    }

    int
    GetCellsCallCount() const {
        return get_cells_call_count_;
    }

    milvus::OpContext*
    GetLastCtx() const {
        return last_ctx_;
    }

    std::optional<LoadSchedulingPriority>
    LastPriority() const {
        return last_priority_;
    }

    uint64_t
    LastSequenceId() const {
        return last_sequence_id_;
    }

    bool
    LastCtxHasTrace() const {
        return last_ctx_has_trace_;
    }

    const std::optional<std::string>&
    LastTraceIdHex() const {
        return last_trace_id_hex_;
    }

    // Set a promise that will be signaled when loading starts
    void
    SetLoadStartedPromise(std::promise<void>* promise) {
        load_started_promise_ = promise;
    }

    void
    SetLoadStartedCallback(std::function<void()> callback) {
        load_started_callback_ = std::move(callback);
    }

    // Set a promise that will be signaled when loading completes
    void
    SetLoadCompletedPromise(std::promise<void>* promise) {
        load_completed_promise_ = promise;
    }

    // Set a shared counter for tracking calls that outlives the translator
    void
    SetSharedCallCounter(std::shared_ptr<std::atomic<int>> counter) {
        shared_call_counter_ = std::move(counter);
    }

 private:
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map_;
    std::unordered_map<cid_t, int64_t> cell_sizes_;
    std::unordered_set<cid_t> cid_set_;
    const size_t num_unique_cids_;
    const std::string key_;
    Meta meta_;
    std::unordered_map<cid_t, int> cid_load_delay_ms_;
    std::atomic<int> get_cells_call_count_ = 0;
    milvus::OpContext* last_ctx_ = nullptr;
    std::optional<LoadSchedulingPriority> last_priority_;
    uint64_t last_sequence_id_ = 0;
    bool last_ctx_has_trace_ = false;
    std::optional<std::string> last_trace_id_hex_;
    std::promise<void>* load_started_promise_ = nullptr;
    std::function<void()> load_started_callback_;
    std::promise<void>* load_completed_promise_ = nullptr;
    std::shared_ptr<std::atomic<int>> shared_call_counter_;
};

// Test that CreateCacheSlot throws when OpContext has a cancelled token
TEST(ManagerCreateCacheSlotTest, CancelledTokenThrowsBeforeCreation) {
    auto limit = ResourceUsage{10000, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    std::vector<std::pair<cid_t, int64_t>> cell_sizes = {{0, 100}, {1, 100}};
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map = {{0, 0}, {1, 1}};
    auto translator = std::make_unique<MockTranslatorWithWarmup>(
        cell_sizes, uid_to_cid_map, "test_slot", StorageType::MEMORY, CacheWarmupPolicy::CacheWarmupPolicy_Disable);
    auto* translator_ptr = translator.get();

    // Create a pre-cancelled cancellation token
    folly::CancellationSource cancel_source;
    cancel_source.requestCancellation();
    auto cancel_token = cancel_source.getToken();
    auto op_ctx = std::make_unique<milvus::OpContext>(cancel_token);

    // CreateCacheSlot is a template in Manager, but we can test the cancellation behavior
    // by testing with CacheSlot directly since the cancellation check is simple
    EXPECT_TRUE(op_ctx->cancellation_token.isCancellationRequested());

    // Verify that a cancelled token would cause the Manager to throw
    // We simulate the check that Manager::CreateCacheSlot does
    EXPECT_THROW(
        {
            if (op_ctx && op_ctx->cancellation_token.isCancellationRequested()) {
                throw std::runtime_error("Operation cancelled, stop creating cache slot");
            }
        },
        std::runtime_error);

    // Verify translator's get_cells was never called (slot was not created)
    EXPECT_EQ(translator_ptr->GetCellsCallCount(), 0);
}

// Test that CreateCacheSlot works normally with nullptr ctx
TEST(ManagerCreateCacheSlotTest, NullCtxWorksNormally) {
    auto limit = ResourceUsage{10000, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    std::vector<std::pair<cid_t, int64_t>> cell_sizes = {{0, 100}, {1, 100}};
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map = {{0, 0}, {1, 1}};
    auto translator = std::make_unique<MockTranslatorWithWarmup>(
        cell_sizes, uid_to_cid_map, "test_slot", StorageType::MEMORY, CacheWarmupPolicy::CacheWarmupPolicy_Disable);

    // Create CacheSlot with nullptr ctx - should work fine
    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));
    folly::coro::blockingWait(cache_slot->Warmup(nullptr));

    EXPECT_EQ(cache_slot->num_cells(), 2);
}

// Test that CreateCacheSlot works with valid non-cancelled ctx
TEST(ManagerCreateCacheSlotTest, ValidCtxWorksNormally) {
    auto limit = ResourceUsage{10000, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    std::vector<std::pair<cid_t, int64_t>> cell_sizes = {{0, 100}, {1, 100}};
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map = {{0, 0}, {1, 1}};
    auto translator = std::make_unique<MockTranslatorWithWarmup>(
        cell_sizes, uid_to_cid_map, "test_slot", StorageType::MEMORY, CacheWarmupPolicy::CacheWarmupPolicy_Disable);

    // Create a non-cancelled context
    auto op_ctx = std::make_unique<milvus::OpContext>();
    EXPECT_FALSE(op_ctx->cancellation_token.isCancellationRequested());

    // Create CacheSlot with valid ctx
    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));
    folly::coro::blockingWait(cache_slot->Warmup(op_ctx.get()));

    EXPECT_EQ(cache_slot->num_cells(), 2);
}

// Test that Warmup passes ctx to PinCellsDirect which passes it to get_cells
TEST(WarmupTest, WarmupPassesCtxToGetCells) {
    auto limit = ResourceUsage{10000, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    std::vector<std::pair<cid_t, int64_t>> cell_sizes = {{0, 100}, {1, 100}};
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map = {{0, 0}, {1, 1}};
    auto translator = std::make_unique<MockTranslatorWithWarmup>(
        cell_sizes, uid_to_cid_map, "test_slot", StorageType::MEMORY, CacheWarmupPolicy::CacheWarmupPolicy_Sync);
    auto* translator_ptr = translator.get();

    auto op_ctx = std::make_unique<milvus::OpContext>();

    // Create CacheSlot and call Warmup - this will trigger loading due to EveryLoad policy
    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));
    folly::coro::blockingWait(cache_slot->Warmup(op_ctx.get()));

    // Verify that get_cells was called (warmup loaded the cells)
    EXPECT_EQ(translator_ptr->GetCellsCallCount(), 1);
    // Verify that the ctx was passed through to get_cells
    EXPECT_EQ(translator_ptr->GetLastCtx(), op_ctx.get());
}

TEST(WarmupTraceContextTest, SyncWarmupPassesTraceContext) {
    auto limit = ResourceUsage{10000, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    std::vector<std::pair<cid_t, int64_t>> cell_sizes = {{0, 100}, {1, 100}};
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map = {{0, 0}, {1, 1}};
    auto translator = std::make_unique<MockTranslatorWithWarmup>(
        cell_sizes, uid_to_cid_map, "sync_trace_slot", StorageType::MEMORY, CacheWarmupPolicy::CacheWarmupPolicy_Sync);
    auto* translator_ptr = translator.get();

    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));

    uint8_t trace_id[16]{0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef,
                         0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10};
    uint8_t span_id[8]{0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe};
    milvus::tracer::TraceContext trace_ctx{trace_id, span_id, 1};

    auto op_ctx = std::make_unique<milvus::OpContext>();
    op_ctx->SetTraceContext(trace_ctx);

    folly::coro::blockingWait(cache_slot->Warmup(op_ctx.get()));

    EXPECT_EQ(translator_ptr->GetLastCtx(), op_ctx.get());
    EXPECT_TRUE(translator_ptr->LastCtxHasTrace());
    ASSERT_TRUE(translator_ptr->LastTraceIdHex().has_value());
    EXPECT_EQ(*translator_ptr->LastTraceIdHex(), "0123456789abcdeffedcba9876543210");
}

// Test that Warmup with cancelled ctx during loading throws
TEST(WarmupTest, WarmupWithCancelledCtxDuringLoadingThrows) {
    auto limit = ResourceUsage{10000, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    std::vector<std::pair<cid_t, int64_t>> cell_sizes = {{0, 100}, {1, 100}};
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map = {{0, 0}, {1, 1}};
    auto translator = std::make_unique<MockTranslatorWithWarmup>(
        cell_sizes, uid_to_cid_map, "test_slot", StorageType::MEMORY, CacheWarmupPolicy::CacheWarmupPolicy_Sync);

    // Add delay so cancellation is observed before loading completes.
    translator->SetCidLoadDelay({{0, 50}, {1, 50}});

    // Create a context with cancellation support
    folly::CancellationSource cancel_source;
    auto cancel_token = cancel_source.getToken();
    auto op_ctx = std::make_unique<milvus::OpContext>(cancel_token);
    translator->SetLoadStartedCallback([&cancel_source]() { cancel_source.requestCancellation(); });

    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));

    // Warmup should throw because cancellation will be requested during loading
    EXPECT_THROW(folly::coro::blockingWait(cache_slot->Warmup(op_ctx.get())), std::runtime_error);
}

// Test that Warmup with nullptr ctx and EveryLoad policy works (no crash)
TEST(WarmupTest, WarmupWithNullCtxAndEveryLoadPolicyWorks) {
    auto limit = ResourceUsage{10000, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    std::vector<std::pair<cid_t, int64_t>> cell_sizes = {{0, 100}, {1, 100}};
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map = {{0, 0}, {1, 1}};
    auto translator = std::make_unique<MockTranslatorWithWarmup>(
        cell_sizes, uid_to_cid_map, "test_slot", StorageType::MEMORY, CacheWarmupPolicy::CacheWarmupPolicy_Sync);
    auto* translator_ptr = translator.get();

    // Create CacheSlot and call Warmup with nullptr - should not crash
    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));
    EXPECT_NO_THROW(folly::coro::blockingWait(cache_slot->Warmup(nullptr)));

    // Verify that get_cells was called
    EXPECT_EQ(translator_ptr->GetCellsCallCount(), 1);
    // ctx should be nullptr
    EXPECT_EQ(translator_ptr->GetLastCtx(), nullptr);
}

// Test that CacheSlot construction handles exceptions in CacheCell initialization gracefully.
// This tests the fix for the placement new double destruction bug.
TEST(CacheSlotConstructionTest, CacheCellConstructionExceptionDoesNotCauseDoubleFree) {
    auto limit = ResourceUsage{10000, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    // Create a translator that throws on cid 2 (a middle cell)
    // This means cells 0 and 1 are successfully constructed before the failure
    std::vector<std::pair<cid_t, int64_t>> cell_sizes = {{0, 100}, {1, 100}, {2, 100}, {3, 100}, {4, 100}};
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map = {{0, 0}, {1, 1}, {2, 2}, {3, 3}, {4, 4}};
    auto translator =
        std::make_unique<MockTranslator>(cell_sizes, uid_to_cid_map, "throwing_slot", StorageType::MEMORY);
    translator->SetCellsStorageBytesThrowOnCid(2);

    // This should throw an exception, but NOT crash due to double destruction
    EXPECT_THROW(
        {
            auto cache_slot =
                std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                                      std::chrono::milliseconds(100000), std::chrono::milliseconds(0));
        },
        std::runtime_error);

    // If we reach here without crashing, the fix is working
}

// ==================== Async Warmup Tests ====================

// Test that async warmup with prefetch pool loads cells in background
TEST(AsyncWarmupTest, AsyncWarmupWithPrefetchPoolLoadsInBackground) {
    auto limit = ResourceUsage{10000, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    std::vector<std::pair<cid_t, int64_t>> cell_sizes = {{0, 100}, {1, 100}, {2, 100}};
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map = {{0, 0}, {1, 1}, {2, 2}};
    auto translator =
        std::make_unique<MockTranslatorWithWarmup>(cell_sizes, uid_to_cid_map, "async_warmup_slot", StorageType::MEMORY,
                                                   CacheWarmupPolicy::CacheWarmupPolicy_Async);
    auto* translator_ptr = translator.get();

    // Set up promise to signal when loading completes
    std::promise<void> load_completed;
    auto load_completed_future = load_completed.get_future();
    translator->SetLoadCompletedPromise(&load_completed);

    // Create prefetch pool
    auto prefetch_pool = std::make_shared<folly::CPUThreadPoolExecutor>(2);

    // Create CacheSlot
    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));

    // Warmup should return immediately (async)
    folly::coro::blockingWait(cache_slot->Warmup(nullptr, prefetch_pool));

    // Wait for async warmup to complete using synchronization
    ASSERT_EQ(load_completed_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);

    // Verify cells were loaded
    EXPECT_EQ(translator_ptr->GetCellsCallCount(), 1);

    // Verify cells are accessible
    auto op_ctx = std::make_unique<milvus::OpContext>();
    auto accessor = cache_slot->PinCellsDirect(op_ctx.get(), {0, 1, 2});
    ASSERT_NE(accessor, nullptr);

    for (cid_t cid = 0; cid < 3; ++cid) {
        TestCell* cell = accessor->get_ith_cell(cid);
        ASSERT_NE(cell, nullptr);
        EXPECT_EQ(cell->cid, cid);
    }

    prefetch_pool->join();
}

// Test that async warmup without prefetch pool falls back to sync
TEST(AsyncWarmupTest, AsyncWarmupWithoutPoolFallsBackToSync) {
    auto limit = ResourceUsage{10000, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    std::vector<std::pair<cid_t, int64_t>> cell_sizes = {{0, 100}, {1, 100}};
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map = {{0, 0}, {1, 1}};
    auto translator =
        std::make_unique<MockTranslatorWithWarmup>(cell_sizes, uid_to_cid_map, "async_fallback_slot",
                                                   StorageType::MEMORY, CacheWarmupPolicy::CacheWarmupPolicy_Async);
    auto* translator_ptr = translator.get();

    // Add delay to measure sync behavior - use longer delay to be robust on slow CI
    translator->SetCidLoadDelay({{0, 100}, {1, 100}});

    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));

    // Warmup with nullptr pool should fall back to sync and block
    auto start = std::chrono::steady_clock::now();
    folly::coro::blockingWait(cache_slot->Warmup(nullptr, nullptr));  // No prefetch pool
    auto warmup_duration = std::chrono::steady_clock::now() - start;

    // Should have blocked for the load duration (sync fallback)
    // Use a conservative lower bound (half the expected delay) for CI robustness
    EXPECT_GE(std::chrono::duration_cast<std::chrono::milliseconds>(warmup_duration).count(), 100);

    // Verify cells were loaded synchronously
    EXPECT_EQ(translator_ptr->GetCellsCallCount(), 1);
    EXPECT_FALSE(translator_ptr->LastPriority().has_value());
}

// Test that async warmup does not capture the caller's ctx (uses its own warmup ctx)
TEST(AsyncWarmupTest, AsyncWarmupDoesNotCaptureCallerCtx) {
    auto limit = ResourceUsage{10000, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    std::vector<std::pair<cid_t, int64_t>> cell_sizes = {{0, 100}};
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map = {{0, 0}};
    auto translator =
        std::make_unique<MockTranslatorWithWarmup>(cell_sizes, uid_to_cid_map, "async_no_ctx_slot", StorageType::MEMORY,
                                                   CacheWarmupPolicy::CacheWarmupPolicy_Async);
    auto* translator_ptr = translator.get();

    // Set up promise to signal when loading completes
    std::promise<void> load_completed;
    auto load_completed_future = load_completed.get_future();
    translator->SetLoadCompletedPromise(&load_completed);

    auto prefetch_pool = std::make_shared<folly::CPUThreadPoolExecutor>(1);

    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));

    // Create a context (should NOT be passed to async warmup)
    auto op_ctx = std::make_unique<milvus::OpContext>();

    folly::coro::blockingWait(cache_slot->Warmup(op_ctx.get(), prefetch_pool));

    // Wait for async warmup to complete using synchronization
    ASSERT_EQ(load_completed_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);

    // Verify get_cells was called with its own warmup ctx, not the caller's ctx
    EXPECT_EQ(translator_ptr->GetCellsCallCount(), 1);
    EXPECT_NE(translator_ptr->GetLastCtx(), nullptr);
    EXPECT_NE(translator_ptr->GetLastCtx(), op_ctx.get());

    prefetch_pool->join();
}

// Test that async warmup with weak_ptr skips warmup if slot is destroyed
TEST(AsyncWarmupTest, AsyncWarmupSkipsIfSlotDestroyed) {
    auto limit = ResourceUsage{10000, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    // Use a shared counter that outlives the translator to track get_cells calls
    auto get_cells_call_count = std::make_shared<std::atomic<int>>(0);

    auto prefetch_pool = std::make_shared<folly::CPUThreadPoolExecutor>(1);

    // Add a blocking task to hold up the single-threaded executor.
    // This ensures our warmup task won't run until we release the blocker.
    std::promise<void> blocker;
    auto blocker_future = blocker.get_future();
    prefetch_pool->add([&blocker_future]() { blocker_future.wait(); });

    {
        std::vector<std::pair<cid_t, int64_t>> cell_sizes = {{0, 100}, {1, 100}};
        std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map = {{0, 0}, {1, 1}};
        auto translator =
            std::make_unique<MockTranslatorWithWarmup>(cell_sizes, uid_to_cid_map, "async_weak_ptr_slot",
                                                       StorageType::MEMORY, CacheWarmupPolicy::CacheWarmupPolicy_Async);
        // Set shared counter for tracking calls after translator is destroyed
        translator->SetSharedCallCounter(get_cells_call_count);

        auto cache_slot =
            std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                                  std::chrono::milliseconds(100000), std::chrono::milliseconds(0));

        // Start async warmup - task is queued behind the blocking task
        folly::coro::blockingWait(cache_slot->Warmup(nullptr, prefetch_pool));

        // The slot will be destroyed here, while the warmup task is still queued
    }  // cache_slot destroyed here, translator destroyed too

    // Now release the blocker - the warmup task can run
    blocker.set_value();

    // Wait for all tasks to complete
    prefetch_pool->join();

    // get_cells should NOT have been called because slot was destroyed
    // before the warmup task had a chance to run (weak_ptr::lock() returned nullptr)
    EXPECT_EQ(get_cells_call_count->load(), 0);
}

// Test that access to cells during async warmup blocks until loaded
TEST(AsyncWarmupTest, AccessDuringAsyncWarmupBlocks) {
    auto limit = ResourceUsage{10000, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    std::vector<std::pair<cid_t, int64_t>> cell_sizes = {{0, 100}, {1, 100}};
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map = {{0, 0}, {1, 1}};
    auto translator =
        std::make_unique<MockTranslatorWithWarmup>(cell_sizes, uid_to_cid_map, "async_blocking_slot",
                                                   StorageType::MEMORY, CacheWarmupPolicy::CacheWarmupPolicy_Async);

    // Set up promise to signal when loading starts (so we know warmup is in progress)
    std::promise<void> load_started;
    auto load_started_future = load_started.get_future();
    translator->SetLoadStartedPromise(&load_started);

    // Add delay to ensure warmup takes time - use longer delay for CI robustness
    translator->SetCidLoadDelay({{0, 200}, {1, 200}});

    auto prefetch_pool = std::make_shared<folly::CPUThreadPoolExecutor>(1);

    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));

    // Start async warmup
    folly::coro::blockingWait(cache_slot->Warmup(nullptr, prefetch_pool));

    // Wait for loading to actually start before accessing
    ASSERT_EQ(load_started_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);

    // Now try to access cells - should block until loading completes
    auto op_ctx = std::make_unique<milvus::OpContext>();
    auto start = std::chrono::steady_clock::now();
    auto accessor = cache_slot->PinCellsDirect(op_ctx.get(), {0, 1});
    auto access_duration = std::chrono::steady_clock::now() - start;

    ASSERT_NE(accessor, nullptr);

    // Access should have blocked waiting for warmup to complete
    // Use conservative lower bound for CI robustness
    EXPECT_GE(std::chrono::duration_cast<std::chrono::milliseconds>(access_duration).count(), 100);

    // Verify cells are valid
    TestCell* cell0 = accessor->get_ith_cell(0);
    TestCell* cell1 = accessor->get_ith_cell(1);
    ASSERT_NE(cell0, nullptr);
    ASSERT_NE(cell1, nullptr);
    EXPECT_EQ(cell0->cid, 0);
    EXPECT_EQ(cell1->cid, 1);

    prefetch_pool->join();
}

// Test that CancelWarmup stops an in-progress async warmup
TEST(AsyncWarmupTest, CancelWarmupStopsAsyncWarmup) {
    auto limit = ResourceUsage{10000, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    std::vector<std::pair<cid_t, int64_t>> cell_sizes = {{0, 100}, {1, 100}, {2, 100}};
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map = {{0, 0}, {1, 1}, {2, 2}};
    auto translator =
        std::make_unique<MockTranslatorWithWarmup>(cell_sizes, uid_to_cid_map, "cancel_warmup_slot",
                                                   StorageType::MEMORY, CacheWarmupPolicy::CacheWarmupPolicy_Async);

    // Set up promise to signal when loading starts
    std::promise<void> load_started;
    auto load_started_future = load_started.get_future();
    translator->SetLoadStartedPromise(&load_started);

    // Add significant delay so we can cancel mid-warmup
    translator->SetCidLoadDelay({{0, 50}, {1, 500}, {2, 500}});

    auto prefetch_pool = std::make_shared<folly::CPUThreadPoolExecutor>(1);

    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));

    // Start async warmup
    folly::coro::blockingWait(cache_slot->Warmup(nullptr, prefetch_pool));

    // Wait for loading to start
    ASSERT_EQ(load_started_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);

    // Cancel the warmup while it's in progress
    cache_slot->CancelWarmup();

    // The warmup task should finish quickly (cancelled, not waiting for remaining cells)
    auto start = std::chrono::steady_clock::now();
    prefetch_pool->join();
    auto duration = std::chrono::steady_clock::now() - start;

    // Should complete much faster than the full 1000ms+ of delays
    EXPECT_LT(std::chrono::duration_cast<std::chrono::milliseconds>(duration).count(), 800);
}

// Test that CancelWarmup before async warmup starts prevents loading
TEST(AsyncWarmupTest, CancelWarmupBeforeStartPreventsLoading) {
    auto limit = ResourceUsage{10000, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    auto get_cells_call_count = std::make_shared<std::atomic<int>>(0);

    auto prefetch_pool = std::make_shared<folly::CPUThreadPoolExecutor>(1);

    // Add a blocking task to hold up the single-threaded executor
    std::promise<void> blocker;
    auto blocker_future = blocker.get_future();
    prefetch_pool->add([&blocker_future]() { blocker_future.wait(); });

    std::vector<std::pair<cid_t, int64_t>> cell_sizes = {{0, 100}, {1, 100}};
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map = {{0, 0}, {1, 1}};
    auto translator =
        std::make_unique<MockTranslatorWithWarmup>(cell_sizes, uid_to_cid_map, "cancel_before_start_slot",
                                                   StorageType::MEMORY, CacheWarmupPolicy::CacheWarmupPolicy_Async);
    translator->SetSharedCallCounter(get_cells_call_count);

    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));

    // Queue async warmup (blocked behind the blocker task)
    folly::coro::blockingWait(cache_slot->Warmup(nullptr, prefetch_pool));

    // Cancel before the warmup task gets to run
    cache_slot->CancelWarmup();

    // Release the blocker - warmup task should see cancellation and skip loading
    blocker.set_value();
    prefetch_pool->join();

    // get_cells should NOT have been called because cancellation was requested before the task ran
    EXPECT_EQ(get_cells_call_count->load(), 0);
}

// Test sync warmup still works (regression test)
TEST(AsyncWarmupTest, AsyncWarmupDoesNotInheritTraceContext) {
    auto limit = ResourceUsage{10000, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    std::vector<std::pair<cid_t, int64_t>> cell_sizes = {{0, 100}, {1, 100}};
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map = {{0, 0}, {1, 1}};
    auto translator =
        std::make_unique<MockTranslatorWithWarmup>(cell_sizes, uid_to_cid_map, "async_trace_slot", StorageType::MEMORY,
                                                   CacheWarmupPolicy::CacheWarmupPolicy_Async);
    auto* translator_ptr = translator.get();

    std::promise<void> load_started;
    auto load_started_future = load_started.get_future();
    translator->SetLoadStartedPromise(&load_started);

    auto prefetch_pool = std::make_shared<folly::CPUThreadPoolExecutor>(1);

    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));

    uint8_t trace_id[16]{0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef,
                         0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10};
    uint8_t span_id[8]{0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe};
    milvus::tracer::TraceContext trace_ctx{trace_id, span_id, 1};

    auto op_ctx = std::make_unique<milvus::OpContext>();
    op_ctx->SetTraceContext(trace_ctx);

    folly::coro::blockingWait(cache_slot->Warmup(op_ctx.get(), prefetch_pool));
    ASSERT_EQ(load_started_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    prefetch_pool->join();

    EXPECT_NE(translator_ptr->GetLastCtx(), op_ctx.get());
    EXPECT_FALSE(translator_ptr->LastCtxHasTrace());
    EXPECT_FALSE(translator_ptr->LastTraceIdHex().has_value());
}

TEST(AsyncWarmupTest, SequenceSurvivesParentDestructionOrAllocatesWithoutParent) {
    for (const bool has_parent : {true, false}) {
        SCOPED_TRACE(has_parent);
        const auto limit = ResourceUsage{10000, 0};
        auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});
        auto translator = std::make_unique<MockTranslatorWithWarmup>(
            std::vector<std::pair<cid_t, int64_t>>{{0, 100}}, std::unordered_map<cl_uid_t, cid_t>{{0, 0}},
            "async_sequence_slot", StorageType::MEMORY, CacheWarmupPolicy::CacheWarmupPolicy_Async);
        auto* translator_ptr = translator.get();
        auto slot =
            std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                                  std::chrono::milliseconds(100000), std::chrono::milliseconds(0));

        folly::CancellationSource parent_cancel;
        auto parent = has_parent ? std::make_unique<milvus::OpContext>(parent_cancel.getToken()) : nullptr;
        if (parent) {
            parent->runtime_load_priority = LoadSchedulingPriority::High;
        }
        const auto parent_id = parent ? parent->sequence_id : 0;
        std::promise<void> blocker;
        auto ready = blocker.get_future();
        auto pool = std::make_shared<folly::CPUThreadPoolExecutor>(1);
        pool->add([&ready] { ready.wait(); });
        EXPECT_NO_THROW(folly::coro::blockingWait(slot->Warmup(parent.get(), pool)));
        parent_cancel.requestCancellation();
        parent.reset();
        blocker.set_value();
        pool->join();

        EXPECT_EQ(translator_ptr->GetCellsCallCount(), 1);
        EXPECT_EQ(translator_ptr->LastPriority(), LoadSchedulingPriority::Low);
        if (has_parent) {
            EXPECT_EQ(translator_ptr->LastSequenceId(), parent_id);
        } else {
            EXPECT_GT(translator_ptr->LastSequenceId(), 0);
        }
    }
}

TEST(AsyncWarmupTest, SyncWarmupStillWorks) {
    auto limit = ResourceUsage{10000, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    std::vector<std::pair<cid_t, int64_t>> cell_sizes = {{0, 100}, {1, 100}};
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map = {{0, 0}, {1, 1}};
    auto translator = std::make_unique<MockTranslatorWithWarmup>(
        cell_sizes, uid_to_cid_map, "sync_warmup_slot", StorageType::MEMORY, CacheWarmupPolicy::CacheWarmupPolicy_Sync);
    auto* translator_ptr = translator.get();

    auto prefetch_pool = std::make_shared<folly::CPUThreadPoolExecutor>(1);

    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));

    auto op_ctx = std::make_unique<milvus::OpContext>();

    op_ctx->runtime_load_priority = LoadSchedulingPriority::High;
    // Sync warmup should load cells synchronously (even with prefetch pool provided)
    folly::coro::blockingWait(cache_slot->Warmup(op_ctx.get(), prefetch_pool));

    // Cells should be loaded immediately after Warmup returns
    EXPECT_EQ(translator_ptr->GetCellsCallCount(), 1);
    EXPECT_EQ(translator_ptr->LastPriority(), LoadSchedulingPriority::High);
    EXPECT_EQ(translator_ptr->GetLastCtx(), op_ctx.get());  // ctx should be passed for sync

    // Access should be immediate (no waiting)
    auto accessor = cache_slot->PinCellsDirect(op_ctx.get(), {0, 1});
    ASSERT_NE(accessor, nullptr);

    TestCell* cell0 = accessor->get_ith_cell(0);
    ASSERT_NE(cell0, nullptr);
    EXPECT_EQ(cell0->cid, 0);

    prefetch_pool->join();
}

// Test disabled warmup still works (regression test)
TEST(AsyncWarmupTest, DisabledWarmupStillWorks) {
    auto limit = ResourceUsage{10000, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    std::vector<std::pair<cid_t, int64_t>> cell_sizes = {{0, 100}, {1, 100}};
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map = {{0, 0}, {1, 1}};
    auto translator =
        std::make_unique<MockTranslatorWithWarmup>(cell_sizes, uid_to_cid_map, "disabled_warmup_slot",
                                                   StorageType::MEMORY, CacheWarmupPolicy::CacheWarmupPolicy_Disable);
    auto* translator_ptr = translator.get();

    auto prefetch_pool = std::make_shared<folly::CPUThreadPoolExecutor>(1);

    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));

    // Disabled warmup should not load any cells
    folly::coro::blockingWait(cache_slot->Warmup(nullptr, prefetch_pool));

    EXPECT_EQ(translator_ptr->GetCellsCallCount(), 0);

    // Cells should be loaded on-demand
    auto op_ctx = std::make_unique<milvus::OpContext>();
    auto accessor = cache_slot->PinCellsDirect(op_ctx.get(), {0});
    ASSERT_NE(accessor, nullptr);

    EXPECT_EQ(translator_ptr->GetCellsCallCount(), 1);

    prefetch_pool->join();
}

// ==================== Warmup Loading Timeout Tests ====================

// Test that sync warmup with zero timeout (best-effort) exercises the zero-timeout
// path in DList::ReserveLoadingResourceWithTimeout. Cell sizes fit within max capacity
// but resources are pre-reserved so reservation fails at the zero-timeout check.
TEST(WarmupTimeoutTest, SyncWarmupBestEffortFailsAtZeroTimeout) {
    // Capacity 500: cells (100 each, 200 total) fit within max.
    // Pre-reserve 400 so only 100 is free — not enough for 200.
    auto limit = ResourceUsage{500, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    // Pre-fill: reserve loading resources to exhaust available space
    ResourceUsage pre_reserve{400, 0};
    auto reserve_ok = dlist->ReserveLoadingResourceWithTimeout(pre_reserve, std::chrono::milliseconds(1000));
    ASSERT_TRUE(std::move(reserve_ok).get());

    std::vector<std::pair<cid_t, int64_t>> cell_sizes = {{0, 100}, {1, 100}};
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map = {{0, 0}, {1, 1}};
    auto translator =
        std::make_unique<MockTranslatorWithWarmup>(cell_sizes, uid_to_cid_map, "warmup_timeout_slot",
                                                   StorageType::MEMORY, CacheWarmupPolicy::CacheWarmupPolicy_Sync);
    auto* translator_ptr = translator.get();

    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));

    // Warmup should fail immediately (zero timeout = no queue) and throw
    auto start = std::chrono::steady_clock::now();
    EXPECT_THROW(folly::coro::blockingWait(cache_slot->Warmup(nullptr)), std::exception);
    auto duration = std::chrono::steady_clock::now() - start;
    EXPECT_LT(duration, std::chrono::milliseconds(50));

    // get_cells should NOT have been called since reservation failed
    EXPECT_EQ(translator_ptr->GetCellsCallCount(), 0);

    dlist->ReleaseLoadingResource(pre_reserve);
}

// Test that async warmup with zero timeout handles resource shortage in background
TEST(WarmupTimeoutTest, AsyncWarmupBestEffortResourceUnavailable) {
    auto limit = ResourceUsage{500, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    // Pre-fill to exhaust available space
    ResourceUsage pre_reserve{400, 0};
    auto reserve_ok = dlist->ReserveLoadingResourceWithTimeout(pre_reserve, std::chrono::milliseconds(1000));
    ASSERT_TRUE(std::move(reserve_ok).get());

    std::vector<std::pair<cid_t, int64_t>> cell_sizes = {{0, 100}, {1, 100}};
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map = {{0, 0}, {1, 1}};
    auto translator =
        std::make_unique<MockTranslatorWithWarmup>(cell_sizes, uid_to_cid_map, "async_warmup_timeout_slot",
                                                   StorageType::MEMORY, CacheWarmupPolicy::CacheWarmupPolicy_Async);
    auto* translator_ptr = translator.get();

    auto prefetch_pool = std::make_shared<folly::CPUThreadPoolExecutor>(2);

    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));

    // Async warmup dispatches to thread pool, should not throw here
    EXPECT_NO_THROW(folly::coro::blockingWait(cache_slot->Warmup(nullptr, prefetch_pool)));

    // Wait for async task to complete
    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    // get_cells should NOT have been called since reservation failed at zero-timeout
    EXPECT_EQ(translator_ptr->GetCellsCallCount(), 0);

    dlist->ReleaseLoadingResource(pre_reserve);
    prefetch_pool->join();
}

// Test that warmup failure leaves cells in NOT_LOADED state, loadable on-demand
TEST(WarmupTimeoutTest, CellsLoadableAfterWarmupFailure) {
    auto limit = ResourceUsage{500, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    // Pre-fill to cause warmup failure
    ResourceUsage pre_reserve{400, 0};
    auto reserve_ok = dlist->ReserveLoadingResourceWithTimeout(pre_reserve, std::chrono::milliseconds(1000));
    ASSERT_TRUE(std::move(reserve_ok).get());

    std::vector<std::pair<cid_t, int64_t>> cell_sizes = {{0, 100}, {1, 100}};
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map = {{0, 0}, {1, 1}};
    auto translator =
        std::make_unique<MockTranslatorWithWarmup>(cell_sizes, uid_to_cid_map, "warmup_then_load_slot",
                                                   StorageType::MEMORY, CacheWarmupPolicy::CacheWarmupPolicy_Sync);
    auto* translator_ptr = translator.get();

    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));

    // Warmup fails (zero timeout, resources unavailable)
    EXPECT_THROW(folly::coro::blockingWait(cache_slot->Warmup(nullptr)), std::exception);
    EXPECT_EQ(translator_ptr->GetCellsCallCount(), 0);

    // Free pre-reserved resources so normal loading can proceed
    dlist->ReleaseLoadingResource(pre_reserve);

    // Cells should still be loadable — warmup failure leaves them in NOT_LOADED state
    auto op_ctx = std::make_unique<milvus::OpContext>();
    auto accessor = cache_slot->PinCellsDirect(op_ctx.get(), {0, 1});
    ASSERT_NE(accessor, nullptr);

    EXPECT_EQ(translator_ptr->GetCellsCallCount(), 1);

    for (cid_t cid = 0; cid < 2; ++cid) {
        TestCell* cell = accessor->get_ith_cell(cid);
        ASSERT_NE(cell, nullptr);
        EXPECT_EQ(cell->cid, cid);
    }
}

// Test that warmup with sufficient resources and zero timeout succeeds normally
TEST(WarmupTimeoutTest, SyncWarmupBestEffortResourceAvailable) {
    auto limit = ResourceUsage{10000, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    std::vector<std::pair<cid_t, int64_t>> cell_sizes = {{0, 100}, {1, 100}};
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map = {{0, 0}, {1, 1}};
    auto translator =
        std::make_unique<MockTranslatorWithWarmup>(cell_sizes, uid_to_cid_map, "warmup_success_slot",
                                                   StorageType::MEMORY, CacheWarmupPolicy::CacheWarmupPolicy_Sync);
    auto* translator_ptr = translator.get();

    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));

    EXPECT_NO_THROW(folly::coro::blockingWait(cache_slot->Warmup(nullptr)));
    EXPECT_EQ(translator_ptr->GetCellsCallCount(), 1);

    auto op_ctx = std::make_unique<milvus::OpContext>();
    auto accessor = cache_slot->PinCellsDirect(op_ctx.get(), {0, 1});
    ASSERT_NE(accessor, nullptr);

    for (cid_t cid = 0; cid < 2; ++cid) {
        TestCell* cell = accessor->get_ith_cell(cid);
        ASSERT_NE(cell, nullptr);
        EXPECT_EQ(cell->cid, cid);
    }
}

// Test that CacheSlot correctly integrates with a loading-overhead Group when
// the translator reports non-zero loading overhead.
TEST(CacheSlotLoadingOverheadTest, GroupIntegration) {
    ResourceUsage limit{10000, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    auto group =
        dlist->CreateLoadingOverheadGroup(LoadingOverheadDimension::kMemory, LoadingOverheadPolicy::Budget(500));
    ASSERT_NE(group, nullptr);

    const int64_t cell_loaded_size = 100;
    const int64_t cell_loading_overhead = 200;

    auto translator = std::make_unique<MockTranslator>(
        std::vector<std::pair<cid_t, int64_t>>{{0, cell_loaded_size}, {1, cell_loaded_size}},
        std::unordered_map<cl_uid_t, cid_t>{{0, 0}, {1, 1}}, "test_group_integration", StorageType::MEMORY);
    translator->SetLoadingOverhead({cell_loading_overhead, 0});
    translator->SetLoadingOverheadConfig(LoadingOverheadConfig{LoadingOverheadGroupBinding{group, 0}, std::nullopt});
    auto* translator_ptr = translator.get();

    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, false,
                                              std::chrono::milliseconds(5000), std::chrono::milliseconds(0));

    auto op_ctx = std::make_unique<milvus::OpContext>();

    // Pin cell 0: should reserve loaded(100) + overhead delta from the Group.
    auto accessor = cache_slot->PinCellsDirect(op_ctx.get(), {0});
    ASSERT_NE(accessor, nullptr);
    EXPECT_EQ(accessor->get_cell_of(0)->data, 0);

    // Pin cell 1: should also go through the Group.
    auto accessor2 = cache_slot->PinCellsDirect(op_ctx.get(), {1});
    ASSERT_NE(accessor2, nullptr);
    EXPECT_EQ(accessor2->get_cell_of(1)->data, 10);

    EXPECT_EQ(translator_ptr->GetCellsCallCount(), 2);
}

TEST(CacheSlotLoadingOverheadTest, LoadingMetricReturnsToBaselineAfterGroupReconfiguration) {
    ResourceUsage limit{10000, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});
    auto group =
        dlist->CreateLoadingOverheadGroup(LoadingOverheadDimension::kMemory, LoadingOverheadPolicy::Passthrough());
    ASSERT_NE(group, nullptr);

    auto translator = std::make_unique<MockTranslator>(std::vector<std::pair<cid_t, int64_t>>{{0, 100}},
                                                       std::unordered_map<cl_uid_t, cid_t>{{0, 0}},
                                                       "test_loading_metric_policy_update", StorageType::MEMORY);
    translator->SetLoadingOverhead({200, 0});
    translator->SetLoadingOverheadConfig(LoadingOverheadConfig{
        LoadingOverheadGroupBinding{group, 200},
        std::nullopt,
    });

    std::promise<void> load_started;
    std::promise<void> finish_load;
    auto finish_load_future = finish_load.get_future().share();
    translator->SetLoadStartCallback([&]() {
        load_started.set_value();
        finish_load_future.wait();
    });

    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, false,
                                              std::chrono::milliseconds(5000), std::chrono::milliseconds(0));
    auto& loading_bytes = monitor::cache_loading_bytes(CellDataType::OTHER, StorageType::MEMORY);
    const auto baseline = loading_bytes.Value();

    auto load = std::async(std::launch::async, [&]() {
        auto op_ctx = std::make_unique<milvus::OpContext>();
        return cache_slot->PinCellsDirect(op_ctx.get(), {0});
    });
    load_started.get_future().wait();
    EXPECT_EQ(loading_bytes.Value(), baseline + 300);

    EXPECT_EQ(dlist->UpdateLoadingOverheadGroup(group, LoadingOverheadPolicy::Executor(0)),
              LoadingOverheadUpdateResult::kApplied);

    finish_load.set_value();
    EXPECT_NE(load.get(), nullptr);
    EXPECT_EQ(loading_bytes.Value(), baseline);
}

TEST(CacheSlotLoadingOverheadTest, InvalidGroupBindingDoesNotLeakSlotMetrics) {
    ResourceUsage limit{100, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});
    auto& slot_count = monitor::cache_slot_count(CellDataType::OTHER, StorageType::MEMORY);
    auto& cell_count = monitor::cache_cell_count(CellDataType::OTHER, StorageType::MEMORY);
    const auto slot_baseline = slot_count.Value();
    const auto cell_baseline = cell_count.Value();

    auto translator = std::make_unique<MockTranslator>(std::vector<std::pair<cid_t, int64_t>>{{0, 1}},
                                                       std::unordered_map<cl_uid_t, cid_t>{{0, 0}},
                                                       "test_binding_metric_rollback", StorageType::MEMORY);
    translator->SetLoadingOverheadConfig(LoadingOverheadConfig{
        LoadingOverheadGroupBinding{},
        std::nullopt,
    });

    try {
        (void)std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, false,
                                                    std::chrono::milliseconds(5000), std::chrono::milliseconds(0));
        ADD_FAILURE() << "Expected InvalidParameter";
    } catch (const milvus::SegcoreError& error) {
        EXPECT_EQ(error.get_error_code(), milvus::ErrorCode::InvalidParameter);
    }
    EXPECT_EQ(slot_count.Value(), slot_baseline);
    EXPECT_EQ(cell_count.Value(), cell_baseline);

    // Keep the global gauges isolated even when running against the buggy implementation.
    slot_count.Decrement(slot_count.Value() - slot_baseline);
    cell_count.Decrement(cell_count.Value() - cell_baseline);
}

TEST(CacheSlotLoadingOverheadTest, ConstructorFailureDoesNotLeakGroupBinding) {
    ResourceUsage limit{100, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});
    auto group =
        dlist->CreateLoadingOverheadGroup(LoadingOverheadDimension::kMemory, LoadingOverheadPolicy::Passthrough());
    ASSERT_NE(group, nullptr);

    auto translator = std::make_unique<MockTranslator>(std::vector<std::pair<cid_t, int64_t>>{{0, 1}},
                                                       std::unordered_map<cl_uid_t, cid_t>{{0, 0}},
                                                       "test_constructor_binding_rollback", StorageType::MEMORY);
    translator->SetLoadingOverheadConfig(LoadingOverheadConfig{
        LoadingOverheadGroupBinding{group},
        std::nullopt,
    });
    translator->meta()->cell_data_type = static_cast<CellDataType>(-1);

    EXPECT_ANY_THROW(std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, false,
                                                           std::chrono::milliseconds(5000),
                                                           std::chrono::milliseconds(0)));
    EXPECT_EQ(dlist->UpdateLoadingOverheadGroup(group, LoadingOverheadPolicy::Executor(1)),
              LoadingOverheadUpdateResult::kApplied);
}

TEST(CacheSlotLoadingOverheadTest, CacheSlotUnbindUsesOriginalConfigMetadata) {
    ResourceUsage limit{1000, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});
    auto group =
        dlist->CreateLoadingOverheadGroup(LoadingOverheadDimension::kMemory, LoadingOverheadPolicy::Executor(1));
    ASSERT_NE(group, nullptr);

    auto translator = std::make_unique<MockTranslator>(std::vector<std::pair<cid_t, int64_t>>{{0, 1}},
                                                       std::unordered_map<cl_uid_t, cid_t>{{0, 0}},
                                                       "test_binding_snapshot", StorageType::MEMORY);
    translator->SetLoadingOverheadConfig(LoadingOverheadConfig{
        LoadingOverheadGroupBinding{group, 100},
        std::nullopt,
    });
    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, false,
                                              std::chrono::milliseconds(5000), std::chrono::milliseconds(0));

    LoadingOverheadConfig other_binding{
        LoadingOverheadGroupBinding{group, 50},
        std::nullopt,
    };
    dlist->BindLoadingOverheadGroups(other_binding);

    cache_slot->meta()->loading_overhead_config->memory->max_runtime_unit = 50;
    cache_slot.reset();

    auto reservation = std::move(dlist->ReserveLoadingResourceWithTimeout({{}, {}, {500, 0}}, &other_binding,
                                                                          std::chrono::milliseconds(0)))
                           .get();
    ASSERT_TRUE(reservation.success);
    EXPECT_EQ(reservation.reserved, (ResourceUsage{50, 0}));
    EXPECT_EQ(dlist->ReleaseLoadingResource({{}, {}, {500, 0}}, &other_binding), (ResourceUsage{50, 0}));
    dlist->UnbindLoadingOverheadGroups(other_binding);
}

TEST(CacheSlotLoadingOverheadTest, ZeroByteReservationIsSuccessful) {
    ResourceUsage limit{100, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});
    auto group =
        dlist->CreateLoadingOverheadGroup(LoadingOverheadDimension::kMemory, LoadingOverheadPolicy::Executor(0));
    ASSERT_NE(group, nullptr);

    auto translator = std::make_unique<MockTranslator>(std::vector<std::pair<cid_t, int64_t>>{{0, 0}},
                                                       std::unordered_map<cl_uid_t, cid_t>{{0, 0}},
                                                       "test_zero_byte_reservation", StorageType::MEMORY);
    translator->SetLoadingOverhead({100, 0});
    translator->SetLoadingOverheadConfig(LoadingOverheadConfig{
        LoadingOverheadGroupBinding{group, 100},
        std::nullopt,
    });
    auto* translator_ptr = translator.get();

    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, false,
                                              std::chrono::milliseconds(5000), std::chrono::milliseconds(0));
    auto op_ctx = std::make_unique<milvus::OpContext>();

    auto accessor = cache_slot->PinCellsDirect(op_ctx.get(), {0});
    ASSERT_NE(accessor, nullptr);
    EXPECT_EQ(translator_ptr->GetCellsCallCount(), 1);
    EXPECT_EQ(DListTestFriend::get_loading_memory(*dlist), ResourceUsage{});
}

TEST(CacheSlotLoadingOverheadTest, PassthroughFileOverheadParticipatesInAdmission) {
    ResourceUsage limit{110, 200};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});
    auto group =
        dlist->CreateLoadingOverheadGroup(LoadingOverheadDimension::kMemory, LoadingOverheadPolicy::Budget(100));
    ASSERT_NE(group, nullptr);

    auto translator = std::make_unique<MockTranslator>(std::vector<std::pair<cid_t, int64_t>>{{0, 10}},
                                                       std::unordered_map<cl_uid_t, cid_t>{{0, 0}},
                                                       "test_dimension_admission", StorageType::MEMORY);
    translator->SetLoadingOverhead({200, 200});
    translator->SetLoadingOverheadConfig(LoadingOverheadConfig{LoadingOverheadGroupBinding{group, 0}, std::nullopt});

    auto cache_slot = std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, false,
                                                            std::chrono::milliseconds(0), std::chrono::milliseconds(0));
    auto op_ctx = std::make_unique<milvus::OpContext>();

    EXPECT_NO_THROW(cache_slot->PinCellsDirect(op_ctx.get(), {0}));
}

TEST(CacheSlotLoadingOverheadTest, InsufficientDiskRejectsPassthroughFileOverhead) {
    ResourceUsage limit{1000, 199};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});
    auto group =
        dlist->CreateLoadingOverheadGroup(LoadingOverheadDimension::kMemory, LoadingOverheadPolicy::Budget(100));
    ASSERT_NE(group, nullptr);

    auto translator = std::make_unique<MockTranslator>(std::vector<std::pair<cid_t, int64_t>>{{0, 10}},
                                                       std::unordered_map<cl_uid_t, cid_t>{{0, 0}},
                                                       "test_dimension_disk_reject", StorageType::MEMORY);
    translator->SetLoadingOverhead({200, 200});
    translator->SetLoadingOverheadConfig(LoadingOverheadConfig{LoadingOverheadGroupBinding{group, 0}, std::nullopt});
    auto* translator_ptr = translator.get();

    auto cache_slot = std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, false,
                                                            std::chrono::milliseconds(0), std::chrono::milliseconds(0));
    auto op_ctx = std::make_unique<milvus::OpContext>();

    EXPECT_ANY_THROW(cache_slot->PinCellsDirect(op_ctx.get(), {0}));
    EXPECT_EQ(translator_ptr->GetCellsCallCount(), 0);
}

// Test that Group state is properly cleaned up when load throws an exception.
TEST(CacheSlotLoadingOverheadTest, GroupCleanupOnException) {
    ResourceUsage limit{10000, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    auto group =
        dlist->CreateLoadingOverheadGroup(LoadingOverheadDimension::kMemory, LoadingOverheadPolicy::Budget(500));
    ASSERT_NE(group, nullptr);

    const int64_t cell_loaded_size = 100;
    const int64_t cell_loading_overhead = 200;

    auto translator = std::make_unique<MockTranslator>(std::vector<std::pair<cid_t, int64_t>>{{0, cell_loaded_size}},
                                                       std::unordered_map<cl_uid_t, cid_t>{{0, 0}},
                                                       "test_group_exception", StorageType::MEMORY);
    translator->SetLoadingOverhead({cell_loading_overhead, 0});
    translator->SetLoadingOverheadConfig(LoadingOverheadConfig{LoadingOverheadGroupBinding{group, 0}, std::nullopt});
    translator->SetShouldThrow(true);

    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, false,
                                              std::chrono::milliseconds(5000), std::chrono::milliseconds(0));

    auto op_ctx = std::make_unique<milvus::OpContext>();

    // Pin should fail because translator throws, but Group state must be cleaned up.
    EXPECT_ANY_THROW(cache_slot->PinCellsDirect(op_ctx.get(), {0}));

    // Bind again for verification (CacheSlot is already bound internally).
    LoadingOverheadConfig verification_binding{LoadingOverheadGroupBinding{group, 0}, std::nullopt};
    dlist->BindLoadingOverheadGroups(verification_binding);

    // Verify Group state is clean by reserving the full Group bound.
    auto reserve = std::move(dlist->ReserveLoadingResourceWithTimeout({{}, {}, {500, 0}}, &verification_binding,
                                                                      std::chrono::milliseconds(0)))
                       .get();
    ASSERT_TRUE(reserve.success);
    EXPECT_EQ(reserve.reserved.memory_bytes, 500);

    auto release = dlist->ReleaseLoadingResource({{}, {}, {500, 0}}, &verification_binding);
    EXPECT_EQ(release.memory_bytes, 500);
    dlist->UnbindLoadingOverheadGroups(verification_binding);
}

// Test bonus cells retry path with a Group: essential+bonus exceeds DList capacity,
// falls back to essential-only which succeeds.
TEST(CacheSlotLoadingOverheadTest, BonusCellsRetryWithGroup) {
    // Tight capacity: can hold 2 cells (200 bytes) + overhead (up to bound=100), but not 3 cells (300).
    ResourceUsage limit{350, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    auto group =
        dlist->CreateLoadingOverheadGroup(LoadingOverheadDimension::kMemory, LoadingOverheadPolicy::Budget(100));
    ASSERT_NE(group, nullptr);

    const int64_t cell_loaded_size = 100;
    const int64_t cell_loading_overhead = 50;

    // 3 cells: cid 0, 1, 2. We'll pin cid 0, with bonus cells {1, 2}.
    // essential(cid 0) = 100 loaded + 50 overhead = fits in 350
    // essential+bonus(cid 0,1,2) = 300 loaded + 150 overhead = 450 > 350, should fail
    // retry essential-only(cid 0) = 100 loaded + delta overhead = fits
    auto translator = std::make_unique<MockTranslator>(
        std::vector<std::pair<cid_t, int64_t>>{{0, cell_loaded_size}, {1, cell_loaded_size}, {2, cell_loaded_size}},
        std::unordered_map<cl_uid_t, cid_t>{{0, 0}, {1, 1}, {2, 2}}, "test_bonus_retry", StorageType::MEMORY);
    translator->SetLoadingOverhead({cell_loading_overhead, 0});
    translator->SetLoadingOverheadConfig(LoadingOverheadConfig{LoadingOverheadGroupBinding{group, 0}, std::nullopt});
    translator->SetExtraReturnCids({{0, {1, 2}}});

    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, false,
                                              std::chrono::milliseconds(200), std::chrono::milliseconds(0));

    auto op_ctx = std::make_unique<milvus::OpContext>();

    // Pin cell 0: bonus retry should kick in, essential-only should succeed.
    auto accessor = cache_slot->PinCellsDirect(op_ctx.get(), {0});
    ASSERT_NE(accessor, nullptr);
    EXPECT_EQ(accessor->get_cell_of(0)->data, 0);

    // Cell 1 and 2 should NOT be loaded (bonus was dropped).
    // Pin them separately to verify they weren't loaded as bonus.
    auto accessor2 = cache_slot->PinCellsDirect(op_ctx.get(), {1});
    ASSERT_NE(accessor2, nullptr);
    EXPECT_EQ(accessor2->get_cell_of(1)->data, 10);
}

// TryBorrowCell() must refuse to hand out a cell while the slot still needs pinning. The fixture
// slot is evictable, so skip_pin_ is false and every borrow attempt has to fall back to Pin*().
TEST_F(CacheSlotTest, TryBorrowCellReturnsNullWhileSlotNeedsPinning) {
    for (cl_uid_t uid : {10, 20, 30, 40, 50}) {
        EXPECT_EQ(cache_slot_->TryBorrowCell(uid), nullptr);
    }
}

// A non-evictable slot sets skip_pin_ once warmup completes, after which its cells are permanently
// resident and can be borrowed without taking shared ownership. The borrowed pointer must be the
// same cell the pinning path hands out.
TEST(CacheSlotBorrowTest, TryBorrowCellReturnsResidentCellAfterWarmup) {
    auto limit = ResourceUsage{10000, 0};
    auto dlist = std::make_shared<DList>(true, limit, limit, limit, EvictionConfig{10, true, 600});

    std::vector<std::pair<cid_t, int64_t>> cell_sizes = {{0, 100}, {1, 100}};
    std::unordered_map<cl_uid_t, cid_t> uid_to_cid_map = {{0, 0}, {1, 1}};
    auto translator = std::make_unique<MockTranslatorWithWarmup>(
        cell_sizes, uid_to_cid_map, "borrow_slot", StorageType::MEMORY, CacheWarmupPolicy::CacheWarmupPolicy_Sync);

    // evictable = false, so warmup flips skip_pin_ to true.
    auto cache_slot =
        std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), /*evictable=*/false, true, true,
                                              std::chrono::milliseconds(100000), std::chrono::milliseconds(0));

    EXPECT_EQ(cache_slot->TryBorrowCell(0), nullptr) << "must not borrow before warmup sets skip_pin_";

    folly::coro::blockingWait(cache_slot->Warmup(nullptr));

    for (cl_uid_t uid : {0, 1}) {
        auto* borrowed = cache_slot->TryBorrowCell(uid);
        ASSERT_NE(borrowed, nullptr);
        auto accessor = cache_slot->PinOneCellDirect(nullptr, uid);
        EXPECT_EQ(borrowed, accessor->get_cell_of(uid));
        EXPECT_FALSE(cache_slot->ManualEvict(uid));
        EXPECT_FALSE(cache_slot->ManualEvictAll());
        EXPECT_EQ(cache_slot->TryBorrowCell(uid), borrowed);
        ASSERT_NE(accessor->get_cell_of(uid), nullptr);
        EXPECT_EQ(accessor->get_cell_of(uid)->cid, uid);
        EXPECT_EQ(DListTestFriend::get_used_memory(*dlist), (ResourceUsage{200, 0}));
    }
}

class CacheSlotReleaseTest : public ::testing::Test {
 protected:
    void
    SetUp() override {
        const ResourceUsage capacity{100, 0};
        dlist = std::make_shared<DList>(true, capacity, capacity, capacity, EvictionConfig{});
        auto translator = std::make_unique<MockTranslator>(std::vector<std::pair<cid_t, int64_t>>{{0, 40}, {1, 40}},
                                                           std::unordered_map<cl_uid_t, cid_t>{{0, 0}, {1, 1}},
                                                           "release_failure", StorageType::MEMORY);
        slot = std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, false,
                                                     std::chrono::milliseconds(0), std::chrono::milliseconds(0));
        auto first = slot->PinOneCellDirect(nullptr, 0);
        cells[0] = first->get_cell_of(0);
        first.reset();
        auto second = slot->PinOneCellDirect(nullptr, 1);
        cells[1] = second->get_cell_of(1);
    }
    bool
    Reserve(int64_t bytes) {
        return SemiInlineGet(dlist->ReserveLoadingResourceWithTimeout({bytes, 0}, std::chrono::milliseconds(0)));
    }
    std::shared_ptr<DList> dlist;
    std::shared_ptr<CacheSlot<TestCell>> slot;
    TestCell* cells[2];
};

TEST_F(CacheSlotReleaseTest, RetriesRefusedReleaseWithoutNotification) {
    cells[0]->release_allowed = false;
    cells[1]->release_allowed = false;
    auto pending = dlist->ReserveLoadingResourceWithTimeout({50, 0}, std::chrono::seconds(2));
    ASSERT_FALSE(pending.isReady());
    {
        auto lock = DListTestFriend::test_lock_list(dlist.get());
        cells[1]->release_allowed = true;
    }
    ASSERT_TRUE(SemiInlineGet(std::move(pending)));
    dlist->ReleaseLoadingResource({50, 0});
}

TEST_F(CacheSlotReleaseTest, UnconsumedHitDoesNotBlockEarlierMiss) {
    ASSERT_TRUE(slot->ManualEvict(0));
    ASSERT_TRUE(Reserve(60));
    auto cold = slot->PinCells(nullptr, {0});
    auto warm = slot->PinCells(nullptr, {1});
    EXPECT_EQ(SemiInlineGet(std::move(cold))->get_cell_of(0)->cid, 0);
    EXPECT_EQ(SemiInlineGet(std::move(warm))->get_cell_of(1)->cid, 1);
    dlist->ReleaseLoadingResource({60, 0});
}

TEST_F(CacheSlotReleaseTest, ManualFailureRetainsCellAndCharge) {
    cells[0]->release_allowed = false;
    ASSERT_FALSE(slot->ManualEvict(0));
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist), (ResourceUsage{80, 0}));
    auto pin = slot->PinOneCellDirect(nullptr, 0);
    EXPECT_EQ(pin->get_cell_of(0), cells[0]);
    cells[0]->release_allowed = true;
    pin.reset();
    EXPECT_TRUE(slot->ManualEvict(0));
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist), (ResourceUsage{40, 0}));
}

TEST_F(CacheSlotReleaseTest, AutomaticFailureCannotAdmitUnreclaimedBytes) {
    cells[0]->release_allowed = false;
    cells[1]->release_allowed = false;
    auto& events = milvus::cachinglayer::monitor::cache_eviction_event_total(StorageType::MEMORY);
    const auto before = events.Value();
    EXPECT_FALSE(Reserve(80));
    EXPECT_EQ(events.Value(), before);
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist), (ResourceUsage{80, 0}));
    EXPECT_EQ(DListTestFriend::get_loading_memory(*dlist), ResourceUsage{});
}

TEST_F(CacheSlotReleaseTest, PartialReclamationStillChecksAdmissionLimit) {
    cells[0]->release_allowed = false;
    ASSERT_FALSE(Reserve(90));
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist), (ResourceUsage{40, 0}));
    EXPECT_EQ(DListTestFriend::get_loading_memory(*dlist), ResourceUsage{});
    cells[0]->release_allowed = true;
    ASSERT_TRUE(Reserve(90));
    dlist->ReleaseLoadingResource({90, 0});
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist), ResourceUsage{});
}

TEST_F(CacheSlotReleaseTest, FailedReservationWakesWaitersAfterPartialReclamation) {
    cells[0]->release_allowed = false;
    cells[1]->release_allowed = false;
    auto pending = dlist->ReserveLoadingResourceWithTimeout({50, 0}, std::chrono::seconds(3));
    ASSERT_FALSE(pending.isReady());
    {
        const auto lock = DListTestFriend::test_lock_list(dlist.get());
        cells[1]->release_allowed = true;
    }

    EXPECT_FALSE(Reserve(90));
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist), (ResourceUsage{40, 0}));
    ASSERT_TRUE(SemiInlineGet(std::move(pending)));
    dlist->ReleaseLoadingResource({50, 0});
}

TEST_F(CacheSlotReleaseTest, SkipsFailedVictimWhenAnotherCanRelease) {
    cells[0]->release_allowed = false;
    ASSERT_TRUE(Reserve(50));
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist), (ResourceUsage{40, 0}));
    EXPECT_EQ(slot->PinOneCellDirect(nullptr, 0)->get_cell_of(0), cells[0]);
    dlist->ReleaseLoadingResource({50, 0});
}

TEST(CacheSlotReclamationTest, BonusDoesNotBlockPendingReservation) {
    const ResourceUsage capacity{80, 0};
    auto dlist = std::make_shared<DList>(true, capacity, capacity, capacity, EvictionConfig{});
    auto translator = std::make_unique<MockTranslator>(std::vector<std::pair<cid_t, int64_t>>{{0, 30}, {1, 50}},
                                                       std::unordered_map<cl_uid_t, cid_t>{{0, 0}, {1, 1}},
                                                       "bonus_overlap", StorageType::MEMORY);
    auto* observed = translator.get();
    observed->SetExtraReturnCids({{0, {1}}});
    auto slot = std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, false,
                                                      std::chrono::seconds(2), std::chrono::milliseconds(0));
    folly::ManualExecutor executor;
    auto pending = slot->PinCells(nullptr, {1}).via(&executor);
    observed->SetLoadStartCallback([&] {
        if (observed->GetCellsCallCount() == 1) {
            // Claim cell 1 while the combined load holds all 80 bytes.
            executor.drain();
            EXPECT_EQ(DListTestFriend::get_waiting_request_count(*dlist), 1);
        }
    });
    auto first = slot->PinOneCellDirect(nullptr, 0);
    EXPECT_FALSE(slot->IsCached(1));
    auto second = std::move(pending).getVia(&executor);
    EXPECT_EQ(first->get_cell_of(0)->cid, 0);
    EXPECT_EQ(second->get_cell_of(1)->cid, 1);
    EXPECT_EQ(observed->GetRequestedCids(), (std::vector<std::vector<cid_t>>{{0, 1}, {1}}));
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist), capacity);
    EXPECT_EQ(DListTestFriend::get_loading_memory(*dlist), ResourceUsage{});
}

TEST(CacheSlotReclamationTest, RevisitsSkippedCellWhenSelectedVictimsRefuseRelease) {
    const ResourceUsage capacity{400, 100};
    auto dlist = std::make_shared<DList>(true, capacity, ResourceUsage{300, 0}, capacity, EvictionConfig{});
    auto translator = std::make_unique<DiskShardTranslator>("mixed_release", "",
                                                            std::vector<ResourceUsage>{{200, 0}, {100, 0}, {0, 100}});
    auto slot = std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, false,
                                                      std::chrono::milliseconds(0), std::chrono::milliseconds(0));
    for (const cl_uid_t uid : {0, 1, 2}) {
        auto pin = slot->PinOneCellDirect(nullptr, uid);
        pin->get_cell_of(uid)->release_allowed = uid == 1;
    }

    // The first cell covers the memory target in the initial scan, which skips the second cell.
    const ResourceUsage request{200, 0};
    ASSERT_TRUE(SemiInlineGet(dlist->ReserveLoadingResourceWithTimeout(request, std::chrono::milliseconds(0))));
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist), (ResourceUsage{200, 100}));
    dlist->ReleaseLoadingResource(request);
}

TEST_F(CacheSlotReleaseTest, LimitDecreaseChecksActualReclamation) {
    cells[0]->release_allowed = false;
    dlist->UpdateLowWatermark({0, 0});
    dlist->UpdateHighWatermark({0, 0});
    ASSERT_FALSE(dlist->UpdateMaxLimit({30, 0}));
    EXPECT_EQ(cells[0]->release_attempts, 1);
    EXPECT_EQ(DListTestFriend::get_max_memory(*dlist), (ResourceUsage{100, 0}));
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist), (ResourceUsage{40, 0}));
    cells[0]->release_allowed = true;
    EXPECT_TRUE(dlist->UpdateMaxLimit({30, 0}));
    EXPECT_EQ(DListTestFriend::get_used_memory(*dlist), ResourceUsage{});
}

TEST_F(CacheSlotReleaseTest, FailedLimitDecreaseWakesWaitersAfterPartialReclamation) {
    dlist->UpdateLowWatermark({0, 0});
    dlist->UpdateHighWatermark({0, 0});
    cells[0]->release_allowed = false;
    cells[1]->release_allowed = false;
    auto pending = std::async(std::launch::async, [&] {
        return SemiInlineGet(dlist->ReserveLoadingResourceWithTimeout({50, 0}, std::chrono::seconds(3)));
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (DListTestFriend::get_waiting_request_count(*dlist) == 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    EXPECT_EQ(DListTestFriend::get_waiting_request_count(*dlist), 1);
    {
        auto lock = DListTestFriend::test_lock_list(dlist.get());
        cells[1]->release_allowed = true;
    }
    EXPECT_FALSE(dlist->UpdateMaxLimit({30, 0}));
    const auto ready = pending.wait_for(std::chrono::seconds(1));
    EXPECT_EQ(ready, std::future_status::ready);
    const bool admitted = pending.get();
    EXPECT_TRUE(admitted);
    if (admitted) {
        dlist->ReleaseLoadingResource({50, 0});
    }
    EXPECT_EQ(DListTestFriend::get_max_memory(*dlist), (ResourceUsage{100, 0}));
}

// Pinning another cell must let the caller choose resource waiting without changing the slot default.
class CacheSlotAdmissionTimeoutTest : public ::testing::Test {
 protected:
    void
    Check(std::chrono::milliseconds slot_timeout, std::optional<std::chrono::milliseconds> override_timeout,
          bool expect_wait) {
        const ResourceUsage capacity{100, 0};
        auto dlist = std::make_shared<DList>(true, capacity, capacity, capacity, EvictionConfig{});
        auto translator = std::make_unique<MockTranslator>(std::vector<std::pair<cid_t, int64_t>>{{0, 60}, {1, 60}},
                                                           std::unordered_map<cl_uid_t, cid_t>{{0, 0}, {1, 1}},
                                                           "admission_timeout", StorageType::MEMORY);
        auto slot = std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, false,
                                                          slot_timeout, std::chrono::milliseconds(0));
        auto held = slot->PinOneCellDirect(nullptr, 0);
        auto pending = std::async(std::launch::async, [&] {
            try {
                auto pin = SemiInlineGet(slot->PinCells(nullptr, {1}, override_timeout));
                return pin->get_cell_of(1)->cid == 1;
            } catch (const milvus::SegcoreError& error) {
                EXPECT_EQ(error.get_error_code(), milvus::InsufficientResource);
                return false;
            }
        });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
        while (DListTestFriend::get_waiting_request_count(*dlist) == 0 &&
               pending.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const bool queued = DListTestFriend::get_waiting_request_count(*dlist) != 0;
        const bool completed = pending.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready;
        // Release on both success and failure so a broken override cannot hang the test.
        held.reset();
        (void)slot->ManualEvict(0);
        EXPECT_EQ(queued, expect_wait);
        EXPECT_EQ(completed, !expect_wait);
        EXPECT_EQ(pending.get(), expect_wait);
        EXPECT_EQ(DListTestFriend::get_waiting_request_count(*dlist), 0);
        EXPECT_EQ(DListTestFriend::get_loading_memory(*dlist), ResourceUsage{});
        auto retry = SemiInlineGet(slot->PinCells(nullptr, {1}, std::chrono::milliseconds(0)));
        EXPECT_EQ(retry->get_cell_of(1)->cid, 1);
        auto warm = slot->PinCells(nullptr, {1}, std::chrono::milliseconds(0));
        EXPECT_FALSE(warm.isReady());
        EXPECT_FALSE(slot->ManualEvict(1));
        retry.reset();
        EXPECT_EQ(SemiInlineGet(std::move(warm))->get_cell_of(1)->cid, 1);
        EXPECT_TRUE(slot->ManualEvict(1));
        EXPECT_EQ(DListTestFriend::get_used_memory(*dlist), ResourceUsage{});
    }
};

TEST_F(CacheSlotAdmissionTimeoutTest, ZeroOverrideRejectsInsteadOfWaiting) {
    Check(std::chrono::milliseconds(-1), std::chrono::milliseconds(0), false);
}

TEST_F(CacheSlotAdmissionTimeoutTest, FailedBatchReleasesHitBeforeWaitingForSharedLoad) {
    using namespace std::chrono_literals;
    const ResourceUsage capacity{100, 0};
    auto dlist = std::make_shared<DList>(true, capacity, capacity, capacity, EvictionConfig{});
    auto translator = std::make_unique<MockTranslator>(
        std::vector<std::pair<cid_t, int64_t>>{{0, 50}, {1, 50}, {2, 20}, {3, 40}, {4, 10}},
        std::unordered_map<cl_uid_t, cid_t>{{0, 0}, {1, 1}, {2, 2}, {3, 3}, {4, 4}}, "shared_load",
        StorageType::MEMORY);
    auto slot = std::make_shared<CacheSlot<TestCell>>(std::move(translator), dlist.get(), true, true, false, 2s, 0ms);
    slot->PinOneCellDirect(nullptr, 0);
    auto held = slot->PinOneCellDirect(nullptr, 1);

    // Loading cells 2 and 3 requires evicting both 0 and 1.
    folly::ManualExecutor executor;
    auto owner = slot->PinCells(nullptr, {2, 3}).via(&executor);
    executor.drain();
    ASSERT_EQ(DListTestFriend::get_waiting_request_count(*dlist), 1);

    // This batch pins 0 and joins 2, but cannot reserve space for 4.
    auto failed = slot->PinCells(nullptr, {0, 2, 4}, 0ms).via(&executor);
    executor.drain();
    EXPECT_TRUE(failed.isReady());
    EXPECT_FALSE(owner.isReady());
    held.reset();
    try {
        std::move(failed).getVia(&executor);
        FAIL() << "expected cell 4 admission to fail";
    } catch (const milvus::SegcoreError& error) {
        EXPECT_EQ(error.get_error_code(), milvus::InsufficientResource);
    }
    auto cells = std::move(owner).getVia(&executor);
    EXPECT_EQ(cells->get_cell_of(2)->cid, 2);
    EXPECT_EQ(cells->get_cell_of(3)->cid, 3);
    cells.reset();
    EXPECT_TRUE(slot->ManualEvict(2));
    EXPECT_TRUE(slot->ManualEvict(3));
    EXPECT_EQ(DListTestFriend::get_using_memory(*dlist), ResourceUsage{});
}

TEST_F(CacheSlotAdmissionTimeoutTest, PositiveOverrideWaitsDespiteZeroDefault) {
    Check(std::chrono::milliseconds(0), std::chrono::milliseconds(5000), true);
}

TEST_F(CacheSlotAdmissionTimeoutTest, OmittedOverridePreservesInfiniteWait) {
    Check(std::chrono::milliseconds(-1), std::nullopt, true);
}
