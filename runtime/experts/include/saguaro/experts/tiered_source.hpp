// runtime/experts/include/saguaro/experts/tiered_source.hpp - ExpertSource over the RAM store and the file tier: an
// expert in RAM is read there, any other through the file tier's cache.
#pragma once

#include "saguaro/experts/file_tier.hpp"
#include "saguaro/experts/ram_store.hpp"

#include <atomic>
#include <string>
#include <vector>

namespace saguaro::experts {

class TieredSource final : public ExpertSource {
public:
    TieredSource(ExpertLayout layout, HostMem& mem) : layout_(std::move(layout)), files_(layout_, mem), ram_(layout_, mem) {}
    ~TieredSource() override { stop(); }

    /// Opens the files, then fills the RAM store with `ranked` (hottest first; experts a card holds are left out by the
    /// caller, or kept in when they must survive the card giving them up).
    bool open(const std::vector<RamStore::Pair>& ranked, const FileOptions& f, const RamOptions& r, std::string& err);

    const ExpertLayout& layout() const override { return layout_; }
    bool begin(int64_t layer, const int32_t* experts, int64_t n, Batch& out, std::string& err) override;
    bool wait_some(Batch& b, std::vector<int32_t>& landed, std::string& err) override;
    void prefetch(int64_t layer, const int32_t* experts, int64_t n) override;
    bool copy_many(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n, std::string& err) override;
    Tier tier(int64_t layer, int64_t expert) const override;
    uint64_t give_way(uint64_t want) override { return ram_.give_way(want); }
    uint64_t can_give() const override { return ram_.can_give(); }
    uint64_t take_back(uint64_t room, std::string& err) override { return ram_.take_back(room, err); }
    void stop() override;
    SourceStats stats() const override;

    RamStore& ram() { return ram_; }
    FileTier& files() { return files_; }

private:
    void drop(Batch& b) override;

    ExpertLayout layout_;
    FileTier files_;   // before ram_: the store reads through it
    RamStore ram_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> ram_hits_{0};
};

}  // namespace saguaro::experts
