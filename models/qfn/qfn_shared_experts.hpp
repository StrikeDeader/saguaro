// models/qfn/qfn_shared_experts.hpp - QFN's experts out of the shared store (runtime/experts): the RAM store and the
// drive behind the source every path of the engine reads (strata::core::ExpertSource) - the CPU lane, the PCIe share,
// the adaptive tier, the prompt pipe, the expert cache's fill.  It stands where the engine's own RAM arena stood.
#pragma once

#include "saguaro/experts/tiered_source.hpp"
#include "saguaro/mem/host_book.hpp"
#include "saguaro_qfn/core/expert_source.hpp"
#include "saguaro_qfn/kernels/cpu/expert_layout.hpp"

#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace saguaro::model::qfn {

// The native pack's experts by file, offset and stride (gate, up, down), the bytes as the engine's blob holds them.
// `gguf`: the --native shard; the others stand beside it.  False + err: this pack's experts are not in its GGUF files.
bool shared_layout(const strata::kernels::cpu::ExpertLayout& lay, const std::string& gguf, experts::ExpertLayout& out,
                   std::string& err);

struct SharedExpertOptions {
    uint64_t ram_bytes = ~uint64_t{0};      // at most; less when the machine has less
    uint64_t headroom = 4ull << 30;         // RAM left to the system
    uint64_t file_bytes = 1ull << 30;       // the drive's cache, taken only when the RAM does not hold every expert
    uint64_t pin_bytes = ~uint64_t{0};      // of the RAM, what the cards may read directly when it does not hold every expert
    std::vector<int> layer_node;            // each layer's NUMA node (its card's); empty: any
    const mem::HostBook* book = nullptr;    // the host's free RAM; null: the machine's own reading
    bool granted = false;                   // `ram_bytes` is the host plan's grant: what the chats were promised is already out of it
};

class SharedExperts final : public strata::core::ExpertSource {
public:
    using Pair = std::pair<int32_t, int32_t>;
    SharedExperts();
    ~SharedExperts() override;

    // `ranked`: hottest first, the experts the cards will hold last.
    bool open(experts::ExpertLayout layout, const std::vector<Pair>& ranked, const SharedExpertOptions& o, std::string& err);
    const std::string& note() const { return note_; }
    bool whole() const { return whole_; }                    // every expert came into RAM at the start
    experts::TieredSource& store() { return *src_; }
    uint64_t take_back(uint64_t room, std::string& err) { return src_->take_back(room, err); }
    // An adaptive round landed: the card took `in`; the RAM keeps `out` in its place when it holds only `in`.
    void swapped(int32_t layer, int32_t in, int32_t out);

    const uint8_t* blob(int64_t layer, int64_t expert) override;
    int64_t reads() const override { return reads_.load(std::memory_order_relaxed); }
    bool pinned(int64_t layer, int64_t expert) const override;
    const uint8_t* device_alias(int64_t layer, int64_t expert) const override;
    bool pcie_layer(int64_t layer) const override { return pcie_[(size_t) layer] != 0; }
    void prefetch(int64_t layer, int64_t expert) override;
    void prefetch(int64_t layer, const int64_t* experts, int64_t n) override;
    void warm(int64_t layer, const int64_t* experts, int64_t n) override { prefetch(layer, experts, n); }
    bool warms() const override { return !whole_; }
    bool transient(int64_t layer, int64_t expert) const override { return src_->tier(layer, expert) != experts::Tier::Ram; }
    bool copy_blob(int64_t layer, int64_t expert, uint8_t* dst) override;
    bool copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) override;
    uint64_t relieve_ram(uint64_t bytes) override { return src_->give_way(bytes); }
    uint64_t relievable_ram_bytes() const override { return src_->can_give(); }
    uint64_t resident_ram_bytes() const override { return src_->ram().bytes(); }
    strata::core::reader_fence::Mark mark_reads() override { return src_->ram().fence().enter(); }
    strata::core::reader_fence::AsyncHold mark_reads_async() override { return src_->ram().fence().hold_async(); }

private:
    class Pins;                              // cudaHostRegister through the engine's ledgered route
    std::unique_ptr<Pins> pins_;
    std::unique_ptr<experts::OsHostMem> mem_;
    std::unique_ptr<experts::TieredSource> src_;
    std::vector<uint8_t> pcie_;
    bool whole_ = false;
    std::string note_;
    std::atomic<int64_t> reads_{0};
    // Experts read from the drive stay in their cache slots for the next `hold_` such reads: the engine keeps a pointer
    // for a few layers, the adaptive tier for a window.
    std::mutex mu_;
    std::deque<int32_t> held_;
    size_t hold_ = 0;
};

}  // namespace saguaro::model::qfn
