// models/nemochonk/model/nc_experts.hpp - N1.3: the routed experts' residency (ARCH 5.5-5.7, D-002), the family's
// port of QFN's expert source (engines/qfn/src/core/expert_source.cpp): every (block, expert) lives in one of three
// tiers - the VRAM cache (a slot pool per card, the experts its stage's blocks run), the RAM tier (owned host
// copies, QFN's resident RAM store) and the file tier (pread from the pack at the tensor's offset, QFN's
// FileExpertSource::spans / pread_full).  A step's picks hit the VRAM cache or run on the CPU lane from the RAM
// tier (a file-tier miss reads into the lane's staging first) - NemoChonk has no streamed-to-card expert path:
// the lane computes misses where QFN would stage them through a ring (the lane is the family's miss path,
// PLAN-nemochonk section 5).  The warm profile is QFN's expert-profile.bin idea (usage counts per (block, expert),
// text here): the bind's first fill takes the hottest; refill() at a quiet point swaps the hottest misses in for
// the coldest residents, a bounded number a call (QFN's per-step refill budget).  Give-way (config::kGiveWayOrder):
// rank 5 the RAM tier coldest first (its experts fall to the file tier), rank 7 the VRAM cache coldest first (its
// experts fall to the lane), each a mem::Evictable.  The layer split places each block's cache on its card.
#pragma once

#include "nemochonk/model/nc_dev.hpp"
#include "saguaro/experts/ram_refill.hpp"
#include "saguaro/experts/tiered_source.hpp"
#include "saguaro/mem/evictable.hpp"
#include "saguaro/mem/host_book.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace nemochonk::model {


struct ResidencyOpts {
    int64_t vram_experts = -1;   // VRAM cache slots per card over its blocks; -1 = every expert of its blocks
    int64_t ram_experts = -1;    // RAM-tier copies over all blocks; -1 = every expert not in VRAM, 0 = file tier only
    // per card (card, slots): the host's sized cache (ModelConfig::cache_slots); a card not named takes vram_experts
    std::vector<std::pair<int, int64_t>> vram_per_card;
    int64_t stream_cap = -1;     // a read's streamed experts a layer at most (-1: any; past it the CPU lane)
    std::vector<std::pair<int, int64_t>> stream_per_card;   // (card, cap): the host's sized stage, over stream_cap
    int64_t ram_bytes = -1;      // the RAM store's bytes at most, under SAGUARO_NC_EXPERT_TIER (-1: any)
    const saguaro::mem::HostBook* host = nullptr;   // the host's ledger and free RAM (null: neither), for that store
    saguaro::experts::RefillPace ram_pace;   // how what the store gave back is read in again
    int refill_swaps = 64;       // refill()'s bound a call
    std::string profile;         // the warm profile: read at build(), written by save_profile()
};

struct ExpertStats {
    uint64_t vram_hits = 0, lane_ram = 0, lane_file = 0, refills = 0, evictions = 0, gave_vram = 0, gave_ram = 0, took_vram = 0;
    uint64_t uploads = 0;   // experts copied into a slot (put)
    uint64_t stream_copies = 0, stream_partial = 0;   // a read's streamed experts; layers that streamed
                                                      // only part of their misses (NEMOCHONK_STREAM_PARTIAL)
};

class NcExperts {
public:
    // one MoE block's routed experts: its card, the two tensors' types, the bytes an expert, the file offsets
    struct Layer {
        int block = -1, dev = 0;
        int node = -1;   // the card's NUMA node
        uint32_t t_up = 0, t_down = 0;
        size_t n = 0, up_e = 0, down_e = 0;
        uint64_t off_up = 0, off_down = 0;   // the tensors' byte offsets in the pack
        const uint8_t* map_up = nullptr;     // the mapped tensors (the file tier's source when no fd)
        const uint8_t* map_down = nullptr;
        bool cache = true;   // false: never in VRAM (the card has no rows for the type) - the lane only
        // expert parallel within a P2P pair (DS4_EP's pairing): half the layer's experts (alternate by heat) live on
        // this card instead of `dev`; only when every expert fits in VRAM (build() drops it otherwise)
        int far_dev = -1;
        // the pair partner EP was planned with (add_layer's far_dev): a give-way on either card of the pair turns EP
        // off (far_dev -1, every expert its owner's); take_vram turns it back on once both pools hold all again.
        // SAGUARO_NC_EP_PER_LAYER: only the layers whose experts the give-way actually evicted go off, and
        // take_vram brings a layer back as soon as its own split fits the allocated slots
        int ep_dev = -1;
        double far_part = 0;   // the partner's part of the layer's experts (0: NEMOCHONK_EP_SHARE / half)
    };

    NcExperts();
    ~NcExperts();
    NcExperts(const NcExperts&) = delete;
    NcExperts& operator=(const NcExperts&) = delete;

    int add_layer(const Layer& L);   // the layer's index here
    // the tiers by the options and the profile (or the first experts of each block in turn); `path` the pack
    void build(const ResidencyOpts& o, const std::string& path);
    bool all_resident() const { return all_resident_; }

    // the step's view: the device pointer tables (n entries each, null = the lane) on the layer's card
    const uint8_t* const* up_tab(int li) const;
    const uint8_t* const* down_tab(int li) const;
    bool in_vram(int li, int e) const { return slot_of_[(size_t) li][(size_t) e] >= 0; }
    // expert parallel (Layer::far_dev kept by build()): the far card's tables (null where the expert is the owner's)
    bool ep(int li) const { return L_[(size_t) li].far_dev >= 0; }
    const uint8_t* const* far_up_tab(int li) const;
    const uint8_t* const* far_down_tab(int li) const;
    const uint8_t* const* far_up_on_owner(int li) const;   // far_up_tab's up half, on the owner's card
    int dev_of(int li, int e) const {
        return !far_.empty() && !far_[(size_t) li].empty() && far_[(size_t) li][(size_t) e] ? L_[(size_t) li].far_dev
                                                                                             : L_[(size_t) li].dev;
    }
    bool layer_resident(int li) const {   // every expert of the layer in VRAM (a decode step's picks stay on the card)
        for (int s : slot_of_[(size_t) li])
            if (s < 0) return false;
        return true;
    }
    // the host mirror of the layer's tables (up | down, n entries each; what up_tab / down_tab hold on the card)
    const std::vector<const uint8_t*>& host_tab(int li) const { return tab_h_[(size_t) li]; }
    // the expert's host bytes for the lane: the RAM tier's copy, else a file read into `stage` (up then down)
    // Under SAGUARO_NC_EXPERT_TIER they stay where the store has them while `hold` holds them (null: copied to `stage`).
    void host_rows(int li, int e, std::vector<uint8_t>& stage, const uint8_t** up, const uint8_t** down,
                   saguaro::experts::Batch* hold = nullptr);
    void note_use(int li, const int32_t* ids, size_t n);
    void note_stream(size_t n, bool partial) {   // stream_in's copy count, from moe_start's thread
        st_.stream_copies += n;
        if (partial) ++st_.stream_partial;
    }
    int refill();   // at a quiet point: the hottest misses into free / coldest slots; the swaps made

    // give-way (mem::Evictable through evictables(); also called directly)
    size_t vram_bytes(int dev) const;
    size_t ram_bytes() const;
    size_t give_vram(int dev, size_t want);
    // the card's given chunks back, up to `want` bytes and the build's cap (refill() then fills them); the bytes
    size_t take_vram(int dev, size_t want);
    size_t slot_bytes(int dev) const;   // one slot of the card's pool (0: none)
    int64_t cacheable(int dev) const;   // the card's experts the cache could hold (its cache layers')
    int64_t live_slots(int dev) const;  // the card's slots in allocated chunks (filled or free)
    size_t give_ram(size_t want);
    // at a quiet point: what give_ram took from the shared store is read in again beside the steps, as far as the RAM is
    // free (true: under way); the family's own copies stay given
    bool take_ram();
    saguaro::experts::TieredSource* tier() { return tier_.get(); }   // (null: the family's own copies)
    std::vector<saguaro::mem::Evictable*> evictables();

    // part 0: every pick; 1: the steps' alone (counted while in_step is set); 2: the reads'
    bool save_profile(const std::string& path, int part = 0) const;
    bool in_step = false;
    bool load_profile(const std::string& path);
    const ExpertStats& stats() const { return st_; }
    // DS4_EP's share (NEMOCHONK_EP_SHARE, nc_ep.hpp): the partner's pool for the owner's experts takes this
    // share of the expert room; read lazily at the first layer that runs EP (read_ep_share), the pool pick's cap
    double ep_share() const { return ep_share_; }
    bool ep_per_layer() const { return ep_per_layer_; }   // SAGUARO_NC_EP_PER_LAYER read at build()
    int64_t resident(int dev) const;   // experts in the card's cache
    int64_t in_ram() const;
    size_t n_layers() const { return L_.size(); }
    const Layer& layer(int li) const { return L_[(size_t) li]; }
    std::string summary() const;

private:
    struct Pool;   // a card's slots
    struct Gw;     // the two Evictables
    Pool& pool(int dev);
    void publish(int li);   // the layer's pointer tables to its card
    void put(int li, int e, int slot);
    void evict(int li, int e);
    // expert parallel off / on for the pair `dev` is in (mu_ held); on only when every expert of the pair's
    // layers fits the two pools' allocated slots again - the experts that change card move, the rest stay
    void ep_off(int dev);
    bool ep_on(int dev);
    // per-layer EP (SAGUARO_NC_EP_PER_LAYER): one layer off (its far experts leave, far_dev -1), and the
    // layers the pair lost back on as a set, only when their by-number split fits the two pools' slots
    void ep_off_layer(int li);
    bool ep_on_per_layer(int dev);
    void open_tier(const std::vector<saguaro::experts::RamStore::Pair>& ranked);
    void read_ep_share();   // NEMOCHONK_EP_SHARE, parsed once at the first EP use (a no-EP build never reads it)
    void fill_free(Pool& P);   // the pool's free slots: the hottest misses of the layers it serves, no eviction
    double heat(int li, int e) const { return use_[(size_t) li][(size_t) e]; }

    std::vector<Layer> L_;
    std::vector<std::vector<int>> slot_of_;                   // (layer, expert) -> the card pool's slot, -1 none
    std::vector<std::vector<std::vector<uint8_t>>> ram_;      // (layer, expert) -> the RAM copy (empty none)
    std::unique_ptr<saguaro::experts::HostMem> tier_mem_;     // SAGUARO_NC_EXPERT_TIER: the shared store, ram_ stays empty
    std::unique_ptr<saguaro::experts::TieredSource> tier_;
    std::unique_ptr<saguaro::experts::RamRefill> ram_refill_;
    std::vector<std::vector<double>> use_;                    // the warm profile's counts
    std::vector<std::vector<double>> step_use_;               // the picks of steps among them (empty until one)
    std::vector<std::unique_ptr<Pool>> pools_;
    std::vector<std::vector<const uint8_t*>> tab_h_;          // host mirrors of the tables (up | down)
    std::vector<dev::Buf> tab_d_;                             // the tables on the cards
    std::vector<dev::Buf> tab_fd_;                            // expert parallel: the far card's tables
    std::vector<dev::Buf> tab_fo_;                            // expert parallel: the far up table, on the owner
    std::vector<std::vector<char>> far_;                      // (layer, expert) -> lives on the far card
    std::vector<int> dirty_;
    std::unique_ptr<Gw> gw_;
    ResidencyOpts o_;
    bool ep_per_layer_ = false;   // SAGUARO_NC_EP_PER_LAYER=1 (read at build, logged there): off/on per layer
    bool ep_share_set_ = false;
    double ep_part_of(const Layer& L) const { return !ep_share_set_ && L.far_part > 0 ? L.far_part : ep_share_; }
    double ep_share_ = 0.5;   // DS4_EP's share (NEMOCHONK_EP_SHARE, read at the first EP use; the pool pick's cap)
    bool ep_share_read_ = false;
    std::string path_;
    int fd_ = -1;
    bool all_resident_ = true;
    mutable std::mutex mu_;
    ExpertStats st_;
};

}  // namespace nemochonk::model
