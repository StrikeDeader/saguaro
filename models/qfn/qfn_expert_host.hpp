// models/qfn/qfn_expert_host.hpp - QFN's experts under the model host: their store is the shared one
// (qfn_shared_experts.hpp), and the cards' caches give room to the conversations and take it back.  The give and the
// take-back are saguaro-qfn's (program/evict_experts.hpp, wired as generate.cpp's make_vram_evictable); who asks, and when,
// is the host's budget (Model::give_way / take_back / give_ram).
#pragma once

#include "qfn_engine.hpp"   // LoadState
#include "qfn_host.hpp"     // ExpertPlan
#include "qfn_shared_experts.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata::program { class ExpertVramEvictable; }

namespace saguaro::model::qfn {

class ExpertHost {
public:
    explicit ExpertHost(LoadState& st);
    ~ExpertHost();

    // Before QfnEngine::load(): the experts' source is the shared store and the caches can give way.
    // SAGUARO_QFN_SHARED_EXPERTS=0: the engine's own RAM arena; SAGUARO_QFN_GIVE_WAY=0: the caches keep their size.
    void before_load(const ExpertPlan& plan);
    // After the prompt path is laid out: `loan_first(stage)`, the first slot its loan may take (-1: none).
    void after_load(const std::function<int64_t(size_t)>& loan_first);

    SharedExperts* shared() { return shared_.get(); }
    int64_t loan_floor(const strata::core::ExpertCache* c) const;   // the lowest slot a prompt loan may reach into

    // Nothing may be in flight on the card: no window, no read, no swap.  The bytes given or taken.
    uint64_t give_way(int dev, uint64_t bytes);
    uint64_t take_back(int dev, uint64_t bytes);
    // The experts' copies in RAM, coldest first (the drive serves them then), and back while the host has room.
    uint64_t give_ram(uint64_t bytes);
    void quiet();
    int64_t ram_held() const;               // -1: not the shared store
    int64_t ram_moves() const { return ram_moves_; }   // counts the changes of what RAM holds
    void swapped(int32_t layer, int32_t in, int32_t out);

private:
    struct Card;
    Card* card(int dev);
    bool upload(const Card& c);
    strata::core::ExpertSource* open(const std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err);

    LoadState& st_;
    ExpertPlan plan_;
    std::unique_ptr<SharedExperts> shared_;
    std::vector<std::unique_ptr<Card>> cards_;
    uint64_t ram_given_ = 0;
    int64_t ram_moves_ = 0;
};

}  // namespace saguaro::model::qfn
