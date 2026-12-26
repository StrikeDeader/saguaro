// runtime/experts/include/saguaro/experts/ram_evictable.hpp - the expert RAM store as the broker's give-way step
// `expert_ram_tier` (MEM-7), so that a family registers it and writes no give-way of its own.
#pragma once

#include "saguaro/experts/source.hpp"
#include "saguaro/mem/evictable.hpp"

#include <string_view>

namespace saguaro::experts {

class RamEvictable final : public mem::Evictable {
public:
    explicit RamEvictable(ExpertSource& src) : src_(src) {}
    mem::Owner owner() const override { return mem::Owner::experts; }
    mem::GiveRank rank() const override {
        for (const auto& s : config::kGiveWayOrder)
            if (std::string_view(s.id) == "expert_ram_tier") return s.rank;
        return 0;
    }
    // only the unpinned part can go, whichever kind of host memory is asked for
    size_t releasable(mem::Where where, int) const override { return host(where) ? (size_t) src_.can_give() : 0; }
    double cost_per_byte() const override { return 1.0; }
    size_t release(mem::Where where, int, size_t want, mem::QuietPoint) override {
        return host(where) ? (size_t) src_.give_way(want) : 0;
    }
    // Reads the drive: the broker calls it off the step.
    void offer(mem::Where where, int, size_t room) override {
        std::string err;
        if (host(where)) (void) src_.take_back(room, err);
    }

private:
    static bool host(mem::Where w) { return w == mem::Where::host_pageable || w == mem::Where::host_pinned; }
    ExpertSource& src_;
};

}  // namespace saguaro::experts
