// runtime/mem/include/saguaro/mem/host_book.hpp - what a model is told about the host's RAM when it is bound
// (model.hpp's BindInput): the ledger its own host memory is written into, and what may still be taken.  The plan says
// what a model may have; this says what the machine has at that moment, other programs included.
#pragma once

#include "saguaro/mem/ledger.hpp"

#include <cstdint>
#include <functional>

namespace saguaro::mem {

struct HostBook {
    Ledger* ledger = nullptr;             // null: nothing is noted
    std::function<uint64_t()> free;       // the RAM that can be taken with the system's reserve kept; any thread
    std::function<uint64_t()> promised;   // of it, what the conversations were promised and do not hold yet; serve thread

    // What a store of experts may take now: the conversations come first (QFN's tier_room).  No reading: no limit.
    uint64_t expert_room() const {
        const uint64_t f = free ? free() : ~uint64_t{0}, p = promised ? promised() : 0;
        return f == ~uint64_t{0} ? f : f > p ? f - p : 0;
    }
};

/// Everything the owner holds in host RAM, pinned or not, on every node.
inline uint64_t host_bytes(const Ledger& l, Owner owner) {
    uint64_t n = 0;
    for (int node = 0; node < Ledger::kMaxSlots; ++node)
        n += l.bytes(owner, Where::host_pageable, node) + l.bytes(owner, Where::host_pinned, node);
    return n;
}

}  // namespace saguaro::mem
