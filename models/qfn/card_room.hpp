#pragma once
// VRAM on a full card before a prompt read: cached window graphs go first, then expert slots; with too little still free
// the read is refused, and only its request ends (HostLoop).

#include "saguaro_qfn/core/host_grow_room.hpp"

#include <cstdint>
#include <string>

namespace saguaro::model::qfn {

// Is an engine's error a refused allocation?
inline bool no_memory(const std::string& err) {
    return err.find("out of memory") != std::string::npos || strata::core::host_grow::refused_grow(err);
}

inline constexpr uint64_t kCardLeast = 24ull << 20;   // under it a launch may be refused, which ends the engine

// free_now(): bytes free on the card; free_graphs(); give_way(bytes): expert slots go until that much is free.
template <class Free, class Graphs, class Give>
bool make_card_room(int dev, uint64_t want, Free&& free_now, Graphs&& free_graphs, Give&& give_way, uint64_t& had, uint64_t& has,
                    std::string& err) {
    had = has = free_now();
    if (had >= want) return true;
    free_graphs();
    if (free_now() < want) give_way(want);
    has = free_now();
    if (has >= kCardLeast) return true;
    err = "card " + std::to_string(dev) + " has no VRAM left for a prompt read, " + std::to_string(has >> 20) + " MiB free (out of memory)";
    return false;
}

}  // namespace saguaro::model::qfn
