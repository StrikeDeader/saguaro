// include/saguaro_qfn/program/eidle_park.hpp - 1.3.5 (eidle-nonblocking): the room decision of the elastic-idle save.
//
// The elastic-idle park (SAGUARO_ELASTIC_IDLE) must not stop the batch: 1.3.4's refusals fell back to writing the
// whole conversation straight from the GPU to disk ON THE BATCH LOOP (write_now - measured up to 37.5 s on mangonel,
// every slot stopped behind it).  Since 1.3.5 a refusal KEEPS the slot (the conversation stays where it is, its VRAM
// stays with it, the idle tick retries after another idle stretch) rather than evict it with a synchronous disk
// write; the room decision below is the pure form of that check - the host RAM a capture needs against the floor the
// host must keep.  No room, or none known: keep.  The capture itself, the VRAM give-back after it, and the hand-off
// of the host image to the session folder's background writer are the engine's (generate.cpp's park_body, `eidle`).
// Pure (no GPU, no clock, no allocation): the caller passes in what it knows and applies what comes back.
#pragma once

#include <cstdint>
#include <optional>

namespace strata::program {

/// True when the host has room for a capture of `allocation` bytes over the `floor` bytes it must keep free.
/// `available` nullopt (the RAM could not be read): NO room - a capture the guard cannot price is a capture that
/// can stall the batch, so the slot is kept.  (The same arithmetic as conversation_memory_admit's, kept pure here
/// so the decision is unit-testable: eidle_park_test.)
inline bool eidle_room(std::optional<uint64_t> available, uint64_t allocation, uint64_t floor) {
    return available.has_value() && *available >= floor && allocation <= *available - floor;
}

}  // namespace strata::program