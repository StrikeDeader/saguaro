// app/model_host/tests/toy_family.hpp - "toy", a test family on include/saguaro/model/model.hpp: the model host's
// CPU tests drive the loop through it (no weights, no GPU).
//
// It keeps the contract a real family keeps and checks the runtime keeps its side:
//   - every bit of state lives in the runtime's parts: "cells" (per cell, position-major: the token at each
//     position), "acc" (fixed: the running hash and its length, recurrent state like NemoChonk's), "win" (fixed:
//     the last decode window's per-cell hashes, the roll-back NemoChonk's windows give), "meta" (fixed, host tier);
//   - pos == length continues, pos 0 starts over, pos inside the last decode window rolls back, anything else is
//     refused - NemoChonk's rule (models/nemochonk/model/nc_state.hpp);
//   - every call re-derives the hash from the cells and refuses a state whose "acc" disagrees, so a park /
//     restore / save that loses a byte fails the call;
//   - the logits peak on next_token(hash) (+10 over a small hash-derived floor), so greedy decoding is
//     toy_greedy() below exactly, and a sampled request sees a real distribution;
//   - the drafter proposes next_token chains, every third draft wrong, so drafts are accepted and rejected.
// Host memory only: a region on a gpu::fake "device" is host memory underneath.
#pragma once

#include "saguaro/model/model.hpp"

#include <cstdint>
#include <vector>

namespace toy {

inline constexpr int kVocab = 256;   // a byte vocabulary: the server's ByteIdTokenizer serves a chat over it
inline constexpr int kMaxWin = 8;
inline constexpr int64_t kContext = 1024;

uint64_t mix(uint64_t h, int32_t tok);
int32_t next_token(uint64_t h);
// The greedy continuation of `prompt`: n tokens, stopping after `stop` when it is >= 0.
std::vector<int32_t> toy_greedy(const std::vector<int32_t>& prompt, int n, int32_t stop = -1);

saguaro::model::ModelSpec describe(const saguaro::model::ModelConfig& cfg);
std::unique_ptr<saguaro::model::Model> make(const saguaro::model::ModelConfig& cfg);
void register_toy();

// Failure injection (the tests'): decode call number `fail_at` (1-based; 0: never) fails; with `lose` it also
// sets `lost` - a sticky device error the test's memory then reports on every copy.
struct Faults {
    int fail_at = 0;
    bool lose = false;
    bool lost = false;
};
Faults& faults();

}  // namespace toy
