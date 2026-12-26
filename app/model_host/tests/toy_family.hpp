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
//
// The picture step (host-pictures-141): a pack whose name carries "pic" gets the family's synthetic tower
// (SyntheticTower below - the plan's "CPU tests with a synthetic encoder": no mmproj, no card, deterministic
// rows) and its spec declares it (caps.images, ModelSpec::vision); the Model hands the tower over through
// tower(), and every prefill that carries pictures records them (PicSeen) so a test can check the rows'
// places, counts and bits.  A pack carrying "slow" decodes 3 ms a step (the row a picture must not wait for).
#pragma once

#include "saguaro/model/model.hpp"

#include <atomic>
#include <cstdint>
#include <vector>

namespace toy {

inline constexpr int kVocab = 256;   // a byte vocabulary: the server's ByteIdTokenizer serves a chat over it
inline constexpr int kMaxWin = 8;
inline constexpr int64_t kContext = 1024;

uint64_t mix(uint64_t h, int32_t tok);
int32_t next_token(uint64_t h);
// The logits row the model writes at the state `h` (host-logprobs-142: the tests' known logits).
void write_logits(float* row, uint64_t h);
// The greedy continuation of `prompt`: n tokens, stopping after `stop` when it is >= 0.
std::vector<int32_t> toy_greedy(const std::vector<int32_t>& prompt, int n, int32_t stop = -1);

saguaro::model::ModelSpec describe(const saguaro::model::ModelConfig& cfg);
std::unique_ptr<saguaro::model::Model> make(const saguaro::model::ModelConfig& cfg);
void register_toy();

// ---- the synthetic tower (host-pictures-141: the plan's "CPU tests with a synthetic encoder") -------------------

// The seat's (saguaro::model::vision::Tower) CPU stand-in: encode reads the IMG1 blob's pictures and
// writes one SVE1 record per picture - the rows a deterministic fold of the picture's pixels, so the
// answer changes when a picture does and the same picture twice gives the same rows.  The knobs are the
// tests': hold_ms makes an encode take a moment (a text answer keeps running beside it), gate / gate_open
// hold one until the test releases it (the overlap check, deterministic), fail_msg makes the tower refuse,
// drop_records makes it answer fewer records than the blob has pictures.
class SyntheticTower : public saguaro::model::vision::Tower {
public:
    explicit SyntheticTower(int n_embd = 8, int tokens_per_picture = 4, uint64_t loan = 1u << 20);

    uint64_t peak_bytes() const override { return loan_; }
    int tokens_per_picture() const override { return tokens_; }
    bool encode(const std::string& blob, const std::string& out, std::string& err) override;
    bool on_gpu() const override { return on_gpu_; }

    int encodes() const { return encodes_.load(); }
    void set_on_gpu(bool v) { on_gpu_ = v; }
    // the knobs (the tests' side)
    int hold_ms = 0;
    std::atomic<bool> gate{false}, gate_open{false};
    std::string fail_msg;
    int drop_records = 0;

private:
    int n_embd_, tokens_;
    uint64_t loan_;
    bool on_gpu_ = false;
    std::atomic<int> encodes_{0};   // (host-pictures-141 step 4) the encode thread counts, the test reads
};

// ---- what a Model's prefill saw (the picture step's record, for the tests) --------------------------------------

struct PicSeen {
    int count = 0;                              // the pictures the read carried
    std::vector<std::pair<int64_t, int64_t>> spans;   // (pos, n) per picture, in order
    int n_embd = 0;
    double row_sum = 0;                         // the rows' sum: the bits' fingerprint
};

// The model's synthetic tower (null when the family has none - a pack without "pic").
SyntheticTower* synth_tower(saguaro::model::Model& m);
// The model's prefill picture log (host-pictures-141: every prefill that carried pictures).
std::vector<PicSeen>& pic_log_of(saguaro::model::Model& m);

// Failure injection (the tests'): decode call number `fail_at` (1-based; 0: never) fails; with `lose` it also
// sets `lost` - a sticky device error the test's memory then reports on every copy.
struct Faults {
    int fail_at = 0;
    bool lose = false;
    bool lost = false;
    bool read = false;   // the next prefill fails instead
};
Faults& faults();

}  // namespace toy
