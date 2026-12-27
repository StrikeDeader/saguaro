// models/qfn/qfn_faults.hpp - who pays when something of a step, a prompt or a drafter fails: its own chat, not the others.
// Pure rules, without a card.
#pragma once

#include "saguaro_qfn/core/host_grow_room.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <span>
#include <string>

namespace saguaro::model::qfn {

// A window that was not launched for want of memory.  (After "batch launch: " a part of it may run.)
inline bool refused_for_memory(const std::string& err) {
    if (err.find("batch launch: ") != std::string::npos) return false;
    return err.find("out of memory") != std::string::npos || strata::core::host_grow::refused_grow(err);
}

// A refused window of prompts (RowRun; `run`, `cell`: of each of its tokens): `unrun`, they stand where it began and may
// go on later, else they end with the reason.  Prompts without a token in it go on.
template <class Run> void refuse_runs(std::span<Run> runs, const int* run, const size_t* cell, int n, bool unrun, const std::string& why) {
    for (int t = 0; t < n; ++t) {
        Run& r = runs[(size_t) run[t]];
        if (!r.err.empty()) continue;
        if (unrun) r.held = why, r.fed = std::min(r.fed, (int64_t) cell[t]);
        else r.err = why;
    }
}

// A chat's drafter that failed: no drafts for that chat until its next prompt.
class DraftFault {
public:
    void set() { on_.store(true); }
    bool on() const { return on_.load(); }
    // A prompt that ends at `total`; true: the fault stands (another part of the same prompt).
    bool stands(int64_t total) {
        if (total != total_) on_.store(false);
        total_ = total;
        return on_.load();
    }
    void other_chat() { on_.store(false), total_ = -1; }

private:
    std::atomic<bool> on_{false};
    int64_t total_ = -1;
};

// Waits for the drafter of `conv` alone: another seat's stream may be capturing a graph on the read thread.
template <class Seats> bool idle_seat_of(Seats& seats, uint64_t conv, std::string& err) {
    for (auto& s : seats)
        if (s.conv == conv && !s.d->idle(err)) return false;
    return true;
}

// The drive's expert cache: 64 slots at least, also where all experts are in RAM - RAM given back is read through it, by
// several threads at once.  (Mapped, not touched: it takes RAM only when used.)
inline uint64_t drive_cache_bytes(uint64_t asked, uint64_t slot, bool all_in_ram) { return std::max(all_in_ram ? 0 : asked, 64 * slot); }

// Whether `n` windows more pass the end of an interval of `every` windows, `seen` having run before.
inline bool round_due(int64_t seen, int64_t n, int64_t every) { return every > 0 && (seen + n) / every > seen / every; }

}  // namespace saguaro::model::qfn
