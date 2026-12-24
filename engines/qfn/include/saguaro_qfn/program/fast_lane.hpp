// include/saguaro_qfn/program/fast_lane.hpp - SAGUARO_FAST_LANE: a short prompt read through the pipelined decode windows.
//
// A slot whose prompt has at most SAGUARO_FAST_LANE_MAX tokens to read is not queued on the prompt path (where it waits
// for the big chunk in progress on every stage): its prompt tokens go through its group's windows as rows that are all
// kept (window_plan.hpp), as drafts that are all accepted (the deferred commit keeps every row).  The window holding the prompt's last
// token gives the first token (that row's pick).  Pure (no GPU, no environment): generate.cpp passes in what it knows.
#pragma once

#include <cstdint>
#include <cstring>

namespace strata::program::fast_lane {

/// A read of an `n`-token prompt whose first `resume` tokens the slot holds goes through the lane: at most `max`
/// tokens are read before the last one (whose row gives the first token).
inline bool eligible_len(int64_t n, int64_t resume, int64_t max) {
    return max > 0 && n >= 1 && resume >= 0 && resume <= n - 1 && n - 1 - resume <= max;
}

/// A lane slot's window of `rows` rows from position `p` of an `n`-token prompt: every row is kept and the slot moves
/// to `p + rows`; `done` when the last row was the prompt's last token: its pick (row `pick_row`) is the first token,
/// at position n.
struct Step {
    int keep = 0;
    int64_t p = 0;
    bool done = false;
    int pick_row = -1;
};
inline Step step(int rows, int64_t p, int64_t n) {
    Step s;
    s.keep = rows;
    s.p = p + rows;
    s.done = s.p >= n;
    s.pick_row = s.done ? rows - 1 : -1;
    return s;
}

/// The tokens a slot drafter's catch-up pairs with the window's rows (row t: the token at p + t + 1): the prompt's next
/// tokens, and for the prompt's last row the first token (`pick`).  `ids` is the whole prompt (n tokens).
inline void catchup_next(const int32_t* ids, int64_t n, int64_t p, int rows, int32_t pick, int32_t* out) {
    for (int t = 0; t < rows; ++t) {
        const int64_t c = p + t + 1;
        out[t] = c < n ? ids[c] : pick;
    }
}

/// What the request of a prompt read that ended as `fin` is told.  A slot that ran out of memory has answered nothing:
/// the request goes on in the main context (`elsewhere`; `why` is the reason the server knows, as for an admission
/// with no room), and its control lines end as an admission's do (`length`), not as a failed request.
struct ReadEnd {
    const char* finish;
    const char* why;
    bool elsewhere;
};
inline ReadEnd read_end(const char* fin) {
    if (std::strcmp(fin, "ram") == 0) return {"length", "ram", true};
    if (std::strcmp(fin, "vram") == 0 || std::strcmp(fin, "length") == 0) return {"length", "solo", true};
    return {fin, fin, false};
}

}  // namespace strata::program::fast_lane
