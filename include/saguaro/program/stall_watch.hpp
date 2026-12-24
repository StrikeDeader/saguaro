#pragma once
// include/saguaro/program/stall_watch.hpp - the batch stall detector's policy and state, for every src/ engine
// (GLM, DeepSeek, MiniMax, Inkling, Ling, Hy4): PLAN-nhs-other-engines, the no-hard-stalls rule (Ken 12-07:
// nothing in normal serving may freeze every conversation for seconds) ported from QFN's
// engines/qfn/include/saguaro_qfn/program/stall_watch.hpp (saguaro/q1-no-hard-stalls, merged on
// saguaro/q1-int-135d).
//
// A hard stall is a stretch where NO request decoded while requests were running - every conversation
// decoding nothing for seconds because one operation on the serve loop held it (a conversation's save
// capture, a slot taken back, an elastic backing's per-card gives, a restore's copy into the model).  The
// engine wraps each operation that can hold the loop in a BatchStallPhase (a scope guard naming it); on its
// way out the guard asks the watch whether the gap since the last decoded token has passed
// SAGUARO_STALL_WARN_MS (default 1500 ms) while requests were decoding, and if so says one line naming the
// operation that held the loop:
//
//     saguaro batch: stall <N> ms: <the step that held the loop>
//
// The line's wording is QFN's on purpose - one tool (the release gate's stall check, tools/card_tests/
// stall_gate.py on the integration branch) parses it out of every engine's log.  The first wrapped
// operation whose exit leaves the gap over the bar is the one that held it (the ones before it exited under
// the bar); one line per stall, quiet until the next decoded token resets the gap.
//
// The src/ engines have no QFN batch-window loop (the no-hard-stalls audit: they decode with --parallel N
// or solo), so the gap is measured from the last token the engine emitted for a running request
// (window_done at each engine's per-token emit) and `decoding` is "a request is running".  Exact and cheap
// (a couple of clock reads per operation): it never changes a token.  SAGUARO_STALL_WARN_MS=0: off.
//
// Header-only, host code: no CUDA, no engine headers (the policy half is pure - the engine passes in what
// it knows and applies what comes back); tests/stall_watch_test.cpp covers it without a GPU.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>

namespace maya::program {

/// The detector's default bar: SAGUARO_STALL_WARN_MS unset means 1500 ms.
constexpr int64_t kStallWarnMsDefault = 1500;

/// The bar from SAGUARO_STALL_WARN_MS's value: unset is the 1500 ms default, a value over 0 is that many ms, 0 or
/// below (or anything unparsable as a positive) turns the detector OFF (the engine then checks nothing).  The engine's
/// getenv result goes in (nullptr: unset).
inline int64_t stall_warn_ms(const char* v) {
    if (v == nullptr) return kStallWarnMsDefault;
    const long long ms = std::atoll(v);
    return ms > 0 ? ms : 0;
}

/// Whether a stall is due to be said now.  `gap_ms` is the time since the last decoded token, `decoding`
/// requests were decoding (a stall only matters while there is something to stall), `said` this stall was
/// already said (one line per stall: the engine stays quiet until the next token resets the gap), `warn_ms`
/// the bar (<= 0: off).
inline bool stall_due(double gap_ms, bool decoding, bool said, int64_t warn_ms) {
    if (warn_ms <= 0) return false;          // (SAGUARO_STALL_WARN_MS=0: the detector is off)
    if (!decoding) return false;             // (nothing decoding: a quiet engine stalling holds nothing)
    if (said) return false;                  // (this stall was already named)
    return gap_ms > static_cast<double>(warn_ms);
}

/// The detector's state, one per engine (serve scope).  `decoding` is wired once the engine's requests exist
/// (null until then - check() treats the engine as not decoding, so nothing is said before the first request).
struct BatchStallWatch {
    int64_t warn_ms = stall_warn_ms(std::getenv("SAGUARO_STALL_WARN_MS"));
    std::chrono::steady_clock::time_point last_token{};
    bool armed = false;    ///< a token was emitted (before the first, the gap is meaningless)
    bool said = false;     ///< this stall was already named (one line per stall)
    std::function<bool()> decoding;   ///< whether requests were decoding; null until they exist (nothing to stall)

    /// A decoded token went out for a running request: the gap and the one-line latch reset.
    void window_done(std::chrono::steady_clock::time_point t) {
        last_token = t;
        armed = true;
        said = false;
    }
    /// A wrapped operation is on its way out: say the line if a stall is due now.
    void check(const char* phase) {
        if (warn_ms <= 0 || !armed) return;   // (off, or no token has run yet: the gap means nothing)
        const bool dec = decoding ? decoding() : false;
        const double gap = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - last_token).count();
        if (stall_due(gap, dec, said, warn_ms)) {
            said = true;
            std::fprintf(stderr, "saguaro batch: stall %.0f ms: %s\n", gap, phase);
            std::fflush(stderr);
        }
    }
};

/// The scope guard: names the operation that holds the loop on its way out (PLAN-nhs-other-engines).
struct BatchStallPhase {
    BatchStallWatch& w;
    const char* phase;
    explicit BatchStallPhase(BatchStallWatch& watch, const char* name) : w(watch), phase(name) {}
    ~BatchStallPhase() { w.check(phase); }
};

/// The startup line, once per engine (warn_ms > 0): the detector is on and says what it says.
inline void stall_watch_startup(const BatchStallWatch& w) {
    if (w.warn_ms <= 0) return;
    std::fprintf(stderr, "saguaro batch: stall detector on: a request decoding and no token out for %lld ms is said "
                         "as 'saguaro batch: stall N ms: <the step>' (SAGUARO_STALL_WARN_MS)\n",
                 (long long) w.warn_ms);
}

}  // namespace maya::program