// include/saguaro_qfn/program/vram_park_pick.hpp - q1-rc3-fixes: which idle conversation's VRAM gives way before a
// "no VRAM is left for this request's context" refusal (generate.cpp's vram_reclaim).
//
// Paul's P40 at 1.3.10-rc3: one conversation grown turn by turn; turn N ended in slot 0 ("slot 0 keeps its 172520
// tokens"), turn N+1 came back for slot 0 (BGEN 0: the prompt is read on the solo session, then handed to slot 0).
// The solo fit needed ~180K cells while slot 0 still held turn N's ring - the same conversation charged twice - and
// rc2's vram_reclaim skipped slot 0 because it was the admission's slot, so nothing gave way.  The admission's slot
// is the cheapest holder there is: the hand-off overwrites what it keeps anyway.  So:
//   * the admission's slot when it is NOT this prompt's resume source: first (its copy is dead weight) - before
//     the expert cache's deep give too (AdmitGive::Only: the one-owner rule, not a conversation giving way);
//   * the other idle slots, the one used longest ago first (D-002);
//   * the admission's slot when it MAY be the source: last (saved first, so the prompt resumes from that save).
// Pure (no GPU, no clock): generate.cpp passes what it knows.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::program {

struct ParkCand {
    bool holds = false;   ///< its ring holds VRAM on the short card (more than a resting slot's one cell)
    bool busy = false;    ///< active, reading, a partial read, queued / paused / being read / stopping
    double t0 = 0.0;      ///< when it was last used (D-002: the smallest parks first)
};

enum class AdmitGive {
    Never = 0,   ///< the admission's slot keeps its place (no admission, or a call site past the read's start)
    First = 1,   ///< it is not this prompt's source: the hand-off overwrites it, it gives first
    Last = 2,    ///< it may be the source: it gives only after every other idle slot
    Only = 3,    ///< the admission's slot alone (its dead copy goes before the expert cache gives; nothing else)
};

/// The slot that parks next, or -1 (nothing left to give).  `keep`: the slot asking (never parks); `admit`: the
/// admission's slot (-1: none).
inline int vram_park_pick(const std::vector<ParkCand>& c, int keep, int admit, AdmitGive ag) {
    auto ok = [&](int b) { return b >= 0 && b < (int) c.size() && b != keep && c[(size_t) b].holds && !c[(size_t) b].busy; };
    if ((ag == AdmitGive::First || ag == AdmitGive::Only) && ok(admit)) return admit;
    if (ag == AdmitGive::Only) return -1;
    int j = -1;
    for (int b = 0; b < (int) c.size(); ++b)
        if (b != admit && ok(b) && (j < 0 || c[(size_t) b].t0 < c[(size_t) j].t0)) j = b;
    if (j < 0 && ag == AdmitGive::Last && ok(admit)) return admit;
    return j;
}

/// True when `pre` is a usable start of the prompt `ids` (1..n-1 tokens, the same tokens) - generate.cpp's
/// starts_with without the pictures (a token match alone is the conservative "may be the source").
template <class A, class B>
inline bool starts_prompt(const A& ids, const B& pre) {
    const size_t L = pre.size();
    if (L < 1 || L + 1 > ids.size()) return false;
    for (size_t i = 0; i < L; ++i)
        if ((int64_t) ids[i] != (int64_t) pre[i]) return false;
    return true;
}

}  // namespace strata::program
