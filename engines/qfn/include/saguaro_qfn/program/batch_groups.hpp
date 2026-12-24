// include/saguaro_qfn/program/batch_groups.hpp - how many pipelined slot groups `--batch` runs with.
//
// `--batch-groups N` pipelines N groups of slots through the stages of a layer split; `--batch-groups auto` picks the
// most groups (at most one per stage) that divide the slots, and a layer split with `--batch` >= 2 and no
// `--batch-groups` means `auto`.  One group is the same pump with one window in flight: what one GPU runs, and what a
// split runs with `--adapt-async 1` or SAGUARO_BATCH_MTP_SERIAL=1.  A number or `auto` on the command line is honoured.
//
// Several groups run `--batch-mtp`'s drafts with SAGUARO_PIPED_MTP=1 (piped_mtp_* below); without it they draft nothing.
//
// Pure (no GPU, no environment read): generate.cpp passes in what it knows.
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::program::batch_groups {

/// What kept `auto` from pipelining.
enum class Serial { None, BatchMtp, AdaptAsync, TwoCardsSerialFaster };

struct Input {
    bool set = false;          ///< --batch-groups was given (a number or `auto`)
    bool auto_given = false;   ///< ... as `auto`
    int given = 1;             ///< the number given (1 when none)
    int batch = 0;             ///< the slots
    int later_stages = 0;      ///< the layer split's stages after CUDA0 (0: no layer split)
    bool batch_mtp = false;    ///< --batch-mtp is on (it passed the gates that do not concern the groups)
    bool adapt_async = false;  ///< --adapt-async 1 was asked for
    bool mtp_serial = false;   ///< SAGUARO_BATCH_MTP_SERIAL=1: --batch-mtp with no --batch-groups runs one serial group (0.1.43)
    bool nv_serial_faster = false;   ///< PROPOSED (0.2.1, owner decides): NVIDIA build, SAGUARO_BATCH_GROUPS_NV_SERIAL not 0 - two cards run faster in serial windows (z440 2x A4000, aggregate tok/s: +16% at 2 slots, +12% at 4, +15% at 8)
    bool piped_mtp = false;    ///< SAGUARO_PIPED_MTP=1: the pipelined groups run --batch-mtp's drafts
};

struct Result {
    int groups = 1;
    bool from_auto = false;            ///< the number came from `auto` (given or the 0.1.41 default)
    Serial serial = Serial::None;      ///< `auto` would have pipelined, but this feature needs the serial windows
    int would_be = 1;                  ///< what `auto` would have picked without it (== groups unless `serial`)
    bool mtp_dropped = false;          ///< --batch-mtp met the default pipeline: the pipeline wins, --batch-mtp is off
};

/// The most groups, at most one per stage of the layer split (`later_stages` + 1 GPUs), that divide `batch`.
inline int auto_groups(int later_stages, int batch) {
    int best = 1;
    if (later_stages <= 0) return best;
    for (int d = 2; d <= later_stages + 1 && d <= batch; ++d)
        if (batch % d == 0) best = d;
    return best;
}

inline Result resolve(const Input& in) {
    Result r;
    r.groups = in.given;
    r.would_be = in.given;
    const bool defaulted = !in.set && in.later_stages > 0 && in.batch > 1;   // the 0.1.41 default
    if (!in.auto_given && !defaulted) return r;
    r.from_auto = true;
    r.would_be = auto_groups(in.later_stages, in.batch);
    r.groups = r.would_be;
    if (!in.set && r.would_be > 1) {   // only the default gives way; `--batch-groups auto` asked for the pipeline
        if (in.batch_mtp && in.mtp_serial) r.serial = Serial::BatchMtp;
        else if (in.nv_serial_faster && in.later_stages == 1 && !in.batch_mtp && !in.adapt_async) r.serial = Serial::TwoCardsSerialFaster;
        else if (in.adapt_async) r.serial = Serial::AdaptAsync;
        r.mtp_dropped = in.batch_mtp && r.serial == Serial::None && !in.piped_mtp;
        if (r.serial != Serial::None) r.groups = 1;
    }
    return r;
}

inline const char* serial_what(Serial s) {
    return s == Serial::BatchMtp ? "--batch-mtp" : s == Serial::AdaptAsync ? "--adapt-async 1"
         : s == Serial::TwoCardsSerialFaster ? "serial windows (measured faster than pipelined groups on two NVIDIA cards; SAGUARO_BATCH_GROUPS_NV_SERIAL=0 keeps the pipeline)" : "";
}

// ---- Strata PR 8765's two range guards, in this tree's shape (the port's crash fixes, no switch: each fires only
// where the unguarded shape ends the start or the server).

/// The rows a slot's MTP drafter is loaded for: never above the window it verifies in.  MtpDrafter::load takes at
/// most kVerifyMaxT rows, and generate.cpp passes --spec (which --lookup-chain raises, capped at kVerifyMaxT there);
/// a wider ask ends the start at "batch MTP slot N: mtp: max_t out of range".  (Strata's slot_drafter_rows also has
/// a wide_read arm - STRATA_SLOT_READ_WIDE, the drafter catches up a whole narrow window; this tree's slot drafters
/// have no such switch - they chain to what set_max_drafts allows, never past the window's rows.)
inline int slot_drafter_rows(int spec, int narrow) { return std::min(spec, narrow); }

/// A request's own windows on a verifier of `rows` rows: --spec and --mtp-max-t (0 = --spec), none above it.  A
/// window wider than the verifier's ends the server on its first one ("verify: window size out of range"), so serve
/// cuts them to the verifier's rows at start and says so.  (Strata's SoloWindows also carries --lookup-max-t; this
/// tree has no such flag - --lookup-chain is clamped at parse time.)
struct SoloWindows {
    int spec = 0, mtp_max_t = 0;
};
inline SoloWindows fit_solo_windows(SoloWindows w, int rows) {
    return {std::min(w.spec, rows), std::min(w.mtp_max_t, rows)};
}

// ---- SAGUARO_PIPED_MTP: a group's window carries its live slots' rows (window_plan.hpp); the host decides each slot's
// accepted prefix once the last stage has picked, and the group's next window waits for that commit and the new drafts.

/// The most rows a group's window holds: each slot's token and `drafts` drafts, at most `max_t`.
inline int piped_mtp_group_rows(int slots_per_group, int drafts, int max_t) {
    const int r = slots_per_group * (1 + (drafts > 0 ? drafts : 0));
    return r < max_t ? r : max_t;
}

/// A group's hand-off rows start here, so no two groups share a hand-off row.
inline int piped_mtp_hbase(int group, int group_rows) { return group * group_rows; }

/// The hand-off rows the pipelined groups need (at least `max_t`, the windows' own size).
inline int piped_mtp_handoff_rows(int groups, int group_rows, int max_t) {
    return groups * group_rows > max_t ? groups * group_rows : max_t;
}

/// SAGUARO_REGROUP: a window holds its group's live slots only, so the slots a group holds are the host's choice.  The
/// move that evens out the groups' decoding slots: member `from_t` of group `from` (a live slot) trades places with
/// member `to_t` of group `to` (a free one: neither decoding nor being read), when `from` decodes at least two slots
/// more than `to` (so a move never undoes another).  Members are group-major: member t of group g is [g * gs + t].
/// from < 0: nothing to move.
struct Regroup {
    int from = -1, from_t = -1, to = -1, to_t = -1;
};
inline Regroup regroup_pick(int groups, int gs, const bool* live, const bool* free_slot) {
    Regroup r;
    int hi = -1, hi_n = 0, lo = -1, lo_n = 0, lo_t = -1;
    for (int g = 0; g < groups; ++g) {
        int n = 0, f = -1;
        for (int t = 0; t < gs; ++t) {
            n += live[g * gs + t] ? 1 : 0;
            if (f < 0 && free_slot[g * gs + t]) f = t;
        }
        if (hi < 0 || n > hi_n) { hi = g; hi_n = n; }
        if (f >= 0 && (lo < 0 || n < lo_n)) { lo = g; lo_n = n; lo_t = f; }
    }
    if (hi < 0 || lo < 0 || hi_n - lo_n < 2) return r;
    for (int t = gs - 1; t >= 0; --t)
        if (live[hi * gs + t]) { r.from_t = t; break; }
    r.from = hi;
    r.to = lo;
    r.to_t = lo_t;
    return r;
}

}  // namespace strata::program::batch_groups
