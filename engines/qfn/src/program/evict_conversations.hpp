// engines/qfn/src/program/evict_conversations.hpp - the conversations' evictables (p3-evict-conversations,
// PLAN-migration P3 item 3; SPEC MEM-7 ranks (1)/(3)/(6), LIFE-10, LIFE-11, PERS-1; D-002, D-027).
//
// The give-way table's conversation steps as one adapter the serve loop's three reclamation lambdas
// (generate.cpp: slot_admit_fit's drop loop, ram_reclaim, vram_reclaim) decide through, until
// p3-grow-path hands them to the Broker (runtime/mem's Broker walks the same table).  The ranks are
// the compiled table's ids - saguaro::config::kGiveWayOrder, read from there and never retyped (D-002: the
// order is the table's; giveway_order_test pins it) - and the recency split is saguaro::config::kRecentS,
// ONE compiled value for all families (D-027; the P0 agent-gap measurement sets it).
//
//   (1) SavedRamCopies - the RAM copies of conversations whose disk copy is clean.  The write rule
//       (MEM-7, LIFE-11): an unsaved copy is WRITTEN first (park_policy.hpp Limits::keep_unsaved,
//       :65 - the lambdas' persist_slot / slot_drop_save before the drop, the session folder's
//       writer_loop for PERS-1's off-scheduler saves) and counts as (1) only once its file is
//       complete; a conversation never leaves RAM "on disk: no".
//   (3)/(6) IdleVram - the idle conversations' VRAM, split at recent_s: a turn ended MORE than
//       recent_s ago is idle_vram_old (3), one within is idle_vram_recent (6 - an agent between
//       tool calls, which keeps its VRAM longest).  The release parks the VRAM window to RAM through
//       the park path (persist_slot -> park_body, generate.cpp:13711; LIFE-10: IDLE -> PARKED, the
//       VRAM part to the host tier) and the conversation resumes from there or from disk - never an
//       active or reading slot (LIFE-8's pause is the scheduler's, not this module's).
//
// Each side records its age: IdleVram the slot's turn-end time (the serve loop notes it where a
// slot's turn ends), SavedRamCopies the entry's parked stamp (the cache's parked_at, an entry is
// parked right after its turn ends).  ReturnAfterGive carries the table's one measurement of
// whether recent_s is right: saguaro_return_after_give_total{family} counts a conversation that
// comes back within 2 x recent_s after its VRAM gave way, with the bytes re-read (MEM-7, D-027).
// It rides the engine's INFO lines - the server's /metrics already folds those into the engine's
// facts (serve/qfn_engine.py's _pump, serve/server.py's INFO reader), so no server and no Monitor
// change carries it (OBS-1: nothing new on the web UI).
//
// Pure (the idle_reclaim.hpp / vram_park_pick.hpp pattern): no device, no clock, no environment -
// the serve loop passes what it knows and applies what comes back.  The release itself stays where
// it is (the lambdas keep their parks, their lines and their return codes - behaviour kept until
// p3-grow-path); SAGUARO_ELASTIC_IDLE_S stays read (the elastic-idle timer still parks), noted for
// the P6 names CSV as replaced by this table + recent_s.
#pragma once

#include "saguaro/config/tuning_table_generated.hpp"
#include "saguaro_qfn/program/vram_park_pick.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace strata::program {

// The table's step ids this module's evictables answer to (read from saguaro::config::kGiveWayOrder by
// give_way_rank - the ids themselves are the table's wording, not new names).
inline constexpr std::string_view kSavedRamCopies = "saved_ram_copies";
inline constexpr std::string_view kIdleVramOld = "idle_vram_old";
inline constexpr std::string_view kIdleVramRecent = "idle_vram_recent";

// The compiled table's rank for a step id, or -1 (a wiring error: the id is not in the table).
inline int give_way_rank(std::string_view id) {
    for (const saguaro::config::GiveWayStep& s : saguaro::config::kGiveWayOrder)
        if (id == s.id) return s.rank;
    return -1;
}

// One conversation as the give-way sees it.  `busy` is the serve loop's whole "in use" set (active,
// reading, a partial read, queued / paused / being read / stopping): a busy conversation is never
// released (MEM-7 gives IDLE conversations' bytes; a running one is paused, rank 8/9's job).
// `holds` is what the caller's card is short of: VRAM on it (the slot's ring beyond a resting
// slot's one cell, or the host-backed cells past the start step - ram_reclaim's "big").  `t0` is
// when its last request started (D-002's recency key: the pick's order, as today).  `turn_end` is
// when its turn ended (IdleVram's stamp; the recent_s split reads it, not t0).
struct ConvCand {
    int slot = -1;
    bool busy = false;
    bool holds = false;
    double t0 = 0.0;
    double turn_end = 0.0;
};

// MEM-7's idle-VRAM split (D-027): where a candidate's VRAM sits in the table.  None: not given
// way (busy or holding nothing - never an active or reading slot).  Old: rank 3, the turn ended
// more than recent_s ago.  Recent: rank 6, the turn ended within recent_s (an agent between tool
// calls - it keeps its VRAM longest).
enum class IdleStep { None = 0, Old, Recent };

// The rank split at recent_s (saguaro::config::kRecentS: the ONE compiled value for all families).  "More
// than recent_s ago" is strict: a turn that ended exactly recent_s ago is still Recent.
inline IdleStep idle_step(const ConvCand& c, double now_s, double recent_s = saguaro::config::kRecentS) {
    if (c.busy || !c.holds) return IdleStep::None;
    return now_s - c.turn_end > recent_s ? IdleStep::Old : IdleStep::Recent;
}

// True when the candidate may be released at all (MEM-7 gives idle conversations' bytes: never an
// active or reading slot - the serve loop's busy set says which).
inline bool conv_releasable(const ConvCand& c) { return !c.busy && c.holds; }

// The slot that parks next, or -1 (nothing left to give).  The pick is vram_park_pick's (q1-rc3-
// fixes: the admission's own slot by AdmitGive's rule - one conversation is never charged twice;
// the idle conversations used longest ago first, D-002), over the candidates' busy/holds/t0.  The
// rank split does not reorder this single pick - the coldest candidate is the oldest one's, so
// coldest-first already walks rank 3 before rank 6 - but it is the split the table's order gives
// (idle_step) and the Broker walks when it grows through the ranks (p3-grow-path).
inline int idle_vram_pick(const std::vector<ConvCand>& c, int keep, int admit, AdmitGive ag) {
    std::vector<ParkCand> pc(c.size());
    for (size_t i = 0; i < c.size(); ++i) {
        pc[i].busy = c[i].busy;
        pc[i].holds = c[i].holds;
        pc[i].t0 = c[i].t0;
    }
    return vram_park_pick(pc, keep, admit, ag);
}

// What a give-way does next: the slot that gives (-1: nothing left to give), and whether it goes without a save.
struct GivePick {
    int slot = -1;
    bool unsaved = false;
};

// idle_vram_pick with the slots whose save failed (`unsavable`, one flag per slot) passed over: the next coldest one
// gives instead.  Only when none but those are left does the coldest of them go without a save - and only if the caller
// may lose one (`may_lose`: memory is short; a regrow of the expert arena may not).
inline GivePick idle_vram_give(std::vector<ConvCand> c, const std::vector<char>& unsavable, int keep, bool may_lose) {
    const std::vector<ConvCand> all = c;
    for (size_t i = 0; i < c.size() && i < unsavable.size(); ++i) c[i].busy = c[i].busy || unsavable[i];
    const int j = idle_vram_pick(c, keep, -1, AdmitGive::Never);
    if (j >= 0) return {j, false};
    if (!may_lose) return {};
    const int u = idle_vram_pick(all, keep, -1, AdmitGive::Never);
    return {u, u >= 0};
}

// The slots whose last save failed: the write runs on the serving thread, so it is not tried again at every look, but
// after kRetryS, or once the conversation changed (`t0`: its last request's start) or the folder got smaller.
class FailedSaves {
public:
    static constexpr double kRetryS = 30.0;
    explicit FailedSaves(size_t slots) : at_(slots) {}
    void note(int slot, double t0, uint64_t folder_bytes, double now_s) { at_.at((size_t) slot) = {true, t0, folder_bytes, now_s}; }
    void clear(int slot) { at_.at((size_t) slot) = {}; }
    bool any() const {
        for (const Failed& f : at_)
            if (f.set) return true;
        return false;
    }
    // True while the slot's save is not worth another try.
    bool waits(int slot, double t0, uint64_t folder_bytes, double now_s) const {
        const Failed& f = at_.at((size_t) slot);
        return f.set && f.t0 == t0 && folder_bytes >= f.folder_bytes && now_s - f.when < kRetryS;
    }

private:
    struct Failed {
        bool set = false;
        double t0 = 0.0;
        uint64_t folder_bytes = 0;
        double when = 0.0;
    };
    std::vector<Failed> at_;
};

// The idle-VRAM evictable (MEM-7 (3)/(6)): the per-slot turn-end stamps the split reads.  The serve
// loop notes a slot's turn where the slot's turn ends (generate.cpp's slot_end - every ending of a
// slot); a slot never stamped falls back to its t0 (the lambda passes what it knows).
class IdleVram {
public:
    explicit IdleVram(size_t slots) : turn_end_(slots, 0.0) {}

    // The slot's turn ended at `now_s` (the caller's clock, seconds).
    void note_turn_end(int slot, double now_s) {
        if (slot >= 0 && (size_t) slot < turn_end_.size()) turn_end_[(size_t) slot] = now_s;
    }
    // When the slot's turn last ended; 0.0: never this run (the caller falls back to the slot's t0).
    double turn_end(int slot) const {
        return slot >= 0 && (size_t) slot < turn_end_.size() ? turn_end_[(size_t) slot] : 0.0;
    }

    // The table's ranks of the two steps (read from saguaro::config::kGiveWayOrder; -1: not in the table).
    static int rank_old() { return give_way_rank(kIdleVramOld); }
    static int rank_recent() { return give_way_rank(kIdleVramRecent); }

private:
    std::vector<double> turn_end_;
};

// One parked RAM copy as the give-way sees it - the shape of park_policy.hpp's Entry (minus `paused`,
// which ConversationCache::Info does not carry), so the two read alike.  The serve loop fills it from
// ConversationCache::Info: the serial, the bytes and tokens, the idle stretch from the cache's parked_at
// stamp (an entry is parked right after its turn ends), the disk flag and the keep flag - a pinned
// shared prefix or the guarded donor never leaves.
struct RamCopyRec {
    uint64_t serial = 0;
    uint64_t bytes = 0;
    uint64_t tokens = 0;
    double idle_s = 0.0;
    bool on_disk = false;   // its session file (or a newer one of the same conversation) is written
    bool keep = false;      // pinned shared prefix or guarded donor: never released
};

// The saved-RAM-copies evictable (MEM-7 (1), rank read from the table): the RAM copies whose disk
// copy is clean.  The write rule (LIFE-11, park_policy.hpp Limits::keep_unsaved :65): an unsaved
// copy is written first - the write queued and expedited, the entry KEEPS its RAM - and counts as
// (1) only once the folder reports the file complete; it is never dropped unsaved while a folder
// can write it.  The release action itself stays the serve loop's (the cache's drop / evict_oldest,
// park_tick's plan); this is the rank's face: what counts, what leaves first, what must be written
// before it may leave.
class SavedRamCopies {
public:
    // The table's rank of the step (read from saguaro::config::kGiveWayOrder; -1: not in the table).
    static int rank() { return give_way_rank(kSavedRamCopies); }
    // A RAM copy whose disk copy is clean: releasable now, as (1).
    static bool clean(const RamCopyRec& e) { return e.on_disk && !e.keep; }
    // True while the copy must be written before it may leave (LIFE-11): unsaved and not kept.
    static bool write_first(const RamCopyRec& e) { return !e.on_disk && !e.keep; }
    // The bytes rank (1) can give now: the clean copies' (an unsaved one counts once written).
    static size_t releasable(const std::vector<RamCopyRec>& es);
    // The copy that leaves first: the coldest clean one (the cache's list is least recently active
    // first, so the coldest clean entry is the first clean one); -1: none clean - write first.
    static long pick(const std::vector<RamCopyRec>& es);
};

// A conversation's key for the give/return bookkeeping: a hash of its tokens (the cache matches
// conversations by tokens, so the same conversation keys the same on both sides - a give and its
// return tie by it).  0: no tokens (nothing to key).
inline uint64_t conv_key(const std::vector<int32_t>& ids) {
    if (ids.empty()) return 0;   // no tokens: nothing to key (the counter ignores key 0)
    uint64_t h = 1469598103934665603ull;   // FNV-1a, 64 bit
    for (const int32_t t : ids)
        for (int i = 0; i < 4; ++i) {
            h ^= (uint64_t) ((uint8_t) (t >> (8 * i)));
            h *= 1099511628211ull;
        }
    return h;
}

// saguaro_return_after_give_total{family} (MEM-7, D-027: "a counter shows when it is wrong"): the
// give-way's one measurement of recent_s.  A conversation whose VRAM gave way is pending; when it
// comes back within 2 x recent_s of the give WITH its bytes re-read, it counts.  The count is the
// engine's to keep and to say: an INFO line (return_after_give_<family>=<n>) on every count, which
// the server's /metrics already folds into the engine's facts - no server change, no Monitor change.
// The family is the engine's family key in the compiled table ("qfn" for this engine).
class ReturnAfterGive {
public:
    ReturnAfterGive(double recent_s, std::string family);

    // The conversation's VRAM gave way at `now_s` (the caller's clock, seconds): it is pending.
    // A give for a key already pending replaces its stamp (the newest give is the one measured).
    void note_give(uint64_t key, double now_s);
    // The conversation came back at `now_s` with `reloaded` bytes re-read.  True when it counts:
    // its give is pending, within 2 x recent_s of it, and bytes were re-read (a return without a
    // re-read is not the return the counter measures; the stamp stays until the window passes).
    bool note_return(uint64_t key, uint64_t reloaded, double now_s);

    // Conversations counted since the engine started.
    uint64_t count() const { return count_; }
    // The window a give is measured in: 2 x recent_s (MEM-7).
    double window_s() const { return 2.0 * recent_s_; }
    // The INFO key the count rides: "return_after_give_<family>".
    const std::string& info_key() const { return info_key_; }

private:
    struct Pending {
        double at = 0.0;   // when the VRAM gave way
    };
    void prune(double now_s);

    double recent_s_ = 0.0;
    uint64_t count_ = 0;
    std::string family_;
    std::string info_key_;
    std::unordered_map<uint64_t, Pending> pending_;
};

}  // namespace strata::program