#pragma once
// host_grow_room.hpp - paul-oom-140b6: the host RAM a streamed conversation's K/V host copy may take, and the
// context the host can really hold.  Pure arithmetic over the load's and the grow's facts (no CUDA, no
// allocation), unit-tested on a CPU (host_grow_room_test.cpp).
//
// The 1.4.0-beta.6 Paul gate: the copy kept pinning past every give-way (layer.cpp's host_make_room only
// logged "the expert RAM tier gave 0.00 GiB back") because Linux accepts a pin while any RAM is left - the
// first refusal was the OOM killer.  Three rules here:
//   * the reserve a grow may not pin into is D-019's host reserve, max(4 GiB, 10 %) of min(MemTotal, cgroup)
//     (the planner's kReserveFloorBytes rule, the same 4 GiB kv_ctx_guarantee.hpp keeps) - not a new constant;
//   * the expert RAM tier's GPU-registered share can never be given to a growing copy (relieve_ram skips the
//     registration), so it is sized from what the K/V growth to --max-context leaves, never from a fixed share
//     of the budget;
//   * the host's guaranteed context counts only what can really be freed for the copy.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace strata::core::host_grow {

inline constexpr uint64_t kGiB = 1ull << 30;
inline constexpr uint64_t kReserveFloorBytes = 4ull * kGiB;   // D-019: max(4 GiB, 10 %)

/// fix-host-grow-need (rc2c-nits-141 B5): the host-grow refusal's own words, defined ONCE.  verify.cpp's
/// host_grow_rows / host_grow_solo build their message from this and refused_grow below matches on it, so
/// the two cannot drift - a rewording is a rewording in both.  (host_grow_room_test keeps literal copies of
/// the messages as an independent pin on the words themselves.)
inline constexpr std::string_view kRefusalMarker = "host copy is not backed";

/// fix-host-grow-need: is `e` the K/V host copy's grow being refused inside a launch - verify.cpp's
/// host_grow_rows / host_grow_solo (their message carries kRefusalMarker)?  Such a refusal is
/// a memory shortfall like any other (CTX-1, D-053): the pump holds the slot's requests (BWAIT memory, the
/// window retries at the hold's pace) - it never ends the engine the way it did on 1.4.0-rc2's Paul gate
/// (ref/paul-0421.log: ERR, the engine stopped, the answer lost).
inline bool refused_grow(const std::string& e) {
    return e.find(kRefusalMarker) != std::string::npos;
}

/// fix-host-grow-need: the pace of the grow's refusal pair - the "the host copy grows by ... / the host copy
/// may not grow ..." lines (layer.cpp's host_make_room).  ref/paul-0421.log: a held slot's grow is refused and
/// retried every pump tick - the pair printed ~900 times in a second around one slot's wait.  The pair is said
/// once when the wait begins (the gate's `last` is 0: never said, or reset by a grow that made it) and at most
/// every kRefusalPairMs while the refusals go on.  Pure: the caller keeps the stamp (and the lock around it).
inline constexpr int64_t kRefusalPairMs = 10000;
struct RefusalPair {
    int64_t last = 0;   ///< ms (steady) of the last say; 0: never - the next refusal says its pair at once
    bool due(int64_t now_ms) const { return last == 0 || now_ms - last >= kRefusalPairMs; }
    void say(int64_t now_ms) { last = now_ms; }
    /// A grow succeeded and pinned `bytes`: the next wait says its pair at once.  A step that pinned nothing (its
    /// copy was backed already, while a later layer's is still refused) ends no wait.
    void grew(uint64_t bytes) { if (bytes > 0) last = 0; }
};

/// D-019's host reserve for a machine whose RAM limit (min(MemTotal, cgroup)) is `limit`.
inline uint64_t reserve_bytes(uint64_t limit) { return std::max(kReserveFloorBytes, limit / 10); }

/// What a grow of `bytes` asks the give-way table for so that the reserve stays free (0: it already is).
inline uint64_t ask(std::optional<uint64_t> available, uint64_t bytes, uint64_t reserve) {
    if (!available || bytes == 0) return 0;
    return *available >= bytes + reserve ? 0 : bytes + reserve - *available;
}

/// The verdict after the give-way answered: pinning `bytes` with `available` left must keep the reserve.
/// Unknown RAM (no reading) cannot be judged and passes, as before this rule.
struct Verdict {
    bool fits = true;
    uint64_t short_by = 0;   ///< the bytes missing under the reserve when it does not fit
};
inline Verdict judge(std::optional<uint64_t> available, uint64_t bytes, uint64_t reserve) {
    Verdict v;
    if (!available || bytes == 0) return v;
    if (*available >= bytes + reserve) return v;
    v.fits = false;
    v.short_by = bytes + reserve - *available;
    return v;
}

/// The expert RAM tier's GPU-registered share (SAGUARO_PARTIAL_PIN_GIB).  A registered page cannot be given to
/// a growing K/V copy, so the registration must fit BESIDE the copies grown to --max-context and the reserve:
///   cap = min(budget, available - kv_growth - reserve), 0 when nothing is left (the tier then serves from
///   page-locked, unregistered RAM - its GPU copies go through the CPU, slower - and every byte of it can give way).
/// `available`: the RAM the box has before the tier fills; `kv_growth`: the copies' whole-context bytes not
/// pinned yet (reserved - backed).  Unknown RAM: register nothing (nothing can be proven beside it).
inline uint64_t tier_register_cap(uint64_t budget, std::optional<uint64_t> available, uint64_t kv_growth,
                                  uint64_t reserve) {
    if (!available) return 0;
    const uint64_t need = kv_growth + reserve;
    if (*available <= need) return 0;
    return std::min(budget, *available - need);
}

/// The cells SAGUARO_KV_HOST_MIB's cap (bytes) holds for the session holders' copies
/// (host-guarantee-l1-l2 L2): per-cell rounded UP as kv_ctx_guarantee.hpp rounds it (the answer is never a
/// context the cap does not hold - the cap counts the pinned K/V copies only, never the park pool's image).
/// 0: no cap set (what the OS gives).
inline uint64_t cap_cells(uint64_t cap_bytes, uint64_t reserved, uint64_t max_context) {
    if (cap_bytes == 0 || reserved == 0 || max_context == 0) return 0;
    const uint64_t per = (reserved + max_context - 1) / max_context;
    return per > 0 ? cap_bytes / per : 0;
}

inline uint64_t per_cell_bytes(uint64_t reserved, uint64_t image, uint64_t max_context) {
    if (max_context == 0) return 0;
    return (reserved + max_context - 1) / max_context + (image + max_context - 1) / max_context;
}

/// The context the host RAM guarantees for the session holders, at load:
///   room  = available + giveable + backed - reserve      (what the copies can stand on: the RAM free now, what
///                                                         the give-way can really free for a grow, and what the
///                                                         copies already pin)
///   cells = room / per_cell,  per_cell = ceil(reserved / max_context) + ceil(image / max_context)
/// capped at max_context.  `reserved`: every holder's whole-context copy (each grows with its conversation).
/// `image` (round 2, the Paul gate of 12-18): ONE conversation's whole-context K/V bytes once more - a turn's
/// host image of the live conversation (ConversationBuffer segments, freed into the park pool after it) is held
/// beside the copies: the pool's idle blocks tracked the live K/V turn by turn on Paul (1.88 GiB at 196K cells,
/// 3.75 GiB at 352K = 10.0-11.2 KiB a cell against the copy's 11.35).  0: no such image is counted.
/// (paul-oom-followups item 3: generate.cpp's call passes TWO - the park pool's image and the write-behind turn
/// save's whole capture, a whole SessionLogTurn holding the conversation's whole K/V once more until the folder's
/// writer lands it; the ledger's "turn saves" column is that holder's live measure.)
/// `giveable` must be what the grow's give-way really frees (the tier's unregistered bytes, the park pool's idle
/// blocks) - never the registered share.  Unknown RAM: max_context (not judged; the caller prints no host bound).
/// `cap` (host-guarantee-l1-l2 L2): SAGUARO_KV_HOST_MIB's cells (cap_cells) - a cap under what the RAM allows
/// binds the guarantee to it (min(RAM-derived, cap)); 0: no cap.
inline uint64_t guaranteed_cells(std::optional<uint64_t> available, uint64_t giveable, uint64_t backed,
                                 uint64_t reserved, uint64_t max_context, uint64_t reserve, uint64_t image = 0,
                                 uint64_t cap = 0) {
    if (!available || max_context == 0 || reserved == 0) return max_context;
    const uint64_t have = *available + giveable + backed;
    const uint64_t room = have > reserve ? have - reserve : 0;
    uint64_t cells = room / per_cell_bytes(reserved, image, max_context);
    if (cap > 0) cells = std::min(cells, cap);
    return std::min(max_context, cells);
}

/// What a give really handed the host (round 2): the RAM `available` gained across it, capped at what the giver
/// claimed.  The Paul gate's park pool "gave" 1.88 GiB at 23:42:00.000 while the next grow saw 8.46 -> 8.41 GiB
/// available - the claim satisfied the ask and the tier was asked for nothing.  Unknown readings: the claim.
inline uint64_t measured_give(std::optional<uint64_t> before, std::optional<uint64_t> after, uint64_t claimed) {
    if (!before || !after) return claimed;
    const uint64_t gain = *after > *before ? *after - *before : 0;
    return std::min(claimed, gain);
}

/// The RAM the guaranteed context still needs for the K/V holders (round 2): `need_at_guarantee` (the guaranteed
/// cells x per_cell_bytes, fixed at load) less what the copies pin now.  The take-back may not fill it.
inline uint64_t kv_need_left(uint64_t need_at_guarantee, uint64_t backed) {
    return need_at_guarantee > backed ? need_at_guarantee - backed : 0;
}

/// Which limit binds the load's guarantee (host-guarantee-l1-l2 L1): the card's slot-budget line prints the
/// SMALLER of its own bound and the host's (paul-oom-140b6), but its WARNING always blamed the card.  The card's
/// warning names the binding one: true when the host RAM is the smaller (or the only one below the configured
/// context), false when the card's slot budget binds.  `host_guaranteed` may be the configured context when RAM
/// is unknown or no copy streams (not judged - then the card's own number speaks for the machine).
inline bool host_ram_binds(int64_t card_guaranteed, int64_t host_guaranteed) {
    return host_guaranteed <= card_guaranteed;
}

/// The bytes the expert RAM tier may take back now (round 2) - tier_register_cap's arithmetic on the live state:
/// the tier may hold at most  available + tier_live - kv_need_left - reserve  (what is left once the copies grow to
/// the guaranteed context and the reserve is kept), so a take-back of `want` is cut to that minus tier_live.  The
/// Paul gate re-pinned to 5.67 of 5.69 GiB at 23:53:38 with 2.5 GiB free: the next grows gave it all back again.
/// Unknown RAM: nothing (nothing can be proven beside it).
inline uint64_t take_back_cap(uint64_t want, uint64_t tier_live, std::optional<uint64_t> available,
                              uint64_t need_left, uint64_t reserve) {
    if (!available || want == 0) return 0;
    const uint64_t have = *available + tier_live;
    const uint64_t keep = need_left + reserve;
    if (have <= keep) return 0;
    const uint64_t may_hold = have - keep;
    return may_hold > tier_live ? std::min(want, may_hold - tier_live) : 0;
}

/// paul-oom-followups item 2: the one take-back round a host-pressure CLEAR asks the tier's background thread for -
/// at most `round_bytes` (SAGUARO_EXPERT_TIER_TAKE_GIB) toward its target, cut by take_back_cap.  It replaces the
/// clear's Broker::regrow, which offered the tier all of MemAvailable and re-pinned the whole trimmed set at once.
inline uint64_t clear_take_back_bytes(uint64_t round_bytes, uint64_t tier_live, uint64_t tier_target,
                                      std::optional<uint64_t> available, uint64_t need_left, uint64_t reserve) {
    const uint64_t toward = tier_target > tier_live ? tier_target - tier_live : 0;
    return take_back_cap(std::min(round_bytes, toward), tier_live, available, need_left, reserve);
}

/// The K/V holders' bytes at the guaranteed context, set once at load (generate.cpp) for the take-back's cap.
/// 0: not set (no host bound printed) - the take-back is then capped by the reserve alone.
inline std::atomic<uint64_t>& need_at_guarantee_bytes() {
    static std::atomic<uint64_t> v{0};
    return v;
}

}  // namespace strata::core::host_grow
