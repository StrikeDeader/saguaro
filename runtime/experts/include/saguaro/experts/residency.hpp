// runtime/experts/include/saguaro/experts/residency.hpp - experts::Residency: the ONE place that decides
// where each expert lives (PLAN-rt-experts-residency; ARCH 1's `experts/` row, ARCH 2.1's residency thread,
// ARCH 5.5-5.7 as the engines know them).  Pure host policy: no device calls, no engine, no GPU - the bytes
// move through Mover (upload / drop / compute on the CPU), which the engine or the arena implements.  The
// policy is the four engines' shared rule read off the tree (REPORT-rt-experts-residency.md section 1):
// a saved profile ranks the fill, live counts (heat = saved + live) drive swaps, a swap is the hottest
// miss in for the coldest resident out behind a gain guard (QFN's --adapt-min-gain shape,
// engines/qfn/src/program/generate.cpp:979-989; DS4's margin, src/ds4/ds4_model.cu:2394-2397;
// nemochonk's "the coldest resident is not colder", models/nemochonk/model/nc_experts.cpp:400-407), a
// give-way is coldest-first under the Broker's ask (MEM-7 ranks 5/7), and the take-back refills
// hottest-first (QFN's refills, nc's fill_free).  Every decision is a total order over (heat, layer,
// expert), so the same input gives the same placement (a rule of the plan, pinned by a test).
//
// What is deliberately NOT here (the second-stage ports bring it):
//   - the rank weighting of note_routing (ARCH 7's SCHED-7 seam): P5 ships counters only, the weighting is
//     built only on a measured gap (S-7, D-022, D-039) - note_routing counts, it does not weight;
//   - mem::DeviceArena (being written on saguaro/q1-rt-device-arena): this library depends on Mover, an
//     interface, and never on that branch;
//   - Turbo / expert skipping: a routed expert is ALWAYS served (the plan's rule 1) - serve() counts a
//     VRAM hit or runs the mover's compute_on_cpu; nothing is ever dropped from the routable set;
//   - the RAM tier's demote path: a drop lands the pair in the file tier here; an engine whose drop demotes
//     into its own RAM copy (QFN's resident mode, GLM's RAM table) keeps that copy in its own books and
//     serves from it (the tier here says where the policy put the pair, not every copy that exists).
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace saguaro::experts {

// The card index Mover::upload takes for "keep the copy in the RAM tier".
inline constexpr int kRamTier = -2;

// Where one (layer, expert) pair lives, as the policy decided it.
enum class Tier : uint8_t {
    Vram = 0,  // a slot on a card (card_of() names it)
    Ram = 1,   // the policy's RAM tier (an owned host copy within ram_budget)
    File = 2,  // the file tier: the pack / GGUF read at routing time
};

// The model's expert geometry: how many layers, how many experts each, and the bytes of one expert's blob
// per layer (the engines' per-layer blob sizes: QFN's open_sized slot sizes, GLM's native_experts.txt
// strides, DS4's per-layer expert bytes, nemochonk's up+down).
struct Geometry {
    int64_t n_layers = 0;
    int64_t n_expert = 0;
    std::vector<uint64_t> layer_bytes;  // [n_layers]; 0 entries: every layer's bytes unknown (uniform, size 0)
    int64_t n() const { return n_layers * n_expert; }
    bool valid() const {
        return n_layers > 0 && n_expert > 0 && (layer_bytes.empty() || (int64_t) layer_bytes.size() == n_layers);
    }
    uint64_t bytes(int64_t layer) const {
        return layer_bytes.empty() ? 0 : layer_bytes[(size_t) layer];
    }
};

// The slots ONE card offers: one entry per slot, its bytes (uniform slots repeat one size; QFN's sized
// slots differ per layer).  room() is the card's expert room in bytes.
struct CardOffer {
    int dev = 0;
    std::vector<uint64_t> slot_bytes;
    uint64_t room() const {
        uint64_t r = 0;
        for (uint64_t b : slot_bytes) r += b;
        return r;
    }
    size_t slots() const { return slot_bytes.size(); }
};

// Pair sharing - expert parallel within a card pair, the DS4_EP scheme (src/ds4/ds4_ep.hpp:19-84) that
// nemochonk ported (models/nemochonk/model/nc_ep.hpp): the pool `partner`'s card keeps for `owner`'s
// layers' experts takes `share` of the partner card's expert room (ep_share_ok's 0.05..0.95).  owner and
// partner are indices into Facts::cards.  An expert of an owner layer may live on the partner card inside
// the reservation; the greedy hottest-first fill of place_at_load/step_plan is the "most-routed first"
// pick, and an expert the partner already holds is not brought into the owner's card again (it is a VRAM
// hit on the partner - ds4_ep.hpp:79-84's ep_swappable, with the owner's own card simply never re-taking
// what the partner computes).
struct PairShare {
    int owner = 0;
    int partner = 0;
    double share = 0.5;
};

// The policy's facts: the geometry, the slots each card offers, which card serves which layer (the layer
// split's output; -1 / an empty vector: any card, in Facts::cards order), the pair shares, and the RAM
// tier's byte budget (0: no RAM tier).
struct Facts {
    Geometry geo;
    std::vector<CardOffer> cards;
    std::vector<int> layer_card;   // [n_layers] -> card index, or -1 (any); empty = all -1
    std::vector<PairShare> pairs;  // may be empty
    uint64_t ram_budget = 0;
    bool valid() const {
        if (!geo.valid() || cards.empty()) return false;
        if (!layer_card.empty() && (int64_t) layer_card.size() != geo.n_layers) return false;
        for (int c : layer_card)
            if (c < -1 || c >= (int) cards.size()) return false;
        for (const PairShare& p : pairs) {
            if (p.owner < 0 || p.owner >= (int) cards.size() || p.partner < 0 || p.partner >= (int) cards.size())
                return false;
            if (p.owner == p.partner || !(p.share >= 0.05 && p.share <= 0.95)) return false;
        }
        return true;
    }
    int home_of(int64_t layer) const {
        return layer_card.empty() ? -1 : layer_card[(size_t) layer];
    }
};

// The usage counts: the saved profile and the live ones.  heat(l, e) = saved + live.  `ranked` is the
// saved ranking (an STRP profile's pair list, hottest first); it orders equal heats and breaks the no-
// counts case (the profile fill), exactly as the engines' fill does.
struct Usage {
    int64_t n_layers = 0;
    int64_t n_expert = 0;
    std::vector<double> saved;  // n_layers * n_expert; empty = none
    std::vector<double> live;   // n_layers * n_expert; empty = none
    std::vector<std::pair<int32_t, int32_t>> ranked;
    bool valid() const {
        if (n_layers <= 0 || n_expert <= 0) return false;
        if (!saved.empty() && (int64_t) saved.size() != n_layers * n_expert) return false;
        if (!live.empty() && (int64_t) live.size() != n_layers * n_expert) return false;
        return true;
    }
    double heat(int64_t l, int64_t e) const {
        const int64_t k = l * n_expert + e;
        double h = 0;
        if (!saved.empty()) h += saved[(size_t) k];
        if (!live.empty()) h += live[(size_t) k];
        return h;
    }
    void note(int64_t l, int64_t e, double w = 1.0) {
        if (live.empty()) live.assign((size_t) (n_layers * n_expert), 0.0);
        live[(size_t) (l * n_expert + e)] += w;
    }
    void decay(double f) {
        for (double& v : live) v *= f;
    }
};

// The bytes-move interface (the plan: "The bytes move through an interface (upload, drop, compute on the
// CPU) that the engine or the arena implements").  Pure host side: an implementation may enqueue an
// asynchronous copy, pin a staging buffer or read the pack - this library makes no device call itself.
// A failed upload/drop changes nothing: the pair stays where it was and the policy moves on.
class Mover {
public:
    virtual ~Mover() = default;
    // Copy (layer, expert)'s bytes into a slot the engine chose on `card` (or keep the copy in the RAM
    // tier when `card` == kRamTier).  False on failure.
    virtual bool upload(int64_t layer, int64_t expert, int card) = 0;
    // Take (layer, expert) out of wherever it is (a card's slot or the RAM tier); the pair is then in the
    // file tier.  False on failure.
    virtual bool drop(int64_t layer, int64_t expert) = 0;
    // The CPU lane computes (layer, expert) from the RAM tier or the file.  Never called for a pair in
    // VRAM; called for EVERY routed pair that is not (serve(), the plan's rule 1: never an expert
    // skipped).
    virtual void compute_on_cpu(int64_t layer, int64_t expert) = 0;
};

// One step's plan: the pairs to bring in (uploads, hottest first) and the pairs to drop (the swap-outs,
// coldest first).  Pinned pairs are in neither list (the plan's rule 2).
struct Plan {
    std::vector<std::pair<int32_t, int32_t>> bring_in;
    std::vector<std::pair<int32_t, int32_t>> drop;
    uint64_t bring_bytes = 0;
};

// A give-up's answer (the plan's rule 4: "a give-up of N bytes frees >= N or says how much it could").
struct GiveResult {
    uint64_t wanted = 0;
    uint64_t freed = 0;
    std::vector<std::pair<int32_t, int32_t>> given;  // coldest first, as dropped
    bool complete() const { return freed >= wanted; }
};

// The counters /metrics would carry (ARCH 13's residency row: saguaro_expert_vram_hits_total and friends).
struct Stats {
    uint64_t vram_hits = 0;
    uint64_t ram_hits = 0;
    uint64_t file_reads = 0;
    uint64_t uploads = 0;
    uint64_t drops = 0;
    uint64_t swaps = 0;
    uint64_t gave_bytes = 0;
    uint64_t took_bytes = 0;
};

// The policy.  One instance per engine (per residency set, ARCH 2.1); the engine feeds it the routes
// (note_routing), pins each step's experts while the step runs, and drives the mover through it.
class Residency {
public:
    // Refuses malformed input with std::invalid_argument: Facts::valid() and Usage::valid() must hold,
    // and the usage's dimensions must be the geometry's (home_of() / heat() index unchecked otherwise).
    Residency(const Facts& facts, Usage usage);

    // ARCH 2.1's seam: the live counts.  One call per routed pair-set of a layer (the engine's router
    // output).  The rank-weighted variant waits on the P5 counters (S-7, D-022): this counts, it does
    // not weight.
    void note_routing(int64_t layer, const int32_t* experts, int64_t n);

    // (1) Placement at load: every pair gets a home - the cards' slots hottest-first (heat, then the
    // saved rank, then index; the profile fill), pair reservations applied (a partner's reserved room
    // takes the owner's hottest inside its cap), then the RAM tier hottest-first within ram_budget, the
    // rest the file tier.  The VRAM and RAM placements run through the mover's upload.  Deterministic:
    // the same input gives the same placement (the plan's rule 3).
    void place_at_load(Mover& mover);

    // The step's experts are pinned while the step runs (the plan's rule 2): no plan, give-up or
    // take-back touches a pinned pair until unpin_step().  pin_step replaces the previous set (one step
    // at a time); unpin_step clears it.
    void pin_step(const std::pair<int32_t, int32_t>* pairs, int64_t n);
    void unpin_step();
    bool pinned(int64_t l, int64_t e) const;

    // (2) What to bring in / drop this step under a byte budget: the hottest misses (heat > 0,
    // unpinned) come in - a free slot on an eligible card, else a swap with the coldest unpinned
    // resident on an eligible card whose heat the miss passes by more than `swap_gain` times (strictly
    // hotter at the default 1.0: nemochonk's rule; the guard is multiplicative - see swap_gain) - until
    // `budget` bytes of uploads are spent.  Runs through the mover and returns what it did.
    Plan step_plan(Mover& mover, uint64_t budget);

    // (3) The Broker asks `want` bytes of card `card` (an index into Facts::cards): the coldest
    // unpinned VRAM experts of that card go first (MEM-7 rank 7's shape; nc's give_vram,
    // nc_experts.cpp:442-478).  Frees >= want, or reports exactly what it could free (rule 4).  The
    // given pairs are remembered for take_back_order / take_back.
    GiveResult give_up(int card, uint64_t want, Mover& mover);

    // (4) The order to take back: the pairs given from `card` and not yet taken back, hottest first
    // (the refill fills the hottest first - QFN's refills of the lent slots, nc's fill_free).  take_back
    // re-uploads them in that order while they fit `want` bytes and the card has room, and returns the
    // bytes taken.
    std::vector<std::pair<int32_t, int32_t>> take_back_order(int card) const;
    uint64_t take_back(int card, uint64_t want, Mover& mover);

    // The step's view: where a routed pair is served from.  Vram: a hit - the GPU computes it, the mover
    // is not touched.  Ram / File: the mover's compute_on_cpu runs (the lane reads the copy or the file)
    // and the pair is counted.  Never skips: every in-range routed pair comes back served (rule 1).  An
    // out-of-range pair is a caller bug: nothing runs, File is returned.
    Tier serve(int64_t layer, int64_t expert, Mover& mover);

    // The residency table's read-out.
    Tier tier(int64_t l, int64_t e) const;
    int card_of(int64_t l, int64_t e) const;  // the card index, -1 when not on a card
    uint64_t vram_bytes(int card) const;      // the bytes the card's VRAM holds (policy's accounting)
    uint64_t ram_bytes() const;
    const Stats& stats() const { return st_; }
    const std::vector<Tier>& tiers() const { return tier_; }
    const std::vector<int>& cards() const { return card_; }
    const Facts& facts() const { return facts_; }
    const Usage& usage() const { return usage_; }

    // The swap guard: a miss swaps in only when its heat > swap_gain x the coldest resident's heat
    // (1.0: nemochonk's strictly-hotter).  MULTIPLICATIVE, unlike QFN's ADDITIVE --adapt-min-gain
    // (cand >= vict + 1.5, generate.cpp:30393): swap_gain = 1.5 does NOT reproduce QFN's rule - the
    // two diverge at small counts (miss 2.0 vs resident 1.0: this library swaps, QFN does not).
    double swap_gain = 1.0;

private:
    struct Resv {  // one pair's reservation: `partner`'s room held for `owner`'s layers' experts
        int owner = -1, partner = -1;
        uint64_t cap = 0, used = 0;
    };

    int card_index_of(int dev) const;
    bool eligible(int card, int64_t layer) const;   // may this card hold this layer's experts at all?
    int find_slot(int card, uint64_t bytes) const;  // the smallest free slot that fits (size, then index), or -1
    bool try_card(int64_t l, int64_t e, int card, Mover& mover);   // one pair into one card's slot
    bool place(int64_t l, int64_t e, Mover& mover); // one pair to its best home; false: it stays in the file tier
    void release(int64_t l, int64_t e);             // a pair leaves VRAM/RAM: give its bytes and slot back
    uint64_t bytes_of(int64_t layer) const;         // the layer's blob bytes (1 when the geometry says none)

    Facts facts_;
    Usage usage_;
    std::vector<Tier> tier_;   // [n]
    std::vector<int> card_;    // [n]: the card index, -1 off-card
    std::vector<int> slot_;    // [n]: the slot index on card_, -1 off-card
    std::vector<char> pin_;    // [n]
    std::vector<uint64_t> used_;                    // per card index: VRAM bytes held
    std::vector<std::vector<char>> slot_free_;      // per card index: the slot's free flag
    std::vector<std::vector<int64_t>> slot_owner_;  // per card index: the slot's pair (k) or -1
    std::vector<Resv> resv_;                        // the pair reservations (one per Facts::pairs entry)
    std::vector<int> resv_of_;                      // [n]: the reservation a partner placement used, -1
    std::vector<int64_t> rank_pos_;                 // [n]: the saved rank's position, INT64_MAX: unranked
    std::vector<std::vector<std::pair<int32_t, int32_t>>> given_;  // per card index: given, not yet back
    uint64_t ram_used_ = 0;
    Stats st_;
};

// ---- the engines' profile file formats, read as they are (the plan's rule 5) ------------------------
//
// Each reader takes the model's n_layers x n_expert and fills counts / a ranking; a file of another
// shape is refused with `err`, never misread.  "As they are" means byte for byte what today's engines
// write (QFN's write_expert_profile / tools/make_profile.py, DS4's uint32 array, nemochonk's text, GLM's
// text records, the --dump-routing traces), so a profile built today feeds this policy untouched.

// QFN's STRP v1 (engines/qfn/src/core/expert_cache.cpp:77-140's shape): `STRP`, version, n_layers,
// n_expert, slots, n_ranked (uint32), the n_ranked (uint16 layer, uint16 expert) pairs, then the
// n_layers x n_expert int32 rank table, which is never read - this reader closes the file after the ranked
// pairs, the same outcome the engine's reader reaches (the ranking is the profile).
// `slots` comes back as the header's slot count (the profile is the ceiling on a native pack, #831).
bool read_strp_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                       std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots, std::string& err);

// DS4's raw counts (src/ds4/ds4_model.cu:5741-5767): a flat array of uint32, n_layers x n_expert, in
// layer order.  A short file is refused (the engine ignores it too); bytes past the n_layers x
// n_expert counts are passed over, exactly as the engine does - ds4_model.cu:5755's check is
// n == p.size(), which a longer file satisfies, and this reader stops at the counts it needs.
bool read_raw_counts(const std::string& path, int64_t n_layers, int64_t n_expert,
                     std::vector<double>& counts, std::string& err);

// nemochonk's text profile (nc_experts.cpp:675-697): the header line
// `nemochonk-expert-profile 1`, then `layer expert count` lines (the layer index the engine's block->layer
// map gave; this reader takes it as the layer index as-is).  A wrong header: refused.
bool read_nc_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                     std::vector<double>& counts, std::string& err);

// GLM's text records (tools/make_profile.py:74-95's read_text): `layer e:count ...` (a usage file),
// `layer c0 c1 ... cN` (a pack's expert_counts.txt: one count per expert id) or `layer expert` (one route
// a line); `#` comments.  Lines of another shape are passed over, as make_profile.py passes them over.
bool read_glm_counts(const std::string& path, int64_t n_layers, int64_t n_expert,
                     std::vector<double>& counts, std::string& err);

// A --dump-routing trace (tools/make_profile.py:63-71's read_trace): records of (int32 layer, int32 k)
// then k int32 ids, then k float weights (the writers: generate.cpp:1615-1618, glm_fast_path.cu:5252-5258);
// a record cut short ends the read (the engine was stopped mid-write) and what came before counts.  Each
// in-range id counts one route, the weights are passed over - exactly what make_profile.py's read_trace does.
bool read_routing_trace(const std::string& path, int64_t n_layers, int64_t n_expert,
                        std::vector<double>& counts, std::string& err);

}  // namespace saguaro::experts