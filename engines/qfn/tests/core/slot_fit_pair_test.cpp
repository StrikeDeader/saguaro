// engines/qfn/tests/core/slot_fit_pair_test.cpp - q1-fix-140b4-pair: the v1.4.0-beta.4 gate's long-ctx "pair"
// failure on mortar (RX 9070 XT 16 GB, --max-context 1048576, ELASTIC_SLOTS + GIVE + IDLE, two batch slots),
// replayed on a fake 16 GB card (gpu::fake: every chunk is a VMM physical chunk counted against the card).
//
// What the card does, in the engine's shapes: the slot budget starts at the idle 184 MiB, the expert cache
// holds the rest of the give-way room (4332 MiB, to its working minimum 0), a settle takes the budget's spare
// back after every turn, and a slot's arrays (10 QSA layers' K/V + the index arrays + the RoPE table) need
// ~1.5x the per-cell figure the claim book prices (10560 bytes/cell), each array rounded to whole chunks.
// The admission runs as slot_admit_fit does: ClaimBook + Broker (rank 3 = the idle slot's rest, rank 7 = the
// expert cache) through GrowPath::admit, then the fit (slot_fit_card.hpp's card_fit, generate.cpp's own).
//
// Two conversations alternate turns of +8K tokens up to 131072 each, then both run at once.  Fixed: every turn
// is answered.  The beta.4 shape (the per-cell ask, no give in the fit): the 16K turn is refused with the cache
// still holding nearly all of its give-way room - mortar's 48 refusal lines.
#include "grow_path.hpp"
#include "slot_fit_card.hpp"
#include "saguaro_qfn/core/slot_sizing.hpp"
#include "gpu_fake.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace fk = maya::gpu::fake;
namespace sf = strata::program::slot_fit;
using saguaro::mem::GiveRank;
using saguaro::mem::Owner;
using saguaro::mem::QuietPoint;
using saguaro::mem::Where;

namespace {

int checks = 0, fails = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++fails;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

constexpr int64_t G = 2ll << 20;                  // the cards' VMM granularity
constexpr int64_t kCellBytesEstimate = 10560;     // the claim book's figure on mortar (qsa_kv_bytes_per_cell x layers)
constexpr int64_t kMaxContext = 1048576;
constexpr int64_t kStep = 4096;                   // SAGUARO_ELASTIC_SLOTS_STEP
constexpr int64_t kMaxNew = 48;
// one slot's arrays: 10 QSA layers x (K/V pages, index keys + scales) + the RoPE table - bytes per cell
const std::vector<int64_t> kArrayBpc = [] {
    std::vector<int64_t> v;
    for (int l = 0; l < 10; ++l) { v.push_back(1056); v.push_back(448); }
    v.push_back(512);
    return v;
}();

uint64_t new_chunk() {
    uint64_t h = 0;
    if (fk::vmm_create(&h, (size_t) G) != fk::kSuccess) return 0;
    return h;
}

struct Card {
    std::vector<uint64_t> budget;      // the slot budget's free chunks
    std::vector<uint64_t> cache;       // the expert cache's giveable chunks (kept experts above the working minimum)
    std::vector<uint64_t> given;       // chunks the cache gave, for its take-back accounting
    int64_t gave_chunks = 0;
};

struct Slot {
    std::vector<std::vector<uint64_t>> arr = std::vector<std::vector<uint64_t>>(kArrayBpc.size());
    int64_t cells = 0;
    bool active = false;
    int64_t mapped() const {
        int64_t n = 0;
        for (const auto& a : arr) n += (int64_t) a.size();
        return n;
    }
};

int64_t chunks_for(int64_t bpc, int64_t cells) { return (bpc * cells + G - 1) / G; }

int64_t slot_need(const Slot& s, int64_t cells) {   // session_slot_need: chunks still unmapped for `cells`
    cells = std::min(std::max<int64_t>(cells, 1), kMaxContext);
    int64_t n = 0;
    for (size_t i = 0; i < kArrayBpc.size(); ++i)
        n += std::max<int64_t>(0, chunks_for(kArrayBpc[i], cells) - (int64_t) s.arr[i].size());
    return n;
}

bool slot_fit_cells(Card& c, Slot& s, int64_t cells, bool trim) {   // session_slot_fit: all or nothing
    cells = std::min(std::max<int64_t>(cells, 1), kMaxContext);
    if (trim)
        for (size_t i = 0; i < kArrayBpc.size(); ++i)
            while ((int64_t) s.arr[i].size() > chunks_for(kArrayBpc[i], cells)) {
                c.budget.push_back(s.arr[i].back());
                s.arr[i].pop_back();
            }
    if (slot_need(s, cells) > (int64_t) c.budget.size()) return false;
    for (size_t i = 0; i < kArrayBpc.size(); ++i)
        while ((int64_t) s.arr[i].size() < chunks_for(kArrayBpc[i], cells)) {
            s.arr[i].push_back(c.budget.back());
            c.budget.pop_back();
        }
    s.cells = std::max(s.cells, cells);
    if (trim) s.cells = cells;
    return true;
}

int64_t rest(Card& c, Slot& s) {   // the slot rests: its pages back to the budget, the host copy keeps the cells
    const int64_t n = s.mapped();
    for (auto& a : s.arr) {
        for (uint64_t h : a) c.budget.push_back(h);
        a.clear();
    }
    s.cells = 0;
    return n;
}

int64_t cache_give(Card& c, int64_t chunks) {   // the cache gives to the working minimum 0
    int64_t n = 0;
    for (; n < chunks && !c.cache.empty(); ++n) {
        c.budget.push_back(c.cache.back());
        c.cache.pop_back();
    }
    c.gave_chunks += n;
    return n;
}

void settle_take_back(Card& c) {   // the quiet settle: the cache takes the budget's spare (above 64 MiB) back
    const int64_t keep = (64ll << 20) / G;
    while ((int64_t) c.budget.size() > keep && c.gave_chunks > 0) {
        c.cache.push_back(c.budget.back());
        c.budget.pop_back();
        --c.gave_chunks;
    }
}

struct Run {
    bool exact_ask;             // the fix's admission ask (the slot's real chunks) - beta.4: claim x bytes/cell
    bool fit_give;              // the fix's floor give in the fit - beta.4: none
    Card card;
    std::vector<Slot> slots = std::vector<Slot>(2);
    saguaro::conv::ClaimBook claims{18270, kCellBytesEstimate, "qfn"};   // mortar's pool figure (the idle budget)
    saguaro::mem::Broker broker{[this](Where w, int) -> uint64_t {
        return w == Where::device ? (uint64_t) card.budget.size() * (uint64_t) G : 0;
    }};
    strata::program::GrowPath glue{claims, broker};
    std::vector<int> park_skip;
    strata::program::HookEvictable idle_slots{
        Owner::kv, (GiveRank) 3, 1.0,
        [this](Where w, int) -> size_t {
            if (w != Where::device) return 0;
            size_t n = 0;
            for (size_t b = 0; b < slots.size(); ++b)
                if (!slots[b].active && !skipped((int) b)) n += (size_t) slots[b].mapped() * (size_t) G;
            return n;
        },
        [this](Where w, int, size_t want, QuietPoint) -> size_t {
            if (w != Where::device) return 0;
            size_t got = 0;
            for (size_t b = 0; b < slots.size() && got < want; ++b)
                if (!slots[b].active && !skipped((int) b)) got += (size_t) rest(card, slots[b]) * (size_t) G;
            return got;
        }};
    strata::program::HookEvictable experts{
        Owner::experts, (GiveRank) 7, 1.0,
        [this](Where w, int) -> size_t { return w == Where::device ? card.cache.size() * (size_t) G : 0; },
        [this](Where w, int, size_t want, QuietPoint) -> size_t {
            if (w != Where::device) return 0;
            return (size_t) cache_give(card, (int64_t) ((want + G - 1) / G)) * (size_t) G;
        }};
    int refusals = 0;
    int64_t cache_at_first_refusal = -1;   // the expert cache's giveable chunks when the first refusal came

    Run(bool ask, bool give) : exact_ask(ask), fit_give(give) {
        broker.set_log_sink([](std::string_view) {});
        broker.add(&idle_slots);
        broker.add(&experts);
        for (int i = 0; i < 92; ++i) card.budget.push_back(new_chunk());            // the idle budget, 184 MiB
        for (int i = 0; i < 2166; ++i) card.cache.push_back(new_chunk());           // the give-way room, 4332 MiB
    }
    bool skipped(int b) const {
        for (int s : park_skip) if (s == b) return true;
        return false;
    }

    // generate.cpp's slot_fit for one card (k = 0), the engine's hooks replaced by the fake card's
    int fit(int b, int64_t need, bool trim) {
        Slot& s = slots[(size_t) b];
        if (!trim && need <= s.cells) return 0;
        const int64_t target = strata::core::slot_grow_target(need, kStep, kMaxContext);
        sf::CardHooks h;
        h.fits = [&](bool tr) { return slot_fit_cells(card, s, target, tr) || slot_fit_cells(card, s, need, false); };
        h.budget_free = [&] { return (int64_t) card.budget.size(); };
        h.need = [&](int64_t cells) { return slot_need(s, cells); };
        h.fresh_room = [](int64_t) -> int64_t { return 0; };   // the card is full down to --vram-reserve-mib
        h.quiet = [] { return true; };
        h.rest_candidate = [] { return false; };
        h.rest_one = [&] {
            for (size_t j = 0; j < slots.size(); ++j)
                if ((int) j != b && !slots[j].active && slots[j].mapped() > 0) return rest(card, slots[j]) > 0;
            return false;
        };
        h.wake = [] { return true; };
        h.can_give = [&] { return !card.cache.empty(); };
        if (fit_give) h.give = [&](int64_t chunks) { (void) cache_give(card, chunks); };   // beta.4: no give here
        return sf::card_fit(trim, true, need, target, h);
    }

    // slot_admit_fit's memory half
    bool admit(int b, int64_t prompt) {
        Slot& s = slots[(size_t) b];
        const saguaro::conv::ConvId key = (saguaro::conv::ConvId) b + 1;
        claims.admit(key, prompt, kMaxNew, kMaxContext);
        const int64_t claim = claims.claim_of(key);
        const int64_t backed = s.mapped() * G;
        const int64_t want = exact_ask ? sf::admit_device_ask(claim * kCellBytesEstimate, backed,
                                                          slot_need(s, std::max<int64_t>(claim, prompt + 1)), G)
                                   : std::max<int64_t>(claim * kCellBytesEstimate - backed, 0);
        std::vector<strata::program::GrowTarget> targets;
        if (want > 0) targets.push_back({Where::device, 0, (size_t) want});
        park_skip = {b};
        (void) glue.admit(key, prompt, kMaxNew, kMaxContext, targets);
        park_skip.clear();
        const bool ok = fit(b, prompt + 1, true) == 0;
        if (!ok) {
            if (refusals++ == 0) cache_at_first_refusal = (int64_t) card.cache.size();
            claims.release(key);
        }
        return ok;
    }

    // one turn: admitted, 48 tokens decoded (each grow through the fit, inside the claim), kept trimmed
    bool turn(int b, int64_t prompt, bool other_active) {
        slots[(size_t) b ^ 1].active = other_active;
        if (!admit(b, prompt)) return false;
        Slot& s = slots[(size_t) b];
        s.active = true;
        for (int64_t p = prompt; p < prompt + kMaxNew; ++p)
            if (fit(b, p + 2, false) != 0) return false;
        return true;
    }
    void end_turn(int b, int64_t len) {
        Slot& s = slots[(size_t) b];
        s.active = false;
        (void) slot_fit_cells(card, s, len + 4, true);   // "slot b keeps its N tokens, trimmed to N+4 cells"
        settle_take_back(card);
    }
};

bool chunks_conserved(const Run& r) {
    int64_t n = (int64_t) r.card.budget.size() + (int64_t) r.card.cache.size();
    for (const Slot& s : r.slots) n += s.mapped();
    return n == 92 + 2166;
}

// the gate's pair: two conversations alternate +8K turns to 131072 each, then both answer at once
int pair(Run& r, int64_t* first_refused, int* turns) {
    *first_refused = -1;
    *turns = 0;
    int answered = 0;
    for (int64_t t = 0;; ++t) {
        const int64_t prompt = std::min<int64_t>(259 + 7900 * t, 131072 - kMaxNew - 8);
        for (int b = 0; b < 2; ++b) {
            ++*turns;
            if (r.turn(b, prompt, false)) {
                ++answered;
                r.end_turn(b, prompt + kMaxNew);
            } else {
                if (*first_refused < 0) *first_refused = prompt;
                r.slots[(size_t) b].active = false;
            }
        }
        if (prompt >= 131072 - kMaxNew - 8) break;
    }
    // both at once: slot 0 decoding while slot 1 is admitted beside it, then both decode
    const int64_t p = 131072 - kMaxNew - 8;
    bool both = r.turn(0, p, false) && r.turn(1, p, true);
    for (int64_t q = p + kMaxNew; both && q < p + 2 * kMaxNew; ++q)
        both = r.fit(0, q + 2, false) == 0 && r.fit(1, q + 2, false) == 0;
    *turns += 2;
    if (both) answered += 2;
    else if (*first_refused < 0) *first_refused = p;
    return answered;
}

}  // namespace

int main() {
    fk::Config cfg;
    cfg.vram_bytes = 16ull << 30;   // mortar's RX 9070 XT
    cfg.vmm_granularity = (uint64_t) G;
    fk::configure(cfg);
    void* weights = nullptr;        // the model's weights and the rest of the load: the card full to the reserve
    check(fk::malloc_device(&weights, (size_t) ((16ll << 30) - (92 + 2166) * G - (512ll << 20))) == fk::kSuccess,
          "the fake card takes the load");

    // the admission's ask covers the slot's real chunks, not just claim x bytes/cell
    check(sf::admit_device_ask(100, 40, 0, G) == 60, "ask: the claim's bytes past what the slot holds");
    check(sf::admit_device_ask(100, 40, 3, G) == 3 * G, "ask: never below the chunks the arrays still lack");
    check(sf::admit_device_ask(10, 40, 0, G) == 0, "ask: a slot that holds the claim asks nothing");

    int64_t refused = 0;
    int turns = 0;
    {
        Run beta4(false, false);
        const int answered = pair(beta4, &refused, &turns);
        std::printf("beta.4 shape: %d of %d turns answered, %d refusals, the first at %lld tokens with the cache "
                    "still holding %lld of 2166 give-way chunks\n",
                    answered, turns, beta4.refusals, (long long) refused, (long long) beta4.cache_at_first_refusal);
        check(beta4.refusals > 0 && refused > 0 && refused <= 24000,
              "the beta.4 shape refuses a 16K-24K turn (mortar's long-ctx failure reproduced)");
        check(beta4.cache_at_first_refusal > 2000, "... while the expert cache still holds its give-way room");
        check(chunks_conserved(beta4), "beta.4 shape: every chunk is somewhere");
    }
    {
        Run fixed(true, true);
        const int answered = pair(fixed, &refused, &turns);
        std::printf("fixed: %d turns answered, %d refusals, the cache holds %lld of 2166 give-way chunks\n", answered,
                    fixed.refusals, (long long) fixed.card.cache.size());
        check(fixed.refusals == 0 && refused < 0, "fixed: no turn refused within --max-context (CTX-1)");
        check(answered == turns, "fixed: every turn of both conversations answered, and the pair at once");
        check(fixed.slots[0].cells > 131072 - 64 && fixed.slots[1].cells > 131072 - 64,
              "fixed: both slots back ~131072 cells at once");
        check(chunks_conserved(fixed), "fixed: every chunk is somewhere");
    }
    {
        // the fit's give alone (the per-cell ask kept) also answers - the fit is the authority on backing
        Run backstop(false, true);
        int64_t r2 = 0;
        int t2 = 0;
        (void) pair(backstop, &r2, &t2);
        check(backstop.refusals == 0, "the fit's floor give answers even when the walk under-asks");
    }
    {
        // q1-host-grow-fix2: only host RAM is short - the slot's VRAM fits, so the cache gives nothing, however often the
        // held slot retries.  With VRAM short too it still gives.
        int64_t cache = 2166, free_chunks = 100;
        bool vram_short = false;
        sf::CardHooks h;
        h.fits = [&](bool) { return false; };
        h.budget_free = [&] { return free_chunks; };
        h.need = [&](int64_t) -> int64_t { return vram_short ? free_chunks + 40 : 3; };
        h.fresh_room = [](int64_t) -> int64_t { return 0; };
        h.quiet = [] { return true; };
        h.rest_candidate = [] { return false; };
        h.rest_one = [] { return false; };
        h.wake = [] { return true; };
        h.can_give = [&] { return cache > 0; };
        h.host_refused = [] { return true; };
        h.give = [&](int64_t n) { cache -= n; free_chunks += n; };
        for (int i = 0; i < 200; ++i) check(sf::card_fit(false, true, 131073, 163840, h) == 1, "host RAM short: held");
        check(cache == 2166, "host RAM short alone: no expert leaves its card");
        vram_short = true;
        (void) sf::card_fit(false, true, 131073, 163840, h);
        check(cache < 2166, "VRAM short as well: the cache gives");
    }
    fk::free_device(weights);
    if (fails == 0) {
        std::printf("slot_fit_pair_test: %d checks passed\n", checks);
        return 0;
    }
    std::printf("slot_fit_pair_test: %d of %d checks FAILED\n", fails, checks);
    return 1;
}
