// @rule SCHED-9
// @rule SCHED-9a
// runtime/sched/tests/displace_test.cpp - the CPU test for runtime/sched/include/saguaro/sched/
// displace.hpp (SPEC SCHED-9, SCHED-9a, SCHED-10; LIFE-8/9; ARCH 5.4; D-030, D-032).  CPU only, no
// GPU, no CUDA, no engine: the two policy functions over hand-built conversation tables, plus the
// termination property of ARCH 5.4 ("why this terminates") as simulations of the broker around the
// library: repeated equal-rank breaks on G=1 always leave one grower that fits a
// lone-conversation-valid plan - the unforced case, the FORCED-shortfall case, and the repeated-
// break cases the plan names ("the same with a FORCED shortfall").  P3 runs everything at rank 5
// (config::kDefaultRank), so the engine sees only the break; the rank cases are pinned here.
#include "saguaro/sched/displace.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace saguaro;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}

constexpr std::uint64_t MiB = 1ull << 20;

// A conversation row for the unit-level checks: id, base rank, admitted_at, resumed_at, the held
// bytes (per device/host), the flags.
struct Row {
    int id;
    int rank;
    double admitted_at;
    double resumed_at;
    bool growing;
    bool blocked;
    std::vector<std::uint64_t> held;
};

sched::ConvState view(const Row& r) {
    sched::ConvState c;
    c.id = r.id;
    c.base_rank = r.rank;
    c.admitted_at = r.admitted_at;
    c.resumed_at = r.resumed_at;
    c.growing = r.growing;
    c.blocked = r.blocked;
    c.held_bytes = std::span<const std::uint64_t>(r.held);
    return c;
}

struct Table {
    std::vector<Row> rows;
    std::vector<sched::ConvState> views;
    sched::DisplaceInput input(int grower, bool exhausted, double now) {
        views.clear();
        for (const Row& r : rows) views.push_back(view(r));
        sched::DisplaceInput in;
        in.convs = std::span<const sched::ConvState>(views);
        in.grower = grower;
        in.table_exhausted = exhausted;
        in.now = now;
        return in;
    }
};

Row conv(int id, int rank, double admitted_at) {
    Row r;
    r.id = id;
    r.rank = rank;
    r.admitted_at = admitted_at;
    r.resumed_at = -1.0;  // never resumed: no grace
    r.growing = false;
    r.blocked = false;
    r.held = {0, 0};
    return r;
}

// ---- the simulation: the broker's growth loop around the library (ARCH 5.4) -------------------
// One conversation of the simulation: a claim in cells, what it holds, and the state the library
// sees.  The pool stands for the memory the guarantee covers: G=1 means the pool fits ONE
// conversation's claim (the lone-conversation-valid plan); parallel=N admits N at once.  The give-
// way table is modelled as always exhausted (the pool is the whole memory; nothing evictable
// stands beside it), so every blocked grower goes straight to the two policy functions.
struct SimConv {
    int id;
    double admitted_at;
    std::uint64_t claim = 0;
    std::uint64_t held = 0;  // cells held; kept across a pause (the state is intact, LIFE-9) and
                             // restored on resume once the room is back
    bool done = false;
    std::uint64_t held_bytes[2] = {0, 0};  // {device, host} - what the library sums
};

struct Sim {
    static constexpr std::uint64_t kGrowStep = 10;  // cells per growth slice
    std::vector<SimConv> active;                    // admission order
    std::vector<SimConv> paused;                    // in the order they were paused
    std::vector<int> resume_order;                  // the order they resumed (front of rank)
    std::vector<int> breaks;                        // the order breaks fired, by paused id
    std::uint64_t pool = 0;
    double now = 0.0;
    int survivor_alone_id = -1;                     // the one that finished while lone
    std::uint64_t survivor_alone_claim = 0;
    bool lone_plan_fits = true;

    sched::ConvState make_view(SimConv& c) {
        c.held_bytes[0] = c.held;  // the device share; the host share stays 0 in the model
        c.held_bytes[1] = 0;
        sched::ConvState v;
        v.id = c.id;
        v.base_rank = config::kDefaultRank;  // P3 runs everything at rank 5
        v.admitted_at = c.admitted_at;
        v.resumed_at = -1.0;
        v.growing = !c.done;
        v.blocked = false;  // filled below, once the free bytes are known
        v.held_bytes = std::span<const std::uint64_t>(c.held_bytes, 2);
        return v;
    }

    std::uint64_t held_sum() const {
        std::uint64_t s = 0;
        for (const SimConv& c : active) s += c.held;
        return s;
    }

    // One broker step: grow every active grower a slice (admission order), finish the ones whole,
    // then - if anyone is blocked with no free bytes and the table exhausted - ask the library;
    // finally, with the active set empty, resume the earliest-admitted paused conversation once
    // its held share fits the room again (LIFE-9: row + room back, state intact).  Returns false
    // when the simulation deadlocks - the library offered no break - which is the property under
    // test: repeated breaks must always leave a way out.
    bool step() {
        std::uint64_t free_bytes = pool > held_sum() ? pool - held_sum() : 0;
        for (SimConv& c : active) {
            if (c.done) continue;
            std::uint64_t want = c.claim - c.held;
            if (want == 0) continue;
            std::uint64_t take = want < kGrowStep ? want : kGrowStep;
            if (take > free_bytes) take = free_bytes;
            c.held += take;
            free_bytes -= take;
        }
        for (SimConv& c : active) {
            if (!c.done && c.held == c.claim) {
                c.done = true;
                bool others = false;
                for (const SimConv& o : active) {
                    if (!o.done) others = true;
                }
                if (!others) {
                    // finishing alone: the room it needed must fit the lone-conversation-valid
                    // plan (ARCH 5.4: "A lone conversation always fits a valid plan").  The FIRST
                    // lone finisher is the survivor the breaks left; every lone finisher must fit.
                    if (survivor_alone_id < 0) {
                        survivor_alone_id = c.id;
                        survivor_alone_claim = c.claim;
                    }
                    lone_plan_fits = lone_plan_fits && (c.claim <= pool);
                }
                c.held = 0;  // finishing releases the claim (LIFE-8's shape)
            }
        }
        std::vector<SimConv> live;
        for (SimConv& c : active) {
            if (!c.done) live.push_back(c);
        }
        active = live;
        free_bytes = pool > held_sum() ? pool - held_sum() : 0;
        bool any_blocked = false;
        for (const SimConv& c : active) {
            if (c.held < c.claim && free_bytes == 0) any_blocked = true;
        }
        if (any_blocked) {
            // the broker services the earliest-admitted blocked grower (FIFO within the rank)
            int grower = active.front().id;
            std::vector<sched::ConvState> views;
            for (SimConv& c : active) {
                sched::ConvState v = make_view(c);
                v.blocked = free_bytes == 0 && c.held < c.claim;
                views.push_back(v);
            }
            sched::DisplaceInput in;
            in.convs = std::span<const sched::ConvState>(views);
            in.grower = grower;
            in.table_exhausted = true;  // the modelled table is always exhausted
            in.now = now;
            std::optional<sched::DeadlockBreakEvent> ev = sched::deadlock_break(in);
            if (!ev.has_value()) return false;  // deadlocked with no break: the property failed
            breaks.push_back(ev->paused);
            for (size_t i = 0; i < active.size(); ++i) {
                if (active[i].id == ev->paused) {
                    // the pause releases the conversation's VRAM share (LIFE-8); its held figure
                    // rides along in the paused row for the resume's restore
                    paused.push_back(active[i]);
                    active.erase(active.begin() + static_cast<long>(i));
                    break;
                }
            }
        }
        if (active.empty() && !paused.empty()) {
            // LIFE-9: resume at the front of its rank - FIFO within the rank (SCHED-10), so the
            // earliest-admitted paused conversation goes first, state intact, once its share fits.
            size_t next = 0;
            for (size_t i = 1; i < paused.size(); ++i) {
                if (paused[i].id < paused[next].id) next = i;
            }
            std::uint64_t free_bytes_now = pool - held_sum();
            if (paused[next].held <= free_bytes_now) {
                SimConv c = paused[next];
                paused.erase(paused.begin() + static_cast<long>(next));
                resume_order.push_back(c.id);
                // the front of its rank: insert by admission order, not at the back
                size_t at = active.size();
                for (size_t i = 0; i < active.size(); ++i) {
                    if (active[i].admitted_at > c.admitted_at) {
                        at = i;
                        break;
                    }
                }
                active.insert(active.begin() + static_cast<long>(at), c);
            }
        }
        now += 1.0;
        return true;
    }

    bool all_done() const {
        return active.empty() && paused.empty();
    }
};

}  // namespace

int main() {
    // ---- the compiled table the library reads (P3-BREAKDOWN: kResumeGraceS, kDefaultRank) ----
    check(config::kResumeGraceS == 30.0, "the grace is the table's 30 s (D-032/rv-Q3)");
    check(config::kDefaultRank == 5, "the default rank is the table's 5 (D-018, D-035)");
    {
        sched::ConvState c;  // the default IS the default rank: P3's all-rank-5 shape
        check(c.base_rank == config::kDefaultRank, "a fresh row sits at the default rank");
        Row r = conv(1, 5, 0.0);
        r.held = {3 * MiB, MiB / 2};
        check(sched::held_total(view(r)) == 3 * MiB + MiB / 2,
              "held_total sums the per-device/host bytes (D-030's sizes)");
    }

    // ---- pick_victim: strictly LOWER base rank only (SCHED-9) --------------------------------
    {
        Table t;  // grower rank 5, one candidate rank 3: the lower rank is the victim
        t.rows = {conv(1, 5, 0.0), conv(2, 3, 1.0)};
        auto in = t.input(1, true, 100.0);
        check(sched::pick_victim(in).value_or(-1) == 2, "a lower base rank is displaced (SCHED-9)");
    }
    {
        Table t;  // equal rank: never (SCHED-9; only the break may touch an equal rank)
        t.rows = {conv(1, 5, 0.0), conv(2, 5, 1.0)};
        auto in = t.input(1, true, 100.0);
        check(!sched::pick_victim(in).has_value(), "an equal base rank is never displaced");
    }
    {
        Table t;  // higher rank: never
        t.rows = {conv(1, 5, 0.0), conv(2, 7, 1.0)};
        auto in = t.input(1, true, 100.0);
        check(!sched::pick_victim(in).has_value(), "a higher base rank is never displaced");
    }
    {
        Table t;  // grower rank 2, candidate rank 1: still strictly lower
        t.rows = {conv(1, 2, 0.0), conv(2, 1, 1.0)};
        auto in = t.input(1, true, 100.0);
        check(sched::pick_victim(in).value_or(-1) == 2, "rank 1 gives way to rank 2");
    }
    {
        Table t;  // the grower is never its own victim, whatever the others
        t.rows = {conv(1, 5, 0.0), conv(2, 9, 1.0)};
        auto in = t.input(1, true, 100.0);
        check(!sched::pick_victim(in).has_value(), "the grower is never the victim");
    }
    {
        Table t;  // no grower in the table: nobody to displace for
        t.rows = {conv(1, 5, 0.0), conv(2, 3, 1.0)};
        auto in = t.input(99, true, 100.0);
        check(!sched::pick_victim(in).has_value(), "no grower in the table: no victim");
    }
    {
        Table t;  // the table is NOT exhausted: displacement is MEM-7 step (8), it waits for the table
        t.rows = {conv(1, 5, 0.0), conv(2, 3, 1.0)};
        auto in = t.input(1, false, 100.0);   // a lower rank exists, but the table still has bytes
        check(!sched::pick_victim(in).has_value(),
              "a lower rank is not displaced while the give-way table still has bytes (p3-displace-policy N1)");
    }

    // ---- pick_victim: lowest rank first, then the most recently admitted (SCHED-9) -----------
    {
        Table t;  // rank dominates admission time: the lower rank wins even admitted later
        t.rows = {conv(1, 5, 0.0), conv(2, 2, 50.0), conv(3, 3, 1.0)};
        auto in = t.input(1, true, 100.0);
        check(sched::pick_victim(in).value_or(-1) == 2, "the lowest rank goes first");
    }
    {
        Table t;  // within a rank: the most recently admitted
        t.rows = {conv(1, 5, 0.0), conv(2, 3, 10.0), conv(3, 3, 90.0)};
        auto in = t.input(1, true, 100.0);
        check(sched::pick_victim(in).value_or(-1) == 3, "within a rank the most recent goes first");
    }
    {
        Table t;  // equal rank AND equal admitted_at: the higher id, deterministic
        t.rows = {conv(1, 5, 0.0), conv(4, 3, 10.0), conv(2, 3, 10.0)};
        auto in = t.input(1, true, 100.0);
        check(sched::pick_victim(in).value_or(-1) == 4, "the id tie-break is deterministic");
    }

    // ---- pick_victim: the 30 s resume grace (D-032/rv-Q3, LIFE-9) ----------------------------
    {
        Table t;  // resumed 10 s ago: inside the grace, skipped
        t.rows = {conv(1, 5, 0.0), conv(2, 3, 1.0)};
        t.rows[1].resumed_at = 90.0;  // now = 100: 10 s since the resume
        auto in = t.input(1, true, 100.0);
        check(!sched::pick_victim(in).has_value(), "a resume inside the grace is skipped");
    }
    {
        Table t;  // resumed exactly 30 s ago: the grace is over, eligible
        t.rows = {conv(1, 5, 0.0), conv(2, 3, 1.0)};
        t.rows[1].resumed_at = 70.0;  // now = 100: exactly kResumeGraceS
        auto in = t.input(1, true, 100.0);
        check(sched::pick_victim(in).value_or(-1) == 2, "exactly at the grace it may be displaced");
    }
    {
        Table t;  // resumed 31 s ago: eligible
        t.rows = {conv(1, 5, 0.0), conv(2, 3, 1.0)};
        t.rows[1].resumed_at = 69.0;
        auto in = t.input(1, true, 100.0);
        check(sched::pick_victim(in).value_or(-1) == 2, "past the grace it may be displaced");
    }
    {
        Table t;  // never resumed: no grace applies
        t.rows = {conv(1, 5, 0.0), conv(2, 3, 1.0)};
        auto in = t.input(1, true, 100.0);
        check(sched::pick_victim(in).value_or(-1) == 2, "never resumed: no grace");
    }
    {
        Table t;  // the in-grace one is skipped, the next one of the same rank is picked
        t.rows = {conv(1, 5, 0.0), conv(2, 3, 10.0), conv(3, 3, 90.0)};
        t.rows[1].resumed_at = 95.0;  // inside the grace
        t.rows[2].resumed_at = 10.0;  // long past
        auto in = t.input(1, true, 100.0);
        check(sched::pick_victim(in).value_or(-1) == 3, "the grace skips, it does not block the pick");
    }
    {
        Table t;  // the grace beats the rank order: the lowest rank in grace is skipped entirely
        t.rows = {conv(1, 5, 0.0), conv(2, 1, 1.0), conv(3, 3, 2.0)};
        t.rows[1].resumed_at = 99.0;  // rank 1, inside the grace
        auto in = t.input(1, true, 100.0);
        check(sched::pick_victim(in).value_or(-1) == 3, "in-grace is skipped whatever the rank");
    }

    // ---- deadlock_break: the conditions (SCHED-9a, D-030) ------------------------------------
    {
        Table t;  // the firing case: two rank-5 growers, both blocked, table exhausted
        t.rows = {conv(1, 5, 0.0), conv(2, 5, 10.0)};
        t.rows[0].growing = t.rows[0].blocked = true;
        t.rows[1].growing = t.rows[1].blocked = true;
        t.rows[0].held = {2 * MiB, MiB};
        t.rows[1].held = {MiB, 3 * MiB};
        auto in = t.input(1, true, 100.0);
        std::optional<sched::DeadlockBreakEvent> ev = sched::deadlock_break(in);
        check(ev.has_value(), "two equal-rank blocked growers with the table out: the break fires");
        check(ev->paused == 2, "the most recently admitted grower pauses");
        check(ev->paused_bytes == 4 * MiB, "paused_bytes is its held sum (D-030's sizes)");
        check(ev->waiting == 1, "waiting is the grower the broker passed");
        check(ev->waiting_bytes == 3 * MiB, "waiting_bytes is its held sum");
    }
    {
        Table t;  // not every grower blocked: no deadlock
        t.rows = {conv(1, 5, 0.0), conv(2, 5, 10.0)};
        t.rows[0].growing = t.rows[0].blocked = true;
        t.rows[1].growing = true;  // still growing, not blocked
        auto in = t.input(1, true, 100.0);
        check(!sched::deadlock_break(in).has_value(), "a grower still running is no deadlock");
    }
    {
        Table t;  // the ranks differ: SCHED-9's case, not the equal-rank break
        t.rows = {conv(1, 4, 0.0), conv(2, 5, 10.0)};
        t.rows[0].growing = t.rows[0].blocked = true;
        t.rows[1].growing = t.rows[1].blocked = true;
        auto in = t.input(1, true, 100.0);
        check(!sched::deadlock_break(in).has_value(), "growers of different ranks are not the break");
    }
    {
        Table t;  // the table is not exhausted: MEM-7 (1)-(7) go first, always
        t.rows = {conv(1, 5, 0.0), conv(2, 5, 10.0)};
        t.rows[0].growing = t.rows[0].blocked = true;
        t.rows[1].growing = t.rows[1].blocked = true;
        auto in = t.input(1, false, 100.0);
        check(!sched::deadlock_break(in).has_value(), "with the table left the break does not fire");
    }
    {
        Table t;  // a lone grower: pausing it would free nothing for anyone (ARCH 5.4's argument
        // needs a lone conversation left RUNNING); that is the broker's wait path (SCHED-11)
        t.rows = {conv(1, 5, 0.0)};
        t.rows[0].growing = t.rows[0].blocked = true;
        auto in = t.input(1, true, 100.0);
        check(!sched::deadlock_break(in).has_value(), "a lone blocked grower is not a break");
    }
    {
        Table t;  // nobody growing: nothing to break
        t.rows = {conv(1, 5, 0.0), conv(2, 5, 10.0)};
        auto in = t.input(1, true, 100.0);
        check(!sched::deadlock_break(in).has_value(), "no growers: no break");
    }
    {
        Table t;  // a non-grower beside the growers does not count toward the conditions
        t.rows = {conv(1, 5, 0.0), conv(2, 5, 10.0), conv(3, 5, 20.0)};
        t.rows[0].growing = t.rows[0].blocked = true;
        t.rows[1].growing = t.rows[1].blocked = true;
        t.rows[2].growing = false;  // running, not growing
        auto in = t.input(1, true, 100.0);
        std::optional<sched::DeadlockBreakEvent> ev = sched::deadlock_break(in);
        check(ev.has_value(), "non-growers beside the growers change nothing");
        check(ev->paused == 2, "the break still takes the most recently admitted grower");
    }
    {
        Table t;  // the grower passed IS the one paused: waiting is the earliest-admitted other
        t.rows = {conv(1, 5, 0.0), conv(2, 5, 10.0)};
        t.rows[0].growing = t.rows[0].blocked = true;
        t.rows[1].growing = t.rows[1].blocked = true;
        auto in = t.input(2, true, 100.0);  // the broker services the newest grower
        std::optional<sched::DeadlockBreakEvent> ev = sched::deadlock_break(in);
        check(ev.has_value(), "the break fires whoever the broker passed");
        check(ev->paused == 2, "the most recently admitted still pauses");
        check(ev->waiting == 1, "waiting falls to the earliest-admitted grower besides it");
    }
    {
        Table t;  // three growers: the newest pauses, the passed grower waits
        t.rows = {conv(1, 5, 0.0), conv(2, 5, 10.0), conv(3, 5, 20.0)};
        for (Row& r : t.rows) r.growing = r.blocked = true;
        auto in = t.input(1, true, 100.0);
        std::optional<sched::DeadlockBreakEvent> ev = sched::deadlock_break(in);
        check(ev.has_value() && ev->paused == 3, "three equal-rank growers: the newest pauses");
        check(ev->waiting == 1, "the passed grower waits");
    }

    // ---- P3's shape: everything at rank 5, the engine sees only the break ---------------------
    {
        Table t;  // P3 runs everything at rank 5: no strictly lower rank ever exists
        t.rows = {conv(1, config::kDefaultRank, 0.0), conv(2, config::kDefaultRank, 10.0),
                  conv(3, config::kDefaultRank, 20.0)};
        for (Row& r : t.rows) r.growing = r.blocked = true;
        for (int g : {1, 2, 3}) {
            auto in = t.input(g, true, 100.0);
            check(!sched::pick_victim(in).has_value(),
                  "at rank 5 nobody is displaced by rank (SCHED-9 has nothing to pick)");
        }
        auto in = t.input(1, true, 100.0);
        check(sched::deadlock_break(in).has_value(), "at rank 5 the engine sees only the break");
    }

    // ---- the termination property (ARCH 5.4 "why this terminates") ---------------------------
    // The simulations below drive the broker's loop around the library; the library decides who
    // pauses.  Every scenario must finish within the iteration bound, the breaks must fire in the
    // order the rules name, the paused ones must resume at the front of their rank (FIFO), and the
    // conversation that finishes while lone must fit the lone-conversation-valid plan (the pool).
    {
        // G=1, parallel=2, unforced: the pool fits one 100-cell claim but not two; both grow to
        // 80 each, both block, the break pauses the newest, the survivor finishes alone and fits.
        Sim s;
        s.pool = 150;
        s.active = {SimConv{1, 0.0, 100, 0, false, {0, 0}}, SimConv{2, 1.0, 100, 0, false, {0, 0}}};
        int iterations = 0;
        bool ok = true;
        while (!s.all_done() && iterations < 1000) {
            ok = s.step();
            ++iterations;
            if (!ok) break;
        }
        check(ok, "parallel=2 unforced: the loop never deadlocks");
        check(s.all_done(), "parallel=2 unforced: both conversations finish");
        check(s.breaks.size() == 1 && s.breaks[0] == 2, "parallel=2 unforced: one break, the newest pauses");
        check(s.resume_order.size() == 1 && s.resume_order[0] == 2, "the paused one resumes at the front of its rank");
        check(s.survivor_alone_id == 1 && s.lone_plan_fits,
              "parallel=2 unforced: the lone finisher fits the lone-conversation-valid plan");
    }
    {
        // G=1, parallel=2, FORCED shortfall: the configured 2 x 100 is short of the machine; the
        // FORCED guarantee is the largest it CAN guarantee - one 100-cell conversation.  The break
        // still leaves one grower that fits.
        Sim s;
        s.pool = 100;
        s.active = {SimConv{1, 0.0, 100, 0, false, {0, 0}}, SimConv{2, 1.0, 100, 0, false, {0, 0}}};
        int iterations = 0;
        bool ok = true;
        while (!s.all_done() && iterations < 1000) {
            ok = s.step();
            ++iterations;
            if (!ok) break;
        }
        check(ok, "parallel=2 FORCED: the loop never deadlocks");
        check(s.all_done(), "parallel=2 FORCED: both finish (the pinned test of SCHED-9a)");
        check(s.breaks.size() == 1 && s.breaks[0] == 2, "parallel=2 FORCED: one break, the newest pauses");
        check(s.resume_order.size() == 1 && s.resume_order[0] == 2,
              "parallel=2 FORCED: the paused one resumes at the front of its rank");
        check(s.survivor_alone_id == 1 && s.lone_plan_fits,
              "parallel=2 FORCED: the survivor fits the FORCED guarantee");
    }
    {
        // The repeated breaks: G=1, parallel=3, FORCED shortfall - the pool (100) cannot even hold
        // two claims, so the break fires twice (the newest, then the next newest) until the lone
        // survivor fits; the paused ones resume in admission order.
        Sim s;
        s.pool = 100;
        s.active = {SimConv{1, 0.0, 100, 0, false, {0, 0}}, SimConv{2, 1.0, 100, 0, false, {0, 0}},
                    SimConv{3, 2.0, 100, 0, false, {0, 0}}};
        int iterations = 0;
        bool ok = true;
        while (!s.all_done() && iterations < 1000) {
            ok = s.step();
            ++iterations;
            if (!ok) break;
        }
        check(ok, "parallel=3 FORCED: the loop never deadlocks");
        check(s.all_done(), "parallel=3 FORCED: all three finish");
        check(s.breaks.size() == 2 && s.breaks[0] == 3 && s.breaks[1] == 2,
              "parallel=3 FORCED: the breaks repeat, newest first");
        check(s.resume_order.size() == 2 && s.resume_order[0] == 2 && s.resume_order[1] == 3,
              "the paused ones resume in order (front of the rank, FIFO within it)");
        check(s.survivor_alone_id == 1 && s.lone_plan_fits,
              "parallel=3 FORCED: the lone survivor fits the lone-conversation-valid plan");
    }
    {
        // The repeated breaks, once more: G=1, parallel=4, FORCED shortfall - three breaks (4, 3,
        // 2), the survivor (1) finishes alone inside the guarantee.
        Sim s;
        s.pool = 100;
        s.active = {SimConv{1, 0.0, 100, 0, false, {0, 0}}, SimConv{2, 1.0, 100, 0, false, {0, 0}},
                    SimConv{3, 2.0, 100, 0, false, {0, 0}}, SimConv{4, 3.0, 100, 0, false, {0, 0}}};
        int iterations = 0;
        bool ok = true;
        while (!s.all_done() && iterations < 1000) {
            ok = s.step();
            ++iterations;
            if (!ok) break;
        }
        check(ok, "parallel=4 FORCED: the loop never deadlocks");
        check(s.all_done(), "parallel=4 FORCED: all four finish");
        check(s.breaks.size() == 3 && s.breaks[0] == 4 && s.breaks[1] == 3 && s.breaks[2] == 2,
              "parallel=4 FORCED: three breaks, newest first");
        check(s.resume_order.size() == 3 && s.resume_order[0] == 2 && s.resume_order[1] == 3 &&
                  s.resume_order[2] == 4,
              "parallel=4 FORCED: the resume order is the admission order");
        check(s.survivor_alone_id == 1 && s.lone_plan_fits,
              "parallel=4 FORCED: the lone survivor fits the lone-conversation-valid plan");
    }

    std::printf("displace_test: %d checks passed\n", checks);
    return 0;
}