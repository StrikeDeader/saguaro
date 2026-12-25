// @rule SCHED-1
// @rule SCHED-2
// @rule SCHED-3
// @rule SCHED-4
// @rule SCHED-5
// @rule SCHED-6
// @rule SCHED-8
// @rule SCHED-11
// runtime/sched/tests/scheduler_test.cpp - the CPU test for runtime/sched/include/saguaro/sched/
// scheduler.hpp (SPEC SCHED-1..6, SCHED-8, SCHED-11; LIFE-5; ARCH 2.2, 2.5, 7; D-004, D-018, D-032;
// Ken 12-10's "one decode step for one chat and for many: no solo path").  CPU only, no GPU, no CUDA,
// no engine: every rule the plan names is a test on a SIMULATED CLOCK - decide() reads no clock of its
// own (Conditions::now is the caller's), so each test drives `now` by hand and checks the decision:
//   - no row starves (admission aging lifts a waiting row; the read-starvation guard lifts a read);
//   - a short request is not held behind a long read (the shorter-first read slice);
//   - a long read keeps moving beside decoding (every step carries its chunk while it reads);
//   - a stop is honoured by the next step (the cancelled row is out of the next decision);
//   - same input, same decision (decide() is pure: called twice, identical).
// Plus the pieces the rules stand on: the effective rank's arithmetic (D-018), the admission order
// (ARCH 7), rank 0's idle-only rule (D-004, SCHED-8), the free-row wait (SCHED-3), the draft budget's
// split (SCHED-6, ARCH 7), the lone row's full speed (SCHED-2), and the Broker's "no" as a counted
// wait (SCHED-11).  The cost models below use binary-exact seconds (1/64, 1/128, 1/256, 1/1024 ...)
// so every budget and split they produce is exact.
#include "saguaro/sched/scheduler.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <span>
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

// ---- helpers --------------------------------------------------------------------------------------

sched::SchedRow row(int id, sched::RowState st, int64_t remaining = 0, int rank = config::kDefaultRank,
                    double waiting_since = 0.0, int draft_want = 0, bool mem_ok = true, bool cancel = false) {
    sched::SchedRow r;
    r.id = id;
    r.state = st;
    r.remaining = remaining;
    r.base_rank = rank;
    r.waiting_since = waiting_since;
    r.draft_want = draft_want;
    r.mem_ok = mem_ok;
    r.cancel = cancel;
    return r;
}

// The fixture: the rows and the Conditions whose span points INTO the fixture's own vector (a vector's
// move steals its buffer, so the span stays valid however the fixture is returned).  `conds({...}, ...)`
// at a call site keeps the fixture alive in a local, so the span outlives every decide() on it.
struct Fix {
    std::vector<sched::SchedRow> rows;
    sched::Conditions c;
    operator const sched::Conditions&() const { return c; }
};

Fix conds(std::vector<sched::SchedRow> rows, int free_rows = 1, double now = 0.0, sched::CostModel cost = {}) {
    Fix f;
    f.rows = std::move(rows);
    f.c.rows = std::span<const sched::SchedRow>(f.rows);
    f.c.free_rows = free_rows;
    f.c.now = now;
    f.c.cost = cost;
    return f;
}

bool has_wait(const sched::StepPlan& p, int id, sched::Wait::Why why) {
    for (const sched::Wait& w : p.waits)
        if (w.id == id && w.why == why) return true;
    return false;
}

bool in_list(const std::vector<int>& v, int id) {
    for (int x : v)
        if (x == id) return true;
    return false;
}

int draft_width_of(const sched::StepPlan& p, int id) {
    for (size_t i = 0; i < p.decode.size(); ++i)
        if (p.decode[i] == id) return p.draft_width[i];
    return -1;
}

int chunk_of(const sched::StepPlan& p, int id) {
    for (const sched::ReadSlice& s : p.reads)
        if (s.row == id) return (int) s.chunk;
    return -1;
}

bool same_plan(const sched::StepPlan& a, const sched::StepPlan& b) {
    if (a.admit != b.admit || a.decode != b.decode || a.draft_width != b.draft_width ||
        a.cancelled != b.cancelled || a.waits.size() != b.waits.size() || a.reads.size() != b.reads.size())
        return false;
    for (size_t i = 0; i < a.reads.size(); ++i)
        if (a.reads[i].row != b.reads[i].row || a.reads[i].chunk != b.reads[i].chunk) return false;
    for (size_t i = 0; i < a.waits.size(); ++i)
        if (a.waits[i].id != b.waits[i].id || a.waits[i].why != b.waits[i].why) return false;
    return true;
}

// The cost model the split tests share (all binary-exact): R rows cost 1/128 + (R-1)/256; the budget
// is (step_budget_s - that) / draft_token_s.  With the fields below: R=2 -> fixed 3/256, budget
// (1/64 - 3/256) / (1/1024) = 4 exactly; R=3 -> fixed 1/512 + 2/1024 = 1/256, budget
// (1/128 - 1/256) / (1/1024) = 4 exactly.
sched::CostModel split_cost(int rows) {
    sched::CostModel cost;
    cost.max_draft = 4;
    if (rows == 2) {
        cost.step_budget_s = 0.015625;      // 1/64
        cost.step_base_s = 0.0078125;       // 1/128
        cost.step_per_row_s = 0.00390625;   // 1/256
    } else {
        cost.step_budget_s = 0.0078125;     // 1/128
        cost.step_base_s = 0.001953125;     // 1/512
        cost.step_per_row_s = 0.0009765625; // 1/1024
    }
    cost.draft_token_s = 0.0009765625;      // 1/1024
    return cost;
}

// ---- the effective rank's arithmetic (D-018; ARCH 7) ------------------------------------------------

void effective_rank_rule() {
    const sched::RankPolicy p;   // the compiled table's defaults: 60 s a step, +3 cap, 9 cap
    check(sched::detail::effective_rank(5, 0.0, 0.0, p) == 5, "fresh rank 5 is 5");
    check(sched::detail::effective_rank(5, 0.0, 59.9, p) == 5, "under a step: still 5");
    check(sched::detail::effective_rank(5, 0.0, 60.0, p) == 6, "one step: 6");
    check(sched::detail::effective_rank(5, 0.0, 180.0, p) == 8, "three steps: 8");
    check(sched::detail::effective_rank(5, 0.0, 240.0, p) == 8, "the +3 cap holds at 8");
    check(sched::detail::effective_rank(5, 0.0, 10000.0, p) == 8, "and stays at 8");
    check(sched::detail::effective_rank(7, 0.0, 10000.0, p) == 9, "rank 7 lifts to the 9 cap");
    check(sched::detail::effective_rank(8, 0.0, 10000.0, p) == 9, "rank 8 caps at 9");
    check(sched::detail::effective_rank(0, 0.0, 10000.0, p) == 0, "rank 0 never ages (D-018)");
    check(sched::detail::effective_rank(2, 100.0, 50.0, p) == 2, "a clock that went backwards lifts nothing");
}

// ---- admission: the order, the free rows, rank 0's idle rule ---------------------------------------

void admission_rule() {
    // highest effective rank first (ARCH 7): a rank-8 row beats a rank-5 one whatever the arrival order
    {
        auto c = conds({row(0, sched::RowState::queued, 10, 5), row(1, sched::RowState::queued, 10, 8)}, 1);
        auto p = sched::decide(c);
        check(p.admit == std::vector<int>{1}, "the higher rank is admitted first");
        check(has_wait(p, 0, sched::Wait::Why::no_row), "the lower rank waits for a row (SCHED-3)");
    }
    // FIFO inside a rank: equal effective rank, arrival order; ties to the lower id
    {
        auto c = conds({row(2, sched::RowState::queued, 10, 5, 10.0), row(0, sched::RowState::queued, 10, 5, 0.0),
                        row(1, sched::RowState::queued, 10, 5, 0.0)},
                       2);
        auto p = sched::decide(c);
        check(p.admit == std::vector<int>{0, 1}, "FIFO inside a rank, ties to the lower id");
        check(has_wait(p, 2, sched::Wait::Why::no_row), "the later one waits");
    }
    // the aging crosses ranks (SCHED-5): a rank-2 row waited 240 s is at effective 5 - the fresh
    // rank-5 row's - and the tie-break is the arrival order: the long waiter goes first
    {
        auto c = conds({row(0, sched::RowState::queued, 10, 2, 0.0), row(1, sched::RowState::queued, 10, 5, 240.0)},
                       1, 240.0);
        auto p = sched::decide(c);
        check(p.admit == std::vector<int>{0}, "the aged rank-2 row overtakes the fresh rank-5 row");
    }
    // rank 0 is idle time only (D-004, SCHED-8): alone it is admitted; under contention it waits "idle"
    {
        auto c = conds({row(0, sched::RowState::queued, 10, 0)}, 1);
        auto p = sched::decide(c);
        check(p.admit == std::vector<int>{0}, "rank 0 alone is admitted (idle time)");
    }
    {
        auto c = conds({row(0, sched::RowState::queued, 10, 0), row(1, sched::RowState::decoding)}, 1);
        auto p = sched::decide(c);
        check(p.admit.empty(), "rank 0 under a decoding row is not admitted");
        check(has_wait(p, 0, sched::Wait::Why::idle), "and waits, saying idle (SCHED-11)");
        check(!has_wait(p, 0, sched::Wait::Why::no_row), "its reason is idle, not the row's");
    }
    {
        auto c = conds({row(0, sched::RowState::queued, 10, 0), row(1, sched::RowState::queued, 10, 5)}, 1);
        auto p = sched::decide(c);
        check(p.admit == std::vector<int>{1}, "the rank-5 row takes the free row");
        check(has_wait(p, 0, sched::Wait::Why::idle), "rank 0 waits for idle time");
    }
    // two rank-0 rows and one free row: the loser is told "row", not "idle" - it waited for a row that
    // went to another rank-0 row (anything_else is false: only rank-0 rows are queued), and while the box
    // stays idle it is admitted at the next step (D-004's idle-only rule is about contention, not this)
    {
        auto c = conds({row(0, sched::RowState::queued, 10, 0), row(1, sched::RowState::queued, 10, 0)}, 1);
        auto p = sched::decide(c);
        check(p.admit == std::vector<int>{0}, "the first rank-0 row takes the free row");
        check(has_wait(p, 1, sched::Wait::Why::no_row),
              "the second rank-0 row is told row (it waited for a row, not idle time)");
    }
    // a cancelled queued row is never admitted and never told (it is finished, not waited on)
    {
        auto c = conds({row(0, sched::RowState::queued, 10, 5, 0.0, 0, true, true)}, 1);
        auto p = sched::decide(c);
        check(p.admit.empty() && p.waits.empty() && p.cancelled == std::vector<int>{0},
              "a cancelled queued row is out of admission and out of the waits");
    }
}

// ---- no row starves (SCHED-5's aging; the read guard below) ------------------------------------------

void no_starvation() {
    // One free row; a rank-3 request waits while rank-5 requests arrive every 10 s.  Its effective rank
    // lifts +1 per 60 s (cap +3, D-018): at 120 s it is at 5 - the fresh rank-5 rows' - and the FIFO
    // tie-break is the arrival order, so it (the oldest waiter) goes first.  It is admitted at 120 s; it
    // was not admitted before.  (QFN's FIFO with no aging would never lift it; the +3 cap is D-018's
    // precedence bound - a rank-1 row stays below a rank-5 stream by design, and the read side has its
    // own guard below.)
    std::vector<sched::SchedRow> rows;
    rows.push_back(row(0, sched::RowState::queued, 10, 3, 0.0));   // the long waiter
    rows.push_back(row(1, sched::RowState::queued, 10, 5, 0.0));   // the stream's first
    int admitted_at = -1;
    for (double t = 0; t <= 300.0 && admitted_at < 0; t += 10.0) {
        if (t > 0.0) rows.push_back(row((int) (100 + t / 10.0), sched::RowState::queued, 10, 5, t));
        auto c = conds(rows, 1, t);
        auto p = sched::decide(c);
        if (in_list(p.admit, 0)) admitted_at = (int) t;
        // the admitted rows leave the queue; the waiter stays until it is admitted
        rows.erase(std::remove_if(rows.begin(), rows.end(),
                                  [&](const sched::SchedRow& r) { return in_list(p.admit, r.id); }),
                   rows.end());
    }
    check(admitted_at == 120, "the rank-3 waiter is admitted when its aging ties the stream and FIFO lifts it (120 s)");
}

// ---- the read slices: short before long, the long read keeps moving, the guard lifts a starved read --

void read_slice_rules() {
    // a short request is not held behind a long read: same rank, one slot - the shorter goes first
    {
        auto c = conds({row(0, sched::RowState::reading, 1000, 5, 0.0), row(1, sched::RowState::reading, 100, 5, 0.0)},
                       0, 0.5, {.chunk = 10, .read_slots = 1});
        auto p = sched::decide(c);
        check(p.reads.size() == 1 && p.reads[0].row == 1 && p.reads[0].chunk == 10,
              "the short read rides the slot, not the long one");
    }
    // with two slots both ride, the short one first
    {
        auto c = conds({row(0, sched::RowState::reading, 1000, 5, 0.0), row(1, sched::RowState::reading, 100, 5, 0.0)},
                       0, 0.5, {.chunk = 10, .read_slots = 2});
        auto p = sched::decide(c);
        check(p.reads.size() == 2 && p.reads[0].row == 1 && p.reads[1].row == 0,
              "both reads ride, the short one first");
    }
    // a long read keeps moving beside decoding: every step, its chunk is there while it reads
    {
        sched::CostModel cost;
        cost.chunk = 16;
        cost.read_slots = 1;
        int64_t pos = 0;
        for (int i = 0; i < 50; ++i) {
            auto rows = std::vector<sched::SchedRow>{
                row(0, sched::RowState::decoding),                              // the decode beside it
                row(1, sched::RowState::reading, 1000 - pos, 5, 0.0)};          // the long read
            auto c = conds(rows, 0, (double) i, cost);
            auto p = sched::decide(c);
            check(in_list(p.decode, 0), "the decoding row decodes every step");
            check(chunk_of(p, 1) == 16, "the long read's chunk rides every step (LIFE-5)");
            pos += 16;
        }
        check(pos == 800, "the read moved the whole way beside the decode");
    }
    // the starvation guard: a read not fed for read_starve_s goes first whatever its rank (QFN's
    // SAGUARO_READ_YIELD_STARVE_S rule, generate.cpp:20820-20823)
    {
        sched::CostModel cost;
        cost.chunk = 10;
        cost.read_slots = 1;
        cost.read_starve_s = 20.0;
        auto rows = std::vector<sched::SchedRow>{
            row(0, sched::RowState::reading, 500, 5, 0.0),    // fed 1 s ago: not starved
            row(1, sched::RowState::reading, 500, 9, 0.95)};  // the fresh high rank
        auto p = sched::decide(conds(rows, 0, 1.0, cost));
        check(p.reads.size() == 1 && p.reads[0].row == 1, "the fresh rank-9 read goes first while nobody starves");
        // the boundary just below the window: row 0 has waited 19.9 s (< 20), row 1 18.95 s - neither is
        // starved, so the fresh high rank still goes first
        auto p19 = sched::decide(conds(rows, 0, 19.9, cost));
        check(p19.reads.size() == 1 && p19.reads[0].row == 1, "just below read_starve_s nobody is starved: rank decides");
        // starved beats fresh, isolated: at 20.5 s row 0 has waited 20.5 s (>= 20, starved) and row 1
        // 19.55 s (< 20, fresh) - the guard lifts row 0 over the fresh rank-9
        auto p2 = sched::decide(conds(rows, 0, 20.5, cost));
        check(p2.reads.size() == 1 && p2.reads[0].row == 0, "at 20 s unfed the starved read goes first, rank aside");
    }
    // a chunk never runs past the row's remaining
    {
        auto c = conds({row(0, sched::RowState::reading, 4, 5, 0.0)}, 0, 0.0, {.chunk = 10, .read_slots = 1});
        auto p = sched::decide(c);
        check(p.reads.size() == 1 && p.reads[0].chunk == 4, "the chunk is clamped to the remaining");
    }
    // a dead read candidate (nothing left to read) consumes no slot: it sorts first (shorter remaining),
    // so before the fix one dead row blocked the only slot and every live read behind it
    {
        auto c = conds({row(0, sched::RowState::reading, 0, 5, 0.0), row(1, sched::RowState::reading, 100, 5, 0.0)},
                       0, 0.0, {.chunk = 10, .read_slots = 1});
        auto p = sched::decide(c);
        check(p.reads.size() == 1 && p.reads[0].row == 1 && p.reads[0].chunk == 10,
              "the dead read takes no slot: the live read rides it");
    }
    // a row the Broker refused rides no chunk and waits, saying memory (SCHED-11)
    {
        auto c = conds({row(0, sched::RowState::reading, 100, 5, 0.0, 0, false)}, 0, 0.0,
                       {.chunk = 10, .read_slots = 1});
        auto p = sched::decide(c);
        check(p.reads.empty() && has_wait(p, 0, sched::Wait::Why::memory), "a refused read waits, saying memory");
    }
}

// ---- a stop is honoured by the next step ---------------------------------------------------------------

void stop_rule() {
    // the row decoded this step; the stop arrives; the NEXT decision has it out - and it is in `cancelled`
    auto rows = std::vector<sched::SchedRow>{row(0, sched::RowState::decoding), row(1, sched::RowState::decoding)};
    auto p1 = sched::decide(conds(rows, 0));
    check(in_list(p1.decode, 0) && in_list(p1.decode, 1), "both rows decode before the stop");
    rows[0].cancel = true;
    auto p2 = sched::decide(conds(rows, 0));
    check(!in_list(p2.decode, 0), "the stopped row is out of the next step's decode");
    check(in_list(p2.decode, 1), "the other row goes on");
    check(p2.cancelled == std::vector<int>{0}, "the stop is reported for the caller to finish");
    // a stopped reading row rides no chunk; a stopped decoding row is not decoded; a stopped queued row
    // is not admitted (all in the same decision)
    auto rows2 = std::vector<sched::SchedRow>{row(0, sched::RowState::reading, 100, 5, 0.0, 0, true, true),
                                              row(1, sched::RowState::decoding, 0, 5, 0.0, 0, true, true),
                                              row(2, sched::RowState::queued, 10, 5, 0.0, 0, true, true)};
    auto p3 = sched::decide(conds(rows2, 1, 0.0, {.chunk = 10}));
    check(p3.cancelled == std::vector<int>{0, 1, 2} && p3.decode.empty() && p3.reads.empty() && p3.admit.empty(),
          "reading, decoding and queued rows all honour the stop in the next decision");
}

// ---- same input, same decision ---------------------------------------------------------------------------

void determinism_rule() {
    auto rows = std::vector<sched::SchedRow>{
        row(0, sched::RowState::queued, 100, 5, 0.0),
        row(1, sched::RowState::queued, 10, 2, 0.0),
        row(2, sched::RowState::reading, 200, 8, 0.0),
        row(3, sched::RowState::reading, 50, 5, 0.0),
        row(4, sched::RowState::decoding, 0, 5, 0.0, 3),
        row(5, sched::RowState::decoding, 0, 7, 0.0, 3),
        row(6, sched::RowState::decoding, 0, 0, 0.0, 3)};
    sched::CostModel cost = split_cost(2);
    cost.chunk = 16;
    cost.read_slots = 1;
    auto c = conds(rows, 1, 10.0, cost);
    auto a = sched::decide(c);
    auto b = sched::decide(c);
    check(same_plan(a, b), "same input, same decision (decide() is pure)");
    // and a copy of the input gives the same decision again
    auto c2 = conds(rows, 1, 10.0, cost);
    check(same_plan(a, sched::decide(c2)), "a copied input gives the same decision");
}

// ---- the shares: the lone row's full speed; the split under contention -------------------------------------

void share_rule() {
    // SCHED-2: a lone row gets its full width - whatever the budget says, whatever happened before
    // (decide() is stateless, so "before" cannot reach it: the same lone row after a contended call
    // decides the same)
    {
        sched::CostModel tight;
        tight.max_draft = 4;
        tight.step_budget_s = 0.00005;    // below half a draft token's cost: the budget allows none
        tight.draft_token_s = 0.0001;
        auto solo = std::vector<sched::SchedRow>{row(0, sched::RowState::decoding, 0, 5, 0.0, 4)};
        auto p_solo = sched::decide(conds(solo, 0, 0.0, tight));
        check(p_solo.decode == std::vector<int>{0} && p_solo.draft_width == std::vector<int>{4},
              "the lone row drafts its full want whatever the budget (SCHED-2)");
        auto contended = std::vector<sched::SchedRow>{row(0, sched::RowState::decoding, 0, 5, 0.0, 4),
                                                      row(1, sched::RowState::decoding, 0, 5, 0.0, 4)};
        auto p_cont = sched::decide(conds(contended, 0, 0.0, tight));
        check(p_cont.draft_width == std::vector<int>{0, 0}, "under a too-tight budget the contended rows get none");
        auto p_solo2 = sched::decide(conds(solo, 0, 0.0, tight));
        check(same_plan(p_solo, p_solo2), "the lone row's decision is untouched by what happened before");
    }
    // the split (SCHED-6; ARCH 7): the budget the cost model allows, by w(base) x want.  Ranks 5 and 7
    // (weights 1 and 2), want 3 each, the budget 4 tokens: exact shares 1.33 and 2.67 -> floors 1 and
    // 2, the remainder to the larger fraction (rank 7) -> 1 and 3.
    {
        auto rows = std::vector<sched::SchedRow>{row(0, sched::RowState::decoding, 0, 5, 0.0, 3),
                                                 row(1, sched::RowState::decoding, 0, 7, 0.0, 3)};
        auto p = sched::decide(conds(rows, 0, 0.0, split_cost(2)));
        check(p.draft_width == std::vector<int>{1, 3}, "the budget splits by w(base) x want (1 and 3 of 4)");
        check(p.draft_width[0] + p.draft_width[1] == 4, "the split sums to the budget");
    }
    // the largest remainder and its tie: three equal-rank rows, want 1, 1, 3; the budget 4's exact
    // shares are 0.8, 0.8, 2.4 -> floors 0, 0, 2, the remainder to the two equal .8 fractions - the
    // tie goes to the lower ids -> 1, 1, 2.
    {
        auto rows = std::vector<sched::SchedRow>{row(0, sched::RowState::decoding, 0, 5, 0.0, 1),
                                                 row(1, sched::RowState::decoding, 0, 5, 0.0, 1),
                                                 row(2, sched::RowState::decoding, 0, 5, 0.0, 3)};
        auto p = sched::decide(conds(rows, 0, 0.0, split_cost(3)));
        check(p.draft_width == std::vector<int>{1, 1, 2}, "the remainder takes the largest fractions, ties to the lower id");
        check(p.draft_width[0] + p.draft_width[1] + p.draft_width[2] == 4, "the split sums to the budget");
    }
    // no budget (step_budget_s <= 0): nobody is capped
    {
        sched::CostModel cost;
        cost.max_draft = 4;
        auto rows = std::vector<sched::SchedRow>{row(0, sched::RowState::decoding, 0, 5, 0.0, 4),
                                                 row(1, sched::RowState::decoding, 0, 5, 0.0, 4)};
        auto p = sched::decide(conds(rows, 0, 0.0, cost));
        check(p.draft_width == std::vector<int>{4, 4}, "with no budget every row drafts its want");
    }
    // a rank-0 row under contention gets no drafts (D-004; kRankWeight's "rank 0 unused"): its score is
    // zero, so the whole budget goes to the rank-5 row
    {
        auto rows = std::vector<sched::SchedRow>{row(0, sched::RowState::decoding, 0, 5, 0.0, 4),
                                                 row(1, sched::RowState::decoding, 0, 0, 0.0, 4)};
        auto p = sched::decide(conds(rows, 0, 0.0, split_cost(2)));
        check(draft_width_of(p, 1) == 0, "the rank-0 row drafts none under contention");
        check(draft_width_of(p, 0) == 4, "the rank-5 row takes the whole budget (its score is the only one)");
    }
    // ...and not even the remainder: the fixture above leaves left = 0 (the rank-5 row's want IS the
    // budget), so this one - the rank-5 row's want (3) BELOW the budget (4) - is the path the rule above
    // names: the leftover must not reach the rank-0 row (D-004)
    {
        auto rows = std::vector<sched::SchedRow>{row(0, sched::RowState::decoding, 0, 5, 0.0, 3),
                                                 row(1, sched::RowState::decoding, 0, 0, 0.0, 3)};
        auto p = sched::decide(conds(rows, 0, 0.0, split_cost(2)));
        check(draft_width_of(p, 0) == 3, "the rank-5 row drafts its want");
        check(draft_width_of(p, 1) == 0, "the rank-0 row drafts no remainder under contention");
    }
    // every decoding row rank 0: the step is idle time for all of them (D-004's "rank 0 = idle time
    // only") - not contention - and no weight can split the budget, so it goes down the decode list in
    // the input's order (these two rows are in id order, so that is the lowest ids here too)
    {
        auto rows = std::vector<sched::SchedRow>{row(0, sched::RowState::decoding, 0, 0, 0.0, 3),
                                                 row(1, sched::RowState::decoding, 0, 0, 0.0, 3)};
        auto p = sched::decide(conds(rows, 0, 0.0, split_cost(2)));
        check(p.draft_width == std::vector<int>{3, 1}, "rank-0 rows draft among themselves (idle time), the input's order first");
    }
    // contention with every want on a rank-0 row (the positive-rank row wants no draft): the rank-0 rows
    // still get none - D-004's rule stated once - the budget goes unused
    {
        auto rows = std::vector<sched::SchedRow>{row(0, sched::RowState::decoding, 0, 5, 0.0, 0),
                                                 row(1, sched::RowState::decoding, 0, 0, 0.0, 4),
                                                 row(2, sched::RowState::decoding, 0, 0, 0.0, 4)};
        auto p = sched::decide(conds(rows, 0, 0.0, split_cost(3)));
        check(p.draft_width == std::vector<int>{0, 0, 0}, "while a positive-rank row decodes, rank 0 drafts nothing");
    }
}

// ---- the decode step: one step for one chat and for many (Ken 12-10) ----------------------------------------

void one_step_rule() {
    // one chat: the step is the same call - one row, its width, its reads beside
    {
        auto c = conds({row(0, sched::RowState::decoding), row(1, sched::RowState::reading, 100, 5, 0.0)},
                       0, 0.0, {.chunk = 10});
        auto p = sched::decide(c);
        check(p.decode == std::vector<int>{0} && p.reads.size() == 1,
              "one chat decodes in the same call, its read beside");
    }
    // many chats: every live decoding row is in the ONE step, in the input's order
    {
        auto rows = std::vector<sched::SchedRow>{row(2, sched::RowState::decoding), row(0, sched::RowState::decoding),
                                                 row(1, sched::RowState::decoding)};
        auto p = sched::decide(conds(rows, 0));
        check(p.decode == std::vector<int>{2, 0, 1}, "every decoding row rides the one step");
    }
    // a row the Broker refused does not decode and waits, saying memory (SCHED-11; ARCH 2.2's grow wait)
    {
        auto rows = std::vector<sched::SchedRow>{row(0, sched::RowState::decoding, 0, 5, 0.0, 0, true),
                                                 row(1, sched::RowState::decoding, 0, 5, 0.0, 0, false)};
        auto p = sched::decide(conds(rows, 0));
        check(p.decode == std::vector<int>{0} && has_wait(p, 1, sched::Wait::Why::memory),
              "the refused row waits, saying memory; the other decodes");
    }
    // admission and its read start in the same decision (host_loop's admit-then-read turn)
    {
        auto c = conds({row(0, sched::RowState::queued, 50, 5, 0.0)}, 1, 0.0, {.chunk = 10});
        auto p = sched::decide(c);
        check(p.admit == std::vector<int>{0}, "the queued row is admitted into the free row");
        check(p.reads.size() == 1 && p.reads[0].row == 0 && p.reads[0].chunk == 10, "and its read starts the same step");
    }
    // the waits cover the queue's rest, once each, in the input's order (SCHED-11)
    {
        auto rows = std::vector<sched::SchedRow>{row(0, sched::RowState::queued, 10, 5, 0.0),
                                                 row(1, sched::RowState::queued, 10, 5, 1.0),
                                                 row(2, sched::RowState::queued, 10, 5, 2.0)};
        auto p = sched::decide(conds(rows, 1, 0.0));
        check(p.admit == std::vector<int>{0} && p.waits.size() == 2, "one admits, two are told");
        check(has_wait(p, 1, sched::Wait::Why::no_row) && has_wait(p, 2, sched::Wait::Why::no_row),
              "both waited ones say row");
    }
}

}  // namespace

int main() {
    effective_rank_rule();
    admission_rule();
    no_starvation();
    read_slice_rules();
    stop_rule();
    determinism_rule();
    share_rule();
    one_step_rule();
    std::fprintf(stderr, "scheduler_test: OK (%d checks)\n", checks);
    return 0;
}
