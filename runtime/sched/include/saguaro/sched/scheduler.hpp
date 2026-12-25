// runtime/sched/include/saguaro/sched/scheduler.hpp - sched::Scheduler: ONE decision per step for every model
// (ref/ARCH-saguaro.md 2.2, 7; SCHED-1/2/3/4/5/6/8/11; D-004, D-018, D-032).  Pure host logic, header-only,
// CPU-only, no engine, no GPU, no clock of its own - the caller's clock goes in (Conditions::now), so a CPU
// test drives the same decisions the live loop makes.
//
// The plan's shape (PLAN-rt-scheduler.md step 2): IN - the rows (state, position, remaining, priority, waiting
// since), the costs measured so far, the memory answers from the Broker; OUT - the next step (which rows decode,
// which chunk of which read rides beside, what waits and why).  One decode step for one chat and for many: no
// solo path (Ken 12-10) - decide() is ONE pure function over the rows, and a lone chat gets its full speed
// whatever happened before, because the function holds no state between calls (the row IS the state, ARCH 5.5).
//
// What is deliberately NOT here (reused, not rewritten - runtime/sched already holds them):
//   - displacement and the equal-rank break: sched/displace.hpp's pick_victim / deadlock_break decide WHO
//     pauses when the give-way table runs out; the Broker's answer arrives here as the row's `mem_ok` and the
//     Scheduler only turns a "no" into a counted wait (SCHED-11's reason "memory").
//   - the admission's aging constants and the share weights: include/saguaro/config/tuning_table_generated.hpp
//     (kAgeStepS / kAgeCap / kRankCap / kRankWeight / kDefaultRank, D-018), read by id, never retyped.
//   - the sampler, the drafts, the store: the caller's (host_loop.cpp's decode_all is the shape they ride in).
//
// The rules, each with the SPEC/ARCH/decision it comes from (each has a test on a simulated clock,
// runtime/sched/tests/scheduler_test.cpp):
//   - admission: highest EFFECTIVE rank first, FIFO inside a rank (ARCH 7, SCHED-4/5); the effective rank is
//     min(rank_cap, base + age_cap, base + floor(wait / age_step_s)) and rank 0 never ages (D-018).  A request
//     needs a free row (SCHED-3); the rest wait and are told why (SCHED-11: reason "row").
//   - rank 0 is idle time only (D-004, SCHED-8): a rank-0 request is admitted only while nothing else is
//     queued and nothing decodes; under contention it waits (reason "idle").  SCHED-8's full text is not in
//     this tree (SPEC-saguaro.md is absent), so this is the reading D-004's "rank 0 = idle time only" states.
//   - shares (SCHED-6), only under contention: the draft-token budget is what the cost model allows (the step's
//     budget less the rows' measured cost, over the measured per-draft-token cost), split over the rows by
//     w(base rank) times their controller-proposed width (ARCH 7; D-018's w(r) = 2^((r-5)/2), the compiled
//     kRankWeight).  A lone row gets its full width (SCHED-2) - and no split exists to apply whatever happened
//     before, because decide() is stateless.  A rank-0 row under contention gets no drafts (its weight is
//     unused, kRankWeight's own comment).
//   - read slices: ARCH 7's "read slices go to higher ranks first; a lower-rank read yields at its chunk or
//     layer boundary (LIFE-5)" - one chunk per reading row per step, at most cost.read_slots of them ride
//     beside the decode step (ARCH 2.5: a read task is at most one layer's rows, so decode waits at most one
//     read task); the order is: a read not fed for cost.read_starve_s seconds goes first (QFN's
//     SAGUARO_READ_YIELD_STARVE_S rule, generate.cpp:20820-20823 - the starvation guard, so no row starves),
//     then the higher effective rank, then the shorter remaining first (QFN's shorter-first cut,
//     adm_find_short, generate.cpp:21345-21357 generalized: a short request is not held behind a long read);
//     ties go to the lower id, so the pick is deterministic.
//   - a stop is honoured by the NEXT decision: a row whose `cancel` is set is out of the next step's decode and
//     read lists (it lands in StepPlan::cancelled; the caller finishes it - host_loop.cpp's shape), and it is
//     never admitted.
//   - same input, same decision: decide() reads no clock, no global, no state; every tie has a fixed key.
#pragma once

#include "saguaro/config/tuning_table_generated.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace saguaro::sched {

// The row's place in the loop (host_loop.hpp's Phase, extended with the queue's wait).
enum class RowState : uint8_t {
    queued,    // waiting for a row (SCHED-3): waiting_since is its arrival
    reading,   // its prompt is being read in chunks: waiting_since is the last time it was given a chunk
    decoding,  // its reply is being generated
};

// One row as the Scheduler sees it - the plan's input list: state, position, remaining, priority (the BASE
// rank; the effective rank is computed from it and the clock, D-032), waiting since.
struct SchedRow {
    int id = -1;                  // the row's handle (the wire's slot)
    RowState state = RowState::queued;
    int64_t pos = 0;              // tokens fed so far (the read's position; the decode's position)
    int64_t remaining = 0;        // prompt tokens left to read (a queued row: its whole prompt; decoding: 0)
    int base_rank = config::kDefaultRank;
    double waiting_since = 0.0;   // seconds, the caller's clock: queued -> arrival; reading -> last chunk given
    int64_t max_new = 0;          // the reply's cap (the caller ends the row at it; the Scheduler does not)
    int64_t produced = 0;         // tokens out so far
    bool cancel = false;          // a stop came in (BSTOP): honoured by the next decide(), never re-admitted
    int draft_want = 0;           // the controller-proposed draft width (spec::Controller::width, ARCH 8)
    bool mem_ok = true;           // the Broker's answer for this row's next chunk/step (false: it waits, SCHED-11)
};

// ARCH 7's RankPolicy - the compiled tuning table's shape (D-018: "Weights and aging live in the compiled
// tuning table, not a user setting").  The defaults ARE the table; a test may pass its own.
struct RankPolicy {
    double weight[config::kRankCount] = {};   // w(r) = 2^((r-5)/2); rank 0 unused (idle only)
    double age_step_s = config::kAgeStepS;
    int age_cap = config::kAgeCap;
    int rank_cap = config::kRankCap;
    double idle_grace_s = 0.0;   // reserved: SCHED-8's full text is not in this tree; the idle rule above is
                                 // D-004's "rank 0 = idle time only" and reads no grace
    RankPolicy() {
        for (int i = 0; i < config::kRankCount; ++i) weight[i] = config::kRankWeight[i];
    }
};

// The costs measured so far (the plan's input): the loop's own measurements of the steps and reads it has
// run, which is what "the draft-token budget per step is what the cost model allows" (ARCH 7) is computed
// from.  Zero / negative fields switch their term off (the budget: no cap on drafts).
struct CostModel {
    double step_budget_s = 0.0;   // the step's wall budget (PERF-3/PERF-9's scale); <= 0: no budget
    double step_base_s = 0.0;     // measured: the step's time at one row, width 1
    double step_per_row_s = 0.0;  // measured: the marginal time per further decoding row
    double draft_token_s = 0.0;   // measured: the marginal time per draft token over the step
    int chunk = 512;              // prompt tokens a read chunk (host_loop's HostConfig.chunk)
    int max_draft = 0;            // the drafter's cap (host_loop's HostConfig.max_draft)
    int read_slots = 1;           // read chunks that ride beside one decode step (ARCH 2.5: one read task)
    double read_starve_s = 20.0;  // a read not fed this long goes first (QFN SAGUARO_READ_YIELD_STARVE_S)
};

// The step's inputs (ARCH 7's Conditions, in the plan's words).
struct Conditions {
    std::span<const SchedRow> rows;
    int free_rows = 0;            // rows the caller can bind right now (SCHED-3)
    double now = 0.0;             // seconds; the caller's clock, so a CPU test can drive it
    CostModel cost;
    RankPolicy ranks;
};

// What waits and why - the heartbeat's reason (SCHED-11: queued{pos, reason}).
struct Wait {
    int id = -1;
    enum class Why : uint8_t {
        no_row,   // no free row: it waits for one (SCHED-3; host_loop's "bq 0 + bwait")
        memory,   // the Broker answered no for its next chunk/step: the counted grow/read wait (ARCH 2.2)
        idle,     // rank 0 under contention: idle time only (D-004, SCHED-8)
    } why = Why::no_row;
};

inline const char* why_name(Wait::Why w) {
    switch (w) {
        case Wait::Why::no_row: return "row";
        case Wait::Why::memory: return "memory";
        case Wait::Why::idle: return "idle";
    }
    return "row";
}

// One read chunk that rides beside the step (the plan's output: "which chunk of which read").
struct ReadSlice {
    int row = -1;
    int64_t chunk = 0;   // tokens (<= CostModel::chunk, <= the row's remaining)
};

// The next step (the plan's output): which rows decode (with the draft width each), which chunk of which
// read rides beside, what waits and why - and the two lists the caller acts on around the decision: the rows
// admitted this step (in order; the caller binds row + claim, ARCH 2.2) and the rows whose stop is honoured
// (the caller finishes them, host_loop.cpp's shape).
struct StepPlan {
    std::vector<int> admit;        // queued rows admitted, in admission order
    std::vector<int> decode;       // rows that decode this step, in the input's order
    std::vector<int> draft_width;  // per decoding row (same order as decode): the draft width (0: no drafts)
    std::vector<ReadSlice> reads;  // the read chunks beside this step, in run order
    std::vector<int> cancelled;    // rows whose cancel the step honours (not decoded, not read, not admitted)
    std::vector<Wait> waits;       // what waits and why: the Broker's refusals among the decoding rows
                                   // first, then the queue's rest, then the Broker's refusals among the
                                   // reading rows - each group in the input's order
};

namespace detail {

// ARCH 7 / D-018: the effective rank - admission order only (D-032: once admitted, base rank for
// displacement, shares and expert-cache weighting).  Rank 0 never ages.  wait < 0 (a clock that went
// backwards) lifts nothing.
inline int effective_rank(int base, double waiting_since, double now, const RankPolicy& p) {
    if (base <= 0) return 0;
    const double wait = std::max(0.0, now - waiting_since);
    const int lift = std::min((double) p.age_cap, wait / std::max(1.0, p.age_step_s));
    const int er = base + (int) lift;
    return std::min(p.rank_cap, std::max(base, er));
}

// The admission order (ARCH 7): highest effective rank first, FIFO inside a rank (waiting_since), ties to
// the lower id - deterministic, and the aging is what keeps a waiting row from starving (SCHED-5).
inline bool admission_order(const SchedRow& a, const SchedRow& b, double now, const RankPolicy& p) {
    const int ea = effective_rank(a.base_rank, a.waiting_since, now, p);
    const int eb = effective_rank(b.base_rank, b.waiting_since, now, p);
    if (ea != eb) return ea > eb;
    if (a.waiting_since != b.waiting_since) return a.waiting_since < b.waiting_since;
    return a.id < b.id;
}

// The read-slice order: starved first (a read not fed for read_starve_s, longest unfed first - the
// starvation guard, so no row starves), then the higher effective rank (ARCH 7), then the shorter
// remaining first (the shorter-first cut generalized, so a short request is not held behind a long
// read), ties to the lower id.
inline bool read_order(const SchedRow& a, const SchedRow& b, double now, const RankPolicy& p,
                       const CostModel& cost) {
    const bool sa = now - a.waiting_since >= cost.read_starve_s;
    const bool sb = now - b.waiting_since >= cost.read_starve_s;
    if (sa != sb) return sa;
    if (sa) {
        if (a.waiting_since != b.waiting_since) return a.waiting_since < b.waiting_since;
        return a.id < b.id;
    }
    const int ea = effective_rank(a.base_rank, a.waiting_since, now, p);
    const int eb = effective_rank(b.base_rank, b.waiting_since, now, p);
    if (ea != eb) return ea > eb;
    if (a.remaining != b.remaining) return a.remaining < b.remaining;
    return a.id < b.id;
}

}  // namespace detail

// The one decision per step (SCHED-1; ARCH 7's StepShape decide(Conditions, RankPolicy), in the plan's
// input/output words).  Pure: same input, same decision.  The caller applies it: admit (bind row + claim),
// run the decode step over `decode` at the widths, run the reads, finish `cancelled`, and tell every
// `waits` row its reason (SCHED-11's heartbeat).
inline StepPlan decide(const Conditions& in) {
    StepPlan out;
    const RankPolicy& p = in.ranks;
    const CostModel& cost = in.cost;

    // The rows the input gives, by index (the input's order is every list's tie-break base).
    const std::span<const SchedRow> rows = in.rows;

    // ---- the stop, honoured by this decision (the plan: "a stop is honoured by the next step")
    for (const SchedRow& r : rows)
        if (r.cancel) out.cancelled.push_back(r.id);

    // ---- what is running and what the Broker refused (the waits)
    std::vector<bool> decoding(rows.size(), false);
    int decoding_count = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        const SchedRow& r = rows[i];
        if (r.cancel) continue;
        if (r.state == RowState::decoding) {
            if (!r.mem_ok) {
                out.waits.push_back(Wait{r.id, Wait::Why::memory});
                continue;
            }
            decoding[i] = true;
            ++decoding_count;
        }
    }

    // ---- admission (ARCH 7, SCHED-3/4/5): highest effective rank first, FIFO inside a rank; a free row
    // per admission; rank 0 only while idle (D-004, SCHED-8).  The admitted rows read this step too (the
    // caller moves them to reading with pos 0 / remaining = their prompt; decide() reads them below).
    int free_rows = std::max(0, in.free_rows);
    std::vector<int> admitted(rows.size(), -1);   // index -> the admit order (0-based), -1: not admitted
    std::vector<Wait::Why> queued_wait(rows.size(), Wait::Why::no_row);   // the queue's wait, per index
    std::vector<bool> queued_waited(rows.size(), false);
    int admit_seq = 0;
    // a rank-0 row is admitted only while nothing else is queued and nothing decodes (D-004, SCHED-8)
    bool anything_else = decoding_count > 0;
    for (const SchedRow& r : rows)
        if (!r.cancel && r.state == RowState::queued && r.base_rank > 0) anything_else = true;
    for (size_t pass = 0; pass < 2; ++pass) {   // pass 0: rank > 0; pass 1: rank 0, idle only
        if (pass == 1 && (anything_else || free_rows <= 0)) continue;
        std::vector<size_t> queue;
        for (size_t i = 0; i < rows.size(); ++i) {
            const SchedRow& r = rows[i];
            if (r.cancel || r.state != RowState::queued) continue;
            if (pass == 0 ? r.base_rank <= 0 : r.base_rank > 0) continue;
            queue.push_back(i);
        }
        if (queue.empty()) continue;
        std::stable_sort(queue.begin(), queue.end(),
                         [&](size_t a, size_t b) { return detail::admission_order(rows[a], rows[b], in.now, p); });
        for (size_t i : queue) {
            if (free_rows <= 0) {
                queued_wait[i] = Wait::Why::no_row;
                queued_waited[i] = true;
                continue;
            }
            --free_rows;
            admitted[i] = admit_seq++;
            out.admit.push_back(rows[i].id);
        }
    }
    // the queue's rest: told once each, in the input's order (SCHED-11; host_loop.cpp:315-316's shape)
    for (size_t i = 0; i < rows.size(); ++i) {
        const SchedRow& r = rows[i];
        if (r.cancel || r.state != RowState::queued || admitted[i] >= 0) continue;
        if (!queued_waited[i]) {
            // rank 0 under contention waits for idle time, not for a row (D-004, SCHED-8)
            queued_wait[i] = (r.base_rank <= 0 && anything_else) ? Wait::Why::idle : Wait::Why::no_row;
            queued_waited[i] = true;
        }
        out.waits.push_back(Wait{r.id, queued_wait[i]});
    }

    // ---- the decode step (SCHED-1): every live decoding row in ONE step - one call for one chat and for
    // many, no solo path (Ken 12-10); a lone row's width is its full want, and no state from before can
    // touch it (decide() is stateless - SCHED-2's "a lone row gets full speed whatever happened before").
    std::vector<size_t> decode_idx;
    for (size_t i = 0; i < rows.size(); ++i)
        if (decoding[i]) decode_idx.push_back(i);
    for (size_t i : decode_idx) out.decode.push_back(rows[i].id);
    out.draft_width.assign(decode_idx.size(), 0);

    const int R = (int) decode_idx.size();
    if (R > 0) {
        std::vector<int> want((size_t) R, 0);
        int64_t total_want = 0;
        for (int i = 0; i < R; ++i) {
            const SchedRow& r = rows[decode_idx[(size_t) i]];
            want[(size_t) i] = std::max(0, std::min(r.draft_want, cost.max_draft));
            total_want += want[(size_t) i];
        }
        bool capped = false;
        int64_t budget = 0;
        if (R > 1 && cost.step_budget_s > 0.0 && cost.draft_token_s > 0.0 && total_want > 0) {
            // the budget the cost model allows: the step's budget less the rows' measured cost, over the
            // measured per-draft-token cost (ARCH 7: "the draft-token budget per step is what the cost
            // model allows")
            const double fixed = cost.step_base_s + cost.step_per_row_s * (double) (R - 1);
            budget = (int64_t) std::floor((cost.step_budget_s - fixed) / cost.draft_token_s);
            if (budget < 0) budget = 0;
            capped = budget < total_want;
        }
        if (!capped) {
            for (int i = 0; i < R; ++i) out.draft_width[(size_t) i] = want[(size_t) i];
        } else {
            // the split (SCHED-6): by w(base rank) times the controller-proposed width (ARCH 7), largest
            // remainder, ties to the lower id.  A rank-0 row gets NO drafts under contention (its weight is
            // unused - D-004, kRankWeight's own comment): contention is any base-rank > 0 row decoding in
            // this step, so a rank-0 row is never eligible - not even for the remainder.  Only when EVERY
            // decoding row is rank 0 is the budget split at all: that step is idle time for all of them
            // (D-004's "rank 0 = idle time only"), not contention, and no weight can split it (rank 0's
            // weight is unused), so it goes down the decode list - the input's order, this header's
            // tie-break base (:212) - until spent.  (With the caller's rows in id order, as every caller
            // today keeps them, that is the lowest ids; the rule is the input's order, not the ids.)
            std::vector<double> score((size_t) R, 0.0), frac((size_t) R, 0.0);
            double total_score = 0.0;
            bool idle_only = true;   // every decoding row is rank 0: the step is idle time for all of them
            for (int i = 0; i < R; ++i) {
                const SchedRow& r = rows[decode_idx[(size_t) i]];
                if (r.base_rank > 0) idle_only = false;
                const int w = r.base_rank >= 0 && r.base_rank < config::kRankCount ? r.base_rank : config::kDefaultRank;
                score[(size_t) i] = (r.base_rank <= 0) ? 0.0 : p.weight[w] * (double) want[(size_t) i];
                total_score += score[(size_t) i];
            }
            std::vector<int> alloc((size_t) R, 0);
            int64_t left = budget;
            if (idle_only) {
                // every rank 0: idle time, not contention - the budget goes down the decode list in the
                // input's order until spent (deterministic: the same input gives the same widths)
                for (int i = 0; i < R && left > 0; ++i) {
                    alloc[(size_t) i] = (int) std::min<int64_t>(left, want[(size_t) i]);
                    left -= alloc[(size_t) i];
                }
            } else if (total_score > 0.0) {
                for (int i = 0; i < R; ++i) {
                    const double exact = (double) budget * score[(size_t) i] / total_score;
                    alloc[(size_t) i] = (int) std::min<int64_t>((int64_t) std::floor(exact), want[(size_t) i]);
                    frac[(size_t) i] = exact - std::floor(exact);
                    left -= alloc[(size_t) i];
                }
                // the remainder by the largest fraction, ties to the lower index (the input's order); only
                // a positive-score row is eligible - a rank-0 row takes no remainder drafts under
                // contention (D-004), and a row already at its want takes no more
                std::vector<int> order((size_t) R);
                for (int i = 0; i < R; ++i) order[(size_t) i] = i;
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                    if (frac[(size_t) a] != frac[(size_t) b]) return frac[(size_t) a] > frac[(size_t) b];
                    return a < b;
                });
                for (int i : order) {
                    if (left <= 0) break;
                    if (alloc[(size_t) i] < want[(size_t) i] && score[(size_t) i] > 0.0) {
                        ++alloc[(size_t) i];
                        --left;
                    }
                }
            }
            // total_score == 0 with a positive-rank row decoding: every want sits on a rank-0 row - no row
            // is eligible (D-004's rule, stated once), the budget goes unused
            for (int i = 0; i < R; ++i) out.draft_width[(size_t) i] = alloc[(size_t) i];
        }
    }

    // ---- the read slices (LIFE-5, ARCH 2.5, ARCH 7): the reading rows plus the rows admitted this step
    // (their read starts the step they are admitted - host_loop.cpp's admit-then-read turn), at most
    // cost.read_slots of them ride beside the step; the order is detail::read_order's.  A row the Broker
    // refused waits (memory) and rides no chunk.
    {
        std::vector<const SchedRow*> cand;
        for (size_t i = 0; i < rows.size(); ++i) {
            const SchedRow& r = rows[i];
            if (r.cancel) continue;
            const bool reading = r.state == RowState::reading || admitted[i] >= 0;
            if (!reading) continue;
            if (!r.mem_ok) {
                out.waits.push_back(Wait{r.id, Wait::Why::memory});
                continue;
            }
            cand.push_back(&r);
        }
        std::stable_sort(cand.begin(), cand.end(), [&](const SchedRow* a, const SchedRow* b) {
            return detail::read_order(*a, *b, in.now, p, cost);
        });
        const int slots = std::max(0, cost.read_slots);
        for (int s = 0, used = 0; s < (int) cand.size() && used < slots; ++s) {
            const SchedRow& r = *cand[(size_t) s];
            const int64_t n = std::min<int64_t>((int64_t) std::max(0, cost.chunk), r.remaining);
            // nothing left to read (or no chunk size): not a wait - the caller finishes the read - and it
            // consumes no slot, or one dead row would block every live read behind it
            if (n <= 0) continue;
            out.reads.push_back(ReadSlice{r.id, n});
            ++used;
        }
        // the reads that did not ride (the slots ran out): not waits - they move beside a later step (the
        // starvation guard above is what keeps them moving); a reading row with nothing left is the
        // caller's read_done
    }

    return out;
}

}  // namespace saguaro::sched
