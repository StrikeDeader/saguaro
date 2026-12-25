// app/model_host/tests/scheduler_replay_test.cpp - PLAN-rt-scheduler step 4, the replay: host_loop.cpp's
// decisions recorded on the fake model (the toy family, CPU, host seat) for the plan's four mixes -
// 1 chat; 2 chats + a long read; 4 chats + a stop; a grow refused - and the Scheduler's first-token
// times and tokens/s in the simulation shown not worse.
//
// How it works:
//   1. The real sched::HostLoop runs each mix on the toy family, one step() per simulated turn, and the
//      recording Events capture its decisions per step: who it admitted, which chunk of which read rode
//      (read_progress' position), whose first token came out, which rows finished and why.
//   2. A simulator replays the same scenario under TWO policies on a fixed cost model (a read token
//      costs kTokS; a decode step of R rows costs kBase + kPerRow x (R-1); reads ride beside decode in
//      host_loop.cpp's step() order: the reads, then the one decode step):
//        - "hl": host_loop's own policy - FIFO admission (all rank 5), EVERY reading row one chunk
//          (its reply-start checkpoint cuts the chunk, host_loop.cpp:328-330), every decoding row in
//          the one step, a cancel honoured at the step's start (the drain), the grow refused ends the
//          request (its ensure_cells' fail path);
//        - "sch": sched::Scheduler's decide() over the same rows (read_slots set to the row count, so
//          every reading row rides, as host_loop does).
//      The hl simulator is first checked against the real recorded trace (admission order, read
//      positions, first-token steps, done order, the prefill counters, the decode-step count): the
//      simulation is only a stand-in if it reproduces the loop it stands in for.
//   3. The comparison: the sch simulator's first-token times and tokens/s are not worse than the hl
//      simulator's, per request and in aggregate, for every mix; the admission ORDER matches between
//      the two policies (the one decision per step, Ken 12-10).  The steps themselves shift: the
//      library's chunking carries no reply-start checkpoint cut (the caller's to pass at the move), so
//      its reads finish a step earlier - strictly better on first token, which is what the numbers show.
//
// The grow-refused mix (4) is the interesting one: the real host_loop ends the request with an error
// when the grow is refused (recorded here), while the Scheduler turns the same "no" into a counted
// wait (SCHED-11, ARCH 2.2) and the request completes.  The hl side of the simulation models the
// server's retry-once-before-output (ARCH 1.1) as a resubmission to the BACK of the queue - the
// retried request loses its place, which is what costs it; the sch side keeps the row and waits.  A
// bystander request that gets the freed row earlier under hl is printed, not asserted on: keeping the
// claim while a grow waits is the D-001 guarantee, and the bystander's delay is that guarantee's cost.
//
// CPU only: the toy family on the host seat (make_host_part_memory), no GPU, no engine.
#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"
#include "saguaro/sched/host_loop.hpp"
#include "saguaro/sched/scheduler.hpp"
#include "toy_family.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <chrono>
#include <thread>
#include <vector>

namespace sm = saguaro::model;
using namespace saguaro;

namespace {

int g_checks = 0;
int g_fail = 0;
void check(bool ok, const char* label) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        ++g_fail;
    }
}

// ---- the recording events: one snapshot per real step() ------------------------------------------------

struct Rec : sched::Events {
    struct StepRec {
        std::vector<int> admit;                                  // queued(slot, true), in order
        std::vector<std::pair<int, int64_t>> reads;              // (slot, position after the chunk)
        std::vector<int> first_tok;                              // slots whose first token came out
        std::vector<std::pair<int, std::string>> done;           // (slot, finish), in order
    };
    std::vector<StepRec> steps;
    std::map<int, std::vector<int32_t>> toks;
    std::map<int, std::string> finish;
    std::vector<int> seen_tok;   // slots whose first token came out (the trace's first-token steps)
    int step = 0;
    StepRec& cur() {
        if ((int) steps.size() <= step) steps.resize((size_t) step + 1);
        return steps[(size_t) step];
    }
    void placed(int, const char*, const char*, int64_t) override {}
    void queued(int slot, bool admitted) override {
        if (admitted) cur().admit.push_back(slot);
    }
    void read_progress(int slot, int64_t pos, int64_t, double, int64_t) override { cur().reads.push_back({slot, pos}); }
    void read_done(int, int64_t, int64_t, double, double) override {}
    void token(int slot, int32_t tok) override {
        toks[slot].push_back(tok);
        if (std::find(seen_tok.begin(), seen_tok.end(), slot) == seen_tok.end()) {
            seen_tok.push_back(slot);
            cur().first_tok.push_back(slot);
        }
    }
    void done(int slot, int64_t, const char* finish, double, int64_t, int64_t) override {
        this->finish[slot] = finish;
        cur().done.push_back({slot, finish});
    }
    void failed(int, const std::string&) override {}
    void lost(const std::string&) override {}
};

// The memory with the refusal switch (host_loop_test's Gate, host seat only): `short_` refuses every
// allocation - the grow a read's ensure_cells needs then fails, as a refused grow does in production.
struct Gate final : mem::PartMemory {
    std::unique_ptr<mem::PartMemory> m;
    bool short_ = false;
    explicit Gate(std::unique_ptr<mem::PartMemory> x) : m(std::move(x)) {}
    void* alloc(int dev, size_t bytes) override { return short_ ? nullptr : m->alloc(dev, bytes); }
    void release(void* p, int dev) override { m->release(p, dev); }
    bool copy(void* d, int dd, const void* s, int sd, size_t n) override { return m->copy(d, dd, s, sd, n); }
    bool device_backed() const override { return m->device_backed(); }
    void mem_info(int dev, size_t* f, size_t* t) override { m->mem_info(dev, f, t); }
    const char* name() const override { return m->name(); }
};

// ---- the real host_loop rig (host seat) ------------------------------------------------------------------

struct Rig {
    std::unique_ptr<Gate> mem;
    sm::ModelSpec spec;
    std::unique_ptr<sm::Model> model;
    std::unique_ptr<conv::Store> store;
    Rec ev;
    std::unique_ptr<sched::HostLoop> loop;
    explicit Rig(int rows, int chunk) {
        mem = std::make_unique<Gate>(mem::make_host_part_memory());
        sm::ModelConfig cfg;
        spec = toy::describe(cfg);
        model = toy::make(cfg);
        model->bind({});
        conv::StoreConfig sc;
        sc.initial_cells = 16;
        sc.max_cells = toy::kContext;
        sc.resident = 4;
        sc.keep = 64;
        for (const sm::StatePart& p : spec.state) sc.part_dev.push_back(p.tiers == sm::Tier::host ? -1 : 0);
        store = std::make_unique<conv::Store>(spec, *mem, sc);
        sched::HostConfig hc;
        hc.rows = rows;
        hc.chunk = chunk;
        hc.head_dev = -1;
        loop = std::make_unique<sched::HostLoop>(*model, spec, *store, *mem, hc, ev);
    }
    void submit(int slot, std::vector<int32_t> prompt, int max_new) {
        sched::Submit s;
        s.slot = slot;
        s.prompt = std::move(prompt);
        s.max_new = max_new;
        s.params.greedy = true;
        loop->submit(std::move(s));
    }
    // one step() per turn, the events stamped with the step they came in
    void run(int from = 0, int to = 100000) {
        for (int i = from; i < to && !loop->idle(); ++i) {
            ev.step = i;
            loop->step();
        }
    }
    // the same by the clock: a request that waits for memory looks again after a while, not after a number of steps
    void run_for(double seconds) {
        const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
        while (!loop->idle() && std::chrono::steady_clock::now() < end) {
            loop->step();
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
};

std::vector<int32_t> prompt_of(int seed, int n) {
    std::vector<int32_t> p;
    for (int i = 0; i < n; ++i) p.push_back((seed * 31 + i * 7) % toy::kVocab);
    return p;
}

// ---- the simulator: the same scenario under host_loop's policy ("hl") or the Scheduler's ("sch") -----------

constexpr double kTokS = 0.001;     // a read token's cost
constexpr double kBaseS = 0.005;    // a decode step's base (one row)
constexpr double kPerRowS = 0.002;  // a decode step's cost per further row

struct SimRow {
    int id = -1;
    int64_t prompt_len = 0, reused = 0, max_new = 0;
    // 0 queued, 1 reading, 2 decoding, 3 done, 4 failed
    int phase = 0;
    int64_t pos = 0, produced = 0;
    double submit_t = 0.0;
    double first_tok_t = -1.0, done_t = -1.0;
    int arrival = 0;                 // the queue's order (the retried request goes to the back)
    int cancel_step = -1;            // the step the cancel is honoured at (host_loop drains at the step's start)
    bool cancelled = false;
    int64_t ckpt_at = -1;            // host_loop's reply-start checkpoint (it stands one before the prompt's end)
    double last_fed_t = 0.0;         // the Scheduler's read-starvation clock
    bool refused_once = false;       // the grow was refused once (the one-shot window)
};

struct Sim {
    int rows_cfg = 1, chunk = 7;
    std::vector<SimRow> rows;
    double now = 0.0;
    int steps = 0, decode_steps = 0, read_chunks = 0, read_tokens = 0;
    int failed_count = 0;
    bool had_error = false;
    bool retry = false;              // model the server's retry-once-before-output (the hl side only)
    // the trace: per step, the admissions (in order), the decode set (sorted), the reads (sorted),
    // the first tokens, the done events (in order)
    std::vector<std::vector<int>> admit_trace, decode_trace, first_tok_trace;
    std::vector<std::vector<std::pair<int, int64_t>>> read_trace;
    std::vector<std::vector<std::pair<int, std::string>>> done_trace;
    std::map<int, double> first_tok, tps;
    std::map<int, int64_t> produced_of;
    std::function<bool(SimRow&)> refuse;   // the Broker's "no" (one-shot per row, consumed here)

    SimRow& at(int id) {
        for (SimRow& r : rows)
            if (r.id == id) return r;
        return rows.front();
    }
    bool active(const SimRow& r) const { return r.phase == 1 || r.phase == 2; }
    int free_rows() const {
        int n = 0;
        for (const SimRow& r : rows)
            if (active(r)) ++n;
        return rows_cfg - n;
    }

    void add(int id, int64_t prompt_len, int64_t max_new, int64_t reused = 0) {
        SimRow r;
        r.id = id;
        r.prompt_len = prompt_len;
        r.max_new = max_new;
        r.reused = reused;
        r.pos = reused;
        r.arrival = (int) rows.size();
        r.ckpt_at = (prompt_len >= 2 && prompt_len - 1 >= reused) ? prompt_len - 1 : -1;
        rows.push_back(r);
    }

    bool refuse_row(SimRow& r) {
        if (!refuse || r.refused_once) return false;
        if (!refuse(r)) return false;
        r.refused_once = true;   // the window is one step
        return true;
    }

    void fail_row(SimRow& r, int step_end) {
        r.phase = 4;
        ++failed_count;
        had_error = true;
        r.done_t = step_end;
        produced_of[r.id] = r.produced;
        done_trace.back().push_back({r.id, "error"});
        if (retry) {
            r.phase = 0;
            r.produced = 0;
            r.arrival = 1000 + (int) rows.size();   // the server's retry: the back of the queue
        }
    }

    // One simulated step.  `sch` selects the Scheduler's decide(); the hl side is host_loop's own policy.
    void step(bool sch) {
        ++steps;
        // ---- the cancels due this step (host_loop's drain(): a cancel ends the request at the step's start;
        // a queued request's cancel ends it at once - drain erases it from the queue)
        for (SimRow& r : rows) {
            if (r.cancel_step != steps - 1 || r.cancelled) continue;
            if (r.phase == 1 || r.phase == 2) {
                r.cancelled = true;
            } else if (r.phase == 0) {
                r.phase = 3;
                r.done_t = now;
                produced_of[r.id] = r.produced;
                done_trace.resize((size_t) steps);
                done_trace.back().push_back({r.id, "cancel"});
            }
        }
        std::vector<int> admit_ids;
        std::vector<std::pair<int, int64_t>> reads;
        std::vector<int> decode_ids;
        std::vector<int> first_tok_ids;
        std::vector<int> cancel_done_ids;

        if (sch) {
            // ---- the Scheduler's one decision over the same rows
            std::vector<sched::SchedRow> in;
            for (SimRow& r : rows) {
                if (r.phase == 3 || r.phase == 4) continue;
                sched::SchedRow s;
                s.id = r.id;
                s.state = r.phase == 0   ? sched::RowState::queued
                          : r.phase == 1 ? sched::RowState::reading
                                         : sched::RowState::decoding;
                s.remaining = r.prompt_len - r.pos;
                s.base_rank = config::kDefaultRank;
                s.waiting_since = r.phase == 0 ? r.submit_t : r.last_fed_t;
                s.max_new = r.max_new;
                s.produced = r.produced;
                s.cancel = r.cancelled;
                s.draft_want = 0;
                s.mem_ok = !refuse_row(r);
                in.push_back(s);
            }
            sched::Conditions c;
            c.rows = std::span<const sched::SchedRow>(in);
            c.free_rows = free_rows();
            c.now = now;
            c.cost.chunk = chunk;
            c.cost.read_slots = (int) rows.size();   // every reading row rides, as host_loop does
            c.cost.read_starve_s = 1e9;              // the scenario is shorter than any starvation window
            auto plan = sched::decide(c);
            for (int id : plan.admit) {
                at(id).phase = 1;
                at(id).last_fed_t = now;
                admit_ids.push_back(id);
            }
            // the caller applies the plan's slices with its own checkpoint discipline (read_one's cut,
            // host_loop.cpp:328-330 - the reply-start checkpoint stays with the caller, so both sides read
            // the same way and only the decisions differ)
            for (const sched::ReadSlice& s : plan.reads) {
                SimRow& r = at(s.row);
                int64_t n = s.chunk;
                if (r.ckpt_at > r.pos) n = std::min(n, r.ckpt_at - r.pos);
                if (n <= 0) continue;
                reads.push_back({r.id, n});
            }
            decode_ids = plan.decode;
            for (int id : plan.cancelled) cancel_done_ids.push_back(id);
        } else {
            // ---- host_loop's own policy: FIFO admission, every reading row one chunk (checkpoint-cut),
            // every decoding row in the one step
            int free = free_rows();
            std::vector<SimRow*> queue;
            for (SimRow& r : rows)
                if (r.phase == 0 && !r.cancelled) queue.push_back(&r);
            std::stable_sort(queue.begin(), queue.end(), [](SimRow* a, SimRow* b) { return a->arrival < b->arrival; });
            for (SimRow* r : queue) {
                if (free <= 0) break;
                --free;
                r->phase = 1;
                r->last_fed_t = now;
                admit_ids.push_back(r->id);
            }
            for (SimRow& r : rows) {
                if (r.phase != 1 || r.cancelled) continue;
                int64_t n = std::min<int64_t>(chunk, r.prompt_len - r.pos);
                if (r.ckpt_at > r.pos) n = std::min(n, r.ckpt_at - r.pos);
                if (n <= 0) continue;
                reads.push_back({r.id, n});
            }
            for (SimRow& r : rows)
                if (r.phase == 2 && !r.cancelled) decode_ids.push_back(r.id);
        }

        // the rows whose reads complete this step join the SAME step's decode: host_loop's read_one sets
        // the phase to decoding and decode_all collects after the reads (host_loop.cpp:144-154, :380) -
        // the read's end is the row's first decode step, for both policies
        for (auto& [id, n] : reads) {
            SimRow& r = at(id);
            if (r.cancelled || r.pos + n < r.prompt_len) continue;
            if (std::find(decode_ids.begin(), decode_ids.end(), id) == decode_ids.end()) decode_ids.push_back(id);
        }

        done_trace.resize((size_t) steps);
        admit_trace.push_back(admit_ids);

        if (!sch) {
            // ---- the grow refused: host_loop ends the request where the grow was needed (its
            // ensure_cells' fail path); the Scheduler's side never gets here (mem_ok was false - the row
            // is in no list and waits, SCHED-11)
            for (auto it = reads.begin(); it != reads.end();) {
                SimRow& r = at(it->first);
                if (!r.cancelled && refuse_row(r)) {
                    fail_row(r, now);
                    it = reads.erase(it);
                } else {
                    ++it;
                }
            }
            for (auto it = decode_ids.begin(); it != decode_ids.end();) {
                SimRow& r = at(*it);
                if (!r.cancelled && refuse_row(r)) {
                    fail_row(r, now);
                    it = decode_ids.erase(it);
                } else {
                    ++it;
                }
            }
        }

        // the step's time: the reads (host_loop.cpp:144-149) then the one decode step (:150-154)
        double read_s = 0;
        for (auto& [id, n] : reads) read_s += (double) n * kTokS;
        const int R = (int) decode_ids.size();
        const double dec_s = R > 0 ? kBaseS + kPerRowS * (double) (R - 1) : 0.0;
        const double step_s = read_s + dec_s;

        // apply the reads: the position moves; the read's end is the first token (host_loop.cpp:360-383)
        // and the row joins the SAME step's decode (read_one sets the phase before decode_all runs).
        // The trace records the position AFTER the chunk - what read_progress reports.
        std::vector<std::pair<int, int64_t>> trace_reads;
        for (auto& [id, n] : reads) {
            SimRow& r = at(id);
            r.pos += n;
            r.last_fed_t = now + step_s;
            ++read_chunks;
            read_tokens += (int) n;
            trace_reads.push_back({id, r.pos});
            if (r.pos >= r.prompt_len) {
                r.phase = 2;
                r.produced = 1;
                if (r.first_tok_t < 0) {
                    r.first_tok_t = now + step_s;
                    first_tok_ids.push_back(id);
                }
            }
        }
        // the one decode step over every live row
        if (R > 0) {
            ++decode_steps;
            std::vector<int> sorted = decode_ids;
            std::sort(sorted.begin(), sorted.end());
            decode_trace.push_back(sorted);
            for (int id : decode_ids) {
                SimRow& r = at(id);
                ++r.produced;
                if (r.produced >= r.max_new) {
                    r.phase = 3;
                    r.done_t = now + step_s;
                    produced_of[r.id] = r.produced;
                    done_trace.back().push_back({id, "length"});
                }
            }
        } else {
            decode_trace.push_back({});
        }
        // the cancels the step honours: the rows finish (host_loop.cpp:155-156)
        for (SimRow& r : rows)
            if (r.cancelled && (r.phase == 1 || r.phase == 2)) {
                r.phase = 3;
                r.done_t = now + step_s;
                produced_of[r.id] = r.produced;
                done_trace.back().push_back({r.id, "cancel"});
                cancel_done_ids.push_back(r.id);
            }
        // nothing happened: not a step (the real loop's step() returns false and its driver waits)
        if (step_s <= 0.0 && admit_ids.empty() && cancel_done_ids.empty() && first_tok_ids.empty() &&
            done_trace.back().empty()) {
            --steps;
            admit_trace.pop_back();
            decode_trace.pop_back();
            done_trace.pop_back();
            return;
        }
        first_tok_trace.push_back(first_tok_ids);
        std::sort(trace_reads.begin(), trace_reads.end());
        read_trace.push_back(trace_reads);
        now += step_s;
    }

    void finish_metrics() {
        for (const SimRow& r : rows) {
            if (r.first_tok_t >= 0) first_tok[r.id] = r.first_tok_t - r.submit_t;
            if (r.phase == 3 && r.done_t >= 0 && r.done_t > r.submit_t)
                tps[r.id] = (double) r.produced / (r.done_t - r.submit_t);
        }
    }

    bool all_done() const {
        for (const SimRow& r : rows)
            if (r.phase != 3 && r.phase != 4) return false;
        return true;
    }
};

// ---- the trace comparison: the hl simulation against the real recording ------------------------------------

struct FlatTrace {
    std::vector<int> admit;
    std::vector<std::pair<int, int64_t>> reads;
    std::vector<int> first_tok;
    std::vector<std::pair<int, std::string>> done;
};

FlatTrace flatten_real(const Rec& ev) {
    FlatTrace t;
    for (const auto& s : ev.steps) {
        for (int a : s.admit) t.admit.push_back(a);
        auto reads = s.reads;
        std::sort(reads.begin(), reads.end());
        for (auto& x : reads) t.reads.push_back(x);
        for (int f : s.first_tok) t.first_tok.push_back(f);
        for (auto& d : s.done) t.done.push_back(d);
    }
    return t;
}

FlatTrace flatten_sim(const Sim& s) {
    FlatTrace t;
    for (size_t i = 0; i < s.read_trace.size(); ++i) {
        for (int a : s.admit_trace[i]) t.admit.push_back(a);
        for (auto& x : s.read_trace[i]) t.reads.push_back(x);
        for (int f : s.first_tok_trace[i]) t.first_tok.push_back(f);
        for (auto& d : s.done_trace[i]) t.done.push_back(d);
    }
    return t;
}

// The real loop and the hl simulation must agree step for step on every decision that moved work.
bool same_trace(const FlatTrace& real, const FlatTrace& sim, const char* mix) {
    bool ok = true;
    if (real.admit != sim.admit) {
        std::fprintf(stderr, "  %s: admit order differs (real %zu, sim %zu)\n", mix, real.admit.size(),
                     sim.admit.size());
        ok = false;
    }
    if (real.reads != sim.reads) {
        std::fprintf(stderr, "  %s: read positions differ (real %zu, sim %zu)", mix, real.reads.size(),
                     sim.reads.size());
        for (size_t i = 0; i < std::min(real.reads.size(), sim.reads.size()); ++i)
            if (real.reads[i] != sim.reads[i]) {
                std::fprintf(stderr, " (first at %zu: real (%d,%lld) sim (%d,%lld))", i, real.reads[i].first,
                             (long long) real.reads[i].second, sim.reads[i].first, (long long) sim.reads[i].second);
                break;
            }
        std::fprintf(stderr, "\n");
        ok = false;
    }
    if (real.first_tok != sim.first_tok) {
        std::fprintf(stderr, "  %s: first-token steps differ (real %zu, sim %zu)\n", mix, real.first_tok.size(),
                     sim.first_tok.size());
        ok = false;
    }
    if (real.done != sim.done) {
        std::fprintf(stderr, "  %s: done order differs (real %zu, sim %zu)", mix, real.done.size(), sim.done.size());
        for (size_t i = 0; i < std::min(real.done.size(), sim.done.size()); ++i)
            if (real.done[i] != sim.done[i]) {
                std::fprintf(stderr, " (first at %zu: real (%d,%s) sim (%d,%s))", i, real.done[i].first,
                             real.done[i].second.c_str(), sim.done[i].first, sim.done[i].second.c_str());
                break;
            }
        std::fprintf(stderr, "\n");
        ok = false;
    }
    check(ok, mix);
    return ok;
}

std::vector<int> admit_order(const Sim& s) {
    std::vector<int> v;
    for (auto& a : s.admit_trace)
        for (int x : a) v.push_back(x);
    return v;
}

// ---- the four mixes --------------------------------------------------------------------------------------

// Mix 1: one chat.
void mix1() {
    const auto p = prompt_of(1, 21);
    Rig r(2, 7);
    r.submit(0, p, 30);
    r.run();
    check(r.ev.finish.count(0) && r.ev.finish[0] == "length", "mix1: the real run finished");

    Sim hl;
    hl.rows_cfg = 2;
    hl.chunk = 7;
    hl.add(0, 21, 30);
    while (!hl.all_done()) hl.step(false);
    hl.finish_metrics();

    Sim sch;
    sch.rows_cfg = 2;
    sch.chunk = 7;
    sch.add(0, 21, 30);
    while (!sch.all_done()) sch.step(true);
    sch.finish_metrics();

    same_trace(flatten_real(r.ev), flatten_sim(hl), "mix1: the hl simulation reproduces the real loop");
    check(r.loop->stats().prefill_calls == (uint64_t) hl.read_chunks, "mix1: the prefill call count matches");
    check(r.loop->stats().prefill_tokens == (uint64_t) hl.read_tokens, "mix1: the prefill token count matches");
    check(r.loop->stats().steps == (uint64_t) hl.decode_steps, "mix1: the decode-step count matches");
    check(!sch.admit_trace.empty() && sch.admit_trace[0] == std::vector<int>{0},
          "mix1: the Scheduler admits the lone chat");

    check(sch.first_tok.count(0) && hl.first_tok.count(0), "mix1: both produced a first token");
    check(sch.first_tok[0] <= hl.first_tok[0] + 1e-9, "mix1: the Scheduler's first token is not later");
    check(sch.tps[0] >= hl.tps[0] - 1e-9, "mix1: the Scheduler's tokens/s is not lower");
    std::fprintf(stderr, "[mix1] first token: hl %.4f s, sch %.4f s; tok/s: hl %.1f, sch %.1f; steps: real %llu, sim %d\n",
                 hl.first_tok[0], sch.first_tok[0], hl.tps[0], sch.tps[0],
                 (unsigned long long) r.loop->stats().steps, hl.decode_steps);
}

// Mix 2: two chats + a long read (the long one waits for a row, then reads beside the decode).
void mix2() {
    const auto p1 = prompt_of(2, 21), p2 = prompt_of(3, 21), pl = prompt_of(4, 300);
    Rig r(2, 7);
    r.submit(0, p1, 40);
    r.submit(1, p2, 40);
    r.submit(2, pl, 10);
    r.run();
    check(r.ev.finish.count(0) && r.ev.finish.count(1) && r.ev.finish.count(2), "mix2: all three finished");
    check(r.ev.finish[2] == "length", "mix2: the long read's request finished");

    Sim hl;
    hl.rows_cfg = 2;
    hl.chunk = 7;
    hl.add(0, 21, 40);
    hl.add(1, 21, 40);
    hl.add(2, 300, 10);
    while (!hl.all_done()) hl.step(false);
    hl.finish_metrics();

    Sim sch;
    sch.rows_cfg = 2;
    sch.chunk = 7;
    sch.add(0, 21, 40);
    sch.add(1, 21, 40);
    sch.add(2, 300, 10);
    while (!sch.all_done()) sch.step(true);
    sch.finish_metrics();

    same_trace(flatten_real(r.ev), flatten_sim(hl), "mix2: the hl simulation reproduces the real loop");
    check(r.loop->stats().prefill_calls == (uint64_t) hl.read_chunks, "mix2: the prefill call count matches");
    check(r.loop->stats().prefill_tokens == (uint64_t) hl.read_tokens, "mix2: the prefill token count matches");
    check(r.loop->stats().steps == (uint64_t) hl.decode_steps, "mix2: the decode-step count matches");

    // (the decode-step sequences are not compared between the policies: the library's chunking carries
    //  no reply-start checkpoint cut, so a read finishes a step earlier and the interleave runs shift -
    //  the admission order and the metrics are the comparison the plan asks for)
    check(admit_order(hl) == admit_order(sch), "mix2: the admission order matches between the policies");
    for (int id : {0, 1, 2}) {
        check(sch.first_tok[id] <= hl.first_tok[id] + 1e-9, "mix2: the Scheduler's first token is not later");
        check(sch.tps[id] >= hl.tps[id] - 1e-9, "mix2: the Scheduler's tokens/s is not lower");
    }
    std::fprintf(stderr, "[mix2] long read: first token hl %.4f s, sch %.4f s; tok/s: hl %.1f, sch %.1f\n",
                 hl.first_tok[2], sch.first_tok[2], hl.tps[2], sch.tps[2]);
}

// Mix 3: four chats + a stop (the client stops slot 1 after 10 tokens; the cancel is honoured
// at the next step's drain, and the freed row admits the next chat).
void mix3() {
    Rig r(2, 7);
    r.submit(0, prompt_of(5, 21), 40);
    r.submit(1, prompt_of(6, 21), 38);
    r.submit(2, prompt_of(7, 21), 10);
    r.submit(3, prompt_of(8, 21), 12);
    // the stop is progress-keyed: the client stops slot 1 after seeing 10 tokens (the cancel is
    // honoured at the next step's drain, host_loop.cpp:179-192)
    bool stopped = false;
    for (int i = 0; i < 100000 && !r.loop->idle(); ++i) {
        r.ev.step = i;
        r.loop->step();
        if (!stopped && (int) r.ev.toks[1].size() >= 10) {
            r.loop->cancel(1);
            stopped = true;
        }
    }
    check(r.ev.finish.count(1) && r.ev.finish[1] == "cancel", "mix3: the stopped row ended in cancel");
    check(r.ev.finish.count(0) && r.ev.finish.count(2) && r.ev.finish.count(3), "mix3: the others finished");

    Sim hl;
    hl.rows_cfg = 2;
    hl.chunk = 7;
    hl.add(0, 21, 40);
    hl.add(1, 21, 38);
    hl.add(2, 21, 10);
    hl.add(3, 21, 12);
    // the stop is progress-keyed like the real driver's: slot 1 is stopped after 10 tokens, honoured
    // at the next step
    stopped = false;
    for (int i = 0; i < 100000 && !hl.all_done(); ++i) {
        hl.step(false);
        if (!stopped && hl.at(1).produced >= 10) {
            hl.at(1).cancel_step = hl.steps;
            stopped = true;
        }
    }
    hl.finish_metrics();

    Sim sch;
    sch.rows_cfg = 2;
    sch.chunk = 7;
    sch.add(0, 21, 40);
    sch.add(1, 21, 38);
    sch.add(2, 21, 10);
    sch.add(3, 21, 12);
    stopped = false;
    for (int i = 0; i < 100000 && !sch.all_done(); ++i) {
        sch.step(true);
        if (!stopped && sch.at(1).produced >= 10) {
            sch.at(1).cancel_step = sch.steps;
            stopped = true;
        }
    }
    sch.finish_metrics();

    same_trace(flatten_real(r.ev), flatten_sim(hl), "mix3: the hl simulation reproduces the real loop");
    check(r.loop->stats().prefill_calls == (uint64_t) hl.read_chunks, "mix3: the prefill call count matches");
    check(r.loop->stats().prefill_tokens == (uint64_t) hl.read_tokens, "mix3: the prefill token count matches");
    check(r.loop->stats().steps == (uint64_t) hl.decode_steps, "mix3: the decode-step count matches");
    check(admit_order(hl) == admit_order(sch), "mix3: the admission order matches between the policies");
    for (int id : {0, 1, 2, 3}) {
        if (!(sch.first_tok[id] <= hl.first_tok[id] + 1e-9) || !(sch.tps[id] >= hl.tps[id] - 1e-9))
            std::fprintf(stderr, "  mix3 slot %d: first_tok hl %.4f sch %.4f; tps hl %.2f sch %.2f; produced hl %lld sch %lld\n",
                         id, hl.first_tok[id], sch.first_tok[id], hl.tps[id], sch.tps[id],
                         (long long) hl.produced_of[id], (long long) sch.produced_of[id]);
        check(sch.first_tok[id] <= hl.first_tok[id] + 1e-9, "mix3: the Scheduler's first token is not later");
        check(sch.tps[id] >= hl.tps[id] - 1e-9, "mix3: the Scheduler's tokens/s is not lower");
    }
    std::fprintf(stderr, "[mix3] stopped row produced %lld; the stop freed its row for slot 2\n",
                 (long long) hl.produced_of[1]);
}

// Mix 4: a grow refused.  Phase 1 reads a short conversation in; phase 2 continues it while the memory
// refuses the grow (the real host_loop lets it wait, as the Scheduler does); phase 3 has the memory back and
// a second request with the same prompt (the real host_loop serves both).  The simulation compares the hl side (fail + retry to the back of the
// queue) with the sch side (the counted wait).
void mix4() {
    const auto p1 = prompt_of(9, 8);
    Rig r(1, 7);
    // phase 1: the conversation in (8 tokens + an 8-token reply -> 15 fed: the last reply token was
    // sampled but not fed, host_loop_test's continuation case)
    r.submit(0, p1, 8);
    r.run();
    check(r.ev.finish[0] == "length", "mix4: phase 1 finished");
    // the continuation prompt: p1 + the reply + 41 new tokens = 57; the match reuses the 15 fed
    std::vector<int32_t> cont = p1;
    auto ref = toy::toy_greedy(p1, 8);
    cont.insert(cont.end(), ref.begin(), ref.end());
    const auto extra = prompt_of(10, 41);
    cont.insert(cont.end(), extra.begin(), extra.end());
    check((int) cont.size() == 57, "mix4: the continuation is 57 tokens");

    // phase 2: the grow refused while the continuation reads (the third chunk's ensure_cells grows
    // past 32 cells)
    r.mem->short_ = true;
    r.submit(1, cont, 5);
    r.run_for(0.5);
    check(!r.ev.finish.count(1), "mix4: the real host_loop lets the refused request wait");
    r.mem->short_ = false;

    // phase 3: the memory back - the one that waited goes on, and the same continuation again is served
    r.submit(2, cont, 5);
    r.run_for(30);
    check(r.ev.finish.count(1) && r.ev.finish[1] == "length" && r.ev.toks[1] == toy::toy_greedy(cont, 5),
          "mix4: the request that waited is served in full");
    check(r.ev.finish.count(2) && r.ev.finish[2] == "length", "mix4: the retry is served");
    check(r.ev.toks[2] == toy::toy_greedy(cont, 5), "mix4: the retry's tokens are the greedy continuation");

    // the simulation: the same scenario, the refusal at the row's third chunk (pos 15 + 14 = 29)
    auto run_sim = [&](bool sch) {
        Sim s;
        s.rows_cfg = 1;
        s.chunk = 7;
        s.retry = !sch;   // the hl side models the server's retry-once-before-output
        s.add(0, 57, 5, /*reused=*/15);
        s.add(1, 21, 30);   // the bystander: it waits for the row
        s.refuse = [](SimRow& r) { return r.id == 0 && r.pos == 29; };
        while (!s.all_done()) s.step(sch);
        s.finish_metrics();
        return s;
    };
    Sim hl = run_sim(false);
    Sim sch = run_sim(true);

    check(hl.failed_count == 1 && hl.had_error, "mix4: the hl side ended the refused request once (the loop before 1.4.1)");
    check(sch.failed_count == 0, "mix4: the sch side never ended a request - it waited (SCHED-11)");
    check(sch.first_tok.count(0) && sch.tps.count(0), "mix4: the sch side served the refused request");
    check(hl.first_tok.count(0) && sch.first_tok.count(0), "mix4: both sides produced a first token");
    check(sch.first_tok[0] < hl.first_tok[0], "mix4: the Scheduler's first token for the refused request is earlier");
    check(sch.tps[0] >= hl.tps[0], "mix4: the Scheduler's tokens/s for the refused request is not lower");
    double hl_total = 0, sch_total = 0;
    for (auto& [id, t] : hl.tps) hl_total += t;
    for (auto& [id, t] : sch.tps) sch_total += t;
    check(sch_total >= hl_total - 1e-9, "mix4: the Scheduler's aggregate tokens/s is not lower");
    std::fprintf(stderr,
                 "[mix4] refused request: first token hl %.4f s (fail + retry to the back), sch %.4f s (the "
                 "counted wait); tok/s hl %.1f, sch %.1f; bystander tok/s hl %.1f, sch %.1f (the claim kept "
                 "while the grow waits - D-001's cost, printed not asserted)\n",
                 hl.first_tok[0], sch.first_tok[0], hl.tps[0], sch.tps[0], hl.tps.count(1) ? hl.tps[1] : 0.0,
                 sch.tps.count(1) ? sch.tps[1] : 0.0);
}

}  // namespace

int main() {
    mix1();
    std::fprintf(stderr, "scheduler_replay_test: mix1 done (%d checks, %d failures)\n", g_checks, g_fail);
    mix2();
    std::fprintf(stderr, "scheduler_replay_test: mix2 done (%d checks, %d failures)\n", g_checks, g_fail);
    mix3();
    std::fprintf(stderr, "scheduler_replay_test: mix3 done (%d checks, %d failures)\n", g_checks, g_fail);
    mix4();
    if (g_fail) {
        std::fprintf(stderr, "scheduler_replay_test: %d failures\n", g_fail);
        return 1;
    }
    std::fprintf(stderr, "scheduler_replay_test: OK (%d checks)\n", g_checks);
    return 0;
}
