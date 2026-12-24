// @rule PERF-9
// runtime/mem/tests/mem_worker_test.cpp - the p3-mem-thread-pregrow CPU unit test (1.4 P3 item 7;
// ref/ARCH-saguaro.md 2.1's `mem` row + 2.2 + 2.3 + 2.4; ref/SPEC-saguaro.md PERF-9, OBS-3).
//
// The whole `mem` worker runs against gpu::fake - no GPU, no CUDA, no engine (the host_arena_test /
// ledger_test pattern).  gpu::fake supplies the host memory the arena's chunks come from and counts
// the registration calls, so the test can prove the DMA pin ran on the worker's thread and never on
// the caller's.
//
// What is pinned here, per the plan's item 4:
//   * jobs run OFF the caller's thread - the handler records the thread it ran on and it is never
//     the poster's (ARCH 2.1: the `mem` thread owns the backing work);
//   * completions come BACK to the serve loop - the worker posts them, the caller drains them;
//   * the stall counter moves ONLY when the watermark is crossed - a post under the watermark is not
//     a stall (the backing is ahead, the ask keeps it ahead), and only a row whose window does not
//     fit what is backed counts (ARCH 2.4: "a stall waits on `mem` (counted
//     saguaro_grow_stall_total; target 0)");
//   * shutdown DRAINS - every job already posted runs before the thread joins, so a shutdown never
//     loses a back the step asked for;
//   * a full queue drops rather than blocking the step (ARCH 2.4's "<= 0.2 us per row": post() never
//     waits on the worker, and the watermark posts again at the next step);
//   * the arena's ensure runs on the worker's thread (ARCH 5.6) - the fake's register_count moves
//     and the registration's thread is the worker's, never the caller's.
// Plus the finisher's pin (review M1): StepHostClock's INFO fact string - the keys and values the
// server's parser folds into /metrics - parsed against that parser's exact shape, since a malformed
// fact would drop from /metrics silently (OBS-3).
// Plus the wiring's pin (review INFO-1 / item 3's engine half): PregrowWiring's ONE handler -
// back jobs run the engine's VMM hook off the caller's thread, both safe arena shapes run
// HostArena::ensure_ahead off the step, the PREFIX shape (grain == 0) is REFUSED (it may never
// run on the worker), and a wiring without a hook refuses back/unback/remap instead of losing them.
#include "saguaro/mem/host_arena.hpp"
#include "saguaro/mem/mem_worker.hpp"
#include "saguaro/mem/pregrow_wiring.hpp"

#include "gpu_fake.hpp"

#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace saguaro::mem;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

// Spin until `pred` holds, or give up.  The worker is a real thread, so the test waits on it rather
// than sleeping a fixed time.
template <class P>
bool wait_for(P pred, int ms = 5000) {
    const auto t0 = std::chrono::steady_clock::now();
    while (!pred()) {
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(ms)) return false;
        std::this_thread::yield();
    }
    return true;
}

// The Ledger's backend is never touched by note_alloc / note_free (observe-only accounting), so a
// backend that refuses everything satisfies the Ledger's constructor (the host_arena_test pattern).
class RejectBackend : public Backend {
public:
    BackendError alloc_device(int, size_t, void** p) override { *p = nullptr; return BackendError::unsupported; }
    BackendError free_device(void*) override { return BackendError::unsupported; }
    BackendError alloc_host(size_t, bool, void** p) override { *p = nullptr; return BackendError::unsupported; }
    BackendError free_host(void*) override { return BackendError::unsupported; }
    BackendError register_host(void*, size_t) override { return BackendError::unsupported; }
    BackendError unregister_host(void*) override { return BackendError::unsupported; }
    BackendError mem_get_info(int, size_t* f, size_t* t) override { *f = 0; *t = 0; return BackendError::unsupported; }
    const char* name() const override { return "reject"; }
};

// A worker whose handler just counts and echoes the job back, and records the thread it ran on.
struct CountingWorker {
    std::atomic<int> ran{0};
    std::atomic<std::thread::id> thread{};
    MemWorker::Handler handler() {
        CountingWorker* self = this;
        return [self](const Job& j) {
            self->thread.store(std::this_thread::get_id());
            ++self->ran;
            return Completion{j.kind, j.conv, true, j.cells, j.seq};
        };
    }
};

Job back_job(ConvId conv, int64_t cells) {
    Job j;
    j.kind = JobKind::back;
    j.conv = conv;
    j.cells = cells;
    return j;
}

// serve/server.py's INFO parser, mirrored exactly (serve/server.py:1886-1891): the engine prints
// "INFO " + the fact tokens; the server splits the line on whitespace, partitions each token on its
// FIRST "=", and a token with no "=" or an empty key is SILENTLY skipped (no error anywhere); the
// value is stored as int(v) when v.lstrip("-").isdigit() and as the string otherwise.
// serve/server.py:7026 then spreads every info key into the /metrics engine section, so a fact that
// does not survive this parse never reaches /metrics (OBS-3) - which is why the fact string is
// pinned against this shape here (review M1).  `dropped` counts the tokens this mirror would skip;
// every fact string the clock emits must have dropped == 0.
struct ParsedFacts {
    std::vector<std::pair<std::string, std::string>> kv;
    int dropped = 0;
};

ParsedFacts parse_info_facts(const std::string& facts) {
    ParsedFacts out;
    size_t i = 0;
    while (i < facts.size()) {
        while (i < facts.size() && std::isspace(static_cast<unsigned char>(facts[i]))) ++i;
        const size_t b = i;
        while (i < facts.size() && !std::isspace(static_cast<unsigned char>(facts[i]))) ++i;
        if (b == i) continue;   // no token here (runs of whitespace)
        const std::string tok = facts.substr(b, i - b);
        const size_t eq = tok.find('=');
        if (eq == std::string::npos || eq == 0) {   // the parser: `if not eq or not k: continue`
            ++out.dropped;
            continue;
        }
        out.kv.emplace_back(tok.substr(0, eq), tok.substr(eq + 1));
    }
    return out;
}

// The parser's int(v) path: all digits after an optional leading '-' (v.lstrip("-").isdigit()).
bool all_digits(const std::string& v) {
    const size_t i = (!v.empty() && v[0] == '-') ? 1 : 0;
    return i < v.size() && v.find_first_not_of("0123456789", i) == std::string::npos;
}

// The parser's string path's consumer: /metrics reads the non-int values as numbers.  True only when
// the WHOLE token converts (no trailing garbage).
bool parses_as_double(const std::string& s, double* out) {
    try {
        size_t pos = 0;
        const double v = std::stod(s, &pos);
        if (pos != s.size()) return false;
        if (out != nullptr) *out = v;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

// Spin for at least `d` - the clock test's only timing need: the bracketed steps must carry real
// duration, so the emitted seconds are not zeros.
void spin_at_least(std::chrono::microseconds d) {
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - t0 < d) std::this_thread::yield();
}

}  // namespace

int main() {
    const std::thread::id caller = std::this_thread::get_id();

    // ---- jobs run OFF the caller's thread, and completions come back to it -----------------------
    {
        CountingWorker cw;
        MemWorker w(cw.handler(), /*depth=*/64);
        check(w.running(), "the worker is running after it is built");
        check(cw.thread.load() == caller || cw.thread.load() == std::thread::id{},
              "nothing has run yet (the queue was empty)");

        const bool posted = w.post(back_job(11, 4096));
        check(posted, "post() accepted the job");
        check(wait_for([&] { return cw.ran.load() == 1; }), "the job ran");
        check(cw.thread.load() != caller, "the job ran on the WORKER's thread, not the caller's");

        Completion out[8];
        const size_t n = w.drain(out, 8);
        check(n == 1, "exactly one completion came back to the serve loop");
        check(n == 1 && out[0].kind == JobKind::back && out[0].conv == 11 && out[0].ok &&
                      out[0].done == 4096,
              "the completion carries the job's identity and what was done");
        check(w.drain(out, 8) == 0, "draining again is empty (non-blocking)");

        check(w.posted() == 1 && w.done() == 1 && w.dropped() == 0, "the worker's counters agree");
    }

    // ---- the stall counter moves ONLY when the watermark is crossed ------------------------------
    {
        CountingWorker cw;
        MemWorker w(cw.handler(), /*depth=*/64);
        PregrowGate gate(&w, /*watermark_cells=*/4096);

        // Steady state: the backing is far past the watermark and the window fits.  One compare, no
        // post, no stall (ARCH 2.4: "The only per-row costs are the comparisons").
        GrowthCheck r = gate.check(1, Where::device, 0, /*pos=*/0, /*window=*/100, /*backed_hi=*/100000);
        check(r == GrowthCheck::kBacked, "steady state: the row is backed, nothing posted");
        check(gate.posts() == 0, "steady state: no back job posted");
        check(gate.grow_stall_total() == 0, "steady state: no stall counted");

        // Under the watermark but the window still fits: the ask goes out, the step still runs.
        // A POST is not a stall - the backing is ahead, this keeps it ahead.
        r = gate.check(1, Where::device, 0, /*pos=*/99000, /*window=*/100, /*backed_hi=*/100000);
        check(r == GrowthCheck::kPosted, "under the watermark: a back job was posted");
        check(gate.posts() == 1, "under the watermark: exactly one post");
        check(gate.grow_stall_total() == 0, "under the watermark: still NO stall (the backing is ahead)");
        check(wait_for([&] { return cw.ran.load() == 1; }), "the posted back job ran on the worker");

        // The window does not fit what is backed: THIS is the stall, and it is counted.
        r = gate.check(1, Where::device, 0, /*pos=*/99950, /*window=*/100, /*backed_hi=*/100000);
        check(r == GrowthCheck::kStall, "the window does not fit: the step WAITS");
        check(gate.grow_stall_total() == 1, "the window does not fit: the stall is counted once");
        check(gate.posts() == 2, "the stall still asked for more backing (the ask is not the stall)");

        // A row past the watermark again: no post, and the counter did not move again.
        r = gate.check(1, Where::device, 0, /*pos=*/0, /*window=*/100, /*backed_hi=*/100000);
        check(r == GrowthCheck::kBacked, "back to steady state: backed, no post");
        check(gate.grow_stall_total() == 1, "the stall counter did not move for a backed row");

        // A null worker: the compare and the stall figure still work, nothing is posted.
        PregrowGate alone(nullptr, 4096);
        const GrowthCheck a = alone.check(2, Where::device, 0, 0, 100, 100000);
        check(a == GrowthCheck::kBacked, "no worker attached: a backed row is still backed");
        const GrowthCheck s = alone.check(2, Where::device, 0, 99990, 100, 100000);
        check(s == GrowthCheck::kStall, "no worker attached: a row that does not fit still stalls");
        check(alone.posts() == 0, "no worker attached: nothing is posted");
        check(alone.grow_stall_total() == 1, "no worker attached: the stall still counts");
    }

    // ---- a full queue drops rather than blocking the step ----------------------------------------
    {
        // A handler that never finishes: the queue fills, and post() must keep returning.
        std::atomic<bool> release{false};
        std::atomic<int> entered{0};
        MemWorker w([&](const Job& j) {
            ++entered;
            while (!release.load()) std::this_thread::yield();
            return Completion{j.kind, j.conv, true, j.cells, j.seq};
        },
                    /*depth=*/4);
        check(w.post(back_job(1, 1)), "the first job was posted");
        check(wait_for([&] { return entered.load() == 1; }), "the first job took the worker");
        for (int i = 0; i < 4; ++i) check(w.post(back_job(1, 1)), "the queue takes its bound");
        check(!w.post(back_job(1, 1)), "a FULL queue refuses rather than blocking the step");
        check(w.dropped() == 1, "the refused post is counted as dropped");
        release.store(true);
    }

    // ---- shutdown DRAINS: every job already posted runs before the thread joins ------------------
    {
        std::atomic<int> ran{0};
        std::vector<Completion> seen;
        {
            MemWorker w([&](const Job& j) {
                ++ran;
                return Completion{j.kind, j.conv, true, j.cells, j.seq};
            },
                        /*depth=*/256);
            for (int i = 0; i < 200; ++i) w.post(back_job(static_cast<ConvId>(i), i));
            check(w.posted() == 200, "all 200 jobs were posted");
            w.stop();   // drains: the thread does not join until the queue is empty
            check(ran.load() == 200, "shutdown DRAINED: all 200 posted jobs ran before the join");
            check(!w.running(), "the worker is stopped after stop()");
            Completion out[256];
            const size_t n = w.drain(out, 256);
            check(n == 200, "the drained jobs' completions survived the shutdown");
            seen.assign(out, out + n);
            check(!w.post(back_job(1, 1)), "a stopped worker refuses new jobs");
        }
        // The completions are the caller's now: every job's identity came back.
        bool all = seen.size() == 200;
        for (const Completion& c : seen)
            if (!c.ok || c.kind != JobKind::back) all = false;
        check(all, "every completion came back ok and of the job's kind");
    }

    // ---- the arena's ensure runs on the WORKER's thread (ARCH 5.6; gpu::fake) --------------------
    {
        maya::gpu::fake::Config fc;
        fc.device_count = 1;
        fc.numa_nodes = 1;
        fc.node_bytes = 1ull << 30;
        fc.pinned_cap_bytes = 0;
        maya::gpu::fake::configure(fc);

        RejectBackend backend;
        Ledger ledger(backend);
        HostArenaConfig ac;
        ac.chunk_bytes = 16ull << 20;   // small enough to allocate in a test
        ac.mode = HostArenaMode::shared;
        HostArenaOps ops;
        ops.alloc = [](size_t bytes, int) { return std::malloc(bytes == 0 ? 1 : bytes); };
        ops.free = [](void* p, size_t) { std::free(p); };
        ops.reg = [](void* p, size_t bytes, int node) {
            return maya::gpu::fake::host_register(p, bytes, node) == maya::gpu::fake::kSuccess;
        };
        ops.unreg = [](void* p) { return maya::gpu::fake::host_unregister(p) == maya::gpu::fake::kSuccess; };
        HostArena arena(&ledger, std::move(ops), ac);

        std::atomic<std::thread::id> ensure_thread{};
        std::atomic<int> ensures{0};
        MemWorker w([&](const Job& j) {
            if (j.kind == JobKind::arena_ensure) {
                ensure_thread.store(std::this_thread::get_id());
                ++ensures;
                if (j.ptr != nullptr && j.grain > 0) {
                    // the range shape, PIECES mode
                    const HostArena::RangeEnsure r = arena.ensure_ahead(j.ptr, j.bytes, j.grain);
                    const bool ok = r == HostArena::RangeEnsure::registered ||
                                    r == HostArena::RangeEnsure::already;
                    return Completion{j.kind, j.conv, ok, ok ? (int64_t) j.bytes : 0, j.seq};
                }
                // the chunk shape: keep `node` registered past its watermark
                const int added = arena.ensure_ahead(j.node, j.bytes);
                return Completion{j.kind, j.conv, added > 0, added, j.seq};
            }
            return Completion{j.kind, j.conv, false, 0, j.seq};
        },
                    /*depth=*/16);

        const uint64_t before = maya::gpu::fake::register_count();
        check(before == 0, "the fake has registered nothing yet");

        // The chunk shape: keep node 0 registered one chunk past its watermark.
        const Job j = arena_ensure_chunk_job(/*node=*/0, /*backed_bytes=*/0, /*conv=*/5);
        check(w.post(j), "the arena-ensure job was posted");
        check(wait_for([&] { return arena.chunk_count(0) >= 1; }), "the arena took a chunk for node 0");
        check(ensure_thread.load() != caller, "HostArena::ensure_ahead ran on the WORKER's thread");
        check(maya::gpu::fake::register_count() > before, "the DMA registration happened (off the step)");

        Completion out[4];
        check(w.drain(out, 4) == 1, "the arena's ensure posted its completion back");
        check(out[0].kind == JobKind::arena_ensure && out[0].conv == 5 && out[0].ok,
              "the completion is the arena's and says what it did");

        // The range shape, PIECES mode: the safe range shape the builder exists for.  Wait on the
        // arena's own recorded prefix, not on the handler's counter (which moves before the work).
        std::vector<uint8_t> range(64 * 1024, 0);
        arena.adopt_range(0, range.data(), range.size());
        const Job rj = arena_ensure_range_job(range.data(), range.size(), /*grain=*/4096, /*conv=*/6);
        check(w.post(rj), "the range-shape ensure job was posted");
        check(wait_for([&] { return arena.adopted_registered(range.data()) == range.size(); }),
              "the range shape registered the whole adopted extent");
        check(ensure_thread.load() != caller, "the range shape also ran on the worker's thread");
        check(arena.is_backed(range.data(), range.size()),
              "the adopted range's registration is now ahead of need (is_backed says so)");
    }

    // ---- StepHostClock's INFO facts: the keys and values serve/server.py folds into /metrics (M1) ------
    // The fact string is the contract with the server's INFO parser (parse_info_facts mirrors it):
    // the engine prints "INFO " + these tokens at the emission point, the server keeps every
    // k=v token and drops anything malformed WITHOUT an error (serve/server.py:1886-1891), and
    // serve/server.py:7026 spreads the info keys into the /metrics engine section.  A malformed fact
    // would therefore drop from /metrics silently (OBS-3), so the keys, the values and the shape are
    // pinned here - before the emission point is wired into the engine.
    {
        PregrowGate gate(nullptr, 4096);
        // One stall through the null-worker gate, so the stall fact has a nonzero figure to carry.
        const GrowthCheck backed = gate.check(1, Where::device, 0, /*pos=*/0, /*window=*/100, /*backed_hi=*/100);
        check(backed == GrowthCheck::kBacked, "facts: a backed row is backed (no worker attached)");
        const GrowthCheck stalled = gate.check(1, Where::device, 0, /*pos=*/99990, /*window=*/100, /*backed_hi=*/100);
        check(stalled == GrowthCheck::kStall && gate.grow_stall_total() == 1,
              "facts: the row that does not fit stalls and counts once");

        StepHostClock clock;

        // No gate handed in: exactly the two step-class facts, and nothing else.
        const ParsedFacts fresh = parse_info_facts(clock.info_facts());
        check(fresh.dropped == 0, "facts: no token is dropped by the server's parser (none lacks '=')");
        check(fresh.kv.size() == 2, "facts: a fresh clock emits exactly the two step-class facts");
        // The keys carry the SPEC metric names (PERF-9: "/metrics reports saguaro_step_host_seconds
        // and saguaro_grow_stall_total"): the server spreads the info keys into /metrics verbatim, so
        // the contract is met by NAME, not only by value (the review's INFO-1).
        check(fresh.kv.size() == 2 && fresh.kv[0].first == "saguaro_step_host_seconds_decode" &&
                      fresh.kv[1].first == "saguaro_step_host_seconds_prefill",
              "facts: the keys are the SPEC names, per step class (saguaro_step_host_seconds_*)");
        double dsec = 0.0, psec = 0.0;
        check(fresh.kv.size() == 2 && parses_as_double(fresh.kv[0].second, &dsec) &&
                      parses_as_double(fresh.kv[1].second, &psec) &&
                      dsec == clock.seconds(StepClass::decode) && psec == clock.seconds(StepClass::prefill),
              "facts: the values are the clock's own seconds (whole tokens parse as doubles)");

        // With a gate: the stall total rides along as an INTEGER - the parser's int(v) path (all
        // digits) is how /metrics gets a number rather than a string for it.
        const ParsedFacts with_gate = parse_info_facts(clock.info_facts(&gate));
        check(with_gate.dropped == 0, "facts: the gate's fact survives the parser too");
        check(with_gate.kv.size() == 3 && with_gate.kv[2].first == "saguaro_grow_stall_total",
              "facts: the third key is saguaro_grow_stall_total (the SPEC name, PERF-9)");
        check(with_gate.kv.size() == 3 && all_digits(with_gate.kv[2].second) &&
                      with_gate.kv[2].second == std::to_string(gate.grow_stall_total()),
              "facts: saguaro_grow_stall_total carries the gate's counter, all digits (the parser's int path)");

        // The seconds facts track the bracketed steps: two decode steps and one prefill step of real
        // (spun) duration; an end() without a begin() is a no-op and counts nothing.
        for (int i = 0; i < 2; ++i) {
            clock.begin(StepClass::decode);
            spin_at_least(std::chrono::microseconds(50));
            clock.end(StepClass::decode);
        }
        clock.begin(StepClass::prefill);
        spin_at_least(std::chrono::microseconds(50));
        clock.end(StepClass::prefill);
        clock.end(StepClass::prefill);   // no begin: must not move the count
        check(clock.steps(StepClass::decode) == 2 && clock.steps(StepClass::prefill) == 1,
              "facts: the clock counted the bracketed steps (an unbracketed end counts nothing)");
        check(clock.seconds(StepClass::decode) > 0.0 && clock.mean_seconds(StepClass::decode) > 0.0,
              "facts: the decode seconds and mean are real figures, not zeros");
        const ParsedFacts after = parse_info_facts(clock.info_facts(&gate));
        double d2 = 0.0, p2 = 0.0;
        check(after.dropped == 0 && after.kv.size() == 3, "facts: still exactly three facts after stepping");
        // %.9f rounds to 9 decimals, so the round-trip through the string carries at most 5e-10.
        check(after.kv.size() == 3 && parses_as_double(after.kv[0].second, &d2) &&
                      parses_as_double(after.kv[1].second, &p2) &&
                      std::fabs(d2 - clock.seconds(StepClass::decode)) <= 1e-9 &&
                      std::fabs(p2 - clock.seconds(StepClass::prefill)) <= 1e-9 &&
                      d2 > 0.0 && p2 > 0.0,
              "facts: the emitted values are the clock's accumulated seconds (both classes)");
        // the Metal engine's form (the P3 exit's g3-metrics): the same three facts, the same names and order, from
        // the window's own counters - the server's parse keeps all three
        const ParsedFacts metal = parse_info_facts(step_info_facts(1.5, 0.25, 7));
        double md = 0.0, mp = 0.0;
        check(metal.dropped == 0 && metal.kv.size() == 3 && metal.kv[0].first == "saguaro_step_host_seconds_decode" &&
                  metal.kv[1].first == "saguaro_step_host_seconds_prefill" && metal.kv[2].first == "saguaro_grow_stall_total",
              "facts: step_info_facts carries the contract's three names in the clock's order");
        check(metal.kv.size() == 3 && parses_as_double(metal.kv[0].second, &md) && parses_as_double(metal.kv[1].second, &mp) &&
                  md == 1.5 && mp == 0.25 && metal.kv[2].second == "7" && all_digits(metal.kv[2].second),
              "facts: step_info_facts' values are the counters (the stall total an int for the parser)");
        const ParsedFacts same = parse_info_facts(clock.info_facts(&gate));
        const ParsedFacts mirror = parse_info_facts(step_info_facts(clock.seconds(StepClass::decode),
                                                                    clock.seconds(StepClass::prefill), gate.grow_stall_total()));
        check(same.kv == mirror.kv, "facts: the clock's facts and step_info_facts' are one format");
    }

    // ---- the engine's wiring: ONE handler over the arena and the VMM maps, all off the caller -------
    // PregrowWiring is item 3's engine half as a runtime component: the handler that turns a posted
    // job into the arena's ensure or the engine's VMM act.  Pinned here on gpu::fake: the acts run
    // on the WORKER's thread, the PREFIX shape is refused, and a wiring without a hook refuses
    // instead of losing (the step's growth then waits at the next compare, counted).
    {
        maya::gpu::fake::Config fc;
        fc.device_count = 1;
        fc.numa_nodes = 1;
        fc.node_bytes = 1ull << 30;
        fc.pinned_cap_bytes = 0;
        maya::gpu::fake::configure(fc);

        RejectBackend backend;
        Ledger ledger(backend);
        HostArenaConfig ac;
        ac.chunk_bytes = 16ull << 20;   // small enough to allocate in a test
        ac.mode = HostArenaMode::shared;
        HostArenaOps ops;
        ops.alloc = [](size_t bytes, int) { return std::malloc(bytes == 0 ? 1 : bytes); };
        ops.free = [](void* p, size_t) { std::free(p); };
        ops.reg = [](void* p, size_t bytes, int node) {
            return maya::gpu::fake::host_register(p, bytes, node) == maya::gpu::fake::kSuccess;
        };
        ops.unreg = [](void* p) { return maya::gpu::fake::host_unregister(p) == maya::gpu::fake::kSuccess; };
        HostArena arena(&ledger, std::move(ops), ac);

        // The engine's VMM acts, counted and thread-recorded: the hook must run on the worker.
        std::atomic<std::thread::id> vmm_thread{};
        std::atomic<int> vmm_calls{0};
        std::atomic<int64_t> vmm_cells{0};
        PregrowWiring wiring(arena, [&](const Job& j) {
            vmm_thread.store(std::this_thread::get_id());
            ++vmm_calls;
            vmm_cells += j.cells;
            return j.cells;   // the hook moved the job's cells
        },
                    /*depth=*/16);
        check(wiring.worker().running(), "wiring: the worker runs after the wiring is built");

        // The gate posts through the wiring: a back job under the watermark runs the VMM hook OFF
        // the caller's thread - the growth's VMM maps are on the `mem` thread (ARCH 2.3: mapping
        // new memory needs no quiet point).
        PregrowGate gate(&wiring.worker(), /*watermark_cells=*/4096);
        const GrowthCheck r = gate.check(7, Where::host_pinned, 0, /*pos=*/99000, /*window=*/100,
                                         /*backed_hi=*/100000);
        check(r == GrowthCheck::kPosted, "wiring: the watermark posts a back job through the wiring's worker");
        check(gate.grow_stall_total() == 0, "wiring: a post is not a stall");
        check(wait_for([&] { return vmm_calls.load() == 1; }), "wiring: the back job ran");
        check(vmm_thread.load() != caller, "wiring: the VMM hook ran on the WORKER's thread, not the caller's");
        check(vmm_cells.load() == gate.back_cells(), "wiring: the hook received the job's cells");
        Completion out[8];
        check(wiring.drain(out, 8) == 1, "wiring: the completion came back to the serve loop");
        check(out[0].kind == JobKind::back && out[0].conv == 7 && out[0].ok &&
                      out[0].done == gate.back_cells(),
              "wiring: the completion carries the job's identity and what the hook moved");

        // The chunk shape through the wiring's handler: node 0 gets a chunk, registered off the step.
        const uint64_t regs_before = maya::gpu::fake::register_count();
        check(wiring.post_arena_ensure_chunk(/*node=*/0, /*backed_bytes=*/0, /*conv=*/9),
              "wiring: the chunk-shape ensure posted");
        check(wait_for([&] { return arena.chunk_count(0) >= 1; }),
              "wiring: the chunk shape registered via the handler");
        check(maya::gpu::fake::register_count() > regs_before,
              "wiring: the chunk's DMA registration happened (off the step)");

        // The range shape, PIECES mode, through the wiring's handler: wait on the arena's own
        // recorded prefix, not on a counter that moves before the work.
        std::vector<uint8_t> range(64 * 1024, 0);
        arena.adopt_range(0, range.data(), range.size());
        check(wiring.post_arena_ensure_range(range.data(), range.size(), /*grain=*/4096, /*conv=*/10),
              "wiring: the range-shape ensure posted");
        check(wait_for([&] { return arena.adopted_registered(range.data()) == range.size(); }),
              "wiring: the range shape registered the whole adopted extent");
        check(arena.is_backed(range.data(), range.size()),
              "wiring: the adopted range's registration is ahead of need (is_backed says so)");

        // The PREFIX shape (grain == 0) is REFUSED by the handler - it cycles a standing
        // registration and can move device aliases, so it must NEVER run on the worker (the
        // engine's qsa_host_arena_ensure keeps it on the caller's thread under the pool gate).
        const uint64_t regs_pre_prefix = maya::gpu::fake::register_count();
        check(wiring.post_arena_ensure_range(range.data(), range.size(), /*grain=*/0, /*conv=*/11),
              "wiring: the prefix-shape job posts (the refusal is the handler's)");
        check(wait_for([&] { return wiring.worker().done() == 4; }), "wiring: all four jobs ran");
        Completion p[8];
        const size_t pn = wiring.drain(p, 8);   // the back job's completion was drained above: three remain
        check(pn == 3, "wiring: the chunk, range and prefix completions came back");
        bool prefix_refused = false;
        for (size_t i = 0; i < pn; ++i)
            if (p[i].conv == 11) prefix_refused = !p[i].ok && p[i].kind == JobKind::arena_ensure;
        check(prefix_refused, "wiring: the PREFIX shape (grain == 0) was REFUSED by the handler");
        check(maya::gpu::fake::register_count() == regs_pre_prefix,
              "wiring: the refused PREFIX shape registered nothing");

        // No VMM hook: the wiring is arena-only - back/unback/remap jobs are refused, not lost.
        {
            PregrowWiring bare(arena, nullptr, /*depth=*/8);
            check(bare.worker().post(back_job(3, 4096)), "wiring (no hook): the back job posts");
            check(wait_for([&] { return bare.worker().done() == 1; }), "wiring (no hook): the job ran");
            Completion b[4];
            check(bare.worker().drain(b, 4) == 1 && b[0].kind == JobKind::back && !b[0].ok &&
                          b[0].conv == 3,
                  "wiring (no hook): the back job is REFUSED (ok=false), not lost - the step's growth waits, counted");
        }
    }

    std::printf("mem_worker_test: %d checks passed\n", checks);
    return 0;
}