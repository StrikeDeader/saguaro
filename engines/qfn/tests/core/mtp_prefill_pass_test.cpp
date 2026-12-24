// tests/core/mtp_prefill_pass_test.cpp - issue #31: the MTP drafter's prompt pass never replays a graph through a
// host-copy alias a prefix remap killed (include/saguaro_qfn/core/mtp_prefill_pass.hpp; header-only, CPU, no GPU).
//
// A fake prefix-mode pool (the Windows P40's P124e path: every grow re-registers the prefix and the device alias
// MOVES, bumping the pool epoch through the real HostGate) and a fake drafter holding graphs that bake the alias
// they were captured at, stamped with the real fold (qsa_host_epoch_fold_step's seed and step).  The schedule is the
// report's: the copy backs 32768 cells at load, the graphs are captured (prepare_prefill), a 3,929-token prompt,
// then a 35,030-token prompt whose admit grows the copy to 65536 cells, read in five even chunks of 7168 rows with
// the drafter's window elision (only the last chunk, from 28,672, reaches the window).
//   1. every group the pass launches replays the LIVE alias, and every cell it writes is inside the registration;
//   2. the report's case fails without the pass's prepare (the old loop: the last chunk replays the dead alias);
//   3. a remap landing between a group's capture and its launch (another thread's give-back) is re-captured;
//   4. a capture joining a stale set keeps its stamp (a round capture after the remap must not vouch for the
//      prefill graphs), and a drop re-stamps;
//   6-7. review S1: a refused grow or a refused launch skips the pass and the request is answered;
//   8. the group records both prefill loops build, positions with rope_off.
// It tests the header MtpDrafter::prefill drives, not mtp.cpp's wiring of it (no GPU-less MtpDrafter).
#include "saguaro_qfn/core/mtp_prefill_pass.hpp"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>

namespace core = strata::core;
namespace pass = strata::core::mtp_prefill_pass;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-86s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

constexpr int64_t kStep = 32768;   // host_step_pages' default: the start and the step are one resident window
constexpr int kMaxT = 8;           // the verify window's rows (kVerifyMaxT): the drafter's group size
constexpr int kTries = 3;          // MtpDrafter::kHostRecaptureTries

// one prefix-mode pool: a grow re-registers and the alias moves (layer.cpp host_prefix_reregister_locked + the
// epoch bump qsa_host_grow makes under the exclusive hold when an alias moved)
struct Pool {
    core::HostGate gate;
    uint64_t alias = 0;   // the device base the kernels must use now (0: nothing registered)
    uint64_t next = 0x1000;
    int64_t backed = 0;
    int64_t cap = 0;   // SAGUARO_KV_HOST_MIB's model: a grow past it is refused (0: none)
    void grow(int64_t cells) {
        const int64_t target = (cells + kStep - 1) / kStep * kStep;
        if (target <= backed || (cap > 0 && target > cap)) return;
        core::host_gate_lock(gate);
        const bool moved = alias != 0;
        alias = next;
        next += 0x1000;
        backed = target;
        gate.backed.store(backed);
        core::host_gate_unlock(gate, moved);
    }
};

// the drafter's graph set as MtpDrafter keeps it: one stamp for every graph, each graph the alias it baked
struct Drafter {
    Pool& pool;
    std::map<int, uint64_t> graph;
    uint64_t stamp = core::kHostEpochNone;
    int bad_alias = 0, bad_cells = 0, launches = 0, captures = 0;
    std::function<void()> after_capture;   // test 3: a give-back right after a capture
    bool storm = false;                    // test 6: a give-back after EVERY capture (every gated try loses)
    explicit Drafter(Pool& p) : pool(p) {}
    uint64_t now() const { return core::host_epoch_fold_step(core::kHostEpochFoldSeed, core::host_gate_epoch(pool.gate)); }
    bool stale() const { return core::host_graph_stale(stamp, now()); }
    void drop() {
        graph.clear();
        stamp = now();
    }
    bool capture(int T) {
        if (graph.count(T) != 0) return true;
        stamp = pass::stamp_on_capture(stamp, now());
        graph[T] = pool.alias;
        ++captures;
        if (after_capture) {
            auto f = std::move(after_capture);
            after_capture = nullptr;
            f();
        }
        if (storm) pool.grow(pool.backed + 1);
        return true;
    }
    bool prepare(int64_t end_cell) {   // MtpDrafter::prefill's prepare: host_graphs_prepare(grow, stale, drop)
        return core::host_graphs_prepare([&] {
            if (pool.backed < end_cell) pool.grow(end_cell);
            return pool.backed >= end_cell;
        }, [&] { return stale(); }, [&] { drop(); });
    }
    bool launch(int64_t cell0, int64_t c, int T) {
        ++launches;
        if (graph[T] != pool.alias) ++bad_alias;        // the replay writes through a dead registration: the fault
        if (cell0 + c + T > pool.backed) ++bad_cells;   // past the registered prefix
        return true;
    }
    pass::Result chunk(int64_t n, int64_t cell0, int64_t first_needed, bool with_prepare = true) {
        return pass::run(
            n, cell0, kMaxT, first_needed, kTries,
            [&](int64_t e) { return with_prepare ? prepare(e) : true; }, [&](int T) { return capture(T); },
            [&](auto&& f) {
                core::HostGateGuard g(&pool.gate);
                f();
            },
            [&] { return with_prepare ? stale() : false; }, [&](int T) { drop(); return capture(T); },
            [&](int64_t c, int T) { return launch(cell0, c, T); }, [](int64_t, int) { return true; });
    }
};

// the serve read: equal chunks of at most `chunk` rows rounded up to 1024 (the log's 7168 x 4 + the tail)
template <class F>
void read_prompt(int64_t rows, int64_t chunk, F&& f) {
    const int64_t k = (rows + chunk - 1) / chunk;
    const int64_t even = ((rows + k - 1) / k + 1023) / 1024 * 1024;
    for (int64_t p0 = 0; p0 < rows; p0 += even) f(p0, std::min(even, rows - p0));
}

// the report's run: load, the 3,929-token prompt, the 35,030-token prompt (the admit grows the copy first)
void report_run(Drafter& d, int64_t window, bool with_prepare, int64_t* first_chunk_run = nullptr) {
    d.pool.grow(kStep);                           // load: the host copy backs 32768 cells
    for (int T = 1; T <= kMaxT; ++T) d.capture(T);   // prepare_prefill: every group graph captured
    const int64_t n1 = 3929, n2 = 35030;
    d.pool.grow(n1);                              // session_slot_fit: covered, nothing moves
    read_prompt(n1 - 1, 8192, [&](int64_t p0, int64_t T) {
        (void) d.chunk(T, p0, core::mtp_elision::first_needed(window, n1), with_prepare);
    });
    d.pool.grow(n2 + 64);                         // the next admit: 65536 cells, the prefix re-registered, alias moved
    int64_t first = -1;
    read_prompt(n2 - 1, 8192, [&](int64_t p0, int64_t T) {
        const int before = d.launches;
        (void) d.chunk(T, p0, core::mtp_elision::first_needed(window, n2), with_prepare);
        if (first < 0 && d.launches > before) first = p0;
    });
    if (first_chunk_run != nullptr) *first_chunk_run = first;
}
}  // namespace

int main() {
    std::printf("mtp_prefill_pass_test\n");
    {   // 1. the report's schedule with the pass as the engine runs it
        Pool pool;
        Drafter d(pool);
        int64_t first = -1;
        report_run(d, 4096, true, &first);
        check(pool.backed == 65536, "the admit grew the drafter's copy to 65536 cells (one re-registration)");
        check(first == 28672, "only the last chunk (from 28,672) reaches the drafter's window");
        check(d.launches > 0 && d.bad_alias == 0, "every prefill group replays the live alias after the remap");
        check(d.bad_cells == 0, "every cell the pass writes is inside the registered prefix");
        check(!d.stale(), "the set is current after the pass");
    }
    {   // 1b. an unbounded window: every chunk runs, the first one after the remap included
        Pool pool;
        Drafter d(pool);
        report_run(d, 0, true);
        check(d.bad_alias == 0 && d.bad_cells == 0, "an unbounded window: no group replays a dead alias");
    }
    {   // 2. the loop before #31: no prepare, no stale check -> the dead alias (the illegal memory access)
        Pool pool;
        Drafter d(pool);
        report_run(d, 4096, false);
        check(d.bad_alias > 0, "without the prepare the last chunk replays the dead alias (the #31 fault, reproduced)");
    }
    {   // 3. a give-back between a group's capture and its launch: re-captured outside the gate, launched live
        Pool pool;
        Drafter d(pool);
        pool.grow(kStep);
        d.after_capture = [&] { pool.grow(kStep + 1); };   // another thread's grow lands right after the capture
        const pass::Result r = d.chunk(16, 100, 0);
        check(r == pass::Result::kOk, "a remap between capture and launch: the pass completes");
        check(d.bad_alias == 0 && d.captures >= 2, "... and the group was re-captured at the live alias");
    }
    {   // 4. stamp_on_capture: a capture joining a stale set keeps the set stale
        Pool pool;
        Drafter d(pool);
        pool.grow(kStep);
        d.capture(1);                    // a prefill graph at alias A
        pool.grow(2 * kStep);            // remap: alias B, epoch bump
        d.capture(5);                    // a round graph captured later, before any check
        check(d.stale(), "a capture after a remap does not vouch for the older graphs (the set stays stale)");
        check(d.prepare(2 * kStep) && !d.stale() && d.graph.empty(), "the next prepare drops the set and re-stamps");
        check(pass::stamp_on_capture(core::kHostEpochNone, 7) == 7, "an empty stamp takes the fold");
        check(pass::stamp_on_capture(7, 7) == 7 && pass::stamp_on_capture(7, 9) == 7, "a current stamp stays, a stale one is kept");
    }
    {   // 5. nothing the window reaches: no prepare, no launch
        Pool pool;
        Drafter d(pool);
        bool prepared = false;
        const pass::Result r = pass::run(
            100, 0, kMaxT, 1000, kTries, [&](int64_t) { prepared = true; return true; }, [](int) { return true; },
            [](auto&& f) { f(); }, [] { return false; }, [](int) { return true; },
            [&](int64_t, int) { ++d.launches; return true; }, [](int64_t, int) { return true; });
        check(r == pass::Result::kOk && !prepared && d.launches == 0, "a chunk wholly before the window does nothing");
    }
    {   // 6. review S1: the copy cannot be backed (a cap / RAM refusal) -> the pass is skipped, the request goes on
        Pool pool;
        Drafter d(pool);
        pool.grow(kStep);
        pool.cap = kStep;
        for (int T = 1; T <= kMaxT; ++T) d.capture(T);
        const pass::Result r = d.chunk(6357, 28672, 0);
        check(r == pass::Result::kSkipped && d.launches == 0, "a refused grow: nothing launched past the registration");
        check(pass::request_continues(r), "... and the request is answered (drafting skipped for those cells)");
    }
    {   // 7. review S1: every gated try loses to a give-back -> refused, the request goes on
        Pool pool;
        Drafter d(pool);
        pool.grow(kStep);
        d.storm = true;
        const pass::Result r = d.chunk(16, 100, 0);
        check(r == pass::Result::kRefused && d.bad_alias == 0, "a give-back storm: refused, no dead alias replayed");
        check(pass::request_continues(r), "... and the request is answered");
        check(!pass::request_continues(pass::Result::kFailed), "a CUDA failure still ends the request");
    }
    {   // 8. the group records (both prefill loops): cell, cell + 1, (cell + 1) / 4, cell + 1, positions + rope_off
        int32_t tk[3], st[12], ps[6];
        const int32_t nxt[3] = {7, 8, 9};
        pass::fill_records(tk, st, ps, 3, 300000, nxt, 2, 1 << 21);
        check(tk[0] == 7 && tk[2] == 9 && st[4] == 300001 && st[5] == 300002 && st[6] == 300002 / 4 && st[7] == 300002,
              "the records: tokens and step rows");
        check(ps[0] == 300000 + (1 << 21) && ps[5] == 300002 + (1 << 21),
              "the positions carry rope_off (the YaRN level past 262K; E-4 left it out)");
        pass::fill_records(tk, st, ps, 1, 5, nxt, 2, 0);
        check(ps[0] == 5 && ps[1] == 5, "rope_off 0: plain positions");
    }
    if (g_fail != 0) {
        std::printf("FAIL: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
