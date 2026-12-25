// P125z2 unit test (no GPU): the elastic host pool's enqueue gate never lets an enqueue overlap the
// exclusive give-back section; the epoch check marks a captured graph stale exactly after a bump; and the
// backed bound (Part 2) accepts exactly the row ranges the registration covers. Pure structs - a HostGate
// is atomics, qsa_host_write_covers is one compare.
#include "saguaro_qfn/core/layer.hpp"
#include "saguaro_qfn/core/host_gate.hpp"
#include "saguaro_qfn/core/host_ring.hpp"

#include <atomic>
#include <cstdio>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <vector>

using strata::core::HostGate;
using strata::core::kHostGateExclusive;
using strata::core::kHostGateReaders;

static std::atomic<int> g_failures{0};
static void check(bool ok, const char* what) {
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

// 1. The ordering: readers (enqueue side) and an exclusive holder (grow/trim side) never overlap.
static void ordering_test() {
    constexpr int kReaders = 4, kWriters = 2, kIters = 3000;
    HostGate g;
    std::atomic<int> violations{0};
    std::atomic<long long> enters{0};
    std::atomic<bool> excl_section{false};   // set while the exclusive holder is INSIDE its section
    std::vector<std::thread> th;
    for (int r = 0; r < kReaders; ++r) {
        th.emplace_back([&] {
            for (int i = 0; i < kIters; ++i) {
                strata::core::host_gate_enter(g);
                // an enqueue that started must never see the exclusive holder in its section (the holder
                // only gets in after every reader left - that is the P125z2 invariant). seq_cst so the oracle
                // is sound off x86 too (finding: the relaxed flags relied on TSO).
                if (excl_section.load(std::memory_order_seq_cst)) ++violations;
                ++enters;
                strata::core::host_gate_leave(g);
            }
        });
    }
    for (int w = 0; w < kWriters; ++w) {
        th.emplace_back([&] {
            for (int i = 0; i < kIters / 50; ++i) {
                strata::core::host_gate_lock(g);   // the grow/trim side takes it exclusive
                excl_section.store(true, std::memory_order_seq_cst);
                if ((g.lk.load(std::memory_order_seq_cst) & kHostGateReaders) != 0) ++violations;
                excl_section.store(false, std::memory_order_seq_cst);
                strata::core::host_gate_unlock(g, /*bump=*/true);
                std::this_thread::yield();
            }
        });
    }
    for (auto& t : th) t.join();
    check(violations.load() == 0, "no enqueue overlaps the exclusive hold");
    check(enters.load() == (long long)kReaders * kIters, "every enqueue completed (no lost wakeup)");
    check((g.lk.load(std::memory_order_relaxed) & kHostGateExclusive) == 0, "no exclusive hold left held");
    check((g.lk.load(std::memory_order_relaxed) & kHostGateReaders) == 0, "no reader count left over");
}

// 2. The epoch: every bump (with the exclusive release) is exactly what marks a graph stale.
static void epoch_test() {
    HostGate g;
    strata::core::QsaState st;
    st.host_elastic = 0;
    st.host_gate = &g;
    // stamps are one-state folds (what the drafter and every fold site take), never the raw epoch: a fresh
    // pool's raw epoch is 0 = kHostEpochNone, and a graph stamped with it would never be found stale (nit 8)
    auto stamp = [&] { return strata::core::qsa_host_epoch_fold_step(&st, strata::core::kHostEpochFoldSeed); };
    check(strata::core::host_gate_epoch(g) == 0 && stamp() != strata::core::kHostEpochNone,
          "a fresh pool (raw epoch 0) still stamps a real value");
    const uint64_t e0 = stamp();
    uint64_t captured = e0;
    check(!strata::core::host_graph_stale(captured, e0), "a fresh capture is current");
    strata::core::host_gate_lock(g);
    strata::core::host_gate_unlock(g, true);      // a remap: bump (the pool's FIRST bump)
    const uint64_t e1 = stamp();
    check(e1 != e0, "the epoch moved");
    check(!strata::core::host_graph_stale(strata::core::kHostEpochNone, e1), "a dropped (never stamped) set is not stale");
    st.host_gate = nullptr;
    const uint64_t none = stamp();
    st.host_gate = &g;
    check(none == strata::core::kHostEpochFoldSeed && none != e0, "a pool appearing under a captured set moves its stamp");
    check(strata::core::host_graph_stale(captured, e1), "the captured epoch is stale after the bump");
    check(strata::core::host_epoch_ensure(captured, e1), "ensure recaptures (reports the change)");
    check(!strata::core::host_epoch_ensure(captured, e1), "and reports nothing twice (a recaptured set stands)");
    check(captured == e1 && !strata::core::host_graph_stale(captured, e1), "recaptured is current again");
    strata::core::host_gate_lock(g);
    strata::core::host_gate_unlock(g, false);     // an unregister of bytes nobody could write to
    check(stamp() == e1, "a release without a bump keeps the epoch");
    // review #12 nit 6: the state fold and the raw-epoch fold are ONE formula from ONE seed
    {
        HostGate g2;
        g2.epoch.store(7);
        strata::core::QsaState a, b, c;
        a.host_gate = &g;
        c.host_gate = &g2;   // b: no pool (skipped by the state fold, as session_host_epoch skips it)
        const strata::core::QsaState* sts[3] = {&a, &b, &c};
        const uint64_t raw[2] = {strata::core::host_gate_epoch(g), 7};
        check(strata::core::qsa_host_epoch_fold(sts, 3) == strata::core::host_epoch_fold(raw, 2),
              "the state fold and the raw fold agree (one seed, one step)");
        check(strata::core::qsa_host_epoch_fold(nullptr, 0) == strata::core::kHostEpochFoldSeed,
              "the empty fold is the seed");
    }
    const uint64_t f0 = strata::core::host_epoch_fold(nullptr, 0);
    const uint64_t one[1] = {e1};
    check(strata::core::host_epoch_fold(one, 1) != f0, "a pool with an epoch moves the fold");
}

// 3. The Part-2 bound: rows up to `end_cell` are writable exactly while they are inside `backed`.
static void bound_test() {
    HostGate g;
    g.backed.store(100, std::memory_order_relaxed);
    strata::core::QsaState st;
    st.host_elastic = 7;
    st.host_gate = &g;
    check(strata::core::qsa_host_write_covers(st, 100), "rows up to the backed end are covered");
    check(!strata::core::qsa_host_write_covers(st, 101), "one row past it is not");
    check(!strata::core::qsa_host_write_covers(st, 1000), "far past it is not");
    st.host_gate = nullptr;
    check(strata::core::qsa_host_write_covers(st, 1LL << 40), "a pinned-whole copy is always covered");
}

// 4. Nested reader entry (finding 2): the decode path takes a guard, then calls qsa_kv_resolve, which takes a
// guard on the SAME gate. If the inner entry spun on the exclusive bit while a give-back sat draining the outer
// count, the thread - and every later grow/trim behind `g_host_mu` - would wedge. The reader side is re-entrant
// per thread, so a nested enter returns at once even with the exclusive bit set (a give-back that arrived
// between the two entries), and the nested pair is ONE reader count that the OUTERMOST leave drops. Single-
// threaded and deterministic: a broken primitive spins here and the test hangs (the timeout is the signal).
static void nesting_test() {
    HostGate g;
    strata::core::host_gate_enter(g);                                          // the outer (decode) guard
    g.lk.fetch_or(kHostGateExclusive, std::memory_order_relaxed);              // a give-back set the bit, still draining
    strata::core::host_gate_enter(g);                                          // the inner (resolve) guard: no spin
    check((g.lk.load(std::memory_order_relaxed) & kHostGateReaders) == 1, "a nested pair is one reader count");
    strata::core::host_gate_leave(g);                                          // the inner leave keeps the outer hold
    check((g.lk.load(std::memory_order_relaxed) & kHostGateReaders) == 1, "the inner leave kept the reader count");
    strata::core::host_gate_leave(g);                                          // the outermost leave releases it
    check((g.lk.load(std::memory_order_relaxed) & kHostGateReaders) == 0, "the outermost leave dropped the count");
    g.lk.fetch_and(static_cast<uint64_t>(~kHostGateExclusive), std::memory_order_relaxed);   // clear the hand-set bit
    check(strata::core::host_gate_epoch(g) == 0, "no epoch moved in the nesting test");
}

// 5. More distinct gates than the inline hold list (finding 4): the widest real holds are one gate per
// elastic state (session.cpp) or per state per slot (verify.cpp) - dozens by construction - and a nested
// enter on a gate the thread holds but the list FAILED TO TRACK spins on the exclusive bit against the
// reader count that only this same thread can drop: an unbounded wedge, not "a wait". The list grows
// past its inline slots now, so this must return, not hang: a broken (capped) build times out (exit 124).
static void many_gates_test() {
    constexpr int kGates = 40;   // comfortably past the 8 inline slots
    HostGate gs[kGates];
    for (int i = 0; i < kGates; ++i) strata::core::host_gate_enter(gs[i]);   // one wide session-style hold
    check((gs[kGates - 1].lk.load(std::memory_order_relaxed) & kHostGateReaders) == 1, "gate 39 is held");
    gs[kGates - 1].lk.fetch_or(kHostGateExclusive, std::memory_order_relaxed);   // a give-back set the bit, draining
    strata::core::host_gate_enter(gs[kGates - 1]);   // the nested enter must return (the tail tracked it)
    check((gs[kGates - 1].lk.load(std::memory_order_relaxed) & kHostGateReaders) == 1,
          "a many-gate nested pair is still ONE reader count");
    strata::core::host_gate_leave(gs[kGates - 1]);   // inner leave: the outer count stays
    check((gs[kGates - 1].lk.load(std::memory_order_relaxed) & kHostGateReaders) == 1, "the inner leave kept it");
    strata::core::host_gate_leave(gs[kGates - 1]);   // outermost leave of this gate
    check((gs[kGates - 1].lk.load(std::memory_order_relaxed) & kHostGateReaders) == 0, "the outermost leave dropped it");
    gs[kGates - 1].lk.fetch_and(static_cast<uint64_t>(~kHostGateExclusive), std::memory_order_relaxed);
    for (int i = 0; i < kGates - 1; ++i) strata::core::host_gate_leave(gs[i]);   // gate 39 is already out; unwind the rest
    bool zero = true;
    for (int i = 0; i < kGates; ++i)
        if ((gs[i].lk.load(std::memory_order_relaxed) & kHostGateReaders) != 0) zero = false;
    check(zero, "every gate of the wide hold released exactly once (the pop-with-swap keeps slots true)");
    check(strata::core::host_gate_epoch(gs[0]) == 0, "no epoch moved in the many-gates test");
}

// 6. Review #12 F2: the writer sites read the Part-2 bound INSIDE the gate. A trim shrinks `backed` only under
// the exclusive hold, so a bound a reader read after entering stays true until it leaves - the enqueue cannot
// land past a registration that shrank after the check. (Read BEFORE the enter, it could.)
static void bound_inside_gate_test() {
    constexpr int kIters = 20000;
    HostGate g;
    g.backed.store(1000, std::memory_order_relaxed);
    strata::core::QsaState st;
    st.host_elastic = 0;
    st.host_gate = &g;
    std::atomic<bool> stop{false};
    std::atomic<int> moved{0};
    std::thread trimmer([&] {   // grow/trim flip the extent under the exclusive hold, as layer.cpp does
        for (int64_t i = 0; !stop.load(std::memory_order_relaxed); ++i) {
            strata::core::host_gate_lock(g);
            g.backed.store((i & 1) ? 1000 : 10, std::memory_order_release);
            strata::core::host_gate_unlock(g, /*bump=*/true);
            std::this_thread::yield();
        }
    });
    for (int i = 0; i < kIters; ++i) {
        strata::core::HostGateGuard hg(&g);                          // enter first ...
        const bool covers = strata::core::qsa_host_write_covers(st, 500);   // ... then the bound
        for (int k = 0; k < 8; ++k) std::this_thread::yield();      // the "enqueue"
        if (covers != (g.backed.load(std::memory_order_acquire) >= 500)) ++moved;
    }
    stop = true;
    trimmer.join();
    check(moved.load() == 0, "a bound checked inside the gate holds until the enqueue leaves");
}

// 7. The bound-fail latch (review #11 F5, untested until review #12 nit 7) and its re-arm on a widen (review #12
// F3). One ring entry per pool per epoch however often the check fails; a widen while the latch is set at the
// current epoch asks for a bump (graphs that baked the suppressed write must recapture), and the bump re-arms
// the latch so the next failure records again. A widen with no latched failure, or a publish that does not
// widen, asks for nothing (no churn).
static void latch_rearm_test() {
    namespace hr = strata::core::host_ring;
    HostGate g;
    g.backed.store(100, std::memory_order_relaxed);
    strata::core::QsaState st;
    st.host_elastic = 3;
    st.host_gate = &g;
    auto bound_fails = [] {   // kBoundFail entries among everything ever recorded that the ring still holds
        int n = 0;
        const uint64_t h = hr::count();
        for (uint64_t i = h > hr::kCapacity ? h - hr::kCapacity : 0; i < h; ++i) {
            hr::Event e;
            if (hr::host_ring_event(i, &e) && e.op == hr::kBoundFail && e.pool == 3) ++n;
        }
        return n;
    };
    const int f0 = bound_fails();
    check(!strata::core::host_backed_publish(g, 100), "a publish that does not widen asks for no bump");
    check(!strata::core::host_backed_publish(g, 120), "a widen with no latched failure asks for no bump");
    auto stamp = [&] { return strata::core::qsa_host_epoch_fold_step(&st, strata::core::kHostEpochFoldSeed); };
    const uint64_t captured = stamp();   // a graph captured now bakes the suppressed write
    for (int tok = 0; tok < 50; ++tok)                             // 50 tokens x the check, all past `backed`
        check(!strata::core::qsa_host_write_covers(st, 150 + tok), "rows past backed are not covered");
    check(bound_fails() == f0 + 1, "a failing check records ONE ring entry per pool per epoch, not per token");
    check(g.bound_fail_epoch.load() == strata::core::host_gate_epoch(g), "the latch holds the current epoch");
    check(!strata::core::host_backed_publish(g, 110), "a shrink never asks for the re-arm bump");
    check(strata::core::host_backed_publish(g, 400), "a widen with the latch set at this epoch asks for a bump");
    strata::core::host_gate_lock(g);                               // what qsa_host_grow does with the answer
    strata::core::host_gate_unlock(g, /*bump=*/true);
    check(strata::core::host_graph_stale(captured, stamp()),
          "the graph that baked the suppressed write is stale: it recaptures with the host write");
    check(strata::core::qsa_host_write_covers(st, 400), "the widened rows are covered");
    check(!strata::core::host_backed_publish(g, 500), "after the bump, a further widen asks for nothing more");
    check(!strata::core::qsa_host_write_covers(st, 600), "a new failure past the widened extent");
    check(bound_fails() == f0 + 2, "the bump re-armed the latch: the next failure records again");
}

// 8. Review #12 F1, the prepare order: a grow that moves an alias bumps the epoch; dropping BEFORE it (the old
// chain/prelaunch shape) left the graph captured at the pre-grow epoch to be refused at the gated launch, which
// the callers turned into an engine exit. host_graphs_prepare grows first and drops after, so the capture that
// follows stamps the post-grow epoch and the gated check passes.
static void prepare_order_test() {
    using strata::core::HostLaunch;
    HostGate g;
    uint64_t captured = 0;   // 0: never stamped (drop_host_graphs' sentinel)
    bool have_graph = false;
    auto capture = [&] { if (!have_graph) { captured = strata::core::host_gate_epoch(g); have_graph = true; } return true; };
    auto stale = [&] { return captured != 0 && strata::core::host_graph_stale(captured, strata::core::host_gate_epoch(g)); };
    auto drop = [&] { have_graph = false; captured = 0; };
    auto grow_moving_alias = [&] {   // qsa_host_grow's prefix path: exclusive, remap, bump
        strata::core::host_gate_lock(g);
        strata::core::host_gate_unlock(g, /*bump=*/true);
        return true;
    };
    strata::core::host_gate_lock(g);
    strata::core::host_gate_unlock(g, true);   // epoch 1: a stamp is non-zero from here
    capture();                                 // the chain graphs, captured once at prepare_chain
    check(!stale(), "the prepared graph is current");
    check(strata::core::host_graphs_prepare(grow_moving_alias, stale, drop), "prepare: the grow succeeded");
    capture();
    check(!stale(), "grow -> drop -> capture: the graph is stamped after the grow's own bump");
    bool launched = false;
    const HostLaunch r = strata::core::host_gated_launch(
        3, [&](auto&& f) { strata::core::HostGateGuard hg(&g); f(); }, stale,
        [&] { drop(); return capture(); }, [&] { launched = true; return true; });
    check(r == HostLaunch::kLaunched && launched, "the gated launch after a self-inflicted bump goes through");
    bool grew = false;
    check(!strata::core::host_graphs_prepare([&] { grew = true; return false; }, stale, drop) && grew,
          "a refused grow stops the prepare (the caller's refusal, not a drop)");
}

// 9. Review #12 F1, the gated launch: a graph a give-back moved between the capture and the gate entry is never
// launched; the gate is left, the set re-captured outside it, and the launch tried again. Every try losing the
// race is kRefused (the callers' recoverable path), never a launch of a stale graph; a recapture failure is
// kFailed. The re-capture must run with the gate LEFT (it synchronises): checked through the reader count.
static void gated_launch_test() {
    using strata::core::HostLaunch;
    HostGate g;
    g.epoch.store(5);
    uint64_t captured = 5;
    int recaptures = 0, launches = 0, races = 1;
    bool recapture_inside_gate = false, launched_stale = false;
    auto bump = [&] { strata::core::host_gate_lock(g); strata::core::host_gate_unlock(g, true); };
    auto hold = [&](auto&& f) {
        if (races-- > 0) bump();   // a give-back lands between the capture and this gate entry
        strata::core::HostGateGuard hg(&g);
        f();
    };
    auto stale = [&] { return strata::core::host_graph_stale(captured, strata::core::host_gate_epoch(g)); };
    auto recapture = [&] {
        if ((g.lk.load() & kHostGateReaders) != 0) recapture_inside_gate = true;
        captured = strata::core::host_gate_epoch(g);
        ++recaptures;
        return true;
    };
    auto launch = [&] { if (stale()) launched_stale = true; ++launches; return true; };
    check(strata::core::host_gated_launch(3, hold, stale, recapture, launch) == HostLaunch::kLaunched,
          "one race: re-captured and launched");
    check(recaptures == 1 && launches == 1, "exactly one re-capture, one launch");
    races = 3;
    check(strata::core::host_gated_launch(3, hold, stale, recapture, launch) == HostLaunch::kRefused,
          "a race on every try: refused (the caller serves on), not launched");
    check(launches == 1, "nothing launched on a refusal");
    check(!launched_stale, "no stale graph was ever launched");
    check(!recapture_inside_gate, "the re-capture ran with the gate left");
    races = 1;
    check(strata::core::host_gated_launch(3, hold, stale, [] { return false; }, launch) == HostLaunch::kFailed,
          "a failed re-capture is the caller's error");
    races = 0;
    check(strata::core::host_gated_launch(3, hold, stale, recapture, [] { return false; }) == HostLaunch::kFailed,
          "a failed launch is the caller's error");
    check((g.lk.load() & (kHostGateReaders | kHostGateExclusive)) == 0, "no reader count or hold left behind");
}

// A give-back also holds the capture lock for its device sync.  Captures take the two in both orders: a capture's body
// enters a gate, and session_capture begins its captures inside its gates.  Every thread must get through.
static void lock_beside_test() {
    constexpr int kIters = 3000;
    HostGate g;
    std::shared_mutex capture;
    std::atomic<int> violations{0}, capturing{0};
    std::atomic<bool> draining{false};
    const auto body = [&] {
        ++capturing;
        if (draining.load()) ++violations;
        std::this_thread::yield();
        if (draining.load()) ++violations;
        --capturing;
    };
    std::vector<std::thread> th;
    th.emplace_back([&] {
        for (int i = 0; i < kIters; ++i) {
            std::shared_lock<std::shared_mutex> hold(capture);
            strata::core::host_gate_enter(g);
            body();
            strata::core::host_gate_leave(g);
        }
    });
    th.emplace_back([&] {
        for (int i = 0; i < kIters; ++i) {
            strata::core::host_gate_enter(g);
            {
                std::shared_lock<std::shared_mutex> hold(capture);
                body();
            }
            strata::core::host_gate_leave(g);
        }
    });
    th.emplace_back([&] {   // a capture of another pool: it never enters this gate
        for (int i = 0; i < kIters; ++i) {
            std::shared_lock<std::shared_mutex> hold(capture);
            body();
        }
    });
    int drains = 0;
    for (int i = 0; i < 300; ++i) {
        strata::core::host_gate_lock_beside(g, capture, [&] {
            draining.store(true);
            if (capturing.load() != 0) ++violations;
            ++drains;
            draining.store(false);
        });
        strata::core::host_gate_unlock(g, true);
        std::this_thread::yield();
    }
    for (auto& t : th) t.join();
    check(drains == 300, "every give-back got both locks");
    check(violations.load() == 0, "no drain runs beside an open capture");
    check(g.lk.load() == 0, "the gate is left free");
}

int main() {
    ordering_test();
    lock_beside_test();
    epoch_test();
    bound_test();
    nesting_test();
    many_gates_test();
    bound_inside_gate_test();
    latch_rearm_test();
    prepare_order_test();
    gated_launch_test();
    if (g_failures.load() == 0) {
        std::printf("host_gate_test: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "host_gate_test: %d failures\n", g_failures.load());
    return 1;
}
