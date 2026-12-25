// include/saguaro_qfn/core/host_gate.hpp - P125z2 Part 1: the per-pool gate around the enqueues that touch an
// elastic host K/V copy, and the epoch that catches a graph's baked host base.
//
// The race (ref/REPORT-p125z-qfn-hip-fault.md candidate 1): a kernel or copy queued on ANOTHER thread (the
// prefill job thread's appends, the verifier's async commit, a replayed graph with the host bases baked in,
// the drafter's rows) can still be QUEUED - or get queued - while the give-back thread runs
// cudaDeviceSynchronize + cudaHostUnregister on the give-back thread alone. The sync drains what the card has
// already been given; it does nothing about an enqueue that starts after it. And `host_prefix_reregister_locked`
// (layer.cpp) rewrites the live owner's `host` pointers behind their back ("nothing here enforces the rule,
// and the mistake is silent").
//
// The gate: an enqueue that may queue work reading or writing an elastic host range enters the pool's gate for
// the ENQUEUE only (a kernel launch is a few microseconds; it never spans a synchronize). The give-backs
// (qsa_host_grow / qsa_host_trim / host_prefix_reregister_locked) take it EXCLUSIVE first: no new enqueue can
// start, the queued ones drain, and only then does the device sync / unregister / re-register run. The reader
// side has a rule of its own (review #12 nit 4): while a thread holds ANY reader gate it must not call into
// g_host_mu (qsa_host_grow / qsa_host_trim / qsa_host_backed_bytes / qsa_host_backed_cells, session_slot_fit):
// a give site holds g_host_mu while it drains the readers, so that call would deadlock, not stall. No such
// call sits inside a guard today; session_loop's hold spans the token's host work (doorbells, the pool step,
// the hit callbacks), so a callback there must keep to it. Uncontended
// the enter is one load and one CAS (measured, ns - see the card report), so the decode token and the prompt
// chunk pay nothing measurable; a production run prints nothing (the recording side is the ring, Part 3).
//
// The epoch: every unregister or prefix re-registration bumps it under the exclusive hold. A graph that baked
// a host base records the epoch at capture and compares it before a replay (host_graph_stale); when it moved,
// the graphs are destroyed and captured again, so a replayed kernel can never reach an unregistered range.
//
// The check (Part 2): `backed` is the cells every array's registration covers, maintained by grow/trim under
// the exclusive hold; a launch site whose rows can run past it (verify windows incl. rejected drafts, MTP
// rows at step + t*4, run-ahead, held-read resume) compares against it with one relaxed load and suppresses
// the host write (recording a ring event) instead of faulting.
//
// No CUDA here: pure atomics, so tests/core/host_gate_test.cpp runs it with threads and no device.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>

namespace strata::core {

inline constexpr uint64_t kNoBoundFail = ~0ull;   // `bound_fail_epoch` before the first bound failure

struct alignas(64) HostGate {
    /// Bumped on every unregister / prefix re-registration while held exclusive: a captured graph's baked host
    /// base is only as good as the epoch it was captured at.
    std::atomic<uint64_t> epoch{0};
    /// bit 63: the exclusive hold (grow/trim/reregister); bits 0..62: the enqueues in flight. A reader enters
    /// only through a CAS against a freshly-observed no-exclusive value, so a hold set after its load makes the
    /// CAS fail and the reader wait: no enqueue overlaps the exclusive CRITICAL SECTION (the sync + unregister),
    /// in either direction - the holder reaches it only after the reader count drains, which the outermost
    /// reader leave for a thread is the last of its (possibly nested, see detail::ReaderHolds) guarded enqueues.
    std::atomic<uint64_t> lk{0};
    /// Part 2: the cells every array's registration covers (grow/trim maintain it; -1: pinned whole, no bound).
    std::atomic<int64_t> backed{0};
    /// Part 2 (review #11 F5): the epoch the FIRST row-write past `backed` was recorded into the ring at.
    /// One `bound-fail` entry per pool per epoch - not per layer per token: in a run where writes genuinely
    /// run short (a `SAGUARO_KV_HOST_MIB` cap, a refused grow) the per-check version turned over the whole
    /// 512-slot ring within a couple of tokens, destroying the reserve/pin/unpin history the ring exists to
    /// keep, and paid a clock + a thread-id hash + an atomic RMW on every token. A suppressed writer after
    /// the latch costs one relaxed load and one compare, nothing else.
    std::atomic<uint64_t> bound_fail_epoch{kNoBoundFail};
};

inline constexpr uint64_t kHostGateExclusive = 1ull << 63;
inline constexpr uint64_t kHostGateReaders = ~kHostGateExclusive;

/// The spin: short pauses (the exclusive hold spans a device sync and the registrations - microseconds matter
/// to the waiting thread too), then yields, so a waiting enqueue never burns a serving core.
inline void host_gate_spin(uint64_t& spins) {
    if (++spins < 128) {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#elif defined(__aarch64__)
        asm volatile("yield");
#endif
    } else {
        std::this_thread::yield();
    }
}

namespace detail {
/// The gates THIS thread is a reader of, and how deep. A nested reader entry on a gate the thread already
/// holds must NOT spin on the exclusive bit: an exclusive holder that set the bit between the outer and the
/// inner entry is draining the OUTER reader count (which cannot drop until the outermost guard leaves), so the
/// inner spin would wedge the thread there and - since the give sites hold `g_host_mu` across the exclusive
/// hold (layer.cpp) - wedge every later grow/trim too. The gate is therefore re-entrant PER THREAD on the
/// reader side: the count the exclusive holder sees is held until the OUTERMOST leave, and every guarded
/// section is an enqueue that never crosses a synchronize, so the drain always completes.
///
/// The list has NO cap. The widest real holds are one gate per elastic state (SessionHostReadGuards,
/// session.cpp) or per state per slot (Verifier::HostGateSet, verify.cpp) - dozens by construction - and a
/// gate that entered but was NOT recorded would make a nested enter on it spin against the reader count that
/// only this same thread can drop: the FIX-FIRST 2 wedge again (a bounded list is not "a missed slot costs a
/// wait", it is an unbounded one). So the first kInline slots live in the thread-local POD and everything
/// past them grows into a malloc'd tail - once per thread, geometrically, and LOUDLY fatal if that malloc
/// fails (a silently dropped slot is the wedge, not a slowdown). The tail is never freed: it is one bounded
/// per-thread buffer (a few KB at the widest real hold), allocated away from the hot path, not per event.
struct ReaderHolds {
    // No default member initializers: the object below is a static-duration POD that the compiler zero-initialises
    // per thread with NO dynamic-initialisation guard, so reading it on the hot path stays a bare TLS load (adding
    // `= {nullptr}`/`= 0` here would force a per-access init check and cost the whole re-entrancy its speed).
    static constexpr int kInline = 8;
    HostGate* gate[kInline];
    int32_t depth[kInline];
    HostGate** ext;      // the tail slots (null while the inline slots suffice)
    int32_t* ext_depth;
    int ext_cap;         // slots allocated in the tail
    int n;               // distinct gates held; the first kInline live in gate[]/depth[], the rest in ext[]
    HostGate* held(int i) const { return i < kInline ? gate[i] : ext[i - kInline]; }
    int32_t get_depth(int i) const { return i < kInline ? depth[i] : ext_depth[i - kInline]; }
    void set_depth(int i, int32_t d) { if (i < kInline) depth[i] = d; else ext_depth[i - kInline] = d; }
    void put(int i, HostGate* g, int32_t d) {
        if (i < kInline) { gate[i] = g; depth[i] = d; }
        else { ext[i - kInline] = g; ext_depth[i - kInline] = d; }
    }
    int find(HostGate* g) const {
        for (int i = 0; i < n; ++i)
            if (held(i) == g) return i;
        return -1;
    }
    /// Reserves slot index `n` for a new gate. The record is MANDATORY (see above), so running out of memory
    /// aborts loudly rather than entering unrecorded.
    void reserve() {
        const int need_tail = n + 1 - kInline;   // tail slots needed once the new gate is recorded
        if (need_tail > ext_cap) {
            int cap = ext_cap == 0 ? 16 : ext_cap * 2;
            if (cap < need_tail) cap = need_tail;
            HostGate** e = (HostGate**) std::realloc(ext, (size_t) cap * sizeof(HostGate*));
            int32_t* ed = (int32_t*) std::realloc(ext_depth, (size_t) cap * sizeof(int32_t));
            if (e == nullptr || ed == nullptr) {   // an unrecorded hold is the nested-entry wedge, not a miss
                std::fprintf(stderr, "host_gate: the reader-hold list cannot grow past %d gates\n",
                             kInline + ext_cap);
                std::abort();
            }
            ext = e; ext_depth = ed; ext_cap = cap;
        }
        ++n;
    }
};
inline ReaderHolds& reader_holds() {
    static thread_local ReaderHolds h;   // zero-initialised (gate[]/depth[]/ext/ext_depth null, n/cap 0), guard-free
    return h;
}
}  // namespace detail

/// The enqueue side: uncontended one load + one CAS (plus a thread-local re-entrancy check, a few ns against
/// the ~5-10 us a host-page fault it prevents). Held for the enqueue only - the caller must never cross a
/// synchronize (or block) inside it. Re-entrant on a gate this thread already holds (see detail::ReaderHolds).
inline void host_gate_enter(HostGate& g) {
    detail::ReaderHolds& h = detail::reader_holds();
    const int i = h.find(&g);
    if (i >= 0) {   // already a reader on this thread: deepen, do not touch the tag (never spin on exclusive)
        h.set_depth(i, h.get_depth(i) + 1);
        return;
    }
    uint64_t spins = 0;
    for (;;) {
        uint64_t v = g.lk.load(std::memory_order_acquire);
        if ((v & kHostGateExclusive) != 0) {
            host_gate_spin(spins);
            continue;
        }
        if (g.lk.compare_exchange_weak(v, v + 1, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            h.reserve();                       // the record is mandatory (detail::ReaderHolds), make room first
            h.put(h.n - 1, &g, 1);             // remember the gate so a nested entry on it is free
            return;
        }
    }
}

inline void host_gate_leave(HostGate& g) {
    detail::ReaderHolds& h = detail::reader_holds();
    const int i = h.find(&g);
    if (i >= 0) {
        const int32_t d = h.get_depth(i) - 1;
        if (d > 0) { h.set_depth(i, d); return; }   // an inner leave: the outermost leave releases for the thread
        const int last = h.n - 1;                   // the outermost leave: pop the slot, then drop the count
        if (i != last) h.put(i, h.held(last), h.get_depth(last));
        h.n = last;
    }
    g.lk.fetch_sub(1, std::memory_order_release);
}

inline uint64_t host_gate_epoch(const HostGate& g) { return g.epoch.load(std::memory_order_acquire); }

/// The exclusive side: after it returns, no new enqueue can have started and every queued one has left the
/// gate (it does not by itself wait for the DEVICE - the holder's cudaDeviceSynchronize does that, now with
/// the enqueues fenced off).
inline void host_gate_lock(HostGate& g) {
    uint64_t spins = 0;
    for (;;) {   // acquire the bit through a CAS: a holder waits for the PREVIOUS holder's release
        uint64_t v = g.lk.load(std::memory_order_acquire);
        if ((v & kHostGateExclusive) != 0) {
            host_gate_spin(spins);
            continue;
        }
        if (g.lk.compare_exchange_weak(v, v | kHostGateExclusive, std::memory_order_acq_rel,
                                       std::memory_order_relaxed))
            break;
    }
    while ((g.lk.load(std::memory_order_acquire) & kHostGateReaders) != 0) host_gate_spin(spins);
}

/// The exclusive side without a wait: taken only when no reader and no holder is in the gate.
inline bool host_gate_try_lock(HostGate& g) {
    uint64_t v = 0;
    return g.lk.compare_exchange_strong(v, kHostGateExclusive, std::memory_order_acq_rel, std::memory_order_relaxed);
}

/// Takes the gate exclusive and runs `drain` while `other` is held too, then lets `other` go (the gate stays held).
/// Some threads enter this gate inside `other`, some take `other` inside this gate, so neither is held while the
/// other is waited for.
template <class Mutex, class Drain>
inline void host_gate_lock_beside(HostGate& g, Mutex& other, Drain&& drain) {
    for (uint64_t spins = 0;; host_gate_spin(spins)) {
        const std::lock_guard<Mutex> hold(other);
        if (!host_gate_try_lock(g)) continue;
        drain();
        return;
    }
}

/// Releases; `bump` first moves the epoch (under the hold, where no reader is in the gate), so an epoch read
/// by a reader is stable and a graph's captured epoch cannot miss a remap that happened after its launch.
inline void host_gate_unlock(HostGate& g, bool bump) {
    if (bump) g.epoch.fetch_add(1, std::memory_order_release);
    g.lk.fetch_and(static_cast<uint64_t>(~kHostGateExclusive), std::memory_order_release);
}

/// Part 2's bound: does the registration cover writing cells up to (exclusive) `end_cell`? A null gate means
/// no elastic pool (the copy is pinned whole for the whole context): always covered.
inline bool host_backed_covers(const HostGate* g, int64_t end_cell) {
    return g == nullptr || end_cell <= g->backed.load(std::memory_order_relaxed);
}

/// Publishes a new `backed` extent (release: after the registrations it describes). Review #12 F3: TRUE when the
/// pool must bump its epoch - the extent WIDENED while a bound failure is latched at the current epoch. A graph
/// captured in that stretch baked the suppressed host write (no host pools), and a grow that moves no base would
/// otherwise leave it replaying without the write for good; the bump makes it recapture with the write back, and
/// moving the epoch past the latch re-arms it (the next failure records again).
inline bool host_backed_publish(HostGate& g, int64_t cells) {
    const int64_t was = g.backed.load(std::memory_order_relaxed);
    g.backed.store(cells, std::memory_order_release);
    return cells > was &&
           g.bound_fail_epoch.load(std::memory_order_relaxed) == g.epoch.load(std::memory_order_relaxed);
}

/// Review #12 F1: the order a graph-replaying site prepares in. GROW first - a prefix grow can move an alias and
/// bump the epoch - THEN drop what is stale, so the capture that follows stamps an epoch no bump of the caller's
/// own grow can leave behind (dropping first and growing after left exactly that graph to be refused at launch).
template <class Grow, class Stale, class Drop>
inline bool host_graphs_prepare(Grow&& grow, Stale&& stale, Drop&& drop) {
    if (!grow()) return false;
    if (stale()) drop();
    return true;
}

enum class HostLaunch { kLaunched, kRefused, kFailed };

/// Review #12 F1: enter -> check -> launch for a captured graph that bakes host bases. `hold(f)` runs f inside
/// the pools' reader gates; a graph found stale there is never launched: the gates are left, `recapture()` drops
/// and captures again OUTSIDE them (both synchronise, which a reader must never span) and the launch is tried
/// again. A bump per try needs a fresh give-back landing in the gap between a capture and the gate entry, so
/// `tries` (>= 1) bounds a race, not a routine bump: kRefused only when every try lost it. kFailed: recapture()
/// or launch() failed (their own error).
template <class Hold, class Stale, class Recapture, class Launch>
inline HostLaunch host_gated_launch(int tries, Hold&& hold, Stale&& stale, Recapture&& recapture, Launch&& launch) {
    for (int attempt = 0;; ++attempt) {
        if (attempt > 0 && !recapture()) return HostLaunch::kFailed;
        bool ran = false, ok = false;
        hold([&] {
            if (stale()) return;
            ran = true;
            ok = launch();
        });
        if (ran) return ok ? HostLaunch::kLaunched : HostLaunch::kFailed;
        if (attempt + 1 >= tries) return HostLaunch::kRefused;
    }
}

/// The stamp of a graph set that holds nothing captured (freed, or never captured). Review #12 nit 8: the
/// sentinel lives HERE, in the one comparison every replay site calls - it used to be re-tested by hand at each
/// site, and the drafter's stamp (a raw pool epoch, which STARTS at 0) collided with it: graphs captured before
/// a pool's first bump read as never-stamped and were never found stale. Stamps are folds now (never 0).
inline constexpr uint64_t kHostEpochNone = 0;

/// The pure epoch comparison a replay site makes against the stamp its capture recorded: stale when the set was
/// stamped and the fold moved since.
inline bool host_graph_stale(uint64_t captured_epoch, uint64_t now_epoch) {
    return captured_epoch != kHostEpochNone && captured_epoch != now_epoch;
}

/// The pure "re-capture or keep" decision (the test's "a graph re-captures after a bump): updates `captured`
/// to `now` and reports true when the graphs must be captured again.
inline bool host_epoch_ensure(uint64_t& captured, uint64_t now) {
    if (captured == now) return false;
    captured = now;
    return true;
}

/// The fold of several pools' epochs, for a graph that baked bases from more than one state. Review #12 nit 6:
/// ONE seed and ONE step, used by every fold in the tree (host_epoch_fold, layer.hpp's qsa_host_epoch_fold_step,
/// session_host_epoch and through it the session guards) - a seeding mismatch between two copies was cfbb7272c.
/// The seed (the fold of an empty list) is 1, never kHostEpochNone; any pool's bump moves the fold.
inline constexpr uint64_t kHostEpochFoldSeed = 1;
inline uint64_t host_epoch_fold_step(uint64_t f, uint64_t epoch) {
    return f * 1099511628211ull ^ (epoch + 0x9e3779b97f4a7c15ull);
}
inline uint64_t host_epoch_fold(const uint64_t* epochs, int n) {
    uint64_t f = kHostEpochFoldSeed;
    for (int i = 0; i < n; ++i) f = host_epoch_fold_step(f, epochs[i]);
    return f;
}

/// Steady-clock nanoseconds for the ring timestamps (not on the hot path: events are pins, unpins and the
/// Part-2 failures, never tokens).
inline uint64_t host_clock_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

/// RAII for the enqueue window of one (possibly absent) elastic pool.
struct HostGateGuard {
    HostGate* g;
    explicit HostGateGuard(HostGate* gg) : g(gg) { if (g != nullptr) host_gate_enter(*g); }
    ~HostGateGuard() { if (g != nullptr) host_gate_leave(*g); }
    HostGateGuard(const HostGateGuard&) = delete;
    HostGateGuard& operator=(const HostGateGuard&) = delete;
};

}  // namespace strata::core
