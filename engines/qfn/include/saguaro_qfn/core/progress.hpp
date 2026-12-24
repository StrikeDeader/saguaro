// include/saguaro_qfn/core/progress.hpp - issue #29: whether a request is still moving, and where it is.
//
// The engine's host loop and the GPU wait on each other through flags; a protocol bug there does not crash, it
// spins forever (the GPU "100%", one CPU core busy, no tokens).  `--serve` runs a watchdog thread over this: a
// request whose heartbeat stops for `SAGUARO_WATCHDOG_S` seconds (default 60; 0 = off) ends the engine with the
// stage it was stuck in, and the server starts it again instead of hanging.  Tokens, prompt chunks and verify
// windows beat; the stage is two relaxed stores per layer, which the token path does not notice.  The thread's
// per-second decision (the quiet limit, the file tier's allowance of #1407, a blocking step's allowance) is
// WatchdogState below - pure, so watchdog_test pins it without a device.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>

namespace strata::core {

struct Progress {
    std::atomic<uint64_t> beats{0};
    std::atomic<bool> busy{false};
    std::atomic<const char*> where{"idle"};
    std::atomic<int64_t> detail{-1};
    std::atomic<int64_t> chunk{-1};      ///< #251: the prompt chunk (its first position) a batched-read stage is in
    std::atomic<int64_t> since_ms{0};    ///< when `where` was set (steady clock): how long a stage has lasted
    std::atomic<uint64_t> ticks{0};      ///< layers served: a window that still moves, slowly, against one that stopped
    /// a step that blocks in one call (a file flush, a host->device transfer of a whole session) is given until this
    /// time (steady ms; 0 = none) instead of the watchdog's limit - an explicit, bounded allowance, not a beat
    std::atomic<int64_t> allow_until_ms{0};
    /// B1 (issue #29's report, #31's second look): the wait the read path is parked on RIGHT NOW - the batched
    /// chunk finish crosses waits that only differ in who is supposed to wake them (a successor stage's future, a
    /// hand-off event on a card, the decode-turn gate, the queue's drain). null: no named wait. The watchdog and
    /// the stall report print it, so the next "finishing the chunk" line names its primitive.
    std::atomic<const char*> waiting{nullptr};
    std::atomic<int64_t> waiting_since_ms{0};   ///< when the named wait began (steady ms; 0: none)
    /// B1: a wait parked past half the watchdog's limit says so once, from the watchdog thread, and clears on the
    /// wait's end: a long but legitimate park (#2065's paging card drains a stream slowly) gets named at 30 s of
    /// silence and still gets its full 60; a lost wake-up is identified by name while it is still killable.
    std::atomic<bool> waiting_said{false};
};

inline int64_t progress_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/// What the watchdog prints about a part of the engine when it fires (the expert pool, the verify window).
using DiagFn = void (*)(std::FILE*);
inline std::atomic<DiagFn>& diag_pool_fn() { static std::atomic<DiagFn> f{nullptr}; return f; }
inline std::atomic<DiagFn>& diag_verify_fn() { static std::atomic<DiagFn> f{nullptr}; return f; }
/// #267: what a path that ends the engine runs first - it releases the GPU's spin waits on host flags (the verify
/// window's), so no kernel stays resident while the process goes away (on Windows that left the GPU "lost").
inline std::atomic<DiagFn>& release_gpu_fn() { static std::atomic<DiagFn> f{nullptr}; return f; }
inline void release_gpu_waits(std::FILE* f) {
    if (auto fn = release_gpu_fn().load()) fn(f);
}
/// --pipeline-windows: the pipelined loop's windows and the drafter's chain (set while that loop runs)
inline std::atomic<DiagFn>& diag_pipeline_fn() { static std::atomic<DiagFn> f{nullptr}; return f; }

inline Progress& progress() {
    static Progress p;
    return p;
}

inline void progress_at(const char* where, int64_t detail = -1, int64_t chunk = -1) {
    Progress& p = progress();
    p.where.store(where, std::memory_order_relaxed);
    p.detail.store(detail, std::memory_order_relaxed);
    p.chunk.store(chunk, std::memory_order_relaxed);
    p.since_ms.store(progress_now_ms(), std::memory_order_relaxed);
}

inline void progress_beat() { progress().beats.fetch_add(1, std::memory_order_relaxed); }
/// B1: name the wait a read-path thread is about to park in, and clear it on the way out. The stall report
/// (generate.cpp's stall_report / stage_text) prints the name with how long it has been held: "the engine is
/// stopped at a wait" and "which wait" are then one line, not a stack dump.
inline void progress_wait(const char* what) {
    Progress& p = progress();
    p.waiting.store(what, std::memory_order_relaxed);
    p.waiting_since_ms.store(progress_now_ms(), std::memory_order_relaxed);
    p.waiting_said.store(false, std::memory_order_relaxed);   // (a new wait is a new thing to say)
}
inline void progress_wait_end() {
    Progress& p = progress();
    p.waiting.store(nullptr, std::memory_order_relaxed);
    p.waiting_since_ms.store(0, std::memory_order_relaxed);
    p.waiting_said.store(false, std::memory_order_relaxed);
}
/// RAII around one parked wait (a future's get(), a stream sync, a gate, a queue drain).
struct ProgressWait {
    explicit ProgressWait(const char* what) { progress_wait(what); }
    ~ProgressWait() { progress_wait_end(); }
    ProgressWait(const ProgressWait&) = delete;
    ProgressWait& operator=(const ProgressWait&) = delete;
};
/// hang-2111: names a stage for its scope and puts the previous one back on exit, so a watchdog report taken inside
/// says which serve-loop step held it (12-19: 42 s of host K/V pinning showed as stage "request -1").
struct ProgressStage {
    const char* where;
    int64_t detail, chunk, since;
    explicit ProgressStage(const char* name) {
        Progress& p = progress();
        where = p.where.load(std::memory_order_relaxed);
        detail = p.detail.load(std::memory_order_relaxed);
        chunk = p.chunk.load(std::memory_order_relaxed);
        since = p.since_ms.load(std::memory_order_relaxed);
        progress_at(name);
    }
    ~ProgressStage() {
        Progress& p = progress();
        p.where.store(where, std::memory_order_relaxed);
        p.detail.store(detail, std::memory_order_relaxed);
        p.chunk.store(chunk, std::memory_order_relaxed);
        p.since_ms.store(since, std::memory_order_relaxed);
    }
    ProgressStage(const ProgressStage&) = delete;
    ProgressStage& operator=(const ProgressStage&) = delete;
};
inline void progress_tick() { progress().ticks.fetch_add(1, std::memory_order_relaxed); }
/// A beat that also sets (seconds > 0) or clears (0) the allowance of a blocking step: the watchdog does not fire
/// before the allowance ends, and fires at its end if nothing beat since.
inline void progress_allow(int64_t seconds) {
    progress().allow_until_ms.store(seconds > 0 ? progress_now_ms() + seconds * 1000 : 0, std::memory_order_relaxed);
    progress_beat();
}

// ---- issue #29's decision, pure: the --serve thread samples once a second (generate.cpp) and hands the sample
// here; the engine ends when `tick` says Fire.  Split out so watchdog_test pins it on the CPU without a device.

/// One second of the watchdog's readings: the clock, the beats, whether a request is in flight, the file tier's
/// work as the OS counts it (major faults + bytes read; 0 where unavailable - #1407), the layers served, a
/// blocking step's explicit allowance (progress_allow's end, 0: none), and the engine's threads in state D
/// (uninterruptible sleep, almost always a disk wait - stall-disk-wait; 0 where unavailable).
struct WatchdogSample {
    int64_t now_ms = 0;
    uint64_t beats = 0;
    bool busy = false;
    uint64_t activity = 0;
    uint64_t ticks = 0;
    int64_t allow_until_ms = 0;
    uint64_t d_threads = 0;
};

enum class WatchdogVerdict { Keep, NoteSlow, Fire };

struct WatchdogState {
    uint64_t last_beats = 0;
    int64_t beat_ms = 0;        ///< when the beats last moved (or the request went quiet): the quiet clock's start
    int64_t io_ms = 0;          ///< the file tier's allowance window's start (#1407)
    uint64_t activity = 0;      ///< the last file-tier sample
    int64_t active_ms = 0;      ///< the last second the tier was seen busy
    uint64_t ticks_at = 0;      ///< the layers served at the last reset (stall_report's figure counts from here)
    bool noted = false;         ///< the one-time "slow storage" line has been printed for this window

    /// One second: a request that is not busy, or whose beats moved, resets the whole state.  A quiet request past
    /// `limit_ms` (SAGUARO_WATCHDOG_S) is allowed up to `io_limit_ms` (SAGUARO_WATCHDOG_IO_S; no larger than
    /// `limit_ms`: no allowance) all the while the tier was being read - or a thread was in state D with the drive
    /// still moving bytes, the disk wait the tier's counters under-count on a drive slower than the busy threshold
    /// (threads in D with no bytes moving at all is a hang: it does not hold the allowance) - within the last 10 s:
    /// NoteSlow once, then Keep - and past every allowance (the io window, or a blocking step's `allow_until_ms`),
    /// Fire.
    WatchdogVerdict tick(const WatchdogSample& s, int64_t limit_ms, int64_t io_limit_ms) {
        if (!s.busy || s.beats != last_beats) {
            last_beats = s.beats;
            beat_ms = s.now_ms;
            io_ms = s.now_ms;
            activity = s.activity;
            active_ms = s.now_ms;
            ticks_at = s.ticks;
            noted = false;
            return WatchdogVerdict::Keep;
        }
        if (s.activity >= activity + 16 || (s.d_threads > 0 && s.activity > activity)) active_ms = s.now_ms;   // 16 = faults + MiB read in a second: busy; a thread in D with bytes moving is the disk wait the counters miss on a slow drive (stall-disk-wait); with no bytes moving at all it is a hang, and the IO allowance does not hold it (the review's fix: a real hang still aborts at the limit)
        activity = s.activity;
        if (s.now_ms - beat_ms < limit_ms) return WatchdogVerdict::Keep;
        if (io_limit_ms > limit_ms && s.now_ms - io_ms < io_limit_ms && s.now_ms - active_ms < 10000) {
            if (!noted) {
                noted = true;
                return WatchdogVerdict::NoteSlow;
            }
            return WatchdogVerdict::Keep;
        }
        if (s.now_ms < s.allow_until_ms) return WatchdogVerdict::Keep;
        return WatchdogVerdict::Fire;
    }

    /// The layers served since the last finished step (stall_report's figure: 0 = stopped, more = slow).
    uint64_t ticks_since(const WatchdogSample& s) const { return s.ticks - ticks_at; }
};

}  // namespace strata::core
