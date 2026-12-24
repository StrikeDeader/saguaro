// runtime/mem/include/saguaro/mem/mem_worker.hpp - the `mem` worker thread and the step's
// pre-grow gate (p3-mem-thread-pregrow, 1.4 P3 item 7; ref/ARCH-saguaro.md 2.1's `mem` row +
// 2.2 + 2.4; ref/SPEC-saguaro.md PERF-9, OBS-3).
//
// ARCH 2.1 gives the runtime one thread per kind of work, and the `mem` row is the backing work:
// "VMM map/unmap, host-arena registration, pre-grow | jobs from the Broker; completion posts to
// sched".  This file is that thread: a job queue the serve loop posts to, ONE worker that runs the
// jobs, and completions the serve loop drains.  The four job kinds are the four backing acts -
// back (map more behind a conversation's window), unback (give a window's memory back), remap
// (move a range's mapping), arena_ensure (HostArena::ensure_ahead - the DMA registration ahead of
// need, ARCH 5.6).
//
// WHY (PERF-9, ARCH 2.4): "Growth is backed ahead of need, off the step."  The decode step's own
// work per row is the compares - "The only per-row costs are the comparisons" (ARCH 2.4) - while
// the backing is the expensive part (a VMM map, a cudaHostRegister: ms to 100s of ms and it holds
// mmap_lock, ARCH 5.6).  So the step posts a back job when it is close to the edge (ARCH 2.2:
// "backed_hi - pos < 4096 cells ? post a back job to `mem` (off the step)") and moves on; it never
// waits for the map, and it never registers.
//
// THE RULE THIS FILE EXISTS FOR (ARCH 2.1, 2.3): the worker NEVER touches a stream the step is
// using.  That is structural, not a convention: a Job carries no stream, no handle set and no
// event, so the worker has no way to reach one - its only work is memory (mapping, unmapping,
// registering, sub-allocating), and it runs on its own thread.  Work that frees memory a kernel
// may still touch is NOT a `mem` job: it waits for its quiet point (ARCH 2.3) and the caller posts
// it only once that point has arrived.  Mapping new memory needs no quiet point (ARCH 2.3:
// "Mapping new memory (pre-grow, VMM map into unused VA) needs no quiet point"), which is exactly
// why the pre-grow can run here.
//
// PERF-9's counters live here too, because they are this mechanism's own readings:
//   * `saguaro_grow_stall_total` - the step had to WAIT for the backing (target 0; ARCH 2.4: "a
//     stall waits on `mem` (counted saguaro_grow_stall_total; target 0)");
//   * `saguaro_step_host_seconds` per step class (ARCH 2.4: "The engine reports
//     saguaro_step_host_seconds per step class").
// The engine prints them on an INFO line and the server folds INFO facts into /metrics (OBS-3);
// no Monitor change (OBS-1).
//
// Header-only like the rest of runtime/mem (the ledger.hpp / host_arena.hpp pattern): one
// translation unit per consumer, no build-graph change until the engine links it.  The CPU unit
// test is runtime/mem/tests/mem_worker_test.cpp (gpu::fake; no GPU, no CUDA, no engine).
#pragma once

#include "saguaro/mem/types.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

namespace saguaro::mem {

// The pre-grow watermark, cells (ARCH 2.2's post rule: "backed_hi - pos < 4096 cells ? post a back
// job to `mem`").  A row under the watermark is one the step has told the worker about.
inline constexpr int64_t kPreGrowCells = 4096;

// ---- the jobs (ARCH 2.1's `mem` row) ----------------------------------------------------------------

// What the worker does with a job.  Each is a memory act, none of them a stream act.
enum class JobKind : uint8_t {
    back,          // map more memory behind a conversation's window (the pre-grow)
    unback,        // give a window's memory back
    remap,         // move a range's mapping (the VMM remap / the pointer-table refresh)
    arena_ensure,  // HostArena::ensure_ahead - the DMA registration ahead of need (ARCH 5.6)
};

inline const char* job_kind_name(JobKind kind) {
    switch (kind) {
        case JobKind::back: return "back";
        case JobKind::unback: return "unback";
        case JobKind::remap: return "remap";
        case JobKind::arena_ensure: return "arena_ensure";
    }
    return "?";
}

// One job.  Deliberately carries NO stream, no handle set and no event: the worker cannot touch a
// stream the step is using because it is never told about one (ARCH 2.1).  `cells` is the back /
// unback amount, `bytes` the remap / arena_ensure amount, `ptr` + `grain` the adopted range and its
// pieces-mode grain (host_arena.hpp's ensure_ahead range shape; grain 0 is prefix mode).  `seq` is
// the caller's identity, carried back on the completion so the serve loop can match the two.
struct Job {
    JobKind kind = JobKind::back;
    ConvId conv = kNoConv;
    Where where = Where::device;
    int dev = kNoDevice;
    int node = kNoNode;
    int64_t cells = 0;
    size_t bytes = 0;
    void* ptr = nullptr;
    size_t grain = 0;
    uint64_t seq = 0;
};

// The worker's answer for one job, posted back to the serve loop.  `done` is the cells (back /
// unback) or bytes (remap / arena_ensure) the job actually moved; false when the work was refused
// (the node is full, the registration was refused - the caller's growth then waits, counted).
struct Completion {
    JobKind kind = JobKind::back;
    ConvId conv = kNoConv;
    bool ok = false;
    int64_t done = 0;
    uint64_t seq = 0;
};

// ---- the growth's memory work, and the one shape that must NOT run here ------------------------------
//
// ARCH 2.3 decides what runs off the step: "Mapping new memory (pre-grow, VMM map into unused VA)
// needs no quiet point", while work that FREES memory a kernel may still touch waits only for the
// stream sets that can touch it.  So of the four job kinds, two are the growth's own memory work and
// run here; the other two are the broker's releases, which the engine posts only once the quiet
// point has arrived.
//
//   * arena_ensure - HostArena::ensure_ahead (ARCH 5.6): the DMA registration put ahead of need.
//     The arena's own mutex guards its chunk table, so the worker may run it while the step
//     sub-allocates - which is the whole point of the arena.
//   * back - the VMM map of a growth (ARCH 5.5): mapping new memory into unused VA needs no quiet
//     point (ARCH 2.3), so the map runs here and the step keeps only its compare.  PregrowGate
//     posts these; the engine does not build them by hand.
//
// What must NOT run here: the arena's ensure has two shapes (host_arena.hpp) and only one is safe on
// the worker.  PIECES (grain > 0) registers piece by piece and touches no standing registration, so
// no alias moves.  PREFIX (grain == 0) CYCLES a standing registration to a superset, which can MOVE
// the device aliases the kernels hold - that needs the device quiet and the pool's gate, so it stays
// on the caller's thread (the engine's qsa_host_arena_ensure runs it).  Posting a prefix-shaped
// ensure to the worker would race the kernels' aliases.  The builders below are therefore only the
// safe shapes, and `grain` is what tells them apart: a caller that passes 0 is asking for the cycle.
//
// The engine's one-liners for the shapes that ARE safe here.

// The chunk shape: keep `node` registered one chunk past its pre-grow watermark (ARCH 5.6).  The
// worker's handler calls HostArena::ensure_ahead(node, backed_bytes).
inline Job arena_ensure_chunk_job(int node, size_t backed_bytes, ConvId conv = kNoConv) {
    Job j;
    j.kind = JobKind::arena_ensure;
    j.conv = conv;
    j.where = Where::host_pinned;
    j.node = node;
    j.bytes = backed_bytes;
    return j;
}

// The range shape, PIECES mode only (grain > 0): bring the adopted range's registration up to
// `bytes` piece by piece.  The worker's handler calls HostArena::ensure_ahead(ptr, bytes, grain).
// grain == 0 is the PREFIX shape and must not be posted here (see above).
inline Job arena_ensure_range_job(void* ptr, size_t bytes, size_t grain, ConvId conv = kNoConv) {
    Job j;
    j.kind = JobKind::arena_ensure;
    j.conv = conv;
    j.where = Where::host_pinned;
    j.ptr = ptr;
    j.bytes = bytes;
    j.grain = grain;
    return j;
}

// ---- the worker -------------------------------------------------------------------------------------

// The `mem` thread: one worker, a bounded job queue, and a completion queue the serve loop drains.
//
// Threading (ARCH 2.1): the serve loop is the only poster (post() is the step's call, ARCH 2.4's
// "<= 0.2 us per row"), the worker is the only runner, and the serve loop is the only drainer of
// completions.  The queue and the completion queue share one mutex; the handler runs OUTSIDE it, so
// a long job never keeps the step waiting on post().  post() never blocks on the worker - a full
// queue drops the job and counts it (the watermark posts again at the next step, so nothing is
// lost but a redundant ask).
class MemWorker {
public:
    // The work.  Injected (the HostArenaOps / Broker's free-bytes pattern): the engine wires it to
    // the VMM maps and the HostArena, the CPU test wires it to counters.  Runs ON THE WORKER
    // THREAD, and only ever on it.
    using Handler = std::function<Completion(const Job&)>;

    // `depth` is the job queue's bound.  Small on purpose: the step re-posts at the next step, so a
    // deep queue would only hide a worker that is not keeping up.
    explicit MemWorker(Handler handler, size_t depth = 64)
        : handler_(std::move(handler)), depth_(depth == 0 ? 1 : depth) {
        thread_ = std::thread([this] { run(); });
    }

    MemWorker(const MemWorker&) = delete;
    MemWorker& operator=(const MemWorker&) = delete;

    // Stops the worker: every job already posted RUNS (the queue drains), then the thread joins.
    // A job posted after this is refused.  The completions of the drained jobs stay drainable.
    ~MemWorker() { stop(); }

    // The step's call.  Returns false when the queue is full or the worker is stopped - the caller
    // then waits for the backing at the next step (and PregrowGate counts it).
    bool post(const Job& job) {
        {
            std::lock_guard<std::mutex> g(mu_);
            if (stopping_) return false;
            if (queue_.size() >= depth_) {
                ++dropped_;
                return false;
            }
            queue_.push_back(job);
            ++posted_;
        }
        cv_.notify_one();
        return true;
    }

    // The serve loop's call: take up to `max` completions the worker has posted.  Non-blocking;
    // 0 when there is nothing.  Called at the step boundary, where the step already is.
    size_t drain(Completion* out, size_t max) {
        if (out == nullptr || max == 0) return 0;
        std::lock_guard<std::mutex> g(mu_);
        size_t n = 0;
        while (n < max && !done_.empty()) {
            out[n++] = done_.front();
            done_.pop_front();
        }
        return n;
    }

    // Stop and join.  Idempotent.  Drains: the jobs already posted run before the thread exits, so
    // a shutdown never loses a back the step asked for.
    void stop() {
        {
            std::lock_guard<std::mutex> g(mu_);
            if (stopping_) return;
            stopping_ = true;
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

    bool running() const {
        std::lock_guard<std::mutex> g(mu_);
        return !stopping_;
    }
    size_t queued() const {
        std::lock_guard<std::mutex> g(mu_);
        return queue_.size();
    }
    size_t depth() const { return depth_; }
    uint64_t posted() const {
        std::lock_guard<std::mutex> g(mu_);
        return posted_;
    }
    uint64_t done() const {
        std::lock_guard<std::mutex> g(mu_);
        return ran_;
    }
    uint64_t dropped() const {
        std::lock_guard<std::mutex> g(mu_);
        return dropped_;
    }
    // Completions waiting to be drained (the serve loop's backlog).
    size_t pending_completions() const {
        std::lock_guard<std::mutex> g(mu_);
        return done_.size();
    }

private:
    void run() {
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> g(mu_);
                cv_.wait(g, [this] { return stopping_ || !queue_.empty(); });
                if (queue_.empty()) {
                    if (stopping_) return;   // drained: nothing left, stop
                    continue;
                }
                job = queue_.front();
                queue_.pop_front();
            }
            // OUTSIDE the lock: a long job must never keep the step waiting on post().
            Completion c = handler_ ? handler_(job) : Completion{};
            {
                std::lock_guard<std::mutex> g(mu_);
                done_.push_back(c);
                ++ran_;
            }
        }
    }

    Handler handler_;
    size_t depth_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job> queue_;
    std::deque<Completion> done_;
    std::thread thread_;
    bool stopping_ = false;
    uint64_t posted_ = 0;
    uint64_t ran_ = 0;
    uint64_t dropped_ = 0;
};

// ---- the step's growth check (ARCH 2.2's two per-row lines) ------------------------------------------

// What one row's growth check landed on.  Two of the three are the step's ordinary course; only
// kStall is the step waiting, and that is the figure PERF-9 counts.
enum class GrowthCheck : uint8_t {
    kBacked,   // pos + window <= backed_hi and nothing to ask for: the step runs, no post
    kPosted,   // under the watermark: a back job was posted (off the step) and the step still runs
    kStall,    // pos + window > backed_hi: the backing has not caught up - the step WAITS (counted)
};

// The step's per-row growth check and pre-grow post, as ARCH 2.2's step loop states them:
//   ensure growth -> per row: pos + window <= backed_hi ?  else wait on the pre-grow (counted)
//   pre-grow      -> per row: backed_hi - pos < 4096 cells ? post a back job to `mem`
//
// The step's own cost is the two compares and, under the watermark, one post (ARCH 2.4:
// "<= 0.2 us per row").  It never maps, never registers, never takes the Ledger's lock: the
// backing is the worker's.  `backed_hi` is the caller's figure - how far the backing reaches for
// this row, in cells (the engine reads it from the slot's backed cells / the arena's registered
// prefix); this gate only compares against it.
class PregrowGate {
public:
    // `worker` may be null: the gate then only compares and counts - the engine backs on the step,
    // as it does today - and never posts.  The engine attaches its MemWorker once it has one
    // (set_worker), so the compare and the stall figure are available before the thread is.
    explicit PregrowGate(MemWorker* worker = nullptr, int64_t watermark_cells = kPreGrowCells)
        : worker_(worker), watermark_(watermark_cells <= 0 ? kPreGrowCells : watermark_cells) {}

    void set_worker(MemWorker* worker) { worker_ = worker; }
    MemWorker* worker() const { return worker_; }

    // One row.  Posts a back job when the row is under the watermark, and reports whether the step
    // may run.  The stall counter moves ONLY when the step must wait - a post under the watermark
    // is not a stall (the backing is ahead, the ask is to keep it ahead).
    GrowthCheck check(ConvId conv, Where where, int dev, int64_t pos, int64_t window, int64_t backed_hi) {
        const int64_t room = backed_hi - pos;
        bool posted = false;
        if (room < watermark_ && worker_ != nullptr) {
            Job job;
            job.kind = JobKind::back;
            job.conv = conv;
            job.where = where;
            job.dev = dev;
            job.cells = back_cells_;
            job.seq = ++seq_;
            posted = worker_->post(job);
            if (posted) ++posts_;
        }
        if (pos + window <= backed_hi) {
            return posted ? GrowthCheck::kPosted : GrowthCheck::kBacked;
        }
        ++grow_stall_total_;
        return GrowthCheck::kStall;
    }

    // The cells one back job asks for.  The worker's handler maps this many; asking for a watermark's
    // worth keeps the next step's compare out of the watermark without a second post per step.
    void set_back_cells(int64_t cells) { back_cells_ = cells <= 0 ? kPreGrowCells : cells; }
    int64_t back_cells() const { return back_cells_; }

    int64_t watermark_cells() const { return watermark_; }
    // saguaro_grow_stall_total (SPEC PERF-9): the steps that had to wait for the backing.  Target 0.
    uint64_t grow_stall_total() const { return grow_stall_total_; }
    // Back jobs posted (not stalls: the ask that keeps the backing ahead).
    uint64_t posts() const { return posts_; }

private:
    MemWorker* worker_;
    int64_t watermark_;
    int64_t back_cells_ = kPreGrowCells;
    uint64_t seq_ = 0;
    uint64_t grow_stall_total_ = 0;
    uint64_t posts_ = 0;
};

// ---- the step's host seconds, per step class (ARCH 2.4; SPEC PERF-9, OBS-3) --------------------------

// The step classes the host-seconds figure is kept per.  ARCH 2.1 splits the runtime's steps in two
// by who runs them and what they do - "decode runs only on sched; prefill runs on sched or on one
// reader at a time per ReadCtx" - and ARCH 2.4's budget is the decode step's; the reader's step is
// the other class the engine reports.
enum class StepClass : uint8_t {
    decode = 0,   // the shared decode step (SCHED-1) - ARCH 2.4's budget
    prefill = 1,  // a prompt read's step (ARCH 2.1's reader)
    kStepClassCount,
};

inline const char* step_class_name(StepClass c) {
    switch (c) {
        case StepClass::decode: return "decode";
        case StepClass::prefill: return "prefill";
        case StepClass::kStepClassCount: break;
    }
    return "?";
}

// The three /metrics facts as one INFO value list, for an engine that counts them without the StepHostClock /
// PregrowGate pair (the Metal engine: its window brackets kv_fit per class and counts the steps that had to grow -
// the P3 exit's g3-metrics found them absent on the Mac).  The names and the format are info_facts' below.
inline std::string step_info_facts(double decode_s, double prefill_s, uint64_t grow_stalls) {
    char buf[192];
    std::snprintf(buf, sizeof(buf),
                  "saguaro_step_host_seconds_decode=%.9f saguaro_step_host_seconds_prefill=%.9f saguaro_grow_stall_total=%llu",
                  decode_s, prefill_s, static_cast<unsigned long long>(grow_stalls));
    return buf;
}

// saguaro_step_host_seconds per step class: the runtime's OWN host seconds, accumulated per class.
// The engine brackets each step with begin()/end() around its host work (the drain, the boundary
// checks, the growth check, the pre-grow post - ARCH 2.4's budget table) and the model's time stays
// out of it ("The budget excludes the drafter and the model", ARCH 2.4).  One step of a class is in
// flight at a time (the step loop is one thread per class), so a begin/end pair per class is enough.
class StepHostClock {
public:
    using Clock = std::chrono::steady_clock;

    void begin(StepClass c) {
        if (!valid(c)) return;
        starts_[idx(c)] = Clock::now();
        running_[idx(c)] = true;
    }

    void end(StepClass c) {
        if (!valid(c)) return;
        const size_t i = idx(c);
        if (!running_[i]) return;
        running_[i] = false;
        total_[i] += std::chrono::duration<double>(Clock::now() - starts_[i]).count();
        ++steps_[i];
    }

    // The accumulated host seconds for one class.
    double seconds(StepClass c) const { return valid(c) ? total_[idx(c)] : 0.0; }
    // How many steps of one class were bracketed.
    uint64_t steps(StepClass c) const { return valid(c) ? steps_[idx(c)] : 0; }
    // The mean host seconds per step of one class (0 when none was bracketed).
    double mean_seconds(StepClass c) const {
        const uint64_t n = steps(c);
        return n == 0 ? 0.0 : seconds(c) / static_cast<double>(n);
    }

    // The INFO facts the engine prints for them (OBS-3: "step time and the step's host overhead";
    // the server folds INFO facts into /metrics' engine section, so no server or Monitor change is
    // needed for the figures to arrive).  One key per class, plus the stall total when a gate is
    // handed in.  The keys CARRY THE SPEC METRIC NAMES (PERF-9: "/metrics reports
    // saguaro_step_host_seconds and saguaro_grow_stall_total"; ARCH 2.4: "The engine reports
    // saguaro_step_host_seconds per step class"): the server spreads the info keys into /metrics
    // verbatim (serve/server.py:7026), so the facts arrive under the contract's own names -
    // saguaro_step_host_seconds_decode / saguaro_step_host_seconds_prefill (the flat INFO fact
    // channel cannot carry a Prometheus label, so the step class rides as a key suffix) and
    // saguaro_grow_stall_total - and not only under the right values.
    std::string info_facts(const PregrowGate* gate = nullptr) const {
        std::string out;
        char buf[128];
        for (int c = 0; c < static_cast<int>(StepClass::kStepClassCount); ++c) {
            const StepClass cls = static_cast<StepClass>(c);
            std::snprintf(buf, sizeof(buf), "saguaro_step_host_seconds_%s=%.9f", step_class_name(cls),
                          seconds(cls));
            out += buf;
            out += " ";
        }
        if (gate != nullptr) {
            std::snprintf(buf, sizeof(buf), "saguaro_grow_stall_total=%llu",
                          static_cast<unsigned long long>(gate->grow_stall_total()));
            out += buf;
        }
        return out;
    }

private:
    static bool valid(StepClass c) {
        return static_cast<size_t>(c) < static_cast<size_t>(StepClass::kStepClassCount);
    }
    static size_t idx(StepClass c) { return static_cast<size_t>(c); }

    static constexpr size_t kClasses = static_cast<size_t>(StepClass::kStepClassCount);
    Clock::time_point starts_[kClasses] {};
    bool running_[kClasses] {};
    double total_[kClasses] {};
    uint64_t steps_[kClasses] {};
};

}  // namespace saguaro::mem