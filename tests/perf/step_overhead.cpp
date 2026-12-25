// tests/perf/step_overhead.cpp - the PERF-9 hot-path budget's CI micro-benchmark (SPEC PERF-9;
// ref/ARCH-saguaro.md 2.2 + 2.4; ref/P3-BREAKDOWN.md's p3-step-overhead row: "the per-step library
// calls (claims check, growth check, displacement check, broker flag) at 1/4/16 rows, 10,000 steps,
// fail at 2x budget").  CPU only: gpu::fake (maya::gpu::fake) with zero-cost kernels is the device,
// and the three P3 A-libraries are the step's own work:
//
//   * the claim/growth comparison per row   - saguaro::conv::ClaimBook::grow (runtime/conv)
//   * the broker's "anything queued" flag   - saguaro::mem::Broker::has_queued (runtime/mem)
//   * the displacement check, nothing blocked - saguaro::sched::deadlock_break (runtime/sched)
//   * the pre-grow watermark compare per row - backed_hi - pos < 4096 cells (ARCH 2.2's post rule;
//     the back job itself is off the step, p3-mem-thread-pregrow)
//   * the event enqueue per row             - gf::event_record, the token event (ARCH 2.4: <= 0.5 us/row)
//
// The model is NOT in the measured region (ARCH 2.4: "the budget excludes the drafter and the
// model"); the fake is configured with kernel_seconds = 0 so any stand-in kernel is zero-cost.
//
// The bar (ARCH 2.4): the runtime's own host work per decode step is <= 50 us at 16 rows on
// mangonel's AVX1 Xeon (E5-2660 v2), and the CI test fails at 2x the budget (median).  CI hosts are
// not mangonel, so the bar is SCALED by a calibration loop: a dependent-iteration chain of known
// shape is timed on THIS host and compared against the same chain's expected time on mangonel
// (kCalibReferenceUs below).  scale = measured / reference; the fail bar is 2 * 50 us * scale, and
// the same scaled bar is applied at every row count (the 50 us figure is the 16-row step's budget;
// fewer rows can only be faster, so a slower small-row median names a real regression in the
// per-step fixed work).  The calibration's mangonel figure is an ESTIMATE (4 cycles per dependent
// iteration at the E5-2660 v2's 2.2 GHz base); REPORT-p3-step-overhead.md carries the open question
// to re-anchor it with a measurement on the card host.
//
// Build (the CMake seat is the Release-only step_overhead target):
//   c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -pthread -DSAGUARO_MEM_LEDGER_TEST_HOOKS=1
//       -Iinclude -Isrc/gpu/fake -Iruntime/mem/include -Iruntime/conv/include -Iruntime/sched/include
//       tests/perf/step_overhead.cpp src/gpu/fake/gpu_fake.cpp -o step_overhead
//
// No GPU, no CUDA toolkit, no engine (the gpu_fake_test pattern).

#ifndef SAGUARO_MEM_LEDGER_TEST_HOOKS
#error "step_overhead must be built with -DSAGUARO_MEM_LEDGER_TEST_HOOKS=1 - the ledger mutex hook is the item 2 assertion"
#endif

#include "gpu_fake.hpp"

#include "saguaro/conv/claims.hpp"
#include "saguaro/mem/broker.hpp"
#include "saguaro/sched/displace.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace gf = maya::gpu::fake;
namespace sc = saguaro::conv;
namespace sm = saguaro::mem;
namespace ss = saguaro::sched;

using SteadyClock = std::chrono::steady_clock;

// ---- the run's shape --------------------------------------------------------------------------------

static constexpr int kSteps = 10000;        // the plan's loop length, per row count
static constexpr int kWarmup = 1000;        // steady state first: the caches and the branch predictors settle
static constexpr int kRows[] = {1, 4, 16};  // the plan's three row counts

// The claim book's inputs.  A conversation is admitted at prompt 64K with the family's compiled
// answer_reserve (32768 cells, config::kAnswerReserve), so its claim is 98304 cells; the step walks
// pos from the prompt up, warmup + measure together at most 11000 cells, so every grow() lands on
// kInside - growth inside a claim always succeeds (MEM-6), the broker is never consulted.
static constexpr sc::Cells kPrompt = 65536;
static constexpr sc::Cells kMaxNew = 32768;
static constexpr sc::Cells kMaxContext = 1 << 20;
static constexpr sc::Cells kPoolCells = 2 << 20;   // > 16 * 98304: every claim books at once
static constexpr sc::Cells kBytesPerCell = 262144; // 256 KiB cells: the broker's unit, unused on kInside

// The pre-grow watermark (ARCH 2.2: "backed_hi - pos < 4096 cells ? post a back job").  Steady state
// keeps backed_hi far past the watermark, so the compare is the whole per-row cost.
static constexpr std::int64_t kPreGrowCells = 4096;
static constexpr std::int64_t kBackedHi = 1 << 20;

// ---- the calibration (how the bar scales across CI hosts) -------------------------------------------

// The mangonel figure for kCalibOps dependent iterations of the chain below: an imul (3 cycles) +
// add (1) latency-bound chain at the E5-2660 v2's 2.2 GHz base clock = 2^20 * 4 / 2.2e9 s ~ 1907 us.
// An ESTIMATE, not a measurement - REPORT-p3-step-overhead.md's open question re-anchors it.
static constexpr double kCalibReferenceUs = 1907.0;

// The bar's scale is clamped so a pathologically slow or fast host cannot inflate or collapse it:
// outside [0.25x, 16x] of mangonel the number stops meaning "the same work" anyway.
static constexpr double kScaleMin = 0.25;
static constexpr double kScaleMax = 16.0;

static std::uint64_t g_sink = 0;  // keeps the measured work's results live (nothing is optimised away)

static double to_us(SteadyClock::duration d) {
    return std::chrono::duration<double, std::micro>(d).count();
}

// One dependent-iteration chain: every iteration waits on the previous one, so the loop runs at the
// host's scalar latency, not its throughput - the fairest single number across CI hosts.
static double calibrate_us() {
    constexpr std::uint64_t kCalibOps = 1ull << 20;
    const auto t0 = SteadyClock::now();
    std::uint64_t x = 0x243F6A8885A308D3ull;
    for (std::uint64_t i = 0; i < kCalibOps; ++i) {
        x = x * 0x2545F4914F6CDD1Dull + (i | 1ull);
    }
    const auto t1 = SteadyClock::now();
    g_sink ^= x;
    return to_us(t1 - t0);
}

// ---- the fake backend counter (step 2: no allocation in steady state) ------------------------------

// The Ledger's backend for this run: every allocation call is counted, so the run can prove the
// steady-state step path allocates nothing (PERF-9: "no ledger lock and no device sync in steady
// state"; the ledger's mutex has its own hook, SAGUARO_MEM_LEDGER_TEST_HOOKS, in ledger.hpp).
class CountingBackend : public sm::Backend {
public:
    sm::BackendError alloc_device(int dev, size_t bytes, void** ptr) override {
        (void)dev;
        ++allocs_;
        *ptr = alloc_raw(bytes);
        return *ptr != nullptr ? sm::BackendError::ok : sm::BackendError::out_of_memory;
    }
    sm::BackendError free_device(void* ptr) override {
        std::free(ptr);
        return sm::BackendError::ok;
    }
    sm::BackendError alloc_host(size_t bytes, bool pinned, void** ptr) override {
        (void)pinned;
        ++allocs_;
        *ptr = alloc_raw(bytes);
        return *ptr != nullptr ? sm::BackendError::ok : sm::BackendError::out_of_memory;
    }
    sm::BackendError free_host(void* ptr) override {
        std::free(ptr);
        return sm::BackendError::ok;
    }
    sm::BackendError register_host(void* ptr, size_t bytes) override {
        (void)ptr;
        (void)bytes;
        ++regs_;
        return sm::BackendError::ok;
    }
    sm::BackendError unregister_host(void* ptr) override {
        (void)ptr;
        return sm::BackendError::ok;
    }
    sm::BackendError mem_get_info(int dev, size_t* free_bytes, size_t* total_bytes) override {
        (void)dev;
        *free_bytes = kCapacityBytes;
        *total_bytes = kCapacityBytes;
        return sm::BackendError::ok;
    }
    const char* name() const override { return "counting_fake"; }

    uint64_t allocs() const { return allocs_; }
    uint64_t regs() const { return regs_; }
    void reset() {
        allocs_ = 0;
        regs_ = 0;
    }

private:
    static constexpr uint64_t kCapacityBytes = 8ull << 30;
    static void* alloc_raw(size_t bytes) { return std::malloc(bytes == 0 ? 1 : bytes); }
    uint64_t allocs_ = 0;
    uint64_t regs_ = 0;
};

// ---- one row count's run ------------------------------------------------------------------------------

struct RunOut {
    double median_us = 0.0;
    bool ok = true;
};

static double median_of(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 == 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// The whole run at one row count: setup (admission, capacity, events, the flag's one proof), the
// warmup, then the measured loop.  Everything inside the measured region is exactly what the P3
// step adds per step - nothing else (no model, no kernel, no ledger mutex, no allocation).
static RunOut run_rows(int rows) {
    RunOut out;

    // The fake device: zero-cost kernels (kernel_seconds stays 0 - the default), one device.
    gf::Config cfg;
    cfg.kernel_seconds = 0.0;
    gf::configure(cfg);

    gf::Stream stream = nullptr;
    if (gf::stream_create(&stream) != gf::kSuccess) {
        std::fprintf(stderr, "FAIL: stream_create\n");
        out.ok = false;
        return out;
    }
    std::vector<gf::Event> events(static_cast<size_t>(rows), nullptr);
    for (int r = 0; r < rows; ++r) {
        if (gf::event_create(&events[static_cast<size_t>(r)], 0) != gf::kSuccess) {
            std::fprintf(stderr, "FAIL: event_create\n");
            out.ok = false;
            gf::stream_destroy(stream);
            return out;
        }
    }

    // The ledger + the broker: the broker's free-bytes source is the ledger's lock-free view
    // (ARCH 2.1: `stat` reads the atomics; the mutex is for the writers, never the step path).  The
    // step path never calls grow() - the claim book answers kInside - so the lambda below is wiring
    // only; the ledger's own guarantees are asserted in step 2's checks.
    CountingBackend backend;
    sm::Ledger ledger(backend);
    constexpr uint64_t kCapacity = 8ull << 30;
    ledger.register_capacity(sm::Where::device, 0, sm::kNoNode, kCapacity);
    sm::Broker broker([&ledger](sm::Where w, int d) -> uint64_t {
        const uint64_t backed = ledger.backed(w, d);
        return backed < kCapacity ? kCapacity - backed : 0;
    });

    // The broker's "anything queued" flag, proven once at setup: a loan in the books is queued work
    // (its reclaim waits for the lender's quiet point); once the quiet point has passed and the loan
    // is reclaimed, nothing is.
    {
        sm::Loan loan;
        loan.lender = sm::Owner::other;
        loan.borrower = sm::Owner::kv;
        loan.where = sm::Where::device;
        loan.dev = 0;
        loan.bytes = 4096;
        const sm::LoanId id = broker.lend(std::move(loan));
        if (id == sm::kNoLoan || !broker.has_queued()) {
            std::fprintf(stderr, "FAIL: a lent loan is queued work\n");
            out.ok = false;
        }
        broker.note_quiet(sm::QuietPoint::decode_step_end, sm::Where::device, 0);
        if (!broker.reclaim(id) || broker.has_queued()) {
            std::fprintf(stderr, "FAIL: a reclaimed loan leaves nothing queued\n");
            out.ok = false;
        }
    }

    // The counters work before they prove anything: one setup-time allocation through the ledger
    // moves both the backend's allocation count and the ledger mutex hook's lock count; the block
    // goes back, both counters reset - from here on the run is the steady state's own proof.
    {
        sm::Tag tag;
        tag.owner = sm::Owner::kv;
        tag.conv = 1;
        sm::Block blk;
        if (!ledger.alloc(sm::Where::device, 0, 4096, tag, &blk)) {
            std::fprintf(stderr, "FAIL: the setup allocation through the ledger\n");
            out.ok = false;
        }
        if (backend.allocs() == 0 || sm::LedgerMutex::locks() == 0) {
            std::fprintf(stderr, "FAIL: the steady-state counters do not count\n");
            out.ok = false;
        }
        ledger.free_block(blk);
    }
    backend.reset();
    sm::LedgerMutex::reset_lock_count();

    // (p3-step-overhead 1: the hook counts ACQUISITIONS - a try_lock that fails is not one and must not
    //  move the count.  std::mutex::try_lock on a mutex the calling thread already holds is UB, so a
    //  second thread holds it while this one's try_lock fails.)
    {
        sm::LedgerMutex m;
        std::atomic<int> held{0};
        std::thread holder([&] {
            m.lock();
            held.store(1);
            while (held.load() == 1) std::this_thread::yield();
            m.unlock();
        });
        while (held.load() == 0) std::this_thread::yield();
        const bool got = m.try_lock();                       // must fail: the holder owns m
        const std::uint64_t counted = sm::LedgerMutex::locks();
        held.store(2);                                       // let the holder unlock
        holder.join();
        if (got || counted != 1) {
            std::fprintf(stderr, "FAIL: a failed try_lock %s\n",
                         got ? "succeeded on a held mutex" : "counted as a lock");
            out.ok = false;
        }
        sm::LedgerMutex::reset_lock_count();
    }

    // The claims: every row is an admitted conversation at its prompt position.
    sc::ClaimBook book(kPoolCells, kBytesPerCell, "qfn");
    std::vector<sc::ConvId> convs(static_cast<size_t>(rows));
    std::vector<std::int64_t> pos(static_cast<size_t>(rows), kPrompt);
    for (int r = 0; r < rows; ++r) {
        convs[static_cast<size_t>(r)] = static_cast<sc::ConvId>(r + 1);
        book.admit(convs[static_cast<size_t>(r)], kPrompt, kMaxNew, kMaxContext);
    }

    // The displacement table: every row running, nothing growing, nothing blocked - the steady-state
    // input to the check the step makes each step.
    std::vector<ss::ConvState> states(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
        ss::ConvState& c = states[static_cast<size_t>(r)];
        c.id = r;
        c.base_rank = saguaro::config::kDefaultRank;
        c.admitted_at = static_cast<double>(r);
        c.resumed_at = -1.0;
        c.growing = false;
        c.blocked = false;
    }
    ss::DisplaceInput din;
    din.convs = states;
    din.grower = -1;
    din.table_exhausted = false;  // the give-way table is only consulted when a growth is blocked
    din.now = 0.0;

    std::vector<std::int64_t> backed_hi(static_cast<size_t>(rows), kBackedHi);

    // The step body: exactly the P3 per-step calls, in ARCH 2.2's order.
    std::vector<double> g_times;
    g_times.reserve(static_cast<size_t>(kWarmup + kSteps));
    auto step_once = [&](bool measure) {
        const auto t0 = measure ? SteadyClock::now() : SteadyClock::time_point{};
        for (int r = 0; r < rows; ++r) {
            const sc::GrowResult g = book.grow(convs[static_cast<size_t>(r)], pos[static_cast<size_t>(r)]);
            if (g.outcome != sc::GrowOutcome::kInside) {
                std::fprintf(stderr, "FAIL: a steady-state grow left kInside (row %d)\n", r);
                out.ok = false;
                return;
            }
            g_sink += static_cast<std::uint64_t>(g.claim_cells);
        }
        const bool queued = broker.has_queued();  // the idle boundary's one flag check (ARCH 2.3)
        g_sink += queued ? 1u : 0u;
        const auto brk = ss::deadlock_break(din);  // nothing blocked: the check answers nullopt
        if (brk.has_value()) {
            std::fprintf(stderr, "FAIL: a deadlock break fired with nothing blocked\n");
            out.ok = false;
            return;
        }
        for (int r = 0; r < rows; ++r) {
            const std::int64_t room = backed_hi[static_cast<size_t>(r)] - pos[static_cast<size_t>(r)];
            if (room < kPreGrowCells) {
                // The back job is posted off the step (p3-mem-thread-pregrow); steady state never
                // reaches here - if it does, the run is not measuring the budget's steady state.
                std::fprintf(stderr, "FAIL: the pre-grow watermark fired in steady state (row %d)\n", r);
                out.ok = false;
                return;
            }
            if (gf::event_record(events[static_cast<size_t>(r)], stream) != gf::kSuccess) {
                std::fprintf(stderr, "FAIL: event_record\n");
                out.ok = false;
                return;
            }
        }
        for (int r = 0; r < rows; ++r) ++pos[static_cast<size_t>(r)];
        if (measure) g_times.push_back(to_us(SteadyClock::now() - t0));
    };

    for (int i = 0; i < kWarmup; ++i) step_once(false);
    for (int i = 0; i < kSteps; ++i) step_once(true);

    out.median_us = median_of(g_times);

    // Item 2's assertions (PERF-9: "no ledger lock and no device sync in steady state"): across the
    // warmup AND the measured loop the step path took no ledger mutex (the hook's count is still
    // zero) and allocated nothing (the backend's counters are still zero).
    if (sm::LedgerMutex::locks() != 0) {
        std::fprintf(stderr, "FAIL: the steady-state step path took the ledger mutex (%llu times)\n",
                     static_cast<unsigned long long>(sm::LedgerMutex::locks()));
        out.ok = false;
    }
    if (backend.allocs() != 0 || backend.regs() != 0) {
        std::fprintf(stderr, "FAIL: the steady-state step path allocated (%llu allocs, %llu regs)\n",
                     static_cast<unsigned long long>(backend.allocs()),
                     static_cast<unsigned long long>(backend.regs()));
        out.ok = false;
    }

    for (gf::Event e : events) gf::event_destroy(e);
    gf::stream_destroy(stream);
    return out;
}

int main() {
    std::printf("step_overhead (PERF-9 / ARCH 2.4): the P3 per-step calls on gpu::fake, "
                "zero-cost kernels, %d steps\n", kSteps);

    const double calib = calibrate_us();
    double scale = calib / kCalibReferenceUs;
    if (scale < kScaleMin) scale = kScaleMin;
    if (scale > kScaleMax) scale = kScaleMax;
    const double bar_us = 2.0 * 50.0 * scale;  // ARCH 2.4: fail at 2x the 50 us budget, scaled
    std::printf("calibration: %llu dependent iterations in %.1f us (mangonel reference %.0f us) "
                "-> scale %.3fx\n",
                1ull << 20, calib, kCalibReferenceUs, scale);
    std::printf("bar: 50 us at 16 rows, fail at 2x -> %.1f us on this host (every row count)\n", bar_us);

    bool all_ok = true;
    for (int rows : kRows) {
        const RunOut run = run_rows(rows);
        if (!run.ok) {
            all_ok = false;
            std::printf("rows=%-2d  FAIL (a check fired, see above)\n", rows);
            continue;
        }
        const bool within = run.median_us <= bar_us;
        all_ok = all_ok && within;
        std::printf("rows=%-2d  median %.3f us  %s\n", rows, run.median_us, within ? "OK" : "OVER BUDGET");
    }

    std::printf("sink=%llu\n", static_cast<unsigned long long>(g_sink));
    std::printf("%s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}