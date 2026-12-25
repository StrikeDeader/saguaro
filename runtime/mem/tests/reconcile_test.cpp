// runtime/mem/tests/reconcile_test.cpp - the p2-reconcile CPU unit test (MEM-3, D-007, D-039;
// ARCH 5.1's per-platform table): the reconcile's math, the leak detector and the platform parsers,
// all on CPU against a fake backend - no GPU, no CUDA, no engine (the ledger_test pattern).
#include "saguaro/mem/ledger.hpp"
#include "saguaro/mem/platform_use.hpp"
#include "saguaro/mem/reconcile.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>

using namespace saguaro::mem;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

constexpr uint64_t KiB = 1024ull;
constexpr uint64_t MiB = 1024ull * KiB;
constexpr uint64_t GiB = 1024ull * MiB;

// The fake device backend (the ledger_test pattern) with a controllable mem_get_info per card -
// the ApproxDeviceUse source. Every alloc is tracked, every free must match a live one.
class FakeBackend : public Backend {
public:
    BackendError alloc_device(int dev, size_t bytes, void** ptr) override {
        if (ptr == nullptr || dev < 0) return BackendError::invalid_argument;
        *ptr = nullptr;
        if (bytes == 0) return BackendError::ok;
        *ptr = make(dev, bytes, 'D');
        return *ptr != nullptr ? BackendError::ok : BackendError::out_of_memory;
    }
    BackendError free_device(void* ptr) override { return release(ptr, 'D'); }
    BackendError alloc_host(size_t bytes, bool pinned, void** ptr) override {
        if (ptr == nullptr) return BackendError::invalid_argument;
        *ptr = make(-1, bytes, pinned ? 'P' : 'H');
        return *ptr != nullptr ? BackendError::ok : BackendError::out_of_memory;
    }
    BackendError free_host(void* ptr) override { return release(ptr, 0); }
    BackendError register_host(void* ptr, size_t bytes) override {
        (void)bytes;
        auto it = live_.find(ptr);
        if (it == live_.end()) return BackendError::invalid_argument;
        it->second.registered = true;
        return BackendError::ok;
    }
    BackendError unregister_host(void* ptr) override {
        auto it = live_.find(ptr);
        if (it == live_.end()) return BackendError::invalid_argument;
        it->second.registered = false;
        return BackendError::ok;
    }
    BackendError mem_get_info(int dev, size_t* free_bytes, size_t* total_bytes) override {
        if (free_bytes == nullptr || total_bytes == nullptr) return BackendError::invalid_argument;
        auto it = mem_info_.find(dev);
        if (it == mem_info_.end()) return BackendError::unsupported;
        *free_bytes = static_cast<size_t>(it->second.first);
        *total_bytes = static_cast<size_t>(it->second.second);
        return BackendError::ok;
    }
    const char* name() const override { return "fake"; }

    void set_mem_info(int dev, uint64_t free_b, uint64_t total_b) { mem_info_[dev] = {free_b, total_b}; }
    size_t live_count() const { return live_.size(); }

private:
    struct Entry {
        size_t bytes = 0;
        char kind = 0;
        bool registered = false;
    };
    void* make(int dev, size_t bytes, char kind) {
        void* p = std::malloc(bytes == 0 ? 1 : bytes);
        if (p != nullptr) live_.emplace(p, Entry{bytes, kind, false});
        (void)dev;
        return p;
    }
    BackendError release(void* ptr, char kind) {
        auto it = live_.find(ptr);
        if (it == live_.end()) return BackendError::invalid_argument;
        if (kind != 0 && it->second.kind != kind) return BackendError::invalid_argument;
        live_.erase(it);
        std::free(ptr);
        return BackendError::ok;
    }
    std::map<void*, Entry> live_;
    std::map<int, std::pair<uint64_t, uint64_t>> mem_info_;   // dev -> (free, total)
};

Tag mktag(Owner owner, int dev = 0, ConvId conv = kNoConv) {
    Tag t;
    t.owner = owner;
    t.dev = dev;
    t.conv = conv;
    return t;
}

bool has(const std::string& hay, const char* needle) { return hay.find(needle) != std::string::npos; }

}  // namespace

int main() {
    {   // parse_proc_status: the /proc/self/status shape (colon after the key, kB values)
        const ProcStatusFigures f = parse_proc_status(
            "Name:\ttest\nUid:\t1000\nVmPeak:\t  2000000 kB\nVmSize:\t  1500000 kB\n"
            "VmLck:\t   32768 kB\nVmPin:\t   65536 kB\nVmRSS:\t  1048576 kB\nVmData:\t200000 kB\n");
        check(f.valid, "the status figures parse");
        check(f.rss == GiB, "VmRSS is the resident set");
        check(f.pinned == 96ull * MiB, "VmPin + VmLck are the pinned figure");
        const ProcStatusFigures g = parse_proc_status("Name:\ttest\nVmData:\t200000 kB\n");
        check(!g.valid, "no VmRSS: the host figure is unknown");
        const ProcStatusFigures h = parse_proc_status("");
        check(!h.valid, "empty text is invalid");
        const ProcStatusFigures k = parse_proc_status("VmRSS:\t  4096 kB\n");
        check(k.valid && k.pinned == 0, "the pinned figure is optional");
    }

    {   // parse_smaps_rollup: the smaps shape (no colon, kB values)
        const SmapsRollupFigures f = parse_smaps_rollup(
            "Rss:               1048576 kB\nPss:                524288 kB\n"
            "Private_Dirty:      262144 kB\nSwap:                    0 kB\n");
        check(f.valid, "the rollup figures parse");
        check(f.rss == GiB && f.private_dirty == 256ull * MiB, "Rss and Private_Dirty");
        const SmapsRollupFigures g = parse_smaps_rollup("Pss:  100 kB\n");
        check(!g.valid, "no Rss: invalid");
    }

    FakeBackend fake;
    fake.set_mem_info(0, 8 * GiB, 16 * GiB);
    Ledger led(fake);
    Reconciler rec(led);
    Block b{}, hp{}, hn{};   // live across the blocks below (the footprint / metrics read them), freed at the end

    {   // the device view: backed + named overheads vs the platform's figure (MEM-3)
        led.register_capacity(Where::device, 0, kNoNode, 16 * GiB);
        check(led.alloc(Where::device, 0, 100 * MiB, mktag(Owner::weights, 0), &b), "alloc weights");
        led.note_overhead(Where::device, 0, "driver", 300 * MiB);

        ProcessUse use;
        use.source = "test";
        use.device.push_back({0, 400 * MiB, true});   // 100 backed + 300 overheads

        ReconcileResult r = rec.reconcile(use);
        check(r.ok, "an exact figure is ok");
        check(r.views.size() == 1 && r.views[0].gap == 0, "the gap is zero");
        check(r.views[0].ledger_bytes == 400 * MiB, "the ledger side is backed + overheads");
        check(r.log_line.empty(), "no log line when ok");
        check(!r.metrics.empty(), "the metrics are always filled");

        use.device[0].bytes = 470 * MiB;
        r = rec.reconcile(use);
        check(!r.ok && r.views[0].over_bound, "+70 MiB is over the 64 MiB bound");
        check(r.views[0].gap == static_cast<int64_t>(70 * MiB), "the gap is platform - ledger");
        check(has(r.log_line, "dev=0"), "the log line names the device");
        check(has(r.log_line, "weights"), "the log line names the top owners (MEM-3's warn shape)");
        check(r.log_line.find('\n') == std::string::npos, "the log line is one human line (OBS-2)");

        use.device[0].bytes = 330 * MiB;
        r = rec.reconcile(use);
        check(!r.ok && r.views[0].gap == -static_cast<int64_t>(70 * MiB), "-70 MiB is over too");

        use.device[0].bytes = 460 * MiB;
        r = rec.reconcile(use);
        check(r.ok, "+60 MiB stays inside the bound");

        use.device[0].bytes = 464 * MiB;   // exactly 64 MiB: "above" the bound, not at it (D-007)
        r = rec.reconcile(use);
        check(r.ok, "exactly at the bound is not over");

        use.device.clear();
        r = rec.reconcile(use);
        check(r.ok && r.views.empty(), "a view without a figure is not checked");

        use.device.push_back({0, 400 * MiB, false});   // invalid
        r = rec.reconcile(use);
        check(r.views.empty(), "an invalid figure is not checked");

        use.device[0] = ProcessUse::DeviceFigure{0, 420 * MiB, true};   // 20 MiB over
        Reconciler rec16(led, 16 * MiB, Reconciler::kDefaultHostBound);
        check(!rec16.reconcile(use).ok, "20 MiB is over the tightened 16 MiB bound (D-007's later step)");
        check(rec.reconcile(use).ok, "...and inside the default 64 MiB bound");
    }

    {   // the unified kind reconciles like a device view (CTX-3: one pool counted once)
        FakeBackend fake3;
        Ledger led3(fake3);
        Reconciler rec3(led3);
        Block bu;
        check(led3.alloc(Where::unified, 0, 10 * MiB, mktag(Owner::kv), &bu), "alloc unified");
        ProcessUse use3;
        ProcessUse::DeviceFigure fu;
        fu.dev = 0;
        fu.bytes = 10 * MiB;
        fu.valid = true;
        use3.device.push_back(fu);
        ReconcileResult r3 = rec3.reconcile(use3);
        check(r3.ok && r3.views.size() == 1 && r3.views[0].where == Where::unified,
              "the unified view reconciles");
        fu.bytes = 80 * MiB;
        use3.device[0] = fu;
        r3 = rec3.reconcile(use3);
        check(!r3.ok && r3.views[0].over_bound, "the unified view over bound");
        check(has(r3.log_line, "unified dev=0"), "the log line labels the unified view");
        led3.free_block(bu);
    }

    {   // the host: RSS vs the ledger's host kinds (ARCH 5.1's host line)
        check(led.alloc(Where::host_pageable, kNoDevice, 100 * MiB, mktag(Owner::other), &hp),
              "alloc pageable host");
        check(led.alloc(Where::host_pinned, kNoDevice, 50 * MiB, mktag(Owner::pinned_staging), &hn),
              "alloc pinned host");
        ProcessUse use;
        use.source = "proc-status";
        use.host_valid = true;
        use.host_rss = 150 * MiB;
        use.host_pinned = 96 * MiB;
        ReconcileResult r = rec.reconcile(use);
        check(r.host_checked && r.host_gap == 0 && r.ok, "the host figure matches the host kinds");

        use.host_rss = 150 * MiB + 256 * MiB;
        r = rec.reconcile(use);
        check(r.ok, "exactly at the host bound is not over");

        use.host_rss = 150 * MiB + 256 * MiB + 1;
        r = rec.reconcile(use);
        check(!r.ok && r.host_over_bound, "1 byte over the host bound is over");
        check(has(r.log_line, "host gap="), "the log line carries the host part");
        check(has(r.log_line, "pinned=96.00 MiB"), "the log line carries the pinned figure");
        use.host_valid = false;
    }

    {   // the unified platform's one figure (Apple's task_info) vs the whole ledger (MEM-3)
        // the ledger holds: device 100 + 300 overheads + host 100 + 50 = 550 MiB
        ProcessUse use;
        use.source = "task_info";
        use.footprint_valid = true;
        use.footprint = 550 * MiB;
        ReconcileResult r = rec.reconcile(use);
        check(r.footprint_checked && r.footprint_gap == 0 && r.ok, "the footprint matches the whole ledger");
        check(r.footprint_ledger == 550 * MiB, "the ledger side is every view's backed + overheads");

        use.footprint = 550 * MiB + 256 * MiB + 1;
        r = rec.reconcile(use);
        check(!r.ok && r.footprint_over_bound, "the footprint over the bound is over");
        check(has(r.log_line, "footprint gap="), "the log line carries the footprint part");
    }

    {   // the metrics + the approximate label (OBS-3; MEM-3: Windows warns instead of failing)
        ProcessUse use;
        use.source = "mem_get_info";
        use.approximate = true;
        ProcessUse::DeviceFigure fig;
        fig.dev = 0;
        fig.bytes = 470 * MiB;   // 70 MiB over
        fig.valid = true;
        use.device.push_back(fig);
        use.host_valid = true;
        use.host_rss = 150 * MiB;
        ReconcileResult r = rec.reconcile(use);
        bool saw_gap = false, saw_host = false, saw_over = false;
        for (const std::string& m : r.metrics) {
            if (m == "saguaro_reconcile_gap_bytes{dev=0}=73400320") saw_gap = true;   // 70 MiB
            if (m == "saguaro_reconcile_host_gap_bytes=0") saw_host = true;
            if (m == "saguaro_reconcile_over_bound=1") saw_over = true;
        }
        check(saw_gap, "the per-card gap metric is there");
        check(saw_host, "the host gap metric is there");
        check(saw_over, "the over_bound flag is there");
        check(r.approximate && has(r.log_line, "approximate (warn only)"),
              "the approximate source is labelled (MEM-3)");
    }

    {   // the leak detector: the window is MEM-3's 30 min
        check(LeakDetector::kDefaultWindowMs == 30ull * 60 * 1000, "the leak window is 30 min");
    }

    {   // an owner whose bytes only grow across idle periods is a leak, naming the owner
        LeakDetector det(60 * 1000);   // a 1 min window for a fast test
        LeakDetector::OwnerBytes po{};
        det.sample(0, true, po);
        check(det.leaks().empty(), "the run before it spans the window is not a leak");
        for (int m = 1; m <= 30; ++m) {
            po[static_cast<size_t>(Owner::kv)] = static_cast<uint64_t>(m) * KiB;
            det.sample(static_cast<uint64_t>(m) * 60 * 1000, true, po);
        }
        const std::vector<LeakReport> leaks = det.leaks();
        check(leaks.size() == 1, "one leak");
        check(leaks[0].owner == Owner::kv, "the leak names the owner that grew");
        check(leaks[0].start_bytes == 0 && leaks[0].last_bytes == 30 * KiB, "the run's bytes");
        check(leaks[0].grown_bytes == 30 * KiB && leaks[0].grows == 30, "the growth");
        check(leaks[0].run_ms == 30ull * 60 * 1000, "the run spans the samples");
    }

    {   // flat idle bytes are not a leak
        LeakDetector det(60 * 1000);
        LeakDetector::OwnerBytes po{};
        po[static_cast<size_t>(Owner::scratch)] = 4096;
        for (int m = 0; m <= 30; ++m) det.sample(static_cast<uint64_t>(m) * 60 * 1000, true, po);
        check(det.leaks().empty(), "flat idle bytes are not a leak");
    }

    {   // a decrease breaks the run: a new one starts at the decrease
        LeakDetector det(60 * 1000);
        LeakDetector::OwnerBytes po{};
        auto& kv = po[static_cast<size_t>(Owner::kv)];
        for (int m = 0; m <= 19; ++m) {
            kv = static_cast<uint64_t>(m) * KiB;
            det.sample(static_cast<uint64_t>(m) * 60 * 1000, true, po);
        }
        kv = KiB;   // the decrease: the bytes came back
        det.sample(20ull * 60 * 1000, true, po);
        for (int m = 21; m <= 30; ++m) {
            kv = static_cast<uint64_t>(m - 19) * KiB;
            det.sample(static_cast<uint64_t>(m) * 60 * 1000, true, po);
        }
        const std::vector<LeakReport> leaks = det.leaks();
        check(leaks.size() == 1 && leaks[0].owner == Owner::kv, "the new run is a leak");
        check(leaks[0].start_bytes == KiB, "the run restarted at the decrease");
        check(leaks[0].grown_bytes == 10 * KiB, "the growth counts from the decrease");
    }

    {   // growth during activity is expected: busy samples reset the run
        LeakDetector det(2ull * 60 * 1000);   // a 2 min window
        LeakDetector::OwnerBytes po{};
        auto& kv = po[static_cast<size_t>(Owner::kv)];
        for (int m = 0; m <= 40; ++m) {
            kv = static_cast<uint64_t>(m) * KiB;
            det.sample(static_cast<uint64_t>(m) * 60 * 1000, false, po);   // busy the whole time
        }
        check(det.leaks().empty(), "growth during activity is not a leak");
        det.sample(41ull * 60 * 1000, true, po);   // idle begins: the run starts here
        check(det.leaks().empty(), "the run starts at the first idle sample");
        kv += KiB;
        det.sample(42ull * 60 * 1000, true, po);
        check(det.leaks().empty(), "a 1 min run inside a 2 min window is not yet a leak");
        kv += KiB;
        det.sample(43ull * 60 * 1000, true, po);
        const std::vector<LeakReport> leaks = det.leaks();
        check(leaks.size() == 1 && leaks[0].run_ms == 2ull * 60 * 1000, "the idle run spans the window");
        check(leaks[0].start_bytes == 40ull * KiB, "the run started at the first idle sample");
    }

    {   // a busy sample mid-idle-run breaks it too
        LeakDetector det(2ull * 60 * 1000);
        LeakDetector::OwnerBytes po{};
        auto& kv = po[static_cast<size_t>(Owner::kv)];
        kv = 1024;
        det.sample(0, true, po);
        kv = 2048;
        det.sample(60 * 1000, true, po);
        det.sample(2ull * 60 * 1000, false, po);   // busy mid-run: the run breaks
        det.sample(3ull * 60 * 1000, true, po);    // a new run starts here
        kv = 3072;
        det.sample(4ull * 60 * 1000, true, po);
        check(det.leaks().empty(), "the broken run does not carry over the busy sample");
    }

    {   // only the growing owner is named (MEM-3: "naming the owners that grew")
        LeakDetector det(60 * 1000);
        LeakDetector::OwnerBytes po{};
        po[static_cast<size_t>(Owner::weights)] = 5 * MiB;   // flat
        for (int m = 0; m <= 30; ++m) {
            po[static_cast<size_t>(Owner::kv)] = static_cast<uint64_t>(m) * KiB;
            det.sample(static_cast<uint64_t>(m) * 60 * 1000, true, po);
        }
        const std::vector<LeakReport> leaks = det.leaks();
        check(leaks.size() == 1 && leaks[0].owner == Owner::kv, "only the growing owner is named");
        det.reset();
        check(det.leaks().empty(), "reset() clears the runs");
    }

    {   // owner_totals: the per-owner sums across slots (the detector's input)
        Ledger led2(fake);
        Block b1, b2, b3;
        check(led2.alloc(Where::device, 0, 100 * MiB, mktag(Owner::weights, 0), &b1), "alloc w0");
        check(led2.alloc(Where::device, 1, 50 * MiB, mktag(Owner::weights, 1), &b2), "alloc w1");
        check(led2.alloc(Where::host_pinned, kNoDevice, 10 * MiB, mktag(Owner::kv), &b3), "alloc kv");
        LeakDetector::OwnerBytes po{};
        led2.owner_totals(po);
        check(po[static_cast<size_t>(Owner::weights)] == 150 * MiB, "the totals sum across devices");
        check(po[static_cast<size_t>(Owner::kv)] == 10 * MiB, "the host kind counts too");
        check(po[static_cast<size_t>(Owner::scratch)] == 0 && po[static_cast<size_t>(Owner::experts)] == 0,
              "the idle owners are zero");
        led2.free_block(b1);
        led2.free_block(b2);
        led2.free_block(b3);
    }

    {   // ApproxDeviceUse: the cudaMemGetInfo/hipMemGetInfo delta (MEM-3's approximate source)
        FakeBackend fake2;
        fake2.set_mem_info(0, 12 * GiB, 16 * GiB);   // used 4 GiB
        ApproxDeviceUse ad(fake2);
        uint64_t fig = 12345;
        check(!ad.baselined(0), "not baselined yet");
        check(!ad.figure(0, &fig), "the figure needs a baseline");
        check(ad.baseline(0), "the baseline records used");
        check(ad.baselined(0), "the card is baselined");
        check(ad.figure(0, &fig) && fig == 0, "the figure at the baseline is 0");
        fake2.set_mem_info(0, 11 * GiB, 16 * GiB);   // used 5 GiB
        check(ad.figure(0, &fig) && fig == GiB, "the figure grew with used");
        fake2.set_mem_info(0, 13 * GiB, 16 * GiB);   // used 3 GiB, under the baseline
        check(ad.figure(0, &fig) && fig == 0, "a foreign free clamps the figure at 0");
        check(!ad.baseline(7), "a card with no figure refuses the baseline");
        check(!ad.baselined(7) && !ad.figure(7, &fig) && !ad.used(7, &fig), "and has no figure");
    }

    {   // a report during which the memory moved gives no verdict, but never more than five in a row
        ReportStill still;
        check(still.judge(20 * GiB, 20 * GiB + (100ull << 20)), "memory that stood still is judged");
        check(!still.judge(20 * GiB, 18 * GiB) && !still.judge(18 * GiB, 20 * GiB), "given back or grown meanwhile: no verdict");
        check(still.judge(20 * GiB, 20 * GiB), "the next quiet report is judged");
        int skipped = 0;
        while (skipped < 100 && !still.judge(20 * GiB, 18 * GiB)) ++skipped;
        check(skipped == 5, "always moving: judged after five without a verdict");
        check(!still.judge(20 * GiB, 18 * GiB), "and the count starts over");
    }

    led.free_block(b);
    led.free_block(hp);
    led.free_block(hn);
    check(fake.live_count() == 0, "every block gave its bytes back");

    std::printf("mem_reconcile_test: %d checks OK\n", checks);
    return 0;
}