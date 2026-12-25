// runtime/mem/reconcile.hpp - the reconcile + the leak detector (p2-reconcile, PLAN-migration P2 item 3;
// ref/ARCH-saguaro.md 5.1's `Reconcile reconcile(const ProcessUse&)` + its per-platform source table;
// SPEC MEM-3, D-007, D-039).
//
// On a timer and at load, the Ledger's per-view totals (backed + named overheads - MEM-3: "the ledger
// total plus named overheads") are compared against what the platform reports for THIS process's own
// use - never against the card's free memory; foreign processes are MEM-9's, tracked separately. A
// mismatch above the bound - 64 MiB per card and 256 MiB host to start (D-007); the bound tightens to
// 16 MiB per card once the named overheads are measured at load (P2 item 2), and the caller passes the
// bound then - is a log line + a metric. The gate fails on it later (P2 item 5 / the release gate); in
// P2 this is observe-only: nothing in the engines calls the Ledger yet (P2 item 4), so nothing calls
// this. The result carries the lines; the caller logs and emits them (OBS-2: one human line per event;
// OBS-3: the reconcile gap is a /metrics figure).
//
// The leak detector (MEM-3: "a steadily rising gap is reported as a leak naming the owners that grew.
// Leak window 30 min"): an owner whose bytes only grow across idle periods - a run that never
// decreases, grows at least once and spans the leak window - is reported, naming the owner.
//
// The per-platform sources (ARCH 5.1's table) fill a ProcessUse; platform_use.hpp reads them
// (/proc/self/status + smaps_rollup on Linux, task_vm_info.phys_footprint on the Mac, the
// cudaMemGetInfo/hipMemGetInfo delta on Windows - approximate there, warn only).
#pragma once

#include "saguaro/mem/ledger.hpp"
#include "saguaro/mem/types.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace saguaro::mem {

inline bool where_is_host(Where where) {
    return where == Where::host_pageable || where == Where::host_pinned;
}

// What the platform reports for this process (MEM-3's source per platform).
struct ProcessUse {
    // One figure per card: the platform's bytes for THIS process on that device (dev index). A view
    // without a figure is not checked (the source may not cover every card).
    struct DeviceFigure {
        int dev = kNoDevice;
        uint64_t bytes = 0;
        bool valid = false;
    };
    std::vector<DeviceFigure> device;

    // The host figures (ARCH 5.1: "Host: RSS + pinned"). RSS alone is the comparison figure: the
    // resident pinned pages are already inside RSS (VmPin / VmLck count them too), so adding them
    // would double-count; the pinned figure rides along for the log line.
    uint64_t host_rss = 0;
    uint64_t host_pinned = 0;
    bool host_valid = false;

    // The one process figure of a unified platform (Apple: task_vm_info.phys_footprint, once; never
    // RSS + Metal - MEM-3). Compared against the WHOLE ledger: on those platforms every view shares
    // one pool, so the figure covers the device and the host bytes together.
    uint64_t footprint = 0;
    bool footprint_valid = false;

    // WDDM (Windows NVIDIA) / HIP on Windows have no per-process figure: there the source is the
    // cudaMemGetInfo/hipMemGetInfo delta around our own allocations, foreign use unknown - warn only,
    // labelled approximate (MEM-3); the gate warns instead of failing.
    bool approximate = false;
    const char* source = "";   // which source filled the use ("proc-status", "task_info", ...)
};

// One compared view: the ledger's expectation vs the platform's figure.
struct ViewGap {
    Where where = Where::device;
    int dev = kNoDevice;
    int node = kNoNode;
    uint64_t ledger_bytes = 0;     // backed + named overheads (MEM-3)
    uint64_t platform_bytes = 0;
    int64_t gap = 0;               // platform - ledger; positive = the platform sees bytes the ledger does not
    bool over_bound = false;
};

// The reconcile of one check (at load and on the timer).
struct ReconcileResult {
    std::vector<ViewGap> views;          // one per device-like view the platform gave a figure for
    bool host_checked = false;
    uint64_t host_ledger = 0;            // backed + overheads over the host kinds
    uint64_t host_platform = 0;          // the RSS figure
    int64_t host_gap = 0;
    bool host_over_bound = false;
    bool footprint_checked = false;      // the unified platform's one figure (Apple's task_info)
    uint64_t footprint_ledger = 0;       // the whole ledger's backed + overheads
    uint64_t footprint_platform = 0;
    int64_t footprint_gap = 0;
    bool footprint_over_bound = false;
    bool approximate = false;            // ProcessUse::approximate passes through (warn only)
    bool ok = true;                      // every checked figure within its bound
    std::string log_line;                // the log line when a mismatch is over bound; empty otherwise
    std::vector<std::string> metrics;    // the /metrics lines (OBS-3: the reconcile gap); always filled
};

namespace reconcile_detail {

// "123.45" - the figure in MiB, two decimals (the log line is for humans; OBS-2).
inline std::string mib_str(uint64_t bytes) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(bytes) / (1024.0 * 1024.0));
    return buf;
}

// "+123.45" / "-123.45" - the signed gap in MiB.
inline std::string gap_str(int64_t gap) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%+.2f", static_cast<double>(gap) / (1024.0 * 1024.0));
    return buf;
}

inline int64_t magnitude(int64_t v) { return v < 0 ? -v : v; }

}  // namespace reconcile_detail

// A report whose figures are read one after another (the Mac's takes about a second) compares nothing when the memory
// moved meanwhile: the ledger's half is from before the move, the platform's from after it (M2 Max 32 GB: gaps of up to
// 8 GB, gone in the next report).  judge(): the platform's figure at the report's start and end; false: this report gives no
// verdict.  Memory that never stands still is judged all the same at every kMaxSkips + 1st report.
class ReportStill {
public:
    static constexpr uint64_t kMoved = 128ull << 20;   // half the host bound
    static constexpr int kMaxSkips = 5;
    bool judge(uint64_t before, uint64_t after) {
        const uint64_t moved = before > after ? before - after : after - before;
        if (moved <= kMoved || skips_ >= kMaxSkips) {
            skips_ = 0;
            return true;
        }
        ++skips_;
        return false;
    }

private:
    int skips_ = 0;
};

// The reconciler (ARCH 5.1's shape: `Reconcile reconcile(const ProcessUse&)` - composition, not a
// Ledger method: the Ledger keeps the allocation API, the Reconciler reads it). Header-only like the
// rest of the pure runtime pieces. One caller thread (the load path / the timer tick); the ledger's
// table() snapshot takes the ledger's own mutex, so the check is consistent with the mem thread's
// commits at a quiet point (ARCH 2.1).
class Reconciler {
public:
    // D-007 / MEM-3's starting bounds. The 16 MiB/card tightening lands with the named overheads
    // measured at load (P2 item 2); the caller passes the bound then. The footprint check (the unified
    // platform's whole-process figure) takes the host bound: it is a process figure, not a card figure.
    static constexpr uint64_t kDefaultDeviceBound = 64ull << 20;
    static constexpr uint64_t kDefaultHostBound = 256ull << 20;

    Reconciler(Ledger& ledger, uint64_t device_bound = kDefaultDeviceBound,
               uint64_t host_bound = kDefaultHostBound)
        : ledger_(ledger), device_bound_(device_bound), host_bound_(host_bound) {}

    Reconciler(const Reconciler&) = delete;
    Reconciler& operator=(const Reconciler&) = delete;

    ReconcileResult reconcile(const ProcessUse& use) const {
        const Table t = ledger_.table();
        ReconcileResult r;
        r.approximate = use.approximate;

        // The device-like views: backed + named overheads vs the platform's figure for the card. The
        // view pointers run parallel to r.views so the log line can name the top owners of an
        // over-bound view (MEM-3: production warns with the top owners + the gap).
        std::vector<const DeviceTable*> view_ptrs;
        uint64_t host_ledger = 0;
        uint64_t all_ledger = 0;
        for (const DeviceTable& v : t.views) {
            all_ledger += v.backed + v.overheads;
            if (where_is_host(v.where)) {
                host_ledger += v.backed + v.overheads;
                continue;
            }
            const ProcessUse::DeviceFigure* fig = find_figure(use.device, v.dev);
            if (fig == nullptr || !fig->valid) continue;
            ViewGap g;
            g.where = v.where;
            g.dev = v.dev;
            g.node = v.node;
            g.ledger_bytes = v.backed + v.overheads;
            g.platform_bytes = fig->bytes;
            g.gap = static_cast<int64_t>(fig->bytes) - static_cast<int64_t>(g.ledger_bytes);
            g.over_bound = reconcile_detail::magnitude(g.gap) > static_cast<int64_t>(device_bound_);
            if (g.over_bound) r.ok = false;
            view_ptrs.push_back(&v);
            r.views.push_back(g);
        }

        // The host: RSS vs the ledger's host kinds (backed + overheads).
        if (use.host_valid) {
            r.host_checked = true;
            r.host_ledger = host_ledger;
            r.host_platform = use.host_rss;
            r.host_gap = static_cast<int64_t>(use.host_rss) - static_cast<int64_t>(host_ledger);
            r.host_over_bound = reconcile_detail::magnitude(r.host_gap) > static_cast<int64_t>(host_bound_);
            if (r.host_over_bound) r.ok = false;
        }

        // The unified platform's one figure (Apple's task_vm_info.phys_footprint) vs the whole ledger.
        if (use.footprint_valid) {
            r.footprint_checked = true;
            r.footprint_ledger = all_ledger;
            r.footprint_platform = use.footprint;
            r.footprint_gap = static_cast<int64_t>(use.footprint) - static_cast<int64_t>(all_ledger);
            r.footprint_over_bound =
                reconcile_detail::magnitude(r.footprint_gap) > static_cast<int64_t>(host_bound_);
            if (r.footprint_over_bound) r.ok = false;
        }

        fill_metrics(r);
        if (!r.ok) r.log_line = format_log_line(use, r, view_ptrs);
        return r;
    }

private:
    static const ProcessUse::DeviceFigure* find_figure(const std::vector<ProcessUse::DeviceFigure>& figs,
                                                       int dev) {
        for (const auto& f : figs) {
            if (f.dev == dev) return &f;
        }
        return nullptr;
    }

    // The /metrics lines (OBS-3: the reconcile gap). Always filled - the gap figure is useful healthy
    // too; `over_bound` flags the mismatch (the gate reads it later).
    static void fill_metrics(ReconcileResult& r) {
        for (const ViewGap& g : r.views) {
            r.metrics.push_back("saguaro_reconcile_gap_bytes{dev=" + std::to_string(g.dev) + "}=" +
                                std::to_string(static_cast<long long>(g.gap)));
        }
        if (r.host_checked) {
            r.metrics.push_back("saguaro_reconcile_host_gap_bytes=" +
                                std::to_string(static_cast<long long>(r.host_gap)));
        }
        if (r.footprint_checked) {
            r.metrics.push_back("saguaro_reconcile_footprint_gap_bytes=" +
                                std::to_string(static_cast<long long>(r.footprint_gap)));
        }
        r.metrics.push_back(std::string("saguaro_reconcile_over_bound=") + (r.ok ? "0" : "1"));
        r.metrics.push_back(std::string("saguaro_reconcile_approximate=") + (r.approximate ? "1" : "0"));
    }

    // One human line per event (OBS-2), only when a mismatch is over bound: the over-bound views with
    // their top owners, then the host / footprint parts, then the source and the approximate label.
    std::string format_log_line(const ProcessUse& use, const ReconcileResult& r,
                                const std::vector<const DeviceTable*>& view_ptrs) const {
        std::string line = "reconcile mismatch:";
        for (size_t i = 0; i < r.views.size(); ++i) {
            const ViewGap& g = r.views[i];
            if (!g.over_bound) continue;
            line += " " + view_label(g) + " gap=" + reconcile_detail::gap_str(g.gap) + " MiB (ledger=" +
                    reconcile_detail::mib_str(g.ledger_bytes) + " MiB platform=" +
                    reconcile_detail::mib_str(g.platform_bytes) + " MiB bound=" +
                    reconcile_detail::mib_str(device_bound_) + " MiB)";
            line += top_owners(*view_ptrs[i]);
        }
        if (r.host_over_bound) {
            line += " host gap=" + reconcile_detail::gap_str(r.host_gap) + " MiB (ledger=" +
                    reconcile_detail::mib_str(r.host_ledger) + " MiB platform=" +
                    reconcile_detail::mib_str(r.host_platform) + " MiB bound=" +
                    reconcile_detail::mib_str(host_bound_) + " MiB)";
            if (use.host_pinned > 0) {
                line += " pinned=" + reconcile_detail::mib_str(use.host_pinned) + " MiB";
            }
        }
        if (r.footprint_over_bound) {
            line += " footprint gap=" + reconcile_detail::gap_str(r.footprint_gap) + " MiB (ledger=" +
                    reconcile_detail::mib_str(r.footprint_ledger) + " MiB platform=" +
                    reconcile_detail::mib_str(r.footprint_platform) + " MiB bound=" +
                    reconcile_detail::mib_str(host_bound_) + " MiB)";
        }
        if (use.source != nullptr && use.source[0] != '\0') line += " source=";
        if (use.source != nullptr && use.source[0] != '\0') line += use.source;
        if (r.approximate) line += " approximate (warn only)";
        return line;
    }

    static std::string view_label(const ViewGap& g) {
        if (g.where == Where::unified) return "unified dev=" + std::to_string(g.dev);
        return "dev=" + std::to_string(g.dev);
    }

    // The top three owner rows of an over-bound view (MEM-3: production warns with the top owners).
    static std::string top_owners(const DeviceTable& v) {
        std::vector<OwnerRow> rows;
        for (const OwnerRow& row : v.owners) {
            if (row.conv != kNoConv || row.current == 0) continue;   // aggregate rows only
            rows.push_back(row);
        }
        std::sort(rows.begin(), rows.end(),
                  [](const OwnerRow& a, const OwnerRow& b) { return a.current > b.current; });
        if (rows.empty()) return "";
        std::string s = " top:";
        size_t n = std::min<size_t>(3, rows.size());
        for (size_t i = 0; i < n; ++i) {
            s += " " + std::string(owner_name(rows[i].owner)) + "=" +
                 reconcile_detail::mib_str(rows[i].current) + " MiB";
        }
        return s;
    }

    Ledger& ledger_;
    uint64_t device_bound_;
    uint64_t host_bound_;
};

// One owner's growing run: the bytes at the run's start (the last decrease, or the first idle sample
// after it), the bytes now, how long the run has spanned and how many of its samples grew.
struct LeakReport {
    Owner owner = Owner::other;
    uint64_t start_bytes = 0;
    uint64_t last_bytes = 0;
    uint64_t grown_bytes = 0;   // last - start
    uint64_t run_ms = 0;
    int grows = 0;
};

// The leak detector (MEM-3; the plan: "an owner whose bytes only grow across idle periods"). One
// sample per timer tick - the same tick as the reconcile - with the owner's current bytes summed
// across slots (Ledger::owner_totals). A run breaks on any decrease (the bytes came back - not a
// leak) and on any non-idle sample (growth during activity is expected); a run that grew at least
// once, never decreased and spans the leak window is a leak, naming the owner. The clock is the
// caller's monotonic ms, so the CPU test drives it.
class LeakDetector {
public:
    // MEM-3: the leak window is 30 min.
    static constexpr uint64_t kDefaultWindowMs = 30ull * 60 * 1000;

    using OwnerBytes = std::array<uint64_t, static_cast<size_t>(Owner::kOwnerCount)>;

    explicit LeakDetector(uint64_t window_ms = kDefaultWindowMs) : window_ms_(window_ms) {}

    void sample(uint64_t now_ms, bool idle, const OwnerBytes& per_owner) {
        for (size_t o = 0; o < per_owner.size(); ++o) {
            OwnerState& st = st_[o];
            const uint64_t bytes = per_owner[o];
            if (!idle) {
                st = OwnerState{};   // activity explains growth: the run restarts at the next idle sample
                continue;
            }
            if (!st.started) {
                st.started = true;
                st.last = bytes;
                st.run_start_ms = now_ms;
                st.run_start_bytes = bytes;
                st.grows = 0;
            } else if (bytes > st.last) {
                ++st.grows;
                st.last = bytes;
            } else if (bytes < st.last) {
                // a decrease broke the run: a new one starts here
                st.last = bytes;
                st.run_start_ms = now_ms;
                st.run_start_bytes = bytes;
                st.grows = 0;
            }
            // bytes == st.last: flat - the run stands (flat is not growth, but it is not a decrease)
        }
        last_sample_ms_ = now_ms;
        have_sample_ = true;
    }

    // The leaks as of the latest sample: runs that span the window, grew at least once and never
    // decreased. Owners come out in enum order.
    std::vector<LeakReport> leaks() const {
        std::vector<LeakReport> out;
        if (!have_sample_) return out;
        for (size_t o = 0; o < st_.size(); ++o) {
            const OwnerState& st = st_[o];
            if (!st.started || st.grows == 0) continue;
            const uint64_t run_ms =
                last_sample_ms_ >= st.run_start_ms ? last_sample_ms_ - st.run_start_ms : 0;
            if (run_ms < window_ms_) continue;
            out.push_back(LeakReport{static_cast<Owner>(o), st.run_start_bytes, st.last,
                                     st.last - st.run_start_bytes, run_ms, st.grows});
        }
        return out;
    }

    void reset() {
        st_ = {};
        have_sample_ = false;
        last_sample_ms_ = 0;
    }

private:
    struct OwnerState {
        bool started = false;
        uint64_t last = 0;
        uint64_t run_start_ms = 0;
        uint64_t run_start_bytes = 0;
        int grows = 0;
    };

    std::array<OwnerState, static_cast<size_t>(Owner::kOwnerCount)> st_{};
    uint64_t window_ms_;
    uint64_t last_sample_ms_ = 0;
    bool have_sample_ = false;
};

}  // namespace saguaro::mem