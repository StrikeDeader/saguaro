// src/obs/batch_stall.cpp - the batch stall report and the adaptive-tier readers (P4 item 1's ninth unit,
// PLAN-p4-unit-9; the map's R08 + R21's obs half): generate.cpp's anonymous-namespace region moved here
// (include/saguaro_qfn/obs/batch_stall.hpp).  Host only: no model, no GPU, no device call - the clock reads, the env
// reads and the stdio are the whole of it.  The bodies are the moved ones, verbatim (REPORT-p4-unit-9.md's verbatim
// check); the BatchStallWatch / BatchStallPhase structs and their comments are in the header.

#include "saguaro_qfn/obs/batch_stall.hpp"

#include "saguaro_qfn/core/progress.hpp"           // strata::core::Progress, progress(), progress_now_ms(), diag_*_fn() (stall_report)
#include "saguaro_qfn/platform/host_telemetry.hpp" // strata::platform::stage_text / disk_wait_threads / mem_sample (stall_report)
#include "saguaro_qfn/program/repeatable.hpp"      // strata::program::repeatable() (adapt_lag, adapt_overlap)

#if defined(_WIN32)
#include <windows.h>   // stall_report's MiniDumpWriteDump thread-stack arm
#endif

#include <algorithm>   // std::max (adapt_lag)
#include <atomic>      // g_req_vram_free_mib's definition
#include <chrono>      // std::chrono::seconds (stall_report's 2 s re-read)
#include <cstdint>
#include <cstdio>      // std::fprintf/stderr/std::snprintf (stall_report)
#include <cstdlib>     // std::getenv, std::atoi (the adapt readers)
#include <thread>      // std::this_thread::sleep_for (stall_report)

namespace strata::obs {

std::atomic<int64_t> g_req_vram_free_mib{-1};

void stall_report(std::FILE* f, uint64_t layers_during) {
    strata::core::Progress& p = strata::core::progress();
    std::fprintf(f, "saguaro serve: stall report (engine %s): stage \"%s\" for %lld s; %llu layers served since the "
                    "last finished step (0 = stopped, more = slow)\n", STRATA_VERSION, strata::platform::stage_text().c_str(),
                 (long long) ((strata::core::progress_now_ms() - p.since_ms.load()) / 1000),
                 (unsigned long long) layers_during);
    if (const int64_t vf = g_req_vram_free_mib.load(); vf >= 0) {
        std::fprintf(f, "  VRAM free when this request began: %lld MiB%s\n", (long long) vf,
                     vf >= kVramSafeMib ? "" : " - LOW: a card this full can page GPU memory to system RAM (decode "
                     "falls to a few tok/s, then a window never finishes, #2065); a larger --vram-reserve-mib, a "
                     "smaller --max-context, or 'Prefer No Sysmem Fallback' for the engine in the NVIDIA control panel "
                     "(docs/DETAILS.md) leaves room");
    }
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            std::fprintf(f, "  2 s later:\n");
        }
        if (auto fn = strata::core::diag_pool_fn().load()) fn(f);
        if (auto fn = strata::core::diag_verify_fn().load()) fn(f);
        if (auto fn = strata::core::diag_pipeline_fn().load()) fn(f);
#if !defined(_WIN32)
        strata::platform::disk_wait_threads(f);
#endif
        const strata::platform::MemSample m = strata::platform::mem_sample();
        std::fprintf(f, "  memory: %llu MiB resident, %llu MiB %s, %llu MiB RAM available; %llu %s\n", m.rss_mib,
                     m.commit_mib,
#if defined(_WIN32)
                     "committed", m.avail_mib, m.faults, "page faults so far"
#else
                     "in swap", m.avail_mib, m.faults, "major page faults so far"
#endif
        );
        std::fflush(f);
    }
#if defined(_WIN32)
    // every thread's stack, to read against this build's PDB: a few MB beside the engine's working directory
    if (HMODULE dbg = LoadLibraryA("dbghelp.dll")) {
        using Fn = BOOL(WINAPI*)(HANDLE, DWORD, HANDLE, int, void*, void*, void*);
        if (auto write = (Fn) GetProcAddress(dbg, "MiniDumpWriteDump")) {
            char path[64];
            std::snprintf(path, sizeof path, "strata-stall-%lu.dmp", (unsigned long) GetCurrentProcessId());
            HANDLE h = CreateFileA(path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h != INVALID_HANDLE_VALUE) {
                const int kThreadInfo = 0x1000;   // MiniDumpWithThreadInfo; MiniDumpNormal = 0
                const BOOL ok = write(GetCurrentProcess(), GetCurrentProcessId(), h, kThreadInfo, nullptr, nullptr, nullptr);
                CloseHandle(h);
                char full[MAX_PATH];
                if (!GetFullPathNameA(path, MAX_PATH, full, nullptr)) std::snprintf(full, sizeof full, "%s", path);
                std::fprintf(f, "  %s the thread stacks to %s (attach it to the issue)\n", ok ? "wrote" : "could not write",
                             full);
            }
        }
    }
#endif
}

/// #463's A/B: SAGUARO_ADAPT_NOWAIT=1 lets a verify window start before the adaptive tier's copies have landed (0.1.37)
bool adapt_nowait() {
    static const bool v = [] { const char* e = std::getenv("SAGUARO_ADAPT_NOWAIT"); return e && e[0] == '1'; }();
    return v;
}

/// #463 without the stall: a verify window takes the adaptive tier's previous swaps only once they are this many windows
/// old, and then waits for their copies (which have landed by then).  The window that first computes a swapped-in expert on
/// the GPU depends only on the window count, as with #463's wait, so the answers are as reproducible.  Default 1 = #463 and
/// 0.1.39 (the very next window waits for the copies: ~4.6 ms per window on an RTX 2060 SUPER over PCIe 3.0 x8); lag 2 is
/// opt-in (SAGUARO_ADAPT_LAG=2).  The batch paths, --pipeline-windows and the peer tier are not lagged.  (#764)
int adapt_lag() {
    static const int v = [] {
        if (strata::program::repeatable()) return 1;   // bl33 --repeatable: the very next window always waits for the copies
        const char* e = std::getenv("SAGUARO_ADAPT_LAG");
        return e ? std::max(1, std::atoi(e)) : 1;
    }();
    return v;
}

/// SAGUARO_ADAPT_OVERLAP=1: the adaptive tier's copies land while the next decode window already runs.  The window
/// sees the swapped-in experts as resident from its first layer, exactly as after #463's wait (so the tokens are the same
/// ones); what changes is only when the bytes arrive: the copies go in layer order and the verify window holds a layer's
/// plan back until that layer's copies have landed (AdaptGate in saguaro_qfn/core/verify.hpp).  The ~10 ms a 96-swap round
/// took at the next window's start (PCIe 3.0 x16, Q2_0) is then hidden behind the window.  Opt-in on every backend
/// (=1 turns it on); the startup log names the state, and why when it cannot run.
bool adapt_overlap() {
    static const bool v = [] {
        if (strata::program::repeatable()) return false;   // bl33 --repeatable: the copies land before the next window (DESIGN.md 4.3)
        const char* e = std::getenv("SAGUARO_ADAPT_OVERLAP");
        // Opt-in on every backend (#2010).  Windows CUDA since 0.1.43: an RTX 5070 decoded Q2_0 2.6% slower with it
        // (story decode, -2.1% code), IQ3_XXS no faster.  Linux CUDA was on by default from 0.1.43 (same tokens, +5.5..8.3%
        // decode on an A4000, +4.4% on a P100) until an RTX 5090 Laptop (WSL2, Core Ultra 9 275HX, native IQ3_XXS pack,
        // --expert-cache-per-layer) decoded 21% slower with it: 84.6 vs 106.6 tok/s medians of 5 generations of 256
        // tokens from one build, the slowest of the fast run above the fastest of the slow one.
        return e && e[0] == '1';
    }();
    return v;
}

/// ExpertDispatch::evict_sync where the tier does not wait for its copies; SAGUARO_ADAPT_EVICT_SYNC=0 turns it off.
bool adapt_evict_sync() {
    static const bool v = [] { const char* e = std::getenv("SAGUARO_ADAPT_EVICT_SYNC"); return e == nullptr || std::atoi(e) != 0; }();
    return v;
}

}  // namespace strata::obs