// include/saguaro_qfn/core/residency_report.hpp - S3 (a): where the card's VRAM went at the expert-cache sizing,
// priced IN EXPERT SLOTS.  Opt-in (SAGUARO_QFN_RESIDENCY=1), printed by generate at the load.
//
// **WHY.** `ref/SURVEY-single-card-20261203.md` found the 9070 XT's decode CPU-lane-bound (QFN 42.5 tok/s with
// all 8 physical cores computing the experts that are NOT in VRAM), and asked whether the 16 GB spends VRAM on
// anything that could go - scratch, staging, the K/V at short contexts - and what the slot granularity costs.
// The sizing already says "X GiB free, Y MiB reserved -> N slots"; it does not say what each kept-out region
// COST in slots, what the session's context state at --max-context costs, or how much a freed GiB buys.  This
// is that arithmetic, as pure logic so a CPU test can pin it (the house pattern: batch_rows.hpp).
//
// **THE ONE RULE.** Every region is reported twice: its MiB and `mib / blob` slots.  Slots are the currency the
// lane pays in - a miss is a blob read - so a region's slot cost IS its lane cost, and the freed-GiB line is
// the lever's slope (docs/S3-9070-CPU-LANE.md (a)).
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace strata::core {

struct ResidencyReport {
    long long free_mib = 0;        // the device-free figure the cache was sized against
    long long reserve_mib = 0;     // --vram-reserve-mib (after any floor)
    long long prefill_mib = 0;     // the prompt path's OWN buffers kept out of the cache
    long long mtp_mib = 0;         // the draft head's bind bytes
    long long pipe_mib = 0;        // --pipeline-windows
    long long session_mib = 0;     // the session's context state at --max-context (mostly K/V)
    long long blob_bytes = 0;      // one uniform slot's blob (0: nothing can be priced)
    long long blob_min_bytes = 0;  // the smallest per-layer blob (0: uniform or unknown)
    long long cache_bytes = 0;     // the cache's real bytes (0: slots * blob_bytes)
    long long n_layers = 0;
    long long slots = 0;           // the cache as sized

    /// Slots one `mib` buys at this blob.  0 when nothing can be priced.
    long long slots_of(long long mib) const {
        return blob_bytes > 0 && mib > 0 ? (mib << 20) / blob_bytes : 0;
    }
    long long cache_mib() const {
        return cache_bytes > 0 ? cache_bytes >> 20 : (slots * blob_bytes) >> 20;
    }

    /// The INFO lines, each prefixed "residency:".  Empty when `blob_bytes` cannot price a slot; a single line
    /// when the cache is off (every routed expert is then a lane read or a PCIe stream).
    std::vector<std::string> lines() const {
        std::vector<std::string> out;
        if (blob_bytes <= 0) return out;
        char b[512];
        if (slots <= 0) {
            out.push_back("residency: no expert cache - every routed expert is a CPU-lane read or a PCIe stream");
            return out;
        }
        const long long cm = cache_mib();
        std::snprintf(b, sizeof b,
                      "residency: the cache holds %lld slots of %.2f MiB = %.2f GiB (%.0f%% of the %.2f GiB "
                      "free at the sizing), %.1f slots a layer",
                      slots, (double) blob_bytes / 1048576.0, (double) cm / 1024.0,
                      free_mib > 0 ? 100.0 * (double) cm / (double) free_mib : 0.0,
                      (double) free_mib / 1024.0,
                      n_layers > 0 ? (double) slots / (double) n_layers : 0.0);
        out.push_back(b);
        std::snprintf(b, sizeof b,
                      "residency: kept out of the cache: the reserve %lld MiB (%lld slots), the prompt path's "
                      "own buffers %lld MiB (%lld slots), the draft head %lld MiB (%lld slots), the pipeline "
                      "windows %lld MiB (%lld slots)",
                      reserve_mib, slots_of(reserve_mib), prefill_mib, slots_of(prefill_mib),
                      mtp_mib, slots_of(mtp_mib), pipe_mib, slots_of(pipe_mib));
        out.push_back(b);
        if (session_mib > 0) {
            std::snprintf(b, sizeof b,
                          "residency: the session's context state at --max-context takes %lld MiB (%lld slots): "
                          "a shorter --max-context, --kv q4_0 or the elastic K/V turns that VRAM into expert "
                          "slots (SAGUARO_QFN_RESIDENCY: docs/S3-9070-CPU-LANE.md (a))",
                          session_mib, slots_of(session_mib));
            out.push_back(b);
        }
        if (blob_min_bytes > 0 && blob_min_bytes < blob_bytes) {
            const long long slack = blob_bytes - blob_min_bytes;
            std::snprintf(b, sizeof b,
                          "residency: uniform %.2f MiB slots over blobs from %.2f MiB waste up to %lld B a "
                          "slot: up to %.2f GiB (%lld slots) - sized slots (--expert-cache-per-layer, a "
                          "profile on a native pack) recover it",
                          (double) blob_bytes / 1048576.0, (double) blob_min_bytes / 1048576.0, slack,
                          (double) (slots * slack) / 1073741824.0, (slots * slack) / blob_bytes);
            out.push_back(b);
        }
        std::snprintf(b, sizeof b, "residency: each 1 GiB freed to the cache is %lld slots (%.1f a layer)",
                      slots_of(1024), n_layers > 0 ? (double) slots_of(1024) / (double) n_layers : 0.0);
        out.push_back(b);
        return out;
    }
};

}  // namespace strata::core
