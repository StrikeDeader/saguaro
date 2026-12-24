// include/saguaro/core/glm_lane_report.hpp - S3 (b): the CPU lane's REALIZED split beside the split it was
// planned with, as one INFO line.  Opt-in (SAGUARO_GLM_LANE_INFO=1), printed by lane_drift_check every
// 2,000 lane experts.
//
// **WHY.** The load line times one expert on the CPU vs over PCIe and plans the split (lane_plan); retiming
// re-times it on the first windows (lane_retime).  Neither says what the split DID on this card once the
// server is past those windows - the survey's question (docs/S3-9070-CPU-LANE.md (b): "check the plan's
// inputs on this card and whether streaming more beats the CPU"): how many of a token's RAM-tier misses the
// lane took vs streamed, at what realized cost, against what the plan was made of.  Pure logic so a CPU
// test can pin it (the house pattern: mtp_rows.hpp).
//
// **THE ONE RULE.** The plan is a table of k's (nibbles f = 0..8); the report is the window's counters.  The
// realized cost `cpu_ms / cpu_experts` against the planned `c_ms` is the drift the split would act on -
// > 1.15x says the lane is slower than the plan assumed and streaming more would help.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

namespace maya::core {

struct GlmLaneReport {
    double c_ms = 0.0;        // the CPU cost an expert was PLANNED with (ms)
    double p_ms = 0.0;        // the PCIe cost an expert was planned with (ms)
    unsigned long long plan = 0;   // the split as planned: k of f CPU experts, nibble f (lane_plan)
    long long tokens = 0;     // tokens in the window (0: nothing to divide by)
    long long cpu_experts = 0;     // RAM-tier experts the lane computed in the window
    long long pcie_experts = 0;    // RAM-tier experts streamed over PCIe in the window
    double cpu_ms = 0.0;      // the lane's busy ms in the window

    /// The plan's k for a route with f RAM-tier experts (0 = all PCIe).
    static int plan_k(unsigned long long plan, int f) {
        return f < 1 || f > 8 ? 0 : (int) ((plan >> (4 * f)) & 15ull);
    }

    /// The line, prefixed "lane info:".  Empty when the window has no tokens to divide by.
    std::string line() const {
        if (tokens <= 0 || cpu_experts <= 0) return {};
        const double realized = cpu_ms / (double) cpu_experts;
        const char* note = c_ms <= 0.0 ? ""
                           : realized > 1.15 * c_ms ? ", the lane runs over: streaming more would help"
                           : realized < c_ms / 1.15 ? ", under: the lane could take more"
                                                    : "";
        char b[512];
        std::snprintf(b, sizeof b,
                      "lane info: %.1f CPU + %.1f PCIe RAM experts a token (lane %.1f ms a token, %.3f ms a CPU "
                      "expert against %.3f planned%s; PCIe %.3f); of 1..8 the plan sends:%d%d%d%d%d%d%d%d",
                      (double) cpu_experts / (double) tokens, (double) pcie_experts / (double) tokens,
                      cpu_ms / (double) tokens, realized, c_ms, note,
                      p_ms,
                      plan_k(plan, 1), plan_k(plan, 2), plan_k(plan, 3), plan_k(plan, 4),
                      plan_k(plan, 5), plan_k(plan, 6), plan_k(plan, 7), plan_k(plan, 8));
        return b;
    }
};

}  // namespace maya::core
