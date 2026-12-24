// include/saguaro/core/glm_residency_report.hpp - S3 (a): the GLM expert pool's residency, priced IN EXPERTS.
// Printed by fast_setup beside the pool line, on an incomplete pool (a complete one already says so).
//
// **WHY.** `ref/SURVEY-single-card-20261203.md` found the 9070 XT's GLM decode CPU-lane-bound: 78 experts a token
// computed on the CPU, 19.5 of 49 ms.  The pool line says "N GB, X-Y slots/layer"; it does not say how many of
// the model's experts that IS, how many are left to the lane, or what a freed GiB buys - the survey's question
// (docs/S3-9070-CPU-LANE.md (a): each 1 GiB freed is ~143 experts, ~3.5-5.5 tok/s).  This is that arithmetic,
// as pure logic so a CPU test can pin it (the house pattern: mtp_rows.hpp).
//
// **THE ONE RULE.** Slots are the currency the lane pays in - a miss is a slot's blob read - so residency is
// reported in experts and the freed-GiB line is the lever's slope: `1 GiB / stride_sum` slots a layer, times the
// MoE layers, is the experts a freed GiB buys.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace maya::core {

struct GlmResidencyReport {
    int n_expert = 0;                    // experts a layer has (288 on GLM-4.5 Air)
    std::vector<long long> slot_bytes;   // one MoE layer's slot stride, per MoE layer
    std::vector<long long> slots;        // that layer's resident slots, as sized
    long long pool_bytes = 0;            // the pool's real bytes (0: sum slots * stride)

    long long moe_layers() const { return (long long) slot_bytes.size(); }
    long long stride_sum() const {
        long long s = 0;
        for (const long long b : slot_bytes) s += b;
        return s;
    }
    /// Resident experts: a layer's slots past n_expert (spares, the prompt tail) hold no more experts.
    long long resident() const {
        long long r = 0;
        for (size_t i = 0; i < slots.size(); ++i)
            r += slots[i] > n_expert ? n_expert : slots[i];
        return r;
    }
    long long total() const { return (long long) n_expert * moe_layers(); }
    /// Slots a layer a freed `mib` buys: the budget spreads evenly over the layers' slots.
    long long slots_per_layer_of(long long mib) const {
        const long long ss = stride_sum();
        return ss > 0 && mib > 0 ? (mib << 20) / ss : 0;
    }

    /// The INFO line, prefixed "residency:".  Empty when nothing can be priced.
    std::string line() const {
        if (n_expert <= 0 || moe_layers() <= 0 || stride_sum() <= 0) return {};
        const long long res = resident(), tot_e = total();
        long long pool = pool_bytes;
        if (pool <= 0)
            for (size_t i = 0; i < slots.size(); ++i) pool += slots[i] * slot_bytes[i];
        const long long gi = slots_per_layer_of(1024);
        char b[512];
        std::snprintf(b, sizeof b,
                      "residency: %lld of %lld experts resident (%.1f%%) - pool %.2f GiB, %.2f MiB a slot; "
                      "%lld left to the CPU lane and PCIe; each 1 GiB freed buys %lld slots a layer "
                      "(%lld experts)",
                      res, tot_e, 100.0 * (double) res / (double) tot_e, (double) pool / 1073741824.0,
                      (double) stride_sum() / (double) moe_layers() / 1048576.0, tot_e - res, gi,
                      gi * moe_layers());
        return b;
    }
};

}  // namespace maya::core
