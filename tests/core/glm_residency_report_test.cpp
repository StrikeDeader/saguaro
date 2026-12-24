// S3 (a): the GLM pool's residency report (include/saguaro/core/glm_residency_report.hpp) - experts resident, the
// lane's share, and the freed-GiB slope.  Header-only, CPU only.
#include "saguaro/core/glm_residency_report.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
}  // namespace

int main() {
    using maya::core::GlmResidencyReport;
    // the survey's shape: 45 MoE layers x 288 experts, 7.5 MiB slots, 60 slots a layer
    {
        GlmResidencyReport r;
        r.n_expert = 288;
        for (int i = 0; i < 45; ++i) {
            r.slot_bytes.push_back(7864320);
            r.slots.push_back(60);
        }
        check(r.moe_layers() == 45, "45 MoE layers");
        check(r.stride_sum() == 45LL * 7864320, "stride_sum over the layers");
        check(r.resident() == 45LL * 60, "60 slots a layer: 2700 experts resident");
        check(r.total() == 45LL * 288, "12960 experts in all");
        // 1 GiB / (45 * 7.5 MiB) = 3 slots a layer = 135 experts - the survey's ~143 at its stride
        check(r.slots_per_layer_of(1024) == 3, "1 GiB buys 3 slots a layer");
        check(r.slots_per_layer_of(1024) * r.moe_layers() == 135, "135 experts a GiB");
        const std::string line = r.line();
        check(line.find("2700 of 12960 experts resident (20.8%)") != std::string::npos, "the resident line");
        check(line.find("10260 left to the CPU lane") != std::string::npos, "the lane's share");
        check(line.find("3 slots a layer (135 experts)") != std::string::npos, "the freed-GiB slope");
    }
    // slots past n_expert (spares, the prompt tail) hold no more experts
    {
        GlmResidencyReport r;
        r.n_expert = 4;
        r.slot_bytes = {1000000, 1000000};
        r.slots = {6, 7};
        check(r.resident() == 8, "capped at n_expert a layer");
        check(r.total() == 8, "complete: all experts resident");
        check(r.line().find("8 of 8 experts resident (100.0%)") != std::string::npos, "complete reads 100%");
    }
    // uneven layers: the price rides the SUM of the strides, not the average slot
    {
        GlmResidencyReport r;
        r.n_expert = 8;
        r.slot_bytes = {1048576, 3145728};   // 1 MiB + 3 MiB: stride_sum 4 MiB
        r.slots = {4, 2};
        check(r.slots_per_layer_of(1024) == 256, "1 GiB / 4 MiB stride_sum");
        check(r.resident() == 6, "4 + 2 slots");
    }
    // nothing to price: no line
    {
        GlmResidencyReport r;
        check(r.line().empty(), "no layers: no line");
        r.n_expert = 288;
        r.slot_bytes = {0};
        r.slots = {10};
        check(r.line().empty(), "a zero stride prices nothing");
    }
    if (failures != 0) return EXIT_FAILURE;
    std::printf("glm_residency_report_test: ok\n");
    return EXIT_SUCCESS;
}
