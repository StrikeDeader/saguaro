// S3 (b): the GLM lane's realized-split report (include/saguaro/core/glm_lane_report.hpp) - the plan table read
// back and the window's line, with the over/under note against the planned cost.  Header-only, CPU only.
#include "saguaro/core/glm_lane_report.hpp"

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
    using maya::core::GlmLaneReport;
    // the plan table: nibble f holds k[f]
    {
        unsigned long long plan = 0;
        for (int f = 1; f <= 8; ++f) plan |= (unsigned long long) (f / 2) << (4 * f);
        check(GlmLaneReport::plan_k(plan, 0) == 0, "f 0: no route, no k");
        check(GlmLaneReport::plan_k(plan, 1) == 0 && GlmLaneReport::plan_k(plan, 2) == 1, "k of f=1,2");
        check(GlmLaneReport::plan_k(plan, 8) == 4, "k of f=8");
        check(GlmLaneReport::plan_k(plan, 9) == 0 && GlmLaneReport::plan_k(plan, -1) == 0, "f past the table: 0");
        check(GlmLaneReport::plan_k(0, 5) == 0, "plan 0: all PCIe");
    }
    // the survey's shape: 25 tokens, 2000 lane experts at 500 ms, 760 streamed
    {
        GlmLaneReport r;
        r.c_ms = 0.24;
        r.p_ms = 0.31;
        r.plan = 0;
        for (int f = 1; f <= 8; ++f) r.plan |= (unsigned long long) (f / 3) << (4 * f);
        r.tokens = 25;
        r.cpu_experts = 2000;
        r.pcie_experts = 760;
        r.cpu_ms = 500.0;
        const std::string line = r.line();
        check(line.find("80.0 CPU + 30.4 PCIe RAM experts a token") != std::string::npos, "the per-token split");
        check(line.find("20.0 ms a token, 0.250 ms a CPU expert against 0.240 planned;") != std::string::npos,
              "realized against planned, no note");
        check(line.find("PCIe 0.310") != std::string::npos, "the PCIe timing");
        check(line.find("00111222") != std::string::npos, "the plan table f=1..8");
    }
    // the lane runs over the plan: streaming more would help
    {
        GlmLaneReport r;
        r.c_ms = 0.24;
        r.tokens = 25;
        r.cpu_experts = 2000;
        r.cpu_ms = 600.0;   // 0.30 ms an expert: 1.25x the plan
        check(r.line().find("the lane runs over: streaming more would help") != std::string::npos, "over");
    }
    // and under: the lane could take more
    {
        GlmLaneReport r;
        r.c_ms = 0.24;
        r.tokens = 25;
        r.cpu_experts = 2000;
        r.cpu_ms = 400.0;   // 0.20 ms: 0.83x
        check(r.line().find("under: the lane could take more") != std::string::npos, "under");
    }
    // no planned cost: no note; nothing to divide by: no line
    {
        GlmLaneReport r;
        r.tokens = 10;
        r.cpu_experts = 100;
        r.cpu_ms = 50.0;
        check(r.line().find(",;") == std::string::npos && !r.line().empty(), "no c_ms: no note");
        r.tokens = 0;
        check(r.line().empty(), "no tokens: no line");
        r.tokens = 25;
        r.cpu_experts = 0;
        check(r.line().empty(), "no lane experts: no line");
    }
    if (failures != 0) return EXIT_FAILURE;
    std::printf("glm_lane_report_test: ok\n");
    return EXIT_SUCCESS;
}
