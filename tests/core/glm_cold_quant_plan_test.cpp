// S3 (c): the GLM cold-quant residency plan (include/saguaro/core/glm_cold_quant_plan.hpp) - coldest residents
// at a smaller quant, the freed bytes buying more residents, KL-bounded.  Header-only, CPU only.
#include "saguaro/core/glm_cold_quant_plan.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
using maya::core::ColdQuantPlan;
using maya::core::plan_cold_quant;

std::vector<std::pair<int32_t, int32_t>> seq(int n) {
    std::vector<std::pair<int32_t, int32_t>> r;
    for (int i = 0; i < n; ++i) r.push_back({0, i});
    return r;
}
}  // namespace

int main() {
    const std::vector<long long> blob1{1000};
    // nothing to plan: no fraction, no ranking, no budget
    {
        check(!plan_cold_quant(10500, seq(100), blob1, 0.0, 0.001, 0.01).planned, "fraction 0: not planned");
        check(!plan_cold_quant(10500, seq(100), blob1, 1.0, 0.001, 0.01).planned, "fraction 1: not planned");
        check(!plan_cold_quant(10500, {}, blob1, 0.5, 0.001, 0.01).planned, "no ranking: not planned");
        check(!plan_cold_quant(0, seq(100), blob1, 0.5, 0.001, 0.01).planned, "no budget: not planned");
    }
    // the KL budget caps the downgrades: 10 full + 2 more, three downgrades deep
    {
        const auto p = plan_cold_quant(10500, seq(100), blob1, 0.5, 0.001, 0.003);
        check(p.planned, "planned");
        check(p.n_full == 9 && p.n_small == 3, "9 full + 3 small residents");
        check(p.bytes_used == 10500, "the bytes fill the budget");
        check(std::fabs(p.kl_spent - 0.003) < 1e-12, "the KL budget is spent exactly");
        check(p.plain_count() == 10, "the plain sizing held 10 in the same bytes");
        check(p.slot_bytes.size() == 12, "one slot per resident");
        check(p.slot_bytes[7] == 1000 && p.slot_bytes[8] == 500 && p.slot_bytes[10] == 500 &&
                  p.slot_bytes[11] == 1000,
              "the downgrades hit the coldest taken residents (the tail, then the newly taken)");
        const std::string s = p.summary();
        check(s.find("12 residents (9 at the pack's quant, 3 cold ones") != std::string::npos, "the summary counts");
        check(s.find("KL 0.0030 of 0.0030") != std::string::npos, "the summary KL");
        check(s.find("held 10 experts in the same bytes") != std::string::npos, "the comparison line");
    }
    // a free KL budget: the cache fills with small blobs and stops when nothing is left to downgrade,
    // never past the bytes (the last 500 B of slack cannot take a full blob)
    {
        const auto p = plan_cold_quant(10500, seq(100), blob1, 0.5, 0.001, 1e9);
        check(p.n_full == 0 && p.n_small == 20, "20 small residents");
        check(p.bytes_used == 10000, "never past the bytes");
    }
    // KL budget 0: the plain plan, no downgrades
    {
        const auto p = plan_cold_quant(10500, seq(100), blob1, 0.5, 0.001, 0.0);
        check(p.n_full == 10 && p.n_small == 0, "KL 0: the plain sizing");
        check(p.bytes_used == 10000, "the plain bytes");
    }
    // uneven layers: the blob is read per absolute layer, the downgrades ride the taken order
    {
        const std::vector<long long> blob2{1000, 2000};
        std::vector<std::pair<int32_t, int32_t>> ranked{{0, 0}, {1, 0}, {0, 1}, {1, 1}, {0, 2}};
        const auto p = plan_cold_quant(3000, ranked, blob2, 0.5, 0.0, 1e9);
        check(p.n_small == 3 && p.n_full == 0, "all three taken residents downgraded");
        check(p.bytes_used == 2000, "stops when nothing is left to downgrade, under the budget");
        check(p.slot_bytes[1] == 1000, "the layer's own stride is the slot");
    }
    if (failures != 0) return EXIT_FAILURE;
    std::printf("glm_cold_quant_plan_test: ok\n");
    return EXIT_SUCCESS;
}
