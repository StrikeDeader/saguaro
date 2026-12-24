// S3 (c): the cold-quant residency plan (include/saguaro_qfn/core/cold_quant_plan.hpp) - hot experts keep the
// pack's quant; when the budget is full the coldest taken resident is downgraded (it stays, smaller) to buy
// the next one, and the plan never spends more KL than it is given. Header-only, CPU.
#include "saguaro_qfn/core/cold_quant_plan.hpp"

#include <cstdio>
#include <cstdlib>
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
const long long BLOB = 3029504;   // the UD-Q4-shaped blob (2.889 MiB)
const long long SBLOB = (long long) (0.68 * BLOB);   // IQ3_S over Q4_K_XL ~ 0.68
std::vector<long long> blobs(int n_layers) {
    std::vector<long long> b((size_t) n_layers, BLOB);
    return b;
}
std::vector<std::pair<int32_t, int32_t>> ranking(int n_layers, int n) {
    std::vector<std::pair<int32_t, int32_t>> r;
    for (int i = 0; i < n; ++i) r.push_back({(int32_t) (i % n_layers), (int32_t) (i / n_layers)});
    return r;
}
}  // namespace

int main() {
    using strata::core::plan_cold_quant;
    const int L = 48;
    const long long budget = 100 * BLOB;   // the plain sizing holds exactly 100
    auto none = plan_cold_quant(budget, ranking(L, 500), blobs(L), 1.0, 0.0007, 0.01);
    check(!none.planned, "fraction 1.0: nothing to plan");

    // the KL budget (0.01 / 0.0007 = 14 downgrades) caps the plan: each downgrade frees 0.32 of a blob, so
    // 14 of them buy 4 more full-quant residents - 104 residents where the plain sizing held 100
    auto p = plan_cold_quant(budget, ranking(L, 500), blobs(L), 0.68, 0.0007, 0.01);
    check(p.planned, "planned");
    check(p.n_small == 14, "the KL budget caps the downgrades at 14");
    check(p.n_full == 90, "14 downgrades buy 4 more full-quant residents (100 - 14 + 4)");
    check(p.kl_spent <= 0.01 + 1e-9 && p.kl_spent > 0.009, "the KL spent is inside the budget");
    check(p.bytes_used <= budget, "the plan fits the budget");
    check(p.n_full + p.n_small == 104, "104 residents where the plain sizing held 100");
    check(p.bytes_plain == 100 * BLOB && p.plain_count() == 100, "the plain comparison line counts 100");
    check((long long) p.slot_bytes.size() == p.n_full + p.n_small, "one slot size per resident");
    long long small_seen = 0;
    for (const long long s : p.slot_bytes)
        if (s == SBLOB) ++small_seen;
    check(small_seen == p.n_small, "the small slots carry the smaller blob");

    // a bigger KL budget: every taken resident can be downgraded, and the freed bytes buy more - until the
    // bytes run out or nothing is left to downgrade, never past either bound
    auto r = plan_cold_quant(budget, ranking(L, 500), blobs(L), 0.68, 0.0007, 1.0);
    check(r.n_small == 146 && r.n_full == 0, "a free KL budget fills the cache with small blobs (146 x 0.68 = 99.3)");
    check(r.bytes_used <= budget, "still inside the bytes");
    check(r.n_full + r.n_small > p.n_full + p.n_small, "and more resident than the KL-capped plan");

    // KL budget 0: the plain plan, no downgrades
    auto z = plan_cold_quant(budget, ranking(L, 500), blobs(L), 0.68, 0.0007, 0.0);
    check(z.n_small == 0 && z.n_full == 100, "KL budget 0: the plain plan");

    // nothing to plan: empty ranking, no budget
    check(!plan_cold_quant(budget, {}, blobs(L), 0.68, 0.0007, 0.01).planned, "empty ranking: not planned");
    check(!plan_cold_quant(0, ranking(L, 500), blobs(L), 0.68, 0.0007, 0.01).planned, "no budget: not planned");

    // the summary names the counts, the bytes and the KL
    auto s = p.summary();
    check(s.find("90 at the pack's quant") != std::string::npos, "summary names the full residents");
    check(s.find("14 cold ones at the smaller quant") != std::string::npos, "summary names the small residents");
    check(s.find("KL") != std::string::npos, "summary names the KL");
    if (failures != 0) return EXIT_FAILURE;
    std::printf("cold_quant_plan_test: ok\n");
    return EXIT_SUCCESS;
}
