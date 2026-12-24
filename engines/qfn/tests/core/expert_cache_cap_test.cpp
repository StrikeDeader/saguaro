// #9449: the cap on --expert-cache auto's slot count (include/saguaro_qfn/core/expert_cache.hpp's
// cap_auto_cache_slots) - the cache holds one slot per (layer, expert) pair, so a cache sized past
// n_layers * n_expert would hold phantom slots; a loaded profile's pairs are the tighter ceiling.
// The auto sizing used to cap only when a profile loaded; the cap is now unconditional.
// Header-only, CPU.
#include "saguaro_qfn/core/expert_cache.hpp"

#include <cstdio>
#include <cstdlib>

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
    using strata::core::cap_auto_cache_slots;
    // Qwen4-35B-A3B's shape: 40 layers x 256 experts = 10,240 pairs (the fleet's smallest cap).
    const int64_t q4_layers = 40, q4_experts = 256, q4_pairs = 40 * 256;
    // no profile: the pair count is the ceiling, applied unconditionally (#9449).
    check(cap_auto_cache_slots(5000, 0, q4_layers, q4_experts) == 5000, "a cache under the pair count is unchanged");
    check(cap_auto_cache_slots(q4_pairs, 0, q4_layers, q4_experts) == q4_pairs, "exactly the pair count is unchanged");
    check(cap_auto_cache_slots(20000, 0, q4_layers, q4_experts) == q4_pairs, "a cache over the pair count is capped");
    check(cap_auto_cache_slots(100000, 0, q4_layers, q4_experts) == q4_pairs, "the #9449 shape: free VRAM for far more slots than the model has, capped at the pairs");
    // a loaded profile: its pairs are the tighter ceiling when it ranks fewer than the model has (#831).
    check(cap_auto_cache_slots(20000, 500, q4_layers, q4_experts) == 500, "a profile ranking fewer pairs is the ceiling");
    check(cap_auto_cache_slots(20000, q4_pairs, q4_layers, q4_experts) == q4_pairs, "a profile ranking every pair lifts the cache to the pair count");
    check(cap_auto_cache_slots(20000, (size_t) q4_pairs + 1, q4_layers, q4_experts) == q4_pairs, "a profile past the pair count (malformed) is still bounded by the pairs");
    // the pair count is the product: a denser model caps higher, a dense model (no experts) caps at zero.
    check(cap_auto_cache_slots(30000, 0, 48, 512) == 48 * 512, "Flash-Next's shape: 48 x 512 = 24,576");
    check(cap_auto_cache_slots(5000, 0, q4_layers, 0) == 0, "a dense model (n_expert 0) gets no expert cache");
    check(cap_auto_cache_slots(5000, 0, 0, q4_experts) == 0, "no layers: no slots");
    // edges: nothing to cap, and a negative grant (free less than the reserve) passes through for the caller's max(, 0).
    check(cap_auto_cache_slots(0, 0, q4_layers, q4_experts) == 0, "zero slots stay zero");
    check(cap_auto_cache_slots(-5, 0, q4_layers, q4_experts) == -5, "a negative grant passes through (the caller clamps)");
    if (failures != 0) return EXIT_FAILURE;
    std::printf("expert_cache_cap_test: ok\n");
    return EXIT_SUCCESS;
}
