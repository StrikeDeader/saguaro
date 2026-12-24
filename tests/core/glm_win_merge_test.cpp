// S3 (d): counting the GLM lane's merged window rows (include/saguaro/core/glm_win_merge.hpp) - the blob reads
// the 2+-token steps save.  Header-only, CPU only.
#include "saguaro/core/glm_win_merge.hpp"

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
    using maya::core::count_win_merge;
    {
        check(count_win_merge(nullptr, 0).groups == 0, "no experts: no count");
        const int single[] = {1, 1, 1, 1};
        const auto a = count_win_merge(single, 4);
        check(a.groups == 0 && a.rows == 0 && a.saved() == 0, "all single-token: nothing merged");
    }
    {
        const int mix[] = {1, 2, 3, 8};
        const auto a = count_win_merge(mix, 4);
        check(a.groups == 3, "three experts with 2+ rows");
        check(a.rows == 13, "their rows: 2 + 3 + 8");
        check(a.saved() == 10, "blob reads saved: rows - groups");
    }
    // a drafting window: 4 tokens x 8 experts, two experts all four rows share, 30 entries distinct
    {
        int u_n[32] = {4, 4};
        for (int i = 2; i < 32; ++i) u_n[i] = 1;
        const auto a = count_win_merge(u_n, 32);
        check(a.groups == 2 && a.rows == 8 && a.saved() == 6, "the shared experts save 6 of 8 reads");
    }
    if (failures != 0) return EXIT_FAILURE;
    std::printf("glm_win_merge_test: ok\n");
    return EXIT_SUCCESS;
}
