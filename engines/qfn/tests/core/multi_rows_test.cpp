// S3 (d): counting the multi-token CPU-lane jobs (include/saguaro_qfn/core/multi_rows.hpp) - the 2+-row steps'
// blob reads saved. Header-only, CPU.
#include "saguaro_qfn/core/multi_rows.hpp"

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
struct Job { int nt; };   // the stand-in for ExpertJobMulti (only .nt is read)
}  // namespace

int main() {
    using strata::core::count_multi_jobs;
    {
        const Job jobs[] = {{1}, {1}, {1}};
        const auto c = count_multi_jobs(jobs, 3);
        check(c.groups == 0 && c.rows == 0, "all single-token: nothing counted");
    }
    {
        const Job jobs[] = {{2}, {1}, {3}, {8}, {1}};
        const auto c = count_multi_jobs(jobs, 5);
        check(c.groups == 3, "three jobs with 2+ rows");
        check(c.rows == 13, "their rows: 2 + 3 + 8");
        check(c.rows - c.groups == 10, "blob reads saved: rows - groups");
    }
    {
        const Job jobs[] = {{0}, {0}};   // reset slots never count
        const auto c = count_multi_jobs(jobs, 2);
        check(c.groups == 0 && c.rows == 0, "reset slots (nt 0) are not jobs");
    }
    {
        const auto c = count_multi_jobs(static_cast<const Job*>(nullptr), 0);
        check(c.groups == 0 && c.rows == 0, "no jobs: no count");
    }
    // a drafting window's shape: 2 rows x 10 experts, half shared -> 10 groups of which 10 have nt 2? no:
    // 20 entries, 10 shared experts (nt 2) and 10 single (nt 1) = 20 distinct? 10 shared + 10 distinct = 20
    // experts, 10 of them nt 2: rows 20, groups 10, saved 10 of the 20 reads.
    {
        Job jobs[20];
        for (int i = 0; i < 10; ++i) jobs[i] = {2};
        for (int i = 10; i < 20; ++i) jobs[i] = {1};
        const auto c = count_multi_jobs(jobs, 20);
        check(c.groups == 10 && c.rows == 20 && c.rows - c.groups == 10, "half-shared drafting window: half the reads saved");
    }
    if (failures != 0) return EXIT_FAILURE;
    std::printf("multi_rows_test: ok\n");
    return EXIT_SUCCESS;
}
