// S3 (a): the residency breakdown (include/saguaro_qfn/core/residency_report.hpp) - every kept-out region priced in
// expert slots, the session's context state named, the uniform-slot slack named, the freed-GiB slope.
// Header-only, CPU.
#include "saguaro_qfn/core/residency_report.hpp"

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
bool has(const std::vector<std::string>& ls, const std::string& needle) {
    for (const auto& s : ls)
        if (s.find(needle) != std::string::npos) return true;
    return false;
}
}  // namespace

int main() {
    using strata::core::ResidencyReport;
    // a UD-Q4-shaped cache: 2.89 MiB uniform slots (the 256-aligned UD-Q4 blob), 48 layers
    ResidencyReport r;
    r.blob_bytes = 3029504;   // 2.889 MiB
    r.n_layers = 48;
    r.slots = 3210;
    r.free_mib = 6246;
    r.reserve_mib = 700;
    r.prefill_mib = 5600;
    r.mtp_mib = 180;
    r.pipe_mib = 0;
    r.session_mib = 4800;
    // slots_of: MiB -> slots at the blob, floor, and nothing priceable
    check(r.slots_of(1024) == (1024LL << 20) / 3029504, "1 GiB buys its slots");
    check(r.slots_of(1024) == 354, "1 GiB = 354 slots at 2.89 MiB");
    check(r.slots_of(0) == 0, "0 MiB buys 0 slots");
    check(r.slots_of(-5) == 0, "a negative region buys nothing");
    // cache_mib: from the real bytes when given, else slots * blob
    check(r.cache_mib() == (3210LL * 3029504) >> 20, "cache_mib from slots * blob");
    r.cache_bytes = 3210LL * 3029504;
    check(r.cache_mib() == (3210LL * 3029504) >> 20, "cache_mib from the real bytes agrees");
    // the lines: every region named with its slot cost
    auto ls = r.lines();
    check(ls.size() == 4, "four lines for a sized cache with a session and no slack line");
    check(has(ls, "the cache holds 3210 slots"), "the cache line names the slots");
    check(has(ls, "66.9 slots a layer"), "slots a layer (3210/48)");
    check(has(ls, "the reserve 700 MiB (242 slots)"), "the reserve priced in slots");
    check(has(ls, "the prompt path's own buffers 5600 MiB (1938 slots)"), "the prompt reservation priced in slots");
    check(has(ls, "the draft head 180 MiB (62 slots)"), "the draft head priced in slots");
    check(has(ls, "context state at --max-context takes 4800 MiB (1661 slots)"), "the session's K/V priced in slots");
    check(has(ls, "each 1 GiB freed to the cache is 354 slots (7.4 a layer)"), "the freed-GiB slope");
    check(!has(ls, "uniform"), "no slot-slack line when the blobs are uniform");
    // the slack line appears only when a smaller blob pays for a larger slot
    r.blob_min_bytes = 2891776;   // 2.758 MiB: the smallest layer's blob
    ls = r.lines();
    check(ls.size() == 5, "the slack line joins when blobs differ");
    check(has(ls, "waste up to 137728 B a slot"), "the per-slot slack named");
    check(has(ls, "(145 slots)"), "the slack's slot cost named");
    // no cache: one honest line, not a table
    ResidencyReport z = r;
    z.slots = 0;
    ls = z.lines();
    check(ls.size() == 1 && has(ls, "no expert cache"), "an off cache says so in one line");
    // nothing priceable: no lines at all
    ResidencyReport n = r;
    n.blob_bytes = 0;
    check(n.lines().empty(), "no blob, no lines");
    check(n.slots_of(1024) == 0, "no blob, no slots");
    // a Q2_0 cache: the survey's slope (777 slots a GiB at 1,382,400 B)
    ResidencyReport q;
    q.blob_bytes = 1382400;
    q.n_layers = 48;
    q.slots = 4105;
    check(q.slots_of(1024) == 776, "1 GiB = 776 Q2_0 slots");
    if (failures != 0) return EXIT_FAILURE;
    std::printf("residency_report_test: ok\n");
    return EXIT_SUCCESS;
}
