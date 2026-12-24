// The non-finite output guard's host half (include/saguaro_qfn/core/nonfinite.hpp, #879): the device kernel's per-row
// flags read into the row mask, the first flagged row, and that row's position - the reading Verifier::note_nonfinite
// runs after a window's own sync.  Header-only, CPU, no device.
#include "saguaro_qfn/core/nonfinite.hpp"

#include <cstdint>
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
    using strata::core::nonfinite_first_row;
    using strata::core::nonfinite_row_pos;
    using strata::core::nonfinite_rows_mask;
    constexpr int kBlocks = 16;   // strata::kernels::kNonfiniteBlocks: the row's slices, each its own word

    // a clean window: every word 0 (the kernel writes every word on every launch, so nothing needs clearing)
    {
        std::uint32_t flags[8 * kBlocks] = {};
        check(nonfinite_rows_mask(flags, 8, kBlocks) == 0, "all-zero flags mask nothing");
        check(nonfinite_first_row(0) == -1, "mask 0 has no row");
    }
    // one row flagged, in one of its slices
    {
        std::uint32_t flags[8 * kBlocks] = {};
        flags[3 * kBlocks + 5] = 1;
        const std::uint32_t mask = nonfinite_rows_mask(flags, 8, kBlocks);
        check(mask == (1u << 3), "row 3's slice flags row 3");
        check(nonfinite_first_row(mask) == 3, "the first flagged row is 3");
    }
    // a row whose LAST slice is flagged is found too (the scan stops at the row's first flagged word)
    {
        std::uint32_t flags[8 * kBlocks] = {};
        flags[2 * kBlocks + kBlocks - 1] = 1;
        check(nonfinite_rows_mask(flags, 8, kBlocks) == (1u << 2), "the row's last slice flags the row");
    }
    // several rows: the mask keeps every row, the pick is the lowest
    {
        std::uint32_t flags[8 * kBlocks] = {};
        flags[0] = 1;
        flags[5 * kBlocks + 2] = 1;
        flags[7 * kBlocks + kBlocks - 1] = 1;
        const std::uint32_t mask = nonfinite_rows_mask(flags, 8, kBlocks);
        check(mask == (1u | (1u << 5) | (1u << 7)), "every flagged row is masked");
        check(nonfinite_first_row(mask) == 0, "the first pick is the lowest row");
        check(nonfinite_first_row(1u << 20) == 20, "a single high bit");
    }
    // rows past the window's T are not read (the caller caps T at kVerifyMaxT; the mask is 32 wide anyway)
    {
        std::uint32_t flags[8 * kBlocks] = {};
        flags[7 * kBlocks] = 1;
        check(nonfinite_rows_mask(flags, 4, kBlocks) == 0, "rows past T are not scanned");
    }
    // the position: a batch window's own per-row positions, or one request's consecutive rows from its first
    {
        const std::int64_t pos[4] = {17, 900, 42, 43};
        check(nonfinite_row_pos(1, pos, 0) == 900, "pos_b gives the row's own position");
        check(nonfinite_row_pos(2, nullptr, 1000) == 1002, "no pos_b: the base plus the row");
    }
    // the kernel's shape end to end: 8 rows x 16 slices, row 6's slice 9 non-finite, a batch window's positions
    {
        std::uint32_t flags[8 * kBlocks] = {};
        flags[6 * kBlocks + 9] = 1;
        const int row = nonfinite_first_row(nonfinite_rows_mask(flags, 8, kBlocks));
        const std::int64_t pos[8] = {5, 6, 7, 8, 9, 10, 3051, 12};
        check(row == 6, "the flagged row is 6");
        check(nonfinite_row_pos(row, pos, 0) == 3051, "its position is the window's own");
    }

    if (failures != 0) return EXIT_FAILURE;
    std::printf("nonfinite_scan_test: ok\n");
    return EXIT_SUCCESS;
}