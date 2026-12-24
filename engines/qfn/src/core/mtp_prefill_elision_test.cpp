// src/core/mtp_prefill_elision_test.cpp - the MTP draft layer's prefill elision plan (header-only, CPU).
//
// QEngine's MTPB_KV + MTP_1ROW (SURVEY.md idea 3): a prefill batch fills only the draft layer's K/V for the rows
// the drafter's window can still reach, and never runs the rest of the layer; the rest, when it runs, runs one row
// at a time.  QFN already does this - MtpDrafter::first_needed() and Prefill::draft_kv's row clamp now both call
// the pure functions pinned here, so this test is the engine's row window, not a copy of it.
//
//   1. first_needed: 0 for an unbounded window or an unknown prompt length, prompt_len - window - 64 otherwise,
//      and negative (callers clamp) when the window plus margin covers the whole prompt;
//   2. kv_first_row: the window's first cell relative to a chunk, clamped at 0 - a chunk entirely before the
//      window lands at or past its row count and fills nothing, a chunk straddling it fills only the tail;
//   3. the invariants the engine's passes follow: prefill is K/V only, the full layer is one row at a time;
//   4. a 4K prompt's chunks: only the chunk reaching the window fills K/V, and only for the window's rows.
#include "saguaro_qfn/core/mtp_prefill_elision.hpp"

#include <cstdint>
#include <cstdio>

namespace elide = strata::core::mtp_elision;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
void check_eq(int64_t got, int64_t want, const char* what) {
    const bool ok = got == want;
    std::printf("  %-78s %s (got %lld, want %lld)\n", what, ok ? "ok" : "FAIL", (long long) got, (long long) want);
    if (!ok) ++g_fail;
}
}  // namespace

int main() {
    std::printf("mtp_prefill_elision_test\n");

    // 1. first_needed: the window's first reachable cell.
    check_eq(elide::first_needed(0, 4096), 0, "an unbounded window (0) leaves every row needed");
    check_eq(elide::first_needed(-8, 4096), 0, "a negative window leaves every row needed");
    check_eq(elide::first_needed(512, 0), 0, "an unknown prompt length (0) leaves every row needed");
    check_eq(elide::first_needed(512, -1), 0, "a negative prompt length leaves every row needed");
    check_eq(elide::first_needed(512, 4096), 4096 - 512 - 64, "a 4K prompt with a 512 window: 4096 - 512 - 64");
    check_eq(elide::first_needed(512, 500), 500 - 512 - 64, "the window plus margin past the prompt: negative");
    check_eq(elide::first_needed(64, 128), 0, "the window plus margin exactly at the prompt length: 0");
    check_eq(elide::first_needed(64, 127), -1, "one under: -1, which the callers clamp");
    check_eq(elide::kWindowMargin, 64, "the window margin is 64");

    // 2. kv_first_row: the chunk-local first row, clamped at 0.
    check_eq(elide::kv_first_row(3520, 0), 3520, "a chunk at cell 0 starts the window's first row");
    check_eq(elide::kv_first_row(3520, 3600), 0, "a chunk past the window's first row starts at its own 0");
    check_eq(elide::kv_first_row(-76, 0), 0, "a negative first_needed clamps to 0");
    check_eq(elide::kv_first_row(3520, 3000), 520, "a chunk before the window lands past its own rows");

    // 3. the invariants the engine's passes follow.
    check(elide::kPrefillRunsKvOnly, "a prefill batch runs the draft layer's K/V only, never its full layer");
    check_eq(elide::kFullLayerRows, 1, "the rest of the layer runs one row at a time when it runs at all");

    // 4. a 4K prompt (window 512, first_needed 3520) in 1024-token chunks: only the chunk reaching the window
    //    fills K/V, and only for the window's rows - the others fill nothing (r0 at or past their row count).
    {
        const int64_t window = 512, prompt_len = 4096, chunk = 1024;
        const int64_t fn = elide::first_needed(window, prompt_len);
        check_eq(fn, 3520, "the 4K prompt's first needed cell is 3520");
        for (int64_t cell0 = 0; cell0 < prompt_len; cell0 += chunk) {
            const int64_t n = (prompt_len - cell0 < chunk) ? prompt_len - cell0 : chunk;
            const int64_t r0 = elide::kv_first_row(fn, cell0);
            const bool fills_nothing = r0 >= n;                       // draft_kv's `if (r0 >= n) return true`
            const int64_t filled = fills_nothing ? 0 : n - r0;        // the window's rows this chunk writes
            if (cell0 + chunk <= fn)
                check(fills_nothing, "a chunk entirely before the window fills no K/V");
            else
                check(!fills_nothing && r0 == fn - cell0 && filled == cell0 + n - fn,
                      "the chunk reaching the window fills exactly the window's rows");
        }
        // the last chunk [3072, 4096): r0 = 3520 - 3072 = 448, fills rows [448, 1024) = cells [3520, 4096).
        check_eq(elide::kv_first_row(fn, 3072), 448, "the last chunk's first K/V row is 448");
        check_eq(prompt_len - (3072 + 448), 4096 - 3520, "the last chunk fills the 576 cells the window reaches");
    }

    std::printf(g_fail == 0 ? "mtp_prefill_elision_test: all ok\n" : "mtp_prefill_elision_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}