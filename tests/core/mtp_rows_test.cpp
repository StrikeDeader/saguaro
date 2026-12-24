// The host-side rules of several conversations drafting at once (SAGUARO_GLM_MULTI_MTP, saguaro/core/mtp_rows.hpp): a
// window's rows from its drafts, budget and room; a group cut to its row cap; the kept rows of a window, with stops,
// forced tokens and the last row; the head's argmax-or-sampler rule.  CPU only.
#include "saguaro/core/mtp_rows.hpp"

#include <cstdio>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++fails;
}
void check_v(const std::vector<int>& got, const std::vector<int>& want, const char* what) {
    if (got == want) return;
    std::fprintf(stderr, "FAIL: %s: got", what);
    for (const int g : got) std::fprintf(stderr, " %d", g);
    std::fprintf(stderr, ", want");
    for (const int w : want) std::fprintf(stderr, " %d", w);
    std::fprintf(stderr, "\n");
    ++fails;
}
}  // namespace

int main() {
    using namespace maya::core;
    // ---- a window's rows
    check(mtp_rows_count(3, 100, 100) == 4, "3 drafts: 4 rows");
    check(mtp_rows_count(0, 100, 100) == 1, "no drafts: 1 row");
    check(mtp_rows_count(3, 2, 100) == 2, "2 tokens left: 2 rows");
    check(mtp_rows_count(3, 100, 3) == 3, "3 positions left: 3 rows");
    check(mtp_rows_count(3, 0, 0) == 1, "nothing left: still the first row");
    check(mtp_rows_count(-1, 5, 5) == 1, "a negative draft count is none");

    // ---- a group cut to its cap
    {
        std::vector<int> c = {4, 4, 4, 4};
        check(mtp_rows_fit(c, 16) == 16, "16 rows fit 16");
        check_v(c, {4, 4, 4, 4}, "nothing cut at the cap");
    }
    {
        std::vector<int> c = {4, 4, 4, 4};
        check(mtp_rows_fit(c, 12) == 12, "16 rows cut to 12");
        check_v(c, {3, 3, 3, 3}, "every window one draft shorter");
    }
    {
        std::vector<int> c = {4, 2, 4, 1};
        check(mtp_rows_fit(c, 8) == 8, "11 rows cut to 8");
        check_v(c, {2, 2, 3, 1}, "the longest first, the earlier on a tie");
    }
    {
        std::vector<int> c = {2, 2, 2};
        check(mtp_rows_fit(c, 2) == 3, "more conversations than the cap: one row each");
        check_v(c, {1, 1, 1}, "every first row kept");
    }
    {
        std::vector<int> c = {0, 3};
        check(mtp_rows_fit(c, 16) == 4, "a zero count is one row");
        check_v(c, {1, 3}, "zero raised to one");
    }

    // ---- the kept rows
    const auto plain = [](int, int32_t, int32_t&) { return MtpTake::more; };
    {
        const int32_t win[4] = {10, 11, 12, 13}, picks[4] = {11, 12, 13, 14};
        check(mtp_accept(win, picks, 4, plain) == 4, "every draft stands: all 4 rows (the last one's pick a bonus)");
    }
    {
        const int32_t win[4] = {10, 11, 99, 13}, picks[4] = {11, 12, 13, 14};
        std::vector<int> seen;
        const int keep = mtp_accept(win, picks, 4, [&](int t, int32_t p, int32_t&) {
            seen.push_back(t * 1000 + p);
            return MtpTake::more;
        });
        check(keep == 2, "the second draft misses: 2 rows");
        check_v(seen, {11, 1012}, "rows 0 and 1 written (row 1's pick replaces the wrong draft)");
    }
    {
        const int32_t win[3] = {10, 50, 51}, picks[3] = {11, 12, 13};
        check(mtp_accept(win, picks, 3, plain) == 1, "the first draft misses: 1 row");
    }
    {
        const int32_t win[1] = {10}, picks[1] = {11};
        check(mtp_accept(win, picks, 1, plain) == 1, "no drafts: 1 row");
    }
    {
        const int32_t win[4] = {10, 11, 12, 13}, picks[4] = {11, 12, 13, 14};
        const int keep = mtp_accept(win, picks, 4, [](int t, int32_t, int32_t&) {
            return t == 1 ? MtpTake::stop : MtpTake::more;
        });
        check(keep == 2, "a stop at row 1: 2 rows kept, nothing after");
    }
    {
        const int32_t win[4] = {10, 11, 12, 13}, picks[4] = {11, 12, 13, 14};
        const int keep = mtp_accept(win, picks, 4, [](int t, int32_t, int32_t&) {
            return t == 0 ? MtpTake::forced : MtpTake::more;
        });
        check(keep == 1, "a forced next token after row 0: the drafts after it are not looked at");
    }
    {
        // the written token is what the next draft is compared with, not the pick
        const int32_t win[3] = {10, 77, 12}, picks[3] = {11, 12, 13};
        const int keep = mtp_accept(win, picks, 3, [](int t, int32_t, int32_t& w) {
            if (t == 0) w = 77;
            return MtpTake::more;
        });
        check(keep == 3, "row 0 wrote 77 (not its pick 11): the draft 77 stands");
    }

    // ---- what the elastic contexts must back (SAGUARO_GLM_ROWS_ELASTIC): the first position past the writes
    check(mtp_rows_back_tokens(10, 4) == 14, "4 rows at 10 write 10..13");
    check(mtp_rows_back_tokens(10, 1) == 11, "one row writes its position");
    check(mtp_rows_back_tokens(10, 0) == 11, "no rows still the first position");
    check(mtp_drafts_back_tokens(10, 1, 0) == 10, "one kept row, no drafts: nothing of the block's is written");
    check(mtp_drafts_back_tokens(10, 3, 0) == 12, "3 kept rows: the block's cache rows at 10 and 11");
    check(mtp_drafts_back_tokens(10, 3, 1) == 13, "... plus the first draft step at 12");
    check(mtp_drafts_back_tokens(10, 3, 2) == 14, "... and the second at 13");
    check(mtp_drafts_back_tokens(10, 1, 2) == 12, "one kept row: the chain's steps at 10 and 11");
    check(mtp_drafts_back_tokens(10, 0, 2) == 12, "keep clamps to one: as keep 1 with 2 drafts");
    check(mtp_drafts_back_tokens(10, 3, -1) == 12, "a negative draft count is none");
    check(mtp_round_back_tokens(10, 1) == 11, "a window of 1 row: its position");
    check(mtp_round_back_tokens(10, 2) == 12, "2 rows, 1 draft: rows to 11, the chain to 11 too");
    check(mtp_round_back_tokens(10, 4) == 16, "4 rows, 3 drafts: rows to 13, a full keep's chain to 15");
    check(mtp_round_back_tokens(10, 8) == 24, "8 rows: the chain bounds the round");
    {
        // the round bounds every window and answer it can hold: back(w, k <= W, d <= W - 1) <= round(p, W)
        bool inside = true;
        for (int W = 1; W <= 8; ++W)
            for (int k = 1; k <= W; ++k) {
                if (mtp_rows_back_tokens(0, k) > mtp_round_back_tokens(0, W)) inside = false;
                for (int d = 0; d <= W - 1; ++d)
                    if (mtp_drafts_back_tokens(0, k, d) > mtp_round_back_tokens(0, W)) inside = false;
            }
        check(inside, "a round backs every window and answer it can carry");
    }
    // ---- the grow window (SAGUARO_GLM_ROWS_ELASTIC_GROW): a rows grow backs a window past what it writes
    check(mtp_rows_grow_back(11, 16, 100000) == 27, "a grow of 16 backs through 26");
    check(mtp_rows_grow_back(995, 16, 1000) == 1000, "the grow stops at the context");
    check(mtp_rows_grow_back(1000, 16, 1000) == 1000, "at the context's end: the ask does not move");
    check(mtp_rows_grow_back(1005, 16, 1000) == 1000, "past the context clamps to it (the context check stays seq_grow's)");
    check(mtp_rows_grow_back(11, 0, 100000) == 11, "no window: exactly what the step writes (the X7.2 ask)");
    check(mtp_rows_grow_back(11, -5, 100000) == 11, "a negative window is none");
    {
        // the ask is always between what the step writes and the context, and grows with the window
        bool ok = true;
        for (const int64_t mc : {1024, 4096})
            for (int64_t t = 0; t <= mc + 8; ++t) {
                int64_t prev = 0;
                for (int64_t g = 0; g <= 256; g += 16) {
                    const int64_t a = mtp_rows_grow_back(t, g, mc);
                    if (a < std::min(t, mc) || a > mc || a < prev) ok = false;
                    prev = a;
                }
            }
        check(ok, "the grow ask never under-prices the step, never passes the context, never shrinks with the window");
    }

    // ---- the head's rule (rows_head and the windows' head alike): argmax only for greedy without penalties
    {
        maya::kernels::SamplerParams sp;
        sp.greedy = true;
        check(rows_pick_argmax(sp), "greedy: argmax");
        sp.penalty_last_n = 64;
        check(!rows_pick_argmax(sp), "greedy with penalties: the sampler (penalized greedy)");
        sp = maya::kernels::SamplerParams();
        sp.temperature = 0.0f;
        check(rows_pick_argmax(sp), "temperature 0: argmax");
        sp.penalty_last_n = 1;
        check(!rows_pick_argmax(sp), "temperature 0 with penalties: the sampler");
        sp = maya::kernels::SamplerParams();
        sp.temperature = 0.7f;
        check(!rows_pick_argmax(sp), "sampled: the sampler");
    }
    if (fails == 0) std::printf("mtp_rows_test: all passed\n");
    return fails == 0 ? 0 : 1;
}
