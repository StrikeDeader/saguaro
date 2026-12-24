// src/program/fast_lane_test.cpp - SAGUARO_FAST_LANE's row bookkeeping (header-only, CPU): the lane slot's rows in a
// group window, the cursor, every row kept, the first token from the prompt's last row, the drafter's catch-up tokens.
#include "saguaro_qfn/program/fast_lane.hpp"
#include "saguaro_qfn/program/window_plan.hpp"
#include "saguaro_qfn/core/batch_rows.hpp"

#include <cstdio>
#include <vector>

namespace fl = strata::program::fast_lane;
namespace wp = strata::program::window_plan;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-84s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
bool valid(const wp::Plan& L, int hbase = 0, int hrows = 32) {
    return strata::core::batch_rows_error(L.rows, L.S, L.pos, 8, 8, hbase, true, hrows) == nullptr;
}

// Two members, slots 4 and 5: the first reads `n_prompt` tokens, the second decodes with two drafts ready.
wp::Plan window(bool partner, const int32_t* prompt, int64_t n_prompt, int64_t p, int32_t px, int64_t pp, bool drafts_on, int max_rows) {
    wp::Limits lim;
    lim.rows = max_rows;
    lim.max_context = 1 << 20;
    lim.mtp_alone = lim.mtp_shared = 2;
    lim.mtp_active_max = drafts_on ? 2 : 0;
    const int32_t dr[2] = {px + 1, px + 2};
    wp::Slot m[2];
    m[0].slot = 4;
    m[0].active = true;
    m[0].p = p;
    m[0].left = 1000;
    m[0].prompt = prompt;
    m[0].n_prompt = n_prompt;
    m[1].slot = 5;
    m[1].active = partner;
    m[1].x = px;
    m[1].p = pp;
    m[1].left = 1000;
    m[1].draft = dr;
    m[1].n_draft = m[1].n_sure = 2;
    return wp::plan(lim, partner ? 2 : 1, m, 2, strata::spec::DraftPolicy(8));
}

// One lane read simulated through group windows: slot 0 reads `n` tokens from `resume` while slot 1 decodes (its
// pick at a row = its token + 1); the picks are a function of the row's token. Returns the slot's fed tokens, the
// windows it took and its first token.
struct Sim {
    std::vector<int32_t> fed;
    int windows = 0, rows_max = 0;
    int32_t first = -1;
    int64_t p_end = -1;
    bool rows_ok = true, keep_ok = true, partner_ok = true;
};
Sim simulate(int64_t n, int64_t resume, bool partner, bool drafts_on, int max_rows = 8) {
    std::vector<int32_t> ids((size_t) n);
    for (int64_t i = 0; i < n; ++i) ids[(size_t) i] = (int32_t) (1000 + i);
    Sim s;
    s.fed.assign(ids.begin(), ids.begin() + resume);
    int64_t p = resume;
    int64_t pp = 500;   // the partner's position
    int32_t px = 7;
    for (int guard = 0; guard < 1000; ++guard) {
        const wp::Plan L = window(partner, ids.data() + p, n - p, p, px, pp, drafts_on, max_rows);
        s.rows_ok = s.rows_ok && valid(L, 8) && L.first[0] == 0 && L.S <= max_rows;
        const int rows = L.n[0];
        s.rows_max = rows > s.rows_max ? rows : s.rows_max;
        for (int j = 0; j < rows; ++j)
            s.rows_ok = s.rows_ok && L.rows[j] == 4 && L.tok[j] == ids[(size_t) (p + j)] && L.pos[j] == p + j;
        if (partner) s.partner_ok = s.partner_ok && L.first[1] == rows && L.n[1] >= 1 && L.tok[rows] == px && L.pos[rows] == pp;
        // the picks: row j's argmax = its token + 1 (the partner accepts nothing extra: one token a window)
        int32_t pick[8];
        for (int j = 0; j < L.S; ++j) pick[j] = L.tok[j] + 1;
        const fl::Step st = fl::step(rows, p, n);
        s.keep_ok = s.keep_ok && st.keep == rows;
        for (int j = 0; j < st.keep; ++j) s.fed.push_back(L.tok[j]);
        ++s.windows;
        if (partner) { px = pick[L.first[1]]; ++pp; }
        p = st.p;
        if (st.done) {
            s.first = pick[st.pick_row];
            s.p_end = p;
            break;
        }
    }
    return s;
}
}  // namespace

int main() {
    std::printf("fast_lane_test: SAGUARO_FAST_LANE's rows\n");
    check(fl::eligible_len(40, 0, 96), "eligible: 39 tokens before the last <= 96");
    check(fl::eligible_len(97, 0, 96) && !fl::eligible_len(98, 0, 96), "eligible: exactly at the cap (96 read, then the last)");
    check(fl::eligible_len(5000, 4950, 96), "eligible: a long prompt the slot holds all but 49 of");
    check(!fl::eligible_len(40, 0, 0), "eligible: off (max 0)");
    check(fl::eligible_len(40, 39, 96), "eligible: only the last token left (one row)");
    check(!fl::eligible_len(40, 40, 96), "eligible: nothing left to read is not a lane read");

    {   // the cursor and the first token, window after window
        Sim s = simulate(40, 0, false, true);
        check(s.windows == 5 && s.rows_max == 8 && s.rows_ok && s.keep_ok, "read 40 alone: 5 windows of 8 rows, every row kept");
        bool fed = (int) s.fed.size() == 40;
        for (int i = 0; i < 40 && fed; ++i) fed = s.fed[(size_t) i] == 1000 + i;
        check(fed, "read 40 alone: the slot holds the prompt's 40 tokens in order");
        check(s.first == 1000 + 39 + 1 && s.p_end == 40, "read 40 alone: first token = the last row's pick, at position 40");
        s = simulate(40, 0, true, true);
        check(s.windows == 6 && s.rows_max == 7 && s.rows_ok && s.partner_ok && s.keep_ok,
              "read 40 beside a decoding partner: 6 windows of up to 7 rows, the partner's row each time");
        check(s.first == 1040 && (int) s.fed.size() == 40, "read 40 beside a partner: same tokens, same first token");
        s = simulate(4990, 4950, true, false);
        check(s.windows == 6 && s.first == 1000 + 4990 && s.fed.size() == 4990 && s.fed[4950] == 1000 + 4950,
              "resume 4950 of 4990: 40 rows from the held prefix on");
        s = simulate(40, 39, true, true);
        check(s.windows == 1 && s.first == 1040 && s.rows_max == 1, "only the last token left: one row, its pick");
        s = simulate(97, 0, true, true, 6);
        check(s.windows == 20 && s.rows_max == 5 && s.rows_ok && s.first == 1097, "97 tokens with 6-row hand-off: 20 windows of 5");
    }

    {   // the drafter's catch-up tokens
        const int32_t ids[6] = {10, 11, 12, 13, 14, 15};
        int32_t out[8] = {};
        fl::catchup_next(ids, 6, 0, 3, 99, out);
        check(out[0] == 11 && out[1] == 12 && out[2] == 13, "catch-up: row t pairs with the prompt token at p + t + 1");
        fl::catchup_next(ids, 6, 3, 3, 99, out);
        check(out[0] == 14 && out[1] == 15 && out[2] == 99, "catch-up: the prompt's last row pairs with the first token");
        const fl::Step a = fl::step(3, 0, 6), b = fl::step(3, 3, 6);
        check(a.keep == 3 && a.p == 3 && !a.done && a.pick_row == -1, "step: a middle window keeps all, emits nothing");
        check(b.keep == 3 && b.p == 6 && b.done && b.pick_row == 2, "step: the last window: its last row's pick is the first token");
    }

    {   // a read that ends early: only memory sends the request on elsewhere, and never as a failed or cut answer
        const auto is = [](const fl::ReadEnd& e, const char* f, const char* w, bool m) {
            return std::strcmp(e.finish, f) == 0 && std::strcmp(e.why, w) == 0 && e.elsewhere == m;
        };
        check(is(fl::read_end("ram"), "length", "ram", true), "read end: no RAM goes on elsewhere");
        check(is(fl::read_end("vram"), "length", "solo", true), "read end: no VRAM goes on elsewhere");
        check(is(fl::read_end("length"), "length", "solo", true), "read end: no slot budget goes on elsewhere");
        check(is(fl::read_end("nonfinite"), "nonfinite", "nonfinite", false), "read end: non-finite logits end the request");
        check(is(fl::read_end("cancel"), "cancel", "cancel", false), "read end: a cancel ends the request");
    }

    std::printf("%s\n", g_fail == 0 ? "fast_lane_test: all passed" : "fast_lane_test: FAILED");
    return g_fail == 0 ? 0 : 1;
}
