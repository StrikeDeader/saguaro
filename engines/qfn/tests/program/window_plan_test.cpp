// The decode windows' one decision (include/saguaro_qfn/program/window_plan.hpp): the rows each slot gets for a window's
// conditions, the copy drafts from its text, the accepted prefix, and a slot's state as other conversations come and go.
#include "saguaro_qfn/program/window_plan.hpp"
#include "saguaro_qfn/core/batch_rows.hpp"

#include <cstdio>
#include <vector>

using namespace strata::program::window_plan;
using strata::spec::DraftPolicy;

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++fails; }
}
Limits limits() {
    Limits l;
    l.max_context = 1000;
    l.mtp_alone = 2;
    l.mtp_shared = 1;
    l.mtp_active_max = 4;
    l.copy_drafts = 4;
    l.copy_active_max = 1;
    return l;
}
const int32_t kDrafts[4][3] = {{20, 21, 22}, {30, 31, 32}, {40, 41, 42}, {50, 51, 52}};
Slot slot(int b, int n_draft = 3, int n_sure = 3) {
    Slot s;
    s.slot = b;
    s.active = true;
    s.x = 10 + b;
    s.p = 100 * (b + 1);
    s.left = 50;
    s.draft = kDrafts[b % 4];
    s.n_draft = n_draft;
    s.n_sure = n_sure;
    return s;
}
bool valid(const Plan& P) { return strata::core::batch_rows_error(P.rows, P.S, P.pos, 16, 8, 0, false, 8) == nullptr; }

void widths() {
    const DraftPolicy pol(5);
    const Limits l = limits();
    Slot m[8];
    m[0] = slot(0);
    Plan P = plan(l, 1, m, 1, pol);
    check(P.S == 3 && P.n[0] == 3 && P.drafts && valid(P), "alone: its token and two drafts");
    check(P.tok[0] == 10 && P.tok[1] == 20 && P.tok[2] == 21 && P.pos[2] == 102, "alone: the drafts at p + 1, p + 2");
    m[0].n_sure = 1;
    check(plan(l, 1, m, 1, pol).S == 2, "alone: only the drafts that clear the gate");
    m[0].n_sure = 0;
    P = plan(l, 1, m, 1, pol);
    check(P.S == 1 && !P.drafts, "alone: no sure draft, one row");
    m[1] = slot(1);
    P = plan(l, 2, m, 2, pol);
    check(P.S == 4 && P.n[0] == 2 && P.n[1] == 2 && valid(P), "two chats: one draft each, the gate not read");
    m[2] = slot(2);
    m[3] = slot(3);
    check(plan(l, 4, m, 4, pol).S == 8, "four chats: one draft each");
    P = plan(l, 5, m, 4, pol);
    check(P.S == 4 && !P.drafts, "past the most drafting chats: one row each");
    m[1].active = false;
    P = plan(l, 3, m, 4, pol);
    check(P.first[1] == -1 && P.first[2] == 2 && P.rows[2] == 2 && P.active == 3 && valid(P), "an idle member has no row");
    Limits wide = l;
    wide.mtp_shared = 3;
    P = plan(wide, 3, m, 4, pol);
    check(P.S == 8 && P.n[0] == 3 && P.n[2] == 3 && P.n[3] == 2 && valid(P), "rows short: drafts shared out in turn");
    m[1] = slot(1);
    for (int b = 4; b < 8; ++b) m[b] = slot(b);
    P = plan(l, 8, m, 8, pol);
    check(P.S == 8 && P.active == 8 && valid(P), "eight chats: one row each");
}

void ends() {
    const DraftPolicy pol(5);
    Limits l = limits();
    Slot s = slot(0);
    s.left = 2;
    check(plan(l, 1, &s, 1, pol).S == 2, "no more drafts than tokens left");
    s.left = 1;
    check(plan(l, 1, &s, 1, pol).S == 1, "the last token: one row");
    s = slot(0);
    l.max_context = 103;
    check(plan(l, 1, &s, 1, pol).S == 2, "the window's last row stays inside the context");
    l.max_context = 101;
    check(plan(l, 1, &s, 1, pol).S == 1, "at the context's end: one row");
}

void prompt_rows() {
    const DraftPolicy pol(5);
    Limits l = limits();
    l.mtp_shared = 2;
    std::vector<int32_t> ids(40);
    for (int i = 0; i < 40; ++i) ids[(size_t) i] = 100 + i;
    Slot m[2] = {slot(0), slot(1)};
    m[0].prompt = ids.data();
    m[0].n_prompt = 40;
    m[0].p = 0;
    Plan P = plan(l, 1, m, 1, pol);
    check(P.S == 8 && P.tok[0] == 100 && P.tok[7] == 107 && P.pos[7] == 7 && valid(P), "a prompt alone takes the window");
    P = plan(l, 2, m, 2, pol);
    check(P.n[0] == 7 && P.n[1] == 1 && P.tok[7] == 11, "beside a chat: the chat keeps its token's row");
    m[0].n_prompt = 3;
    P = plan(l, 2, m, 2, pol);
    check(P.n[0] == 3 && P.n[1] == 3 && P.tok[4] == 30, "a prompt's end: the chat's drafts take the rest");
    m[0].n_prompt = 40;
    l.max_context = 5;
    m[1].active = false;
    check(plan(l, 1, m, 2, pol).n[0] == 5, "no prompt row past the context");
    l.max_context = 1000;
    l.mtp_active_max = 0;
    check(plan(l, 1, m, 2, pol).n[0] == 8, "prompt rows do not need the drafters");
}

// A text that repeats: 1..12, then 1..6 again; the next tokens are 7, 8, ...
std::vector<int32_t> repeating() {
    std::vector<int32_t> v;
    for (int i = 1; i <= 12; ++i) v.push_back(i);
    for (int i = 1; i <= 5; ++i) v.push_back(i);
    return v;
}

void copies() {
    DraftPolicy pol(5);
    const double flat[5] = {10, 11, 12, 13, 14};   // ms by rows: a wide window costs little more
    pol.seed_costs(flat, 5, 20);
    const Limits l = limits();
    SlotText text;
    const std::vector<int32_t> ids = repeating();
    text.follow(ids, 6, 1);
    const int32_t agree[3] = {7, 90, 91}, differ[3] = {70, 90, 91};
    Slot m[2] = {slot(0, 3, 1), slot(1)};
    m[0].x = 6;
    m[0].draft = agree;
    m[0].text = &text.drafter();
    Plan P = plan(l, 1, m, 1, pol);
    check(P.copy[0] && P.S == 5 && P.match[0] == 6, "a repeat the MTP agrees with: the copy's five rows");
    check(P.tok[1] == 7 && P.tok[2] == 8 && P.tok[4] == 10 && valid(P), "the copied tokens");
    m[0].draft = differ;
    P = plan(l, 1, m, 1, pol);
    check(!P.copy[0] && P.S == 2 && P.tok[1] == 70, "the MTP's first guess differs: its own draft");
    m[0].draft = agree;
    P = plan(l, 2, m, 2, pol);
    check(!P.copy[0] && P.S == 4, "more chats than copy_active_max: the MTP's draft");
    Limits both = l;
    both.copy_active_max = 2;
    P = plan(both, 2, m, 2, pol);
    check(P.copy[0] && P.n[0] == 5 && P.n[1] == 2 && P.S == 7 && valid(P), "the setting raised: a copy beside another chat");
    m[0].left = 3;
    check(plan(l, 1, m, 1, pol).S == 3, "a copy is cut to the tokens left");
    DraftPolicy bad(5);   // copies that never hold: the policy goes back to the MTP
    for (int i = 0; i < 40; ++i) { bad.observe(true, 5, 0, 6, 25.0); bad.observe(false, 2, 1, 0, 17.0); }
    m[0].left = 50;
    check(!plan(l, 1, m, 1, bad).copy[0], "copies that fail are dropped");
}

// A conversation's text is followed only while it may copy.  Others arriving and leaving must not lose or bend it.
void state_across_chats() {
    std::vector<int32_t> ids = repeating();
    SlotText kept, fresh;
    kept.follow(ids, 6, 1);
    // three windows beside another chat: the slot goes on, its text is not asked
    for (int32_t t : {6, 7, 8}) ids.push_back(t);
    const int32_t next = 9;
    kept.follow(ids, next, 1);
    fresh.follow(ids, next, 1);
    check(kept.drafter().history() == fresh.drafter().history(), "alone again: the text is whole");
    int32_t a[4] = {}, b[4] = {};
    const int na = kept.drafter().propose(4, a), nb = fresh.drafter().propose(4, b);
    check(na == nb && na > 0 && a[0] == 10 && a[0] == b[0] && a[1] == b[1], "alone again: the same copy as never interrupted");
    kept.follow(ids, next, 1);
    check(kept.drafter().size() == ids.size() + 1, "followed twice at one place: nothing added");
    // the conversation's next turn continues its text; another conversation in the slot starts over
    ids.push_back(next);
    for (int32_t t = 200; t < 210; ++t) ids.push_back(t);
    kept.follow(ids, 210, 2);
    check(kept.drafter().size() == ids.size() + 1 && kept.drafter().history().back() == 210, "the next turn goes on");
    const std::vector<int32_t> other = {500, 501, 502, 503};
    kept.follow(other, 504, 3);
    check(kept.drafter().size() == 5 && kept.drafter().history()[0] == 500, "another conversation: a new text");
    const std::vector<int32_t> shorter = {500, 501};
    kept.follow(shorter, 900, 4);
    check(kept.drafter().size() == 3 && kept.drafter().history().back() == 900, "a turn taken back: a new text");
    // a message edited in mid-conversation: as long as before or longer, different inside
    std::vector<int32_t> talk = repeating();
    kept.follow(talk, 6, 5);
    talk[talk.size() / 2] = 777;
    for (int32_t t = 300; t < 306; ++t) talk.push_back(t);
    kept.follow(talk, 306, 6);
    talk.push_back(306);
    check(kept.drafter().history() == talk, "a message edited inside: a new text, the old one gone");
    // long enough for the index to grow many times
    std::vector<int32_t> big;
    for (int i = 0; i < 60000; ++i) big.push_back(i % 50021);
    SlotText grown;
    for (size_t n = 1000; n < big.size(); n += 997) grown.follow(std::vector<int32_t>(big.begin(), big.begin() + (long) n), big[n], 7);
    int32_t c[4] = {};
    check(grown.drafter().propose(4, c) == 4 && c[0] == big[grown.drafter().size()], "a grown index still finds the repeat");
}

// Basalt #2403's port (SAGUARO_SFX_SKIP): a slot whose drafter launch the lookup skipped has no neural drafts,
// but with the switch on its text still carries the window; the switch off, it keeps its token's row alone.
void lookup_alone_window() {
    DraftPolicy pol(5);
    const double flat[5] = {10, 11, 12, 13, 14};   // ms by rows: a wide window costs little more
    pol.seed_costs(flat, 5, 20);
    const Limits l0 = limits();
    SlotText text;
    text.follow(repeating(), 6, 1);
    Slot m = slot(0, 0, 0);   // no neural drafts: the launch was skipped
    m.x = 6;
    m.text = &text.drafter();
    Plan P = plan(l0, 1, &m, 1, pol);
    check(P.S == 1 && !P.drafts && !P.copy[0], "the switch off: a slot without drafts keeps its token's row alone");
    Limits l = l0;
    l.sfx_skip = 1;
    P = plan(l, 1, &m, 1, pol);
    check(P.copy[0] && P.S == 5 && P.match[0] == 6 && valid(P), "the switch on: the lookup carries the window with no drafts behind it");
    check(P.tok[1] == 7 && P.tok[4] == 10, "the copied tokens");
    Slot m2[2] = {m, slot(1, 0, 0)};
    m2[1].x = 11;
    P = plan(l, 2, m2, 2, pol);
    check(P.S == 2 && !P.copy[0] && valid(P), "beside another chat: the skipped slot keeps one row");
    DraftPolicy bad(5);   // copies that never hold: the policy goes back to the one-row window
    for (int i = 0; i < 40; ++i) { bad.observe(true, 5, 0, 6, 25.0); bad.observe(false, 2, 1, 0, 17.0); }
    check(!plan(l, 1, &m, 1, bad).copy[0], "copies that fail are dropped: one row, no drafts");
}

// P5 item 4 (SCHED-6): the decode share follows the rank - the leftover rows split by w(r) = 2^((r-5)/2),
// and every member at the default rank gets the round-robin this has always given, row for row.
void rank_share() {
    const DraftPolicy pol(5);
    Limits l = limits();
    l.mtp_shared = 3;
    Slot m[3] = {slot(0), slot(1), slot(2)};
    m[0].rank = 9;
    m[1].rank = 5;
    m[2].rank = 1;
    Plan P = plan(l, 3, m, 3, pol);   // wants 3 each, budget 5: the weights' own split (4 : 1 : 0.25)
    check(P.n[0] == 4 && P.n[1] == 2 && P.n[2] == 2 && P.S == 8 && valid(P),
          "rows short: the higher rank's drafts win, the window still fills");
    Slot d[3] = {slot(0), slot(1), slot(2)};   // every member at the default 5
    P = plan(l, 3, d, 3, pol);
    check(P.n[0] == 3 && P.n[1] == 3 && P.n[2] == 2 && valid(P), "all rank 5: the old round-robin, row for row");
    Slot h[2] = {slot(0), slot(1)};
    h[0].rank = 9;
    h[1].rank = 0;
    P = plan(l, 2, h, 2, pol);   // wants: rank 9's 3, rank 0 paused - no contention at all
    check(P.n[0] == 4 && P.first[1] == -1, "a rank-0 beside one decoding: paused (SCHED-8), the other full");
}

// P5 item 4 (SCHED-8): rank 0 runs in idle time only - a rank-0 member's decode is paused at the window a
// rank >= 1 decodes beside it, and runs again when the box is idle.  A rank-0 prompt read is not paused.
void rank0_idle() {
    const DraftPolicy pol(5);
    const Limits l = limits();
    Slot m[2] = {slot(0), slot(1)};
    m[0].rank = 0;
    Plan P = plan(l, 2, m, 2, pol);
    check(P.first[0] == -1 && P.first[1] >= 0 && P.active == 1 && valid(P),
          "a rank >= 1 decoding beside it pauses the rank-0 decode: no row, no budget");
    m[1].active = false;
    P = plan(l, 1, m, 2, pol);
    check(P.first[0] >= 0 && P.n[0] == 3 && P.active == 1, "alone again (idle): the rank-0 one runs at full width");
    Slot z[2] = {slot(0), slot(1)};
    z[0].rank = 0;
    z[1].rank = 0;
    P = plan(l, 2, z, 2, pol);
    check(P.first[0] >= 0 && P.first[1] >= 0 && P.active == 2, "two rank-0: idle time, both run");
    std::vector<int32_t> ids(4, 7);
    Slot q[2] = {slot(0), slot(1)};
    q[0].rank = 0;
    q[0].prompt = ids.data();
    q[0].n_prompt = 4;
    q[0].p = 0;
    Plan Q = plan(l, 2, q, 2, pol);
    check(Q.first[0] >= 0 && Q.n[0] == 4, "a rank-0's prompt read is not paused (admission gated it)");
}

void cells() {
    const Limits l = limits();
    check(cells_ahead(l, 1) == 7, "alone: a five-row copy, then two drafts");
    check(cells_ahead(l, 2) == 4, "two chats: two rows, then the drafter's chain");
    check(cells_ahead(l, 5) == 2, "no drafts: the token and the next");
}

void keeps() {
    const int32_t pick[4] = {5, 6, 7, 8}, tok[4] = {1, 5, 6, 9}, off[2] = {1, 6};
    const bool no[4] = {}, e1[4] = {false, true, false, false};
    check(accepted(4, pick, tok, no, false, 10, 100, 50, 1000) == 3, "two drafts picked, the third not");
    check(accepted(1, pick, tok, no, false, 10, 100, 50, 1000) == 1, "no draft row");
    check(accepted(2, pick, off, no, false, 10, 100, 50, 1000) == 1, "a rejected draft");
    check(accepted(4, pick, tok, e1, false, 10, 100, 50, 1000) == 2, "an end-of-turn pick ends it");
    check(accepted(4, pick, tok, no, true, 10, 100, 50, 1000) == 1, "a stopped slot");
    check(accepted(4, pick, tok, no, false, 98, 100, 50, 1000) == 2, "the tokens left");
    check(accepted(4, pick, tok, no, false, 10, 100, 997, 1000) == 2, "the context's end");
}
}  // namespace

int main() {
    widths();
    ends();
    prompt_rows();
    copies();
    lookup_alone_window();
    state_across_chats();
    rank_share();
    rank0_idle();
    cells();
    keeps();
    std::printf("window_plan_test: %s\n", fails == 0 ? "all passed" : "FAILED");
    return fails == 0 ? 0 : 1;
}
