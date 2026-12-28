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

// Two plans the same window: the rows and every member's share, row for row.
bool same_plan(const Plan& a, const Plan& b, int count) {
    if (a.S != b.S || a.active != b.active || a.drafts != b.drafts) return false;
    for (int t = 0; t < a.S; ++t)
        if (a.rows[t] != b.rows[t] || a.tok[t] != b.tok[t] || a.pos[t] != b.pos[t]) return false;
    for (int t = 0; t < count; ++t)
        if (a.first[t] != b.first[t] || a.n[t] != b.n[t] || a.copy[t] != b.copy[t]) return false;
    return true;
}

// rank-share-141 step 3 (SCHED-6's step-level share, the SAGUARO_RANK_SHARE switch): the draft depth follows the
// rank weight - with the switch on and the ranks differing, the higher rank's shared cap stretches into the
// window's slack while the lower ranks keep today's width; off, or every rank equal, the steps are today's, row
// for row (the neutrality the plan names, at the default rank and at a non-default one alike).
void rank_share_lever() {
    const DraftPolicy pol(5);
    Limits l = limits();   // mtp_alone 2, mtp_shared 1, rows 8
    Slot m[3] = {slot(0), slot(1), slot(2)};
    m[0].rank = 8;   // the voice request; the two agents at the default 5
    Limits on = l;
    on.rank_share = 1;
    Plan P = plan(on, 3, m, 3, pol);
    Plan Q = plan(l, 3, m, 3, pol);   // (the switch off: today's steps, mixed ranks and all)
    check(Q.n[0] == 2 && Q.n[1] == 2 && Q.n[2] == 2 && Q.S == 6 && valid(Q),
          "the switch off: the equal widths and the split today gives, mixed ranks and all");
    check(P.n[0] == 3 && P.n[1] == 2 && P.n[2] == 2 && P.S == 7 && valid(P),
          "the switch on: the higher rank drafts deeper into the slack, the agents keep today's width");
    check(P.tok[1] == 20 && P.tok[3] == 11 && P.tok[5] == 12 && P.pos[0] == 100 && P.pos[6] == 301,
          "the stretched window's rows are the slots' own");
    // the stretch stops at the alone width: with mtp_alone 1 there is no wider drafting to stretch into
    Limits tight = l;
    tight.mtp_alone = 1;
    tight.rank_share = 1;
    check(same_plan(plan(tight, 3, m, 3, pol), plan(l, 3, m, 3, pol), 3),
          "the stretch never passes the alone width: today's steps");
    // every rank equal - at the default and at a non-default rank: the steps are today's, with the switch on
    Slot e[3] = {slot(0), slot(1), slot(2)};
    check(same_plan(plan(on, 3, e, 3, pol), Q, 3), "all rank 5, switch on: today's steps row for row");
    for (Slot& s : e) s.rank = 8;
    check(same_plan(plan(on, 3, e, 3, pol), Q, 3), "all rank 8, switch on: today's steps row for row");
    // the rows-short case keeps the weighted split on top of the stretch (the scarce rows still split by weight)
    Limits short_rows = l;
    short_rows.mtp_shared = 3;
    short_rows.rank_share = 1;
    Slot r[3] = {slot(0), slot(1), slot(2)};
    r[0].rank = 9;
    r[1].rank = 5;
    r[2].rank = 1;
    Plan R = plan(short_rows, 3, r, 3, pol);
    check(R.n[0] >= 4 && R.S == 8 && valid(R), "rows short with the switch on: the higher rank's drafts win, the "
          "window still fills");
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

// rank-share-141 step 4: a slot is never starved - every running answer moves at least every kStarveEvery steps.
// The guard reads the member's since_row (the caller's bookkeeping: the windows the group took without its row).
// The pause arm: a paused rank-0 member at the gap takes its row - it goes on, slower (one window in eight),
// never frozen; off, the pause stands unbounded, as today.  The placement arm: with more members than the window
// holds, the ones longest without a row go in first, and every member moves inside the guard.
void starvation_guard() {
    const DraftPolicy pol(5);
    Limits l = limits();
    l.rank_share = 1;
    // the pause arm
    Slot m[2] = {slot(0), slot(1)};
    m[0].rank = 0;
    m[1].rank = 5;
    for (int64_t gap = 0; gap < kStarveEvery; ++gap) {
        m[0].since_row = gap;
        check(plan(l, 2, m, 2, pol).first[0] == -1, "a rank-0 paused beside a rank 5: held under the guard");
    }
    m[0].since_row = kStarveEvery;
    Plan P = plan(l, 2, m, 2, pol);
    check(P.first[0] >= 0 && P.n[0] >= 1 && valid(P), "at the guard the paused one takes its row: it moves");
    Limits off = l;
    off.rank_share = 0;
    m[0].since_row = 1000;
    check(plan(off, 2, m, 2, pol).first[0] == -1, "the switch off: the pause stands unbounded, as today");
    // the placement arm: 16 members against the window's 8 rows - the longest without a row go in first
    Slot many[16];
    for (int b = 0; b < 16; ++b) many[b] = slot(b);
    int64_t gap[16] = {};
    for (int round = 0; round < 24; ++round) {
        for (int b = 0; b < 16; ++b) many[b].since_row = gap[b];
        Plan W = plan(l, 16, many, 16, pol);
        check(W.S <= 8 && valid(W), "the window holds its rows");
        bool placed[16] = {};
        for (int t = 0; t < W.S; ++t) placed[W.rows[t]] = true;   // (the rows name the slots)
        for (int b = 0; b < 16; ++b) {
            if (placed[b]) {
                check(gap[b] < kStarveEvery, "a member that moved resets its gap");
                gap[b] = 0;
            } else {
                ++gap[b];
                check(gap[b] <= kStarveEvery, "no member sits out past the guard");
            }
        }
    }
    // ... and off, the truncation is today's: the first members in the input's order, the rest never placed
    int64_t ogap[16] = {};
    for (int round = 0; round < 8; ++round) {
        for (int b = 0; b < 16; ++b) many[b].since_row = ogap[b];
        Plan W = plan(off, 16, many, 16, pol);
        bool placed[16] = {};
        for (int t = 0; t < W.S; ++t) placed[W.rows[t]] = true;
        for (int b = 0; b < 16; ++b) {
            if (placed[b]) ogap[b] = 0;
            else ++ogap[b];
        }
    }
    bool all_first = true;
    for (int b = 0; b < 16; ++b) all_first = all_first && (b < 8 ? ogap[b] == 0 : ogap[b] == 8);
    check(all_first, "the switch off: the input's first members every window, the rest never placed (today's "
                     "truncation - the engine's pump never passes more members than the window holds)");
}

// rank-share-141 step 5, the plan's scenarios on a fake step: one chat alone keeps full speed whatever its rank
// (the stretch needs contention - alone, the cap is already the alone width and one member's mean is its own
// weight), and a high answer that ends leaves the equal-rank answers planning as today.
void lone_and_ending() {
    const DraftPolicy pol(5);
    Limits l = limits();
    l.rank_share = 1;
    Slot s = slot(0);
    Plan ref = plan(l, 1, &s, 1, pol);   // (the lone rank-5 chat: mtp_alone's drafts)
    check(ref.n[0] == 3 && ref.S == 3, "the lone chat at full width");
    for (int rank : {0, 2, 8, 9}) {
        Slot q = slot(0);
        q.rank = rank;
        check(same_plan(plan(l, 1, &q, 1, pol), ref, 1), "a lone chat keeps full speed whatever its rank");
    }
    // a high answer that ends: the two agents at the default plan as today (equal widths, the round-robin)
    Slot m[3] = {slot(0), slot(1), slot(2)};
    m[0].rank = 8;
    Plan before = plan(l, 3, m, 3, pol);
    check(before.n[0] == 3 && before.S == 7, "1 high + 2 normal: the high's window is the stretched one");
    m[0].active = false;
    Plan after = plan(l, 2, m + 1, 2, pol);
    check(after.n[0] == 2 && after.n[1] == 2 && after.S == 4 && valid(after),
          "the high answer ends: the equal-rank answers keep today's widths");
    Slot eq[2] = {slot(1), slot(2)};
    check(same_plan(after, plan(l, 2, eq, 2, pol), 2), "the high answer ends: as the two alone would plan");
}

void cells() {
    const Limits l = limits();
    check(cells_ahead(l, 1) == 7, "alone: a five-row copy, then two drafts");
    check(cells_ahead(l, 2) == 4, "two chats: two rows, then the drafter's chain");
    check(cells_ahead(l, 5) == 2, "no drafts: the token and the next");
}

// fix-host-grow-need (ref/paul-0421.log): the pump's need must reach the end cell a launch may ask for.
// verify.cpp's host_grow_rows asks launch_end_cell(pos, max_t) of EVERY row of the window; the base sized
// the need from cells_ahead - the drafts a window carries - smaller than the ask for every window the
// planner fills.  At a page edge under the host reserve the slot then looked "backed", the window launched,
// and the refused ask ended the engine (ERR: the host copy is not backed).  The need is sized from the
// launch's end now (launch_end_cell over the slot's last possible row, capped at the context): for every
// window shape it reaches past every row's ask, so a short copy grows / gives way / the slot waits.
void launch_end() {
    const DraftPolicy pol(5);
    // every window shape: the row ceiling, the drafts alone/beside, the copy drafts, how many decode, and
    // the verifier's widest window (the batch's max_t, 2..8).  Member 0 reads a prompt (the lane's rows),
    // the rest decode with as many drafts as they can carry and a text that proposes.
    std::vector<int32_t> ids(40);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = 100 + (int32_t) i;
    std::vector<int32_t> rep = repeating();
    int32_t dr[8][7] = {};
    for (int b = 0; b < 8; ++b)
        for (int j = 0; j < 7; ++j) dr[b][j] = j == 0 ? 7 : 20 + 10 * b + j;   // the first agrees with the copy's
    for (int rows = 2; rows <= 8; ++rows)
        for (int alone = 0; alone <= 7; ++alone)
            for (int shared = 0; shared <= 7; ++shared)
                for (int copy = 0; copy <= 7; ++copy)
                    for (int active = 1; active <= 8; ++active)
                        for (int max_t = 2; max_t <= 8; ++max_t) {
                            Limits l;
                            l.rows = rows;
                            l.max_context = 100000;
                            l.mtp_alone = alone;
                            l.mtp_shared = shared;
                            l.mtp_active_max = 8;
                            l.copy_drafts = copy;
                            l.copy_active_max = 8;
                            Slot m[8];
                            SlotText text;
                            text.follow(rep, 6, 1);
                            for (int i = 0; i < active; ++i) {
                                m[i] = slot(i);
                                m[i].p = 1000 * (i + 1);
                                m[i].left = 50;
                                m[i].draft = dr[i];
                                m[i].n_draft = 7;
                                m[i].n_sure = 7;
                                if (i == 0) {
                                    m[i].prompt = ids.data();   // the lane: a prompt still to feed
                                    m[i].n_prompt = 40;
                                    m[i].p = 0;
                                } else {
                                    m[i].text = &text.drafter();   // the copy drafts propose from it
                                    m[i].x = 6;
                                }
                            }
                            Plan P = plan(l, active, m, active, pol);
                            check(valid(P), "the planned window is a window");
                            for (int t = 0; t < P.S; ++t) {
                                const int a = P.rows[t];
                                // the engine's need for the row's slot: its last possible row + the ask
                                const int64_t need = slot_need(m[a].p, l.rows, max_t, 0, l.max_context);
                                char msg[160];
                                std::snprintf(msg, sizeof msg,
                                              "the need reaches the launch's ask (rows %d, alone %d, shared %d, copy "
                                              "%d, active %d, max_t %d: row %d at %lld of slot %d)",
                                              rows, alone, shared, copy, active, max_t, t, (long long) P.pos[t], a);
                                check(launch_end_cell(P.pos[t], max_t) <= need, msg);
                            }
                        }
    // ref/paul-0421.log's own shape, to the cell: the host copy backs 131072 (a page edge) and the reserve
    // refuses every new page.  The slot at 131063, its window the token and one draft (the row at 131064),
    // the verifier at its widest (max_t 8): the ask is 131064 + 8 + 1 = 131073 - one past the edge.  The
    // base's need (p + cells_ahead = 131063 + 3 = 131066) sat under the edge: the slot looked "backed",
    // the window launched into the refusal and the engine ended (ERR).  The fixed need
    // (p + rows - 1 + max_t + 1 = 131079, capped at the context) reaches past the edge: the backed check
    // fails, the grow is refused under the reserve, and the slot waits (BWAIT memory) - the engine goes on.
    {
        Limits l;
        l.rows = 8;
        l.max_context = 262144;
        l.mtp_alone = 1;
        l.mtp_shared = 1;
        l.mtp_active_max = 4;
        l.copy_drafts = 0;
        l.copy_active_max = 1;
        Slot s = slot(0);
        s.p = 131063;
        s.left = 50;
        s.draft = dr[0];
        s.n_draft = 1;
        s.n_sure = 1;
        const Plan P = plan(l, 1, &s, 1, pol);
        check(P.S == 2 && P.pos[1] == 131064, "the window: the token and one draft, the row at 131064");
        const int64_t backed = 131072;   // the page edge the copy stands at
        const int64_t ask = launch_end_cell(P.pos[1], 8);
        check(ask == 131073 && ask > backed, "the launch's ask is one past the backed edge (the log's ERR cell)");
        check(s.p + cells_ahead(l, 1) <= backed, "the base's need sat under the edge: the slot looked backed (the bug)");
        const int64_t need = slot_need(s.p, l.rows, 8, 0, l.max_context);
        check(need >= ask && need > backed,
              "the fixed need reaches the ask: at the edge the backed check fails - grow, give way or wait, never launch");
    }
}

// The drafter's round after the window (mtp.cpp's stage_round / chain_launch) asks one cell more than the verifier does
// from the same row: the need covers it for every width, wherever the window's kept rows end.
void drafter_need() {
    for (int rows = 1; rows <= 8; ++rows)
        for (int vt = 2; vt <= 8; ++vt)
            for (int dt = 2; dt <= 8; ++dt)
                for (int kept = 0; kept < rows; ++kept) {
                    const int64_t p = 130000, need = slot_need(p, rows, vt, dt, 262144);
                    check(launch_end_cell(p + kept, vt) <= need, "the need reaches the verifier's ask");
                    check(drafter_end_cell(p + kept, dt) <= need, "the need reaches the drafter's ask");
                }
    // --spec 8 at the page edge: the verifier's ask alone stops at 131072, the drafter's is one past it
    check(slot_need(131056, 8, 8, 0, 262144) == 131072 && slot_need(131056, 8, 8, 8, 262144) == 131073,
          "the drafter's ask is the cell past the edge");
    check(slot_need(262140, 8, 8, 8, 262144) == 262144, "the last cells: the need stops at the context");
}

// qfn-ask-cap-142 (B6, B7): cap_host_grow_ask - the one pure cap both host-grow asks use
// (verify.cpp's host_grow_rows / host_grow_solo and mtp.cpp's host_backed_grow), at the state's own
// max_cells.  At the limit, just below it, far below it, and two chats with different limits: without
// the cap every "past the limit" check below fails (the ask goes on as computed).
void cap_host_grow_ask_test() {
    const int64_t big = 262144, little = 32768;
    const int max_t = 8;
    // at the limit: an ask of exactly max_cells is untouched; one past it (pos0 + T + 1 at the last cell)
    // and a whole window past it (launch_end_cell at the last cell) stop at the limit.
    check(cap_host_grow_ask(big, big) == big, "cap: an ask of exactly the limit is unchanged");
    check(cap_host_grow_ask(big + 1, big) == big, "cap: max+1 stops at the limit");
    check(cap_host_grow_ask(launch_end_cell(big - 1, max_t), big) == big,
          "cap: a launch ask from the last cell stops at the limit");
    check(cap_host_grow_ask(drafter_end_cell(big - 1, max_t), big) == big,
          "cap: a drafter ask from the last cell stops at the limit");
    // just below: a launch ask one cell short of the limit, and one landing exactly on it, are both unchanged.
    check(launch_end_cell(big - 2 - max_t, max_t) == big - 1, "cap: just-below fixture lands one short");
    check(cap_host_grow_ask(big - 1, big) == big - 1, "cap: just below the limit is unchanged");
    check(launch_end_cell(big - 1 - max_t, max_t) == big, "cap: just-below fixture lands on the limit");
    check(cap_host_grow_ask(big, big) == big, "cap: an ask landing on the limit is not lowered");
    // far below: untouched, however far the limit is.
    check(cap_host_grow_ask(100, big) == 100, "cap: far below the limit is unchanged");
    check(cap_host_grow_ask(0, big) == 0, "cap: a zero ask is unchanged");
    // two chats with different limits, the same raw ask: each caps at its own state's bound.
    const int64_t raw = 40000;   // past the small chat's limit, inside the big one's
    check(cap_host_grow_ask(raw, big) == raw, "cap: the same ask is inside the big chat's limit");
    check(cap_host_grow_ask(raw, little) == little, "cap: the same ask stops at the little chat's limit");
    const int64_t pos = 39991;   // launch_end_cell(pos, max_t) == raw
    check(host_grow_end_cell(pos, max_t, big) == raw, "cap: host_grow_end_cell, big chat, unchanged");
    check(host_grow_end_cell(pos, max_t, little) == little, "cap: host_grow_end_cell, little chat, capped");
    // and each chat's own last cell stops at its own limit, not the other's.
    check(cap_host_grow_ask(launch_end_cell(little - 1, max_t), little) == little,
          "cap: the small chat's last cell stops at its own limit");
    check(cap_host_grow_ask(launch_end_cell(big - 1, max_t), big) == big,
          "cap: the big chat's last cell stops at its own limit");
}

// host-small-141 point 3: the verifier's host-grow ASK stops at the conversation's own limit, exactly as the
// pump's need does.  drafter_need pins the need side ("the last cells: the need stops at the context"); this
// pins the ask side.  One slot at the last cells of max_context: the uncapped launch_end_cell runs past the
// limit (a row's widest window reaches max_t past it), but the slot is backed only to the capped need, so the
// arena's bound refuses the ask (verify.cpp's qsa_host_grow, "host copy is not backed") and the pump holds the
// slot to its 120 s memory end instead of the verdict's `length` (CTX-2).  cap_host_grow_ask - what
// verify.cpp's host_grow_rows / host_grow_solo and mtp.cpp's host_backed_grow now ask with - caps the ask at
// the limit, inside what the slot is backed for; inside the context the cap never binds, so it never lowers
// a legitimate ask.
void host_grow_ask_at_the_end() {
    const int64_t max_context = 262144;
    const int max_t = 8;
    const int64_t last = max_context - 1;
    // the bug's ask: at the last cell the uncapped launch_end_cell runs past the context ...
    check(launch_end_cell(last, max_t) > max_context, "the uncapped ask at the last cells runs past the context");
    // ... so the capped ask stops at the limit, exactly as the pump's need does (drafter_need's last cell)
    check(host_grow_end_cell(last, max_t, max_context) == max_context, "the capped ask stops at the context's limit");
    check(slot_need(last, 8, max_t, 0, max_context) == max_context, "the pump's need stops at the context too");
    // the cap binds only at the limit: a row inside the context (paul-0421.log's 131064) asks unchanged
    check(host_grow_end_cell(131064, max_t, max_context) == launch_end_cell(131064, max_t),
          "inside the context the ask is unchanged: the cap is not a lowering of a legitimate ask");
    // for every row near the end the capped ask is inside the backed range, and is the raw ask or held at the limit
    for (int64_t pos = max_context - 4 * max_t; pos <= max_context; ++pos) {
        const int64_t raw = launch_end_cell(pos, max_t);
        const int64_t capped = host_grow_end_cell(pos, max_t, max_context);
        check(capped <= max_context, "the capped ask never runs past the conversation's limit");
        check(capped == raw || capped == max_context, "the ask is the raw ask (inside the context) or held at the limit");
    }
}

// slot_yarn goes by what the window writes, not by the wider span its copies must back.
void rope_cells() {
    Limits l;
    l.rows = 8;
    l.max_context = 1048576;
    l.mtp_alone = 2;
    l.mtp_shared = 1;
    l.mtp_active_max = 4;
    l.copy_drafts = 0;
    l.copy_active_max = 1;
    const int64_t threshold = 262144, p = threshold - 6;
    check(rope_need(l, 1, false, p) == p + cells_ahead(l, 1), "a decoding slot: its window's own cells");
    check(rope_need(l, 1, false, p) <= threshold && slot_need(p, l.rows, 8, 8, l.max_context) > threshold,
          "just below the threshold the conversation keeps its plain RoPE, though more cells are backed");
    check(rope_need(l, 1, true, p) == p + 2 + kMaxRows, "a lane slot: its whole window");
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

// a draft round stops once the windows after it have all they can take
static void rounds_end() {
    const auto drafts = [](std::vector<float> p, int after, int most) {   // how many a round makes
        int n = 0;
        while (n < (int) p.size()) {
            ++n;
            if (round_ends(n, after, most, 0.69f, [&](int j) { return p[(size_t) j]; })) break;
        }
        return n;
    };
    const std::vector<float> all(7, 0.9f);
    check(drafts(all, 0, 3) == 7, "off: the round runs on");
    check(drafts(all, 1, 3) == 5, "all clear: the window's three and the two of the one ahead");
    check(drafts({0.5f, 0.9f, 0.9f, 0.9f}, 1, 3) == 2, "the first one misses: it and the next");
    check(drafts({0.9f, 0.5f, 0.3f, 0.9f, 0.9f}, 1, 3) == 3, "the second one misses");
    check(drafts({0.9f, 0.5f, 0.3f, 0.9f, 0.9f}, 2, 3) == 4, "three rows ahead: one more");
    // edges: a negative `after` is off too; the prob accessor is never asked at or past `n`, nor before `after` drafts land
    check(drafts(all, -1, 3) == 7, "negative after: off");
    check(!round_ends(1, 1, 3, 0.69f, [](int) { return 0.0f; }), "one draft: not yet `after` back");
    check(!round_ends(2, 2, 3, 0.69f, [](int) { return 0.0f; }), "n == after: the prob accessor is not asked");
    check(round_ends(3, 2, 3, 0.69f, [](int j) { return j == 0 ? 0.1f : 0.9f; }), "n == after + 1: the first draft is two back");
    check(drafts({0.9f, 0.9f, 0.9f}, 1, 0) == 2, "most 0: the window's none and the two of the one ahead");
    check(drafts({0.69f, 0.69f, 0.69f}, 1, 1) == 3, "at sure: clears (the test is strictly below)");
}

int main() {
    widths();
    rounds_end();
    ends();
    prompt_rows();
    copies();
    lookup_alone_window();
    state_across_chats();
    rank_share();
    rank_share_lever();
    rank0_idle();
    starvation_guard();
    lone_and_ending();
    cells();
    launch_end();
    drafter_need();
    cap_host_grow_ask_test();
    host_grow_ask_at_the_end();
    rope_cells();
    keeps();
    std::printf("window_plan_test: %s\n", fails == 0 ? "all passed" : "FAILED");
    return fails == 0 ? 0 : 1;
}
