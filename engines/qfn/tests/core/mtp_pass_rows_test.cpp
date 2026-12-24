// tests/core/mtp_pass_rows_test.cpp - the host-side rules of SAGUARO_MTP_DRAFT_PASSES' row packing
// (saguaro_qfn/core/mtp_pass.hpp): a slot's chain bound, the round's uniform draft count, the pass rows' cells,
// their step and rope records, and the round's gates.  CPU only, no GPU and no CUDA toolkit: the rules are
// the per-slot path's own arithmetic (MtpDrafter::stage_round's max_steps and put(), coupled_draft.hpp's
// coupled_draft_cell), checked here against the formulas they mirror so the passes cannot drift from the
// slot-by-slot drafts they must reproduce.
#include "saguaro_qfn/core/mtp_pass.hpp"

#include "saguaro_qfn/core/coupled_draft.hpp"

#include <cstdio>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++fails;
}
}  // namespace

int main() {
    using namespace strata::core;

    // ---- a slot's chain bound (stage_round: min(max_t - 1, max_drafts, max_cells - (p + a)), never below 0)
    check(mtp_pass_slot_steps(8, 7, 32768, 100) == 7, "room to spare: the window's width less one");
    check(mtp_pass_slot_steps(8, 3, 32768, 100) == 3, "the setup's cap binds");
    check(mtp_pass_slot_steps(8, 7, 32768, 32766) == 2, "the K/V's end binds (32768 - 32766)");
    check(mtp_pass_slot_steps(8, 7, 32768, 32767) == 1, "one cell left: one draft");
    check(mtp_pass_slot_steps(8, 7, 32768, 32768) == 0, "no cell left: none");
    check(mtp_pass_slot_steps(8, 7, 32768, 33000) == 0, "past the end: none, not negative");
    check(mtp_pass_slot_steps(1, 7, 32768, 0) == 0, "a one-token window drafts nothing");

    // ---- the round's uniform draft count
    {
        const int b[4] = {3, 3, 3, 3};
        check(mtp_pass_drafts(b, 4, 3) == 3, "four slots, all bound 3, cap 3: three drafts");
        check(mtp_pass_drafts(b, 4, 2) == 2, "the launch's cap binds every slot alike");
        check(mtp_pass_drafts(b, 4, 7) == 3, "a cap past the bounds binds nothing");
    }
    {
        const int b[4] = {3, 3, 2, 3};
        check(mtp_pass_drafts(b, 4, 3) == -1, "one slot's bound differs: slot by slot");
        check(mtp_pass_drafts(b, 4, 2) == 2, "the cap levels the differing bounds: two drafts");
    }
    {
        const int b[1] = {3};
        check(mtp_pass_drafts(b, 1, 3) == -1, "one participant: it drafts alone");
        check(mtp_pass_drafts(b, 0, 3) == -1, "nobody drafts");
    }
    {
        const int b[2] = {0, 0};
        check(mtp_pass_drafts(b, 2, 3) == -1, "nothing to draft: slot by slot (no passes at all)");
        const int c[2] = {1, 1};
        check(mtp_pass_drafts(c, 2, 1) == 1, "one draft each: the first draft's pass alone");
    }
    {
        const int b[8] = {5, 5, 5, 5, 5, 5, 5, 5};
        check(mtp_pass_drafts(b, 8, 4) == 4, "eight slots: the cap binds");
        check(mtp_pass_no(8, 8, mtp_pass_drafts(b, 8, 4)) == kMtpPassYes, "eight rows: the attention's most");
    }

    // ---- the pass rows' cells: the per-slot step graphs' own (coupled_draft_cell's p + a + j)
    for (int64_t p : {int64_t{0}, int64_t{17}, int64_t{32700}})
        for (int64_t a : {int64_t{0}, int64_t{1}, int64_t{7}})
            for (int j = 0; j <= 6; ++j)
                check(mtp_pass_cell(p, a, j) == coupled_draft_cell(p, a, j), "the cell is the step graphs' cell");

    // ---- the step record (stage_round's put(): cell, cell + 1, (cell + 1) / 4, cell + 1)
    {
        int32_t rec[4];
        mtp_pass_step_record(100, rec);
        check(rec[0] == 100 && rec[1] == 101 && rec[2] == 25 && rec[3] == 101, "the record of cell 100");
        mtp_pass_step_record(0, rec);
        check(rec[0] == 0 && rec[1] == 1 && rec[2] == 0 && rec[3] == 1, "the record of cell 0");
        mtp_pass_step_record(3, rec);
        check(rec[2] == 1, "the quarter divides after the increment (cell + 1) / 4");
        mtp_pass_step_record(7, rec);
        check(rec[2] == 2, "cell 7's record: (7 + 1) / 4 = 2");
    }

    // ---- the rope positions (stage_round's put(): the resolved cell on every head, the session's offset on it)
    {
        int32_t pos[4];
        mtp_pass_pos_row(4096, 0, pos, 4);
        check(pos[0] == 4096 && pos[1] == 4096 && pos[2] == 4096 && pos[3] == 4096, "no offset: the cell on every head");
        mtp_pass_pos_row(4096, -256, pos, 4);
        check(pos[0] == 3840 && pos[3] == 3840, "a yarn offset on every head");
        mtp_pass_pos_row(-1, 5, pos, 1);
        check(pos[0] == 4, "a negative resolved cell still takes the offset");
    }

    // ---- the round's gates
    check(mtp_pass_no(0, 8, 3) == kMtpPassTooFew, "nobody: no passes");
    check(mtp_pass_no(1, 8, 3) == kMtpPassTooFew, "one slot drafts alone on its own graphs");
    check(mtp_pass_no(2, 8, 1) == kMtpPassYes, "two slots, one draft: the first draft's pass");
    check(mtp_pass_no(9, 8, 3) == kMtpPassTooMany, "nine rows: past the attention's per-launch rows");
    check(mtp_pass_no(4, 8, -1) == kMtpPassBounds, "bounds that differ: slot by slot");
    check(mtp_pass_no(4, 8, 0) == kMtpPassBounds, "nothing to draft: slot by slot");
    check(mtp_pass_no(8, 8, 3) == kMtpPassYes, "eight slots, three drafts: passes");

    // ---- the gather gate (mtp_pass_gather): the switch, the runner's setup and a round in flight.  The
    // decision the multi-card fix turns on: the runner is set up on the shared weights' card (a layer split's
    // last stage), and a setup that failed there leaves every round slot by slot - the server still starts.
    check(mtp_pass_gather(true, true, false), "the switch on, the runner set up, no round in flight: gather");
    check(!mtp_pass_gather(false, true, false), "the switch off: the runner is never touched, slot by slot");
    check(!mtp_pass_gather(true, false, false), "a failed setup fell back: slot by slot, the start goes on");
    check(!mtp_pass_gather(true, true, true), "another group's round in flight: this window goes slot by slot");
    check(!mtp_pass_gather(false, false, true), "switch off and a round somehow in flight: still slot by slot");

    if (fails != 0) {
        std::fprintf(stderr, "mtp_pass_rows_test: %d failure(s)\n", fails);
        return 1;
    }
    std::printf("mtp_pass_rows_test: ok\n");
    return 0;
}