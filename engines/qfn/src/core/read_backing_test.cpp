// P124e (round 8, manager card): the staging size and the read's backing order for a prompt read on an ELASTIC
// conversation (include/saguaro_qfn/core/read_backing.hpp): the loan never promises cells past the backed end plus
// one grow-ahead step, and a read's pieces stop at what is backed and staged - never touching a cell whose
// host copy / follow state / RoPE rows are addresses without memory.  Pure arithmetic - no GPU, no allocation.
#include "saguaro_qfn/core/read_backing.hpp"
#include "saguaro_qfn/core/kv_host_growth.hpp"   // grow-524k: the host copy's bounded grow, as the fits back a read

#include <cstdio>
#include <cstdlib>

using namespace strata::core;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
constexpr int64_t FULL = 1048576;   // the card's --max-context
constexpr int64_t N = 546065;       // the card's prompt: the run that SIGSEGVed (scratch/r7-crash-tail.log)
}  // namespace

int main() {
    // ---- the plain grid (Prefill::stage_cells_for's rule, unchanged for a conversation nothing of is elastic)
    check(stage_grid_cells(0, FULL) == 0, "no reach: no staging");
    check(stage_grid_cells(30000, FULL) == 262144, "a 30K read lays out the base");
    check(stage_grid_cells(N, FULL) == 786432, "the card's 546K read: the 786432-cell loan of the crash log");
    check(stage_grid_cells(FULL + 7, FULL) == FULL, "a loan never passes the context");
    check(stage_grid_cells(300000, FULL, false) == 393216, "headroom off: the reach itself, rounded to the grid");

    // ---- the elastic size: a loan never out-promises the backing by more than the one step
    check(stage_cells_elastic(N, -1, FULL) == 786432, "nothing elastic: today's sizing word for word");
    check(stage_cells_elastic(N, FULL, FULL) == 786432, "all backed: today's sizing too");
    check(stage_cells_elastic(N, 546148, FULL) == 786432, "the card's numbers: backed+step rounds to the SAME loan");
    check(stage_cells_elastic(N, 100000, FULL) == 231072, "backed 100000: the loan stops at backed+step, not 786432");
    check(stage_cells_elastic(N, 0, FULL) == kStageBackAhead, "nothing backed: one step of staging, no more");
    check(stage_cells_elastic(N, 32767, FULL) == 163839, "below the grid's base the base does not out-promise either");
    check(stage_cells_elastic(N, 655361, FULL) == 786432, "a state bigger than the reach needs: the reach size rules (grid respected)");
    check(stage_cells_elastic(FULL, 655361, FULL) == 917504, "past the base the cap rides the grid");
    check(stage_cells_elastic(30000, 500000, FULL) == 262144, "a short read keeps its base when the state covers it");
    check(stage_cells_elastic(N, 310000, FULL, false) == 524288, "headroom off: the cap decides alone");
    check(stage_cells_elastic(N, FULL - 1, FULL) == 786432, "one cell short of the context: still the reach's size");
    for (int64_t backed = 0; backed < FULL; backed += 32768) {
        const int64_t loan = stage_cells_elastic(N, backed, FULL);
        check(loan <= 786432 && (loan > backed || loan == 786432) &&
                  (loan == 786432 || loan <= backed + kStageGridStep + kStageBackAhead),
              "the loan covers the backed end, rides at most one step past it, never past the reach's size");
    }
    for (int64_t backed = 0; backed <= FULL; backed += 65536)   // monotonic: a growing state never shrinks a fresh loan
        check(stage_cells_elastic(N, backed, FULL) <= stage_cells_elastic(N, backed + 1, FULL),
              "the elastic loan grows with the backing");

    // ---- the read's pieces: [q, end) stays inside what is backed AND staged
    check(read_piece_end(N, 546148, 786432) == N, "the card's read is ONE piece: backing covers the prompt");
    check(read_piece_end(N, 400000, 786432) == 400000, "a piece stops at the backed end");
    check(read_piece_end(N, 600000, 524288) == 524288, "a piece stops at the staging");
    check(read_piece_end(N, 400000, 786432) == 400000, "nothing runs before the backing grows");
    check(read_piece_end(N, 400001, 786432) == 400001, "one backed cell runs one cell");

    // the grow ahead of the piece: past `ahead`, never past the request's end, always past q
    const int64_t req_end = 546065 + 16 + 64;
    check(read_back_cells(0, 32768, req_end) == 32768, "the first grow backs the ahead-step");
    check(read_back_cells(530000, 32768, req_end) == req_end, "the last grow stops at the request's end");
    check(read_back_cells(100, 0, req_end) == 101, "a grow moves at least one cell");

    // the short simulation of the card's read on a card that backs 131072 cells and lends what that covers:
    // every touched cell is backed when touched, the run ends at the staging with an error - not a fault.
    int64_t backed = 131072;
    const int64_t staged = stage_cells_elastic(N, backed, FULL);
    int64_t q = 0, max_touched = 0, grows = 0;
    bool stuck = false;
    while (q < N && !stuck) {
        int64_t qe = read_piece_end(N, backed, staged);
        if (qe <= q) {
            if (staged <= q) { stuck = true; break; }   // the engine's error path, never an access
            const int64_t want = std::min(staged, std::max(read_back_cells(q, 32768, req_end), q + 1));
            backed = std::max(backed, want);            // (the fits succeed here; the caps below bound them)
            ++grows;
            qe = read_piece_end(N, backed, staged);
            if (qe <= q) { stuck = true; break; }
        }
        check(qe <= backed && qe <= staged, "a piece never reaches past the backed or the staged cells");
        max_touched = qe;
        q = qe;
    }
    check(max_touched == staged, "the short read runs to the staging's end and no further");
    check(stuck && q >= staged, "and ends on the error, not an access past the loan");
    check(grows > 0 && grows < 16, "the read grows the backing in ahead-steps, not per cell");

    // and the healthy card: the whole prompt is one piece with zero grows (the fix changes nothing there)
    q = 0;
    int64_t pieces = 0;
    int64_t healthy_back = 546148;
    while (q < N) { q = read_piece_end(N, healthy_back, 786432); ++pieces; }
    check(pieces == 1 && q == N, "the card's healthy read stays the single run it was");

    // ---- P124q (mangonel, 11-28): a growing agent chat's NEXT turn on a batch slot.  The loan was laid out while the
    // conversation was backed for less (the elastic sizing: backed + one step); the next turn's admission backs the
    // slot for the whole prompt (its fit) and reads past the stale loan.  The coverage decision is asked of the
    // conversation being READ - a loan that no longer covers is laid out again before the read, never refused.
    const int64_t CTX = 786432;                                     // the live card's context
    const int64_t first_loan = stage_cells_elastic(30000, 32768, CTX);
    check(first_loan == 163840, "P124q: the first loan: backed 32768 + the step - the 163840 of the live refusal");
    const int64_t turn_backed = 176128, turn_reach = 165888;        // the next turn, the live numbers
    check(turn_reach <= turn_backed, "P124q: the admission's fit backed the slot past the chunk this read reaches");
    check(stage_loan_covers(first_loan, stage_cells_elastic(turn_reach, 0, CTX), CTX),
          "P124q: the defect's shape: asked of another, idle conversation (backed 0) the stale loan looked covered");
    check(!stage_loan_covers(first_loan, stage_cells_elastic(turn_reach, turn_backed, CTX), CTX),
          "P124q: asked of the conversation being read it is NOT covered: the loan is laid out again, never refused");
    const int64_t regrown = stage_cells_elastic(turn_reach, turn_backed, CTX);
    check(regrown == 262144 && std::min(regrown, turn_backed) >= turn_reach &&
              stage_loan_covers(regrown, stage_cells_elastic(turn_reach, turn_backed, CTX), CTX),
          "P124q: the regrown loan - staging AND backing hold the chunk that reached 165888");
    // the second live refusal (slot 0, 06:35): 196608 held, 202050 reached - a conversation backed for 65536 first
    check(stage_cells_elastic(30000, 65536, CTX) == 196608, "P124q: the second live loan, backed for 65536 cells");
    check(!stage_loan_covers(196608, stage_cells_elastic(202050, 202051, CTX), CTX),
          "P124q: its stale loan does not cover the 202050-cell turn either: it regrows before the read");
    const int64_t regrown2 = stage_cells_elastic(202050, 202051, CTX);
    check(std::min(regrown2, (int64_t) 202051) >= 202050 &&
              stage_loan_covers(regrown2, stage_cells_elastic(202050, 202051, CTX), CTX),
          "P124q: regrown, the staging and the backing hold the chunk to 202050");
    for (int64_t turn = 100000; turn < CTX; turn += 32768) {   // any continued conversation, any turn
        const int64_t bk = turn + 1;                            // the slot backed for its whole prompt by its fit
        const int64_t loan = stage_cells_elastic(turn, bk, CTX);
        check(stage_loan_covers(loan, stage_cells_elastic(turn, bk, CTX), CTX) && std::min(loan, bk) >= turn,
              "P124q: a loan laid out for a backed-ahead read always covers it: prefill never refuses the chunk");
    }

    // ---- P124q defect 2 (mangonel, 11-28): a refusal that still gets through ends THAT request, not the engine
    // (the live engine printed ERR <refusal> and exited 1; the server saw "the engine had stopped").
    check(read_refusal("prefill: the K/V staging and the backed context hold 163840 cells, the chunk reaches "
                       "165888 (its loan was laid out for a shorter read)"),
          "P124q: the live card's refusal line is a refusal");
    check(read_refusal("prefill: the K/V staging ends at cell 196608, the read reaches 202050 (out of memory: the "
                       "slots it can lend stay shorter than the read)"),
          "P124q: the read loop's matching refusal is one too");
    check(read_refusal("the read reaches past the cells this conversation can back (out of memory)"),
          "P124q: and the backing's refusal");
    // ---- S-refusal-words (P124q review LOW 2): the producers (prefill.cpp's staging gate, generate.cpp's read
    // loop) build their refusal messages from the kRefusal* constants read_refusal() matches on.  The test builds
    // the SAME messages from the constants: read_refusal() must match every one, and each must stay the live
    // card's line word for word - a reworded constant trips here instead of silently turning a survivable
    // refusal into ERR + exit.
    const std::string gate_msg = std::string("prefill: ") + std::string(kRefusalStagingHold) + " " +
                                 std::to_string(163840) + " cells, the chunk reaches " + std::to_string(165888) +
                                 " (" + std::string(kRefusalLoanShort) + ")";
    check(read_refusal(gate_msg), "S-refusal-words: prefill's gate message, built from its constants, is a refusal");
    check(gate_msg == "prefill: the K/V staging and the backed context hold 163840 cells, the chunk reaches "
                      "165888 (its loan was laid out for a shorter read)",
          "S-refusal-words: the gate message is the live refusal line word for word");
    const std::string loop_stage_msg = std::string(kRefusalStagingEnds) + " " + std::to_string(196608) +
                                       ", the read reaches " + std::to_string(202050) +
                                       " (out of memory: the slots it can lend stay shorter than the read)";
    check(read_refusal(loop_stage_msg), "S-refusal-words: the read loop's staging message is a refusal");
    check(loop_stage_msg == "the K/V staging ends at cell 196608, the read reaches 202050 (out of memory: the "
                            "slots it can lend stay shorter than the read)",
          "S-refusal-words: the loop's staging message keeps the live words");
    const std::string loop_back_msg = std::string(kRefusalBackLimit) + " (out of memory)";
    check(read_refusal(loop_back_msg), "S-refusal-words: the read loop's backing message is a refusal");
    check(loop_back_msg == "the read reaches past the cells this conversation can back (out of memory)",
          "S-refusal-words: the loop's backing message keeps the live words");
    check(!read_refusal("prefill: the PLE rows' upload failed: out of memory"),
          "P124q: a failed upload is not a refusal: it keeps its old fatal meaning");
    check(!read_refusal("prefill: an illegal memory access was encountered"), "P124q: a device fault is not a refusal");
    const std::string live_err = "prefill: the K/V staging and the backed context hold 196608 cells, the chunk "
                                 "reaches 202050 (its loan was laid out for a shorter read)";
    check(!read_failure_fatal(read_refusal(live_err), false),
          "P124q: a refused read on a healthy card fails its request and the engine goes on (no exit code 1)");
    check(read_failure_fatal(read_refusal(live_err), true),
          "P124q: a poisoned CUDA context still ends the engine, refusal words or not");
    check(read_failure_fatal(false, false), "P124q: a failure that is not a refusal stays fatal");
    check(read_failure_fatal(false, true), "P124q: a device fault ends the engine");

    // ---- P124q step 3 (manager 07:53, the 07:49 hang): the refusal path must leave no device wait pending -
    // the generate.cpp refusal sites drain the pipeline (and sync the stages where the read ran on this
    // thread's streams) EXACTLY where this says true, before the request's error (BRE) goes back: the refused
    // read's earlier chunks stand in flight and a window behind them waits on a doorbell the read never rings
    // (main thread in cuStreamSynchronize, GPU0 at 100 %).  A failure that ends the engine leaves the waits to
    // the server's restart instead of stalling where it stands.
    check(refusal_leaves_no_wait(read_refusal(live_err), false),
          "P124q: a refused read on a healthy card drains before it answers the request (no stall)");
    check(!refusal_leaves_no_wait(read_refusal(live_err), true),
          "P124q: a poisoned context ends the engine: the pending waits go with the restart, no drain");
    check(!refusal_leaves_no_wait(false, false), "P124q: a non-refusal failure keeps ERR + exit: nothing to drain");
    check(!refusal_leaves_no_wait(false, true), "P124q: a device fault ends the engine: nothing to drain");
    check(refusal_leaves_no_wait(true, true) == !read_failure_fatal(true, true) &&
              refusal_leaves_no_wait(false, false) == !read_failure_fatal(false, false) &&
              refusal_leaves_no_wait(false, true) == !read_failure_fatal(false, true),
          "P124q: the drain is owed exactly where the fate table does not end the engine");
    // the failed LEND is the refusal of the reads that needed the loan (generate.cpp's two lend sites): the
    // pair with refusal=true - a loan that could not be laid out fails those requests (BRE), the engine stays.
    check(!read_failure_fatal(true, false), "P124q: a lend that cannot lay the loan out fails its reads on a healthy card");
    check(read_failure_fatal(true, true), "P124q: a poisoned context ends the engine from the lend site too");

    // ---- P124q (review finding 4): the run's ONE loan is sized from the held read with the largest NEED.  The
    // review's counterexample at the live context: slot A grown ahead by its previous turn (n 65000, backed
    // 70000) needs 201072; slot B freshly backed and reaching FURTHER (n 65537, backed 65538) needs only
    // 196610 - sizing from the furthest prompt (the old run_far) lays out B's 196610 and A's gate fails every
    // run until B ends; sizing from the largest need covers both.
    const int64_t needA = stage_cells_elastic(65000, 70000, CTX), needB = stage_cells_elastic(65537, 65538, CTX);
    check(needA == 201072 && needB == 196610 && needA > needB,
          "P124q: the review's numbers: the grown-ahead slot needs MORE than the furthest, freshly-backed one");
    check(run_far_read({needA, needB}) == 0, "P124q: run_far_read picks the largest need, not the first or the largest n");
    check(run_far_read({needB, needA}) == 1 && run_far_read({needA}) == 0 && run_far_read({needA, needA}) == 0,
          "P124q: the pick is by need wherever it sits (single read, and ties keep the first)");
    const int64_t loan_for_B = stage_cells_elastic(65537, 65538, CTX);   // the old sizing (the furthest read's session)
    check(!stage_loan_covers(loan_for_B, needA, CTX),
          "P124q: the old furthest-read loan does NOT cover the hungrier read: its gate fails every run");
    const int64_t loan_for_A = stage_cells_elastic(65537, 70000, CTX);   // the new sizing: A's state, the run's reach
    check(stage_loan_covers(loan_for_A, needA, CTX) && stage_loan_covers(loan_for_A, needB, CTX) && loan_for_A == needA,
          "P124q: sized from the largest need the one loan covers every held read's gate - nobody starves");

    // ---- grow-524k (v1.4.0-beta.15 on mortar, 1M context, int8 K/V, the 256 MiB pin step): the needle turn's
    // read was refused with "the K/V staging and the backed context hold 524288 cells, the chunk reaches 540672".
    // The admission's fit backs the whole prompt with qsa_host_grow and the loan is laid out from that backing;
    // the bounded grow (hang-2111 follow-up 2) answered true after ONE step.  Qwen4-35B-A3B's host copy of one
    // state: 2 K/V heads x 256 x int8 K and V + their 64-group scales = 1056 bytes a cell, 4224 a 4-cell page.
    {
        constexpr int64_t PG = 4, UNIT_P = 32768 / PG, MAX_P = FULL / PG;
        constexpr int64_t STEP_P = (int64_t) ((256ull << 20) / 4224ull);   // host_pin_step_pages at the default
        const int64_t backed0 = 294912;                                    // the slot's backing before the turn
        const int64_t chunk_end = 524288 + 16384;                          // the refused chunk's reach
        const int64_t need = chunk_end + 1;                                // the read's fit asks past it
        const int64_t need_p = kv_host_pages_for(need, PG);
        // the beta.15 path: one bounded step, a true grow, backed short of the read
        const int64_t one = kv_host_bounded_grow_pages(backed0 / PG, need_p, MAX_P, UNIT_P, STEP_P) * PG;
        const int64_t lim_one = std::min(stage_cells_elastic(need, one, FULL), one);
        check(one == 524288 && lim_one == 524288 && chunk_end > lim_one,
              "grow-524k: one bounded step stops at 524288 and prefill's gate refuses the chunk to 540672 (mortar)");
        // the fix: qsa_host_grow repeats its bounded steps until the ask is covered
        int64_t calls = 0;
        const int64_t cov = kv_host_covering_grow_pages(backed0 / PG, need_p, MAX_P, UNIT_P, STEP_P, &calls) * PG;
        const int64_t loan = stage_cells_elastic(need, cov, FULL);
        check(cov >= need && calls == 2, "grow-524k: the covering grow backs the read in two bounded steps");
        check(std::min(loan, cov) >= chunk_end && stage_loan_covers(loan, stage_cells_elastic(need, cov, FULL), FULL),
              "grow-524k: the loan laid out from that backing holds the chunk to 540672 - prefill's gate passes");
        // every step stays bounded: at most one step's worth of NEW pages past a whole unit
        for (int64_t b = backed0 / PG; !kv_host_grow_covers(b, need_p, MAX_P);) {
            const int64_t t = kv_host_bounded_grow_pages(b, need_p, MAX_P, UNIT_P, STEP_P);
            check(t > b && t - b <= std::max(STEP_P, UNIT_P), "grow-524k: each covering step is one bounded pin");
            b = t;
        }
        // a fresh slot (one start step) asked for the whole 1M context: many steps, every cell backed
        const int64_t full = kv_host_covering_grow_pages(UNIT_P, MAX_P, MAX_P, UNIT_P, STEP_P, &calls) * PG;
        check(full == FULL && calls > 1, "grow-524k: a 1M ask from the start step is backed whole, in bounded steps");
        check(std::min(stage_cells_elastic(FULL, full, FULL), full) == FULL, "grow-524k: and its loan reaches the end");
        // the capacity-step boundary itself: backed at 524288 exactly, a 16K chunk past it
        const int64_t at = kv_host_covering_grow_pages(524288 / PG, need_p, MAX_P, UNIT_P, STEP_P, &calls) * PG;
        check(at >= need && calls == 1, "grow-524k: from 524288 one step covers the 16K chunk past the boundary");
        // unbounded (SAGUARO_KV_HOST_PIN_STEP_MIB=0) and already-covered asks: the old single answer
        check(kv_host_covering_grow_pages(backed0 / PG, need_p, MAX_P, UNIT_P, 0, &calls) ==
                  kv_host_grow_pages(backed0 / PG, need_p, MAX_P, UNIT_P) && calls == 1,
              "grow-524k: unbounded, one call - kv_host_grow_pages's answer");
        check(kv_host_covering_grow_pages(MAX_P, need_p, MAX_P, UNIT_P, STEP_P, &calls) == MAX_P && calls == 0,
              "grow-524k: a covered ask takes no step");
    }

    std::printf("read_backing_test: %d checks OK\n", checks);
    return 0;
}
