// saguaro_qfn/core/read_backing.hpp - P124e (round 8, manager card): the pure arithmetic of what a PROMPT READ may
// touch on an ELASTIC conversation, where its staging loan stops, and how far the backing must run ahead of
// the chunk the read is about to touch.  A read indexes the host copy, the device follow state and the RoPE
// rows by CELL; those arrays hold addresses for the whole context but physical memory only for their backed
// prefix, so a loan sized from the whole context (or from a reach headroom) that lays staging out past the
// backed end invites an access past a mapped page - which is not a refusal, it is a SIGSEGV.  Everything here
// is a function of its arguments; the engine (prefill.cpp's guard, generate.cpp's read loop) asks these
// questions, and src/core/read_backing_test.cpp checks the answers.  The crash this header exists for: a
// 546,065-cell prompt on a conversation backed for 546,148 cells got a 786,432-cell staging loan.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace strata::core {

/// The staging loan's grid (Prefill::stage_cells_for's rule): up to `kStageGridBase` cells the loan is that
/// size; past it the read's reach (+ the quarter's re-lend headroom when `headroom`) rounded up to
/// `kStageGridStep`, capped by the context `full`.
inline constexpr int64_t kStageGridBase = 262144, kStageGridStep = 131072;
/// P124e round 8: how far past the BACKED end a loan may still be laid out - one growth step, the ahead-step
/// the read's per-chunk grow backs the conversation with before the piece that touches the cells.
inline constexpr int64_t kStageBackAhead = 131072;

/// The cells a loan for a read reaching `reach` cells lays out (0: `reach` <= 0 - no staging).
inline int64_t stage_grid_cells(int64_t reach, int64_t full, bool headroom = true) {
    if (reach <= 0 || full <= 0) return 0;
    const int64_t want = headroom ? std::min(full, reach + std::max<int64_t>(65536, reach / 4)) : reach;
    return want <= kStageGridBase ? std::min(full, kStageGridBase)
                                  : std::min(full, (want + kStageGridStep - 1) / kStageGridStep * kStageGridStep);
}

/// P124e round 8: the same on an ELASTIC conversation - a loan never promises cells the state is not backed
/// for.  `backed` < 0 or >= `full`: nothing elastic or all backed: the plain sizing.  Else the loan stops at
/// the backed end plus one step, on the same grid (so a conversation one cell past a step keeps its loan);
/// below the grid's base the base does not out-promise the backing either.
inline int64_t stage_cells_elastic(int64_t reach, int64_t backed, int64_t full, bool headroom = true) {
    const int64_t want = stage_grid_cells(reach, full, headroom);
    if (want == 0 || backed < 0 || backed >= full) return want;
    const int64_t past = backed + kStageBackAhead;
    const int64_t cap = past <= kStageGridBase ? std::min(kStageGridBase, past)
                                               : (past + kStageGridStep - 1) / kStageGridStep * kStageGridStep;
    return std::min(want, std::min(full, cap));
}

/// Where the read's next run may end: at most `r`, never past what is backed (`backed`) nor past what the
/// staging holds (`staged`, the whole context when there is none).  <= `q`: nothing can run until the
/// backing or the loan grows.  Never touches a cell outside [q, end).
inline int64_t read_piece_end(int64_t r, int64_t backed, int64_t staged) {
    return std::min(r, std::min(backed, staged));
}

/// P124q (mangonel, 11-28): does a loan that laid out `have` cells still cover a read that needs `need`
/// cells (`need` from stage_cells_elastic of the session the read ACTUALLY runs on - sizing it from another
/// conversation's backing is how a growing agent chat's next turn ran past a stale loan and prefill refused
/// it)?  `have` <= 0: nothing is staged, the read indexes the session itself: covered.  `need` 0 (reach off /
/// no elastic sizing): only a whole-context loan (`full`) covers.  A loan that no longer covers is LAID OUT
/// AGAIN before the read - the staging never refuses the chunk about to run.
inline bool stage_loan_covers(int64_t have, int64_t need, int64_t full) {
    if (have <= 0) return true;
    return have >= (need > 0 ? need : full);
}

/// The cells to back before the piece at `q` (the fits then give the card / RAM the room the same way the
/// request-start fit does): `ahead` cells past `q`, never past the request's own end.
inline int64_t read_back_cells(int64_t q, int64_t ahead, int64_t request_end) {
    return std::min(request_end, q + std::max<int64_t>(1, ahead));
}

/// S-refusal-words (P124q review, LOW 2): the fixed parts of the refusal texts, named here because
/// read_refusal() decides on exactly these substrings and the producers (prefill.cpp's staging gate,
/// generate.cpp's read loop) build their messages FROM them - a reworded message can no longer silently
/// turn a survivable refusal into ERR + exit (read_backing_test.cpp pins every producer's text).
inline constexpr std::string_view kRefusalStagingHold = "the K/V staging and the backed context hold";
inline constexpr std::string_view kRefusalLoanShort = "its loan was laid out for a shorter read";
inline constexpr std::string_view kRefusalStagingEnds = "the K/V staging ends at cell";
inline constexpr std::string_view kRefusalBackLimit = "the read reaches past the cells this conversation can back";

/// P124q (mangonel, 11-28): was this read REFUSED by a coverage gate - the K/V staging or the backed context
/// stopping short of the chunk (prefill's segment check and the read loop's matching checks)?  A refusal is the
/// engine saying "not this read": THAT request ends with this error; the engine itself is well.  Anything else
/// (a failed upload, a device fault) keeps its old meaning of an engine failure.
inline bool read_refusal(const std::string& e) {
    return e.find(kRefusalStagingHold) != std::string::npos ||
           e.find(kRefusalLoanShort) != std::string::npos ||
           e.find(kRefusalStagingEnds) != std::string::npos ||
           e.find(kRefusalBackLimit) != std::string::npos;
}

/// P124q: does a failed prompt read end the ENGINE?  A refused read ends only its request - the server is told
/// (BRE on the batch protocol, the ERR/DONE pair on the control lines), the loan is given back, and the serve
/// loop reads the next line; a poisoned CUDA context ends the engine whatever the words, and a failure that is
/// not a refusal keeps the fatal meaning it had before.
inline bool read_failure_fatal(bool refusal, bool device_sick) {
    return device_sick || !refusal;
}

/// P124q (review finding 4): a run of queued reads lays out ONE shared loan for every held read.  A read's
/// need is the elastic size of its OWN session - the number its feeding gate will ask it - and that is
/// monotonic in the reach WITHIN one session, NOT across sessions with different backing: the furthest
/// prompt is not automatically the hungriest, since a slot grown ahead by its previous turn can need more
/// than a freshly-backed one reaching further (context 786432: n 65000 backed 70000 needs 201072 > n 65537
/// backed 65538's 196610).  So the run picks the read with the LARGEST need (`needs`, index 0 on an empty
/// list): every read whose need the loan reaches feeds; a read still past it yields the run at a piece
/// boundary for the next lend, bounded and no deadlock - but with the largest need first the common
/// single-stage case never starves a held read for a whole run, as picking by the largest prompt could.
inline size_t run_far_read(const std::vector<int64_t>& needs) {
    size_t pick = 0;   // (`far`: windef.h's macro on a Windows build - #31)
    for (size_t i = 1; i < needs.size(); ++i)
        if (needs[i] > needs[pick]) pick = i;
    return pick;
}

/// P124q step 3 (manager 07:53, the 07:49 hang): must the refusal path leave NO device wait pending
/// before it returns the request's error?  The staging gate refuses the chunk BEFORE launching it,
/// but the read's earlier chunks are already in flight, and a window queued behind them waits on a
/// doorbell the refused read never rings - the engine then stands in cuStreamSynchronize with the
/// GPU spinning (scratch/hang-0749-gdb.txt, the gdb dump of every thread).  A refusal that ends
/// only its request is answered AFTER the
/// drain / cancel of what the refused read queued; a failure that ends the engine is answered with
/// the ERR and left to the server's restart.  The generate.cpp refusal paths drain exactly where
/// this says true (read_backing_test pins it).
inline bool refusal_leaves_no_wait(bool refusal, bool device_sick) {
    return !read_failure_fatal(refusal, device_sick);
}

}  // namespace strata::core
