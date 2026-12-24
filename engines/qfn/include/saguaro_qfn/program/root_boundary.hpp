#pragma once

// engines/qfn/include/saguaro_qfn/program/root_boundary.hpp - Strata #9729: where the system-prompt root
// checkpoint of a prompt read from token 0 goes.
//
// The root is the end of the shared system prefix - the header (reasoning-effort instructions) and the
// tools, and the client's own system prompt - which every new chat of the same client sends again, so a
// checkpoint there is reused instead of read.  The read-side scan (generate.cpp's root_at) and the
// retention policy (conv_cache.hpp's root_length) both have to name the SAME position, or the root that
// is saved is not the one that is pinned.
//
// The first-boundary scan names the FIRST turn boundary after token 0.  That is right for a template
// that folds the client's system prompt into the header turn - one <|im_start|>system block holding the
// header, the tools and the client's system (serve/chat_golden.json's shape; a template that merges its
// system messages takes the same checkpoints as before) - because the single leading turn's one boundary
// is already the end of the whole shared prefix.
//
// It is wrong for a template that writes the client's system prompt as its OWN turn after the header +
// tools turn.  Qwen4-35B-A3B's segment encoder does exactly that (serve/qwen4_encoding.py,
// Qwen4ChatEncoder.encode: the effort instructions are inserted as a leading system turn and every system
// message renders as its own turn), so a request with a client system message AND tools reads back as
//     <|im_start|>system <header><tools> <|im_end|> <|im_start|>system <client system> <|im_end|> ...
// two LEADING SYSTEM TURNS.  The first boundary is the end of the header + tools, below the client's
// system prompt: the root saved there leaves the client's system prompt to be re-read by every new chat
// (Strata #7919's gap).  leading_run_end walks past the whole run of leading same-role turns instead and
// names the boundary that opens the first turn of a DIFFERENT role - the end of the run - so the root
// covers the client's system prompt too.
//
// Pure and header-only: no GPU, no tokenizer, no engine state, so the off-card test (root_boundary_test)
// exercises it directly and parked, pooled and restored chains need no stored mark.

#include <cstddef>
#include <cstdint>

namespace strata::program {

/// The end of the run of leading same-role turns of a prompt that starts at token 0: the position of the
/// first turn boundary whose turn opens with a role different from the first turn's.
///
/// `ids`        the prompt's token ids, starting at its token 0 (the read-from-0 gate: read_from == 0 or
///              resumed_from0 in generate.cpp; a conversation always opens with its first <|im_start|>).
/// `n`          ids' length.
/// `turn_token` the <|im_start|> token id.
/// `limit`      exclusive upper bound of the search: generate.cpp passes the request's last boundary (the
///              position the split checkpoint goes, so the root is looked for before it), the retention
///              policy the conversation's length.
///
/// The run's role is the first turn's - the token right after token 0's <|im_start|> (ids[1]); a turn
/// opening at a boundary `i` continues the run while ids[i + 1] is that token.  Returns the boundary that
/// ends the run, or -1 when the prompt does not open with a turn, the inputs are invalid, or the run
/// reaches `limit` without a role change (nothing ends it inside the search - a degenerate prompt with no
/// turn of another role, which has no system-prompt end to checkpoint).
///
/// For a single leading turn (the folded shape) this IS its one boundary - the first-boundary scan's
/// answer, unchanged - so the fold takes the same root as before; the root only moves for a run of two or
/// more leading same-role turns (the split shape), where it moves to the end of the run.
inline int64_t leading_run_end(const int64_t* ids, size_t n, int64_t turn_token, int64_t limit) {
    if (turn_token < 0 || limit <= 0 || n < 2 || ids[0] != turn_token) return -1;
    const int64_t role = ids[1];   // (the first turn's role token, right after its <|im_start|>)
    const int64_t top = limit < (int64_t) n ? limit : (int64_t) n;
    for (int64_t i = 1; i < top; ++i) {
        if (ids[(size_t) i] != turn_token) continue;
        // (The turn this boundary opens: the same role as the first -> the leading run goes on past it;
        //  a different role -> the run ends here and this boundary is the root.)
        if (i + 1 < (int64_t) n && ids[(size_t) i + 1] == role) continue;
        return i;
    }
    return -1;
}

/// The read-side root scan (generate.cpp), as one helper because the two call sites - the solo prompt read's
/// root_at and a batch admission's prompt read (the 1.3.11 fix for #26: the batch path had no root checkpoint
/// at all, so a system prompt under the message boundary's 8,192-token floor was re-read by every new chat) -
/// need the same lines.
///
/// `ids` / `n`  the prompt's token ids, starting at its token 0 (the read-from-0 gate: the caller only scans
///              when its read starts at token 0).
/// `turn_token` the <|im_start|> token id.
/// `min_root`   --prompt-cache-root: the position is kept only at or past it (a smaller system prompt is
///              cheaper to read again than the extra checkpoint costs); <= 0: no root.
/// `last_turn`  the request's last boundary - where the split (turn) checkpoint goes, so the root is looked
///              for before it; <= 0: no root.
/// `root_run`   the caller's SAGUARO_CACHE_ROOT_RUN (on by default): off, the first-boundary scan the root
///              had before Strata #9729; on, leading_run_end - the end of the run of leading same-role turns.
///
/// The position, or -1 when no root is saved (invalid inputs, no boundary found, or the one found below
/// `min_root`).  Pure and header-only like leading_run_end.
inline int64_t root_scan(const int64_t* ids, size_t n, int64_t turn_token, int64_t min_root,
                         int64_t last_turn, bool root_run) {
    if (turn_token < 0 || min_root <= 0 || last_turn <= 0) return -1;
    int64_t found = -1;
    if (root_run)
        found = leading_run_end(ids, n, turn_token, last_turn);
    else
        for (int64_t i = 1; i < last_turn; ++i)
            if (ids[(size_t) i] == turn_token) { found = i; break; }
    return found >= min_root ? found : -1;
}

} // namespace strata::program