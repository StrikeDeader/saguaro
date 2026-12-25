// include/saguaro_qfn/program/kept_plan.hpp - kept-read-plan-141: a prompt read stopped and kept in its slot (G10,
// generate.cpp's keep_stopped_read) goes on with the SAME chunk plan the uninterrupted read of its prompt would
// have used, not a plan of the rest - plan_chunk(z - a, a) of the remainder lands on other chunk boundaries
// (mangonel: 11,775 tokens went on in ~2048-token chunks where the uninterrupted read uses 1024), and only
// rounding changes, but the answer can differ from an uninterrupted read.  Header-only so a host test can hold the
// rules (kept_read_plan_test).
//
// The mechanism is the one the request path uses (generate.cpp's read_part and its checkpoints' PromptPlan): the
// segment's ConversationCheckpoint::PromptPlan travels with the kept state - the slot's partial_plan here, a
// checkpoint's plan there - and is validated the same way before it is used: the read must still stand in the
// segment the plan was made in, on its chunk grid, with the plan's chunk within the buffers' cap and the pipe
// setting unchanged.  A changed prompt length or a dropped slot forgets the plan (adm_prepare's pickup); a plan
// that no longer fits is planned again, as today (read_run's run()).
#pragma once

#include "saguaro_qfn/core/conversation_cache.hpp"   // strata::core::ConversationCheckpoint::PromptPlan

#include <cstdint>

namespace strata::program::kept_plan {

/// What a resumed read's run does with the plan the slot kept at its stop.
enum class Use {
    no,     ///< no plan, or not this read's segment (a changed prompt, a later segment): plan again, as today
    yes,    ///< the same segment on the same grid, the buffers and the pipe unchanged: read on in its chunks
    again,  ///< the same segment and grid, but the chunk no longer fits the buffers or the pipe moved: plan again
};

/// The decision - the request path's validation of a carried plan (generate.cpp's read_part: `b0 ==
/// resume_plan_end && rp.from >= 0 && rp.from <= a0 && (a0 - rp.from) % rp.chunk == 0 && rp.chunk <= sp.chunk()`
/// and the pipe_key comparison) as a pure rule.  `a` where the read stands, `z` the segment end it is asked to
/// read to, `fits` the plan's chunk within the buffers' cap, `same_pipe` the pipe setting unchanged.
inline Use verdict(const strata::core::ConversationCheckpoint::PromptPlan& p, int64_t a, int64_t z, bool fits,
                   bool same_pipe) {
    if (p.chunk <= 0) return Use::no;
    if (a >= p.to) return Use::no;   // (the segment it was planned in is behind the read)
    if (p.from < 0 || a < p.from || (a - p.from) % p.chunk != 0 || z != p.to) return Use::no;
    return (fits && same_pipe) ? Use::yes : Use::again;
}

/// Whether the admission going on in a slot takes the plan the slot kept at a stop (adm_prepare's pickup): the
/// slot's kept ids are this prompt's prefix (`prefix` - keep_stopped_read kept them from this very conversation,
/// and adm_prepare's own prefix test passed), the resume is exactly the kept end (`held` > 0 and `resume` ==
/// `held`: the slot's own kept state, not a shallower checkpoint or another slot's copy), and the prompt is the
/// length the plan was planned for (`planned_n` == `n`: a changed prompt length forgets it).
inline bool keep_matches(const strata::core::ConversationCheckpoint::PromptPlan& p, bool prefix, int64_t planned_n,
                         int64_t n, int64_t held, int64_t resume) {
    return p.chunk > 0 && prefix && planned_n == n && held > 0 && resume == held;
}

}  // namespace strata::program::kept_plan
