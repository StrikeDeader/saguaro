// runtime/sample/include/saguaro/sample/mask.hpp - the grammar / JSON-schema mask hook (PLAN-migration P8
// item 1).  The one sampler carries the hook every engine's structured-output path needs; the providers
// (grammar compiler, JSON-schema validator) come with the engines in P7 - what P8 adds is the single place a
// mask is applied, so no engine can grow a second sampling path that forgets it.
//
// WHERE THE MASK APPLIES: the candidate scan of the top_k selection and of the greedy argmax - a disallowed
// token is skipped exactly like an already-taken one, so it can never enter the selection list, and a round
// that finds nothing yields the kernel's sentinel (id 0, -inf logit) as it always has.  The acceptance
// residual of the verify path samples from the target chain's own list, which the mask has already cut, so
// one hook covers both.  A mask over a list the chain then cuts to nothing still yields id 0, deterministically.
//
// The hook is a const-callable over the vocabulary id; `nullptr` (the default everywhere QFN runs today)
// applies nothing, which is what keeps the reference engine's picks bit-identical.
#pragma once

namespace saguaro::sample {

struct MaskHook {
    virtual bool allowed(int token_id) const = 0;
    virtual ~MaskHook() = default;
};

// The one reading of the hook: no hook, every id is allowed.
inline bool mask_allows(const MaskHook* mask, int token_id) { return mask == nullptr || mask->allowed(token_id); }

}  // namespace saguaro::sample