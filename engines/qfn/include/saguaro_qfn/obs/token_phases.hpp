// include/saguaro_qfn/obs/token_phases.hpp - the per-token term accumulators that lived in generate.cpp's main()
// (P4 split's M3, PLAN-p4-qfn-obs step 1; the map's R34 obs half - "the per-token accumulators", section 5.C's
// R34 row and wave 1's M3 row: "the telemetry/stat lines; leaves").  Moved from
// engines/qfn/src/program/generate.cpp; generate.cpp includes this and holds the one instance where the
// declaration stood.
//
// What moved, verbatim: the region's comment block (WHERE THE HOST TERM GOES, PER TOKEN) and the two declaration
// lines - the six ms_* doubles and phase_tokens - byte-for-byte, at the same indentation (the struct body's own).
// The accumulators are main()'s plain locals today: no read-once statics, no env reads, no device call - the
// token loop adds into them and the --stats report at the teardown divides by phase_tokens.  The instance's
// construction is the declaration's point, so the zero-init happens at the same instruction as before; the
// eight accumulation sites and the report keep their names behind `token_phases.` (the unit-5/6/7/12 pattern:
// the move carries the state, the call sites are rewritten through the struct and every rewritten line is
// listed in REPORT-p4-qfn-obs.md).
//
// CPU only: no model, no GPU - the struct is seven plain fields (the map's obs/ leaf, ARCH 13's observability:
// the --stats figures).  The struct is the whole unit; strata_obs gains no source for it.
#pragma once

#include <cstdint>   // int64_t (phase_tokens)

namespace strata::obs {

/// The six per-token host-term accumulators + the token count they divide by, as generate.cpp's main() held
/// them (the map's R34 obs half).  "Six accumulators, because the six have different fixes" - the comment
/// block below is the moved one, and it says why the boundary after the layer loop matters.
struct TokenPhases {
    // ================================ WHERE THE HOST TERM GOES, PER TOKEN ================================
    //
    // **`--gpu-only-full` MEASURES THE 48 LAYER GRAPHS AND THE LM HEAD AND NOTHING ELSE.**  It never enters
    // this loop, so it does not run `ple_stage_token`, `embed_row`, the whole-vocabulary logits readback, the
    // NaN scan or the sampler - and `--no-pool --stats` against that floor was being read as "the per-layer
    // round trip costs 12.4 ms" when an unknown part of it is per TOKEN, not per layer.  That is the same error
    // the review catalogued as A4/A5, one level down: a difference between two measurements attributed to a
    // mechanism that neither of them isolates.
    //
    // Six accumulators, because the six have different fixes.  Reported in `--stats` as ms/token.  **The
    // boundary after the layer loop is the one that matters**: without it the head's interval swallows all 48
    // layers and the report reads as "head = 50 ms", which is not a thing that can happen to 1.4 ms of GPU
    // work.  That is not hypothetical - it is what the first version of this printed.
    double ms_ple = 0, ms_embed = 0, ms_layers = 0, ms_head = 0, ms_readback = 0, ms_sample = 0;
    int64_t phase_tokens = 0;
};

}  // namespace strata::obs