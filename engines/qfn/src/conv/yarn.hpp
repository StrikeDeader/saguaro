// src/conv/yarn.hpp - P4 item 1's eighteenth unit (PLAN-p4-unit-18; the map's R59, M17 - its p3-grow-path gate
// lifted with that branch's merge): the YaRN K/V-row machinery, moved out of engines/qfn/src/program/generate.cpp's
// main() into strata::conv, the plan's engines/qfn/src/conv/ - the home unit 10's conv/checkpoint.hpp already holds
// (a conversation's rows move to plain when the read needs room; the checkpoints move with them).  generate.cpp
// includes this and calls the moved function with the explicit state struct built where the lambda stood, so the
// region's call sites keep their argument lists.
//
// What is here, in the region's order:
//   * YarnState - the two main() locals yarn_move's [&] captured, held by reference (the unit-5/6/7/12 pattern);
//   * yarn_move - sessions `sess` (every stage) and the drafter's K/V `draft` (null: none), holding `have` cells at
//     plain: to YaRN.  `cks`: the conversation's checkpoints (those of these cells move with them).  Its nested
//     `scale` lambda multiplies each moved checkpoint's spare - its `dead` rotary values, angle 0 - by the YaRN
//     factor qsa_rope_yarn_spare_scale() returns, and marks it rope_level 1.
//
// The bundle is CUDA-typed through unit 10's ConvCheckpoint (checkpoint.hpp reaches <cuda_runtime.h>), so the header
// is compiled only where generate.cpp is - the strata target: the CUDA and HIP builds behind the engine's compat
// guards and the Metal build (metal_compat providing the names).  That is why the move needs no CMake seat of its
// own and the Metal file list is unchanged: no new source file (unit 10's pattern, and int-14i's 3fb394dc5).
//
// The region's other three lambdas stay in generate.cpp, and not for want of trying - every one of their captures
// names a type that main() owns and no header outside generate.cpp can name:
//   * yarn_fit - `gv`, a std::vector<Give>: `struct Give` is declared in main() (the give-way's per-card row, the
//     map's R54, which stays in main until M15);
//   * yarn_trim - `stages`, a std::vector<std::unique_ptr<GpuStage>>: `struct GpuStage` sits in generate.cpp's
//     anonymous namespace (the map's R17, whose move is the manager's open question 1);
//   * slot_yarn - `bs` / `grow_waits`, std::vector<BSlot> / std::vector<grow_wait::Hold>: both structs are declared in
//     main() (the map's R51 - the big barrier - and the grow wait beside it), and the lambda also calls main()'s
//     slot_end / elastic_idle closures.
// Moving any of them would drag R17 / R51 / R54 into this unit, against the map's one-unit-per-commit rule; the
// remainder is REPORT-p4-unit-18.md's open item, not a parked one.
//
// Behaviour identical by construction: the body is the moved one, verbatim - the only rewrites are the signature
// (the state struct's first parameter, `inline` in place of the lambda's `auto ... = [&]`), the two captured locals
// at their three uses (g -> st.g in qsa_shapes(g) and in the D/R line, yarn_thr -> st.yarn_thr in the move's line)
// and the closing `};` -> `}` (REPORT-p4-unit-18.md lists every rewritten line).  The region's one env read
// (SAGUARO_TEST_YARN_REFUSE, in slot_yarn) did not move with it, so config/env_reads_allow.txt and
// tools/test_repeatable_switches.py are untouched.
#pragma once

#include "checkpoint.hpp"   // strata::conv::ConvCheckpoint - unit 10's alias, and the CUDA-typed surface this bundle rides on

#include "saguaro_qfn/core/layout.hpp"   // strata::core::qsa_shapes (the move's shapes come from the geometry)
#include "saguaro_qfn/core/layer.hpp"    // strata::core::QsaState / qsa_rope_move / qsa_rope_yarn_spare_scale
#include "saguaro_qfn/core/session.hpp"  // strata::core::SessionState (the sessions the move re-rotates)

#include <chrono>   // std::chrono (the moved line's elapsed-time print)
#include <cstddef>  // size_t
#include <cstdint>  // int64_t / int32_t
#include <cstdio>   // std::fprintf / stderr (the move's line)
#include <string>   // std::string (the move's error out)
#include <utility>  // std::pair (the states the move is handed)
#include <vector>   // std::vector

namespace strata::conv {

// yarn_move's clock.  generate.cpp keeps its own `using Clock` for the rest of the file (the shape unit 9's
// saguaro_qfn/obs/batch_stall.hpp took): the moved body's Clock::now() reads are then the same steady_clock's.
using Clock = std::chrono::steady_clock;

/// The explicit state for the moved YaRN row move: the two main() locals the [&] captured.  Built in main() where
/// the lambda was: the references bind the same locals the capture had, seeing every later write, as the capture did.
struct YarnState {
    const strata::core::ModelGeometry& g;   ///< the loaded geometry: qsa_shapes(g) is the shape the move is shaped by
    const int64_t& yarn_thr;                ///< SAGUARO_YARN_ELASTIC's threshold: the move's line names it
};

// sessions `sess` (every stage) and the drafter's K/V `draft` (null: none), holding `have` cells at plain: to
// YaRN.  `cks`: the conversation's checkpoints (those of these cells move with them)
inline bool yarn_move(const YarnState& st, const std::vector<strata::core::SessionState*>& sess,
                      const strata::core::QsaState* draft, int64_t have, std::vector<ConvCheckpoint>* cks,
                      const char* who, std::string& e, const int32_t* thw = nullptr) {
    const auto t0 = Clock::now();
    std::vector<std::pair<const strata::core::QsaState*, int64_t>> sts;
    for (const auto* u : sess)
        for (int64_t j = 0; j < u->qsa_alloc; ++j) sts.push_back({&u->qsa_states[u->qsa_ord0 + j], have});
    if (draft != nullptr) sts.push_back({draft, have});
    if (!strata::core::qsa_rope_move(strata::core::qsa_shapes(st.g), sts, nullptr, thw)) {
        e = "SAGUARO_YARN_ELASTIC: moving the conversation's K/V to YaRN failed";
        return false;
    }
    for (auto* u : sess) u->rope_level = 1;
    const float k = strata::core::qsa_rope_yarn_spare_scale();
    const size_t D = (size_t) st.g.idx_key_dim, R = (size_t) st.g.n_rot;
    auto scale = [&](strata::core::ConversationCheckpoint& c) {
        for (size_t at = 0; at + D * 4 <= c.dead.size(); at += D * 4) {
            float* f = reinterpret_cast<float*>(c.dead.data() + at);
            for (size_t d = 0; d < R; ++d) f[d] *= k;
        }
        c.rope_level = 1;
    };
    int moved = 0;
    if (cks != nullptr)
        for (ConvCheckpoint& c : *cks)
            if (c.rope_level == 0 && (int64_t) c.ids.size() <= have) {
                scale(c);
                for (auto& p : c.stage_parts) scale(p);
                ++moved;
            }
    std::fprintf(stderr, "saguaro serve: SAGUARO_YARN_ELASTIC: %s reaches past %lld tokens: its %lld cells (%zu states) "
                         "and %d checkpoints moved to YaRN in %.0f ms\n", who, (long long) st.yarn_thr,
                 (long long) have, sts.size(), moved,
                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    return true;
}

}  // namespace strata::conv