// include/saguaro_qfn/program/repeatable.hpp - bl33 --repeatable (level 1): the mode's pure decision, checkable with no
// GPU.  DESIGN.md (plans/q1/repeatable-mode) sections 2/4.2-4.4; the brief is PLAN-bl33-qfn-repeatable-l1.md.
//
// --repeatable (SAGUARO_REPEATABLE=1, the config's "repeatable": true) is an opt-in TESTING mode: the engine pins the
// knobs that make a greedy answer depend on batch shape, machine state or run-to-run timing, so the same prompt gives
// the same tokens on every start.  Production is unchanged (the mode is off unless asked for).
//
// Two halves live here, both pure:
//   apply(RepeatableView&)  - the level-1 overrides and the refusals.  An EXPLICIT conflicting setting is refused with
//       an error naming it, never silently overridden: --repeatable sets these knobs itself, so a run that also asked
//       for one of them is refused before it loads.  With nothing conflicting, the overrides pin residency, the PCIe
//       share, the prompt chunk/pipe, the adaptive tier's timing and the batch slots to their repeatable values.
//       PLAN-solo-loop-removal step 3: the batch slots pin to 1 - the one slot every request answers on, the same
//       path the installs run, with the window shapes fixed (the auto knobs below pinned off, the drafts exact).
//   repeatable() / set_repeatable(bool) - the mode's flag.  The engine's apply_repeatable(Options&) (saguaro_qfn/config/
//       since the map's M1) sets it from the
//       parsed options; the engine's env-switch lambdas (elastic give/idle, adapt overlap/lag, route priors, the
//       batch-reads-beside-slots path) read it and force themselves off, because those switches are read through
//       `static const` lambdas the mode cannot reach from Options alone.
//
// RepeatableView mirrors the Options fields apply() reads and writes (the engine's Options - saguaro_qfn/config/'s since
// the map's M1 - is the engine's, with the CUDA-dependent members this header must not pull in);
// apply_repeatable(Options&) maps one to the other.  The CI unit
// test (src/program/repeatable_test.cpp) drives apply() directly - no GPU, no engine.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>

namespace strata::program {

/// The Options fields the level-1 decision reads and writes.  Defaults match the engine's Options so a default-constructed
/// view is a default run.
struct RepeatableView {
    // --- explicit trackers (true = the user put the flag on the command line) ---
    bool adapt_every_given = false;   ///< --adapt-every was given (Options::adapt_every_given)

    // --- values apply() reads to decide a refusal, and writes to pin the mode ---
    int adapt_every = 4;              ///< the adaptive tier's swap interval; 0 = static residency (the mode pins 0)
    int adapt_warm_every = 0;         ///< the speculative start-up interval (dflash2-kern); the mode pins 0
    int64_t adapt_warm_rounds = 0;
    int adapt_async = 0;              ///< --adapt-async: the background adaptive tier; "not bit-exact run to run"
    std::string expert_profile_save;  ///< --expert-profile-save: where the learned profile is written; empty = off
    double pcie_frac = -1.0;          ///< < 0: the model's default; the mode pins 0 (the GPU reads nothing over PCIe)
    bool pcie_frac_auto = false;      ///< PcieAuto: the share refined from the pool's speed in the first windows
    bool prefill_auto = false;        ///< --prefill auto: the chunk sized from the lendable VRAM (varies run to run)
    int64_t prefill_chunk = 0;        ///< the prompt chunk in force (0 = the token path); apply() leaves it fixed
    bool prefill_pipe_auto = false;   ///< --prefill-pipe auto: b/a measured on this PC (varies run to run)
    double prefill_pipe = -1.0;       ///< < 0: not given; apply() leaves a fixed value as it is
    int batch = 0;                    ///< --batch / --slots: the mode pins 1 - the one slot every request answers in
                                      ///< turn, the same path the installs run (PLAN-solo-loop-removal step 3)
    int batch_groups = 1;             ///< the batch slots' pipelined groups (one slot, one group; pinned to 1)
    bool batch_groups_auto = false;
    bool batch_mtp = false;           ///< --batch-mtp: left to the engine - at batch 1 the slots draft wherever
                                      ///< --mtp is given, and the drafts are verified exactly (they never change
                                      ///< the tokens), so the mode does not pin them
};

/// The level-1 decision.  Returns the refusal message naming the first explicitly conflicting setting ("" when nothing
/// conflicts and the overrides were applied).  A refusal leaves the view untouched: --repeatable never silently
/// overrides a setting the run asked for.  Otherwise it pins every knob to its repeatable value and returns "".
inline std::string apply(RepeatableView& v) {
    // Refusals first, in a fixed order, each naming the flag: under --repeatable these are the mode's to set, so a run
    // that also asked for one is refused rather than have its choice quietly replaced.
    if (v.adapt_every_given)
        return "--adapt-every (the adaptive tier's interval; --repeatable pins static residency, adapt_every 0)";
    if (v.adapt_async != 0)
        return "--adapt-async (the background adaptive tier is not bit-exact run to run; --repeatable pins it off)";
    if (!v.expert_profile_save.empty())
        return "--expert-profile-save (writing what the adaptive tier learned; --repeatable pins it off)";
    if (v.pcie_frac >= 0.0)
        return "--pcie-frac (the PCIe read share; --repeatable pins pcie_frac 0, the CPU computing every missed expert)";
    if (v.prefill_auto)
        return "--prefill auto (the chunk sized from the lendable VRAM varies run to run; --repeatable pins a fixed chunk)";
    if (v.prefill_pipe_auto)
        return "--prefill-pipe auto (the pipeline's b/a is measured on this PC; --repeatable pins a fixed pipe)";
    // PLAN-solo-loop-removal step 3: the mode runs on the one slot every request answers in turn - the same path the
    // installs run - with the window shapes fixed.  More slots than that mix requests in a window, which is not the
    // path; one slot asked for explicitly is what the mode pins, so it is no conflict.
    if (v.batch > 1)
        return "--batch / --slots (--repeatable pins batch 1, the one slot every request answers in turn; 2 or more slots mix requests in a window)";

    // The level-1 overrides (DESIGN.md 2/4.2-4.4): static residency, no background tier, no profile write, no PCIe
    // reads, a fixed prompt chunk and pipe, the one slot.  The chunk and pipe VALUES are left as the run set them
    // (a fixed --prefill N / --prefill-pipe R stays; the default 0 / -1 are the token path / off, also fixed).
    v.adapt_every = 0;
    v.adapt_warm_every = 0;
    v.adapt_warm_rounds = 0;
    v.adapt_async = 0;
    v.expert_profile_save.clear();
    v.pcie_frac = 0.0;
    v.pcie_frac_auto = false;
    v.prefill_auto = false;
    v.prefill_pipe_auto = false;
    v.batch = 1;
    v.batch_groups = 1;
    v.batch_groups_auto = false;
    // batch_mtp is left to the engine: at batch 1 the slots draft wherever --mtp is given, the drafts are verified
    // exactly and deterministic, so the tokens do not depend on them (the old batch-0 pin is inert no more)
    return "";
}

/// The mode's flag.  generate.cpp sets it from the parsed options (apply_repeatable); the engine's env-switch lambdas
/// read it.  A process-lifetime bool: the mode is decided once, at start, before any of those lambdas first runs.
inline bool& state() {
    static bool on = false;
    return on;
}
inline bool repeatable() { return state(); }
inline void set_repeatable(bool on) { state() = on; }

/// SAGUARO_REPEATABLE=1: the same switch as --repeatable (the serve config's "repeatable": true arrives as the flag).
/// The engine's rule for an on-switch: set and non-zero, anything else off.
inline bool repeatable_env(const char* value) { return value != nullptr && std::atoi(value) != 0; }

}  // namespace strata::program