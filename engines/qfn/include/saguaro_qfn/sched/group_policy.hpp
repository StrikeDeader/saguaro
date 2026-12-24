// include/saguaro_qfn/sched/group_policy.hpp - the batch-group policy that lived in generate.cpp's main() (P4 item 1's
// third unit: the map's M10 - sched/'s first slice, R31's pure half; P4 item 1's fourth unit, PLAN-p4-unit-4:
// R31's auto-resolution, resolve_groups_auto, joined it; P4 item 1's fifth unit, PLAN-p4-unit-5: R38's prompt-path
// pool selector, prompt_pool_of, joined it; P4 item 1's sixth unit, PLAN-p4-unit-6: R61's quiet predicate,
// stage_quiet, joined it; P4 item 1's seventh unit, PLAN-p4-unit-7: R63's decode turn, decode_turn, joined it -
// the sections below say which is which).
//
// Moved from engines/qfn/src/program/generate.cpp (PLAN-p4-unit-3; ref/ARCH-saguaro.md's sched/ unit: the ranks,
// the admission, the StepPolicy): batch_groups_for (the Options -> batch_groups::Input adapter the --batch-groups /
// --batch-mtp resolution reads) and slots_in_windows (the --batch clamp to the slots whose windows hold at most
// kVerifyMaxT rows).  generate.cpp includes this and calls through; nothing here reads a device, a kernel or a
// clock - the two env reads, the arithmetic and the batch_groups library call are the whole of it - so the unit
// test runs on the CPU alone.
//
// The moved lambdas captured main()'s locals by [&]; the explicit state struct below is what the move carries
// (the map's section 4): Options and the stages are generate.cpp's file-local types, so the struct carries the
// fields the two bodies read or write by reference, plus the two values they read once (the stage count, the
// piped-MTP env flag) and the resolved --batch-mtp.  The bodies' statements, order and arguments are the moved
// ones; only the capture reads go through the struct (REPORT-p4-unit-3.md lists every rewritten line).
#pragma once

#include "saguaro_qfn/program/batch_groups.hpp"

#include <cstddef>    // size_t (prompt_pool_of's stage index)
#include <functional> // std::function (DecodeTurnState's pump / pipe_inflight callables)
#include <vector>     // std::vector (PromptPoolState's prompt_pool reference)

namespace strata::kernels::cpu { class ExpertPool; }   // (the state carries a reference to the engine's pool and pointers to the stage pools; the selector never constructs or destroys one - the forward declaration keeps this header device- and pool-free, as prefill.hpp's does)

namespace strata::sched {

/// The explicit state for the moved batch-group resolution: the Options fields, the layer split's stage count,
/// the piped-MTP env flag and the resolved --batch-mtp the two moved bodies read or write.  Built in main()
/// from the same locals the [&] captured; the references see every later mutation, as the capture did.
struct GroupPolicy {
    bool& batch_groups_set;    ///< Options o.batch_groups_set: --batch-groups was given (a number or auto)
    bool& batch_groups_auto;   ///< Options o.batch_groups_auto: ... as `auto`
    int& batch_groups;         ///< Options o.batch_groups: the number given (the auto's answer writes back to it)
    int& batch;                ///< Options o.batch: slots_in_windows clamps it in place and restores it
    int& adapt_async;          ///< Options o.adapt_async: --adapt-async 1
    int later_stages;          ///< (int) stages.size(): the layer split's stages after CUDA0 (0: no layer split)
    bool piped_mtp;            ///< piped_mtp_env: SAGUARO_PIPED_MTP=1
    const bool& batch_mtp;     ///< the resolved --batch-mtp (the local the two moved bodies read)
};

/// The batch_groups::Input the resolution runs with: the policy's fields, the caller's mtp_on, and the two env
/// reads that moved with it (SAGUARO_BATCH_MTP_SERIAL; SAGUARO_BATCH_GROUPS_NV_SERIAL off the HIP build, as the
/// moved body's own guard says).
strata::program::batch_groups::Result batch_groups_for(const GroupPolicy& st, bool mtp_on);

/// The most slots, up to n, whose windows hold at most kVerifyMaxT rows each: n itself up to that, more only as
/// pipelined groups on a layer split - the groups as resolved by batch_groups_for (a number given, auto, or the
/// default's one group for --adapt-async 1), dividing the slots, each at most kVerifyMaxT, all at most one
/// group's worth per stage.  (--batch-mtp: n, as before.)  st.batch is clamped through and restored, as the
/// moved lambda did to o.batch.
int slots_in_windows(const GroupPolicy& st, int n);

// P4 item 1's fourth unit (PLAN-p4-unit-4; the map's M10, R31's auto-resolution): resolve_groups_auto - the third
// R31 lambda, the --batch-groups auto answer's write-back and its one saying - moved here with the explicit state
// struct its [&] captures became.

/// The explicit state for the moved --batch-groups auto resolution: the policy the answer comes from, the resolved
/// --batch-mtp it reads, the Options fields it writes back or reads, and the said-once latch.  Built in main()
/// where the lambda was - after the groups_said declaration, which GroupPolicy's earlier construction point cannot
/// reach - so the references bind the same locals the [&] captured, seeing every later mutation, as the capture did.
struct GroupsAutoState {
    const GroupPolicy& policy;   ///< the GroupPolicy batch_groups_for runs over (built earlier in main())
    const bool& batch_mtp;       ///< the resolved --batch-mtp the resolution reads
    int& batch_groups;           ///< Options o.batch_groups: the auto's answer writes back to it
    int& batch;                  ///< Options o.batch: the said lines' slot count (read, never written)
    int& groups_said;            ///< the said-once latch (the second call, once the slots that fit are known, says nothing new)
};

/// --batch-groups auto's resolution and its one saying: the groups the policy resolves to, written back when the
/// answer came from auto, and said to stderr once (the latch) - a serial arm's wording or the plain one.
void resolve_groups_auto(const GroupsAutoState& st);

// P4 item 1's fifth unit (PLAN-p4-unit-5; the map's M10, R38's pool selector): prompt_pool_of - the layer split's
// prompt-path pool choice, which generate.cpp's main() held as a [&] lambda - moved here with the explicit state
// struct its captures became (the map's section 4).

/// The explicit state for the moved prompt-path pool selector: the prompt paths' per-stage pools and the engine's
/// own pool.  Built in main() where the lambda was: the vector is main()'s `prompt_pool` - the stage pools are
/// push_back'ed into it after this point, and the state's reference sees every later push, as the [&] capture did -
/// and the reference binds main()'s `pool` (the engine's CPU pool).
struct PromptPoolState {
    const std::vector<strata::kernels::cpu::ExpertPool*>& prompt_pool;   ///< the per-stage pools (stage i+1's prompt path; empty until a stage pushes one)
    strata::kernels::cpu::ExpertPool& pool;                              ///< the engine's pool: the selector's answer once the index is past the list
};

/// The pool a prompt path runs on: stage st's own while st is within the list (the layer split's stages, pushed as
/// they start), the engine's pool beyond it - SAGUARO_STAGE_SERVE's prompt paths take their stage's pool, the
/// engine's pool is the shared fallback.  The moved body, verbatim modulo the two capture reads.
strata::kernels::cpu::ExpertPool* prompt_pool_of(const PromptPoolState& pools, size_t st);

// P4 item 1's sixth unit (PLAN-p4-unit-6; the map's M10, R61's quiet predicate): stage_quiet - the predicate the
// pump hands slot_yarn / slot_grow_or_end as their quiet question, which generate.cpp's main() held as a [&]
// lambda - moved here with the explicit state struct its captures became (the map's section 4).

/// The explicit state for the moved quiet predicate: the three main() locals the [&] captured - the concurrent
/// serve flag, the prompt-read flag and the per-stage group table.  Built in main() where the lambda was: the
/// references bind the same locals the capture had, seeing every later write (the flags' writes in the admission
/// and the solo paths, the table's writes in the pump), as the capture did.
struct StageQuietState {
    const bool& conc_serving;              ///< SAGUARO_PIPED_CONCURRENT: a prompt reads on a thread of its own while the slots decode
    const bool& in_prompt_read;            ///< the slots decode between a prompt's chunks (the adaptive tier stands still then)
    const std::vector<int>& stage_group;   ///< per-stage: the group decoding on it, -1 when none
};

/// Is stage k quiet - no window in flight (neither the concurrent serve nor a prompt read stands), the stage
/// within the table's range, and no group on it: the pump's slot_yarn / slot_grow_or_end calls take it as their
/// quiet question.  The moved body, verbatim modulo the three capture reads.
bool stage_quiet(const StageQuietState& st, size_t k);

// P4 item 1's seventh unit (PLAN-p4-unit-7; the map's M10, R63's decode turn): decode_turn - the serve loop's turn
// driver, which generate.cpp's main() held as a [&] lambda - moved here with the explicit state struct its
// captures became (the map's section 4).

/// The explicit state for the moved decode turn: the grouped flag and the two callables the [&] captured.  Built in
/// main() where the lambda was: the flag's reference binds main()'s const `grouped` (declared once, never written
/// after, so the reference sees what the capture saw), and the two std::function members hold copies of the
/// `pump` / `pipe_inflight` closures - neither lambda is ever reassigned, so the copies call the same code the
/// capture called, one indirection later (REPORT-p4-unit-7.md lists every rewritten line).
struct DecodeTurnState {
    const bool& grouped;                 ///< the slots in groups that follow each other through the cards of a layer split; otherwise all of them are one group
    std::function<bool(bool)> pump;      ///< one turn: serve every running stage, hand finished groups on, start what can start (the argument: start what can start)
    std::function<bool()> pipe_inflight; ///< a pipelined group or the adaptive tier's round is in flight
};

/// The serve loop's turn: with one group its window runs to the end, so whatever the loop does next finds no window
/// in flight; several groups go on in flight.  The moved body, verbatim modulo the four capture reads.
bool decode_turn(const DecodeTurnState& st);

}  // namespace strata::sched