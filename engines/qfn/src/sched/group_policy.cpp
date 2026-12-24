// src/sched/group_policy.cpp - the batch-group policy (P4 item 1's third unit, PLAN-p4-unit-3; the map's M10,
// sched/'s first slice): generate.cpp's main() R31 pure half moved here (include/saguaro_qfn/sched/group_policy.hpp).
// CPU only: no model, no GPU, no device.  The bodies are the moved ones with the capture reads going through the
// explicit state struct (REPORT-p4-unit-3.md lists every rewritten line); the test pins the moved behaviour.

#include "saguaro_qfn/sched/group_policy.hpp"

#include "saguaro_qfn/kernels/verify_kernels.hpp"   // kVerifyMaxT: the window's row cap the clamp reads

#include <cstdlib>   // std::getenv (the two env reads that moved with batch_groups_for)
#include <cstdio>    // std::fprintf/stderr (the said lines that moved with resolve_groups_auto)

namespace strata::sched {

strata::program::batch_groups::Result batch_groups_for(const GroupPolicy& st, bool mtp_on) {
    strata::program::batch_groups::Input bin;
    bin.set = st.batch_groups_set;
    bin.auto_given = st.batch_groups_auto;
    bin.given = st.batch_groups;
    bin.batch = st.batch;
    bin.later_stages = st.later_stages;
    bin.batch_mtp = mtp_on;
    bin.adapt_async = st.adapt_async != 0;
    { const char* ms = std::getenv("SAGUARO_BATCH_MTP_SERIAL"); bin.mtp_serial = ms != nullptr && ms[0] != '\0' && ms[0] != '0'; }
#if !defined(SAGUARO_USE_HIP)
    { const char* nv = std::getenv("SAGUARO_BATCH_GROUPS_NV_SERIAL"); bin.nv_serial_faster = nv == nullptr || nv[0] != '0'; }   // PROPOSED 0.2.1 default (NVIDIA, 2 cards)
#endif
    bin.piped_mtp = st.piped_mtp;
    return strata::program::batch_groups::resolve(bin);
}

// The most slots, up to n, whose windows hold at most kVerifyMaxT rows each: n itself up to that, more only as
// pipelined groups on a layer split - the groups as resolved below (a number given, auto, or the default's one
// group for --adapt-async 1), dividing the slots, each at most kVerifyMaxT, all at most one group's worth per
// stage.  (--batch-mtp: n, as before.)
int slots_in_windows(const GroupPolicy& st, int n) {
    const int cap = strata::kernels::kVerifyMaxT;
    if (st.batch_mtp || n <= cap) return n;
    const int asked = st.batch;
    for (; n > cap; --n) {
        st.batch = n;
        const int gr = batch_groups_for(st, st.batch_mtp).groups;
        if (st.later_stages > 0 && gr > 1 && n % gr == 0 && n / gr <= cap && n <= cap * (st.later_stages + 1))
            break;
    }
    st.batch = asked;
    return n;
}

void resolve_groups_auto(const GroupsAutoState& st) {
    const auto r = batch_groups_for(st.policy, st.batch_mtp);
    if (!r.from_auto) return;
    st.batch_groups = r.groups;
    if (st.groups_said == r.groups) return;   // (the second call, once the slots that fit are known, says nothing new)
    st.groups_said = r.groups;
    if (r.serial == strata::program::batch_groups::Serial::TwoCardsSerialFaster)
        std::fprintf(stderr, "saguaro generate: --batch-groups auto: 1 group of %d slot%s - %s; --batch-groups %d asks for the "
                             "pipelined groups\n", st.batch, st.batch == 1 ? "" : "s",
                     strata::program::batch_groups::serial_what(r.serial), r.would_be);
    else if (r.serial != strata::program::batch_groups::Serial::None)
        std::fprintf(stderr, "saguaro generate: --batch-groups auto: 1 group of %d slot%s - %s does not run in pipelined "
                             "groups; --batch-groups %d would pipeline them and turn it off\n", st.batch,
                     st.batch == 1 ? "" : "s", strata::program::batch_groups::serial_what(r.serial), r.would_be);
    else
        std::fprintf(stderr, "saguaro generate: --batch-groups auto: %d group%s of %d slot%s\n", r.groups,
                     r.groups == 1 ? "" : "s", st.batch / r.groups, st.batch / r.groups == 1 ? "" : "s");
}

// P4 item 1's fifth unit (PLAN-p4-unit-5; the map's M10, R38's pool selector): the layer split's prompt-path pool
// choice - the moved lambda's body with its three capture reads (the prompt_pool list twice, the engine's pool
// once) going through the state struct (REPORT-p4-unit-5.md lists every rewritten line).
strata::kernels::cpu::ExpertPool* prompt_pool_of(const PromptPoolState& pools, size_t st) {
    return st < pools.prompt_pool.size() ? pools.prompt_pool[st] : &pools.pool;
}

// P4 item 1's sixth unit (PLAN-p4-unit-6; the map's M10, R61's quiet predicate): the moved lambda's body with its
// three capture reads (the two flags, the group table) going through the state struct (REPORT-p4-unit-6.md lists
// every rewritten line).
bool stage_quiet(const StageQuietState& st, size_t k) {
    return !st.conc_serving && !st.in_prompt_read && k < st.stage_group.size() && st.stage_group[k] < 0;
}

// P4 item 1's seventh unit (PLAN-p4-unit-7; the map's M10, R63's decode turn): the moved lambda's body with its
// four capture reads (pump twice, grouped, pipe_inflight) going through the state struct (REPORT-p4-unit-7.md
// lists every rewritten line).
bool decode_turn(const DecodeTurnState& st) {
    if (!st.pump(true)) return false;
    while (!st.grouped && st.pipe_inflight())
        if (!st.pump(false)) return false;
    return true;
}

}  // namespace strata::sched