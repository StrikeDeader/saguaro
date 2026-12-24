// src/sched/group_policy_test.cpp - P4 item 1's third unit: the batch-group policy moved out of generate.cpp's
// main() (include/saguaro_qfn/sched/group_policy.hpp - the map's R31 pure half: batch_groups_for, slots_in_windows;
// P4 item 1's fourth unit, PLAN-p4-unit-4: R31's auto-resolution, resolve_groups_auto, joined the file; P4 item
// 1's fifth unit, PLAN-p4-unit-5: R38's prompt-path pool selector, prompt_pool_of, joined the file; P4 item 1's
// sixth unit, PLAN-p4-unit-6: R61's quiet predicate, stage_quiet, joined the file; P4 item 1's seventh unit,
// PLAN-p4-unit-7: R63's decode turn, decode_turn, joined the file).
// CPU only: no model, no GPU, no device.  The bodies moved with their capture reads going through the explicit
// state struct, so the test pins the moved behaviour: the Input the policy builds (the two env reads that moved
// with it, the mtp_on parameter, the adapt_async read), the clamp's mutate-and-restore of st.batch, the
// auto resolution's write-back and said-once latch (resolve_groups_auto), the pool selector's two arms with
// the state's live view of the pushed stage pools (prompt_pool_of - the pools it builds are the CPU pool
// library's, one unpinned worker each, SAGUARO_POOL_SPIN_US=0 so they park without the spin), the quiet
// predicate's truth table with the state's live view of the flags and the group table (stage_quiet), and the
// decode turn's truth table with fake pump / pipe_inflight callables and the state's live view of the grouped
// flag (decode_turn).
#include "saguaro_qfn/sched/group_policy.hpp"

#include "saguaro_qfn/kernels/cpu/pool.hpp"   // ExpertPool: the pool objects the prompt_pool_of arms build (the selector itself only points at them)

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace strata::sched;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; }
}

// the env set/unset pair (arch_defaults_test.cpp's shape, Windows included)
void env_unset(const char* k) {
#if defined(_WIN32)
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}
void env_put(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

// the locals a GroupPolicy is built over (the struct carries them by reference, as the [&] captured them)
struct Ctx {
    bool set = false;
    bool auto_given = false;
    int given = 1;
    int batch = 0;
    int adapt = 0;
    int later = 0;
    bool piped = false;
    bool mtp = false;
};
GroupPolicy policy_of(Ctx& c) {
    return GroupPolicy{c.set, c.auto_given, c.given, c.batch, c.adapt, c.later, c.piped, c.mtp};
}
}  // namespace

int main() {
    env_unset("SAGUARO_BATCH_MTP_SERIAL");
    env_unset("SAGUARO_BATCH_GROUPS_NV_SERIAL");
    {   // batch_groups_for: the default policy resolves the default (one group, not from auto, serial None)
        Ctx c;
        GroupPolicy p = policy_of(c);
        const auto r = batch_groups_for(p, false);
        check(r.groups == 1 && !r.from_auto && r.would_be == 1, "the default policy resolves one group, not from auto");
        check(r.serial == strata::program::batch_groups::Serial::None && !r.mtp_dropped,
              "the default policy's serial is None and nothing is dropped");
    }
    {   // the mtp_on parameter flows into the Input (st.batch_mtp stays false here): SAGUARO_BATCH_MTP_SERIAL=1
        // turns the default pipeline's --batch-mtp into the serial-windows answer (BatchMtp, one group)
        Ctx c;
        c.auto_given = true;
        c.batch = 4;
        c.later = 1;   // a two-GPU split: the default would pipeline two groups of two
        GroupPolicy p = policy_of(c);
        check(!c.mtp, "the state's batch_mtp is false - the parameter is what the arm reads");
        env_put("SAGUARO_BATCH_MTP_SERIAL", "1");
        const auto r = batch_groups_for(p, true);
        check(r.from_auto && r.would_be == 2 && r.groups == 1, "SAGUARO_BATCH_MTP_SERIAL=1 keeps --batch-mtp on one group");
        check(r.serial == strata::program::batch_groups::Serial::BatchMtp, "the serial arm is BatchMtp");
        env_unset("SAGUARO_BATCH_MTP_SERIAL");
        const auto r2 = batch_groups_for(p, true);   // the same state, the env read gone: the pipeline wins
        check(r2.groups == 2 && r2.serial == strata::program::batch_groups::Serial::None && r2.mtp_dropped,
              "without the env the default pipelines two groups and --batch-mtp is dropped");
    }
    {   // the adapt_async read: --adapt-async 1 gives the serial-windows answer whatever the nv default says
        Ctx c;
        c.auto_given = true;
        c.batch = 4;
        c.later = 1;
        c.adapt = 1;
        GroupPolicy p = policy_of(c);
        const auto r = batch_groups_for(p, false);
        check(r.serial == strata::program::batch_groups::Serial::AdaptAsync && r.groups == 1,
              "adapt_async 1 resolves to the AdaptAsync serial arm, one group");
    }
#if !defined(SAGUARO_USE_HIP)
    {   // SAGUARO_BATCH_GROUPS_NV_SERIAL: the read that moved under the moved body's own HIP guard - unset, the
        // PROPOSED default (nv serial faster) answers on a two-card split; =0 keeps the pipeline
        Ctx c;
        c.auto_given = true;
        c.batch = 4;
        c.later = 1;
        GroupPolicy p = policy_of(c);
        const auto r = batch_groups_for(p, false);
        check(r.serial == strata::program::batch_groups::Serial::TwoCardsSerialFaster && r.groups == 1,
              "the nv default (env unset) is the TwoCardsSerialFaster arm, one group");
        env_put("SAGUARO_BATCH_GROUPS_NV_SERIAL", "0");
        const auto r2 = batch_groups_for(p, false);
        check(r2.serial == strata::program::batch_groups::Serial::None && r2.groups == 2,
              "SAGUARO_BATCH_GROUPS_NV_SERIAL=0 keeps the two groups pipelined");
        env_unset("SAGUARO_BATCH_GROUPS_NV_SERIAL");
    }
#else
    {   // the HIP build never reads SAGUARO_BATCH_GROUPS_NV_SERIAL (the moved body's guard): the env cannot
        // answer, and the two-card split stays pipelined
        Ctx c;
        c.auto_given = true;
        c.batch = 4;
        c.later = 1;
        GroupPolicy p = policy_of(c);
        env_put("SAGUARO_BATCH_GROUPS_NV_SERIAL", "0");
        const auto r = batch_groups_for(p, false);
        check(r.serial == strata::program::batch_groups::Serial::None && r.groups == 2,
              "the HIP build ignores SAGUARO_BATCH_GROUPS_NV_SERIAL (the guard excludes the read)");
        env_unset("SAGUARO_BATCH_GROUPS_NV_SERIAL");
    }
#endif
    {   // slots_in_windows: a count the window holds goes on as asked, and st.batch is untouched
        Ctx c;
        c.batch = 16;
        GroupPolicy p = policy_of(c);
        check(slots_in_windows(p, 5) == 5 && c.batch == 16, "n at or under kVerifyMaxT goes on as asked");
    }
    {   // slots_in_windows: --batch-mtp on, the ask goes on as asked (the moved lambda's early return)
        Ctx c;
        c.batch = 16;
        c.mtp = true;
        GroupPolicy p = policy_of(c);
        check(slots_in_windows(p, 16) == 16 && c.batch == 16, "with --batch-mtp the ask goes on as asked");
    }
    {   // slots_in_windows: no layer split, the ask clamps down to kVerifyMaxT and st.batch is restored
        Ctx c;
        c.batch = 16;   // the groups resolve to one (no split): the loop walks down to the cap
        GroupPolicy p = policy_of(c);
        check(slots_in_windows(p, 16) == 8, "without a layer split the ask clamps to kVerifyMaxT (8)");
        check(c.batch == 16, "st.batch is restored to what it was asked with");
    }
    {   // slots_in_windows: a layer split's pipelined groups hold the ask when they divide it (2 groups of 8)
        Ctx c;
        c.auto_given = true;
        c.batch = 16;
        c.later = 2;
        GroupPolicy p = policy_of(c);
        check(slots_in_windows(p, 16) == 16 && c.batch == 16,
              "a split whose groups divide the ask holds it (16 slots in 2 groups of 8)");
    }
    {   // slots_in_windows: a split whose groups do not divide the ask walks down to one that does (13 -> 12,
        // three groups of four - auto_groups(2, 12) is 3), and st.batch is restored
        Ctx c;
        c.auto_given = true;
        c.batch = 13;
        c.later = 2;
        GroupPolicy p = policy_of(c);
        check(slots_in_windows(p, 13) == 12, "the ask walks down to the nearest count the split's groups hold");
        check(c.batch == 13, "st.batch is restored to what it was asked with");
    }
    {   // resolve_groups_auto: a resolution that did not come from auto writes nothing (the moved lambda's early
        // return - the default policy with no layer split: the 0.1.41 default does not fire)
        Ctx c;
        c.given = 7;   // what a --batch-groups number gave: untouched when the answer is not from auto
        c.batch = 5;
        GroupPolicy p = policy_of(c);
        int said = 0;
        GroupsAutoState st{p, c.mtp, c.given, c.batch, said};
        resolve_groups_auto(st);
        check(c.given == 7 && said == 0, "not from auto: batch_groups and the latch are untouched");
        check(c.batch == 5, "the slot count is read, never written");
    }
    {   // resolve_groups_auto: the auto resolution - the 0.1.41 default on a two-GPU split with --adapt-async 1
        // (the serial arm every build shares: the nv read is guarded, adapt_async answers it) - written back
        // from 9 and latched; the second call, once the slots that fit are known, says nothing new
        Ctx c;
        c.batch = 4;
        c.later = 1;
        c.adapt = 1;
        c.given = 9;
        GroupPolicy p = policy_of(c);
        int said = 0;
        GroupsAutoState st{p, c.mtp, c.given, c.batch, said};
        resolve_groups_auto(st);
        check(c.given == 1 && said == 1, "from auto: one group (AdaptAsync) written back and latched");
        resolve_groups_auto(st);
        check(c.given == 1 && said == 1, "the second call with the same answer says nothing new");
        check(c.batch == 4, "the slot count is read, never written");
    }
    {   // resolve_groups_auto: the latch re-says when the next auto answer differs - SAGUARO_BATCH_MTP_SERIAL=1
        // between the calls turns the two-group pipeline into the serial answer (one group); every build shares
        // it (the read is unguarded, and --batch-mtp on keeps the nv arm out on every build)
        env_unset("SAGUARO_BATCH_MTP_SERIAL");
        Ctx c;
        c.batch = 4;
        c.later = 1;
        c.mtp = true;
        c.given = 9;
        GroupPolicy p = policy_of(c);
        int said = 0;
        GroupsAutoState st{p, c.mtp, c.given, c.batch, said};
        resolve_groups_auto(st);
        check(c.given == 2 && said == 2, "from auto, pipelined: two groups written back and latched");
        env_put("SAGUARO_BATCH_MTP_SERIAL", "1");
        resolve_groups_auto(st);
        check(c.given == 1 && said == 1, "the next auto answer differs (serial): re-said, one group");
        env_unset("SAGUARO_BATCH_MTP_SERIAL");
    }
    {   // prompt_pool_of: the moved pool selector (P4 item 1's fifth unit, PLAN-p4-unit-5; the map's R38) - the
        // fallback arm: an empty prompt_pool list answers the engine's pool for every stage index
        env_put("SAGUARO_POOL_SPIN_US", "0");   // the test knob: the pools' workers park without the 20 ms spin
        strata::kernels::cpu::ExpertPool engine(std::vector<int>{}, /*host_works=*/true, /*tasks=*/0);
        std::vector<strata::kernels::cpu::ExpertPool*> prompt_pool;
        PromptPoolState pools{prompt_pool, engine};
        check(prompt_pool_of(pools, 0) == &engine, "an empty prompt_pool list: stage 0 falls back to the engine's pool");
        check(prompt_pool_of(pools, 7) == &engine, "an empty prompt_pool list: any index falls back to the engine's pool");
        {   // the live-reference arm: the state's vector reference sees the push_backs the [&] capture saw - the
            // selector answers the pushed pool from the moment it is pushed, with no rebuild
            strata::kernels::cpu::ExpertPool stage_a(std::vector<int>{}, /*host_works=*/true, /*tasks=*/0);
            strata::kernels::cpu::ExpertPool stage_b(std::vector<int>{}, /*host_works=*/true, /*tasks=*/0);
            check(prompt_pool_of(pools, 0) == &engine, "before the push: still the engine's pool");
            prompt_pool.push_back(&stage_a);
            check(prompt_pool_of(pools, 0) == &stage_a && prompt_pool_of(pools, 1) == &engine,
                  "one push: stage 0's pool answers, stage 1 still falls back");
            prompt_pool.push_back(&stage_b);
            check(prompt_pool_of(pools, 1) == &stage_b && prompt_pool_of(pools, 2) == &engine,
                  "two pushes: stage 1's pool answers, stage 2 (== size) still falls back");
        }
        env_unset("SAGUARO_POOL_SPIN_US");
    }
    {   // stage_quiet: the moved quiet predicate (P4 item 1's sixth unit, PLAN-p4-unit-6; the map's R61) - the
        // truth table: quiet only when neither flag stands, the stage is within the table, and no group is on it
        bool conc = false, read = false;
        std::vector<int> group{ -1, 0, -1 };
        StageQuietState st{conc, read, group};
        check(stage_quiet(st, 0) && !stage_quiet(st, 1) && stage_quiet(st, 2),
              "neither flag stands, the stage is within the table, no group on it: quiet");
        check(!stage_quiet(st, 3), "past the table's range: not quiet (the bounds arm)");
        conc = true;
        check(!stage_quiet(st, 0), "the conc_serving hold: not quiet - the reference sees the write, as the capture did");
        conc = false;
        read = true;
        check(!stage_quiet(st, 0), "the prompt read: not quiet");
        read = false;
        group[1] = -1;
        check(stage_quiet(st, 1), "the group table's own write seen through the reference: stage 1 quiet once its group clears");
    }
    {   // decode_turn: the moved serve-loop turn driver (P4 item 1's seventh unit, PLAN-p4-unit-7; the map's R63) -
        // the truth table: pump(true) failing ends the turn at once; grouped skips the drain loop even with a pipe
        // in flight; otherwise the loop runs while a pipe is in flight, pump(false) failing ending it there
        bool grouped = false;
        std::vector<std::string> calls;
        auto pump = [&](bool may_start) { calls.push_back(may_start ? "pump1" : "pump0"); return true; };
        auto pipe_inflight = [&]() { calls.push_back("inflight"); return false; };
        DecodeTurnState st{grouped, pump, pipe_inflight};
        check(decode_turn(st) && (calls == std::vector<std::string>{"pump1", "inflight"}),
              "no pipe in flight: the turn is one pump(true) and the drain loop's first condition read, done");
        calls.clear();
        grouped = true;
        check(decode_turn(st) && calls.size() == 1 && calls[0] == "pump1",
              "grouped: the drain loop is skipped even with the flag's write after the construction - the reference sees it, as the capture did");
        grouped = false;
    }
    {   // decode_turn's drain loop: a pipe in flight once - pump(true), the loop's first condition read, pump(false)
        // between the two inflight reads, the second read ending the loop
        bool grouped = false;
        std::vector<std::string> calls;
        bool first = true;
        auto pump = [&](bool may_start) { calls.push_back(may_start ? "pump1" : "pump0"); return true; };
        auto pipe_inflight = [&]() { calls.push_back("inflight"); const bool v = first; first = false; return v; };
        DecodeTurnState st{grouped, pump, pipe_inflight};
        check(decode_turn(st) && (calls == std::vector<std::string>{"pump1", "inflight", "pump0", "inflight"}),
              "one group in flight: the drain loop runs while the pipe is, pump(false) between the two inflight reads");
    }
    {   // decode_turn's two failure arms: pump(true) failing ends the turn before the drain loop; pump(false) failing
        // inside it ends the turn there
        bool grouped = false;
        std::vector<std::string> calls;
        auto pump = [&](bool) { calls.push_back("pump1"); return false; };
        auto pipe_inflight = [&]() { calls.push_back("inflight"); return true; };
        DecodeTurnState st{grouped, pump, pipe_inflight};
        check(!decode_turn(st) && calls.size() == 1 && calls[0] == "pump1",
              "pump(true) fails: the turn ends at once - the drain loop never runs");
        bool grouped2 = false;
        std::vector<std::string> calls2;
        auto pump2 = [&](bool may_start) { calls2.push_back(may_start ? "pump1" : "pump0"); return may_start; };
        auto pipe_inflight2 = [&]() { calls2.push_back("inflight"); return true; };   // always in flight
        DecodeTurnState st2{grouped2, pump2, pipe_inflight2};
        check(!decode_turn(st2) && (calls2 == std::vector<std::string>{"pump1", "inflight", "pump0"}),
              "pump(false) fails inside the drain loop: the turn ends there");
    }
    if (g_fail == 0) std::printf("group_policy_test: OK\n");
    return g_fail == 0 ? 0 : 1;
}