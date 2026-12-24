// tests/ds4_pipe_sched_test.cpp - the pipelined decode's round decisions (SAGUARO_DS4_PIPE, bl41; upstream
// 1c39385e1): the two-group scheduler's action for every shape of a round - the minimum's bar, the expert cache's
// tick's precedence, the hold-then-even-halves rule, the split and the submit - through src/ds4/ds4_pipe_sched.hpp
// (ds4_ep_test.cpp's shape: pure functions, no GPU, no CUDA).
#include "../src/ds4/ds4_pipe_sched.hpp"

#include <cstdio>
#include <initializer_list>

using maya::ds4::pipe_action;
using maya::ds4::PipeAction;

static int g_fail = 0;
#define EXPECT(cond, msg, ...)                                                                    \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__);   \
            ++g_fail;                                                                             \
        }                                                                                         \
    } while (0)

static void test_off_and_under() {
    // the model does not take pipelined steps (the setting off, or a gate of pipe_ready refuses): drain, whatever
    EXPECT(pipe_action(4, 0, 0, 4, false, false) == PipeAction::kDrain, "not ready: drain");
    EXPECT(pipe_action(4, 4, 4, 4, false, true) == PipeAction::kDrain, "not ready, a tick due too: drain");
    EXPECT(pipe_action(0, 0, 0, 4, true, false) == PipeAction::kDrain, "nothing ready, nothing in flight: drain");
    // under the minimum (4 at once): drain - the drafter's drafts fit a round with fewer
    EXPECT(pipe_action(3, 0, 0, 4, true, false) == PipeAction::kDrain, "3 ready of a minimum of 4: drain");
    EXPECT(pipe_action(1, 2, 2, 4, true, false) == PipeAction::kDrain, "1 ready + 2 in flight of 4: drain");
    EXPECT(pipe_action(3, 0, 0, 4, true, true) == PipeAction::kDrain, "under the minimum the tick waits: drain");
    // the bar itself: 4 at once engages
    EXPECT(pipe_action(4, 0, 0, 4, true, false) == PipeAction::kSplit, "4 ready of 4, none in flight: two groups");
    EXPECT(pipe_action(2, 2, 2, 4, true, false) == PipeAction::kSubmit, "2 ready + 2 in flight of 4: submit");
    // a minimum of 2 (SAGUARO_DS4_PIPE_MIN=2, measured: 2 at once is slower than the drafter's rounds - the default
    // stays 4, but the setting allows it)
    EXPECT(pipe_action(1, 1, 1, 2, true, false) == PipeAction::kSubmit, "a minimum of 2: 1 + 1 engages");
    EXPECT(pipe_action(1, 0, 0, 2, true, false) == PipeAction::kDrain, "a minimum of 2: one alone is still under it");
}

static void test_tick() {
    // the expert cache's tick is due (and enough at once): the ready ones held, the groups drained, the tick run -
    // ahead of the hold / split / submit shapes
    EXPECT(pipe_action(4, 0, 0, 4, true, true) == PipeAction::kTick, "the bar and a tick due: tick");
    EXPECT(pipe_action(1, 3, 3, 4, true, true) == PipeAction::kTick, "a tick due beats the hold shape");
    EXPECT(pipe_action(2, 2, 1, 4, true, true) == PipeAction::kTick, "a tick due beats the submit shape");
}

static void test_hold() {
    // far fewer ready than the oldest in-flight group holds: held, that group taken - both then go as even halves.
    // 1 ready beside a group of 3: 1 + 1 < 3
    EXPECT(pipe_action(1, 3, 3, 4, true, false) == PipeAction::kHold, "1 ready beside a group of 3: hold");
    EXPECT(pipe_action(1, 4, 3, 4, true, false) == PipeAction::kHold, "1 ready beside 1 + 3 in flight: hold");
    EXPECT(pipe_action(2, 4, 3, 4, true, false) == PipeAction::kSubmit,
           "2 ready beside a group of 3: 2 + 1 = 3, not under it: submit");
    // the boundary: need + 1 == front submits (the two then go as 2 + (front - need) - not even, but close enough)
    EXPECT(pipe_action(2, 3, 3, 4, true, false) == PipeAction::kSubmit, "need + 1 == front: submit");
    EXPECT(pipe_action(3, 3, 3, 4, true, false) == PipeAction::kSubmit, "need + 1 > front: submit");
    // nothing ready, a group in flight at the bar: submit - the caller takes it without submitting (its tokens are
    // picked); under the bar (0 + 3 of 4) the round drains as any other
    EXPECT(pipe_action(0, 4, 4, 4, true, false) == PipeAction::kSubmit, "nothing ready, the bar met: take the group");
    EXPECT(pipe_action(0, 3, 3, 4, true, false) == PipeAction::kDrain, "nothing ready, under the bar: drain");
    // two groups in flight: the oldest's size decides (the second waits its turn)
    EXPECT(pipe_action(1, 5, 3, 4, true, false) == PipeAction::kHold, "1 ready beside 3 + 2: hold on the oldest");
}

static void test_split_and_submit() {
    // none in flight at the bar: the ready ones as two groups (each half a slot), one taken at once
    EXPECT(pipe_action(4, 0, 0, 4, true, false) == PipeAction::kSplit, "4 ready, none in flight: split");
    EXPECT(pipe_action(5, 0, 0, 4, true, false) == PipeAction::kSplit, "5 ready: split (2 + 3)");
    EXPECT(pipe_action(2, 0, 0, 2, true, false) == PipeAction::kSplit, "a minimum of 2: 1 + 1 splits");
    // a group in flight and enough ready: submit this round's, take the older's
    EXPECT(pipe_action(4, 2, 2, 4, true, false) == PipeAction::kSubmit, "4 ready + 2 in flight: submit");
    EXPECT(pipe_action(2, 2, 2, 4, true, false) == PipeAction::kSubmit, "2 + 2: submit");
}

static void test_sweep_invariants() {
    // every shape of a round: the action follows the rule, and each one's own invariant holds
    for (size_t need = 0; need <= 6; ++need)
        for (size_t in_air = 0; in_air <= 6; ++in_air)
            for (size_t front = 0; front <= in_air; ++front) {
                if ((front == 0) != (in_air == 0)) continue;   // (a group in flight always has an oldest)
                for (bool ready : {false, true})
                    for (bool tick : {false, true}) {
                        const PipeAction a = pipe_action(need, in_air, front, 4, ready, tick);
                        const bool at_least = ready && need + in_air >= 4;
                        if (!at_least) {
                            EXPECT(a == PipeAction::kDrain, "sweep: under the bar or not ready drains (%zu %zu %zu)",
                                   need, in_air, front);
                            continue;
                        }
                        if (tick) {
                            EXPECT(a == PipeAction::kTick, "sweep: a tick due at the bar ticks");
                            continue;
                        }
                        if (front == 0) {
                            EXPECT(a == PipeAction::kSplit, "sweep: at the bar, none in flight splits");
                            EXPECT(need >= 2, "sweep: a split's first half is never empty (need %zu)", need);
                            continue;
                        }
                        if (need == 0) {
                            EXPECT(a == PipeAction::kSubmit, "sweep: at the bar, nothing ready takes the group");
                            continue;
                        }
                        if (need + 1 < front) {
                            EXPECT(a == PipeAction::kHold, "sweep: far fewer ready than the group holds");
                            continue;
                        }
                        EXPECT(a == PipeAction::kSubmit, "sweep: the rest submits");
                    }
            }
}

int main() {
    test_off_and_under();
    test_tick();
    test_hold();
    test_split_and_submit();
    test_sweep_invariants();
    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_pipe_sched_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("ds4_pipe_sched_test: all checks passed\n");
    return 0;
}