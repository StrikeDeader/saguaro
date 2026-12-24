// src/ds4/ds4_pipe_sched.hpp - the pipelined decode's round decisions (SAGUARO_DS4_PIPE, bl41; upstream 1c39385e1):
// given the round's ready conversations, the rows in flight, the oldest in-flight group's size, the minimum and the
// expert cache's tick, the one action the serve loop's round takes - pure, CPU only, shared by src/ds4/ds4_main.cpp
// and tests/ds4_pipe_sched_test.cpp (ds4_ep.hpp's shape)
#pragma once

#include <cstddef>

namespace maya::ds4 {

// the round's action:
//   kDrain  - not pipelined this round (the model does not take pipelined steps, too few conversations at once, or a
//             running request asks for logprobs / a logit_bias): any group in flight is drained first, then the round
//             goes as it would without the setting
//   kTick   - the expert cache's tick is due: this round's ready ones are held (their steps go next round), the groups
//             in flight drained, the tick run (it moves experts the steps may read - with none in flight)
//   kHold   - far fewer ready than the oldest group in flight holds: the ready ones held, that group taken - both
//             then go as even halves next round
//   kSplit  - none in flight: this round's ready ones go as two groups (each half a slot), one taken at once
//   kSubmit - the ready ones submitted (the oldest group keeps its slot's partner free), the older group taken
enum class PipeAction { kDrain, kTick, kHold, kSplit, kSubmit };

// need_n: the conversations ready for their next token this round; in_air: the rows in the groups in flight;
// front_n: the oldest in-flight group's rows (0: none in flight); pipe_min: SAGUARO_DS4_PIPE_MIN (2 or more);
// ready: the model takes pipelined steps (Model::pipe_ready, and no running request with logprobs / a logit_bias);
// tick_due: the expert cache's tick is due (Model::pipe_tick_due)
inline PipeAction pipe_action(size_t need_n, size_t in_air, size_t front_n, int pipe_min, bool ready, bool tick_due) {
    if (!ready || need_n + in_air < (size_t) pipe_min) return PipeAction::kDrain;
    if (tick_due) return PipeAction::kTick;
    if (front_n > 0 && need_n > 0 && need_n + 1 < front_n) return PipeAction::kHold;
    if (front_n == 0) return PipeAction::kSplit;
    return PipeAction::kSubmit;
}

}  // namespace maya::ds4