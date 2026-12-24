// include/saguaro_qfn/program/admit_queue.hpp - PLAN-solo-loop-removal step 2: the admission queue's marks, and the one
// test the queue's take makes on them (header-only: string arithmetic, no device state, no environment).
//
// The queue (in_lines) holds the admission lines the engine has not taken yet.  adm_decide marks each with its
// answer in front - \x01 for a read, \x02 for a refusal - and a run beside the slots takes the \x01 ones off as
// its pieces.  A PICTURE admission is the one exception: its read owns the position table while it runs (the
// (t, h, w) of its cells are that read's alone), so its line stays queued for adm_run's own step instead of
// joining the reads beside the slots, where its embeddings, its positions and its keys would be dropped.
//
// The literal below is SPLIT on purpose (GitHub #35): a C hex escape takes every hex digit that follows it, so
// "\x01B" is the single byte 0x1B and an unsplit "\x01BGENI " is "\x1BGENI " - a test that never matches, which
// is how a picture prompt came to be read through the queued pieces.  "\x02" "BGEN " a few hundred lines from
// here is split the same way.  tools/lint/hex_escape_lint.py keeps the class out of the sources.
#pragma once

#include <cstddef>
#include <string>

namespace strata::program::admit_queue {

/// The mark in front of a line the run may take (adm_decide's answer).  A refusal carries '\x02' and is never
/// the run's.
inline constexpr char kRead = '\x01';
inline constexpr char kRefused = '\x02';

/// A marked line is a picture admission's (BGENI): it stays queued for adm_run's own step.  `l` is the whole
/// queued line, mark included.
inline bool picture(const std::string& l) {
    return l.rfind("\x01" "BGENI ", 0) == 0;
}

/// The queue's take (adm_multi_run's head loop, in_mu held): a queued line joins the reads beside the slots when
/// it is marked for a read and is not a picture admission's.
inline bool takes(const std::string& l) {
    return !l.empty() && static_cast<unsigned char>(l[0]) == static_cast<unsigned char>(kRead) && !picture(l);
}

}  // namespace strata::program::admit_queue