// PLAN-solo-loop-removal step 2 / GitHub #35: the admission queue's take - a picture admission's line stays queued
// for adm_run's own step instead of joining the reads beside the slots, where its embeddings, its positions and its
// keys would be dropped (include/saguaro_qfn/program/admit_queue.hpp).
//
// The case it was written for: adm_multi_run leaves a BGENI line for adm_run's own step, but both of its tests
// compared with "\x01BGENI " - and a C hex escape takes every hex digit that follows it, so "\x01B" is the single
// byte 0x1B and neither test ever matched.  With other requests running the picture prompt was read through the
// queued pieces: the model saw no picture (a red one came back "majoritairement blanche").  Every case below is
// the queue's own decision on a line, and the last group pins the byte the split literal really is.
#include "saguaro_qfn/program/admit_queue.hpp"

#include <cstdio>
#include <cstdlib>
#include <deque>
#include <string>

using strata::program::admit_queue::kRead;
using strata::program::admit_queue::kRefused;
using strata::program::admit_queue::picture;
using strata::program::admit_queue::takes;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
std::string mark(char m, const std::string& rest) { return std::string(1, m) + rest; }
}  // namespace

int main() {
    const std::string bgeni = mark(kRead, "BGENI 3 4096 1 0 img_keys=1,2");
    const std::string bgen = mark(kRead, "BGEN 3 4096 1 0");
    const std::string refused = mark(kRefused, "BGENI 3 4096 1 0");

    // the reported case: the picture's line is the one the queue leaves alone
    check(picture(bgeni), "a marked BGENI line is a picture admission's");
    check(!takes(bgeni), "a picture admission's line does not join the reads beside the slots");
    check(takes(bgen), "a marked BGEN line is the run's");
    check(!takes(refused), "a refused line is never the run's");
    check(!takes(mark(kRefused, "GEN 3")), "an old-way request's line is not the run's either");
    check(!picture(mark(kRefused, "BGENI 3 4096 1 0")), "a refusal is not a picture admission's");
    check(!picture("BGENI 3 4096 1 0"), "an unmarked line is not the queue's");
    check(!picture(""), "the empty line is none of them");
    check(!takes(""), "an empty line is not the run's");

    // the trap the bug was: the byte 0x1B.  An unsplit "\x01BGENI " is "\x1BGENI ", so a line whose first byte is
    // 0x1B and whose text then reads "GENI " must NOT be taken for a picture admission's - the predicate keys on
    // the mark and the word, not on the escape's bytes.
    const std::string escaped = std::string("\x1B") + "GENI 3 4096 1 0";
    check(!picture(escaped), "the byte 0x1B followed by \"GENI \" is no picture admission's line");
    check(!takes(escaped), "nor does it join the reads beside the slots");

    // the queue itself: adm_multi_run's head loop takes the marked lines off the front and stops at the picture's,
    // which stays where it is for adm_run's own step (the loop's own condition, in_mu held)
    {
        std::deque<std::string> q{bgen, bgeni, bgen, mark(kRefused, "GEN 3"), bgen};
        std::deque<std::string> fresh;
        while (!q.empty() && !q.front().empty() && q.front()[0] == kRead) {
            if (picture(q.front())) break;
            fresh.push_back(q.front().substr(1));
            q.pop_front();
        }
        check(fresh.size() == 1 && fresh[0] == "BGEN 3 4096 1 0", "the read ahead of the picture's line is taken");
        check(q.size() == 4 && q.front() == bgeni, "the picture's line stays at the front of the queue");
        // ... and the loop's "more": it must not keep going for a line that waits
        check(!takes(q.front()), "the head the loop stopped at does not keep it going");
        // a queue whose head is the picture's takes nothing and keeps it
        std::deque<std::string> q2{bgeni, bgen};
        check(!takes(q2.front()), "a picture admission's line at the head takes nothing");
    }

    // the marks are the bytes adm_decide writes, and the split literal is the bytes the queue really holds
    check(static_cast<unsigned char>(kRead) == 0x01, "the read mark is the byte 0x01");
    check(static_cast<unsigned char>(kRefused) == 0x02, "the refusal mark is the byte 0x02");
    {
        const std::string lit = "\x01" "BGENI ";
        check(lit.size() == 7, "the split literal is seven bytes: the mark and \"BGENI \"");
        check(static_cast<unsigned char>(lit[0]) == 0x01 && lit.compare(1, 6, "BGENI ") == 0,
              "the split literal's bytes are 0x01 then BGENI space - not the one byte 0x1B");
        check(picture(lit + "3 4096 1 0"), "and it matches the line the queue holds");
    }

    std::printf("admit_queue_test: %d checks\n", checks);
    return 0;
}