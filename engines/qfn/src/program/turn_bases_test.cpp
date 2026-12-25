// turn_bases_test.cpp - which leading positions a turn save may leave out (turn_bases.hpp).
#include "saguaro_qfn/program/turn_bases.hpp"

#include <cstdio>
#include <cstdlib>

static int checks = 0;
static void check(bool ok, const char* what) {
    ++checks;
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
}

int main() {
    strata::program::TurnBases b;
    check(b.same_as(1) == -1, "nothing captured: no base");
    b.captured(1, 3000);
    check(b.same_as(1) == 3000, "all of a capture stands while nothing is written");
    b.wrote(3000);
    b.captured(2, 3400);
    b.wrote(3400);
    check(b.same_as(1) == 3000 && b.same_as(2) == 3400, "turns that only add leave both whole");

    // the client sent the reply back in other words: the turn goes on from 2900.  Its save is dropped, the next turn adds
    // from 5000 - capture 1's file still holds the old reply from 2900 on
    b.wrote(2900);
    b.captured(3, 5000);
    b.wrote(5000);
    check(b.same_as(3) == 5000, "the last capture stands whole");
    check(b.same_as(1) == 2900 && b.same_as(2) == 2900, "a dropped turn's rewrite still counts against an older base");

    b.settle(2);
    check(b.same_as(1) == -1 && b.same_as(2) == 2900 && b.size() == 2, "older captures go");
    b.clear();
    check(b.size() == 0, "another conversation: none");
    std::printf("turn_bases_test: %d checks\n", checks);
    return 0;
}
