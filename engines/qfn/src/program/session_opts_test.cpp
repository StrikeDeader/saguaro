// session_opts.hpp: --session-dir-gib's value - "auto" its own, 0 off, else the cap in GiB (>= 1).
#include "saguaro_qfn/program/session_opts.hpp"

#include <cstdio>

using strata::program::kSessionDirGibAuto;
using strata::program::session_dir_gib_parse;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    // "auto" gets its own value - not 0 (0 is off now)
    CHECK(session_dir_gib_parse("auto") == kSessionDirGibAuto);
    CHECK(kSessionDirGibAuto != 0);
    // 0: off - no saves to disk
    CHECK(session_dir_gib_parse("0") == 0);
    // the cap in GiB, as before: clamped to at least 1
    CHECK(session_dir_gib_parse("1") == 1);
    CHECK(session_dir_gib_parse("64") == 64);
    CHECK(session_dir_gib_parse("1024") == 1024);
    CHECK(session_dir_gib_parse("0.5") == 1);      // (atoll reads 0: below 1 stays 1, as before)
    CHECK(session_dir_gib_parse("-3") == 1);       // (not a cap below 1: stays 1)
    CHECK(session_dir_gib_parse("abc") == 1);      // (not a number: 1, as before - never off by accident)
    CHECK(session_dir_gib_parse("") == 1);
    // auto is only the word itself
    CHECK(session_dir_gib_parse("Auto") == 1);
    CHECK(session_dir_gib_parse("auto ") == 1);

    if (fails == 0) std::printf("session_opts_test: ok\n");
    return fails == 0 ? 0 : 1;
}