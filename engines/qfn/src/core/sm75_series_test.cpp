// src/core/sm75_series_test.cpp - the sm_75 series default table (sm75_series.hpp): on by default on a compute-7.5
// card, off with SAGUARO_SM75_PERF=0, and every own switch still wins in both directions.  No GPU: the card is the
// (major, minor) pair the callers pass; SAGUARO_EMULATE_CC is exercised through the same code path.  Each scenario
// re-runs this binary with its own environment (the switches are read-once statics, as in the engine).
#include "saguaro_qfn/core/sm75_series.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace {
const char* kOwn = "K1_TEST_SWITCH";   // a stand-in author switch handed to sm75_switch()

int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++fails; }
}

// one scenario per exec'd run: env -> the table an engine on each card answers with
void scenario_default() {
    check(strata::sm75_series(), "unset SAGUARO_SM75_PERF: the series is on");
    check(strata::is_sm75(7, 5), "7.5 is a Turing card");
    check(!strata::is_sm75(7, 0) && !strata::is_sm75(7, 2), "Volta is not");
    check(!strata::is_sm75(6, 1) && !strata::is_sm75(6, 0), "Pascal is not");
    check(!strata::is_sm75(8, 6) && !strata::is_sm75(12, 0), "Ampere / Blackwell are not");
    check(strata::sm75_default(7, 5), "sm_75: a bitwise series kernel defaults ON (K1)");
    check(!strata::sm75_default(7, 0), "sm_70 keeps its own path");
    check(!strata::sm75_default(6, 1), "sm_61 keeps its own path");
    check(!strata::sm75_default(8, 6), "sm_86 is untouched by the series");
    check(!strata::sm75_default(12, 0), "sm_120 is untouched by the series");
    check(strata::sm75_switch(kOwn, 7, 5), "an own switch unset follows the series: on on 7.5");
    check(!strata::sm75_switch(kOwn, 7, 0), "an own switch stays off on a non-Turing card");
    check(!strata::sm75_switch(kOwn, 8, 6), "an own switch stays off on sm_86");
}

void scenario_perf0() {
    check(!strata::sm75_series(), "SAGUARO_SM75_PERF=0: the series is off");
    check(!strata::sm75_default(7, 5), "sm_75: the series' kernels are off again");
    check(!strata::sm75_switch(kOwn, 7, 5), "an own switch unset follows it: off");
    setenv(kOwn, "1", 1);
    check(strata::sm75_switch(kOwn, 7, 5), "the own switch =1 still wins over PERF=0 on 7.5");
    check(!strata::sm75_switch(kOwn, 7, 0), "and =1 still never leaves the 7.5 card");
}

void scenario_perf1() {
    check(strata::sm75_series(), "SAGUARO_SM75_PERF=1: on, as the default now is");
    check(strata::sm75_default(7, 5), "sm_75 on with =1 too");
    setenv(kOwn, "0", 1);
    check(!strata::sm75_switch(kOwn, 7, 5), "the own switch =0 wins over PERF=1 on 7.5");
}

void scenario_own() {
    // the K1 default with the own switch's precedence on a 7.5 card (PERF stays unset, as for a live T4 box)
    check(strata::sm75_default(7, 5), "sm_75 default on");
    setenv(kOwn, "0", 1);
    check(!strata::sm75_switch(kOwn, 7, 5), "own =0 turns one kernel off while the series is on");
    setenv(kOwn, "2", 1);
    check(strata::sm75_switch(kOwn, 7, 5), "own =2 (anything but 0) on");
}

void scenario_emulate() {
    check(strata::sm75_series(), "the series is on");
    check(strata::is_sm75(8, 6), "SAGUARO_EMULATE_CC=75: an sm_86 card answers 7.5");
    check(strata::sm75_default(8, 6), "so the series runs on the 75-virtual card by default too");
    check(strata::sm75_switch(kOwn, 8, 6), "and the own switches follow it there");
    check(strata::sm75_default(7, 5), "a real 7.5 pair still answers 7.5 under the emulation");
}

void scenario_emulate_off() {
    setenv("SAGUARO_SM75_PERF", "0", 1);   // the note in the header: a 75-virtual run without the series sets =0
    check(!strata::sm75_default(8, 6), "EMULATE_CC=75 + PERF=0: the emulated card runs the generic path");
}

void scenario_emulate86() {
    check(!strata::is_sm75(7, 5), "SAGUARO_EMULATE_CC=86: a 7.5 pair is not Turing anymore");
    check(!strata::sm75_default(7, 5), "and the series does not answer for it");
    check(!strata::sm75_default(8, 6), "the emulated 8.6 is not Turing either");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) {   // a scenario run: the environment was set by the parent before exec
        const std::string s = argv[1];
        if (s == "default") scenario_default();
        else if (s == "perf0") scenario_perf0();
        else if (s == "perf1") scenario_perf1();
        else if (s == "own") scenario_own();
        else if (s == "emulate75") scenario_emulate();
        else if (s == "emulate75_off") scenario_emulate_off();
        else if (s == "emulate86") scenario_emulate86();
        else { std::fprintf(stderr, "unknown scenario: %s\n", s.c_str()); return 2; }
        return fails ? 1 : 0;
    }

    struct Case {
        const char* name;
        const char* perf;      // SAGUARO_SM75_PERF, or nullptr to unset
        const char* own;       // the own-switch stand-in, or nullptr to unset
        const char* emulate;   // SAGUARO_EMULATE_CC, or nullptr to unset
    };
    const Case cases[] = {
        {"default", nullptr, nullptr, nullptr},
        {"perf0", "0", nullptr, nullptr},
        {"perf1", "1", nullptr, nullptr},
        {"own", nullptr, nullptr, nullptr},
        {"emulate75", nullptr, nullptr, "75"},
        {"emulate75_off", nullptr, nullptr, "75"},
        {"emulate86", nullptr, nullptr, "86"},
    };
    int rc = 0;
    for (const Case& c : cases) {
        const pid_t pid = fork();
        if (pid == 0) {
            if (c.perf) setenv("SAGUARO_SM75_PERF", c.perf, 1); else unsetenv("SAGUARO_SM75_PERF");
            if (c.own) setenv(kOwn, c.own, 1); else unsetenv(kOwn);
            if (c.emulate) setenv("SAGUARO_EMULATE_CC", c.emulate, 1); else unsetenv("SAGUARO_EMULATE_CC");
            char* args[] = {const_cast<char*>("sm75_series_test"), const_cast<char*>(c.name), nullptr};
            execv("/proc/self/exe", args);   // the kernel resolves the running binary's own path
            _exit(3);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            std::fprintf(stderr, "scenario %s FAILED (rc %d)\n", c.name, WIFEXITED(status) ? WEXITSTATUS(status) : -1);
            ++rc;
        }
    }
    std::printf(rc ? "sm75_series_test: %d scenario(s) FAILED\n" : "sm75_series_test: OK\n", rc);
    return rc ? 1 : 0;
}
