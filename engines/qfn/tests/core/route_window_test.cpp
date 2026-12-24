// route_window_test.cpp - the window router's gate (saguaro_qfn/core/route_window.hpp): the SAGUARO_ROUTE_WIN
// switch's answer per build and env value, the batched path's predicate, and the startup line's
// route_window_status_of (synthetic: no model, no GPU).
// The window's own routing against the per-token calls is bitwise on a card - route_window_parity's check.
//
//     ctest -R route_window_test
//     (or standalone: g++ -std=c++17 -Wall -Wextra -I include tests/core/route_window_test.cpp -o route_window_test)

#include "saguaro_qfn/core/route_window.hpp"

#include <cstdio>
#include <cstring>

using strata::core::route_window_batched;
using strata::core::route_window_resolve;
using strata::core::route_window_status;
using strata::core::route_window_status_of;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

#if defined(__linux__)
#include <sys/wait.h>
#include <unistd.h>

// The read-once wiring: route_window_on() in a fresh process (execv re-execs this binary), under the env value
// the scenario sets - the switch's name and the build's default both pinned.  The expected answer rides in
// argv, written out per build, not derived from the header (a rename or a flipped default fails here).
namespace {
struct Scenario { const char* name; const char* value; bool expect; };   // value: SAGUARO_ROUTE_WIN, or nullptr to unset

void run_scenario(const Scenario& s) {
    const pid_t pid = fork();
    if (pid == 0) {
        if (s.value != nullptr) setenv("SAGUARO_ROUTE_WIN", s.value, 1); else unsetenv("SAGUARO_ROUTE_WIN");
        const char* expect = s.expect ? "1" : "0";
        char* args[] = {const_cast<char*>("route_window_test"), const_cast<char*>(s.name),
                        const_cast<char*>(expect), nullptr};
        execv("/proc/self/exe", args);   // the kernel resolves the running binary's own path
        _exit(3);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        std::fprintf(stderr, "scenario %s FAILED (rc %d)\n", s.name, WIFEXITED(status) ? WEXITSTATUS(status) : -1);
        ++fails;
    }
}
}  // namespace
#endif

int main(int argc, char** argv) {
    if (argc > 2) {   // a scenario's probe: this process's first route_window_on() call reads the re-exec'd env
        const bool expect = argv[2][0] == '1';
        const bool got = strata::core::route_window_on();
        std::printf("scenario %s: route_window_on() = %d (expected %d)\n", argv[1], got ? 1 : 0, expect ? 1 : 0);
        return got == expect ? 0 : 1;
    }
    // resolve: a gfx906 build keeps the pre-port default (on unless the value starts with '0')
    CHECK(route_window_resolve(nullptr, true));
    CHECK(route_window_resolve("", true));
    CHECK(route_window_resolve("1", true));
    CHECK(route_window_resolve("2", true));
    CHECK(route_window_resolve("off", true));
    CHECK(!route_window_resolve("0", true));
    CHECK(!route_window_resolve("01", true));
    CHECK(route_window_resolve("-1", true));   // only a leading '0' is off on a gfx906 build
    // every other backend: opt-in (on only for a value starting with '1')
    CHECK(!route_window_resolve(nullptr, false));
    CHECK(!route_window_resolve("", false));
    CHECK(route_window_resolve("1", false));
    CHECK(route_window_resolve("11", false));
    CHECK(!route_window_resolve("0", false));
    CHECK(!route_window_resolve("01", false));
    CHECK(!route_window_resolve("2", false));
    CHECK(!route_window_resolve("yes", false));
    CHECK(!route_window_resolve("x1", false));
    // batched: the native BF16 projections on, the native router not taking the shape, no per-token override,
    // and more than one row to route
    CHECK(route_window_batched(true, false, false, 2));
    CHECK(route_window_batched(true, false, false, 8));
    CHECK(!route_window_batched(true, false, false, 1));   // one row: the per-token call
    CHECK(!route_window_batched(true, false, false, 0));
    CHECK(!route_window_batched(false, false, false, 2));  // the projections off: moe_route_window's own fallback
    CHECK(!route_window_batched(true, true, false, 2));    // the native router takes the shape
    CHECK(!route_window_batched(true, false, true, 2));    // SAGUARO_ROUTE_PER_TOKEN set
    CHECK(!route_window_batched(false, true, true, 1));
    // the startup line's predicate (generate.cpp prints route_window_status_of's answer for THIS run's
    // inputs - the model's runtime geometry, SAGUARO_DEC_BATCH, SAGUARO_ROUTE_PER_TOKEN): verify.cpp's
    // branch order, one case per reason
    CHECK(route_window_status_of(true, true, true, false, false, 2) == route_window_status::kActive);
    CHECK(route_window_status_of(true, true, true, false, false, 8) == route_window_status::kActive);
    CHECK(route_window_status_of(false, true, true, false, false, 2) == route_window_status::kSwitchOff);
    CHECK(route_window_status_of(true, false, true, false, false, 2) == route_window_status::kDecBatchOff);
    CHECK(route_window_status_of(true, false, false, true, true, 1) == route_window_status::kDecBatchOff);   // off beats everything but the switch
    CHECK(route_window_status_of(true, true, true, true, false, 2) == route_window_status::kNativeRouterFits);
    CHECK(route_window_status_of(true, true, false, true, true, 1) == route_window_status::kNativeRouterFits); // the native multi-row branch needs no projections flag
    CHECK(route_window_status_of(true, true, false, false, false, 2) == route_window_status::kNoNativeBf16);
    CHECK(route_window_status_of(true, true, true, false, true, 2) == route_window_status::kPerToken);
    CHECK(route_window_status_of(true, true, true, false, false, 1) == route_window_status::kOneRow);
    CHECK(route_window_status_of(true, true, true, false, false, 0) == route_window_status::kOneRow);
    // kActive agrees with the batched gate on every input combination: the line and moe_route_window's gate
    // cannot drift (the H1 review's drift was compiled-vs-runtime geometry at the call site, pinned here too)
    for (int m = 0; m < 32; ++m) {
        const bool win_on = (m & 1) != 0, dec_batch = (m & 2) != 0, native_bf16 = (m & 4) != 0,
                   fits = (m & 8) != 0, per_tok = (m & 16) != 0;
        const route_window_status s = route_window_status_of(win_on, dec_batch, native_bf16, fits, per_tok, 2);
        CHECK((s == route_window_status::kActive) ==
              (win_on && dec_batch && route_window_batched(native_bf16, fits, per_tok, 2)));
    }
#if defined(__linux__)
    // the read-once wiring, one fresh process per env value; the expectation per build
#if defined(SAGUARO_HIP_GFX906)
    const Scenario scenarios[] = {   // a gfx906 build: on by default, '0' the one way off
        {"unset", nullptr, true},
        {"on", "1", true},
        {"off", "0", false},
        {"zero-ish", "01", false},
    };
#else
    const Scenario scenarios[] = {   // every other backend: opt-in
        {"unset", nullptr, false},
        {"on", "1", true},
        {"one-ish", "11", true},
        {"off", "0", false},
        {"other", "2", false},
    };
#endif
    for (const Scenario& s : scenarios) run_scenario(s);
#endif
    if (fails == 0) std::printf("route_window_test: ok\n");
    return fails == 0 ? 0 : 1;
}