// src/turbo/registry_test.cpp - P4 item 1's second unit: the turbo registry moved out of generate.cpp
// (include/saguaro_qfn/turbo/registry.hpp - the map's R12: the Turbo struct, turbo_key / turbo_repick_on /
// turbo_drop_of / turbo_skip_of and the g_turbo_* layout globals).  CPU only: no model, no GPU, no device.
// The bodies moved verbatim, so the test pins the moved behaviour.
#include "saguaro_qfn/turbo/registry.hpp"

#include "saguaro_qfn/program/repeatable.hpp"   // the mode's flag the refusals read (set and restored here)

#include <cstdio>
#include <string>

using namespace strata::turbo;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; }
}
}  // namespace

int main() {
    {   // Turbo: the request is exact unless it asked for a cut (off() is the struct's one method)
        Turbo t;
        check(t.drop == 0 && t.skip == 0 && t.off(), "a default Turbo is exact (off)");
        t.drop = 3;
        check(!t.off(), "a drop makes the Turbo lossy");
        t.drop = 0;
        t.skip = 2;
        check(!t.off(), "a skip makes the Turbo lossy");
    }
    {   // turbo_key: the request line's two keys, and nothing else touches the Turbo
        Turbo t;
        turbo_key(t, "turbo_drop", "3");
        check(t.drop == 3 && t.skip == 0, "turbo_drop parses to the drop");
        turbo_key(t, "turbo_drop", "99");
        check(t.drop == 9, "turbo_drop clamps at 9 (the router's k is 10)");
        turbo_key(t, "turbo_drop", "-1");
        check(t.drop == 0, "turbo_drop clamps at 0");
        turbo_key(t, "turbo_drop", "abc");
        check(t.drop == 0, "turbo_drop of a non-number reads 0");
        turbo_key(t, "turbo_skip", "ram");
        check(t.skip == 2 && t.drop == 0, "turbo_skip=ram is the wire's 2");
        turbo_key(t, "turbo_skip", "ssd");
        check(t.skip == 1, "turbo_skip=ssd is the wire's 1");
        turbo_key(t, "turbo_skip", "garbage");
        check(t.skip == 0, "an unknown skip value reads off");
        turbo_key(t, "temperature", "0.7");
        check(t.drop == 0 && t.skip == 0, "any other key leaves the Turbo alone");
    }
    {   // turbo_repick_on: the default arm - no SAGUARO_ROUTE_PRIOR/RESIDENT in the environment and
        // --repeatable off, the re-pick is off.  (The answer is a process-once static: the env arms are
        // read at the first call and cannot be re-armed here; refusal()'s repick gate itself is pinned
        // by tests/program/turbo_skip_map_test.cpp.)
        check(!turbo_repick_on(), "turbo_repick_on is off by default");
    }
    {   // turbo_drop_of: with the re-pick and --repeatable off, the request's drop routes as given
        check(turbo_drop_of(Turbo{}) == 0, "no drop routes exact");
        Turbo t;
        t.drop = 3;
        check(turbo_drop_of(t) == 3, "the drop routes as given");
        t.drop = 9;
        check(turbo_drop_of(t) == 9, "the cap routes as given");
    }
    {   // turbo_drop_of / turbo_skip_of under --repeatable: the cut is refused (the run is exact)
        strata::program::set_repeatable(true);
        Turbo t;
        t.drop = 3;
        t.skip = 2;
        check(turbo_drop_of(t) == 0, "the drop is off under --repeatable");
        check(turbo_skip_of(t) == 0, "the skip is off under --repeatable");
        check(turbo_drop_of(Turbo{}) == 0, "an exact request stays exact under --repeatable");
        strata::program::set_repeatable(false);
    }
    {   // turbo_skip_of: the layout's facts decide the bar (refusal()'s order, as turbo_skip.hpp says them)
        Turbo t;
        check(turbo_skip_of(t) == 0, "no skip routes off (bar 0)");
        t.skip = 2;   // the wire's ram
        check(turbo_skip_of(t) == 0, "ram without the device residency table runs exact (refusal 2)");
        g_turbo_res = true;
        check(turbo_skip_of(t) == 1, "ram with the residency table routes on the VRAM bar (1)");
        t.skip = 1;   // the wire's ssd
        g_turbo_ssd = 0;
        check(turbo_skip_of(t) == 0, "ssd with no reliable RAM-tier fact runs exact (refusal 3)");
        g_turbo_ssd = 1;
        check(turbo_skip_of(t) == 0, "ssd with the whole model in RAM runs exact (refusal 3)");
        g_turbo_ssd = 2;
        check(turbo_skip_of(t) == 2, "ssd where the RAM tier mirrors runs on bar 2");
        g_turbo_res = false;
        g_turbo_ssd = 0;
    }
    {   // the moved globals are the engine's: writable and readable through the library's declarations
        g_turbo_skip_live.store(2, std::memory_order_relaxed);
        g_turbo_skip_dirty.store(true, std::memory_order_relaxed);
        check(g_turbo_skip_live.load(std::memory_order_relaxed) == 2, "g_turbo_skip_live round-trips");
        check(g_turbo_skip_dirty.load(std::memory_order_relaxed), "g_turbo_skip_dirty round-trips");
        g_turbo_skip_live.store(0, std::memory_order_relaxed);
        g_turbo_skip_dirty.store(false, std::memory_order_relaxed);
    }
    if (g_fail == 0) std::printf("registry_test: OK\n");
    return g_fail == 0 ? 0 : 1;
}