// src/turbo/registry.cpp - the turbo registry (P4 item 1's second unit, PLAN-p4-unit-2; the map's M4): generate.cpp's
// file scope R12 moved here verbatim (include/saguaro_qfn/turbo/registry.hpp).  CPU only: no model, no GPU, no device.
// The bodies diffed against the pre-move generate.cpp are byte-identical; the test pins the moved behaviour.

#include "saguaro_qfn/turbo/registry.hpp"

#include "saguaro_qfn/program/repeatable.hpp"   // bl33 --repeatable: the mode's flag the refusals read
#include "saguaro_qfn/program/turbo_skip.hpp"   // the wire value's translation (wire_of / refusal / bar_of)

#include <algorithm>   // std::clamp (turbo_key's drop cap)
#include <cstdio>      // std::fprintf (the refusals, said once)
#include <cstdlib>     // std::getenv / std::atoi / std::atof

namespace strata::turbo {

void turbo_key(Turbo& t, const std::string& key, const char* val) {
    if (key == "turbo_drop") t.drop = std::clamp(std::atoi(val), 0, 9);
    else if (key == "turbo_skip") t.skip = strata::program::turbo_skip::wire_of(val);
}

bool turbo_repick_on() {
    static const bool repick = [] {
        if (strata::program::repeatable()) return false;   // bl33 --repeatable: the router's top-10 stands, never re-picked
        const char* a = std::getenv("SAGUARO_ROUTE_PRIOR");
        const char* b = std::getenv("SAGUARO_ROUTE_RESIDENT");
        return (a && std::atof(a) > 0.0) || (b && std::atof(b) > 0.0);
    }();
    return repick;
}

int turbo_drop_of(const Turbo& t) {
    if (t.drop > 0 && strata::program::repeatable()) {
        static bool said = false;
        if (!said) std::fprintf(stderr, "saguaro serve: turbo drop is off under --repeatable (the run is exact)\n");
        said = true;
        return 0;
    }
    if (t.drop > 0 && turbo_repick_on()) {
        static bool said = false;
        if (!said) std::fprintf(stderr, "saguaro serve: turbo drop is off beside SAGUARO_ROUTE_PRIOR / SAGUARO_ROUTE_RESIDENT\n");
        said = true;
        return 0;
    }
    return t.drop;
}

bool g_turbo_res = false;
int g_turbo_ssd = 0;
std::atomic<int64_t> g_turbo_skip_live{0};
std::atomic<bool> g_turbo_skip_dirty{false};

int turbo_skip_of(const Turbo& t) {
    namespace ts = strata::program::turbo_skip;
    if (t.skip != 0 && strata::program::repeatable()) {
        static bool said = false;
        if (!said) std::fprintf(stderr, "saguaro serve: turbo skip is off under --repeatable (skipping reads the device's "
                                        "usage table; the run is exact)\n");
        said = true;
        return 0;
    }
    switch (ts::refusal(t.skip, turbo_repick_on(), g_turbo_res, g_turbo_ssd)) {
    case 1: {
        static bool said = false;
        if (!said) std::fprintf(stderr, "saguaro serve: turbo skip is off beside SAGUARO_ROUTE_PRIOR / SAGUARO_ROUTE_RESIDENT\n");
        said = true;
        return 0;
    }
    case 2: {
        static bool said = false;
        if (!said) std::fprintf(stderr, "saguaro serve: turbo skip needs the device residency table (the expert cache "
                                        "with its profile): this engine runs the request exact\n");
        said = true;
        return 0;
    }
    case 3: {
        static bool said = false;
        if (!said) std::fprintf(stderr, "saguaro serve: turbo skip=ssd: %s - the request runs exact\n",
                                g_turbo_ssd == 1 ? "this engine holds every expert in RAM, so nothing is read from SSD "
                                                   "(the tier is a no-op)"
                                                 : "this layout has no reliable RAM-tier fact (plain mmap / page cache): "
                                                   "the engine will not guess");
        said = true;
        return 0;
    }
    default:
        return ts::bar_of(t.skip);
    }
}

}  // namespace strata::turbo