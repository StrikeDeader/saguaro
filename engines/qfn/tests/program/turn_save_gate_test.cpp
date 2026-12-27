// turn_save_gate.hpp: the rest a turn save waits after an answer ends, and the idle poll that re-ticks it.
#include "saguaro_qfn/program/turn_save_gate.hpp"

#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    using std::chrono::steady_clock;
    const auto t0 = steady_clock::now();
    const auto at = [&](double s) { return t0 + std::chrono::duration_cast<steady_clock::duration>(std::chrono::duration<double>(s)); };
    CHECK(!strata::program::turn_save::rested_for(at(2.9), t0, 3.0));
    CHECK(strata::program::turn_save::rested_for(at(3.0), t0, 3.0));
    CHECK(strata::program::turn_save::rested_for(at(3.1), t0, 3.0));
    CHECK(strata::program::turn_save::rested_for(at(0.0), steady_clock::time_point{}, 3.0));  // never ended: rested
    CHECK(!strata::program::turn_save::rested_for(at(0.0), at(5.0), 3.0));  // a clock going back never rests early
    using strata::program::turn_save::idle_polls;
    CHECK(idle_polls(true, false, false));
    CHECK(idle_polls(false, true, true));    // the #54 case: no other idle work, a session dir with turn saves
    CHECK(!idle_polls(false, true, false));  // turn saves off: no poll for them
    CHECK(!idle_polls(false, false, true));  // no session dir: nothing to capture
    CHECK(!idle_polls(false, false, false));
    if (fails == 0) std::printf("turn_save_gate_test: ok\n");
    return fails == 0 ? 0 : 1;
}
