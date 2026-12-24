// engines/qfn/tests/core/grid_pad_test.cpp - the GRID_PAD port's off-card half (no GPU needed): the switch, the
// device-geometry wave slots and the pad rule of include/saguaro_qfn/kernels/grid_pad.hpp (Strata #2492 port).
// The on-card half (the padded launches computing the same bits, and the A/B's decode tok/s) is owed on mortar -
// REPORT-port-grid-pad.md lists the arms.
#include "saguaro_qfn/kernels/grid_pad.hpp"

#include <cstdio>
#include <cstdlib>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static void unset(const char* k) {
#if defined(_WIN32)
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}
static void put(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

int main() {
    using namespace strata::kernels;
    // the switch: SAGUARO_GRID_PAD=1 only, default off (the port ships opt-in until the card A/B proves it)
    unset("SAGUARO_GRID_PAD");
    CHECK(!grid_pad_on());
    put("SAGUARO_GRID_PAD", "0");
    CHECK(!grid_pad_on());
    put("SAGUARO_GRID_PAD", "2");
    CHECK(!grid_pad_on());
    put("SAGUARO_GRID_PAD", "");
    CHECK(!grid_pad_on());
    put("SAGUARO_GRID_PAD", "1");
    CHECK(grid_pad_on());
    put("SAGUARO_GRID_PAD", "11");
    CHECK(grid_pad_on());   // "1" and anything starting with it
    unset("SAGUARO_GRID_PAD");

    // the wave slots: the device's own geometry, and a refusal when any input is missing or absurd
    CHECK(grid_pad_slots(64, 2048, 32) == 64u * 64u);      // 64 CUs, 64 wavefronts a CU: 4096 slots
    CHECK(grid_pad_slots(64, 1536, 64) == 64u * 24u);
    CHECK(grid_pad_slots(0, 2048, 32) == 0);
    CHECK(grid_pad_slots(64, 0, 32) == 0);
    CHECK(grid_pad_slots(64, 2048, 0) == 0);
    CHECK(grid_pad_slots(-1, 2048, 32) == 0);
    CHECK(grid_pad_slots(64, 16, 32) == 0);                // fewer threads than a wavefront: no slots
    CHECK(grid_pad_slots(1 << 25, 2048, 32) == 0x3fffffffu);   // clamped, never wraps

    // the pad rule (window 2, the default): a grid exactly on a multiple or within `window` below one is padded
    // past it; every other grid keeps its geometry
    CHECK(grid_pad_blocks(0, 100) == 0);
    CHECK(grid_pad_blocks(50, 0) == 50);                   // unknown geometry: never pad
    CHECK(grid_pad_blocks(50, 100) == 50);                 // halfway to the first multiple: not near
    CHECK(grid_pad_blocks(97, 100) == 97);                 // three below the multiple: not near
    CHECK(grid_pad_blocks(98, 100) == 103);                // two below (window): 100 + window + 1
    CHECK(grid_pad_blocks(99, 100) == 103);                // one below: the same landing
    CHECK(grid_pad_blocks(100, 100) == 103);               // exactly on: past it, not onto it
    CHECK(grid_pad_blocks(200, 100) == 203);
    CHECK(grid_pad_blocks(198, 100) == 203);
    CHECK(grid_pad_blocks(250, 100) == 250);               // halfway: far from any multiple
    // the bound: a padded launch never adds more than one slot plus window + 1 workgroups (here far under it)
    for (unsigned blocks = 1; blocks <= 400; ++blocks) {
        const unsigned padded = grid_pad_blocks(blocks, 100);
        CHECK(padded >= blocks);
        CHECK(padded - blocks <= 100 + 2 + 1);
        CHECK(padded == blocks || padded % 100 == (2 + 1) % 100);   // padded lands window + 1 past a multiple
        CHECK(blocks < 100 || padded <= blocks + 100);
    }
    // a real decode shape: 8192 output rows, two rows a block, 4096 slots - on the multiple, and the grids one and
    // two blocks (the window) below it, all land at the same padded grid (the point of padding PAST the multiple)
    CHECK(grid_pad_blocks(4096, 4096) == 4099);
    CHECK(grid_pad_blocks(4095, 4096) == 4099);
    CHECK(grid_pad_blocks(4094, 4096) == 4099);
    CHECK(grid_pad_blocks(4093, 4096) == 4093);            // three below: past the window, unchanged
    // a small slot count keeps the rule (window may exceed the slack: everything near is padded, the grid below
    // one slot included - 2 blocks sit one below the 3-slot multiple)
    CHECK(grid_pad_blocks(3, 3) == 6);
    CHECK(grid_pad_blocks(2, 3) == 6);
    CHECK(grid_pad_blocks(1, 5) == 1);                     // four below the first multiple: not near
    CHECK(grid_pad_blocks(4, 5) == 8);                     // one below: 5 + window + 1

    std::printf(fails ? "grid_pad_test: %d FAILURES\n" : "grid_pad_test: ok\n", fails);
    return fails ? 1 : 0;
}