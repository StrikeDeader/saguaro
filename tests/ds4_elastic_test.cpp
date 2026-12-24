// ds4_elastic_test: the elastic pool's HIP port arithmetic (src/ds4/ds4_elastic_hip.hpp; no GPU, no CUDA): the
// 2 MiB allocation step a HIP grow asks the driver for (hy4's G15 card fix - the 12-01 sweep's refusal) and the
// whole-backed-prefix grant range (hy4's G16 - the 12-02 card check's refused abutting grant), against the shapes
// the pool's own grow / release / tail take / tail take-back produce: the prefix the G16 grant names is mapped
// whole at every step (grow maps a granule at a time from 0, release gives from the top, the tail is given from
// its top and taken back from its bottom), and it never reaches past a reservation.  Checked against the rules
// the header states, as tests/hy4_elastic_test.cpp pins hy4's el::hip_alloc_step and el::vram_grant_bytes.
#include "../src/ds4/ds4_elastic_hip.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

namespace {

int run() {
    using namespace maya::ds4::elastic;

    // the allocation step: no reported minimum takes the step itself; gfx1201's 4 KiB minimum (and every minimum
    // under the step) rounds up to the 2 MiB floor; a minimum above the step is the step's master
    CHECK(hip_alloc_step(0) == (2ull << 20));
    CHECK(hip_alloc_step(4096) == (2ull << 20));               // (the 12-01 sweep's fix: the card refused the KiB grows)
    CHECK(hip_alloc_step(1ull << 20) == (2ull << 20));
    CHECK(hip_alloc_step(2ull << 20) == (2ull << 20));
    CHECK(hip_alloc_step(4ull << 20) == (4ull << 20));
    CHECK(hip_alloc_step(768ull << 10) == (2304ull << 10));    // (3 x 768 KiB: the least whole number of it at or past 2 MiB)
    for (const uint64_t min : {1ull << 12, 4ull << 10, 1ull << 18, 1ull << 20, 3ull << 19, 1ull << 22, 1ull << 30}) {
        const uint64_t step = hip_alloc_step(min);
        CHECK(step >= (2ull << 20));                           // (never under the floor)
        CHECK(step % min == 0);                                // (a whole number of the driver's minimum)
        CHECK(step < min + (2ull << 20));                      // (and no more than one step's rounding past it)
    }

    // the grant range: the run's offset plus its bytes - bytes from the reservation's base
    CHECK(vram_grant_bytes(0, 2ull << 20) == (2ull << 20));
    CHECK(vram_grant_bytes(3ull << 20, 2ull << 20) == (5ull << 20));
    CHECK(vram_grant_bytes(4ull << 30, 2ull << 20) == (4ull << 30) + (2ull << 20));
    // the reservation's first run (off 0): the prefix and the run's own span are the same call - the form every
    // sweep since G12 shipped, and what tail_alloc's one whole-tail grant is too
    CHECK(vram_grant_bytes(0, 64ull << 20) == (64ull << 20));

    // a conversation's buffer: grow maps a run of granules from the backed line (0, 1, 2, ...), the G16 grant
    // over the run's whole backed prefix reaching exactly the new line and never past the reservation; release
    // gives from the top, one unmap a granule, and the line only falls
    const uint64_t g = 2ull << 20, cap = 64 * g;
    uint64_t backed = 0;
    for (const uint64_t run : {1ull, 3ull, 2ull, 8ull, 50ull}) {
        const uint64_t first = backed;
        const uint64_t to = std::min(cap, first + run * g);
        const uint64_t grant = vram_grant_bytes(first, to - first);
        CHECK(grant == to);                                    // (base-started, granule whole, the new line exact)
        CHECK(grant % g == 0 && grant <= cap && grant >= to - first);
        backed = to;
    }
    CHECK(backed == cap);
    while (backed > 0) backed -= g;                            // (release: the top granule first)
    CHECK(backed == 0);

    // the tail (DS4_ELASTIC_TAKE): el_take gives granules from its top (a = t.lo - G, descending) down to the
    // floor, el_give_back takes them from its bottom (a = t.lo, ascending) - the mapped run is always [0, lo),
    // so every take-back's prefix grant [0, (i + 1) granules) names mapped VA whole, inside the reservation
    const uint64_t n = 48;                                     // (a 96 MiB tail: 48 granules)
    uint64_t lo = n * g;
    const uint64_t fl = 5 * g;                                 // (the take's floor: granules 47..5 given)
    while (lo >= fl + g) lo -= g;
    CHECK(lo == fl);
    for (uint64_t a = lo; a < n * g; a += g) {
        const uint64_t i = a / g;
        const uint64_t grant = vram_grant_bytes(i * g, g);
        CHECK(grant == (i + 1) * g);                           // (the prefix reaches the granule just mapped)
        CHECK(grant <= n * g && grant % g == 0);               // (never past the reservation, granule whole)
        CHECK(i + 1 <= n);                                     // (the granule below it stands mapped: [0, a) was)
    }

    return 0;
}

}  // namespace

int main() {
    const int rc = run();
    std::printf("ds4_elastic_test: %s\n", rc ? "FAILED" : "ok");
    return rc;
}