// src/ds4/ds4_elastic_hip.hpp - the elastic pool's HIP port arithmetic, pure - no CUDA, no HIP, no device
// (PLAN-bl22-ds4-elastic-hip): the allocation step a HIP grow asks the driver for (hy4's G15 card fix, the rule
// src/hy4/hy4_elastic.hpp, src/ling/ling_elastic.hpp and src/core/glm_multi.cu each carry their own copy of) and
// the range a HIP access grant covers (hy4's G16: the reservation's whole backed prefix from its base).  The HIP
// branch of ds4_elastic.hpp uses both; the CUDA branch grants every granule's own span as it always did and uses
// neither.  Pinned on CPU by tests/ds4_elastic_test.cpp, as hy4's el::hip_alloc_step and el::vram_grant_bytes are
// pinned by tests/hy4_elastic_test.cpp.
#pragma once

#include <cstdint>

namespace maya::ds4::elastic {

// (G15) the allocation step a HIP grow asks the driver for, from the granularity the driver reports as its
// MINIMUM: at least 2 MiB, rounded up to a whole number of the minimum.  hy4's G15 (src/hy4/hy4_elastic.hpp),
// the same rule ling's and GLM's HIP ports use: gfx1201 (the RX 9070 XT) reports a 4 KiB minimum while the RDNA 4
// driver's backing pages are coarser than what it reports, and the 12-01 sweep's card refused the sub-megabyte
// grows that minimum produced - the only AMD code that ever runs this API (QFN's chunks, ik2's units, hy4's and
// GLM's grows) asks in 2 MiB steps or coarser.  A step of at least 1 MiB also keeps a grow's message honest:
// grows map whole granules, so a grow that maps anything maps at least 1 MiB - never "0 MiB".
inline uint64_t hip_alloc_step(uint64_t min_gran) {
    constexpr uint64_t kStep = 2ull << 20;   // (2 MiB: the coarsest thing the sibling engines never go under)
    if (min_gran == 0) return kStep;         // (no reported minimum: the step itself; the support test is elsewhere)
    return min_gran >= kStep ? min_gran : (kStep + min_gran - 1) / min_gran * min_gran;
}

// (G16) the range a HIP grant covers, as bytes from the reservation's base: the WHOLE BACKED PREFIX [base, base +
// off + bytes) rather than the freshly mapped run's own span.  hy4's G16 (src/hy4/hy4_elastic.hpp): the 12-02 card
// check refused the abutting form ("hipMemSetAccess refused: hip 1 (invalid argument), 4096 KiB at 4.000 MiB" - a
// grant range starting mid-reservation, flush against the reservation's first allocation), while this ROCm has
// never refused a grant that starts at the reservation's own base, and QFN proved one hipMemSetAccess may cover a
// run of mapped allocations made from separate handles.  A prefix grant covers every mapping of the reservation
// whole and starts at the first mapping's start, re-granting the older mappings' access (allowed on both APIs).
// Every run this pool maps extends its reservation's contiguous backed prefix from its base - grow maps a granule
// at a time from 0 and release gives from the top, the tail is given from its top and taken back from its bottom -
// so the prefix never names unmapped VA here, and for the first run of a reservation (off 0) the two forms are
// the same call.
inline uint64_t vram_grant_bytes(uint64_t off, uint64_t bytes) { return off + bytes; }

}  // namespace maya::ds4::elastic