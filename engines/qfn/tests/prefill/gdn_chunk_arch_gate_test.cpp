// G14 (P40, sm_61): the SAGUARO_GDN_CHUNK arch gate - no GPU, no model.  With SAGUARO_GDN_CHUNK=1 the first
// prompt on a P40 died at 0 tokens, TWICE: the forced chunked path launched gdn_chunk_kkt_kernel past the
// device's dynamic-shared-memory ceiling (round 1: the bank-padded tile, 66048 B, "past the 64 KB Pascal
// opt-in ceiling"; round 2, the manager's re-check: the padded-away 65536 B tile too, because compute
// capability 6.x has NO opt-in above the 48 KB per-block limit - the cudaDevAttrMaxSharedMemoryPerBlockOptin
// of a real P40 is 49152), the refused launch printed "gdn_chunk kkt: invalid argument" and check() exited
// the engine.  The fix gates the force on gdn_chunk_path_of(cc, optin), whose ceiling is the card's OWN
// attribute, and refuses everything it cannot launch.  These are the rules of that gate and the sizes it
// turns on; the geometry and both tile sizes come from saguaro_qfn/prefill/gdn_chunk.hpp - the one definition the
// kernels, the opt-in, the launches and this test all read (a re-declared copy here would stay green while
// the real tile drifted).
#include <cstdio>

#include "saguaro_qfn/prefill/gdn_chunk.hpp"

using strata::prefill::gdn_chunk_path_of;
using strata::prefill::kGdnChunkKktSmem;
using strata::prefill::kGdnChunkWmmaSmem;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    // the two dynamic-smem sizes the launch sites ask for, as the gate knows them: the kkt tile 66048 B
    // (stride S + 1) and the wmma tile 86016 B.  48 KB = 49152 is what pre-Volta cards report as their
    // opt-in ceiling - both sizes are past every ceiling below Volta's 96 KB (98304).
    CHECK(kGdnChunkKktSmem == 2 * 64 * 129 * 4);          // 66048
    CHECK(kGdnChunkWmmaSmem == 86016);
    static_assert(kGdnChunkKktSmem == 66048, "constexpr");
    static_assert(kGdnChunkWmmaSmem == 86016, "constexpr");
    constexpr int kPreVoltaOptIn = 48 * 1024;             // cudaDevAttrMaxSharedMemoryPerBlockOptin of sm_6x
    static_assert(kGdnChunkKktSmem > kPreVoltaOptIn, "constexpr");   // why a P40 refuses the kkt launch
    static_assert(kGdnChunkWmmaSmem > kPreVoltaOptIn, "constexpr");  // and a fortiori the wmma one

    // the 6.x case (G14 round 2, the manager's P40 re-check): a Pascal card reports its own 49152 B ceiling
    // and the gate REFUSES - one line at the switch, the default recurrence runs.  The whole point: the
    // answer came from reading the device, not from a cc table that "knew" 6.x had 64 KB.
    CHECK(gdn_chunk_path_of(60, kPreVoltaOptIn) == 0);    // GP100
    CHECK(gdn_chunk_path_of(61, kPreVoltaOptIn) == 0);    // the P40
    CHECK(gdn_chunk_path_of(62, kPreVoltaOptIn) == 0);    // Pascal 6.2
    static_assert(gdn_chunk_path_of(61, kPreVoltaOptIn) == 0, "constexpr");

    // path 1 (wmma): the Volta tier with wmma instructions AND the 86016 B tile within the reported
    // ceiling (V100 / Titan V: 96 KB); exactly at the ceiling still fits
    CHECK(gdn_chunk_path_of(70, 96 * 1024) == 1);
    CHECK(gdn_chunk_path_of(70, kGdnChunkWmmaSmem) == 1);
    static_assert(gdn_chunk_path_of(70, 98304) == 1, "constexpr");

    // path 2 (FP32 FMA): the kkt tile within the ceiling but not the wmma tile - and wherever 1 fits, 2
    // fits too (the =2 oracle runs wherever =1 does: 86016 > 66048)
    CHECK(gdn_chunk_path_of(70, kGdnChunkWmmaSmem - 1) == 2);
    CHECK(gdn_chunk_path_of(70, kGdnChunkKktSmem) == 2);
    static_assert(gdn_chunk_path_of(70, kGdnChunkKktSmem + 1) == 2, "constexpr");

    // the tier (cc 70) is refused by its OWN hardware too: a Volta reporting a ceiling under the kkt tile,
    // or a failed attribute query (0), takes the refusal - never a launch its card would refuse
    CHECK(gdn_chunk_path_of(70, kGdnChunkKktSmem - 1) == 0);
    CHECK(gdn_chunk_path_of(70, kPreVoltaOptIn) == 0);
    CHECK(gdn_chunk_path_of(70, 0) == 0);                 // cudaDeviceGetAttribute failed
    CHECK(gdn_chunk_path_of(70, -1) == 0);
    static_assert(gdn_chunk_path_of(70, 0) == 0, "constexpr");

    // every other arch takes the refusal: cc 72 (a smaller ceiling, no such card in the tier), cc 75+ (not
    // a pre-sm_75 build - its forced switch never even reaches this dispatch, but the rule must still not
    // claim a path for it, whatever bytes it reports), a failed capability query and nonsense
    CHECK(gdn_chunk_path_of(72, 64 * 1024) == 0);
    CHECK(gdn_chunk_path_of(75, 64 * 1024) == 0);
    CHECK(gdn_chunk_path_of(75, kGdnChunkKktSmem) == 0);  // the tier gate, before any ceiling arithmetic
    CHECK(gdn_chunk_path_of(80, 163 * 1024) == 0);
    CHECK(gdn_chunk_path_of(86, 163 * 1024) == 0);
    CHECK(gdn_chunk_path_of(89, 100 * 1024) == 0);
    CHECK(gdn_chunk_path_of(90, 100 * 1024) == 0);
    CHECK(gdn_chunk_path_of(120, 227 * 1024) == 0);
    static_assert(gdn_chunk_path_of(72, 32 * 1024) == 0, "constexpr");
    CHECK(gdn_chunk_path_of(0, 98304) == 0);              // failed cc query: refuse even with a big ceiling
    CHECK(gdn_chunk_path_of(-1, 98304) == 0);

    if (failed == 0) std::printf("gdn_chunk_arch_gate_test: ok\n");
    return failed ? 1 : 0;
}
