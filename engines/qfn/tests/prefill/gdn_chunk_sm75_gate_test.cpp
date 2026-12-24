// X6 (Turing, sm_75): the SAGUARO_GDN_CHUNKED_SM75 host rules - no GPU, no model, no CUDA.  The chunked (WY
// form) GDN prompt recurrence on FP16 tensor cores is the strata pr/gdn-turing port (src/prefill/
// gdn_chunk_sm75.cuh, wired in src/prefill/kernels.cu, docs/DIVERGENCE.md item 11): answer-changing (hi/lo
// FP16 splits, KL 0.0061, top-1 96.78 %), OFF by default until the manager's card test, opt-in with
// SAGUARO_GDN_CHUNKED_SM75=1.  Its card-side proof is gdn_rec_parity (the .cuh included verbatim, held to
// 1e-4 against gdn_rec_kh_kernel at T = 1..32768, --bench times it); what this test pins is the host side of
// the contract, read from saguaro_qfn/prefill/gdn_chunk_sm75.hpp - the ONE definition the gate (gdn_chunked_sm75_ok
// in the .cuh) and the dispatch (kernels.cu's two chunked branches) call, the G14 precedent
// (gdn_chunk_arch_gate_test against gdn_chunk.hpp): a re-declared copy here would stay green while the real
// rule moved.
#include <cstdio>

#include "saguaro_qfn/prefill/gdn_chunk_sm75.hpp"

using strata::prefill::gdn_chunked_sm75_takes_cc;
using strata::prefill::gdn_chunked_take;
using strata::prefill::kGdnChunkedMin;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    // the token floor both chunked forces dispatch on (SAGUARO_GDN_CHUNKED=1's sm_80+ kernel and this one):
    // below it the prep + scan pair costs more than the token-by-token scan (the 128 is the RTX 5090
    // short-chunk bench written in the header; kernels.cu reads this same constant, as does this test)
    CHECK(kGdnChunkedMin == 128);
    static_assert(kGdnChunkedMin == 128, "constexpr");

    // the cc gate: mma.m16n8k8.row.col.f32.f16.f32 and ldmatrix are Turing instructions - 7.5 takes the
    // kernels (the T4 is the plan's card: major * 10 + minor == 75) and everything after passes the cc test
    // too (sm_80+ prefers SAGUARO_GDN_CHUNKED=1 by the dispatch's order, but the rule must not refuse them)
    CHECK(gdn_chunked_sm75_takes_cc(75));                 // Turing: T4, RTX 2060-2080, TITAN RTX
    static_assert(gdn_chunked_sm75_takes_cc(75), "constexpr");
    CHECK(gdn_chunked_sm75_takes_cc(80));                 // Ampere (dispatch tries SAGUARO_GDN_CHUNKED=1 there first)
    CHECK(gdn_chunked_sm75_takes_cc(86));
    CHECK(gdn_chunked_sm75_takes_cc(89));
    CHECK(gdn_chunked_sm75_takes_cc(90));                 // Hopper
    CHECK(gdn_chunked_sm75_takes_cc(120));                // Blackwell 12.0 reads 120, still >= 75
    CHECK(gdn_chunked_sm75_takes_cc(121));
    static_assert(gdn_chunked_sm75_takes_cc(120), "constexpr");

    // everything before refuses and takes the default scan on this switch: a failed attribute pair gives cc 0
    // and refuses; Pascal - the P40 is FIRST CLASS here, the refusal is what keeps a forced switch alive on
    // it (the mma/ldmatrix asm compiles for every arch behind its __CUDA_ARCH__ >= 750 guards, so the runtime
    // gate is what must not let a pre-Turing card launch a kernel whose mma bodies are empty; its own chunked
    // force is SAGUARO_GDN_CHUNK, gated against the card's smem ceiling in gdn_chunk.hpp) - and Volta /
    // Xavier, which have the same problem one arch later (7.0 has mma but no ldmatrix).
    CHECK(!gdn_chunked_sm75_takes_cc(0));                 // cudaDeviceGetAttribute failed
    CHECK(!gdn_chunked_sm75_takes_cc(-1));
    CHECK(!gdn_chunked_sm75_takes_cc(60));                // P100
    CHECK(!gdn_chunked_sm75_takes_cc(61));                // the P40
    CHECK(!gdn_chunked_sm75_takes_cc(62));
    CHECK(!gdn_chunked_sm75_takes_cc(70));                // V100 (SAGUARO_GDN_CHUNK's tier, not this one)
    CHECK(!gdn_chunked_sm75_takes_cc(72));                // Xavier
    CHECK(!gdn_chunked_sm75_takes_cc(74));                // a hypothetical pre-Turing 7.x
    static_assert(!gdn_chunked_sm75_takes_cc(0), "constexpr");
    static_assert(!gdn_chunked_sm75_takes_cc(61), "constexpr");
    static_assert(!gdn_chunked_sm75_takes_cc(74), "constexpr");

    // the gate's other half is NOT here on purpose: gdn_chunked_sm75_ok() additionally asks the card its
    // occupancy (cudaOccupancyMaxActiveBlocksPerMultiprocessor > 0 for the scan kernel), and both halves only
    // ever run with the switch on - the card proof is gdn_rec_parity on the manager's T4.

    // the dispatch predicate: OFF (the default - the engine is byte-identical to a build without the
    // feature) never asks for a chunked recurrence, at ANY length, on ANY card
    CHECK(!gdn_chunked_take(false, 0));
    CHECK(!gdn_chunked_take(false, kGdnChunkedMin - 1));
    CHECK(!gdn_chunked_take(false, kGdnChunkedMin));
    CHECK(!gdn_chunked_take(false, 8192));
    CHECK(!gdn_chunked_take(false, 1 << 30));
    static_assert(!gdn_chunked_take(false, kGdnChunkedMin), "constexpr");
    static_assert(!gdn_chunked_take(false, 1000000007), "constexpr");

    // ON takes the chunked path from exactly kGdnChunkedMin tokens on: below it the prep + scan pair is a
    // loss (the 5090 bench: 96 tokens 1.03x), at and above it is a win (128 tokens 1.20x, 2048+ 1.81x, the
    // T4 sm75 numbers 1.73x at 2048 / 2.00x at 32768); gdn_rec_chunked_sm75() itself takes any T > 0 - the
    // floor is the dispatch's, and the same predicate covers SAGUARO_GDN_CHUNKED=1, tested first in the
    // dispatch so where both forces ask, the sm_80+ kernel is tried first.
    CHECK(!gdn_chunked_take(true, -1));
    CHECK(!gdn_chunked_take(true, 0));
    CHECK(!gdn_chunked_take(true, kGdnChunkedMin - 1));   // 127: the scan
    CHECK(gdn_chunked_take(true, kGdnChunkedMin));        // 128: the chunked pair, exactly at the floor
    CHECK(gdn_chunked_take(true, kGdnChunkedMin + 1));
    CHECK(gdn_chunked_take(true, 32768));
    static_assert(!gdn_chunked_take(true, kGdnChunkedMin - 1), "constexpr");
    static_assert(gdn_chunked_take(true, kGdnChunkedMin), "constexpr");

    if (failed == 0) std::printf("gdn_chunk_sm75_gate_test: ok\n");
    return failed ? 1 : 0;
}
