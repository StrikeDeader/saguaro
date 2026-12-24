// include/saguaro_qfn/prefill/gdn_chunk_sm75.hpp - the host-side rules of SAGUARO_GDN_CHUNKED_SM75=1: the chunked
// (WY form) GDN prompt recurrence on Turing tensor cores - the kernels in src/prefill/gdn_chunk_sm75.cuh, the
// dispatch in src/prefill/kernels.cu, and the one-line-per-device gate and the ran/refused counters around it.
//
// The port is the strata pr/gdn-turing work, in through the engines/qfn subtree drop (4f780fe71); its measured
// register is docs/DIVERGENCE.md item 11: on a T4 the recurrence itself runs 1.74-2.0x faster while the whole
// read stays flat (+0.7 % on a 77K read) under the 70 W power cap, so it ships answer-changing (FP16 hi/lo
// splits, KL 0.0061, top-1 96.78 %) behind a switch that is OFF until the manager's card test.  What the port
// never had was the CPU side of its contract: the Volta chunked force got gdn_chunk.hpp and
// gdn_chunk_arch_gate_test (G14), this path had only the card-side harness (gdn_rec_parity).  These are the
// rules the host-side decision is made of, in ONE definition that the kernels, the gate and the CPU test
// (tests/prefill/gdn_chunk_sm75_gate_test.cpp) all read - the G14 precedent: no re-declared copy that would
// stay green while the real rule moved.
//
// Nothing here launches anything or names CUDA.  The gate's other half is card-side and stays card-side:
// cudaOccupancyMaxActiveBlocksPerMultiprocessor over the real scan kernel (a cc-75+ card that cannot keep one
// block resident refuses too), and gdn_rec_parity (T = 1..32768 against gdn_rec_kh_kernel within 1e-4, plus
// --bench) is its proof on the card.
#pragma once

#include <cstdint>

namespace strata::prefill {

// The prompt chunks of this many tokens and more that a chunked force takes - shared by SAGUARO_GDN_CHUNKED=1
// (the sm_80+ FP32 WY kernel) and SAGUARO_GDN_CHUNKED_SM75=1: below it the prep + scan pair costs more than
// the token-by-token scan it replaces.  The measurement that fixed 128 is gdn_rec_parity --bench's short-chunk
// sweep on an RTX 5090 (32 tokens 0.58x gdn_rec_kh_kernel, 96 1.03x, 128 1.20x, 512 1.67x, 2048+ 1.81x).
// Moved out of src/prefill/kernels.cu unchanged: same name, same 128, same single read by both forces.
constexpr int64_t kGdnChunkedMin = 128;

// Whether compute capability cc takes the sm_75 tensor-core kernels.  cc is major * 10 + minor, and a failed
// cudaDeviceGetAttribute pair gives 0, which refuses.  mma.m16n8k8.row.col.f32.f16.f32 and ldmatrix are
// Turing (7.5) instructions, so 7.5 and everything after pass the cc test and everything before takes the
// default scan on this switch: Pascal (the P40 - its own chunked force is SAGUARO_GDN_CHUNK, gated against
// the card's shared-memory ceiling in gdn_chunk.hpp) and Volta / Xavier (whose is too).  sm_80+ passes the
// cc test as well - the dispatch simply tries SAGUARO_GDN_CHUNKED=1 (the FP32 kernel) first - and a cc of
// major >= 8 reads >= 80 anyway.  This predicate alone never launches: gdn_chunked_sm75_ok() still asks the
// card its occupancy, and without the env switch nothing asks at all (the default path byte-identical).
constexpr bool gdn_chunked_sm75_takes_cc(int cc) { return cc >= 75; }

// Whether a call asks for a chunked recurrence: the switch read non-zero (SAGUARO_GDN_CHUNKED or
// SAGUARO_GDN_CHUNKED_SM75 - off here means the default recurrence runs exactly as if the feature were not
// built) and a prompt chunk of at least kGdnChunkedMin tokens.  gdn_rec_chunked_sm75() itself takes any
// T > 0; the floor is the dispatch's, and SAGUARO_GDN_CHUNKED=1 wins where both forces ask (its test first).
constexpr bool gdn_chunked_take(bool on, int64_t T) { return on && T >= kGdnChunkedMin; }

}  // namespace strata::prefill
