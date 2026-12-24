// include/saguaro_qfn/kernels/sampler.hpp - the sampler chain, host-callable (P2.S2).
//
//     penalties -> top_k -> top_p -> min_p -> temperature -> pick
//
// llama.cpp's default chain (issue #53): ONE penalties stage, first, and temperature AFTER the truncation filters;
// top_p cuts before min_p.  `src/kernels/cuda/sampler.cu` has the details and `sampler_parity` pins them.
//
// p8-one-sampler (PLAN-migration P8 item 1, A9 2.6): the chain's host-side types and helpers now live in ONE
// place, runtime/sample (saguaro::sample), and this header ALIASES them - SamplerParams IS
// saguaro::sample::Params (field-for-field, same order, same defaults and types), and kSampleTempFloor /
// sampler_greedy_request / penalty_rows delegate to the runtime's copies.  The device kernels keep their exact
// struct (the alias is the same type, not a copy of it: the int-word memcpy at sampler.cu:811 and the
// `SamplerParams{}` aggregate initialisations are unchanged), and every call site keeps its exact spelling.
// The math is pinned bit-for-bit by runtime/sample/tests/sample_chain_test.cpp over recorded logits (recorded
// from this tree's own host twins), and sampler_parity pins the device against the host.  QFN is the reference
// engine: greedy and seeded output is bit-identical to before.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "saguaro/sample/chain.hpp"

namespace strata::kernels {

// The request's sampling parameters: the runtime's one definition (saguaro/sample/types.hpp), aliased.  Do NOT
// add, remove, reorder or retype a field there without retuning this engine's bit-identity story - the
// recorded-logits test fails on a difference of one bit.
using SamplerParams = saguaro::sample::Params;

// ---- Strata #9485: NaN and tiny temperatures are greedy - the one normalization every site reads ----
//
// A request is greedy when its temperature is not usefully positive: NaN (which fails every comparison), <= 0,
// or a subnormal - a subnormal's 1/t overflows float and the scaled logits are softmax garbage, and a NaN used
// to reach the sampling branch with inv_t = 0, a uniform draw over top-k where greedy was intended.  Every
// temperature decision in the engine - the kernels' routing, the serve path's per-request flag, the verifier's
// sampled decision, the drafter's coupled gate, the parity mirrors - reads this one floor and this one test, so
// no site can drift from the others.  Above the floor the sampler is byte for byte what it was.  The floor and
// the test are the runtime's now (saguaro/sample/types.hpp); the value is unchanged.
inline constexpr float kSampleTempFloor = saguaro::sample::kSampleTempFloor;   // FLT_MIN, the smallest normal float

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_SAMPLER_HD __host__ __device__
#else
#define STRATA_SAMPLER_HD
#endif

// The greedy test: `p.greedy`, or a temperature at or below the floor (NaN included - it fails `>`).
// Delegates to the runtime's one test (marked device-compilable, so the kernels' device call sites are
// unchanged); the body is the same expression it has always been.
STRATA_SAMPLER_HD inline bool sampler_greedy_request(const SamplerParams& p) {
    return saguaro::sample::greedy_request(p);
}

// logits (n_tokens, n_vocab) -> one sampled token id per row in `out`.
//
// **`logits` AND `out` ARE DEVICE POINTERS.**  This is a CUDA kernel launch, not a host function, and nothing
// in the parameter names or the types says so - `const float* logits` reads exactly like a host buffer.
// Measured: passing host memory for `logits` faults inside the kernel with an ILLEGAL MEMORY ACCESS that is
// reported by whatever synchronising call happens NEXT, which will be somewhere else entirely and will name a
// buffer that has nothing to do with it.  A sticky async fault does not know where it came from.
//
// `history` is (n_tokens, history_len) int32 - ONE ROW PER TOKEN ROW, at a stride of `history_len` - the most
// recent tokens that row's pick follows, with any unused slots set to -1; only the last `p.penalty_last_n` of
// each row are counted, and ids outside [0, n_vocab) are ignored.  Pass nullptr and 0 when no penalties apply.
// A verify window's rows need DIFFERENT histories: row t follows the window's drafts 1..t (`penalty_rows`).
void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                   const SamplerParams& p, int* out, void* stream);

// The greedy pick (no penalties) on a thread-block cluster of 8 CTAs per row (sm_90+, CUDA; S19): the same token as
// sample_tokens' one-block argmax, which takes it unless SAGUARO_ARGMAX_MULTI=0.  False (nothing launched) where it
// cannot run: HIP, a card or a build below sm_90.  Device pointers; capturable.
bool sample_greedy_cluster(const float* logits, int n_tokens, int n_vocab, int* out, void* stream);

// ---- COUPLED DRAFT SAMPLING (include/saguaro_qfn/core/coupled_draft.hpp, SAGUARO_SPEC_COUPLED=1).  Device pointers
// throughout; every per-request / per-round value comes from device memory, so the calls can be captured.
//
// The scratch `coupled_draft_sample` needs for `nv` logits (0: too wide for the split merge, coupled cannot run).
size_t coupled_draft_scratch_bytes(int nv);
// A round's inputs: `*params` <- `*mapped_params`, ring[cap - h, cap) <- mapped_hist[cap - h, cap) with h =
// coupled_hist_len(penalty_last_n, cap).  `mapped_*` are mapped host memory.
void coupled_draft_stage(const SamplerParams* mapped_params, const int32_t* mapped_hist, SamplerParams* params,
                         int32_t* ring, int cap, void* stream);
// Draft j of the chain from ONE row of `nv` logits (modified in place: the penalties): the target's chain with
// `*params`, the penalty window ring[cap + j - h, cap + j), Philox counter coupled_draft_counter(step_rec[0]).
// `sub_to_id` / `id_to_sub` map the draft head's subset to token ids and back (null: the whole vocabulary,
// `id_vocab` ids).  Writes the token id to *out_id, its probability under the final distribution to *out_prob, and
// the id to ring[cap + j].
void coupled_draft_sample(float* logits, int nv, const int32_t* sub_to_id, const int32_t* id_to_sub, int id_vocab,
                          const SamplerParams* params, int32_t* ring, int cap, int j, const int32_t* step_rec,
                          void* scratch, int32_t* out_id, float* out_prob, void* stream);

// ---- PROBABILISTIC DRAFT ACCEPTANCE (include/saguaro_qfn/core/spec_prob.hpp; the method comes from the temperature
// table, include/saguaro_qfn/core/verify_method.hpp).  Device pointers.
// The drafter's last step in this mode: as coupled_draft_sample, but the draft is drawn from the chain's distribution
// q with the drafter's own Philox stream, and q's (id, probability) list goes to qrows + j * kSpecQStride (the
// drafter's mapped host memory; host-readable once the stream has synced).  *out_prob is q's top probability, or the
// drawn token's own when gate_pick (what --spec-min-p gates a further draft on).
void spec_draft_sample(float* logits, int nv, const int32_t* sub_to_id, const int32_t* id_to_sub, int id_vocab,
                       const SamplerParams* params, int32_t* ring, int cap, int j, const int32_t* step_rec,
                       void* scratch, int32_t* out_id, float* out_prob, int32_t* qrows, int gate_pick, float tscale, void* stream);
// The verify window's head under rejection sampling: row t (< n_tokens - 1) judges the draft dtok[t] (n_tokens - 1
// ids, device); rows < n_q have the drafter's list at qbuf + t * kSpecQStride (device), the others are point masses.
// out[t] = the draft when kept, the residual sample when not, a plain sample on the last row; `p.counter` is the
// window's first position, as sample_tokens.  False (nothing launched) where the split sampler cannot run - the
// caller then calls sample_tokens (exact match).
bool sample_tokens_spec(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                        const SamplerParams& p, const int32_t* dtok, const int32_t* qbuf, int n_q, int* out,
                        void* stream);

// The penalty-history rows of a verify window, on the host: row t of `out` (T rows of `h` slots) is the last `h`
// tokens of `tail[0..n_tail)` followed by `window[0..t]`, most recent LAST, -1 in the unused front slots.
// `tail` is what the state consumed before the window, `window[0]` the fed-back token and `window[1..]` the
// drafts: row t is exactly the history plain decode counts when it picks the token after `window[t]`, so drafting
// cannot change which tokens are penalised.  Row 0 alone is the single row the engine staged before 0.1.19.
// p8-one-sampler: the runtime's copy (saguaro/sample/chain.hpp) - moved here unchanged when the chain moved,
// aliased back so every call site keeps its exact spelling.
using saguaro::sample::penalty_rows;

}  // namespace strata::kernels
