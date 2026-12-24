// runtime/sample/include/saguaro/sample/types.hpp - the one sampler's shared types (PLAN-migration P8 item 1,
// A9 2.6; ref/ARCH-saguaro.md 3.1 and 8).
//
// ONE sampler replaces the >= 8 per-engine samplers (DS4, GLM, IK2, HY4, MM3, QFN, ...; they switch in P7).  The
// parameter block below is field-for-field, in the same order, with the same defaults and the same types as QFN's
// `strata::kernels::SamplerParams` (engines/qfn/include/saguaro_qfn/kernels/sampler.hpp), which is the reference engine:
// QFN's header aliases this type, so the CUDA kernels keep their exact struct and every engine moves onto one
// definition.  Do NOT add, remove, reorder or retype a field here without retuning QFN's bit-identity story -
// `runtime/sample/tests/recorded_logits.inc` pins the picks the reference math produces.
//
// The chain, llama.cpp's order (issue #53), as QFN's kernels run it:
//
//     logit_bias -> penalties -> top_k -> top_p -> min_p -> temperature -> pick
//
// ONE penalties stage, first (the repeat penalty multiplies non-positive logits and divides positive ones; the
// presence penalty is a boolean), temperature AFTER the truncation filters, top_p's cut before min_p's.  Every
// step's exact arithmetic - including the -inf / NaN / subnormal edges - is transcribed from QFN's kernels and
// pinned by the recorded-logits test.
#pragma once

#include <cstdint>

// The device-compilable marker: the runtime's headers are includable from the engines' CUDA/HIP translation
// units - QFN's saguaro_qfn/kernels/sampler.hpp aliases this type and its kernels call greedy_request from device
// code - and empty everywhere else.  Only the pure functions device code actually needs are marked; chain.hpp's
// std::vector-using helpers stay host-only BY DESIGN (the device path is the engine's own kernel launch,
// registered through Sampler::Backend).
#if defined(__CUDACC__) || defined(__HIPCC__)
#define SAGUARO_SAMPLE_HD __host__ __device__
#else
#define SAGUARO_SAMPLE_HD
#endif

namespace saguaro::sample {

// ---- Strata #9485: NaN and tiny temperatures are greedy - the one normalization every site reads ----
//
// A request is greedy when its temperature is not usefully positive: NaN (which fails every comparison), <= 0,
// or a subnormal - a subnormal's 1/t overflows float and the scaled logits are softmax garbage, and a NaN used
// to reach the sampling branch with inv_t = 0, a uniform draw over top-k where greedy was intended.  Every
// temperature decision reads this one floor and this one test, so no site can drift from the others.  Above the
// floor the sampler is byte for byte what it was.
inline constexpr float kSampleTempFloor = 1.17549435e-38f;   // FLT_MIN, the smallest normal float

// The request's sampling parameters.  Field-for-field QFN's `SamplerParams` (see the header note).
struct Params {
    int top_k = 20;              // sampled path: 1..64 as given; 0 (off) or more than 64 keep the widest list, 64
    float top_p = 0.95f;         // 1.0 disables the filter
    float min_p = 0.0f;          // 0 disables; keeps tokens with p >= min_p * p_max (a prefix of the top_k list)
    float temperature = 1.0f;    // <= 0, NaN or subnormal means greedy - see kSampleTempFloor below
    int min_keep = 1;            // top_p keeps at least this many
    int penalty_last_n = 0;      // 0 disables; the window over `history` to count occurrences in
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    uint64_t seed = 0;           // drives Philox, which is counter-based on (seed, token index)
    uint64_t counter = 0;        // absolute draw index of row 0; advance across decode calls
    bool greedy = false;
    const float* logit_bias = nullptr; // optional [n_vocab] array, added to the raw logits BEFORE the penalties
                                       // and filters; -inf bans.  Device pointer on the device path, host here.
    bool gumbel = false;         // SAGUARO_SPEC_GUMBEL=1: Gumbel-max pick keyed by (seed, counter, token id) -
                                 // an exact sample of p whose noise does not depend on the other survivors
};

// The greedy test: `p.greedy`, or a temperature at or below the floor (NaN included - it fails `>`).
SAGUARO_SAMPLE_HD inline bool greedy_request(const Params& p) { return p.greedy || !(p.temperature > kSampleTempFloor); }

// Where a buffer lives (ref/ARCH-saguaro.md 3.1's `Where`).  The sampler's dispatch reads it: a host-resident
// window (the CPU-lane head) always runs the host reference; a device or unified window runs the engine's
// registered device backend (Sampler::Backend), or the host reference when the backend says the window is
// host-readable.
enum class Where { kDevice, kHost, kUnified };

// The decode step's logits window (ref/ARCH-saguaro.md 3.1), owned by the runtime and planned as owner "logits"
// per device that holds the head.  `rows` is [n_rows x width] x vocab contiguous - one (row, draft cell) per
// `vocab` floats; the target's own logits are cell 0 of each row, the verify window's drafts cells 1..width-1.
// The model writes into it and never allocates logits.  ARCH's `gpu::Event ready` is omitted: the runtime's
// device layer (P3+) does not exist yet, and the engine's stream argument carries the ordering today.
struct LogitsWindow {
    const float* rows = nullptr;   // device memory (kDevice), pinned host (kHost) or shared (kUnified)
    int n_rows = 0;
    int width = 1;                 // 1 + max_draft for a verify window, 1 for a decode step
    int vocab = 0;
    Where where = Where::kHost;
    // The (row, draft cell) pair's logits: cell 0 is the target's own row, cells 1.. the window's drafts.
    const float* cell_at(int row, int cell) const {
        return rows + ((size_t) row * (size_t) width + (size_t) cell) * (size_t) vocab;
    }
};

}  // namespace saguaro::sample