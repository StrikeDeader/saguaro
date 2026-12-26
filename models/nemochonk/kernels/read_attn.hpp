// models/nemochonk/kernels/read_attn.hpp - a prompt read's sparse attention on tensor cores (read_attn.cu).  Each entry
// returns false, nothing launched, on a card or a shape it does not cover: the caller's general kernels run then.
#pragma once

#include <cstdint>

namespace nemochonk::kernels {

// dsa.hpp's score_i8 for rows t = 0 .. T - 1 over positions [0, n): out (T, n), -inf past n0 + t
bool read_index_scores(const float* iq, const float* iw, const std::int8_t* kcode, const float* kscale, int n0, int T,
                       int n, int heads, int dim, float* out, void* stream);

// the attention of row t's heads over its min(n0 + t + 1, topk) picks (picks (T, topk)); the int8 store as mqa_i8 reads
// it (code + p cs: K's codes then V's; scale + p ss: K's 128-channel scales then V's); out (T, heads, dim)
bool read_attention(const float* q, const std::int8_t* code, long long cs, const float* scale, long long ss,
                    const int* picks, int topk, int n0, int T, int heads, int dim, float scl, float* out, void* stream);

}  // namespace nemochonk::kernels
