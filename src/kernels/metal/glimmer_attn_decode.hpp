// src/kernels/metal/glimmer_attn_decode.hpp - the split-K decode's Metal launch, for the shared formats and the family's.
#pragma once

#include "saguaro/kernels/glimmer_attn.hpp"

namespace maya::kernels::metal {

/// Format 3: the family's INT4-g32 record (glm_kv_fmt.hpp).
inline constexpr int kInt4G32 = 3;

void need_views(const GlmKvView* views, int64_t units, int64_t record_bytes);
void decode_splitk(const GlmKvView* views, const float* q, float* out, const GlmAttnShapes& shapes, int fmt,
                   int64_t record_bytes, int64_t splits, float* partials, void* stream);
/// Its second half alone: the splits' partials into `out`.
void merge_splitk(float* partials, float* out, const GlmAttnShapes& shapes, int64_t splits, void* stream);

}  // namespace maya::kernels::metal
