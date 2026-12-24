// include/saguaro/program/prompt_chunks.hpp - the chunk a prompt read cuts its tokens into, for every engine (GLM
// src/core/glm_prefill.cu, DeepSeek src/ds4/ds4_model.cu, MiniMax src/mm3/mm3_main.cpp, Inkling src/ik2/ik2_main.cu,
// Ling src/ling/ling_model.cu, Hy4 src/hy4/hy4_main.cpp).  One implementation: PF1, equal chunks, no short last tail.
//
// QFN's rule, ported as is (engines/qfn/include/saguaro_qfn/program/prefill_plan.hpp even_chunk, 3be55513a):
//     if (n <= 1 || tokens - (n - 1) * cap < stream_all_min) return plain;
//     const int64_t per = tokens / n + (tokens % n != 0);
//     ... return std::min(cap, even);
// A read of `tokens` at a chunk of `cap` was n = ceil(tokens / cap) chunks of `cap` and a short last one.  A last
// chunk of stream_all_min tokens or more streams every expert the GPU does not hold whatever its length, so the same n
// chunks of ceil(tokens / n) - rounded up to the 256-token tile, never above `cap` - do the same work with no
// underfilled pass (RX 9070 XT, 60,006 tokens in 4 x 14,336 + 2,662: the tail ran ~3 s at half power), and a split
// pipeline's parts get equal turns.  A shorter tail moves only the experts its own tokens route to and stays: evening
// it out would add a full pass (two RTX 4090, 25 tokens past 8192: 25 % slower).  The chunk count, and so which tokens
// are read, is unchanged; the chunk is never above `cap`, so buffers priced for `cap` still hold it.  Host-only:
// tests/prompt_chunks_test.cpp checks it against QFN's own even_chunk and each engine's read loop.
#pragma once

#include <algorithm>
#include <cstdint>

namespace maya::program {

/// QFN's Prefill::stream_all_min_tokens() default: a chunk this long or longer streams every expert
constexpr int64_t kStreamAllMin = 1024;

/// The chunk a read of `tokens` takes when the engine's chunk is `cap` (0 for no tokens or no cap)
inline int64_t even_chunk(int64_t tokens, int64_t cap, int64_t stream_all_min = kStreamAllMin) {
    if (tokens <= 0 || cap <= 0) return 0;
    const int64_t rounded = tokens > INT64_MAX - 255 ? tokens : ((tokens + 255) / 256) * 256;
    const int64_t plain = std::min(cap, rounded);
    const int64_t n = tokens / cap + (tokens % cap != 0);
    if (n <= 1 || tokens - (n - 1) * cap < stream_all_min) return plain;
    const int64_t per = tokens / n + (tokens % n != 0);
    const int64_t even = per > INT64_MAX - 255 ? per : ((per + 255) / 256) * 256;
    return std::min(cap, even);
}

}  // namespace maya::program
