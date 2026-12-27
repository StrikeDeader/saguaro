// models/glimmer/kernels/glm_read_cpu.cpp - see glm_read.hpp: the CPU backend reads its prompts on the walk.
#include "glimmer/kernels/glm_read.hpp"

#include <stdexcept>

namespace glimmer::kernels {

bool glm_read_supported(int64_t, int64_t, int, int) { return false; }
void glm_read_append(const float*, const float*, const GlmReadDst&, int64_t, int64_t, int64_t, int64_t, void*) {
    throw std::runtime_error("glm_read_append: no CPU form");
}
void glm_read_attn(const GlmReadKv&, const float*, float*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                   void*) {
    throw std::runtime_error("glm_read_attn: no CPU form");
}
bool glm_read_split_supported(int, int) { return false; }
void glm_read_attn_split(const GlmReadKv&, const float*, float*, float*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, void*) {
    throw std::runtime_error("glm_read_attn_split: no CPU form");
}
void glm_read_swiglu(const float*, const float*, void*, int64_t, int64_t, void*) {
    throw std::runtime_error("glm_read_swiglu: not in this build");
}
bool glm_decode_supported(const maya::kernels::GlmAttnShapes&, int) { return false; }
void glm_decode_partials(const maya::kernels::GlmKvView*, const float*, float*, const maya::kernels::GlmAttnShapes&, int,
                         int64_t, void*) {
    throw std::runtime_error("glm_decode_partials: no CPU form");
}
bool glm_read_mm_supported(int, const void*, int64_t) { return false; }
size_t glm_read_mm_bytes(int64_t, int64_t) { return 0; }
void glm_read_mm_prepare(const void*, void*, int64_t, int64_t, void*) {
    throw std::runtime_error("glm_read_mm: not in this build");
}
void glm_read_mm(int, const void*, const void*, float*, int64_t, int64_t, int64_t, void*) {
    throw std::runtime_error("glm_read_mm: not in this build");
}

}  // namespace glimmer::kernels
