// models/glimmer/kernels/glm_tp_cpu.cpp - the family's TP library's CPU backend (GL0.6): the group
// sum's two entries as plain host loops over glm_tp_sum.inc's one body (the linear_cpu.cpp pattern).
// This is the backend the CPU tests run and the one a build without CUDA / HIP gets; the API's
// contracts live in glm_tp.hpp.  The Comm (glm_tp_comm.hpp) is header-only host code over the device
// layer and calls these entries, so on this backend a sum runs here and the bytes it reads are the
// caller's (the fake device layer's memory in the tests, host memory on a cardless build).
#include "glimmer/kernels/glm_tp.hpp"

#include "glm_tp_sum.inc"

#include <stdexcept>
#include <string>

namespace glimmer::kernels {
namespace {

void need_parts(int64_t nm, int64_t n) {
    if (nm < 1 || nm > kGlmTpMax)
        throw std::invalid_argument("glimmer tp sum: needs 1 to " + std::to_string(kGlmTpMax) + " members");
    if (n < 0) throw std::invalid_argument("glimmer tp sum: a negative element count");
}

}  // namespace

void glm_tp_sum_f32(const GlmTpPartsF32& parts, int64_t nm, float* out, int64_t n, void* stream) {
    (void) stream;
    need_parts(nm, n);
    if (out == nullptr) throw std::invalid_argument("glimmer tp sum: null out");
    for (int64_t j = 0; j < nm; ++j)
        if (parts.p[j] == nullptr) throw std::invalid_argument("glimmer tp sum: a null partial");
    const float* const* pp = static_cast<const float* const*>(parts.p);
    for (int64_t i = 0; i < n; ++i) out[i] = detail::tp_sum_f32_body(pp, nm, i);
}

void glm_tp_sum_f16(const GlmTpPartsF16& parts, int64_t nm, uint16_t* out, int64_t n, void* stream) {
    (void) stream;
    need_parts(nm, n);
    if (out == nullptr) throw std::invalid_argument("glimmer tp sum: null out");
    for (int64_t j = 0; j < nm; ++j)
        if (parts.p[j] == nullptr) throw std::invalid_argument("glimmer tp sum: a null partial");
    const uint16_t* const* pp = static_cast<const uint16_t* const*>(parts.p);
    for (int64_t i = 0; i < n; ++i) out[i] = detail::tp_sum_f16_body(pp, nm, i);
}

}  // namespace glimmer::kernels