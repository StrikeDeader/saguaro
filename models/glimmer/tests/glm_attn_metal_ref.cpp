// The CPU backend's attention under other namespace names, so one test program holds it beside the Metal one.
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
// kernel-names-143: the CPU backend's entry points live in maya::kernels::cpu;
// the CPU_IMPL define makes the headers declare exactly that (with forwarders)
// under the maya -> maya_cpu rename below.  This TU links maya_kernels_metal,
// whose PUBLIC MAYA_KERNELS_GPU_IMPL would defeat the CPU_IMPL guards, so
// clear it for the renamed includes only; nothing below includes a kernel
// header, so it need not be restored.
#define MAYA_KERNELS_CPU_IMPL 1
#undef MAYA_KERNELS_GPU_IMPL
#define maya maya_cpu
#define glimmer glimmer_cpu
#include "../kernels/glm_attn_cpu.cpp"
#include "../../../src/kernels/cpu/glimmer_attn.cpp"
#undef MAYA_KERNELS_CPU_IMPL
#undef maya
#undef glimmer

void maya_cpu::kernels::cpu::glimmer_attn_prefill(const GlmKvView*, const float*, float*, const GlmPrefillShapes&, GlmKvFmt, int64_t,
                                             int64_t, void*) { throw std::runtime_error("not in this test"); }

// (the struct layouts are the same source's, so the test passes its own by address)
void cpu_append(const float* k, const float* v, const void* stores, bool ring, const int64_t* pos, const void* shapes) {
    namespace g = glimmer_cpu::kernels;
    const auto& s = *(const maya_cpu::kernels::GlmAttnShapes*) shapes;
    if (ring) g::glm_ring_append(k, v, (const g::GlmRingStore*) stores, pos, s, nullptr, nullptr, nullptr);
    else g::glm_global_append(k, v, (const g::GlmGlobalStore*) stores, pos, s, nullptr, nullptr, nullptr);
}
void cpu_step(const float* q, const float* k, const float* v, const float* gate, const float* qw, const float* kw, const int64_t* pos,
              bool local, float base, float eps, void* stores, const void* shapes, int fmt, float* attn, float* gated, float* sig) {
    namespace g = glimmer_cpu::kernels;
    const auto& s = *(const maya_cpu::kernels::GlmAttnShapes*) shapes;
    std::vector<float> qn((size_t) (s.rows * s.n_heads * s.head_dim)), kn((size_t) (s.rows * s.n_kv * s.head_dim)),
        part((size_t) (s.rows * s.n_kv * 64 * s.gqa() * (2 + s.head_dim)));
    std::vector<maya_cpu::kernels::GlmKvView> views((size_t) (s.rows * s.n_kv));
    g::GlmStepBufs b;
    b.q_normed = qn.data(), b.k_normed = kn.data(), b.views = views.data(), b.partials = part.data();
    g::glm_attn_decode_step(q, k, v, gate, qw, kw, pos, local, base, eps, local ? (const g::GlmRingStore*) stores : nullptr,
                            local ? nullptr : (g::GlmGlobalStore*) stores, s, fmt, 0, b, attn, gated, sig, nullptr);
}
