// The CPU drafter for glm_dflash2_metal_test: CMake builds this file and the CPU backend's sources with the namespaces
// renamed (maya -> maya_cpu, glimmer -> glimmer_cpu), so one test program holds them beside the Metal backend.
#include "glimmer/kernels/dflash2.hpp"

namespace c = glimmer_cpu::kernels;

// (the struct layouts are the same source's, so the test passes its own by address)
void cpu_norm_rope(const float* q, const float* k, const float* gq, const float* gk, const float* tab, float* qo, float* ko,
                   int64_t rows, int64_t qh, int64_t kh, int64_t hd) {
    c::df2_norm_rope_qk(q, k, gq, gk, tab, qo, ko, rows, qh, kh, hd, 1e-5f, nullptr);
}
void cpu_ring(const float* k, const float* v, const float* g, const int32_t* pos, const float* tab, float* kr, float* vr,
              int64_t slots, int64_t rows, int64_t heads, int64_t hd) {
    c::df2_kv_ring(k, v, g, pos, tab, kr, vr, slots, rows, heads, hd, 1e-5f, nullptr);
}
void cpu_attention(const float* q, const float* kr, const float* vr, const float* kb, const float* vb, int64_t s, int64_t slots,
                   int64_t window, int64_t rows, int64_t qh, int64_t kh, int64_t hd, bool causal, float* out) {
    c::df2_attention(q, kr, vr, kb, vb, s, slots, window, rows, qh, kh, hd, causal, out, nullptr);
}
void cpu_topk(const float* l, int64_t stride, int64_t n, int64_t rows, int64_t k, float* val, int32_t* tok) {
    c::df2_topk(l, stride, n, rows, k, val, tok, nullptr);
}
void cpu_select(const float* hp, const float* val, const int32_t* tok, const float* p, const float* s, int64_t rank, int64_t k,
                int64_t vocab, int64_t rows, int32_t prev, int32_t* ot, float* op) {
    c::df2_select(hp, val, tok, p, s, rank, k, vocab, rows, prev, ot, op, nullptr);
}
void cpu_round(const void* geom, const void* weights, const void* embd, const void* head, const float* taps, int64_t n_ctx,
               int32_t anchor, float* fn, int32_t* drafts, float* probs) {
    c::Dflash2 d(*(const c::DFlash2Geometry*) geom);
    d.bind_weights(*(const c::DFlash2Weights*) weights);
    d.bind_target(0, embd);
    d.context(taps, n_ctx, 0);
    d.block(nullptr, 0, n_ctx, anchor, fn);
    d.select(fn, anchor, *(const c::DFlash2Head*) head, drafts, probs);
}
