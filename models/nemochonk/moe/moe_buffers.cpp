// models/nemochonk/moe/moe_buffers.cpp - the plan and the copies (see moe_buffers.hpp).  Empty unless the
// device runtime is there: NEMOCHONK_MOE_GPU comes from the CMake target (CUDA / HIP) or from the fake
// backend test's own compile (which puts gpu::fake's compat shim first on the include path).
#ifdef NEMOCHONK_MOE_GPU

#include "nemochonk/moe/moe_buffers.hpp"
#include "nemochonk/moe/moe_act.hpp"

#include <cstring>
#include <stdexcept>

namespace nemochonk::moe {

Plan moe_plan(const Layer& L, size_t T) {
    const size_t ne = L.p.experts, k = L.p.top_k, dim = L.p.dim, lat = L.p.latent, fexp = L.p.ffn;
    Plan P;
    P.n_rows = (uint32_t) T;
    P.n_experts = (uint32_t) ne;
    P.n_picks = (uint32_t) k;
    P.n_dim = (uint32_t) dim;
    P.n_latent = (uint32_t) lat;
    P.n_ffn = (uint32_t) fexp;
    P.w_gate = row_bytes(L.t_gate, dim) * ne;
    P.w_lat_down = row_bytes(L.t_lat_down, dim) * lat;
    P.w_lat_up = row_bytes(L.t_lat_up, lat) * dim;
    P.w_sh_up = row_bytes(L.t_sh_up, dim) * fexp;
    P.w_sh_down = row_bytes(L.t_sh_down, fexp) * dim;
    P.w_up = row_bytes(L.t_up, lat) * fexp * ne;
    P.w_down = row_bytes(L.t_down, fexp) * lat * ne;
    P.bias = ne * 4;
    P.routed_norm = lat * 4;
    const ActSizes A = act_sizes(dim, ne, k, lat, fexp, T);   // (moe_act.hpp: the placement report books the same)
    P.x = A.x;
    P.routed_in = A.routed_in;
    P.logits = A.logits;
    P.probs = A.probs;
    P.sel = A.sel;
    P.ids = A.ids;
    P.weights = A.weights;
    P.latent = A.latent;
    P.acc = A.acc;
    P.routed = A.routed;
    P.a = A.a;
    P.slots = A.slots;
    P.shared_inter = A.shared_inter;
    P.shared = A.shared;
    P.y = A.y;
    P.counts = A.counts;
    P.offsets = A.offsets;
    P.items_t = A.items_t;
    P.items_j = A.items_j;
    P.total = P.w_gate + P.w_lat_down + P.w_lat_up + P.w_sh_up + P.w_sh_down + P.w_up + P.w_down + P.bias +
              P.routed_norm + P.x + P.routed_in + P.logits + P.probs + P.sel + P.ids + P.weights + P.latent +
              P.acc + P.routed + P.a + P.slots + P.shared_inter + P.shared + P.y + P.counts + P.offsets +
              P.items_t + P.items_j;
    return P;
}

namespace {
void must(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk moe ") + what + ": " + cudaGetErrorString(e));
}
template <class T>
void alloc(T** p, size_t n, cudaStream_t) {
    if (n == 0) {
        *p = nullptr;
        return;
    }
    must(cudaMalloc((void**) p, n), "cudaMalloc");
}
void copy(void* d, const void* s, size_t n, cudaMemcpyKind k, cudaStream_t st, const char* what) {
    if (n == 0) return;
    must(cudaMemcpyAsync(d, s, n, k, st), what);
}
}  // namespace

void moe_buffers_alloc(Buffers& B, const Plan& P, cudaStream_t s) {
    alloc(&B.gate, P.w_gate, s);
    alloc(&B.lat_down, P.w_lat_down, s);
    alloc(&B.lat_up, P.w_lat_up, s);
    alloc(&B.sh_up, P.w_sh_up, s);
    alloc(&B.sh_down, P.w_sh_down, s);
    alloc(&B.up, P.w_up, s);
    alloc(&B.down, P.w_down, s);
    alloc(&B.bias, P.bias, s);
    alloc(&B.routed_norm, P.routed_norm, s);
    alloc(&B.x, P.x, s);
    alloc(&B.routed_in, P.routed_in, s);
    alloc(&B.logits, P.logits, s);
    alloc(&B.probs, P.probs, s);
    alloc(&B.sel, P.sel, s);
    alloc(&B.ids, P.ids, s);
    alloc(&B.weights, P.weights, s);
    alloc(&B.latent, P.latent, s);
    alloc(&B.acc, P.acc, s);
    alloc(&B.routed, P.routed, s);
    alloc(&B.a, P.a, s);
    alloc(&B.slots, P.slots, s);
    alloc(&B.shared_inter, P.shared_inter, s);
    alloc(&B.shared, P.shared, s);
    alloc(&B.y, P.y, s);
    alloc(&B.counts, P.counts, s);
    alloc(&B.offsets, P.offsets, s);
    alloc(&B.items_t, P.items_t, s);
    alloc(&B.items_j, P.items_j, s);
}

void moe_buffers_free(Buffers& B, cudaStream_t s) {
    (void) s;
    auto fre = [](void* p) {
        if (p) cudaFree(p);
    };
    fre(B.gate); fre(B.lat_down); fre(B.lat_up); fre(B.sh_up); fre(B.sh_down); fre(B.up); fre(B.down);
    fre(B.bias); fre(B.routed_norm); fre(B.x); fre(B.routed_in); fre(B.logits); fre(B.probs); fre(B.sel);
    fre(B.ids); fre(B.weights); fre(B.latent); fre(B.acc); fre(B.routed); fre(B.a); fre(B.slots);
    fre(B.shared_inter); fre(B.shared); fre(B.y); fre(B.counts); fre(B.offsets); fre(B.items_t); fre(B.items_j);
    B = Buffers{};
}

void moe_buffers_upload(Buffers& B, const Layer& L, const float* x, const float* routed, const Plan& P,
                        cudaStream_t s) {
    copy(B.gate, L.gate, P.w_gate, cudaMemcpyHostToDevice, s, "gate");
    copy(B.lat_down, L.lat_down, P.w_lat_down, cudaMemcpyHostToDevice, s, "lat_down");
    copy(B.lat_up, L.lat_up, P.w_lat_up, cudaMemcpyHostToDevice, s, "lat_up");
    copy(B.sh_up, L.sh_up, P.w_sh_up, cudaMemcpyHostToDevice, s, "sh_up");
    copy(B.sh_down, L.sh_down, P.w_sh_down, cudaMemcpyHostToDevice, s, "sh_down");
    copy(B.up, L.up, P.w_up, cudaMemcpyHostToDevice, s, "up");
    copy(B.down, L.down, P.w_down, cudaMemcpyHostToDevice, s, "down");
    copy(B.bias, L.bias, P.bias, cudaMemcpyHostToDevice, s, "bias");
    copy(B.routed_norm, L.routed_norm, P.routed_norm, cudaMemcpyHostToDevice, s, "routed_norm");
    copy(B.x, x, P.x, cudaMemcpyHostToDevice, s, "x");
    copy(B.routed_in, routed, P.routed_in, cudaMemcpyHostToDevice, s, "routed_in");
}

void moe_buffers_download(Buffers& B, MoeResult& R, size_t T, const Plan& P, cudaStream_t s) {
    const size_t ne = P.n_experts, k = P.n_picks, dim = P.n_dim, lat = P.n_latent;
    must(cudaStreamSynchronize(s), "cudaStreamSynchronize");
    R.logits.resize(T * ne);
    R.probs.resize(T * ne);
    R.sel.resize(T * ne);
    R.ids.resize(T * k);
    R.weights.resize(T * k);
    R.margin.assign(T, 0);   // the near-tie diagnostic stays with the CPU core (the router kernel skips it)
    R.latent.resize(T * lat);
    R.acc.resize(T * lat);
    R.routed.resize(T * lat);
    R.shared.resize(T * dim);
    R.y.resize(T * dim);
    copy(R.logits.data(), B.logits, T * ne * 4, cudaMemcpyDeviceToHost, s, "logits");
    copy(R.probs.data(), B.probs, T * ne * 4, cudaMemcpyDeviceToHost, s, "probs");
    copy(R.sel.data(), B.sel, T * ne * 4, cudaMemcpyDeviceToHost, s, "sel");
    copy(R.ids.data(), B.ids, T * k * 4, cudaMemcpyDeviceToHost, s, "ids");
    copy(R.weights.data(), B.weights, T * k * 4, cudaMemcpyDeviceToHost, s, "weights");
    copy(R.latent.data(), B.latent, T * lat * 4, cudaMemcpyDeviceToHost, s, "latent");
    copy(R.acc.data(), B.acc, T * lat * 4, cudaMemcpyDeviceToHost, s, "acc");
    copy(R.routed.data(), B.routed, T * lat * 4, cudaMemcpyDeviceToHost, s, "routed");
    copy(R.shared.data(), B.shared, T * dim * 4, cudaMemcpyDeviceToHost, s, "shared");
    copy(R.y.data(), B.y, T * dim * 4, cudaMemcpyDeviceToHost, s, "y");
    must(cudaStreamSynchronize(s), "cudaStreamSynchronize");
}

}  // namespace nemochonk::moe

#endif  // NEMOCHONK_MOE_GPU