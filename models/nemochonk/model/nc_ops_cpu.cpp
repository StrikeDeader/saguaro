// models/nemochonk/model/nc_ops_cpu.cpp - the Model's composite ops on the host (nc_ops.hpp): the N0 libraries'
// host entries - kernels/mm.hpp (F32 / BF16 / Q8_0) and moe.hpp's dense_mm (every other type) for the matmul,
// dsa.cpp's index_scores / index_picks, mqa.cpp's mqa_decode, mtp.hpp's per-head core and rms norm row,
// dsa.hpp's layer_norm and quantizers, and moe.hpp's moe_forward.  The parity tests' backend.
#include "nemochonk/model/nc_ops.hpp"
#include "nemochonk/model/nc_dev.hpp"

#include "nemochonk/kernels/dsa.hpp"
#include "nemochonk/kernels/gdp.hpp"
#include "nemochonk/kernels/mm.hpp"
#include "nemochonk/kernels/mqa.hpp"
#include "nemochonk/moe/moe.hpp"
#include "nemochonk/moe/moe_act.hpp"
#include "nemochonk/mtp/mtp.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "nemochonk/kernels/gdp_body.inc"

namespace nemochonk::model::ops {

namespace k = nemochonk::kernels;

void gather_rows(void* dst, const void* src, size_t row_bytes, const int* pairs, int n) {
    for (int i = 0; i < n; ++i)
        std::memcpy(static_cast<char*>(dst) + (size_t) pairs[2 * i] * row_bytes,
                    static_cast<const char*>(src) + (size_t) pairs[2 * i + 1] * row_bytes, row_bytes);
}

void gdp_conv_seq(const float* seq, const float* kW, float* out, int64_t T, int64_t C, int64_t K) {
    if (K < 2 || K > 8) throw std::runtime_error("nemochonk model: the conv kernel width must be 2..8");
    for (int64_t t = 0; t < T; ++t)
        for (int64_t c = 0; c < C; ++c) {
            float st[8];
            for (int64_t i = 0; i < K - 1; ++i) st[i] = seq[(t + i) * C + c];
            out[t * C + c] = gdp_conv_elem(st, 1, kW + c * K, seq[(t + K - 1) * C + c], K);
        }
}

static bool mm_type(uint32_t t, k::MmWeight& w) {
    if (t == moe::kTypeF32) w = k::MmWeight::F32;
    else if (t == moe::kTypeBF16) w = k::MmWeight::BF16;
    else if (t == moe::kTypeQ8_0) w = k::MmWeight::Q8_0;
    else return false;
    return true;
}

bool mat_supported(uint32_t type) {
    k::MmWeight w;
    return mm_type(type, w) || moe::type_supported(type);
}

void matmul(const Mat& m, const float* x, float* y, int64_t rows) {
    if (rows <= 0) return;
    k::MmWeight w;
    if (mm_type(m.type, w)) {
        k::mm(m.w, w, x, y, (size_t) rows, (size_t) m.out, (size_t) m.in, nullptr);
        return;
    }
    if (!moe::type_supported(m.type))
        throw std::runtime_error("nemochonk model: no matmul for ggml type " + std::to_string(m.type));
    moe::dense_mm(m.type, static_cast<const uint8_t*>(m.w), (size_t) m.in, (size_t) m.out, x, y, (size_t) rows);
}


void release_scratch() {}

void matmul_multi(const MatOut* outs, int n, const float* x, int64_t rows) {
    if (rows <= 0) return;
    for (int i = 0; i < n; ++i) {
        const Mat& m = *outs[i].m;
        if (!outs[i].ldy || outs[i].ldy == m.out) {
            matmul(m, x, outs[i].y, rows);
            continue;
        }
        // (a host staging, not a card buffer: the CPU build's "cards" count their allocations against the plan)
        thread_local std::vector<float> t;
        t.resize((size_t) rows * (size_t) m.out);
        matmul(m, x, t.data(), rows);
        for (int64_t r = 0; r < rows; ++r)
            std::memcpy(outs[i].y + r * outs[i].ldy, t.data() + r * m.out, (size_t) m.out * 4);
    }
}

void argmax_rows(const float* x, int64_t V, int64_t rows, int32_t* out) {
    for (int64_t r = 0; r < rows; ++r) {
        const float* v = x + r * V;
        int64_t b = 0;
        for (int64_t i = 1; i < V; ++i)
            if (v[i] > v[b]) b = i;
        out[r] = (int32_t) b;
    }
}

void scatter_segs(const float* stage, const ScatterSeg* segs, int n, int64_t T) {
    for (int i = 0; i < n; ++i) {
        for (int64_t t = 0; t < T; ++t)
            std::memcpy(segs[i].y + t * segs[i].ldy, stage + t * segs[i].rows, (size_t) segs[i].rows * 4);
        stage += T * segs[i].rows;
    }
}

void rms_norm_rows(const float* x, const float* w, float* y, int64_t rows, int64_t n, float eps) {
    for (int64_t r = 0; r < rows; ++r) mtp::mtp_rms_norm(x + r * n, y + r * n, w, n, eps);
}

void layer_norm_rows(const float* x, const float* w, const float* b, float* y, int64_t rows, int64_t n, float eps) {
    for (int64_t r = 0; r < rows; ++r) dsa::layer_norm(x + r * n, w, b, (int) n, eps, y + r * n);
}

void mtp_entry_norms(const float* emb, const float* hin, const float* ew, const float* hw, float eps, float* cat,
                     int64_t rows, int64_t n) {
    // the fused launch's host arm: each entry's two norms written straight into the concat's halves - the
    // norms are rms_norm_rows's bits (the same mtp::mtp_rms_norm per row), the layout the two copy2d's bytes
    for (int64_t r = 0; r < rows; ++r) {
        mtp::mtp_rms_norm(emb + r * n, cat + r * 2 * n, ew, n, eps);
        mtp::mtp_rms_norm(hin + r * n, cat + r * 2 * n + n, hw, n, eps);
    }
}

void add(float* y, const float* a, const float* b, int64_t n) {
    for (int64_t i = 0; i < n; ++i) y[i] = a[i] + b[i];
}

void scale(float* x, float s, int64_t n) {
    for (int64_t i = 0; i < n; ++i) x[i] = x[i] * s;
}

void tp_sum_f32(const NcTpPartsF32& parts, int64_t nm, float* out, int64_t n, void* stream) {
    (void) stream;
    // the member order fixed (glm_tp_sum.inc:24-29's body): parts[0] first, then the adds in order
    for (int64_t i = 0; i < n; ++i) {
        float a = parts.p[0][i];
        for (int64_t j = 1; j < nm; ++j) a += parts.p[j][i];
        out[i] = a;
    }
}

void kv_store(std::int8_t* code, long long code_stride, float* scale, long long scale_stride, const float* kk,
              const float* v, int64_t rows, int dim) {
    for (int64_t r = 0; r < rows; ++r)
        mqa::quant_kv_token(kk + r * dim, v + r * dim, dim, code + r * code_stride, scale + r * scale_stride);
}

void key_store(std::int8_t* code, float* scale, const float* ik, int64_t rows, int dim) {
    for (int64_t r = 0; r < rows; ++r) dsa::quant_key(ik + r * dim, dim, code + r * dim, scale + r);
}

void key_store_ln(std::int8_t* code, float* scale, const float* x, const float* w, const float* b, float eps,
                  int64_t rows, int dim) {
    // the fused launch's host arm: each row normed then stored - the two calls' bytes (the norm's input is
    // the raw row; on the unfused path the store reads the standalone norm's output, row for row the same)
    std::vector<float> normed((size_t) rows * (size_t) dim);
    for (int64_t r = 0; r < rows; ++r) {
        dsa::layer_norm(x + r * dim, w, b, dim, eps, normed.data() + r * dim);
        dsa::quant_key(normed.data() + r * dim, dim, code + r * dim, scale + r);
    }
}

void index_scores_i8(const float* iq, const float* iw, const std::int8_t* kcode, const float* kscale, int n0, int T,
                     int n, int heads, int dim, float* out) {
    dsa::index_scores_i8(iq, kcode, kscale, iw, n0, T, n, heads, dim, out);
}

void index_scores_f32(const float* iq, const float* iw, const float* ik, int n0, int T, int n, int heads, int dim,
                      float* out) {
    dsa::index_scores_f32(iq, ik, iw, n0, T, n, heads, dim, out);
}

void index_picks(const float* score, long long stride, int n0, int T, int topk, int* picks, float* margin) {
    std::vector<float> scratch((size_t) n0 + (size_t) T + 1);
    for (int t = 0; t < T; ++t) std::fill(picks + (size_t) t * topk, picks + (size_t) (t + 1) * topk, -1);
    dsa::index_picks(score, stride, n0, T, topk, scratch.data(), picks, margin);
}

void mqa_i8(const float* q, const std::int8_t* code, long long cs, const float* scale, long long ss,
            const int* picks, int n0, int T, const mqa::Config& c, int splits, float* out, int) {
    std::vector<int> np((size_t) T);
    for (int t = 0; t < T; ++t) np[(size_t) t] = std::min(n0 + t + 1, c.topk);
    if (T == 1) mqa::mqa_decode(q, code, cs, scale, ss, picks, c.topk, np.data(), T, c, splits, out);
    else mqa::mqa_prefill(q, code, cs, scale, ss, picks, c.topk, np.data(), T, c, 64, out);
}

// The fake-card build holds the card build's device buffers (the MQA workspace here, the MoE layers' activations in
// moe_make) on its fake cards, so the cards' allocated bytes are the card build's; the CPU build holds none.
#if NEMOCHONK_MODEL_FAKE
namespace {
std::vector<dev::Buf>& held(int d) {
    static std::vector<dev::Buf> h[16];
    if (d < 0 || d >= 16) throw std::runtime_error("nemochonk model: card index past the ops scratch table");
    return h[d];
}
}  // namespace
static std::vector<dev::Buf>& act_held(int d) {
    static std::vector<dev::Buf> h[16];
    if (d < 0 || d >= 16) throw std::runtime_error("nemochonk model: card index past the MoE arena table");
    return h[d];
}
void mqa_reserve(int heads, int dim, int topk, int splits, size_t max_T) {
    if (topk <= 0) return;
    std::vector<dev::Buf>& h = held(dev::current_device());
    h.clear();
    h.emplace_back(max_T * sizeof(int));
    h.emplace_back(mqa::ws_layout(64, heads, dim, topk, std::max(1, splits)).bytes);
}
void scratch_release() {
    const int d = dev::current_device();
    if (d >= 0 && d < 16) held(d).clear(), act_held(d).clear();
}
#else
void mqa_reserve(int, int, int, int, size_t) {}
void scratch_release() {}
#endif

void attn_f32(const float* q, const float* K, const float* V, const int* picks, int T, int heads, int head_dim,
              int topk, float* out) {
    const double sq = std::sqrt((double) head_dim);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < heads; ++h)
            mtp::mtp_attn_head(q + ((size_t) t * heads + h) * head_dim, K, V, picks + (size_t) t * topk, topk,
                               head_dim, sq, out + ((size_t) t * heads + h) * head_dim);
}

struct MoeLayer {
    moe::Layer L;
    moe::MoeResult R;
    std::vector<float> slots;   // (T, k, latent): the split run's
};
void MoeLayerDeleter::operator()(MoeLayer* p) const { delete p; }

MoeLayerPtr moe_make(const moe::Layer& host, size_t max_T, bool) {
    MoeLayerPtr p(new MoeLayer);
    p->L = host;
#if NEMOCHONK_MODEL_FAKE   // the card build's one activation set a card (nc_ops_gpu.cu ActArena), on the fake card
    const moe::ActSizes A = moe::act_sizes(host.p.dim, host.p.experts, host.p.top_k, host.p.latent, host.p.ffn, max_T);
    std::vector<dev::Buf>& a = act_held(dev::current_device());
    a.resize(moe::ActSizes::kBuffers);
    for (int i = 0; i < moe::ActSizes::kBuffers; ++i)
        if (a[(size_t) i].size() < A.at(i)) a[(size_t) i] = dev::Buf(A.at(i));
#else
    (void) max_T;
#endif
    return p;
}

void moe_run(MoeLayer& L, const float* x, const float* routed, size_t T, float* y) {
    if (T == 0) return;
    moe::moe_forward(L.L, x, routed, T, L.R);
    std::memcpy(y, L.R.y.data(), T * L.L.p.dim * sizeof(float));
}

size_t moe_device_bytes(const MoeLayer&) { return 0; }

const moe::Layer& moe_layer(const MoeLayer& L) { return L.L; }
bool moe_routes_on_card() { return false; }
bool moe_experts_on_card_ok(uint32_t, uint32_t) { return true; }

// moe_forward's lines, split at the experts (the same operations in the same order: the bits are its bits)
void moe_front(MoeLayer& M, const float* routed, size_t T, int32_t* ids_h, float* latent_h) {
    const moe::Layer& L = M.L;
    const moe::LayerParams& p = L.p;
    moe::MoeResult& R = M.R;
    const size_t ne = p.experts, k = p.top_k, dim = p.dim, lat = p.latent;
    R.logits.assign(T * ne, 0);
    R.probs.assign(T * ne, 0);
    R.sel.assign(T * ne, 0);
    R.ids.assign(T * k, 0);
    R.weights.assign(T * k, 0);
    R.latent.assign(T * lat, 0);
    moe::dense_mm(L.t_gate, L.gate, dim, ne, routed, R.logits.data(), T);
    for (size_t i = 0; i < T * ne; ++i) R.probs[i] = moe::sigmoid_f32(R.logits[i]);
    for (size_t t = 0; t < T; ++t) {
        for (size_t e = 0; e < ne; ++e)
            R.sel[t * ne + e] = (p.bias_in_score_space ? R.probs[t * ne + e] : R.logits[t * ne + e]) + L.bias[e];
        moe::topk_row(R.sel.data() + t * ne, ne, k, R.ids.data() + t * k);
        moe::route_weights(R.probs.data() + t * ne, R.ids.data() + t * k, R.weights.data() + t * k, k,
                           p.routed_scale, p.renorm);
    }
    moe::dense_mm(L.t_lat_down, L.lat_down, dim, lat, routed, R.latent.data(), T);
    M.slots.assign(T * k * lat, 0.0f);
    std::memcpy(ids_h, R.ids.data(), T * k * 4);
    std::memcpy(latent_h, R.latent.data(), T * lat * 4);
}

void moe_put_slots(MoeLayer& M, size_t T, const float* slots_h) {
    std::memcpy(M.slots.data(), slots_h, T * M.L.p.top_k * M.L.p.latent * 4);
}

void moe_experts(MoeLayer& M, size_t T, const uint8_t* const* up_tab, const uint8_t* const* down_tab) {
    const moe::Layer& L = M.L;
    const size_t ne = L.p.experts, k = L.p.top_k, lat = L.p.latent, fexp = L.p.ffn;
    std::vector<float> a(fexp);
    for (size_t e = 0; e < ne; ++e) {
        const uint8_t* up_e = up_tab ? up_tab[e] : L.up + moe::row_bytes(L.t_up, fexp * lat) * e;
        const uint8_t* dn_e = down_tab ? down_tab[e] : L.down + moe::row_bytes(L.t_down, lat * fexp) * e;
        if (!up_e || !dn_e) continue;
        for (size_t t = 0; t < T; ++t)
            for (size_t j = 0; j < k; ++j) {
                if (M.R.ids[t * k + j] != (int32_t) e) continue;
                moe::expert_up(L.t_up, up_e, lat, fexp, M.R.latent.data() + t * lat, a.data(), L.p.clamp);
                moe::expert_down(L.t_down, dn_e, fexp, lat, a.data(), M.slots.data() + (t * k + j) * lat);
            }
    }
}

void moe_experts_ep(MoeLayer& M, size_t T, const uint8_t* const* up_tab, const uint8_t* const* down_tab, int, int,
                    const uint8_t* const* far_up, const uint8_t* const* far_down, const uint8_t* const*) {
    // (host memory is every "card's": the pair's two tables merged, the owner's row where it has one - the card
    // build's ep_merge order - so the fake-card host runs the same layout the cards do)
    const size_t ne = M.L.p.experts;
    std::vector<const uint8_t*> up(ne), dn(ne);
    for (size_t e = 0; e < ne; ++e) {
        const bool own = up_tab && up_tab[e] && down_tab && down_tab[e];
        up[e] = own ? up_tab[e] : (far_up ? far_up[e] : nullptr);
        dn[e] = own ? down_tab[e] : (far_down ? far_down[e] : nullptr);
    }
    moe_experts(M, T, up.data(), dn.data());
}

void ep_merge(float* slots, const float* far_slots, const int32_t* ids, const uint8_t* const* up_tab,
              const uint8_t* const* far_up_own, int64_t items, int lat) {
    for (int64_t i = 0; i < items; ++i)
        if (ids[i] >= 0 && !up_tab[ids[i]] && far_up_own[ids[i]])
            std::memcpy(slots + i * lat, far_slots + i * lat, (size_t) lat * 4);
}

void moe_ep_reserve(MoeLayer&, int, int) {}   // (the CPU twin runs the merged tables: no buffers)

void moe_back(MoeLayer& M, const float* x, size_t T, float* y) {
    const moe::Layer& L = M.L;
    const moe::LayerParams& p = L.p;
    moe::MoeResult& R = M.R;
    const size_t k = p.top_k, dim = p.dim, lat = p.latent, fexp = p.ffn;
    R.acc.assign(T * lat, 0);
    R.routed.assign(T * lat, 0);
    for (size_t t = 0; t < T; ++t)   // moe_forward's expert order is the picks' order (ascending ids)
        for (size_t j = 0; j < k; ++j)
            for (size_t i = 0; i < lat; ++i) R.acc[t * lat + i] += M.slots[(t * k + j) * lat + i] * R.weights[t * k + j];
    for (size_t t = 0; t < T; ++t)
        moe::rms_norm(R.acc.data() + t * lat, R.routed.data() + t * lat, L.routed_norm, lat, p.eps);
    std::vector<float> si(T * fexp), sh(T * dim), ly(T * dim);
    moe::dense_mm(L.t_sh_up, L.sh_up, dim, fexp, x, si.data(), T);
    moe::relu2_clamp(si.data(), si.data(), T * fexp, p.clamp);
    moe::dense_mm(L.t_sh_down, L.sh_down, fexp, dim, si.data(), sh.data(), T);
    moe::dense_mm(L.t_lat_up, L.lat_up, lat, dim, R.routed.data(), ly.data(), T);
    for (size_t i = 0; i < T * dim; ++i) y[i] = sh[i] + ly[i];
}

void step_pend_in(const void*, const float*, float*, int, int, int64_t) {}
void step_pend_out(const void*, const float*, const float*, int, int, int64_t) {}
void argmax_prob_rows(const float* x, int64_t V, int64_t rows, int32_t* idx, float* p) {
    for (int64_t r = 0; r < rows; ++r) {
        const float* v = x + r * V;
        const int64_t b = std::max_element(v, v + V) - v;
        double z = 0;
        for (int64_t i = 0; i < V; ++i) z += std::exp((double) v[i] - (double) v[b]);
        idx[r] = (int32_t) b, p[r] = (float) (1.0 / z);
    }
}
bool moe_read_ready(const MoeLayer&, size_t) { return false; }
size_t moe_read_bytes(size_t, size_t, size_t, size_t, size_t, size_t) { return 0; }
void moe_read_reserve(MoeLayer&, int) {}
void moe_picks_install() {}
void moe_read_front(MoeLayer&, const float*, size_t) {}
void moe_read_finish(MoeLayer&, const float*, size_t, float*, const uint8_t* const*, const uint8_t* const*, int,
                     const uint8_t* const*, const uint8_t* const*) {}

void KernelScratchShape::merge(const KernelScratchShape& o) {
    rows = std::max(rows, o.rows), mm_in = std::max(mm_in, o.mm_in), mm_out = std::max(mm_out, o.mm_out);
    moe_in = std::max(moe_in, o.moe_in), moe_items = std::max(moe_items, o.moe_items);
    native |= o.native;
    if (o.gdp_rh > gdp_rh) gdp_rh = o.gdp_rh, gdp_tier = o.gdp_tier;
    mqa_heads = std::max(mqa_heads, o.mqa_heads), mqa_dim = std::max(mqa_dim, o.mqa_dim);
    mqa_topk = std::max(mqa_topk, o.mqa_topk);
}
// the CPU backend's kernels take host memory as they go: no card scratch
size_t nc_kernel_scratch_bytes(int, const KernelScratchShape&) { return 0; }
bool kernel_scratch_reserve(int, const KernelScratchShape&) { return true; }

}  // namespace nemochonk::model::ops
