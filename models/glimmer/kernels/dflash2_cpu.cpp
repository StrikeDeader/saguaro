// models/glimmer/kernels/dflash2_cpu.cpp - the DFlash-2 drafter's CPU backend: the same body as
// dflash2.cu (dflash2_body.inc) run as plain host loops.  This is the backend every test in GL0.7
// runs and the one a build without CUDA / HIP gets; the API's contracts live in dflash2.hpp.
//
// Numerics: the GEMVs, norms and the embedding gather are GL0.4's entries run on this host backend
// (a GEMV row's f32 products in double, rounded once; ggml-cpu's norm order), and the drafter's own
// ops - the convolution's taps, the attention's scores / softmax / weighted sum, the selector's
// codebook dot and its probability - accumulate in double and round once to f32 (dflash2_body.inc's
// note).  That is ref.py's convention, the one the goldens are held to.
#include "glimmer/kernels/dflash2.hpp"

#include "glimmer/kernels/head.hpp"

#include "dflash2_body.inc"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace glimmer::kernels {

// (The scratch plan and the block's tokens - kCtxChunk, kHeadDimMax, ScratchPlan, scratch_plan,
// scratch_floats, block_tokens - come from dflash2_body.inc, shared with dflash2.cu so the two
// backends cannot price the class's state differently.)

// ---- the gate

bool dflash2_gate_ok(const DFlash2Geometry& g, std::string& why) {
    if (g.taps.empty()) {
        why = "the drafter names no target tap layers";
        return false;
    }
    {
        std::vector<int> sorted = g.taps;
        std::sort(sorted.begin(), sorted.end());
        if (sorted.front() < 0 || std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
            why = "target tap layers must be distinct and nonnegative";
            return false;
        }
    }
    if (g.head_dim < 2 || g.head_dim % 2 != 0 || g.head_dim > kHeadDimMax) {
        why = "head dim must be even in 2..256";
        return false;
    }
    if (g.n_layer < 1 || g.n_layer > 64) {
        why = "the drafter must have 1..64 layers";
        return false;
    }
    if (g.q_heads < 1 || g.kv_heads < 1 || g.q_heads % g.kv_heads != 0) {
        why = "query heads must be a whole multiple of the key/value heads";
        return false;
    }
    if (g.n_embd < 32 || g.n_embd % 32 != 0) {
        why = "hidden must be a positive multiple of 32";
        return false;
    }
    if (g.n_ff < 32 || g.n_ff % 32 != 0) {
        why = "the intermediate must be a positive multiple of 32";
        return false;
    }
    if (g.conv_group < 1 || g.n_embd % g.conv_group != 0) {
        why = "the convolution group must divide hidden";
        return false;
    }
    const int64_t projected = dflash2_conv_stride(g);
    if (projected < 32 || projected % 32 != 0) {
        why = "the convolution's dynamic projection must be a multiple of 32";
        return false;
    }
    if (g.conv_kernel < 1 || g.conv_kernel > g.block) {
        why = "the convolution must have 1..block taps";
        return false;
    }
    if (g.block < 2) {
        why = "the block must have at least 2 rows (the anchor and a mask)";
        return false;
    }
    if (g.window < 1) {
        why = "the sliding window must be positive";
        return false;
    }
    if (g.rank < 1 || g.rank > 256) {
        why = "the selector's rank must be in 1..256";
        return false;
    }
    if (g.top_k < 1 || g.top_k > 256) {
        why = "the selector's top-k must be in 1..256";
        return false;
    }
    if (g.n_embd < (int64_t) g.top_k * (g.top_k + 1)) {
        why = "hidden size is too small for the selector lattice";   // llama.cpp's dflash.cpp check
        return false;
    }
    if (g.vocab <= 0 || g.mask_token < 0 || g.mask_token >= g.vocab) {
        why = "the vocabulary or the mask token is out of range";
        return false;
    }
    if (!(g.rope_theta > 0.0f) || !(g.eps > 0.0f)) {
        why = "the rope theta and the eps must be positive";
        return false;
    }
    return true;
}

// ---- the load-time widening (the plan's "BF16 conv / selector widened to FP16 at load (clamp out
// of range) or FP32 on sm_60/61"): F32 exact, FP16 clamped.

void df2_widen_bf16(const uint16_t* src, float* dst, int64_t n) {
    for (int64_t i = 0; i < n; ++i) dst[i] = df2::bf16_to_f32(src[i]);
}

void df2_widen_bf16_fp16(const uint16_t* src, uint16_t* dst, int64_t n) {
    for (int64_t i = 0; i < n; ++i)
        dst[i] = maya::kernels::f16_from_f32(detail::clamp_fp16(df2::bf16_to_f32(src[i])));
}

// ---- the entries

void df2_conv(const float* x, const float* dyn, int64_t dyn_stride, const float* base,
              const float* resid, float* out, int64_t rows, int64_t H, int64_t group, int64_t kernel,
              void* stream) {
    (void) stream;
    for (int64_t r = 0; r < rows; ++r) {
        const float* dyn_row = dyn + (size_t) r * (size_t) dyn_stride;
        for (int64_t c = 0; c < H; ++c) {
            const float v = df2::conv_elem(x, dyn_row, base, r, c, H, group, kernel);
            out[(size_t) r * (size_t) H + (size_t) c] =
                resid != nullptr ? resid[(size_t) r * (size_t) H + (size_t) c] + v : v;
        }
    }
}

void df2_rope_table(const int32_t* pos, int64_t rows, float theta, int64_t rope_dim, float* table,
                    void* stream) {
    (void) stream;
    for (int64_t r = 0; r < rows; ++r)
        df2::rope_table_row(pos[r], theta, rope_dim, table + (size_t) r * (size_t) rope_dim);
}

void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk,
                      const float* table, float* qo, float* ko, int64_t rows, int64_t q_heads,
                      int64_t k_heads, int64_t head_dim, float eps, void* stream) {
    (void) stream;
    float y[(size_t) kHeadDimMax];
    for (int64_t r = 0; r < rows; ++r) {
        const float* tab = table + (size_t) r * (size_t) head_dim;
        for (int64_t h = 0; h < q_heads; ++h)
            df2::norm_rope_head(q + ((size_t) r * (size_t) q_heads + (size_t) h) * (size_t) head_dim,
                                gq, eps, tab, y,
                                qo + ((size_t) r * (size_t) q_heads + (size_t) h) * (size_t) head_dim,
                                head_dim);
        for (int64_t h = 0; h < k_heads; ++h)
            df2::norm_rope_head(k + ((size_t) r * (size_t) k_heads + (size_t) h) * (size_t) head_dim,
                                gk, eps, tab, y,
                                ko + ((size_t) r * (size_t) k_heads + (size_t) h) * (size_t) head_dim,
                                head_dim);
    }
}

void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos,
                 const float* table, float* kring, float* vring, int64_t slots, int64_t rows,
                 int64_t heads, int64_t head_dim, float eps, void* stream) {
    (void) stream;
    float y[(size_t) kHeadDimMax], rot[(size_t) kHeadDimMax];
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t slot = ((int64_t) pos[r]) % slots;
        const float* tab = table + (size_t) r * (size_t) head_dim;
        for (int64_t h = 0; h < heads; ++h) {
            const size_t at = ((size_t) h * (size_t) slots + (size_t) slot) * (size_t) head_dim;
            df2::norm_rope_head(kin + ((size_t) r * (size_t) heads + (size_t) h) * (size_t) head_dim,
                                gk, eps, tab, y, rot, head_dim);
            std::memcpy(kring + at, rot, (size_t) head_dim * sizeof(float));
            std::memcpy(vring + at,
                         vin + ((size_t) r * (size_t) heads + (size_t) h) * (size_t) head_dim,
                         (size_t) head_dim * sizeof(float));
        }
    }
}

void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk,
                   const float* vblk, int64_t s, int64_t slots, int64_t window, int64_t rows,
                   int64_t q_heads, int64_t kv_heads, int64_t head_dim, bool causal, float* out,
                   void* stream) {
    (void) stream;
    const int64_t gqa = q_heads / kv_heads;
    const float scale = df2::attn_scale(head_dim);
    std::vector<double> scores((size_t) window + (size_t) rows);
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t p = s + r;
        const int64_t lo = p - window + 1 > 0 ? p - window + 1 : 0;   // j > p - window, j < s
        const int64_t nctx = s - lo;
        for (int64_t h = 0; h < q_heads; ++h) {
            const int64_t kvh = h / gqa;
            const float* qrow = q + ((size_t) r * (size_t) q_heads + (size_t) h) * (size_t) head_dim;
            double* sc = scores.data();
            for (int64_t j = lo; j < s; ++j) {
                const float* krow =
                    kring + ((size_t) kvh * (size_t) slots + (size_t) (j % slots)) * (size_t) head_dim;
                sc[j - lo] = df2::attn_score(qrow, krow, head_dim, scale);
            }
            for (int64_t j2 = 0; j2 < rows; ++j2) {
                const int64_t at = nctx + j2;
                if (causal && j2 > r) {
                    sc[at] = -INFINITY;
                    continue;
                }
                const float* krow =
                    kblk + ((size_t) j2 * (size_t) kv_heads + (size_t) kvh) * (size_t) head_dim;
                sc[at] = df2::attn_score(qrow, krow, head_dim, scale);
            }
            const int64_t nkeys = nctx + rows;
            df2::attn_softmax(sc, nkeys);
            float* o = out + ((size_t) r * (size_t) q_heads + (size_t) h) * (size_t) head_dim;
            for (int64_t d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int64_t j = lo; j < s; ++j)
                    acc += sc[j - lo] *
                           (double) vring[((size_t) kvh * (size_t) slots + (size_t) (j % slots)) *
                                              (size_t) head_dim + (size_t) d];
                for (int64_t j2 = 0; j2 < rows; ++j2) {
                    if (causal && j2 > r) continue;
                    acc += sc[nctx + j2] *
                           (double) vblk[((size_t) j2 * (size_t) kv_heads + (size_t) kvh) *
                                             (size_t) head_dim + (size_t) d];
                }
                o[d] = (float) acc;
            }
        }
    }
}

void df2_topk(const float* logits, int64_t lstride, int64_t n, int64_t rows, int64_t top_k,
              float* val, int32_t* tok, void* stream) {
    (void) stream;
    std::vector<uint8_t> taken((size_t) n);
    for (int64_t r = 0; r < rows; ++r) {
        std::fill(taken.begin(), taken.end(), 0);
        const float* row = logits + (size_t) r * (size_t) lstride;
        for (int64_t k = 0; k < top_k; ++k) {
            float bv = -INFINITY;
            int64_t bi = -1;
            for (int64_t i = 0; i < n; ++i) {
                if (taken[(size_t) i]) continue;
                // bi < 0 takes the first free column whatever its value (a row of -inf logits - the
                // d2t scatter's padding - still yields columns, in index order)
                if (bi < 0 || df2::topk_better(row[i], i, bv, bi)) {
                    bv = row[i];
                    bi = i;
                }
            }
            if (bi < 0) break;   // fewer columns than top_k: the contract's n >= top_k was broken
            taken[(size_t) bi] = 1;
            val[(size_t) r * (size_t) top_k + (size_t) k] = bv;
            tok[(size_t) r * (size_t) top_k + (size_t) k] = (int32_t) bi;
        }
    }
}

void df2_select(const float* hp, const float* val, const int32_t* tok, const float* pred_cb,
                const float* succ_cb, int64_t rank, int64_t top_k, int64_t vocab, int64_t rows,
                int32_t prev0, int32_t* out_tok, float* out_prob, void* stream) {
    (void) stream;
    (void) vocab;
    std::vector<float> vp((size_t) rank), sc((size_t) top_k);
    int32_t prev = prev0;
    for (int64_t i = 0; i < rows; ++i) {
        const float* hpr = hp + (size_t) i * (size_t) rank;
        for (int64_t r = 0; r < rank; ++r)
            vp[(size_t) r] = pred_cb[(size_t) prev * (size_t) rank + (size_t) r] * hpr[r];
        for (int64_t j = 0; j < top_k; ++j) {
            const int32_t t = tok[(size_t) i * (size_t) top_k + (size_t) j];
            sc[(size_t) j] = df2::select_score(val[(size_t) i * (size_t) top_k + (size_t) j],
                                               df2::cb_dot(succ_cb + (size_t) t * (size_t) rank,
                                                           vp.data(), rank));
        }
        int64_t pick = 0;
        for (int64_t j = 1; j < top_k; ++j)
            if (sc[(size_t) j] > sc[(size_t) pick]) pick = j;
        out_tok[i] = tok[(size_t) i * (size_t) top_k + (size_t) pick];
        out_prob[i] = df2::select_prob(sc.data(), top_k, pick);
        prev = out_tok[i];
    }
}

void df2_embed(int type, const void* w, const std::int32_t* tokens, int64_t n_embd, int64_t n,
               float* out, void* stream) {
    (void) stream;
    if (!supported(type))
        throw std::runtime_error("glimmer::kernels: unsupported ggml type " + std::to_string(type));
    if (n <= 0) return;
    const std::size_t wr = weight_bytes(type, n_embd, 1);
    std::vector<float> row((size_t) n_embd);
    const uint8_t* wp = (const uint8_t*) w;
    for (int64_t t = 0; t < n; ++t) {
        detail::dequant_row(type, wp + (size_t) tokens[t] * wr, row.data(), n_embd);
        std::memcpy(out + (size_t) t * (size_t) n_embd, row.data(), (size_t) n_embd * sizeof(float));
    }
}

// ---- the class

Dflash2::Dflash2(const DFlash2Geometry& geom) : g_(geom) {
    std::string why;
    if (!dflash2_gate_ok(g_, why)) throw std::invalid_argument("glimmer::kernels::Dflash2: " + why);
    const int64_t L = g_.n_layer, NKV = g_.kv_heads, HD = g_.head_dim, slots = ring_slots();
    own_ring_ = ring_ = new float[(size_t) L * 2 * (size_t) NKV * (size_t) slots * (size_t) HD];
    std::memset(ring_, 0, ring_bytes());
    alloc_scratch();
}

Dflash2::~Dflash2() {
    delete[] own_ring_;
    delete[] scr_;
    delete[] toptok_;
    delete[] pos_;
}

size_t dflash2_state_bytes(const DFlash2Geometry& g, int) {
    return (size_t) g.n_layer * 2 * (size_t) g.kv_heads * (size_t) (g.window + g.block) * (size_t) g.head_dim * sizeof(float) +
           scratch_floats(scratch_plan(g)) * sizeof(float) +
           (size_t) ((g.block - 1) * g.top_k + std::max<int64_t>(kCtxChunk, g.block)) * sizeof(std::int32_t);
}

void Dflash2::alloc_scratch() {
    const ScratchPlan p = scratch_plan(g_);
    scr_ = new float[scratch_floats(p)];
    toptok_ = new int32_t[(size_t) (g_.block - 1) * (size_t) g_.top_k];
    pos_ = new int32_t[(size_t) std::max<int64_t>(kCtxChunk, g_.block)];
    float* q = scr_;
    ctx_a_ = q;  q += p.ctx_a;
    ctx_k_ = q;  q += p.ctx_k;
    ctx_v_ = q;  q += p.ctx_v;
    ctx_tab_ = q;  q += p.ctx_tab;
    inpL_ = q;  q += p.inpL;
    xn_ = q;  q += p.xn;
    xn2_ = q;  q += p.xn2;
    dyn_ = q;  q += p.dyn;
    q_ = q;  q += p.q;
    k_ = q;  q += p.k;
    qn_ = q;  q += p.qn;
    kblk_ = q;  q += p.kblk;
    v_ = q;  q += p.v;
    ao_ = q;  q += p.ao;
    o_ = q;  q += p.o;
    gate_ = q;  q += p.gate;
    up_ = q;  q += p.up;
    act_ = q;  q += p.act;
    mlp_ = q;  q += p.mlp;
    tab_ = q;  q += p.tab;
    hp_ = q;  q += p.hp;
    topval_ = q;
    scratch_bytes_ = scratch_floats(p) * sizeof(float) +
                     (size_t) ((g_.block - 1) * g_.top_k + std::max<int64_t>(kCtxChunk, g_.block)) *
                         sizeof(std::int32_t);
}

void Dflash2::reset() { have_ctx_ = 0; }

void Dflash2::use_ring(float* ring) { ring_ = ring != nullptr ? ring : own_ring_; }

void Dflash2::bind_weights(const DFlash2Weights& w) {
    const int64_t L = g_.n_layer;
    if (!supported(w.matrix_type))
        throw std::runtime_error("glimmer::kernels::Dflash2: unsupported matrix ggml type " +
                                 std::to_string(w.matrix_type));
    if (w.fc == nullptr || w.enc_norm == nullptr || w.out_norm == nullptr || w.sel_hidden == nullptr ||
        w.pred_cb == nullptr || w.succ_cb == nullptr)
        throw std::runtime_error("glimmer::kernels::Dflash2: a weight is missing");
    if ((int64_t) w.q.size() != L || (int64_t) w.k.size() != L || (int64_t) w.v.size() != L ||
        (int64_t) w.o.size() != L || (int64_t) w.gate.size() != L || (int64_t) w.up.size() != L ||
        (int64_t) w.down.size() != L || (int64_t) w.attn_norm.size() != L ||
        (int64_t) w.ffn_norm.size() != L || (int64_t) w.q_norm.size() != L ||
        (int64_t) w.k_norm.size() != L || (int64_t) w.attn_conv_proj.size() != L ||
        (int64_t) w.ffn_conv_proj.size() != L || (int64_t) w.attn_conv_base.size() != L ||
        (int64_t) w.ffn_conv_base.size() != L)
        throw std::runtime_error(
            "glimmer::kernels::Dflash2: the per-layer weight counts disagree with the geometry");
    for (int64_t l = 0; l < L; ++l) {
        const bool null = w.q[l] == nullptr || w.k[l] == nullptr || w.v[l] == nullptr ||
                          w.o[l] == nullptr || w.gate[l] == nullptr || w.up[l] == nullptr ||
                          w.down[l] == nullptr || w.attn_norm[l] == nullptr || w.ffn_norm[l] == nullptr ||
                          w.q_norm[l] == nullptr || w.k_norm[l] == nullptr ||
                          w.attn_conv_proj[l] == nullptr || w.ffn_conv_proj[l] == nullptr ||
                          w.attn_conv_base[l] == nullptr || w.ffn_conv_base[l] == nullptr;
        if (null)
            throw std::runtime_error("glimmer::kernels::Dflash2: a layer-" + std::to_string(l) +
                                     " weight is missing");
    }
    w_ = w;
}

void Dflash2::bind_target(int embd_type, const void* embd) {
    if (!supported(embd_type))
        throw std::runtime_error("glimmer::kernels::Dflash2: unsupported embedding ggml type " +
                                 std::to_string(embd_type));
    if (embd == nullptr)
        throw std::runtime_error("glimmer::kernels::Dflash2: the target embedding is not bound");
    embd_type_ = embd_type;
    embd_ = embd;
}

void Dflash2::context(const float* taps, int64_t n, int64_t pos0) {
    if (w_.fc == nullptr)
        throw std::runtime_error("glimmer::kernels::Dflash2: weights not bound");
    if (n < 0) throw std::invalid_argument("glimmer::kernels::Dflash2::context: n is negative");
    if (n == 0) return;
    const int64_t N = g_.n_embd, NKV = g_.kv_heads, HD = g_.head_dim, L = g_.n_layer;
    const int64_t slots = ring_slots(), tap_n = (int64_t) g_.taps.size() * N;
    for (int64_t r0 = 0; r0 < n; r0 += kCtxChunk) {
        const int64_t m = std::min<int64_t>(kCtxChunk, n - r0);
        for (int64_t i = 0; i < m; ++i) pos_[i] = (int32_t) (pos0 + r0 + i);
        df2_rope_table(pos_, m, g_.rope_theta, HD, ctx_tab_, nullptr);
        gemv(w_.matrix_type, w_.fc, taps + (size_t) r0 * (size_t) tap_n, ctx_a_, tap_n, N, m, nullptr);
        rms_norm(ctx_a_, w_.enc_norm, g_.eps, N, m, ctx_a_, nullptr);
        for (int64_t l = 0; l < L; ++l) {
            gemv(w_.matrix_type, w_.k[l], ctx_a_, ctx_k_, N, NKV * HD, m, nullptr);
            gemv(w_.matrix_type, w_.v[l], ctx_a_, ctx_v_, N, NKV * HD, m, nullptr);
            float* kr = ring_ + (size_t) l * 2 * (size_t) NKV * (size_t) slots * (size_t) HD;
            float* vr = kr + (size_t) NKV * (size_t) slots * (size_t) HD;
            df2_kv_ring(ctx_k_, ctx_v_, w_.k_norm[l], pos_, ctx_tab_, kr, vr, slots, m, NKV, HD,
                        g_.eps, nullptr);
        }
    }
    have_ctx_ = std::max(have_ctx_, pos0 + n);
}

void Dflash2::block(const float* taps, int64_t n_new, int64_t pos0, int32_t anchor, float* fn, int64_t /*want*/) {
    if (w_.fc == nullptr)
        throw std::runtime_error("glimmer::kernels::Dflash2: weights not bound");
    if (embd_ == nullptr)
        throw std::runtime_error("glimmer::kernels::Dflash2: the target embedding is not bound");
    if (n_new < 0)
        throw std::invalid_argument("glimmer::kernels::Dflash2::block: n_new is negative");
    if (fn == nullptr)
        throw std::invalid_argument("glimmer::kernels::Dflash2::block: fn is null");
    if (n_new > 0) context(taps, n_new, pos0);
    const int64_t N = g_.n_embd, I = g_.n_ff, L = g_.n_layer, NH = g_.q_heads, NKV = g_.kv_heads;
    const int64_t HD = g_.head_dim, B = g_.block, projected = dflash2_conv_stride(g_);
    const int64_t groups = N / g_.conv_group;
    const int64_t s = pos0 + n_new;
    std::vector<std::int32_t> toks((size_t) B);
    block_tokens(g_, anchor, toks.data());
    df2_embed(embd_type_, embd_, toks.data(), N, B, inpL_, nullptr);
    for (int64_t i = 0; i < B; ++i) pos_[i] = (int32_t) (s + i);
    df2_rope_table(pos_, B, g_.rope_theta, HD, tab_, nullptr);
    const int64_t slots = ring_slots();
    for (int64_t l = 0; l < L; ++l) {
        float* kr = ring_ + (size_t) l * 2 * (size_t) NKV * (size_t) slots * (size_t) HD;
        float* vr = kr + (size_t) NKV * (size_t) slots * (size_t) HD;
        rms_norm(inpL_, w_.attn_norm[l], g_.eps, N, B, xn_, nullptr);
        gemv(w_.conv_type, w_.attn_conv_proj[l], xn_, dyn_, N, projected, B, nullptr);
        df2_conv(xn_, dyn_, projected, w_.attn_conv_base[l], nullptr, xn2_, B, N, g_.conv_group,
                 g_.conv_kernel, nullptr);
        gemv(w_.matrix_type, w_.q[l], xn2_, q_, N, NH * HD, B, nullptr);
        gemv(w_.matrix_type, w_.k[l], xn2_, k_, N, NKV * HD, B, nullptr);
        gemv(w_.matrix_type, w_.v[l], xn2_, v_, N, NKV * HD, B, nullptr);
        df2_norm_rope_qk(q_, k_, w_.q_norm[l], w_.k_norm[l], tab_, qn_, kblk_, B, NH, NKV, HD,
                         g_.eps, nullptr);
        df2_attention(qn_, kr, vr, kblk_, v_, s, slots, g_.window, B, NH, NKV, HD, g_.causal, ao_,
                      nullptr);
        gemv(w_.matrix_type, w_.o[l], ao_, o_, NH * HD, N, B, nullptr);
        df2_conv(o_, dyn_ + (size_t) g_.conv_kernel * (size_t) groups, projected,
                 w_.attn_conv_base[l] + (size_t) N * (size_t) g_.conv_kernel, inpL_, inpL_, B, N,
                 g_.conv_group, g_.conv_kernel, nullptr);
        rms_norm(inpL_, w_.ffn_norm[l], g_.eps, N, B, xn_, nullptr);
        gemv(w_.conv_type, w_.ffn_conv_proj[l], xn_, dyn_, N, projected, B, nullptr);
        df2_conv(xn_, dyn_, projected, w_.ffn_conv_base[l], nullptr, xn2_, B, N, g_.conv_group,
                 g_.conv_kernel, nullptr);
        gemv(w_.matrix_type, w_.gate[l], xn2_, gate_, N, I, B, nullptr);
        gemv(w_.matrix_type, w_.up[l], xn2_, up_, N, I, B, nullptr);
        swiglu(gate_, up_, act_, nullptr, I, B, nullptr);
        gemv(w_.matrix_type, w_.down[l], act_, mlp_, I, N, B, nullptr);
        df2_conv(mlp_, dyn_ + (size_t) g_.conv_kernel * (size_t) groups, projected,
                 w_.ffn_conv_base[l] + (size_t) N * (size_t) g_.conv_kernel, inpL_, inpL_, B, N,
                 g_.conv_group, g_.conv_kernel, nullptr);
    }
    rms_norm(inpL_, w_.out_norm, g_.eps, N, B, fn, nullptr);
    have_ctx_ = std::max(have_ctx_, s);
}

void Dflash2::select(const float* fn, int32_t anchor, const DFlash2Head& hd, int32_t* drafts,
                     float* probs, int64_t want) {
    if (w_.sel_hidden == nullptr)
        throw std::runtime_error("glimmer::kernels::Dflash2: weights not bound");
    if (fn == nullptr || hd.win == nullptr || hd.w == nullptr || drafts == nullptr || probs == nullptr)
        throw std::invalid_argument("glimmer::kernels::Dflash2::select: a pointer is null");
    if (hd.vocab != g_.vocab)
        throw std::invalid_argument(
            "glimmer::kernels::Dflash2::select: the head's vocabulary disagrees with the geometry");
    if (hd.width < 1)
        throw std::invalid_argument("glimmer::kernels::Dflash2::select: the window width is below 1");
    const int64_t N = g_.n_embd, R = g_.rank, TK = g_.top_k;
    const int64_t D = want > 0 ? std::min<int64_t>(want, g_.block - 1) : g_.block - 1;   // the drafts made
    const float* rows = fn + N;   // the block's mask rows 1..B-1
    head(hd.type, hd.w, rows, hd.win, N, hd.vocab, D, hd.width, 0, hd.vocab, hd.logit_scale,
         hd.softcap, nullptr);
    df2_topk(hd.win, hd.width * hd.vocab, hd.vocab, D, TK, topval_, toptok_, nullptr);
    gemv(w_.conv_type, w_.sel_hidden, rows, hp_, N, R, D, nullptr);
    df2_select(hp_, topval_, toptok_, w_.pred_cb, w_.succ_cb, R, TK, hd.vocab, D, anchor, drafts,
               probs, nullptr);
}

void Dflash2::draft(const float* taps, int64_t n_new, int64_t pos0, int32_t anchor,
                    const DFlash2Head& hd, int32_t* drafts, float* probs) {
    std::vector<float> fn((size_t) g_.block * (size_t) g_.n_embd);
    block(taps, n_new, pos0, anchor, fn.data());
    select(fn.data(), anchor, hd, drafts, probs);
}

// The CPU backend runs a shared pass's conversations one after another: its results are the reference.
void Dflash2::reserve(int) {}

void Dflash2::draft_chats(const DFlash2Chat* chats, int64_t m, int64_t want, const DFlash2Head& hd, float* fn,
                          int32_t* drafts, float* probs) {
    const int64_t D = want > 0 ? std::min<int64_t>(want, g_.block - 1) : g_.block - 1;
    float* const own = ring_;
    for (int64_t i = 0; i < m; ++i) {
        ring_ = chats[i].ring;
        block(nullptr, 0, chats[i].pos, chats[i].anchor, fn, D);
        select(fn, chats[i].anchor, hd, drafts + i * D, probs + i * D, D);
    }
    ring_ = own;
}

void Dflash2::context_chats(const float* taps, const DFlash2Chat* chats, int64_t m, int64_t n) {
    float* const own = ring_;
    for (int64_t i = 0; i < m; ++i) {
        ring_ = chats[i].ring;
        context(taps + (size_t) (i * n) * g_.taps.size() * (size_t) g_.n_embd, n, chats[i].pos);
    }
    ring_ = own;
}

}  // namespace glimmer::kernels