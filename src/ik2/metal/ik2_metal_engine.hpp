// src/ik2/metal/ik2_metal_engine.hpp - the Inkling-2-Mini Metal engine's host: config, weights, per-token forward.
//
// The first target's text path (the port plan): UD-Q4_K_XL (llama.cpp-master inkling2_loop layout), every expert
// resident, the scalar row-dot experts, FP16 K / V, the resident token path applied one token at a time (prompt and
// decode alike), greedy argmax.  The op sequence mirrors ik2_main.cu's fast_token_launches - the CUDA engine's one
// resident token - and every op's arithmetic is ik2_metal_ref.hpp's: the Ops face below has two implementations,
// CpuOps (here, the ref directly) and the Metal one (mtl_ops.cpp over engines/qfn/metal's mtl_rt).  All buffers are
// shared-storage (CPU-visible pointers + a device handle), so the host's byte-offset addressing works everywhere.
//
// Builds everywhere (no Metal headers here); the CPU path runs and is tested on Linux
// (tests/ik2_metal_engine_test.cpp, a synthetic GGUF: the whole pipeline end to end).
#pragma once

#include "model_file.hpp"
#include "ik2_metal_ref.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace ik2 {
namespace metal {

using mref::kQ8_0;
using mref::kNVFP4;

struct Ik2Config {
    int n_layer = 0, C = 0, H = 0, KV = 0, D = 0, E = 0, K = 0, F = 0;
    int window = 0, d_rel = 0, extent = 0, extent_swa = 0, block = 0, n_vocab = 0, n_rows = 0;
    float eps = 0, route_scale = 0, qk_clip = 0, rel_clip = 0, alpha = 0, n_floor = 0;
    float gate_cap = 0, up_cap = 0, logit_cap = 0;
    int n_visit = 0, n_pass = 1, core0 = 0, core1 = 0, rank = 0;
    std::vector<char> sliding;   // per layer
};

// master (inkling2_loop) keys under both layouts, as ik2_main.cu:11500 reads them
inline bool parse_config(const ModelFile& f, Ik2Config& c, std::string& err) {
    const ModelValue* arch = f.get("general.architecture");
    const bool ml = arch && arch->str == "inkling2_loop";
    if (!arch) { err = "no general.architecture"; return false; }
    if (!ml && arch->str != "inkling2") { err = "architecture is not inkling2 / inkling2_loop: " + arch->str; return false; }
    const std::string a = ml ? "inkling2_loop." : "inkling2.";
    auto key = [&](const char* k1, const char* k2 = nullptr) -> double {
        const ModelValue* v = f.get(a + k1);
        if (!v && k2) v = f.get(a + k2);
        return v ? (v->is_array() ? (v->items.empty() ? 0.0 : v->items[0].num) : v->num) : 0.0 / 0.0;
    };
    auto req = [&](double& into, const char* what) -> bool {
        if (std::isnan(into)) { err = "no metadata key " + a + what; return false; }
        return true;
    };
    double v;
    v = key("block_count");             if (!req(v, "block_count")) return false; c.n_visit = (int) v;
    v = key("embedding_length");        if (!req(v, "embedding_length")) return false; c.C = (int) v;
    v = key("attention.head_count");    if (!req(v, "attention.head_count")) return false; c.H = (int) v;
    v = key("attention.head_count_kv"); if (!req(v, "attention.head_count_kv")) return false; c.KV = (int) v;
    v = key("attention.key_length");    if (!req(v, "attention.key_length")) return false; c.D = (int) v;
    v = key("expert_count");            if (!req(v, "expert_count")) return false; c.E = (int) v;
    v = key("expert_used_count");       if (!req(v, "expert_used_count")) return false; c.K = (int) v;
    v = key("expert_feed_forward_length"); if (!req(v, "expert_feed_forward_length")) return false; c.F = (int) v;
    v = key("attention.sliding_window"); if (!req(v, "attention.sliding_window")) return false; c.window = (int) v;
    v = key("d_rel", "attention.relative_length"); if (!req(v, "d_rel")) return false; c.d_rel = (int) v;
    v = key("rel_extent", "attention.relative_extent"); if (!req(v, "rel_extent")) return false; c.extent = (int) v;
    c.extent_swa = f.get(a + "rel_extent_swa") ? (int) key("rel_extent_swa") : c.window;
    v = key("attn_res.block_size");     if (!req(v, "attn_res.block_size")) return false; c.block = (int) v;
    v = key("unpadded_vocab_size", "vocab_size_unpadded"); if (!req(v, "vocab_size_unpadded")) return false; c.n_vocab = (int) v;
    v = key("attention.layer_norm_rms_epsilon"); if (!req(v, "layer_norm_rms_epsilon")) return false; c.eps = (float) v;
    v = key("expert_weights_scale");    if (!req(v, "expert_weights_scale")) return false; c.route_scale = (float) v;
    v = key("qk_clip_threshold", "attention.qk_clip"); if (!req(v, "qk_clip_threshold")) return false; c.qk_clip = (float) v;
    v = key("rel_clip_threshold", "attention.relative_clip"); if (!req(v, "rel_clip_threshold")) return false; c.rel_clip = (float) v;
    v = key("log_scaling_alpha", "attention.log_scale_alpha"); if (!req(v, "log_scaling_alpha")) return false; c.alpha = (float) v;
    v = key("log_scaling_n_floor", "attention.log_scale_floor"); if (!req(v, "log_scaling_n_floor")) return false; c.n_floor = (float) v;
    v = key("mlp_gate_softcap", "activation.situ_beta"); if (!req(v, "mlp_gate_softcap")) return false; c.gate_cap = (float) v;
    v = key("mlp_up_softcap", "activation.situ_linear_beta"); if (!req(v, "mlp_up_softcap")) return false; c.up_cap = (float) v;
    v = key("final_logit_softcapping"); if (!req(v, "final_logit_softcapping")) return false; c.logit_cap = (float) v;
    if (f.get(a + "num_loops") || f.get(a + "loop.count")) c.n_pass = (int) key("num_loops", "loop.count");
    if (c.n_pass > 1) {
        v = key("loop.core_start", "loop.start"); if (!req(v, "loop.core_start")) return false; c.core0 = (int) v;
        v = key("loop.core_end", "loop.end");     if (!req(v, "loop.core_end")) return false; c.core1 = (int) v;
        v = key("loop.gate_rank");                if (!req(v, "loop.gate_rank")) return false; c.rank = (int) v;
        if (ml) {
            const ModelValue* var = f.get(a + "loop.varying");
            if (var && var->num != 0) { err = "the looped core varies from pass to pass: not read"; return false; }
            c.n_visit += (c.n_pass - 1) * (c.core1 - c.core0);
        }
        if (c.core0 <= 0 || c.core1 <= c.core0 || c.core0 % c.block || (c.core1 - c.core0) % c.block || c.rank <= 0) {
            err = "the looped core must start after the first block and span whole blocks";
            return false;
        }
    }
    const int n_core = c.core1 - c.core0;
    c.n_layer = c.n_visit - (c.n_pass - 1) * n_core;
    {   // the sliding pattern: master writes a layer's, PR #32187 a visit's
        const ModelValue* sp = f.get(a + "attention.sliding_window_pattern");
        if (!sp || !sp->is_array()) { err = "no sliding_window_pattern array"; return false; }
        const bool by_layer = ml && (int) sp->items.size() == c.n_layer;
        if (!by_layer && (int) sp->items.size() != c.n_visit) { err = "sliding_window_pattern length"; return false; }
        c.sliding.resize((size_t) c.n_layer);
        for (int l = 0; l < c.n_layer; ++l) {
            const int vi = by_layer ? l : (l < c.core1 ? l : l + (c.n_pass - 1) * n_core);
            c.sliding[(size_t) l] = sp->items[(size_t) vi].num != 0;
        }
    }
    if (c.C <= 0 || c.H <= 0 || c.KV <= 0 || c.D <= 0 || c.H % c.KV || c.E <= 0 || c.K > c.E || c.F <= 0 ||
        c.block <= 0 || c.n_layer <= 0 || c.n_visit < c.n_layer) {
        err = "the config's shapes do not fit this engine";
        return false;
    }
    return true;
}

// a buffer: a device handle (an id<MTLBuffer> on Metal, null on the CPU) and its CPU-visible address
struct Buf {
    void* dev = nullptr;
    uint8_t* p = nullptr;
    size_t bytes = 0;
    // (a Buf is a view: as<T>() yields a mutable pointer even through a const Buf - the storage is shared)
    template <class T> T* as(size_t off = 0) const { return (T*) (p + off); }
    bool nil() const { return p == nullptr; }
    static Buf sub(const Buf& b, size_t off) { Buf r = b; r.p = b.p + off; r.bytes = b.bytes - off; return r; }
};

// One visit's MoE over T tokens: route over the logits, the K picked experts' rows, the combine with its conv and the
// residual.  Expert e's gate_up bytes start at gu + e * gu_per (gate's F rows, then up's), its down bytes at
// dn + e * dn_per.  Rows: logits [T][E], x / res / out [T][C], top / wgt / wt / sgu [T][K], h16 [T*K][F], y32 [T*K][C].
struct MoeArgs {
    Buf logits, probs_b, gu_scale, dn_scale;     // [E] each; the scales are ones where the tensor has none
    const uint8_t *gu = nullptr, *dn = nullptr;
    size_t gu_per = 0, dn_per = 0, gu_rb = 0;
    int tygu = 0, tydn = 0, E = 0, K = 0, C = 0, F = 0, T = 1;
    float route_scale = 0, gcap = 0, ucap = 0;
    Buf x, top, wgt, wt, sgu, h16, y32, hist, conv_w, res, out;
    Buf rec;   // (or nil) the conv's history before and its T inputs, [3 + T][C]: a verify window's rollback
};

// The op face over T tokens (a prompt chunk; a decoded token is T = 1).  Rows are token-major: a [T][N] buffer holds
// token t's N values at t * N.  Every method's arithmetic is ik2_metal_ref.hpp's, token by token.
struct Ops {
    virtual ~Ops() = default;
    virtual Buf alloc(size_t bytes) = 0;                 // zeroed
    virtual Buf alloc_lazy(size_t bytes) { return alloc(bytes); }   // zeroed; Metal backs its pages as they are written
    virtual void free_lazy(const Buf&) {}                // an alloc_lazy buffer given back (a K/V that grew past it)
    // the cache in E4M3 where kv8_k > 0 (SAGUARO_IK2_KV=fp8): K stored * kv8_k, V * kv8_v; Metal's ops only
    virtual bool kv8_ok() const { return false; }
    float kv8_k = 0, kv8_v = 0;
    virtual void emb_rows(int ty, const Buf& embd, const int* ids, int T, int K, const Buf& y) = 0;
    virtual void rms(const Buf& x, const Buf& w, int rows, int D, float eps, const Buf& y) = 0;
    virtual void mv_blocks(int ty, const Buf& W, int N, int K, const Buf& x, const Buf& y, int T) = 0;
    virtual void mv_f16(const Buf& W, int N, int K, const Buf& x, const Buf& y, int T) = 0;
    // the drafter's rows: any kernel (not bitwise the one-token one) where that is faster
    virtual void mv_blocks_fast(int ty, const Buf& W, int N, int K, const Buf& x, const Buf& y, int T) {
        mv_blocks(ty, W, N, K, x, y, T);
    }
    // state i of token t at st + i * st_stride + t * C floats (bytes: st_stride); out [nq][T][C]
    virtual void attn_res(const Buf& st, size_t st_stride, int n, const Buf& q, int nq, int C, float eps,
                          const Buf& out, int T) = 0;
    virtual void loop_gate(const Buf& x, const Buf& m, const Buf& D, const Buf& F, const Buf& G, int C, int R,
                           float eps, const Buf& g_scratch, const Buf& y, int T) = 0;   // g_scratch [T][R]
    // token t at position pos0 + t: q / r clipped in place, K / V into the cache, the sink logits sink_y [T][H]
    virtual void prep_qkv_r(const Buf& x, const Buf& q, const Buf& q_clip, const Buf& k_in, const Buf& kc,
                            const Buf& v_in, const Buf& vc, const Buf& r, const Buf& r_clip, int pos0, int T, int H,
                            int KV, int D, int d_rel, float qk_clip, float rel_clip, float eps, bool log_scale,
                            float alpha, float n_floor, int kv_cap, const Buf& sink_w, int sink_k,
                            const Buf& sink_y) = 0;
    // query t at pos0 + t over the keys from max(0, pos - window + 1) to pos, the relative bias r[t][h] . proj[dist]
    virtual void attention(const Buf& q, const Buf& r, const Buf& proj, const Buf& sink, const Buf& kc, const Buf& vc,
                           int kv_cap, int H, int Hkv, int D, int d_rel, int pos0, int T, float qk_scale, int extent,
                           int window, const Buf& out) = 0;
    virtual void gate_mul(const Buf& o, const Buf& g, size_t n) = 0;
    // w [C][4]; dyn null or [T][heads][4]; res null; rec (or nil) [3 + T][C]: the history before, then x's rows
    virtual void conv4(const Buf& x, const Buf& hist, const Buf& w, const Buf& dyn, int heads, int T, int C,
                       const Buf& res, const Buf& y, const Buf& rec = Buf{}) = 0;
    virtual void moe(const MoeArgs& a) = 0;
    virtual void softcap(const Buf& x, size_t n, float cap) = 0;
    virtual void copy_f32(const Buf& src, size_t src_off, const Buf& dst, size_t dst_off, size_t n) = 0;
    virtual int argmax(const Buf& x, size_t n) = 0;
    virtual void argmax_to(const Buf& x, size_t n, const Buf& out) = 0;   // *out (int) = argmax, queued
    virtual void sync() {}   // Metal: every committed dispatch has landed (shared storage then reads true)
    // ---- the drafter's (ik2_metal_draft.hpp; mref's drafter section)
    virtual void add(const Buf& a, const Buf& b, const Buf& y, size_t n) = 0;   // y = a + b
    virtual void rope_neox(const Buf& x, int rows, int heads, int pos0, float theta) = 0;
    virtual void silu_mul(const Buf& g, const Buf& u, const Buf& y, size_t n) = 0;
    // alpha: n_tap floats (host-visible); the taps tap_stride floats apart
    virtual void mix_rms(const Buf& x, int n_tap, size_t tap_stride, int rows, int C, const Buf& alpha, const Buf& w,
                         float eps, const Buf& y) = 0;
    virtual void store_f16(const Buf& src, int n, int row, int cap, int pos0, const Buf& dst) = 0;
    virtual void draft_attn(const Buf& q, const Buf& kc, const Buf& vc, int cap, int k_lo, int k_hi, const Buf& kb,
                            const Buf& vb, int nq, int H, int Hkv, float scale, const Buf& out) = 0;
    // prev: the int at toks + it
    virtual void rnn_inputs(const Buf& state, const Buf& w1, const Buf& toks, int it, const Buf& hidden, const Buf& f,
                            int R, int C, const Buf& out) = 0;
    virtual void rnn_gates(const Buf& proj, const Buf& bias, int R, const Buf& state, const Buf& latent) = 0;
    struct Noise { float inv_t = 0, cap = 30; uint64_t salt = 0; int pos = 0; };
    // the int at toks + out_i = mref::fold_argmax(...)
    virtual void fold_argmax(const Buf& Wq, int ld, const Buf& sc, const Buf& x, const Buf& base, const Buf& bias,
                             int R, int n, const Buf& toks, int out_i, const Noise& nz) = 0;
};

// rows [0, n) over a few threads (each row computed exactly as alone: the results do not depend on the split)
template <class Fn> inline void par_rows(int n, Fn&& fn) {
    const int nt = n < 256 ? 1 : (int) std::min<unsigned>(16, std::max(1u, std::thread::hardware_concurrency()));
    if (nt == 1) { fn(0, n); return; }
    std::vector<std::thread> th;
    for (int i = 0; i < nt; ++i) th.emplace_back([&, i] { fn((int) ((long) n * i / nt), (int) ((long) n * (i + 1) / nt)); });
    for (auto& t : th) t.join();
}

// the CPU Ops: the ref, a token at a time
struct CpuOps : Ops {
    std::vector<std::vector<uint8_t>> keep;
    Buf alloc(size_t bytes) override {
        keep.emplace_back(bytes);
        Buf b;
        b.p = keep.back().data();
        b.bytes = bytes;
        return b;
    }
    static const float* fp(const Buf& b) { return b.nil() ? nullptr : b.as<float>(); }
    void emb_rows(int ty, const Buf& embd, const int* ids, int T, int K, const Buf& y) override {
        const size_t rb = mref::row_bytes(ty, K);
        for (int t = 0; t < T; ++t) {
            const uint8_t* w = embd.as<uint8_t>() + (size_t) ids[t] * rb;
            for (int i = 0; i < K; ++i) y.as<float>()[(size_t) t * K + i] = mref::decode_value(ty, w, (size_t) i);
        }
    }
    void rms(const Buf& x, const Buf& w, int rows, int D, float eps, const Buf& y) override {
        mref::rms(x.as<float>(), fp(w), rows, D, eps, y.as<float>());
    }
    void mv_blocks(int ty, const Buf& W, int N, int K, const Buf& x, const Buf& y, int T) override {
        const size_t rb = mref::row_bytes(ty, K);
        for (int t = 0; t < T; ++t)
            par_rows(N, [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r)
                    y.as<float>()[(size_t) t * N + r] = mref::row_dot(ty, W.as<uint8_t>() + (size_t) r * rb,
                                                                      x.as<float>() + (size_t) t * K, K);
            });
    }
    void mv_f16(const Buf& W, int N, int K, const Buf& x, const Buf& y, int T) override {
        for (int t = 0; t < T; ++t)
            par_rows(N, [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r)
                    y.as<float>()[(size_t) t * N + r] = mref::row_dot_f16(W.as<uint16_t>() + (size_t) r * K,
                                                                          x.as<float>() + (size_t) t * K, K);
            });
    }
    void attn_res(const Buf& st, size_t st_stride, int n, const Buf& q, int nq, int C, float eps, const Buf& out,
                  int T) override {
        std::vector<const float*> ptr((size_t) n);
        std::vector<float> o((size_t) nq * C);
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < n; ++i)
                ptr[(size_t) i] = st.as<float>() + (size_t) i * st_stride / 4 + (size_t) t * C;
            mref::attn_res(ptr.data(), n, q.as<float>(), nq, C, eps, o.data());
            for (int qi = 0; qi < nq; ++qi)
                std::memcpy(out.as<float>() + ((size_t) qi * T + t) * C, o.data() + (size_t) qi * C, (size_t) C * 4);
        }
    }
    void loop_gate(const Buf& x, const Buf& m, const Buf& D, const Buf& F, const Buf& G, int C, int R, float eps,
                   const Buf& g_scratch, const Buf& y, int T) override {
        for (int t = 0; t < T; ++t)
            mref::loop_gate(x.as<float>() + (size_t) t * C, m.as<float>() + (size_t) t * C, D.as<float>(),
                            F.as<float>(), G.as<float>(), C, R, eps, g_scratch.as<float>() + (size_t) t * R,
                            y.as<float>() + (size_t) t * C);
    }
    void prep_qkv_r(const Buf& x, const Buf& q, const Buf& q_clip, const Buf& k_in, const Buf& kc, const Buf& v_in,
                    const Buf& vc, const Buf& r, const Buf& r_clip, int pos0, int T, int H, int KV, int D, int d_rel,
                    float qk_clip, float rel_clip, float eps, bool log_scale, float alpha, float n_floor, int kv_cap,
                    const Buf& sink_w, int sink_k, const Buf& sink_y) override {
        for (int t = 0; t < T; ++t)
            mref::prep_qkv_r(x.as<float>() + (size_t) t * sink_k, q.as<float>() + (size_t) t * H * D, fp(q_clip),
                             k_in.as<float>() + (size_t) t * KV * D, kc.as<uint16_t>(),
                             v_in.as<float>() + (size_t) t * KV * D, vc.as<uint16_t>(),
                             r.as<float>() + (size_t) t * H * d_rel, fp(r_clip), pos0 + t, H, KV, D, d_rel, qk_clip,
                             rel_clip, eps, log_scale, alpha, n_floor, kv_cap,
                             sink_w.nil() ? nullptr : sink_w.as<uint16_t>(), sink_k, sink_y.as<float>() + (size_t) t * H);
    }
    void attention(const Buf& q, const Buf& r, const Buf& proj, const Buf& sink, const Buf& kc, const Buf& vc,
                   int kv_cap, int H, int Hkv, int D, int d_rel, int pos0, int T, float qk_scale, int extent,
                   int window, const Buf& out) override {
        std::vector<float> bias((size_t) H * extent);
        for (int t = 0; t < T; ++t) {
            const int qpos = pos0 + t, lo = std::max(0, qpos - window + 1);
            mref::rel_bias(r.as<float>() + (size_t) t * H * d_rel, proj.as<float>(), H, d_rel, extent, bias.data());
            mref::attn_decode(q.as<float>() + (size_t) t * H * D, bias.data(), sink.as<float>() + (size_t) t * H,
                              kc.as<uint16_t>(), vc.as<uint16_t>(), kv_cap, H, Hkv, D, lo, qpos - lo + 1, qpos,
                              qk_scale, extent, window, out.as<float>() + (size_t) t * H * D);
        }
    }
    void gate_mul(const Buf& o, const Buf& g, size_t n) override { mref::gate_mul(o.as<float>(), g.as<float>(), n); }
    void conv4(const Buf& x, const Buf& hist, const Buf& w, const Buf& dyn, int heads, int T, int C, const Buf& res,
               const Buf& y, const Buf& rec = Buf{}) override {
        if (!rec.nil()) {
            std::memcpy(rec.p, hist.p, (size_t) 3 * C * 4);
            std::memcpy(rec.p + (size_t) 3 * C * 4, x.p, (size_t) T * C * 4);
        }
        mref::conv4(x.as<float>(), hist.as<float>(), w.as<float>(), fp(dyn), heads, T, C, fp(res), y.as<float>());
    }
    void moe(const MoeArgs& a) override {
        const size_t C = (size_t) a.C, F = (size_t) a.F, K = (size_t) a.K;
        std::vector<int> inv(K);
        for (size_t k = 0; k < K; ++k) inv[k] = (int) k;
        if (!a.rec.nil()) std::memcpy(a.rec.p, a.hist.p, 3 * C * 4);
        for (int t = 0; t < a.T; ++t) {
            int* top = a.top.as<int>() + t * K;
            float* w = a.wgt.as<float>() + t * K;
            float* wt = a.wt.as<float>() + t * K;
            mref::route(a.logits.as<float>() + (size_t) t * a.E, a.probs_b.as<float>(), a.E, a.K, a.route_scale, top, w);
            std::vector<std::thread> th;   // (the K picks at once: each slot's rows as alone)
            for (size_t k = 0; k < K; ++k) th.emplace_back([&, k] {
                const int e = top[k];
                const float sg = a.gu_scale.as<float>()[e];
                a.sgu.as<float>()[t * K + k] = sg;
                wt[k] = w[k] * a.dn_scale.as<float>()[e];
                const uint8_t* gu = a.gu + (size_t) e * a.gu_per;
                uint16_t* h = a.h16.as<uint16_t>() + (t * K + k) * F;
                mref::experts_gate_up_swiglu(gu, gu + F * a.gu_rb, a.tygu, a.tygu, a.x.as<float>() + t * C, a.C, a.F,
                                             sg, sg, a.gcap, a.ucap, h);
                mref::experts_down(a.dn + (size_t) e * a.dn_per, a.tydn, h, a.C, a.F,
                                   a.y32.as<float>() + (t * K + k) * C);
            });
            for (auto& x : th) x.join();
            mref::moe_combine_conv(a.y32.as<float>() + t * K * C, inv.data(), wt, a.K, a.C, a.hist.as<float>(),
                                   a.conv_w.as<float>(), a.res.nil() ? nullptr : a.res.as<float>() + t * C,
                                   a.out.as<float>() + t * C);
            if (!a.rec.nil())   // (the sum the conv took: its history's newest row)
                std::memcpy(a.rec.p + (3 + t) * C * 4, a.hist.p + 2 * C * 4, C * 4);
        }
    }
    void softcap(const Buf& x, size_t n, float cap) override { mref::softcap(x.as<float>(), n, cap); }
    void copy_f32(const Buf& src, size_t so, const Buf& dst, size_t dof, size_t n) override {
        std::memmove(dst.as<uint8_t>() + dof, src.as<uint8_t>() + so, n * 4);
    }
    int argmax(const Buf& x, size_t n) override { return mref::argmax(x.as<float>(), (int) n); }
    void argmax_to(const Buf& x, size_t n, const Buf& out) override { *out.as<int>() = mref::argmax(x.as<float>(), (int) n); }
    void add(const Buf& a, const Buf& b, const Buf& y, size_t n) override {
        mref::add(a.as<float>(), b.as<float>(), n, y.as<float>());
    }
    void rope_neox(const Buf& x, int rows, int heads, int pos0, float theta) override {
        mref::rope_neox(x.as<float>(), rows, heads, pos0, theta);
    }
    void silu_mul(const Buf& g, const Buf& u, const Buf& y, size_t n) override {
        mref::silu_mul(g.as<float>(), u.as<float>(), n, y.as<float>());
    }
    void mix_rms(const Buf& x, int n_tap, size_t tap_stride, int rows, int C, const Buf& alpha, const Buf& w, float eps,
                 const Buf& y) override {
        mref::mix_rms(x.as<float>(), n_tap, tap_stride, rows, C, alpha.as<float>(), w.as<float>(), eps, y.as<float>());
    }
    void store_f16(const Buf& src, int n, int row, int cap, int pos0, const Buf& dst) override {
        mref::store_f16(src.as<float>(), n, row, cap, pos0, dst.as<uint16_t>());
    }
    void draft_attn(const Buf& q, const Buf& kc, const Buf& vc, int cap, int k_lo, int k_hi, const Buf& kb,
                    const Buf& vb, int nq, int H, int Hkv, float scale, const Buf& out) override {
        mref::draft_attn(q.as<float>(), kc.as<uint16_t>(), vc.as<uint16_t>(), cap, k_lo, k_hi, kb.as<float>(),
                         vb.as<float>(), nq, H, Hkv, scale, out.as<float>());
    }
    void rnn_inputs(const Buf& state, const Buf& w1, const Buf& toks, int it, const Buf& hidden, const Buf& f, int R,
                    int C, const Buf& out) override {
        mref::rnn_inputs(state.as<float>(), w1.as<uint16_t>(), toks.as<int>()[it], hidden.as<float>(), f.as<float>(), R,
                         C, out.as<float>());
    }
    void rnn_gates(const Buf& proj, const Buf& bias, int R, const Buf& state, const Buf& latent) override {
        mref::rnn_gates(proj.as<float>(), bias.as<float>(), R, state.as<float>(), latent.as<float>());
    }
    void fold_argmax(const Buf& Wq, int ld, const Buf& sc, const Buf& x, const Buf& base, const Buf& bias, int R, int n,
                     const Buf& toks, int out_i, const Noise& nz) override {
        toks.as<int>()[out_i] = mref::fold_argmax(Wq.as<int8_t>(), ld, sc.as<float>(), x.as<float>(), base.as<float>(),
                                                  bias.as<float>(), R, n, nz.inv_t, nz.cap, nz.salt, nz.pos);
    }
};

// ---------------------------------------------------------------- the model

struct LayerW {
    // block-quantized projections: byte addresses in the mapped GGUF (Metal wraps the mapping)
    const uint8_t *wq = nullptr, *wk = nullptr, *wv = nullptr, *wr = nullptr, *wgate = nullptr, *wo = nullptr;
    int tyq = 0, tyk = 0, tyv = 0, tyr = 0, tygate = 0, tywo = 0;
    // the experts (whole layer tensors; the byte offsets are int64 tables, the port plan's MoeArgs way)
    const uint8_t *gu = nullptr, *dn = nullptr;
    size_t gu_per = 0, dn_per = 0, gu_rb = 0;   // an expert's gate_up / down bytes; one gate_up row's bytes
    int tygu = 0, tydn = 0;
    Buf gu_scale, dn_scale;                     // [E], ones when the tensor carries no .scale
    // small F32 weights (buffers through Ops::alloc so Metal can see them): norm, clip, bias, conv, loop
    Buf attn_norm, q_in_norm, k_in_norm, v_in_norm, ffn_norm;
    Buf q_clip, r_clip, rel_proj, res_score, ffn_res_score;
    Buf sc_k, sc_v, sc_attn, sc_mlp;            // [C'][4], residual + scale folded at load
    Buf sc_k_dyn, sc_v_dyn;                     // F16 [KV*4][C] (full layers)
    Buf sink16;                                 // F16 [H][C]
    Buf router16;                               // F16 [E][C]
    Buf probs_b;                                // [E]
    Buf lp_down[4], lp_forget[4], lp_gain[4], lp_query;   // core layers only
    int n_res_q = 0;
    bool sliding = false;
};

struct VisitSt {
    int l = 0, pass = 0, cap = 0;
    Buf kc, vc;               // [cap][KV][D] F16
    Buf h_k, h_v, h_attn, h_mlp;   // [3][row] F32
    Buf rec[4][4];            // (drafting) the last 4 recorded forwards: the four convs' histories before, then the inputs
};

constexpr int kKvFirst = 32768, kKvStep = 65536;   // the no-window K/V's first capacity and growth step (cells), as Qwen4's
constexpr int kWin = 8;     // the widest verify window (the anchor and 7 drafts)
constexpr int kRecSets = 4; // recorded forwards kept: trim_to() goes back into any of them

class Engine {
public:
    // ctx: the --max-context (full layers' cache rows); chunk: the most tokens one forward() takes (a prompt pass)
    bool load(ModelFile& f, const Ik2Config& c, int ctx, Ops& ops, std::string& err, int chunk = 1);
    // T tokens at positions pos() .. pos() + T - 1 through every visit (T <= chunk); the state moves on by T.
    // rec (T <= kWin): a verify window - the convs' inputs kept for rollback() and the final hidden of every row
    void forward(const int* ids, int T, bool rec = false);
    // drafting: the drafter's taps of every position forward() runs (taps(): [4][chunk][C] F32 - the stream at
    // visits 5, 23, 41 and the final normed hidden), and the records a verify window's rollback needs
    void enable_draft();
    const Buf& taps() const { return taps_; }
    // a verify window's rows (forward(.., rec)): the softcapped logits of each, [T][n_rows] (host-visible after sync)
    const Buf& window_logits();
    // ... their argmax each (out[T]; waits for the GPU)
    void window_argmax(int* out);
    // keep the first `keep` tokens of the last verify window: the position and the convs' histories go back to them
    // (the caches' rows past them are overwritten as positions come)
    void rollback(int keep);
    // back to position p inside the recorded forwards (forward(.., rec) since the last unrecorded one, the last
    // kRecSets): a resent prompt shorter than the history; false where p is not in them (nothing changes)
    bool trim_to(int p);
    // the token embedding of id, RMS-normed as the model's input (the drafter's anchor row), into y [C]
    void embed_row(int id, const Buf& y);
    Ops& ops() { return *ops_; }
    void head_weights(const uint8_t*& w, int& ty) const { w = outw_, ty = tyoutw_; }
    // the logits of the last token forward() took: their argmax, or the softcapped rows themselves (host-visible)
    int head_argmax();
    const float* head_logits();
    int pos() const { return pos_; }
    void set_pos(int p) { pos_ = p, rs_n_ = 0; }   // (a bench: the caches past p are overwritten as positions come)
    void sync() { ops_->sync(); }
    int chunk() const { return chunk_; }
    int n_rows() const { return c_.n_rows; }
    // back to an empty conversation (the conv histories zeroed; the caches are overwritten as positions come)
    void reset();
    // a prompt (in chunks) then n greedy tokens; the logits after the last one optionally read back
    struct Out { std::vector<int> tokens; std::vector<float> last_logits; };
    Out generate(const std::vector<int>& ids, int n, bool want_logits);
    // the same with a call per greedy token: cb(step, token, logits (null unless want_logits), rows)
    template <class Cb> void generate_cb(const std::vector<int>& ids, int n, Cb&& cb, bool want_logits) {
        prompt(ids.data(), (int) ids.size());
        for (int i = 0; i < n; ++i) {
            const float* lg = want_logits ? head_logits() : nullptr;
            const int next = want_logits ? mref::argmax(lg, c_.n_rows) : head_argmax();
            cb(i, next, lg, c_.n_rows);
            if (i + 1 < n) forward(&next, 1);
        }
    }
    void prompt(const int* ids, int n) {
        for (int p = 0; p < n; p += chunk_) forward(ids + p, std::min(chunk_, n - p));
    }
    const Ik2Config& config() const { return c_; }

    Engine() = default;

private:
    void head_rows();
    void final_rows(int T);   // fh_ [T][C]: the last forward's rows through the output residual and norm
    void restore(int s, int keep);   // the convs' histories from record s after `keep` of its inputs; pos_ there

    Ik2Config c_;
    Ops* ops_ = nullptr;
    int ctx_ = 0, chunk_ = 1, pos_ = 0, last_T_ = 1;
    void kv_fit(int cells);
    int kv_eb_ = 2;   // (the cache's bytes an element: 2 FP16, 1 E4M3)
    const uint8_t *embd_ = nullptr, *outw_ = nullptr;
    int tyembd_ = 0, tyoutw_ = 0;
    std::vector<LayerW> L_;
    std::vector<VisitSt> V_;
    Buf embd_norm_, out_norm_, out_res_score_, lp_query_all_;
    // work buffers, [chunk] rows each
    Buf h_, tmp_, tmp2_, xq_, xk_, xv_, q_, kk_, kk2_, vv_, vv2_, rr_, gate_, dyn_, o_, r_, sink_;
    Buf lp_in_, lp_g_, lp_pre_, lp_bank_, lp_msg_all_, blocks_;
    Buf y32_, h16_, logits_, top_, wgt_, wt_, sgu_;
    Buf taps_, fh_, amax_;
    bool draft_ = false;
    int fh_rows_ = 0;   // (the rows of the last forward fh_ holds: 0 none)
    // the recorded forwards: rs_n_ of them (the newest rs_cur_), each its start, and the inputs kept of it
    int rs_n_ = 0, rs_cur_ = 0, rs_start_[kRecSets] = {}, rs_keep_[kRecSets] = {};
    int HD_ = 0, KD_ = 0, HR_ = 0, n_bank_max_ = 0;
};

// the folded conv weights: conv_w / dyn_host (ik2_main.cu:12184) for the rewrite layout
inline std::vector<float> fold_conv(const std::vector<float>& w, size_t Cc, bool rw, bool dynamic) {
    std::vector<float> t = w;
    if (rw) {
        const float sc = 1.0f / std::sqrt((float) ((dynamic ? 2 : 1) * 4 + 1));
        for (size_t i = 0; i < Cc; ++i) {
            for (int j = 0; j < 4; ++j) t[i * 4 + j] *= sc;
            t[i * 4 + 3] += sc;
        }
    }
    return t;
}

inline Buf put_f32(Ops& ops, const std::vector<float>& v) {
    Buf b = ops.alloc(v.size() * 4);
    if (!v.empty()) std::memcpy(b.p, v.data(), v.size() * 4);
    return b;
}
inline Buf put_f16(Ops& ops, const std::vector<float>& v) {
    Buf b = ops.alloc(v.size() * 2);
    for (size_t i = 0; i < v.size(); ++i) b.as<uint16_t>()[i] = mref::f2h(v[i]);
    return b;
}

// a whole F32 tensor from the mapping (a small weight, host vector)
inline std::vector<float> host_f32(const ModelFile& f, const std::string& name, size_t n, std::string& err,
                                   bool opt = false) {
    const ModelTensor* ti = f.info(name);
    if (!ti) {
        if (opt) return {};
        err = "no tensor " + name;
        return {};
    }
    if ((ti->type != kF32 && ti->type != kF16 && ti->type != kBF16) || ti->elements() != n) {
        err = "tensor " + name + ": not " + std::to_string(n) + " F32 / F16 / BF16";
        return {};
    }
    std::vector<float> v(n);
    const uint8_t* d = f.data_of(*ti);
    if (ti->type == kF32) std::memcpy(v.data(), d, n * 4);
    else
        for (size_t i = 0; i < n; ++i) {   // (the sinks and the dynamic conv taps are BF16 in unsloth's files)
            uint16_t h;
            std::memcpy(&h, d + 2 * i, 2);
            v[i] = ti->type == kF16 ? mref::h2f(h) : mref::bits_to_float((uint32_t) h << 16);
        }
    return v;
}

// block-quantized tensor bytes in the mapping
inline const uint8_t* map_tensor(const ModelFile& f, const std::string& name, int& type, std::string& err,
                                 bool opt = false) {
    const ModelTensor* ti = f.info(name);
    if (!ti) {
        if (opt) return nullptr;
        err = "no tensor " + name;
        return nullptr;
    }
    type = ti->type;
    return f.data_of(*ti);
}

inline bool Engine::load(ModelFile& f, const Ik2Config& c, int ctx, Ops& ops, std::string& err, int chunk) {
    c_ = c, ops_ = &ops, ctx_ = ctx, chunk_ = std::max(1, chunk), pos_ = 0;
    const size_t C = (size_t) c.C, HD = (size_t) c.H * c.D, KD = (size_t) c.KV * c.D, HR = (size_t) c.H * c.d_rel;
    HD_ = (int) HD;
    KD_ = (int) KD;
    HR_ = (int) HR;
    // the cache: FP16, or E4M3 (SAGUARO_IK2_KV=fp8: half the bytes; CUDA's scales, K * 16 where qk_clip <= 28, V * 32)
    const char* kvs = std::getenv("SAGUARO_IK2_KV");
    const bool kv8 = kvs && std::string(kvs) == "fp8";
    if (kvs && !kv8 && std::string(kvs) != "f16") return err = std::string("SAGUARO_IK2_KV=") + kvs + ": the Mac has f16 and fp8", false;
    if (kv8 && !ops.kv8_ok()) return err = "SAGUARO_IK2_KV=fp8: Metal only (not the CPU reference ops)", false;
    ops.kv8_k = kv8 ? (c.qk_clip <= 28.0f ? 16.0f : 1.0f) : 0, ops.kv8_v = kv8 ? 32.0f : 0;
    kv_eb_ = kv8 ? 1 : 2;
    // the layout: the rewrite's fused gate_up + its names (the engine reads only that one, the first target's file)
    const bool rw = f.info("blk.0.ffn_gate_up_exps.weight") != nullptr;
    if (!rw) { err = "this engine reads the llama.cpp-master (GGUF_shard_rewrite) layout only"; return false; }
    auto nm = [](const char* old) -> std::string { return old; };   // (the rewrite's names are the table's values)
    embd_ = map_tensor(f, "token_embd.weight", tyembd_, err);
    if (!embd_) return false;
    outw_ = map_tensor(f, "output.weight", tyoutw_, err);
    if (!outw_) return false;
    {
        const ModelTensor* ti = f.info("output.weight");
        c_.n_rows = (int) (ti->elements() / C);
        // (the head computes the real rows only: the padding rows past the unpadded vocab are never a token)
        if (c_.n_vocab > 0 && c_.n_vocab < c_.n_rows) c_.n_rows = c_.n_vocab;
    }
    if (mref::row_bytes(tyembd_, (int) C) == 0 || mref::row_bytes(tyoutw_, (int) C) == 0) {
        err = "token_embd / output: not a decoded type";
        return false;
    }
    auto f32 = [&](const std::string& n, size_t n_els, bool opt = false) {
        return host_f32(f, n, n_els, err, opt);
    };
    embd_norm_ = put_f32(ops, f32("token_embd_norm.weight", C));
    if (!err.empty()) return false;
    out_norm_ = put_f32(ops, f32("output_norm.weight", C));
    out_res_score_ = put_f32(ops, f32("output_res_query.weight", C));
    if (!err.empty()) return false;
    const int n_core = c.core1 - c.core0;
    const ModelValue* arch = f.get("general.architecture");
    const bool ml = arch && arch->str == "inkling2_loop";
    std::vector<float> lp_all, lp_q, lp_kv;   // (PR #32187's layout: the core's message queries, [2 n_core][C] each)
    if (c.n_pass > 1 && !ml) {
        lp_q = f32("loop_res_query.weight", (size_t) 2 * n_core * C);
        lp_kv = f32("loop_kv_res_query.weight", (size_t) 2 * n_core * C);
        if (!err.empty()) return false;
    }
    L_.resize((size_t) c.n_layer);
    for (int l = 0; l < c.n_layer; ++l) {
        LayerW& Ly = L_[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        Ly.sliding = c.sliding[(size_t) l] != 0;
        Ly.wq = map_tensor(f, b + "attn_q.weight", Ly.tyq, err);
        Ly.wk = map_tensor(f, b + "attn_k.weight", Ly.tyk, err);
        Ly.wv = map_tensor(f, b + "attn_v.weight", Ly.tyv, err);
        Ly.wr = map_tensor(f, b + nm("attn_rel.weight"), Ly.tyr, err);
        Ly.wgate = map_tensor(f, b + "attn_gate.weight", Ly.tygate, err);
        Ly.wo = map_tensor(f, b + "attn_output.weight", Ly.tywo, err);
        if (!err.empty()) return false;
        Ly.sink16 = put_f16(ops, f32(b + "attn_sink_proj.weight", (size_t) c.H * C));
        Ly.q_clip = put_f32(ops, f32(b + "attn_q_clip.weight", HD));
        Ly.r_clip = put_f32(ops, f32(b + "attn_rel_clip.weight", HR));
        const int ext = Ly.sliding ? c.extent_swa : c.extent;
        Ly.rel_proj = put_f32(ops, f32(b + "attn_rel_bias.weight", (size_t) ext * c.d_rel));
        Ly.ffn_res_score = put_f32(ops, f32(b + "ffn_res_query.weight", C));
        if (l > 0) {
            const ModelTensor* ti = f.info(b + "attn_res_query.weight");
            if (!ti) { err = "no " + b + "attn_res_query.weight"; return false; }
            Ly.n_res_q = (int) (ti->elements() / C);
            if (Ly.n_res_q < 1 || Ly.n_res_q > 3) { err = "attn_res_query rows"; return false; }
            Ly.res_score = put_f32(ops, f32(b + "attn_res_query.weight", (size_t) Ly.n_res_q * C));
        }
        if (Ly.sliding) {
            Ly.attn_norm = put_f32(ops, f32(b + "attn_norm.weight", C));
        } else {
            Ly.q_in_norm = put_f32(ops, f32(b + "attn_q_inp_norm.weight", C));
            Ly.k_in_norm = put_f32(ops, f32(b + "attn_k_inp_norm.weight", C));
            Ly.v_in_norm = put_f32(ops, f32(b + "attn_v_inp_norm.weight", C));
        }
        Ly.ffn_norm = put_f32(ops, f32(b + "ffn_norm.weight", C));
        if (!err.empty()) return false;
        Ly.sc_k = put_f32(ops, fold_conv(f32(b + "attn_k_conv.weight", KD * 4), KD, true, !Ly.sliding));
        Ly.sc_v = put_f32(ops, fold_conv(f32(b + "attn_v_conv.weight", KD * 4), KD, true, !Ly.sliding));
        Ly.sc_attn = put_f32(ops, fold_conv(f32(b + "attn_post_conv.weight", C * 4), C, true, false));
        Ly.sc_mlp = put_f32(ops, fold_conv(f32(b + "ffn_post_conv.weight", C * 4), C, true, false));
        if (!Ly.sliding) {
            auto kd = f32(b + "attn_k_conv_proj.weight", (size_t) c.KV * 4 * C);
            auto vd = f32(b + "attn_v_conv_proj.weight", (size_t) c.KV * 4 * C);
            if (err.empty() && rw)
                for (auto* w : {&kd, &vd}) for (auto& x : *w) x *= 1.0f / std::sqrt(9.0f);
            Ly.sc_k_dyn = put_f16(ops, kd);
            Ly.sc_v_dyn = put_f16(ops, vd);
        }
        Ly.router16 = put_f16(ops, f32(b + "ffn_gate_inp.weight", (size_t) c.E * C));
        Ly.probs_b = put_f32(ops, f32(b + "exp_probs_b.bias", (size_t) c.E));
        if (!err.empty()) return false;
        // the experts: gate_up [E][2F][C] (gate's rows first) and down [E][C][F], per-expert .scale
        {
            const ModelTensor* ti = f.info(b + "ffn_gate_up_exps.weight");
            if (!ti) { err = "no " + b + "ffn_gate_up_exps.weight"; return false; }
            if (ti->elements() != (uint64_t) c.E * 2 * c.F * C) { err = b + "ffn_gate_up_exps: shape"; return false; }
            Ly.tygu = ti->type;
            Ly.gu = f.data_of(*ti);
            Ly.gu_per = (size_t) f.info(b + "ffn_gate_up_exps.weight")->bytes / (size_t) c.E;
            Ly.gu_rb = mref::row_bytes(Ly.tygu, (int) C);
            if (Ly.gu_rb == 0) { err = b + "ffn_gate_up_exps: type not decoded"; return false; }
            std::vector<float> gs = f32(b + "ffn_gate_up_exps.scale", (size_t) c.E, true);
            if (!err.empty()) return false;
            if (gs.empty() && Ly.tygu == kNVFP4) { err = b + "ffn_gate_up_exps: NVFP4 without .scale"; return false; }
            if (gs.empty()) gs.assign((size_t) c.E, 1.0f);
            Ly.gu_scale = put_f32(ops, gs);
            const ModelTensor* td = f.info(b + "ffn_down_exps.weight");
            if (!td) { err = "no " + b + "ffn_down_exps.weight"; return false; }
            if (td->elements() != (uint64_t) c.E * C * c.F) { err = b + "ffn_down_exps: shape"; return false; }
            Ly.tydn = td->type;
            Ly.dn = f.data_of(*td);
            Ly.dn_per = (size_t) td->bytes / (size_t) c.E;
            if (mref::row_bytes(Ly.tydn, (int) c.F) == 0) { err = b + "ffn_down_exps: type not decoded"; return false; }
            std::vector<float> ds = f32(b + "ffn_down_exps.scale", (size_t) c.E, true);
            if (!err.empty()) return false;
            if (ds.empty() && Ly.tydn == kNVFP4) { err = b + "ffn_down_exps: NVFP4 without .scale"; return false; }
            if (ds.empty()) ds.assign((size_t) c.E, 1.0f);
            Ly.dn_scale = put_f32(ops, ds);
        }
        if (c.n_pass > 1 && l >= c.core0 && l < c.core1) {   // the loop gates and queries (ik2_main.cu:12362)
            static const char* mod[4] = {"attn", "k", "v", "mlp"};
            static const char* mod_ml[4] = {"q", "k", "v", "ffn"};   // (master's *_ctrl_ names)
            for (int m = 0; m < 4; ++m) {
                const std::string p = ml ? b + "loop_" + mod_ml[m] + "_ctrl_" : b + "loop_" + mod[m] + "_";
                Ly.lp_down[m] = put_f32(ops, f32(p + "down.weight", (size_t) c.rank * 2 * C));
                for (int fg = 0; fg < 2; ++fg) {   // the file's [C][rank] by rank -> [rank][C] (ik2_main.cu:12368)
                    auto w = f32(p + (fg ? "gain.weight" : "forget.weight"), C * (size_t) c.rank);
                    std::vector<float> t(w.size());
                    for (size_t ch = 0; ch < C; ++ch)
                        for (int r = 0; r < c.rank; ++r) t[(size_t) r * C + ch] = w[ch * c.rank + r];
                    (fg ? Ly.lp_gain[m] : Ly.lp_forget[m]) = put_f32(ops, t);
                }
            }
            if (!err.empty()) return false;
            std::vector<float> q(4 * C);
            if (ml) {   // (master keeps a core layer's four rows together: q, k, v, MoE)
                q = f32(b + "loop_msg_query.weight", 4 * C);
            } else {    // (loop_res_query: rows 2i (q) and 2i + 1 (MoE) of core layer i; loop_kv_res_query: k and v)
                const size_t i = (size_t) (l - c.core0);
                std::memcpy(q.data(), lp_q.data() + 2 * i * C, C * 4);
                std::memcpy(q.data() + C, lp_kv.data() + 2 * i * C, C * 4);
                std::memcpy(q.data() + 2 * C, lp_kv.data() + (2 * i + 1) * C, C * 4);
                std::memcpy(q.data() + 3 * C, lp_q.data() + (2 * i + 1) * C, C * 4);
            }
            if (!err.empty()) return false;
            Ly.lp_query = put_f32(ops, q);
            lp_all.insert(lp_all.end(), q.begin(), q.end());
        }
    }
    lp_query_all_ = put_f32(ops, lp_all);
    // the visits: their caches and conv histories
    V_.resize((size_t) c.n_visit);
    n_bank_max_ = c.n_layer / c.block + 2;
    for (int v = 0; v < c.n_visit; ++v) {
        VisitSt& Vi = V_[(size_t) v];
        if (c.n_pass == 1 || v < c.core0) Vi.l = v;
        else if (v < c.core0 + c.n_pass * n_core) Vi.l = c.core0 + (v - c.core0) % n_core, Vi.pass = (v - c.core0) / n_core;
        else Vi.l = v - (c.n_pass - 1) * n_core;
        const bool sl = c.sliding[(size_t) Vi.l] != 0;
        // (a chunk - or a verify window - writes its keys before its queries read)
        Vi.cap = sl ? std::min(ctx, c.window + std::max(chunk_, kWin)) : std::min(ctx, kKvFirst);
        // (the no-window visits' caches: lazily backed, grown in steps by kv_fit as the conversation reaches them)
        Vi.kc = sl ? ops.alloc((size_t) Vi.cap * KD * kv_eb_) : ops.alloc_lazy((size_t) Vi.cap * KD * kv_eb_);
        Vi.vc = sl ? ops.alloc((size_t) Vi.cap * KD * kv_eb_) : ops.alloc_lazy((size_t) Vi.cap * KD * kv_eb_);
        Vi.h_k = ops.alloc(3 * KD * 4);
        Vi.h_v = ops.alloc(3 * KD * 4);
        Vi.h_attn = ops.alloc(3 * C * 4);
        Vi.h_mlp = ops.alloc(3 * C * 4);
    }
    // the work buffers
    const size_t T = (size_t) chunk_;
    h_ = ops.alloc(T * C * 4);
    tmp_ = ops.alloc(T * std::max(C, (size_t) c.E) * 4);
    tmp2_ = ops.alloc(T * C * 4);
    xq_ = ops.alloc(T * C * 4);
    xk_ = ops.alloc(T * C * 4);
    xv_ = ops.alloc(T * C * 4);
    q_ = ops.alloc(T * HD * 4);
    kk_ = ops.alloc(T * KD * 4);
    kk2_ = ops.alloc(T * KD * 4);
    vv_ = ops.alloc(T * KD * 4);
    vv2_ = ops.alloc(T * KD * 4);
    rr_ = ops.alloc(T * HR * 4);
    gate_ = ops.alloc(T * HD * 4);
    dyn_ = ops.alloc(2 * T * (size_t) c.KV * 4 * 4);
    o_ = ops.alloc(T * HD * 4);
    r_ = ops.alloc(T * C * 4);
    sink_ = ops.alloc(T * (size_t) c.H * 4);
    lp_in_ = ops.alloc(3 * T * C * 4);
    lp_g_ = ops.alloc(T * (size_t) std::max(c.rank, 1) * 4);
    lp_pre_ = ops.alloc(T * C * 4);
    lp_bank_ = ops.alloc((size_t) n_bank_max_ * T * C * 4);
    lp_msg_all_ = ops.alloc((size_t) std::max(n_core, 1) * 4 * T * C * 4);
    blocks_ = ops.alloc((size_t) std::max(n_bank_max_, 1) * T * C * 4);
    y32_ = ops.alloc(T * (size_t) c.K * C * 4);
    h16_ = ops.alloc(T * (size_t) c.K * c.F * 2);
    logits_ = ops.alloc((size_t) kWin * c_.n_rows * 4);
    taps_ = ops.alloc((size_t) 4 * T * C * 4);
    fh_ = Buf::sub(taps_, (size_t) 3 * T * C * 4);
    amax_ = ops.alloc((size_t) kWin * 4);
    top_ = ops.alloc(T * (size_t) c.K * 4);
    wgt_ = ops.alloc(T * (size_t) c.K * 4);
    wt_ = ops.alloc(T * (size_t) c.K * 4);
    sgu_ = ops.alloc(T * (size_t) c.K * 4);
    return true;
}

inline void Engine::reset() {
    ops_->sync();
    for (VisitSt& Vi : V_)
        for (Buf* b : {&Vi.h_k, &Vi.h_v, &Vi.h_attn, &Vi.h_mlp}) std::memset(b->p, 0, b->bytes);
    pos_ = 0;
    rs_n_ = 0;
}

inline void Engine::enable_draft() {
    if (draft_) return;
    draft_ = true;
    const size_t C = (size_t) c_.C, KD = (size_t) KD_;
    for (VisitSt& Vi : V_)
        for (int s = 0; s < kRecSets; ++s)
            for (int i = 0; i < 4; ++i) Vi.rec[s][i] = ops_->alloc((size_t) (3 + kWin) * (i < 2 ? KD : C) * 4);
}

inline void Engine::embed_row(int id, const Buf& y) {
    ops_->emb_rows(tyembd_, Buf{nullptr, (uint8_t*) embd_, 0}, &id, 1, c_.C, tmp_);
    ops_->rms(tmp_, embd_norm_, 1, c_.C, c_.eps, y);
}

inline void Engine::final_rows(int T) {
    Ops& ops = *ops_;
    const size_t C = (size_t) c_.C, SS = (size_t) chunk_ * C * 4;
    const int nb = c_.n_layer / c_.block;
    ops.copy_f32(h_, 0, blocks_, nb * SS, (size_t) T * C);
    ops.attn_res(blocks_, SS, nb + 1, out_res_score_, 1, c_.C, 1e-6f, tmp_, T);
    ops.rms(tmp_, out_norm_, T, c_.C, c_.eps, fh_);
    fh_rows_ = T;
}

inline const Buf& Engine::window_logits() {
    ops_->mv_blocks(tyoutw_, Buf{nullptr, (uint8_t*) outw_, 0}, c_.n_rows, c_.C, fh_, logits_, fh_rows_);
    ops_->softcap(logits_, (size_t) fh_rows_ * c_.n_rows, c_.logit_cap);
    return logits_;
}

inline void Engine::window_argmax(int* out) {
    window_logits();
    for (int t = 0; t < fh_rows_; ++t)
        ops_->argmax_to(Buf::sub(logits_, (size_t) t * c_.n_rows * 4), (size_t) c_.n_rows, Buf::sub(amax_, (size_t) t * 4));
    ops_->sync();
    for (int t = 0; t < fh_rows_; ++t) out[t] = amax_.as<int>()[t];
}

inline void Engine::restore(int s, int keep) {
    const size_t C = (size_t) c_.C, KD = (size_t) KD_;
    for (VisitSt& Vi : V_) {
        Buf* h[4] = {&Vi.h_k, &Vi.h_v, &Vi.h_attn, &Vi.h_mlp};
        for (int i = 0; i < 4; ++i) {   // (the history after `keep` of the inputs: rows keep .. keep + 2 of the record)
            const size_t row = (i < 2 ? KD : C) * 4;
            std::memcpy(h[i]->p, Vi.rec[s][i].p + (size_t) keep * row, 3 * row);
        }
    }
    pos_ = rs_start_[s] + keep, rs_keep_[s] = keep;
}

inline void Engine::rollback(int keep) {
    ops_->sync();
    if (rs_n_ == 0 || keep >= rs_keep_[rs_cur_]) return;
    restore(rs_cur_, keep);
}

inline bool Engine::trim_to(int p) {
    if (p == pos_) return true;
    ops_->sync();
    for (int j = 0; j < rs_n_; ++j) {   // (newest first: each starts where the one before it kept up to)
        const int s = (rs_cur_ - j + kRecSets) % kRecSets;
        if (p >= rs_start_[s] && p <= rs_start_[s] + rs_keep_[s]) {
            restore(s, p - rs_start_[s]);
            rs_cur_ = s, rs_n_ -= j;
            return true;
        }
    }
    return false;
}

// a lazily backed K/V buffer regrown to `bytes`, its first `keep` bytes carried over
inline void kv_regrow(Ops& ops, Buf& b, size_t bytes, size_t keep) {
    Buf n = ops.alloc_lazy(bytes);
    std::memcpy(n.p, b.p, std::min(keep, b.bytes));
    ops.free_lazy(b);
    b = n;
}

// the no-window visits' K/V grown (in kKvStep cells) to hold `cells` positions; the written ones carried over
inline void Engine::kv_fit(int cells) {
    const size_t KD = (size_t) KD_;
    bool synced = false;
    for (int v = 0; v < c_.n_visit; ++v) {
        VisitSt& Vi = V_[(size_t) v];
        if (c_.sliding[(size_t) Vi.l] || cells <= Vi.cap || Vi.cap >= ctx_) continue;
        if (!synced) ops_->sync(), synced = true;   // (every queued write into the old buffers has landed)
        const int cap = std::min(ctx_, (cells + kKvStep - 1) / kKvStep * kKvStep);
        kv_regrow(*ops_, Vi.kc, (size_t) cap * KD * kv_eb_, (size_t) pos_ * KD * kv_eb_);
        kv_regrow(*ops_, Vi.vc, (size_t) cap * KD * kv_eb_, (size_t) pos_ * KD * kv_eb_);
        Vi.cap = cap;
    }
    if (synced) std::fprintf(stderr, "ik2-metal: the K/V grew to %d cells\n", std::min(ctx_, (cells + kKvStep - 1) / kKvStep * kKvStep));
}

inline void Engine::forward(const int* ids, int T, bool rec) {
    Ops& ops = *ops_;
    kv_fit(pos_ + T);
    rec = rec && draft_ && T <= kWin;
    fh_rows_ = 0;
    int rs = 0;
    if (rec) {
        rs = rs_cur_ = (rs_cur_ + 1) % kRecSets;
        rs_start_[rs] = pos_, rs_keep_[rs] = T, rs_n_ = std::min(rs_n_ + 1, kRecSets);
    } else {
        rs_n_ = 0;   // (an unrecorded forward: nothing before it can be gone back to)
    }
    const Ik2Config& c = c_;
    const size_t C = (size_t) c.C, TC = (size_t) T * C;
    const size_t HD = (size_t) HD_, KD = (size_t) KD_, HR = (size_t) HR_;
    const size_t SS = (size_t) chunk_ * C * 4;   // (bytes between two block states' rows)
    const int n_core = c.core1 - c.core0, pos0 = pos_;
    const float qk_scale = 1.0f / std::sqrt((float) c.D);
    // the embedding rows, RMS-normed
    ops.emb_rows(tyembd_, Buf{nullptr, (uint8_t*) embd_, 0}, ids, T, c.C, tmp_);
    ops.rms(tmp_, embd_norm_, T, c.C, c.eps, h_);
    int nb = 0, nb_pre = 0;
    for (int vis = 0; vis < c.n_visit; ++vis) {
        const int l = V_[(size_t) vis].l, pass = V_[(size_t) vis].pass;
        LayerW& Ly = L_[(size_t) l];
        VisitSt& Vi = V_[(size_t) vis];
        Buf msg = {};
        if (c.n_pass > 1 && l == c.core0) {
            if (pass == 0) {
                nb_pre = nb;
                ops.copy_f32(h_, 0, lp_pre_, 0, TC);
            } else {   // a pass's messages: residuals over the pass before's block states and its final stream
                int n_bank = 0;
                for (int i = nb_pre + 1; i < nb; ++i, ++n_bank) ops.copy_f32(blocks_, i * SS, lp_bank_, n_bank * SS, TC);
                ops.copy_f32(h_, 0, lp_bank_, n_bank * SS, TC);
                ++n_bank;
                ops.copy_f32(lp_pre_, 0, h_, 0, TC);
                nb = nb_pre;
                ops.attn_res(lp_bank_, SS, n_bank, lp_query_all_, 4 * n_core, c.C, 1e-6f, lp_msg_all_, T);
            }
        }
        if (pass > 0) msg = Buf::sub(lp_msg_all_, (size_t) (l - c.core0) * 4 * TC * 4);
        if (draft_) {   // (the drafter's taps: the stream at the start of visits 5, 23, 41)
            const int tap = c.n_pass > 1 ? (vis == 5 ? 0 : vis == 23 ? 1 : vis == 41 ? 2 : -1)
                                         : (l % 6 == 5 && l < c.n_layer - 1 ? l / 6 : -1);
            if (tap >= 0 && tap < 3) ops.copy_f32(h_, 0, taps_, (size_t) tap * SS, TC);
        }
        // the attention's inputs, normed
        const bool sep = !Ly.sliding;
        Buf x3[3] = {xq_, xk_, xv_};
        Buf nw[3];
        if (Ly.sliding) nw[0] = nw[1] = nw[2] = Ly.attn_norm;
        else nw[0] = Ly.q_in_norm, nw[1] = Ly.k_in_norm, nw[2] = Ly.v_in_norm;
        {
            ops.copy_f32(h_, 0, blocks_, nb * SS, TC);   // (the states: the block states, then the stream)
            const int nst = nb + 1;
            if (!msg.nil()) {
                ops.attn_res(blocks_, SS, nst, Ly.res_score, Ly.n_res_q, c.C, 1e-6f, lp_in_, T);
                for (int j = 0; j < 3; ++j) {
                    const int xi = Ly.n_res_q == 3 ? j : 0;
                    ops.loop_gate(Buf::sub(lp_in_, xi * TC * 4), Buf::sub(msg, j * TC * 4), Ly.lp_down[j],
                                  Ly.lp_forget[j], Ly.lp_gain[j], c.C, c.rank, 1e-6f, lp_g_, x3[j], T);
                    ops.rms(x3[j], nw[j], T, c.C, c.eps, x3[j]);
                }
            } else if (l > 0) {
                for (int j = 0; j < Ly.n_res_q; ++j) {
                    Buf one = Buf::sub(lp_in_, j * TC * 4);
                    ops.attn_res(blocks_, SS, nst, Buf::sub(Ly.res_score, j * C * 4), 1, c.C, 1e-6f, one, T);
                    ops.rms(one, nw[j], T, c.C, c.eps, x3[j]);
                }
            } else {
                ops.rms(h_, nw[0], T, c.C, c.eps, xq_);
                if (sep) ops.rms(h_, nw[1], T, c.C, c.eps, xk_), ops.rms(h_, nw[2], T, c.C, c.eps, xv_);
            }
        }
        // the projections (and the short convs on k / v: full layers with their per-token dynamic taps)
        ops.mv_blocks(Ly.tyq, Buf{nullptr, (uint8_t*) Ly.wq, 0}, (int) HD, c.C, xq_, q_, T);
        {
            const Buf ik = sep ? xk_ : xq_, iv = sep ? xv_ : xq_;
            const Buf dk = Buf::sub(dyn_, 0), dv = Buf::sub(dyn_, (size_t) T * c.KV * 4 * 4);
            ops.mv_blocks(Ly.tyk, Buf{nullptr, (uint8_t*) Ly.wk, 0}, (int) KD, c.C, ik, kk_, T);
            if (!Ly.sliding) ops.mv_f16(Ly.sc_k_dyn, c.KV * 4, c.C, xk_, dk, T);
            ops.conv4(kk_, Vi.h_k, Ly.sc_k, Ly.sliding ? Buf{} : dk, c.KV, T, (int) KD, Buf{}, kk2_, rec ? Vi.rec[rs][0] : Buf{});
            ops.mv_blocks(Ly.tyv, Buf{nullptr, (uint8_t*) Ly.wv, 0}, (int) KD, c.C, iv, vv_, T);
            if (!Ly.sliding) ops.mv_f16(Ly.sc_v_dyn, c.KV * 4, c.C, xv_, dv, T);
            ops.conv4(vv_, Vi.h_v, Ly.sc_v, Ly.sliding ? Buf{} : dv, c.KV, T, (int) KD, Buf{}, vv2_, rec ? Vi.rec[rs][1] : Buf{});
        }
        ops.mv_blocks(Ly.tyr, Buf{nullptr, (uint8_t*) Ly.wr, 0}, (int) HR, c.C, xq_, rr_, T);
        ops.mv_blocks(Ly.tygate, Buf{nullptr, (uint8_t*) Ly.wgate, 0}, (int) HD, c.C, xq_, gate_, T);
        // the clips, the tokens' K / V into the cache, the sinks, the attention
        const int extent = Ly.sliding ? c.extent_swa : c.extent;
        const int window = Ly.sliding ? c.window : (1 << 30);
        const int ring = Ly.sliding ? Vi.cap : 0;
        ops.prep_qkv_r(xq_, q_, Ly.q_clip, kk2_, Vi.kc, vv2_, Vi.vc, rr_, Ly.r_clip, pos0, T, c.H, c.KV, c.D, c.d_rel,
                       c.qk_clip, c.rel_clip, c.eps, !Ly.sliding, c.alpha, c.n_floor, ring, Ly.sink16, c.C, sink_);
        ops.attention(q_, rr_, Ly.rel_proj, sink_, Vi.kc, Vi.vc, ring, c.H, c.KV, c.D, c.d_rel, pos0, T, qk_scale,
                      extent, window, o_);
        ops.gate_mul(o_, gate_, (size_t) T * HD);
        // the output projection with its conv and the stream; a block's first layer starts a block state
        const bool first = l % c.block == 0;
        ops.mv_blocks(Ly.tywo, Buf{nullptr, (uint8_t*) Ly.wo, 0}, (int) C, (int) HD, o_, tmp_, T);
        ops.conv4(tmp_, Vi.h_attn, Ly.sc_attn, Buf{}, 1, T, (int) C, first ? Buf{} : h_, r_, rec ? Vi.rec[rs][2] : Buf{});
        if (first) {
            ops.copy_f32(h_, 0, blocks_, nb * SS, TC);
            ++nb;
        }
        // the MoE's input
        ops.copy_f32(r_, 0, blocks_, nb * SS, TC);
        {
            const int nst = nb + 1;
            if (!msg.nil()) {
                ops.attn_res(blocks_, SS, nst, Ly.ffn_res_score, 1, c.C, 1e-6f, xq_, T);
                ops.loop_gate(xq_, Buf::sub(msg, 3 * TC * 4), Ly.lp_down[3], Ly.lp_forget[3], Ly.lp_gain[3], c.C,
                              c.rank, 1e-6f, lp_g_, xq_, T);
                ops.rms(xq_, Ly.ffn_norm, T, c.C, c.eps, xq_);
            } else {
                ops.attn_res(blocks_, SS, nst, Ly.ffn_res_score, 1, c.C, 1e-6f, tmp2_, T);
                ops.rms(tmp2_, Ly.ffn_norm, T, c.C, c.eps, xq_);
            }
        }
        // the router, the picked experts, the combine (Metal: the picks never leave the GPU)
        ops.mv_f16(Ly.router16, c.E, c.C, xq_, tmp_, T);
        MoeArgs ma;
        ma.logits = tmp_, ma.probs_b = Ly.probs_b, ma.gu_scale = Ly.gu_scale, ma.dn_scale = Ly.dn_scale;
        ma.gu = Ly.gu, ma.dn = Ly.dn, ma.gu_per = Ly.gu_per, ma.dn_per = Ly.dn_per, ma.gu_rb = Ly.gu_rb;
        ma.tygu = Ly.tygu, ma.tydn = Ly.tydn, ma.E = c.E, ma.K = c.K, ma.C = c.C, ma.F = c.F, ma.T = T;
        ma.route_scale = c.route_scale, ma.gcap = c.gate_cap, ma.ucap = c.up_cap;
        ma.x = xq_, ma.top = top_, ma.wgt = wgt_, ma.wt = wt_, ma.sgu = sgu_, ma.h16 = h16_, ma.y32 = y32_;
        ma.hist = Vi.h_mlp, ma.conv_w = Ly.sc_mlp, ma.res = r_, ma.out = h_;
        if (rec) ma.rec = Vi.rec[rs][3];
        ops.moe(ma);
    }
    pos_ += T;
    last_T_ = T;
    if (draft_) final_rows(T);   // (the final normed hidden of every row: the drafter's last tap, a window's head)
}

// the head over the last token forward() took: the output residual over the block states, norm, rows, softcap
inline void Engine::head_rows() {
    Ops& ops = *ops_;
    const Ik2Config& c = c_;
    const size_t C = (size_t) c.C, SS = (size_t) chunk_ * C * 4, row = (size_t) (last_T_ - 1) * C * 4;
    const int nb = c.n_layer / c.block;
    if (fh_rows_ == last_T_) {   // (drafting: forward() made every row's final hidden)
        ops.mv_blocks(tyoutw_, Buf{nullptr, (uint8_t*) outw_, 0}, c_.n_rows, c.C, Buf::sub(fh_, row), logits_, 1);
        ops.softcap(logits_, (size_t) c_.n_rows, c.logit_cap);
        return;
    }
    ops.copy_f32(h_, row, blocks_, nb * SS + row, C);
    ops.attn_res(Buf::sub(blocks_, row), SS, nb + 1, out_res_score_, 1, c.C, 1e-6f, tmp_, 1);
    ops.rms(tmp_, out_norm_, 1, c.C, c.eps, xq_);
    ops.mv_blocks(tyoutw_, Buf{nullptr, (uint8_t*) outw_, 0}, c_.n_rows, c.C, xq_, logits_, 1);
    ops.softcap(logits_, (size_t) c_.n_rows, c.logit_cap);
}
inline int Engine::head_argmax() {
    head_rows();
    return ops_->argmax(logits_, (size_t) c_.n_rows);
}
inline const float* Engine::head_logits() {
    head_rows();
    ops_->sync();
    return logits_.as<float>();
}

inline Engine::Out Engine::generate(const std::vector<int>& ids, int n, bool want_logits) {
    Out out;
    generate_cb(ids, n + (want_logits ? 1 : 0), [&](int i, int tok, const float* lg, int rows) {
        if (i < n) out.tokens.push_back(tok);
        else out.last_logits.assign(lg, lg + rows);
    }, want_logits);
    return out;
}

}  // namespace metal
}  // namespace ik2
