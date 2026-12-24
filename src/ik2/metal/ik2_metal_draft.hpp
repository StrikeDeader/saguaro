// src/ik2/metal/ik2_metal_draft.hpp - Inkling-2-Mini's DSpark drafter on the engine's Ops face (Metal or the CPU ref):
// the design is the CUDA engine's (src/ik2/ik2_draft.hpp), read from unsloth's dspark-Inkling-2-Mini-Q8_0.gguf in place.
//
//   * Taps: the target's stream at the start of visits 5, 23, 41 and its final normed hidden (Engine::taps()).  For
//     each committed position each of the 3 layers mixes them (softmax(fuse[layer])), RMS-norms (dflare_norm) and
//     projects K / V (k_ctx, v_ctx; K's head norm and NeoX RoPE) into its context ring (FP16).  f_rnn: the last
//     committed position's mix through fuse[3] and dspark_norm.
//   * A block of 8 rows - the anchor's normed embedding, then 7 mask rows - through 3 dense layers (layers 0 and 2 see
//     the last 1023 context positions, layer 1 all of them; the block's rows see each other); rows 1 .. 7 of the
//     final norm through the target's head are the base logits.
//   * The Markov head drafts token by token: a GRU-like cell over [state; markov_w1[prev]; hidden; f_rnn] gives a
//     latent whose bias on the logits is (head . hidden_out) . latent + head . b - folded at load into an int8
//     [256][vocab] table - and the draft is the argmax of base + bias (a sampled request: tempered, plus the noise
//     the target's own token of that position is drawn with).
#pragma once

#include "ik2_metal_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace ik2 {
namespace metal {

class Drafter {
public:
    static constexpr int kBlock = 8, kMix = 512;
    // path: the drafter GGUF; wrap(p, bytes, span): makes its mapping visible to the ops (Metal), or nothing (CPU)
    bool load(const std::string& path, Ops& ops, Engine& eng, int ctx, std::string& err,
              const std::function<void(const void*, size_t, size_t)>& wrap) {
        ops_ = &ops, eng_ = &eng;
        if (!f_.open(path, err)) return false;
        const ModelValue* arch = f_.get("general.architecture");
        if (!arch || arch->str != "dflash" || !f_.info("dspark_hidden_out.weight")) {
            err = "the drafter GGUF is not Inkling 2's DSpark (dflash with dspark_hidden_out)";
            return false;
        }
        const Ik2Config& c = eng.config();
        auto num = [&](const char* k) { const ModelValue* v = f_.get(k); return v ? v->num : -1.0; };
        if (num("dflash.embedding_length") != c.C || num("dflash.block_count") != 3 || num("dflash.block_size") != kBlock ||
            num("dflash.attention.head_count") != H_ || num("dflash.attention.head_count_kv") != KV_ ||
            num("dflash.feed_forward_length") != F_) {
            err = "the drafter GGUF's shapes are not Inkling-2-Mini's drafter's";
            return false;
        }
        C_ = c.C, V_ = c.n_rows, ld_ = (V_ + 15) / 16 * 16, ctx_ = ctx;
        size_t span = 0;
        for (const auto& kv : f_.tensors) span = std::max(span, (size_t) kv.second.bytes);
        wrap(f_.mapped(), f_.mapped_bytes(), span);
        const char* dc = std::getenv("SAGUARO_IK2_DRAFT_CTX");   // (the layer without a window: its last positions)
        cap_ = std::min(ctx, std::max(dc ? std::atoi(dc) : ctx, 2048));
        auto vec = [&](const std::string& n, size_t len) { return put_f32(ops, host_f32(f_, n, len, err)); };
        auto mat = [&](const std::string& n) -> const uint8_t* {
            const ModelTensor* t = f_.info(n);
            if (!t || t->type != kQ8_0) { if (err.empty()) err = "drafter: " + n + " is not Q8_0"; return nullptr; }
            return f_.data_of(*t);
        };
        {   // the taps' mix of each layer and of the Markov head: softmax over a row of fuse [4][4]
            std::vector<float> fw = host_f32(f_, "dspark_fuse.weight", 16, err), a(16);
            if (!err.empty()) return false;
            for (int r = 0; r < 4; ++r) {
                float m = -1e30f, s = 0;
                for (int t = 0; t < 4; ++t) m = std::max(m, fw[r * 4 + t]);
                for (int t = 0; t < 4; ++t) s += (a[r * 4 + t] = std::exp(fw[r * 4 + t] - m));
                for (int t = 0; t < 4; ++t) a[r * 4 + t] /= s;
            }
            alpha_ = put_f32(ops, a);
        }
        const size_t C = (size_t) C_, HD = (size_t) H_ * 128, KD = (size_t) KV_ * 128, F = (size_t) F_;
        L_.resize(3);
        for (int i = 0; i < 3; ++i) {
            Layer& l = L_[(size_t) i];
            const std::string b = "blk." + std::to_string(i) + ".";
            l.local = i != 1;
            l.in_norm = vec(b + "attn_norm.weight", C), l.post_norm = vec(b + "ffn_norm.weight", C);
            l.dflare = vec(b + "dflare_norm.weight", C);
            l.q_norm = vec(b + "attn_q_norm.weight", 128), l.k_norm = vec(b + "attn_k_norm.weight", 128);
            l.k_norm_ctx = vec(b + "attn_k_ctx_norm.weight", 128);
            l.wq = mat(b + "attn_q.weight"), l.wk = mat(b + "attn_k.weight"), l.wv = mat(b + "attn_v.weight");
            l.wo = mat(b + "attn_output.weight"), l.wkc = mat(b + "attn_k_ctx.weight"), l.wvc = mat(b + "attn_v_ctx.weight");
            l.wg = mat(b + "ffn_gate.weight"), l.wu = mat(b + "ffn_up.weight"), l.wd = mat(b + "ffn_down.weight");
            if (!err.empty()) return false;
            l.cap = l.local ? std::min(ctx, 2048) : std::min(cap_, kKvFirst);   // (a global layer grows in steps to cap_)
            l.kc = l.local ? ops.alloc((size_t) l.cap * KD * 2) : ops.alloc_lazy((size_t) l.cap * KD * 2);
            l.vc = l.local ? ops.alloc((size_t) l.cap * KD * 2) : ops.alloc_lazy((size_t) l.cap * KD * 2);
            bytes_ += (size_t) l.cap * KD * 4;
        }
        norm_ = vec("output_norm.weight", C), mk_dflare_ = vec("dspark_norm.weight", C);
        rnn_b_ = vec("joint_proj.bias", 3 * R_);
        std::vector<float> mask = host_f32(f_, "mask_embd.weight", C, err), hb = host_f32(f_, "dspark_hidden_out.bias", C, err);
        if (!err.empty()) return false;
        const ModelTensor* tw1 = f_.info("markov_w1.weight");
        const ModelTensor* tj = f_.info("joint_proj.weight");
        const ModelTensor* tho = f_.info("dspark_hidden_out.weight");
        if (!tw1 || tw1->type != kBF16 || tw1->elements() < (uint64_t) V_ * R_ || !tj || tj->type != kBF16 ||
            tj->elements() != (uint64_t) 3 * R_ * (2 * R_ + 2 * C_) || !tho || tho->type != kBF16 ||
            tho->elements() != (uint64_t) C_ * R_) {
            err = "drafter: markov_w1 / joint_proj / dspark_hidden_out not BF16 of the expected shapes";
            return false;
        }
        w1_ = Buf{nullptr, (uint8_t*) f_.data_of(*tw1), 0};   // (BF16 [vocab][R], read in place)
        {   // the cell's projection as FP16 [3R][2R + 2C] (mv_f16)
            const size_t n = tj->elements();
            const uint16_t* src = (const uint16_t*) f_.data_of(*tj);
            rnn_w_ = ops.alloc(n * 2);
            for (size_t i = 0; i < n; ++i)
                rnn_w_.as<uint16_t>()[i] = mref::f2h(mref::bits_to_float((uint32_t) src[i] << 16));
            bytes_ += n * 2;
        }
        // the work rows
        init_ = ops.alloc((size_t) kBlock * C * 4);
        for (int t = 1; t < kBlock; ++t) std::memcpy(init_.as<float>() + (size_t) t * C, mask.data(), C * 4);
        res_ = ops.alloc(kBlock * C * 4), x_ = ops.alloc(kBlock * C * 4), h_ = ops.alloc(kBlock * C * 4);
        q_ = ops.alloc(kBlock * HD * 4), o_ = ops.alloc(kBlock * HD * 4);
        k_ = ops.alloc(kMix * KD * 4), v_ = ops.alloc(kMix * KD * 4);
        g_ = ops.alloc(kBlock * F * 4), u_ = ops.alloc(kBlock * F * 4), a_ = ops.alloc(kBlock * F * 4);
        mix_ = ops.alloc((size_t) kMix * C * 4);
        base_ = ops.alloc((size_t) kBlock * V_ * 4);
        zero_ = ops.alloc((size_t) R_ * 4), state_ = ops.alloc((size_t) R_ * 4), latent_ = ops.alloc((size_t) R_ * 4);
        proj_ = ops.alloc((size_t) 3 * R_ * 4), rin_ = ops.alloc((size_t) (2 * R_ + 2 * C_) * 4);
        toks_ = ops.alloc(kBlock * 4), f_rnn_ = ops.alloc(C * 4);
        // the fold: rows r of (head . hidden_out)^T, kBlock at a time through the head's own kernel, int8 a row
        const uint8_t* hw = nullptr;
        int hty = 0;
        eng.head_weights(hw, hty);
        const Buf head{nullptr, (uint8_t*) hw, 0};
        fold_q_ = ops.alloc((size_t) R_ * ld_);
        fold_sc_ = ops.alloc((size_t) R_ * 4), fold_b_ = ops.alloc((size_t) ld_ * 4);
        bytes_ += (size_t) R_ * ld_ + (size_t) ld_ * 4;
        {
            const uint16_t* ho = (const uint16_t*) f_.data_of(*tho);   // [C][R]
            Buf xt = ops.alloc((size_t) kBlock * C * 4);
            for (int r0 = 0; r0 < R_; r0 += kBlock) {
                for (int j = 0; j < kBlock; ++j)
                    for (size_t cc = 0; cc < C; ++cc)
                        xt.as<float>()[(size_t) j * C + cc] = mref::bits_to_float((uint32_t) ho[cc * R_ + r0 + j] << 16);
                ops.mv_blocks(hty, head, V_, C_, xt, base_, kBlock);
                ops.sync();
                for (int j = 0; j < kBlock; ++j) {
                    const float* row = base_.as<float>() + (size_t) j * V_;
                    float mx = 0;
                    for (int v = 0; v < V_; ++v) mx = std::max(mx, std::fabs(row[v]));
                    const float sc = mx > 0 ? mx / 127.0f : 1.0f;
                    fold_sc_.as<float>()[r0 + j] = sc;
                    int8_t* q = fold_q_.as<int8_t>() + (size_t) (r0 + j) * ld_;
                    for (int v = 0; v < V_; ++v) q[v] = (int8_t) std::lrint(std::clamp(row[v] / sc, -127.0f, 127.0f));
                }
            }
            std::memcpy(xt.p, hb.data(), C * 4);
            ops.mv_blocks(hty, head, V_, C_, xt, fold_b_, 1);
            ops.sync();
        }
        bytes_ += f_.mapped_bytes();
        return true;
    }

    // the context rings for positions pos0 .. pos0 + m - 1 from tap rows r0 .. (taps [4][..][C], tap_stride floats)
    void write_context(const Buf& taps, size_t tap_stride, int r0, int m, int pos0) {
        Ops& ops = *ops_;
        const int KD = KV_ * 128;
        bool synced = false;
        for (size_t li = 0; li < L_.size(); ++li) {
            Layer& l = L_[li];
            if (!l.local && pos0 + m > l.cap && l.cap < cap_) {   // a global layer's K/V grown, its written rows carried over
                if (!synced) ops.sync(), synced = true;
                const int cap = std::min(cap_, (pos0 + m + kKvStep - 1) / kKvStep * kKvStep);
                kv_regrow(ops, l.kc, (size_t) cap * KD * 2, (size_t) std::min(pos0, l.cap) * KD * 2);
                kv_regrow(ops, l.vc, (size_t) cap * KD * 2, (size_t) std::min(pos0, l.cap) * KD * 2);
                l.cap = cap;
            }
            for (int a = 0; a < m;) {
                const int n = std::min(kMix, m - a);
                ops.mix_rms(Buf::sub(taps, (size_t) (r0 + a) * C_ * 4), 4, tap_stride, n, C_,
                            Buf::sub(alpha_, li * 16), l.dflare, eps_, mix_);
                ops.mv_blocks_fast(kQ8_0, Q(l.wkc), KD, C_, mix_, k_, n);
                ops.mv_blocks_fast(kQ8_0, Q(l.wvc), KD, C_, mix_, v_, n);
                ops.rms(k_, l.k_norm_ctx, n * KV_, 128, eps_, k_);
                ops.rope_neox(k_, n, KV_, pos0 + a, theta_);
                ops.store_f16(k_, n, KD, l.cap, pos0 + a, l.kc);
                ops.store_f16(v_, n, KD, l.cap, pos0 + a, l.vc);
                a += n;
            }
        }
    }
    void set_f_rnn(const Buf& taps, size_t tap_stride, int row) {
        ops_->mix_rms(Buf::sub(taps, (size_t) row * C_ * 4), 4, tap_stride, 1, C_, Buf::sub(alpha_, 3 * 16), mk_dflare_,
                      eps_, f_rnn_);
    }

    // n (<= 7) drafts after the anchor at position P (anchor_h: its normed embedding, [C]); nz (or null): drawn with the
    // sampled request's noise.  Waits for the GPU.
    void propose(int anchor, const Buf& anchor_h, int P, int n, int* out, const Ops::Noise* nz = nullptr) {
        Ops& ops = *ops_;
        const size_t C = (size_t) C_, TC = kBlock * C;
        n = std::max(1, std::min(n, kBlock - 1));
        toks_.as<int>()[0] = anchor;   // (the last propose has landed: nothing reads toks_ now)
        ops.copy_f32(init_, 0, res_, 0, TC);
        ops.copy_f32(anchor_h, 0, res_, 0, C);
        for (size_t i = 0; i < L_.size(); ++i) {
            Layer& l = L_[i];
            if (i > 0) ops.add(x_, res_, res_, TC);
            ops.rms(res_, l.in_norm, kBlock, C_, eps_, h_);
            attn(l, P);
            ops.add(x_, res_, res_, TC);
            ops.rms(res_, l.post_norm, kBlock, C_, eps_, h_);
            ops.mv_blocks_fast(kQ8_0, Q(l.wg), F_, C_, h_, g_, kBlock);
            ops.mv_blocks_fast(kQ8_0, Q(l.wu), F_, C_, h_, u_, kBlock);
            ops.silu_mul(g_, u_, a_, (size_t) kBlock * F_);
            ops.mv_blocks_fast(kQ8_0, Q(l.wd), C_, F_, a_, x_, kBlock);
        }
        ops.add(x_, res_, res_, TC);
        ops.rms(res_, norm_, kBlock, C_, eps_, h_);
        const uint8_t* hw = nullptr;
        int hty = 0;
        eng_->head_weights(hw, hty);
        ops.mv_blocks_fast(hty, Buf{nullptr, (uint8_t*) hw, 0}, V_, C_, Buf::sub(h_, C * 4), base_, n);
        ops.copy_f32(zero_, 0, state_, 0, (size_t) R_);
        for (int t = 0; t < n; ++t) {
            ops.rnn_inputs(state_, w1_, toks_, t, Buf::sub(h_, (size_t) (t + 1) * C * 4), f_rnn_, R_, C_, rin_);
            ops.mv_f16(rnn_w_, 3 * R_, 2 * R_ + 2 * C_, rin_, proj_, 1);
            ops.rnn_gates(proj_, rnn_b_, R_, state_, latent_);
            Ops::Noise z;
            if (nz) z = *nz, z.pos = P + 1 + t;
            ops.fold_argmax(fold_q_, ld_, fold_sc_, latent_, Buf::sub(base_, (size_t) t * V_ * 4), fold_b_, R_, V_,
                            toks_, t + 1, z);
        }
        ops.sync();
        for (int t = 0; t < n; ++t) out[t] = toks_.as<int>()[t + 1];
    }
    size_t bytes() const { return bytes_; }
    int context_rows() const { return cap_; }

private:
    struct Layer {
        bool local = false;
        Buf in_norm, post_norm, dflare, q_norm, k_norm, k_norm_ctx;
        const uint8_t *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr, *wkc = nullptr, *wvc = nullptr;
        const uint8_t *wg = nullptr, *wu = nullptr, *wd = nullptr;
        Buf kc, vc;   // FP16 [cap][KV][128], a ring
        int cap = 0;
    };
    static Buf Q(const uint8_t* p) { return Buf{nullptr, (uint8_t*) p, 0}; }
    void attn(Layer& l, int P) {
        Ops& ops = *ops_;
        const int HD = H_ * 128, KD = KV_ * 128;
        ops.mv_blocks_fast(kQ8_0, Q(l.wq), HD, C_, h_, q_, kBlock);
        ops.mv_blocks_fast(kQ8_0, Q(l.wk), KD, C_, h_, k_, kBlock);
        ops.mv_blocks_fast(kQ8_0, Q(l.wv), KD, C_, h_, v_, kBlock);
        ops.rms(q_, l.q_norm, kBlock * H_, 128, eps_, q_);
        ops.rms(k_, l.k_norm, kBlock * KV_, 128, eps_, k_);
        ops.rope_neox(q_, kBlock, H_, P, theta_);
        ops.rope_neox(k_, kBlock, KV_, P, theta_);
        const int k_lo = l.local ? std::max(0, P - 1023) : std::max(0, P - l.cap);
        ops.draft_attn(q_, l.kc, l.vc, l.cap, k_lo, P, k_, v_, kBlock, H_, KV_, 1.0f / std::sqrt(128.0f), o_);
        ops.mv_blocks_fast(kQ8_0, Q(l.wo), C_, HD, o_, x_, kBlock);
    }

    ModelFile f_;
    Ops* ops_ = nullptr;
    Engine* eng_ = nullptr;
    int C_ = 2304, H_ = 24, KV_ = 8, F_ = 9216, R_ = 256, V_ = 0, ld_ = 0, ctx_ = 0, cap_ = 0;
    float eps_ = 1e-6f, theta_ = 1e6f;
    size_t bytes_ = 0;
    std::vector<Layer> L_;
    Buf alpha_, norm_, mk_dflare_, rnn_b_, w1_, rnn_w_, init_;
    Buf res_, x_, h_, q_, o_, k_, v_, g_, u_, a_, mix_, base_, zero_, state_, latent_, proj_, rin_, toks_, f_rnn_;
    Buf fold_q_, fold_sc_, fold_b_;
};

}  // namespace metal
}  // namespace ik2
