// models/nemochonk/vision/pixtral.cpp - NemoChonk's Pixtral tower, the host backend: the reference.
//
// One graph, one op order.  Every step below is the tower's own; the ops that are the same in more than one family's
// tower are vit_shared.hpp's (the rms norm, the 2-D rotary, the patch pack, the merger's unfold, the element ops,
// the resize) and are not restated here.  The matmuls are this file's: y[t][o] = sum_k x[t][k] * W[o][k] + bias[o],
// the dot accumulated in double and rounded to f32 once - the family's rule (kernels/mm.hpp's mm, moe.hpp's
// dense_mm), so a picture's rows do not depend on the block size, the thread count or the backend, and the device
// source (pixtral.cu) runs the same order.
//
// The attention is the ViT's: full bidirectional softmax over the picture's own patches, one (head, query) a job,
// the scores in f32, the denominator summed in double, the weighted sum accumulated in f32 (pixtral.cu's kernel
// does the same, so the two backends agree; the f32 accumulation is over one head's hd values, not the row).
// There is no K/V store and no causality here - the tower reads one picture at a time and nothing of it is kept.
//
// Single-threaded on purpose.  This is the correctness reference and the fallback, not the production path: the
// tower's speed is the card's (pixtral.cu) or the external vision process's (D-012), and a parallel CPU path would
// be a second arithmetic to keep in step for no gate.  The plan's N1.6 row is the tower and its preprocessing; the
// CPU lane's tiering is N0.8's and does not reach the vision pass.
#include "nemochonk/vision/pixtral.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace nemochonk::vision {
namespace {

/// One row of the weight matrix, as f32 values the caller's buffer holds (BF16 widened).  Host-only helper: the
/// device source has its own.
inline float wval(const Mat& m, int64_t row, int64_t col) {
    if (m.type == WType::BF16) {
        const uint16_t* wb = static_cast<const uint16_t*>(m.data) + static_cast<size_t>(row) * static_cast<size_t>(m.in);
        const uint32_t bits = static_cast<uint32_t>(wb[col]) << 16;
        float v = 0.0f;
        std::memcpy(&v, &bits, 4);
        return v;
    }
    const float* wf = static_cast<const float*>(m.data) + static_cast<size_t>(row) * static_cast<size_t>(m.in);
    return wf[col];
}

/// y (T, N) = x (T, K) @ W^T + bias, W stored as N rows of K.  The dot is accumulated in double.
void matmul(const Mat& m, const float* x, int64_t T, float* y, const float* bias) {
    const int64_t K = m.in;
    const int64_t N = m.out;
    for (int64_t t = 0; t < T; ++t) {
        const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(K);
        float* yt = y + static_cast<size_t>(t) * static_cast<size_t>(N);
        for (int64_t o = 0; o < N; ++o) {
            double s = 0.0;
            const int64_t rb = o * K;
            if (m.type == WType::BF16) {
                const uint16_t* wr = static_cast<const uint16_t*>(m.data) + static_cast<size_t>(rb);
                for (int64_t k = 0; k < K; ++k) {
                    const uint32_t bits = static_cast<uint32_t>(wr[k]) << 16;
                    float wv = 0.0f;
                    std::memcpy(&wv, &bits, 4);
                    s += static_cast<double>(wv) * static_cast<double>(xt[k]);
                }
            } else {
                const float* wr = static_cast<const float*>(m.data) + static_cast<size_t>(rb);
                for (int64_t k = 0; k < K; ++k) {
                    s += static_cast<double>(wr[k]) * static_cast<double>(xt[k]);
                }
            }
            float v = static_cast<float>(s);
            if (bias) v += bias[o];
            yt[o] = v;
        }
    }
}

}  // namespace

Tower::Tower(Geo geo) : geo_(geo) {}

bool Tower::load(const Weights& w, std::string& err) {
    if (!geo_.valid()) {
        err = "pixtral: the geometry is not one the tower runs";
        return false;
    }
    if (static_cast<int>(w.layers.size()) != geo_.n_layer) {
        err = "pixtral: the weights carry " + std::to_string(w.layers.size()) + " layers, the geometry says " +
              std::to_string(geo_.n_layer);
        return false;
    }
    if (w.patch_conv.nil()) {
        err = "pixtral: the weights carry no patch convolution";
        return false;
    }
    if (w.patch_conv.in != geo_.patch_in() || w.patch_conv.out != geo_.n_embd) {
        err = "pixtral: the patch convolution is [" + std::to_string(w.patch_conv.out) + ", " +
              std::to_string(w.patch_conv.in) + "], expected [" + std::to_string(geo_.n_embd) + ", " +
              std::to_string(geo_.patch_in()) + "]";
        return false;
    }
    if (static_cast<int>(w.ln_pre.size()) != geo_.n_embd) {
        err = "pixtral: ln_pre is " + std::to_string(w.ln_pre.size()) + " values, expected " +
              std::to_string(geo_.n_embd);
        return false;
    }
    if (geo_.pre_proj_norm && w.pre_proj.empty()) {
        err = "pixtral: the geometry asks for a pre-mm-projector norm and the weights carry none";
        return false;
    }
    if (geo_.merge > 1 && w.merger.nil()) {
        err = "pixtral: the geometry merges " + std::to_string(geo_.merge) + " x " + std::to_string(geo_.merge) +
              " and the weights carry no patch merger";
        return false;
    }
    for (int i = 0; i < geo_.n_layer; ++i) {
        const Layer& l = w.layers[static_cast<size_t>(i)];
        if (static_cast<int>(l.attn_norm.size()) != geo_.n_embd || static_cast<int>(l.ffn_norm.size()) != geo_.n_embd) {
            err = "pixtral: layer " + std::to_string(i) + "'s norms are not " + std::to_string(geo_.n_embd) + " values";
            return false;
        }
        const Mat expect_sq[] = {l.wq, l.wk, l.wv, l.wo};
        for (const Mat& m : expect_sq) {
            if (m.nil() || m.in != geo_.n_embd || m.out != geo_.n_embd) {
                err = "pixtral: layer " + std::to_string(i) + " has a projection that is not [" +
                      std::to_string(geo_.n_embd) + ", " + std::to_string(geo_.n_embd) + "]";
                return false;
            }
        }
        const Mat expect_ff[] = {l.w1, l.w3};
        for (const Mat& m : expect_ff) {
            if (m.nil() || m.in != geo_.n_embd || m.out != geo_.n_ff) {
                err = "pixtral: layer " + std::to_string(i) + " has an FFN matrix that is not [" +
                      std::to_string(geo_.n_ff) + ", " + std::to_string(geo_.n_embd) + "]";
                return false;
            }
        }
        if (l.w2.nil() || l.w2.in != geo_.n_ff || l.w2.out != geo_.n_embd) {
            err = "pixtral: layer " + std::to_string(i) + " has a down matrix that is not [" +
                  std::to_string(geo_.n_embd) + ", " + std::to_string(geo_.n_ff) + "]";
            return false;
        }
    }
    if (w.adapter_in.nil() || w.adapter_in.in != geo_.n_embd || w.adapter_in.out != geo_.n_out ||
        w.adapter_out.nil() || w.adapter_out.in != geo_.n_out || w.adapter_out.out != geo_.n_out) {
        err = "pixtral: the adapter is not [" + std::to_string(geo_.n_out) + ", " + std::to_string(geo_.n_embd) +
              "] then [" + std::to_string(geo_.n_out) + ", " + std::to_string(geo_.n_out) + "]";
        return false;
    }
    w_ = w;
    rope2d_freqs(geo_.rope_theta, geo_.d_head, freqs_);
    return true;
}

void Tower::target(int width, int height, int& out_w, int& out_h) const {
    ::nemochonk::vision::target_size(width, height, geo_.factor(), geo_.max_side, out_w, out_h);
}

int64_t Tower::rows_of(int width, int height) const {
    int tw = 0, th = 0;
    target(width, height, tw, th);
    if (tw <= 0 || th <= 0) return 0;
    return (static_cast<int64_t>(th) / geo_.factor()) * (static_cast<int64_t>(tw) / geo_.factor());
}

bool Tower::encode(const uint8_t* rgb, int width, int height, Answer& out, std::string& err,
                   const std::atomic<bool>* abandon) const {
    if (abandon && abandon->load()) {
        err = "pixtral: encode abandoned";
        return false;
    }
    if (!rgb || width <= 0 || height <= 0) {
        err = "pixtral: no picture";
        return false;
    }
    const int factor = geo_.factor();
    int w = width, h = height;
    std::vector<float> rgb_f32;
    if (w % factor == 0 && h % factor == 0 && w <= geo_.max_side && h <= geo_.max_side) {
        rgb_f32.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u, 0.0f);
        for (size_t i = 0; i < rgb_f32.size(); ++i) rgb_f32[i] = static_cast<float>(rgb[i]);
    } else {
        int tw = 0, th = 0;
        target(w, h, tw, th);
        if (tw <= 0 || th <= 0) {
            err = "pixtral: a picture of " + std::to_string(w) + " x " + std::to_string(h) + " has no target the tower reads";
            return false;
        }
        resize_area_f32(rgb, w, h, tw, th, rgb_f32);
        w = tw;
        h = th;
    }
    std::vector<float> chw(static_cast<size_t>(3) * static_cast<size_t>(h) * static_cast<size_t>(w), 0.0f);
    normalize_chw(rgb_f32.data(), w, h, geo_.mean, geo_.stdv, chw.data());
    return encode_chw(chw.data(), w, h, out, err, abandon);
}

bool Tower::encode_chw(const float* chw, int width, int height, Answer& out, std::string& err,
                       const std::atomic<bool>* abandon) const {
    if (abandon && abandon->load()) {
        err = "pixtral: encode abandoned";
        return false;
    }
    if (!loaded()) {
        err = "pixtral: the tower has no weights";
        return false;
    }
    if (!chw || width <= 0 || height <= 0) {
        err = "pixtral: no picture";
        return false;
    }
    const int factor = geo_.factor();
    if (width % factor != 0 || height % factor != 0 || width > geo_.max_side || height > geo_.max_side) {
        err = "pixtral: encode_chw wants sides that are multiples of " + std::to_string(factor) + " and at most " +
              std::to_string(geo_.max_side) + ", got " + std::to_string(width) + " x " + std::to_string(height);
        return false;
    }

    const int64_t ps = geo_.patch;
    const int64_t merge = geo_.merge;
    const int64_t D = geo_.n_embd;
    const int64_t F = geo_.n_ff;
    const int64_t H = geo_.n_head;
    const int64_t hd = geo_.d_head;
    const int64_t ph = height / ps;
    const int64_t pw = width / ps;
    const int64_t N = ph * pw;

    // 1. the patch matrix, then the patch convolution and its pre-norm
    std::vector<float> patches(static_cast<size_t>(N) * static_cast<size_t>(geo_.patch_in()), 0.0f);
    pack_patches(chw, width, height, ps, patches.data());

    std::vector<float> x(static_cast<size_t>(N) * static_cast<size_t>(D), 0.0f);
    std::vector<float> h(static_cast<size_t>(N) * static_cast<size_t>(D), 0.0f);
    matmul(w_.patch_conv, patches.data(), N, h.data(), nullptr);
    for (int64_t r = 0; r < N; ++r) {
        rms_norm_row(h.data() + static_cast<size_t>(r) * static_cast<size_t>(D), w_.ln_pre.data(),
                     x.data() + static_cast<size_t>(r) * static_cast<size_t>(D), D, geo_.eps);
    }

    // 2. the rotary table for this picture's patch grid
    std::vector<float> rope_cos, rope_sin;
    rope2d_table(ph, pw, hd, freqs_, rope_cos, rope_sin);

    // 3. the blocks
    std::vector<float> q(static_cast<size_t>(N) * static_cast<size_t>(D), 0.0f);
    std::vector<float> k(static_cast<size_t>(N) * static_cast<size_t>(D), 0.0f);
    std::vector<float> v(static_cast<size_t>(N) * static_cast<size_t>(D), 0.0f);
    std::vector<float> attn(static_cast<size_t>(N) * static_cast<size_t>(D), 0.0f);
    std::vector<float> proj(static_cast<size_t>(N) * static_cast<size_t>(D), 0.0f);
    std::vector<float> gate(static_cast<size_t>(N) * static_cast<size_t>(F), 0.0f);
    std::vector<float> up(static_cast<size_t>(N) * static_cast<size_t>(F), 0.0f);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<float> scores(static_cast<size_t>(N), 0.0f);

    for (int il = 0; il < geo_.n_layer; ++il) {
        if (abandon && abandon->load()) {   // per block: a stop ends the encode within one block
            err = "pixtral: encode abandoned";
            return false;
        }
        const Layer& l = w_.layers[static_cast<size_t>(il)];
        for (int64_t r = 0; r < N; ++r) {
            rms_norm_row(x.data() + static_cast<size_t>(r) * static_cast<size_t>(D), l.attn_norm.data(),
                         h.data() + static_cast<size_t>(r) * static_cast<size_t>(D), D, geo_.eps);
        }
        matmul(l.wq, h.data(), N, q.data(), nullptr);
        matmul(l.wk, h.data(), N, k.data(), nullptr);
        matmul(l.wv, h.data(), N, v.data(), nullptr);
        for (int64_t p = 0; p < N; ++p) {
            const float* cs = rope_cos.data() + static_cast<size_t>(p) * static_cast<size_t>(hd / 2);
            const float* sn = rope_sin.data() + static_cast<size_t>(p) * static_cast<size_t>(hd / 2);
            apply_rope2d(q.data() + static_cast<size_t>(p) * static_cast<size_t>(D), cs, sn, H, hd);
            apply_rope2d(k.data() + static_cast<size_t>(p) * static_cast<size_t>(D), cs, sn, H, hd);
        }

        // full bidirectional attention over the picture's own patches, one (head, query) a job
        for (int64_t hi = 0; hi < H; ++hi) {
            for (int64_t qi = 0; qi < N; ++qi) {
                const float* qv = q.data() + static_cast<size_t>(qi) * static_cast<size_t>(D) + hi * hd;
                float mx = -std::numeric_limits<float>::infinity();
                for (int64_t ki = 0; ki < N; ++ki) {
                    const float* kv = k.data() + static_cast<size_t>(ki) * static_cast<size_t>(D) + hi * hd;
                    float dot = 0.0f;
                    for (int64_t d = 0; d < hd; ++d) dot += qv[d] * kv[d];
                    const float sc = dot * attn_scale;
                    scores[static_cast<size_t>(ki)] = sc;
                    if (sc > mx) mx = sc;
                }
                double sum = 0.0;
                for (int64_t ki = 0; ki < N; ++ki) {
                    const float e = std::exp(scores[static_cast<size_t>(ki)] - mx);
                    scores[static_cast<size_t>(ki)] = e;
                    sum += static_cast<double>(e);
                }
                const float inv = sum > 0.0 ? static_cast<float>(1.0 / sum) : 0.0f;
                float* ov = attn.data() + static_cast<size_t>(qi) * static_cast<size_t>(D) + hi * hd;
                for (int64_t d = 0; d < hd; ++d) ov[d] = 0.0f;
                for (int64_t ki = 0; ki < N; ++ki) {
                    const float p = scores[static_cast<size_t>(ki)] * inv;
                    const float* vv = v.data() + static_cast<size_t>(ki) * static_cast<size_t>(D) + hi * hd;
                    for (int64_t d = 0; d < hd; ++d) ov[d] += p * vv[d];
                }
            }
        }

        matmul(l.wo, attn.data(), N, proj.data(), nullptr);
        for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

        for (int64_t r = 0; r < N; ++r) {
            rms_norm_row(x.data() + static_cast<size_t>(r) * static_cast<size_t>(D), l.ffn_norm.data(),
                         h.data() + static_cast<size_t>(r) * static_cast<size_t>(D), D, geo_.eps);
        }
        matmul(l.w1, h.data(), N, gate.data(), nullptr);
        matmul(l.w3, h.data(), N, up.data(), nullptr);
        for (size_t i = 0; i < gate.size(); ++i) gate[i] = silu(gate[i]) * up[i];
        matmul(l.w2, gate.data(), N, proj.data(), nullptr);
        for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];
    }

    // 4. the pre-mm-projector norm, then the merger, then the adapter
    if (!w_.pre_proj.empty()) {
        std::vector<float> nrm(static_cast<size_t>(N) * static_cast<size_t>(D), 0.0f);
        for (int64_t r = 0; r < N; ++r) {
            rms_norm_row(x.data() + static_cast<size_t>(r) * static_cast<size_t>(D), w_.pre_proj.data(),
                         nrm.data() + static_cast<size_t>(r) * static_cast<size_t>(D), D, geo_.eps);
        }
        x.swap(nrm);
    }

    const int64_t nx = pw / merge;
    const int64_t ny = ph / merge;
    const int64_t N_m = nx * ny;
    const float* adapter_in = x.data();
    // merged and feat OUTSIDE the branch: adapter_in points into feat, and feat must outlive the adapter's
    // matmuls below (a feat declared inside the branch dangles the moment the branch ends - the merger path
    // read freed memory; the synthetic-tower test's whole-graph check caught it)
    std::vector<float> merged;
    std::vector<float> feat;
    if (merge > 1 && !w_.merger.nil()) {
        merged.assign(static_cast<size_t>(N_m) * static_cast<size_t>(D) * static_cast<size_t>(merge * merge), 0.0f);
        merge_unfold(x.data(), ph, pw, D, merge, merged.data());
        feat.assign(static_cast<size_t>(N_m) * static_cast<size_t>(D), 0.0f);
        matmul(w_.merger, merged.data(), N_m, feat.data(), nullptr);
        adapter_in = feat.data();
    }

    std::vector<float> mid(static_cast<size_t>(N_m) * static_cast<size_t>(geo_.n_out), 0.0f);
    matmul(w_.adapter_in, adapter_in, N_m, mid.data(),
           w_.adapter_b_in.empty() ? nullptr : w_.adapter_b_in.data());
    for (size_t i = 0; i < mid.size(); ++i) mid[i] = gelu_sel(mid[i], geo_.gelu_tanh);
    out.width = width;
    out.height = height;
    out.nx = static_cast<int>(nx);
    out.ny = static_cast<int>(ny);
    out.n_out = geo_.n_out;
    out.embd.assign(static_cast<size_t>(N_m) * static_cast<size_t>(geo_.n_out), 0.0f);
    matmul(w_.adapter_out, mid.data(), N_m, out.embd.data(),
           w_.adapter_b_out.empty() ? nullptr : w_.adapter_b_out.data());
    return true;
}

}  // namespace nemochonk::vision