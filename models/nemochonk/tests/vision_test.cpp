// models/nemochonk/tests/vision_test.cpp - N1.6: the Pixtral tower's CPU test, on a synthetic tower.
//
// What is checked, and against what.  The tower (pixtral.cpp) is the correctness reference, so the whole-graph check
// is against an INDEPENDENT transcription of the same graph written here in plain f64 - not against another call
// into the library, which would prove nothing (the family's rule).  The pieces are checked the same way: the
// preprocessing against its own definition (the box average, the cap and the ceil), the patch pack and the merger's
// unfold against the index arithmetic they claim, the rotary against the frequency formula, the norms against a
// naive f64 sum of squares, and IMG1 against the blob serve/img1.py writes.
//
// The synthetic tower is small on purpose (2 layers, hidden 16, 4 heads of 4, FFN 32, patch 2, merge 2, projection
// 8): a picture of 8 x 8 pixels is 16 patches and 4 merged rows, so the whole graph runs in microseconds and the
// test stays a unit test.  Four runs: the merge-2 geometry (the published file's shape) and a merge-1 geometry (no
// patch merger), each once with F32 weights and once with BF16 weights, so both tail branches and both weight types
// are covered.
//
// The mmproj reader (mmproj.hpp - the plan's core deliverable, "reads the published mmproj GGUF") is included by
// this TU and exercised against a synthetic CLIP GGUF this file writes: the geometry and weights against what went
// in, the whole graph over the file's weights against the independent transcription, and the refusals by name.
//
// No device, no fixtures, no golden: the tower's goldens (a real mmproj's rows) are the card job's (N1.8), and
// this test's job is the graph, the preprocessing and the refusals.
#include "nemochonk/vision/img1.hpp"
#include "nemochonk/vision/mmproj.hpp"
#include "nemochonk/vision/model_handoff.hpp"
#include "nemochonk/vision/pixtral.hpp"
#include "nemochonk/vision/vit_shared.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <thread>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace nemochonk::vision;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                   \
    do {                                                                \
        ++g_checks;                                                     \
        if (!(c)) {                                                     \
            ++g_fail;                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);   \
            std::fprintf(stderr, __VA_ARGS__);                          \
            std::fprintf(stderr, "\n");                                 \
        }                                                               \
    } while (0)

// ---------------------------------------------------------------- a deterministic weight source

struct Rng {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    double next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return ((double) (s >> 11)) / 9007199254740992.0 - 0.5;   // (-0.5, 0.5)
    }
};

// ---------------------------------------------------------------- the synthetic tower

struct Synth {
    Geo geo;
    Weights w;
    // the matrices' storage: outer vectors only grow, the inner ones' buffers never move, so a Mat's data pointer
    // stays valid for the Synth's whole life (a std::vector<float> pool resized underneath a Mat would not)
    std::vector<std::vector<float>> store;
    std::vector<std::vector<uint16_t>> store16;

    void mat(Mat& m, int64_t out_dim, int64_t in_dim, Rng& rng) {
        store.emplace_back(static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim));
        for (auto& x : store.back()) x = (float) rng.next();
        m.out = out_dim;
        m.in = in_dim;
        m.type = WType::F32;
        m.data = store.back().data();
    }
    static void vec(std::vector<float>& v, int64_t n, Rng& rng) {
        v.assign(static_cast<size_t>(n), 0.0f);
        for (auto& x : v) x = (float) rng.next();
    }
    /// One matrix's values to BF16 (the high 16 bits of the f32 - the published file's type), the Mat re-pointed at
    /// the BF16 copy.  Both the tower and the reference widen the same bits, so the comparison still holds.
    void to_bf16(Mat& m) {
        if (m.nil()) return;
        const float* f = static_cast<const float*>(m.data);
        store16.emplace_back(static_cast<size_t>(m.out) * static_cast<size_t>(m.in));
        for (size_t i = 0; i < store16.back().size(); ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, &f[i], 4);
            store16.back()[i] = static_cast<uint16_t>(bits >> 16);
        }
        m.data = store16.back().data();
        m.type = WType::BF16;
    }
    void to_bf16_all() {
        to_bf16(w.patch_conv);
        to_bf16(w.merger);
        to_bf16(w.adapter_in);
        to_bf16(w.adapter_out);
        for (auto& l : w.layers) {
            to_bf16(l.wq);
            to_bf16(l.wk);
            to_bf16(l.wv);
            to_bf16(l.wo);
            to_bf16(l.w1);
            to_bf16(l.w3);
            to_bf16(l.w2);
        }
    }

    void build(int n_layer, int n_embd, int n_head, int n_ff, int patch, int merge, int n_out, int max_side) {
        Rng rng;
        geo.n_layer = n_layer;
        geo.n_embd = n_embd;
        geo.n_head = n_head;
        geo.n_ff = n_ff;
        geo.patch = patch;
        geo.merge = merge;
        geo.n_out = n_out;
        geo.max_side = max_side;
        geo.d_head = n_embd / n_head;
        geo.n_channels = 3;

        mat(w.patch_conv, geo.n_embd, geo.patch_in(), rng);
        vec(w.ln_pre, geo.n_embd, rng);
        w.layers.resize(static_cast<size_t>(n_layer));
        for (int i = 0; i < n_layer; ++i) {
            Layer& l = w.layers[static_cast<size_t>(i)];
            vec(l.attn_norm, geo.n_embd, rng);
            vec(l.ffn_norm, geo.n_embd, rng);
            mat(l.wq, geo.n_embd, geo.n_embd, rng);
            mat(l.wk, geo.n_embd, geo.n_embd, rng);
            mat(l.wv, geo.n_embd, geo.n_embd, rng);
            mat(l.wo, geo.n_embd, geo.n_embd, rng);
            mat(l.w1, geo.n_ff, geo.n_embd, rng);
            mat(l.w3, geo.n_ff, geo.n_embd, rng);
            mat(l.w2, geo.n_embd, geo.n_ff, rng);
        }
        vec(w.pre_proj, geo.n_embd, rng);
        if (merge > 1) mat(w.merger, geo.n_embd, geo.n_embd * merge * merge, rng);
        mat(w.adapter_in, geo.n_out, geo.n_embd, rng);
        mat(w.adapter_out, geo.n_out, geo.n_out, rng);
    }
};

// ---------------------------------------------------------------- the independent reference

namespace ref {

static double dot(const float* a, const float* b, int64_t n) {
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) s += (double) a[i] * (double) b[i];
    return s;
}

static void mm(const Mat& m, const float* x, int64_t T, float* y, const float* bias) {
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t o = 0; o < m.out; ++o) {
            double s = 0.0;
            if (m.type == WType::BF16) {
                const uint16_t* wb = static_cast<const uint16_t*>(m.data) + static_cast<size_t>(o) * m.in;
                for (int64_t i = 0; i < m.in; ++i) {
                    const uint32_t bits = (uint32_t) wb[i] << 16;
                    float wv = 0.0f;
                    std::memcpy(&wv, &bits, 4);
                    s += (double) wv * (double) x[static_cast<size_t>(t) * m.in + i];
                }
            } else {
                const float* wr = static_cast<const float*>(m.data) + static_cast<size_t>(o) * m.in;
                s = dot(wr, x + static_cast<size_t>(t) * m.in, m.in);
            }
            float v = (float) s;
            if (bias) v += bias[o];
            y[static_cast<size_t>(t) * m.out + o] = v;
        }
    }
}

static void norm(const float* x, const float* wgt, float* y, int64_t n, float eps) {
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) s += (double) x[i] * (double) x[i];
    const float inv = 1.0f / std::sqrt((float) (s / (double) n) + eps);
    for (int64_t i = 0; i < n; ++i) y[i] = x[i] * inv * wgt[i];
}

/// The whole graph, written out again: patch pack, patch conv + pre-norm, the blocks (pre-norm, qkv, the 2-D
/// rotary, the full attention, the out projection and the residual, the FFN norm, SwiGLU and the residual), the
/// pre-projector norm, the merger, the adapter.
static void encode(const Weights& w, const Geo& g, const float* chw, int width, int height, std::vector<float>& out) {
    const int64_t ps = g.patch, merge = g.merge, D = g.n_embd, F = g.n_ff, H = g.n_head, hd = g.d_head;
    const int64_t ph = height / ps, pw = width / ps, N = ph * pw;
    const int64_t pin = 3 * ps * ps;

    std::vector<float> patches(static_cast<size_t>(N) * pin);
    for (int64_t pr = 0; pr < ph; ++pr) {
        for (int64_t pc = 0; pc < pw; ++pc) {
            float* dst = patches.data() + (pr * pw + pc) * pin;
            int64_t idx = 0;
            for (int64_t c = 0; c < 3; ++c) {
                for (int64_t ky = 0; ky < ps; ++ky) {
                    for (int64_t kx = 0; kx < ps; ++kx) {
                        dst[idx++] = chw[c * height * width + (pr * ps + ky) * width + pc * ps + kx];
                    }
                }
            }
        }
    }

    std::vector<float> x(static_cast<size_t>(N) * D), h(static_cast<size_t>(N) * D);
    mm(w.patch_conv, patches.data(), N, h.data(), nullptr);
    for (int64_t r = 0; r < N; ++r) norm(h.data() + r * D, w.ln_pre.data(), x.data() + r * D, D, g.eps);

    std::vector<double> freqs(static_cast<size_t>(hd / 2));
    for (int64_t j = 0; j < hd / 2; ++j) {
        freqs[static_cast<size_t>(j)] = 1.0 / std::pow((double) g.rope_theta, (double) (2 * j) / (double) hd);
    }
    std::vector<float> q(static_cast<size_t>(N) * D), k(static_cast<size_t>(N) * D);
    std::vector<float> v(static_cast<size_t>(N) * D), attn(static_cast<size_t>(N) * D);
    std::vector<float> proj(static_cast<size_t>(N) * D);
    std::vector<float> gate(static_cast<size_t>(N) * F), up(static_cast<size_t>(N) * F);
    const float scale = 1.0f / std::sqrt((float) hd);

    for (int il = 0; il < g.n_layer; ++il) {
        const Layer& l = w.layers[static_cast<size_t>(il)];
        for (int64_t r = 0; r < N; ++r) norm(x.data() + r * D, l.attn_norm.data(), h.data() + r * D, D, g.eps);
        mm(l.wq, h.data(), N, q.data(), nullptr);
        mm(l.wk, h.data(), N, k.data(), nullptr);
        mm(l.wv, h.data(), N, v.data(), nullptr);
        for (int64_t p = 0; p < N; ++p) {
            const int64_t pr = p / pw, pc = p % pw;
            for (int64_t hi = 0; hi < H; ++hi) {
                float* qv = q.data() + p * D + hi * hd;
                float* kv = k.data() + p * D + hi * hd;
                for (int64_t j = 0; j < hd / 4; ++j) {
                    const double ah = (double) pr * freqs[static_cast<size_t>(2 * j)];
                    const float c0 = (float) std::cos(ah), s0 = (float) std::sin(ah);
                    const float a0 = qv[2 * j], b0 = qv[2 * j + 1];
                    qv[2 * j] = a0 * c0 - b0 * s0;
                    qv[2 * j + 1] = a0 * s0 + b0 * c0;
                    const float a1 = kv[2 * j], b1 = kv[2 * j + 1];
                    kv[2 * j] = a1 * c0 - b1 * s0;
                    kv[2 * j + 1] = a1 * s0 + b1 * c0;
                }
                for (int64_t j = 0; j < hd / 4; ++j) {
                    const double aw = (double) pc * freqs[static_cast<size_t>(2 * j + 1)];
                    const float c1 = (float) std::cos(aw), s1 = (float) std::sin(aw);
                    const float a0 = qv[2 * (hd / 4 + j)], b0 = qv[2 * (hd / 4 + j) + 1];
                    qv[2 * (hd / 4 + j)] = a0 * c1 - b0 * s1;
                    qv[2 * (hd / 4 + j) + 1] = a0 * s1 + b0 * c1;
                    const float a1 = kv[2 * (hd / 4 + j)], b1 = kv[2 * (hd / 4 + j) + 1];
                    kv[2 * (hd / 4 + j)] = a1 * c1 - b1 * s1;
                    kv[2 * (hd / 4 + j) + 1] = a1 * s1 + b1 * c1;
                }
            }
        }
        for (int64_t hi = 0; hi < H; ++hi) {
            for (int64_t qi = 0; qi < N; ++qi) {
                const float* qv = q.data() + qi * D + hi * hd;
                float mx = -INFINITY;
                std::vector<float> sc(static_cast<size_t>(N));
                for (int64_t ki = 0; ki < N; ++ki) {
                    float d = 0.0f;
                    for (int64_t i = 0; i < hd; ++i) d += qv[i] * k.data()[static_cast<size_t>(ki) * D + hi * hd + i];
                    sc[static_cast<size_t>(ki)] = d * scale;
                    if (sc[static_cast<size_t>(ki)] > mx) mx = sc[static_cast<size_t>(ki)];
                }
                double sum = 0.0;
                for (int64_t ki = 0; ki < N; ++ki) {
                    const float e = std::exp(sc[static_cast<size_t>(ki)] - mx);
                    sc[static_cast<size_t>(ki)] = e;
                    sum += (double) e;
                }
                const float inv = sum > 0.0 ? (float) (1.0 / sum) : 0.0f;
                float* ov = attn.data() + qi * D + hi * hd;
                for (int64_t i = 0; i < hd; ++i) ov[i] = 0.0f;
                for (int64_t ki = 0; ki < N; ++ki) {
                    const float p = sc[static_cast<size_t>(ki)] * inv;
                    for (int64_t i = 0; i < hd; ++i)
                        ov[i] += p * v.data()[static_cast<size_t>(ki) * D + hi * hd + i];
                }
            }
        }
        mm(l.wo, attn.data(), N, proj.data(), nullptr);
        for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

        for (int64_t r = 0; r < N; ++r) norm(x.data() + r * D, l.ffn_norm.data(), h.data() + r * D, D, g.eps);
        mm(l.w1, h.data(), N, gate.data(), nullptr);
        mm(l.w3, h.data(), N, up.data(), nullptr);
        for (size_t i = 0; i < gate.size(); ++i) gate[i] = silu(gate[i]) * up[i];
        mm(l.w2, gate.data(), N, proj.data(), nullptr);
        for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];
    }

    if (!w.pre_proj.empty()) {
        std::vector<float> nrm(static_cast<size_t>(N) * D);
        for (int64_t r = 0; r < N; ++r) norm(x.data() + r * D, w.pre_proj.data(), nrm.data() + r * D, D, g.eps);
        x.swap(nrm);
    }

    const int64_t nx = pw / merge, ny = ph / merge, Nm = nx * ny;
    const float* ain = x.data();
    std::vector<float> merged, feat;
    if (merge > 1 && !w.merger.nil()) {
        merged.assign(static_cast<size_t>(Nm) * D * merge * merge, 0.0f);
        for (int64_t mi = 0; mi < Nm; ++mi) {
            const int64_t rm = mi / nx, cm = mi % nx;
            for (int64_t dd = 0; dd < D; ++dd) {
                for (int64_t dr = 0; dr < merge; ++dr) {
                    for (int64_t dc = 0; dc < merge; ++dc) {
                        const int64_t p = (rm * merge + dr) * pw + (cm * merge + dc);
                        merged[static_cast<size_t>(mi * D * merge * merge + dd * merge * merge + dr * merge + dc)] =
                            x[static_cast<size_t>(p * D + dd)];
                    }
                }
            }
        }
        feat.assign(static_cast<size_t>(Nm) * D, 0.0f);
        mm(w.merger, merged.data(), Nm, feat.data(), nullptr);
        ain = feat.data();
    }

    std::vector<float> mid(static_cast<size_t>(Nm) * g.n_out);
    mm(w.adapter_in, ain, Nm, mid.data(), w.adapter_b_in.empty() ? nullptr : w.adapter_b_in.data());
    for (auto& m : mid) m = gelu_sel(m, g.gelu_tanh);
    out.assign(static_cast<size_t>(Nm) * g.n_out, 0.0f);
    mm(w.adapter_out, mid.data(), Nm, out.data(), w.adapter_b_out.empty() ? nullptr : w.adapter_b_out.data());
}

}  // namespace ref

// ---------------------------------------------------------------- the checks

static void check_geometry() {
    Geo g;
    CHECK(g.n_layer == 30 && g.n_embd == 2048 && g.n_ff == 6144 && g.n_head == 16, "the published defaults");
    CHECK(g.patch == 14 && g.merge == 2 && g.factor() == 28, "patch 14, merge 2, factor 28");
    CHECK(g.max_side == 1540, "the image processor's cap");
    CHECK(g.n_out == 3072 && g.d_head == 128, "the projection and the head");
    CHECK(g.valid(), "the defaults are a geometry the tower runs");
    CHECK(g.patch_in() == 3 * 14 * 14, "the patch input's width");
    // a picture's rows: the merged grid's cells (no newline row, unlike the Hy4 / Qwen towers'), 0 for sides the
    // tower does not read (not a multiple of the factor, or past the cap - the caller resizes first)
    CHECK(g.rows(1540, 1540) == 55 * 55, "the cap itself is a multiple of 28: 55 x 55 blocks");
    CHECK(g.rows(28, 28) == 1, "one block");
    CHECK(g.rows(56, 28) == 2, "two blocks across");
    CHECK(g.rows(0, 28) == 0 && g.rows(28, -1) == 0, "no picture");
    CHECK(g.rows(1568, 28) == 0, "past the cap");
    CHECK(g.rows(27, 28) == 0, "not a multiple of the factor");
    // the refusals
    Geo bad = g;
    bad.n_head = 5;
    CHECK(!bad.valid(), "a head count that does not divide the hidden size");
    bad = g;
    bad.patch = 0;
    CHECK(!bad.valid(), "no patch");
    bad = g;
    bad.max_side = 10;
    CHECK(!bad.valid(), "a cap under one block");
    bad = g;
    bad.d_head = 126;
    CHECK(!bad.valid(), "a d_head that is not n_embd / n_head");
    bad = g;
    bad.n_head = 0;
    CHECK(!bad.valid(), "no heads (and no division by zero on the way there)");
}

static void check_round_half_even() {
    CHECK(round_half_even(0.0) == 0, "zero");
    CHECK(round_half_even(2.5) == 2, "a tie goes to even");
    CHECK(round_half_even(3.5) == 4, "a tie goes to even");
    CHECK(round_half_even(-2.5) == -2, "a negative tie goes to even");
    CHECK(round_half_even(2.4) == 2 && round_half_even(2.6) == 3, "not a tie");
}

static void check_target_size() {
    int32_t w = 0, h = 0;
    // under the cap and already a multiple of the factor: untouched
    target_size(56, 28, 28, 1540, w, h);
    CHECK(w == 56 && h == 28, "already a multiple, under the cap: got %d x %d", w, h);
    // under the cap, not a multiple: each side ceiled to a multiple of the factor
    target_size(50, 30, 28, 1540, w, h);
    CHECK(w == 56 && h == 56, "ceiled up to the factor: got %d x %d", w, h);
    // a one-pixel picture: ceiled up to one block
    target_size(1, 1, 28, 1540, w, h);
    CHECK(w == 28 && h == 28, "one pixel becomes one block: got %d x %d", w, h);
    // over the cap: the long side capped, the aspect kept, then both ceiled (3000 x 1500 -> 1540 x 770 -> 1540 x 784)
    target_size(3000, 1500, 28, 1540, w, h);
    CHECK(w == 1540 && h == 784, "the cap holds and the aspect is kept: got %d x %d", w, h);
    // a square over the cap stays square
    target_size(2000, 2000, 28, 1540, w, h);
    CHECK(w == 1540 && h == 1540, "a square stays a square: got %d x %d", w, h);
    // a cap that is not a multiple of the factor: the ceil'd side lands on the largest multiple the cap admits
    // (2000 x 100 -> capped 1550 x 78 -> ceils would pass the cap -> 1540 x 84, sides encode_chw accepts)
    target_size(2000, 100, 28, 1550, w, h);
    CHECK(w == 1540 && h == 84, "an inexact cap clamps to its largest multiple: got %d x %d", w, h);
    target_size(1545, 10, 28, 1550, w, h);
    CHECK(w == 1540 && h == 28, "an under-cap side still clamps: got %d x %d", w, h);
    // the tower cannot read
    target_size(0, 10, 28, 1540, w, h);
    CHECK(w == 0 && h == 0, "no picture");
    target_size(10, 10, 28, 10, w, h);
    CHECK(w == 0 && h == 0, "a cap under one block");
    target_size(10, 10, 0, 1540, w, h);
    CHECK(w == 0 && h == 0, "no factor");
}

static void check_area_resize() {
    // a 4 x 4 -> 2 x 2 downsample is the exact box average of each 2 x 2 block
    std::vector<uint8_t> src(4 * 4 * 3);
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            const int i = (y * 4 + x) * 3;
            src[i + 0] = (uint8_t) (x * 16);
            src[i + 1] = (uint8_t) (y * 16);
            src[i + 2] = (uint8_t) ((x + y) * 8);
        }
    }
    std::vector<float> out;
    resize_area_f32(src.data(), 4, 4, 2, 2, out);
    CHECK(out.size() == 2 * 2 * 3, "the output's size");
    bool box_ok = out.size() == 2 * 2 * 3;
    for (int by = 0; by < 2 && box_ok; ++by) {
        for (int bx = 0; bx < 2 && box_ok; ++bx) {
            double r = 0, g = 0, b = 0;
            for (int y = by * 2; y < by * 2 + 2; ++y) {
                for (int x = bx * 2; x < bx * 2 + 2; ++x) {
                    const int i = (y * 4 + x) * 3;
                    r += src[i + 0];
                    g += src[i + 1];
                    b += src[i + 2];
                }
            }
            const int o = (by * 2 + bx) * 3;
            box_ok = std::fabs(out[o + 0] - r / 4.0) < 1e-4 && std::fabs(out[o + 1] - g / 4.0) < 1e-4 &&
                     std::fabs(out[o + 2] - b / 4.0) < 1e-4;
        }
    }
    CHECK(box_ok, "a 2 x 2 downsample is the box average");
    // an identity is a straight widen
    resize_area_f32(src.data(), 4, 4, 4, 4, out);
    bool id_ok = out.size() == src.size();
    for (size_t i = 0; id_ok && i < out.size(); ++i) id_ok = out[i] == (float) src[i];
    CHECK(id_ok, "an identity resize is the widen");
    // the INTER_AREA zoom-in rule at exactly 2x: every source pixel duplicated into its 2 x 2 block
    std::vector<uint8_t> small_pic(2 * 2 * 3);
    for (size_t i = 0; i < small_pic.size(); ++i) small_pic[i] = (uint8_t) (i * 7);
    resize_area_f32(small_pic.data(), 2, 2, 4, 4, out);
    bool up_ok = out.size() == 4 * 4 * 3;
    for (int dy = 0; dy < 4 && up_ok; ++dy) {
        for (int dx = 0; dx < 4 && up_ok; ++dx) {
            for (int c = 0; c < 3; ++c) {
                const float want = (float) small_pic[((dy / 2) * 2 + (dx / 2)) * 3 + c];
                up_ok = out[static_cast<size_t>((dy * 4 + dx) * 3 + c)] == want;
            }
        }
    }
    CHECK(up_ok, "a 2x zoom duplicates each pixel into its block");
    // the taps' weights sum to one on both paths
    bool wsum = true;
    for (int sn : {2, 3, 4, 8, 16}) {
        for (int dn : {1, 2, 3, 5, 8}) {
            const AreaAxis ax = build_area_axis(sn, dn);
            for (int d = 0; d < dn; ++d) {
                double s = 0.0;
                for (size_t t = ax.off[static_cast<size_t>(d)];
                     t < static_cast<size_t>(ax.off[static_cast<size_t>(d) + 1]); ++t) {
                    s += ax.taps[t].second;
                }
                wsum = wsum && std::fabs(s - 1.0) < 1e-4;
            }
        }
    }
    CHECK(wsum, "every destination pixel's taps sum to one");
}

static void check_pack_and_unfold() {
    // the patch pack: (channel, kernel row, kernel column), the patch matrix row-major over (patch row, patch column)
    const int64_t w = 4, h = 4, ps = 2;
    std::vector<float> chw(3 * h * w);
    for (size_t i = 0; i < chw.size(); ++i) chw[i] = (float) i;
    std::vector<float> patches(4 * 3 * ps * ps);
    pack_patches(chw.data(), w, h, ps, patches.data());
    bool ok = true;
    for (int64_t pr = 0; pr < 2; ++pr) {
        for (int64_t pc = 0; pc < 2; ++pc) {
            int64_t idx = 0;
            for (int64_t c = 0; c < 3; ++c) {
                for (int64_t ky = 0; ky < ps; ++ky) {
                    for (int64_t kx = 0; kx < ps; ++kx) {
                        const float want = chw[c * h * w + (pr * ps + ky) * w + pc * ps + kx];
                        const float got = patches[(pr * 2 + pc) * 3 * ps * ps + idx++];
                        ok = ok && got == want;
                    }
                }
            }
        }
    }
    CHECK(ok, "the patch pack's order is (channel, kernel row, kernel column)");

    // the merger's unfold: channel-major (d, dr, dc) over the 2 x 2 block
    const int64_t D = 3, merge = 2, ph = 4, pw = 4;
    std::vector<float> x(static_cast<size_t>(ph * pw) * D);
    for (size_t i = 0; i < x.size(); ++i) x[i] = (float) i;
    std::vector<float> merged(static_cast<size_t>(2 * 2) * D * merge * merge);
    merge_unfold(x.data(), ph, pw, D, merge, merged.data());
    bool mok = true;
    for (int64_t mi = 0; mi < 4; ++mi) {
        const int64_t rm = mi / 2, cm = mi % 2;
        for (int64_t dd = 0; dd < D; ++dd) {
            for (int64_t dr = 0; dr < merge; ++dr) {
                for (int64_t dc = 0; dc < merge; ++dc) {
                    const int64_t p = (rm * merge + dr) * pw + (cm * merge + dc);
                    const float want = x[static_cast<size_t>(p * D + dd)];
                    const float got = merged[static_cast<size_t>(mi * D * 4 + dd * 4 + dr * 2 + dc)];
                    mok = mok && got == want;
                }
            }
        }
    }
    CHECK(mok, "the merger's unfold is channel-major over the block");
    // merge == 1 is the identity
    std::vector<float> ident(static_cast<size_t>(4 * 4) * D);
    merge_unfold(x.data(), ph, pw, D, 1, ident.data());
    CHECK(ident == x, "merge 1 unfolds to the identity");
}

static void check_rope() {
    const int64_t hd = 8;
    std::vector<double> freqs;
    rope2d_freqs(10000.0f, hd, freqs);
    CHECK(freqs.size() == 4, "hd / 2 frequencies");
    bool fok = true;
    for (int64_t j = 0; j < 4; ++j) {
        const double want = 1.0 / std::pow(10000.0, (double) (2 * j) / (double) hd);
        fok = fok && std::fabs(freqs[static_cast<size_t>(j)] - want) < 1e-12;
    }
    CHECK(fok, "freqs[j] = theta^(-2j / hd)");

    std::vector<float> cs, sn;
    rope2d_table(2, 3, hd, freqs, cs, sn);
    CHECK(cs.size() == 6 * 4 && sn.size() == 6 * 4, "the table's size");
    // patch (0, 0): every angle is zero, so the rotation is the identity
    bool ident = true;
    for (int64_t j = 0; j < 4; ++j) ident = ident && cs[j] == 1.0f && sn[j] == 0.0f;
    CHECK(ident, "the first patch is not rotated");
    // the row half uses the row's angle, the column half the column's
    bool split_ok = true;
    for (int64_t pr = 0; pr < 2; ++pr) {
        for (int64_t pc = 0; pc < 3; ++pc) {
            const int64_t p = pr * 3 + pc;
            for (int64_t j = 0; j < 2; ++j) {
                const double ah = (double) pr * freqs[static_cast<size_t>(2 * j)];
                const double aw = (double) pc * freqs[static_cast<size_t>(2 * j + 1)];
                split_ok = split_ok && std::fabs(cs[p * 4 + j] - (float) std::cos(ah)) < 1e-6 &&
                           std::fabs(sn[p * 4 + j] - (float) std::sin(ah)) < 1e-6 &&
                           std::fabs(cs[p * 4 + 2 + j] - (float) std::cos(aw)) < 1e-6 &&
                           std::fabs(sn[p * 4 + 2 + j] - (float) std::sin(aw)) < 1e-6;
            }
        }
    }
    CHECK(split_ok, "the first hd / 4 pairs take the row, the second the column");

    // apply: a unit vector stays a unit vector, and the rotation is by the table's angle
    std::vector<float> vec(static_cast<size_t>(hd), 0.0f);
    vec[0] = 1.0f;
    apply_rope2d(vec.data(), cs.data(), sn.data(), 1, hd);
    CHECK(std::fabs(vec[0] - cs[0]) < 1e-6 && std::fabs(vec[1] - sn[0]) < 1e-6, "the first pair rotates");
    CHECK(std::fabs(vec[0] * vec[0] + vec[1] * vec[1] - 1.0f) < 1e-5, "the rotation keeps the length");
    // every head's pairs rotate by the same table (the table is per-head-identical)
    std::vector<float> two(static_cast<size_t>(2) * static_cast<size_t>(hd), 1.0f);
    apply_rope2d(two.data(), cs.data(), sn.data(), 2, hd);
    bool heads_same = true;
    for (int64_t j = 0; j < hd / 2; ++j) {
        heads_same = heads_same && two[j] == two[hd + j] && two[j + 1] == two[hd + j + 1];
    }
    CHECK(heads_same, "every head rotates by the same table");
}

static void check_element_ops() {
    CHECK(std::fabs(silu(0.0f)) < 1e-7, "silu(0)");
    CHECK(std::fabs(silu(1.0f) - 1.0f / (1.0f + std::exp(-1.0f))) < 1e-6, "silu(1)");
    CHECK(std::fabs(silu(-20.0f)) < 1e-6, "silu of a very negative number does not overflow");
    CHECK(std::isfinite(silu(-1000.0f)), "silu(-1000) is finite");
    CHECK(std::fabs(gelu_tanh(0.0f)) < 1e-7, "gelu_tanh(0)");
    CHECK(std::fabs(gelu_tanh(1.0f) - 0.841192f) < 1e-4, "gelu_tanh(1)");
    CHECK(std::fabs(gelu_exact(1.0f) - 0.8413447f) < 1e-5, "gelu_exact(1)");
    CHECK(gelu_sel(0.5f, true) == gelu_tanh(0.5f) && gelu_sel(0.5f, false) == gelu_exact(0.5f), "the selection");
    // the rms norm against a naive f64
    std::vector<float> x(64), wgt(64), y(64);
    Rng rng;
    for (auto& v : x) v = (float) rng.next() * 3.0f;
    for (auto& v : wgt) v = (float) rng.next() * 2.0f + 1.0f;
    rms_norm_row(x.data(), wgt.data(), y.data(), 64, 1e-5f);
    double s = 0.0;
    for (int i = 0; i < 64; ++i) s += (double) x[i] * (double) x[i];
    const float inv = 1.0f / std::sqrt((float) (s / 64.0) + 1e-5f);
    bool nok = true;
    for (int i = 0; i < 64; ++i) nok = nok && std::fabs(y[i] - x[i] * inv * wgt[i]) < 1e-6f;
    CHECK(nok, "the rms norm is the f64 sum of squares, one f32 reciprocal");
    // and a row of zeros does not divide by zero
    std::vector<float> z(8, 0.0f), zw(8, 1.0f), zy(8, 1.0f);
    rms_norm_row(z.data(), zw.data(), zy.data(), 8, 1e-5f);
    bool zok = true;
    for (int i = 0; i < 8; ++i) zok = zok && zy[i] == 0.0f;
    CHECK(zok, "a zero row stays zero");
    // a null weight is a norm without weights
    std::vector<float> y2(64);
    rms_norm_row(x.data(), nullptr, y2.data(), 64, 1e-5f);
    bool nw = true;
    for (int i = 0; i < 64; ++i) nw = nw && std::fabs(y2[i] - x[i] * inv) < 1e-6f;
    CHECK(nw, "a null weight skips the scaling");
    // dim <= 0 is a no-op
    rms_norm_row(x.data(), wgt.data(), y.data(), 0, 1e-5f);
    CHECK(true, "dim 0 does not crash");
}

static void check_img1() {
    // the blob serve/img1.py writes: magic, count, then per picture start / width / height / RGB888
    std::vector<uint8_t> blob;
    auto put32 = [&](int32_t v) {
        for (int i = 0; i < 4; ++i) blob.push_back((uint8_t) ((uint32_t) v >> (8 * i)));
    };
    auto put64 = [&](int64_t v) {
        for (int i = 0; i < 8; ++i) blob.push_back((uint8_t) ((uint64_t) v >> (8 * i)));
    };
    put32(0x31474d49);
    put32(2);
    put64(7);
    put32(2);
    put32(3);
    for (int i = 0; i < 2 * 3 * 3; ++i) blob.push_back((uint8_t) (i + 1));
    put64(-1);
    put32(1);
    put32(1);
    blob.push_back(9);
    blob.push_back(8);
    blob.push_back(7);

    const std::vector<Img1Picture> pics = img1_read(blob.data(), blob.size());
    CHECK(pics.size() == 2, "two pictures");
    CHECK(pics[0].head.start == 7 && pics[0].head.width == 2 && pics[0].head.height == 3, "the first record");
    CHECK(pics[1].head.start == -1 && pics[1].head.width == 1 && pics[1].head.height == 1, "the second record");
    CHECK(pics[0].rgb.size() == 18 && pics[0].rgb[0] == 1 && pics[0].rgb[17] == 18, "the first picture's pixels");
    CHECK(pics[1].rgb.size() == 3 && pics[1].rgb[0] == 9 && pics[1].rgb[2] == 7, "the second picture's pixels");
    const std::vector<Img1Header> heads = img1_read_headers(blob.data(), blob.size());
    CHECK(heads.size() == 2 && heads[0].start == 7, "the headers alone");

    auto rejects = [&](const std::vector<uint8_t>& bad, const char* what) {
        bool threw = false;
        try {
            img1_read(bad.data(), bad.size());
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw, what);
    };
    rejects(std::vector<uint8_t>(4, 0), "a short file");
    {
        std::vector<uint8_t> bad = blob;
        bad[0] = 'X';
        rejects(bad, "a bad magic");
    }
    {
        std::vector<uint8_t> bad = blob;
        bad[4] = 0;
        bad[5] = 0;
        bad[6] = 0;
        bad[7] = 0;
        rejects(bad, "a zero count");
    }
    {
        std::vector<uint8_t> bad = blob;
        bad.resize(blob.size() - 1);
        rejects(bad, "truncated pixels");
    }
    {
        std::vector<uint8_t> bad = blob;
        bad.push_back(0);
        rejects(bad, "trailing bytes");
    }
    {
        std::vector<uint8_t> bad;
        put32(0x31474d49);
        put32(1);
        put64(0);
        put32(0);
        put32(4);
        rejects(bad, "a zero side");
    }
    CHECK(kImg1Magic == 0x31474d49, "the magic is IMG1 read little-endian");
    CHECK(kMaxCount == 4096 && kMaxSide == 8192 && kMaxPixels == 4194304, "the limits match serve/img1.py");
}

static void check_load_refusals() {
    Synth s;
    s.build(2, 16, 4, 32, 2, 2, 8, 64);
    Tower t(s.geo);
    std::string err;
    Weights w = s.w;
    w.layers.pop_back();
    CHECK(!t.load(w, err), "the layer count disagrees: %s", err.c_str());
    CHECK(err.find("layers") != std::string::npos, "the refusal names the layer count");
    w = s.w;
    w.merger = Mat{};
    CHECK(!t.load(w, err), "the merger is missing: %s", err.c_str());
    w = s.w;
    w.adapter_in.out = 7;
    CHECK(!t.load(w, err), "the adapter's shape disagrees: %s", err.c_str());
    w = s.w;
    w.patch_conv = Mat{};
    CHECK(!t.load(w, err), "there is no patch convolution: %s", err.c_str());
    w = s.w;
    w.ln_pre.assign(3, 0.0f);
    CHECK(!t.load(w, err), "ln_pre is the wrong size: %s", err.c_str());
    w = s.w;
    w.pre_proj.clear();
    CHECK(!t.load(w, err), "the pre-mm-projector norm is missing: %s", err.c_str());
    w = s.w;
    w.layers[0].wq.out = 15;
    CHECK(!t.load(w, err), "a block projection's shape disagrees: %s", err.c_str());
    Geo bad = s.geo;
    bad.n_head = 0;
    Tower tb(bad);
    CHECK(!tb.load(s.w, err), "the geometry is not one the tower runs: %s", err.c_str());
    CHECK(t.load(s.w, err), "the good weights load: %s", err.c_str());
    CHECK(t.loaded(), "loaded");
    Tower tu(s.geo);
    Answer a;
    std::vector<float> chw(3 * 8 * 8, 0.0f);
    CHECK(!tu.encode_chw(chw.data(), 8, 8, a, err), "an encode before the load refuses: %s", err.c_str());
}

static void check_handoff() {
    // the N1.1 seam: TowerVision over a loaded Tower answers the Model's encode / encode_all / rows_of
    Synth s;
    s.build(1, 16, 4, 32, 2, 2, 8, 64);
    Tower tower(s.geo);
    std::string err;
    CHECK(tower.load(s.w, err), "handoff: load: %s", err.c_str());
    TowerVision vision(tower);
    CHECK(&vision.geo() == &tower.geo(), "handoff: geo() is the tower's");
    CHECK(vision.rows_of(8, 8) == 4, "handoff: rows_of(8, 8) is the merged grid's cells");

    std::vector<uint8_t> rgb(8 * 8 * 3, 200);
    ModelPicture pic;
    pic.start = 5;
    pic.width = 8;
    pic.height = 8;
    pic.rgb = rgb.data();
    ModelAnswer a;
    CHECK(vision.encode(pic, a, err), "handoff: encode: %s", err.c_str());
    CHECK(a.start == 5, "handoff: the picture's start travels with it");
    CHECK(a.rows == 4 && a.embd.size() == 4 * 8, "handoff: the rows and their size");
    CHECK(a.nx == 2 && a.ny == 2 && a.width == 8 && a.height == 8, "handoff: the grid and the sides");

    // a picture with no pixels is refused, not a crash
    ModelPicture nop;
    nop.width = 8;
    nop.height = 8;
    ModelAnswer a2;
    CHECK(!vision.encode(nop, a2, err), "handoff: no pixels refuses");

    // encode_all walks the blob's pictures in order
    std::vector<ModelPicture> pics(2, pic);
    std::vector<ModelAnswer> outs;
    CHECK(vision.encode_all(pics, outs, err), "handoff: encode_all: %s", err.c_str());
    CHECK(outs.size() == 2 && outs[0].rows == 4 && outs[1].rows == 4, "handoff: encode_all answers each picture");
    // and a blob with one bad picture fails the whole walk
    pics[1].rgb = nullptr;
    CHECK(!vision.encode_all(pics, outs, err), "handoff: encode_all refuses a picture with no pixels");
}

// ---------------------------------------------------------------- the mmproj reader (mmproj.hpp), against a synthetic CLIP file

namespace {

// A minimal GGUF v3 writer - metadata KV + tensor directory + 32-byte-aligned tensor data - in the shape maya's
// reader parses (the MoE parity test's write_gguf shape, plus metadata).  Every value is written raw, little-
// endian, exactly as the reader's cursor reads it; the KV type ids are maya's MetaType's (U32 4, F32 6, BOOL 7,
// STRING 8, ARRAY 9).
struct MmTensor {
    std::string name;
    std::vector<uint64_t> shape;   // GGUF order: dim 0 varies fastest
    uint32_t type;                 // 0 = F32, 30 = BF16, 8 = Q8_0 (a refusal)
    std::vector<uint8_t> bytes;
};

class MmWriter {
    std::vector<uint8_t> kv;
    size_t n_kv = 0;
    std::vector<MmTensor> ts;

    static void app(std::vector<uint8_t>& b, const void* p, size_t n) {
        const uint8_t* q = static_cast<const uint8_t*>(p);
        b.insert(b.end(), q, q + n);
    }
    void key(const std::string& k) {
        const uint64_t n = k.size();
        app(kv, &n, 8);
        app(kv, k.data(), k.size());
    }
    void u32(uint32_t v) { app(kv, &v, 4); }
    void u8(uint8_t v) { app(kv, &v, 1); }
    void f32(float v) { app(kv, &v, 4); }

public:
    void kv_u32(const std::string& k, uint32_t v) { key(k); u32(4); u32(v); ++n_kv; }
    void kv_f32(const std::string& k, float v) { key(k); u32(6); f32(v); ++n_kv; }
    void kv_bool(const std::string& k, bool v) { key(k); u32(7); u8(v ? 1 : 0); ++n_kv; }
    void kv_str(const std::string& k, const std::string& v) {
        key(k);
        u32(8);
        const uint64_t n = v.size();
        app(kv, &n, 8);
        app(kv, v.data(), v.size());
        ++n_kv;
    }
    void kv_f32_array(const std::string& k, const std::vector<float>& v) {
        key(k);
        u32(9);
        u32(6);
        const uint64_t n = v.size();
        app(kv, &n, 8);
        for (float x : v) f32(x);
        ++n_kv;
    }
    void tensor(const std::string& name, std::vector<uint64_t> shape, uint32_t type, std::vector<uint8_t> bytes) {
        ts.push_back(MmTensor{std::move(name), std::move(shape), type, std::move(bytes)});
    }
    std::string write(const std::string& path) {
        std::vector<uint8_t> b;
        const uint32_t magic = 0x46554747u;
        const uint32_t version = 3;
        const uint64_t nt = ts.size();
        app(b, &magic, 4);
        app(b, &version, 4);
        app(b, &nt, 8);
        app(b, &n_kv, 8);
        app(b, kv.data(), kv.size());
        uint64_t off = 0;
        for (const MmTensor& t : ts) {
            const uint64_t nl = t.name.size();
            const uint32_t nd = static_cast<uint32_t>(t.shape.size());
            app(b, &nl, 8);
            app(b, t.name.data(), t.name.size());
            app(b, &nd, 4);
            for (uint64_t d : t.shape) app(b, &d, 8);
            app(b, &t.type, 4);
            app(b, &off, 8);
            off += (t.bytes.size() + 31) / 32 * 32;
        }
        b.resize((b.size() + 31) / 32 * 32, 0);
        for (const MmTensor& t : ts) {
            app(b, t.bytes.data(), t.bytes.size());
            b.resize((b.size() + 31) / 32 * 32, 0);
        }
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) throw std::runtime_error("cannot write " + path);
        std::fwrite(b.data(), 1, b.size(), f);
        std::fclose(f);
        return path;
    }
};

inline std::vector<uint8_t> mm_f32(const std::vector<float>& v) {
    std::vector<uint8_t> b(v.size() * 4);
    if (!v.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
}

/// BF16 as the file stores it: the f32's high 16 bits.
inline std::vector<uint8_t> mm_bf16(const std::vector<float>& v) {
    std::vector<uint8_t> b(v.size() * 2);
    for (size_t i = 0; i < v.size(); ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v[i], 4);
        const uint16_t hi = static_cast<uint16_t>(bits >> 16);
        std::memcpy(b.data() + 2 * i, &hi, 2);
    }
    return b;
}

/// The expectation's side of the BF16 check: the same high-16-bits definition, computed from the in-memory
/// original - so the check is the reader's addressing (offset, element, type), not the formula twice.
inline float mm_bf16_expect(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    bits = (bits >> 16) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

}  // namespace

static void check_mmproj() {
    const int n_layer = 2, n_embd = 16, n_ff = 32, n_head = 4, patch = 2, merge = 2, n_out = 8, max_side = 64;
    const int64_t patch_in = 3 * patch * patch;

    Rng rng;
    auto vals = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = (float) rng.next();
        return v;
    };

    // the file's contents, all deterministic from the rng above
    const std::vector<float> patch_conv = vals(static_cast<size_t>(n_embd) * patch_in);   // written as BF16
    const std::vector<float> ln_pre = vals(n_embd);
    std::vector<std::vector<float>> an(static_cast<size_t>(n_layer)), fn(an.size());
    std::vector<std::vector<float>> wq(an.size()), wk(an.size()), wv(an.size()), wo(an.size());
    std::vector<std::vector<float>> w1(an.size()), w3(an.size()), w2(an.size());
    for (int i = 0; i < n_layer; ++i) {
        an[i] = vals(n_embd);
        fn[i] = vals(n_embd);
        wq[i] = vals(static_cast<size_t>(n_embd) * n_embd);
        wk[i] = wq[i];
        wv[i] = wq[i];
        wo[i] = wq[i];
        w1[i] = vals(static_cast<size_t>(n_ff) * n_embd);
        w3[i] = w1[i];
        w2[i] = vals(static_cast<size_t>(n_embd) * n_ff);
    }
    const std::vector<float> pre_proj = vals(n_embd);
    const std::vector<float> merger = vals(static_cast<size_t>(n_embd) * merge * merge * n_embd);
    const std::vector<float> ain = vals(static_cast<size_t>(n_out) * n_embd);
    const std::vector<float> aout = vals(static_cast<size_t>(n_out) * n_out);
    const std::vector<float> mean = {0.1f, 0.2f, 0.3f}, stdv = {0.4f, 0.5f, 0.6f};

    struct Opts {
        const char* arch = "clip";
        bool drop_patch_key = false;
        std::vector<uint64_t> pc_shape;
        uint32_t pc_type = 0;
        uint32_t wq_type = 0;
        bool adapter_bias = false;
        bool bias_missing = false;
        bool bias_short = false;
    };
    auto good_opts = [&]() {
        Opts o;
        o.pc_shape = {(uint64_t) patch_in, (uint64_t) n_embd};
        o.pc_type = 30;   // BF16: the published file's type, and the widening's exercise
        return o;
    };
    auto build = [&](const std::string& path, const Opts& o) {
        MmWriter w;
        w.kv_str("general.architecture", o.arch);
        w.kv_u32("clip.has_vision_encoder", 1);
        w.kv_u32("clip.vision.embedding_length", n_embd);
        w.kv_u32("clip.vision.feed_forward_length", n_ff);
        w.kv_u32("clip.vision.block_count", n_layer);
        w.kv_u32("clip.vision.attention.head_count", n_head);
        if (!o.drop_patch_key) w.kv_u32("clip.vision.patch_size", patch);
        w.kv_u32("nemochonk.vision_encoder.max_image_size", max_side);
        w.kv_u32("clip.vision.spatial_merge_size", merge);
        w.kv_u32("clip.vision.projection_dim", n_out);
        w.kv_u32("nemochonk.vision_encoder.num_channels", 3);
        w.kv_f32("clip.vision.rope.freq_base", 10000.0f);
        w.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
        w.kv_bool("nemochonk.vision_encoder.add_pre_mm_projector_layer_norm", true);
        w.kv_bool("nemochonk.vision_encoder.adapter_bias", o.adapter_bias);
        w.kv_bool("nemochonk.vision_encoder.projector_gelu_tanh_approximate", true);
        w.kv_f32_array("clip.vision.image_mean", mean);
        w.kv_f32_array("clip.vision.image_std", stdv);

        w.tensor("vision_encoder.patch_conv.weight", o.pc_shape, o.pc_type,
                 o.pc_type == 30 ? mm_bf16(patch_conv) : mm_f32(patch_conv));
        w.tensor("vision_encoder.ln_pre.weight", {(uint64_t) n_embd}, 0, mm_f32(ln_pre));
        for (int i = 0; i < n_layer; ++i) {
            const std::string p = "vision_encoder.transformer.layers." + std::to_string(i) + ".";
            w.tensor(p + "attention_norm.weight", {(uint64_t) n_embd}, 0, mm_f32(an[i]));
            w.tensor(p + "ffn_norm.weight", {(uint64_t) n_embd}, 0, mm_f32(fn[i]));
            w.tensor(p + "attention.wq.weight", {(uint64_t) n_embd, (uint64_t) n_embd}, o.wq_type, mm_f32(wq[i]));
            w.tensor(p + "attention.wk.weight", {(uint64_t) n_embd, (uint64_t) n_embd}, 0, mm_f32(wk[i]));
            w.tensor(p + "attention.wv.weight", {(uint64_t) n_embd, (uint64_t) n_embd}, 0, mm_f32(wv[i]));
            w.tensor(p + "attention.wo.weight", {(uint64_t) n_embd, (uint64_t) n_embd}, 0, mm_f32(wo[i]));
            w.tensor(p + "feed_forward.w1.weight", {(uint64_t) n_embd, (uint64_t) n_ff}, 0, mm_f32(w1[i]));
            w.tensor(p + "feed_forward.w3.weight", {(uint64_t) n_embd, (uint64_t) n_ff}, 0, mm_f32(w3[i]));
            w.tensor(p + "feed_forward.w2.weight", {(uint64_t) n_ff, (uint64_t) n_embd}, 0, mm_f32(w2[i]));
        }
        w.tensor("pre_mm_projector_norm.weight", {(uint64_t) n_embd}, 0, mm_f32(pre_proj));
        w.tensor("patch_merger.merging_layer.weight", {(uint64_t) (n_embd * merge * merge), (uint64_t) n_embd}, 0,
                 mm_f32(merger));
        w.tensor("vision_language_adapter.w_in.weight", {(uint64_t) n_embd, (uint64_t) n_out}, 0, mm_f32(ain));
        w.tensor("vision_language_adapter.w_out.weight", {(uint64_t) n_out, (uint64_t) n_out}, 0, mm_f32(aout));
        if (o.adapter_bias && !o.bias_missing) {
            const size_t bn = o.bias_short ? 3 : static_cast<size_t>(n_out);
            w.tensor("vision_language_adapter.w_in.bias", {(uint64_t) bn}, 0,
                     mm_f32(std::vector<float>(bn, 0.125f)));
            w.tensor("vision_language_adapter.w_out.bias", {(uint64_t) n_out}, 0,
                     mm_f32(std::vector<float>(static_cast<size_t>(n_out), -0.125f)));
        }
        w.write(path);
    };

    // ---- the good file: geometry, weights, and the whole graph over them
    const std::string good = "nemochonk-mmproj-synth.gguf";
    build(good, good_opts());
    {
        Mmproj m = mmproj_open(good);   // throws on anything wrong with the file
        CHECK(m.geo.n_layer == n_layer && m.geo.n_embd == n_embd && m.geo.n_ff == n_ff && m.geo.n_head == n_head,
              "mmproj: the geometry's counts (%d %d %d %d)", m.geo.n_layer, m.geo.n_embd, m.geo.n_ff, m.geo.n_head);
        CHECK(m.geo.d_head == n_embd / n_head && m.geo.patch == patch && m.geo.merge == merge &&
                  m.geo.max_side == max_side && m.geo.n_out == n_out,
              "mmproj: the geometry's head, patch, merge, cap and projection");
        CHECK(m.geo.rope_theta == 10000.0f && m.geo.eps == 1e-5f && m.geo.pre_proj_norm && m.geo.gelu_tanh &&
                  !m.geo.adapter_bias,
              "mmproj: theta, eps and the three flags");
        bool mok = true;
        for (int i = 0; i < 3; ++i) mok = mok && m.geo.mean[i] == mean[i] && m.geo.stdv[i] == stdv[i];
        CHECK(mok, "mmproj: the mean / std arrays read exactly");
        CHECK(m.weights.patch_conv.type == WType::BF16 && m.weights.patch_conv.out == n_embd &&
                  m.weights.patch_conv.in == patch_in,
              "mmproj: the patch convolution is the file's BF16 [patch_in, n_embd]");
        bool bf_ok = true;
        const uint16_t* pc = static_cast<const uint16_t*>(m.weights.patch_conv.data);
        for (size_t i = 0; i < patch_conv.size(); i += 13) {
            const uint32_t bits = static_cast<uint32_t>(pc[i]) << 16;
            float got = 0.0f;
            std::memcpy(&got, &bits, 4);
            bf_ok = bf_ok && got == mm_bf16_expect(patch_conv[i]);
        }
        CHECK(bf_ok, "mmproj: the BF16 patch convolution widens to the bytes that went in");
        bool l_ok = m.weights.ln_pre.size() == static_cast<size_t>(n_embd);
        for (int i = 0; l_ok && i < n_embd; ++i) l_ok = m.weights.ln_pre[i] == ln_pre[i];
        CHECK(l_ok, "mmproj: ln_pre reads exactly");
        CHECK(m.weights.layers.size() == static_cast<size_t>(n_layer) &&
                  m.weights.layers[0].wq.type == WType::F32 && m.weights.layers[0].wq.out == n_embd &&
                  m.weights.layers[0].w1.in == n_embd && m.weights.layers[0].w1.out == n_ff &&
                  m.weights.layers[0].w2.in == n_ff && m.weights.layers[0].w2.out == n_embd,
              "mmproj: the layers' shapes and types");
        bool q_ok = true;
        const float* w0 = static_cast<const float*>(m.weights.layers[0].wq.data);
        for (size_t i = 0; i < wq[0].size(); i += 29) q_ok = q_ok && w0[i] == wq[0][i];
        CHECK(q_ok, "mmproj: the F32 projections read exactly");
        CHECK(m.weights.merger.out == n_embd && m.weights.merger.in == n_embd * merge * merge &&
                  m.weights.adapter_in.out == n_out && m.weights.adapter_in.in == n_embd &&
                  m.weights.adapter_out.out == n_out && m.weights.adapter_out.in == n_out &&
                  m.weights.pre_proj.size() == static_cast<size_t>(n_embd),
              "mmproj: the merger, the adapter and the pre-projector norm");

        // the whole graph over the file's weights, against the independent transcription
        Tower tower(m.geo);
        std::string err;
        CHECK(tower.load(m.weights, err), "mmproj: the file's weights load: %s", err.c_str());
        std::vector<float> chw(3 * 8 * 8);
        Rng r2;
        for (auto& x : chw) x = (float) r2.next();
        Answer a;
        CHECK(tower.encode_chw(chw.data(), 8, 8, a, err), "mmproj: encode over the file's weights: %s", err.c_str());
        std::vector<float> want;
        ref::encode(m.weights, m.geo, chw.data(), 8, 8, want);
        CHECK(a.embd.size() == want.size() && a.embd.size() == 4 * static_cast<size_t>(n_out),
              "mmproj: the rows' size");
        double worst = 0.0;
        for (size_t i = 0; i < want.size() && i < a.embd.size(); ++i) {
            const double d = std::fabs((double) want[i] - (double) a.embd[i]);
            worst = std::max(worst, d / (std::fabs((double) want[i]) + 1e-6));
        }
        CHECK(worst < 2e-5, "mmproj: the graph over the file's weights matches the transcription (worst %.3g)",
              worst);
    }
    std::remove(good.c_str());

    // ---- the refusals, each naming what is wrong
    auto refused = [&](const std::string& path, const Opts& o, const char* needle) {
        build(path, o);
        std::string what;
        bool threw = false;
        try {
            Mmproj m = mmproj_open(path);
            (void) m;
        } catch (const std::runtime_error& e) {
            threw = true;
            what = e.what();
        }
        CHECK(threw && what.find(needle) != std::string::npos, "mmproj: %s refuses naming '%s' (got '%s')",
              path.c_str(), needle, what.c_str());
        std::remove(path.c_str());
    };
    Opts o = good_opts();
    o.arch = "qwen4exp";
    refused("nemochonk-mmproj-synth-arch.gguf", o, "general.architecture");
    o = good_opts();
    o.drop_patch_key = true;
    refused("nemochonk-mmproj-synth-nokey.gguf", o, "carries no vision patch size");
    o = good_opts();
    o.pc_shape = {2, 2, 3, static_cast<uint64_t>(n_embd)};
    refused("nemochonk-mmproj-synth-4d.gguf", o, "4-D");
    o = good_opts();
    o.wq_type = 8;
    refused("nemochonk-mmproj-synth-q8.gguf", o, "Q8_0");
    o = good_opts();
    o.adapter_bias = true;
    o.bias_missing = true;
    refused("nemochonk-mmproj-synth-nobias.gguf", o, "carries no w_in.bias");
    o = good_opts();
    o.adapter_bias = true;
    o.bias_short = true;
    refused("nemochonk-mmproj-synth-shortbias.gguf", o, "w_in.bias has 3 values");
}

static void check_threads(int n_layer, int merge, bool bf16, const char* what) {
    Synth s;
    s.build(n_layer, 16, 4, 32, 2, merge, 8, 64);
    if (bf16) s.to_bf16_all();
    Tower tower(s.geo);
    std::string err;
    CHECK(tower.load(s.w, err), "threads %s: load: %s", what, err.c_str());
    std::vector<float> chw(3 * 16 * 16);
    Rng rng;
    for (auto& v : chw) v = (float) (std::fabs(rng.next()) * 0.5 - 0.25);
    Answer one, many, def;
    CHECK(tower.encode_chw(chw.data(), 16, 16, one, err, nullptr, 1), "threads %s: one thread: %s", what, err.c_str());
    CHECK(tower.encode_chw(chw.data(), 16, 16, many, err, nullptr, 4), "threads %s: four threads: %s", what, err.c_str());
    CHECK(tower.encode_chw(chw.data(), 16, 16, def, err, nullptr, 0), "threads %s: default count: %s", what, err.c_str());
    CHECK(one.embd.size() == many.embd.size() && one.embd.size() == def.embd.size(),
          "threads %s: the same row count for every thread count", what);
    CHECK(std::equal(one.embd.begin(), one.embd.end(), many.embd.begin()),
          "threads %s: 1 thread and 4 threads are bit-identical", what);
    CHECK(std::equal(one.embd.begin(), one.embd.end(), def.embd.begin()),
          "threads %s: 1 thread and the default count are bit-identical", what);
    std::vector<uint8_t> rgb(16 * 16 * 3, 128);
    Answer r1, r4;
    CHECK(tower.encode(rgb.data(), 16, 16, r1, err, nullptr, 1) && tower.encode(rgb.data(), 16, 16, r4, err, nullptr, 4),
          "threads %s: the RGB encode runs on both counts", what);
    CHECK(std::equal(r1.embd.begin(), r1.embd.end(), r4.embd.begin()), "threads %s: RGB 1 vs 4 identical", what);
}

static void check_abandon() {
    Synth s;
    s.build(2, 16, 4, 32, 2, 2, 8, 64);
    Tower tower(s.geo);
    std::string err;
    CHECK(tower.load(s.w, err), "abandon: load: %s", err.c_str());
    std::atomic<bool> abandoned{true};
    std::vector<float> chw(3 * 8 * 8, 0.25f);
    Answer a;
    CHECK(!tower.encode_chw(chw.data(), 8, 8, a, err, &abandoned),
          "abandon: a set flag refuses the encode_chw");
    CHECK(err.find("abandoned") != std::string::npos, "abandon: the refusal names the abandon (%s)", err.c_str());
    std::vector<uint8_t> rgb(8 * 8 * 3, 128);
    CHECK(!tower.encode(rgb.data(), 8, 8, a, err, &abandoned), "abandon: a set flag refuses the encode");
    abandoned.store(false);
    CHECK(tower.encode_chw(chw.data(), 8, 8, a, err, &abandoned), "abandon: cleared, the encode runs: %s",
          err.c_str());
    // set mid-encode on a large synthetic tower (30 layers: far slower than the 10 ms flip), so the
    // flag lands inside the block loop and the encode ends at a block boundary
    Synth big;
    big.build(30, 256, 8, 1024, 2, 2, 64, 64);
    Tower bt(big.geo);
    CHECK(bt.load(big.w, err), "abandon: the large tower loads: %s", err.c_str());
    std::vector<float> big_chw(3 * 32 * 32, 0.25f);
    std::atomic<bool> mid{false};
    std::thread flip([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        mid.store(true);
    });
    const auto t0 = std::chrono::steady_clock::now();
    Answer b;
    const bool ok = bt.encode_chw(big_chw.data(), 32, 32, b, err, &mid);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    flip.join();
    CHECK(!ok && err.find("abandoned") != std::string::npos,
          "abandon: a mid-encode flag ends the encode (%s)", err.c_str());
    CHECK(ms < 5000.0, "abandon: the mid-encode stop is prompt (%.1f ms)", ms);
}

static void check_tower_run(int n_layer, int merge, bool bf16, const char* what) {
    Synth s;
    s.build(n_layer, 16, 4, 32, 2, merge, 8, 64);
    if (bf16) s.to_bf16_all();
    Tower tower(s.geo);
    std::string err;
    CHECK(tower.load(s.w, err), "%s: load: %s", what, err.c_str());
    CHECK(tower.loaded(), "%s: loaded", what);

    // a picture the tower reads as it is: 8 x 8
    std::vector<uint8_t> rgb(8 * 8 * 3);
    Rng rng;
    for (auto& p : rgb) p = (uint8_t) (int) (std::fabs(rng.next()) * 510.0);
    Answer a;
    CHECK(tower.encode(rgb.data(), 8, 8, a, err), "%s: encode: %s", what, err.c_str());
    const int64_t exp_rows = (merge > 1) ? 4 : 16;
    const int exp_side = 8 / (2 * merge);   // the merged grid's side: 8 pixels over the factor
    CHECK(a.width == 8 && a.height == 8, "%s: the sides it read", what);
    CHECK(a.nx == exp_side && a.ny == exp_side && static_cast<int64_t>(a.nx) * a.ny == exp_rows,
          "%s: the grid (%d x %d)", what, a.nx, a.ny);
    CHECK(static_cast<int>(a.embd.size()) == static_cast<int>(exp_rows * 8), "%s: the rows' size", what);

    // against the independent transcription
    std::vector<float> rgb_f32(rgb.size());
    for (size_t i = 0; i < rgb.size(); ++i) rgb_f32[i] = (float) rgb[i];
    std::vector<float> chw(3 * 8 * 8);
    normalize_chw(rgb_f32.data(), 8, 8, s.geo.mean, s.geo.stdv, chw.data());
    std::vector<float> want;
    ref::encode(s.w, s.geo, chw.data(), 8, 8, want);
    CHECK(want.size() == a.embd.size(), "%s: the reference's size", what);
    double worst = 0.0;
    for (size_t i = 0; i < want.size() && i < a.embd.size(); ++i) {
        const double d = std::fabs((double) want[i] - (double) a.embd[i]);
        const double sc = std::fabs((double) want[i]) + 1e-6;
        worst = std::max(worst, d / sc);
    }
    CHECK(worst < 2e-5, "%s: the whole graph against the independent reference (worst %.3g)", what, worst);

    // the resize path: a picture whose sides are not multiples of the factor
    const int rw = (merge > 1) ? 10 : 9;    // needs a resize under this factor (4 / 2)
    const int etw = (merge > 1) ? 12 : 10;  // the target's sides
    const int exp_nx = etw / (2 * merge);   // the merged grid's side
    std::vector<uint8_t> big(static_cast<size_t>(rw) * static_cast<size_t>(rw) * 3u, 128);
    int tw = 0, th = 0;
    tower.target(rw, rw, tw, th);
    CHECK(tw == etw && th == etw, "%s: %d x %d targets to %d x %d (got %d x %d)", what, rw, rw, etw, etw, tw, th);
    Answer a2;
    CHECK(tower.encode(big.data(), rw, rw, a2, err), "%s: the resize encode: %s", what, err.c_str());
    CHECK(a2.width == etw && a2.height == etw, "%s: the sides it read after the resize", what);
    CHECK(a2.nx == exp_nx && a2.ny == exp_nx, "%s: the grid after the resize (%d x %d)", what, a2.nx, a2.ny);
    CHECK(tower.rows_of(etw, etw) == static_cast<int64_t>(exp_nx) * exp_nx, "%s: rows_of agrees", what);

    // the refusals
    Answer bad;
    CHECK(!tower.encode_chw(chw.data(), 7, 8, bad, err), "%s: sides that are not a multiple of the factor", what);
    CHECK(!err.empty(), "%s: the refusal says why", what);
    CHECK(!tower.encode(nullptr, 8, 8, bad, err), "%s: no pixels", what);
}

int main() {
    check_geometry();
    check_round_half_even();
    check_target_size();
    check_area_resize();
    check_pack_and_unfold();
    check_rope();
    check_element_ops();
    check_img1();
    check_load_refusals();
    check_handoff();
    check_threads(2, 2, false, "merge 2");
    check_threads(2, 2, true, "merge 2, bf16");
    check_threads(1, 1, false, "merge 1");
    check_abandon();
    check_mmproj();
    check_tower_run(2, 2, false, "merge 2");
    check_tower_run(2, 2, true, "merge 2, bf16");
    check_tower_run(1, 1, false, "merge 1");
    check_tower_run(1, 1, true, "merge 1, bf16");

    if (g_fail == 0) std::printf("nemochonk_vision_test: ok (%d checks)\n", g_checks);
    return g_fail ? 1 : 0;
}