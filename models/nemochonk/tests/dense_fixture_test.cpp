// The dense / residual / head kernel library against the tiny goldens (N0.9): the whole trunk walked
// with the library's own kernels - the wide residual's read (fused RMSNorm) and write around the
// goldens' recorded mixer outputs, the squared-ReLU dense FFN of the two dense blocks, the head and
// the MTP head's FP32 logits - compared against the goldens' ref.* seams (ref.py, held to llama.cpp
// 3ea58b12 at every seam by nemochonk_ref_test) and llama.cpp's own attn_norm / l_out / logits, at
// each layout's bar.  The MoE blocks' FFN outputs come from the goldens (the MoE is N0.7's); the Q8_0
// dense path is the mx layout's BF16 weights requantised in memory (the published quants' shape).
#include "nemochonk/ref/fixture.hpp"
#include "nemochonk/kernels/hc.hpp"
#include "nemochonk/kernels/mm.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace nemochonk::ref;
using namespace nemochonk::kernels;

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

static double g_worst = 0;
static void worst(double& slot, double v) { if (v > slot) slot = v; }

static void seam(const std::vector<float>& got, const Array& want, double bar, const char* what,
                 double& worst_slot) {
    CHECK(got.size() == want.size(), "%s: %zu vs %zu elements", what, got.size(), want.size());
    if (got.size() != want.size()) return;
    const Diff d = diff(got.data(), want.f.data(), got.size());
    CHECK(!d.finite_mismatch && d.rel() <= bar, "%s: rel %.3g > %.3g", what, d.rel(), bar);
    worst(worst_slot, d.rel());
}

static MmWeight weight_type(const Model& m, const std::string& name) {
    switch (m.type(name)) {
    case 0: return MmWeight::F32;
    case 30: return MmWeight::BF16;
    case 8: return MmWeight::Q8_0;
    default: throw std::runtime_error("dense_fixture_test: unsupported weight type for " + name);
    }
}

// gguf.py's q8_0_encode (the _ref weight quantizer) on one decoded row set: the in-memory requant
// the published Q8_0-dense quants' shape
static std::vector<uint8_t> q8_0_encode(const std::vector<float>& v, size_t in) {
    std::vector<uint8_t> out;
    for (size_t o = 0; o < v.size() / in; ++o) {
        const float* x = v.data() + o * in;
        for (size_t b = 0; b < in / 32; ++b) {
            const float* blk = x + b * 32;
            float amax = 0;
            for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(blk[j]));
            const float d = amax / 127.0f;
            const float id = d != 0 ? 1.0f / d : 0.0f;
            // f32 -> f16 (round to nearest even), the same rule fixture.hpp pins against ggml
            uint32_t u;
            std::memcpy(&u, &d, 4);
            uint32_t s = (u >> 16) & 0x8000;
            int32_t e = (int32_t) ((u >> 23) & 0xff) - 127 + 15;
            uint32_t m = u & 0x7fffff;
            uint16_t dh;
            if (((u >> 23) & 0xff) == 0xff) dh = (uint16_t) (s | 0x7c00 | (m ? 0x200 : 0));
            else if (e >= 31) dh = (uint16_t) (s | 0x7c00);
            else if (e <= 0) {
                if (e < -10) dh = (uint16_t) s;
                else {
                    m |= 0x800000;
                    uint32_t sh = (uint32_t) (14 - e), hm = m >> sh, rem = m & ((1u << sh) - 1),
                            half = 1u << (sh - 1);
                    if (rem > half || (rem == half && (hm & 1))) ++hm;
                    dh = (uint16_t) (s | hm);
                }
            } else {
                uint32_t hm = m >> 13, rem = m & 0x1fff;
                dh = (uint16_t) (s | ((uint32_t) e << 10) | hm);
                if (rem > 0x1000 || (rem == 0x1000 && (hm & 1))) ++dh;
            }
            out.push_back((uint8_t) (dh & 0xff));
            out.push_back((uint8_t) (dh >> 8));
            for (int j = 0; j < 32; ++j) {
                const float t = blk[j] * id;
                const float tr = std::trunc(t + std::copysign(0.5f, t));
                out.push_back((uint8_t) (int8_t) (int) tr);
            }
        }
    }
    return out;
}

// the f64 reference of one mm row set on dequantised weights (the Q8_0 requant's exact check)
static void ref_mm_rows(const std::vector<double>& Wdeq, const float* x, std::vector<float>& out, size_t rows,
                        size_t out_dim, size_t in_dim, MmAct act) {
    std::vector<float> xr(rows * in_dim);
    mm_round_act(x, xr.data(), rows, in_dim, act, nullptr);
    out.assign(rows * out_dim, 0.0f);
    for (size_t r = 0; r < rows; ++r)
        for (size_t o = 0; o < out_dim; ++o) {
            double acc = 0;
            for (size_t k = 0; k < in_dim; ++k) acc += Wdeq[o * in_dim + k] * (double) xr[r * in_dim + k];
            out[r * out_dim + o] = (float) acc;
        }
}

static void layout(const std::string& lay, double bar) {
    const Golden g(fixture("tiny-" + lay + ".ncg"));
    const Model m(fixture("tiny-" + lay + ".blk.gguf"));
    const auto toks = g.tokens();
    const size_t T = toks.size();
    const size_t E = m.u("nemochonk.embedding_length");
    const size_t S = m.u("nemochonk.hyper_connection.count");
    const size_t V = m.u("nemochonk.vocab_size");
    const size_t nb = m.u("nemochonk.block_count");
    const double eps = m.f("nemochonk.attention.layer_norm_rms_epsilon");
    CHECK(T == 40 && E == 128 && V == 256 && nb == 8 && S == 3,
          "%s: geometry T=%zu E=%zu V=%zu blocks=%zu S=%zu", lay.c_str(), T, E, V, nb, S);

    // the initial stack: the embedding repeated over the streams (ref.py's forward)
    const auto emb = g.at("ref.embd").f;
    std::vector<float> streams(T * S * E);
    for (size_t t = 0; t < T; ++t)
        for (size_t k = 0; k < S; ++k)
            for (size_t e = 0; e < E; ++e) streams[(t * S + k) * E + e] = emb[t * E + e];

    double w_read = 0, w_write = 0, w_ffn = 0, w_head = 0;
    std::vector<float> cur(T * E), mid(T * S * E), f(T * E), y(T * E), got(T * E), scratch;
    const size_t H = m.shape("blk.0.ffn_up.weight")[1];
    CHECK(H == 256, "%s: hidden %zu", lay.c_str(), H);
    scratch.resize(T * H);

    for (size_t il = 0; il + 1 < nb; ++il) {   // the trunk; block nb-1 is the MTP head
        const std::string pre = "blk." + std::to_string(il) + ".", s = "-" + std::to_string(il);
        // ---- the attention read: the fused read + RMSNorm against the golden's and llama.cpp's
        hc_read_norm(streams.data(), m.f32(pre + "hc_attn_read.weight").data(),
                     m.f32(pre + "attn_norm.weight").data(), cur.data(), T, S, E, eps, MmAct::None, nullptr);
        seam(cur, g.at("ref.attn_norm" + s), bar, ("attn_norm" + s).c_str(), w_read);
        if (g.has("llama.attn_norm" + s))
            seam(cur, g.at("llama.attn_norm" + s), bar, ("llama.attn_norm" + s).c_str(), w_read);

        // ---- the mixer's write: the golden's recorded mixer output back into the stack
        y = g.at("ref.mixer_out" + s).f;
        hc_write(streams.data(), m.f32(pre + "hc_attn_mix.weight").data(),
                 m.f32(pre + "hc_attn_write.weight").data(), y.data(), mid.data(), T, S, E, nullptr);

        if (!m.has(pre + "ffn_norm.weight")) {   // blocks without an FFN: the stack is the write's
            streams = mid;
            seam(streams, g.at("ref.l_out" + s), bar, ("l_out" + s).c_str(), w_write);
            if (g.has("llama.l_out" + s))
                seam(streams, g.at("llama.l_out" + s), bar, ("llama.l_out" + s).c_str(), w_write);
            continue;
        }

        // ---- the FFN read, and the MoE blocks' shortcut read (the stack before the mixer)
        hc_read_norm(mid.data(), m.f32(pre + "hc_ffn_read.weight").data(), m.f32(pre + "ffn_norm.weight").data(),
                     f.data(), T, S, E, eps, MmAct::None, nullptr);
        seam(f, g.at("ref.ffn_inp" + s), bar, ("ffn_inp" + s).c_str(), w_read);
        if (m.has(pre + "hc_moe_read.weight")) {
            std::vector<float> shortcut(T * E);
            hc_read_norm(streams.data(), m.f32(pre + "hc_moe_read.weight").data(),
                         m.f32(pre + "ffn_pre_exp_norm.weight").data(), shortcut.data(), T, S, E, eps,
                         MmAct::None, nullptr);
            seam(shortcut, g.at("ref.shortcut" + s), bar, ("shortcut" + s).c_str(), w_read);
        }

        // ---- the FFN output: the dense blocks run the library's ffn_dense, the MoE blocks take the
        // golden's (the MoE is N0.7's)
        std::vector<float> ffn_out;
        if (m.has(pre + "ffn_up.weight")) {
            const MmWeight wu = weight_type(m, pre + "ffn_up.weight"), wd = weight_type(m, pre + "ffn_down.weight");
            CHECK(wu == wd, "%s: block %zu up/down weight types differ", lay.c_str(), il);
            ffn_dense(m.raw(pre + "ffn_up.weight"), wu, m.raw(pre + "ffn_down.weight"), wd, f.data(),
                      scratch.data(), got.data(), T, E, H, nullptr);
            ffn_out = got;
        } else {
            ffn_out = g.at("ref.ffn_out" + s).f;
        }
        seam(ffn_out, g.at("ref.ffn_out" + s), bar, ("ffn_out" + s).c_str(), w_ffn);

        // ---- the FFN's write closes the block
        hc_write(mid.data(), m.f32(pre + "hc_ffn_mix.weight").data(), m.f32(pre + "hc_ffn_write.weight").data(),
                 ffn_out.data(), streams.data(), T, S, E, nullptr);
        seam(streams, g.at("ref.l_out" + s), bar, ("l_out" + s).c_str(), w_write);
        if (g.has("llama.l_out" + s))
            seam(streams, g.at("llama.l_out" + s), bar, ("llama.l_out" + s).c_str(), w_write);
    }

    // ---- the head: the final read, then the FP32 logits into the caller's buffer
    std::vector<float> h(T * E);
    hc_read_norm(streams.data(), m.f32("hc_head_read.weight").data(), m.f32("output_norm.weight").data(),
                 h.data(), T, S, E, eps, MmAct::None, nullptr);
    seam(h, g.at("ref.result_norm"), bar, "result_norm", w_head);
    const MmWeight wh = weight_type(m, "output.weight");
    std::vector<float> logits(T * V);
    mm(m.raw("output.weight"), wh, h.data(), logits.data(), T, V, E, nullptr);
    seam(logits, g.at("ref.logits"), bar, "logits", w_head);
    seam(logits, g.at("llama.logits"), bar, "llama.logits", w_head);

    // ---- the MTP head's logits over the golden's h_nextn input
    const auto mh = g.at("ref.mtp.result_norm").f;
    const size_t Tm = mh.size() / E;
    std::vector<float> mlogits(Tm * V);
    mm(m.raw("output.weight"), wh, mh.data(), mlogits.data(), Tm, V, E, nullptr);
    seam(mlogits, g.at("ref.mtp.logits"), bar, "mtp.logits", w_head);
    if (g.has("llama.mtp.logits"))
        seam(mlogits, g.at("llama.mtp.logits"), bar, "llama.mtp.logits", w_head);

    std::printf("%s: read %.2e write %.2e ffn %.2e head %.2e\n", lay.c_str(), w_read, w_write, w_ffn, w_head);
}

// the Q8_0 dense path on real values: the mx layout's BF16 weights requantised in memory (the
// published Q8_0-dense quants' shape), the kernel's dequant + Q8_0 activation rounding against an
// f64 reference on the same dequantised weights, and the requant's error bounded
static void q8_dense(const std::string& lay) {
    const Golden g(fixture("tiny-" + lay + ".ncg"));
    const Model m(fixture("tiny-" + lay + ".blk.gguf"));
    const size_t E = m.u("nemochonk.embedding_length");
    const size_t H = m.shape("blk.0.ffn_up.weight")[1];
    const auto fin = g.at("ref.ffn_inp-0").f;
    const size_t T = fin.size() / E;

    // the weights: the BF16 values as floats, then requantised to Q8_0 blocks
    const std::vector<float> wup = m.f32("blk.0.ffn_up.weight");
    const std::vector<uint8_t> q = q8_0_encode(wup, E);
    std::vector<double> deq(q.size() / 34 * 32);
    for (size_t b = 0; b < q.size() / 34; ++b) {
        uint16_t dh;
        std::memcpy(&dh, q.data() + b * 34, 2);
        const double d = f16_to_f32(dh);
        for (int j = 0; j < 32; ++j) deq[b * 32 + j] = (double) (int8_t) q.data()[b * 34 + 2 + j] * d;
    }

    // the kernel on the Q8_0 storage vs the f64 reference on the same dequantised weights
    std::vector<float> got(T * H);
    mm(q.data(), MmWeight::Q8_0, fin.data(), got.data(), T, H, E, nullptr);
    std::vector<float> want;
    ref_mm_rows(deq, fin.data(), want, T, H, E, MmAct::Q8_0);
    const Diff dq = diff(got.data(), want.data(), got.size());
    CHECK(!dq.finite_mismatch && dq.rel() <= 1e-5, "%s: q8_0 dense vs its dequant rel %.3g", lay.c_str(),
          dq.rel());
    worst(g_worst, dq.rel());

    // the requant's error against the BF16-weight matmul is bounded (Q8_0's ~0.4% per weight)
    std::vector<float> bf(T * H);
    mm(m.raw("blk.0.ffn_up.weight"), MmWeight::BF16, fin.data(), bf.data(), T, H, E, nullptr);
    const Diff db = diff(got.data(), bf.data(), got.size());
    CHECK(!db.finite_mismatch && db.rel() <= 5e-2, "%s: q8_0 requant vs bf16 rel %.3g", lay.c_str(), db.rel());
    worst(g_worst, db.rel());

    // and through the dense FFN: the up as Q8_0, the down as the layout's own type
    const MmWeight wd = weight_type(m, "blk.0.ffn_down.weight");
    const size_t rows_out = E;
    std::vector<float> scratch(T * H), ffn(T * E);
    ffn_dense(q.data(), MmWeight::Q8_0, m.raw("blk.0.ffn_down.weight"), wd, fin.data(), scratch.data(),
              ffn.data(), T, E, H, nullptr);
    // the reference: the up on the dequantised weights (Q8_0 activations), relu2, the down on the
    // layout's weights with its own activation rounding
    std::vector<float> up(T * H);
    ref_mm_rows(deq, fin.data(), up, T, H, E, MmAct::Q8_0);
    std::vector<float> act(T * H);
    for (size_t i = 0; i < T * H; ++i) {
        float v = std::tanh(up[i] * (1.0f / 16.0f)) * 16.0f;
        v = std::fmax(v, 0.0f);
        act[i] = v * v;
    }
    const std::vector<float> wdown = m.f32("blk.0.ffn_down.weight");
    std::vector<double> wdeq(wdown.size());
    for (size_t i = 0; i < wdown.size(); ++i)
        wdeq[i] = wd == MmWeight::BF16 ? (double) round_bf16(wdown[i]) : wdown[i];
    std::vector<float> want2;
    ref_mm_rows(wdeq, act.data(), want2, T, E, H, mm_act_of(wd));
    const Diff df = diff(ffn.data(), want2.data(), ffn.size());
    CHECK(!df.finite_mismatch && df.rel() <= 1e-5, "%s: q8_0 dense ffn vs its reference rel %.3g", lay.c_str(),
          df.rel());
    worst(g_worst, df.rel());
    (void) rows_out;
    std::printf("%s: q8_0 dense ok (vs dequant %.2e, requant vs bf16 %.2e, ffn %.2e)\n", lay.c_str(), dq.rel(),
                db.rel(), df.rel());
}

int main() {
    if (fixture_dir().empty()) {
        std::fprintf(stderr, "built without NEMOCHONK_FIXTURE_DIR (link nemochonk_ref)\n");
        return 1;
    }
    try {
        layout("f32", 1e-5);
        layout("mx", 1e-2);
        q8_dense("mx");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("nemochonk_dense_fixture_test: %d checks, %d failed, worst rel %.3g\n", g_checks, g_fail,
                g_worst);
    return g_fail ? 1 : 0;
}