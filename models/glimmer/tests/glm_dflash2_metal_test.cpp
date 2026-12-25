// The Metal drafter against the CPU backend (glm_dflash2_metal_ref.cpp) and, for the convolution and the rope table, a plain
// loop: every kernel at the 30B's shapes, then whole rounds of the class, one conversation and several.  Metal's sums are f32
// where the CPU's are double, so values are held to rounding; picks and top-k indices must be equal.
#include "glimmer/kernels/dflash2.hpp"

#include "saguaro_qfn/gpu/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace gk = glimmer::kernels;
namespace gpu = strata::gpu;

static std::mt19937 g_rng(20261225);
static float urand() { return (float) ((double) (g_rng() % 2000000) / 1000000.0 - 1.0); }

static void* up(const void* src, size_t n) {
    void* p = nullptr;
    if (gpu::malloc_device(&p, n) != gpu::kSuccess ||
        (src && gpu::memcpy_sync(p, src, n, gpu::kHostToDevice) != gpu::kSuccess))
        throw std::runtime_error("upload failed");
    return p;
}
template <class T> static std::vector<T> down(const void* dev, size_t count) {
    std::vector<T> v(count);
    if (gpu::memcpy_sync(v.data(), dev, count * sizeof(T), gpu::kDeviceToHost) != gpu::kSuccess)
        throw std::runtime_error("download failed");
    return v;
}
static int g_fail = 0;
static void report(const char* name, double worst, double bar) {
    const bool ok = worst <= bar;
    g_fail += !ok;
    std::printf("%-4s %-16s worst %.2e (bar %.0e)\n", ok ? "ok" : "FAIL", name, worst, bar);
}

// ---- df2_conv: dflash2_test.cpp's test_conv reference, side 0 no residual and side 1 with residual in place
static void test_conv() {
    const int64_t H = 8, group = 4, kernel = 2, rows = 6, block = rows, stride = 2 * kernel * (H / group);
    std::vector<float> x((size_t) rows * H), dyn((size_t) rows * stride), base((size_t) 2 * kernel * H),
        resid((size_t) rows * H);
    for (float& v : x) v = urand();
    for (float& v : dyn) v = urand();
    for (float& v : base) v = urand();
    for (float& v : resid) v = urand();
    void *dx = up(x.data(), x.size() * 4), *ddyn = up(dyn.data(), dyn.size() * 4), *dbase = up(base.data(), base.size() * 4);
    auto ref = [&](const float* bs, int64_t side_dyn, const std::vector<float>* res) {
        std::vector<float> want((size_t) rows * H);
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t c = 0; c < H; ++c) {
                double acc = 0.0;
                for (int64_t o = 0; o < kernel && o <= r % block; ++o) {
                    const float w = bs[o * H + c] + dyn[(size_t) r * stride + side_dyn + o * (H / group) + c / group];
                    acc += (double) w * (double) x[(size_t) (r - o) * H + (size_t) c];
                }
                float v = (float) acc;
                if (res) v += (*res)[(size_t) r * H + (size_t) c];
                want[(size_t) r * H + (size_t) c] = v;
            }
        return want;
    };
    double worst = 0;
    {   // side 0, no residual
        float* dout = (float*) up(nullptr, (size_t) rows * H * 4);
        gk::df2_conv((const float*) dx, (const float*) ddyn, stride, (const float*) dbase, nullptr, dout, rows, H,
                     group, kernel, nullptr);
        const auto got = down<float>(dout, (size_t) rows * H);
        const auto want = ref(base.data(), 0, nullptr);
        for (size_t i = 0; i < got.size(); ++i) worst = std::max(worst, (double) std::fabs(got[i] - want[i]));
        gpu::free_device(dout);
    }
    {   // side 1, residual added in place
        void* dres = up(resid.data(), resid.size() * 4);
        gk::df2_conv((const float*) dx, (const float*) ddyn + kernel * (H / group), stride,
                     (const float*) dbase + kernel * H, (const float*) dres, (float*) dres, rows, H, group, kernel, nullptr);
        const auto got = down<float>(dres, (size_t) rows * H);
        const auto want = ref(base.data() + kernel * H, kernel * (H / group), &resid);
        for (size_t i = 0; i < got.size(); ++i) worst = std::max(worst, (double) std::fabs(got[i] - want[i]));
        gpu::free_device(dres);
    }
    report("df2_conv", worst, 1e-5);
    gpu::free_device(dx); gpu::free_device(ddyn); gpu::free_device(dbase);
}

// ---- df2_rope_table: dflash2_test.cpp's test_rope_table reference (the f32 theta chain, cos then sin per pair)
static void test_rope_table() {
    const int64_t rope_dim = 128, rows = 4;
    const int32_t pos[4] = {0, 7, 4096, 262143};
    void* dpos = up(pos, sizeof pos);
    float* dtab = (float*) up(nullptr, (size_t) rows * rope_dim * 4);
    gk::df2_rope_table((const int32_t*) dpos, rows, 500000.0f, rope_dim, dtab, nullptr);
    const auto got = down<float>(dtab, (size_t) rows * rope_dim);
    const float ts = std::pow(500000.0f, -2.0f / (float) rope_dim);
    double worst = 0;
    for (int64_t r = 0; r < rows; ++r) {
        float t = (float) pos[r];
        for (int64_t i = 0; i < rope_dim / 2; ++i) {
            worst = std::max(worst, (double) std::fabs(got[(size_t) r * rope_dim + (size_t) i] - (float) std::cos((double) t)));
            worst = std::max(worst, (double) std::fabs(got[(size_t) r * rope_dim + (size_t) (rope_dim / 2 + i)] - (float) std::sin((double) t)));
            t = (float) (t * ts);
        }
    }
    report("df2_rope_table", worst, 1e-4);
    gpu::free_device(dpos); gpu::free_device(dtab);
}

void cpu_norm_rope(const float*, const float*, const float*, const float*, const float*, float*, float*, int64_t, int64_t, int64_t, int64_t);
void cpu_ring(const float*, const float*, const float*, const int32_t*, const float*, float*, float*, int64_t, int64_t, int64_t, int64_t);
void cpu_attention(const float*, const float*, const float*, const float*, const float*, int64_t, int64_t, int64_t, int64_t, int64_t,
                   int64_t, int64_t, bool, float*);
void cpu_topk(const float*, int64_t, int64_t, int64_t, int64_t, float*, int32_t*);
void cpu_select(const float*, const float*, const int32_t*, const float*, const float*, int64_t, int64_t, int64_t, int64_t, int32_t,
                int32_t*, float*);
void cpu_round(const void*, const void*, const void*, const void*, const float*, int64_t, int32_t, float*, int32_t*, float*);

using Vec = std::vector<float>;
static Vec rnd(int64_t n, float scale = 1.0f) {
    Vec v((size_t) n);
    for (float& f : v) f = scale * urand();
    return v;
}
static float* up(const Vec& v) { return (float*) up(v.data(), v.size() * 4); }
static double worst_of(const Vec& got, const Vec& want) {   // over the reference's largest value; a NaN is infinitely wrong
    double w = 0, top = 1e-30;
    for (size_t i = 0; i < want.size(); ++i) {
        const double e = std::fabs((double) got[i] - want[i]);
        w = std::isfinite(e) ? std::max(w, e) : INFINITY;
        top = std::max(top, (double) std::fabs(want[i]));
    }
    return w / top;
}

static void test_norm_rope_and_ring() {
    const int64_t rows = 16, qh = 32, kh = 8, hd = 128, slots = 12;   // fewer slots than rows: later rows win theirs
    const Vec q = rnd(rows * qh * hd), k = rnd(rows * kh * hd), v = rnd(rows * kh * hd), g1 = rnd(hd), g2 = rnd(hd), tab = rnd(rows * hd);
    Vec qo((size_t) (rows * qh * hd)), ko((size_t) (rows * kh * hd)), kr((size_t) (kh * slots * hd), 5.0f), vr = kr;
    std::vector<int32_t> pos((size_t) rows);
    for (int64_t r = 0; r < rows; ++r) pos[(size_t) r] = (int32_t) (2040 + r);
    float *dq = up(q), *dk = up(k), *dv = up(v), *dg1 = up(g1), *dg2 = up(g2), *dt = up(tab), *dqo = up(qo), *dko = up(ko), *dkr = up(kr), *dvr = up(vr);
    int32_t* dp = (int32_t*) up(pos.data(), pos.size() * 4);
    gk::df2_norm_rope_qk(dq, dk, dg1, dg2, dt, dqo, dko, rows, qh, kh, hd, 1e-5f, nullptr);
    gk::df2_kv_ring(dk, dv, dg2, dp, dt, dkr, dvr, slots, rows, kh, hd, 1e-5f, nullptr);
    cpu_norm_rope(q.data(), k.data(), g1.data(), g2.data(), tab.data(), qo.data(), ko.data(), rows, qh, kh, hd);
    cpu_ring(k.data(), v.data(), g2.data(), pos.data(), tab.data(), kr.data(), vr.data(), slots, rows, kh, hd);
    report("norm_rope q", worst_of(down<float>(dqo, qo.size()), qo), 1e-5);
    report("norm_rope k", worst_of(down<float>(dko, ko.size()), ko), 1e-5);
    report("kv_ring k", worst_of(down<float>(dkr, kr.size()), kr), 1e-5);
    report("kv_ring v", worst_of(down<float>(dvr, vr.size()), vr), 0);
    for (void* p : {(void*) dq, (void*) dk, (void*) dv, (void*) dg1, (void*) dg2, (void*) dt, (void*) dqo, (void*) dko, (void*) dkr, (void*) dvr, (void*) dp})
        gpu::free_device(p);
}

static void test_attention(int64_t qh, int64_t kh, int64_t hd, int64_t window, int64_t s, bool causal) {
    const int64_t rows = 16, slots = window + rows;
    Vec q = rnd(rows * qh * hd, 3.0f), kr = rnd(kh * slots * hd), vr = rnd(kh * slots * hd);
    const Vec kb = rnd(rows * kh * hd), vb = rnd(rows * kh * hd);
    for (int64_t slot = 0; slot < slots; ++slot) {   // what no row may see is poison
        bool seen = false;
        for (int64_t j = std::max<int64_t>(0, s - window + 1); j < s; ++j) seen = seen || j % slots == slot;
        for (int64_t h = 0; !seen && h < kh; ++h)
            for (int64_t d = 0; d < hd; ++d) kr[(size_t) ((h * slots + slot) * hd + d)] = vr[(size_t) ((h * slots + slot) * hd + d)] = NAN;
    }
    Vec want((size_t) (rows * qh * hd));
    float *dq = up(q), *dkr = up(kr), *dvr = up(vr), *dkb = up(kb), *dvb = up(vb), *dout = up(want);
    gk::df2_attention(dq, dkr, dvr, dkb, dvb, s, slots, window, rows, qh, kh, hd, causal, dout, nullptr);
    cpu_attention(q.data(), kr.data(), vr.data(), kb.data(), vb.data(), s, slots, window, rows, qh, kh, hd, causal, want.data());
    report(("attn " + std::to_string(hd) + (causal ? "c@" : "@") + std::to_string(s)).c_str(), worst_of(down<float>(dout, want.size()), want), 1e-5);
    for (float* p : {dq, dkr, dvr, dkb, dvb, dout}) gpu::free_device(p);
}

static void test_topk_select() {
    const int64_t n = 202048, rows = 15, k = 16, stride = n + 64, rank = 256;
    Vec l = rnd(stride * rows, 9.0f);
    for (float& f : l) f = std::round(f * 1000.0f) / 1000.0f;                             // many ties
    for (int64_t i = 0; i < n; ++i) l[(size_t) (3 * stride + i)] = -INFINITY;            // indices in order
    for (int64_t i = 0; i < n; ++i) l[(size_t) (4 * stride + i)] = i % 50000 == 7 ? 1.0f : -INFINITY;
    Vec val((size_t) (rows * k)), prob((size_t) rows);
    std::vector<int32_t> tok((size_t) (rows * k)), pick((size_t) rows);
    float *dl = up(l), *dval = up(val), *dprob = up(prob);
    int32_t *dtok = (int32_t*) up(nullptr, tok.size() * 4), *dpick = (int32_t*) up(nullptr, pick.size() * 4);
    gk::df2_topk(dl, stride, n, rows, k, dval, dtok, nullptr);
    cpu_topk(l.data(), stride, n, rows, k, val.data(), tok.data());
    report("topk", down<float>(dval, val.size()) == val && down<int32_t>(dtok, tok.size()) == tok ? 0 : 1, 0);
    for (float& v : val) v = urand();   // (finite scores for the walk)
    const Vec hp = rnd(rows * rank), pred = rnd(n * rank, 0.3f), succ = rnd(n * rank, 0.3f);
    float *dv2 = up(val), *dhp = up(hp), *dp = up(pred), *ds = up(succ);
    gk::df2_select(dhp, dv2, dtok, dp, ds, rank, k, n, rows, 77, dpick, dprob, nullptr);
    cpu_select(hp.data(), val.data(), tok.data(), pred.data(), succ.data(), rank, k, n, rows, 77, pick.data(), prob.data());
    report("select picks", down<int32_t>(dpick, pick.size()) == pick ? 0 : 1, 0);
    report("select probs", worst_of(down<float>(dprob, prob.size()), prob), 1e-5);
    for (void* p : {(void*) dl, (void*) dval, (void*) dprob, (void*) dtok, (void*) dpick, (void*) dv2, (void*) dhp, (void*) dp, (void*) ds}) gpu::free_device(p);
}

// Whole rounds on random weights: n conversations' contexts and shared drafts against the CPU class, one at a time.
static void test_rounds(bool bf16) {
    gk::DFlash2Geometry g;
    g.n_embd = 320, g.n_ff = 640, g.n_layer = 3, g.q_heads = 8, g.kv_heads = 2, g.head_dim = 64, g.block = 16, g.window = 32;
    g.conv_kernel = 2, g.conv_group = 5, g.rank = 32, g.top_k = 16, g.taps = {0, 1}, g.rope_theta = 500000.0f, g.eps = 1e-5f;
    g.vocab = 9000, g.mask_token = 8999;
    const int64_t N = g.n_embd, I = g.n_ff, Q = g.q_heads * g.head_dim, K = g.kv_heads * g.head_dim, C = gk::dflash2_conv_stride(g);
    std::vector<void*> dev;
    gk::DFlash2Weights h, d;
    auto put = [&](Vec v, const float*& hp, const float*& dp) {
        static std::vector<Vec> keep;
        keep.push_back(std::move(v));
        hp = keep.back().data(), dp = up(keep.back()), dev.push_back((void*) dp);
    };
    auto mat = [&](int64_t out, int64_t in, const void*& hv, const void*& dv) {
        const float *a, *b;
        put(rnd(out * in, 1.7f / std::sqrt((float) in)), a, b);
        hv = a, dv = b;
    };
    auto conv = [&](int64_t out, const void*& hv, const void*& dv) {   // the file's BF16, or F32
        static std::vector<std::vector<uint16_t>> keep;
        if (!bf16) return mat(out, N, hv, dv);
        const Vec f = rnd(out * N, 1.7f / std::sqrt((float) N));
        std::vector<uint16_t> b(f.size());
        for (size_t i = 0; i < f.size(); ++i) { uint32_t u; std::memcpy(&u, &f[i], 4); b[i] = (uint16_t) (u >> 16); }
        keep.push_back(std::move(b));
        hv = keep.back().data(), dv = up(hv, keep.back().size() * 2), dev.push_back((void*) dv);
    };
    h.matrix_type = d.matrix_type = 0;
    h.conv_type = d.conv_type = bf16 ? 30 : 0;
    mat(N, 2 * N, h.fc, d.fc);
    put(rnd(N), h.enc_norm, d.enc_norm), put(rnd(N), h.out_norm, d.out_norm);
    conv(g.rank, h.sel_hidden, d.sel_hidden);
    put(rnd(g.vocab * g.rank), h.pred_cb, d.pred_cb), put(rnd(g.vocab * g.rank), h.succ_cb, d.succ_cb);
    auto each = [&](auto& hv, auto& dv, auto make) { hv.resize((size_t) g.n_layer), dv.resize((size_t) g.n_layer); for (int l = 0; l < g.n_layer; ++l) make(hv[(size_t) l], dv[(size_t) l]); };
#define MAT(f, o, i) each(h.f, d.f, [&](auto& a, auto& b) { mat(o, i, a, b); })
#define PUT(f, n) each(h.f, d.f, [&](auto& a, auto& b) { put(rnd(n), a, b); })
#define CONV(f) each(h.f, d.f, [&](auto& a, auto& b) { conv(C, a, b); })
    MAT(q, Q, N); MAT(k, K, N); MAT(v, K, N); MAT(o, N, Q); MAT(gate, I, N); MAT(up, I, N); MAT(down, N, I);
    PUT(attn_norm, N); PUT(ffn_norm, N); PUT(q_norm, g.head_dim); PUT(k_norm, g.head_dim);
    PUT(attn_conv_base, 4 * N); PUT(ffn_conv_base, 4 * N); CONV(attn_conv_proj); CONV(ffn_conv_proj);
    const Vec embd = rnd(g.vocab * N), head = rnd(g.vocab * N, 0.1f);
    float* const dhead = up(head);
    dev.push_back(dhead);

    const int64_t m = 5, n_ctx = 77, B = g.block, all = B - 1;   // the ring (48 slots) has wrapped
    const Vec taps = rnd(m * n_ctx * 2 * N);
    gk::DFlash2Head hd;
    hd.type = 0, hd.vocab = g.vocab, hd.width = 1, hd.logit_scale = 0.2f, hd.softcap = 20.0f;
    Vec win((size_t) (all * g.vocab)), fn((size_t) (m * B * N)), prob((size_t) (m * all));
    std::vector<int32_t> pick((size_t) (m * all));
    gk::DFlash2Chat chats[5];
    gk::DFlash2Head hh = hd;
    hh.w = head.data(), hh.win = win.data();
    for (int64_t i = 0; i < m; ++i) {
        chats[i].anchor = (int32_t) (100 * i + 3);
        cpu_round(&g, &h, embd.data(), &hh, &taps[(size_t) (i * n_ctx * 2 * N)], n_ctx, chats[i].anchor, &fn[(size_t) (i * B * N)],
                  &pick[(size_t) (i * all)], &prob[(size_t) (i * all)]);
    }
    float *dtaps = up(taps), *dwin = (float*) up(nullptr, (size_t) (m * all * g.vocab) * 4), *dfn = up(fn), *dprob = up(prob);
    int32_t* dpick = (int32_t*) up(nullptr, pick.size() * 4);
    for (void* p : {(void*) dtaps, (void*) dwin, (void*) dfn, (void*) dprob, (void*) dpick}) dev.push_back(p);
    hd.w = dhead, hd.win = dwin;
    const std::string tag = bf16 ? "bf16 " : "f32 ";
    gk::Dflash2 one(g);
    one.bind_weights(d), one.bind_target(0, embd.data());
    one.context(dtaps, n_ctx, 0);
    one.block(nullptr, 0, n_ctx, chats[0].anchor, dfn);
    one.select(dfn, chats[0].anchor, hd, dpick, dprob);
    report((tag + "block").c_str(), worst_of(down<float>(dfn, (size_t) (B * N)), Vec(fn.begin(), fn.begin() + B * N)), 1e-4);
    report((tag + "drafts").c_str(), down<int32_t>(dpick, (size_t) all) == std::vector<int32_t>(pick.begin(), pick.begin() + all) ? 0 : 1, 0);
    report((tag + "probs").c_str(), worst_of(down<float>(dprob, (size_t) all), Vec(prob.begin(), prob.begin() + all)), 1e-3);
    one.reserve(3);   // five conversations: a pass of three, then one of two
    for (auto& c : chats) c.ring = (float*) up(Vec(one.ring_bytes() / 4)), dev.push_back(c.ring);
    one.context_chats(dtaps, chats, m, n_ctx);
    for (auto& c : chats) c.pos = n_ctx;
    for (int64_t want : {all, (int64_t) 7}) {
        one.draft_chats(chats, m, want, hd, dfn, dpick, dprob);
        const auto p = down<int32_t>(dpick, (size_t) (m * want));
        const auto pr = down<float>(dprob, (size_t) (m * want));
        int wrong = 0;
        double w = 0;
        for (int64_t i = 0; i < m * want; ++i) {
            const size_t at = (size_t) (i / want * all + i % want);
            wrong += p[(size_t) i] != pick[at];
            w = std::max(w, (double) std::fabs(pr[(size_t) i] - prob[at]));
        }
        report((tag + "5 chats x" + std::to_string(want)).c_str(), wrong, 0);
        report("  their probs", w, 1e-3);
    }
    for (void* p : dev) gpu::free_device(p);
}

int main() try {
    test_conv();
    test_rope_table();
    test_norm_rope_and_ring();
    for (int64_t s : {0, 100, 2047, 2300, 9000}) test_attention(32, 8, 128, 2048, s, false);
    test_attention(32, 8, 128, 2048, 2300, true);
    test_attention(4, 2, 6, 37, 100, false);   // sizes no tile divides
    test_attention(6, 2, 256, 20, 55, true);
    test_topk_select();
    test_rounds(false);
    test_rounds(true);
    std::printf("glm_dflash2_metal_test: %d failed\n", g_fail);
    return g_fail != 0;
} catch (const std::exception& e) { std::printf("FAIL %s\n", e.what()); return 1; }
