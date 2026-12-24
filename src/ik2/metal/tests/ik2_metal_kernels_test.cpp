// src/ik2/metal/tests/ik2_metal_kernels_test.cpp - every Metal op against its CPU reference (ik2_metal_ref.hpp via
// CpuOps) on random inputs at Inkling-2-Mini's shapes, then the whole engine on the synthetic inkling2_loop GGUF:
// the Metal ops' greedy tokens and logits against the CPU ops'.  Needs a Metal GPU.
#include "ik2_metal_engine.hpp"
#include "ik2_synth_model.hpp"
#include "mtl_ops.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

using namespace ik2;
using metal::Buf;

namespace {

int g_fail = 0, g_checks = 0;
std::mt19937 g_rng(1234);

float rnd(float s = 1.0f) { return std::uniform_real_distribution<float>(-s, s)(g_rng); }

// the same bytes in a CPU buffer and a Metal one
struct Pair {
    Buf c, m;
};
Pair make(metal::CpuOps& co, metal::MetalOps& mo, size_t bytes) {
    Pair p{co.alloc(bytes), mo.alloc(bytes)};
    return p;
}
Pair f32s(metal::CpuOps& co, metal::MetalOps& mo, size_t n, float s = 1.0f) {
    Pair p = make(co, mo, n * 4);
    for (size_t i = 0; i < n; ++i) p.c.as<float>()[i] = p.m.as<float>()[i] = rnd(s);
    return p;
}
Pair f16s(metal::CpuOps& co, metal::MetalOps& mo, size_t n, float s = 1.0f) {
    Pair p = make(co, mo, n * 2);
    for (size_t i = 0; i < n; ++i) p.c.as<uint16_t>()[i] = p.m.as<uint16_t>()[i] = mref::f2h(rnd(s));
    return p;
}
// random blocks of a type (scales kept sane: a NVFP4 UE4M3 scale byte, a Q8_0 F16 scale)
Pair blocks(metal::CpuOps& co, metal::MetalOps& mo, int ty, int rows, int K) {
    const size_t rb = mref::row_bytes(ty, K), n = rb * rows;
    Pair p = make(co, mo, n);
    uint8_t* b = p.c.as<uint8_t>();
    for (size_t i = 0; i < n; ++i) b[i] = (uint8_t) (g_rng() & 0xFF);
    if (ty == mref::kNVFP4)
        for (size_t blk = 0; blk < n / 36; ++blk)
            for (int s = 0; s < 4; ++s) b[blk * 36 + s] = (uint8_t) (0x28 + (g_rng() % 24));   // 2^-3 .. 2^0
    if (ty == mref::kQ8_0)
        for (size_t blk = 0; blk < n / 34; ++blk) {
            const uint16_t h = mref::f2h(0.002f + 0.01f * std::fabs(rnd()));
            b[blk * 34] = (uint8_t) (h & 0xFF), b[blk * 34 + 1] = (uint8_t) (h >> 8);
        }
    std::memcpy(p.m.p, b, n);
    return p;
}

// max |a - b| / (max |a| + tiny) over n floats
void cmp(const char* what, const float* a, const float* b, size_t n, float tol) {
    double md = 0, ma = 0;
    size_t bad = n;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs((double) a[i] - b[i]);
        if (!(d <= md)) md = d, bad = i;
        ma = std::fmax(ma, std::fabs(a[i]));
    }
    const double rel = md / (ma + 1e-30);
    ++g_checks;
    const bool ok = rel <= tol && std::isfinite(rel);
    if (!ok) ++g_fail;
    std::printf("%s %-28s max|d| %.3g  rel %.3g%s\n", ok ? "ok  " : "FAIL", what, md, rel,
                ok ? "" : (" at " + std::to_string(bad)).c_str());
}
void cmp16(const char* what, const uint16_t* a, const uint16_t* b, size_t n, float tol) {
    std::vector<float> x(n), y(n);
    for (size_t i = 0; i < n; ++i) x[i] = mref::h2f(a[i]), y[i] = mref::h2f(b[i]);
    cmp(what, x.data(), y.data(), n, tol);
}

void kernels(metal::MetalOps& mo) {
    metal::CpuOps co;
    const int C = 2304, H = 24, KV = 8, D = 128, K = 8, F = 1152, d_rel = 16, R = 64;
    const float tol = 2e-5f;
    // products, a token and a chunk
    for (int ty : {mref::kQ8_0, mref::kNVFP4})
        for (int T : {1, 11, 100}) {
            Pair W = blocks(co, mo, ty, 3072, C), x = f32s(co, mo, (size_t) T * C), y = make(co, mo, (size_t) T * 3072 * 4);
            co.mv_blocks(ty, W.c, 3072, C, x.c, y.c, T);
            mo.mv_blocks(ty, W.m, 3072, C, x.m, y.m, T);
            mo.sync();
            const std::string n = std::string("mv_blocks ") + (ty == mref::kQ8_0 ? "Q8_0" : "NVFP4") + " T" + std::to_string(T);
            cmp(n.c_str(), y.c.as<float>(), y.m.as<float>(), (size_t) T * 3072, tol);
        }
    {   // (a partial tile both ways: 200 rows, 45 tokens)
        const int N = 200, T = 45;
        Pair W = blocks(co, mo, mref::kQ8_0, N, C), x = f32s(co, mo, (size_t) T * C), y = make(co, mo, (size_t) T * N * 4);
        co.mv_blocks(mref::kQ8_0, W.c, N, C, x.c, y.c, T);
        mo.mv_blocks(mref::kQ8_0, W.m, N, C, x.m, y.m, T);
        mo.sync();
        cmp("mv_blocks Q8_0 N200 T45", y.c.as<float>(), y.m.as<float>(), (size_t) T * N, tol);
    }
    {
        const int E = 128, T = 3;
        Pair W = f16s(co, mo, (size_t) E * C, 0.05f), x = f32s(co, mo, (size_t) T * C), y = make(co, mo, T * E * 4);
        co.mv_f16(W.c, E, C, x.c, y.c, T);
        mo.mv_f16(W.m, E, C, x.m, y.m, T);
        mo.sync();
        cmp("mv_f16 T3", y.c.as<float>(), y.m.as<float>(), (size_t) T * E, tol);
        co.mv_f16(W.c, E, C, x.c, y.c, 1);   // (one token: the row-a-simdgroup kernel)
        mo.mv_f16(W.m, E, C, x.m, y.m, 1);
        mo.sync();
        cmp("mv_f16 T1", y.c.as<float>(), y.m.as<float>(), (size_t) E, tol);
    }
    for (int N : {128, 20}) {   // (a chunk's F16 rows on the tiles: the router's 128, a sink's head count)
        const int T = 11;
        Pair W = f16s(co, mo, (size_t) N * C, 0.05f), x = f32s(co, mo, (size_t) T * C), y = make(co, mo, T * N * 4);
        co.mv_f16(W.c, N, C, x.c, y.c, T);
        mo.mv_f16(W.m, N, C, x.m, y.m, T);
        mo.sync();
        cmp(("mv_f16 T11 N" + std::to_string(N)).c_str(), y.c.as<float>(), y.m.as<float>(), (size_t) T * N, tol);
    }
    {
        Pair W = blocks(co, mo, mref::kQ8_0, 40, C), y = make(co, mo, 3 * C * 4);
        const int ids[3] = {17, 3, 39};
        co.emb_rows(mref::kQ8_0, W.c, ids, 3, C, y.c);
        mo.emb_rows(mref::kQ8_0, W.m, ids, 3, C, y.m);
        mo.sync();
        cmp("emb_rows Q8_0", y.c.as<float>(), y.m.as<float>(), 3 * C, 0);
    }
    {
        Pair x = f32s(co, mo, 3 * C), w = f32s(co, mo, C), y = make(co, mo, 3 * C * 4);
        co.rms(x.c, w.c, 3, C, 1e-5f, y.c);
        mo.rms(x.m, w.m, 3, C, 1e-5f, y.m);
        mo.sync();
        cmp("rms", y.c.as<float>(), y.m.as<float>(), 3 * C, tol);
    }
    {   // the residuals: 5 states of a 4-row chunk (3 tokens used), 4 queries
        const int T = 3, Tm = 4;
        Pair st = f32s(co, mo, (size_t) 5 * Tm * C), q = f32s(co, mo, 4 * C, 0.2f), o = make(co, mo, 4 * T * C * 4);
        co.attn_res(st.c, (size_t) Tm * C * 4, 5, q.c, 4, C, 1e-6f, o.c, T);
        mo.attn_res(st.m, (size_t) Tm * C * 4, 5, q.m, 4, C, 1e-6f, o.m, T);
        mo.sync();
        cmp("attn_res T3", o.c.as<float>(), o.m.as<float>(), (size_t) 4 * T * C, tol);
    }
    for (int T : {3, 21}) {   // (21: 8 tokens a threadgroup)
        Pair x = f32s(co, mo, T * C), m = f32s(co, mo, T * C), Dw = f32s(co, mo, (size_t) R * 2 * C, 0.02f);
        Pair Fw = f32s(co, mo, (size_t) R * C, 0.05f), Gw = f32s(co, mo, (size_t) R * C, 0.05f), g = make(co, mo, T * R * 4);
        Pair y = make(co, mo, T * C * 4);
        co.loop_gate(x.c, m.c, Dw.c, Fw.c, Gw.c, C, R, 1e-6f, g.c, y.c, T);
        mo.loop_gate(x.m, m.m, Dw.m, Fw.m, Gw.m, C, R, 1e-6f, g.m, y.m, T);
        mo.sync();
        cmp(("loop_gate T" + std::to_string(T)).c_str(), y.c.as<float>(), y.m.as<float>(), T * C, tol);
        co.loop_gate(x.c, m.c, Dw.c, Fw.c, Gw.c, C, R, 1e-6f, g.c, x.c, T);   // (in place, as the engine runs it)
        mo.loop_gate(x.m, m.m, Dw.m, Fw.m, Gw.m, C, R, 1e-6f, g.m, x.m, T);
        mo.sync();
        cmp("loop_gate in place", x.c.as<float>(), x.m.as<float>(), T * C, tol);
    }
    // prep + attention over the cache: positions 0..N-1 written by the CPU a chunk at a time, then the last chunk's
    // prep on both and the attention of that chunk and of one token after it
    for (int cm = 0; cm < 2; ++cm)   // (a chunk of 6: the split kernel; of 46: the matrices)
    for (int full = 0; full < 2; ++full) {
        const int Tc = 6 + 40 * cm, cap = full ? 3000 : 1024 + Tc, N = full ? 2900 : 1500, window = full ? (1 << 30) : 1024;
        const int ext = 1024, ring = full ? 0 : cap;
        Pair kc = make(co, mo, (size_t) cap * KV * D * 2), vc = make(co, mo, (size_t) cap * KV * D * 2);
        Pair sw = f16s(co, mo, (size_t) H * C, 0.02f), x = f32s(co, mo, (size_t) Tc * C);
        Pair sink = make(co, mo, Tc * H * 4), q = make(co, mo, Tc * H * D * 4), r = make(co, mo, Tc * H * d_rel * 4);
        Pair kin = make(co, mo, Tc * KV * D * 4), vin = make(co, mo, Tc * KV * D * 4);
        Pair qcl = f32s(co, mo, H * D, 1.5f), rcl = f32s(co, mo, H * d_rel, 1.5f);
        auto fill = [&](Pair& p, size_t n, float sc) { for (size_t i = 0; i < n; ++i) p.c.as<float>()[i] = p.m.as<float>()[i] = rnd(sc); };
        for (int p0 = 0; p0 < N - Tc; p0 += Tc) {
            const int T = std::min(Tc, N - Tc - p0);
            fill(kin, (size_t) T * KV * D, 3), fill(vin, (size_t) T * KV * D, 1), fill(q, (size_t) T * H * D, 0.1f);
            fill(r, (size_t) T * H * d_rel, 0.3f);
            co.prep_qkv_r(x.c, q.c, qcl.c, kin.c, kc.c, vin.c, vc.c, r.c, rcl.c, p0, T, H, KV, D, d_rel, 2.5f, 3.0f,
                          1e-5f, full, 0.3f, 256.0f, ring, sw.c, C, sink.c);
        }
        std::memcpy(kc.m.p, kc.c.p, kc.c.bytes);
        std::memcpy(vc.m.p, vc.c.p, vc.c.bytes);
        const int pos0 = N - Tc;
        fill(kin, (size_t) Tc * KV * D, 3), fill(vin, (size_t) Tc * KV * D, 1), fill(q, (size_t) Tc * H * D, 0.1f);
        fill(r, (size_t) Tc * H * d_rel, 0.3f);
        co.prep_qkv_r(x.c, q.c, qcl.c, kin.c, kc.c, vin.c, vc.c, r.c, rcl.c, pos0, Tc, H, KV, D, d_rel, 2.5f, 3.0f,
                      1e-5f, full, 0.3f, 256.0f, ring, sw.c, C, sink.c);
        mo.prep_qkv_r(x.m, q.m, qcl.m, kin.m, kc.m, vin.m, vc.m, r.m, rcl.m, pos0, Tc, H, KV, D, d_rel, 2.5f, 3.0f,
                      1e-5f, full, 0.3f, 256.0f, ring, sw.m, C, sink.m);
        mo.sync();
        cmp(full ? "prep q (full)" : "prep q (sliding)", q.c.as<float>(), q.m.as<float>(), Tc * H * D, tol);
        cmp(full ? "prep r (full)" : "prep r (sliding)", r.c.as<float>(), r.m.as<float>(), Tc * H * d_rel, tol);
        cmp("prep sink", sink.c.as<float>(), sink.m.as<float>(), Tc * H, tol);
        cmp16("prep K cache", kc.c.as<uint16_t>(), kc.m.as<uint16_t>(), (size_t) cap * KV * D, 1e-3f);
        cmp16("prep V cache", vc.c.as<uint16_t>(), vc.m.as<uint16_t>(), (size_t) cap * KV * D, 1e-3f);
        std::memcpy(kc.m.p, kc.c.p, kc.c.bytes);   // (the one-ulp FP16 roundings out of the attention's check)
        std::memcpy(vc.m.p, vc.c.p, vc.c.bytes);
        std::memcpy(q.m.p, q.c.p, q.c.bytes);
        std::memcpy(r.m.p, r.c.p, r.c.bytes);
        std::memcpy(sink.m.p, sink.c.p, sink.c.bytes);
        Pair proj = f32s(co, mo, (size_t) ext * d_rel, 0.5f), o = make(co, mo, Tc * H * D * 4);
        const float qs = 1.0f / std::sqrt((float) D);
        for (int mode = 0; mode < 4; ++mode) {   // the chunk, its last token alone, a first token (one key), a first chunk
            const int p0 = mode == 0 ? pos0 : mode == 1 ? pos0 + Tc - 1 : 0, T = mode == 0 || mode == 3 ? Tc : 1;
            const size_t qo = mode == 1 ? (size_t) (Tc - 1) : 0;
            const Buf qc_ = Buf::sub(q.c, qo * H * D * 4), qm_ = Buf::sub(q.m, qo * H * D * 4);
            const Buf rc_ = Buf::sub(r.c, qo * H * d_rel * 4), rm_ = Buf::sub(r.m, qo * H * d_rel * 4);
            const Buf sc_ = Buf::sub(sink.c, qo * H * 4), sm_ = Buf::sub(sink.m, qo * H * 4);
            co.attention(qc_, rc_, proj.c, sc_, kc.c, vc.c, ring, H, KV, D, d_rel, p0, T, qs, ext, window, o.c);
            mo.attention(qm_, rm_, proj.m, sm_, kc.m, vc.m, ring, H, KV, D, d_rel, p0, T, qs, ext, window, o.m);
            mo.sync();
            const std::string n = std::string("attention T") + std::to_string(Tc) + (full ? " full" : " window") +
                                  (mode == 0 ? " chunk" : mode == 1 ? " token" : mode == 2 ? " 1 key" : " first chunk");
            cmp(n.c_str(), o.c.as<float>(), o.m.as<float>(), (size_t) T * H * D, 1e-4f);
        }
    }
    {
        Pair o = f32s(co, mo, H * D), g = f32s(co, mo, H * D, 3);
        co.gate_mul(o.c, g.c, H * D);
        mo.gate_mul(o.m, g.m, H * D);
        mo.sync();
        cmp("gate_mul", o.c.as<float>(), o.m.as<float>(), H * D, tol);
    }
    for (int T : {4, 40})   // (40: a thread a channel and token)
    for (int dyn = 0; dyn < 2; ++dyn) {
        const int Cc = dyn ? KV * D : C;
        Pair x = f32s(co, mo, T * Cc), h = f32s(co, mo, 3 * Cc), w = f32s(co, mo, 4 * Cc), dy = f32s(co, mo, T * KV * 4);
        Pair res = f32s(co, mo, T * Cc), y = make(co, mo, T * Cc * 4);
        co.conv4(x.c, h.c, w.c, dyn ? dy.c : Buf{}, KV, T, Cc, dyn ? Buf{} : res.c, y.c);
        mo.conv4(x.m, h.m, w.m, dyn ? dy.m : Buf{}, KV, T, Cc, dyn ? Buf{} : res.m, y.m);
        mo.sync();
        cmp(((dyn ? "conv4 dyn T" : "conv4 res T") + std::to_string(T)).c_str(), y.c.as<float>(), y.m.as<float>(), T * Cc, tol);
        cmp("conv4 history", h.c.as<float>(), h.m.as<float>(), 3 * Cc, 0);
    }
    // the MoE: route, experts, combine - a token (per-slot kernels) and a chunk (by expert)
    for (int ty : {mref::kNVFP4, mref::kQ8_0})
        for (int T : {1, 9, 100}) {   // (100: about 50 picks an expert, two tiles of them)
            const int E = 16;
            const size_t gu_rb = mref::row_bytes(ty, C), gu_per = 2 * F * gu_rb, dn_per = C * mref::row_bytes(ty, F);
            Pair gu = blocks(co, mo, ty, 2 * F * E, C), dn = blocks(co, mo, ty, C * E, F);
            Pair lg = f32s(co, mo, (size_t) T * E, 4), pb = f32s(co, mo, E, 0.1f), gs = f32s(co, mo, E, 1), ds = f32s(co, mo, E, 1);
            Pair x = f32s(co, mo, (size_t) T * C, 0.5f), hist = f32s(co, mo, 3 * C), cw = f32s(co, mo, 4 * C), res = f32s(co, mo, T * C);
            Pair top = make(co, mo, T * K * 4), wg = make(co, mo, T * K * 4), wt = make(co, mo, T * K * 4), sgu = make(co, mo, T * K * 4);
            Pair h16 = make(co, mo, (size_t) T * K * F * 2), y32 = make(co, mo, (size_t) T * K * C * 4), out = make(co, mo, T * C * 4);
            auto args = [&](bool m) {
                auto P = [&](const Pair& p) { return m ? p.m : p.c; };
                metal::MoeArgs a;
                a.logits = P(lg), a.probs_b = P(pb), a.gu_scale = P(gs), a.dn_scale = P(ds);
                a.gu = P(gu).p, a.dn = P(dn).p, a.gu_per = gu_per, a.dn_per = dn_per, a.gu_rb = gu_rb;
                a.tygu = a.tydn = ty, a.E = E, a.K = K, a.C = C, a.F = F, a.T = T;
                a.route_scale = 8.0f, a.gcap = 4.0f, a.ucap = 25.0f;
                a.x = P(x), a.top = P(top), a.wgt = P(wg), a.wt = P(wt), a.sgu = P(sgu), a.h16 = P(h16), a.y32 = P(y32);
                a.hist = P(hist), a.conv_w = P(cw), a.res = P(res), a.out = P(out);
                return a;
            };
            co.moe(args(false));
            mo.moe(args(true));
            mo.sync();
            const std::string n = std::string("moe ") + (ty == mref::kNVFP4 ? "NVFP4" : "Q8_0") + " T" + std::to_string(T);
            bool same = std::memcmp(top.c.p, top.m.p, (size_t) T * K * 4) == 0;
            ++g_checks;
            if (!same) ++g_fail;
            std::printf("%s %s picks\n", same ? "ok  " : "FAIL", n.c_str());
            if (!same)
                for (int k = 0; k < K; ++k) std::printf("  pick %d: CPU %d %.4f, Metal %d %.4f\n", k, top.c.as<int>()[k],
                                                        wg.c.as<float>()[k], top.m.as<int>()[k], wg.m.as<float>()[k]);
            cmp16((n + " h").c_str(), h16.c.as<uint16_t>(), h16.m.as<uint16_t>(), (size_t) T * K * F, 2e-3f);
            cmp((n + " out").c_str(), out.c.as<float>(), out.m.as<float>(), (size_t) T * C, 1e-4f);
            cmp((n + " history").c_str(), hist.c.as<float>(), hist.m.as<float>(), 3 * C, 1e-4f);
        }
    {
        const size_t n = 200058;
        Pair x = f32s(co, mo, n, 40);
        co.softcap(x.c, n, 30);
        mo.softcap(x.m, n, 30);
        mo.sync();
        cmp("softcap", x.c.as<float>(), x.m.as<float>(), n, 1e-6f);
        x.m.as<float>()[123457] = x.c.as<float>()[123457] = 31.0f;   // (a tie at the top: the lower index wins)
        x.m.as<float>()[150001] = x.c.as<float>()[150001] = 31.0f;
        const int a = co.argmax(x.c, n), b = mo.argmax(x.m, n);
        ++g_checks;
        if (a != b || a != 123457) ++g_fail;
        std::printf("%s argmax %d / %d\n", a == b && a == 123457 ? "ok  " : "FAIL", a, b);
    }
}

// the whole engine: Metal ops against CPU ops on the synthetic model
void engine(mtl::Context& ctx) {
    const std::string path = (std::filesystem::temp_directory_path() / "ik2_metal_kernels_synth.gguf").string();
    std::string err;
    ik2_synth::write_model(path, err);
    if (!err.empty()) { std::printf("FAIL synth: %s\n", err.c_str()); ++g_fail; return; }
    auto run = [&](bool gpu, int n_prompt, int chunk = 1) {
        metal::ModelFile f;
        metal::Ik2Config c;
        if (!f.open(path, err) || !metal::parse_config(f, c, err)) { std::printf("FAIL open: %s\n", err.c_str()); ++g_fail; return metal::Engine::Out{}; }
        metal::CpuOps co;
        metal::MetalOps mo(ctx);
        if (gpu) mo.wrap_mapping(f.mapped(), f.mapped_bytes(), f.mapped_bytes());
        metal::Engine e;
        if (!e.load(f, c, 40, gpu ? (metal::Ops&) mo : (metal::Ops&) co, err, chunk)) { std::printf("FAIL load: %s\n", err.c_str()); ++g_fail; return metal::Engine::Out{}; }
        std::vector<int> ids = {7, 13, 29, 3, 3, 41, 8, 0, 19, 22, 5, 6, 30, 31, 2, 17, 9, 11, 25, 40};
        ids.resize((size_t) n_prompt);
        return e.generate(ids, n_prompt == 1 ? 0 : 8, true);
    };
    for (int np : {1, 3}) {   // (the random synthetic weights amplify the kernels' last-bit sums and FP16 h roundings)
        const auto a = run(false, np), b = run(true, np);
        cmp(np == 1 ? "engine logits, 1 token" : "engine logits, 3 + 8 tokens", a.last_logits.data(),
            b.last_logits.data(), a.last_logits.size(), np == 1 ? 1e-3f : 1e-2f);
    }
    const auto a = run(false, 20), b = run(true, 20);
    {   // the prompt in chunks of 7 (Metal: the by-expert kernels) gives the token-at-a-time logits
        const auto cc = run(false, 20, 7), mc = run(true, 20, 7);
        cmp("engine CPU chunked vs a token at a time", a.last_logits.data(), cc.last_logits.data(), a.last_logits.size(), 1e-5f);
        cmp("engine Metal chunked vs CPU", a.last_logits.data(), mc.last_logits.data(), a.last_logits.size(), 2e-2f);
        ++g_checks;
        if (cc.tokens != a.tokens || mc.tokens != a.tokens) ++g_fail;
        std::printf("%s engine chunked greedy tokens\n", cc.tokens == a.tokens && mc.tokens == a.tokens ? "ok  " : "FAIL");
    }
    ++g_checks;
    const bool same = a.tokens == b.tokens && !a.tokens.empty();
    if (!same) ++g_fail;
    std::printf("%s engine greedy tokens (CPU", same ? "ok  " : "FAIL");
    for (int t : a.tokens) std::printf(" %d", t);
    std::printf(" | Metal");
    for (int t : b.tokens) std::printf(" %d", t);
    std::printf(")\n");
    if (a.last_logits.size() == b.last_logits.size() && !a.last_logits.empty())
        cmp("engine logits, 20 + 8 tokens", a.last_logits.data(), b.last_logits.data(), a.last_logits.size(), 2e-2f);
}

}  // namespace

// --bench: the decode's big reads at Inkling-2-Mini's shapes, GPU time and bytes a second (random weights)
void bench(metal::MetalOps& mo) {
    metal::CpuOps co;
    const int C = 2304, F = 1152, K = 8, E = 128;
    auto timeit = [&](const char* what, double bytes, auto&& fn) {
        const double w0 = mtl::now_s();
        while (mtl::now_s() - w0 < 0.4) {   // (out of the GPU's idle clocks first)
            for (int i = 0; i < 20; ++i) fn();
            mo.sync();
        }
        const double g0 = mo.gpu_seconds();
        const int reps = 50;
        for (int i = 0; i < reps; ++i) fn();
        mo.sync();
        const double s = (mo.gpu_seconds() - g0) / reps;
        std::printf("bench %-34s %8.1f us  %6.1f GB/s\n", what, s * 1e6, bytes / s / 1e9);
    };
    for (int ty : {mref::kQ8_0, mref::kNVFP4}) {
        Pair W = blocks(co, mo, ty, 3072, C), x = f32s(co, mo, C), y = make(co, mo, 3072 * 4);
        timeit(ty == mref::kQ8_0 ? "mv Q8_0 3072x2304" : "mv NVFP4 3072x2304", (double) mref::row_bytes(ty, C) * 3072,
               [&] { mo.mv_blocks(ty, W.m, 3072, C, x.m, y.m, 1); });
    }
    for (int T : {128, 512}) {   // (a prompt chunk's product on the tiles)
        Pair W = blocks(co, mo, mref::kQ8_0, 3072, C), x = f32s(co, mo, (size_t) T * C), y = make(co, mo, (size_t) T * 3072 * 4);
        const std::string n = "mm Q8_0 3072x2304 T" + std::to_string(T);
        timeit(n.c_str(), (double) mref::row_bytes(mref::kQ8_0, C) * 3072, [&] { mo.mv_blocks(mref::kQ8_0, W.m, 3072, C, x.m, y.m, T); });
    }
    {
        Pair W = blocks(co, mo, mref::kQ8_0, 200064, C), x = f32s(co, mo, C), y = make(co, mo, 200064 * 4);
        timeit("mv Q8_0 head 200064x2304", (double) mref::row_bytes(mref::kQ8_0, C) * 200064,
               [&] { mo.mv_blocks(mref::kQ8_0, W.m, 200064, C, x.m, y.m, 1); });
    }
    {   // a 512-token chunk's loop gate
        const int T = 512, R = 64;
        Pair x = f32s(co, mo, (size_t) T * C), m = f32s(co, mo, (size_t) T * C), Dw = f32s(co, mo, (size_t) R * 2 * C, 0.02f);
        Pair Fw = f32s(co, mo, (size_t) R * C, 0.05f), Gw = f32s(co, mo, (size_t) R * C, 0.05f), g = make(co, mo, T * R * 4);
        Pair y = make(co, mo, (size_t) T * C * 4);
        timeit("loop_gate T512", (double) T * C * 12, [&] { mo.loop_gate(x.m, m.m, Dw.m, Fw.m, Gw.m, C, R, 1e-6f, g.m, y.m, T); });
    }
    {   // a 512-token chunk's attention at 4096 (a full layer: 4608 keys)
        const int H = 24, KV = 8, D = 128, T = 512, cap = 8192, pos0 = 4096;
        Pair kc = f16s(co, mo, (size_t) cap * KV * D), vc = f16s(co, mo, (size_t) cap * KV * D);
        Pair q = f32s(co, mo, (size_t) T * H * D, 0.1f), r = f32s(co, mo, (size_t) T * H * 16, 0.3f);
        Pair proj = f32s(co, mo, 1024 * 16, 0.5f), sink = f32s(co, mo, T * H), o = make(co, mo, (size_t) T * H * D * 4);
        timeit("attention T512 at 4096", (double) (pos0 + T) * KV * D * 4, [&] {
            mo.attention(q.m, r.m, proj.m, sink.m, kc.m, vc.m, 0, H, KV, D, 16, pos0, T, 0.088f, 1024, 1 << 30, o.m);
        });
    }
    for (int ty : {mref::kNVFP4, mref::kQ8_0}) {
        const size_t gu_rb = mref::row_bytes(ty, C), gu_per = 2 * F * gu_rb, dn_per = C * mref::row_bytes(ty, F);
        Pair gu = blocks(co, mo, ty, 2 * F * E, C), dn = blocks(co, mo, ty, C * E, F);
        for (int T : {1, 128, 512}) {
            Pair lg = f32s(co, mo, (size_t) T * E, 4), pb = f32s(co, mo, E, 0.1f), gs = f32s(co, mo, E, 1), ds = f32s(co, mo, E, 1);
            Pair x = f32s(co, mo, (size_t) T * C, 0.5f), hist = f32s(co, mo, 3 * C), cw = f32s(co, mo, 4 * C), res = f32s(co, mo, T * C);
            Pair top = make(co, mo, T * K * 4), wg = make(co, mo, T * K * 4), wt = make(co, mo, T * K * 4), sgu = make(co, mo, T * K * 4);
            Pair h16 = make(co, mo, (size_t) T * K * F * 2), y32 = make(co, mo, (size_t) T * K * C * 4), out = make(co, mo, T * C * 4);
            metal::MoeArgs a;
            a.logits = lg.m, a.probs_b = pb.m, a.gu_scale = gs.m, a.dn_scale = ds.m;
            a.gu = gu.m.p, a.dn = dn.m.p, a.gu_per = gu_per, a.dn_per = dn_per, a.gu_rb = gu_rb;
            a.tygu = a.tydn = ty, a.E = E, a.K = K, a.C = C, a.F = F, a.T = T;
            a.route_scale = 8.0f, a.gcap = 4.0f, a.ucap = 25.0f;
            a.x = x.m, a.top = top.m, a.wgt = wg.m, a.wt = wt.m, a.sgu = sgu.m, a.h16 = h16.m, a.y32 = y32.m;
            a.hist = hist.m, a.conv_w = cw.m, a.res = res.m, a.out = out.m;
            const double bytes = T == 1 ? (double) K * (gu_per + dn_per) : (double) E * (gu_per + dn_per);
            const std::string n = std::string("moe ") + (ty == mref::kNVFP4 ? "NVFP4" : "Q8_0") + " T" + std::to_string(T);
            timeit(n.c_str(), bytes, [&] { mo.moe(a); });
        }
    }
}

int main(int argc, char** argv) {
    mtl::Context ctx;
    std::printf("device: %s\n", ctx.device_name().c_str());
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        metal::MetalOps mo(ctx);
        bench(mo);
        return 0;
    }
    {
        metal::MetalOps mo(ctx);
        kernels(mo);
    }
    engine(ctx);
    std::printf("ik2_metal_kernels_test: %d checks, %d failed%s\n", g_checks, g_fail, g_fail ? " - FAILED" : "");
    return g_fail ? 1 : 0;
}
