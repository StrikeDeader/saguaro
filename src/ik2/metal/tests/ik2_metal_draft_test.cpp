// src/ik2/metal/tests/ik2_metal_draft_test.cpp - the drafter's Metal ops against their CPU reference (ik2_metal_ref.hpp's
// drafter section via CpuOps) on random inputs at Inkling-2-Mini's drafter's shapes.  With IK2_DRAFT_TEST_MODEL (the
// Inkling-2-Mini GGUF) and IK2_DRAFT_TEST_GGUF (dspark-Inkling-2-Mini-Q8_0.gguf) also the whole drafter - its context
// from random taps, then a block of drafts - on the CPU ops and on Metal (that one maps the whole model: the GPU lock).
#include "ik2_metal_draft.hpp"
#include "ik2_metal_engine.hpp"
#include "mtl_ops.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using namespace ik2;
using metal::Buf;

namespace {

int g_fail = 0, g_checks = 0;
std::mt19937 g_rng(4321);
float rnd(float s = 1.0f) { return std::uniform_real_distribution<float>(-s, s)(g_rng); }

struct Pair { Buf c, m; };
Pair make(metal::CpuOps& co, metal::MetalOps& mo, size_t bytes) { return Pair{co.alloc(bytes), mo.alloc(bytes)}; }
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
void check(const char* what, bool ok, const std::string& more = "") {
    ++g_checks;
    if (!ok) ++g_fail;
    std::printf("%s %s%s\n", ok ? "ok  " : "FAIL", what, more.c_str());
}
void cmp(const char* what, const float* a, const float* b, size_t n, float tol) {
    double md = 0, ma = 0;
    for (size_t i = 0; i < n; ++i) md = std::fmax(md, std::fabs((double) a[i] - b[i])), ma = std::fmax(ma, std::fabs(a[i]));
    const double rel = md / (ma + 1e-30);
    char b2[96];
    std::snprintf(b2, sizeof b2, "  max|d| %.3g rel %.3g", md, rel);
    check(what, rel <= tol && std::isfinite(rel), b2);
}

}  // namespace

int main() {
    mtl::Context ctx;
    metal::MetalOps mo(ctx);
    metal::CpuOps co;
    const int C = 2304, H = 24, KV = 8, KD = KV * 128, R = 256, T = 8;

    {   // add, silu_mul
        const size_t n = (size_t) T * C;
        Pair a = f32s(co, mo, n), b = f32s(co, mo, n), y = make(co, mo, n * 4);
        co.add(a.c, b.c, y.c, n), mo.add(a.m, b.m, y.m, n), mo.sync();
        cmp("add", y.c.as<float>(), y.m.as<float>(), n, 1e-6f);
        co.silu_mul(a.c, b.c, y.c, n), mo.silu_mul(a.m, b.m, y.m, n), mo.sync();
        cmp("silu_mul", y.c.as<float>(), y.m.as<float>(), n, 1e-5f);
    }
    for (int pos0 : {0, 5000, 131000}) {   // rope at small and deep positions (an F32 angle's ulp: 0.008 rad at 131000)
        Pair x = f32s(co, mo, (size_t) T * H * 128);
        co.rope_neox(x.c, T, H, pos0, 1e6f), mo.rope_neox(x.m, T, H, pos0, 1e6f), mo.sync();
        cmp(("rope_neox at " + std::to_string(pos0)).c_str(), x.c.as<float>(), x.m.as<float>(), (size_t) T * H * 128, pos0 > 65536 ? 3e-3f : 2e-4f);
    }
    {   // mix_rms: 4 taps a stride apart, 37 rows
        const int rows = 37, stride = 64 * C;
        Pair x = f32s(co, mo, (size_t) 4 * stride, 3.0f), al = f32s(co, mo, 4), w = f32s(co, mo, C), y = make(co, mo, (size_t) rows * C * 4);
        for (int i = 0; i < 4; ++i) al.c.as<float>()[i] = al.m.as<float>()[i] = 0.1f + 0.2f * i;
        co.mix_rms(x.c, 4, stride, rows, C, al.c, w.c, 1e-6f, y.c), mo.mix_rms(x.m, 4, stride, rows, C, al.m, w.m, 1e-6f, y.m);
        mo.sync();
        cmp("mix_rms", y.c.as<float>(), y.m.as<float>(), (size_t) rows * C, 1e-5f);
    }
    {   // store_f16 across a ring's wrap
        const int cap = 64, n = 20;
        Pair src = f32s(co, mo, (size_t) n * KD), dst = make(co, mo, (size_t) cap * KD * 2);
        co.store_f16(src.c, n, KD, cap, 55, dst.c), mo.store_f16(src.m, n, KD, cap, 55, dst.m), mo.sync();
        check("store_f16 (ring wrap)", !std::memcmp(dst.c.p, dst.m.p, (size_t) cap * KD * 2));
    }
    for (int nc : {0, 700, 3000}) {   // draft_attn: a ring of 2048 read from k_lo, the block's 8 own keys
        const int cap = 2048, k_hi = 5000, k_lo = k_hi - nc;
        Pair q = f32s(co, mo, (size_t) T * H * 128), kc = f16s(co, mo, (size_t) cap * KD), vc = f16s(co, mo, (size_t) cap * KD);
        Pair kb = f32s(co, mo, (size_t) T * KD), vb = f32s(co, mo, (size_t) T * KD), o = make(co, mo, (size_t) T * H * 128 * 4);
        const int lo = nc > cap ? k_hi - cap : k_lo;
        co.draft_attn(q.c, kc.c, vc.c, cap, lo, k_hi, kb.c, vb.c, T, H, KV, 0.3f, o.c);
        mo.draft_attn(q.m, kc.m, vc.m, cap, lo, k_hi, kb.m, vb.m, T, H, KV, 0.3f, o.m);
        mo.sync();
        cmp(("draft_attn, " + std::to_string(k_hi - lo) + " context keys").c_str(), o.c.as<float>(), o.m.as<float>(),
            (size_t) T * H * 128, 1e-4f);
    }
    {   // the Markov head's cell: inputs (prev from the device), gates
        const int V = 1000;
        Pair st = f32s(co, mo, R), w1 = make(co, mo, (size_t) V * R * 2), tk = make(co, mo, 32), hid = f32s(co, mo, C);
        Pair f = f32s(co, mo, C), in = make(co, mo, (size_t) (2 * R + 2 * C) * 4);
        for (size_t i = 0; i < (size_t) V * R; ++i) {
            float v = rnd();
            uint32_t u;
            std::memcpy(&u, &v, 4);
            w1.c.as<uint16_t>()[i] = w1.m.as<uint16_t>()[i] = (uint16_t) (u >> 16);
        }
        tk.c.as<int>()[3] = tk.m.as<int>()[3] = 777;
        co.rnn_inputs(st.c, w1.c, tk.c, 3, hid.c, f.c, R, C, in.c), mo.rnn_inputs(st.m, w1.m, tk.m, 3, hid.m, f.m, R, C, in.m);
        mo.sync();
        cmp("rnn_inputs", in.c.as<float>(), in.m.as<float>(), 2 * R + 2 * C, 0);
        Pair pr = f32s(co, mo, 3 * R, 3.0f), b = f32s(co, mo, 3 * R), lat = make(co, mo, R * 4);
        co.rnn_gates(pr.c, b.c, R, st.c, lat.c), mo.rnn_gates(pr.m, b.m, R, st.m, lat.m), mo.sync();
        cmp("rnn_gates state", st.c.as<float>(), st.m.as<float>(), R, 1e-5f);
        cmp("rnn_gates latent", lat.c.as<float>(), lat.m.as<float>(), R, 1e-5f);
    }
    {   // fold_argmax over a vocabulary not a multiple of 4: greedy, then with the noise at a few temperatures
        const int V = 201019, ld = (V + 15) / 16 * 16;
        Pair W = make(co, mo, (size_t) R * ld), sc = f32s(co, mo, R), x = f32s(co, mo, R), base = f32s(co, mo, V, 4.0f);
        Pair bias = f32s(co, mo, V), tk = make(co, mo, 64);
        for (size_t i = 0; i < (size_t) R * ld; ++i) W.c.as<int8_t>()[i] = W.m.as<int8_t>()[i] = (int8_t) (g_rng() % 255 - 127);
        for (int r = 0; r < R; ++r) sc.c.as<float>()[r] = sc.m.as<float>()[r] = 0.002f;
        int same = 0, n = 0;
        for (float inv_t : {0.0f, 1.0f, 1.5f, 3.0f})
            for (int pos : {10, 99999}) {
                metal::Ops::Noise nz;
                nz.inv_t = inv_t, nz.cap = 30, nz.salt = 0x123456789abcdefull + (uint64_t) pos, nz.pos = pos;
                co.fold_argmax(W.c, ld, sc.c, x.c, base.c, bias.c, R, V, tk.c, 5, nz);
                mo.fold_argmax(W.m, ld, sc.m, x.m, base.m, bias.m, R, V, tk.m, 5, nz);
                mo.sync();
                same += tk.c.as<int>()[5] == tk.m.as<int>()[5], ++n;
            }
        check("fold_argmax (greedy and tempered + noise)", same == n, "  " + std::to_string(same) + " of " + std::to_string(n));
    }

    // ---- the whole drafter (opt-in: the real files)
    const char* mp = std::getenv("IK2_DRAFT_TEST_MODEL");
    const char* dp = std::getenv("IK2_DRAFT_TEST_GGUF");
    if (mp && dp) {
        std::string err;
        metal::ModelFile f;
        metal::Ik2Config c;
        if (!f.open(mp, err) || !metal::parse_config(f, c, err)) { std::printf("FAIL model: %s\n", err.c_str()); return 1; }
        size_t span = 0;
        for (const auto& kv : f.tensors) span = std::max(span, (size_t) kv.second.bytes);
        mo.wrap_mapping(f.mapped(), f.mapped_bytes(), span);
        metal::Engine ec, em;
        const int ctxn = 4096;
        if (!ec.load(f, c, ctxn, co, err, 512) || !em.load(f, c, ctxn, mo, err, 512)) { std::printf("FAIL load: %s\n", err.c_str()); return 1; }
        metal::Drafter dc, dm;
        if (!dc.load(dp, co, ec, ctxn, err, [](const void*, size_t, size_t) {}) ||
            !dm.load(dp, mo, em, ctxn, err, [&](const void* p, size_t b, size_t s) { mo.wrap_mapping(p, b, s); })) {
            std::printf("FAIL drafter: %s\n", err.c_str());
            return 1;
        }
        // random taps (4 x 300 rows), the context for positions 0 .. 299, f_rnn from the last
        const int m = 300;
        Pair taps = f32s(co, mo, (size_t) 4 * m * C, 2.0f);
        dc.write_context(taps.c, (size_t) m * C, 0, m, 0), dm.write_context(taps.m, (size_t) m * C, 0, m, 0);
        dc.set_f_rnn(taps.c, (size_t) m * C, m - 1), dm.set_f_rnn(taps.m, (size_t) m * C, m - 1);
        Pair ah = make(co, mo, (size_t) C * 4);
        ec.embed_row(1234, ah.c), em.embed_row(1234, ah.m);
        mo.sync();
        cmp("anchor row", ah.c.as<float>(), ah.m.as<float>(), C, 1e-5f);
        int oc[7], om[7];
        dc.propose(1234, ah.c, m, 7, oc), dm.propose(1234, ah.m, m, 7, om);
        std::string s = "  CPU";
        int same = 0;
        for (int i = 0; i < 7; ++i) s += " " + std::to_string(oc[i]);
        s += " | Metal";
        for (int i = 0; i < 7; ++i) s += " " + std::to_string(om[i]), same += oc[i] == om[i];
        check("drafter: 7 drafts, CPU ops vs Metal", same >= 6, s);
        for (int nd : {1, 2, 3, 7}) {   // (the time of a block of nd drafts on Metal)
            dm.propose(1234, ah.m, m, nd, om);
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < 20; ++r) dm.propose(1234, ah.m, m, nd, om);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20;
            std::printf("time: propose %d drafts %.2f ms\n", nd, ms);
        }
    }
    std::printf("ik2_metal_draft_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
