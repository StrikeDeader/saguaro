// The Metal attention step against the CPU backend's (glm_attn_metal_ref.cpp) on random stores: the record bytes of every
// format must match exactly, the step's outputs to the goldens' 1e-5.  `--compile` builds the kernels and runs none.
#include "glimmer/kernels/glm_attn.hpp"

#include "saguaro_qfn/gpu/metal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

void cpu_append(const float* k, const float* v, const void* stores, bool ring, const int64_t* pos, const void* shapes);
void cpu_step(const float* q, const float* k, const float* v, const float* gate, const float* qw, const float* kw, const int64_t* pos,
              bool local, float base, float eps, void* stores, const void* shapes, int fmt, float* attn, float* gated, float* sig);

namespace gk = glimmer::kernels;
namespace mk = maya::kernels;
namespace gpu = strata::gpu;

static int g_checks = 0, g_fail = 0;
static std::mt19937 g_rng(20261225);
static std::vector<float> floats(size_t n) {
    std::normal_distribution<float> d;
    std::vector<float> v(n);
    for (float& f : v) f = d(g_rng);
    return v;
}
static void must(gpu::Error e, const char* what) { if (e != gpu::kSuccess) throw std::runtime_error(std::string(what) + ": " + gpu::error_string(e)); }
struct Dev {
    void* p = nullptr; size_t n;
    Dev(size_t bytes, const void* src) : n(bytes) {
        must(gpu::malloc_device(&p, n), "malloc_device");
        if (src) must(gpu::memcpy_sync(p, src, n, gpu::kHostToDevice), "upload");
    }
    explicit Dev(const std::vector<float>& v) : Dev(v.size() * 4, v.data()) {}
    Dev(const Dev&) = delete;
    ~Dev() { gpu::free_device(p); }
    template <class T> std::vector<T> read() const {
        std::vector<T> v(n / sizeof(T));
        must(gpu::memcpy_sync(v.data(), p, n, gpu::kDeviceToHost), "download");
        return v;
    }
    float* f() const { return (float*) p; }
};
template <class T> struct Pin {
    T* p = nullptr;
    explicit Pin(size_t n) { must(gpu::malloc_host(&p, n * sizeof(T)), "malloc_host"); }
    Pin(const Pin&) = delete;
    ~Pin() { gpu::free_host(p); }
};
static void report(bool ok, const std::string& what, const std::string& how) {
    ++g_checks;
    g_fail += !ok;
    std::printf("%-4s %-52s %s\n", ok ? "ok" : "FAIL", what.c_str(), how.c_str());
}
static void close(const std::string& what, const std::vector<float>& got, const std::vector<float>& want, double bar) {
    double worst = 0, top = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double e = std::fabs((double) got[i] - want[i]);
        worst = std::isfinite(e) ? std::max(worst, e) : INFINITY;
        top = std::max(top, (double) std::fabs(want[i]));
    }
    char b[80];
    std::snprintf(b, sizeof b, "worst %.2e of %.2f (bar %.0e)", worst, top, bar);
    report(worst <= bar && top > 0, what, b);
}
static void same(const std::string& what, const std::vector<uint8_t>& got, const std::vector<uint8_t>& want) {
    size_t bad = 0;
    for (size_t i = 0; i < want.size(); ++i) bad += got[i] != want[i];
    report(bad == 0, what, std::to_string(bad) + " of " + std::to_string(want.size()) + " bytes differ");
}

// One layer's stores for `rows` conversations, on the CPU and on the GPU, filled alike through the CPU's append.
struct Stores {
    bool local; int fmt; mk::GlmAttnShapes s; int64_t cells, window;
    std::vector<std::vector<uint8_t>> k, v;
    std::vector<std::unique_ptr<Dev>> dk, dv;
    std::vector<gk::GlmRingStore> cr, gr;
    std::vector<gk::GlmGlobalStore> cg, gg;

    Stores(bool local_, int fmt_, const mk::GlmAttnShapes& sh, const std::vector<int64_t>& pos, int64_t window_)
        : local(local_), fmt(fmt_), s(sh), cells(local_ ? window_ + 16 : *std::max_element(pos.begin(), pos.end()) + 1), window(window_) {
        const size_t bytes = (size_t) (cells * gk::glm_span_stride(s, fmt));
        k.assign((size_t) s.rows, std::vector<uint8_t>(bytes));
        v = k;
        for (size_t r = 0; r < k.size(); ++r) {
            cr.push_back({k[r].data(), v[r].data(), cells, window, fmt});
            cg.push_back({k[r].data(), v[r].data(), k[r].data(), v[r].data(), 0, cells, 0, 0, fmt});
        }
        mk::GlmAttnShapes one = s;
        one.rows = 1;
        for (size_t r = 0; r < k.size(); ++r)
            for (int64_t p = std::max<int64_t>(0, pos[r] - cells + 1); p < pos[r]; ++p) {
                const auto a = floats((size_t) (s.n_kv * s.head_dim)), b = floats((size_t) (s.n_kv * s.head_dim));
                cpu_append(a.data(), b.data(), local ? (const void*) &cr[r] : (const void*) &cg[r], local, &p, &one);
                cg[r].n = p + 1;
            }
        for (size_t r = 0; r < k.size(); ++r) {
            dk.push_back(std::make_unique<Dev>(bytes, k[r].data()));
            dv.push_back(std::make_unique<Dev>(bytes, v[r].data()));
            gr.push_back({dk[r]->p, dv[r]->p, cells, window, fmt});
            gg.push_back({dk[r]->p, dv[r]->p, dk[r]->p, dv[r]->p, 0, cells, 0, cg[r].n, fmt});
        }
    }
};

static void test(const std::string& name, bool local, int fmt, mk::GlmAttnShapes s, std::vector<int64_t> pos, int64_t window, bool pinned) {
    s.rows = (int64_t) pos.size();
    const size_t R = pos.size(), Q = R * (size_t) (s.n_heads * s.head_dim), K = R * (size_t) (s.n_kv * s.head_dim);
    const auto q = floats(Q), k = floats(K), v = floats(K), gate = floats(Q);
    auto qw = floats((size_t) s.head_dim), kw = qw;
    for (float& f : qw) f = 1.0f + 0.1f * f;
    for (float& f : kw) f = 1.0f - 0.1f * f;
    Dev dq(q), dk(k), dv(v), dg(gate), dqw(qw), dkw(kw), qn(Q * 4, nullptr), kn(K * 4, nullptr), attn(Q * 4, nullptr), gated(Q * 4, nullptr),
        sig(Q * 4, nullptr);
    Pin<int64_t> pp(R);
    std::copy(pos.begin(), pos.end(), pp.p);
    const size_t units = R * (size_t) s.n_kv;
    Dev views(units * sizeof(mk::GlmKvView), nullptr), plan(R * sizeof(gk::GlmAppendPlan), nullptr),
        part((size_t) mk::glimmer_attn_partials_elems(s.rows, s.n_kv, mk::kGlmMaxSplits, s.gqa(), s.head_dim) * 4, nullptr);
    Pin<mk::GlmKvView> vh(units);
    Pin<gk::GlmAppendPlan> ph(R);
    std::vector<mk::GlmKvView> vh2(units);
    std::vector<gk::GlmAppendPlan> ph2(R);
    gk::GlmStepBufs b;
    b.q_normed = qn.f(), b.k_normed = kn.f(), b.partials = part.f();
    b.views = (mk::GlmKvView*) views.p, b.plan = (gk::GlmAppendPlan*) plan.p;
    b.views_host = pinned ? vh.p : vh2.data(), b.plan_host = pinned ? ph.p : ph2.data();

    {   // the append alone: the same floats must give the same bytes
        Stores a(local, fmt, s, pos, window);
        cpu_append(k.data(), v.data(), local ? (const void*) a.cr.data() : (const void*) a.cg.data(), local, pos.data(), &s);
        if (local) gk::glm_ring_append(dk.f(), dv.f(), a.gr.data(), pp.p, s, b.plan, b.plan_host, nullptr);
        else gk::glm_global_append(dk.f(), dv.f(), a.gg.data(), pp.p, s, b.plan, b.plan_host, nullptr);
        std::vector<uint8_t> got, want;
        for (size_t r = 0; r < R; ++r)
            for (int side = 0; side < 2; ++side) {
                const auto g = (side ? a.dv : a.dk)[r]->read<uint8_t>();
                got.insert(got.end(), g.begin(), g.end());
                want.insert(want.end(), (side ? a.v : a.k)[r].begin(), (side ? a.v : a.k)[r].end());
            }
        same(name + ", append", got, want);
    }
    Stores st(local, fmt, s, pos, window);
    std::vector<float> wa(Q), wg(Q), ws(Q);
    cpu_step(q.data(), k.data(), v.data(), gate.data(), qw.data(), kw.data(), pos.data(), local, 500000.0f, 1e-5f,
             local ? (void*) st.cr.data() : (void*) st.cg.data(), &s, fmt, wa.data(), wg.data(), ws.data());
    gk::glm_attn_decode_step(dq.f(), dk.f(), dv.f(), dg.f(), dqw.f(), dkw.f(), pp.p, local, 500000.0f, 1e-5f, st.gr.data(), st.gg.data(), s,
                             fmt, 0, b, attn.f(), gated.f(), sig.f(), nullptr);
    const double bar = fmt == gk::kGlmKvInt4G32 && s.head_dim == 128 ? 1e-3 : 1e-5;   // (the shared tiles hold INT4 records' values as FP16)
    close(name + ", attention", attn.read<float>(), wa, bar);
    close(name + ", gated", gated.read<float>(), wg, bar);
    close(name + ", sigmoid", sig.read<float>(), ws, 1e-5);
}

int main(int argc, char** argv) try {
    if (argc > 1 && !std::strcmp(argv[1], "--compile")) {
        const char* const shared =
#include "../../../src/kernels/metal/glimmer_attn_msl.inc"
            ;
        const char* const own =
#include "../kernels/glm_attn_msl.inc"
            ;
        std::vector<std::string> fns = {"qk_norm", "out_gate", "merge"};
        for (const char* f : {"0", "1", "2", "3"}) for (const char* d : {"1", "2", "4", "8"}) fns.push_back(std::string("decode_f") + f + "_d" + d);
        std::string err;
        for (const std::string& f : fns)
            if (!gpu::metal::pipeline("glimmer_attn", shared, f.c_str(), err)) throw std::runtime_error(f + ": " + err);
        for (const char* f : {"rope", "append"})
            if (!gpu::metal::pipeline("glm_attn", own, f, err)) throw std::runtime_error(std::string(f) + ": " + err);
        std::printf("%zu kernels compile\n", fns.size() + 2);
        return 0;
    }
    const mk::GlmAttnShapes big{0, 32, 2, 128}, tiny{0, 2, 1, 64};
    test("30B ring, wrapped, 3 rows", true, mk::kGlmKvF16, big, {2500, 100, 262143}, 2048, true);
    test("30B global INT4, 2 rows", false, gk::kGlmKvInt4G32, big, {5000, 40}, 0, true);
    test("30B global INT4, 16 rows", false, gk::kGlmKvInt4G32, big, {300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314, 315}, 0, true);
    test("30B first token", true, mk::kGlmKvF16, big, {0}, 2048, true);
    test("30B global, staging not pinned", false, gk::kGlmKvInt4G32, big, {77}, 0, false);
    for (int fmt = 0; fmt < 4; ++fmt) test("tiny ring, format " + std::to_string(fmt), true, fmt, tiny, {50, 7}, 32, true);
    test("head_dim 256, INT8", false, mk::kGlmKvInt8G32, {0, 6, 2, 256}, {90}, 0, true);
    std::printf("%d checks, %d failed\n", g_checks, g_fail);
    return g_fail != 0;
} catch (const std::exception& e) { std::printf("FAIL %s\n", e.what()); return 1; }
