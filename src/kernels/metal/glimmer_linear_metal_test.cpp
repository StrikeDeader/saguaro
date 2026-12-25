// src/kernels/metal/glimmer_linear_metal_test.cpp - the Metal linear entries against the CPU arithmetic
// (glimmer_linear_body.inc in double) on random data.  `--compile` only builds every kernel and runs none.
#include "saguaro/kernels/glimmer_linear.hpp"

#include <string>

#include "saguaro/kernels/glimmer_linear_body.inc"

#include "saguaro_qfn/gpu/metal.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using namespace maya::kernels;
namespace gpu = strata::gpu;

static const char* const kSource =
#include "glimmer_linear_msl.inc"
    ;
static int g_checks = 0, g_fail = 0;
static std::mt19937 g_rng(20261224);
static float urand() { return std::uniform_real_distribution<float>(-1.0f, 1.0f)(g_rng); }
static std::vector<float> floats(size_t n) { std::vector<float> v(n); for (float& f : v) f = urand(); return v; }

static void must(gpu::Error e, const char* what) { if (e != gpu::kSuccess) throw std::runtime_error(std::string(what) + ": " + gpu::error_string(e)); }
struct Dev {   // a device copy of host bytes
    void* p = nullptr; size_t n;
    explicit Dev(size_t bytes, const void* src = nullptr) : n(bytes) {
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

// `mag[i]`: the size of the terms behind value i (a dot's sum of |products|), which is what rounding scales with.
static void close(const std::string& what, const std::vector<float>& got, const std::vector<float>& want,
                  const std::vector<float>& mag, double bar) {
    double worst = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double e = std::fabs((double) got[i] - want[i]) / (std::fabs((double) mag[i]) + 1e-30);
        worst = std::isfinite(e) ? std::max(worst, e) : INFINITY;
    }
    ++g_checks;
    const bool ok = got.size() == want.size() && worst <= bar;
    g_fail += !ok;
    std::printf("%-4s %-34s worst %.2e (bar %.0e)\n", ok ? "ok" : "FAIL", what.c_str(), worst, bar);
}
static std::vector<uint8_t> cpu_q81(const std::vector<float>& x) {
    std::vector<uint8_t> q(x.size() / 32 * 36);
    for (size_t b = 0; b < x.size() / 32; ++b) detail::quantize_q81_block(&x[b * 32], (detail::Q81Block*) &q[b * 36]);
    return q;
}
static void same(const std::string& what, const std::vector<uint8_t>& got, const std::vector<uint8_t>& want) {
    size_t bad = 0;
    for (size_t i = 0; i < want.size(); ++i) bad += got[i] != want[i];
    ++g_checks;
    g_fail += bad != 0;
    std::printf("%-4s %-34s %zu of %zu bytes differ\n", bad ? "FAIL" : "ok", what.c_str(), bad, want.size());
}

static std::vector<uint8_t> weights(int type, int64_t n_in, int64_t n_out) {
    std::vector<uint8_t> w(weight_bytes(type, n_in, n_out));
    if (type == kF32) for (size_t i = 0; i < w.size() / 4; ++i) { const float f = urand(); std::memcpy(&w[i * 4], &f, 4); }
    if (type == kF16) for (size_t i = 0; i < w.size() / 2; ++i) { const uint16_t h = f16_from_f32(urand()); std::memcpy(&w[i * 2], &h, 2); }
    if (type == kBF16) for (size_t i = 0; i < w.size() / 2; ++i) { const float f = urand(); std::memcpy(&w[i * 2], (const char*) &f + 2, 2); }
    if (type == kQ4_K) {
        for (uint8_t& b : w) b = (uint8_t) g_rng();
        for (size_t i = 0; i < w.size(); i += 144) {
            const uint16_t h[2] = {f16_from_f32(0.01f * urand()), f16_from_f32(0.01f * std::fabs(urand()))};
            std::memcpy(&w[i], h, 4);
        }
    }
    return w;
}

static void test_gemv(int type, int64_t n_in, int64_t n_out, int64_t rows) {
    const auto w = weights(type, n_in, n_out);
    std::vector<uint8_t> ref = w;   // the reference has no BF16: the same values as f32
    const int rt = type == kBF16 ? (int) kF32 : type;
    if (type == kBF16) {
        ref.assign(w.size() * 2, 0);
        for (size_t i = 0; i < w.size() / 2; ++i) std::memcpy(&ref[i * 4 + 2], &w[i * 2], 2);
    }
    const auto x = floats((size_t) (n_in * rows));
    const auto xq = cpu_q81(x);
    const size_t wr = weight_bytes(rt, n_in, 1), xr = q8_1_row_bytes(n_in);
    std::vector<float> want((size_t) (rows * n_out)), want_q(want), mag(want), wrow((size_t) n_in);
    for (int64_t o = 0; o < n_out; ++o) {
        detail::dequant_row(rt, &ref[(size_t) o * wr], wrow.data(), n_in);
        for (int64_t r = 0; r < rows; ++r) {
            const size_t at = (size_t) (r * n_out + o);
            want[at] = (float) detail::dot_f32_act(rt, &ref[(size_t) o * wr], n_in, &x[(size_t) (r * n_in)]);
            want_q[at] = (float) detail::dot_q81_act(rt, &ref[(size_t) o * wr], n_in, &xq[(size_t) r * xr]);
            double m = 0;
            for (int64_t i = 0; i < n_in; ++i) m += std::fabs((double) wrow[(size_t) i] * x[(size_t) (r * n_in + i)]);
            mag[at] = (float) m;
        }
    }
    Dev dw(w.size(), w.data()), dx(x), dq(xq.size(), xq.data()), y(want.size() * 4);
    const std::string tag = " t" + std::to_string(type) + " " + std::to_string(n_in) + "x" + std::to_string(n_out) + " rows " + std::to_string(rows);
    gemv(type, dw.p, dx.f(), y.f(), n_in, n_out, rows, nullptr);
    close("gemv" + tag, y.read<float>(), want, mag, 1e-6);
    gemv_q(type, dw.p, dq.p, y.f(), n_in, n_out, rows, nullptr);
    close("gemv_q" + tag, y.read<float>(), want_q, mag, 1e-6);
}

static std::vector<float> cpu_norm(const std::vector<float>& x, const float* w, float eps, size_t n) {
    std::vector<float> y(x.size());
    for (size_t r = 0; r < x.size(); r += n) {
        double ss = 0;
        for (size_t i = 0; i < n; ++i) ss += (double) x[r + i] * x[r + i];
        const float s = detail::rms_scale(detail::rms_mean(ss, (int64_t) n), eps);
        for (size_t i = 0; i < n; ++i) y[r + i] = detail::rms_elem(x[r + i], s, w ? w[i] : 1.0f);
    }
    return y;
}

static void test_small(int64_t n, int64_t rows) {
    const size_t N = (size_t) (n * rows);
    auto x = floats(N);
    std::fill(x.begin(), x.begin() + 32, 0.0f);   // an all-zero block
    const auto g = floats(N), w = floats((size_t) n), w2 = floats((size_t) n);
    const std::string tag = " " + std::to_string(n) + " rows " + std::to_string(rows);
    Dev dx(x), dg(g), dw(w), dw2(w2), y(N * 4), res(N * 4), q(N / 32 * 36);
    const std::vector<float> one(N, 1.0f);

    quantize_q8_1(dx.f(), q.p, n, rows, nullptr);
    same("quantize_q8_1" + tag, q.read<uint8_t>(), cpu_q81(x));

    std::vector<float> want(N);
    for (size_t i = 0; i < N; ++i) want[i] = detail::silu_f(8 * g[i]) * x[i];
    auto g8 = g;
    for (float& f : g8) f *= 8;
    Dev dg8(g8);
    swiglu(dg8.f(), dx.f(), y.f(), q.p, n, rows, nullptr);
    const auto act = y.read<float>();
    close("swiglu" + tag, act, want, want, 1e-6);
    same("swiglu's q8_1" + tag, q.read<uint8_t>(), cpu_q81(act));

    for (const float* wp : {(const float*) nullptr, w.data()}) {
        want = cpu_norm(x, wp, 1e-5f, (size_t) n);
        rms_norm(dx.f(), wp ? dw.f() : nullptr, 1e-5f, n, rows, y.f(), nullptr);
        close(std::string(wp ? "rms_norm" : "rms_norm, no weight") + tag, y.read<float>(), want, want, 1e-6);
    }
    auto r = cpu_norm(g, w.data(), 1e-6f, (size_t) n);
    for (size_t i = 0; i < N; ++i) r[i] += x[i];
    want = cpu_norm(r, w2.data(), 1e-5f, (size_t) n);
    sandwich(dg.f(), dx.f(), dw.f(), dw2.f(), 1e-6f, 1e-5f, res.f(), y.f(), q.p, n, rows, nullptr);
    const auto pre = y.read<float>();
    close("sandwich's residual" + tag, res.read<float>(), r, one, 1e-6);
    close("sandwich's pre-norm" + tag, pre, want, one, 2e-6);
    same("sandwich's q8_1" + tag, q.read<uint8_t>(), cpu_q81(pre));
}

int main(int argc, char** argv) try {
    if (argc > 1 && !std::strcmp(argv[1], "--compile")) {
        std::vector<std::string> fns = {"quantize_q8_1", "silu_mul", "rms_norm", "sandwich", "gemv_q4k", "mma_prep", "mma_q4k_t1", "mma_q4k_t3", "mma_bf16"};
        for (const char* t : {"0_true", "0_false", "1_true", "1_false", "12_false", "30_true", "30_false"}) for (int r = 1; r <= 8; ++r)
            fns.push_back(std::string("gemv_t") + t + "_r" + std::to_string(r));
        for (const std::string& f : fns) {
            std::string err;
            if (!gpu::metal::pipeline("glimmer_linear", kSource, f.c_str(), err)) { std::printf("FAIL %s: %s\n", f.c_str(), err.c_str()); return 1; }
        }
        std::printf("%zu kernels compile\n", fns.size());
        return 0;
    }
    for (int64_t rows : {1, 4, 8, 9, 16}) test_gemv(kQ4_K, 6656, 254, rows);
    for (int type : {(int) kF32, (int) kF16, (int) kBF16, (int) kQ4_K}) test_gemv(type, 256, 128, 3);
    for (int64_t rows : {1, 2, 13, 16}) test_gemv(kBF16, 6656, 74, rows);
    test_small(128, 3);
    test_small(6656, 16);
    std::printf("%d checks, %d failed\n", g_checks, g_fail);
    return g_fail != 0;
} catch (const std::exception& e) { std::printf("FAIL %s\n", e.what()); return 1; }
