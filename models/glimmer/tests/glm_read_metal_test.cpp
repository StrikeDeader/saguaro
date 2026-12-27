// The Metal prompt read (glm_read.hpp): the append's bytes against the store's own quantisers, the attention against the
// exact softmax over the stored records, the multiply against the decode's.  `--bench` times both at the 30B shapes.
#include "glimmer/kernels/glm_attn.hpp"
#include "glimmer/kernels/glm_read.hpp"

#include "saguaro/kernels/glimmer_linear.hpp"
#include "saguaro_qfn/gpu/metal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace gk = glimmer::kernels;
namespace mk = maya::kernels;
namespace gpu = strata::gpu;

static int g_checks = 0, g_fail = 0;
static std::mt19937 g_rng(7);
static void must(gpu::Error e) { if (e != gpu::kSuccess) throw std::runtime_error(gpu::error_string(e)); }
static std::vector<float> floats(size_t n) {
    std::normal_distribution<float> d;
    std::vector<float> v(n);
    for (float& f : v) f = d(g_rng);
    return v;
}
struct Dev {
    char* p = nullptr; size_t n;
    explicit Dev(size_t bytes) : n(bytes) { must(gpu::malloc_device((void**) &p, n)); }
    template <class T> explicit Dev(const std::vector<T>& v) : Dev(v.size() * sizeof(T)) { must(gpu::memcpy_sync(p, v.data(), n, gpu::kHostToDevice)); }
    Dev(const Dev&) = delete;
    ~Dev() { gpu::free_device(p); }
    template <class T> std::vector<T> read() const {
        std::vector<T> v(n / sizeof(T));
        must(gpu::memcpy_sync(v.data(), p, n, gpu::kDeviceToHost));
        return v;
    }
    float* f() const { return (float*) p; }
};
static void report(bool ok, const std::string& what, double x, double bar) {
    ++g_checks, g_fail += !ok;
    std::printf("%-4s %-52s %.2e (bar %.0e)\n", ok ? "ok" : "FAIL", what.c_str(), x, bar);
}
static double worst(const std::vector<float>& got, const std::vector<float>& want) {   // over the wanted RMS
    double mx = 0, ss = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double e = std::fabs((double) got[i] - want[i]);
        mx = std::isfinite(e) ? std::max(mx, e) : INFINITY, ss += (double) want[i] * want[i];
    }
    return mx / std::sqrt(ss / (double) want.size());
}

constexpr int64_t kHd = 128, kHeads = 32, kKv = 2;
static std::vector<uint8_t> records(const std::vector<float>& x, int fmt, int64_t rec) {
    std::vector<uint8_t> r(x.size() / kHd * (size_t) rec);
    for (size_t i = 0; i < x.size() / kHd; ++i) {
        uint8_t* const d = r.data() + i * (size_t) rec;
        if (fmt == gk::kGlmKvInt4G32)
            for (int64_t g = 0; g < kHd / 32; ++g) gk::glm_int4_quant_group(&x[i * kHd + (size_t) g * 32], d + g * 16, gk::glm_int4_meta(d, kHd, g));
        else
            for (int64_t j = 0; j < kHd; ++j) ((uint16_t*) d)[j] = mk::f16_from_f32(x[i * kHd + (size_t) j]);
    }
    return r;
}
static float stored(const uint8_t* r, int fmt, int64_t j) {
    if (fmt != gk::kGlmKvInt4G32) return mk::f32_from_f16(((const uint16_t*) r)[j]);
    const uint16_t* const m = (const uint16_t*) (r + 64 + 4 * (j / 32));
    return ((float) ((r[j / 2] >> (4 * (j & 1))) & 15) + mk::f32_from_f16(m[1])) * mk::f32_from_f16(m[0]);
}

static void attention(bool local, int64_t pos0, int64_t m) {
    const int fmt = local ? (int) mk::kGlmKvF16 : gk::kGlmKvInt4G32;
    const int64_t rec = local ? 256 : gk::glm_int4_record_bytes(kHd), stride = rec * kKv, n = pos0 + m, window = local ? 2048 : 0;
    const std::string name = (local ? "ring " : "global ") + std::to_string(pos0) + " + " + std::to_string(m);
    const auto k = floats((size_t) (n * kKv * kHd)), v = floats(k.size()), q = floats((size_t) (m * kHeads * kHd));
    const auto rk = records(k, fmt, rec), rv = records(v, fmt, rec);
    Dev dk(k), dv(v), dq(q), out(q.size() * 4);
    const int64_t cap = gk::glm_ring_capacity(2048), third = pos0 / 3;
    Dev ak((size_t) ((local ? cap : n) * stride)), av(ak.n), sk((size_t) (m * stride)), sv(sk.n);
    gk::GlmRingStore ring{ak.p, av.p, cap, 2048, fmt};
    gk::GlmGlobalStore glob;   // the split inside the chunk's reach: both regions are read
    glob.split = third, glob.host_k = ak.p, glob.host_v = av.p, glob.vram_k = ak.p + third * stride, glob.vram_v = av.p + third * stride, glob.fmt = fmt;
    const auto put = [&](const gk::GlmReadDst& d, int64_t p, int64_t c) {
        gk::glm_read_append(dk.f() + p * kKv * kHd, dv.f() + p * kKv * kHd, d, p, c, kKv, kHd, nullptr);
    };
    for (int64_t p = 0; p < pos0; p += 512) put(local ? gk::glm_read_ring_dst(ring, stride) : gk::glm_read_global_dst(glob, stride), p, std::min<int64_t>(512, pos0 - p));
    put(local ? gk::glm_read_side_dst(sk.p, sv.p, pos0, stride, fmt) : gk::glm_read_global_dst(glob, stride), pos0, m);
    const auto gk_ = ak.read<uint8_t>(), gv_ = av.read<uint8_t>(), hk = sk.read<uint8_t>(), hv = sv.read<uint8_t>();
    size_t bad = 0;
    for (int64_t p = local ? std::max<int64_t>(0, pos0 - cap) : 0; p < n; ++p) {
        const bool side = local && p >= pos0;
        const size_t at = (size_t) ((side ? p - pos0 : local ? p % cap : p) * stride);
        bad += std::memcmp((side ? hk : gk_).data() + at, &rk[(size_t) (p * stride)], (size_t) stride) != 0;
        bad += std::memcmp((side ? hv : gv_).data() + at, &rv[(size_t) (p * stride)], (size_t) stride) != 0;
    }
    report(bad == 0, name + ": records that differ", (double) bad, 0);
    gk::glm_read_attn(local ? gk::glm_read_ring_kv(ring, sk.p, sv.p, pos0, m, stride) : gk::glm_read_global_kv(glob, n, stride), dq.f(), out.f(),
                      pos0, m, kHeads, kKv, kHd, window, nullptr);
    const auto got = out.read<float>();
    std::vector<float> dec;
    if (m <= 16) {   // the same rows as cells of a decode step: the chunk in the ring, a view a cell
        if (local) put(gk::glm_read_ring_dst(ring, stride), pos0, m);
        const mk::GlmAttnShapes sh{m, kHeads, kKv, kHd};
        std::vector<mk::GlmKvView> views((size_t) (m * kKv));
        for (int64_t i = 0; i < m * kKv; ++i) {
            glob.n = pos0 + i / kKv + 1;
            views[(size_t) i] = local ? gk::glm_ring_view(ring, sh, pos0 + i / kKv, i % kKv) : gk::glm_global_view(glob, sh, i % kKv);
        }
        const int64_t splits = mk::glimmer_attn_splits_for(local ? std::min(n, window) : n);
        Dev vw(views), part((size_t) mk::glm_splitk_partials_elems(m * kKv, splits, 16, kHd) * 4), o(q.size() * 4);
        gk::glm_kv_decode_splitk((const mk::GlmKvView*) vw.p, dq.f(), o.f(), sh, fmt, splits, part.f(), nullptr);
        dec = o.read<float>();
    }
    std::vector<float> want, have, cells;
    for (int64_t t : {int64_t(0), int64_t(1), int64_t(7), m / 2, m - 1})
        for (int64_t h = 0; h < kHeads; h += 5) {
            if (t >= m) continue;
            const int64_t p = pos0 + t, lo = window ? std::max<int64_t>(0, p - window + 1) : 0;
            const float* const x = &q[(size_t) ((t * kHeads + h) * kHd)];
            std::vector<double> s((size_t) (p - lo + 1)), y((size_t) kHd);
            double top = -1e300, sum = 0;
            for (int64_t i = lo; i <= p; ++i) {
                double d = 0;
                for (int64_t j = 0; j < kHd; ++j) d += (double) x[j] * stored(&rk[(size_t) (i * stride + h / 16 * rec)], fmt, j);
                top = std::max(top, s[(size_t) (i - lo)] = d / std::sqrt((double) kHd));
            }
            for (int64_t i = lo; i <= p; ++i) {
                const double w = std::exp(s[(size_t) (i - lo)] - top);
                sum += w;
                for (int64_t j = 0; j < kHd; ++j) y[(size_t) j] += w * stored(&rv[(size_t) (i * stride + h / 16 * rec)], fmt, j);
            }
            for (int64_t j = 0; j < kHd; ++j) want.push_back((float) (y[(size_t) j] / sum)), have.push_back(got[(size_t) ((t * kHeads + h) * kHd + j)]), cells.push_back(dec.empty() ? 0.0f : dec[(size_t) ((t * kHeads + h) * kHd + j)]);
        }
    const double e = worst(have, want);
    report(e < 3e-3, name + ": worst over the RMS", e, 3e-3);   // (FP16 queries and score weights, as on CUDA)
    if (!dec.empty()) report(worst(cells, want) < (local ? 1e-5 : 3e-3), name + ": decode cells", worst(cells, want), local ? 1e-5 : 3e-3);
}

// A long conversation's attention goes out in slices of keys: the bits of one launch (which a window past every key is).
static void slices(int64_t pos0, int64_t m, int fmt) {
    const int64_t rec = fmt == gk::kGlmKvInt4G32 ? gk::glm_int4_record_bytes(kHd) : 256, n = pos0 + m;
    const auto x = floats((size_t) (n * kKv * kHd));
    Dev k(records(x, fmt, rec)), q(floats((size_t) (m * kHeads * kHd))), a(q.n), b(q.n);
    gk::GlmReadKv kv;
    for (int i = 0; i < 3; ++i) kv.k[i] = kv.v[i] = k.p, kv.end[i] = n;
    kv.len = n, kv.stride = rec * kKv, kv.fmt = fmt;
    gk::glm_read_attn(kv, q.f(), a.f(), pos0, m, kHeads, kKv, kHd, int64_t(1) << 40, nullptr);
    const auto want = a.read<uint32_t>();
    size_t bad = 0;
    uint64_t most = 0;
    gpu::Stream s;   // a new one has measured nothing: it starts with a slow GPU's short slices
    must(gpu::stream_create(&s, 0));
    for (int rep = 0; rep < 6; ++rep) {   // the slices' size follows the measured time: other cuts each time
        must(gpu::memset_device(b.p, 0xEE, b.n));
        const uint64_t before = gpu::metal::stats().dispatches;
        gk::glm_read_attn(kv, q.f(), b.f(), pos0, m, kHeads, kKv, kHd, 0, s);
        must(gpu::stream_synchronize(s));
        most = std::max(most, gpu::metal::stats().dispatches - before);
        const auto got = b.read<uint32_t>();
        for (size_t i = 0; i < want.size(); ++i) bad += got[i] != want[i];
    }
    report(bad == 0, "slices " + std::to_string(pos0) + " + " + std::to_string(m) + " (up to " + std::to_string(most) + "): bits that differ", (double) bad, 0);
    must(gpu::stream_destroy(s));
    report(most > 1, "  more than one slice", (double) most, 1);
}

static std::vector<uint32_t> weights(int64_t in, int64_t out) {
    std::vector<uint32_t> w((size_t) (in / 256 * out * 36));
    for (auto& x : w) x = g_rng();
    for (size_t b = 0; b < w.size(); b += 36) w[b] = 0x1c001400u + (g_rng() & 0x01ff01ffu);
    return w;
}
static double ms(int reps, gpu::Stream s, const auto& f) {
    double best = 1e9;
    for (int i = 0; i < reps; ++i) {
        const auto t = std::chrono::steady_clock::now();
        f();
        must(gpu::stream_synchronize(s));
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
    }
    return best;
}
static void multiply(int64_t in, int64_t out, int64_t rows) {
    Dev w(weights(in, out)), x(floats((size_t) (in * rows))), xq((size_t) (in / 32 * 36 * rows)), xt(gk::glm_read_mm_bytes(in, rows)),
        a((size_t) (out * rows * 4)), b((size_t) (out * rows * 4));
    mk::quantize_q8_1(x.f(), xq.p, in, rows, nullptr);
    mk::gemv_q(mk::kQ4_K, w.p, xq.p, a.f(), in, out, rows, nullptr);
    gk::glm_read_mm_prepare(xq.p, xt.p, in, rows, nullptr);
    gk::glm_read_mm(mk::kQ4_K, w.p, xt.p, b.f(), in, out, rows, nullptr);
    const double e = worst(b.read<float>(), a.read<float>());
    report(e < 3e-3, "multiply " + std::to_string(in) + " x " + std::to_string(out) + ", rows " + std::to_string(rows), e, 3e-3);   // (FP16 weights and activations)
}
static void bench() {
    gpu::Stream s;
    must(gpu::stream_create(&s, 0));
    const int64_t in = 6656, out = 19968, m = 512;
    Dev w(weights(in, out)), x(floats((size_t) (in * m))), xq((size_t) (in / 32 * 36 * m)), xt(gk::glm_read_mm_bytes(in, m)), y((size_t) (out * m * 4));
    mk::quantize_q8_1(x.f(), xq.p, in, m, nullptr);
    gk::glm_read_mm_prepare(xq.p, xt.p, in, m, nullptr);
    for (int64_t r : {32, 128, 512}) {
        const double t = ms(20, s, [&] { gk::glm_read_mm(mk::kQ4_K, w.p, xt.p, y.f(), in, out, r, s); });
        std::printf("multiply, %3lld rows: %.2f ms, whole model %.2f ms a token\n", (long long) r, t, t * 15.5e9 / (double) w.n / (double) r);
    }
    for (int64_t pos0 : {0, 2048, 8192, 16384})
        for (bool local : {true, false}) {
            const int fmt = local ? (int) mk::kGlmKvF16 : gk::kGlmKvInt4G32;
            const int64_t stride = kKv * (local ? 256 : gk::glm_int4_record_bytes(kHd)), old = local ? std::min<int64_t>(pos0, 2047) : pos0;
            Dev k(std::vector<uint32_t>((size_t) ((old + m) * stride / 4))), q(floats((size_t) (m * kHeads * kHd))), o(q.n);
            gk::GlmReadKv kv;
            for (int i = 0; i < 3; ++i) kv.k[i] = kv.v[i] = k.p, kv.end[i] = old + m;
            kv.pos0 = pos0 - old, kv.len = old + m, kv.stride = stride, kv.fmt = fmt;
            const double t = ms(3, s, [&] { gk::glm_read_attn(kv, q.f(), o.f(), pos0, m, kHeads, kKv, kHd, local ? 2048 : 0, s); });
            std::printf("attention, %s at %5lld + 512: %.2f ms a layer, %.2f ms a token over its %d layers\n", local ? "ring  " : "global", (long long) pos0, t,
                        t * (local ? 39 : 13) / (double) m, local ? 39 : 13);
        }
}

static void bench_decode() {
    gpu::Stream s;
    must(gpu::stream_create(&s, 0));
    for (int64_t len : {500, 2048, 8192, 16384})
        for (bool local : {true, false}) {
            if (local && len > 2048) continue;
            const int fmt = local ? (int) mk::kGlmKvF16 : gk::kGlmKvInt4G32;
            const int64_t stride = kKv * (local ? 256 : gk::glm_int4_record_bytes(kHd)), splits = mk::glimmer_attn_splits_for(len);
            Dev k(std::vector<uint32_t>((size_t) ((len + 16) * stride / 4))), q(floats((size_t) (16 * kHeads * kHd))), o(q.n),
                part((size_t) mk::glm_splitk_partials_elems(16 * kKv, splits, 16, kHd) * 4);
            std::printf("decode, %s %5lld keys, ms a step over its %d layers:", local ? "ring  " : "global", (long long) len, local ? 39 : 13);
            for (int64_t rows : {1, 2, 8, 16}) {
                const mk::GlmAttnShapes sh{rows, kHeads, kKv, kHd};
                std::vector<mk::GlmKvView> v((size_t) (rows * kKv));
                gk::GlmGlobalStore g;
                g.vram_k = g.vram_v = g.host_k = g.host_v = k.p, g.fmt = fmt;
                for (int64_t i = 0; i < rows * kKv; ++i) g.n = len + i / kKv, v[(size_t) i] = gk::glm_global_view(g, sh, i % kKv);
                Dev vw(v);
                double t[2];
                for (int old = 0; old < 2; ++old)
                    t[old] = ms(5, s, [&] {
                        for (int i = 0; i < 4; ++i)
                            if (!old) gk::glm_kv_decode_splitk((const mk::GlmKvView*) vw.p, q.f(), o.f(), sh, fmt, splits, part.f(), s);
                            else if (local) mk::glimmer_attn_decode_splitk((const mk::GlmKvView*) vw.p, q.f(), o.f(), sh, (mk::GlmKvFmt) fmt, splits, part.f(), s);
                            else gk::glm_int4_decode_splitk((const mk::GlmKvView*) vw.p, q.f(), o.f(), sh, splits, part.f(), s);
                    }) / 4 * (local ? 39 : 13);
                std::printf("  %lld rows %.1f (each alone %.1f)", (long long) rows, t[0], t[1]);
            }
            std::printf("\n");
        }
}

int main(int argc, char** argv) try {
    if (argc > 1 && !std::strcmp(argv[1], "--bench")) return bench(), bench_decode(), 0;
    if (argc > 1 && !std::strcmp(argv[1], "--bench-decode")) return bench_decode(), 0;
    for (const auto& [pos0, m] : {std::pair<int64_t, int64_t>{0, 512}, {100, 77}, {7001, 512}, {2000, 256}, {0, 1}, {0, 13}, {2059, 16}, {4120, 8}, {5000, 3}}) attention(true, pos0, m), attention(false, pos0, m);
    slices(20000, 256, gk::kGlmKvInt4G32), slices(20001, 77, gk::kGlmKvInt4G32), slices(9000, 256, (int) mk::kGlmKvF16), slices(33333, 3, gk::kGlmKvInt4G32);
    multiply(6656, 4096, 64), multiply(4096, 6656, 45), multiply(6656, 256, 512), multiply(256, 100, 7);
    std::printf("%d checks, %d failed\n", g_checks, g_fail);
    return g_fail != 0;
} catch (const std::exception& e) { std::printf("FAIL %s\n", e.what()); return 1; }
