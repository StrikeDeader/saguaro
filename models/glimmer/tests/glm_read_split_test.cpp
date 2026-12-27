// models/glimmer/tests/glm_read_split_test.cpp - the split global read without a card: glm_read_split.hpp's arithmetic, and
// the kernel's own source (glm_read_split.cuh) run on the host, a fiber a thread, the warp's operations after NVIDIA's PTX
// description of their fragments, against the exact softmax.
#include "glimmer/kernels/glm_kv_fmt.hpp"
#include "glimmer/kernels/glm_read.hpp"
#include "glimmer/kernels/glm_read_split.hpp"
#include "saguaro/kernels/glimmer_splitk.hpp"

#if !defined(_WIN32)   // (CMake does not build this test there)
#include <ucontext.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace gk = glimmer::kernels;
namespace mk = maya::kernels;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                    \
    do {                                                 \
        ++g_checks;                                      \
        if (!(c)) {                                      \
            ++g_fail;                                    \
            std::fprintf(stderr, "FAIL %d: ", __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);           \
            std::fprintf(stderr, "\n");                  \
        }                                                \
    } while (0)

// ---- a block of threads: fibers that take turns, and meet at the warp's and the block's operations
namespace host {
constexpr int kThreads = 32 * gk::kSplitPos;
struct Index { int x, y; };
Index g_thread, g_block;
ucontext_t g_main, g_fiber[kThreads];
std::vector<char> g_stack[kThreads];
bool g_over[kThreads];
int g_at = 0;                 // the running thread
void (*g_body)() = nullptr;
struct Meet { int in = 0, round = 0; };
Meet g_warp[gk::kSplitPos], g_all;
uint32_t g_a[kThreads][4];   // what each thread brings to its warp's operation
float g_f[kThreads][4];
long g_syncs = 0, g_mma = 0;

void yield() { swapcontext(&g_fiber[g_at], &g_main); g_thread.x = g_at; }
void meet(Meet& m, int n) {
    const int r = m.round;
    if (++m.in == n) { m.in = 0, ++m.round; return; }
    while (m.round == r) yield();
}
void warp() { meet(g_warp[g_at / 32], 32); }
void entry() { g_body(); g_over[g_at] = true; swapcontext(&g_fiber[g_at], &g_main); }
void run_block(int bx, int by, void (*body)()) {
    g_block = {bx, by}, g_body = body, g_all = {};
    for (Meet& m : g_warp) m = {};
    for (int t = 0; t < kThreads; ++t) {
        g_over[t] = false;
        g_stack[t].resize(64 << 10);
        getcontext(&g_fiber[t]);
        g_fiber[t].uc_stack.ss_sp = g_stack[t].data(), g_fiber[t].uc_stack.ss_size = g_stack[t].size(), g_fiber[t].uc_link = nullptr;
        makecontext(&g_fiber[t], entry, 0);
    }
    for (bool any = true; any;) {
        any = false;
        for (int t = 0; t < kThreads; ++t)
            if (!g_over[t]) any = true, g_at = t, g_thread.x = t, swapcontext(&g_main, &g_fiber[t]);
    }
}
}  // namespace host

namespace glimmer::kernels {
namespace {
#define GLM_SPLIT_HOST
#define __device__
#define __global__
#undef __forceinline__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))
constexpr int kHd = 128, kHeads = 16;
const host::Index &threadIdx = host::g_thread, &blockIdx = host::g_block;
struct int4 { int x, y, z, w; };
int4 make_int4(int a, int b, int c, int d) { return {a, b, c, d}; }
struct float2 { float x, y; };
float2 make_float2(float a, float b) { return {a, b}; }
using half = uint16_t;
struct half2 { half x, y; };
half __ushort_as_half(unsigned short x) { return x; }
half2 as_half2(uint32_t x) { return {(half) x, (half) (x >> 16)}; }
uint32_t bits(half2 h) { return (uint32_t) h.x | (uint32_t) h.y << 16; }
half2 __half2half2(half h) { return {h, h}; }
half __low2half(half2 h) { return h.x; }
half __high2half(half2 h) { return h.y; }
float hf(uint16_t h) { return mk::f32_from_f16(h); }
half __hmul(half a, half b) { return mk::f16_from_f32(hf(a) * hf(b)); }
half __hadd(half a, half b) { return mk::f16_from_f32(hf(a) + hf(b)); }
half2 __hadd2(half2 a, half2 b) { return {mk::f16_from_f32(hf(a.x) + hf(b.x)), mk::f16_from_f32(hf(a.y) + hf(b.y))}; }
half fma16(half a, half b, half c) { return mk::f16_from_f32(hf(a) * hf(b) + hf(c)); }
half2 __hfma2(half2 a, half2 b, half2 c) { return {fma16(a.x, b.x, c.x), fma16(a.y, b.y, c.y)}; }
half2 __float22half2_rn(float2 f) { return {mk::f16_from_f32(f.x), mk::f16_from_f32(f.y)}; }
using std::min;
float ex2(float x) { return std::exp2(x); }
void __syncthreads() { ++host::g_syncs; host::meet(host::g_all, host::kThreads); }
int __any_sync(uint32_t, bool p) {
    const int w = host::g_at / 32 * 32;
    host::g_a[host::g_at][0] = p;
    host::warp();
    int any = 0;
    for (int i = 0; i < 32; ++i) any |= (int) host::g_a[w + i][0];
    host::warp();
    return any;
}
float __shfl_xor_sync(uint32_t, float x, int by) {
    host::g_f[host::g_at][0] = x;
    host::warp();
    const float y = host::g_f[host::g_at / 32 * 32 + ((host::g_at & 31) ^ by)][0];
    host::warp();
    return y;
}
// d (16 x 8) += A (16 x 16) B (16 x 8).  A: rows l / 4 and l / 4 + 8, columns 2 (l % 4), + 1, the second half's 8 on; B: column
// l / 4, rows 2 (l % 4), + 1; d: rows l / 4 and l / 4 + 8, columns 2 (l % 4), + 1
void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    const int me = host::g_at, w = me / 32 * 32, l = me & 31;
    ++host::g_mma;
    for (int i = 0; i < 4; ++i) host::g_a[me][i] = a[i];
    std::memcpy(&host::g_f[me][0], &b0, 4), std::memcpy(&host::g_f[me][1], &b1, 4);
    host::warp();
    for (int c = 0; c < 4; ++c) {
        const int r = l / 4, up = c >> 1, col = 2 * (l & 3) + (c & 1);
        double x = 0;
        for (int k = 0; k < 16; ++k) {
            const uint32_t av = host::g_a[w + 4 * r + (k & 7) / 2][up + 2 * (k >> 3)];
            uint32_t bv;
            std::memcpy(&bv, &host::g_f[w + 4 * col + (k & 7) / 2][k >> 3], 4);
            x += (double) hf((uint16_t) (av >> 16 * (k & 1))) * hf((uint16_t) (bv >> 16 * (k & 1)));
        }
        d[c] += (float) x;
    }
    host::warp();
}
const char* g_shared = nullptr;
uint32_t split_shared(const void* p) { g_shared = (const char*) p; return 0; }
// Four 8 x 8 matrices, thread 8 i + r brings row r of matrix i; thread l takes row l / 4, columns 2 (l % 4), + 1, of each (Trans: of
// its transpose)
template <bool Trans>
void split_tiles(uint32_t (&b)[4], uint32_t at) {
    const int me = host::g_at, w = me / 32 * 32, l = me & 31;
    if (at % 16 != 0 || at + 16 > 32768) throw std::runtime_error("ldmatrix address");
    host::g_a[me][0] = at;
    host::warp();
    for (int i = 0; i < 4; ++i) {
        uint16_t e[2];
        for (int c = 0; c < 2; ++c) {
            const int r = l / 4, col = 2 * (l & 3) + c, row = Trans ? col : r, of = Trans ? r : col;
            std::memcpy(&e[c], g_shared + host::g_a[w + 8 * i + row][0] + 2 * of, 2);
        }
        b[i] = (uint32_t) e[0] | (uint32_t) e[1] << 16;
    }
    host::warp();
}
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#include "glimmer/kernels/glm_read_split.cuh"
#pragma GCC diagnostic pop
#undef __shared__

struct Call {
    GlmReadKv kv;
    const float* q;
    float* partials;
    int64_t pos0, m, n_heads, n_kv, splits;
    float scale;
} g_call;
void kernel_body() {
    const Call& c = g_call;
    read_split_kernel(c.kv, c.q, c.partials, c.pos0, c.m, c.n_heads, c.n_kv, c.splits, c.scale);
}
}  // namespace
}  // namespace glimmer::kernels

// A read of m positions at pos0, `host_n` of the keys in the host tier: the largest difference over the answer's RMS.
static double read_case(int64_t pos0, int64_t m, int64_t n_kv, int64_t splits, int64_t host_n, float sharp) {
    const int64_t hd = 128, gqa = 16, heads = gqa * n_kv, n = pos0 + m, rec = gk::glm_int4_record_bytes(hd), stride = rec * n_kv;
    std::mt19937 rng((unsigned) (n * 31 + splits));
    std::normal_distribution<float> g;
    std::vector<uint8_t> k((size_t) (n * stride)), v(k.size());
    std::vector<float> dk((size_t) (n * n_kv * hd)), dv(dk.size()), q((size_t) (m * heads * hd)), out(q.size());
    for (int64_t i = 0; i < n * n_kv; ++i)
        for (int side = 0; side < 2; ++side) {
            float x[128];
            for (float& y : x) y = g(rng);
            uint8_t* const r = (side ? v : k).data() + i * rec;
            for (int64_t e = 0; e < 4; ++e) {
                gk::glm_int4_quant_group(x + 32 * e, r + 16 * e, gk::glm_int4_meta(r, hd, e));
                gk::glm_int4_dequant_group(r + 16 * e, gk::glm_int4_meta(r, hd, e), (side ? dv : dk).data() + i * hd + 32 * e);
            }
        }
    for (float& x : q) x = sharp * g(rng);
    // the two tiers as separate allocations
    std::vector<uint8_t> hk(k.begin(), k.begin() + (long) (host_n * stride)), hv(v.begin(), v.begin() + (long) (host_n * stride));
    std::vector<uint8_t> ck(k.begin() + (long) (host_n * stride), k.end()), cv(v.begin() + (long) (host_n * stride), v.end());
    gk::GlmGlobalStore st;
    st.host_k = hk.data(), st.host_v = hv.data(), st.vram_k = ck.data(), st.vram_v = cv.data();
    st.split = host_n, st.fmt = gk::kGlmKvInt4G32;
    const int64_t part = mk::glm_splitk_partial_stride(gqa, hd);
    std::vector<float> partials((size_t) (m * n_kv * splits * part), NAN);
    gk::g_call = {gk::glm_read_global_kv(st, n, stride), q.data(), partials.data(), pos0, m, heads, n_kv, splits,
                  (float) (1.4426950408889634 / std::sqrt(128.0))};
    const int64_t blocks = (m + gk::kSplitPos - 1) / gk::kSplitPos * n_kv;
    for (int64_t b = 0; b < blocks; ++b)
        for (int64_t s = 0; s < splits; ++s) host::run_block((int) b, (int) s, gk::kernel_body);
    double worst = 0, sq = 0;
    for (int64_t p = 0; p < m; ++p)
        for (int64_t h = 0; h < heads; ++h) {
            const int64_t kvh = h / gqa;
            float* const o = out.data() + (p * heads + h) * hd;
            mk::glm_splitk_merge_row(partials.data() + (p * n_kv + kvh) * splits * part + h % gqa * (2 + hd), part, splits, hd, o);
            std::vector<double> s((size_t) (pos0 + p + 1));
            double top = -1e300, sum = 0;
            for (size_t i = 0; i < s.size(); ++i) {
                double x = 0;
                for (int64_t d = 0; d < hd; ++d) x += (double) q[(size_t) ((p * heads + h) * hd + d)] * dk[(i * (size_t) n_kv + (size_t) kvh) * 128 + (size_t) d];
                s[i] = x / std::sqrt(128.0), top = std::max(top, s[i]);
            }
            std::vector<double> want(128);
            for (size_t i = 0; i < s.size(); ++i) {
                const double w = std::exp(s[i] - top);
                sum += w;
                for (size_t d = 0; d < 128; ++d) want[d] += w * dv[(i * (size_t) n_kv + (size_t) kvh) * 128 + d];
            }
            for (size_t d = 0; d < 128; ++d) {
                const double x = want[d] / sum, e = std::fabs(x - o[d]);
                worst = std::isfinite(o[d]) ? std::max(worst, e) : 1e9, sq += x * x;
            }
        }
    return worst / std::sqrt(sq / (double) out.size());
}

int main() {
    // the slots cover a group of eight once; a pair of codes unpacks to its two dimensions
    int seen = 0;
    for (int s = 0; s < 8; ++s) seen |= 1 << gk::glm_split_dim(s);
    CHECK(seen == 255, "the slot order is not a permutation");
    std::mt19937 rng(5);
    for (int it = 0; it < 200; ++it) {
        const uint32_t c = rng();
        for (int w = 0; w < 4; ++w) {
            const uint32_t p = gk::glm_split_code_pair(c, w);
            for (int h = 0; h < 2; ++h) {
                const float x = mk::f32_from_f16((uint16_t) (p >> 16 * h)) - 1024.0f;
                CHECK(x == (float) (c >> (4 * gk::glm_split_dim(2 * w + h)) & 15u), "codes %08x word %d half %d: %f", c, w, h, x);
            }
        }
    }
    // the packed unpack against the loader's f32 form: within two FP16 roundings
    std::normal_distribution<float> g;
    for (int it = 0; it < 500; ++it) {
        float x[32], want[32];
        const float size = std::exp2(g(rng) * 3.0f), at = g(rng) * 4.0f;
        for (float& y : x) y = size * (g(rng) + at);
        uint8_t codes[16];
        uint16_t meta[2];
        gk::glm_int4_quant_group(x, codes, meta);
        gk::glm_int4_dequant_group(codes, meta, want);
        float most = 0, off = 0;
        for (int e = 0; e < 4; ++e) {
            uint32_t c;
            std::memcpy(&c, codes + 4 * e, 4);
            const gk::int4 v = gk::split_eight(c, (uint32_t) meta[0] | (uint32_t) meta[1] << 16);
            const int word[4] = {v.x, v.y, v.z, v.w};
            for (int s = 0; s < 8; ++s) {
                const float got = mk::f32_from_f16((uint16_t) ((uint32_t) word[s >> 1] >> 16 * (s & 1)));
                const float w = want[8 * e + gk::glm_split_dim(s)];
                most = std::max(most, std::fabs(w)), off = std::max(off, std::fabs(got - w));
            }
        }
        CHECK(off <= std::ldexp(most, -10), "unpack: off by %g of %g", off, most);
    }
    // the xor address the kernel uses is the skewed slot
    for (int key = 0; key < 32; ++key)
        for (int o = 0; o < 16; ++o)
            CHECK((((key * 256 + 16 * ((o & 1) ^ (key & 7))) ^ (16 * (o & ~1)))) == 16 * gk::glm_split_slot(key, o), "slot %d %d", key, o);
    // the ranges tile the keys; the visible count
    for (const int64_t tiles : {1, 7, 8, 1000, 11875})
        for (const int64_t s : {1, 2, 5, 40, 64}) {
            bool ok = gk::glm_split_begin(tiles, s, 0) == 0 && gk::glm_split_begin(tiles, s, s) == tiles;
            for (int64_t i = 0; i < s; ++i) ok = ok && gk::glm_split_begin(tiles, s, i) <= gk::glm_split_begin(tiles, s, i + 1);
            CHECK(ok, "%lld tiles in %lld ranges", (long long) tiles, (long long) s);
        }
    for (int64_t hi = 0; hi < 200; ++hi) {
        int64_t sum = 0;
        for (int64_t t = 0; t < 8; ++t) sum += gk::glm_split_visible(hi, t);
        CHECK(sum == hi + 1, "row %lld sees %lld keys", (long long) hi, (long long) sum);
    }
    // a T4's 40 SMs: a full pass of 256 fills them twice, a short one spreads, the partials stay in their room
    const int64_t room = gk::glm_split_room(256, 1);
    CHECK(gk::glm_split_count(200000, 256, 1, 40, room) == 5, "256 positions: %lld", (long long) gk::glm_split_count(200000, 256, 1, 40, room));
    CHECK(gk::glm_split_count(200000, 22, 1, 40, room) == 20, "22 positions: %lld", (long long) gk::glm_split_count(200000, 22, 1, 40, room));
    CHECK(gk::glm_split_count(100, 100, 1, 40, room) == 1, "a short chat takes one range");
    for (int64_t m = 1; m <= 256; ++m)
        for (const int64_t n : {m, m + 1000, m + 380000})
            for (const int64_t kvn : {1, 2})
                for (const int64_t sms : {1, 24, 40, 72}) {
                    const int64_t r = gk::glm_split_room(256, kvn), s = gk::glm_split_count(n, m, kvn, sms, r);
                    CHECK(s >= 1 && s <= 64 && (size_t) (m * kvn * s * 16 * 130 * 4) <= gk::glm_split_bytes(256, kvn, 16, 128), "m %lld n %lld: %lld ranges",
                          (long long) m, (long long) n, (long long) s);
                }
    // the kernel itself
    struct { int64_t pos0, m, n_kv, splits, host; float sharp; } const cases[] = {
        {0, 1, 1, 1, 0, 1}, {0, 40, 1, 1, 0, 1}, {0, 40, 1, 3, 0, 1}, {300, 16, 1, 2, 0, 1}, {517, 37, 1, 5, 0, 1},
        {517, 21, 2, 4, 0, 1}, {600, 16, 1, 3, 333, 1}, {600, 16, 1, 3, 616, 1}, {700, 18, 1, 4, 0, 8}, {290, 3, 1, 9, 100, 3}};
    for (const auto& c : cases) {
        const double d = read_case(c.pos0, c.m, c.n_kv, c.splits, c.host, c.sharp);
        std::printf("read pos %lld + %lld, %lld K/V heads, %lld ranges, %lld in RAM, q x %.0f: max diff / rms %.2e\n", (long long) c.pos0,
                    (long long) c.m, (long long) c.n_kv, (long long) c.splits, (long long) c.host, c.sharp, d);
        CHECK(d < 5e-3 * std::max(1.0f, c.sharp / 3), "the kernel is off: %g", d);   // (what the scores' own rounding leaves grows with them)
    }
    // what a tile costs: one barrier, 128 k8 products a warp
    host::g_syncs = host::g_mma = 0;
    read_case(496, 16, 1, 1, 0, 1);
    CHECK(host::g_syncs == 16 * 512, "%ld barrier arrivals for 16 tiles", host::g_syncs);
    CHECK(host::g_mma * 2 == 16L * 512 * 128, "%ld products", host::g_mma);
    if (g_fail) {
        std::fprintf(stderr, "glm_read_split_test: %d of %d checks FAILED\n", g_fail, g_checks);
        return 1;
    }
    std::printf("glm_read_split_test: %d checks passed\n", g_checks);
    return 0;
}
