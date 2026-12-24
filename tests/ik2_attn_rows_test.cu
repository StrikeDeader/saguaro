// tests/ik2_attn_rows_test.cu - the verify window's rows' attention (k::attn_decode_rows_f16, Pascal's
// attn_gqa_rows_kernel: a block a KV head and a split of the rows' union of key ranges, each key's K and V read once
// for the R x G queries that may see it) against R calls of attn_decode_f16_at - the per-row path today, which on a
// Pascal GPU is R calls of attn_gqa_kernel and its combine - on random q / K / V: full and sliding windows, ragged
// positions, a ring cache, the strided q / r rows of the window's fused projections.  The sums' order moves (the
// union's split bounds differ from a row's own), so the bar is the per-row Pascal parity's - 1e-4 relative, 1e-5
// absolute (tests/ik2_kernels_test.cu's test_pascal): near-exact, not to the bit; KL is the real bar and belongs to
// the card batch.  A GPU's test, not of the build: on a Pascal GPU with SAGUARO_IK2_ATTN_ROWS=1 (set here) the rows
// kernel runs; elsewhere both sides are the per-row path and the check is the plumbing.
#include "ik2_kernels.cuh"
#ifdef SAGUARO_IK2_PASCAL
#include "ik2_pascal.cuh"
#endif

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = ik2::k;

namespace {

int g_fail = 0;
std::mt19937 rng(20261206);

#define CU(x)                                                                                  \
    do {                                                                                       \
        cudaError_t e_ = (x);                                                                 \
        if (e_ != cudaSuccess) {                                                              \
            std::printf("CUDA %s: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__);      \
            std::exit(1);                                                                     \
        }                                                                                      \
    } while (0)

float frand(float a = 1.0f) { return std::uniform_real_distribution<float>(-a, a)(rng); }
std::vector<float> fvec(size_t n, float a = 1.0f) {
    std::vector<float> v(n);
    for (auto& x : v) x = frand(a);
    return v;
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    CU(cudaMalloc(&p, std::max<size_t>(1, h.size()) * sizeof(T)));
    if (!h.empty()) CU(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T>
T* dev_n(size_t n) {
    T* p = nullptr;
    CU(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)));
    CU(cudaMemset(p, 0, std::max<size_t>(1, n) * sizeof(T)));
    return p;
}
template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

// |got - want| <= atol + rtol |want| everywhere
void expect(const char* what, const std::vector<float>& got, const std::vector<double>& want, double rtol,
            double atol = 1e-6) {
    double worst = 0.0;
    size_t bad = 0, at = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double err = std::fabs((double) got[i] - want[i]), lim = atol + rtol * std::fabs(want[i]);
        if (!(err <= lim) || !std::isfinite(got[i])) {
            if (!bad) at = i;
            ++bad;
        }
        worst = std::max(worst, err / (atol + rtol * std::fabs(want[i])));
    }
    if (bad) {
        ++g_fail;
        std::printf("FAIL %-38s %zu of %zu off (first at %zu: got %g want %g)\n", what, bad, want.size(), at,
                    (double) got[at], want[at]);
    } else {
        std::printf("ok   %-38s %zu values, worst %.2f of the tolerance\n", what, want.size(), worst);
    }
}
void expect_true(const char* what, bool ok) {
    if (!ok) ++g_fail;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
}

uint16_t f2h_host(float f) {   // (memcpy: __half_as_ushort is device-only in CUDA 12.0)
    const __half h = __float2half_rn(f);
    uint16_t r;
    std::memcpy(&r, &h, 2);
    return r;
}

// Inkling-2-Mini's heads: 24 queries on 8 KV heads (G = 3), D 128, the relative bias 16 wide
constexpr int H = 24, Hkv = 8, D = 128, d_rel = 16, extent = 1024;
const float qk = 0.0883883f;   // (1 / sqrt(128), as the engine's)

struct Case {
    const char* what;
    int R;
    std::vector<int> pos;
    int window, kv_cap, P;
};

// one window: the rows' attention both ways, the outputs against each other
void run(const Case& cs) {
    const int R = cs.R, q_ld = H * D + 128, r_ld = H * d_rel + 16;   // (the rows strided, as the fused q | r's are)
    const int maxpos = *std::max_element(cs.pos.begin(), cs.pos.end());
    const int cache_rows = cs.kv_cap > 0 ? cs.kv_cap : maxpos + 1;
    const size_t scratch_n = (size_t) R * H * cs.P * 130;
    std::vector<uint16_t> kc((size_t) cache_rows * Hkv * D), vc(kc.size());
    for (auto& v : kc) v = f2h_host(frand(1.0f));
    for (auto& v : vc) v = f2h_host(frand(1.0f));
    std::vector<float> q((size_t) R * q_ld, 0.0f), r((size_t) R * r_ld, 0.0f);
    for (int t = 0; t < R; ++t) {   // (each row's H x D and H x d_rel within its strided row; the slack stays 0)
        for (int i = 0; i < H * D; ++i) q[(size_t) t * q_ld + i] = frand(1.0f);
        for (int i = 0; i < H * d_rel; ++i) r[(size_t) t * r_ld + i] = frand(1.0f);
    }
    const auto proj = fvec((size_t) extent * d_rel, 0.5f), sink = fvec((size_t) R * H, 1.0f);
    uint16_t *dkc = dev(kc), *dvc = dev(vc);
    float *dq = dev(q), *dr = dev(r), *dpj = dev(proj), *dsink = dev(sink);
    int* dpos = dev(cs.pos);
    float *scr1 = dev_n<float>(scratch_n), *scr2 = dev_n<float>(scratch_n);
    float *o1 = dev_n<float>((size_t) R * H * D), *o2 = dev_n<float>((size_t) R * H * D);
    // (the per-row path: R calls of attn_decode_f16_at - on a Pascal GPU, R of attn_gqa_kernel and their combines)
    for (int t = 0; t < R; ++t)
        k::attn_decode_f16_at(dq + (size_t) t * q_ld, dr + (size_t) t * r_ld, dsink + (size_t) t * H, dkc, dvc,
                              cs.kv_cap, H, Hkv, dpos + t, cs.P, qk, dpj, d_rel, extent, cs.window,
                              scr1 + (size_t) t * H * cs.P * 130, o1 + (size_t) t * H * D, 0);
    // (the rows' one pass: attn_gqa_rows_kernel and one combine over the rows - or the per-row fallback where it
    //  does not take the case)
    k::attn_decode_rows_f16(dq, q_ld, dr, r_ld, dsink, dkc, dvc, cs.kv_cap, H, Hkv, dpos, cs.P, qk, dpj, d_rel,
                            extent, cs.window, R, scr2, o2, 0);
    const auto a1 = host(o1, (size_t) R * H * D);
    std::vector<double> want(a1.begin(), a1.end());
    expect(cs.what, host(o2, (size_t) R * H * D), want, 1e-4, 1e-5);
    for (void* p : {(void*) dkc, (void*) dvc, (void*) dq, (void*) dr, (void*) dpj, (void*) dsink, (void*) dpos,
                    (void*) scr1, (void*) scr2, (void*) o1, (void*) o2})
        CU(cudaFree(p));
}

}  // namespace

int main() {
    setenv("SAGUARO_IK2_ATTN_ROWS", "1", 1);   // (before the first pascal call: the switch is read once)
    int dev_count = 0;
    CU(cudaGetDeviceCount(&dev_count));
    cudaDeviceProp p{};
    CU(cudaGetDeviceProperties(&p, 0));
    std::printf("ik2_attn_rows_test on %s (sm_%d%d)\n", p.name, p.major, p.minor);
#ifdef SAGUARO_IK2_PASCAL
    const bool rows_ran = k::pascal60::attn_rows_on();
    std::printf(rows_ran ? "--   the rows kernel runs (a Pascal GPU, SAGUARO_IK2_ATTN_ROWS=1)\n"
                         : "--   the rows kernel does not run here: both sides are the per-row path (the plumbing)\n");
#endif
    const std::vector<Case> cases = {
        {"rows: 1 row, sliding 1024, ring 3072", 1, {3000}, 1024, 3072, 16},
        {"rows: 2 rows, full, linear", 2, {2500, 2501}, 1 << 30, 0, 128},
        {"rows: 3 rows, sliding, ragged, window edge", 3, {100, 101, 130}, 1024, 0, 16},
        {"rows: 4 rows, full, linear", 4, {3000, 3001, 3002, 3003}, 1 << 30, 0, 128},
        {"rows: 4 rows, sliding 1024, ring 3072", 4, {3000, 3001, 3002, 3003}, 1024, 3072, 16},
        {"rows: 4 rows, sliding, ragged positions", 4, {3000, 3002, 3005, 3010}, 1024, 0, 16},
    };
    for (const Case& cs : cases) run(cs);
#ifdef SAGUARO_IK2_PASCAL
    // (the entry's refusals - before any launch, so safe on any GPU: the shapes and R's bound)
    {
        const auto junk = fvec((size_t) H * D, 1.0f);
        float *dq = dev(junk), *dr = dev(junk), *dpj = dev(junk);
        uint16_t *dkc = dev_n<uint16_t>((size_t) 16 * Hkv * D), *dvc = dev_n<uint16_t>((size_t) 16 * Hkv * D);
        int* dpos = dev(std::vector<int>{0});
        float* dscr = dev_n<float>((size_t) 4 * H * 16 * 130);
        expect_true("rows: H != 3 x Hkv refused",
                    !k::pascal60::attn_split_rows_f16(dq, H * D, dr, H * d_rel, dkc, dvc, 0, H + 1, Hkv, dpos, 16, qk,
                                                    dpj, d_rel, 1024, extent, 1, dscr, 0));
        expect_true("rows: R 5 refused",
                    !k::pascal60::attn_split_rows_f16(dq, H * D, dr, H * d_rel, dkc, dvc, 0, H, Hkv, dpos, 16, qk, dpj,
                                                    d_rel, 1024, extent, 5, dscr, 0));
        expect_true("rows: d_rel 33 refused",
                    !k::pascal60::attn_split_rows_f16(dq, H * D, dr, H * d_rel, dkc, dvc, 0, H, Hkv, dpos, 16, qk, dpj,
                                                    33, 1024, extent, 1, dscr, 0));
        for (void* v : {(void*) dq, (void*) dr, (void*) dpj, (void*) dkc, (void*) dvc, (void*) dpos, (void*) dscr})
            CU(cudaFree(v));
    }
#endif
    std::printf(g_fail ? "FAILED: %d check(s)\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
