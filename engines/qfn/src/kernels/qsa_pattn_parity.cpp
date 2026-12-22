// src/kernels/qsa_pattn_parity.cpp - SAGUARO_PATTN_SM60's score and value kernels (qsa_pattn.cu, PR #3943) against the
// decode kernels' output, bitwise (GPU, synthetic data, no model).
//
// The reference is what the prompt path reads on sm_6x today: the chunk pass of attn_chunk_kernel_pre75 (the Daily's
// chunk kernel, qsa_decode_attn_chunks_only with daily_chunk 1, which runs on any card) and attn_merge_kernel
// (qsa_decode_attn_merge_only, v2 0).  The candidate is qsa_pattn_batch_any_arch (no compute-capability test), so the
// same bytes can be checked on an Ampere card too: the two paths do the same operations in the same order, and a
// pass there shows the indexing, masking and merge are right.  The last word is a run on a Pascal card (P100): there
// the checked entry qsa_pattn_batch must take the shapes and the production qsa_decode_attn_batch must give the same
// bytes as the reference.
//
// Data: random int8 K/V codes, fp16 scales in a safe range, normal queries, a shuffled page table with ~3% unresident
// (-1) pages and one run of 64 unresident pages (so whole chunks are masked and some queries read nothing), selections
// shaped like the drafter's window, the indexer's (ascending with gaps) and unordered with repeats, caps 64 / 130 /
// 2051 / 2112 (1, 3 and 33 chunks), widths 0 .. cap, n_q up to 40 with a scratch that holds only 2 queries of the
// decode layout (so qsa_pattn_batch runs several batches).  The pattn scratch and the output are filled with
// junk before each call, so a read of a block that was not written shows up as a difference.
//
//   qsa_pattn_parity [--device N] [--qwen4]     exit 0: every case is bit-identical; 77: no GPU or a build without the
//                                               kernels.  --qwen4: Qwen4-35B-A3B's kernels (8 query heads a KV head, not 12)
//   qsa_pattn_parity --bits 8|16 [--device N]   ps_score_int_kernel (the setting sm61_pattn_scores), which is not bit for bit the
//                                               decode path: against a CPU reference that rounds the query to the same
//                                               integers and does the rest in FP64.  Same data, masks and batches
#include "saguaro_qfn/core/compiled_geo.hpp"
#include "saguaro_qfn/core/mem_route.hpp"
#include "saguaro_qfn/kernels/qsa.hpp"
#include "saguaro_qfn/kernels/qsa_decode_attn.hpp"
#include "saguaro_qfn/kernels/qsa_pattn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_pattn_parity: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(strata::mem_route::routed_cudaMalloc((void**) &p, n * sizeof(T) + 256), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "cudaMemset");
    return p;
}
template <typename T> T* upload(const std::vector<T>& h) {
    T* d = dalloc<T>(h.size());
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
// positive fp16 scale in [1/64, 1/32): codes up to 127 give |x| < 4
uint16_t f16_scale_q8(uint32_t r) { return (uint16_t) ((9u << 10) | (r & 0x3FFu)); }

std::vector<float> widen(const std::vector<uint16_t>& h) {
    std::vector<float> f(h.size());
    for (size_t i = 0; i < h.size(); ++i) {
        __half x;
        *reinterpret_cast<uint16_t*>(&x) = h[i];
        f[i] = __half2float(x);
    }
    return f;
}

constexpr int64_t kCells = 40960;   // the cells this harness can address
constexpr int64_t kHole = 8192;     // 64 unresident pages in a row: cells [kHole, kHole + 256)

void selection(int32_t* ids, int64_t cap, int width, int shape, std::mt19937& rng) {
    const int64_t w = std::max<int64_t>(0, std::min<int64_t>(width, cap));
    if (shape == 0) {   // the drafter's window: consecutive cells, often across the unresident run
        int64_t start;
        if (rng() % 2 == 0) start = std::max<int64_t>(0, kHole - 64 * (int64_t) (rng() % 8));
        else start = (int64_t) (rng() % (uint32_t) (kCells - std::max<int64_t>(w, 1)));
        if (start + w > kCells) start = kCells - w;
        for (int64_t j = 0; j < cap; ++j) ids[j] = (int32_t) ((start + j) % kCells);
    } else if (shape == 1) {   // the indexer's: ascending with gaps
        std::vector<int32_t> v((size_t) cap);
        for (auto& x : v) x = (int32_t) (rng() % (uint32_t) kCells);
        std::sort(v.begin(), v.begin() + w);
        std::copy(v.begin(), v.end(), ids);
    } else {   // unordered, with repeats
        for (int64_t j = 0; j < cap; ++j) ids[j] = (int32_t) (rng() % (uint32_t) kCells);
    }
}

// What ps_score_int_kernel has to compute, for one query head: Q = rint(q / step), step = max |q| / QMAX over each 64
// values, in the kernel's own FP32 (so the integers are the same ones); then exact integer sums and FP64.
// The largest gap to `got`, relative to the largest value the attention could give back (its weights sum to 1).
constexpr double INT_TOL = 2e-5;   // an FP32 softmax over 33 chunks; one 8-bit step in one query value moves the output more
struct HostPools { std::vector<int32_t> table; std::vector<int8_t> kq, vq; std::vector<float> ks, vs; };
double int_reference_gap(const HostPools& p, const k::QsaShapes& s, const float* q, int kvh, const int32_t* ids, int width,
                         int bits, const float* got) {
    const int D = (int) s.head_dim, qmax = bits == 8 ? 127 : 32767;
    std::vector<int32_t> qi((size_t) D);
    double step[4];
    for (int g = 0; g < 4; ++g) {
        float top = 0.0f;
        for (int d = g * 64; d < g * 64 + 64; ++d) top = std::fmax(top, std::fabs(q[d]));
        const float up = top > 0.0f ? (float) qmax / top : 0.0f;
        for (int d = g * 64; d < g * 64 + 64; ++d) qi[(size_t) d] = (int32_t) std::lrintf(q[d] * up);
        step[g] = (double) top / qmax / 16.0;
    }
    std::vector<int64_t> row;
    std::vector<double> score;
    for (int c = 0; c < width; ++c) {
        const int32_t page = p.table[(size_t) (ids[c] / s.page_size)];
        if (page < 0) continue;
        const int64_t r = (page * s.n_head_kv + kvh) * s.page_size + ids[c] % s.page_size;
        double x = 0.0;
        for (int g = 0; g < 4; ++g) {
            int32_t sum = 0;
            for (int d = g * 64; d < g * 64 + 64; ++d) sum += qi[(size_t) d] * p.kq[(size_t) (r * D + d)];
            x += (double) sum * p.ks[(size_t) (r * 4 + g)] * step[g];
        }
        row.push_back(r);
        score.push_back(x);
    }
    std::vector<double> out((size_t) D, 0.0);
    double total = 0.0, most = 0.0, gap = 0.0;
    const double best = score.empty() ? 0.0 : *std::max_element(score.begin(), score.end());
    for (size_t c = 0; c < row.size(); ++c) {
        const double w = std::exp(score[c] - best);
        total += w;
        for (int d = 0; d < D; ++d) out[(size_t) d] += w * p.vq[(size_t) (row[c] * D + d)] * p.vs[(size_t) (row[c] * 4 + d / 64)];
    }
    for (float x : p.vs) most = std::max(most, 127.0 * x);
    for (int d = 0; d < D; ++d) {
        const double e = std::fabs(got[d] - (total > 0.0 ? out[(size_t) d] / total : 0.0)) / most;
        gap = e <= gap ? gap : e;   // (a NaN stays)
    }
    return gap;
}

struct Harness {
    HostPools host;
    double worst = 0.0;
    k::QsaShapes s = k::qsa_real_shapes();
    k::QsaAttnPools pools;
    int32_t* table = nullptr;
    float *q = nullptr, *scratch_ref = nullptr, *scratch_new = nullptr, *attn_ref = nullptr, *attn_new = nullptr;
    int32_t *ids = nullptr, *steps = nullptr;
    int64_t max_q = 0, max_cap = 0;
    std::vector<void*> to_free;

    template <typename T> T* keep(T* p) { to_free.push_back(p); return p; }

    void init(std::mt19937& rng, int64_t max_q_, int64_t max_cap_) {
        max_q = max_q_;
        max_cap = max_cap_;
        const int64_t PS = s.page_size, pages = kCells / PS, H = s.n_head_kv, D = s.head_dim;
        std::vector<int32_t> tab((size_t) pages);   // logical page -> physical page: a permutation, with holes
        for (int64_t i = 0; i < pages; ++i) tab[(size_t) i] = (int32_t) i;
        std::shuffle(tab.begin(), tab.end(), rng);
        for (int64_t i = 0; i < pages; ++i)
            if (rng() % 32u == 0) tab[(size_t) i] = -1;
        for (int64_t i = kHole / PS; i < (kHole + 256) / PS; ++i) tab[(size_t) i] = -1;
        table = keep(upload(tab));
        host.table = tab;
        const int64_t rows = pages * H * PS;
        pools.page_table = table;
        std::vector<int8_t> c((size_t) (rows * D));
        for (auto& x : c) x = (int8_t) ((int) (rng() % 255u) - 127);
        pools.k_q = keep(upload(c));
        host.kq = c;
        for (auto& x : c) x = (int8_t) ((int) (rng() % 255u) - 127);
        pools.v_q = keep(upload(c));
        host.vq = c;
        std::vector<uint16_t> sc((size_t) (rows * (D / 64)));
        for (auto& x : sc) x = f16_scale_q8(rng());
        pools.k_scale = keep(upload(sc));
        host.ks = widen(sc);
        for (auto& x : sc) x = f16_scale_q8(rng());
        pools.v_scale = keep(upload(sc));
        host.vs = widen(sc);
        q = keep(dalloc<float>((size_t) (max_q * s.n_head * D)));
        ids = keep(dalloc<int32_t>((size_t) (max_q * max_cap)));
        steps = keep(dalloc<int32_t>((size_t) (max_q * k::kStepCount)));
        const size_t sf = (size_t) (k::qsa_decode_attn_scratch_floats(max_cap, s) * (uint64_t) max_q);
        scratch_ref = keep(dalloc<float>(sf));
        scratch_new = keep(dalloc<float>(sf));
        attn_ref = keep(dalloc<float>((size_t) (max_q * s.n_head * D)));
        attn_new = keep(dalloc<float>((size_t) (max_q * s.n_head * D)));
    }
    ~Harness() {
        for (void* p : to_free) strata::mem_route::routed_cudaFree(p);
    }

    // returns 0 identical (bits 8 / 16: as the CPU reference), 1 differs, -1 the candidate declined (build without the kernels)
    int run(int64_t cap, int n_q, int scr_q, const std::vector<int32_t>& widths, std::mt19937& rng, bool on_pascal,
            int bits, long long& nonzero) {
        const int64_t D = s.head_dim, NH = s.n_head;
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> hq((size_t) (n_q * NH * D));
        for (auto& x : hq) x = nd(rng);
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");
        std::vector<int32_t> hid((size_t) (n_q * cap));
        std::vector<int32_t> hst((size_t) (n_q * k::kStepCount), 0);
        for (int i = 0; i < n_q; ++i) {
            selection(hid.data() + (size_t) i * cap, cap, widths[(size_t) i], (int) (rng() % 3u), rng);
            hst[(size_t) i * k::kStepCount + k::kStepWidth] = widths[(size_t) i];
        }
        ck(cudaMemcpy(ids, hid.data(), hid.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
        const size_t n = (size_t) (n_q * NH * D);
        const size_t sbytes = (size_t) k::qsa_decode_attn_scratch_floats(cap, s) * (size_t) n_q * 4;

        // the reference: the pre-sm_75 chunk kernel and attn_merge_kernel
        ck(cudaMemset(scratch_ref, 0xFF, sbytes), "scratch_ref fill");
        ck(cudaMemset(attn_ref, 0xFF, n * 4), "attn_ref fill");
        k::qsa_decode_attn_chunks_only(q, pools, ids, steps, cap, s, scratch_ref, n_q, 1, nullptr);
        k::qsa_decode_attn_merge_only(steps, cap, s, scratch_ref, attn_ref, n_q, 0, nullptr);
        ck(cudaDeviceSynchronize(), "reference");
        std::vector<float> a(n), b(n);
        ck(cudaMemcpy(a.data(), attn_ref, n * 4, cudaMemcpyDeviceToHost), "read reference");
        nonzero = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(a[i])) { std::printf("FAIL: the reference has a non-finite value\n"); return 1; }
            if (a[i] != 0.0f) ++nonzero;
        }

        // the candidate: the scratch holds scr_q queries of the decode layout (the caller's attn_batch), junk in it
        ck(cudaMemset(scratch_new, 0xFF, sbytes), "scratch_new fill");
        ck(cudaMemset(attn_new, 0x7F, n * 4), "attn_new fill");
        const uint64_t scratch_floats = (uint64_t) scr_q * k::qsa_decode_attn_scratch_floats(cap, s);
        if (bits != 0) {
            if (!k::qsa_pattn_batch_int(bits, q, pools, ids, steps, cap, s, scratch_new, scratch_floats, attn_new, n_q, nullptr))
                return -1;
            ck(cudaDeviceSynchronize(), "integer query");
            ck(cudaMemcpy(b.data(), attn_new, n * 4, cudaMemcpyDeviceToHost), "read integer query");
            double gap = 0.0;
            for (int64_t h = 0; h < n_q * NH; ++h) {
                const int64_t z = h / NH;
                const double e = int_reference_gap(host, s, &hq[(size_t) (h * D)], (int) (h % NH / (NH / s.n_head_kv)),
                                                   &hid[(size_t) (z * cap)], widths[(size_t) z], bits, &b[(size_t) (h * D)]);
                gap = e <= gap ? gap : e;
            }
            worst = gap <= worst ? worst : gap;
            // wide selections spread the softmax, so the exact kernel's bytes cannot come out unless it is what ran
            const bool exact_ran = widths[0] >= 63 && a == b && nonzero > 0;
            if (gap <= INT_TOL && !exact_ran) return 0;
            std::fprintf(stderr, "FAIL cap %lld n_q %d scratch %d queries: %.1e from the CPU reference%s\n", (long long) cap, n_q, scr_q,
                        gap, exact_ran ? ", and the exact kernel's bytes" : "");
            return 1;
        }
        const bool took = k::qsa_pattn_batch_any_arch(q, pools, ids, steps, cap, s, scratch_new, scratch_floats, attn_new,
                                                      n_q, nullptr);
        if (!took) return -1;
        ck(cudaDeviceSynchronize(), "candidate");
        ck(cudaMemcpy(b.data(), attn_new, n * 4, cudaMemcpyDeviceToHost), "read candidate");
        bool same = std::memcmp(a.data(), b.data(), n * 4) == 0;
        if (!same) {
            size_t first = 0;
            while (first < n && std::memcmp(&a[first], &b[first], 4) == 0) ++first;
            std::printf("FAIL cap %lld n_q %d scratch %d queries, widths", (long long) cap, n_q, scr_q);
            for (int32_t w : widths) std::printf(" %d", w);
            std::printf(": first difference at query %lld head %lld dim %lld: %.9g vs %.9g\n",
                        (long long) (first / (NH * D)), (long long) (first / D % NH), (long long) (first % D), a[first],
                        b[first]);
        }
        if (on_pascal) {   // the checked entry takes the shapes, and the production path is the reference
            ck(cudaMemset(scratch_new, 0xFF, sbytes), "scratch_new refill");
            ck(cudaMemset(attn_new, 0x7F, n * 4), "attn_new refill");
            if (!k::qsa_pattn_batch(q, pools, ids, steps, cap, s, scratch_new, scratch_floats, attn_new, n_q, nullptr)) {
                std::printf("FAIL: qsa_pattn_batch declined on a compute capability 6 card (cap %lld n_q %d)\n",
                            (long long) cap, n_q);
                same = false;
            } else {
                ck(cudaDeviceSynchronize(), "checked entry");
                ck(cudaMemcpy(b.data(), attn_new, n * 4, cudaMemcpyDeviceToHost), "read checked entry");
                if (std::memcmp(a.data(), b.data(), n * 4) != 0) {
                    std::printf("FAIL: qsa_pattn_batch differs from the reference (cap %lld n_q %d)\n", (long long) cap, n_q);
                    same = false;
                }
            }
            ck(cudaMemset(scratch_new, 0xFF, sbytes), "scratch_new refill");
            k::qsa_decode_attn_batch(q, pools, ids, steps, cap, s, scratch_new, attn_new, n_q, nullptr);
            ck(cudaDeviceSynchronize(), "production");
            ck(cudaMemcpy(b.data(), attn_new, n * 4, cudaMemcpyDeviceToHost), "read production");
            if (std::memcmp(a.data(), b.data(), n * 4) != 0) {
                std::printf("FAIL: qsa_decode_attn_batch differs from the reference (cap %lld n_q %d)\n", (long long) cap,
                            n_q);
                same = false;
            }
        }
        return same ? 0 : 1;
    }
};
}  // namespace

int main(int argc, char** argv) {
    int device = 0, bits = 0;
    bool qwen4 = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) device = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--qwen4") == 0) qwen4 = true;
        else if (std::strcmp(argv[i], "--bits") == 0 && i + 1 < argc && (std::atoi(argv[i + 1]) == 8 || std::atoi(argv[i + 1]) == 16)) {
            bits = std::atoi(argv[++i]);
            qwen4 = true;
        } else {
            std::fprintf(stderr, "usage: qsa_pattn_parity [--device N] [--qwen4] [--bits 8|16]\n");
            return 2;
        }
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("SKIP: no GPU");
        return 77;
    }
    ck(cudaSetDevice(device), "cudaSetDevice");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
    const bool on_pascal = prop.major == 6;
    std::printf("qsa_pattn_parity on device %d (%s, %d.%d)%s\n", device, prop.name, prop.major, prop.minor,
                on_pascal ? ": the checked entry and the production path are compared too" : "");

    std::mt19937 rng(20261026u);
    Harness hx;
    if (qwen4) {
        strata::geo::select(true);
        hx.s.n_head = 16;
    }
    hx.init(rng, 40, 2112);

    const int32_t base_widths[] = {0, 1, 63, 64, 65, 1023, 1024, 1025, 2051, 2112};
    const int n_base = (int) (sizeof(base_widths) / sizeof(base_widths[0]));
    long long cases = 0, failed = 0, nonzero_total = 0;
    for (int64_t cap : {(int64_t) 64, (int64_t) 130, (int64_t) 2051, (int64_t) 2112}) {
        for (int n_q : {1, 2, 3, 7, 40}) {
            if (bits != 0 && n_q > 7) continue;   // (the CPU reference is slow)
            for (int scr_q : {n_q, 2}) {
                if (scr_q > n_q) continue;
                for (int wc = 0; wc < n_base + 3; ++wc) {
                    std::vector<int32_t> widths;
                    for (int i = 0; i < n_q; ++i)
                        widths.push_back(std::min<int32_t>((int32_t) cap, wc < n_base ? base_widths[wc] : base_widths[rng() % (uint32_t) n_base]));
                    long long nz = 0;
                    const int r = hx.run(cap, n_q, scr_q, widths, rng, on_pascal, bits, nz);
                    if (r < 0) {
                        std::puts(bits != 0 ? "SKIP: no integer-query kernels here (sm_61 or newer, CUDA with SAGUARO_PRE75_BUILD)"
                                            : "SKIP: this build has no sm_6x kernels (CUDA with SAGUARO_PRE75_BUILD)");
                        return 77;
                    }
                    nonzero_total += nz;
                    ++cases;
                    if (r != 0) ++failed;
                }
            }
        }
    }
    if (bits != 0) std::fprintf(stderr, "%d-bit query: at most %.1e from the CPU reference (limit %.0e)\n", bits, hx.worst, INT_TOL);
    std::printf("qsa_pattn_parity: %lld cases, %lld differ, %lld nonzero output values in all -> %s\n", cases, failed,
                nonzero_total, failed == 0 && nonzero_total > 0 ? "PASS" : "FAIL");
    return failed == 0 && nonzero_total > 0 ? 0 : 1;
}
