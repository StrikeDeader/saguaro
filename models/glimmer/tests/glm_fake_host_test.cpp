// GL0.3a's fake-backend test: the CUDA path's host logic - the store resolution, the append's slot /
// region placement and the two-span view - run end to end over the fake device (src/gpu/fake, the
// engines' memory code's own backend): every store buffer and every input / output is a cudaMalloc'd
// "device" allocation, the CPU backend (models/glimmer/kernels/glm_attn_cpu.cpp, compiled into this test
// unmodified - the qfn_source_test pattern) reads and writes them, and the readback proves the bytes
// landed where the resolution says: the ring slot pos % capacity, the global store's host region [0,
// split) then its VRAM window [split, n), both sides.  The expected record bytes are the test's own
// rms_norm + RoPE transcription (ref.py's order - the golden test holds the kernels to it); the
// arithmetic's parity is not this test's job, the placement is.
//
// Plus the two-span equivalence: the same conversation decoded over an all-VRAM store (split 0, one
// span) and over a host-tier + VRAM-window store (split 4, two spans) gives bit-identical attention
// outputs - the view's spans are the decode's input and nothing else.
#include <cuda_runtime.h>   // the fake's compat shim (src/gpu/fake/compat), first on the include path

#include "glimmer/kernels/glm_attn.hpp"
#include "gpu_fake.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace gf = maya::gpu::fake;
using namespace glimmer::kernels;
using maya::kernels::GlmAttnShapes;
using maya::kernels::GlmKvView;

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

struct Rng {
    uint64_t s;
    float next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z = z ^ (z >> 31);
        const double u = (double) (z >> 11) * (1.0 / 9007199254740992.0);
        return (float) (2.0 * u - 1.0);
    }
};

// ref.py's rms_norm in ggml-cpu's order - the f32 path (ref.py:26 is np.sqrt on float32 operands, and the
// shared kernel's CPU twin is the same f32 add / sqrt / divide), so the record compares bit for bit - and
// one row's RoPE rotation (the golden test's own transcription is an f64-sqrt approximation, fine under
// its 1e-5 golden bar, not under a bit compare)
static void rms_norm(const float* x, const float* w, int64_t n, float eps, float* y) {
    double s = 0;
    for (int64_t i = 0; i < n; ++i) s += (double) x[i] * x[i];
    const float mean = (float) (s / (double) n);
    const float scale = 1.0f / std::sqrt(mean + eps);
    for (int64_t i = 0; i < n; ++i) y[i] = (x[i] * scale) * w[i];
}

static void rope_row(const float* x, float* y, int64_t hd, float pos, float base) {
    const float ts = glm_rope_theta_scale(base, hd);
    std::vector<float> ct((size_t) hd / 2), st((size_t) hd / 2);
    glm_rope_table(ct.data(), st.data(), hd, ts, pos);
    for (int64_t i = 0; i < hd / 2; ++i) {
        const float v0 = x[2 * i], v1 = x[2 * i + 1];
        y[2 * i] = v0 * ct[i] - v1 * st[i];
        y[2 * i + 1] = v0 * st[i] + v1 * ct[i];
    }
}

static void* dev(size_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess || !p) {
        std::fprintf(stderr, "FAIL: cudaMalloc(%zu)\n", bytes);
        ++g_fail;
        return nullptr;
    }
    return p;
}

static void to_dev(const std::vector<float>& h, void* p) {
    if (cudaMemcpy(p, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: cudaMemcpy upload\n");
        ++g_fail;
    }
}

static std::vector<float> readback(const void* p, size_t floats) {
    std::vector<float> h(floats);
    if (cudaMemcpy(h.data(), const_cast<void*>(p), floats * sizeof(float), cudaMemcpyDeviceToHost) !=
        cudaSuccess) {
        std::fprintf(stderr, "FAIL: cudaMemcpy readback\n");
        ++g_fail;
    }
    return h;
}

int main() {
    gf::Config cfg;
    cfg.vram_bytes = 64ull << 20;
    gf::configure(cfg);

    // the tiny geometry, the plan's ring numbers; the inputs' layout is [T][rows][qdim / kdim]
    const int64_t rows = 2, n_heads = 2, n_kv = 1, hd = 64, qdim = n_heads * hd, kdim = n_kv * hd;
    const float eps = 1e-5f, base = 500000.0f;
    const int64_t window = 2048, cap = glm_ring_capacity(window);
    const GlmAttnShapes s{rows, n_heads, n_kv, hd};
    Rng rng{0x5DEECE66Dull};
    const int64_t T_loc = 6, T_glob = 12;
    std::vector<float> q_in((size_t) T_glob * rows * qdim), gate_in(q_in.size());
    std::vector<float> k_in((size_t) T_glob * rows * kdim), v_in(k_in.size());
    for (float& x : q_in) x = rng.next();
    for (float& x : gate_in) x = rng.next() * 2.0f;
    for (float& x : k_in) x = rng.next();
    for (float& x : v_in) x = rng.next();
    std::vector<float> qnw((size_t) hd), knw((size_t) hd);
    for (int64_t d = 0; d < hd; ++d) {
        qnw[d] = 0.5f + rng.next() * 0.5f;
        knw[d] = 0.5f + rng.next() * 0.5f;
    }
    void* q_dev = dev(q_in.size() * 4), *k_dev = dev(k_in.size() * 4), *v_dev = dev(v_in.size() * 4),
         *gate_dev = dev(gate_in.size() * 4);
    to_dev(q_in, q_dev);
    to_dev(k_in, k_dev);
    to_dev(v_in, v_dev);
    to_dev(gate_in, gate_dev);

    // the step's scratch (host: the CPU backend's own space) and the per-step outputs (device)
    std::vector<float> q_normed((size_t) rows * qdim), k_normed((size_t) rows * kdim);
    std::vector<GlmKvView> views((size_t) rows * n_kv);
    std::vector<float> partials((size_t) maya::kernels::glimmer_attn_partials_elems(rows, n_kv, 8, s.gqa(), hd));
    GlmStepBufs bufs;
    bufs.q_normed = q_normed.data();
    bufs.k_normed = k_normed.data();
    bufs.views = views.data();
    bufs.partials = partials.data();
    std::vector<int64_t> pos((size_t) rows);
    void* attn_dev = dev((size_t) rows * qdim * 4), *gated_dev = dev((size_t) rows * qdim * 4),
         *sig_dev = dev((size_t) rows * qdim * 4);

    // ---- the local layer: the ring at the plan's capacity, F32 records at slot pos % capacity ----
    {
        std::vector<GlmRingStore> rings((size_t) rows);
        std::vector<void*> allocs;
        for (int64_t r = 0; r < rows; ++r) {
            rings[r].k = dev((size_t) cap * n_kv * hd * 4);
            rings[r].v = dev((size_t) cap * n_kv * hd * 4);
            allocs.insert(allocs.end(), {rings[r].k, rings[r].v});
            rings[r].capacity = cap;
            rings[r].window = window;
            rings[r].fmt = maya::kernels::kGlmKvF32;
            cudaMemset(rings[r].k, 0, (size_t) cap * n_kv * hd * 4);
            cudaMemset(rings[r].v, 0, (size_t) cap * n_kv * hd * 4);
        }
        for (int64_t t = 0; t < T_loc; ++t) {
            for (int64_t r = 0; r < rows; ++r) pos[r] = t + r;
            const size_t qb = (size_t) (t * rows) * qdim, kb = (size_t) (t * rows) * kdim;
            glm_attn_decode_step((float*) q_dev + qb, (float*) k_dev + kb, (float*) v_dev + kb,
                                 (float*) gate_dev + qb, qnw.data(), knw.data(), pos.data(), true, base, eps,
                                 rings.data(), nullptr, s, maya::kernels::kGlmKvF32, 0, bufs,
                                 (float*) attn_dev, (float*) gated_dev, (float*) sig_dev, nullptr);
        }
        // every written slot holds the expected records, bit for bit (F32: the record IS the value's bytes)
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t t = 0; t < T_loc; ++t) {
                const int64_t p = t + r, slot = p % cap;
                const size_t bi = (size_t) (t * rows + r) * kdim;
                std::vector<float> normed((size_t) hd), expect_k((size_t) hd), expect_v((size_t) hd);
                rms_norm(k_in.data() + bi, knw.data(), hd, eps, normed.data());
                rope_row(normed.data(), expect_k.data(), hd, (float) p, base);
                for (int64_t d = 0; d < hd; ++d) expect_v[d] = v_in[bi + d];
                const auto kb2 = readback((const char*) rings[r].k + (size_t) slot * n_kv * hd * 4, hd);
                const auto vb = readback((const char*) rings[r].v + (size_t) slot * n_kv * hd * 4, hd);
                CHECK(kb2 == expect_k, "ring row %lld position %lld: the K record's bytes differ", (long long) r,
                      (long long) p);
                CHECK(vb == expect_v, "ring row %lld position %lld: the V record's bytes differ", (long long) r,
                      (long long) p);
            }
        // nothing past the written slots moved (row r wrote slots r .. r + T_loc - 1)
        for (int64_t r = 0; r < rows; ++r) {
            const auto tail = readback((const char*) rings[r].k + (size_t) (r + T_loc) * n_kv * hd * 4, hd);
            for (float x : tail)
                CHECK(x == 0.0f, "ring row %lld: a slot past the written positions moved", (long long) r);
        }
        CHECK(gf::last_error() == gf::kSuccess, "the local run left no device error");
        for (void* p : allocs) cudaFree(p);
    }

    // ---- the global layer: the host tier then the VRAM window; the two-span equivalence ----
    {
        auto run_global = [&](int64_t split, bool check, std::vector<std::vector<float>>& out_attn,
                              std::vector<std::vector<float>>& out_gated) {
            std::vector<GlmGlobalStore> globals((size_t) rows);
            std::vector<void*> allocs;
            for (int64_t r = 0; r < rows; ++r) {
                globals[r].host_k = dev((size_t) 64 * n_kv * hd * 4);
                globals[r].host_v = dev((size_t) 64 * n_kv * hd * 4);
                globals[r].vram_k = dev((size_t) 64 * n_kv * hd * 4);
                globals[r].vram_v = dev((size_t) 64 * n_kv * hd * 4);
                allocs.insert(allocs.end(), {globals[r].host_k, globals[r].host_v, globals[r].vram_k,
                                             globals[r].vram_v});
                globals[r].host_cap = 64;
                globals[r].vram_cap = 64;
                globals[r].split = split;
                globals[r].n = 0;
                globals[r].fmt = maya::kernels::kGlmKvF32;
            }
            out_attn.assign((size_t) T_glob, std::vector<float>());
            out_gated.assign((size_t) T_glob, std::vector<float>());
            for (int64_t t = 0; t < T_glob; ++t) {
                for (int64_t r = 0; r < rows; ++r) pos[r] = t + r;
                const size_t qb = (size_t) (t * rows) * qdim, kb = (size_t) (t * rows) * kdim;
                std::vector<float> a((size_t) rows * qdim), g((size_t) rows * qdim);
                glm_attn_decode_step((float*) q_dev + qb, (float*) k_dev + kb, (float*) v_dev + kb,
                                     (float*) gate_dev + qb, qnw.data(), knw.data(), pos.data(), false, base,
                                     eps, nullptr, globals.data(), s, maya::kernels::kGlmKvF32, 0, bufs,
                                     a.data(), g.data(), nullptr, nullptr);
                out_attn[(size_t) t] = a;
                out_gated[(size_t) t] = g;
            }
            if (check) {
                // the placement: row r's store holds positions r .. r + T_glob - 1; position p's record
                // sits at the host slot p (p < split) or the VRAM slot p - split, K normed (the global
                // layer is NoPE - no rope), V raw - bit for bit (read before the frees below)
                for (int64_t r = 0; r < rows; ++r) {
                    const GlmGlobalStore& st = globals[(size_t) r];
                    for (int64_t t = 0; t < T_glob; ++t) {
                        const int64_t p = t + r;
                        const size_t bi = (size_t) (t * rows + r) * kdim;
                        std::vector<float> expect_k((size_t) hd);
                        rms_norm(k_in.data() + bi, knw.data(), hd, eps, expect_k.data());
                        const bool in_host = p < st.split;
                        const int64_t slot = in_host ? p : p - st.split;
                        void* const kbuf = in_host ? st.host_k : st.vram_k;
                        void* const vbuf = in_host ? st.host_v : st.vram_v;
                        const auto kb2 = readback((const char*) kbuf + (size_t) slot * n_kv * hd * 4, hd);
                        const auto vb = readback((const char*) vbuf + (size_t) slot * n_kv * hd * 4, hd);
                        CHECK(kb2 == expect_k,
                              "global row %lld position %lld (%s slot %lld): the K record differs",
                              (long long) r, (long long) p, in_host ? "host" : "vram", (long long) slot);
                        const std::vector<float> expect_v(v_in.begin() + bi, v_in.begin() + bi + hd);
                        CHECK(vb == expect_v, "global row %lld position %lld: the V record differs",
                              (long long) r, (long long) p);
                    }
                }
            }
            for (void* p : allocs) cudaFree(p);
        };
        std::vector<std::vector<float>> a_all, g_all, a_split, g_split;
        run_global(0, false, a_all, g_all);
        run_global(4, true, a_split, g_split);
        // the equivalence: one span (all VRAM) and two spans (host tier + window) agree bit for bit
        for (size_t t = 0; t < a_all.size(); ++t) {
            CHECK(a_all[t] == a_split[t], "step %zu: the all-VRAM and split views' attn_out differ", t);
            CHECK(g_all[t] == g_split[t], "step %zu: the all-VRAM and split views' gated differ", t);
        }
        CHECK(gf::last_error() == gf::kSuccess, "the global runs left no device error");
    }

    cudaFree(q_dev);
    cudaFree(k_dev);
    cudaFree(v_dev);
    cudaFree(gate_dev);
    cudaFree(attn_dev);
    cudaFree(gated_dev);
    cudaFree(sig_dev);
    std::printf("glm_fake_host_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}