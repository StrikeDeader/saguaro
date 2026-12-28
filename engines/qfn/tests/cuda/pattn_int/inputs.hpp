// tests/cuda/pattn_int/inputs.hpp - the batches the accuracy test runs on: synthetic ones, and files that
// capture.cpp took from a real prompt read.  Test code; Qwen4-35B-A3B's shape only (2 KV heads, 8 query heads each).
#pragma once

#include "saguaro_qfn/core/kernel_settings.hpp"
#include "saguaro_qfn/core/mem_route.hpp"
#include "saguaro_qfn/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace pattn_int {

constexpr int G = 8, KV = 2, HD = 256, CHUNK = 64, SCALES = 4;   // SCALES: one fp16 scale per 64 values of a K or V row
constexpr int BLK = G * CHUNK + 2 * CHUNK + 2 * G;               // qsa_pattn.cu's PS_BLK: e[8][64], rows (int64)[64], m[8], l[8]
inline int chunks(int cap) { return (cap + CHUNK - 1) / CHUNK; }
inline size_t block_floats(int cap, int n_q) { return (size_t) n_q * KV * chunks(cap) * BLK; }

inline void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "pattn_int: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}

/// A batch of prompt queries, device pointers: qsa_pattn_batch's arguments.  `blocks` is its scratch.
struct Batch {
    const float* q;
    strata::kernels::QsaAttnPools pools;
    const int32_t *ids, *steps;
    int cap, n_q;
    float *blocks, *attn;
};

/// True if `device` is an sm_61 card (and it is now the current one).
inline bool use_sm61(int device) {
    int n = 0, major = 0, minor = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || device >= n) return false;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    return major == 6 && minor == 1 && cudaSetDevice(device) == cudaSuccess;
}

/// f(i, n) for each run of consecutive pool rows, rows[i] .. rows[i] + n - 1
template <class F> void runs(const std::vector<int64_t>& rows, F f) {
    for (size_t i = 0, e; i < rows.size(); i = e) {
        for (e = i + 1; e < rows.size() && rows[e] == rows[e - 1] + 1;) ++e;
        f(i, e - i);
    }
}

/// One batch on the host.  `rows` names the pool rows that k / v hold: a capture keeps only the rows its queries read,
/// at their own places in the pool, so the card's caches see the addresses they saw in the engine.
struct Inputs {
    std::vector<int32_t> head;                // {n_q, cap, GPU, layer, position of the first query}
    std::vector<float> q;                     // [n_q][16][256]
    std::vector<int32_t> ids, steps, table;   // [n_q][cap], [n_q][kStepCount], [page]
    std::vector<int64_t> rows;
    std::vector<int8_t> k, v;                 // [rows][256]
    std::vector<uint16_t> ks, vs;             // [rows][4], fp16
    int n_q() const { return head[0]; }
    int cap() const { return head[1]; }
    int width(int z) const { return steps[(size_t) z * strata::kernels::kStepCount + strata::kernels::kStepWidth]; }

    bool file(const char* path, bool write) {   // one walk over the arrays, for both directions
        std::FILE* f = std::fopen(path, write ? "wb" : "rb");
        if (!f) return false;
        bool ok = true;
        const auto io = [&](auto& x) {
            uint64_t n = x.size();
            ok = ok && (write ? std::fwrite(&n, 8, 1, f) : std::fread(&n, 8, 1, f)) == 1;
            if (!ok) return;
            x.resize(n);
            ok = (write ? std::fwrite(x.data(), sizeof(x[0]), n, f) : std::fread(x.data(), sizeof(x[0]), n, f)) == n;
        };
        io(head); io(q); io(ids); io(steps); io(table); io(rows); io(k); io(v); io(ks); io(vs);
        return std::fclose(f) == 0 && ok;
    }
};

/// The K and V scale of group i % 4 of row i / 4 in the synthetic pools: 1, 1.25, 1.5 or 1.75 / 64, so a mixed-up group shows.
inline int scale_step(size_t i) { return (int) ((i + i / 4) % 4); }
inline double synthetic_scale(size_t i) { return (4 + scale_step(i)) / 256.0; }

/// `n_q` neighbouring queries at the end of a `cells`-cell prompt, 2,051 cells each: the latest 515 and 384 blocks of 4
/// older ones, of which each query replaces the share `fresh`.  Norms as on real queries (|q| and |k| near 21 and 23).
inline Inputs synthetic(int n_q, int cells, double fresh, unsigned seed) {
    constexpr int CAP = 2051, OLD = 384;
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.3f);
    Inputs in;
    in.head = {n_q, CAP, 0, -1, cells - n_q};
    in.q.resize((size_t) n_q * G * KV * HD);
    for (float& x : in.q) x = normal(rng);
    in.table.resize((size_t) cells / 4 + 1);
    std::iota(in.table.begin(), in.table.end(), 0);
    in.rows.resize(in.table.size() * KV * 4);
    std::iota(in.rows.begin(), in.rows.end(), 0);
    for (auto* codes : {&in.k, &in.v}) {
        codes->resize(in.rows.size() * HD);
        for (size_t i = 0; i < codes->size(); i += 4) {
            const uint32_t r = rng();
            for (int j = 0; j < 4; ++j) (*codes)[i + j] = (int8_t) std::max<int>((int8_t) (r >> (8 * j)), -127);
        }
    }
    in.ks.resize(in.rows.size() * SCALES);
    for (size_t i = 0; i < in.ks.size(); ++i) in.ks[i] = (uint16_t) (0x2400 + 0x100 * scale_step(i));   // (fp16)
    in.vs = in.ks;
    in.steps.assign((size_t) n_q * strata::kernels::kStepCount, CAP);
    std::vector<int32_t> old(OLD);
    const int blocks = (cells - n_q - 515) / 4;
    for (int32_t& b : old) b = (int32_t) (rng() % blocks);
    for (int z = 0; z < n_q; ++z) {
        for (int i = 0, n = (int) (fresh * OLD); i < n; ++i) old[(size_t) (z * n + i) % OLD] = (int32_t) (rng() % blocks);
        std::vector<int32_t> s = old;
        std::sort(s.begin(), s.end());
        for (int32_t b : s) for (int j = 0; j < 4; ++j) in.ids.push_back(4 * b + j);
        for (int j = 514; j >= 0; --j) in.ids.push_back(cells - n_q + z - j);
    }
    return in;
}

/// A batch on the card, with room for the outputs.
struct OnCard {
    Batch b{};
    std::vector<void*> mine;
    template <class T> T* room(size_t n) {
        T* p = nullptr;
        ck(strata::mem_route::routed_cudaMalloc((void**) &p, n * sizeof(T) + 256), "cudaMalloc");
        ck(cudaMemset(p, 0, n * sizeof(T) + 256), "cudaMemset");
        mine.push_back(p);
        return p;
    }
    template <class T> T* put(const std::vector<T>& h) {
        T* p = room<T>(h.size());
        ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
        return p;
    }
    template <class T> T* pool(const std::vector<T>& h, const std::vector<int64_t>& rows, int per_row) {
        T* p = room<T>((size_t) (*std::max_element(rows.begin(), rows.end()) + 1) * per_row);
        runs(rows, [&](size_t i, size_t n) {
            ck(cudaMemcpy(p + rows[i] * per_row, &h[i * per_row], n * per_row * sizeof(T), cudaMemcpyHostToDevice), "upload");
        });
        return p;
    }
    explicit OnCard(const Inputs& in) {
        b.q = put(in.q); b.ids = put(in.ids); b.steps = put(in.steps); b.pools.page_table = put(in.table);
        b.pools.k_q = pool(in.k, in.rows, HD); b.pools.k_scale = pool(in.ks, in.rows, SCALES);
        b.pools.v_q = pool(in.v, in.rows, HD); b.pools.v_scale = pool(in.vs, in.rows, SCALES);
        b.cap = in.cap(); b.n_q = in.n_q();
        b.blocks = room<float>(2 * block_floats(b.cap, b.n_q));   // twice: the integer queries follow the blocks
        b.attn = room<float>(in.q.size());
    }
    ~OnCard() { for (void* p : mine) strata::mem_route::routed_cudaFree(p); }
};

}  // namespace pattn_int
