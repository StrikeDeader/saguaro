// models/nemochonk/tests/moe_read_device_test.cpp - on a card: the experts' three paths (a step's per-pick rows, the work
// list, a read's grouped products) against the CPU rows of moe.hpp, for the expert types the published files hold.
#include "nemochonk/moe/moe.hpp"
#include "nemochonk/moe/moe_gpu.cuh"
#include "nemochonk/moe/moe_pick.hpp"
#include "nemochonk/moe/moe_read.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

using namespace nemochonk::moe;

namespace {
int fails = 0;
constexpr size_t lat = 768, ffn = 4096, k = 4, T = 100;

struct Ty { uint32_t t; const char* name; size_t block; int d0, d1; };   // the f16 scales' places in a block (-1: none)
const Ty kMx{kTypeMXFP4, "MXFP4", 17, -1, -1}, kQ2{kTypeQ2_K, "Q2_K", 84, 80, 82}, kQ3{kTypeQ3_K, "Q3_K", 110, 108, -1},
    kI2{kTypeIQ2_XXS, "IQ2_XXS", 66, 0, -1}, kI2x{kTypeIQ2_XS, "IQ2_XS", 74, 0, -1}, kI3{kTypeIQ3_S, "IQ3_S", 110, 0, -1},
    kI3x{kTypeIQ3_XXS, "IQ3_XXS", 98, 0, -1}, kI1{kTypeIQ1_S, "IQ1_S", 50, 0, -1}, kI2s{kTypeIQ2_S, "IQ2_S", 82, 0, -1},
    kI4{kTypeIQ4_XS, "IQ4_XS", 136, 0, -1}, kQ4{kTypeQ4_K, "Q4_K", 144, 0, 2}, kQ5{kTypeQ5_K, "Q5_K", 176, 0, 2},
    kQ6{kTypeQ6_K, "Q6_K", 210, 208, -1};

std::vector<uint8_t> rows(const Ty& t, size_t n, std::mt19937& g) {   // random codes, scales near 1e-3
    std::vector<uint8_t> v(n);
    for (auto& b : v) b = (uint8_t) g();
    for (size_t i = 0; i + t.block <= n; i += t.block) {
        if (t.t == kTypeMXFP4) v[i] = (uint8_t) (118 + g() % 4);
        for (int d : {t.d0, t.d1})
            if (d >= 0) {
                const uint16_t h = (uint16_t) (0x1200 + g() % 0x400);
                std::memcpy(&v[i + (size_t) d], &h, 2);
            }
    }
    return v;
}
template <class V>
V* up(const std::vector<V>& v) {
    void* p = nullptr;
    if (cudaMalloc(&p, v.size() * sizeof(V)) != cudaSuccess) std::printf("no memory\n"), std::exit(1);
    cudaMemcpy(p, v.data(), v.size() * sizeof(V), cudaMemcpyHostToDevice);
    return static_cast<V*>(p);
}
double off(const std::vector<float>& ref, const float* card, size_t n) {
    std::vector<float> h(n);
    cudaMemcpy(h.data(), card, n * 4, cudaMemcpyDeviceToHost);
    double e = 0, r = 0;
    for (size_t i = 0; i < n; ++i) e += (h[i] - ref[i]) * (double) (h[i] - ref[i]), r += (double) ref[i] * ref[i];
    const double q = std::sqrt(e / r);
    return std::isfinite(q) ? q : 1e9;
}
void say(const char* path, const Ty& u, const Ty& d, size_t ne, double e) {
    const bool ok = e < 0.02;   // (the card rounds activations by 32 values, the reference the IQ and Q2_K rows by 256: up to 0.016)
    fails += !ok;
    std::printf("%-4s %-10s up %-7s down %-7s %3zu experts: off by %.5f of the size\n", ok ? "ok" : "FAIL", path, u.name, d.name, ne, e);
}

void pair(const Ty& tu, const Ty& td, size_t ne) {
    std::mt19937 g(7);
    const size_t ru = row_bytes(tu.t, lat), rd_ = row_bytes(td.t, ffn);
    const std::vector<uint8_t> wu = rows(tu, ne * ffn * ru, g), wd = rows(td, ne * lat * rd_, g);
    std::normal_distribution<float> nd(0, 1);
    std::vector<float> x(T * lat), w(T * k);
    for (float& v : x) v = nd(g);
    for (float& v : w) v = 0.1f + 0.2f * std::fabs(nd(g));
    std::vector<int32_t> ids(T * k), cnt(ne), offs(ne + 1), it, ij;
    for (size_t t = 0; t < T; ++t) {
        std::vector<int32_t> p(ne);
        for (size_t e = 0; e < ne; ++e) p[e] = (int32_t) e;
        std::shuffle(p.begin(), p.end(), g);
        std::sort(p.begin(), p.begin() + k);
        std::copy(p.begin(), p.begin() + k, ids.begin() + (long) (t * k));
    }
    for (size_t e = 0; e < ne; ++e) {
        offs[e] = (int32_t) it.size();
        for (size_t i = 0; i < T * k; ++i)
            if (ids[i] == (int32_t) e) it.push_back((int32_t) (i / k)), ij.push_back((int32_t) (i % k)), ++cnt[e];
    }
    offs[ne] = (int32_t) it.size();
    const float clamp = 16.0f;
    std::vector<float> slots(T * k * lat), sum(T * lat);
    std::vector<std::thread> th;
    for (size_t q = 0; q < 8; ++q)
        th.emplace_back([&, q] {
            std::vector<int8_t> c(ffn);
            std::vector<float> d(ffn / 32 + 1), a(ffn);
            for (size_t i = q; i < T * k; i += 8) {
                const size_t e = (size_t) ids[i];
                act_quant(tu.t, &x[i / k * lat], lat, c.data(), d.data());
                for (size_t o = 0; o < ffn; ++o) relu2_one(qrow_dot(tu.t, &wu[(e * ffn + o) * ru], lat, c.data(), d.data()), &a[o], clamp);
                act_quant(td.t, a.data(), ffn, c.data(), d.data());
                for (size_t o = 0; o < lat; ++o) slots[i * lat + o] = qrow_dot(td.t, &wd[(e * lat + o) * rd_], ffn, c.data(), d.data());
            }
        });
    for (auto& t : th) t.join();
    for (size_t i = 0; i < T * k; ++i)
        for (size_t o = 0; o < lat; ++o) sum[i / k * lat + o] += w[i] * slots[i * lat + o];

    Layer L;
    L.p.latent = lat, L.p.ffn = ffn, L.p.experts = (uint32_t) ne, L.p.top_k = k, L.p.dim = 3072, L.p.clamp = clamp;
    L.t_up = tu.t, L.t_down = td.t;
    Buffers B;
    B.latent = up(x), B.ids = up(ids), B.weights = up(w), B.counts = up(cnt), B.offsets = up(offs), B.items_t = up(it), B.items_j = up(ij);
    uint8_t *cu = up(wu), *cd = up(wd);
    std::vector<const uint8_t*> tu_h(ne), td_h(ne);
    for (size_t e = 0; e < ne; ++e) tu_h[e] = cu + e * ffn * ru, td_h[e] = cd + e * lat * rd_;
    const uint8_t **ut = up(tu_h), **dt = up(td_h);
    B.a = up(std::vector<float>(T * k * ffn)), B.slots = up(std::vector<float>(T * k * lat));
    const cudaStream_t s = cudaStreamPerThread;
    if (moe_gpu_direct(B, L, 40)) {
        moe_gpu_experts(B, L, 40, s, ut, dt);
        cudaStreamSynchronize(s);
        say("per pick", tu, td, ne, off(slots, B.slots, 40 * k * lat));
    }
    moe_gpu_experts(B, L, T, s, ut, dt);
    cudaStreamSynchronize(s);
    say("work list", tu, td, ne, off(slots, B.slots, T * k * lat));
    void* scratch = nullptr;
    if (rd::supported(tu.t, td.t, lat, ffn)) {
        for (int64_t batch : {(int64_t) (T * k), (int64_t) 150}) {   // whole, and split over batches
            const size_t n = rd::scratch_bytes(T, k, (int64_t) ne, lat, ffn, batch);
            cudaMalloc(&scratch, n);
            rd::Part p;
            p.t_up = tu.t, p.t_down = td.t, p.T = T, p.k = k, p.ne = (int64_t) ne, p.lat = lat, p.ffn = ffn, p.clamp = clamp;
            p.latent = B.latent, p.ids = B.ids, p.weights = B.weights, p.up_tab = ut, p.down_tab = dt;
            p.scratch = scratch, p.batch = batch, p.a = B.a, p.y = B.slots;
            p.sum = up(std::vector<float>(T * lat));
            try {
                rd::run(p, s);
                cudaStreamSynchronize(s);
                say("grouped", tu, td, ne, off(sum, p.sum, T * lat));
            } catch (const std::exception& e) {
                ++fails, std::printf("FAIL grouped    up %-7s down %-7s %3zu experts: %s\n", tu.name, td.name, ne, e.what());
            }
            cudaFree(p.sum), cudaFree(scratch);
        }
    }
    for (void* p : {(void*) B.latent, (void*) B.ids, (void*) B.weights, (void*) B.counts, (void*) B.offsets, (void*) B.items_t,
                    (void*) B.items_j, (void*) B.a, (void*) B.slots, (void*) cu, (void*) cd, (void*) ut, (void*) dt})
        cudaFree(p);
}
}  // namespace

int main() {
    rd::install_picks();
    for (size_t ne : {(size_t) 128, (size_t) 32, (size_t) 16}) {   // the products' 16, 32 and 64 column tiles
        pair(kMx, kMx, ne);
        pair(kMx, kQ2, ne);
        pair(kQ2, kQ2, ne);
        pair(kI2, kI2, ne);
    }
    pair(kI1, kI2s, 128), pair(kI2s, kI1, 128), pair(kI4, kQ4, 128), pair(kQ5, kQ6, 128), pair(kQ6, kQ5, 128), pair(kQ4, kI4, 128);
    pair(kI2, kQ2, 128), pair(kI2x, kI3, 128), pair(kI3x, kQ3, 128);
    std::printf("%d failed\n", fails);
    return fails != 0;
}
