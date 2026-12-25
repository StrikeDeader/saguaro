// The Metal head against the CPU backend's arithmetic (glimmer_linear_body.inc, as head_cpu.cpp runs it): the window layout,
// a vocab shard, the scale and the softcap, on random Q4_K weights.
#include "glimmer/kernels/head.hpp"

#include <string>

#include "saguaro/kernels/glimmer_linear_body.inc"

#include "saguaro_qfn/gpu/runtime.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace gk = glimmer::kernels;
namespace mk = maya::kernels;
namespace gpu = strata::gpu;

int main() try {
    std::mt19937 rng(20261226);
    std::normal_distribution<float> nd;
    const int64_t n_in = 6656, vocab = 1000, width = 2, rows = 9;
    const size_t wr = mk::weight_bytes(12, n_in, 1), xr = mk::q8_1_row_bytes(n_in);
    std::vector<uint8_t> w(wr * (size_t) vocab), xq(xr * (size_t) rows);
    for (uint8_t& b : w) b = (uint8_t) rng();
    for (size_t i = 0; i < w.size(); i += 144) {   // sizes that take the logits well into the cap
        const uint16_t h[2] = {mk::f16_from_f32(0.004f), mk::f16_from_f32(0.004f * 7.5f)};
        std::memcpy(&w[i], h, 4);
    }
    std::vector<float> x((size_t) (n_in * rows));
    for (float& f : x) f = nd(rng);
    for (size_t b = 0; b < x.size() / 32; ++b) mk::detail::quantize_q81_block(&x[b * 32], (mk::detail::Q81Block*) &xq[b * 36]);
    auto up = [](const void* src, size_t n) {
        void* p = nullptr;
        if (gpu::malloc_device(&p, n) != gpu::kSuccess || gpu::memcpy_sync(p, src, n, gpu::kHostToDevice) != gpu::kSuccess)
            throw std::runtime_error("upload failed");
        return p;
    };
    void *dw = up(w.data(), w.size()), *dx = up(x.data(), x.size() * 4), *dq = up(xq.data(), xq.size());
    int fail = 0;
    for (bool q : {true, false})
        for (float cap : {20.0f, 0.0f}) {
            const int64_t off = 300, len = 600;
            std::vector<float> want((size_t) (rows * width * vocab), -7.0f), got(want);   // -7: cells the head must leave alone
            for (int64_t o = 0; o < len; ++o)
                for (int64_t r = 0; r < rows; ++r) {
                    const double s = q ? mk::detail::dot_q81_act(12, &w[(size_t) o * wr], n_in, &xq[(size_t) r * xr])
                                       : mk::detail::dot_f32_act(12, &w[(size_t) o * wr], n_in, &x[(size_t) (r * n_in)]);
                    want[(size_t) (r * width * vocab + off + o)] = mk::detail::head_epilogue((float) s, 0.19612f, cap, gk::head_inv_cap(cap));
                }
            float* win = (float*) up(got.data(), got.size() * 4);
            if (q) gk::head_q(12, dw, dq, win, n_in, vocab, rows, width, off, len, 0.19612f, cap, nullptr);
            else gk::head(12, dw, (const float*) dx, win, n_in, vocab, rows, width, off, len, 0.19612f, cap, nullptr);
            if (gpu::memcpy_sync(got.data(), win, got.size() * 4, gpu::kDeviceToHost) != gpu::kSuccess) throw std::runtime_error("download failed");
            double worst = 0, top = 0;
            for (size_t i = 0; i < want.size(); ++i) {
                const double e = std::fabs((double) got[i] - want[i]);
                worst = std::isfinite(e) ? std::max(worst, e) : INFINITY;
                top = std::max(top, (double) std::fabs(want[i]));
            }
            const bool ok = worst <= 1e-5 * top;
            fail += !ok;
            std::printf("%-4s head%s, softcap %2.0f: worst %.2e of %.1f (bar 1e-05 of it)\n", ok ? "ok" : "FAIL", q ? "_q" : "  ", cap, worst, top);
            gpu::free_device(win);
        }
    std::printf("4 checks, %d failed\n", fail);
    return fail != 0;
} catch (const std::exception& e) { std::printf("FAIL %s\n", e.what()); return 1; }
