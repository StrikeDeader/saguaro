// The weight multiply over Glimmer's real shapes (tp 2) on one card: native_mmvq (groups of 8 rows) against the
// interleaved and the tensor-core kernels, microseconds a call, and the tensor-core kernel's largest difference from
// native_mmvq over the output's RMS.  --tune also sweeps the tensor-core kernel's launch shapes.
#include "saguaro/kernels/mmvq_tc.hpp"
#include "saguaro/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

using namespace maya::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(1);
    }
}
// Microseconds a call: bursts of about 2 ms with rests, as a verify step runs them (a T4 held busy meets its power cap
// and lowers its clock); the third best of eight.
template <class F> double us(cudaStream_t s, F f) {
    f();
    ck(cudaStreamSynchronize(s), "sync");
    std::vector<double> t;
    int n = 4;
    for (int rep = 0; rep < 9; ++rep) {
        std::this_thread::sleep_for(std::chrono::milliseconds(6));
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) f();
        ck(cudaStreamSynchronize(s), "sync");
        const double one = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
        if (rep == 0) n = std::clamp(int(2000 / one), 2, 40);
        else t.push_back(one);
    }
    std::sort(t.begin(), t.end());
    return t[2];
}
}  // namespace

int main(int argc, char** argv) {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd == 0) {
        std::printf("no CUDA device - skipped\n");
        return 77;
    }
    bool tune = false;
    int type = 12, only = 0;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--tune")) tune = true;
        if (!std::strcmp(argv[i], "--q5")) type = 13;
        if (!std::strcmp(argv[i], "--rows") && i + 1 < argc) only = std::atoi(argv[i + 1]);
    }
    struct Shape { const char* name; int in, out; };
    const Shape shapes[] = {{"q/gate", 6656, 2048}, {"k/v", 6656, 128}, {"o", 2048, 6656},
                            {"up/gg", 6656, 9984}, {"down", 9984, 6656}, {"head", 6656, 101024}};
    const int rows_all[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64};
    const std::size_t bb = type == 12 ? 144 : 176;
    const std::size_t wmax = std::size_t(101024) * 26 * bb;
    std::mt19937 rng(7);
    std::vector<uint32_t> hw(wmax / 4);
    for (auto& v : hw) v = rng();
    for (std::size_t b = 0; b < wmax / bb; ++b) hw[b * bb / 4] = 0x1c001400u + (rng() & 0x01ff01ffu);   // d, dmin finite
    std::normal_distribution<float> gauss;
    std::vector<float> hx(std::size_t(64) * 9984);
    for (auto& v : hx) v = gauss(rng);
    void *w, *xq, *xt;
    float *x, *y0, *y1;
    const std::size_t ny = std::size_t(64) * 101024;
    ck(cudaMalloc(&w, wmax), "w");
    ck(cudaMalloc((void**) &x, hx.size() * 4), "x");
    ck(cudaMalloc(&xq, native_q8_1_bytes(9984, 1) * 64), "xq");
    ck(cudaMalloc(&xt, 8 << 20), "xt");
    ck(cudaMalloc((void**) &y0, ny * 4), "y0");
    ck(cudaMalloc((void**) &y1, ny * 4), "y1");
    ck(cudaMemcpy(w, hw.data(), wmax, cudaMemcpyHostToDevice), "copy w");
    ck(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy x");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    std::vector<float> a(ny), b(ny);
    int bad = 0;
    std::printf("type %d\n%-7s %5s %9s %9s %9s %9s  %s\n", type, "shape", "rows", "native", "il", "tc", "tc+prep",
                "max diff / rms");
    for (const Shape& sh : shapes) {
        const std::size_t xr = std::size_t(sh.in / 32) * 36;
        for (int c = 0; c < 64; c += 8)
            native_quantize_q8_1(x + std::size_t(c) * sh.in, (char*) xq + c * xr, sh.in, 8, s);
        for (int rows : rows_all) {
            if (only && rows != only) continue;
            const double tn = us(s, [&] {
                for (int r = 0; r < rows; r += 8)
                    native_mmvq(type, w, (char*) xq + r * xr, y0 + std::size_t(r) * sh.out, sh.in, sh.out,
                                std::min(8, rows - r), s);
            });
            double ti = 0;
            if (rows >= 2 && rows <= 4 && native_mmvq_il_supported(type, rows, sh.out))
                ti = us(s, [&] {
                    native_q8_1_interleave(xq, xt, sh.in, rows, s);
                    native_mmvq_il(type, w, xq, xt, y1, sh.in, sh.out, rows, s);
                });
            double tt = 0, tp = 0, rel = 0;
            if (mmvq_tc_supported(type, w, sh.in, rows)) {
                const auto tc = [&] { mmvq_tc(type, w, xt, y1, sh.in, sh.out, rows, s); };
                mmvq_tc_prepare(xq, xt, sh.in, rows, s);
                tt = us(s, tc);
                tp = us(s, [&] {
                    mmvq_tc_prepare(xq, xt, sh.in, rows, s);
                    tc();
                });
                const std::size_t n = std::size_t(rows) * sh.out;
                ck(cudaMemcpy(a.data(), y0, n * 4, cudaMemcpyDeviceToHost), "copy a");
                ck(cudaMemcpy(b.data(), y1, n * 4, cudaMemcpyDeviceToHost), "copy b");
                double ss = 0, mx = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    ss += double(a[i]) * a[i];
                    mx = std::isfinite(b[i]) ? std::max(mx, std::fabs(double(a[i]) - b[i])) : 1e30;
                }
                rel = mx / std::sqrt(ss / double(n));
                if (!(rel < (rows > 16 ? 1e-3 : 2e-5))) ++bad;
            }
            std::printf("%-7s %5d %9.1f %9.1f %9.1f %9.1f %7.0f %7.1f  %.2e\n", sh.name, rows, tn, ti, tt, tp,
                        tt > 0 ? double(sh.in / 256) * bb * sh.out / tt / 1e3 : 0,
                        tt > 0 ? double(sh.in) * sh.out * rows / tt / 1e6 : 0, rel);
            if (tune && rows >= 2 && tt > 0) {
                for (int g = rows <= 8 ? 1 : 2; g >= 1; --g) {
                    std::printf("   groups %d, K split:", g);
                    for (int k = 2; k <= 8; k *= 2) {
                        mmvq_tc_tune(k, g);
                        std::printf(" %d: %.0f", k,
                                    us(s, [&] { mmvq_tc(type, w, xt, y1, sh.in, sh.out, rows, s); }));
                    }
                    std::printf("\n");
                }
                mmvq_tc_tune(0, 0);
            }
            std::fflush(stdout);
        }
    }
    std::printf("%s\n", bad ? "FAIL: beyond rounding" : "ok");
    return bad ? 1 : 0;
}
