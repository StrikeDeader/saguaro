// tests/ds4_q6k_mmv_bench.cu - the tuned dense Q6_K mat-vec (SAGUARO_DS4_Q6K_MMV, ds4_iq.cu's q6k_mmv_kernel) against
// the generic low-bit GEMV on the device, at the DS4 pack's dense shapes: the outputs bit for bit (the CPU test pins
// the arithmetic; this pins the kernel as compiled - the sm_75 and sm_61 codegen included), then each arm's time,
// interleaved and order-rotated like the other benches here.  Needs a GPU, no model; it is the manager's card check
// for X11 (the REPORT lists it).  The same GEMVs decode() takes, so the numbers say what the dense Q6_K of a
// UD-IQ2_XXS-with-Q6_K-dense GGUF costs on this card, both ways.
//   ninja -C build ds4_q6k_mmv_bench   (a CMake target, EXCLUDE_FROM_ALL)
//   CUDA_VISIBLE_DEVICES=0 build/ds4_q6k_mmv_bench [k] [n] [reps]
//   (defaults k 7168 n 2048 - a shared w1/w3; also run k 2048 n 7168 for a w2, and the attention's k = n)
#include "../src/ds4/ds4_iq.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace iq = maya::ds4::gguf::iq;

namespace {

struct Timer {
    cudaEvent_t a = nullptr, b = nullptr;
    Timer() {
        cudaEventCreate(&a);
        cudaEventCreate(&b);
    }
    ~Timer() {
        if (a) cudaEventDestroy(a);
        if (b) cudaEventDestroy(b);
    }
    void begin(cudaStream_t s) { cudaEventRecord(a, s); }
    float end_ms(cudaStream_t s) {
        cudaEventRecord(b, s);
        cudaEventSynchronize(b);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, a, b);
        return ms;
    }
};

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {   // (no GPU: no result, not a pass)
        std::printf("no CUDA device - FAIL\n");
        return 2;
    }
    const int k = argc > 1 ? std::atoi(argv[1]) : 7168;
    const int n = argc > 2 ? std::atoi(argv[2]) : 2048;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 200;
    if (k % 256 != 0 || n < 32) {
        std::printf("k must be a multiple of 256 (a Q6_K row), n >= 32\n");
        return 2;
    }
    std::mt19937 rng(20261203u);
    const size_t rb = (size_t) (k / 256) * 210;
    std::vector<uint8_t> w((size_t) n * rb);
    for (auto& v : w) v = (uint8_t) rng();
    // (a matrix of finite scales: random d words kept clear of the NaN patterns; the bit-exact edge cases are the
    //  CPU test's job, the bench measures the ordinary ones - and NaNs would still compare bit for bit if they came)
    for (size_t b = 0; b < w.size() / 210; ++b) {
        uint8_t* d = w.data() + b * 210 + 208;
        d[1] = (uint8_t) (rng() % 0x7C);   // (exponent < all-ones: finite)
    }
    // activations: F32 noise rounded to int8 a 32-block at a time, the engine's q8 rule, for 1 and 2 columns
    constexpr int NC = 2;
    std::vector<int8_t> xq((size_t) NC * k);
    std::vector<float> xd((size_t) NC * (k / 32));
    for (int c = 0; c < NC; ++c)
        for (int b = 0; b < k / 32; ++b) {
            float v[32], am = 0.0f;
            for (int j = 0; j < 32; ++j) {
                v[j] = (float) ((int) (rng() % 2001) - 1000) / 500.0f;
                const float a = v[j] < 0.0f ? -v[j] : v[j];
                if (a > am) am = a;
            }
            const float sc = am / 127.0f;
            xd[(size_t) c * (k / 32) + b] = sc;
            for (int j = 0; j < 32; ++j)
                xq[(size_t) c * k + (size_t) b * 32 + j] =
                    (int8_t) (am > 0.0f ? (int) std::nearbyint(v[j] / sc) : 0);
        }

    uint8_t* dw = nullptr;
    int8_t* dxq = nullptr;
    float* dxd = nullptr;
    float* dy = nullptr;
    if (cudaMalloc(&dw, w.size()) != cudaSuccess || cudaMalloc(&dxq, xq.size()) != cudaSuccess ||
        cudaMalloc(&dxd, xd.size() * 4) != cudaSuccess ||
        cudaMalloc(&dy, (size_t) NC * n * 4) != cudaSuccess) {
        std::printf("cudaMalloc failed\n");
        return 2;
    }
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dxq, xq.data(), xq.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dxd, xd.data(), xd.size() * 4, cudaMemcpyHostToDevice);

    const double gb = ((double) w.size() + (double) xq.size() / NC) / (1024.0 * 1024.0 * 1024.0);
    std::printf("ds4_q6k_mmv_bench: k %d n %d reps %d (%.2f MiB of weights a column)\n", k, n, reps,
                w.size() / (1024.0 * 1024.0));

    // the two arms: mv()'s R/PK choice from mv_nc (1 and 2 activations: R 1 and R 2's NC 2), switched by
    // set_q6k_mmv - the same code path decode runs
    auto run = [&](int ncol, int mmv, float* out) -> float {
        iq::set_q6k_mmv(mmv);
        iq::MvJob j{};
        j.w = dw;
        j.ld = rb;
        j.type = iq::kQ6_K;
        j.k = k;
        j.n = n;
        j.ncol = ncol;
        j.xq = dxq;
        j.xd = dxd;
        j.y = out;
        j.ycs = (size_t) n;
        if (!iq::mv(&j, 1, 0)) {
            std::printf("mv failed\n");
            std::exit(2);
        }
        cudaDeviceSynchronize();
        Timer t;
        t.begin(0);
        for (int i = 0; i < reps; ++i)
            if (!iq::mv(&j, 1, 0)) std::exit(2);
        return t.end_ms(0);
    };

    std::vector<float> y0((size_t) NC * n), y1((size_t) NC * n);
    int fails = 0;
    for (int ncol : {1, 2}) {
        // (warm both, then interleave the timed runs and rotate the order, as the other benches here)
        run(ncol, 0, dy);
        run(ncol, 1, dy);
        double g0 = 0.0, g1 = 0.0;
        const int rounds = 5;
        for (int r = 0; r < rounds; ++r) {
            const float m0 = run(ncol, 0, dy);
            const float m1 = run(ncol, 1, dy);
            if (r >= rounds / 2) {   // (a couple of rounds of warm-up inside: r 0 and 1, the divisor below)
                g0 += m0 / reps * 1000.0;
                g1 += m1 / reps * 1000.0;
            }
        }
        g0 /= rounds - rounds / 2;
        g1 /= rounds - rounds / 2;
        // bit-exactness: the whole output of each column, both arms, from the device
        run(ncol, 0, dy);
        cudaMemcpy(y0.data(), dy, (size_t) ncol * n * 4, cudaMemcpyDeviceToHost);
        run(ncol, 1, dy);
        cudaMemcpy(y1.data(), dy, (size_t) ncol * n * 4, cudaMemcpyDeviceToHost);
        int diff = 0;
        for (size_t i = 0; i < (size_t) ncol * n; ++i) {
            uint32_t a, b;
            std::memcpy(&a, &y0[i], 4);
            std::memcpy(&b, &y1[i], 4);
            if (a != b) ++diff;
        }
        const double us0 = g0 / ncol, us1 = g1 / ncol;   // (us a column of activations: g0 is already us a launch)
        std::printf("  ncol %d: generic %8.2f us (%.2f GiB/s), mmv %8.2f us (%.2f GiB/s), %s%.1f%%, %d of %d outputs "
                    "differ\n",
                    ncol, us0, gb / (us0 / 1e6), us1, gb / (us1 / 1e6), us1 <= us0 ? "-" : "+",
                    100.0 * (us0 - us1) / us0, diff, ncol * n);
        fails += diff;
    }
    const unsigned long long taken = iq::q6k_mmv_taken();
    std::printf("  mmv launches taken: %llu (counter %s)\n", taken, taken > 0 ? "ok" : "MISSING");
    if (taken == 0) ++fails;
    std::printf("%s\n", fails ? "FAIL" : "OK");
    return fails ? 1 : 0;
}
