// src/kernels/q8_one_copy_parity.cpp - SAGUARO_Q8_SM60's one copy (native_q8_0_planes_register): a dense Q8_0 matrix kept
// only as its packed planes must give every reader the bits the two-copy layout gave (GGUF blocks + a registered packed
// copy, what NativeDense::load did before).  Per shape (the engines' dense shapes plus wide ones the Pascal kernel
// declines at 6-8 columns) and 1..8 columns: native_mmvq on the planes key vs on the GGUF key; the prompt path's
// dequant_f16 / dequant_bf16 / dequant_f32 (whole, row slices, a padded stride) vs the GGUF blocks'; dequant_f32 vs a
// CPU reference (int8 x the fp16 scale widened); the planes read back and unpacked vs the GGUF blocks.
//
//     build/q8_one_copy_parity          exit 0: every case bitwise equal; 77: not a CUDA build with the Pascal path
#include "saguaro_qfn/core/mem_route.hpp"
#include "saguaro_qfn/kernels/dequant_bf16.hpp"
#include "saguaro_qfn/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "q8_one_copy_parity: %s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
static uint16_t f2h(float f) {   // FP32 -> FP16 bits, round to nearest even (normal range only: the scales below)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int e = (int) ((u >> 23) & 0xff) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (e <= 0) return (uint16_t) sign;
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    uint32_t h = sign | ((uint32_t) e << 10) | (m >> 13);
    if ((m & 0x1fffu) > 0x1000u || ((m & 0x1fffu) == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) h;
}
static float h2f(uint16_t h) {   // FP16 bits -> FP32, exact (every FP16 value is an FP32 value)
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const int e = (h >> 10) & 0x1f;
    uint32_t m = h & 0x3ffu, u;
    if (e == 0) {
        if (m == 0) u = sign;
        else { int k = -1; do { m <<= 1; ++k; } while (!(m & 0x400u)); u = sign | ((uint32_t) (127 - 15 - k) << 23) | ((m & 0x3ffu) << 13); }
    } else if (e == 31) u = sign | 0x7f800000u | (m << 13);
    else u = sign | ((uint32_t) (e - 15 + 127) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { ck(strata::mem_route::routed_cudaMalloc(&p, n), "cudaMalloc"); }
    ~Dev() { strata::mem_route::routed_cudaFree(p); }
};

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setenv("SAGUARO_Q8_SM60", "1", 1);   // before the first native_mmvq call: the switch is read once
    if (!K::native_q8_0_one_copy()) {
        std::printf("q8_one_copy_parity: SKIP (no one-copy path in this build: HIP, or SAGUARO_Q8_ONE_COPY=0 / B6 rows)\n");
        return 77;
    }
    cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    std::printf("q8_one_copy_parity: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    struct Shape { int n_in, n_out; };
    // Qwen4 / Flash-Next dense shapes, the shared expert's, and wide rows (6144 / 8192 / 10240 / 12288 in) that the
    // Pascal kernel declines at 6-8 / 5-8 / 4-8 / 4-8 columns (its activations in shared memory): those take the exact
    // packed kernel on the planes and the GGUF-layout kernels on the blocks
    const Shape shapes[] = {{2560, 10240}, {2560, 6144}, {6144, 2560}, {2560, 12288}, {2560, 512}, {2560, 640}, {640, 2560},
                            {2048, 8192}, {4096, 2048}, {8192, 2048}, {10240, 320}, {12288, 2560}, {128, 37}, {6144, 999}};
    std::mt19937 rng(20261205);
    int fails = 0, cases = 0;
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    for (const Shape& sh : shapes) {
        const int nb = sh.n_in / 32;
        const size_t blocks = (size_t) nb * sh.n_out, bytes = blocks * 34;
        std::vector<uint8_t> gguf(bytes), planes(bytes);
        std::uniform_real_distribution<float> ud(1e-4f, 3e-2f);
        for (size_t b = 0; b < blocks; ++b) {
            const uint16_t d = f2h((rng() & 1 ? 1.0f : -1.0f) * ud(rng));
            std::memcpy(&gguf[b * 34], &d, 2);
            for (int j = 0; j < 32; ++j) gguf[b * 34 + 2 + j] = (uint8_t) rng();
        }
        K::native_q8_0_pack_host(gguf.data(), planes.data(), sh.n_in, sh.n_out);
        // A: the two-copy layout (GGUF blocks + a registered packed copy); B: the planes alone
        Dev a(bytes), a_packed(bytes), b(bytes);
        ck(cudaMemcpy(a.p, gguf.data(), bytes, cudaMemcpyHostToDevice), "upload gguf");
        ck(cudaMemcpy(a_packed.p, planes.data(), bytes, cudaMemcpyHostToDevice), "upload packed");
        ck(cudaMemcpy(b.p, planes.data(), bytes, cudaMemcpyHostToDevice), "upload planes");
        K::native_q8_0_packed_register(a.p, a_packed.p, sh.n_in, sh.n_out);
        K::native_q8_0_planes_register(b.p, sh.n_in, sh.n_out);
        K::Q8Planes pl;
        if (!K::native_q8_0_planes_of(b.p, pl) || K::native_q8_0_planes_of(a.p, pl)) {
            std::printf("  FAIL %d x %d: planes_of answers wrongly\n", sh.n_out, sh.n_in);
            ++fails;
        }
        // the planes read back and unpacked = the GGUF blocks (the packed layout holds the same bytes)
        {
            std::vector<uint8_t> back(bytes), unpacked(bytes);
            ck(cudaMemcpy(back.data(), b.p, bytes, cudaMemcpyDeviceToHost), "read planes");
            const uint8_t* qs = back.data();
            const uint8_t* dp = back.data() + (size_t) sh.n_in * sh.n_out;
            for (size_t k = 0; k < blocks; ++k) {
                std::memcpy(&unpacked[k * 34], dp + k * 2, 2);
                std::memcpy(&unpacked[k * 34 + 2], qs + k * 32, 32);
            }
            ++cases;
            if (std::memcmp(unpacked.data(), gguf.data(), bytes) != 0) {
                std::printf("  FAIL %d x %d: the planes do not unpack to the GGUF blocks\n", sh.n_out, sh.n_in);
                ++fails;
            }
        }
        // the decode GEMV, 1..8 columns
        Dev x((size_t) 8 * sh.n_in * 4), xq(K::native_q8_1_bytes(sh.n_in, 8));
        Dev ya((size_t) 8 * sh.n_out * 4), yb((size_t) 8 * sh.n_out * 4);
        {
            std::vector<float> hx((size_t) 8 * sh.n_in);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (float& v : hx) v = nd(rng);
            ck(cudaMemcpy(x.p, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "upload x");
        }
        for (int nc = 1; nc <= 8; ++nc) {
            K::native_quantize_q8_1((const float*) x.p, xq.p, sh.n_in, nc, s);
            ck(cudaMemsetAsync(ya.p, 0xff, (size_t) nc * sh.n_out * 4, s), "memset");
            ck(cudaMemsetAsync(yb.p, 0x7f, (size_t) nc * sh.n_out * 4, s), "memset");
            K::native_mmvq(8, a.p, xq.p, (float*) ya.p, sh.n_in, sh.n_out, nc, s);
            K::native_mmvq(8, b.p, xq.p, (float*) yb.p, sh.n_in, sh.n_out, nc, s);
            ck(cudaStreamSynchronize(s), "mmvq");
            std::vector<uint32_t> ha((size_t) nc * sh.n_out), hb(ha.size());
            ck(cudaMemcpy(ha.data(), ya.p, ha.size() * 4, cudaMemcpyDeviceToHost), "read ya");
            ck(cudaMemcpy(hb.data(), yb.p, hb.size() * 4, cudaMemcpyDeviceToHost), "read yb");
            ++cases;
            size_t diff = 0, first = 0;
            for (size_t i = 0; i < ha.size(); ++i)
                if (ha[i] != hb[i] && !diff++) first = i;
            if (diff) {
                std::printf("  FAIL mmvq %d x %d, %d columns: %zu of %zu outputs differ (first %zu: 0x%08x vs 0x%08x)\n",
                            sh.n_out, sh.n_in, nc, diff, ha.size(), first, ha[first], hb[first]);
                ++fails;
            }
        }
        // the prompt path's dequant: whole, a row slice, a padded stride; FP16, BF16, FP32
        const int64_t r0 = sh.n_out > 3 ? sh.n_out / 3 : 0, rn = sh.n_out - r0, ldp = sh.n_in + 64;
        const size_t out_bytes = (size_t) sh.n_out * ldp * 4;
        Dev oa(out_bytes), ob(out_bytes);
        auto cmp = [&](const char* what, size_t n_bytes) {
            std::vector<uint8_t> ha(n_bytes), hb(n_bytes);
            ck(cudaStreamSynchronize(s), what);
            ck(cudaMemcpy(ha.data(), oa.p, n_bytes, cudaMemcpyDeviceToHost), "read oa");
            ck(cudaMemcpy(hb.data(), ob.p, n_bytes, cudaMemcpyDeviceToHost), "read ob");
            ++cases;
            if (std::memcmp(ha.data(), hb.data(), n_bytes) != 0) {
                std::printf("  FAIL %s %d x %d: differs from the GGUF blocks'\n", what, sh.n_out, sh.n_in);
                ++fails;
            }
        };
        auto fill = [&]() {
            ck(cudaMemsetAsync(oa.p, 0x5a, out_bytes, s), "memset");
            ck(cudaMemsetAsync(ob.p, 0x5a, out_bytes, s), "memset");
        };
        fill();
        K::dequant_f16(8, a.p, 0, sh.n_out, sh.n_in, (uint16_t*) oa.p, s);
        K::dequant_f16(8, b.p, 0, sh.n_out, sh.n_in, (uint16_t*) ob.p, s);
        cmp("dequant_f16", (size_t) sh.n_out * sh.n_in * 2);
        fill();
        K::dequant_f16(8, a.p, r0, rn, sh.n_in, (uint16_t*) oa.p, s);
        K::dequant_f16(8, b.p, r0, rn, sh.n_in, (uint16_t*) ob.p, s);
        cmp("dequant_f16 slice", (size_t) rn * sh.n_in * 2);
        fill();
        K::dequant_bf16(8, a.p, r0, rn, sh.n_in, (uint16_t*) oa.p, s);
        K::dequant_bf16(8, b.p, r0, rn, sh.n_in, (uint16_t*) ob.p, s);
        cmp("dequant_bf16 slice", (size_t) rn * sh.n_in * 2);
        fill();
        if (K::dequant_f16_ld(8, a.p, 0, sh.n_out, sh.n_in, ldp, (uint16_t*) oa.p, s) &&
            K::dequant_f16_ld(8, b.p, 0, sh.n_out, sh.n_in, ldp, (uint16_t*) ob.p, s))
            cmp("dequant_f16_ld", (size_t) sh.n_out * ldp * 2);
        fill();
        K::dequant_f32(8, a.p, 0, sh.n_out, sh.n_in, (float*) oa.p, s);
        K::dequant_f32(8, b.p, 0, sh.n_out, sh.n_in, (float*) ob.p, s);
        cmp("dequant_f32", (size_t) sh.n_out * sh.n_in * 4);
        {   // FP32 against the CPU: int8 x the fp16 scale widened (ggml's dequantize_row_q8_0)
            std::vector<float> hb((size_t) sh.n_out * sh.n_in);
            ck(cudaMemcpy(hb.data(), ob.p, hb.size() * 4, cudaMemcpyDeviceToHost), "read f32");
            size_t diff = 0;
            for (size_t k = 0; k < blocks; ++k) {
                uint16_t dh;
                std::memcpy(&dh, &gguf[k * 34], 2);
                const float d = h2f(dh);
                for (int j = 0; j < 32; ++j) {
                    const float ref = (float) (int8_t) gguf[k * 34 + 2 + j] * d;
                    if (std::memcmp(&ref, &hb[k * 32 + j], 4) != 0) ++diff;
                }
            }
            ++cases;
            if (diff) { std::printf("  FAIL dequant_f32 %d x %d: %zu values differ from the CPU\n", sh.n_out, sh.n_in, diff); ++fails; }
        }
        K::native_q8_0_packed_unregister(a.p);
        K::native_q8_0_packed_unregister(b.p);
        if (K::native_q8_0_planes_of(b.p, pl)) { std::printf("  FAIL: unregister left the planes key\n"); ++fails; }
        std::printf("  %5d x %-5d ok so far (%d failures)\n", sh.n_out, sh.n_in, fails);
    }
    cudaStreamDestroy(s);
    std::printf("q8_one_copy_parity: %d cases, %d failures -> %s\n", cases, fails, fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
