// The device half of the Glimmer decode route's parity (PLAN-gl-speed-mmvq.md step 2): the interleaved (IL)
// decode kernels' output is bitwise native_mmvq's, on the card, for every cell the card's rows-a-warp table
// enables.  LABELLED glimmer-device: it is built on a CUDA / HIP build and run on a card (the manager's card
// batch); it is never part of the CPU ctest's glimmer label, and this coder run builds it without running it.
//
// The family's rule (docs/MMVQ_IL_TABLE.md): "Every cell is bitwise the same output as native_mmvq ... so a
// table is only speed - a wrong cell costs time, never tokens."  This re-pins that rule against this lane's
// OWN multi-column kernels (maya::kernels::native_mmvq), the way QFN's mmvq_il_parity (engines/qfn/src/kernels/
// mmvq_il_parity.cpp) pins it for the QFN engine.  The expected bit relationship, stated:
//
//   * native_mmvq_il's output is BITWISE native_mmvq's - the check below, exact.  Each format's IL apply is
//     the multi-column traits' own *_q8_dot_impl expression on the same values in the same order, and a warp's
//     per-lane blocks and add order are the ncols=1 kernel's, so the two agree to the last bit (a table cell
//     is speed only);
//   * native_mmvq - the device reference the route lands on - against the CPU core's own double-precision
//     arithmetic (glimmer's CPU gemv_q) is NOT bitwise: it is the q8_1 format's bar.  The family trades
//     bit-exactness with the CPU for bandwidth (the dp4a / fp16-scale kernels), so the routed decode GEMV is
//     held to the q8_1 format's tolerance, not to the CPU's bits.  The end-to-end device-vs-CPU parity is
//     glimmer_linear_fixture_test's (the q8_1 activations' 0.1 bar); this test is the kernel-level invariant
//     the route rests on, and glm_mmvq_route_test pins the decision that picks these kernels.
//
// Weights and q8_1 activations are random bytes with every fp16-shaped field clamped off Inf/NaN (the
// iq_mmvq_parity_test pattern), so every output is finite and the bit comparison is the strict check it looks
// like - a NaN would compare equal whatever produced it.  The SAME bytes feed both paths, so any difference
// is the IL kernel's, not the inputs'.  n_in is a multiple of 256 (the IL types' block) so the block loop and
// the grid-stride run; the n_out values span the table's five classes, and the IL types are the table's five
// (IQ4_XS, Q4_K, Q5_K, Q6_K, Q3_K).  A cell whose (cc, type, ncols, n_out) row is zero on this card keeps
// native_mmvq's kernels (native_mmvq_il declines and runs them), so those cells compare native_mmvq against
// itself - the decline is checked too.  On a card with no IL table (neither sm_61 nor sm_75) every cell
// declines; the test then reports zero IL cells and passes (the IL kernels are CUDA-only and table-gated).
#include "saguaro/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace maya::kernels;

constexpr int kNIn = 1024;                              // four 256-element blocks a row
const int kIlTypes[] = {23, 12, 13, 14, 11};            // IQ4_XS, Q4_K, Q5_K, Q6_K, Q3_K - the table's types
const int kNOuts[] = {256, 2048, 4096, 8192, 12288};    // the table's five n_out classes
constexpr int kMaxNcols = 4;
constexpr int kMaxNOut = 12288;

int block_bytes(int t) {
    switch (t) {
        case 23: return 136;   // IQ4_XS
        case 12: return 144;   // Q4_K
        case 13: return 176;   // Q5_K
        case 14: return 210;   // Q6_K
        case 11: return 110;   // Q3_K
        default: return 0;
    }
}

// Clamp every fp16-shaped field away from Inf/NaN: a random exponent of all ones makes a scale NaN, which
// would turn the strict bit check into a NaN-sign check.  Only the exponent is touched, so the payloads (the
// quantised values and the q8_1 codes) stay random.
void clamp_fp16(std::vector<uint8_t>& b) {
    for (size_t i = 0; i + 1 < b.size(); i += 2) {
        uint16_t w = (uint16_t) (b[i] | (b[i + 1] << 8));
        if ((w & 0x7C00u) == 0x7C00u) {
            w &= (uint16_t) ~0x7C00u;
            w |= (uint16_t) (0x7BFFu & 0x7C00u);   // the largest finite fp16
        }
        b[i] = (uint8_t) (w & 0xFF);
        b[i + 1] = (uint8_t) (w >> 8);
    }
}

void die(const char* what) {
    std::fprintf(stderr, "glm_mmvq_device_test: %s: %s\n", what, cudaGetErrorString(cudaGetLastError()));
    std::exit(1);
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("glm_mmvq_device_test: no CUDA device - skipped (the manager runs it on a card)\n");
        return 77;
    }
    cudaGetLastError();   // clear any stale error

    // native_mmvq / native_mmvq_il / native_q8_1_interleave require an explicit non-null stream; the legacy
    // one is it (the route passes cudaStreamLegacy for a null caller stream, glimmer_linear.cu's routed_stream).
    void* const stream = (void*) cudaStreamLegacy;

    const int n_blocks = kNIn / 32;                       // q8_1 blocks a column
    const size_t xq_bytes = (size_t) kMaxNcols * n_blocks * 36;
    const size_t xil_bytes = native_q8_1_il_bytes(kNIn, kMaxNcols);
    const size_t y_bytes = (size_t) kMaxNcols * kMaxNOut * sizeof(float);

    std::vector<uint8_t> hxq(xq_bytes), hxil(xil_bytes, 0);
    for (auto& b : hxq) b = (uint8_t) (std::rand() & 0xFF);
    clamp_fp16(hxq);   // the q8_1 block's fp16 scale (and sum) finite

    uint8_t *dw = nullptr, *dxq = nullptr, *dxil = nullptr;
    float *dy_ref = nullptr, *dy_il = nullptr;
    if (cudaMalloc(&dw, (size_t) kMaxNOut * 4 * 210) != cudaSuccess) die("cudaMalloc weights");
    if (cudaMalloc(&dxq, xq_bytes) != cudaSuccess) die("cudaMalloc xq");
    if (cudaMalloc(&dxil, xil_bytes) != cudaSuccess) die("cudaMalloc xil");
    if (cudaMalloc(&dy_ref, y_bytes) != cudaSuccess) die("cudaMalloc y_ref");
    if (cudaMalloc(&dy_il, y_bytes) != cudaSuccess) die("cudaMalloc y_il");
    if (cudaMemset(dxil, 0, xil_bytes) != cudaSuccess) die("memset xil");
    if (cudaMemcpy(dxq, hxq.data(), xq_bytes, cudaMemcpyHostToDevice) != cudaSuccess) die("copy xq");

    std::vector<float> a((size_t) kMaxNcols * kMaxNOut), b((size_t) kMaxNcols * kMaxNOut);

    long long cells = 0, il_cells = 0, decline_cells = 0, mismatches = 0, nan_sign = 0;
    std::vector<uint8_t> hw;

    for (int t : kIlTypes) {
        const int bb = block_bytes(t);
        const size_t row_bytes = (size_t) (kNIn / 256) * bb;          // four blocks a row
        const size_t w_bytes = (size_t) kMaxNOut * row_bytes;
        hw.assign(w_bytes, 0);
        for (auto& v : hw) v = (uint8_t) (std::rand() & 0xFF);
        clamp_fp16(hw);   // the block's fp16 scale finite
        if (cudaMemcpy(dw, hw.data(), w_bytes, cudaMemcpyHostToDevice) != cudaSuccess) die("copy weights");

        for (int ncols = 1; ncols <= kMaxNcols; ++ncols) {
            for (int n_out : kNOuts) {
                // Does this card's table send this cell to the IL kernel?  Decided first: the interleaved copy
                // is only written when the IL kernel will actually read it (and native_q8_1_interleave is CUDA
                // only - on a HIP build native_mmvq_il_supported is false everywhere, so it is never called).
                const bool supported = native_mmvq_il_supported(t, ncols, n_out);
                ++cells;
                if (supported) ++il_cells; else ++decline_cells;

                // The family's plain kernels: the reference both the IL kernel and the decline are held to.
                if (cudaMemset(dy_ref, 0, (size_t) ncols * n_out * sizeof(float)) != cudaSuccess) die("memset");
                native_mmvq(t, dw, dxq, dy_ref, kNIn, n_out, ncols, stream);

                // The interleaved copy for 2..4 columns the IL kernel will run (one column reads the plain
                // blocks, no copy; a declined cell's native_mmvq_il runs native_mmvq and never reads x_il).
                if (supported && ncols >= 2) native_q8_1_interleave(dxq, dxil, kNIn, ncols, stream);
                if (cudaMemset(dy_il, 0, (size_t) ncols * n_out * sizeof(float)) != cudaSuccess) die("memset");
                native_mmvq_il(t, dw, dxq, dxil, dy_il, kNIn, n_out, ncols, stream);
                if (cudaDeviceSynchronize() != cudaSuccess) die("sync");

                const size_t n = (size_t) ncols * n_out;
                if (cudaMemcpy(a.data(), dy_ref, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
                    die("copy ref");
                if (cudaMemcpy(b.data(), dy_il, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
                    die("copy il");
                for (size_t i = 0; i < n; ++i) {
                    const bool bits_equal = std::memcmp(&a[i], &b[i], sizeof(float)) == 0;
                    if (bits_equal) continue;
                    const bool both_nan = (a[i] != a[i]) && (b[i] != b[i]);
                    if (both_nan) {
                        ++nan_sign;   // a NaN's sign is implementation-defined; not a numeric difference
                        continue;
                    }
                    ++mismatches;
                    if (mismatches <= 5)
                        std::fprintf(stderr, "  MISMATCH type %d ncols %d n_out %d [%zu]: native_mmvq %.9g vs "
                                             "native_mmvq_il %.9g\n",
                                     t, ncols, n_out, i, a[i], b[i]);
                }
            }
        }
    }

    cudaFree(dw); cudaFree(dxq); cudaFree(dxil); cudaFree(dy_ref); cudaFree(dy_il);

    std::printf("glm_mmvq_device_test: %lld cells (%lld IL kernel, %lld declined to native_mmvq), "
                "%lld bitwise mismatches, %lld differing only in a NaN sign bit\n",
                cells, il_cells, decline_cells, mismatches, nan_sign);
    if (il_cells == 0)
        std::printf("glm_mmvq_device_test: no IL cell on this card's table (neither sm_61 nor sm_75) - the "
                    "decline path is all that ran\n");
    std::printf("glm_mmvq_device_test: %s\n", mismatches == 0 ? "OK" : "FAILED");
    return mismatches == 0 ? 0 : 1;
}