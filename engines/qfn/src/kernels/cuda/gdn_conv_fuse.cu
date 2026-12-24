// src/kernels/cuda/gdn_conv_fuse.cu - the GDN qkv in-projection + causal conv + SiLU in ONE kernel
// (idea 6 of the QEngine survey, SURVEY.md).
//
// DeltaNet decode spent its conv in THREE launches after the qkv GEMV: `gdn_conv_kernel` read `b.qkv`
// back and wrote `b.conv_out`, a DtoD copy moved it to `b.h`, and `silu_kernel` passed over `b.h`.
// None of `b.qkv`, `b.conv_out` or the copy is visible outside that sequence - `b.h` is the only thing
// the next stage reads - so the conv and its SiLU move into the GEMV's epilogue: one warp accumulates
// one output row exactly as the standalone GEMV kernel does, and lane 0 applies the causal conv step
// and the SiLU to the register value before the one store.  Per GDN layer per step: one launch where
// there were three, one read of the activation where there were two, and `b.qkv` / `b.conv_out` never
// materialised.
//
// BITWISE against the unfused pipeline, for the same reasons as `s_gemv_pair.cu`: each row is
// accumulated by the SAME row function the standalone kernel uses (`saguaro_qfn/kernels/s_rowdev.cuh`), and
// the conv step and the SiLU are the standalone kernels' own expressions (`gdn.cu`'s
// `gdn_conv_kernel`, `elementwise.cu`'s `silu_kernel`), shared through `saguaro_qfn/kernels/gdn_conv_dev.cuh`
// - the standalone kernels are untouched and remain the reference.  A float store/load is lossless, so
// computing the conv from the register value is what the three-kernel pipeline computed from memory.
// `fusions_parity` checks this bitwise (the output AND the slid conv state, across steps); the CPU test
// `gdn_conv_fuse_test` pins the shared expressions against transcriptions of the two standalone kernels.
//
// SCOPE - the LEGACY decode path only, and the caller keeps its unfused sequence when:
//   * the weight is a native/BF16 projection (`w_qkv->native_data`): a different GEMV, different numerics;
//   * `fused_pre` or `native_gdn` is on: those paths already fuse conv+SiLU(+norms) into one launch;
//   * the form or shapes are outside the warp-per-row contract (validated below) - returning false,
//     not failing, so the unfused sequence runs and reports any real problem in its own words.
// The batch/verify path has its own conv (`verify_kernels.cu`) and its own fusion (`SAGUARO_FUSE_CONVAB`)
// and is not touched by this file.
#include "saguaro_qfn/kernels/gdn_conv_fuse.hpp"

#include "saguaro_qfn/kernels/gdn_conv_dev.cuh"
#include "saguaro_qfn/kernels/s_rowdev.cuh"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

// side kinds, as `s_gemv_pair.cu`'s: 0 = S2 row (Q8_0 act), 1 = split<Q8K>, 2 = split<Q8_0>
enum { SideS2 = 0, SideQ8K = 1, SideQ80 = 2 };

struct ConvArgs {
    int kind, code_bits, bias, codebook, group_shift, has_offset;
    const uint8_t *codes, *x80, *x8k;
    const float* scales;
    const float* off;
    float* conv_state;    // (n_out, d_conv-1) channel-major, OLDEST first, updated in place
    const float* conv_w;  // (n_out, d_conv) GGML-native: conv_w[o*d_conv + i] is tap i of channel o
    int d_conv;
};

// ONE WARP PER OUTPUT CHANNEL: the qkv row, then the causal conv + SiLU in the epilogue.
//
// The conv is per-channel and touches only this row's value and this row's state, so it rides along for
// free - no extra activation read, no extra launch.  There is NO `threads_per_row` parameter: the S4/S8
// row function is warp-collective at 32 and the S2 tree below is reproduced at 32, which is the engine's
// TPR everywhere (the note on `s_gemv_pair_silu` says the same for the pair kernel).
__global__ void qkv_conv_kernel(ConvArgs a, float* __restrict__ out, long long n_in, long long n_out) {
    __shared__ float s2p[8][32];                     // the S2 tree, per warp (8 warps per block)
    const int warp_in_block = threadIdx.x >> 5;
    const long long o = (long long) blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (o >= n_out) return;
    const int lane = threadIdx.x & 31;
    float v;
    if (a.kind == SideS2) {
        row_s2_q8(a.x80, a.codes, a.scales, n_in, o, lane, 32, s2p[warp_in_block]);
        v = s2p[warp_in_block][0];
    } else {
        const uint8_t* x = a.kind == SideQ8K ? a.x8k : a.x80;
        switch (a.code_bits) {
            case 4:
                v = a.kind == SideQ8K
                        ? row_s_q8<4, true>(x, a.codes, a.scales, a.off, n_in, o, lane, a.bias, a.codebook,
                                            a.group_shift, a.has_offset)
                        : row_s_q8<4, false>(x, a.codes, a.scales, a.off, n_in, o, lane, a.bias, a.codebook,
                                             a.group_shift, a.has_offset);
                break;
            default:  // 8; the entry refused anything else before the launch
                v = a.kind == SideQ8K
                        ? row_s_q8<8, true>(x, a.codes, a.scales, a.off, n_in, o, lane, a.bias, a.codebook,
                                            a.group_shift, a.has_offset)
                        : row_s_q8<8, false>(x, a.codes, a.scales, a.off, n_in, o, lane, a.bias, a.codebook,
                                             a.group_shift, a.has_offset);
                break;
        }
    }
    if (lane != 0) return;
    // The epilogue, in the standalone kernels' order: the conv step (reads this channel's state, slides
    // it, returns the pre-SiLU value), then the SiLU.  The slid state and `out[o]` are both lane 0's,
    // and the next stage reads `out` on the same stream, so no barrier is needed between them.
    out[o] = silu_f32(gdn_conv_tap(a.conv_state + (size_t) o * (a.d_conv - 1), a.d_conv, v,
                                   a.conv_w + (size_t) o * a.d_conv));
}

}  // namespace

bool gdn_qkv_conv_silu(const uint8_t* x_q8_0, const uint8_t* x_q8k, const SForm& form, const uint8_t* codes,
                       const float* scales, const float* offset, float* out, int64_t n_in, int64_t n_out,
                       float* conv_state, const float* conv_w, int64_t d_conv, void* stream) {
    if (n_in <= 0 || n_out <= 0) return false;
    // `gdn_conv_step` refuses d_conv < 1, and its own d_conv == 1 case reads st[-1] - a latent bug the
    // engine never reaches (d_conv is 4 in every artifact this repo knows); the fused kernel declines
    // that shape rather than reproduce it, and the unfused sequence stays the caller's.
    if (d_conv < 2) return false;
    if (!codes || !scales || !out || !conv_state || !conv_w) return false;
    if (form.has_offset && !offset) return false;  // the row function reads the plane the form promises

    ConvArgs a;
    a.code_bits = form.code_bits;
    a.bias = form.code_bias;
    a.codebook = (int) form.codebook;
    a.group_shift = 0;
    while ((1 << a.group_shift) < form.group_elems) ++a.group_shift;
    if ((1 << a.group_shift) != form.group_elems) return false;  // the row function indexes groups by shift
    a.has_offset = form.has_offset ? 1 : 0;
    a.codes = codes;
    a.scales = scales;
    a.off = offset;
    a.conv_state = conv_state;
    a.conv_w = conv_w;
    a.d_conv = (int) d_conv;
    if (form.code_bits == 2) {
        // S2's attributes are fixed (group 64, bias -1, no offset, Q8_0 activations) and
        // `gemv_quantized` validates the form upstream; the row function hardcodes them, so anything
        // else here would be a silent wrong answer rather than a declined one.
        if (form.group_elems != 64 || form.code_bias != -1 || form.has_offset) return false;
        if (n_in % 64 != 0 || n_in % 32 != 0) return false;  // `s2_gemv_q8`'s own requirements
        if (!x_q8_0) return false;
        a.kind = SideS2;
        a.x80 = x_q8_0;
        a.x8k = nullptr;
    } else if (form.code_bits == 4 || form.code_bits == 8) {
        // SIXTEEN, NOT FOUR: a lane iteration takes QE = 16 consecutive elements under ONE scale (see
        // `s_rowdev.cuh`), the same requirement `s_gemv_q8k_split` and `s_gemv_q8_0_split` enforce.
        if (form.group_elems % 16 != 0) return false;
        a.kind = form.act_kind == 1 ? SideQ8K : SideQ80;
        if (a.kind == SideQ8K) {
            // `q8k_form_ok`'s two requirements: the activation block, and n_in a multiple of the group
            if (!x_q8k || n_in % 256 != 0 || n_in % form.group_elems != 0) return false;
            a.x8k = x_q8k;
            a.x80 = nullptr;
        } else {
            if (!x_q8_0 || n_in % 32 != 0) return false;  // `s_gemv_q8_0_split`'s requirement
            a.x80 = x_q8_0;
            a.x8k = nullptr;
        }
    } else {
        return false;
    }

    static const bool said = [] {
        std::fprintf(stderr,
                     "saguaro gdn-conv-fuse: the GDN qkv in-projection runs the causal conv + SiLU in its "
                     "epilogue (SAGUARO_GDN_CONV_FUSE=1); one launch per GDN layer where there were three\n");
        return true;
    }();
    (void) said;

    const int threads = 256;                                  // 8 warps = 8 output channels
    const unsigned grid = (unsigned) ((n_out + 7) / 8);
    qkv_conv_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(a, out, n_in, n_out);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "gdn_qkv_conv_silu launch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    if (stream == nullptr) {
        const cudaError_t s = cudaDeviceSynchronize();
        if (s != cudaSuccess) {
            std::fprintf(stderr, "gdn_qkv_conv_silu: %s\n", cudaGetErrorString(s));
            std::exit(1);
        }
    }
    return true;
}

}  // namespace strata::kernels