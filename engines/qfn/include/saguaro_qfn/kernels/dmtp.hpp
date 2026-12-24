// include/saguaro_qfn/kernels/dmtp.hpp - the kernels the DMTP drafter (core/dmtp.hpp) adds to QFN's DFlash2 ones (kernels/dflash2.hpp: the Q8 GEMM,
// the planar quantization, the grouped 2-tap convolution, the top-16 and the selector walk are reused as they are).
//
// DMTP (Piggy12/Qwen4-35B-A3B-dmtp) differs from Flash-Next's DFlash2 where these come in: four hyper-connection streams per row with a gated
// read (mix) and a gated write (combine) around each sublayer, head dim 256 with a partial (64-dim) rotation, 2 K/V heads of 8 query heads each,
// a sigmoid output gate, and a per-layer context window.  All launches are asynchronous, allocate nothing and are graph-capturable.  Row-major
// f32 unless noted; "planar" activations are df2_gemm's (int8 [col][K] + float [col][K / 32]).
#pragma once

#include <cstdint>

namespace strata::kernels {

constexpr int kDmHd = 256;      ///< head dim
constexpr int kDmRot = 64;      ///< rotated dims of a head (partial_rotary_factor 0.25)
constexpr int kDmKv = 2;        ///< K/V heads
constexpr int kDmGqa = 8;       ///< query heads per K/V head
constexpr int kDmRows = 8;      ///< block rows
constexpr int kDmChunk = 128;   ///< keys per attention block

/// table[r][0][i], table[r][1][i] = cos, sin of pos[r] * theta^(-2 i / 64), i < 32 (angle reduced in double).  table: [rows][2][32].
void dm_rope_table(const int32_t* pos, int rows, float theta, float* table, void* stream);

/// Per (row, head) of `in` (rows `in_stride` floats apart, heads of 256 contiguous): RMS norm with gamma, then the neox rotation of the first
/// 64 dims with row r's table entry -> out[r][head][256].
void dm_norm_rope(const float* in, int in_stride, int heads, const float* gamma, const float* table, float* out, int rows, float eps, void* stream);

/// The context update's write: K (norm + rope) and V of `rows` rows into the head-major rings [kDmKv][slots][256] at slot pos[r] % slots.
/// kin / vin rows hold kDmKv heads of 256.
void dm_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, float* kring, float* vring, int slots,
                int rows, float eps, void* stream);

/// Attention of the 8 block rows (q: [8][16][256] normed + rotated) over the ring and the block's own keys (kblk [8][2][256], vblk rows `vblk_stride`
/// floats apart, heads of 256).  meta (device): [0] = s, the anchor's position (row i is at s + i), [1] = the first context position the ring holds.
/// Row i sees context position j when max(meta[1], s + i - window) <= j < s (window <= 0: no window), and every block key (bidirectional).  The ring
/// must hold the window's positions (slots >= window + 8).  Partials go to part ([max_chunks][16][8][258]); the merged rows to out ([8][16 * 256]).
void dm_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, int vblk_stride, const int32_t* meta,
                  int slots, int window, int max_chunks, float* part, float* out, void* stream);

/// x * sigmoid(gate) over rows of K, then the planar quantization.
void dm_gate_quant(const float* x, const float* gate, int rows, int K, void* xq, float* xd, void* stream);

/// The hyper-connection read's norm: per row and stream (x: [rows][hc][N]) RMS with gamma ([hc * N], the zero-centred weight + 1) -> xn (f32
/// [rows][hc * N]) and its planar quantization (K = hc * N).
void dm_hc_norm_quant(const float* x, const float* gamma, int rows, int hc, int N, float eps, float* xn, void* xq, float* xd, void* stream);

/// in[r][0 .. n) (rows `ld` floats apart) -> v = act ? silu(in * scale) : in, zero-padded to K, planar-quantized ([rows][K]).
void dm_pad_quant(const float* in, int ld, int n, int K, int act, float scale, int rows, void* xq, float* xd, void* stream);

/// The read's mix: out[r][d] = mean over streams s of sigmoid(up[r][s * N + d]) * xn[r][s * N + d] for rows r0 .. r0 + rows - 1 (out row 0 is
/// row r0); written to out (optional) and planar-quantized (xq optional).
void dm_hc_mix(const float* up, const float* xn, int r0, int rows, int hc, int N, float* out, void* xq, float* xd, void* stream);

/// The write: c = the finish convolution of o (dyn / base as df2_conv), clipped to +-clip (clip <= 0: none), then x[r][s][d] += c[r][d] *
/// 2 sigmoid(inj[r * inj_ld + s] / hc).
void dm_conv_combine(const float* o, const float* dyn, int dyn_stride, const float* base, int group, float clip, const float* inj, int inj_ld,
                     float* x, int rows, int hc, int N, void* stream);

/// The block's streams: x[r][s][d] = e[r][d] (+ res[d] on row 1 when res != null), s < hc.
void dm_streams(const float* e, const float* res, float* x, int rows, int hc, int N, void* stream);

/// The verify window's tap for DMTP: rows of `src` (`src_stride` floats apart) copied to out + r * out_stride (n floats each).
void dm_tap_rows(const float* src, int64_t src_stride, float* out, int64_t out_stride, int64_t n, int rows, void* stream);

}  // namespace strata::kernels
