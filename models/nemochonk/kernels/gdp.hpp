// models/nemochonk/kernels/gdp.hpp - the gated delta product (GDP) mixer's non-projection parts (N0.3).
//
// The GDP mixer of Mistral 5 Nano (NemoChonk): causal conv over the qkv channels, one recurrent step per
// token (decay once, then r = 3 sequential rank-1 delta updates), the gated output norm.  The projections
// (q/k/v/beta/alpha/gate/wo) stay with the caller's GEMV kernels (N0.9); what lives here is everything
// BETWEEN them, in the shape ref.py (tools/nemochonk) transcribes from llama.cpp 3ea58b12.
//
// Geometry (Nano: d = 128, h = 24, v = 64, r = 3, conv = 4; tiny: h = 2):
//
//     qkv column  = [q (h, d) | k (r, h, d) | v (r, h, v)]   = gdp_channels(s) values
//     state       = (d, h, v), v fastest: state[(i * h + hh) * v + j]   (QFN's (S, H_v, S))
//
// The recurrence is parallel the way QFN's gdn.hpp is: every line touches only one (row, head, j) column,
// so one thread owns a column for the whole step and no barrier is needed.  The decay is applied BEFORE
// the first update (fused into its contract pass); the readout uses the state after the LAST update.
//
// BACKENDS.  One API, one implementation per build: gdp_cpu.cpp (host, the parity tests' backend) or
// gdp.cu (CUDA / HIP, the one source - nvcc sm_75+ and hipcc wave32).  Both run the same per-column body
// (gdp_body.inc), so a column's op order is the same on every backend; the reductions (the l2 and gated
// norms' sums) are per backend and agree to within an ulp or two of double.  Pointer space follows the
// backend: host pointers for gdp_cpu.cpp, device pointers for gdp.cu (the API copies nothing itself).
#pragma once

#include <cstdint>

namespace nemochonk::kernels {

/// Geometry of one GDP layer.  Nano: d = 128, h = 24, v = 64, r = 3, conv = 4.
///
/// F3 (PLAN-nemochonk-flash 4F row N0.3): every field is an hparam of the file, never a constant of a
/// particular model - d = ssm.state_size, h = ssm.group_count, v = ssm.inner_size / ssm.time_step_rank,
/// conv = ssm.conv_kernel, r = params.json's num_householder (the one value the GGUF does not carry).  A
/// loaded file's numbers reach the kernels through loader/layer_shapes.hpp's gdp_shapes(); the two named
/// Configs below are the shipped geometries, and gdp_channels() is the q + k + v width the conv runs over.
struct GdpShapes {
    int64_t d = 0;     ///< qk_head_dim: the state's contracted axis (q/k rows), 128
    int64_t h = 0;     ///< heads; q, k and v share one head count, 24
    int64_t v = 0;     ///< v_head_dim: the state's fast axis, 64
    int64_t r = 0;     ///< householder updates per token, 3
    int64_t conv = 0;  ///< causal conv kernel size, 4
};

inline constexpr GdpShapes kGdpNano{128, 24, 64, 3, 4};     ///< 24 heads, 16,896 conv channels
inline constexpr GdpShapes kGdpFlash{128, 40, 64, 3, 4};    ///< 40 heads, 28,160 conv channels

inline int64_t gdp_channels(const GdpShapes& s) { return s.h * s.d + s.r * s.h * (s.d + s.v); }
inline int64_t gdp_state_elems(const GdpShapes& s) { return s.d * s.h * s.v; }   ///< per row

/// `ggml_ssm_conv` with the carried state prepended; the state slides in place.  Requires d_conv >= 2
/// (the state holds d_conv-1 taps per row; a no-op is returned for d_conv < 2).
///
///   conv_state (rows, d_conv-1, channels), OLDEST FIRST, tap-major like the golden's record
///   x          (rows, channels)        the new qkv column of each row
///   kW         (channels, d_conv)      GGML-native: kW[c * d_conv + i] is tap i of channel c
///   out        (rows, channels)
///
///   out[row, c] = sum_{i < d_conv} inp[i, c] * kW[c * d_conv + i],  inp = [conv_state | x]
void gdp_conv_step(float* conv_state, const float* x, const float* kW, float* out, int64_t rows,
                   int64_t channels, int64_t d_conv, void* stream);

/// silu in place: x / (1 + exp(-x)).
void gdp_silu_inplace(float* x, int64_t n, void* stream);

/// `x / sqrt(sum(x^2) + eps)` over the last axis, per row; the sum is double (ref.py's f64 l2).
/// eps is an absolute floor on the SQUARED NORM (no division by the width first).
void gdp_l2_norm(float* x, int64_t rows, int64_t cols, double eps, void* stream);

/// `beta = sigmoid(beta)` in place.  gdp_step takes FRACTIONS and applies no sigmoid of its own - the
/// caller's projection output must go through this first (QFN's gdn_beta_gate contract, and its C1 bug).
void gdp_beta_gate(float* beta, int64_t n, void* stream);

/// The decay's pre-exp value, once per token: `gg = clip(softplus(raw + dt_bias) * a_log, floor, 0)`.
///
///   raw (rows, h)  the ssm_alpha projection's output
///   dt_bias (h), a_log (h)
///   gg    (rows, h)  gdp_step's `decay` input (it forms exp(gg) itself)
///
/// has_floor false applies no clip (the tiny model and Nano ship no decay lower bound); with it, the
/// value is clipped to [lo, 0] (ref.py clips only when the bound is present and negative).  `lo` and
/// `has_floor` are the file's own ssm.decay_min - absent in Nano's files (no clip), -20.0 in Flash's
/// (clip to [-20, 0]); F3 reads it from the metadata through layer_shapes.hpp's decay_floor().
void gdp_decay_prep(float* gg, const float* raw, const float* dt_bias, const float* a_log, int64_t rows,
                    int64_t h, double lo, bool has_floor, void* stream);

/// One GDP token step for `rows` conversations at once: decay once, then r sequential rank-1 delta
/// updates (beta a fraction per step), then the q readout.  State in place.
///
///   state (rows, d, h, v)   f32, (d, h, v) v fastest, updated in place
///   q     (rows, h, d)      L2-normalised (gdp_l2_norm); the 1/sqrt(d) readout scale is applied HERE
///   k     (rows, r, h, d)   L2-normalised
///   v     (rows, r, h, v)   raw
///   decay (rows, h)         the PRE-exp value (gdp_decay_prep's output)
///   beta  (rows, r, h)      fractions (gdp_beta_gate's output)
///   o     (rows, h, v)      = S q / sqrt(d), the golden's `gdp_core`
///
/// ckpt (optional, else null): with slot0 >= 0, after each update u the state is copied to
///   ckpt + (slot0 + u + 1) * rows * gdp_state_elems(s)
/// so slot u of the buffer holds the state after exactly u rank-1 updates past the base at slot0 - the
/// caller saves slot0 with gdp_ckpt_save before the token.  This is the MTP rollback's record: a draft
/// token's updates land in slots base+1 .. base+r, and gdp_rollback restores any update count, mid
/// token included (llama.cpp #35025's bug class is counting tokens where updates belong).
void gdp_step(float* state, const float* q, const float* k, const float* v, const float* decay,
              const float* beta, float* o, const GdpShapes& s, int64_t rows, float* ckpt = nullptr,
              int64_t slot0 = 0, void* stream = nullptr);

/// One checkpoint slot: dst = state (rows * gdp_state_elems(s) floats).
void gdp_ckpt_save(float* dst, const float* state, int64_t rows, const GdpShapes& s, void* stream);

/// One checkpoint slot: state = ckpt.
void gdp_ckpt_restore(float* state, const float* ckpt, int64_t rows, const GdpShapes& s, void* stream);

/// MTP rollback by UPDATE count: state = ckpts + updates * rows * gdp_state_elems(s).  `updates` counts
/// rank-1 updates past the buffer's base slot (a whole draft token = r of them); updates == 0 restores
/// the base.
void gdp_rollback(float* state, const float* ckpts, int64_t updates, int64_t rows, const GdpShapes& s,
                  void* stream);

/// The gated output norm: `y = rms_norm(core * gate) * norm_w`, one RMS per (row, head) over its v
/// values (the group size 64); the mean is a double sum of f32 squares over v, then f32 mean and scale
/// (ref.py's rms_norm order), and norm_w is the layer's ssm_norm weight, (h, v).
///
///   core (rows, h, v)  gdp_step's o;  gate (rows, h, v)  the silu(attn_gate @ x) projection's output
///   y    (rows, h, v)  the wo projection's input
void gdp_out_norm(const float* core, const float* gate, const float* norm_w, float* y, int64_t rows,
                  const GdpShapes& s, float eps, void* stream);

// --------------------------------------------------------------------------------------------- the fused
// decode chain (R2 of ref/UPSTREAM-nemochonk.md): upstream runs the whole gated-delta recurrence in ONE
// kernel per layer per step with the state in registers and the MTP snapshots written from inside
// (gated_delta_net.cu:4-167, the register shard native_gdn.cu:47-82 and QFN's state-in-registers commit
// loop verify_kernels.cu:289-324 - the column loaded once, the tokens run inside, the state written once).
// The family's port keeps its own op order bit for bit (gdp_body.inc's rule) and fuses the launch chain
// around it: the decode step's ~12 launches a layer become three.  Every fused entry is bit-identical to
// the chain it replaces - the same per-element and per-column arithmetic in the same order, the state
// merely held in the caller's storage between the passes instead of round-tripping global memory - and
// each declines (returns false, writes nothing) to a shape it does not cover, so the caller falls back
// to the plain entries below.

/// The fused step's register column cap: gdp_step_fused holds a (row, head, j) column's d values in a
/// local array of this many floats, so it declines d > kGdpFusedD (the family ships d = 128).
inline constexpr int64_t kGdpFusedD = 128;

/// The fused decode prep: conv + silu + the q/k/v split + L2(q, k) + the beta gate + the decay prep in
/// ONE launch (gdp_conv_step / gdp_silu_inplace / the caller's split copies / gdp_l2_norm x2 /
/// gdp_beta_gate / gdp_decay_prep replaced).  One block per row runs the row's w positions in order -
/// the conv state slides inside the block, so the positions stay sequential exactly as the caller's
/// per-position gdp_conv_step loop had them.  The L2 of one row is one warp with the plain kernel's own
/// stride-32 double sum and shuffle tree, so the normalisation is bit for bit gdp_l2_norm's.
///
///   conv_state (rows, d_conv-1, channels)  the sliding conv state, in place
///   qkv        (rows * w, channels)        position-major: token j * rows + ri's qkv column
///   kW         (channels, d_conv)
///   q (tokens, h, d), k (tokens, r, h, d), v (tokens, r, h, v)   the split's outputs, L2-normalised
///                                                              for q and k (eps as gdp_l2_norm's)
///   beta       (tokens, r, h)  the raw projection's output, gated to fractions IN PLACE
///   raw (tokens, h)  the ssm_alpha projection's output;  dt_bias (h), a_log (h)
///   gg         (tokens, h)     gdp_decay_prep's output (the PRE-exp value)
///   win (optional, rows == 1 only): the verify window's slot stride in floats (gdp_state_elems(s) +
///     (d_conv - 1) * channels); with it, each position's conv state is copied into slot j + 1's conv
///     half from inside the kernel (the caller's per-position gdp-conv dev::d2d replaced); the state
///     half belongs to gdp_step_fused
///
/// Returns false (writing nothing) on a shape it does not cover: non-positive rows / w / geometry,
/// d_conv < 2, a null required pointer, or win without rows == 1.
bool gdp_prep_fused(float* conv_state, const float* qkv, const float* kW, float* q, float* k, float* v,
                    float* beta, const float* raw, const float* dt_bias, const float* a_log, float* gg,
                    const GdpShapes& s, int64_t rows, int64_t w, double eps, double lo, bool has_floor,
                    float* win = nullptr, int64_t win_slot = 0, void* stream = nullptr);

/// The fused decode step: the row's w positions in ONE launch with the state in registers (the column
/// loaded once, the positions run inside, the state written once - upstream's shape, native_gdn.cu's and
/// QFN's commit loop's) and the snapshots written from inside: each position's post-update column can
/// land in the checkpoint buffer's slots (gdp_step's ckpt contract, the slot count advancing r a
/// position) and, with win, into the verify window's state slots.  Bit-identical to the caller's
/// per-position gdp_step loop plus its checkpoint / window copies.
///
///   state, q, k, v, decay, beta, o, ckpt, slot0:  gdp_step's contracts, position-major - the token at
///     position t of row `row` is t * rows + row, and position t's update u checkpoints to slot
///     slot0 + t * r + u + 1
///   win (optional, rows == 1 only): the window's slot stride in floats; the state half of slot t + 1
///     gets the state after position t's last update (the caller's per-position state dev::d2d replaced)
///
/// Returns false (writing nothing) on a shape it does not cover: gdp_step's declines plus
/// d > kGdpFusedD or win without rows == 1.
bool gdp_step_fused(float* state, const float* q, const float* k, const float* v, const float* decay,
                    const float* beta, float* o, const GdpShapes& s, int64_t rows, int64_t w,
                    float* ckpt = nullptr, int64_t slot0 = 0, float* win = nullptr,
                    int64_t win_slot = 0, void* stream = nullptr);

/// gdp_step over w positions (rows conversations, position-major as gdp_step_fused) in one launch, a warp a state
/// column with the state in registers: the reads' scan and the decode step's (kernels/gdp_scan.cu).  The same
/// recurrence, its sums in another order (f32 rounding).  win as gdp_step_fused's.  False (nothing written) on the
/// CPU build and for d other than 32 / 64 / 128.
bool gdp_scan(float* state, const float* q, const float* k, const float* v, const float* decay, const float* beta,
              float* o, const GdpShapes& s, int64_t rows, int64_t w, float* win = nullptr, int64_t win_slot = 0,
              void* stream = nullptr);

/// gdp_out_norm whose gate input is the RAW projection output: the silu is applied per element inside
/// the norm's own loops (gdp_silu_inplace(gate) + gdp_out_norm replaced), bit for bit - the silu'd
/// value the plain path stores and reads back is the same float the fused path computes inline.
void gdp_out_norm_silu(const float* core, const float* gate_raw, const float* norm_w, float* y,
                       int64_t rows, const GdpShapes& s, float eps, void* stream);

}  // namespace nemochonk::kernels