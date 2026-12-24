// models/nemochonk/kernels/hc.hpp - the wide residual (N0.9): the 3-stream read (fused with the
// RMSNorm and, optionally, the consumer's activation rounding - the QFUSE idea) and the write
// (retention mix + per-stream update), in the shape ref.py (tools/nemochonk) transcribes from
// llama.cpp 3ea58b12's build_trunk, in ggml-cpu's op order.
//
// The closest Saguaro code is QFN's hyper-connection (engines/qfn/include/saguaro_qfn/kernels/gr.hpp:
// hc = 4, data-dependent gates) and DS4's HC; NemoChonk's is the static special case - the sigmoids
// are folded into the weights at load (conversion/nemochonk.py), the retention is a diagonal, and
// the read is one scalar per stream.  The constants are therefore plain vectors here; folding them
// is the caller's (N1's loader's) job, as the converter does it.
//
// One API, one implementation per build: hc_cpu.cpp (host, the parity tests' backend) or hc.cu
// (CUDA / HIP single source).  Both run the same per-element body (hc_body.inc).  Pointer space
// follows the backend: host pointers for hc_cpu.cpp, device pointers for hc.cu.  Every call takes a
// rows dimension (SCHED-1's shared step).
#pragma once

#include "nemochonk/kernels/mm.hpp"

#include <cstddef>

namespace nemochonk::kernels {

/// The read: collapse the stream stack into one vector and RMSNorm it, fused
/// (ref.py's forward() read + rms_norm, ggml-cpu's order).
///
///   streams (rows, S, E)   the stack; S = 3 for this family
///   w       (S)            the per-stream read weights (sigmoid-folded at load)
///   norm_w  (E)            the RMSNorm weight
///   out     (rows, E)
///
///   s = w[0] * streams[:, 0];  for k >= 1:  s += w[k] * streams[:, k]   (f32, in stream order)
///   mean = f32( f64 sum(s^2) / E )
///   out = (s * f32(1 / sqrt(mean + eps))) * norm_w
///
/// act: the optional activation rounding of `out` for the consumer matmul's weight type (mm.hpp's
/// MmAct; None leaves the f32 norm out).  Q8_0 requires E % 32 == 0 (a no-op is returned otherwise).
void hc_read_norm(const float* streams, const float* w, const float* norm_w, float* out, size_t rows,
                  size_t S, size_t E, double eps, MmAct act, void* stream);

/// The write: put a layer's output back into the stream stack (ref.py's forward() write).
///
///   streams (rows, S, E)   the input stack
///   mix     (S, S)         mix[s * S + sp]: the weight from input stream sp into output stream s
///                          (the diagonal retention of every shipped layout; the converter stores
///                          it as a diagonal matrix, this reads it as one)
///   w       (S)            the per-stream write weights (sigmoid-folded at load)
///   upd     (rows, E)      the layer's output (the mixer's or the FFN's)
///   out     (rows, S, E)   out[:, s] = f32( f64 sum_sp  f32(mix[s, sp]) * f32(streams[:, sp]) )
///                                       +  f32(w[s]) * f32(upd)
///
/// Out of place: `out` may not alias `streams` (the caller keeps the state in a double buffer).
void hc_write(const float* streams, const float* mix, const float* w, const float* upd, float* out,
              size_t rows, size_t S, size_t E, void* stream);

}  // namespace nemochonk::kernels