"""tools/glimmer/act_int8.py - the per-token symmetric INT8 activation path (GL0.10, Q4 step 2) as a numpy
float model of Meta's recipe: the independent, language-neutral reference the C++ library (models/glimmer's
quantize_act_i8 / gemv_q_i8 / mmq_i8) is held against, alongside the C++ float models in the two test modules.

Meta's recipe.  The model's own QAT files (meta-models/Muse-Glimmer-1.5-30B-INT4's qat_quantization_spec.json
and packed_quant_config.json, Apache-2.0) are not in this worktree, so the recipe is quoted as the tree records
it - PLAN-glimmer's "dynamic per-token symmetric INT8" (Q4) and the tree's own int8 activation rule, engines/qfn's
quantize_act as engines/qfn/include/saguaro_qfn/kernels/dp4a_mmq.hpp pins it:

  * one scale per token (row): the f32 amax / 127 over the row's fabsf in index order;
  * the codes are the row's values divided by that f32 scale IN DOUBLE (an f32 divide would shift every
    quant near a .5 boundary), rounded half to even (rtne) and clamped to [-128, 127];
  * an all-zero row stores scale 0 and zero codes.

PLAN-glimmer Q4 is explicit that this rounding differs from llama.cpp's q8_1 (roundf, +-127): rtne, not half
away from zero, and one scale per token, not one per 32-value block.  That is the whole of the difference - the
codes' rule is otherwise q8_1's - which is why the two paths land so close together (the slice KL the fixture
test records is ~7e-06 nats).

The model mirrors the C++ bit for bit: the f32 amax is exact and order-free (numpy's max over the row's
fabsf lands on the same bits as the C++ serial fmaxf loop and the GPU's shuffle tree alike), the scale is the
f32 amax / 127, and the codes divide in double with np.rint - round half to even, the mode std::nearbyint
defaults to and __double2int_rn implements - then clamp.  CPU only, no engine, no GPU.
"""
from __future__ import annotations

import numpy as np

F32 = np.float32


def quantize_act_i8(x):
    """(rows, n) f32 -> (codes (rows, n) int8, scale (rows,) f32): the per-token symmetric INT8 quantise,
    Meta's recipe, mirroring the C++ bit for bit.  n is the library's (a positive multiple of 32); the rule
    is per element, so any n quantises here the same."""
    x = np.asarray(x, dtype=F32)
    rows, n = x.shape
    amax = np.abs(x).max(axis=1).astype(F32)               # f32 amax, index order (exact, order-free)
    scale = (amax / F32(127.0)).astype(F32)                # the f32 scale
    codes = np.zeros((rows, n), dtype=np.int8)
    nz = scale != F32(0.0)
    if nz.any():
        d = scale[nz].astype(np.float64)                   # divide IN DOUBLE
        q = np.rint(x[nz].astype(np.float64) / d[:, None])  # round half to even
        codes[nz] = np.clip(q, -128, 127).astype(np.int8)  # clamp; the all-zero row keeps its zero codes
    return codes, scale


def dequant_act_i8(codes, scale):
    """(rows, n) int8 codes and (rows,) f32 scale -> the (rows, n) f32 activation they stand for (code *
    scale, f32 - the library's act_i8_expand)."""
    codes = np.asarray(codes)
    scale = np.asarray(scale, dtype=F32)
    return (codes.astype(F32) * scale[:, None]).astype(F32)


def per_token_mm(W, x):
    """One projection on the per-token path with F32 weights: x (rows, n_in) quantised per token, the
    activation expanded code * scale, and the products with W (n_out, n_in) accumulated in float64 and
    rounded to f32 - ggml_mul_mat's numerics on the per-token activation, and the float model of the C++
    library's gemv_q_i8 dequant half (the two land on it bit for bit on F32 weights)."""
    W = np.asarray(W, dtype=F32)
    codes, scale = quantize_act_i8(x)
    xhat = dequant_act_i8(codes, scale)
    return (xhat.astype(np.float64) @ W.astype(np.float64).T).astype(F32)