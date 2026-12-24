"""tools/glimmer/test_act_int8.py - the per-token INT8 activation float model's pins (GL0.10).

Pinned, against an independent re-derivation of Meta's recipe (not the model's own code): the f32 amax in
index order and the f32 scale amax / 127, the codes dividing in double with round half to even and clamping
to [-128, 127], the all-zero row's scale 0 and codes 0, the ties-to-even rounding PLAN-glimmer Q4 separates
from llama.cpp's q8_1's roundf, the round trip within half a scale, and per_token_mm against a naive double
dot of the dequantised activation.  This is the Python half of "the CPU reference of the per-token path vs a
float model of Meta's formula"; the C++ halves are models/glimmer/tests/act_int8_test.cpp's and
act_int8_fixture_test.cpp's.  CPU only, no engine, no GPU:

    python3 -m unittest tools.glimmer.test_act_int8 -v
"""
from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from glimmer import act_int8 as A  # noqa: E402

F32 = np.float32


def ref_codes(x):
    """The recipe written out per element, independent of the model: the f32 amax, the f32 scale amax / 127,
    the codes dividing in double rounded half to even and clamped, the zero row's codes zero."""
    rows, n = x.shape
    out = np.zeros((rows, n), dtype=np.int8)
    scales = np.zeros(rows, dtype=F32)
    for r in range(rows):
        amax = F32(0.0)
        for i in range(n):
            amax = max(amax, F32(abs(float(x[r, i]))))
        d32 = F32(amax / F32(127.0))
        scales[r] = d32
        if d32 == F32(0.0):
            continue
        for i in range(n):
            q = int(np.rint(float(x[r, i].astype(np.float64)) / float(d32.astype(np.float64))))
            out[r, i] = np.int8(max(-128, min(127, q)))
    return out, scales


class QuantizeTests(unittest.TestCase):
    def test_matches_an_independent_recompute(self):
        rng = np.random.default_rng(20261220)
        x = (rng.standard_normal((6, 256)) * 2.5).astype(F32)
        codes, scale = A.quantize_act_i8(x)
        want_codes, want_scale = ref_codes(x)
        self.assertTrue((scale == want_scale).all(), "the f32 scales differ from the recipe's")
        self.assertTrue((codes == want_codes).all(), "the codes differ from the recipe's")

    def test_ties_round_half_to_even(self):
        # a row whose amax is 127.0 has scale exactly 1.0, so the codes are the values rounded half to
        # even - the rounding PLAN-glimmer Q4 separates from llama.cpp's q8_1's roundf (half away from zero)
        n = 256
        x = np.zeros((1, n), F32)
        edge = [2.5, 3.5, -2.5, -3.5, 127.0, -127.0, 0.0, 0.5, 1.5, -0.5, -1.5, 126.5, -126.5]
        for i, v in enumerate(edge):
            x[0, i] = F32(v)
        x[0, n - 1] = F32(127.0)  # the amax, so the scale is exactly 1.0
        codes, scale = A.quantize_act_i8(x)
        self.assertEqual(float(scale[0]), 1.0)
        want = [2, 4, -2, -4, 127, -127, 0, 0, 2, 0, -2, 126, -126]  # 2.5->2, 3.5->4, 0.5->0, 1.5->2, ...
        for i, w in enumerate(want):
            self.assertEqual(int(codes[0, i]), w, f"code {i} ({edge[i]}): got {int(codes[0, i])}, want {w}")

    def test_all_zero_row(self):
        x = np.zeros((3, 256), F32)
        codes, scale = A.quantize_act_i8(x)
        self.assertTrue((scale == F32(0.0)).all(), "the zero row's scale must be 0")
        self.assertTrue((codes == 0).all(), "the zero row's codes must be 0")

    def test_round_trip_within_half_a_scale(self):
        rng = np.random.default_rng(7)
        x = (rng.standard_normal((4, 128)) * 3.0).astype(F32)
        codes, scale = A.quantize_act_i8(x)
        xhat = A.dequant_act_i8(codes, scale)
        err = np.abs(xhat - x).max(axis=1)
        self.assertTrue((err <= scale * F32(0.5) + F32(1e-6)).all(),
                        f"round trip off by more than half a scale: {err} vs {scale * 0.5}")

    def test_codes_in_range(self):
        rng = np.random.default_rng(99)
        x = (rng.standard_normal((8, 512)) * 50.0).astype(F32)  # large values, amax sets the scale
        codes, scale = A.quantize_act_i8(x)
        self.assertTrue(((codes >= -128) & (codes <= 127)).all(), "a code left [-128, 127]")
        self.assertTrue((scale > 0).all())


class MatmulTests(unittest.TestCase):
    def test_per_token_mm_against_a_naive_double_dot(self):
        rng = np.random.default_rng(11)
        n_in, n_out, rows = 256, 8, 3
        W = (rng.standard_normal((n_out, n_in)) * 0.1).astype(F32)
        x = (rng.standard_normal((rows, n_in)) * 2.0).astype(F32)
        got = A.per_token_mm(W, x)
        codes, scale = A.quantize_act_i8(x)
        xhat = A.dequant_act_i8(codes, scale)
        for r in range(rows):
            for o in range(n_out):
                s = 0.0
                for k in range(n_in):
                    s += float(xhat[r, k]) * float(W[o, k])
                self.assertAlmostEqual(float(got[r, o]), float(np.float32(s)), places=5,
                                       msg=f"({r},{o})")

    def test_per_token_mm_reads_the_quantised_activation(self):
        # the matmul reads the quantised activation, not the original: a value the per-token quantise moves
        # changes the result, and an all-zero activation row gives a zero output row
        n_in, n_out = 64, 4
        W = np.ones((n_out, n_in), F32) * F32(0.5)
        x = np.zeros((2, n_in), F32)
        x[0, 0] = F32(127.0)  # amax 127 -> scale 1.0 -> code 127 -> dequant 127.0
        x[0, 1] = F32(63.5)   # code rint(63.5) = 64 (half to even) -> dequant 64.0, not 63.5
        out = A.per_token_mm(W, x)
        # the matmul reads code * scale: (127 + 64) * 0.5 = 95.5, not the original (127 + 63.5) * 0.5 = 95.25
        self.assertAlmostEqual(float(out[0, 0]), 95.5, places=3)
        self.assertTrue((out[1] == 0).all(), "the zero activation row must give a zero output")


if __name__ == "__main__":
    unittest.main(verbosity=2, argv=[sys.argv[0]] + sys.argv[1:])