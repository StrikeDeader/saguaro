"""gl0-q4k-dequant: the K-quant dequantizers tools/glimmer/gguf.py decodes with - q4_k_decode (GL0.1b),
q6_k_decode (this job) and q8_0_decode - are checked here CPU-only, with no real slice and no /opt/llm: on
hand-made blocks whose values are worked out from the block layout by hand, on random and structured blocks
differential against scalar transcriptions of llama.cpp 3cf03257's dequantize_row_q4_K / q6_K / q8_0
(ggml/src/ggml-quants.c, MIT), and through a tiny GGUF round-trip plus the committed fixture blob
tests/fixtures/glimmer/tiny-kquants.gguf. Every comparison is bit for bit (uint32 views, so a -0.0/0.0 or a
1-ulp difference fails), never value-equal.

The scalar transcriptions below are the ground truth: literal loop-for-loop ports of the C expressions, each
docstring naming the C it comes from. The Q6_K one matches tools/canonical_xcheck.py's to_s8_q6_K /
from_s8_q6_K - the in-tree ggml-faithful transcription (that tool cross-checks it against gguf-py) - so the two
independent forms agreeing on the vectorised q6_k_decode is not self-consistency. The real slice's bit-equality
(ggml's own dequantize_row_q6_K on Meta's bytes) is the manager's batch, exactly as GL0.1b's test_q4k_dequant.py
is for Q4_K; this module is the CPU half that runs here.

The fixture blob is written by write_kquants_fixture (deterministic: FIXTURE_SEED over FIXTURE_COUNTS blocks per
type, through gguf.Writer); TestFixtureBlob pins its tensor bytes to make_blocks and decodes it against the
transcriptions. Regenerate it with:
    python3 -c "import sys,pathlib; sys.path.insert(0,'tools'); \\
      from glimmer.test_kquants_decode import write_kquants_fixture; \\
      write_kquants_fixture(pathlib.Path('tests/fixtures/glimmer/tiny-kquants.gguf'))"

  python3 tools/glimmer/test_kquants_decode.py
"""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from glimmer import gguf  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "glimmer" / "tiny-kquants.gguf"
FIXTURE_SEED = 20241220
FIXTURE_COUNTS = {"Q4_K": 3, "Q6_K": 3, "Q8_0": 4}


# ---- scalar transcriptions of ggml's reference rows: the ground truth, loop for loop ----

def _f16(b2: bytes) -> np.float32:
    return np.float32(np.frombuffer(b2, dtype=np.float16)[0])


def ref_get_scale_min_k4(s, j):
    """get_scale_min_k4, ggml-quants.c (the K-quant 6-bit scale/min unpack), as tools/canonical_xcheck.py
    transcribes it: the low four groups keep their 6 bits in a byte; the high four borrow the top two bits of
    the low groups' bytes (the scale from q[j-4], the min from q[j])."""
    if j < 4:
        return int(s[j]) & 63, int(s[j + 4]) & 63
    return ((int(s[j + 4]) & 0xF) | ((int(s[j - 4]) >> 6) << 4),
            (int(s[j + 4]) >> 4) | ((int(s[j]) >> 6) << 4))


def ref_q8_0(raw: bytes) -> np.ndarray:
    """dequantize_row_q8_0: y[j] = d * qs[j], d = fp16(x.d), qs int8; one float32 multiply."""
    out = np.empty(len(raw) // 34 * 32, np.float32)
    for i in range(len(raw) // 34):
        blk = raw[i * 34:(i + 1) * 34]
        d = _f16(blk[0:2])
        q = np.frombuffer(blk[2:34], dtype=np.int8)
        for j in range(32):
            out[i * 32 + j] = np.float32(q[j]) * d
    return out


def ref_q4_k(raw: bytes) -> np.ndarray:
    """dequantize_row_q4_K: d, dmin fp16; 8 sub-blocks of 32 via get_scale_min_k4; per 64 elements the low
    nibbles of 32 bytes (sub-block 2t) then the high nibbles (2t+1); y = d1*code - m1, d1 = d*sc, m1 = dmin*mn,
    the two multiplies and the difference in float32."""
    out = np.empty(len(raw) // 144 * 256, np.float32)
    for i in range(len(raw) // 144):
        blk = raw[i * 144:(i + 1) * 144]
        d, dmin = _f16(blk[0:2]), _f16(blk[2:4])
        s, qs = blk[4:16], np.frombuffer(blk[16:144], dtype=np.uint8)
        for g in range(8):
            sc6, mn6 = ref_get_scale_min_k4(s, g)
            d1 = np.float32(d * np.float32(sc6))
            m1 = np.float32(dmin * np.float32(mn6))
            bb = (g // 2) * 32
            codes = (qs[bb:bb + 32] & 0xF) if g % 2 == 0 else (qs[bb:bb + 32] >> 4)
            for jj in range(32):
                out[i * 256 + g * 32 + jj] = np.float32(d1 * np.float32(codes[jj]) - m1)
    return out


def ref_q6_k(raw: bytes) -> np.ndarray:
    """dequantize_row_q6_K: d fp16; 16 sub-blocks of 16, one signed int8 scale each; the 6-bit code from the low
    nibble of ql and 2 bits of qh (the four quads of a 64-byte ql run at strides of 32), y = (d*sc) * (code-32),
    the -32 an integer bias and the two multiplies float32 left-associated. Matches canonical_xcheck.py's
    to_s8_q6_K/from_s8_q6_K."""
    out = np.empty(len(raw) // 210 * 256, np.float32)
    for i in range(len(raw) // 210):
        blk = raw[i * 210:(i + 1) * 210]
        ql, qh = blk[0:128], blk[128:192]
        sc = np.frombuffer(blk[192:208], dtype=np.int8)
        d = _f16(blk[208:210])
        for half in range(2):
            for qidx in range(4):
                for jj in range(32):
                    if qidx == 0:
                        nib, sh = ql[half * 64 + jj] & 0xF, 0
                    elif qidx == 1:
                        nib, sh = ql[half * 64 + jj + 32] & 0xF, 2
                    elif qidx == 2:
                        nib, sh = ql[half * 64 + jj] >> 4, 4
                    else:
                        nib, sh = ql[half * 64 + jj + 32] >> 4, 6
                    code = int(nib) | (((int(qh[half * 32 + jj]) >> sh) & 3) << 4)
                    g = (half * 128 + qidx * 32 + jj) // 16
                    out[i * 256 + half * 128 + qidx * 32 + jj] = \
                        np.float32(np.float32(d * np.float32(sc[g])) * np.float32(code - 32))
    return out


REF = {"Q4_K": ref_q4_k, "Q6_K": ref_q6_k, "Q8_0": ref_q8_0}


# ---- deterministic block bytes ----

def make_blocks(seed: int, counts: dict) -> dict:
    """counts[type] blocks of random bytes for each type (the block size from gguf.BLOCK)."""
    rng = np.random.default_rng(seed)
    return {tn: rng.integers(0, 256, size=nb * gguf.BLOCK[tn][1], dtype=np.uint8).tobytes()
            for tn, nb in counts.items()}


def write_kquants_fixture(path) -> pathlib.Path:
    """The committed fixture blob: one Q4_K / Q6_K / Q8_0 tensor each at FIXTURE_COUNTS blocks, deterministic."""
    blocks = make_blocks(FIXTURE_SEED, FIXTURE_COUNTS)
    w = gguf.Writer()
    w.add("general.architecture", "muse-glimmer", "string")
    for tn, nb in FIXTURE_COUNTS.items():
        be = gguf.BLOCK[tn][0]
        w.add_tensor(f"t_{tn}", [nb * be], tn, blocks[tn])
    return w.write(pathlib.Path(path))


def bits(a) -> np.ndarray:
    return np.ascontiguousarray(a).view(np.uint32)


def bit_equal(a, b) -> bool:
    return a.shape == b.shape and np.array_equal(bits(a), bits(b))


# ---- the tests ----

class HandMade(unittest.TestCase):
    """Blocks whose decoded values are worked out from the block layout by hand - independent of any reference."""

    def test_q8_0_hand(self):
        # d = 1.0 -> y = q ; d = 0 -> all zero. The int8 range's extremes are in the first four.
        b = bytearray(34)
        b[0:2] = np.float16(1.0).tobytes()
        b[2:34] = np.array([5, -5, 127, -128] + [0] * 28, dtype=np.int8).tobytes()
        v = gguf.q8_0_decode(bytes(b), 32)
        self.assertEqual([float(v[0]), float(v[1]), float(v[2]), float(v[3])], [5.0, -5.0, 127.0, -128.0])
        self.assertTrue(np.all(v[4:] == 0.0))
        z = bytearray(34)
        z[0:2] = np.float16(0.0).tobytes()
        z[2:34] = np.full(32, 0x7F, np.int8).tobytes()
        self.assertTrue(np.all(gguf.q8_0_decode(bytes(z), 32) == 0.0))

    def test_q4_k_hand(self):
        # d = 2.0, dmin = 0, s = [2,0,...]: sc[0] = 2 -> d1 = 4; group 0 = low nibbles of qs[0:32] = 3;
        # y = 4*3 - 0 = 12 for positions 0..31, every other group has sc = 0 and dmin = 0 -> 0.
        b = bytearray(144)
        b[0:2] = np.float16(2.0).tobytes()
        b[2:4] = np.float16(0.0).tobytes()
        b[4] = 2                       # s[0] = 2 -> sc[0] = 2, the rest 0
        b[16:48] = bytes([0x03] * 32)  # group 0's 32 bytes, low nibble 3
        v = gguf.q4_k_decode(bytes(b), 256)
        self.assertTrue(np.all(v[0:32] == 12.0), v[0:32])
        self.assertTrue(np.all(v[32:] == 0.0), v[32:])

    def test_q4_k_hand_with_dmin(self):
        # d = 1, dmin = 1, s = [1,0,0,0, 2,0,0,0, 0,0,0,0]: sc[0] = 1, mn[0] = s[4]&63 = 2;
        # d1 = 1, m1 = 2; group 0 code 5 -> y = 1*5 - 2 = 3.
        b = bytearray(144)
        b[0:2] = np.float16(1.0).tobytes()
        b[2:4] = np.float16(1.0).tobytes()
        b[4] = 1
        b[8] = 2                       # s[4] = 2 -> mn[0] = 2
        b[16:48] = bytes([0x05] * 32)
        v = gguf.q4_k_decode(bytes(b), 256)
        self.assertTrue(np.all(v[0:32] == 3.0), v[0:32])
        self.assertTrue(np.all(v[32:] == 0.0), v[32:])

    def test_q6_k_hand(self):
        # all-zero ql/qh, scale 1, d = 1 -> code 0, q = -32, y = (1*1)*(-32) = -32 everywhere.
        b = bytearray(210)
        b[192:208] = np.ones(16, np.int8).tobytes()
        b[208:210] = np.float16(1.0).tobytes()
        v = gguf.q6_k_decode(bytes(b), 256)
        self.assertTrue(np.all(v == -32.0))
        # ql = 0xFF, qh = 0xFF, scale -1, d = 2 -> code 0x3F = 63, q = 31, y = (2*-1)*31 = -62 everywhere.
        b2 = bytearray(210)
        b2[0:128] = b"\xff" * 128
        b2[128:192] = b"\xff" * 64
        b2[192:208] = np.full(16, -1, np.int8).tobytes()
        b2[208:210] = np.float16(2.0).tobytes()
        v2 = gguf.q6_k_decode(bytes(b2), 256)
        self.assertTrue(np.all(v2 == -62.0))

    def test_q6_k_hand_quads(self):
        # ql = 0x10, qh = 0, scale 1, d = 1: the low nibble is 0 (code 0 -> -32) and the high nibble is 1
        # (code 1 -> -31); quads 0/1 take the low nibble, 2/3 the high, so each 64-element half is
        # [-32]*64 then [-31]*64 - the quad-to-stride-32 landing, worked out by hand.
        b = bytearray(210)
        b[0:128] = bytes([0x10] * 128)
        b[192:208] = np.ones(16, np.int8).tobytes()
        b[208:210] = np.float16(1.0).tobytes()
        v = gguf.q6_k_decode(bytes(b), 256)
        self.assertTrue(np.all(v[0:64] == -32.0), v[0:64])
        self.assertTrue(np.all(v[64:128] == -31.0), v[64:128])
        self.assertTrue(np.all(v[128:192] == -32.0), v[128:192])
        self.assertTrue(np.all(v[192:256] == -31.0), v[192:256])

    def test_q6_k_qh_bit_offsets(self):
        # position jj reads its own qh[half*32 + jj] byte: quad0 takes bits 0-1, quad1 bits 2-3, quad2 bits
        # 4-5, quad3 bits 6-7. Every qh byte = 0b01_11_10_00, ql = 0, scale 1, d = 1: quad0 -> 0 (-32),
        # quad1 -> 2 (0), quad2 -> 3 (16), quad3 -> 1 (-16); the pattern repeats for the second half.
        b = bytearray(210)
        b[128:192] = bytes([0b01_11_10_00] * 64)
        b[192:208] = np.ones(16, np.int8).tobytes()
        b[208:210] = np.float16(1.0).tobytes()
        v = gguf.q6_k_decode(bytes(b), 256)
        for h in range(2):
            for q, want in enumerate((-32.0, 0.0, 16.0, -16.0)):
                lo = h * 128 + q * 32
                self.assertTrue(np.all(v[lo:lo + 32] == want), (h, q, v[lo:lo + 32]))


class Differential(unittest.TestCase):
    """gguf.decode vs the scalar transcriptions, bit for bit, on random and structured blocks."""

    def _check(self, tn, raw, n):
        # the transcription always decodes whole blocks; a short n exercises decode()'s tail truncation
        with np.errstate(all="ignore"):
            got = gguf.decode(tn, raw, [n])
            want = REF[tn](raw)[:n]
        self.assertEqual(got.shape, (n,))
        self.assertTrue(bit_equal(got, want),
                        f"{tn}: gguf.decode is not bit-equal to the scalar transcription of the C row")

    def test_random_blocks_bit_equal(self):
        rng = np.random.default_rng(7)
        for _ in range(40):
            for tn, nb in (("Q4_K", 2), ("Q6_K", 2), ("Q8_0", 3)):
                raw = rng.integers(0, 256, size=nb * gguf.BLOCK[tn][1], dtype=np.uint8).tobytes()
                self._check(tn, raw, nb * gguf.BLOCK[tn][0])

    def test_structured_blocks_bit_equal(self):
        # finite fp16 scales (no NaN/Inf), full code/scale range: the realistic path a real slice takes
        rng = np.random.default_rng(11)
        for _ in range(20):
            for tn, nb in (("Q4_K", 2), ("Q6_K", 2), ("Q8_0", 3)):
                bb = gguf.BLOCK[tn][1]
                raw = bytearray(rng.integers(0, 256, size=nb * bb, dtype=np.uint8))
                for i in range(nb):                      # a finite, non-zero fp16 d per block
                    off = self._d_offset(tn)
                    raw[i * bb + off:i * bb + off + 2] = np.float16(float(rng.uniform(0.01, 2.0))).tobytes()
                self._check(tn, bytes(raw), nb * gguf.BLOCK[tn][0])

    @staticmethod
    def _d_offset(tn):
        return {"Q4_K": 0, "Q6_K": 208, "Q8_0": 0}[tn]

    def test_truncation(self):
        raw = make_blocks(3, {"Q4_K": 1, "Q6_K": 1, "Q8_0": 1})
        self._check("Q4_K", raw["Q4_K"], 100)     # fewer than a whole block
        self._check("Q6_K", raw["Q6_K"], 200)
        self._check("Q8_0", raw["Q8_0"], 17)


class GgufRoundTrip(unittest.TestCase):
    """The bytes survive a write/read through gguf's own writer/reader, and decode matches the transcription."""

    def test_write_read_decode(self):
        blocks = make_blocks(5, {"Q4_K": 2, "Q6_K": 2, "Q8_0": 2})
        with tempfile.TemporaryDirectory() as d:
            w = gguf.Writer()
            for tn, raw in blocks.items():
                w.add_tensor(f"t_{tn}", [len(raw) // gguf.BLOCK[tn][1] * gguf.BLOCK[tn][0]], tn, raw)
            p = w.write(pathlib.Path(d) / "k.gguf")
            r = gguf.Reader(p)
            for tn, raw in blocks.items():
                got_raw = r.raw(f"t_{tn}")
                self.assertEqual(got_raw, raw, f"{tn}: the reader did not return the written bytes")
                with np.errstate(all="ignore"):
                    self.assertTrue(bit_equal(gguf.decode(tn, got_raw, r.tensors[f"t_{tn}"].shape),
                                              REF[tn](raw)),
                                    f"{tn}: decode(raw) != the transcription")


class FixtureBlob(unittest.TestCase):
    """The committed blob: its tensor bytes are the deterministic make_blocks output, and it decodes to the
    transcription bit for bit."""

    def test_fixture_present_and_reproducible(self):
        self.assertTrue(FIXTURE.is_file(), f"{FIXTURE} is missing - regenerate it (see the module docstring)")
        blocks = make_blocks(FIXTURE_SEED, FIXTURE_COUNTS)
        r = gguf.Reader(FIXTURE)
        for tn in FIXTURE_COUNTS:
            self.assertIn(f"t_{tn}", r.tensors, f"{tn}: the fixture has no {tn} tensor")
            self.assertEqual(r.raw(f"t_{tn}"), blocks[tn], f"{tn}: the fixture's bytes are not make_blocks output")

    def test_fixture_decodes_to_the_transcription(self):
        r = gguf.Reader(FIXTURE)
        for tn in FIXTURE_COUNTS:
            t = r.tensors[f"t_{tn}"]
            with np.errstate(all="ignore"):
                got = gguf.decode(tn, r.raw(f"t_{tn}"), t.shape).reshape(-1)
                want = REF[tn](r.raw(f"t_{tn}"))
            self.assertTrue(bit_equal(got, want), f"{tn}: the fixture does not decode to the transcription")


if __name__ == "__main__":
    unittest.main(verbosity=2)