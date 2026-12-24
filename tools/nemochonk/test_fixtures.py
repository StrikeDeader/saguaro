"""N0.1: the NemoChonk fixture writer, both name maps, the numpy reference against the committed llama.cpp
goldens, and the real-slice harness on the tiny model. CPU only; llama.cpp itself only where scratch/ has a build."""
from __future__ import annotations

import json
import pathlib
import re
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from nemochonk import geometry, gguf, goldens, names, ncg, ref, tiny  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
LLAMA = ROOT / "scratch" / "llama.cpp-3ea58b12"
MANIFEST = json.loads((goldens.FIXTURES / "manifest.json").read_text())


class Encodings(unittest.TestCase):
    def test_bf16_round_to_nearest_even(self):
        x = np.array([1.00390625, 1.01171875, -2.0, 3.0e38], np.float32)
        self.assertEqual(gguf.bf16_round(x).tolist(), [1.0, 1.015625, -2.0, gguf.bf16_round(x)[3]])

    def test_mxfp4_codes_round_trip(self):
        rng = np.random.default_rng(0)
        codes = rng.integers(0, 16, (4, 64), dtype=np.uint8)
        exps = rng.integers(120, 130, (4, 2), dtype=np.uint8)
        raw = gguf.mxfp4_from_codes(codes, exps)
        self.assertEqual(len(raw), gguf.nbytes("MXFP4", (64, 4)))
        v = gguf.mxfp4_decode(raw, 256).reshape(4, 64)
        want = gguf.KVALUES_MXFP4[codes] * gguf.e8m0_half(np.repeat(exps, 32, axis=1))
        self.assertTrue(np.array_equal(v, want))
        self.assertEqual(float(gguf.e8m0_half(np.array([128]))[0]), 1.0)

    def test_q8_0_matches_the_reference_row(self):
        x = (np.arange(64, dtype=np.float32) - 31.5) * 0.11
        y = gguf.q8_0_decode(gguf.q8_0_encode(x), 64)
        d = np.float32(np.abs(x[:32]).max() / 127)
        self.assertAlmostEqual(float(y[0]), -127 * float(np.float16(d)), places=6)
        self.assertLess(float(np.abs(y - x).max()), float(d))

    def test_q8_0_activation_rounding_is_ggml_cpu(self):
        x = np.zeros(64, np.float32)
        x[:4] = [127.0, 14.5, -14.5, 15.5]                  # amax 127: x * 127 / amax = x, ties go to even
        x[32:34] = [1e-38, 5e-39]                           # an fp16 scale of 0 zeroes the block (no inf / NaN)
        y = gguf.q8_0_act(x)
        self.assertEqual(list(y[:4]), [127.0, 14.0, -14.0, 16.0])
        self.assertFalse(np.any(y[32:]))


    # the Q2_K file's experts (manager amendment 12-19); bit parity with ggml's own rows is
    # nemochonk_moe_ggml_test (C++) and scratch/n0-7-fixrun10/py-vs-ggml.log for these two
    Q2K_BLK = bytes([
        109, 238, 222, 160, 84, 148, 160, 91, 139, 21, 27, 9, 48, 57, 189, 217, 138, 64, 113, 155, 222, 123, 94,
        16, 111, 236, 73, 88, 98, 62, 136, 179, 22, 150, 69, 234, 81, 154, 59, 84, 234, 114, 128, 154, 199, 152,
        147, 104, 61, 235, 160, 68, 29, 135, 132, 6, 152, 242, 76, 40, 153, 48, 111, 110, 181, 59, 50, 131, 234,
        224, 135, 128, 201, 247, 79, 247, 82, 35, 2, 18, 0, 52, 0, 48])

    def test_q2_k_decode_known_answer(self):
        v = gguf.decode("Q2_K", self.Q2K_BLK * 2, (512,))
        pos = [0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 129, 191, 192, 255]
        want = [5.75, -0.75, 9.0, 5.25, 5.25, -1.75, 5.375, -1.625, -1.25, -0.625, 2.125, 1.75, 7.25, 0.0,
                -0.375, -1.625]
        self.assertEqual([float(v[p]) for p in pos], want)
        self.assertEqual([float(v[256 + p]) for p in pos], want)

    def test_q8_K_activation_rounding_is_ggml_cpu(self):
        x = np.zeros(512, np.float32)
        x[[3, 7, 9, 10]] = [127.0, -127.0, 0.5, 1.5]       # iscale -1: ties to even, the first max sets the sign
        y = gguf.q8_K_act(x)
        self.assertEqual(list(y[[3, 7, 9, 10]]), [127.0, -127.0, 0.0, 2.0])
        self.assertFalse(np.any(y[256:]))                   # an all-zero block stays zero
        self.assertTrue(np.array_equal(ref.round_act(x, "Q2_K"), y))
        self.assertTrue(np.array_equal(ref.round_act(x, "IQ3_S"), y))
        self.assertTrue(np.array_equal(ref.round_act(x, "MXFP4"), gguf.q8_0_act(x)))
        self.assertTrue(np.array_equal(ref.round_act(x, "IQ4_NL"), gguf.q8_0_act(x)))
        with self.assertRaises(ValueError):
            ref.round_act(x, "Q4_1")                        # Q8_1 activations: not implemented, refused

class Writer(unittest.TestCase):
    def test_metadata_and_tensors_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            w = gguf.Writer()
            w.add("a.u", 7, "u32")
            w.add("a.arr", [1, 0, 3], "array:u32")
            w.add("a.s", ["x", "yz"], "array:string")
            w.add("a.f", 0.5, "f32")
            w.add_tensor("t0", (32, 2), "BF16", gguf.encode("BF16", np.ones((2, 32), np.float32)))
            w.add_tensor("t1", (3,), "F32", lambda: np.arange(3, dtype="<f4").tobytes())
            p = w.write(pathlib.Path(d) / "x.gguf")
            r = gguf.Reader(p)
            self.assertEqual(r.meta["a.arr"], ("array:u32", [1, 0, 3]))
            self.assertEqual(r.value("a.s"), ["x", "yz"])
            self.assertEqual(r.tensors["t0"].type_name, "BF16")
            self.assertEqual(gguf.decode("F32", r.raw("t1"), [3]).tolist(), [0.0, 1.0, 2.0])


class Names(unittest.TestCase):
    def test_nano_geometry_is_the_plans(self):
        g = geometry.nano()
        trunk = [b for b in g.blocks if not b.mtp]
        self.assertEqual((len(trunk), sum(b.mixer == "gdp" for b in trunk), sum(b.mixer == "dsa" for b in trunk),
                          sum(b.ffn == "moe" for b in trunk), sum(b.ffn == "dense" for b in trunk)), (40, 32, 8, 28, 4))
        self.assertEqual(max(max(b.sublayers) for b in trunk), 71)
        sp = names.specs(g)
        count = lambda f: sum(int(np.prod(s.shape)) for s in sp if f(s))
        mtp = lambda s: s.block >= 0 and g.blocks[s.block].mtp
        self.assertAlmostEqual(count(lambda s: not mtp(s)) / 1e9, 95.19, places=2)
        self.assertAlmostEqual(count(lambda s: s.expert and not mtp(s)) / 1e9, 90.19, places=2)
        self.assertAlmostEqual(count(mtp) / 1e9, 3.30, places=2)
        # blocks 0-6, the real slice: GDP+dense x2, GDP alone, the first DSA+MoE, GDP+MoE x2, GDP alone
        self.assertEqual([(b.mixer, b.ffn) for b in g.blocks[:7]],
                         [("gdp", "dense"), ("gdp", "dense"), ("gdp", "none"), ("dsa", "moe"), ("gdp", "moe"),
                          ("gdp", "moe"), ("gdp", "none")])

    def test_orig_names_invert(self):
        for g in (geometry.tiny(), geometry.nano()):
            sp = names.specs(g)
            origs = [names.orig_name(g, s) for s in sp]
            self.assertEqual(len(set(origs)), len(origs))
            for s, o in zip(sp, origs):
                self.assertEqual(names.blk_from_orig(g, o), s.blk, o)

    @unittest.skipUnless((LLAMA / "gguf-py").is_dir(), "llama.cpp 3ea58b12 not in scratch/")
    def test_orig_names_agree_with_llama_cpp_tensor_mapping(self):
        sys.path.insert(0, str(LLAMA / "gguf-py"))
        import gguf as ggufpy
        g = geometry.nano()
        tm = ggufpy.get_tensor_name_map(ggufpy.MODEL_ARCH.NEMOCHONK, len(g.blocks))
        checked = 0
        for s in names.specs(g):
            o = names.orig_name(g, s)
            if s.kind in ("ssm_conv1d.weight", "ffn_up_exps.weight", "ffn_down_exps.weight") or \
                    (o.startswith("mtp_") and not o.startswith("mtp_layers.")):
                continue      # fused by the converter, or named in its own table (both mirrored in names.py)
            n = o
            if n.startswith("mtp_layers.0."):
                n = f"layers.{len(g.blocks) - 1}." + n[len("mtp_layers.0."):]
            else:
                m = re.fullmatch(r"layers\.(\d+)\.(.+)", n)
                if m:
                    n = f"layers.{next(b.index for b in g.blocks if int(m.group(1)) in b.sublayers)}.{m.group(2)}"
            if n.endswith((".read_logit", ".write_logit", ".retention_logit", ".A_log")):
                n += ".weight"
            elif n.endswith((".dt_bias", ".router_biases")):
                n += ".bias"
            self.assertEqual(tm.get_name(n, try_suffixes=(".weight", ".bias")), s.blk, o)
            checked += 1
        self.assertGreater(checked, 900)


class Tiny(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = pathlib.Path(cls.tmp.name)
        cls.rc = goldens.check(cls.d)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_check_passes(self):
        self.assertEqual(self.rc, 0)

    def test_deterministic_bytes(self):
        for fn in goldens.TINY_FILES:
            self.assertEqual(tiny.sha256(self.d / fn), MANIFEST["gguf_sha256"][fn], fn)

    def test_name_maps_hold_the_same_bytes(self):
        b, o = gguf.Reader(self.d / "tiny-mx.blk.gguf"), gguf.Reader(self.d / "tiny-mx.orig.gguf")
        g = ref.geometry_from_gguf(b)
        self.assertEqual(len(b.tensors), len(o.tensors))
        for name in o.tensors:
            bn = names.blk_from_orig(g, name)
            self.assertEqual(o.raw(name), b.raw(bn), name)
            self.assertEqual(o.tensors[name].shape, b.tensors[bn].shape)

    def test_layouts_share_values(self):
        f, x = gguf.Reader(self.d / "tiny-f32.blk.gguf"), gguf.Reader(self.d / "tiny-mx.blk.gguf")
        for n, t in x.tensors.items():
            a = gguf.decode("F32", f.raw(n), t.shape)
            self.assertTrue(np.array_equal(a, gguf.decode(t.type_name, x.raw(n), t.shape)), n)

    def test_geometry_round_trips_through_gguf(self):
        g = ref.geometry_from_gguf(gguf.Reader(self.d / "tiny-mx.blk.gguf"))
        self.assertEqual(g.params["hybrid_layer_pattern"], geometry.TINY_PARAMS["hybrid_layer_pattern"])
        self.assertEqual([(b.mixer, b.ffn, b.mtp) for b in g.blocks],
                         [(b.mixer, b.ffn, b.mtp) for b in geometry.tiny().blocks])

    def test_goldens_within_bars(self):
        for lay, bar in goldens.BARS.items():
            G = ncg.read(self.d / f"tiny-{lay}.ncg")
            self.assertLessEqual(goldens.rel(G["ref.logits"], G["llama.logits"]), bar)
            self.assertLessEqual(goldens.rel(G["ref.mtp.logits"], G["llama.mtp.logits"]), bar)
            for il in (2, 5):
                self.assertTrue(np.array_equal(G[f"llama.indexer_top_k-{il}"][10:], G[f"ref.idx_topk-{il}"][10:]))
                self.assertGreater(float(G[f"ref.idx_margin-{il}"].min()), 1e-4)
            # llama.cpp's own batch shapes agree: one ubatch, one token a ubatch, 7 a ubatch
            self.assertLessEqual(goldens.rel(G["llama.logits_ub1"], G["llama.logits"]), bar)
            self.assertLessEqual(goldens.rel(G["llama.logits_ub7"], G["llama.logits"]), bar)

    def test_decode_continues_the_prompt(self):
        """ref.py's state hand-over (conv + GDP state, K/V) equals one pass: the decode-step goldens."""
        m = ref.Model(self.d / "tiny-f32.blk.gguf")
        toks = MANIFEST["tokens"][:12]
        o = m.forward(toks)
        x = o["attn_norm-0"]
        a, b = {}, {}
        m.gdp(0, x[:8], a)
        m.gdp(0, x[8:], b, state=a["gdp_state-0"], conv=a["gdp_conv_state-0"])
        self.assertLess(goldens.rel(np.concatenate([a["mixer_out-0"], b["mixer_out-0"]]), o["mixer_out-0"]), 1e-6)
        self.assertLess(goldens.rel(b["gdp_state-0"], o["gdp_state-0"]), 1e-6)
        x2 = o["attn_norm-2"]
        a, b = {}, {}
        m.dsa(2, x2[:9], a)
        m.dsa(2, x2[9:], b, kv=(a["dsa_k-2"], a["dsa_v-2"], a["idx_k-2"]))
        self.assertLess(goldens.rel(np.concatenate([a["mixer_out-2"], b["mixer_out-2"]]), o["mixer_out-2"]), 1e-6)

    def test_slice_keeps_the_first_blocks(self):
        src = self.d / "tiny-mx.blk.gguf"
        out = goldens.slice_model([src], self.d / "slice.gguf", n_blocks=4, with_mtp=True)
        r = gguf.Reader(out)
        self.assertEqual(r.value("nemochonk.block_count"), 5)
        self.assertEqual(r.value("nemochonk.attention.head_count_kv"), [0, 0, 1, 0, 1])
        self.assertIn("blk.4.nextn.eh_proj.weight", r.tensors)
        self.assertNotIn("blk.5.attn_norm.weight", r.tensors)
        full, cut = ref.Model(src), ref.Model(out)
        toks = MANIFEST["tokens"][:16]
        a, b = full.forward(toks), cut.forward(toks)
        for il in range(4):
            self.assertTrue(np.array_equal(a[f"l_out-{il}"], b[f"l_out-{il}"]))

    @unittest.skipUnless((LLAMA / "build-cpu" / "bin" / "libllama.so").exists(), "no CPU llama.cpp in scratch/")
    def test_slice_run_end_to_end(self):
        """The real-slice harness on the tiny model: slice, llama.cpp, ref.py, every seam within the mx bar."""
        out = goldens.slice_model([self.d / "tiny-mx.blk.gguf"], self.d / "slice7.gguf", n_blocks=7, with_mtp=True)
        res = goldens.run(LLAMA, out, self.d / "slice7.ncg", n_tokens=24, with_ref=True)
        self.assertGreater(len(res), 20)
        self.assertLessEqual(max(res.values()), goldens.BARS["mx"], res)
        G = ncg.read(self.d / "slice7.ncg")
        self.assertIn("llama.mtp.logits", G)
        self.assertIn("ref.gdp_state-4", G)


if __name__ == "__main__":
    unittest.main()
