"""N0.1: the NemoChonk fixture writer, both name maps, the numpy reference against the committed llama.cpp
goldens, and the real-slice harness on the tiny model. F1 adds the Flash 52-block geometry's block-role
map (the tiny fixture at Mistral 5 Flash's geometry, the roles read back from the file). CPU only;
llama.cpp itself only where scratch/ has a build."""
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
        for g in (geometry.tiny(), geometry.nano(), geometry.flash()):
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


class Flash(unittest.TestCase):
    """F1 (ref/PLAN-nemochonk.md 7F row F1, 3F's block map): the 52-block Flash geometry. The fixture is
    the tiny model at the tiny dimensions carrying the real file's block map - the roles are read back from
    the written file, never assumed - plus Flash's two config values Nano's files do not carry (the
    ssm.decay_min -20 floor, the logit-space router bias). Synthetic only: no download, no real weights."""

    DSA = [3, 7, 11, 15, 19, 23, 27, 32, 36, 40, 44, 48]     # every DSA block also carries a MoE FFN
    DENSE = [0, 1, 50, 51]                                     # the dense FFN blocks (GDP mixers)
    NONE = [2, 6, 10, 14, 18, 22, 26, 31, 35, 39, 43, 47]      # the 12 FFN-less GDP blocks

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = pathlib.Path(cls.tmp.name)
        tiny.write(cls.d / "flash-mx.blk.gguf", layout="mx", names_map="blk", geo=geometry.flash())
        tiny.write(cls.d / "flash-mx.orig.gguf", layout="mx", names_map="orig", geo=geometry.flash())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_block_role_map(self):
        """The roles read from the written file: 52 trunk blocks + the MTP block, the plan's 3F map."""
        g = ref.geometry_from_gguf(gguf.Reader(self.d / "flash-mx.blk.gguf"))
        trunk = [b for b in g.blocks if not b.mtp]
        self.assertEqual((len(g.blocks), len(trunk)), (53, 52))
        self.assertTrue(g.blocks[-1].mtp)
        self.assertEqual((g.blocks[-1].mixer, g.blocks[-1].ffn), ("dsa", "moe"))
        # 3F's counts: 40 GDP + 12 DSA mixers, 36 MoE + 4 dense FFN sublayers, 12 GDP blocks without FFN
        self.assertEqual((sum(b.mixer == "gdp" for b in trunk), sum(b.mixer == "dsa" for b in trunk),
                          sum(b.ffn == "moe" for b in trunk), sum(b.ffn == "dense" for b in trunk),
                          sum(b.ffn == "none" for b in trunk)), (40, 12, 36, 4, 12))
        for i in self.DSA:
            self.assertEqual((trunk[i].mixer, trunk[i].ffn), ("dsa", "moe"), f"blk.{i}")
        for i in self.DENSE:
            self.assertEqual((trunk[i].mixer, trunk[i].ffn), ("gdp", "dense"), f"blk.{i}")
        for i in self.NONE:
            self.assertEqual((trunk[i].mixer, trunk[i].ffn), ("gdp", "none"), f"blk.{i}")
        rest = [i for i in range(52) if i not in self.DSA + self.DENSE + self.NONE]
        self.assertEqual(len(rest), 24)
        for i in rest:
            self.assertEqual((trunk[i].mixer, trunk[i].ffn), ("gdp", "moe"), f"blk.{i}")
        # the named slice of 7F / F-G0: blk.0 GDP+dense, blk.3 the first DSA+MoE, blk.6 GDP without FFN,
        # blk.48 a late DSA+MoE, blk.52 the MTP block
        self.assertEqual([(trunk[i].mixer, trunk[i].ffn) for i in (0, 3, 6, 48)],
                         [("gdp", "dense"), ("dsa", "moe"), ("gdp", "none"), ("dsa", "moe")])
        # 92 sublayers = the params.json hybrid_layer_pattern's length; the MTP block covers none
        self.assertEqual([s for b in trunk for s in b.sublayers], list(range(92)))
        self.assertEqual(g.blocks[-1].sublayers, ())
        # the file's block list is the geometry's own: the roles round-trip
        self.assertEqual([(b.mixer, b.ffn, b.mtp) for b in g.blocks],
                         [(b.mixer, b.ffn, b.mtp) for b in geometry.flash().blocks])

    def test_metadata_arrays(self):
        """The file's per-block arrays and Flash's two config values, as written and as read back."""
        r = gguf.Reader(self.d / "flash-mx.blk.gguf")
        self.assertEqual(r.value("nemochonk.block_count"), 53)
        self.assertEqual(r.value("nemochonk.nextn_predict_layers"), 1)
        kv = r.value("nemochonk.attention.head_count_kv")
        ff = r.value("nemochonk.feed_forward_length")
        fe = r.value("nemochonk.expert_feed_forward_length")
        self.assertEqual((len(kv), len(ff), len(fe)), (53, 53, 53))
        self.assertEqual([i for i, v in enumerate(kv) if v], self.DSA + [52])
        self.assertEqual([i for i, v in enumerate(ff) if v], self.DENSE)
        moe = sorted(self.DSA + [i for i in range(52)
                                 if i not in self.DSA + self.DENSE + self.NONE] + [52])
        self.assertEqual([i for i, v in enumerate(fe) if v], moe)
        self.assertEqual(len(moe), 37)
        self.assertEqual(r.value("nemochonk.ssm.decay_min"), -20.0)
        self.assertEqual(r.value("nemochonk.router_bias_space"), "logit")
        # the rebuilt geometry carries both: the readers read them from the file, not from a literal
        g = ref.geometry_from_gguf(r)
        self.assertEqual(g.params["gdp"]["decay"]["lower_bound"], -20.0)
        self.assertEqual(g.params["moe"]["router_bias_space"], "logit")

    def test_slice_keeps_the_first_blocks(self):
        """goldens.slice_model on the 52-block geometry: the first 7 blocks + the MTP block renumbered
        after them, the roles intact (the harness F-G0's real-file slice rides on)."""
        src = self.d / "flash-mx.blk.gguf"
        out = goldens.slice_model([src], self.d / "flash-slice.gguf", n_blocks=7, with_mtp=True)
        r = gguf.Reader(out)
        self.assertEqual(r.value("nemochonk.block_count"), 8)
        self.assertEqual(r.value("nemochonk.nextn_predict_layers"), 1)
        g = ref.geometry_from_gguf(r)
        self.assertEqual([(b.mixer, b.ffn, b.mtp) for b in g.blocks],
                         [("gdp", "dense", False), ("gdp", "dense", False), ("gdp", "none", False),
                          ("dsa", "moe", False), ("gdp", "moe", False), ("gdp", "moe", False),
                          ("gdp", "none", False), ("dsa", "moe", True)])
        self.assertIn("blk.7.nextn.eh_proj.weight", r.tensors)
        self.assertNotIn("blk.8.attn_norm.weight", r.tensors)

    def test_forward_runs_the_fixture(self):
        """The fixture is runnable: ref.py walks all 53 blocks (GDP under the -20 decay clamp, the DSA
        indexer, MoE under the logit-space bias, the dense FFNs, the MTP head) and the logits are finite."""
        m = ref.Model(self.d / "flash-mx.blk.gguf")
        toks = tiny.tokens(12)
        o = m.forward(toks)
        self.assertEqual(o["logits"].shape, (12, 256))
        self.assertTrue(np.isfinite(o["logits"]).all())
        mo = m.mtp(toks, o["result_norm"])
        self.assertTrue(np.isfinite(mo["logits"]).all())


class MixedExpertTypes(unittest.TestCase):
    """F2 (ref/PLAN-nemochonk.md 7F row F2): the published files' per-block expert types on the Flash
    fixture's geometry - ggml-org's Q2_K file (up MXFP4 + down Q2_K in every MoE block), the Xylolabs
    step-ups (IQ1_S with the first 4 MoE blocks one tier up at IQ2_XXS) and Q3_K_XL (Q3_K with the
    first 4 bumped to MXFP4). The non-MXFP4 expert tensors are written as gguf.fake_quant_bytes: type /
    shape / offset fixtures, not value fixtures (value parity for these formats is F5's, against ggml's
    own rows). The loader side - describe()'s per-block map, the sidecar's per-type offsets, the MTP
    topologies, the licence keys, the unresolved tensors - is test_loader.py's, through the CLI."""

    DSA = [3, 7, 11, 15, 19, 23, 27, 32, 36, 40, 44, 48]
    DENSE = [0, 1, 50, 51]
    NONE = [2, 6, 10, 14, 18, 22, 26, 31, 35, 39, 43, 47]
    # every DSA block also carries a MoE FFN: the trunk's MoE blocks are the 52 minus the 4 dense and
    # the 12 FFN-less, plus the MTP block (37)
    MOE = sorted((set(range(52)) - set(DENSE) - set(NONE)) | {52})
    STEP = [3, 4, 5, 7]          # the first 4 MoE blocks, the published step-ups' blocks

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = pathlib.Path(cls.tmp.name)
        tiny.write(cls.d / "flash-q2k.blk.gguf", layout="mx", names_map="blk", geo=geometry.flash(),
                   expert_types={i: ("MXFP4", "Q2_K") for i in cls.MOE})
        tiny.write(cls.d / "flash-stepup.blk.gguf", layout="mx", names_map="blk", geo=geometry.flash(),
                   expert_types={i: ("IQ2_XXS", "IQ2_XXS") if i in cls.STEP else ("IQ1_S", "IQ1_S")
                                 for i in cls.MOE})
        tiny.write(cls.d / "flash-q3kxl.blk.gguf", layout="mx", names_map="blk", geo=geometry.flash(),
                   expert_types={i: ("MXFP4", "MXFP4") if i in cls.STEP else ("Q3_K", "Q3_K")
                                 for i in cls.MOE})
        # the sidecar knob at the writer level: the metadata declares the MTP block, the tensors are out
        tiny.write(cls.d / "flash-sidecar-meta.blk.gguf", layout="mx", names_map="blk",
                   geo=geometry.flash(), drop_mtp=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_maps_round_trip_through_the_files(self):
        self.assertEqual(len(self.MOE), 37)   # the 36 trunk MoE blocks (every DSA one included) + MTP
        want = {
            "flash-q2k.blk.gguf": {i: ("MXFP4", "Q2_K") for i in self.MOE},
            "flash-stepup.blk.gguf": {i: ("IQ2_XXS", "IQ2_XXS") if i in self.STEP else ("IQ1_S", "IQ1_S")
                                      for i in self.MOE},
            "flash-q3kxl.blk.gguf": {i: ("MXFP4", "MXFP4") if i in self.STEP else ("Q3_K", "Q3_K")
                                     for i in self.MOE},
        }
        # the tiny geometry's expert half is 64 x 96 = 6144 elements; 16 experts a tensor
        per = {t: gguf.nbytes(t, (64, 96, 16)) for t in
               ("MXFP4", "Q2_K", "Q3_K", "IQ1_S", "IQ2_XXS")}
        self.assertEqual((per["MXFP4"], per["Q2_K"], per["Q3_K"], per["IQ1_S"], per["IQ2_XXS"]),
                         (52224, 32256, 42240, 19200, 25344))
        for fn, types in want.items():
            r = gguf.Reader(self.d / fn)
            for i in self.MOE:
                up, dn = r.tensors[f"blk.{i}.ffn_up_exps.weight"], r.tensors[f"blk.{i}.ffn_down_exps.weight"]
                self.assertEqual((up.type_name, dn.type_name), types[i], f"{fn} blk.{i}")
                self.assertEqual(up.nbytes, per[types[i][0]], f"{fn} blk.{i} up")
                self.assertEqual(dn.nbytes, per[types[i][1]], f"{fn} blk.{i} down")
            # the dense tensors keep the mx layout's types (the mixing is experts only)
            self.assertEqual(r.tensors["blk.0.attn_q.weight"].type_name, "BF16")
            self.assertEqual(r.tensors["blk.0.ffn_up.weight"].type_name, "BF16")
            self.assertEqual(r.tensors["blk.3.ffn_up_shexp.weight"].type_name, "BF16")
            self.assertEqual(r.tensors["blk.52.ffn_up_exps.weight"].type_name, types[52][0])

    def test_the_mixing_touches_experts_only(self):
        """Same seed, same geometry: every non-expert tensor is byte-identical across the three files
        (the mixed layout changes the expert tensors and nothing else)."""
        rs = [gguf.Reader(self.d / fn) for fn in
              ("flash-q2k.blk.gguf", "flash-stepup.blk.gguf", "flash-q3kxl.blk.gguf")]
        base = rs[0]
        for name, t in base.tensors.items():
            if name.endswith(("ffn_up_exps.weight", "ffn_down_exps.weight")):
                continue
            for r in rs[1:]:
                self.assertEqual(r.raw(name), base.raw(name), name)

    def test_drop_mtp_keeps_the_metadata(self):
        """The sidecar knob: nextn_predict_layers and the 53-entry arrays stay, the MTP block's tensors
        are out (the loader's sidecar topology rides on this file shape)."""
        r = gguf.Reader(self.d / "flash-sidecar-meta.blk.gguf")
        self.assertEqual(r.value("nemochonk.block_count"), 53)
        self.assertEqual(r.value("nemochonk.nextn_predict_layers"), 1)
        self.assertFalse(any(n.startswith("blk.52.") for n in r.tensors))
        self.assertEqual(len(r.tensors), 1375 - 27)   # the MTP block's 27 tensors are out


if __name__ == "__main__":
    unittest.main()
