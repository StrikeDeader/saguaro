"""GL0.1: the Muse Glimmer fixture tools - the tiny GGUFs round-trip through llama.cpp's loader, the goldens
reproduce bit-equal twice, ref.py holds the committed llama.cpp seams at every seam, and the slice keeps the
source's bytes (sha256 per tensor).  GL0.7 adds DRAFT-1: greedy draft-on = draft-off on the CPU reference - the
speculative loop commits exactly the tokens plain greedy decoding would, whatever the drafter proposes.
CPU only; the llama.cpp tests skip unless scratch/ has the build."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from glimmer import geometry, gguf, goldens, gld, ref, tiny  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
MANIFEST = json.loads((goldens.FIXTURES / "manifest.json").read_text())
EXE = goldens.llama_bin(goldens.LLAMA_BUILD)
HAVE_LLAMA = (goldens.LLAMA_BUILD / "bin" / "libllama.so").exists()


class Gguf(unittest.TestCase):
    def test_metadata_and_tensors_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            w = gguf.Writer()
            w.add("a.u", 7, "u32")
            w.add("a.arr", [True, False], "array:bool")
            w.add("a.i", [1, -2, 3], "array:i32")
            w.add("a.s", ["x", "yz"], "array:string")
            w.add("a.f", 0.5, "f32")
            w.add_tensor("t0", (128, 256), "F32", gguf.encode("F32", np.ones((256, 128), np.float32)))
            w.add_tensor("t1", (3,), "F32", lambda: np.arange(3, dtype="<f4").tobytes())
            p = w.write(pathlib.Path(d) / "x.gguf")
            r = gguf.Reader(p)
            self.assertEqual(r.meta["a.arr"], ("array:bool", [True, False]))
            self.assertEqual(r.value("a.i"), [1, -2, 3])
            self.assertEqual(r.value("a.s"), ["x", "yz"])
            # the GGUF shape is the reversal of the numpy (out, in) shape: dim 0 varies fastest
            self.assertEqual(r.tensors["t0"].shape, [128, 256])
            self.assertEqual(gguf.decode("F32", r.raw("t0"), [128, 256]).shape, (256, 128))
            self.assertEqual(gguf.decode("F32", r.raw("t1"), [3]).tolist(), [0.0, 1.0, 2.0])

    def test_decode_f32_and_i32(self):
        x = np.arange(8, dtype=np.float32) * 0.5
        self.assertEqual(gguf.decode("F32", gguf.encode("F32", x), [8]).tolist(), x.tolist())
        self.assertEqual(gguf.decode("I32", np.array([1, -2, 3], np.int32).astype("<i4").tobytes(), [3]).tolist(),
                         [1, -2, 3])


class Geometry(unittest.TestCase):
    def test_tiny_geometry(self):
        p = geometry.GLIMMER_PARAMS
        self.assertEqual((p["n_layer"], p["n_head"], p["n_head_kv"], p["head_dim"], p["n_embd"]), (4, 2, 1, 64, 128))
        self.assertEqual(p["swa_pattern"], [True, True, True, False])   # 3 local (RoPE + SWA) + 1 global (NoPE)
        self.assertEqual(p["rope_dim"], p["head_dim"])
        d = geometry.DFLASH_PARAMS
        self.assertEqual(d["target_layers"], [1, 2])
        self.assertEqual(d["n_embd"] % d["conv_group"], 0)
        self.assertLessEqual(d["selector_top_k"] * (d["selector_top_k"] + 1), d["n_embd"])


class Tiny(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = pathlib.Path(cls.tmp.name)
        tiny.write_glimmer(cls.d / "tiny-glimmer.gguf")
        tiny.write_dflash(cls.d / "tiny-dflash.gguf")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_deterministic_bytes(self):
        for fn, w in (("tiny-glimmer.gguf", tiny.write_glimmer), ("tiny-dflash.gguf", tiny.write_dflash)):
            w(self.d / ("again-" + fn))
            self.assertEqual(tiny.sha256(self.d / fn), MANIFEST["gguf_sha256"][fn], fn)
            self.assertEqual(tiny.sha256(self.d / ("again-" + fn)), MANIFEST["gguf_sha256"][fn], fn)

    def test_gguf_shapes_match_the_loaders(self):
        """create_tensor asks for (in, out) matmuls and (n,) norms: the GGUF shape is the numpy reversal."""
        r = gguf.Reader(self.d / "tiny-glimmer.gguf")
        p = geometry.GLIMMER_PARAMS
        qdim, kdim = p["n_head"] * p["head_dim"], p["n_head_kv"] * p["head_dim"]
        self.assertEqual(r.tensors["blk.0.attn_q.weight"].shape, [p["n_embd"], qdim])
        self.assertEqual(r.tensors["blk.0.attn_k.weight"].shape, [p["n_embd"], kdim])
        self.assertEqual(r.tensors["blk.0.attn_gate.weight"].shape, [p["n_embd"], qdim])
        self.assertEqual(r.tensors["blk.0.attn_output.weight"].shape, [qdim, p["n_embd"]])
        self.assertEqual(r.tensors["blk.0.ffn_gate.weight"].shape, [p["n_embd"], p["n_ff"]])
        self.assertEqual(r.tensors["blk.0.ffn_down.weight"].shape, [p["n_ff"], p["n_embd"]])
        self.assertEqual(r.tensors["token_embd.weight"].shape, [p["n_embd"], p["vocab_size"]])
        self.assertEqual(r.tensors["output.weight"].shape, [p["n_embd"], p["vocab_size"]])
        self.assertEqual(r.tensors["blk.0.attn_norm.weight"].shape, [p["n_embd"]])
        self.assertEqual(r.tensors["blk.0.attn_q_norm.weight"].shape, [p["head_dim"]])
        m = ref.Model(self.d / "tiny-glimmer.gguf")
        self.assertEqual(m.W["blk.0.attn_q.weight"].shape, (qdim, p["n_embd"]))   # numpy order (out, in)

    def test_ref_reads_the_hparams_back(self):
        m = ref.Model(self.d / "tiny-glimmer.gguf")
        p = geometry.GLIMMER_PARAMS
        self.assertEqual((m.p["dim"], m.p["n_layer"], m.p["heads"], m.p["kv_heads"], m.p["head_dim"], m.p["vocab"]),
                         (p["n_embd"], p["n_layer"], p["n_head"], p["n_head_kv"], p["head_dim"], p["vocab_size"]))
        self.assertEqual(m.p["pattern"], p["swa_pattern"])
        self.assertAlmostEqual(m.p["eps"], p["norm_eps"], delta=1e-12)
        self.assertAlmostEqual(m.p["post_eps"], p["post_norm_eps"], delta=1e-15)
        self.assertAlmostEqual(m.p["freq_base"], p["rope_freq_base"], delta=1e-6)
        self.assertAlmostEqual(m.p["freq_base_swa"], p["rope_freq_base"], delta=1e-6)
        self.assertAlmostEqual(m.p["window"], p["sliding_window"], delta=0)
        self.assertAlmostEqual(m.p["softcap"], p["softcap"], delta=1e-6)
        self.assertAlmostEqual(m.p["logit_scale"], p["logit_scale"], delta=1e-7)

    def test_dflash_gguf(self):
        r = gguf.Reader(self.d / "tiny-dflash.gguf")
        p = geometry.DFLASH_PARAMS
        E, groups = p["n_embd"], p["n_embd"] // p["conv_group"]
        self.assertEqual(r.value("dflash.target_layers"), p["target_layers"])
        self.assertEqual(r.value("dflash.block_size"), p["block_size"])
        self.assertEqual(r.value("dflash.conv_kernel_size"), p["conv_kernel"])
        self.assertEqual(r.value("dflash.conv_group_size"), p["conv_group"])
        self.assertEqual(r.value("dflash.selector_rank"), p["selector_rank"])
        self.assertEqual(r.value("dflash.selector_top_k"), p["selector_top_k"])
        self.assertEqual(r.tensors["fc.weight"].shape, [len(p["target_layers"]) * E, E])
        # the conv base: numpy (2, kernel, E) = [side][tap][channel], the GGUF shape its reversal
        self.assertEqual(r.tensors["blk.0.attn_conv_base"].shape, [E, p["conv_kernel"], 2])
        self.assertEqual(r.tensors["blk.1.ffn_conv_proj.weight"].shape, [E, 2 * p["conv_kernel"] * groups])
        self.assertEqual(r.tensors["selector_hidden.weight"].shape, [E, p["selector_rank"]])
        self.assertEqual(r.tensors["selector_predecessor.weight"].shape, [p["selector_rank"], p["vocab_size"]])

    def test_slice_keeps_the_first_blocks(self):
        out = goldens.slice_model([self.d / "tiny-glimmer.gguf"], self.d / "slice.gguf", n_blocks=2)
        src, cut = gguf.Reader(self.d / "tiny-glimmer.gguf"), gguf.Reader(out)
        self.assertEqual(cut.value("muse-glimmer.block_count"), 2)
        self.assertEqual(cut.value("muse-glimmer.attention.sliding_window_pattern"), [True, True])
        self.assertIn("token_embd.weight", cut.tensors)
        self.assertIn("output.weight", cut.tensors)
        self.assertIn("output_norm.weight", cut.tensors)
        self.assertNotIn("blk.2.attn_norm.weight", cut.tensors)
        self.assertEqual(len(cut.tensors), len(src.tensors) - 2 * 14)
        # every kept tensor is the source's bytes: sha256 per tensor
        for name in cut.tensors:
            self.assertEqual(hashlib.sha256(cut.raw(name)).hexdigest(), hashlib.sha256(src.raw(name)).hexdigest(),
                             name)
        # and the slice computes the same first two layers as the full model
        toks = MANIFEST["tokens"][:16]
        a = ref.Model(self.d / "tiny-glimmer.gguf").forward(toks)
        b = ref.Model(out).forward(toks)
        for il in range(2):
            self.assertTrue(np.array_equal(a[f"l_out-{il}"], b[f"l_out-{il}"]), il)

    @unittest.skipUnless(HAVE_LLAMA, "no CPU llama.cpp in scratch/")
    def test_tiny_gguf_round_trips_through_llama_cpp(self):
        """Both tiny GGUFs load in llama.cpp (the drafter's context builds against the trunk) and the trunk
        decodes - the loader path the goldens pin."""
        goldens.check_dflash(EXE, self.d / "tiny-glimmer.gguf", self.d / "tiny-dflash.gguf")
        raw = goldens.run_llama(EXE, self.d / "tiny-glimmer.gguf", MANIFEST["tokens"][:8], self.d / "rt.gld")
        L = goldens.canon_llama(raw)
        self.assertIn("logits", L)
        self.assertEqual(L["logits"].shape, (8, geometry.GLIMMER_PARAMS["vocab_size"]))
        self.assertTrue(np.all(np.isfinite(L["logits"])))

    @unittest.skipUnless(HAVE_LLAMA, "no CPU llama.cpp in scratch/")
    def test_goldens_reproduce_bit_equal(self):
        """The plan's reproducibility: two runs of llama.cpp on the tiny trunk agree bit for bit, and the
        committed golden is one of those runs."""
        toks = MANIFEST["tokens"]
        a = goldens.run_llama(EXE, self.d / "tiny-glimmer.gguf", toks, self.d / "rep1.gld")
        b = goldens.run_llama(EXE, self.d / "tiny-glimmer.gguf", toks, self.d / "rep2.gld")
        self.assertEqual(set(a), set(b))
        for k in a:
            self.assertTrue(np.array_equal(a[k], b[k]), k)
        G = gld.read(goldens.FIXTURES / MANIFEST["golden"])
        self.assertEqual([int(t) for t in G["tokens"]], toks)
        for k, v in goldens.canon_llama(a).items():
            self.assertTrue(np.array_equal(G["llama." + k], v), k)


class Goldens(unittest.TestCase):
    def test_goldens_within_bars(self):
        G = gld.read(goldens.FIXTURES / MANIFEST["golden"])
        toks = [int(t) for t in G["tokens"]]
        L = {k[6:]: v for k, v in G.items() if k.startswith("llama.")}
        with tempfile.TemporaryDirectory() as d:
            m = ref.Model(tiny.write_glimmer(pathlib.Path(d) / "tiny-glimmer.gguf"))
        R = m.forward(toks)
        res = goldens.compare(L, R, m.p["pattern"])
        self.assertEqual(len(res), 68)   # 14 seams x 4 layers + 6 RoPE (local only) + 6 global/head
        bad = {k: v for k, v in res.items() if v > goldens.BARS["f32"]}
        self.assertEqual(bad, {})
        self.assertLessEqual(max(res.values()), goldens.BARS["f32"])

    def test_head_chain_is_self_consistent(self):
        """result_output = cap * tanh(logits_scaled / cap) and the API's logits == the graph's result_output."""
        G = gld.read(goldens.FIXTURES / MANIFEST["golden"])
        with tempfile.TemporaryDirectory() as d:
            m = ref.Model(tiny.write_glimmer(pathlib.Path(d) / "tiny-glimmer.gguf"))
        cap = np.float32(m.p["softcap"])
        scaled = G["llama.logits_scaled"]
        want = (np.tanh(scaled.astype(np.float64) / cap) * cap).astype(np.float32)
        self.assertLessEqual(goldens.rel(want, G["llama.result_output"]), 1e-6)
        self.assertTrue(np.array_equal(G["llama.logits"], G["llama.result_output"]))
        # logits_head is the raw head output: logits_scaled == logits_head * logit_scale
        ls = goldens.rel(G["llama.logits_head"] * np.float32(m.p["logit_scale"]), G["llama.logits_scaled"])
        self.assertLessEqual(ls, 1e-6)


class DflashGreedy(unittest.TestCase):
    """DRAFT-1 (PLAN-glimmer's GR4 mitigation): greedy draft-on = draft-off on the CPU reference.  The
    speculative loop over ref.py's trunk + drafter - the drafter proposes a block from the committed
    prefix's taps, the trunk verifies it at every block position (its argmax over the verifying
    forward's logits), the accepted prefix is the drafter's proposals the target agrees with and the
    first mismatch commits the target's own token - commits exactly the tokens plain greedy decoding
    commits, whatever the drafter proposes."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = pathlib.Path(cls.tmp.name)
        tiny.write_glimmer(cls.d / "tiny-glimmer.gguf")
        tiny.write_dflash(cls.d / "tiny-dflash.gguf")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_draft_on_equals_draft_off(self):
        p = geometry.DFLASH_PARAMS
        vocab = geometry.GLIMMER_PARAMS["vocab_size"]
        trunk = ref.Model(self.d / "tiny-glimmer.gguf")
        draf = ref.DFlashModel(self.d / "tiny-dflash.gguf", self.d / "tiny-glimmer.gguf")
        prompt = MANIFEST["tokens"][:8]
        n, mask = 40, MANIFEST["dflash_mask"]

        # draft-off: plain greedy, one token per trunk forward
        off = list(prompt)
        while len(off) < n:
            off.append(int(np.argmax(trunk.forward(off)["result_output"][-1])))

        # draft-on: the drafter proposes from the committed prefix's taps (the trunk's residual stream
        # entering each target layer), the verifying forward covers the prefix + the block, and the
        # position len(on) - 1 + k's logits predict the block's k-th token
        on, accepted, rounds = list(prompt), 0, 0
        while len(on) < n:
            r = trunk.forward(on)
            taps = goldens.taps_from(r, p["target_layers"])
            rd = draf.forward(on, taps, on[-1], mask)
            props = [int(t) for t in rd["proposals"]]
            self.assertTrue(all(0 <= t < vocab for t in props), "the drafter proposed out of range")
            rv = trunk.forward(on + props)
            k = 0
            while k < len(props) and int(np.argmax(rv["result_output"][len(on) - 1 + k])) == props[k]:
                k += 1
            accepted += k
            rounds += 1
            emit = props[:k]
            if k < len(props):
                emit.append(int(np.argmax(rv["result_output"][len(on) - 1 + k])))
            on.extend(emit)

        self.assertEqual(len(off), n)
        self.assertGreaterEqual(len(on), n)
        self.assertEqual(on[:n], off)
        # 32 generated tokens at <= 15 a round: the drafter was consulted repeatedly, and whatever it
        # proposed, the committed sequence is plain greedy's
        self.assertGreaterEqual(rounds, 2)


if __name__ == "__main__":
    unittest.main()