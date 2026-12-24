"""GL0.2: the glimmer_describe CLI end to end - synthetic real-geometry headers (52-layer trunk + 5-layer
drafter at the plan's section 3 numbers), every published type mapped or refused with one line naming tensor
and type (D-054), the Q4_K + Q6_K mix, the mmproj locate/size-check and the refusals. CPU only; the CLI
binary path comes in as --describe-bin (ctest passes it; run alone, the CLI tests skip)."""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from glimmer import gguf  # noqa: E402

DESCRIBE_BIN = None

E, V, F = 6656, 202048, 19968
QDIM, KDIM = 32 * 128, 2 * 128
F32_ID, BF16_ID, Q4_K_ID, Q6_K_ID = 0, 30, 12, 14

# the plan's published types: Meta Q4_K, ggml-org Q4_K_M (Q4_K + Q6_K) / Q8_0 / BF16, the unsloth UD
# mixes (IQ2_XXS .. Q6_K_XL) and the F32 the fixtures use - all named in the tree's table with a block
# geometry
MAPPED = [("F32", F32_ID), ("F16", 1), ("Q8_0", 8), ("Q2_K", 10), ("Q3_K", 11), ("Q4_K", Q4_K_ID),
          ("Q5_K", 13), ("Q6_K", Q6_K_ID), ("IQ2_XXS", 16), ("IQ2_XS", 17), ("IQ3_XXS", 18), ("IQ4_NL", 20),
          ("IQ3_S", 21), ("IQ2_S", 22), ("IQ4_XS", 23), ("BF16", BF16_ID)]
# types we cannot run (D-054: one line each, never an abort): IQ1_S sits below the UD range the plan names,
# Q8_K is not published for this family; IQ1_M (id 29, a block geometry but no name in the tree's table)
# and an unknown id report as "?". The entry is the type name the line reports.
UNMAPPED = [("IQ1_S", 19), ("Q8_K", 15), ("?", 29), ("?", 99)]


def run_cli(args):
    if DESCRIBE_BIN is None:
        raise unittest.SkipTest("glimmer_describe not passed in (--describe-bin)")
    return subprocess.run([DESCRIBE_BIN] + args, capture_output=True, text=True)


def describe(path, extra=()):
    r = run_cli(["--describe", str(path), *extra])
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


# ---- a header-only GGUF v3: the metadata KV + the tensor directory, every tensor's data offset 0 and one
# 64-byte data section (the loader maps names/shapes/types and sizes by the block table; neither it nor the
# maya reader reads tensor data at parse)
_META = {"u8": 0, "i8": 1, "u16": 2, "i16": 3, "u32": 4, "i32": 5, "f32": 6, "bool": 7, "string": 8,
         "array": 9, "u64": 10, "i64": 11, "f64": 12}
_FMT = {"u8": "B", "i8": "b", "u16": "H", "i16": "h", "u32": "I", "i32": "i", "f32": "f", "bool": "B",
        "u64": "Q", "i64": "q", "f64": "d"}


def _scalar(tn, v):
    if tn == "string":
        b = v.encode("utf-8")
        return struct.pack("<Q", len(b)) + b
    if tn == "bool":
        return struct.pack("<B", 1 if v else 0)
    return struct.pack("<" + _FMT[tn], v)


def _kv(k, tn, v):
    out = _scalar("string", k)
    if tn.startswith("array:"):
        en = tn.split(":", 1)[1]
        out += struct.pack("<IIQ", _META["array"], _META[en], len(v))
        out += b"".join(_scalar(en, x) for x in v)
        return out
    return out + struct.pack("<I", _META[tn]) + _scalar(tn, v)


def write_synth_gguf(path, meta, tensors, align=32):
    """meta: (key, value, type_name) triples as tools/glimmer/geometry.py writes them; tensors: (name,
    GGUF-order shape, type id)."""
    head = bytearray(struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(meta)))
    for k, v, tn in meta:
        head += _kv(k, tn, v)
    for name, shape, tid in tensors:
        head += _scalar("string", name)
        head += struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape)
        head += struct.pack("<IQ", tid, 0)
    head += b"\0" * ((-len(head)) % align)
    pathlib.Path(path).write_bytes(bytes(head) + b"\0" * 64)


def real_glimmer_meta(arch="muse-glimmer"):
    a = "muse-glimmer"
    pattern = [i % 4 != 3 for i in range(52)]   # [local, local, local, global] x 13
    return [("general.architecture", arch, "string"),
            ("general.name", "Muse Glimmer 1.5 30B (synthetic)", "string"),
            (f"{a}.vocab_size", V, "u32"),
            (f"{a}.context_length", 1048576, "u32"),
            (f"{a}.embedding_length", E, "u32"),
            (f"{a}.block_count", 52, "u32"),
            (f"{a}.feed_forward_length", F, "u32"),
            (f"{a}.attention.head_count", 32, "u32"),
            (f"{a}.attention.head_count_kv", 2, "u32"),
            (f"{a}.attention.key_length", 128, "u32"),
            (f"{a}.attention.value_length", 128, "u32"),
            (f"{a}.attention.layer_norm_rms_epsilon", 1e-5, "f32"),
            (f"{a}.rope.freq_base", 500000.0, "f32"),
            (f"{a}.rope.freq_base_swa", 500000.0, "f32"),
            (f"{a}.rope.dimension_count", 128, "u32"),
            (f"{a}.attention.sliding_window", 2048, "u32"),
            (f"{a}.attention.sliding_window_pattern", pattern, "array:bool"),
            (f"{a}.final_logit_softcapping", 20.0, "f32"),
            (f"{a}.logit_scale", 0.1961161345243454, "f32")]


def real_dflash_meta(target_layers=(2, 14, 26, 38, 50), arch="dflash"):
    a = "dflash"
    return [("general.architecture", arch, "string"),
            ("general.name", "Muse Glimmer 1.5 DFlash2 (synthetic)", "string"),
            (f"{a}.vocab_size", V, "u32"),
            (f"{a}.context_length", 1048576, "u32"),
            (f"{a}.embedding_length", E, "u32"),
            (f"{a}.block_count", 5, "u32"),
            (f"{a}.feed_forward_length", F, "u32"),
            (f"{a}.attention.head_count", 32, "u32"),
            (f"{a}.attention.head_count_kv", 8, "u32"),
            (f"{a}.attention.key_length", 128, "u32"),
            (f"{a}.attention.layer_norm_rms_epsilon", 1e-5, "f32"),
            (f"{a}.rope.freq_base", 500000.0, "f32"),
            (f"{a}.attention.sliding_window", 2048, "u32"),
            (f"{a}.attention.causal", False, "bool"),
            (f"{a}.block_size", 16, "u32"),
            (f"{a}.conv_kernel_size", 2, "u32"),
            (f"{a}.conv_group_size", 16, "u32"),
            (f"{a}.selector_rank", 256, "u32"),
            (f"{a}.selector_top_k", 16, "u32"),
            (f"{a}.target_layers", list(target_layers), "array:i32"),
            (f"{a}.attention.sliding_window_pattern", [True] * 5, "array:bool")]


def real_glimmer_tensors(type_of=lambda name: Q4_K_ID, drop=(), wrong_shape=None, extra=None):
    """The 731-tensor directory: the norms F32 as in every real file, every matmul at type_of(name)."""
    t = [("token_embd.weight", [E, V], type_of("token_embd.weight")),
         ("output_norm.weight", [E], F32_ID),
         ("output.weight", [E, V], type_of("output.weight"))]
    for i in range(52):
        b = f"blk.{i}."
        t += [(b + "attn_norm.weight", [E], F32_ID),
              (b + "post_attention_norm.weight", [E], F32_ID),
              (b + "attn_q.weight", [E, QDIM], type_of(b + "attn_q.weight")),
              (b + "attn_k.weight", [E, KDIM], type_of(b + "attn_k.weight")),
              (b + "attn_v.weight", [E, KDIM], type_of(b + "attn_v.weight")),
              (b + "attn_gate.weight", [E, QDIM], type_of(b + "attn_gate.weight")),
              (b + "attn_output.weight", [QDIM, E], type_of(b + "attn_output.weight")),
              (b + "attn_q_norm.weight", [128], F32_ID),
              (b + "attn_k_norm.weight", [128], F32_ID),
              (b + "ffn_norm.weight", [E], F32_ID),
              (b + "post_ffw_norm.weight", [E], F32_ID),
              (b + "ffn_gate.weight", [E, F], type_of(b + "ffn_gate.weight")),
              (b + "ffn_up.weight", [E, F], type_of(b + "ffn_up.weight")),
              (b + "ffn_down.weight", [F, E], type_of(b + "ffn_down.weight"))]
    if wrong_shape:
        t = [(n, [E, F - 1] if n == wrong_shape else s, ty) for n, s, ty in t]
    if drop:
        t = [x for x in t if x[0] not in drop]
    if extra:
        t += extra
    return t


def real_dflash_tensors(trunk_type=Q4_K_ID):
    """The 81-tensor directory: the trunk Q4_K, the conv + selector BF16, the norms F32 - the published
    drafter's mix."""
    conv_in = 2 * 2 * (E // 16)   # 1664
    dkdim = 8 * 128               # the drafter's 8 K/V heads of 128
    t = [("fc.weight", [5 * E, E], trunk_type),
         ("enc.output_norm.weight", [E], F32_ID),
         ("output_norm.weight", [E], F32_ID)]
    for i in range(5):
        b = f"blk.{i}."
        t += [(b + "attn_norm.weight", [E], F32_ID),
              (b + "attn_q.weight", [E, QDIM], trunk_type),
              (b + "attn_k.weight", [E, dkdim], trunk_type),
              (b + "attn_v.weight", [E, dkdim], trunk_type),
              (b + "attn_output.weight", [QDIM, E], trunk_type),
              (b + "attn_q_norm.weight", [128], F32_ID),
              (b + "attn_k_norm.weight", [128], F32_ID),
              (b + "ffn_norm.weight", [E], F32_ID),
              (b + "ffn_gate.weight", [E, F], trunk_type),
              (b + "ffn_up.weight", [E, F], trunk_type),
              (b + "ffn_down.weight", [F, E], trunk_type),
              (b + "attn_conv_base", [E, 2, 2], BF16_ID),
              (b + "attn_conv_proj.weight", [E, conv_in], BF16_ID),
              (b + "ffn_conv_base", [E, 2, 2], BF16_ID),
              (b + "ffn_conv_proj.weight", [E, conv_in], BF16_ID)]
    t += [("selector_hidden.weight", [E, 256], BF16_ID),
          ("selector_predecessor.weight", [256, V], BF16_ID),
          ("selector_successor.weight", [256, V], BF16_ID)]
    return t


def write_pack(d, name="glimmer-synth", type_of=lambda name: Q4_K_ID, **kw):
    model = d / f"{name}.gguf"
    write_synth_gguf(model, real_glimmer_meta(), real_glimmer_tensors(type_of, **kw))
    return model


class RealGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = pathlib.Path(cls.tmp.name)
        cls.model = write_pack(cls.d)
        write_synth_gguf(cls.d / "dflash-synth.gguf", real_dflash_meta(), real_dflash_tensors())
        w = gguf.Writer()
        w.add("general.architecture", "clip", "string")
        w.add_tensor("blk.0.weight", [256], "F32", gguf.encode("F32", np.ones((256,), "f4")))
        w.write(cls.d / "mmproj-synth.gguf")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_plan_section_3_table(self):
        s = describe(self.model)   # the drafter and the mmproj located beside the model by name
        self.assertEqual(s["family"], "glimmer")
        self.assertEqual(s["architecture"], "muse-glimmer")
        b = s["bytes"]
        self.assertEqual(b["per_layer"], 272311296)            # 272.3 MB a layer
        self.assertEqual(b["head"], 756467712)                 # 756 MB
        self.assertEqual(b["embedding"], 756467712)
        self.assertEqual(b["output_norm"], 26624)
        self.assertEqual(b["on_card"], 14916655104)            # 13.89 GiB
        self.assertAlmostEqual(b["on_card_gib"], 13.89, delta=0.005)
        self.assertEqual(b["file_total"], 15673149440)
        self.assertEqual(b["drafter_total"], 1870369792)       # 1.87 GB (1.74 GiB)
        m = s["must"]
        self.assertEqual((m["layers"], m["bytes_per_layer"], m["head"], m["total"]),
                         (52, 272311296, 756467712, 14916655104))
        self.assertEqual(m["embedding"], "host RAM")
        st = s["state"]
        kg = st["kv_global"]
        self.assertEqual((kg["layers"], kg["default"]), (13, "int4"))
        self.assertEqual(kg["bytes_per_token"], {"int4": 4160, "int8": 6760, "fp16": 13312})
        self.assertEqual(kg["bytes_per_cell"], {"int4": 4160, "int8": 6760})
        kl = st["kv_local"]
        self.assertEqual((kl["layers"], kl["bytes_per_token"], kl["fixed_bytes"], kl["ring_positions"],
                          kl["window"]), (39, 39936, 82427904, 2064, 2048))
        dk = st["drafter_kv"]
        self.assertEqual((dk["layers"], dk["bytes_per_token"], dk["fixed_bytes"]), (5, 20480, 41943040))
        dt = st["drafter_taps"]
        self.assertEqual((dt["positions"], dt["hidden"], dt["bytes_per_pending_position"]), (5, 6656, 66560))
        mod = s["model"]
        self.assertEqual((mod["vocab"], mod["context"], mod["layers"], mod["local"], mod["global"]),
                         (202048, 1048576, 52, 39, 13))
        self.assertEqual(mod["global_layers"], [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51])
        self.assertEqual((mod["embd"], mod["ffn"], mod["heads"], mod["kv_heads"], mod["head_dim"],
                          mod["window"]), (6656, 19968, 32, 2, 128, 2048))
        self.assertAlmostEqual(mod["logit_scale"], 0.1961161345243454, delta=1e-6)
        self.assertAlmostEqual(mod["softcap"], 20.0, delta=1e-9)
        self.assertAlmostEqual(mod["norm_eps"], 1e-5, delta=1e-11)
        self.assertAlmostEqual(mod["post_eps"], 1e-8, delta=1e-15)
        dr = s["drafter"]
        self.assertEqual((dr["layers"], dr["heads"], dr["kv_heads"], dr["head_dim"], dr["block_size"],
                          dr["window"], dr["causal"], dr["conv_kernel"], dr["conv_group"], dr["selector_rank"],
                          dr["selector_top_k"]), (5, 32, 8, 128, 16, 2048, False, 2, 16, 256, 16))
        self.assertEqual(dr["target_layers"], [2, 14, 26, 38, 50])
        caps = s["caps"]
        for k in ("read_beside", "keep_read", "layer_pause", "images", "video", "kv_host_tier"):
            self.assertTrue(caps[k], k)
        self.assertEqual(caps["parallel"], ["tp", "layer_split", "cpu_slice"])
        self.assertEqual(caps["drafts"], ["dflash"])
        self.assertEqual(caps["turbo"], {})
        vis = s["vision"]
        self.assertTrue(vis["stream_weights"] and vis["encode_cpu"])
        self.assertEqual(vis["activation_peak_tokens"], 4096)
        self.assertEqual((s["det"], s["answer_reserve"], s["reasoning_default"]), ("E1", 32768, "xhigh"))
        f = s["files"]
        self.assertTrue(f["drafter"].endswith("dflash-synth.gguf"))
        self.assertTrue(f["mmproj"].endswith("mmproj-synth.gguf"))
        self.assertEqual(f["mmproj_bytes"], os.path.getsize(f["mmproj"]))
        self.assertEqual(s["quant"]["model"]["dominant"], "Q4_K")
        self.assertEqual(s["quant"]["drafter"]["dominant"], "Q4_K")
        self.assertIn("BF16", s["quant"]["drafter"]["types"])

    def test_summary_mode(self):
        r = run_cli([str(self.model)])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("52 layers", r.stdout)
        self.assertIn("Q4_K", r.stdout)
        self.assertIn("13.89 GiB", r.stdout)


class PublishedTypes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = pathlib.Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_every_published_type_maps(self):
        for name, tid in MAPPED:
            with self.subTest(type=name):
                p = write_pack(self.d, name=f"t-{name}", type_of=lambda n, tid=tid: tid)
                s = describe(p)
                self.assertEqual(s["quant"]["model"]["dominant"], name)
                b = s["bytes"]
                self.assertEqual(b["on_card"], s["must"]["total"])
                self.assertEqual(b["file_total"], b["on_card"] + b["embedding"] + b["output_norm"])

    def test_types_we_cannot_run_name_tensor_and_type(self):
        n_matmuls = 731 - 313   # the 313 norms stay F32; every matmul carries the type
        for name, tid in UNMAPPED:
            with self.subTest(type=name):
                p = write_pack(self.d, name=f"bad-{tid}", type_of=lambda n, tid=tid: tid)
                r = run_cli(["--describe", str(p)])
                self.assertNotEqual(r.returncode, 0)
                lines = r.stderr.strip().splitlines()
                self.assertEqual(len(lines), n_matmuls, f"{name}: {len(lines)} error lines")
                for ln in lines:
                    self.assertIn("tensor ", ln)
                    self.assertIn("is not a type we run", ln)
                    self.assertIn(f"type {name}", ln)
                    self.assertIn(f"ggml id {tid}", ln)

    def test_q4_k_m_mix(self):
        # ggml-org's Q4_K_M shape: the Q4_K trunk with the sensitive tensors at Q6_K
        def mix(name):
            if name.endswith("attn_v.weight") or name.endswith("ffn_down.weight"):
                return Q6_K_ID
            return Q4_K_ID
        p = write_pack(self.d, name="q4-k-m", type_of=mix)
        s = describe(p)
        self.assertEqual(s["quant"]["model"]["dominant"], "Q4_K")
        self.assertIn("Q6_K", s["quant"]["model"]["types"])
        self.assertEqual(s["quant"]["model"]["mix"], "Q4_K+Q6_K+F32")


class Refusals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = pathlib.Path(cls.tmp.name)
        cls.model = write_pack(cls.d)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _run(self, path, extra=()):
        return run_cli(["--describe", str(path), *extra])

    def test_missing_tensor(self):
        p = write_pack(self.d, name="missing", drop={"blk.3.attn_q.weight"})
        r = self._run(p)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("missing tensor blk.3.attn_q.weight", r.stderr)

    def test_wrong_shape(self):
        p = write_pack(self.d, name="shape", wrong_shape="blk.0.ffn_gate.weight")
        r = self._run(p)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("tensor blk.0.ffn_gate.weight: shape", r.stderr)

    def test_unexpected_tensor(self):
        p = write_pack(self.d, name="extra", extra=[("blk.99.extra.weight", [8], F32_ID)])
        r = self._run(p)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("unexpected tensor blk.99.extra.weight", r.stderr)

    def test_wrong_architecture(self):
        p = self.d / "wrong-arch.gguf"
        write_synth_gguf(p, real_glimmer_meta(arch="qwen4exp"), real_glimmer_tensors())
        r = self._run(p)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("requires 'muse-glimmer'", r.stderr)

    def test_drafter_architecture(self):
        r = self._run(self.model, ("--drafter", str(self.model)))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("requires 'dflash'", r.stderr)

    def test_tap_past_the_trunk(self):
        p = self.d / "dflash-taps.gguf"
        write_synth_gguf(p, real_dflash_meta(target_layers=(2, 14, 26, 38, 99)), real_dflash_tensors())
        r = run_cli(["--describe", str(self.model), "--drafter", str(p)])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("past the trunk's 52 layers", r.stderr)

    def test_bad_mmproj(self):
        d2 = self.d / "badmm"
        d2.mkdir()
        write_pack(d2, name="glimmer-synth")
        (d2 / "mmproj-z.gguf").write_bytes(b"NOTAGGUFXXXX")
        r = run_cli(["--describe", str(d2 / "glimmer-synth.gguf")])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not a GGUF", r.stderr)

    def test_drafter_without_the_vocab_key(self):
        # the published drafter's header carries no dflash.vocab_size (ref/real-headers-1219.txt): the
        # loader derives the vocab from the selector tensors and the numbers are the key's numbers
        meta = [x for x in real_dflash_meta() if x[0] != "dflash.vocab_size"]
        p = self.d / "dflash-novocab.gguf"
        write_synth_gguf(p, meta, real_dflash_tensors())
        s = describe(self.model, ("--drafter", str(p)))
        self.assertEqual(s["bytes"]["drafter_total"], 1870369792)
        self.assertEqual(s["drafter"]["target_layers"], [2, 14, 26, 38, 50])
        self.assertEqual(s["state"]["drafter_kv"]["bytes_per_token"], 20480)
        self.assertEqual(s["state"]["drafter_taps"]["bytes_per_pending_position"], 66560)

    def test_drafter_vocab_neither_key_nor_selector(self):
        meta = [x for x in real_dflash_meta() if x[0] != "dflash.vocab_size"]
        tensors = [x for x in real_dflash_tensors() if not x[0].startswith("selector_")]
        p = self.d / "dflash-noselector.gguf"
        write_synth_gguf(p, meta, tensors)
        r = self._run(self.model, ("--drafter", str(p)))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("dflash.vocab_size", r.stderr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--describe-bin", default=None)
    args, rest = ap.parse_known_args()
    DESCRIBE_BIN = args.describe_bin
    if DESCRIBE_BIN is None:
        print("glimmer: no --describe-bin; the CLI tests skip")
    else:
        sys.argv = [a for a in sys.argv if a not in ("--describe-bin", DESCRIBE_BIN)]
    unittest.main()