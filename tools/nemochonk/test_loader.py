"""N0.2: the nemochonk_describe CLI end to end - the tiny fixtures through both name maps, the nano
geometry at the plan's section 3/6 numbers for every published layout, the params.json overlay (the
review's N2: the two constants the GGUF does not carry), and the refusals. F2 (ref/PLAN-nemochonk.md
7F row F2) adds the Flash fixtures' loader side: the per-block expert type maps (the Q2_K pair, the
Xylolabs step-ups, Q3_K_XL) through describe()'s experts.blocks and the sidecar index's per-type
offsets, the 3 MTP topologies, the licence keys' presence and absence, and magnitudedev-style small
output.weight recorded unresolved (NR12 / D-041, QF4 open). CPU only; the CLI binary path comes in as
--describe-bin (ctest passes it; run alone, the CLI tests skip)."""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from nemochonk import geometry, gguf, tiny  # noqa: E402

DESCRIBE_BIN = None


def run_cli(args):
    if DESCRIBE_BIN is None:
        raise unittest.SkipTest("nemochonk_describe not passed in (--describe-bin)")
    return subprocess.run([DESCRIBE_BIN] + args, capture_output=True, text=True)


def describe(path, extra=()):
    r = run_cli(["--describe", str(path), *extra])
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def write_nano_metadata_gguf(path, arch="nemochonk"):
    """A metadata-only GGUF at the nano geometry (no tensors: the sizes come from the metadata)."""
    geo = geometry.nano()
    w = gguf.Writer()
    for k, v, t in geometry.gguf_metadata(geo, "NemoChonk nano (test)"):
        if k == "general.architecture":
            v = arch
        w.add(k, v, t)
    return w.write(path)


class Fixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = pathlib.Path(cls.tmp.name)
        tiny.write(cls.d / "tiny-mx.blk.gguf", layout="mx", names_map="blk")
        tiny.write(cls.d / "tiny-mx.orig.gguf", layout="mx", names_map="orig")
        write_nano_metadata_gguf(cls.d / "nano-meta.gguf")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_tiny_blk(self):
        s = describe(self.d / "tiny-mx.blk.gguf")
        self.assertEqual(s["family"], "nemochonk")
        self.assertEqual(s["names_map"], "blk")
        self.assertEqual(s["blocks"]["total"], 8)
        self.assertEqual(s["blocks"]["trunk"], 7)
        self.assertTrue(s["blocks"]["mtp"])
        self.assertEqual((s["blocks"]["gdp"], s["blocks"]["dsa"], s["blocks"]["moe"], s["blocks"]["dense"]),
                         (5, 2, 3, 2))
        self.assertEqual(s["quant"], {"experts": "MXFP4", "dense": "BF16", "layout": "MXFP4+BF16"})
        self.assertEqual(s["experts"]["bytes_per_expert"], 6528)
        self.assertEqual(s["state"]["kv"], {"tiers": ["vram", "host"], "layers": 3, "bytes_per_layer": 132,
                                            "bytes_per_cell": 396})
        self.assertEqual(s["params"]["trunk"], 2223300)
        self.assertEqual(s["decode"]["total"], 3357968)

    def test_tiny_orig_matches_blk(self):
        a = describe(self.d / "tiny-mx.blk.gguf")
        b = describe(self.d / "tiny-mx.orig.gguf")
        self.assertEqual(b["names_map"], "orig")
        for key in ("blocks", "params", "quant", "experts", "state", "decode", "dense_bytes", "layout_gib"):
            self.assertEqual(a[key], b[key], key)

    def test_summary_mode(self):
        r = run_cli([str(self.d / "tiny-mx.blk.gguf")])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("MXFP4", r.stdout)


class Nano(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = pathlib.Path(cls.tmp.name)
        write_nano_metadata_gguf(cls.d / "nano-meta.gguf")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_mxfp4_bf16(self):
        s = describe(self.d / "nano-meta.gguf", ("--expert", "MXFP4", "--dense", "BF16"))
        self.assertEqual(s["params"]["trunk"], 95192439439)      # the plan: 95.19 B
        self.assertEqual(s["params"]["routed"], 90194313216)     # 90.19 B
        self.assertEqual(s["params"]["mtp"], 3300300288)         # 3.30 B
        self.assertEqual(s["experts"]["bytes_per_expert"], 3342336)   # 3.342 MB an expert
        self.assertEqual(s["experts"]["groups"], 29)
        self.assertEqual(s["state"]["kv"]["bytes_per_cell"], 4752)    # 9 x 528
        self.assertEqual(s["state"]["index_keys"]["bytes_per_cell"], 1188)
        self.assertEqual((s["state"]["kv"]["bytes_per_cell"] + s["state"]["index_keys"]["bytes_per_cell"])
                         * 1048576, 6228541440)                      # 6.23 GB (5.80 GiB) at 1M
        self.assertEqual(s["state"]["gdp"]["fixed_bytes"], 31653888)  # 31.7 MB
        self.assertEqual(s["decode"]["experts"], 935854080)           # 0.94 GB
        self.assertEqual(s["decode"]["total"], 9321493790)            # 9.32 GB
        self.assertAlmostEqual(s["layout_gib"]["experts"], 44.625, places=6)
        self.assertAlmostEqual(s["layout_gib"]["total"], 55.675773887, places=6)

    def test_mxfp4_q8(self):
        s = describe(self.d / "nano-meta.gguf", ("--expert", "MXFP4", "--dense", "Q8_0"))
        self.assertEqual(s["quant"]["layout"], "MXFP4+Q8_0")
        self.assertEqual(s["decode"]["total"], 5390725176)            # 5.39 GB
        self.assertAlmostEqual(s["layout_gib"]["total"], 51.24279394, places=6)   # ~51.3 GiB

    def test_iq3_s_q8(self):
        s = describe(self.d / "nano-meta.gguf", ("--expert", "IQ3_S", "--dense", "Q8_0"))
        self.assertEqual(s["experts"]["bytes_per_expert"], 2703360)
        self.assertEqual(s["decode"]["experts"], 756940800)           # 0.76 GB
        self.assertEqual(s["decode"]["total"], 5211811896)            # 5.22 GB
        self.assertAlmostEqual(s["layout_gib"]["total"], 42.40685644, places=6)

    def test_iq2_m_q8(self):
        s = describe(self.d / "nano-meta.gguf", ("--expert", "IQ2_M", "--dense", "Q8_0"))
        self.assertEqual(s["experts"]["bytes_per_expert"], 2162688)   # 2.75 bits (the tree's IQ2_M figure)
        self.assertEqual(s["decode"]["experts"], 605552640)           # 0.60 GB
        self.assertAlmostEqual(s["layout_gib"]["total"], 34.93029394, places=6)

    def test_needs_quant_for_metadata_only(self):
        r = run_cli(["--describe", str(self.d / "nano-meta.gguf")])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--expert", r.stderr)

    def test_params_overlay(self):
        good = self.d / "params.json"
        good.write_text('{"gdp": {"num_householder": 3}, "squared_relu_tanh_clamp_scale": 16.0}')
        s = describe(self.d / "nano-meta.gguf", ("--expert", "MXFP4", "--dense", "BF16", "--params", str(good)))
        self.assertEqual(s["params"]["trunk"], 95192439439)
        bad = self.d / "params-bad.json"
        bad.write_text('{"gdp": {"num_householder": 4}, "squared_relu_tanh_clamp_scale": 16.0}')
        r = run_cli(["--describe", str(self.d / "nano-meta.gguf"), "--expert", "MXFP4", "--dense", "BF16",
                     "--params", str(bad)])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("update count", r.stderr)
        missing = self.d / "params-missing.json"
        missing.write_text('{"gdp": {}}')
        r = run_cli(["--describe", str(self.d / "nano-meta.gguf"), "--expert", "MXFP4", "--dense", "BF16",
                     "--params", str(missing)])
        self.assertNotEqual(r.returncode, 0)

    def test_wrong_architecture(self):
        p = self.d / "wrong-arch.gguf"
        write_nano_metadata_gguf(p, arch="qwen4exp")
        r = run_cli(["--describe", str(p), "--expert", "MXFP4", "--dense", "BF16"])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("nemochonk", r.stderr)

    def test_unknown_type_override(self):
        r = run_cli(["--describe", str(self.d / "nano-meta.gguf"), "--expert", "BOGUS", "--dense", "BF16"])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("unknown quant", r.stderr)


class ExpertIndex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = pathlib.Path(cls.tmp.name)
        tiny.write(cls.d / "tiny-mx.blk.gguf", layout="mx", names_map="blk")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_build_and_verify(self):
        out = self.d / "experts.txt"
        r = run_cli([str(self.d / "tiny-mx.blk.gguf"), "--build-expert-index", str(out)])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("64 expert records", r.stdout)
        lines = [l for l in out.read_text().splitlines() if l and not l.startswith("#")]
        self.assertEqual(len(lines), 66)   # model + data_start + 64 records
        r = run_cli([str(self.d / "tiny-mx.blk.gguf"), "--expert-index", str(out)])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("verified", r.stdout)
        bad = self.d / "bad.txt"
        bad.write_text(out.read_text().replace(" 3264 ", " 3265 ", 1))
        r = run_cli([str(self.d / "tiny-mx.blk.gguf"), "--expert-index", str(bad)])
        self.assertNotEqual(r.returncode, 0)


class FlashF2(unittest.TestCase):
    """F2 (ref/PLAN-nemochonk.md 7F row F2): the Flash fixtures through the CLI - the per-block expert
    type maps and the sidecar index's per-type offsets (the Q2_K pair, the step-ups, Q3_K_XL; the Mac
    review's S9), the 3 MTP topologies, the licence keys, and the mag-style small output.weight. The
    tiny geometry's expert half is 64 x 96 = 6144 elements: MXFP4 3264 B, Q2_K 2016, Q3_K 2640,
    IQ1_S 1200, IQ2_XXS 1584 per expert half."""

    DSA = [3, 7, 11, 15, 19, 23, 27, 32, 36, 40, 44, 48]
    DENSE = [0, 1, 50, 51]
    NONE = [2, 6, 10, 14, 18, 22, 26, 31, 35, 39, 43, 47]
    # every DSA block also carries a MoE FFN: the trunk's MoE blocks are the 52 minus the 4 dense and
    # the 12 FFN-less, plus the MTP block (37)
    MOE = sorted((set(range(52)) - set(DENSE) - set(NONE)) | {52})
    STEP = [3, 4, 5, 7]
    GGML_LICENSE = {"general.license": "other",
                    "general.license.name": "mistral-5-ecosystem-open-weight-license",
                    "general.license.link": "LICENSE.md"}

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = pathlib.Path(cls.tmp.name)
        tiny.write(cls.d / "flash-mx.blk.gguf", layout="mx", names_map="blk", geo=geometry.flash())
        tiny.write(cls.d / "flash-q2k.blk.gguf", layout="mx", names_map="blk", geo=geometry.flash(),
                   expert_types={i: ("MXFP4", "Q2_K") for i in cls.MOE},
                   license_kv=cls.GGML_LICENSE)
        tiny.write(cls.d / "flash-stepup.blk.gguf", layout="mx", names_map="blk", geo=geometry.flash(),
                   expert_types={i: ("IQ2_XXS", "IQ2_XXS") if i in cls.STEP else ("IQ1_S", "IQ1_S")
                                 for i in cls.MOE})
        tiny.write(cls.d / "flash-q3kxl.blk.gguf", layout="mx", names_map="blk", geo=geometry.flash(),
                   expert_types={i: ("MXFP4", "MXFP4") if i in cls.STEP else ("Q3_K", "Q3_K")
                                 for i in cls.MOE})
        tiny.write(cls.d / "flash-nomtp.blk.gguf", layout="mx", names_map="blk",
                   geo=geometry.from_params(geometry.FLASH_PARAMS, with_mtp=False))
        tiny.write(cls.d / "flash-sidecar.blk.gguf", layout="mx", names_map="blk", geo=geometry.flash(),
                   drop_mtp=True)
        # the NR12 fixture: magnitudedev-style small BF16 output.weight (the real file's is [8192,
        # 5632]; the tiny geometry's spec is [128, 256], so a [128, 64] half-vocab-shaped tensor stands
        # in - the loader's job is to identify it, warn and load, never refuse)
        tiny.write(cls.d / "flash-mag.blk.gguf", layout="mx", names_map="blk", geo=geometry.flash(),
                   tensor_overrides={"output.weight": (
                       (128, 64), "BF16", gguf.encode("BF16", np.zeros((64, 128), np.float32)))})

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_q2k_pair(self):
        """ggml-org's Q2_K file's shape: up MXFP4 + down Q2_K in every MoE block (3F: 9.46 MB an expert
        at the real geometry = 5.85 + 3.61; the tiny geometry's pair is 3264 + 2016 = 5280)."""
        self.assertEqual(len(self.MOE), 37)   # the 36 trunk MoE blocks (every DSA one included) + MTP
        s = describe(self.d / "flash-q2k.blk.gguf")
        self.assertTrue(s["quant"]["mixed"])
        self.assertEqual(s["quant"]["experts"], "MXFP4/Q2_K")
        self.assertEqual(s["quant"]["layout"], "MXFP4/Q2_K+BF16")
        self.assertEqual(len(s["experts"]["blocks"]), 37)
        b3 = s["experts"]["blocks"][0]
        self.assertEqual((b3["block"], b3["up"], b3["down"]), (3, "MXFP4", "Q2_K"))
        self.assertEqual((b3["up_bytes"], b3["down_bytes"], b3["bytes"]), (3264, 2016, 5280))
        self.assertEqual(s["experts"]["blocks"][-1]["block"], 52)
        self.assertEqual(s["experts"]["bytes_per_expert"], 5280)
        self.assertEqual(s["experts"]["bytes_total"], 37 * 16 * 5280)
        self.assertEqual(s["decode"]["experts"], 36 * 4 * 5280)
        self.assertEqual(s["mtp_topology"], "embedded")
        self.assertEqual(s["tensors"], {"mapped": 1375, "unresolved": 0})
        self.assertEqual(s["license"]["present"], True)
        self.assertEqual(s["license"]["keys"], self.GGML_LICENSE)
        # the per-block hparam lists and the roles, as the file wrote them
        self.assertEqual(len(s["hparams_per_block"]["head_count_kv"]), 53)
        self.assertEqual(sum(s["hparams_per_block"]["head_count_kv"]), 13)
        self.assertEqual(sum(s["hparams_per_block"]["feed_forward_length"]), 4 * 256)
        self.assertEqual(sum(s["hparams_per_block"]["expert_feed_forward_length"]), 37 * 96)
        self.assertEqual(s["blocks"]["roles"][0], "gdp+dense")
        self.assertEqual(s["blocks"]["roles"][3], "dsa+moe")
        self.assertEqual(s["blocks"]["roles"][6], "gdp")
        self.assertEqual(s["blocks"]["roles"][52], "mtp")

    def test_q2k_pair_sidecar_index(self):
        """The sidecar's per-type offsets (S9): up slices step 3264 B, down slices 2016 B, each block's
        records sitting on the file's own tensor offsets."""
        src = self.d / "flash-q2k.blk.gguf"
        out = self.d / "q2k-experts.txt"
        r = run_cli([str(src), "--build-expert-index", str(out)])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("592 expert records", r.stdout)          # 37 blocks x 16 experts
        r = run_cli([str(src), "--expert-index", str(out)])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("verified", r.stdout)
        rd = gguf.Reader(src)
        recs = [l.split() for l in out.read_text().splitlines() if l and not l.startswith("#")]
        recs = [x for x in recs if x[0].isdigit()]
        self.assertEqual(len(recs), 592)
        for blk, up_t, down_t, up_b, down_b in ((3, "ffn_up_exps.weight", "ffn_down_exps.weight", 3264, 2016),
                                                (52, "ffn_up_exps.weight", "ffn_down_exps.weight", 3264, 2016)):
            up = rd.tensors[f"blk.{blk}.{up_t}"]
            dn = rd.tensors[f"blk.{blk}.{down_t}"]
            self.assertEqual((up.type_name, dn.type_name), ("MXFP4", "Q2_K"))
            block_recs = [x for x in recs if int(x[0]) == blk]
            self.assertEqual(len(block_recs), 16)
            for e, x in enumerate(block_recs):
                self.assertEqual((int(x[3]), int(x[6])), (up_b, down_b))
                self.assertEqual(int(x[2]), rd.data_start + up.offset + e * up_b)
                self.assertEqual(int(x[5]), rd.data_start + dn.offset + e * down_b)
        bad = self.d / "q2k-bad.txt"
        # the first record's down_bytes is the first " 2016" at a line end (the last field)
        bad.write_text(out.read_text().replace(" 2016\n", " 2017\n", 1))
        r = run_cli([str(src), "--expert-index", str(bad)])
        self.assertNotEqual(r.returncode, 0)

    def test_step_ups(self):
        """Xylolabs' ladder shape: IQ1_S with the first 4 MoE blocks (3, 4, 5, 7) one tier up."""
        s = describe(self.d / "flash-stepup.blk.gguf")
        self.assertTrue(s["quant"]["mixed"])
        self.assertEqual(s["quant"]["experts"], "mixed")
        self.assertEqual(s["quant"]["layout"], "mixed+BF16")
        blocks = {b["block"]: b for b in s["experts"]["blocks"]}
        self.assertEqual((blocks[3]["up"], blocks[3]["down"], blocks[3]["up_bytes"]),
                         ("IQ2_XXS", "IQ2_XXS", 1584))
        self.assertEqual((blocks[7]["up_bytes"], blocks[8]["up_bytes"]), (1584, 1200))
        self.assertEqual((blocks[52]["up"], blocks[52]["up_bytes"]), ("IQ1_S", 1200))
        self.assertEqual(s["experts"]["bytes_total"], 16 * (4 * 2 * 1584 + 33 * 2 * 1200))
        self.assertEqual(s["decode"]["experts"], 4 * (4 * 2 * 1584 + 32 * 2 * 1200))

    def test_q3_k_xl(self):
        """Q3_K_XL's shape: Q3_K with the first 4 MoE blocks bumped to MXFP4."""
        s = describe(self.d / "flash-q3kxl.blk.gguf")
        self.assertTrue(s["quant"]["mixed"])
        blocks = {b["block"]: b for b in s["experts"]["blocks"]}
        self.assertEqual((blocks[3]["up"], blocks[3]["up_bytes"]), ("MXFP4", 3264))
        self.assertEqual((blocks[8]["up"], blocks[8]["up_bytes"]), ("Q3_K", 2640))
        self.assertEqual(blocks[8]["down_bytes"], 2640)

    def test_topologies(self):
        """The 3 MTP topologies (NR13): embedded (the file carries blk.52), sidecar (it declares the
        MTP block but carries none of it - the separate MTP file rides in), none (Xylolabs)."""
        emb = describe(self.d / "flash-mx.blk.gguf")
        self.assertEqual(emb["mtp_topology"], "embedded")
        self.assertEqual((emb["blocks"]["total"], emb["blocks"]["trunk"]), (53, 52))
        self.assertTrue(emb["blocks"]["mtp"])
        self.assertEqual(len(emb["experts"]["blocks"]), 37)
        side = describe(self.d / "flash-sidecar.blk.gguf")
        self.assertEqual(side["mtp_topology"], "sidecar")
        self.assertEqual((side["blocks"]["total"], side["blocks"]["trunk"]), (53, 52))
        self.assertTrue(side["blocks"]["mtp"])
        self.assertGreater(side["params"]["mtp"], 0)          # the geometry counts the MTP block
        self.assertEqual(side["dense_bytes"]["mtp"], 0)       # its bytes ride the separate MTP file
        self.assertEqual(side["tensors"], {"mapped": 1375 - 27, "unresolved": 0})
        self.assertEqual(len(side["experts"]["blocks"]), 36)  # the MTP block has no pair here
        self.assertEqual(side["decode"]["experts"], 36 * 4 * 6528)
        none = describe(self.d / "flash-nomtp.blk.gguf")
        self.assertEqual(none["mtp_topology"], "none")
        self.assertEqual((none["blocks"]["total"], none["blocks"]["trunk"]), (52, 52))
        self.assertFalse(none["blocks"]["mtp"])
        self.assertEqual(none["experts"]["groups"], 36)
        self.assertEqual(none["state"]["kv"]["layers"], 12)

    def test_license_absent(self):
        """The Xylolabs / magnitudedev headers carry no licence keys (plan section 2): the absence is
        recorded, not guessed (setup's licence-by-provenance, N1.7)."""
        s = describe(self.d / "flash-mx.blk.gguf")
        self.assertEqual(s["license"], {"present": False, "keys": {}})

    def test_mag_small_output_weight(self):
        """NR12 / D-041: a tensor the maps know but the file does not match (magnitudedev's small BF16
        output.weight, QF4 open) is identified, warned about and loaded - never refused, and it takes
        no part in the sizing."""
        src = self.d / "flash-mag.blk.gguf"
        r = run_cli(["--describe", str(src)])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("unresolved", r.stderr)                 # the warning reached stderr
        s = json.loads(r.stdout)
        self.assertEqual(s["tensors"], {"mapped": 1374, "unresolved": 1})
        u = s["unresolved"][0]
        self.assertEqual((u["name"], u["blk"], u["kind"], u["type"], u["shape"]),
                         ("output.weight", "output.weight", "output.weight", "BF16", [128, 64]))
        self.assertEqual(s["dense_bytes"]["head"], 0)         # no head bytes: the tensor is unresolved
        base = describe(self.d / "flash-mx.blk.gguf")
        self.assertEqual(s["params"]["trunk"], base["params"]["trunk"] - 128 * 256)
        self.assertEqual(s["params"]["routed"], base["params"]["routed"])
        r = run_cli([str(src)])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("1 unresolved tensors (warning)", r.stdout)

    def test_summary_mode_flash(self):
        r = run_cli([str(self.d / "flash-q2k.blk.gguf")])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("MXFP4/Q2_K", r.stdout)
        self.assertIn("experts mixed over 37 blocks", r.stdout)
        self.assertIn("mtp embedded", r.stdout)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--describe-bin", default=None)
    args, rest = ap.parse_known_args()
    DESCRIBE_BIN = args.describe_bin
    if DESCRIBE_BIN is None:
        print("nemochonk: no --describe-bin; the CLI tests skip")
    else:
        sys.argv = [a for a in sys.argv if a not in ("--describe-bin", DESCRIBE_BIN)]
    unittest.main()