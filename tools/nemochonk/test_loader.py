"""N0.2: the nemochonk_describe CLI end to end - the tiny fixtures through both name maps, the nano
geometry at the plan's section 3/6 numbers for every published layout, the params.json overlay (the
review's N2: the two constants the GGUF does not carry), and the refusals. CPU only; the CLI binary
path comes in as --describe-bin (ctest passes it; run alone, the CLI tests skip)."""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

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