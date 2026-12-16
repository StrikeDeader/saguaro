"""tools/test_drafter_vram.py - the drafter's VRAM budget (tools/ds4/drafter_vram.py): a synthetic dspark.json's
bytes split the way the engine places a DSpark drafter (the routed experts read from the pack file, SAGUARO_DS4_
DRAFT_VRAM capping each block's VRAM share; everything else dense in VRAM), the markov head and the seed fc told
apart, and the report's figures.  No GPU, no engine, no real file.

    python -m unittest tools.test_drafter_vram -v
"""
from __future__ import annotations

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent / "ds4")]
import drafter_vram as dv   # noqa: E402


def synthetic(size=1000):
    """Two blocks, 4 experts each (w1+w2+w3, `size` bytes a role), the markov pair, the seed fc, a norm and the
    confidence head - the 1214 drafter's shapes in miniature."""
    tensors, off = [], 0
    for b in range(2):
        for e in range(4):
            for r in ("w1", "w2", "w3"):
                tensors.append(["mtp.%d.ffn.experts.%d.%s.weight" % (b, e, r), "MXFP4", off, size, [1, 8]])
                off += size
    for name, dt, n in (("mtp.1.markov_head.embed.weight", "BF16", 64),
                        ("mtp.1.markov_head.head.weight", "BF16", 64),
                        ("mtp.0.main_proj.weight", "Q8_0", 32),
                        ("mtp.1.confidence_head.proj.weight", "F32", 16),
                        ("mtp.0.main_norm.weight", "F32", 8),
                        ("mtp.1.norm.weight", "F32", 8)):
        tensors.append([name, dt, off, n, [1]])
        off += n
    return {"from": ["dflash.gguf"], "tensors": tensors,
            "config": {"dspark_block_size": 5, "dspark_noise_token_id": 128799, "dspark_markov_rank": 256,
                       "dspark_n_routed_experts": 128, "dspark_num_experts_per_tok": 3,
                       "dspark_target_layer_ids": [37, 38, 39]}}


class Budget(unittest.TestCase):
    def test_the_split(self):
        b = dv.budget(synthetic(), None)
        self.assertEqual((b["blocks"], b["experts_per_block"]), (2, 4))
        self.assertEqual(b["expert_total"], 2 * 4 * 3 * 1000)          # 24 experts x 3 roles x 1000 B
        self.assertEqual(b["expert_bytes"], 3 * 1000)                  # one expert: w1 + w2 + w3
        self.assertEqual(b["expert_per_block"], {0: 12000, 1: 12000})
        self.assertEqual(b["markov"], 128)                             # the two factors, 64 B each
        self.assertEqual(b["fc"], 32)
        self.assertEqual(b["dense"], 128 + 32 + 16 + 8 + 8)            # everything not an expert
        self.assertEqual(b["total"], b["dense"] + b["expert_total"])
        self.assertNotIn("vram_experts", b)                            # (no cap: every expert as the room goes)

    def test_the_cap(self):
        b = dv.budget(synthetic(), 2)
        self.assertEqual(b["vram_experts"], 2 * 2 * 3 * 1000)          # 2 experts a block x w1+w2+w3 x 2 blocks
        self.assertEqual(b["cpu_lane"], b["expert_total"] - b["vram_experts"])
        big = dv.budget(synthetic(), 9)                                # (a cap past the block's experts: all of them)
        self.assertEqual(big["vram_experts"], big["expert_total"])
        self.assertEqual(big["cpu_lane"], 0)

    def test_the_geometry_rides_along(self):
        b = dv.budget(synthetic(), None)
        self.assertEqual(b["config"]["dspark_block_size"], 5)
        self.assertEqual(b["config"]["dspark_target_layer_ids"], [37, 38, 39])


class Report(unittest.TestCase):
    def test_main_prints_the_figures(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "dspark.json"
            p.write_text(json.dumps(synthetic()))
            buf = io.StringIO()
            with patch.object(sys, "argv", ["drafter_vram.py", "--dspark", str(p), "--vram-cap", "2"]), \
                    redirect_stdout(buf):
                self.assertEqual(dv.main(), 0)
            out = buf.getvalue()
            self.assertIn("2 DSpark blocks", out)
            self.assertIn("routed experts", out)
            self.assertIn("at --vram-cap 2", out)
            self.assertIn("the drafter's VRAM", out)
            self.assertIn("block 5", out)                              # (the geometry line)
            buf = io.StringIO()
            with patch.object(sys, "argv", ["drafter_vram.py", "--dspark", str(p), "--json"]), redirect_stdout(buf):
                dv.main()
            self.assertEqual(json.loads(buf.getvalue())["blocks"], 2)


if __name__ == "__main__":
    unittest.main()