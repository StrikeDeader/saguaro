"""The MoE layer's dense launch (shared experts, latent maps) takes every dense type the offered files carry.

unsloth's UD-Q2_K_XL / UD-Q3_K_XL store the shared experts as Q6_K; launch_dense had no K-quant row but Q3_K, so such a
file loaded and then failed its first prompt read ("dense weight type 14").
"""
import re
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "models" / "nemochonk" / "moe" / "moe_gpu.cu"


class DenseLaunchTypes(unittest.TestCase):
    def test_every_offered_dense_type_has_a_launch(self):
        s = SRC.read_text(encoding="utf-8")
        body = s[s.index("void launch_dense("):]
        body = body[:body.index("nemochonk moe: dense weight type")]
        for t in ("F32", "F16", "BF16", "Q8_0", "Q3_K", "IQ4_XS", "Q4_K", "Q5_K", "Q6_K"):
            for epi in (0, 1, 2):
                self.assertTrue(re.search(rf"dense_kernel<kType{t}, {epi}>", body), f"{t}, epilogue {epi}")


if __name__ == "__main__":
    unittest.main()
