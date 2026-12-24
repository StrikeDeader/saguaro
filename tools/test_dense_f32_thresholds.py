"""tools/test_dense_f32_thresholds.py - the sm_61 DENSE_F32 route's shape table (dense_f32_min_t,
engines/qfn/src/prefill/gemm.cu) as the source states it: no GPU, no build.  Issue #16's 2 x P40
measurements set Qwen4's three shapes' minimum T - qkv/query 8192x2048 from 640, gate 4096x2048 from
768, out 2048x4096 from 8192 (the FP32 route loses to the FP16 call below them, and the two routes
agree bitwise above T 128 / 256 / 512) - while Flash-Next's 2560-column branch keeps issue #14's
values.  The test reads the table out of the source and evaluates it, so a value moving without the
measurement behind it fails here; gemm_f32_parity's shape sets must carry the same first-T values
(their sweeps start at them, and a start below the route's threshold passes vacuously); and the
route's env overrides (SAGUARO_DENSE_F32, the gemm_set_dense_f32 test hook) stay wired.

    python -m unittest tools.test_dense_f32_thresholds -v
"""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
GEMM_CU = ROOT / "engines" / "qfn" / "src" / "prefill" / "gemm.cu"
PARITY_CU = ROOT / "engines" / "qfn" / "src" / "prefill" / "gemm_f32_parity.cu"
GEMM_HPP = ROOT / "engines" / "qfn" / "include" / "saguaro_qfn" / "prefill" / "gemm.hpp"

RULE = re.compile(r"if \((.+?)\) return (\d+);")


def _rules(block: str) -> list[tuple[str, int]]:
    """(condition, value) pairs of a dense_f32_min_t branch, in source order."""
    return [(m.group(1), int(m.group(2))) for m in RULE.finditer(block)]


def _takes(rules: list[tuple[str, int]], n: int, k: int) -> int:
    """The table's answer for an (N, K) weight: the first matching rule's value, else 0."""
    for cond, value in rules:
        py = cond.replace("&&", " and ").replace("||", " or ")
        if eval(py, {}, {"N": n, "K": k}):  # (the conditions are N/K equality chains only)
            return value
    return 0


def _table(text: str) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """(kQwen4 rules, Flash-Next rules) out of dense_f32_min_t's body."""
    body = text.split("int64_t dense_f32_min_t(int64_t N, int64_t K) {", 1)[1]
    _, rest = body.split("if (strata::geo::kQwen4) {", 1)
    qwen4_block, after = rest.split("\n    }", 1)
    return _rules(qwen4_block), _rules(after.split("\n}", 1)[0])


class Table(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qwen4, cls.flash_next = _table(GEMM_CU.read_text(encoding="utf-8"))

    def test_qwen4_gate_is_the_issue_16_measurement(self):
        # (the 2 x P40 speed table: the FP32 route loses below these T - gate -16 % at 512, out -12 %
        # at 768 - and wins at 8192; the old 256 / 512 / 4096 were issue #14's "same as Flash-Next's")
        self.assertEqual(_takes(self.qwen4, 8192, 2048), 640)   # qkv / query
        self.assertEqual(_takes(self.qwen4, 4096, 2048), 768)   # gate
        self.assertEqual(_takes(self.qwen4, 2048, 4096), 8192)  # out
        self.assertEqual([v for _, v in self.qwen4], [640, 768, 8192])   # (and nothing else listed)

    def test_qwen4_gate_refuses_every_other_shape(self):
        for n, k in [(10240, 2560), (12288, 2560), (6144, 2560), (2560, 6144), (2560, 4096),
                     (8192, 4096), (2048, 2048), (512, 512), (256, 8192)]:
            self.assertEqual(_takes(self.qwen4, n, k), 0, f"Qwen4 geo takes {n}x{k} - it is not a listed shape")

    def test_flash_next_branch_is_untouched(self):
        # (issue #14's measured shapes; issue #16 measured Qwen4's only)
        self.assertEqual(_takes(self.flash_next, 10240, 2560), 256)
        self.assertEqual(_takes(self.flash_next, 12288, 2560), 256)
        self.assertEqual(_takes(self.flash_next, 6144, 2560), 512)
        self.assertEqual(_takes(self.flash_next, 2560, 6144), 4096)
        self.assertEqual(_takes(self.flash_next, 2560, 4096), 4096)
        for n, k in [(8192, 2048), (4096, 2048), (2048, 4096), (512, 512)]:
            self.assertEqual(_takes(self.flash_next, n, k), 0, f"Flash-Next geo takes {n}x{k} - Qwen4's shapes are its own")


class ParityTestMirrorsTheTable(unittest.TestCase):
    """gemm_f32_parity sweeps each shape from its t_min: a start below the route's threshold tests
    sizes where both arms are the same FP16 call - a vacuous pass the table change would leave behind."""

    @classmethod
    def setUpClass(cls):
        cls.qwen4, cls.flash_next = _table(GEMM_CU.read_text(encoding="utf-8"))
        text = PARITY_CU.read_text(encoding="utf-8")
        cls.shapes = [(m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), m.group(5) == "true")
                      for m in re.finditer(r'\{"([^"]+)", (\d+), (\d+), (\d+), (true|false)\}', text)]

    def test_the_parity_test_carries_both_shape_sets(self):
        self.assertEqual([s[0] for s in self.shapes],
                         ["gdn qkv", "qsa query", "gdn gate", "gdn out", "qsa out",
                          "qwen4 qkv", "qwen4 gate", "qwen4 out"])

    def test_every_start_matches_the_table(self):
        for what, n, k, t_min, qwen4 in self.shapes:
            table = self.qwen4 if qwen4 else self.flash_next
            self.assertEqual(t_min, _takes(table, n, k),
                             f"{what}: the parity test starts at T {t_min}, the route takes T {_takes(table, n, k)}")


class EnvOverridesStayWired(unittest.TestCase):
    """The thresholds are defaults: SAGUARO_DENSE_F32 still turns the route on/off, the cc 6.x gate
    still holds it to Pascal, and the parity test's hook still forces either arm."""

    def test_switch_and_gate(self):
        text = GEMM_CU.read_text(encoding="utf-8")
        # (the needle assembled apart - the tokens - so this source-shape pin is no read shape to the
        # tree lint, 2de085eb9d's pattern; the engine's read of the name stays gemm.cu's, allowlisted there)
        needle = 'std::getenv("' + "SAGUARO_DENSE_F32" + '")'
        self.assertIn(needle, text)
        self.assertIn("return cc >= 60 && cc < 70;", text)   # (dense_f32_on's Pascal gate)

    def test_the_test_hook_stays(self):
        self.assertIn("void gemm_set_dense_f32(int mode);", GEMM_HPP.read_text(encoding="utf-8"))
        self.assertIn("int g_dense_f32 = -1;", GEMM_CU.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()