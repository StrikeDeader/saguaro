"""p3-qe-refusals-reland (1.4 P3 item 13; ref/SPEC-saguaro.md section 7's Removed list, CTX-1 / D-038 / D-001;
D-053, Ken 12-18): the engine's context-grow and level-switch ERR text ("no RAM is left", "no VRAM is left",
"no VRAM for the YaRN RoPE rows") is no longer re-cast into a memory-refusal class - the engine WAITS and PAUSES
for memory (BWAIT / BPAUSE heartbeats) and never ends a request for it, so the text reaches the request as the
engine's own ValueError, word for word.  EngineOutOfVram / EngineOutOfRam survive ONLY as D-053's last resort (the
driver's _leave_slot bound - the one site serve/test_delete_qe_refusals.py pins); GpuBusy is gone (ERR-8: such a
request waits)."""
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from serve.qfn_engine import EngineNonFinite, engine_refusal


class RefusalWording(unittest.TestCase):
    def test_vram_text_is_the_engine_s_own_words(self):
        e = engine_refusal("no VRAM is left for this request's context (546145 tokens): the card's expert cache "
                           "gave all it can")
        self.assertIsInstance(e, ValueError)
        self.assertNotIsInstance(e, EngineNonFinite)     # (never the #879 retry-once path any more)
        self.assertIn("no VRAM is left", str(e))

    def test_yarn_rows_text_is_the_engine_s_own_words_too(self):
        # (P124e round 7's YaRN switch ERR: the same card, the same word-for-word rule)
        for msg in ("no VRAM for the YaRN RoPE rows", "no VRAM for its YaRN RoPE rows"):
            e = engine_refusal(msg)
            self.assertIsInstance(e, ValueError)
            self.assertNotIsInstance(e, EngineNonFinite)
            self.assertIn("YaRN RoPE rows", str(e))

    def test_ram_text_is_the_engine_s_own_words_too(self):
        e = engine_refusal("no RAM is left to pin 300000 cells of context in slot 2")
        self.assertIsInstance(e, ValueError)
        self.assertIn("300000 cells", str(e))

    def test_ordinary_refusal_stays_the_requests(self):
        e = engine_refusal("a token id is outside the vocabulary")
        self.assertNotIsInstance(e, EngineNonFinite)

    def test_the_classes_that_remain_are_the_last_resort_only(self):
        # (D-053: the memory classes stay in the driver as the last resort - _leave_slot's bound is the one site
        #  that raises them, pinned by serve/test_delete_qe_refusals.py - and GpuBusy is gone: ERR-8, such a
        #  request waits with heartbeats)
        tree = ast.parse((ROOT / "serve" / "qfn_engine.py").read_text(encoding="utf-8"))
        defined = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
        self.assertIn("EngineOutOfVram", defined)        # (the last resort stays - D-053)
        self.assertIn("EngineOutOfRam", defined)
        self.assertNotIn("GpuBusy", defined)             # (ERR-8: gpu_busy is gone - such a request waits)


if __name__ == "__main__":
    unittest.main()
