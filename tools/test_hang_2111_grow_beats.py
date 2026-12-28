"""tools/test_hang_2111_grow_beats.py - hang-2111 (mangonel 12-19 21:10:43-21:11:45, v1.3.12): the serve loop's host
K/V grow and give-back steps beat the watchdog, and the serve loop's stall phases name themselves in its report.

The production stop: 62 s with no batch window while the serve loop gave back a 258K conversation's host copy
(15.1 s), grew slot 1's (5.6 s) and pinned slot 12's from zero (11 steps, 41.9 s) under CPU load.  Nothing beat,
the watchdog ended the engine (stage "request -1"), and the first window ran 16 ms after the last step.  The
watchdog's decision over that timeline is pinned on the CPU by engines/qfn/tests/core/watchdog_test.cpp; the
wiring - layer.cpp's steps beat, BatchStallPhase names its stage - is pinned here, from the source.

    python -m unittest tools.test_hang_2111_grow_beats -v
"""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
QFN = ROOT / "engines" / "qfn"
LAYER = QFN / "src" / "core" / "layer.cpp"
STALL = QFN / "include" / "saguaro_qfn" / "obs" / "batch_stall.hpp"
PROGRESS = QFN / "include" / "saguaro_qfn" / "core" / "progress.hpp"
GEN = QFN / "src" / "program" / "generate.cpp"


def _body(text: str, start: str, end: str) -> str:
    i = text.index(start)
    j = text.index(end, i + len(start))
    return text[i:j]


class HostStepsBeat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layer = LAYER.read_text(encoding="utf-8")
        cls.rereg = _body(cls.layer, "uint64_t host_prefix_reregister_locked(", "int64_t pieces_backed_cells(")
        cls.grow = _body(cls.layer, "bool qsa_host_grow(const QsaState& st, int64_t cells) {",
                         "uint64_t qsa_host_trim(")
        cls.trim = _body(cls.layer, "uint64_t qsa_host_trim(", "uint64_t qsa_host_backed_bytes(")

    def test_prefix_cycle_beats_on_both_successes(self):
        # the arena's no-register growth and the (un)register cycle each end a finished step with a beat, before
        # their success return; the refusal paths (return 0 with ok = false) do not beat
        self.assertEqual(self.rereg.count("strata::core::progress_beat();"), 2)
        for m in re.finditer(r"strata::core::progress_beat\(\);", self.rereg):
            tail = self.rereg[m.end():]
            self.assertLess(tail.index("return got;"), tail.index("ok = false;") if "ok = false;" in tail else 10**9)

    def test_pieces_grow_beats_on_success(self):
        pieces = self.grow[self.grow.index("const std::vector<int64_t> had = p.pinned;"):]
        i = pieces.index("strata::core::progress_beat();")
        self.assertLess(i, pieces.index("g_host_failed = false;\n            pair_grew("))

    def test_trim_beats(self):
        # the prefix trim beats through host_prefix_reregister_locked; the pieces give-back beats itself
        # (ram-after-long-chat-142: the trim's bounded steps repeat until covered - the beat stays inside the
        # step, before the give-back's return)
        self.assertIn("host_prefix_reregister_locked(p, keep, ok, false);", self.trim)
        tail = self.trim[self.trim.index("host_unpin_locked(p, pin_pages);"):]
        self.assertLess(tail.index("strata::core::progress_beat();"), tail.index("return gave;"))


class StallPhasesNameTheStage(unittest.TestCase):
    def test_progress_stage_restores(self):
        text = PROGRESS.read_text(encoding="utf-8")
        body = _body(text, "struct ProgressStage {", "inline void progress_tick()")
        for field in ("where", "detail", "chunk", "since_ms"):
            self.assertIn(f"p.{field}.store(", body)
        self.assertIn("progress_at(name);", body)

    def test_batch_stall_phase_holds_a_stage(self):
        text = STALL.read_text(encoding="utf-8")
        body = _body(text, "struct BatchStallPhase {", "};")
        self.assertIn("strata::core::ProgressStage stage;", body)
        self.assertIn("stage(name)", body)

    def test_the_incident_phases_are_wrapped(self):
        gen = GEN.read_text(encoding="utf-8")
        for phase in ("elastic slot grow", "VLEND/VRECLAIM step", "admission prepare"):
            self.assertIn(f'strata::obs::BatchStallPhase _stp(stall_watch, "{phase}");', gen)


if __name__ == "__main__":
    unittest.main()
