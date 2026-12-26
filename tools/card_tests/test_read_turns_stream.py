"""tools/card_tests/test_read_turns_stream.py - the card test's own judgement, no card."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import read_turns_stream as S      # noqa: E402


def metrics(*chats):
    return {"live": {"chats": [dict(zip(("state", "prompt_tokens", "prompt_read", "read_done"), c)) for c in chats]}}


class ReadTurnsStream(unittest.TestCase):
    def test_the_longest_standstill(self):
        s = S.Still(0.0)
        for now, value in ((1, 0), (5, 1000), (20, 1000), (30, 900), (31, 2000), (40, 3000)):
            s.note(now, value)
        self.assertEqual((s.worst, s.best), (26, 3000))
        s.note(110, 3000)
        self.assertEqual(s.worst, 70)

    def test_the_long_read_is_found_by_its_size(self):
        m = metrics(("writing", 56000, 56000, None), ("reading", 18100, 5000, None), ("reading", 56100, 7000, 7300))
        self.assertEqual(S.read_of(m, S.LONG), 7300)
        self.assertEqual(S.read_of(m, 18000), 5000)
        self.assertIsNone(S.read_of(m, S.GONE))
        self.assertIsNone(S.read_of({}, S.LONG))

    def verdict(self, log=S.TURNS_ON, still=20.0, gap=3.0, cut=True, said=None, error=None):
        t = S.Test(SimpleNamespace(since=lambda _m: log), SimpleNamespace(max_still=60, max_gap=8, port=1))
        t.still, t.gap, t.cut_in_turn = still, gap, cut
        t.asked = [("L", SimpleNamespace(error=error, text=[said or f"It is {S.R.code('L')}."]))]
        return t.verdict()

    def test_the_verdict(self):
        self.assertEqual(self.verdict(), [])
        for kw, word in (({"still": 61.0}, "long read stood still"), ({"gap": 9.0}, "running answer stood still"),
                         ({"log": ""}, "take no turns"), ({"cut": False}, "no cancel"), ({"said": "1"}, "its code"),
                         ({"error": "gone"}, "gone"), ({"log": S.TURNS_ON + " watchdog"}, "watchdog")):
            bad = self.verdict(**kw)
            self.assertTrue(len(bad) == 1 and word in bad[0], (kw, bad))

    def test_the_dry_run_makes_four_slots_and_leaves_the_key_out(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as out, \
                patch.object(S.H, "available_mib", lambda: 20000), patch.object(S.R, "engines_up", lambda: []), \
                patch.dict(os.environ, {"SAGUARO_TEST_EXE": sys.executable}):
            cfg = {"exe": str(Path(d) / "saguaro-qfn"), "arch": "qwen4exp", "port": 8080, "parallel": 2, "gpu": [1],
                   "log": d + "/l", "api_key": "k", "args": ["--max-context", "262144"]}
            f = Path(d) / "c.json"
            f.write_text(json.dumps(cfg))
            self.assertEqual(S.main(["x", str(f), "--port", "8097", "--out", d + "/out", "--dry-run"]), 0, out.getvalue())
            made = json.loads((Path(d) / "out" / "four-slots.json").read_text())
            self.assertEqual((made["parallel"], "api_key" in made), (4, False))


if __name__ == "__main__":
    unittest.main()
