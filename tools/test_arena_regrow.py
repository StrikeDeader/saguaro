"""tools/arena_regrow.py against a fake engine: no server, no card."""
import argparse
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arena_regrow as R  # noqa: E402
import mu1_quiet as MQ  # noqa: E402


class Engine:
    """Writes the engine's log lines: long chats take `takes` GB each, an answer gives back `step` GB up to full."""
    def __init__(self, full=12.79, takes=1.5, step=0.5, start=None, needle=True, refuse=False):
        self.full, self.takes, self.step, self.needle, self.refuse = full, takes, step, needle, refuse
        self.arena, self.t, self.calls = start or full, 0.0, []
        self.log = f"the expert arena {full:.2f} GB\n"
        if start:
            self.log += f"gave back; the arena is {start:.2f} GB now\n"
        self.dropped = False

    def request(self, fn, a, **kw):
        self.calls.append(fn.__name__)
        self.t += 10
        if fn is MQ.cmd_clear:
            self.dropped = True
            return {"status": 200}
        if fn is MQ.cmd_chat:
            if self.takes:
                self.arena -= self.takes
                self.log += f"gave back; the arena is {self.arena:.2f} GB now\n"
            return {"status": 200, "needle_ok": self.needle}
        if self.dropped and self.refuse:
            self.log += "mem.unified_regrow_short{available_pct=22}\n"
        elif self.dropped and self.arena < self.full:
            self.arena = min(self.full, self.arena + self.step)
            self.log += f"grew back 0.50 GB; the arena is {self.arena:.2f} GB now\n"
        return {"status": 200, "decode_tps": 38.0 if self.arena > self.full - 1 else 20.0}

    def run(self, tokens=(100000, 100000), more=(180000,)):
        self.lines = []
        a = argparse.Namespace(config="c", port=1, tokens=list(tokens), more=list(more))
        return R.run(a, self.lines.append, lambda: self.log, request=self.request, now=lambda: self.t)


class ArenaRegrow(unittest.TestCase):
    def test_it_comes_back_while_answers_run(self):
        e = Engine()
        d = e.run()
        self.assertTrue(d["ok"], d["detail"])
        self.assertEqual(e.calls.count("cmd_chat"), 2)              # driven by the first two: no third
        self.assertAlmostEqual(d["low_gb"], 9.79)
        self.assertEqual(len(d["after"]), 3 + R.AFTER)              # 9.79 -> 11.29 in three answers, then AFTER more
        self.assertEqual((d["tps_before"], d["tps_first_after"]), (38.0, 20.0))
        self.assertIn("SPEED", e.lines[-2])

    def test_it_stays_small_is_a_fail_with_the_engines_reason(self):
        d = Engine(refuse=True).run()
        self.assertFalse(d["ok"])
        self.assertEqual(len(d["after"]), R.MAX_ANSWERS)
        self.assertIn(f"where macOS last asked ({R.MAX_ANSWERS}x)", d["detail"])

    def test_the_seconds_end_it_too(self):
        e = Engine(refuse=True)
        inner = e.request
        def slow(fn, a, **kw):
            e.t += 200
            return inner(fn, a, **kw)
        e.request = slow
        self.assertLess(len(e.run()["after"]), 5)

    def test_the_third_chat_runs_when_two_did_not_drive_it(self):
        e = Engine(takes=0.6)
        self.assertTrue(e.run()["ok"])
        self.assertEqual(e.calls.count("cmd_chat"), 3)

    def test_an_arena_one_step_down_from_the_start_is_not_driven(self):
        # 1.4.0 on 12-25: 11.29 of 12.79 GB before the long chats, and no arena line during them
        e = Engine(start=11.29, takes=0)
        d = e.run()
        self.assertFalse(d["ok"])
        self.assertEqual(d["low_gb"], 11.29)
        self.assertIn("not driven", d["detail"])

    def test_a_wrong_long_answer_fails(self):
        self.assertIn("long1, long2", Engine(needle=False).run()["detail"])

    def test_a_log_without_an_arena_measures_nothing(self):
        e = Engine(takes=0, step=0)
        e.log = ""
        self.assertIn("nothing was measured", e.run()["detail"])


if __name__ == "__main__":
    unittest.main()
