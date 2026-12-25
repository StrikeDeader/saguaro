"""tools/card_tests/test_room_refusal.py - the room-refusal card test's own judgement, no card: a stand-in server answers,
refuses or loses its tokens, and the arm must say so."""
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import room_refusal as R           # noqa: E402

NUMBERS = ("the engine refused this conversation's memory 3 times in a row (no RAM to pin its context: at least 251 MiB more is "
           "needed, 3,910 MiB are available and 4,096 MiB of them are kept free for the system)")


class FakeRun:
    def __init__(self, *_a):
        self.log = ""

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        pass

    def mark(self):
        return len(self.log), 0

    def since(self, mark):
        return self.log[mark[0]:]


class FakeHold:
    def __init__(self, _mib):
        self.proc = SimpleNamespace(poll=lambda: None)

    def __enter__(self):
        FakeHold.held = True
        return self

    def release(self):
        FakeHold.held, self.proc = False, None

    def __exit__(self, *_exc):
        self.release()


class FakeAnswer:
    gap, error = 1.0, None

    def __init__(self, *_a):
        self.at = [1.0]

    def start(self): pass
    def wait_tokens(self, *_a): pass
    def is_alive(self): return True
    def longest_gap(self, *_a): return self.gap
    def leave(self): pass


class RoomRefusal(unittest.TestCase):
    def arm(self, name="new", refuse=lambda n, held: None, cached=lambda n: n, gap=1.0, error=None, log=""):
        run = FakeRun()
        run.log = log

        def count(_port, messages):
            return sum(len(m["content"]) for m in messages) // 3, 262144

        def ask(port, body, _timeout):
            text = body["messages"][-1]["content"]
            n = count(port, body["messages"])[0]
            why = refuse(n, FakeHold.held)
            if why:
                run.log += why + "\n"
                raise R.cardrun.AnswerError(400, why[:300])
            files = re.findall(r"The code of file (\w) is (\d+)", "".join(m["content"] for m in body["messages"]))
            want = files[0][1] if "code of file A?" in text and len(body["messages"]) > 3 else files[-1][1]
            back = len(body["messages"]) > 1
            return {"choices": [{"message": {"content": want}}],
                    "usage": {"prompt_tokens": n, "prompt_tokens_details": {"cached_tokens": cached(n) if back else 0}}}

        FakeHold.held = False
        a = SimpleNamespace(port=1, leave_mib=3700, max_gap=30.0)
        with patch.object(R.H, "Run", lambda *_a: run), patch.object(R.H, "RamHold", FakeHold), \
                patch.object(R.H, "available_mib", lambda: 3910), \
                patch.object(R.H, "Answer", type("A", (FakeAnswer,), {"gap": gap, "error": error})), \
                patch.object(R.cardrun, "ask", ask), patch.object(R.cardrun, "tokenize_count", count), \
                contextlib.redirect_stdout(io.StringIO()) as self.out:
            return R.one_arm(a, name, "x")

    def test_all_answered(self):
        self.assertEqual(self.arm(), [])

    def test_a_refusal_beside_an_idle_conversation_fails(self):
        bad = self.arm(refuse=lambda n, held: NUMBERS if held and n < 60000 else None)
        self.assertTrue(any("idle conversation could give way" in x for x in bad), bad)

    def test_the_last_resort_needs_its_numbers_and_must_work_with_the_ram_back(self):
        self.assertEqual(self.arm(refuse=lambda n, held: NUMBERS if held and n > 150000 else None), [])
        bad = self.arm(refuse=lambda n, held: NUMBERS.split(" (")[0] if held and n > 150000 else None)
        self.assertTrue(any("without the numbers" in x for x in bad), bad)
        bad = self.arm(refuse=lambda n, held: NUMBERS if n > 150000 else None)
        self.assertTrue(any("had to work" in x for x in bad), bad)

    def test_lost_tokens_and_a_stalled_answer_fail(self):
        self.assertTrue(any("tokens reused" in x for x in self.arm(cached=lambda n: 0)))
        self.assertTrue(any("stood still" in x for x in self.arm(gap=90.0)))

    def test_a_wait_for_memory_is_no_fault_and_an_answer_ended_by_an_error_is(self):
        self.assertEqual(self.arm(log="slot 1 cannot hold this prompt: elastic slots: the slot is not backed for this "
                                      "conversation\n"), [])
        self.assertTrue(any("ended with" in x for x in self.arm(error="the engine stopped")))

    def test_a_standstill_names_its_cause_and_is_said_for_the_old_engine(self):
        log = "prompts are read into their slots, the slots waiting for each read: an expert source that stages its blobs\n"
        self.assertTrue(any("wait for each read: an expert source" in x for x in self.arm(gap=90.0, log=log)))
        self.assertEqual(self.arm("base", refuse=lambda n, held: NUMBERS if held and n < 60000 else None, gap=90.0), [])
        self.assertIn("not counted): 96K", self.out.getvalue())

    def test_the_old_engine_must_show_the_fault(self):
        self.assertEqual(self.arm("base", refuse=lambda n, held: NUMBERS if held else None), [])
        self.assertTrue(any("does not show the fault" in x for x in self.arm("base")))

    def test_the_dry_run_refuses_another_card(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as out, \
                patch.object(R.H, "available_mib", lambda: 3910), \
                patch.object(R, "engines_up", lambda: []), patch.dict(os.environ, {"SAGUARO_TEST_EXE": sys.executable}):
            exe = str(Path(d) / "saguaro-qfn")
            cfg = {"exe": exe, "arch": "qwen4exp", "port": 8080, "parallel": 2, "gpu": [0], "log": d + "/l",
                   "args": ["--max-context", "262144"]}
            f = Path(d) / "c.json"
            f.write_text(json.dumps(cfg))
            go = ["x", str(f), "--port", "8097", "--arms", "new", "--out", d + "/out", "--dry-run"]
            self.assertEqual(R.main(go), 1)
            self.assertIn("the config's cards are [0], not [1]", out.getvalue())
            f.write_text(json.dumps({**cfg, "gpu": [1]}))
            self.assertEqual(R.main(go), 0, out.getvalue())


if __name__ == "__main__":
    unittest.main()
