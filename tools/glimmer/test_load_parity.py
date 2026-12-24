"""tools/glimmer/test_load_parity.py - the load-based parity test script's pins (GL1.7: "unit-tested
on canned outputs, not run (no card)").

CPU only, no card, no server, no engine, no GPU: python3 -m unittest tools.glimmer.test_load_parity.
The script (load_parity.py) is the manager's card work's driver: every measurement seam is
injectable (ask / sample_busy / now / restart / filler), so the whole flow is driven here with fakes
and canned outputs - the dmon CSV, the engine's read lines, the recorded steps file.  Pinned: the
parsers on canned output; the idle-stretch rule (the checklist's "any stretch where every card and
the bus sit at 0"); the host shapes (mangonel's 4 at ~30K/100K/250K, mortar within its
one-conversation fit); the driver's flow end to end on fakes (the pass path, the fail path with its
cascade SKIPs, the no-restart SKIP, the idle stretch failing the run); the verdict (g4.pass_rule's
step rule + the stretch rule + the time-to-correct-answer RECORDED, never judged - Q17); the judge
mode on a recorded file; the plan printer; and the step names pinned against card_rows.py's LOAD
rows (one name across the harness).
"""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import threading
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # tools/: not tools/glimmer, whose gguf.py would shadow gguf-py
sys.path.insert(0, str(HERE.parents[1]))

from glimmer import card_rows as CR  # noqa: E402
from glimmer import load_parity as LP  # noqa: E402

ROOT = HERE.parents[1]
SCRATCH = ROOT / "scratch" / "gl1-7" / "test_load_parity"

DMON = """#Idx    GPU   SM   MEM   ENC   DEC
    0      0    42   31    0    0
    0      0    55   40    0    0
    0      0     0    0    0    0
    0      0     0    0    0    0
    0      0     0    0    0    0
    0      0     0    0    0    0
    0      0     0    0    0    0
    0      0     0    0    0    0
    1      1    61   45    0    0
"""

# the same shape with NO idle stretch - the pass flows' fixture (DMON's is the stretch detector's)
DMON_BUSY = """#Idx    GPU   SM   MEM   ENC   DEC
    0      0    42   31    0    0
    0      0    55   40    0    0
    0      0    61   45    0    0
    0      0    48   36    0    0
    0      0    52   38    0    0
    0      0    47   35    0    0
    0      0    58   42    0    0
    0      0    44   33    0    0
    1      1    61   45    0    0
"""

READ_LOG = ("saguaro glimmer serve: request 3: prompt 67104 tokens = 128 reused + 66976 read in "
            "5340 ms (12542.4 tok/s)\n"
            "some other line\n"
            "saguaro glimmer serve: prompt 2048 tokens = 0 reused + 2048 of 4096 read in 120 ms "
            "(17066.7 tok/s)\n")


class Clock:
    """The fake clock: now() reads it, the fake ask advances it - walls are deterministic."""

    def __init__(self, start: float = 1000.0):
        self.t = start
        self.lock = threading.Lock()

    def __call__(self) -> float:
        with self.lock:
            return self.t

    def advance(self, dt: float = 1.0):
        with self.lock:
            self.t += dt


def fake_ask(clock, fail_under_chars: int = 0, slow_decoder: bool = False):
    """The fake ask: every answer carries DECODE_TOKENS completion tokens; the read-beside step's
    decoder (max_tokens = 4 x DECODE_TOKENS) answers slowly when slow_decoder asks for it; the 64K+
    read's ask (max_tokens = 16 on a READ_TOKENS-sized body) answers with the read's own usage -
    prompt_tokens = READ_TOKENS, completion capped at 16 (the review's F1: the completion is never
    the read's figure); bodies whose content is shorter than fail_under_chars raise (the fail path's
    one broken conversation)."""
    def ask(body):
        with clock.lock:
            clock.t += 1.0
        content = body["messages"][0]["content"]
        if len(content) < fail_under_chars:
            raise OSError("connection refused (the fake's one broken conversation)")
        if slow_decoder and body.get("max_tokens") == LP.DECODE_TOKENS * 4:
            return {"choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10}}
        if body.get("max_tokens") == 16 and len(content) > 150_000:
            return {"choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": LP.READ_TOKENS, "completion_tokens": 16}}
        return LP._resp({})
    return ask


class ParserTests(unittest.TestCase):
    def test_parse_dmon_on_canned_output(self):
        per_card = LP.parse_dmon(DMON)
        self.assertEqual(set(per_card), {0, 1})
        self.assertEqual(len(per_card[0]), 8)          # the eight sample rows of card 0
        self.assertEqual(per_card[0][0], (42.0, 31.0))
        self.assertEqual(per_card[1][0], (61.0, 45.0))

    def test_parse_dmon_skips_headers_and_junk(self):
        self.assertEqual(LP.parse_dmon(""), {})
        self.assertEqual(LP.parse_dmon("#Idx GPU SM\nnot a row\n"), {})
        self.assertEqual(LP.parse_dmon("#Idx GPU SM MEM ENC DEC\n  0  0  10  20  0  0\n"),
                         {0: [(10.0, 20.0)]})

    def test_idle_stretches_on_canned_samples(self):
        per_card = LP.parse_dmon(DMON)
        stretches = LP.idle_stretches(per_card, limit=5)
        self.assertEqual(len(stretches), 1)
        self.assertEqual(stretches[0]["length"], 6)     # the six all-zero samples of card 0
        self.assertEqual(LP.idle_stretches(per_card, limit=7), [])   # under the limit: none

    def test_idle_stretches_none_when_busy(self):
        self.assertEqual(LP.idle_stretches({0: [(10.0, 5.0)] * 20}), [])
        self.assertEqual(LP.idle_stretches({}), [])

    def test_parse_read_lines_both_spellings(self):
        rows = LP.parse_read_lines(READ_LOG)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["prompt"], 67104)
        self.assertEqual(rows[0]["read"], 66976)
        self.assertEqual(rows[0]["tok_s"], 12542.4)
        self.assertEqual(rows[1]["read"], 2048)          # the part-way "of TOTAL" spelling
        self.assertEqual(LP.parse_read_lines("nothing here"), [])

    def test_pick_read_line_takes_the_closest_to_the_size(self):
        # F1: the engine's read line is attributed by size - the decoders sit at other sizes, so the
        # closest match is the read's own line (the sibling nc_parity's pick_read rule)
        reads = LP.parse_read_lines(READ_LOG)
        self.assertEqual(LP.pick_read_line(reads, LP.READ_TOKENS)["prompt"], 67104)
        self.assertEqual(LP.pick_read_line(reads, 2048)["prompt"], 2048)
        self.assertEqual(LP.pick_read_line([], 65536), {})    # no line: {} - the arm is missing

    def test_tokens_per_min(self):
        self.assertAlmostEqual(LP.tokens_per_min(1200, 600), 120.0)
        self.assertEqual(LP.tokens_per_min(100, 0), 0.0)      # never a division by zero
        self.assertEqual(LP.tokens_per_min(100, -5), 0.0)

    def test_busy_summary(self):
        out = LP.busy_summary(LP.parse_dmon(DMON))
        self.assertEqual(out["0"]["max"], 55.0)
        self.assertAlmostEqual(out["0"]["mean"], (42 + 55) / 8)
        self.assertEqual(out["1"]["max"], 61.0)


class ShapeTests(unittest.TestCase):
    def test_the_shapes_are_the_plans(self):
        self.assertEqual(LP.pick_shape("mangonel"), (30_000, 100_000, 250_000, 250_000))
        self.assertEqual(LP.pick_shape("mortar"), (250_000,))     # the one-conversation fit (Q8)
        with self.assertRaises(ValueError):
            LP.pick_shape("mac")
        with self.assertRaises(ValueError):
            LP.render_plan("mac")

    def test_build_prompt_sizes_by_the_house_ratio(self):
        filler = lambda n: "x" * n                              # noqa: E731
        self.assertEqual(len(LP.build_prompt(1000, filler)), 3200)   # CHARS_PER_TOKEN 3.2
        self.assertEqual(len(LP.build_prompt(250_000, filler)), 800_000)


class RunStepsTests(unittest.TestCase):
    def run_flow(self, host="mangonel", **kw):
        clock = Clock()
        ask = kw.pop("ask", None) or fake_ask(clock)
        sample_busy = kw.pop("sample_busy", None)
        if sample_busy is None:
            def sample_busy(secs):                # the window's own time passes on the fake clock
                clock.advance(secs)
                return LP.parse_dmon(DMON_BUSY)
        records = LP.run_steps(host, ask=ask, now=clock, filler=lambda n: "x" * n,
                               sample_busy=sample_busy,
                               restart=kw.pop("restart", lambda: None), **kw)
        return clock, records

    def test_the_pass_flow(self):
        clock, records = self.run_flow()
        self.assertEqual([r["name"] for r in records], list(LP.STEP_NAMES))
        by = {r["name"]: r for r in records}
        for name in LP.MECHANICS:
            self.assertEqual(by[name]["rc"], 0, f"{name}: {by[name]['evidence']}")
        self.assertEqual(by["load_4conv_decode"]["evidence"]["answers"], 4)
        self.assertEqual(by["load_4conv_decode"]["evidence"]["contexts"],
                         [30_000, 100_000, 250_000, 250_000])
        self.assertIsNotNone(by["load_4conv_decode"]["evidence"]["solo_tok_s"])
        # F1: the read's figure is the read's own prompt tokens over the wall - never the (<= 16)
        # completion tokens, and never the generic fake's plausible-looking figures
        read = by["load_read_beside"]["evidence"]["read"]
        self.assertEqual(read["prompt_tokens"], LP.READ_TOKENS)
        self.assertEqual(read["tok_s"], round(LP.READ_TOKENS / read["wall_s"], 1))
        self.assertNotIn("engine_line", read)        # no engine log given: no cross-check rides
        self.assertEqual(by["load_picture_beside"]["evidence"]["pictures"][0]["path_asked"], "gpu")
        self.assertEqual(by["load_picture_beside"]["evidence"]["pictures"][1]["path_asked"], "cpu")
        self.assertEqual(len(by["load_displaced_back"]["evidence"]["asked"]), 3)  # slots + 1
        self.assertEqual(len(by["load_reload_saved"]["evidence"]["replayed"]), 4)
        fig = by["load_10min_figures"]["evidence"]
        self.assertEqual(fig["busy"]["0"]["max"], 61.0)      # DMON_BUSY's card-0 peak
        self.assertEqual(fig["idle_stretches"], [])
        self.assertGreater(fig["tokens_per_min"], 0.0)
        ok, detail = LP.verdict(records)
        self.assertTrue(ok, detail)
        self.assertIn("RECORDED", detail)                  # Q17: reported, never judged
        self.assertIn("never judged", detail)

    def test_the_mortar_shape_is_the_one_conversation_fit(self):
        clock, records = self.run_flow("mortar")
        by = {r["name"]: r for r in records}
        self.assertEqual(by["load_4conv_decode"]["evidence"]["contexts"], [250_000])
        self.assertEqual(by["load_4conv_decode"]["evidence"]["answers"], 1)
        ok, detail = LP.verdict(records)
        self.assertTrue(ok, detail)

    def test_the_fail_flow_cascades_skips(self):
        clock = Clock()
        # the 30K conversation's prompt is the shortest: under 200_000 chars only it raises
        ask = fake_ask(clock, fail_under_chars=200_000)
        records = LP.run_steps("mangonel", ask=ask, now=clock, filler=lambda n: "x" * n,
                               sample_busy=lambda secs: LP.parse_dmon(DMON_BUSY),
                               restart=lambda: None)
        by = {r["name"]: r for r in records}
        self.assertEqual(by["load_4conv_decode"]["rc"], 1)
        self.assertEqual(len(by["load_4conv_decode"]["evidence"]["errors"]), 1)
        for name in ("load_read_beside", "load_picture_beside", "load_displaced_back",
                     "load_reload_saved", "load_10min_figures"):
            self.assertEqual(by[name]["rc"], LP.SKIP_RC, f"{name} should SKIP after the failure")
            self.assertIn("note", by[name]["evidence"])
        self.assertEqual(by["load_tta_record"]["rc"], 0)   # the record still runs (it is recorded)
        ok, detail = LP.verdict(records)
        self.assertFalse(ok)
        self.assertIn("failed", detail)

    def test_the_slow_decoder_fails_read_beside(self):
        clock = Clock()
        ask = fake_ask(clock, slow_decoder=True)          # the decoder answers 10 tokens: ~4% solo
        records = LP.run_steps("mangonel", ask=ask, now=clock, filler=lambda n: "x" * n,
                               sample_busy=lambda secs: LP.parse_dmon(DMON_BUSY),
                               restart=lambda: None)
        by = {r["name"]: r for r in records}
        self.assertEqual(by["load_read_beside"]["rc"], 1)
        self.assertIn("below the checklist's", by["load_read_beside"]["evidence"]["note"])
        ok, _ = LP.verdict(records)
        self.assertFalse(ok)

    def test_the_read_step_carries_the_engine_read_line(self):
        # F1: the tested parser is wired into the step - when an engine log is given, the read's own
        # line (closest to the read's size) rides the evidence as the cross-check
        clock = Clock()
        records = LP.run_steps("mangonel", ask=fake_ask(clock), now=clock, filler=lambda n: "x" * n,
                               sample_busy=lambda secs: LP.parse_dmon(DMON_BUSY),
                               restart=lambda: None, log_text=READ_LOG)
        by = {r["name"]: r for r in records}
        read = by["load_read_beside"]["evidence"]["read"]
        self.assertEqual(read["engine_line"]["prompt"], 67104)   # the 64K+ read's line, not the 2K one
        self.assertEqual(read["engine_line"]["tok_s"], 12542.4)
        self.assertEqual(read["prompt_tokens"], LP.READ_TOKENS)  # the usage figure still rides

    def test_no_restart_skips_the_reload_step(self):
        clock, records = self.run_flow(restart=None)
        by = {r["name"]: r for r in records}
        self.assertEqual(by["load_reload_saved"]["rc"], LP.SKIP_RC)
        self.assertIn("--restart-cmd", by["load_reload_saved"]["evidence"]["note"])
        ok, detail = LP.verdict(records)
        self.assertTrue(ok, detail)                       # a SKIP is not a fail (g4.py's rule)
        self.assertIn("SKIP", detail)

    def test_the_idle_stretch_fails_the_run(self):
        idle_dmon = "#Idx GPU SM MEM ENC DEC\n" + "".join(
            f"  0  0  {sm}  0  0  0\n" for sm in (40, 50, 0, 0, 0, 0, 0, 0, 0, 60))
        clock, records = self.run_flow(
            sample_busy=lambda secs: LP.parse_dmon(idle_dmon))
        by = {r["name"]: r for r in records}
        self.assertEqual(by["load_10min_figures"]["rc"], 1)
        self.assertTrue(by["load_10min_figures"]["evidence"]["idle_stretches"])
        ok, detail = LP.verdict(records)
        self.assertFalse(ok)
        self.assertIn("idle stretch", detail)

    def test_the_10min_figure_counts_only_the_window(self):
        # F7: step 1's decode tokens are produced before the window - they must not ride the
        # tokens-a-minute figure.  The window's own ask (the default max_tokens on a 2K-sized body)
        # is refused here, so the window's tokens are 0 and the figure must read 0, not step 1's.
        clock = Clock()
        inner = fake_ask(clock)

        def ask(body):
            content = body["messages"][0]["content"]
            if body.get("max_tokens") == LP.DECODE_TOKENS and len(content) < 50_000:
                raise OSError("the window's ask refused")
            return inner(body)

        records = LP.run_steps("mangonel", ask=ask, now=clock, filler=lambda n: "x" * n,
                               sample_busy=lambda secs: LP.parse_dmon(DMON_BUSY),
                               restart=lambda: None)
        by = {r["name"]: r for r in records}
        fig = by["load_10min_figures"]["evidence"]
        self.assertEqual(fig["tokens"], 0)
        self.assertEqual(fig["tokens_per_min"], 0.0)
        self.assertEqual(by["load_10min_figures"]["rc"], 0)   # the busy figures still carry the step

    def test_the_tta_record_is_never_a_criterion(self):
        clock = Clock()

        def ask(body):
            return fake_ask(clock)(body)

        records = LP.run_steps("mangonel", ask=ask, now=clock, filler=lambda n: "x" * n,
                               sample_busy=lambda secs: LP.parse_dmon(DMON_BUSY),
                               restart=lambda: None, tta_models=("glimmer", "qwen4"))
        tta = next(r for r in records if r["name"] == "load_tta_record")
        self.assertEqual(len(tta["evidence"]["rows"]), 2 * len(LP.TTA_PROMPTS))
        self.assertEqual(tta["rc"], 0)
        ok, detail = LP.verdict(records)
        self.assertTrue(ok, detail)
        # the fake answers "ok", so nothing is "correct" - recorded as incorrect, still not judged
        self.assertTrue(all(not row["correct"] for row in tta["evidence"]["rows"]))
        self.assertIn("RECORDED", detail)


class VerdictTests(unittest.TestCase):
    def rec(self, name, rc):
        return {"name": name, "tag": "T", "rc": rc, "evidence": {}}

    def test_the_step_rule_is_g4s_own(self):
        self.assertIs(LP.G4, __import__("g4"))
        ok, _ = LP.verdict([self.rec(n, 0) for n in LP.MECHANICS])
        self.assertTrue(ok)
        ok, detail = LP.verdict([self.rec(n, 77) for n in LP.MECHANICS])
        self.assertFalse(ok)                              # all skipped: nothing ran
        self.assertIn("skipped", detail)
        bad = [self.rec(n, 0) for n in LP.MECHANICS]
        bad[2]["rc"] = 1
        ok, detail = LP.verdict(bad)
        self.assertFalse(ok)
        self.assertIn(LP.MECHANICS[2], detail)

    def test_no_mechanics_records_is_a_fail(self):
        ok, detail = LP.verdict([self.rec("load_tta_record", 0)])
        self.assertFalse(ok)
        self.assertIn("nothing ran", detail)


class EntryTests(unittest.TestCase):
    def test_the_plan_names_every_step_and_the_shape(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = LP.main(["--host", "mangonel", "--plan"])
        self.assertEqual(rc, 0)
        text = buf.getvalue()
        for name in LP.STEP_NAMES:
            self.assertIn(name, text)
        self.assertIn("~30K", text)
        self.assertIn("one-conversation fit", text)
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            rc = LP.main(["--host", "mortar", "--plan"])
        self.assertEqual(rc, 0)
        self.assertIn("Q8", buf2.getvalue())

    def test_judge_mode_on_a_recorded_file(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        clock, records = RunStepsTests().run_flow()
        out = SCRATCH / "steps.json"
        out.write_text(json.dumps({"host": "mangonel", "steps": records}), encoding="utf-8")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = LP.main(["--host", "mangonel", "--steps-json", str(out)])
        self.assertEqual(rc, 0)
        self.assertIn("PASS", buf.getvalue())
        bad = [dict(r) for r in records]
        bad[0]["rc"] = 1
        out2 = SCRATCH / "steps-bad.json"
        out2.write_text(json.dumps({"steps": bad}), encoding="utf-8")
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            rc = LP.main(["--host", "mangonel", "--steps-json", str(out2)])
        self.assertEqual(rc, 1)
        self.assertIn("FAIL", buf2.getvalue())

    def test_the_real_run_needs_a_url(self):
        with self.assertRaises(SystemExit) as cm:
            with contextlib.redirect_stderr(io.StringIO()):
                LP.main(["--host", "mangonel"])
        self.assertEqual(cm.exception.code, 2)


class CrossModuleTests(unittest.TestCase):
    def test_the_step_names_are_the_load_rows_names(self):
        # one name across the harness: card_rows.py's LOAD rows and this script's steps.
        for host in ("mangonel", "mortar"):
            rows = {r["name"] for r in CR.rows_of(host, "LOAD")}
            self.assertEqual(rows, set(LP.STEP_NAMES), f"{host}: the LOAD rows and the steps disagree")


if __name__ == "__main__":
    unittest.main()