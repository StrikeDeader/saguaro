#!/usr/bin/env python3
"""tools/card_tests/test_draft_measure.py - the drafter-measurement tool's reading on RECORDED engine log
text, no card and no GPU.

draft_measure.py needs a loaded model-host card; its reading half does not.  This feeds it the lines the
host loop really printed (recorded from host_loop_test's runs on this card - drafted, OFF, a cancelled
request, and a request whose steps were shared with another row), fake serve logs and fake arms, and pins
what the manager reads off the card before deciding which draft depth a family wants:

  parse_done_line - the host loop's per-request line: every figure, the acceptance by position, the OFF
                    line's "none", a cancelled request, and shared steps (solo_steps below steps: the
                    verify/draft ms per step are booked over the solo steps only, never split);
  last_done_line  - the last done line of a log fragment wins (a stale mark can hold more than one), and
                    no line at all reads as None;
  effective_draft - the serve log's startup width, the LAST one over a restart, "None" and no line reading
                    as nothing to learn;
  shipped_draft   - the config's own width: positive ints (and int-able strings) ship, 0 / absent / junk
                    do not;
  parse_depths / sweep_runs - 'auto' / 'N' / 'N-M' / comma lists, the bad shapes refused, and the sweep's
                    de-dup against the width the shipped arm ran at;
  busy_values / BusySampler.averages - the nvidia-smi and rocm-smi figures (rocm anchored on "use (%)",
                    the GPU index never read as a busy %), figures over 100 not busy, and the per-card mean
                    over the samples that carry a card;
  ctx_messages    - park_build sized with THIS request's reply cap (the module constant restored after);
  compare_over_off - each ON arm against the OFF arm's same prompt: the tokens/s speedup, its verify step
                     time against the plain step's, its draft step time;
  verdict_of      - PASS when every prompt answered with the engine's line and the API's completion_tokens
                    agree, an ON arm offered drafts and the OFF arm offered none; every miss a FAIL naming
                    arm and prompt, the same reason on every arm said once;
  row_line / arm_summary / engine_tok_s / is_model_host - what the manager reads off a run.

Run: /opt/llm/saguaro/.venv/bin/python tools/card_tests/test_draft_measure.py
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import draft_measure as DM   # noqa: E402
import park_build            # noqa: E402

# the lines the host loop really printed (host_loop_test's runs on this card, scratch/host_loop_test logs):
# a drafted request, the OFF arm, a cancelled request, and a request whose steps were shared with another
# row (solo_steps below steps - the verify/draft ms per step are booked over the solo steps only)
DONE_DRAFTED = ("[host] slot 0 done (length): 25 tokens in 3.1 ms, 9 steps; drafts 15 of 25 accepted "
                "(1.67 per step); accepted by position 1:8/9 2:7/8 3:0/8; 7 solo steps: "
                "verify 0.01 ms/step, draft 0.00 ms/step")
DONE_OFF = ("[host] slot 0 done (length): 30 tokens in 0.4 ms, 29 steps; drafts 0 of 0 accepted "
            "(0.00 per step); accepted by position none; 29 solo steps: verify 0.00 ms/step, "
            "draft 0.00 ms/step")
DONE_SHARED = ("[host] slot 0 done (length): 900 tokens in 15.9 ms, 300 steps; drafts 599 of 898 accepted "
               "(2.00 per step); accepted by position 1:300/300 2:299/299 3:0/299; 294 solo steps: "
               "verify 0.01 ms/step, draft 0.01 ms/step")
DONE_CANCEL = ("[host] slot 0 done (cancel): 9 tokens in 0.1 ms, 8 steps; drafts 0 of 0 accepted "
               "(0.00 per step); accepted by position none; 2 solo steps: verify 0.00 ms/step, "
               "draft 0.00 ms/step")
SERVE_DRAFTED = "[saguaro] model host: glimmer (glimmer-33b), 2 rows, context 1048576, drafts 15"
SERVE_OFF = "[saguaro] model host: nemochonk (nemochonk-9b), 1 rows, context 32768, drafts 0"
SERVE_NONE = "[saguaro] model host: glimmer (glimmer-33b), 2 rows, context 1048576, drafts None"


def facts(line: str):
    return DM.parse_done_line(line)


def row(prompt: str = "code", f=None, error=None, completion=None, wall: float = 1.0, busy=None) -> dict:
    """One measured prompt's row: the shape measure_prompt builds (facts None + error None = answered with
    no done line in the log)."""
    return {"prompt": prompt, "wall_s": wall, "error": error, "samples": [], "busy_avg": busy,
            "finish": None if error else "length", "completion_tokens": completion,
            "prompt_tokens": 40, "answer_head": "answer head", "done_line": None, "facts": f}


def arm(label: str = "d3", draft: int = 3, effective: int = 3, rows=()) -> dict:
    return {"label": label, "draft": draft, "effective": effective, "rows": list(rows), "model": "m"}


class DoneLine(unittest.TestCase):
    def test_drafting_line(self):
        f = facts(DONE_DRAFTED)
        self.assertEqual(f["slot"], 0)
        self.assertEqual(f["why"], "length")
        self.assertEqual(f["tokens"], 25)
        self.assertAlmostEqual(f["decode_ms"], 3.1)
        self.assertEqual(f["steps"], 9)
        self.assertEqual(f["accepted"], 15)
        self.assertEqual(f["offered"], 25)
        self.assertAlmostEqual(f["acc_per_step"], 1.67)
        self.assertEqual(f["pos"], [(1, 8, 9), (2, 7, 8), (3, 0, 8)])
        self.assertEqual(f["solo_steps"], 7)
        self.assertAlmostEqual(f["verify_ms"], 0.01)
        self.assertAlmostEqual(f["draft_ms"], 0.00)

    def test_off_line(self):
        f = facts(DONE_OFF)
        self.assertEqual((f["tokens"], f["steps"], f["accepted"], f["offered"]), (30, 29, 0, 0))
        self.assertIsNone(f["pos"])                    # "none": no draft was ever offered
        self.assertEqual(f["solo_steps"], f["steps"])  # one row the whole time: every step was solo

    def test_shared_steps_are_not_split(self):
        f = facts(DONE_SHARED)
        self.assertEqual(f["steps"], 300)
        self.assertEqual(f["solo_steps"], 294)         # 6 steps ran with another row: their time is not booked
        self.assertEqual(f["pos"], [(1, 300, 300), (2, 299, 299), (3, 0, 299)])

    def test_cancelled_request(self):
        f = facts(DONE_CANCEL)
        self.assertEqual(f["why"], "cancel")
        self.assertEqual((f["tokens"], f["steps"]), (9, 8))

    def test_garbage_is_no_line(self):
        self.assertIsNone(facts("some other engine's line"))
        self.assertIsNone(facts(""))
        self.assertIsNone(facts(None))
        # a line missing any figure is not the host's line (a truncated print is not a measurement)
        self.assertIsNone(facts(DONE_DRAFTED.rsplit("; ", 1)[0]))

    def test_last_line_wins(self):
        log = "\n".join(["[host] loaded", DONE_DRAFTED, "some noise", DONE_OFF, ""])
        self.assertEqual(DM.last_done_line(log), DONE_OFF)
        self.assertIsNone(DM.last_done_line("[host] loaded\nsome noise\n"))
        self.assertIsNone(DM.last_done_line(""))


class ServeLog(unittest.TestCase):
    def test_effective_draft(self):
        self.assertEqual(DM.effective_draft(SERVE_DRAFTED), 15)
        self.assertEqual(DM.effective_draft(SERVE_OFF), 0)
        self.assertIsNone(DM.effective_draft(SERVE_NONE))     # the host reports the raw key: absent -> None
        self.assertIsNone(DM.effective_draft("[saguaro] something else\n"))
        self.assertIsNone(DM.effective_draft(""))

    def test_restart_takes_the_last(self):
        log = SERVE_DRAFTED + "\nrestarting\n" + SERVE_OFF
        self.assertEqual(DM.effective_draft(log), 0)


class ConfigSide(unittest.TestCase):
    def test_shipped_draft(self):
        self.assertEqual(DM.shipped_draft({"draft": 15}), 15)
        self.assertEqual(DM.shipped_draft({"draft": "7"}), 7)     # a JSON string the host would take as-is
        self.assertIsNone(DM.shipped_draft({"draft": 0}))         # the config ships OFF
        self.assertIsNone(DM.shipped_draft({}))
        self.assertIsNone(DM.shipped_draft({"draft": "x"}))
        self.assertIsNone(DM.shipped_draft({"draft": None}))

    def test_is_model_host(self):
        self.assertTrue(DM.is_model_host({"engine": "model-host"}))
        self.assertTrue(DM.is_model_host({"exe": "/opt/llm/saguaro/bin/saguaro-model"}))
        self.assertTrue(DM.is_model_host({"exe": "saguaro-model-toy"}))
        self.assertFalse(DM.is_model_host({"exe": "maya-qfn"}))
        self.assertFalse(DM.is_model_host({"engine": "qfn"}))
        self.assertFalse(DM.is_model_host({}))


class Depths(unittest.TestCase):
    def test_parse_depths(self):
        self.assertIsNone(DM.parse_depths("auto"))
        self.assertIsNone(DM.parse_depths(None))
        self.assertEqual(DM.parse_depths("3"), [3])
        self.assertEqual(DM.parse_depths("1-3"), [1, 2, 3])
        self.assertEqual(DM.parse_depths("1,3,5"), [1, 3, 5])
        self.assertEqual(DM.parse_depths("2,2"), [2])                 # unique, sorted
        self.assertEqual(DM.parse_depths("1,3-5"), [1, 3, 4, 5])      # mixed list and range
        for bad in ("0", "-1", "0-2", "3-1", "x", "1-", "5-3"):
            with self.assertRaises(ValueError, msg=bad):
                DM.parse_depths(bad)

    def test_sweep_runs_auto_sized_from_learned(self):
        runs, err = DM.sweep_runs("auto", 15)
        self.assertEqual(err, "")
        self.assertEqual([d for _l, d in runs], list(range(1, 15)))   # the shipped width 15 is dropped
        self.assertEqual(runs[0][0], "d1")
        self.assertNotIn(("d15", 15), runs)

    def test_sweep_runs_explicit(self):
        runs, err = DM.sweep_runs("1-3", 3)
        self.assertEqual(err, "")
        self.assertEqual([d for _l, d in runs], [1, 2])               # d3 == the shipped arm's width
        runs, err = DM.sweep_runs("1-3", None)
        self.assertEqual(err, "")
        self.assertEqual([d for _l, d in runs], [1, 2, 3])            # nothing ran at a width: keep them all

    def test_sweep_runs_auto_without_learned_is_refused(self):
        runs, err = DM.sweep_runs("auto", None)
        self.assertIsNone(runs)
        self.assertIn("--depths", err)

    def test_sweep_runs_bad_spec(self):
        runs, err = DM.sweep_runs("0", 3)
        self.assertIsNone(runs)
        self.assertIn("depth", err)


class Busy(unittest.TestCase):
    def test_nvidia_values(self):
        self.assertEqual(DM.busy_values("nvidia", "87\n85\n"), [87, 85])
        self.assertEqual(DM.busy_values("nvidia", "101\n50\n"), [50])   # over 100 is not a busy %
        self.assertIsNone(DM.busy_values("nvidia", ""))
        self.assertIsNone(DM.busy_values("nvidia", "garbage\n"))

    def test_amd_values_anchored_on_use(self):
        # the rocm-smi rule: "use (%)" anchored - the GPU index ("GPU[0]") is never read as a busy %
        self.assertEqual(DM.busy_values("amd", "GPU[0] use (%): 42\nGPU[1] use (%): 38\n"), [42, 38])
        self.assertEqual(DM.busy_values("amd", "GPU[0] use (%): 0\n"), [0])
        self.assertIsNone(DM.busy_values("amd", "GPU[0] something else\n"))

    def test_averages(self):
        avg = DM.BusySampler.averages
        self.assertEqual(avg([(0.0, [80, 70]), (1.0, [90, 80]), (2.0, None)]), [85.0, 75.0])
        self.assertIsNone(avg([]))
        self.assertIsNone(avg([(0.0, None), (1.0, None)]))
        self.assertEqual(avg([(0.0, [50])]), [50.0])                  # one card


class CtxBody(unittest.TestCase):
    def test_built_under_this_requests_reply_cap(self):
        # a fake /tokenize: the body's char count over 5, the server's context 40000
        def measure(msgs):
            chars = sum(len(str(m.get("content") or "")) for m in msgs)
            return chars // 5, 40000
        before = park_build.MAX_TOKENS
        msgs, count = DM.ctx_messages(32000, 256, measure)
        self.assertEqual(park_build.MAX_TOKENS, before)               # the module constant is restored
        self.assertLessEqual(count, 40000 - 256 - park_build.MARGIN)  # the cap left room for the reply
        self.assertGreater(count, 32000 * 0.9)                        # ... and it got near the asked size
        self.assertEqual(msgs[0]["role"], "system")
        self.assertIn(DM.CTX_QUESTION, msgs[1]["content"])


class NewRead(unittest.TestCase):
    """PLAN-speed-matrix-141's step 2: the reads at 2K and 8K with NEW prompts each time."""

    def test_a_new_seed_is_a_new_prompt(self):
        # the seed rides in the reference line: two seeds build different prompts (no cached prefix between
        # reads), the question stays the question
        measure = lambda msgs: (sum(len(str(m.get("content") or "")) for m in msgs) // 5, 40000)
        msgs_a, _ = park_build.build(2048, "seed-a", DM.CTX_QUESTION, "", measure)
        msgs_b, _ = park_build.build(2048, "seed-b", DM.CTX_QUESTION, "", measure)
        self.assertNotEqual(msgs_a[0]["content"], msgs_b[0]["content"])
        self.assertEqual(msgs_a[1]["content"], msgs_b[1]["content"])

    def test_new_read_restores_the_reply_cap(self):
        # new_read sizes the body under the reply cap and restores park_build's module constant
        real = park_build.measure_with_server
        park_build.measure_with_server = lambda port: (lambda msgs: (len(str(msgs)) // 5, 40000))
        before = park_build.MAX_TOKENS
        try:
            msgs, count = DM.new_read(8099, 2048, "seed-x", reply_cap=8)
        finally:
            park_build.measure_with_server = real
        self.assertEqual(park_build.MAX_TOKENS, before)
        self.assertGreater(count, 0)
        self.assertEqual(len(msgs), 2)

    def test_ms_per_step_and_drafter_acc(self):
        facts = DM.parse_done_line(
            "[host] slot 0 done (stop): 25 tokens in 310.0 ms, 10 steps; drafts 15 of 25 accepted "
            "(1.50 per step); accepted by position 1:8/9 2:7/9; 7 solo steps: verify 0.31 ms/step, "
            "draft 0.10 ms/step")
        self.assertIsNotNone(facts)
        self.assertEqual(DM.ms_per_step(facts), 31.0)
        acc = DM.drafter_acc(facts)
        self.assertEqual((acc["offered"], acc["accepted"], acc["acc_per_step"]), (25, 15, 1.5))
        self.assertEqual(acc["pos"], [(1, 8, 9), (2, 7, 9)])
        self.assertIsNone(DM.ms_per_step(None))
        self.assertIsNone(DM.ms_per_step({"steps": 0, "decode_ms": 0.0}))
        self.assertIsNone(DM.drafter_acc(None))


class Verdict(unittest.TestCase):
    def test_pass(self):
        off = arm("off", 0, 0, [row(f=facts(DONE_OFF), completion=30)])
        d3 = arm("d3", 3, 3, [row(f=facts(DONE_DRAFTED), completion=25)])
        ok, line = DM.verdict_of([off, d3])
        self.assertTrue(ok, line)
        self.assertIn("2/2 measured", line)
        self.assertIn("off:", line)
        self.assertIn("d3:", line)
        self.assertIn("acc/verify", line)

    def test_missing_done_line_names_arm_and_prompt(self):
        d3 = arm("d3", 3, 3, [row(f=None, completion=None)])
        ok, line = DM.verdict_of([d3])
        self.assertFalse(ok)
        self.assertIn("d3 code", line)
        self.assertIn("no done line", line)

    def test_ask_error_rides_as_the_reason(self):
        d3 = arm("d3", 3, 3, [row(error="AnswerError: HTTP 400 from the server: context", completion=None)])
        ok, line = DM.verdict_of([d3])
        self.assertFalse(ok)
        self.assertIn("d3 code", line)
        self.assertIn("HTTP 400", line)

    def test_completion_must_agree_with_the_engine(self):
        d3 = arm("d3", 3, 3, [row(f=facts(DONE_DRAFTED), completion=24)])
        ok, line = DM.verdict_of([d3])
        self.assertFalse(ok)
        self.assertIn("the API says 24 tokens, the engine's line says 25", line)

    def test_on_arm_must_have_offered_drafts(self):
        off_facts = facts(DONE_OFF)                       # an ON arm that offered nothing is not measuring
        d3 = arm("d3", 3, 3, [row(f=off_facts, completion=30)])
        ok, line = DM.verdict_of([d3])
        self.assertFalse(ok)
        self.assertIn("offered no drafts", line)

    def test_off_arm_must_have_offered_none(self):
        off = arm("off", 0, 0, [row(f=facts(DONE_DRAFTED), completion=25)])
        ok, line = DM.verdict_of([off])
        self.assertFalse(ok)
        self.assertIn("the OFF arm offered 25 drafts", line)

    def test_same_reason_on_every_arm_said_once(self):
        rows = [row(error="boom", completion=None) for _ in range(3)]
        arms = [arm(f"d{i}", i, i, [r]) for i, r in enumerate(rows, 1)]
        ok, line = DM.verdict_of(arms)
        self.assertFalse(ok)
        self.assertEqual(line.count("boom"), 1)


class Reading(unittest.TestCase):
    def test_engine_tok_s(self):
        f = facts(DONE_DRAFTED)
        self.assertAlmostEqual(DM.engine_tok_s(f), 25 / 0.0031)
        self.assertIsNone(DM.engine_tok_s({"tokens": 25, "decode_ms": 0}))

    def test_row_line(self):
        r = row(f=facts(DONE_DRAFTED), completion=25, wall=2.0, busy=[87.0, 85.0])
        line = DM.row_line(r)
        for want in ("25 tokens", "tok/s engine", "12.5 tok/s wall", "9 steps", "1.67 acc/verify",
                     "pos 1:8/9 2:7/8 3:0/8", "7 solo steps", "verify 0.01 ms/step", "draft 0.00 ms/step",
                     "busy 0:87.0% 1:85.0%"):
            self.assertIn(want, line)
        self.assertIn("ERROR boom", DM.row_line(row(error="boom")))
        self.assertEqual(DM.row_line(row(f=None)), "no engine done line")

    def test_arm_summary(self):
        off = arm("off", 0, 0, [row(f=facts(DONE_OFF), completion=30, wall=10.0)])
        line = DM.arm_summary(off)
        self.assertIn("off: draft 0", line)
        self.assertIn("tok/s", line)
        self.assertIn("acc/verify", line)
        self.assertEqual(DM.arm_summary(arm("x", 1, 1, [row(f=None)])), "x: draft 1 eff 1: no engine lines")


class CompareOverOff(unittest.TestCase):
    def test_comparison(self):
        off = arm("off", 0, 0, [row(prompt="code", f=facts(DONE_OFF), completion=30)])
        d3 = arm("d3", 3, 3, [row(prompt="code", f=facts(DONE_DRAFTED), completion=25)])
        comp = DM.compare_over_off([off, d3])
        self.assertEqual(len(comp), 1)
        c = comp[0]
        self.assertEqual((c["arm"], c["prompt"]), ("d3", "code"))
        want = DM.engine_tok_s(facts(DONE_DRAFTED)) / DM.engine_tok_s(facts(DONE_OFF))
        self.assertAlmostEqual(c["speedup"], round(want, 3), places=3)
        self.assertEqual(c["verify_ms"], 0.01)                  # the drafted arm's verify step ...
        self.assertEqual(c["off_verify_ms"], 0.0)               # ... against the plain step's
        self.assertEqual(c["draft_ms"], 0.0)

    def test_no_off_arm_or_missing_line(self):
        d3 = arm("d3", 3, 3, [row(prompt="code", f=facts(DONE_DRAFTED), completion=25)])
        self.assertEqual(DM.compare_over_off([d3]), [])         # no OFF arm: nothing to compare against
        off = arm("off", 0, 0, [row(prompt="code", f=None)])    # the OFF arm answered without a line
        self.assertEqual(DM.compare_over_off([off, d3]), [])


class MainFlow(unittest.TestCase):
    """main()'s orchestration over a fake run_arm (no server, no engine): the base arms, the sweep sized
    from the shipped arm's learned width, the de-dup against it, results.json and the exit code - the parts
    a recorded-text test cannot reach."""

    def test_main_runs_arms_and_writes_results(self):
        root = Path(__file__).resolve().parents[2]
        work = root / "scratch" / "test_draft_measure"
        work.mkdir(parents=True, exist_ok=True)
        cfg_path = work / "cfg.json"
        cfg_path.write_text(json.dumps({"engine": "model-host", "exe": "saguaro-model-toy",
                                        "draft": 15, "max_context": 4096}), encoding="utf-8")
        real = DM.run_arm
        calls = []

        def fake_run_arm(label, draft, cfg, out, port, exe, prompts, ctx, max_tokens, vendor, timeout):
            calls.append((label, draft))
            f = facts(DONE_OFF if draft == 0 else DONE_DRAFTED)
            # the host clamps --draft to the drafter's max (3 here): the fake does the same
            return arm(label, draft, min(draft, 3) if draft else 0, [row(f=f, completion=f["tokens"])])

        DM.run_arm = fake_run_arm
        try:
            rc = DM.main(["draft_measure.py", str(cfg_path), "--port", "8099",
                          "--out", str(work / "run"), "--depths", "auto", "--vendor", "none",
                          "--ctx-tokens", "0"])
        finally:
            DM.run_arm = real
        self.assertEqual(rc, 0)
        # off, the shipped arm (asked 15, effective clamped to 3), then the sweep 1..3 minus the width 3
        self.assertEqual(calls, [("off", 0), ("shipped", 15), ("d1", 1), ("d2", 2)])
        results = json.loads((work / "run" / "results.json").read_text(encoding="utf-8"))
        self.assertTrue(results["verdict"]["ok"], results["verdict"]["line"])
        self.assertEqual(results["learned_max"], 3)
        self.assertEqual([a["label"] for a in results["arms"]], ["off", "shipped", "d1", "d2"])
        self.assertEqual([c["arm"] for c in results["comparison"]], ["shipped", "d1", "d2"])


if __name__ == "__main__":
    unittest.main(verbosity=2)