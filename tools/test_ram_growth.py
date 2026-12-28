"""tools/test_ram_growth.py - the ram-growth judge on made-up ledger lines, and its load's plan.  No engine, no GPU.

    python -m unittest test_ram_growth      # from tools/
"""
import contextlib
import io
import json
import random
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ram_growth as G          # noqa: E402

START = ("2026-12-24 01:19:38.973 [saguaro] 2026-12-24 01:19:38 engine started: /opt/llm/saguaro/build/qfn/saguaro-qfn "
         "--serve\n")


def line(other, kv=16.0, pool=4.0, saves=0.0, swap=0.0) -> str:
    """One ledger line as generate.cpp prints it; swap None: the line before VmSwap was added."""
    tail = "" if swap is None else f"; VmSwap {swap:.2f} GiB (in the total)"
    return (f"2026-12-24 01:25:48.536 saguaro batch: host RAM ledger: {other + kv + pool + saves:.2f} GiB anonymous: "
            f"the K/V copies {kv:.2f}, the expert RAM tier 0.00, the park pool {pool:.2f}, the conversation cache 0.00, "
            f"the turn saves {saves:.2f}, the PLE rows 0.00, other {other:.2f} GiB; 95.00 GiB available, slot 1 at "
            f"139977 tokens{tail}\n")


def judged(lines, **kw) -> tuple:
    kw.setdefault("platform", "linux")
    verdict, out, _ = G.evaluate(G.parse(lines), **kw)
    return verdict, "\n".join(out)


def noisy(level, i) -> float:
    return level + random.Random(i).uniform(-0.15, 0.15)


class Judge(unittest.TestCase):
    def test_flat_passes(self):
        v, out = judged([START] + [line(noisy(1.5, i)) for i in range(600)], in_run=True, want=600)
        self.assertEqual(v, "PASS", out)
        self.assertIn("RssAnon + VmSwap", out)
        self.assertIn("K/V copies 16.00 -> 16.00", out)
        self.assertIn("600 answers", out)                       # (the judge says how many answers it had)

    def test_warm_up_then_flat_passes(self):
        # "other" climbs 8 GiB while the known pools fill, then stays
        rows = [line(noisy(1.5 + 8 * min(i, 60) / 60, i), kv=16 * min(i + 1, 60) / 60) for i in range(600)]
        v, out = judged(rows, in_run=True, want=600)
        self.assertEqual(v, "PASS", out)

    def test_steady_growth_fails_on_the_slope(self):
        # 8 MB an answer: under the level's 4 GiB over 300 answers (min_slope=0: the rule itself, not the floor)
        v, out = judged([line(noisy(21 + i * 8 / 1024, i)) for i in range(300)], in_run=True, want=300, min_slope=0)
        self.assertEqual(v, "FAIL")
        self.assertIn("MB an answer over the last half (limit 2)", out)
        self.assertNotIn("above its value after warm-up (limit", out)
        # rc2 on mortar, ~20 MB an answer: both rules
        v, out = judged([line(noisy(21 + i * 20 / 1024, i)) for i in range(300)], in_run=True, want=300, min_slope=0)
        self.assertIn("above its value after warm-up (limit 4); it grows", out)

    def test_growth_just_over_and_under_the_slope_limit(self):
        for mb, want in ((1.5, "PASS"), (2.5, "FAIL")):
            v, out = judged([line(noisy(2 + i * mb / 1024, i)) for i in range(300)], min_slope=0)
            self.assertEqual(v, want, out)

    def test_a_jump_that_stays_fails_on_the_level(self):
        v, out = judged([line(noisy(2 if i < 130 else 7, i)) for i in range(300)])
        self.assertEqual(v, "FAIL")
        self.assertIn("above its value after warm-up (limit 4)", out)

    def test_a_short_spike_is_not_growth(self):
        v, out = judged([line(noisy(9 if 200 <= i < 205 else 2, i)) for i in range(300)], min_slope=0)
        self.assertEqual(v, "PASS", out)

    def test_growth_can_not_pass_as_a_long_warm_up(self):
        # the known pools never settle: warm-up still ends at a third, and at 100 answers in a long run
        rows = [line(2 + i * 20 / 1024, kv=1 + i * 0.05) for i in range(600)]
        self.assertEqual(G.warm_end(G.parse(rows)[0]), 100)
        self.assertEqual(judged(rows)[0], "FAIL")
        long_run = [line(min(2 + i * 27 / 1024, 28), kv=1 + i * 0.01) for i in range(3000)]
        self.assertEqual(G.warm_end(G.parse(long_run)[0]), 100)
        self.assertEqual(judged(long_run)[0], "FAIL")

    def test_the_turn_saves_do_not_move_warm_up(self):
        rows = [line(2, kv=16 * min(i + 1, 40) / 40, saves=10 if i == 90 else 0) for i in range(300)]
        self.assertLess(G.warm_end(G.parse(rows)[0]), 45)

    def test_growth_hidden_in_swap(self):
        # RssAnon stays flat while pages go to swap: the engine's total holds both, so "other" grows
        rows = [line(5 + i * 20 / 1024, swap=i * 20 / 1024) for i in range(300)]
        v, out = judged(rows)
        self.assertEqual(v, "FAIL")
        self.assertIn("(swap 0.00 -> 5.84)", out)

    def test_an_engine_without_vmswap_says_so(self):
        v, out = judged([line(2, swap=None) for _ in range(300)], min_slope=0)
        self.assertEqual(v, "PASS")
        self.assertIn("no VmSwap", out)

    def test_a_restart_in_the_middle(self):
        rows = [line(2 + i * 20 / 1024) for i in range(150)] + [START] + [line(2) for _ in range(600)]
        v, out = judged(rows, in_run=True, want=300)
        self.assertEqual(v, "FAIL")
        self.assertIn("the engine restarted during the run", out)
        # a restart with no answer after it is one too
        self.assertEqual(judged(rows[:150] + [START], in_run=True)[0], "FAIL")
        # over a whole log only the last start counts
        v, out = judged(rows)
        self.assertEqual(v, "PASS", out)
        self.assertIn("the last one's lines are judged", out)

    def test_a_restart_before_any_ledger_line_is_still_a_restart(self):
        # (rc2c-nits-141 C6, review finding 7: the engine restarts before any answer completes, so the earlier
        #  start printed no ledger line at all.  seen[0] is then the later start's own list and the old
        #  "the last start is not the first start with lines" check missed the restart.)
        v, out = judged([START, START] + [line(2) for _ in range(300)], in_run=True, want=300)
        self.assertEqual(v, "FAIL")
        self.assertIn("the engine restarted during the run", out)

    def test_a_trailing_start_with_no_lines_judges_the_earlier_start(self):
        # (rc2c-nits-141 C6, review finding 8: standalone judge over a log whose last start mark settled on no
        #  ledger line - another process's start line, a crash at the log's end.  It judges the last start WITH
        #  lines instead of NOT-RUN "0 ledger lines".)
        v, out = judged([line(2) for _ in range(600)] + [START])
        self.assertEqual(v, "PASS", out)
        self.assertIn("the log holds 1 engine start", out)
        self.assertIn("over 600 lines", out)

    def test_a_missing_line_is_no_pass(self):
        v, out = judged(["saguaro batch: slot 1's answer done (stop)\n"], in_run=True, want=300)
        self.assertEqual(v, "FAIL")
        self.assertIn("nothing was judged", out)
        for platform in ("darwin", "win32"):
            v, out = judged([], platform=platform)
            self.assertEqual(v, "NOT-RUN")
            self.assertIn("/proc", out)

    def test_too_few_lines(self):
        self.assertEqual(judged([line(2)] * 200, in_run=True, want=300)[0], "FAIL")     # (the step's answers left none)
        self.assertEqual(judged([line(2)] * 60, in_run=True)[0], "NOT-RUN")             # (a slow host's short soak)

    def test_new_named_holders_are_read(self):
        ln = line(2).replace("the PLE rows 0.00,", "the PLE rows 0.00, the checkpoint pool 3.25,")
        self.assertEqual(G.parse([ln])[0][0]["named"]["checkpoint pool"], 3.25)

    def test_a_sampled_log(self):
        # one line in 60, growing 20 MB an answer
        v, out = judged([line(20 + i * 60 * 20 / 1024) for i in range(40)], every=60)
        self.assertEqual(v, "FAIL")
        self.assertIn("+20.0", out)


REF_SERIES = Path(G.__file__).resolve().parent / "fixtures" / "ram_growth_series.txt"


def ref_series() -> list:
    """The two ledger series of tools/fixtures/ram_growth_series.txt (PLAN-ram-gate-noise-142 step 1's source data): the 300-answer
    run that FAILED the slope rule on noise (+4.75 MB an answer, the level's 4 GiB not crossed), and the
    678-answer level run of the same build, same config."""
    out = []
    for ln in REF_SERIES.read_text(encoding="utf-8").splitlines():
        if not ln.startswith("#"):
            out.append([float(x) for x in ln.split()])
    return out


class RefSeries(unittest.TestCase):
    """The two series of tools/fixtures/ram_growth_series.txt as fixtures: a slope-only FAIL over 300 answers is refused (the step
    carries on to 1000 instead), the level run passes, and leaks over 1000 answers fail."""

    def test_the_failed_run_gets_no_slope_verdict_over_300_answers(self):
        a = ref_series()[0]
        self.assertEqual(len(a), 300)
        v, out = judged([line(x) for x in a], in_run=True, want=300)
        self.assertEqual(v, "NOT-RUN", out)          # (never PASS: over 300 answers this swing fails the
        self.assertIn("300 answers, under the 600", out)   # 2 MB rule 11.9% of the time on a level run)
        # the step's own first-pass figures (min_slope=0, as run reads them): slope only, +4.75 MB
        v, out = judged([line(x) for x in a], in_run=True, want=300, min_slope=0)
        self.assertEqual(v, "FAIL", out)
        self.assertIn("4.75 MB an answer over the last half (limit 2)", out)
        self.assertNotIn("above its value after warm-up (limit", out)

    def test_the_level_run_passes(self):
        b = ref_series()[1]
        self.assertGreaterEqual(len(b), G.SLOPE_MIN_ANSWERS)
        v, out = judged([line(x) for x in b], in_run=True, want=len(b))
        self.assertEqual(v, "PASS", out)             # (level noise passes: the real series, 678 answers)
        self.assertIn(f"{len(b)} answers", out)

    def test_a_real_leak_fails_over_1000_answers(self):
        # rc2's ~20 MB an answer: over the level's 4 GiB and over the 10 MB the step fails at once
        v, out = judged([line(20 + i * 20 / 1024) for i in range(1000)], in_run=True, want=1000)
        self.assertEqual(v, "FAIL", out)
        self.assertIn("above its value after warm-up (limit 4); it grows 20.00 MB an answer over the last half", out)

    def test_a_slow_leak_fails_over_1000_answers(self):
        # 4 MB an answer: 3.5 GiB over the run, under the level's 4 - only the slope rule sees it
        v, out = judged([line(20 + i * 4 / 1024) for i in range(1000)], in_run=True, want=1000)
        self.assertEqual(v, "FAIL", out)
        self.assertIn("it grows 4.00 MB an answer over the last half (limit 2)", out)
        self.assertNotIn("above its value after warm-up (limit", out)

    def test_level_noise_passes_over_1000_answers(self):
        v, out = judged([line(noisy(3.6, i)) for i in range(1000)], in_run=True, want=1000)
        self.assertEqual(v, "PASS", out)

    def test_a_slope_verdict_below_600_answers_is_refused(self):
        # the level rule holds: NOT-RUN with the reason, never PASS - a slope FAIL below the floor is noise too
        v, out = judged([line(noisy(2, i)) for i in range(300)])
        self.assertEqual(v, "NOT-RUN", out)
        self.assertIn("300 answers, under the 600", out)
        v, out = judged([line(noisy(2 + i * 8 / 1024, i)) for i in range(300)])
        self.assertEqual(v, "NOT-RUN", out)          # (8 MB over 300: the step carries on to 1000 instead)
        # a level FAIL below the floor still fails: the level rule reads no slope
        v, out = judged([line(noisy(2 if i < 130 else 7, i)) for i in range(300)])
        self.assertEqual(v, "FAIL", out)
        self.assertIn("above its value after warm-up (limit 4)", out)


class EngineLine(unittest.TestCase):
    def test_the_engine_prints_what_the_judge_reads(self):
        """The format string in batch_stats.hpp, so a reworded line fails here and not as a silent NOT-RUN."""
        src = (Path(G.__file__).resolve().parents[1] / "engines/qfn/include/saguaro_qfn/obs/batch_stats.hpp").read_text(encoding="utf-8")
        fmt = src[src.index("saguaro batch: host RAM ledger:"):]
        fmt = "".join(fmt[:fmt.index("\\n\"")].split('"')[0::2])
        for spec in ("%.2f", "%d", "%zu"):
            fmt = fmt.replace(spec, "7.25" if spec == "%.2f" else "3")
        row = G.parse([fmt])[0][0]
        self.assertEqual((row["total"], row["other"], row["swap"]), (7.25, 7.25, 7.25))
        self.assertEqual(row["named"]["K/V copies"], 7.25)
        self.assertEqual(row["named"]["turn saves"], 7.25)


class Load(unittest.TestCase):
    def test_the_plan_fills_the_pools_first(self):
        for slots, ctx in ((2, 262144), (16, 1 << 20), (1, 32768)):
            p = G.plan(300, slots, ctx, 1)
            self.assertEqual(len(p), 300)
            longs = G.long_convs(slots)
            self.assertGreater(longs, slots)
            self.assertEqual([c for c, _ in p[:longs]], list(range(longs)))
            self.assertTrue(all(t <= ctx // 4 for _, t in p))
            self.assertEqual(p[longs][1], max(t for c, t in p if c is None))
            self.assertGreater(len({t for c, t in p if c is None}), 50)      # (mixed lengths)
            self.assertGreater(sum(c is not None for c, _ in p[longs:]), 50)  # (the long ones reused)
            self.assertLessEqual(G.long_tokens(slots, ctx)[1], ctx // 2)

    def run_step(self, tmp, on_answer, answers=100):
        log = Path(tmp) / "engine.log"
        log.write_text(START + line(50) * 5, encoding="utf-8")        # (before the run: not judged)
        cfg = Path(tmp) / "c.json"
        cfg.write_text(json.dumps({"log": str(log), "parallel": 2, "args": ["--max-context", "262144"]}), encoding="utf-8")
        sys.path.insert(0, str(Path(G.__file__).resolve().parent / "qwen4"))
        import ckpt_reuse_bench as B

        def chat(url, body, key, timeout, cb):
            written = on_answer(body)
            if written is None:                       # the server died: a request error, as run_load sees it
                return {"text": "", "error": "connection refused"}
            with open(log, "a", encoding="utf-8") as f:
                f.write(written)
            return {"text": "ok", "error": None}

        out = io.StringIO()
        with mock.patch.object(B, "stream_chat", chat), mock.patch.object(B, "model_id", lambda *a: "m"), \
                mock.patch.object(G.time, "sleep", lambda s: None), mock.patch.object(G.sys, "platform", "linux"), \
                contextlib.redirect_stdout(out):
            rc = G.main(["run", "--config", str(cfg), "--answers", str(answers)])
        return rc, out.getvalue()

    def test_a_run_judges_its_own_lines_only(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out = self.run_step(t, lambda body: line(2))
        self.assertEqual(rc, 0, out)
        self.assertIn("over 100 lines", out)
        self.assertTrue(out.splitlines()[-1].startswith("ram-growth PASS: "))

    def test_a_run_without_the_line_fails(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out = self.run_step(t, lambda body: "an answer\n")
        self.assertEqual(rc, 1)
        self.assertTrue(out.splitlines()[-1].startswith("ram-growth FAIL: "))

    def test_a_slope_only_fail_carries_on_to_1000(self):
        # the first 300 answers rise 4 MB an answer (only the slope rule fails: the level's 4 GiB is not
        # crossed), the next 700 are level: the recheck's verdict counts - PASS over the 1000
        state = {"n": 0}
        level = 2 + 299 * 4 / 1024

        def on_answer(body):
            i = state["n"]
            state["n"] += 1
            return line(noisy(2 + i * 4 / 1024 if i < 300 else level, i))

        with tempfile.TemporaryDirectory() as t:
            rc, out = self.run_step(t, on_answer, answers=300)
        self.assertEqual(state["n"], 1000, out)          # (the plan's tail: 1000 - 300 more requests)
        self.assertEqual(rc, 0, out)
        note = [ln for ln in out.splitlines() if "carrying on to 1000 answers" in ln]
        self.assertEqual(len(note), 1, out)
        self.assertIn("MB an answer", note[0])           # (both figures printed: the slope ...
        self.assertIn("rose", note[0])                   # ... and the level's rise)
        self.assertIn("+4.", note[0])
        self.assertTrue(out.splitlines()[-1].startswith("ram-growth PASS: "), out)
        self.assertIn("1000 answers", out)

    def test_a_slope_over_10_mb_fails_at_once(self):
        # 12 MB an answer over 300: a real leak's shape - no carrying on, the step fails at once
        state = {"n": 0}

        def on_answer(body):
            i = state["n"]
            state["n"] += 1
            return line(2 + i * 12 / 1024)

        with tempfile.TemporaryDirectory() as t:
            rc, out = self.run_step(t, on_answer, answers=300)
        self.assertEqual(state["n"], 300, out)
        self.assertEqual(rc, 1, out)
        self.assertNotIn("carrying on", out)
        self.assertRegex(out, r"it grows 1[12]\.\d\d MB an answer over the last half \(limit 2\)")   # (two answers may swap lines)

    def test_a_server_that_dies_while_carrying_on_fails(self):
        state = {"n": 0}

        def on_answer(body):
            i = state["n"]
            state["n"] += 1
            return None if i >= 300 else line(2 + i * 4 / 1024)

        with tempfile.TemporaryDirectory() as t:
            rc, out = self.run_step(t, on_answer, answers=300)
        self.assertEqual(rc, 1, out)
        self.assertIn("while carrying on", out)
        self.assertTrue(out.splitlines()[-1].startswith("ram-growth FAIL: "))


class GateStep(unittest.TestCase):
    """PLAN-ram-gate-noise-142 step 3: the gate's ram-growth step must cover the longer (1000 answer) run.
    The step script has no wall-clock limit of its own and neither has the runner (ssh_run sets none), and
    ram_growth.py run's own limits are per request (--timeout, 1800 s) and the model load's (--wait-s):
    carrying on multiplies the answers, not any of those."""

    def test_the_step_script_caps_nothing_the_longer_run_needs(self):
        src = (Path(G.__file__).resolve().parent / "release_gate.py").read_text(encoding="utf-8")
        cmd = [ln for ln in src.splitlines() if "ram_growth.py run" in ln and "--answers" in ln]
        self.assertEqual(len(cmd), 1)
        self.assertNotRegex(cmd[0], r"(^|[\s;|])timeout([\s]|$)")    # (no `timeout N ...` wrapper around it)
        self.assertIn("--answers {a.ram_answers}", cmd[0])
        self.assertIn("--wait-s {a.start_timeout}", cmd[0])
        run = re.search(r"def ssh_run\b.*?return p\.returncode", src, re.S)
        self.assertIsNotNone(run)
        self.assertNotIn("timeout=", run[0])                         # (the runner sets no step time limit either)


if __name__ == "__main__":
    unittest.main()
