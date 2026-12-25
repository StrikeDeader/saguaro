"""tools/test_ram_growth.py - the ram-growth judge on made-up ledger lines, and its load's plan.  No engine, no GPU.

    python -m unittest test_ram_growth      # from tools/
"""
import contextlib
import io
import json
import random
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
    verdict, out = G.judge(G.parse(lines), **kw)
    return verdict, "\n".join(out)


def noisy(level, i) -> float:
    return level + random.Random(i).uniform(-0.15, 0.15)


class Judge(unittest.TestCase):
    def test_flat_passes(self):
        v, out = judged([START] + [line(noisy(1.5, i)) for i in range(300)], in_run=True, want=300)
        self.assertEqual(v, "PASS", out)
        self.assertIn("RssAnon + VmSwap", out)
        self.assertIn("K/V copies 16.00 -> 16.00", out)

    def test_warm_up_then_flat_passes(self):
        # "other" climbs 8 GiB while the known pools fill, then stays
        rows = [line(noisy(1.5 + 8 * min(i, 60) / 60, i), kv=16 * min(i + 1, 60) / 60) for i in range(300)]
        v, out = judged(rows, in_run=True, want=300)
        self.assertEqual(v, "PASS", out)

    def test_steady_growth_fails_on_the_slope(self):
        # 8 MB an answer: under the level's 4 GiB over 300 answers
        v, out = judged([line(noisy(21 + i * 8 / 1024, i)) for i in range(300)], in_run=True, want=300)
        self.assertEqual(v, "FAIL")
        self.assertIn("MB an answer over the last half (limit 2)", out)
        self.assertNotIn("above its value after warm-up (limit", out)
        # rc2 on mortar, ~20 MB an answer: both rules
        v, out = judged([line(noisy(21 + i * 20 / 1024, i)) for i in range(300)], in_run=True, want=300)
        self.assertIn("above its value after warm-up (limit 4); it grows", out)

    def test_growth_just_over_and_under_the_slope_limit(self):
        for mb, want in ((1.5, "PASS"), (2.5, "FAIL")):
            v, out = judged([line(noisy(2 + i * mb / 1024, i)) for i in range(300)])
            self.assertEqual(v, want, out)

    def test_a_jump_that_stays_fails_on_the_level(self):
        v, out = judged([line(noisy(2 if i < 130 else 7, i)) for i in range(300)])
        self.assertEqual(v, "FAIL")
        self.assertIn("above its value after warm-up (limit 4)", out)

    def test_a_short_spike_is_not_growth(self):
        v, out = judged([line(noisy(9 if 200 <= i < 205 else 2, i)) for i in range(300)])
        self.assertEqual(v, "PASS", out)

    def test_growth_can_not_pass_as_a_long_warm_up(self):
        # the known pools never settle: warm-up still ends at a third, and at 100 answers in a long run
        rows = [line(2 + i * 20 / 1024, kv=1 + i * 0.05) for i in range(300)]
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
        v, out = judged([line(2, swap=None) for _ in range(300)])
        self.assertEqual(v, "PASS")
        self.assertIn("no VmSwap", out)

    def test_a_restart_in_the_middle(self):
        rows = [line(2 + i * 20 / 1024) for i in range(150)] + [START] + [line(2) for _ in range(150)]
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
        v, out = judged([line(2) for _ in range(300)] + [START])
        self.assertEqual(v, "PASS", out)
        self.assertIn("the log holds 1 engine start", out)
        self.assertIn("over 300 lines", out)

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
            with open(log, "a", encoding="utf-8") as f:
                f.write(on_answer(body))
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


if __name__ == "__main__":
    unittest.main()
