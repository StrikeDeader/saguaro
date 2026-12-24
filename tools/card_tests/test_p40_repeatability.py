#!/usr/bin/env python3
"""tools/card_tests/test_p40_repeatability.py - the batch's host-aware card rule, the cards-empty wait's batch
side (PLAN-gate-wait-cards-empty: the helper's own verdicts are tools/gate/test_cards.py's) and G1's prompt set,
CPU only: no server, no card (the dry-run reads the config and starts nothing; the wait's helper call is faked).
Run: python -m unittest tools.card_tests.test_p40_repeatability -v"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p40_repeatability as B   # noqa: E402


class GpuRule(unittest.TestCase):
    def test_paul_refuses_gpu0(self):
        for host in ("paul", "p40"):
            with self.assertRaises(SystemExit) as cm:
                B.gpu_guard({"gpu": [0]}, 1, False, False, host=host)
            self.assertIn("GPU 1 only", str(cm.exception))

    def test_paul_default_host_keeps_the_rule(self):
        with self.assertRaises(SystemExit):
            B.gpu_guard({"gpu": [0]}, 1, False, False)
        self.assertEqual(B.gpu_guard({"gpu": [1]}, 1, False, False), "")

    def test_other_hosts_run_on_the_configs_gpu(self):
        for host, gpu in (("mortar", [0]), ("mangonel", [0, 1, 2, 3]), ("mac", None)):
            cfg = {"gpu": gpu} if gpu is not None else {}
            self.assertEqual(B.gpu_guard(cfg, 1, False, True, host=host), "")


class CardsWait(unittest.TestCase):
    """PLAN-gate-wait-cards-empty: before each run's server starts, the batch waits on the shared helper
    tools/gate/cards.py for the config's cards to empty.  The helper's OWN verdicts are faked in
    tools/gate/test_cards.py; these pin the batch's side of the call - the --gpus it builds from the config, the
    NOTE when the tree has no helper, and the stop when the wait times out.  CPU only: the helper file and the
    subprocess are both faked, nothing runs and no card is read."""

    def test_the_gpus_are_the_configs_own(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "tools" / "gate").mkdir(parents=True)
            (root / "tools" / "gate" / "cards.py").write_text("")
            seen = {}

            class FakeProc:
                returncode = 0

            def fake_run(cmd, **kw):
                seen["cmd"] = cmd
                return FakeProc()

            old_root, old_run = B.ROOT, B.subprocess.run
            B.ROOT, B.subprocess.run = root, fake_run
            try:
                B.cards_wait({"gpu": [0, 1, 2, 3]}, "py", 0)
                self.assertEqual(seen["cmd"][2:6], ["wait", "--gpus", "0,1,2,3", "--below-mib"])
                B.cards_wait({}, "py", 1)                    # no gpu in the config: the run's own card
                self.assertEqual(seen["cmd"][4], "1")
            finally:
                B.ROOT, B.subprocess.run = old_root, old_run

    def test_a_tree_without_the_helper_is_a_note_not_a_stop(self):
        with tempfile.TemporaryDirectory() as td:
            old_root = B.ROOT
            B.ROOT = Path(td)                                 # no tools/gate/cards.py under it
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    B.cards_wait({"gpu": [1]}, "py", 1)       # returns, does not raise
            finally:
                B.ROOT = old_root
            self.assertIn("NOTE", buf.getvalue())

    def test_a_timeout_stops_the_batch(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "tools" / "gate").mkdir(parents=True)
            (root / "tools" / "gate" / "cards.py").write_text("")

            class FakeProc:
                returncode = 1

            old_root, old_run = B.ROOT, B.subprocess.run
            B.ROOT, B.subprocess.run = root, lambda cmd, **kw: FakeProc()
            try:
                with self.assertRaises(SystemExit) as cm:
                    B.cards_wait({"gpu": [1]}, "py", 1)
                self.assertIn("did not empty", str(cm.exception))
            finally:
                B.ROOT, B.subprocess.run = old_root, old_run


class G1Prompts(unittest.TestCase):
    def test_g1_set_is_the_gates_fixed_set_and_deterministic(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gate"))
        import g1
        a, b = B.prompts("g1"), B.prompts("g1")
        self.assertEqual([n for n, _ in a], list(g1.PROMPTS))
        self.assertEqual([B.content_text(t) for _n, t in a], [B.content_text(t) for _n, t in b])
        d = dict(a)
        self.assertGreater(len(d["120k"]), 120000 * 4)
        self.assertGreater(len(d["32k"]), 32000 * 4)
        self.assertTrue(any(p.get("type") == "image_url" for p in d["picture"]))

    def test_rp1_set_unchanged(self):
        self.assertEqual([n for n, _ in B.prompts()], ["p0", "p1", "p2", "p3", "p4"])


class ArmSkip(unittest.TestCase):
    """beta.10's P3 exit: arm B (give path off) on an elastic picture encoder without --vram-elastic - the server
    refuses the picture by design, so the probe is skipped, not a failed run."""
    PIC = [{"type": "image_url", "image_url": {"url": "data:,"}}]

    def cfg(self, arm, **kw):
        c, _ = B.apply_arm({"env": {"SAGUARO_ELASTIC_SLOTS_GIVE": "1"}, "args": [], "vision": {"elastic": True}, **kw},
                           arm)
        return c

    def test_give_off_arms_skip_the_picture(self):
        for arm in ("B", "D"):
            self.assertIn("refuses pictures", B.arm_skip(self.cfg(arm), arm, "picture", self.PIC))
            self.assertEqual(B.arm_skip(self.cfg(arm), arm, "short", "hello"), "")

    def test_the_other_arms_and_configs_ask_it(self):
        for arm in ("A", "C", "E"):
            self.assertEqual(B.arm_skip(self.cfg(arm), arm, "picture", self.PIC), "")
        self.assertEqual(B.arm_skip(self.cfg("B", vram_elastic=True), "B", "picture", self.PIC), "")
        c = self.cfg("B")
        c["args"] += ["--vram-elastic"]
        self.assertEqual(B.arm_skip(c, "B", "picture", self.PIC), "")
        c = self.cfg("B")
        c["vision"] = {"elastic": False}
        self.assertEqual(B.arm_skip(c, "B", "picture", self.PIC), "")

    def test_the_report_names_the_skip(self):
        import p40_repeatability_report as R
        runs = [{"arm": "B", "run": 1, "probes": [{"p": "short", "sha": "a", "text": "x"}],
                 "skipped": [{"p": "picture", "why": "no room"}]}]
        self.assertIn("skipped: arm B prompt picture - no room", R.render(runs))


class DryRun(unittest.TestCase):
    def run_main(self, host, gpu, extra=()):
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "c.json"
            cfg.write_text(json.dumps({"gpu": gpu, "exe": "/x/saguaro-qfn"}))
            argv = ["--dry-run", "--out", str(Path(td) / "out"), "--host", host, *extra]
            old = os.environ.get("CFG")
            os.environ["CFG"] = str(cfg)
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    rc = B.main(argv)
            finally:
                if old is None:
                    os.environ.pop("CFG", None)
                else:
                    os.environ["CFG"] = old
            return rc, buf.getvalue()

    def test_mortar_dry_run_on_gpu0(self):
        rc, out = self.run_main("mortar", [0], ("--prompt-set", "g1"))
        self.assertEqual(rc, 0)
        self.assertIn("the config's gpu [0]", out)
        for name in ("short", "32k", "120k", "picture"):
            self.assertIn(f"  {name}: ", out)

    def test_mangonel_dry_run_on_four_cards(self):
        rc, out = self.run_main("mangonel", [0, 1, 2, 3], ("--prompt-set", "g1"))
        self.assertEqual(rc, 0)
        self.assertIn("the config's gpu [0, 1, 2, 3]", out)

    def test_paul_dry_run_still_refuses_gpu0(self):
        with self.assertRaises(SystemExit) as cm:
            self.run_main("paul", [0], ("--prompt-set", "g1"))
        self.assertIn("never GPU 0", str(cm.exception))


def _scratch_root():
    """Temp files stay under the worktree's git-ignored scratch/ (the run rules), never the system temp."""
    here = Path(__file__).resolve().parent
    scratch = here.parent.parent / "scratch"
    scratch.mkdir(exist_ok=True)
    return str(scratch)


class NoStaleResume(unittest.TestCase):
    """PLAN-g1-no-stale-resume: the 12-22 incident.  G1 resumed /opt/llm/.cache/saguaro-p3-exit/g1/runs.jsonl
    holding arm A's five 12-19 runs - beta.10, before the PSI fix 594668d2b - so beta.16 was judged FAIL on
    numbers that were not its own.  The batch now stamps every line with its own tree / config / build and moves
    anything else aside.  CPU only: --dry-run reads the config and the runs.jsonl and starts nothing."""

    def setUp(self):
        self.dir = Path(_scratch_root()) / ("rp1-no-stale-%d" % os.getpid())
        if self.dir.exists():
            shutil.rmtree(self.dir)
        (self.dir / "out").mkdir(parents=True)
        self.cfg = self.dir / "c.json"
        self.cfg.write_text(json.dumps({"gpu": [0], "exe": "/x/saguaro-qfn"}), encoding="utf-8")
        self.addCleanup(shutil.rmtree, self.dir, True)

    def run_main(self, *extra):
        argv = ["--dry-run", "--out", str(self.dir / "out"), "--host", "mortar", *extra]
        old = os.environ.get("CFG")
        os.environ["CFG"] = str(self.cfg)
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc = B.main(argv)
        finally:
            if old is None:
                os.environ.pop("CFG", None)
            else:
                os.environ["CFG"] = old
        return rc, buf.getvalue()

    def stamp(self, **over):
        st = B.BS.batch_stamp(self.cfg, {"exe": "/x/saguaro-qfn"})
        st.update(over)
        return st

    def write_runs(self, *lines):
        (self.dir / "out" / "runs.jsonl").write_text("".join(l + "\n" for l in lines), encoding="utf-8")

    def run_line(self, arm, run, stamp):
        return json.dumps({"arm": arm, "run": run, "stamp": stamp, "probes": []})

    def test_another_trees_runs_are_not_resumed(self):
        """beta.10's five runs sit in the folder; beta.16 must not resume around them."""
        self.write_runs(*[self.run_line("A", i, self.stamp(tree="a" * 40)) for i in range(1, 6)])
        rc, out = self.run_main()
        self.assertEqual(rc, 0)
        self.assertIn("fresh: all 5 recorded run(s)", out)
        self.assertIn("to run: 25", out)          # every (arm, run) is still to do
        self.assertEqual(len((self.dir / "out" / "runs.jsonl").read_text().splitlines()), 5)

    def test_its_own_runs_are_resumed(self):
        st = self.stamp()
        self.write_runs(*[self.run_line("A", i, st) for i in range(1, 4)])
        rc, out = self.run_main()
        self.assertEqual(rc, 0)
        self.assertIn("resumed 3 run(s) from this tree", out)
        self.assertIn("runs already in runs.jsonl: 3; to run: 22", out)

    def test_a_line_with_no_stamp_is_not_resumed(self):
        """A batch that did not know its identity cannot be vouched for (the 12-19 lines' shape)."""
        self.write_runs(json.dumps({"arm": "A", "run": 1, "probes": []}))
        rc, out = self.run_main()
        self.assertEqual(rc, 0)
        self.assertIn("fresh:", out)
        self.assertIn("to run: 25", out)

    def test_fresh_sets_every_line_aside_even_its_own(self):
        st = self.stamp()
        self.write_runs(self.run_line("A", 1, st), self.run_line("A", 2, st))
        rc, out = self.run_main("--fresh")
        self.assertEqual(rc, 0)
        self.assertIn("fresh:", out)
        self.assertIn("to run: 25", out)

    def test_a_dry_run_moves_nothing(self):
        self.write_runs(self.run_line("A", 1, self.stamp(tree="a" * 40)))
        self.run_main()
        self.assertEqual(len((self.dir / "out" / "runs.jsonl").read_text().splitlines()), 1)
        self.assertFalse((self.dir / "out" / "stale").exists())

    def test_a_run_moves_its_lines_and_folders_aside(self):
        """Not a dry run: the stale lines and their arm<arm>-run<run> folders leave runs.jsonl for real."""
        self.write_runs(self.run_line("A", 1, self.stamp(tree="a" * 40)),
                        self.run_line("A", 2, self.stamp()))
        (self.dir / "out" / "armA-run1").mkdir()
        (self.dir / "out" / "armA-run1" / "serve.log").write_text("x", encoding="utf-8")
        st = self.stamp()
        info = B.BS.split_runs(self.dir / "out" / "runs.jsonl", st,
                               run_dir=lambda ln: self.dir / "out" / ("arm%s-run%s" % (ln["arm"], ln["run"])))
        self.assertEqual((info["kept"], info["moved"]), (1, 1))
        self.assertEqual(len((self.dir / "out" / "runs.jsonl").read_text().splitlines()), 1)
        self.assertFalse((self.dir / "out" / "armA-run1").exists())
        self.assertTrue(Path(info["aside"], "armA-run1").is_dir())

    def test_the_table_says_what_the_batch_did(self):
        import p40_repeatability_report as R
        runs = [{"arm": "A", "run": 1, "probes": [{"p": "p0", "sha": "a", "text": "OK"}]}]
        note = "resumed 1 run(s) from this tree"
        self.assertEqual(R.render(runs, resume=note).splitlines()[0], note)
        self.assertEqual(R.render(runs).splitlines()[0], "arm   prompt  runs  identical  distinct  "
                                                         "first-diff  vs-C differ  vs-C first  tokens")


if __name__ == "__main__":
    unittest.main()
