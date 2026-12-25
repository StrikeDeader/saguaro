#!/usr/bin/env python3
"""tools/test_p40_sweep_stamp.py - the no-stale-resume rule on the two bash sweeps that resume from a
runs.jsonl (PLAN-g1-no-stale-resume), CPU only: no card, no server, no GPU.  Run:
/opt/llm/saguaro/.venv/bin/python tools/test_p40_sweep_stamp.py   (or python3; needs bash)

The rule itself is tools/card_tests/batch_stamp.py's, pinned by tools/card_tests/test_batch_stamp.py; what is
pinned here is the sweeps' side of it - the two places a resume happens outside the G1 batch:

  * tools/card_tests/p40_sweep.sh and tools/card_tests/minp_sweep.sh both skip a run whose (switch, pair, arm)
    / (arm, round, phase) is already in runs.jsonl.  They now stamp every line with the tree, the config and the
    engine build that recorded it, move the lines of ANOTHER tree, config or build - and every line under
    FRESH=1 - under <out>/stale/<time>/ before the first run, and only skip a run whose line is this sweep's
    own.  The 12-22 incident is the reason: a resumable batch picked up runs another build had recorded and
    judged the new build on them.
  * a tree without tools/card_tests/batch_stamp.py cannot stamp: the sweep says so in a NOTE rather than
    resuming blind (and FRESH=1 is the way to start over).

The two functions under test are taken from the shipped scripts and run in bash, as the sweep's own disk /
report / split tests do - so what runs here is what runs on the card boxes.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRATCH = ROOT / "scratch" / ("test-p40-sweep-stamp-%d" % os.getpid())
sys.path.insert(0, str(ROOT / "tools" / "card_tests"))
import batch_stamp as BS   # noqa: E402  (the rule's one source - the sweeps call its CLI)

SWEEPS = {"p40_sweep": ROOT / "tools" / "card_tests" / "p40_sweep.sh",
          "minp_sweep": ROOT / "tools" / "card_tests" / "minp_sweep.sh"}
KEYS = {"p40_sweep": ("switch", "pair", "arm"), "minp_sweep": ("arm", "round", "phase")}
VALUES = {"p40_sweep": ("SAGUARO_X=1", 1, "on"), "minp_sweep": ("off", 1, "solo")}


def script_text(name):
    return SWEEPS[name].read_text(encoding="utf-8")


def bash_fn(name, fn):
    """the named function's exact text, taken from the script so the harness runs the shipped code."""
    m = re.search(r"^%s\(\) \{.*?^\}" % re.escape(fn), script_text(name), re.M | re.S)
    assert m, "no %s() in %s" % (fn, SWEEPS[name].name)
    return m.group(0)


def harness(name, fns, setup, call):
    """bash with the named script functions sourced, `setup` lines run first, then `call`."""
    body = ("set -u -o pipefail\n" + "\n".join(bash_fn(name, f) for f in fns) + "\n" + setup + "\n" + call)
    return subprocess.run(["bash", "-c", body], capture_output=True, text=True, timeout=60, cwd=str(ROOT))


def stamp_for(cfg):
    return BS.batch_stamp(cfg, {"exe": "/x/saguaro-qfn"})


@unittest.skipIf(os.name == "nt", "the resume rule runs under bash, from the shipped sweep scripts; Windows' "
                 "bash is the WSL stub - with no distribution installed, every call ends in its store message")
class SweepResume(unittest.TestCase):
    """One sweep's resume: stamped_batch() at the start, already_ran() per run."""

    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, SCRATCH, True)
        self.dir = SCRATCH / self._testMethodName
        self.cfg = self.dir / "c.json"
        self.runs = self.dir / "runs.jsonl"
        self.reset()

    def reset(self):
        """A clean folder for one sweep: the config stays, the batch's own files go."""
        if self.dir.exists():
            shutil.rmtree(self.dir)
        self.dir.mkdir(parents=True)
        self.cfg.write_text(json.dumps({"gpu": [0], "exe": "/x/saguaro-qfn"}), encoding="utf-8")

    def setup_lines(self, name, fresh="0", python="python3", stamp=""):
        return (f"PYTHON={python}\nRUNS={self.runs}\nCFG_SRC={self.cfg}\nSTAMP_JSON='{stamp}'\n"
                f"FRESH={fresh}\n# {', '.join(KEYS[name])}\n")

    def row(self, name, values, stamp):
        r = dict(zip(KEYS[name], values))
        if stamp is not None:
            r["stamp"] = stamp
        return r

    def write(self, *rows):
        self.runs.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def kept(self):
        return [json.loads(x) for x in self.runs.read_text().splitlines() if x.strip()]

    # ---- the tests -----------------------------------------------------------------------------------------
    def test_each_sweep_moves_another_trees_runs_aside(self):
        for name in SWEEPS:
            with self.subTest(sweep=name):
                self.reset()
                st = stamp_for(self.cfg)
                self.write(self.row(name, VALUES[name], st),
                           self.row(name, ("SAGUARO_X=1", 2, "on") if name == "p40_sweep" else ("off", 2, "solo"),
                                    dict(st, tree="z" * 40)))
                r = harness(name, ["stamped_batch", "already_ran"], self.setup_lines(name), "stamped_batch\n")
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(len(self.kept()), 1, self.kept())
                self.assertIn("resumed 1 run(s) from this tree", r.stdout)
                self.assertTrue((self.dir / "stale").is_dir())

    def test_each_sweep_moves_everything_aside_under_fresh(self):
        for name in SWEEPS:
            with self.subTest(sweep=name):
                self.reset()
                self.write(self.row(name, VALUES[name], stamp_for(self.cfg)))
                r = harness(name, ["stamped_batch", "already_ran"], self.setup_lines(name, fresh="1"),
                            "stamped_batch\n")
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertIn("fresh:", r.stdout)
                self.assertEqual(self.kept(), [])
                self.assertTrue((self.dir / "stale").is_dir())

    def test_already_ran_only_skips_this_sweeps_own_run(self):
        for name in SWEEPS:
            with self.subTest(sweep=name):
                self.reset()
                st = stamp_for(self.cfg)
                self.write(self.row(name, VALUES[name], st),
                           self.row(name, VALUES[name], dict(st, config="f" * 16)),
                           self.row(name, VALUES[name], None))
                call = "already_ran %s && echo KEPT || echo RERUN\n" % " ".join(str(v) for v in VALUES[name])
                own = harness(name, ["already_ran"], self.setup_lines(name), call)
                self.assertEqual(own.stdout.strip().splitlines()[-1], "KEPT", own.stdout + own.stderr)
                other = harness(name, ["already_ran"],
                                self.setup_lines(name, stamp=json.dumps(dict(st, tree="z" * 40))), call)
                self.assertEqual(other.stdout.strip().splitlines()[-1], "RERUN", other.stdout + other.stderr)

    def test_a_tree_without_the_helper_says_so_and_resumes_blind(self):
        """The NOTE is the honest answer: a sweep that cannot stamp its runs cannot tell whose they are."""
        for name in SWEEPS:
            with self.subTest(sweep=name):
                self.reset()
                self.write(self.row(name, VALUES[name], stamp_for(self.cfg)))
                r = harness(name, ["stamped_batch"], self.setup_lines(name, python="/nonexistent/python"),
                            "stamped_batch\n")
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertIn("NOTE", r.stdout)
                self.assertIn("batch_stamp.py did not run", r.stdout)
                self.assertEqual(len(self.kept()), 1)          # nothing moved: the sweep left it alone

    def test_the_shipped_scripts_carry_the_rule(self):
        for name in SWEEPS:
            with self.subTest(sweep=name):
                text = script_text(name)
                self.assertIn("tools/card_tests/batch_stamp.py stamp", text)
                self.assertIn("tools/card_tests/batch_stamp.py split", text)
                self.assertIn('"stamp": stamp', text)          # every recorded line carries the identity
                self.assertNotIn('rm -f "$RUNS"', text)        # FRESH moves aside now, it never deletes


if __name__ == "__main__":
    unittest.main()