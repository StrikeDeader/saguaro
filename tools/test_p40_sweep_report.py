#!/usr/bin/env python3
"""tools/test_p40_sweep_report.py - PLAN-t3-p40-sweep-position step 3, no card and no model: the P40 sweep's
table (tools/card_tests/p40_sweep.sh --report-only, which reads runs.jsonl and exits before the card guard, the
config and llama-swap) must refuse a delta that is only a SEQUENCE-POSITION effect.  Night 2 (ref/run2-runs.jsonl)
recorded one identical card state on all 72 runs and yet alternated ~12.6 / ~22 tok/s run after run, so every
switch's +37% / -13% - and the NOISE arm's +76.8% "noise floor" - measured which arm of the pair won the coin
flip, not the switch.  Synthetic runs.jsonl files here drive that exact shape and the table must answer:

  * a sweep whose figures alternate fast/slow gives NO delta at all (every pair dropped as "speed"), flags the
    alternation and the run-order bias, and reports no inflated noise floor;
  * a switch whose arms pair WITHIN each cluster keeps its delta (+20% stays +20%) and is not flagged;
  * a single-cluster sweep gets no speed machinery at all;
  * pre-state (night 1 style, no gpu_state) lines are still read and still get their delta.

    /opt/llm/saguaro/.venv/bin/python tools/test_p40_sweep_report.py    (or python3; needs bash)"""
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SWEEP = ROOT / "tools" / "card_tests" / "p40_sweep.sh"
SCRATCH = ROOT / "scratch" / ("test-p40-sweep-report-%d" % os.getpid())

CARD = {"clocks.sm": "1531", "clocks.mem": "3615", "clocks.max.sm": "1531", "clocks.max.mem": "3615",
        "performance_state": "P0", "power.limit": "250.00",
        "clocks_throttle_reasons.active": "0x0000000000000000"}


def run_figs(dec0, ratio=1.0):
    """a fig block whose three reported columns all carry the same ratio against the pair's other arm."""
    return {"dec_0": round(dec0, 2), "dec_8192": round(dec0 * ratio, 2), "read_8192": round(250 * ratio, 2)}


def rec(sw, pair, arm, dec0, ratio=1.0, ident="0123456789abcdef", state=True):
    r = {"switch": sw, "pair": pair, "arm": arm, "fig": run_figs(dec0, ratio), "gate": "bitwise",
         "ident": ident, "gpu": "1:Tesla P40",
         "ts": "2026-12-01T%02d:00:00Z" % (8 + len(str(pair)) % 10)}
    if state:
        r["gpu_state"] = {"before": CARD, "during": CARD, "after": CARD}
    return r


@unittest.skipIf(os.name == "nt", "the table is p40_sweep.sh --report-only under bash; Windows' bash is the "
                 "WSL stub - with no distribution installed, every call ends in its store message")
class ReportTest(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(SCRATCH, ignore_errors=True)

    def table(self, name, records):
        """write synthetic runs.jsonl under scratch/, report it the way the sweep does, return the table text."""
        out = SCRATCH / name
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "runs.jsonl", "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        env = dict(os.environ, PYTHON=sys.executable)
        p = subprocess.run(["bash", str(SWEEP), "--report-only", "--out", str(out.relative_to(ROOT))],
                           capture_output=True, text=True, timeout=120, cwd=str(ROOT), env=env)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return p.stdout

    @staticmethod
    def row(out, sw):
        for line in out.splitlines():
            if line.startswith(sw):
                return line
        return None

    def test_alternating_figures_produce_no_delta(self):
        """the night 2 shape: one card state everywhere, dec_0 alternating slow/fast, pairs (off, on) = (S, F).
        No pair may produce a delta, the alternation and the arm bias must be named, and the noise floor may
        not be the artifact (night 2 printed +76.8% for unset-against-unset)."""
        recs = []
        for p in (1, 2):
            recs += [rec("NOISE", p, "off", 12.5), rec("NOISE", p, "on", 22.1)]
            recs += [rec("SAGUARO_ATTN_V3=1", p, "off", 12.6), rec("SAGUARO_ATTN_V3=1", p, "on", 22.5)]
        out = self.table("alternating", recs)
        for sw in ("NOISE", "SAGUARO_ATTN_V3=1"):
            line = self.row(out, sw)
            self.assertIsNotNone(line, out)
            self.assertIn("0/2 same! 2 speed", line)          # no usable pair, two dropped for the speed split
            self.assertNotIn("%", line)                       # ... and therefore not a single delta, no floor
            self.assertIn("off 2 + on 2", line)               # the runs are there, only the deltas are refused
        self.assertIn("SEQUENCE ALTERNATION", out)
        self.assertIn("RUN-ORDER BIAS", out)
        self.assertIn("     " + "SAGUARO_ATTN_V3=1".ljust(26) + " on arm fast 2/2 pairs, off arm fast 0/2", out)
        self.assertNotIn("SIGN-SPLIT", out)

    def test_same_state_pairs_keep_a_real_delta(self):
        """a switch whose arms pair WITHIN each cluster keeps its +20% and is NOT a run-order artefact; the
        NOISE arm's same-state pair is what the noise floor is then computed from."""
        recs = [rec("NOISE", 1, "off", 22.0), rec("NOISE", 1, "on", 22.0),
                rec("SAGUARO_X=1", 1, "off", 12.0), rec("SAGUARO_X=1", 1, "on", 14.4),
                rec("SAGUARO_X=1", 2, "off", 22.0), rec("SAGUARO_X=1", 2, "on", 26.4)]
        out = self.table("same-state", recs)
        line = self.row(out, "SAGUARO_X=1")
        self.assertIn("2/2 same", line)
        self.assertIn("+20.0%", line)                          # slow-state pair and fast-state pair agree
        self.assertIn("every switch ran the same fast/slow split", out)
        self.assertNotIn("SEQUENCE ALTERNATION", out)
        self.assertNotIn("RUN-ORDER BIAS", out)

    def test_single_cluster_sweep_gets_no_speed_machinery(self):
        """an ordinary sweep (one speed cluster) must read exactly as before: no split, no flag, delta shown."""
        recs = [rec("NOISE", 1, "off", 20.0), rec("NOISE", 1, "on", 20.1),
                rec("SAGUARO_Y=1", 1, "off", 20.0), rec("SAGUARO_Y=1", 1, "on", 21.0)]
        out = self.table("single-cluster", recs)
        line = self.row(out, "SAGUARO_Y=1")
        self.assertIn("+5.0%", line)
        self.assertIn("1/1 same", line)
        self.assertNotIn("speed", line)
        self.assertNotIn("sequence-position check", out)

    def test_pre_state_lines_are_still_read(self):
        """night 1 style lines (no gpu_state at all) still pair and still report their delta, marked unrecorded."""
        recs = [rec("SAGUARO_Z=1", 1, "off", 20.0, state=False), rec("SAGUARO_Z=1", 1, "on", 22.0, state=False)]
        out = self.table("pre-state", recs)
        line = self.row(out, "SAGUARO_Z=1")
        self.assertIn("no card state", line)
        self.assertIn("+10.0%", line)

    def test_missing_runs_file_is_said_not_faked(self):
        out = SCRATCH / "empty"
        out.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, PYTHON=sys.executable)
        p = subprocess.run(["bash", str(SWEEP), "--report-only", "--out", str(out.relative_to(ROOT))],
                           capture_output=True, text=True, timeout=120, cwd=str(ROOT), env=env)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("(no runs yet", p.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
