"""tools/test_speed_kl_fake_engine.py - issue #52: the measuring tools against a fake engine (no card, no
GPU, no model).  speed.py's sweep gets its figures from BRA / BDONE (not GEN / DONE), --record writes a row,
a sweep whose lines carry no figures says so instead of recording nothing silently, and kl.py compare
--record writes a row naming the reference folder (its ref argument was rebound to the loaded results, so
record_measurement got a dict where it expects a path).  Temp files stay under scratch/.

    python -m unittest tools.test_speed_kl_fake_engine -v
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tools" / "qfn")]
import setting_measurements as SM  # noqa: E402
import kl  # noqa: E402
import speed  # noqa: E402

SCRATCH = ROOT / "scratch"

FAKE_ENGINE = r'''#!/usr/bin/env python3
import os, sys
print("INFO engine=fake", flush=True)
print("READY 4096 stop", flush=True)
nofig = bool(os.environ.get("FAKE_NO_FIGURES"))
badbdone = bool(os.environ.get("FAKE_BAD_BDONE"))
for line in sys.stdin:
    f = line.split()
    if not f:
        continue
    if f[0] == "QUIT":
        break
    if f[0] == "GEN":
        print("ERR GEN refused: --serve answers in batch slots", flush=True)
        continue
    if f[0] != "BGEN":
        continue
    n = int(f[1])
    ids = [int(x) for x in f[-1].split(",")]
    print("BPLACE 0 new none", flush=True)
    print("BQ 0 1", flush=True)
    if nofig:
        print(f"BRA 0 1 prompt={len(ids)} reused=0 read_ms=0.0 wait_ms=0.0", flush=True)
    else:
        print(f"BRA 0 1 prompt={len(ids) + 2} reused=2 read_ms=100.0 wait_ms=5.0", flush=True)  # prompt != len(ids)
    for i in range(n):
        print(f"BT 0 {100 + i}", flush=True)
    if badbdone:
        print(f"BDONE 0 {n} stop not-a-number", flush=True)
    else:
        print(f"BDONE 0 {n} stop 0.0" if nofig else f"BDONE 0 {n} stop 50.0 40 50 2 4", flush=True)
'''


def workdir():
    SCRATCH.mkdir(exist_ok=True)
    return tempfile.TemporaryDirectory(dir=str(SCRATCH))


class SpeedFakeEngine(unittest.TestCase):
    def run_sweep(self, tmp, extra=None, nofig=False, badbdone=False):
        fake = Path(tmp) / "fake-engine"
        fake.write_text(FAKE_ENGINE, encoding="utf-8")
        fake.chmod(0o755)
        env = {}
        if nofig:
            env["FAKE_NO_FIGURES"] = "1"
        if badbdone:
            env["FAKE_BAD_BDONE"] = "1"
        cfg = {"exe": str(fake), "args": [], "env": env}
        cfg_path = Path(tmp) / "cfg.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        set_path = Path(tmp) / "set.json"
        set_path.write_text(json.dumps({"prompts": [{"ids": list(range(200))}]}), encoding="utf-8")
        out = Path(tmp) / "sweep.json"
        record = Path(tmp) / "measurements.json"
        record.write_text(json.dumps(SM.empty()), encoding="utf-8")
        argv = [sys.executable, "--config", str(cfg_path), "--set", str(set_path),
                "--out", str(out), "--depths", "4", "--decode", "3",
                "--record", str(record), "--record-setting", "mtp", "--record-value", "on",
                "--record-card", "sm_61"] + (extra or [])
        with mock.patch.object(speed, "vram_used_mib", return_value=float("nan")), \
                mock.patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
            return speed.main(), out, record

    def test_engine_cmd_starts_with_batch_1(self):
        cmd = speed.engine_cmd({"exe": "x", "args": ["--pack", "p", "--batch", "4"]}, "cfg.json", [])
        self.assertEqual(cmd.count("--batch"), 1)
        self.assertEqual(cmd[cmd.index("--batch") + 1], "1")

    def test_engine_cmd_drops_a_batch_equals_form_too(self):
        # (--batch=4 slipped past the separate-form strip: the config's batch sat next to the pinned --batch 1)
        cmd = speed.engine_cmd({"exe": "x", "args": ["--pack", "p", "--batch=4"]}, "cfg.json", [])
        self.assertEqual([a for a in cmd if a.startswith("--batch")], ["--batch"])
        self.assertEqual(cmd[cmd.index("--batch") + 1], "1")

    def test_the_sweep_gives_figures_and_records_a_row(self):
        with workdir() as tmp:
            rc, out, record = self.run_sweep(tmp)
            self.assertEqual(rc, 0)
            res = json.loads(out.read_text())
            self.assertEqual(len(res["runs"]), 1)
            run = res["runs"][0]
            self.assertEqual(run["prompt"], 4)             # len(ids), as sent
            self.assertEqual(run["prompt_tokens"], 6)      # BRA's own prompt=
            self.assertEqual(run["prompt_tok_s"], 40.0)   # (6 - 2 reused) over BRA's read_ms 100
            self.assertEqual(run["decode_tok_s"], 60.0)   # BDONE's 3 tokens over 50 ms
            self.assertEqual((run["hits"], run["lookups"]), (40, 50))
            self.assertEqual(run["drafts"], [2, 4])
            rows = SM.load(record)["measurements"]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["speed"], "prompt read 40.0 tok/s; decode 60.00 tok/s")
            self.assertEqual(rows[0]["setting"], "mtp")

    def test_a_malformed_bdone_is_surfaced_in_the_run_record(self):
        with workdir() as tmp:
            rc, out, record = self.run_sweep(tmp, badbdone=True)
            self.assertEqual(rc, 0)
            run = json.loads(out.read_text())["runs"][0]
            self.assertEqual(run["bdone_malformed"], "BDONE 0 3 stop not-a-number")
            self.assertNotIn("decode_tok_s", run)
            self.assertEqual(run["prompt_tok_s"], 40.0)   # BRA's figures still land

    def test_a_sweep_without_figures_says_why(self):
        with workdir() as tmp:
            with self.assertRaises(SystemExit) as caught:
                self.run_sweep(tmp, nofig=True)
            self.assertIn("no run with a tok/s figure", str(caught.exception))


class KlGreedyRun(unittest.TestCase):
    def test_greedy_records_the_token_not_the_slot(self):
        # BT <slot> <token>: recording split()[1] booked the slot (0) as every token.
        with workdir() as tmp:
            fake = Path(tmp) / "fake-engine"
            fake.write_text(FAKE_ENGINE, encoding="utf-8")
            fake.chmod(0o755)
            cfg_path = Path(tmp) / "cfg.json"
            cfg_path.write_text(json.dumps({"exe": str(fake), "args": []}), encoding="utf-8")
            set_path = Path(tmp) / "set.json"
            set_path.write_text(json.dumps({"short_read": 8,
                                            "prompts": [{"name": "p1", "ids": [11, 22, 33, 44, 55], "scored": 2}]}),
                                encoding="utf-8")
            out = Path(tmp) / "run"
            a = type("A", (), {"config": str(cfg_path), "set": str(set_path), "out": str(out),
                               "env": None, "pid_file": None, "dry_run": False, "only": None,
                               "greedy": 3, "greedy_only": True, "arg": []})()
            with redirect_stdout(io.StringIO()):
                self.assertEqual(kl.cmd_run(a), 0)
            meta = json.loads((out / "meta.json").read_text())
            self.assertEqual(meta["greedy"][0]["name"], "p1")
            self.assertEqual(meta["greedy"][0]["tokens"], [100, 101, 102])


class KlCompareRecord(unittest.TestCase):
    ROW = "0\t5\t-0.5\t5\t-0.5\t1\t-9.0\t-0.4\t5:-0.5\t3:-1.5"

    def write_run(self, folder, name="p1"):
        d = Path(folder)
        d.mkdir(parents=True, exist_ok=True)
        (d / "meta.json").write_text(json.dumps({"prompts": [{"name": name, "first_line": 0,
                                                               "end_line": 1, "first": "first.0"}]}),
                                     encoding="utf-8")
        (d / "logpos.tsv").write_text(self.ROW + "\n", encoding="utf-8")
        return d

    def test_compare_record_writes_a_row_with_the_folder_s_name(self):
        with workdir() as tmp:
            ref = self.write_run(Path(tmp) / "ref-dir")
            run = self.write_run(Path(tmp) / "run-a")
            record = Path(tmp) / "measurements.json"
            record.write_text(json.dumps(SM.empty()), encoding="utf-8")
            a = type("A", (), {"ref": str(ref), "runs": [str(run)], "prompts": False, "json": None,
                               "floor": None, "record": str(record), "record_setting": "mtp",
                               "record_value": "on", "record_run": None, "record_card": "sm_61",
                               "record_model": None, "record_quant": None, "record_workload": None,
                               "record_who": "us", "record_note": None})()
            with redirect_stdout(io.StringIO()):
                self.assertEqual(kl.cmd_compare(a), 0)
            rows = SM.load(record)["measurements"]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["source"], f"run: tools/qfn/kl.py compare {ref} run-a")
            self.assertIn("against ref-dir", rows[0]["note"])


if __name__ == "__main__":
    unittest.main()
