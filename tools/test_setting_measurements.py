"""tools/test_setting_measurements.py - data/setting-measurements.json and the ONE writer that appends to
it (PLAN-settings-quality-page-2 items 1 and 2): the schema the file carries, the row's shape ("missing is
'not measured', never a guess"), append_row's guard against a row that would make the table unreadable and
against a table it cannot read, and the three measuring tools' --record option fed a FAKE result - no card,
no engine, no server, nothing outside scratch/.

    python3 -m unittest tools.test_setting_measurements -v
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setting_measurements as SM  # noqa: E402

SCRATCH = ROOT / "scratch" / "test_setting_measurements"


def fake_kl_result(kl=0.004217, top1=0.9951, positions=12015):
    """A tools/qfn/kl.py compare's summary for one run - the shape verdict() and the row read."""
    return {"positions": positions, "top1": top1, "top1_conf": min(1.0, top1 + 0.002), "conf": positions // 2,
            "flips": positions - int(top1 * positions), "conf_flips": 0, "kl": kl, "kl_p99": 0.01,
            "kl_p999": 0.02, "kl_max": 0.09, "ppl_ref": 4.0, "ppl": 4.0, "first_kl": 0.001,
            "first_kl_max": 0.002, "first_agree": 6, "first_n": 6}


def fake_speed_result():
    """A tools/qfn/speed.py sweep's res shape: two runs at two depths, one with a prompt-read figure."""
    return {"runs": [{"depth": 1024, "decode_tok_s": 12.5, "prompt_tok_s": 400.0},
                     {"depth": 8192, "decode_tok_s": 12.1, "prompt_tok_s": 512.0},
                     {"depth": 8192, "decode_tok_s": 12.9, "prompt_tok_s": None}]}


def fake_gate_result():
    """A tools/gate/run.py result for a G2 judge-mode run (numbers) - the shape gate_row reads."""
    return {"gate": "G2", "host": "p40", "verdict": "PASS", "rule": {"kl": 0.01},
            "tree_stamp": "9c69fd3653abc", "measure": {"numbers": {"kl_mean": 0.0087, "floor_mean": 0.0021}}}


class Schema(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        import shutil
        shutil.rmtree(SCRATCH, ignore_errors=True)

    def path(self, name="m.json"):
        return SCRATCH / name

    def write(self, data, name="m.json"):
        p = self.path(name)
        p.write_text(json.dumps(data, indent=1), encoding="utf-8")
        return p

    # ---------------------------------------------------------------- the shipped file
    def test_the_shipped_file_is_a_table_of_this_schema(self):
        data = SM.load()
        self.assertEqual(data["schema"], SM.SCHEMA)
        self.assertIsInstance(data["measurements"], list)
        self.assertEqual(sorted(data["fields"]), sorted(SM.FIELDS + SM.OPTIONAL))
        self.assertEqual(SM.problems(data), [])
        for row in data["measurements"]:                    # (every row names a catalog setting)
            self.assertIsInstance(row["setting"], str)
            self.assertTrue(row["setting"].strip())

    def test_a_row_carries_every_field_and_missing_is_not_measured(self):
        row = SM.new_row("p40_expert", "off")
        self.assertEqual(set(row), set(SM.FIELDS) | {"origin"})
        self.assertNotIn("note", row)
        for field in SM.FIELDS:
            self.assertIsInstance(row[field], str)
            self.assertTrue(row[field].strip(), field)
        self.assertEqual(row["kl"], SM.NOT_MEASURED)
        self.assertEqual(row["card_class"], SM.NOT_MEASURED)
        self.assertEqual(row["origin"], "run")

    def test_a_row_refuses_a_card_class_workload_or_origin_it_does_not_know(self):
        for kw in ({"card_class": "sm_62"}, {"workload": "decode 9 chats"}, {"origin": "guessed"}):
            with self.assertRaises(ValueError):
                SM.new_row("mtp", "on", **kw)
        row = SM.new_row("mtp", "on", card_class="gfx1201", workload="read", origin="documented")
        self.assertEqual((row["card_class"], row["workload"], row["origin"]), ("gfx1201", "read", "documented"))

    def test_a_row_needs_a_setting_and_a_value(self):
        with self.assertRaises(ValueError):
            SM.new_row("", "on")
        with self.assertRaises(ValueError):
            SM.new_row("mtp", "")

    # ---------------------------------------------------------------- the writer
    def test_append_row_writes_one_row_and_keeps_the_ones_before_it(self):
        p = self.write(SM.empty())
        SM.append_row(SM.new_row("mtp", "on", card_class="sm_75"), p)
        SM.append_row(SM.new_row("drafting", "auto", card_class="sm_75"), p)
        data = SM.load(p)
        self.assertEqual([r["setting"] for r in data["measurements"]], ["mtp", "drafting"])
        self.assertEqual(data["schema"], SM.SCHEMA)
        self.assertEqual(SM.problems(data), [])

    def test_append_row_creates_a_table_that_is_not_there_yet(self):
        p = self.path("new.json")
        self.assertFalse(p.exists())
        SM.append_row(SM.new_row("mtp", "on"), p)
        self.assertEqual([r["setting"] for r in SM.load(p)["measurements"]], ["mtp"])

    def test_append_row_refuses_a_row_that_would_break_the_table(self):
        p = self.write(SM.empty())
        with self.assertRaises(ValueError):
            SM.append_row({"setting": "mtp", "value": "on", "nonsense": "1"}, p)
        self.assertEqual(SM.load(p)["measurements"], [])       # (nothing was written)

    def test_append_row_refuses_to_write_over_a_table_it_cannot_read(self):
        p = self.path("broken.json")
        p.write_text("{not json", encoding="utf-8")
        with self.assertRaises(ValueError):
            SM.append_row(SM.new_row("mtp", "on"), p)
        self.assertEqual(p.read_text(encoding="utf-8"), "{not json")

    def test_a_documented_row_needs_one_of_the_three_sources_and_it_must_exist(self):
        good = self.write({"schema": 1, "fields": SM.fields_map(), "measurements": []})
        SM.append_row(SM.new_row("sm61_dense_mmq", "on", origin="documented",
                                 source="docs/SETTINGS.md, SAGUARO_SM61_DENSE_MMQ row"), good)
        self.assertEqual(len(SM.load(good)["measurements"]), 1)
        for source in ("ref/PERF-LEDGER.md:228", "nowhere.md", ""):
            with self.assertRaises(ValueError):
                SM.append_row(SM.new_row("mtp", "on", origin="documented", source=source), good)
        self.assertEqual(len(SM.load(good)["measurements"]), 1)

    def test_a_row_a_tool_wrote_names_its_own_run_and_is_not_held_to_the_three_sources(self):
        p = self.write(SM.empty())
        SM.append_row(SM.new_row("mtp", "on", origin="run", source="run: tools/qfn/kl.py compare ref run-a"), p)
        self.assertEqual(SM.problems(SM.load(p)), [])

    def test_problems_names_every_way_a_row_can_lie(self):
        data = SM.empty()
        data["fields"] = {"setting": "x"}
        data["measurements"] = [
            "not a row",
            {"setting": "mtp", "value": "", "model": "Qwen4", "quant": "Q4", "card_class": "sm_99",
             "speed": "x", "workload": "nonsense", "kl": "1", "kl_floor": "2", "top1": "3", "date": "4",
             "commit": "5", "who": "us", "source": "docs/X.md", "origin": "documented"},
        ]
        found = SM.problems(data)
        self.assertTrue(any("fields" in p for p in found))
        self.assertTrue(any("not an object" in p for p in found))
        self.assertTrue(any("value is missing or empty" in p for p in found))
        self.assertTrue(any("card_class" in p for p in found))
        self.assertTrue(any("workload" in p for p in found))
        self.assertTrue(any("source" in p for p in found))

    # ---------------------------------------------------------------- the tools' --record, on a fake result
    def test_kl_compare_records_the_compare_s_own_kl_and_top1(self):
        sys.path.insert(0, str(ROOT / "tools" / "qfn"))
        import importlib
        kl = importlib.import_module("kl")
        p = self.write(SM.empty())
        a = self.kl_args(p, setting="sm61_dense_mmq", value="on", run="run-a")
        allres = {"run-a": {"ALL": fake_kl_result()}}
        with redirect_stdout(io.StringIO()) as out:
            kl.record_measurement(a, "ref-dir", allres)
        row = SM.load(p)["measurements"][0]
        self.assertEqual((row["setting"], row["value"], row["origin"]), ("sm61_dense_mmq", "on", "run"))
        self.assertEqual(row["kl"], "0.004217")
        self.assertEqual(row["top1"], "99.51% of 12015 positions")
        self.assertEqual(row["source"], "run: tools/qfn/kl.py compare ref-dir run-a")
        self.assertIn("recorded:", out.getvalue())

    def test_kl_compare_takes_the_floor_arm_s_kl_as_the_repeat_floor(self):
        sys.path.insert(0, str(ROOT / "tools" / "qfn"))
        import importlib
        kl = importlib.import_module("kl")
        p = self.write(SM.empty())
        a = self.kl_args(p, setting="mtp", value="on", run="run-a")
        a.floor = str(SCRATCH / "floor-arm")
        allres = {"run-a": {"ALL": fake_kl_result()},
                  "floor-arm": {"ALL": fake_kl_result(kl=0.0011, top1=1.0, positions=99)}}
        with redirect_stdout(io.StringIO()):
            kl.record_measurement(a, "ref-dir", allres)
        row = SM.load(p)["measurements"][0]
        self.assertEqual(row["kl_floor"], "0.001100 (the floor arm floor-arm)")

    def test_kl_compare_refuses_to_record_an_arm_it_was_not_told_about(self):
        sys.path.insert(0, str(ROOT / "tools" / "qfn"))
        import importlib
        kl = importlib.import_module("kl")
        p = self.write(SM.empty())
        a = self.kl_args(p, setting="mtp", value="on", run=None)
        allres = {"run-a": {"ALL": fake_kl_result()}, "run-b": {"ALL": fake_kl_result()}}
        with self.assertRaises(SystemExit) as caught:
            kl.record_measurement(a, "ref-dir", allres)
        self.assertIn("--record-run", str(caught.exception))
        self.assertEqual(SM.load(p)["measurements"], [])

    def test_kl_compare_refuses_a_run_that_scored_nothing(self):
        sys.path.insert(0, str(ROOT / "tools" / "qfn"))
        import importlib
        kl = importlib.import_module("kl")
        p = self.write(SM.empty())
        a = self.kl_args(p, setting="mtp", value="on", run="run-a")
        with self.assertRaises(SystemExit):
            kl.record_measurement(a, "ref-dir", {"run-a": {"ALL": fake_kl_result(positions=0)}})
        self.assertEqual(SM.load(p)["measurements"], [])

    def test_kl_compare_needs_the_setting_and_the_value(self):
        sys.path.insert(0, str(ROOT / "tools" / "qfn"))
        import importlib
        kl = importlib.import_module("kl")
        p = self.write(SM.empty())
        a = self.kl_args(p, setting=None, value="on", run="run-a")
        with self.assertRaises(SystemExit) as caught:
            kl.record_measurement(a, "ref-dir", {"run-a": {"ALL": fake_kl_result()}})
        self.assertIn("--record-setting", str(caught.exception))

    def kl_args(self, path, setting, value, run):
        return type("A", (), {"record": str(path), "record_setting": setting, "record_value": value,
                              "record_run": run, "record_card": "sm_75", "record_model": "Qwen4-35B-A3B",
                              "record_quant": "UD-Q4_K_XL", "record_workload": None, "record_who": "us",
                              "record_note": None, "json": None, "floor": None})()

    def test_speed_records_the_sweep_s_own_medians(self):
        sys.path.insert(0, str(ROOT / "tools" / "qfn"))
        import importlib
        speed = importlib.import_module("speed")
        p = self.write(SM.empty())
        a = type("A", (), {"record": str(p), "record_setting": "sm61_dense_mmq", "record_value": "on",
                           "record_card": "sm_61", "record_model": "Qwen4-35B-A3B", "record_quant": None,
                           "record_workload": "read", "record_who": "us", "record_note": None,
                           "out": "scratch/sweep.json", "config": "cfg.json"})()
        with redirect_stdout(io.StringIO()) as out:
            speed.record_measurement(a, fake_speed_result())
        row = SM.load(p)["measurements"][0]
        self.assertEqual(row["speed"], "prompt read 456.0 tok/s; decode 12.50 tok/s")
        self.assertEqual(row["workload"], "read")
        self.assertIn("median of 3 runs", row["note"])
        self.assertIn("recorded:", out.getvalue())

    def test_speed_refuses_a_sweep_that_measured_nothing(self):
        sys.path.insert(0, str(ROOT / "tools" / "qfn"))
        import importlib
        speed = importlib.import_module("speed")
        p = self.write(SM.empty())
        a = type("A", (), {"record": str(p), "record_setting": "mtp", "record_value": "on",
                           "record_card": None, "record_model": None, "record_quant": None,
                           "record_workload": None, "record_who": None, "record_note": None,
                           "out": "scratch/sweep.json", "config": "cfg.json"})()
        with self.assertRaises(SystemExit):
            speed.record_measurement(a, {"runs": []})
        self.assertEqual(SM.load(p)["measurements"], [])

    def test_the_card_window_runner_records_the_gate_s_own_result(self):
        sys.path.insert(0, str(ROOT / "tools" / "gate"))
        import importlib
        run = importlib.import_module("run")
        p = self.write(SM.empty())
        a = type("A", (), {"record": str(p), "record_setting": "sm61_dense_mmq", "record_value": "on",
                           "record_card": "sm_61", "record_model": "Qwen4-35B-A3B", "record_quant": None,
                           "record_workload": "read", "record_who": "us", "record_note": None})()
        row = run.gate_row("G2", "p40", fake_gate_result(), SCRATCH / "gate-G2-p40-abc.json", a)
        SM.append_row(row, p)
        got = SM.load(p)["measurements"][0]
        self.assertEqual(got["kl"], "0.008700")
        self.assertEqual(got["kl_floor"], "0.002100")
        self.assertEqual(got["commit"], "9c69fd3653abc")
        self.assertEqual(got["source"], f"run: {SCRATCH / 'gate-G2-p40-abc.json'}")
        self.assertIn("G2 on p40: PASS", got["note"])

    def test_the_card_window_runner_s_row_says_not_measured_for_what_the_gate_did_not_measure(self):
        sys.path.insert(0, str(ROOT / "tools" / "gate"))
        import importlib
        run = importlib.import_module("run")
        a = type("A", (), {"record": None, "record_setting": "mtp", "record_value": "on",
                           "record_card": None, "record_model": None, "record_quant": None,
                           "record_workload": None, "record_who": None, "record_note": None})()
        row = run.gate_row("G4", "mortar", {"gate": "G4", "host": "mortar", "verdict": "PASS",
                                            "rule": {}, "tree_stamp": "", "measure": {}}, None, a)
        self.assertEqual(row["kl"], SM.NOT_MEASURED)
        self.assertEqual(row["speed"], SM.NOT_MEASURED)
        self.assertEqual(row["commit"], SM.NOT_MEASURED)
        self.assertIn("tools/gate/run.py --gate G4", row["source"])

    # ---------------------------------------------------------------- the command lines
    def test_every_tool_carries_the_same_record_options(self):
        for name, argv in (("tools/qfn/kl.py", ["compare", "--help"]),
                           ("tools/qfn/speed.py", ["--help"]),
                           ("tools/gate/run.py", ["--gate", "GS", "--help"])):
            done = subprocess.run([sys.executable, str(ROOT / name), *argv], capture_output=True,
                                  text=True, timeout=120)
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            for flag in ("--record ", "--record-setting", "--record-value", "--record-card",
                         "--record-model", "--record-quant", "--record-workload", "--record-who",
                         "--record-note"):
                self.assertIn(flag, done.stdout, (name, flag))


if __name__ == "__main__":
    unittest.main()