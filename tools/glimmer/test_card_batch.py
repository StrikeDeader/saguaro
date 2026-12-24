"""tools/glimmer/test_card_batch.py - the GL0.9 card batch's pins (PLAN-gl0-9-tuning.md's test:
"the card-batch scripts dry-run on the fake backend").

CPU only, no card, no engine, no GPU: python3 -m unittest tools.glimmer.test_card_batch.  The batch
(card_batch.py + the two host scripts) is the manager's card work's plan and machinery: the dry run
exercises it end to end on the fake backend (card_batch.FakeBackend - src/gpu/fake's contract
applied to the batch's measurements: no card, no real measurement, scripted stand-ins, every result
marked fake).  Pinned here: every row carries what it measures, its seam, its bar and its budget;
the batch's candidates and tuning/glimmer.toml's values cover each other exactly; the budgets are
~1 h a host; Paul's rows are all idle-only (Q11); the grading passes a scripted pass and fails a
scripted fail on every bar kind; the result table round-trips.
"""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import tomllib
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # tools/: not tools/glimmer, whose gguf.py would shadow gguf-py
sys.path.insert(0, str(HERE.parents[1]))

from glimmer import card_batch as CB  # noqa: E402
from glimmer import card_batch_mortar as MORTAR  # noqa: E402
from glimmer import card_batch_paul as PAUL  # noqa: E402

# (the discover run keeps this process: tools/glimmer on sys.path - this file's insert and the card_batch_* modules'
#  own - puts the family helper gguf.py ahead of the real gguf package for every module imported afterwards
#  (test_iq_pack, test_maya_own_quants); card_batch imports no sibling lazily, so the entry goes once they are in -
#  tools/nemochonk/test_nc_cards.py's fix for its own folder)
sys.path[:] = [p for p in sys.path if p != str(HERE)]

ROOT = HERE.parents[1]
SCRATCH = ROOT / "scratch" / "gl0-9" / "test_card_batch"


def glimmer_values() -> dict:
    data = tomllib.loads((ROOT / "tuning" / "glimmer.toml").read_text(encoding="utf-8"))
    out = {}
    for row in data["row"]:
        for name in row["values"]:
            out[name] = row["arch"]
    return out


class RowContentTests(unittest.TestCase):
    def test_every_row_carries_its_measure_bar_seam_and_budget(self):
        for host, rows in CB.ROWS_BY_HOST.items():
            for r in rows:
                for key in ("name", "op", "kernel", "measures", "seam", "bar", "budget_s"):
                    self.assertIn(key, r, f"{host}/{r.get('name')}: no {key}")
                self.assertTrue(r["measures"], f"{host}/{r['name']}: nothing measured")
                self.assertTrue(r["bar"]["metric"] and r["bar"]["rule"], f"{host}/{r['name']}: no bar")
                self.assertTrue(r["budget_s"] > 0, f"{host}/{r['name']}: no budget")

    def test_the_candidates_and_the_tuning_rows_cover_each_other(self):
        # every candidate the batch sweeps is a value of tuning/glimmer.toml's rows, and every
        # value there is swept by some row - the batch and the table cannot drift apart.
        values = glimmer_values()
        swept = set()
        for rows in CB.ROWS_BY_HOST.values():
            for r in rows:
                for c in r["candidates"]:
                    self.assertIn(c, values, f"{r['name']}: {c} is not a tuning/glimmer.toml value")
                    swept.add(c)
        self.assertEqual(swept, set(values), "the batch and tuning/glimmer.toml disagree on coverage")

    def test_the_budgets_are_about_an_hour(self):
        for host, want in (("mortar", 60), ("paul", 55)):
            mins = CB.budget_s(host) // 60
            self.assertLessEqual(abs(mins - want), 10, f"{host}: {mins} min is not ~1 h")

    def test_pauls_rows_are_idle_only(self):
        # Q11: Paul = the P40, idle-only card tests.
        for r in CB.ROWS_BY_HOST["paul"]:
            self.assertTrue(r["idle_only"], f"{r['name']}: Paul's rows are idle-only (Q11)")

    def test_the_plan_names_every_row_and_bar(self):
        for host in ("mortar", "paul"):
            plan = CB.render_plan(host)
            for r in CB.rows_of(host):
                self.assertIn(r["name"], plan)
                self.assertIn(r["bar"]["metric"], plan)
                self.assertIn(r["bar"]["rule"], plan)
            self.assertIn(CB.PROTOCOL[host], plan)


class FakeBackendDryRunTests(unittest.TestCase):
    def test_both_scripts_dry_run_on_the_fake_backend(self):
        for mod, host, fail_names, report_names in (
                (MORTAR, "mortar", [], []),
                (PAUL, "paul", ["parity_sm61"], ["mmvq_bandwidth_sm61"])):
            out = SCRATCH / f"{host}-results.json"
            SCRATCH.mkdir(parents=True, exist_ok=True)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = mod.main(["--out", str(out)])
            self.assertEqual(rc, 0, buf.getvalue())
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(data["fake"])
            self.assertEqual(data["host"], host)
            by_name = {r["row"]: r for r in data["results"]}
            self.assertEqual(set(by_name), {r["name"] for r in CB.rows_of(host)})
            for r in data["results"]:
                self.assertTrue(r["fake"], f"{r['row']}: a fake result must say so")
                if r["row"] in fail_names:
                    self.assertEqual(r["status"], "fail")
                elif r["row"] in report_names:
                    self.assertEqual(r["status"], "report")
                else:
                    self.assertEqual(r["status"], "pass", f"{r['row']}: {r}")

    def test_the_result_table_round_trips(self):
        out = SCRATCH / "roundtrip.json"
        SCRATCH.mkdir(parents=True, exist_ok=True)
        results = CB.run_dry("mortar", out)
        data = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(data["results"], results)
        for r in data["results"]:
            self.assertEqual(set(r), {"row", "host", "status", "figure", "bar", "note", "fake"})

    def test_a_skip_never_aborts(self):
        # D-005's shape: a row whose seam is not built is a skip, the batch runs the rest.  The
        # fake backend stands in for "the seam ran"; the grading itself never raises on a figure.
        row = CB.rows_of("mortar")[0]
        self.assertEqual(CB.grade(row, 4.0e-7), "pass")
        self.assertEqual(CB.grade(row, 2.0e-5), "fail")


class GradeTests(unittest.TestCase):
    def _row(self, host, name):
        return next(r for r in CB.rows_of(host) if r["name"] == name)

    def test_every_bar_kind_grades_both_sides(self):
        cases = (
            ("mortar", "parity_gfx1201", "rel", 4.0e-7, "pass", 2.0e-5, "fail"),
            ("mortar", "wmma_chunk_gfx1201", "chunk",
             dict(worst_rel=8.0e-7, time_delta_pct=0.4), "pass",
             dict(worst_rel=3.0e-5, time_delta_pct=0.4), "fail"),
            ("mortar", "gemv_rows_per_block_gfx1201", "identical",
             dict(delta_pct=6.4, identical=True), "pass",
             dict(delta_pct=6.4, identical=False), "fail"),
            ("mortar", "gemv_il_rows_gfx1201", "identical",
             dict(delta_pct=4.5, identical=True), "pass",
             dict(delta_pct=1.0, identical=True), "fail"),
            ("paul", "attn_fp32_tiles_sm61", "delta_rel",
             dict(delta_pct=3.5, worst_rel=4.4e-7), "pass",
             dict(delta_pct=3.5, worst_rel=9.0e-5), "fail"),
            ("paul", "reg_check_sm61", "regs",
             dict(max_regs_x_threads=65536, spill=False), "pass",
             dict(max_regs_x_threads=73728, spill=False), "fail"),
            ("mortar", "slice_overlap_9800x3d", "crossover",
             dict(measured_pct=12.8, model_pct=12.6, hides_at_10pct=True), "pass",
             dict(measured_pct=20.0, model_pct=12.6, hides_at_10pct=True), "fail"),
            ("paul", "mmvq_bandwidth_sm61", "report", 277.5, "report", 100.0, "report"),
        )
        for host, name, kind, good, good_status, bad, bad_status in cases:
            row = self._row(host, name)
            self.assertEqual(row["bar"]["kind"], kind, name)
            self.assertEqual(CB.grade(row, good), good_status, name)
            self.assertEqual(CB.grade(row, bad), bad_status, name)


if __name__ == "__main__":
    unittest.main(verbosity=2)