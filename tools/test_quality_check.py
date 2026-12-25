"""tools/test_quality_check.py - what tools/quality_check.py pins (PLAN-settings-quality-page-1 item 2;
PLAN-settings-quality-page-2 item 3 moved the measurements into data/setting-measurements.json): the
shipped config/quality.toml and the shipped data/setting-measurements.json are clean against the shipped
config/settings.toml; every REQUIRED rounding/turbo key is a real schema setting; and each way either file
can lie - a key outside the schema, a duplicate, a missing doc/default, a default that disagrees with the
schema, a catalog row carrying a `measured` table, a measurement missing a field, a measurement under a
setting the catalog does not show, a documented number whose source is missing, outside the plan's three
(docs/, bench/results/, CHANGELOG.md) or naming a file that does not exist, a required setting with no row
or the wrong kind - fails with its own line.  The file-writing cases (a broken table, a missing one) work
under scratch/ - nothing outside the worktree is touched.

    python3 -m unittest tools.test_quality_check -v
"""
from __future__ import annotations

import copy
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import quality_check as QC  # noqa: E402
import setting_measurements as SM  # noqa: E402
import settings_schema  # noqa: E402


def table():
    """The shipped catalog, fresh (a test mutates its copy)."""
    return QC.load_quality()


def numbers():
    """The shipped measurements, fresh (a test mutates its copy)."""
    return SM.load()


class Shipped(unittest.TestCase):
    def test_the_shipped_files_are_clean(self):
        self.assertEqual(QC.check(), [])

    def test_the_shipped_measurements_are_documented_rows_of_real_settings(self):
        catalog = {r["key"] for r in table()["setting"]}
        rows = numbers()["measurements"]
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(row["origin"], "documented")
            self.assertIn(row["setting"], catalog)
            self.assertNotEqual(row["card_class"], SM.NOT_MEASURED)
            self.assertTrue((ROOT / row["source"].split(",", 1)[0].strip()).is_file())

    def test_main_says_ok_on_the_shipped_files(self):
        out = io.StringIO()
        with redirect_stdout(out):
            rc = QC.main([])
        self.assertEqual(rc, 0)
        self.assertTrue(out.getvalue().startswith("OK:"))

    def test_every_required_key_is_a_schema_setting(self):
        schema = settings_schema.load_schema()
        for key, _kind in QC.REQUIRED:
            self.assertIsNotNone(QC._walk_schema(key, schema), f"{key} is not in config/settings.toml")

    def test_every_required_key_has_a_row_with_its_kind(self):
        rows = {r["key"]: r for r in table()["setting"]}
        for key, kind in QC.REQUIRED:
            self.assertIn(key, rows, f"the schema's {kind} setting {key!r} has no row")
            self.assertEqual(rows[key]["kind"], kind)


class Problems(unittest.TestCase):
    def check_with(self, mutate):
        t = table()
        mutate(t)
        return QC.check(t, settings_schema.load_schema(), numbers())

    def check_numbers_with(self, mutate):
        n = numbers()
        mutate(n)
        return QC.check(table(), settings_schema.load_schema(), n)

    def row(self, n, key):
        return next(r for r in n["measurements"] if r["setting"] == key)

    def test_a_key_outside_the_schema_fails(self):
        def m(t):
            t["setting"][0]["key"] = "no_such_setting"
        problems = self.check_with(m)
        self.assertTrue(any("no_such_setting" in p and "not in config/settings.toml" in p for p in problems),
                        problems)

    def test_a_duplicate_key_fails(self):
        def m(t):
            t["setting"].append(copy.deepcopy(t["setting"][0]))
        problems = self.check_with(m)
        self.assertTrue(any("more than one row" in p for p in problems), problems)

    def test_a_missing_kind_doc_or_default_fails(self):
        def m(t):
            row = t["setting"][0]
            row.pop("kind")
            row.pop("doc")
            row.pop("default")
        problems = self.check_with(m)
        self.assertTrue(any("kind" in p for p in problems), problems)
        self.assertTrue(any("doc sentence" in p for p in problems), problems)
        self.assertTrue(any("no default" in p for p in problems), problems)

    def test_a_default_that_disagrees_with_the_schema_fails(self):
        def m(t):
            row = next(r for r in t["setting"] if r["key"] == "p40_expert")
            row["default"] = False
        problems = self.check_with(m)
        self.assertTrue(any("is not the schema's True" in p for p in problems), problems)

    def test_a_catalog_row_carrying_a_measured_table_fails(self):
        def m(t):
            t["setting"][0]["measured"] = [{"card": "sm_61", "model": "Qwen4"}]
        problems = self.check_with(m)
        self.assertTrue(any("data/setting-measurements.json and only there" in p for p in problems), problems)

    def test_a_missing_required_row_fails(self):
        def m(t):
            t["setting"] = [r for r in t["setting"] if r["key"] != "turbo.level.skip"]
        problems = self.check_with(m)
        self.assertTrue(any("turbo.level.skip" in p and "has no row" in p for p in problems), problems)

    def test_a_wrong_kind_for_a_required_key_fails(self):
        def m(t):
            row = next(r for r in t["setting"] if r["key"] == "p40_expert")
            row["kind"] = "turbo"
        problems = self.check_with(m)
        self.assertTrue(any("wants 'rounding'" in p for p in problems), problems)

    def test_a_measurement_missing_a_field_fails(self):
        def m(n):
            self.row(n, "sm61_dense_mmq").pop("kl")
        problems = self.check_numbers_with(m)
        self.assertTrue(any("kl is missing or empty" in p for p in problems), problems)

    def test_a_documented_number_without_a_source_fails(self):
        def m(n):
            self.row(n, "sm61_dense_mmq")["source"] = ""
        problems = self.check_numbers_with(m)
        self.assertTrue(any("has no source" in p for p in problems), problems)

    def test_a_source_outside_the_three_fails(self):
        def m(n):
            self.row(n, "sm61_dense_mmq")["source"] = "ref/PERF-LEDGER.md:228"
        problems = self.check_numbers_with(m)
        self.assertTrue(any("not one of the plan's sources" in p for p in problems), problems)

    def test_a_source_naming_a_missing_file_fails(self):
        def m(n):
            self.row(n, "sm61_dense_mmq")["source"] = "docs/NO-SUCH-FILE.md, a row"
        problems = self.check_numbers_with(m)
        self.assertTrue(any("which does not exist" in p for p in problems), problems)

    def test_a_row_a_tool_wrote_is_not_held_to_the_three_sources(self):
        def m(n):
            n["measurements"].append(SM.new_row("mtp", "on", origin="run",
                                                source="run: tools/qfn/kl.py compare ref run-a"))
        problems = self.check_numbers_with(m)
        self.assertEqual(problems, [])

    def test_a_measurement_under_a_setting_the_catalog_does_not_show_fails(self):
        def m(n):
            n["measurements"].append(SM.new_row("no_such_setting", "on", origin="run",
                                                source="run: tools/qfn/kl.py compare ref run-a"))
        problems = self.check_numbers_with(m)
        self.assertTrue(any("no_such_setting" in p and "is not a setting" in p for p in problems), problems)

    def test_a_card_class_the_page_cannot_put_a_server_on_fails(self):
        def m(n):
            self.row(n, "sm61_dense_mmq")["card_class"] = "sm_62"
        problems = self.check_numbers_with(m)
        self.assertTrue(any("sm_62" in p for p in problems), problems)


class Files(unittest.TestCase):
    """The file shapes load_quality refuses, under scratch/ (the worktree's own task space)."""

    def setUp(self):
        self.dir = ROOT / "scratch" / "quality_check_test"
        self.dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        for f in self.dir.iterdir():
            f.unlink()
        self.dir.rmdir()

    def write(self, name, text):
        p = self.dir / name
        p.write_text(text, encoding="utf-8")
        return p

    def test_a_broken_table_is_refused(self):
        p = self.write("broken.toml", "schema = 1\n[[setting]\nkey = x\n")
        with self.assertRaises(ValueError):
            QC.load_quality(p)

    def test_a_wrong_version_is_refused(self):
        p = self.write("v2.toml", 'schema = 2\n[[setting]]\nkey = "p40_expert"\n')
        with self.assertRaises(ValueError):
            QC.load_quality(p)

    def test_an_unexpected_table_is_refused(self):
        p = self.write("extra.toml", 'schema = 1\n[extra]\nx = 1\n')
        with self.assertRaises(ValueError):
            QC.load_quality(p)

    def test_no_rows_is_refused(self):
        p = self.write("empty.toml", "schema = 1\n")
        with self.assertRaises(ValueError):
            QC.load_quality(p)

    def test_a_missing_file_is_a_problem_not_a_crash(self):
        problems = QC.check(None, None, SM.empty(), self.dir)   # self.dir/config/quality.toml is not there
        self.assertEqual(len(problems), 1)
        self.assertIn("cannot read the quality table", problems[0])

    def test_a_missing_measurements_file_is_a_problem_not_a_crash(self):
        problems = QC.check(table(), settings_schema.load_schema(), None, self.dir)
        self.assertEqual(len(problems), 1)
        self.assertIn("cannot read the measurements", problems[0])

    def test_main_fails_on_a_broken_table(self):
        p = self.write("broken.toml", "schema = 99\n")
        out = io.StringIO()
        with redirect_stdout(out):
            rc = QC.main(["--quality", str(p)])
        self.assertEqual(rc, 1)
        self.assertTrue(out.getvalue().startswith("FAIL:"))

    def test_main_fails_on_broken_measurements(self):
        p = self.write("broken.json", "{not json")
        out = io.StringIO()
        with redirect_stdout(out):
            rc = QC.main(["--measurements", str(p)])
        self.assertEqual(rc, 1)
        self.assertTrue(out.getvalue().startswith("FAIL:"))


if __name__ == "__main__":
    unittest.main()