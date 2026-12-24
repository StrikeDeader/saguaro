"""tools/test_gen_settings_doc.py - the generated user-settings table in docs/SETTINGS.md
(1.4 P6 item 1; PLAN-p6-settings-complete: "the docs table (docs/SETTINGS.md) is generated from it
(--check mode)"; "tests for the mapping and the generator").

  * the committed section IS what the schema gives: main(["--check"]) exits 0 on docs/SETTINGS.md, and
    a tampered section fails it (1);
  * every schema key is a row (dotted path, file order), every `replaces` old form is named, every row
    carries its seven cells (a doc line with a pipe cannot break the table - the cell escapes it);
  * the section's shape: the two markers exactly once, START before END, the header row above the rows;
  * splice(): the section replaces what sits between the markers, appends at the end (blank-line
    separated) when they are not there, keeps the document's own text either way, and is idempotent;
  * spot defaults rendered as the code reads them (force_config false, gpus [0], max_context 32768,
    an optional field "(none - stays absent)", a free table "(free-form)").

CPU only, no engine, no GPU: python -m unittest tools.test_gen_settings_doc -v
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import gen_settings_doc as G  # noqa: E402
import settings_schema as SS  # noqa: E402


def _scratch_root():
    """Temp files stay under the worktree's git-ignored scratch/ (the house rule), never the system temp."""
    scratch = ROOT / "scratch"
    scratch.mkdir(exist_ok=True)
    return str(scratch)


class TheCommittedSection(unittest.TestCase):
    def test_check_passes_on_the_real_file(self):
        self.assertEqual(G.main(["--check"]), 0)

    def test_render_is_deterministic(self):
        self.assertEqual(G.render(), G.render())

    def test_the_markers_are_once_and_in_order(self):
        text = G.render()
        self.assertEqual(text.count(G.START), 1)
        self.assertEqual(text.count(G.END), 1)
        self.assertLess(text.index(G.START), text.index(G.END))

    def test_a_tampered_section_fails_the_check(self):
        d = Path(tempfile.mkdtemp(prefix="gen-settings-doc-", dir=_scratch_root()))
        self.addCleanup(shutil.rmtree, d, True)
        doc = d / "SETTINGS.md"
        doc.write_text("# hand-written\n\nkeep me\n\n" + G.render(), encoding="utf-8")
        self.assertEqual(G.main(["--check", "--doc", str(doc)]), 0)
        doc.write_text(doc.read_text(encoding="utf-8").replace("`32768`", "`16384`"), encoding="utf-8")
        self.assertEqual(G.main(["--check", "--doc", str(doc)]), 1)


class EveryKeyIsARow(unittest.TestCase):
    def setUp(self):
        self.schema = SS.load_schema()
        self.section = G.render()

    def test_every_schema_key_has_its_row(self):
        for path, _entry in G._walk(self.schema):
            self.assertIn(f"| `{path}` |", self.section, path)

    def test_every_replaced_form_is_named(self):
        for path, entry in G._walk(self.schema):
            for old in entry.get("replaces") or []:
                self.assertIn(f"`{old}`", self.section, f"{path}: {old}")

    def test_the_header_row_is_above_the_rows(self):
        lines = self.section.splitlines()
        head = lines.index("| Setting | Type | Default | Range | Replaces | Rule | What it does |")
        first_row = next(i for i, l in enumerate(lines) if l.startswith("| `"))
        self.assertLess(head, first_row)
        self.assertEqual(lines[head + 1], "| --- | --- | --- | --- | --- | --- | --- |")

    def test_every_row_carries_its_seven_cells(self):
        rows = [l for l in self.section.splitlines() if l.startswith("| `")]
        self.assertGreater(len(rows), 40)
        for row in rows:
            self.assertEqual(row.replace("\\|", "").count("|"), 8, row)

    def test_a_pipe_in_a_doc_cannot_break_the_table(self):
        row = G._row("x.y", {"type": "bool", "rule": "CFG-1", "doc": "a | b", "default": False})
        self.assertEqual(row.count("|") - row.count("\\|"), 8)
        self.assertIn("a \\| b", row)


class SpotValues(unittest.TestCase):
    def setUp(self):
        self.section = G.render()

    def test_the_seeded_defaults_render(self):
        # force_config is withdrawn (Ken 12-17, p3-force UPDATE 1, D-041): the key is gone from the
        # schema, no row renders for it - the pin is the absence
        self.assertNotIn("force_config", self.section)
        self.assertIn("| `gpus` | array of int | `[0]` |", self.section)
        self.assertIn("| `max_context` | int | `32768` |", self.section)
        self.assertIn("| `full_context_conversations` | int | `parallel` |", self.section)

    def test_an_optional_field_and_a_free_table_render(self):
        self.assertIn("| `sampling.temperature` | float | (none - stays absent) | float at least 0 |",
                      self.section)
        self.assertIn("| `mcp_servers` | table (free-form) | (free-form) |", self.section)
        self.assertIn("| `vision.gpu` | bool or int |", self.section)

    def test_the_ranges_and_choices_render(self):
        self.assertIn("| `parallel` | int | `1` | int 1..32 |", self.section)
        self.assertIn("| `memory_mode` | string | `shared` | one of: `shared`, `dedicated` |",
                      self.section)
        self.assertIn("| `reasoning_effort` | int or string | `auto` | int 1..100 |", self.section)

    def test_the_replaces_render(self):
        self.assertIn("`--port`, `port`", self.section)
        self.assertIn("`--gpu`, `--gpus`, `gpu`", self.section)
        self.assertIn("`thinking_budget`, `reasoning_budget_tokens`", self.section)


class Splice(unittest.TestCase):
    def test_it_appends_when_the_markers_are_not_there(self):
        doc = "# hand-written\n\nthe SAGUARO_* table\n"
        out = G.splice(doc, G.render())
        self.assertTrue(out.startswith("# hand-written\n\nthe SAGUARO_* table\n\n"))
        self.assertIn(G.START, out)
        self.assertIn(G.END, out)

    def test_it_replaces_what_sits_between_the_markers_and_keeps_the_rest(self):
        doc = "# hand-written\n\nkeep me\n\n" + G.render().replace("32768", "1") + "\n## after\n"
        out = G.splice(doc, G.render())
        self.assertTrue(out.startswith("# hand-written\n\nkeep me\n\n"))
        self.assertIn("`32768`", out)
        self.assertNotIn("| `max_context` | int | `1` |", out)
        self.assertTrue(out.endswith("## after\n"))

    def test_it_is_idempotent(self):
        once = G.splice("# t\n", G.render())
        self.assertEqual(G.splice(once, G.render()), once)

    def test_the_write_round_trips(self):
        d = Path(tempfile.mkdtemp(prefix="gen-settings-doc-write-", dir=_scratch_root()))
        self.addCleanup(shutil.rmtree, d, True)
        doc = d / "SETTINGS.md"
        doc.write_text("# hand-written\n", encoding="utf-8")
        self.assertEqual(G.main(["--doc", str(doc)]), 0)
        first = doc.read_text(encoding="utf-8")
        self.assertEqual(G.main(["--check", "--doc", str(doc)]), 0)
        self.assertEqual(G.main(["--doc", str(doc)]), 0)
        self.assertEqual(doc.read_text(encoding="utf-8"), first)


if __name__ == "__main__":
    unittest.main()