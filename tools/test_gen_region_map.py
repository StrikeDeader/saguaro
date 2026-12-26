"""tools/test_gen_region_map.py - the region-map tool's pins (PLAN-p4-split-map deliverable 2).

tools/gen_region_map.py re-anchors docs/dev/P4-SPLIT-MAP.md's anchors as generate.cpp moves. These
tests pin its contract on a fixture whose line numbers are known and hard-coded here (so the test is
independent of the tool's brace algorithm and does not drift with generate.cpp), plus a smoke check
that the real generate.cpp still resolves the map's key anchors:

  * find_definitions matches an anchor in its DEFINITION context per kind - "lam" (auto NAME =),
    "struct" (struct/class/enum/union NAME), "func" (a col-0 Type NAME(), never an indented call),
    "lit" (a literal substring) - and not at bare call sites;
  * block_end brace-matches a block's body, skipping braces inside '...'/\"...\" literals, inside
    // line comments and inside /* */ block comments; a one-line lambda's extent is its own line;
  * resolve() reports a "lit" match's LINE only (a literal also matches use sites; brace-matching
    from a use site is meaningless) and a struct FORWARD DECLARATION (`struct X;`) as line-only
    while the real definition (`struct X {`) keeps its brace extent;
  * the manifest covers the map's regions R01..R91 with unique ids (R85-R91 are the coverage-gap
    regions the review's F1 fix added);
  * the real generate.cpp resolves the map's key anchors (main, pump, slot_admit_fit, GpuStage,
    BSlot) - the re-check the tool exists for.

CPU only, no engine, no GPU: python -m unittest tools.test_gen_region_map -v
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import gen_region_map as GR  # noqa: E402

# A fixture with hard-coded line numbers (1-based). Distinctive names so an anchor is never a
# substring of another. Expected extents below are written out, not derived from the tool.
_FIX = [
    "namespace fx {",              # 1
    "struct MyFwd;",               # 2  forward declaration: no brace
    "struct MyReal {",             # 3  real struct: opens here
    "    int x;",                  # 4
    "};",                          # 5  closes MyReal
    "int my_helper(int a) {",      # 6  col-0 function definition
    "    return a;",               # 7
    "}",                           # 8  closes my_helper
    "void my_caller() {",          # 9
    "    my_helper(1);",           # 10 indented call: NOT a definition
    "}",                           # 11 closes my_caller
    "auto my_lam = [&](int x) {",  # 12 nested-brace lambda: opens here
    "    int y = x + 1;",          # 13
    "    if (y > 0) {",            # 14 nested block
    "        y += 1;",             # 15
    "    }",                       # 16 closes the if
    "    return y;",               # 17
    "};",                          # 18 closes my_lam
    "auto my_oneline = [&](int x) { return x; };",                       # 19 one-line lambda
    "auto my_strbrace = [&](int x) {",                                   # 20 brace-in-string
    '    const char* s = "{ not a block";',                              # 21 the `{` is in a string
    "    return x;",                                                     # 22
    "};",                                                                # 23 closes my_strbrace
    "auto my_cmtbrace = [&](int x) {   // { a brace in a line comment",  # 24 brace-in-comments
    "    /* } and one in a block comment */",                            # 25
    "    return x;",                                                     # 26
    "};",                                                                # 27 closes my_cmtbrace
    "}   // namespace fx",                                               # 28 closes namespace fx
]
FIXTURE = _FIX


class TestFindDefinitions(unittest.TestCase):
    def test_lambda(self):
        self.assertEqual(GR.find_definitions(FIXTURE, "my_lam", "lam"), [12])

    def test_struct_real_and_forward(self):
        self.assertEqual(GR.find_definitions(FIXTURE, "MyReal", "struct"), [3])
        self.assertEqual(GR.find_definitions(FIXTURE, "MyFwd", "struct"), [2])

    def test_func_matches_definition_not_indented_call(self):
        self.assertEqual(GR.find_definitions(FIXTURE, "my_helper", "func"), [6])
        # line 10 is `    my_helper(1);` - indented, no type prefix: not a definition

    def test_lit_matches_every_occurrence(self):
        # the literal "MyFwd" appears at the forward declaration (2) only in this fixture
        self.assertEqual(GR.find_definitions(FIXTURE, "MyFwd", "lit"), [2])

    def test_no_match(self):
        self.assertEqual(GR.find_definitions(FIXTURE, "nonexistent_thing", "lam"), [])


class TestBlockEnd(unittest.TestCase):
    def test_nested_block(self):
        self.assertEqual(GR.block_end(FIXTURE, 12), 18)   # my_lam: 12..18 through the nested if

    def test_one_line_lambda(self):
        self.assertEqual(GR.block_end(FIXTURE, 19), 19)   # my_oneline: its own line

    def test_brace_in_string_not_counted(self):
        self.assertEqual(GR.block_end(FIXTURE, 20), 23)   # the `{` on line 21 is inside a string

    def test_brace_in_comments_not_counted(self):
        self.assertEqual(GR.block_end(FIXTURE, 24), 27)   # `{` in a // and `}` in a /* */ ignored

    def test_struct_extent(self):
        self.assertEqual(GR.block_end(FIXTURE, 3), 5)     # MyReal: 3..5

    def test_func_extent(self):
        self.assertEqual(GR.block_end(FIXTURE, 6), 8)     # my_helper: 6..8

    def test_no_open_block_returns_none(self):
        self.assertIsNone(GR.block_end(FIXTURE, len(FIXTURE)))   # past the last line: nothing


class TestResolve(unittest.TestCase):
    def test_lambda_extent(self):
        res = GR.resolve(FIXTURE, "my_lam", "lam")
        self.assertEqual(res, [{"line": 12, "start": 12, "end": 18}])

    def test_lit_is_line_only(self):
        # a literal reports its line only, even though a brace follows later in the file
        res = GR.resolve(FIXTURE, "MyFwd", "lit")
        self.assertEqual(res, [{"line": 2, "start": 2, "end": 2}])

    def test_struct_forward_decl_is_line_only(self):
        res = GR.resolve(FIXTURE, "MyFwd", "struct")
        self.assertEqual(res, [{"line": 2, "start": 2, "end": 2}])   # `struct MyFwd;` no brace

    def test_struct_real_keeps_extent(self):
        res = GR.resolve(FIXTURE, "MyReal", "struct")
        self.assertEqual(res, [{"line": 3, "start": 3, "end": 5}])

    def test_func_extent(self):
        res = GR.resolve(FIXTURE, "my_helper", "func")
        self.assertEqual(res, [{"line": 6, "start": 6, "end": 8}])


class TestManifest(unittest.TestCase):
    def test_covers_regions_r01_to_r91(self):
        ids = [r for r, _, _ in GR.MANIFEST]
        self.assertEqual(len(ids), len(set(ids)), "manifest region ids must be unique")
        expected = {f"R{i:02d}" for i in range(1, 92)}
        self.assertEqual(set(ids), expected, "manifest must cover R01..R91")

    def test_kinds_are_known(self):
        for _, _, kind in GR.MANIFEST:
            self.assertIn(kind, {"lam", "struct", "func", "lit"})


class TestRealFileSmoke(unittest.TestCase):
    """The re-check the tool exists for: generate.cpp still resolves the map's key anchors."""

    @classmethod
    def setUpClass(cls):
        cls.path = GR.DEFAULT_FILE
        if not cls.path.exists():
            raise unittest.SkipTest(f"generate.cpp not present at {cls.path}")
        cls.lines = cls.path.read_text(encoding="utf-8", errors="replace").split("\n")

    def _found(self, anchor: str, kind: str) -> list[dict]:
        return GR.resolve(self.lines, anchor, kind)

    def test_key_anchors_resolve(self):
        for anchor, kind in [("int main(int argc", "lit"), ("pump", "lam"),
                             ("slot_admit_fit", "lam"), ("SplitDrive", "struct"), ("BSlot", "struct")]:
            with self.subTest(anchor=anchor):
                res = self._found(anchor, kind)
                self.assertTrue(res, f"anchor {anchor!r} ({kind}) not found in generate.cpp")
                self.assertGreaterEqual(res[0]["line"], 1)

    def test_main_opens_a_block_on_its_line(self):
        res = self._found("int main(int argc", "lit")
        self.assertTrue(res)
        self.assertIn("{", self.lines[res[0]["line"] - 1])

    def test_slot_admit_fit_spans_a_body(self):
        res = self._found("slot_admit_fit", "lam")
        self.assertTrue(res)
        self.assertGreater(res[0]["end"], res[0]["start"], "slot_admit_fit should span a body")


class TestMainCLI(unittest.TestCase):
    def test_check_mode_ok_on_real_file(self):
        if not GR.DEFAULT_FILE.exists():
            raise unittest.SkipTest("generate.cpp not present")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = GR.main(["--check"])
        self.assertEqual(rc, 0, "every manifest anchor should resolve")
        self.assertNotIn("MISSING", buf.getvalue())

    def test_region_filter_json(self):
        if not GR.DEFAULT_FILE.exists():
            raise unittest.SkipTest("generate.cpp not present")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            GR.main(["--region", "R57", "--json"])
        data = json.loads(buf.getvalue())
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["region"], "R57")
        self.assertEqual(data[0]["anchor"], "slot_admit_fit")
        self.assertTrue(data[0]["found"])

    def test_check_json_ok_on_real_file(self):
        # N2: --check applies with --json too - on the real file every anchor resolves, rc 0
        if not GR.DEFAULT_FILE.exists():
            raise unittest.SkipTest("generate.cpp not present")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = GR.main(["--check", "--json"])
        self.assertEqual(rc, 0)
        self.assertTrue(all(r["found"] for r in json.loads(buf.getvalue())))

    def test_check_json_missing_anchor_exits_1(self):
        # N2: the missing count and the exit 1 must not live only in the non-JSON branch - a CI
        # combining --check --json used to pass on missing anchors. The fixture lives under
        # scratch/ (gitignored) and is removed after the run.
        fx_dir = ROOT / "scratch"
        fx_dir.mkdir(exist_ok=True)
        fx = fx_dir / "gen_region_map_missing_fixture.cpp"
        fx.write_text("int nothing_matches_this_anchor = 0;\n", encoding="utf-8")
        try:
            buf, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
                rc = GR.main(["--file", str(fx), "--check", "--json"])
            self.assertEqual(rc, 1, "--check --json must exit 1 when anchors are missing")
            data = json.loads(buf.getvalue())          # the JSON is still printed
            self.assertTrue(all(not r["found"] for r in data))
            self.assertIn("missing", err.getvalue())
        finally:
            fx.unlink()


if __name__ == "__main__":
    unittest.main()