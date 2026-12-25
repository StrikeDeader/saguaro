"""tools/names_scan.py's classification on a fixture tree, without the real tree's two thousand rows:
a name in a comment, a write, and a test file's name tables are NOT reads; the read shapes still read
wherever they sit.  (p6-names-classify item 5: the tool had no committed tests - the review's four
negative tests were never committed; these reconstruct them on fixtures so a classification regression
fails here instead of in the inventory.)

    python -m unittest tools.test_names_scan -v
"""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import names_scan as NS  # noqa: E402

REPO = NS.ROOT
SCRATCH = REPO / "scratch"

CPP_PROBE = """\
#include <cstdlib>
int probe() {
    // getenv("SAGUARO_COMMENTED_OUT") names a read in a comment: no read
    auto a = std::getenv("SAGUARO_REAL_READ");
    setenv("SAGUARO_WRITTEN", "1", 1);
    /* a block comment naming "SAGUARO_BLOCKED" */
    return a ? 0 : 0;
}
"""

CPP_FIXTURE = """\
const char* kNames[] = {
    "SAGUARO_TABLE_ROW",
    "SAGUARO_TABLE_ROW2",
};
int t() {
    return std::getenv("SAGUARO_REAL_READ") ? 0 : 0;   /* a read in a test file is still a read */
}
"""

PY_HELPER = """\
import os
V = os.environ.get("SAGUARO_PY_READ")
# os.environ.get("SAGUARO_PY_COMMENTED") names a read in a comment: no read
NAME = "SAGUARO_CONST_UNUSED"
NAME2 = "SAGUARO_CONST_USED"
W = os.environ[NAME2]
"""

PY_FIXTURE = """\
NAMES = ("SAGUARO_TEST_ROW", "SAGUARO_TEST_ROW2")
print("SAGUARO_MSG_IN_TEST")
OLD = "STRATA_OLD_STYLE"
"""


class Fixture(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(exist_ok=True)
        self.root = Path(tempfile.mkdtemp(dir=str(SCRATCH)))
        for rel, body in (("src/probe.cpp", CPP_PROBE), ("tests/fixture.cpp", CPP_FIXTURE),
                          ("tools/helper.py", PY_HELPER), ("tests/test_fixture.py", PY_FIXTURE)):
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def cpp(self):
        return {o.name: o for o in NS.scan_cpp(self.root)}

    def py(self):
        return {o.name: o for o in NS.scan_py(self.root)}


class NegativeTests(Fixture):
    def test_a_commented_out_name_is_not_a_read(self):
        # (the comment strips before the shapes: a name only in a comment is not a read - C++ // and /* */,
        #  Python #)
        cpp = self.cpp()
        self.assertNotIn("SAGUARO_COMMENTED_OUT", cpp)
        self.assertNotIn("SAGUARO_BLOCKED", cpp)
        py = self.py()
        self.assertNotIn("SAGUARO_PY_COMMENTED", py)

    def test_a_write_is_not_a_read(self):
        # (the setenv-family shapes: setenv sets, it does not read)
        o = self.cpp()["SAGUARO_WRITTEN"]
        self.assertEqual(o.kind, "write")
        self.assertEqual(o.shape, "setenv-family")

    def test_a_test_file_s_name_tables_are_nonread(self):
        # (the C++ string-list, the Python string-seq and the test file's shapeless fixture strings:
        #  nonread - and a read shape inside a test file still reads, pinned below)
        cpp = self.cpp()
        for name in ("SAGUARO_TABLE_ROW", "SAGUARO_TABLE_ROW2"):
            self.assertEqual(cpp[name].kind, "nonread", name)
            self.assertEqual(cpp[name].shape, "string-list", name)
        py = self.py()
        self.assertEqual(py["SAGUARO_TEST_ROW"].kind, "nonread")
        self.assertEqual(py["SAGUARO_TEST_ROW"].shape, "string-seq")
        self.assertEqual(py["SAGUARO_MSG_IN_TEST"].kind, "nonread")
        self.assertEqual(py["SAGUARO_MSG_IN_TEST"].shape, "test-data")
        self.assertEqual(py["STRATA_OLD_STYLE"].kind, "nonread")   # a test fixture's old-prefix string
        self.assertEqual(py["STRATA_OLD_STYLE"].shape, "test-data")

    def test_an_unused_constant_is_not_a_read(self):
        # (P2's other half: NAME = "SAGUARO_X" whose constant the file never reads through is nonread)
        o = self.py()["SAGUARO_CONST_UNUSED"]
        self.assertEqual(o.kind, "nonread")
        self.assertEqual(o.shape, "const-unused")


class PositiveControlTests(Fixture):
    def test_the_read_shapes_still_read(self):
        cpp = self.cpp()
        self.assertEqual(cpp["SAGUARO_REAL_READ"].kind, "read")          # R2's getenv
        self.assertEqual(cpp["SAGUARO_REAL_READ"].shape, "getenv")
        py = self.py()
        self.assertEqual(py["SAGUARO_PY_READ"].kind, "read")             # P1's environ.get
        self.assertEqual(py["SAGUARO_CONST_USED"].kind, "read")          # P2's constant indirection
        self.assertEqual(py["SAGUARO_CONST_USED"].shape, "py-constant")

    def test_a_read_in_a_test_file_is_still_a_read(self):
        # (the shapes are checked first whatever the file: a test's own getenv read stays a read)
        o = self.cpp()["SAGUARO_REAL_READ"]
        self.assertEqual(o.file, "tests/fixture.cpp")
        self.assertEqual(o.kind, "read")

    def test_nothing_in_the_fixture_is_unclassified(self):
        # (the scan's own invariant: an occurrence the tool cannot classify fails the scan - the fixture's
        #  every row lands on a verdict, so a shape that stops matching shows up here, not in the inventory)
        cpp = [o for o in NS.scan_cpp(self.root)]
        py = NS.scan_py(self.root)
        bad = [o for o in cpp + py if o.kind == "unclassified"]
        self.assertEqual(bad, [])


class SecondArgLiteral(unittest.TestCase):
    def test_the_plain_shape_reads_the_default(self):
        src = 'env_num("EXAMPLE_KNOB", 4)'
        self.assertEqual(NS.second_arg_literal(src, src.find('"EXAMPLE_KNOB"')), "4")

    def test_a_get_with_a_literal_default(self):
        src = 'os.environ.get("EXAMPLE_KNOB", 3)'
        self.assertEqual(NS.second_arg_literal(src, src.find('"EXAMPLE_KNOB"')), "3")

    def test_a_bracket_inside_a_string_is_not_a_bracket(self):
        # the name is this call's third argument; the second is 7.  The old backward count read the )
        # inside "x)y" as a bracket, ran past the call's own ( and answered None.
        src = 'h("x)y", 7, "EXAMPLE_KNOB", 8)'
        self.assertEqual(NS.second_arg_literal(src, src.find('"EXAMPLE_KNOB"')), "7")

    def test_no_call_before_the_name_answers_none(self):
        self.assertIsNone(NS.second_arg_literal('"EXAMPLE_KNOB", 4', 0))


class UniqueSites(unittest.TestCase):
    def test_one_site_per_file_line(self):
        occs = [NS.Occ("a.cpp", 20, "EXAMPLE_KNOB", "read", "getenv"),
                NS.Occ("a.cpp", 10, "EXAMPLE_KNOB", "read", "getenv"),
                NS.Occ("a.cpp", 10, "EXAMPLE_KNOB", "read", "atoi(getenv)")]
        sites = NS.unique_sites(occs)
        self.assertEqual([(o.file, o.line) for o in sites], [("a.cpp", 10), ("a.cpp", 20)])

    def test_sorted_by_file_and_line(self):
        occs = [NS.Occ("b.cpp", 5, "EXAMPLE_KNOB", "read", "getenv"),
                NS.Occ("a.cpp", 9, "EXAMPLE_KNOB", "read", "getenv")]
        sites = NS.unique_sites(occs)
        self.assertEqual([(o.file, o.line) for o in sites], [("a.cpp", 9), ("b.cpp", 5)])


if __name__ == "__main__":
    unittest.main()