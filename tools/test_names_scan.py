"""tools/names_scan.py's classification on a fixture tree, without the real tree's two thousand rows:
a name in a comment, a write, and a test file's name tables are NOT reads; the read shapes still read
wherever they sit.  (p6-names-classify item 5: the tool had no committed tests - the review's four
negative tests were never committed; these reconstruct them on fixtures so a classification regression
fails here instead of in the inventory.)

names-union-141 takes over the other scanner's test for the one read kind only it found: the
built-name table (P7) - a comprehension building SAGUARO_ names from bare keys reads through its
environ.get loop, and a table never read through yields nothing.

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

CPP_GLOB = """\
int probe() {
    // headers in *.hpp and *.metal, see /* the glob note */
    auto a = std::getenv("SAGUARO_AFTER_GLOB_COMMENT");
    const char* s = "/* not a comment */";
    auto b = std::getenv("SAGUARO_AFTER_STRING_GLOB");
    return a && b ? 0 : 0;
}
"""

CPP_HELPERS = """\
void helpers() {
    set_legacy("SAGUARO_HELPER_SET");
    unset_legacy("SAGUARO_HELPER_UNSET");
    _putenv_s("SAGUARO_HELPER_PUTENV", "1");
    const char* label = "SAGUARO_HELPER_LABEL";
}
"""

SETTINGS_FIXTURE = """\
const char* legacy_name = upper_name("dirty_cap_mb");
"""

ARCH_ROWS_FIXTURE = """\
const ArchDefaultRow kQfnNvRows[] = {
    {"sm_75", "SAGUARO_FIXTURE_NV_STACK", &kQfnNvValues[9], 9},
};
const ArchDefaultRow kQfnArchRows[] = {
    {"gfx12", "SAGUARO_FIXTURE_OTHER_ROW", &kQfnArchValues[0], 0},
};
"""

METAL_PROBE = """\
#include <cstdlib>
int probe() { return std::getenv("SAGUARO_FIXTURE_METAL") != nullptr; }
"""

MODELS_FIXTURE = """\
#include <cstdlib>
int probe() { return std::getenv("SAGUARO_FIXTURE_MODELS") != nullptr; }
"""

RUNTIME_FIXTURE = """\
#include <cstdlib>
int probe() { return std::getenv("SAGUARO_FIXTURE_RUNTIME") != nullptr; }
"""

PY_TREES = """\
NAMES = (
    "SAGUARO_LONE_CONTINUATION",
)
"""

PY_CACHE = """\
import re
OLD = re.compile(r"MAYA_OLD_NAME")
value = cache.get("MAYA_ENABLE_CUDA")
"""

# the built-name table (names-union-141, P7 - taken over from the other scanner's test): a comprehension
# builds SAGUARO_ names from bare keys, assigned to a constant and read through a loop that environ.get's
# the loop variable (settings_schema.py's DEAD_SWITCHES / dead_switch_note).  LIVE is built but never read
# through: no read occurrence.
PY_BUILT = """\
import os
KEYS = ("alpha", "beta")
DEAD = {**{"SAGUARO_" + k.upper(): k for k in KEYS},
      **{"SAGUARO_" + k: None for k in ("GAMMA",)}}
LIVE = {"SAGUARO_" + k: k for k in ("DELTA",)}
on = [k for k in DEAD if str(os.environ.get(k) or "") != ""]
print(on, LIVE)
"""


class Fixture(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(exist_ok=True)
        self.root = Path(tempfile.mkdtemp(dir=str(SCRATCH)))
        for rel, body in (("src/probe.cpp", CPP_PROBE), ("tests/fixture.cpp", CPP_FIXTURE),
                          ("tools/helper.py", PY_HELPER), ("tests/test_fixture.py", PY_FIXTURE),
                          ("src/glob.cpp", CPP_GLOB), ("tests/helpers.cpp", CPP_HELPERS),
                          ("engines/qfn/include/saguaro_qfn/core/settings_file.hpp", SETTINGS_FIXTURE),
                          ("include/saguaro/config/arch_rows_generated.hpp", ARCH_ROWS_FIXTURE),
                          ("src/probe.metal", METAL_PROBE), ("models/probe.cpp", MODELS_FIXTURE),
                          ("runtime/probe.cpp", RUNTIME_FIXTURE),
                          ("tools/table.py", PY_TREES), ("tools/cacheprobe.py", PY_CACHE),
                          ("tools/built.py", PY_BUILT)):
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


class NewReadKindTests(Fixture):
    """The kinds step 2 taught the scanner (names-scanner-141): each is a read the old scan missed."""

    def cpp_list(self):
        return NS.scan_cpp(self.root)

    def test_a_block_opener_in_a_line_comment_swallows_nothing(self):
        # (a /* inside a // comment opens no block, and one inside a string either: the reads after
        #  them still read - the old pass lost checkpoint.hpp's ADAPT_JOB_CPU read this way)
        by_name = {o.name: o for o in self.cpp_list()}
        self.assertEqual(by_name["SAGUARO_AFTER_GLOB_COMMENT"].kind, "read")
        self.assertEqual(by_name["SAGUARO_AFTER_GLOB_COMMENT"].shape, "getenv")
        self.assertEqual(by_name["SAGUARO_AFTER_STRING_GLOB"].kind, "read")

    def test_helper_writes_and_a_bare_label(self):
        # (set_legacy / unset_legacy / _putenv_s set, they do not read; a bare literal assigned to a
        #  variable is a label, not a read)
        by_name = {o.name: o for o in self.cpp_list()}
        for name in ("SAGUARO_HELPER_SET", "SAGUARO_HELPER_UNSET", "SAGUARO_HELPER_PUTENV"):
            self.assertEqual(by_name[name].kind, "write", name)
            self.assertEqual(by_name[name].shape, "setenv-family", name)
        self.assertEqual(by_name["SAGUARO_HELPER_LABEL"].kind, "nonread")
        self.assertEqual(by_name["SAGUARO_HELPER_LABEL"].shape, "string-assign")

    def test_upper_name_builds_a_read(self):
        # (R9: upper_name("dirty_cap_mb") builds SAGUARO_DIRTY_CAP_MB, getenv'd through the built name)
        o = [o for o in self.cpp_list() if o.name == "SAGUARO_DIRTY_CAP_MB"][0]
        self.assertEqual(o.kind, "read")
        self.assertEqual(o.shape, "upper-name")

    def test_only_kqfnnvrows_off_switch_reads(self):
        # (R10: a kQfnNvRows row's off_switch is read through off(row->off_switch); another table's
        #  row is descriptive only)
        by_name = {o.name: o for o in self.cpp_list()}
        self.assertEqual(by_name["SAGUARO_FIXTURE_NV_STACK"].kind, "read")
        self.assertEqual(by_name["SAGUARO_FIXTURE_NV_STACK"].shape, "arch-row-off-switch")
        self.assertEqual(by_name["SAGUARO_FIXTURE_OTHER_ROW"].kind, "nonread")
        self.assertEqual(by_name["SAGUARO_FIXTURE_OTHER_ROW"].shape, "arch-row-off-switch")

    def test_metal_models_and_runtime_trees_are_scanned(self):
        # (the old CPP_TREES / CPP_EXT missed .metal, models/ and runtime/ - SAGUARO_GLM_GRAPHS sat
        #  in models/ uninventoried)
        by_name = {o.name: o for o in self.cpp_list()}
        for name in ("SAGUARO_FIXTURE_METAL", "SAGUARO_FIXTURE_MODELS", "SAGUARO_FIXTURE_RUNTIME"):
            self.assertEqual(by_name[name].kind, "read", name)

    def test_a_lone_single_member_continuation_is_a_string_seq(self):
        o = self.py()["SAGUARO_LONE_CONTINUATION"]
        self.assertEqual(o.kind, "nonread")
        self.assertEqual(o.shape, "string-seq")

    def test_re_compile_and_dict_get_are_not_reads(self):
        # (an old-prefix name in a re.compile pattern is rename-rule data; a .get() on a dict other
        #  than os.environ is a CMake cache, not env)
        by_name = {o.name: o for o in NS.scan_py(self.root)}
        self.assertEqual(by_name["MAYA_OLD_NAME"].kind, "nonread")
        self.assertEqual(by_name["MAYA_OLD_NAME"].shape, "regex-pattern")
        self.assertEqual(by_name["MAYA_ENABLE_CUDA"].kind, "nonread")
        self.assertEqual(by_name["MAYA_ENABLE_CUDA"].shape, "dict-get")

    def test_a_built_name_table_reads_through_its_loop(self):
        # (names-union-141, P7 - taken over from the other scanner's test: the comprehension builds
        #  SAGUARO_<KEY> from the bare keys; the loop that environ.get's the loop variable over the
        #  table is the read site - a name the warning loop reads is a name read.  LIVE is built but
        #  never read through, so it has no occurrence.)
        py = self.py()
        for name in ("SAGUARO_ALPHA", "SAGUARO_BETA", "SAGUARO_GAMMA"):
            self.assertEqual(py[name].kind, "read", name)
            self.assertEqual(py[name].shape, "built-table", name)
        self.assertEqual(len({py[n].line for n in ("SAGUARO_ALPHA", "SAGUARO_BETA", "SAGUARO_GAMMA")}), 1)
        self.assertNotIn("SAGUARO_DELTA", py)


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