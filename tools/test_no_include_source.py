"""tools/test_no_include_source.py - BLD-4's lint (tools/lint/no_include_source.py, SPEC S-18, D-039) must pass on
this tree, its allowlist must cover exactly the known cases and stay live, an entry past its phase must fail the
lint, and the allowlist may only shrink - checked against the tool's first git commit.  No GPU, no compiler: it
reads the sources.

    python -m unittest tools.test_no_include_source
"""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "lint"))
import no_include_source as N  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools" / "lint" / "no_include_source.py"

# the 5 cases the allowlist lists until BLD-4's P1 exit: the five test files that compile an engine source
# directly (SPEC BLD-4's four plus tests/ds4_attn_v7t4_test.cu, added upstream in #369 before the 12-15 decision).
# The 11 qwen4 geometry wrappers, the two CPU-lane rows and mmq_nvfp4_w4a4.cu left the list when
# p1-kernel-variants (saguaro_kernel_variants(), PLAN-migration P1 item 10) deleted or replaced them.
KNOWN = frozenset({
    "tests/ds4_attn_mma_test.cu",
    "tests/ds4_attn_v7t4_test.cu",
    "tests/metal/prefix_test.cpp",
    "engines/qfn/metal/tests/expert_parity.cpp",
    "engines/qfn/src/kernels/cuda/qsa_scores_gfx1100_test.cu",
})


def fixture(root: Path):
    """a mini repo: an offender under each scan root (engines/, src/, include/, tests/), the clean neighbours (a
    line and a block comment naming a source, a system header, a .cuh and a .h), and a tools/ file the scan roots
    leave alone."""
    (root / "engines" / "qfn" / "src" / "kernels" / "cuda").mkdir(parents=True)
    (root / "src" / "kernels" / "cpu").mkdir(parents=True)
    (root / "include" / "saguaro").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "tools").mkdir()
    (root / "engines" / "qfn" / "src" / "kernels" / "cuda" / "a.cu").write_text(
        "// a comment\n"
        '#include "b.cu"\n'
        "__global__ void k() {}\n")
    (root / "engines" / "qfn" / "src" / "kernels" / "cuda" / "b.cu").write_text("__global__ void j() {}\n")
    (root / "src" / "kernels" / "cpu" / "rows_z.cpp").write_text(
        "#define PART 2\n"
        '#include "rows.cpp"\n')
    (root / "src" / "kernels" / "cpu" / "rows.cpp").write_text("int part() { return PART; }\n")
    (root / "include" / "saguaro" / "k.h").write_text('#include "impl.cu"\n')
    (root / "tests" / "t.cpp").write_text(
        '// #include "line_comment.cu"\n'
        "/*\n"
        '#include "block_comment.cu"\n'
        "*/\n"
        "#include <cstdio>\n"
        '#include "helper.cuh"\n'
        '#include "util.h"\n')
    (root / "tests" / "main.cu").write_text('#include "../src/kernels/cpu/rows.cpp"\n')
    (root / "tools" / "standalone.c").write_text('#include "ggml-alloc.c"\n')   # outside the scan roots


class NoIncludeSource(unittest.TestCase):
    def test_the_lint_passes_on_this_tree(self):
        bad = N.check(REPO)
        self.assertEqual(bad, [], "\n".join(bad))

    def test_the_tool_exits_zero_on_this_tree(self):
        r = subprocess.run([sys.executable, str(TOOL), str(REPO)], capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("no_include_source:", r.stdout)

    def test_the_allowlist_is_exactly_the_known_cases(self):
        self.assertEqual(set(N.ALLOWLIST), KNOWN)

    def test_every_entry_is_well_formed_and_not_expired(self):
        for rel, (why, expires) in N.ALLOWLIST.items():
            self.assertTrue(why.strip(), f"{rel}: the entry has no reason")
            self.assertIn(expires, N.PHASES, f"{rel}: unknown expiry phase {expires!r}")
            self.assertGreaterEqual(N.PHASES.index(expires), N.PHASES.index(N.CURRENT_PHASE),
                                    f"{rel}: expired at {expires}, current phase {N.CURRENT_PHASE}")

    def test_every_entry_is_still_live(self):
        # (a fix that lands takes its entry with it: an entry whose file is gone or no longer includes a source
        #  is dead weight the lint notes and this test refuses)
        self.assertEqual(N.stale_entries(REPO), [])

    def test_an_unlisted_source_include_fails(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            got = N.find_source_includes(root)
            self.assertEqual({(rel, no, target) for rel, no, target in got}, {
                ("engines/qfn/src/kernels/cuda/a.cu", 2, "b.cu"),
                ("src/kernels/cpu/rows_z.cpp", 2, "rows.cpp"),
                ("include/saguaro/k.h", 1, "impl.cu"),
                ("tests/main.cu", 1, "../src/kernels/cpu/rows.cpp"),
            }, f"{sorted(got)}")   # (the commented-out and header includes are no offenders; tools/ is not read)
            bad = N.check(root)
            self.assertEqual(len(bad), 4, "\n".join(bad))
            self.assertTrue(all("BLD-4" in m for m in bad), bad)

    def test_the_tool_exits_one_and_names_each_offender(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            r = subprocess.run([sys.executable, str(TOOL), str(root)], capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            for rel in ("engines/qfn/src/kernels/cuda/a.cu:2", "src/kernels/cpu/rows_z.cpp:2",
                        "include/saguaro/k.h:1", "tests/main.cu:1"):
                self.assertIn(rel, r.stdout)

    def test_the_allowlist_quiets_a_listed_file(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            rel = "engines/qfn/src/kernels/cuda/a.cu"
            N.ALLOWLIST[rel] = ("test: the fixture's listed case", "P1")
            try:
                bad = N.check(root)
                self.assertEqual(len(bad), 3, "\n".join(bad))
                self.assertFalse(any(m.startswith(rel + ":") for m in bad), bad)
            finally:
                del N.ALLOWLIST[rel]

    def test_an_expired_entry_fails_the_lint(self):
        bad = N.check(REPO, phase="P2")
        self.assertEqual(len(bad), len(N.ALLOWLIST), "\n".join(bad))
        for rel, (_why, expires) in N.ALLOWLIST.items():
            self.assertTrue(any(m.startswith(f"{rel}: allowlist entry expired at {expires}") for m in bad),
                            f"{rel} did not expire at P2")
        self.assertNotIn("expired", "\n".join(N.check(REPO, phase="P1")))
        with self.assertRaises(ValueError):
            N.check(REPO, phase="P99")

    def test_the_allowlist_may_only_shrink_against_git(self):
        base = N.baseline_allowlist(REPO)
        if base is None:
            self.skipTest("no git history for the tool's first commit (a shallow clone)")
        self.assertEqual(N.allowlist_growth(REPO), [])
        # (the rule itself, on hand-built lists: removal and an earlier expiry are the shrink; an added entry or
        #  a later expiry is growth)
        b = {"a.cu": ("why", "P1")}
        self.assertEqual(N.growth_messages(b, {"a.cu": ("why", "P1")}), [])
        self.assertEqual(N.growth_messages(b, {}), [])
        self.assertEqual(N.growth_messages(b, {"a.cu": ("why", "P0")}), [])
        self.assertEqual(len(N.growth_messages(b, {"a.cu": ("why", "P1"), "b.cu": ("why", "P1")})), 1)
        self.assertEqual(len(N.growth_messages(b, {"a.cu": ("why", "P2")})), 1)


if __name__ == "__main__":
    unittest.main()
