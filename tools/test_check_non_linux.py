"""tools/test_check_non_linux.py - the backend-definitions phase (check_non_linux's phase 2) must catch the
1.3.11-rc2 class: a kernel entry point the Metal build's host sources reference but the Metal source set does not
define - the shape that passed phase 1's two-world symbol comparison and broke the Mac's link.  The fixtures are
mini repos whose host sources are compiled with the box's C++ compiler in the Mac-approximation world at -O2 and
whose objects' undefined symbols are the reference set; the dead-code and constant-folded cases prove that set is
the link's, not the source's (what rc2's verify.cpp and the -O2 Mac build each drop).  The textual sides - the
declared set, the definitions, the CUDA/HIP callers - need no compiler and are tested without one.  No GPU, no
Apple toolchain, nothing run.

    python -m unittest tools.test_check_non_linux
"""
from contextlib import redirect_stdout
import io
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_non_linux as C  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
HAS_CC = C.compiler() is not None

FIXTURE_HPP = """#pragma once
namespace strata::kernels {

void f_shared(int);            // declared; defined in the host source (caller.cpp)
void f_cuda_only(int);         // declared; defined only under src/kernels/cuda
void f_inline(int);            // declared; defined inline right here
void f_nowhere(int);           // declared; defined in no backend at all - the rc2 shape
void f_metal_only(int);        // declared; defined only in metal/src/engine
void f_dead(int);              // called after the Mac world's early return: never emitted
void f_folded(int);            // called behind a constant the -O2 build folds away: never emitted

inline void f_inline(int x) { (void) x; }

namespace dp4a {
void block_bytes(int);         // the declared set's one ambiguous leaf, dp4a's side
}
namespace sm75mma {
void block_bytes(int);         // ... and sm75mma's: two symbols, one leaf to the textual side
}

struct S {
    void member(int);          // a member: not a free function, not declared
};

}  // namespace strata::kernels
"""

CALLER_CPP = """#include "strata/kernels/fixture.hpp"

namespace strata::kernels {
void f_shared(int x) { (void) x; }    // the host's own definition: resolves inside the host library
}

int dead_code_case() {
#if defined(SAGUARO_GPU_METAL)
    return 1;                         // the Mac world's early return (verify.cpp's shape)
#endif
    strata::kernels::f_dead(0);       // dead in the Mac world: the link never sees it
    return 0;
}

static bool always_off() { return false; }    // fuse_convab_on()'s shape, off HIP

int fold_case() {
    if (always_off()) strata::kernels::f_folded(0);   // -O2 folds the guard: the link never sees it
    return 0;
}

int main_driver() {
    strata::kernels::f_shared(1);
    strata::kernels::f_cuda_only(2);
    strata::kernels::f_inline(3);
    strata::kernels::f_nowhere(4);
    strata::kernels::f_metal_only(5);
    strata::kernels::dp4a::block_bytes(6);
    return 0;
}
"""

GGML_USER_CPP = """#include "ggml.h"
int ggml_user(int x) { return x; }
"""

DEFS_CU = """#include "strata/kernels/fixture.hpp"

namespace strata::kernels {
namespace dp4a {
void block_bytes(int x) { (void) x; }   // defined under src: the CUDA/HIP side finds it
}
void f_cuda_only(int x) { (void) x; }
void f_dead(int x) { (void) x; }
void f_folded(int x) { (void) x; }
"""

STUBS_CPP = """#include "strata/kernels/fixture.hpp"

namespace strata::kernels {
void f_metal_only(int x) { (void) x; }   // Metal's own definition: the CUDA/HIP side must still flag it
namespace dp4a {
void block_bytes(int x) { (void) x; }    // ... and dp4a's block_bytes, stubbed for the Mac
}
"""

GENERATE_CPP = """#include "strata/kernels/fixture.hpp"
int main() { strata::kernels::f_shared(0); return 0; }
"""

METAL_CMAKE = """set(SAGUARO_METAL_HOST_SOURCES
  ${S}/core/caller.cpp
  ${S}/core/ggml_user.cpp)
add_executable(strata ${S}/program/generate.cpp)
"""


def fixture(root: Path, fixed: bool = False):
    """a mini repo in the rc2 shape (fixed=False) or the rc3 shape (fixed=True: the stubs and the CUDA sources
    between them define everything the host sources reference).  The host set is caller.cpp and ggml_user.cpp (the
    ggml one is skipped for want of a checkout, as on a box without third_party/llama.cpp); generate.cpp is the
    strata executable; metal/src/engine/stubs.cpp is the Metal stub library; src/kernels/cuda/defs.cu the CUDA
    side's definitions."""
    qfn = root / "engines" / "qfn"
    (qfn / "include" / "strata" / "kernels").mkdir(parents=True)
    (qfn / "metal" / "include" / "metal_compat").mkdir(parents=True)
    (qfn / "metal" / "src" / "engine").mkdir(parents=True)
    (qfn / "src" / "core").mkdir(parents=True)
    (qfn / "src" / "kernels" / "cuda").mkdir(parents=True)
    (qfn / "src" / "program").mkdir(parents=True)
    (qfn / "include" / "strata" / "kernels" / "fixture.hpp").write_text(FIXTURE_HPP)
    (qfn / "metal" / "CMakeLists.txt").write_text(METAL_CMAKE)
    (qfn / "metal" / "src" / "engine" / "stubs.cpp").write_text(
        STUBS_CPP + ("void f_cuda_only(int x) { (void) x; }\nvoid f_nowhere(int x) { (void) x; }\n"
                     if fixed else "") + "}\n")
    (qfn / "src" / "core" / "caller.cpp").write_text(CALLER_CPP)
    (qfn / "src" / "core" / "ggml_user.cpp").write_text(GGML_USER_CPP)
    (qfn / "src" / "kernels" / "cuda" / "defs.cu").write_text(
        DEFS_CU + ("void f_nowhere(int x) { (void) x; }\nvoid f_metal_only(int x) { (void) x; }\n"
                   if fixed else "") + "}\n")
    (qfn / "src" / "program" / "generate.cpp").write_text(GENERATE_CPP)


def phase1_fixture(root: Path, drifted: bool):
    """a mini repo for phase 1: the platform/ and core/ entries of the host set, plat.cpp defining strata::
    platform's symbol in both worlds (drifted=False) or with a signature that differs between them (drifted=True,
    the 12-05 numa_bind shape)."""
    qfn = root / "engines" / "qfn"
    (qfn / "metal" / "include" / "metal_compat").mkdir(parents=True)
    (qfn / "src" / "platform").mkdir(parents=True)
    (qfn / "src" / "core").mkdir(parents=True)
    (qfn / "metal" / "CMakeLists.txt").write_text(
        "set(SAGUARO_METAL_HOST_SOURCES\n  ${S}/platform/plat.cpp\n  ${S}/core/cor.cpp)\n")
    plat = ("namespace strata::platform {\n"
            + ("#if defined(__linux__)\nint plat_fn(int x) { return x; }\n#else\nint plat_fn(long x) { return (int) x; }\n#endif\n"
               if drifted else "int plat_fn(int x) { return x; }\n")
            + "}\n")
    (qfn / "src" / "platform" / "plat.cpp").write_text(plat)
    (qfn / "src" / "core" / "cor.cpp").write_text("namespace strata::core { int cor_fn(int x) { return x; } }\n")


def kind_of(src: str, name: str = "f") -> str:
    stripped = C.strip_cpp(src)
    m = re.search(rf"\b{name}\s*\(", stripped)
    close = C.match_paren(stripped, m.end() - 1)
    return C.declarator_kind(stripped, close)


def scan(src: str, candidates):
    stripped = C.strip_cpp(src)
    starts, directives = C.line_index(stripped)
    return C.scan_text(stripped, starts, directives, candidates)


class ParseUnits(unittest.TestCase):
    def test_the_strip_blanks_comments_and_strings(self):
        src = ('int a; // a comment\n'
               'const char* s = "str // not a comment";\n'
               "char c = '\\'';   // an escaped quote inside a char literal\n"
               'const char* r = R"(raw // ( not a comment)";\n'
               '/* block // comment */ int b;\n')
        stripped = C.strip_cpp(src)
        self.assertEqual(stripped.count("\n"), src.count("\n"), "the line numbers must survive")
        for ghost in ("a comment", "not a comment", "raw //", "block // comment"):
            self.assertNotIn(ghost, stripped)
        self.assertIn("int a;", stripped)
        self.assertIn("int b;", stripped)

    def test_directive_lines_and_their_continuations_are_flagged(self):
        src = "#define A \\\n    1\nint x;\n#define B 2\n"
        starts, directives = C.line_index(src)
        self.assertEqual(directives, [True, True, False, True, False])   # the trailing newline's empty last line
        self.assertEqual(starts[0], 0)
        self.assertEqual(len(starts), 5)

    def test_declarator_kind_reads_the_window(self):
        self.assertEqual(kind_of("void f(int);"), "decl")
        self.assertEqual(kind_of("int f(int) { return 1; }"), "def")
        self.assertEqual(kind_of("x = f(g(1)) + 2;", "g"), "call")   # a window opening on ')' is a call

    def test_the_header_scan_reads_names_where_they_stand(self):
        hdr = """namespace strata::kernels {
void ok(int);
inline void inl(int) { }
namespace nested {
void deep(int);
}
strata::kernels::qualified_name(int);
struct S {
    void member(int);
};
}
"""
        got = scan(hdr, None)
        self.assertEqual(set(got), {"ok", "inl", "deep"})
        self.assertEqual(got["ok"][2], "strata::kernels")
        self.assertEqual(got["deep"][2], "strata::kernels::nested", "the nested namespace's path")
        self.assertIs(got["inl"][1], True, "the inline definition is flagged")

    def test_the_source_scan_reads_calls_inside_try_else_and_do(self):
        src = """namespace strata::kernels {
void target(int);
}
void user() {
    try {
        strata::kernels::target(1);
    } catch (...) {
    }
    if (1) {
    } else {
        strata::kernels::target(2);
    }
    do {
        strata::kernels::target(3);
    } while (0);
}
"""
        got = scan(src, {"target"})
        self.assertEqual(len(got["target"]["calls"]), 3,
                         "a '{' after try / else / do opens a function frame, not a namespace's")

    def test_the_source_scan_reads_definitions_and_ignores_members(self):
        src = """namespace strata::kernels {
void target(int) { }
struct S { void target(int); };
void user() { strata::kernels::target(1); void (*q)(int) = &target; q(2); }
}
"""
        got = scan(src, {"target"})
        self.assertEqual(len(got["target"]["defs"]), 1)
        self.assertEqual(len(got["target"]["calls"]), 2, "the call and the &target reference")

    def test_qualified_symbols_resolve_and_members_do_not(self):
        declared_paths = {"strata::kernels::f": "f",
                          "strata::kernels::dp4a::block_bytes": "block_bytes",
                          "strata::kernels::sm75mma::block_bytes": "block_bytes"}
        candidates = {"f", "block_bytes", "open"}
        ambiguous = {"block_bytes"}
        resolve = lambda s: C.resolve_kernel_symbol(s, declared_paths, candidates, ambiguous)  # noqa: E731
        self.assertEqual(resolve("strata::kernels::f(int)"), "f")
        self.assertEqual(resolve("strata::kernels::dp4a::block_bytes(int)"), "block_bytes")
        self.assertEqual(resolve("strata::kernels::sm75mma::block_bytes(int)"), "block_bytes")
        self.assertEqual(resolve("strata::kernels::f<int>(int)"), "f", "explicit template arguments")
        self.assertEqual(resolve("strata::kernels::f[abi:cxx11]()"), "f", "the ABI tag")
        self.assertIsNone(resolve("strata::kernels::block_bytes(int)"),
                          "an unqualified ambiguous leaf resolves to nothing")
        self.assertIsNone(resolve("strata::kernels::PleTable::open()"), "a member's")
        self.assertIsNone(resolve("strata::kernels::cpu::expert_layout()"), "a deeper namespace's")
        self.assertIsNone(resolve("strata::core::f()"), "not the kernels'")

    def test_the_host_set_is_read_from_the_cmakelists(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            got = [p.relative_to(root).as_posix() for p in C.host_sources_full(root)]
            self.assertEqual(got, ["engines/qfn/src/core/caller.cpp", "engines/qfn/src/core/ggml_user.cpp"])
            cmake = root / "engines" / "qfn" / "metal" / "CMakeLists.txt"
            moved = cmake.read_text().replace("set(SAGUARO_METAL_HOST_SOURCES", "set(SOME_OTHER_SET")
            cmake.write_text(moved)
            with self.assertRaises(SystemExit):
                C.host_sources_full(root)
            cmake.write_text(METAL_CMAKE.replace("caller.cpp", "ghost.cpp"))
            with self.assertRaises(SystemExit):
                C.host_sources_full(root)


@unittest.skipUnless(HAS_CC, "no C++ compiler (c++ / g++ / clang++) on this box")
class DefinitionsPhaseEndToEnd(unittest.TestCase):
    def test_the_rc2_shape_fails_on_both_sides(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            gaps, n_declared, n_referenced, skipped, failures, error = C.backend_definition_gaps(
                root, C.compiler(), None)
            self.assertIsNone(error)
            self.assertEqual(failures, [])
            self.assertEqual({(g[0], g[1]) for g in gaps}, {
                ("f_cuda_only", "Metal"),        # called by the host source, defined only under src: rc2's shape
                ("f_nowhere", "Metal"),
                ("f_nowhere", "CUDA/HIP"),       # defined in no backend at all
                ("f_metal_only", "CUDA/HIP"),    # defined only in metal/src: the CUDA/HIP builds lack it
            }, f"{sorted(gaps)}")
            self.assertEqual([s[0].name for s in skipped], ["ggml_user.cpp"])
            self.assertIn("ggml.h", skipped[0][1])
            self.assertEqual(n_declared, 8, "the eight free-function leaves the header declares (the member and "
                                            "the macro-free names out; block_bytes is one leaf, two namespaces)")
            self.assertNotIn("f_dead", {g[0] for g in gaps})      # dead after the early return: not a reference
            self.assertNotIn("f_folded", {g[0] for g in gaps})    # folded away at -O2: not a reference
            self.assertNotIn("block_bytes", {g[0] for g in gaps})  # the ambiguous leaf, resolved by qualified name
            self.assertNotIn("f_inline", {g[0] for g in gaps})    # header-inline: defined for every backend
            self.assertGreaterEqual(n_referenced, 5)

    def test_the_fixed_shape_passes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root, fixed=True)
            out = io.StringIO()
            with redirect_stdout(out):
                rc = C.backend_definitions_phase(root, C.compiler(), None)
            self.assertEqual(rc, 0, out.getvalue())
            self.assertIn("all defined in every backend", out.getvalue())

    def test_no_compiler_skips_the_metal_side(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            gaps, _n, _r, _s, _f, error = C.backend_definition_gaps(root, None, None)
            self.assertIsNone(error)
            self.assertEqual({(g[0], g[1]) for g in gaps}, {
                ("f_nowhere", "CUDA/HIP"), ("f_metal_only", "CUDA/HIP"),
            }, "the textual side still runs; the Metal side's references were not built")

    def test_a_moved_source_set_is_a_fail(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            cmake = root / "engines" / "qfn" / "metal" / "CMakeLists.txt"
            cmake.write_text(METAL_CMAKE.replace("set(SAGUARO_METAL_HOST_SOURCES", "set(SOME_OTHER_SET"))
            out = io.StringIO()
            with redirect_stdout(out):
                rc = C.backend_definitions_phase(root, C.compiler(), None)
            self.assertEqual(rc, 1)
            self.assertIn("FAIL backend definitions", out.getvalue())
            cmake.write_text(METAL_CMAKE.replace("caller.cpp", "ghost.cpp"))
            out = io.StringIO()
            with redirect_stdout(out):
                rc = C.backend_definitions_phase(root, C.compiler(), None)
            self.assertEqual(rc, 1)
            self.assertIn("ghost.cpp", out.getvalue())


@unittest.skipUnless(HAS_CC, "no C++ compiler (c++ / g++ / clang++) on this box")
class CompilePhase(unittest.TestCase):
    def test_phase_one_passes_on_a_clean_fixture(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            phase1_fixture(root, drifted=False)
            out = io.StringIO()
            with redirect_stdout(out):
                rc = C.compile_phase(root, C.compiler(), None)
            self.assertEqual(rc, 0, out.getvalue())

    def test_phase_one_names_a_drifted_stub(self):
        # (the 12-05 numa_bind shape: the Linux world takes the new signature, the #else stub kept the old one)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            phase1_fixture(root, drifted=True)
            out = io.StringIO()
            with redirect_stdout(out):
                rc = C.compile_phase(root, C.compiler(), None)
            self.assertEqual(rc, 1)
            self.assertIn("plat_fn", out.getvalue())


class RealTree(unittest.TestCase):
    def test_the_real_tree_is_clean_on_the_textual_side(self):
        # (the compile side of the real tree is the three-minute run this module does not repeat: the plan's proof
        # ran it - HEAD exit 0, v1.3.11-rc2 exit 1 naming the four P40 entry points)
        gaps, n_declared, _n, _s, _f, error = C.backend_definition_gaps(REPO, None, None)
        self.assertIsNone(error)
        self.assertGreater(n_declared, 600)
        self.assertEqual([g for g in gaps if g[1] == "CUDA/HIP"], [],
                         "a CUDA/HIP gap on this tree: a source under engines/qfn/src calls a kernel entry point "
                         "no source under src nor any header under engines/qfn/include defines")


if __name__ == "__main__":
    unittest.main()