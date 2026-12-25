"""tools/test_check_non_linux.py - the backend-definitions phase (check_non_linux's phase 2) must catch the
1.3.11-rc2 class: a kernel entry point the Metal build's host sources reference but the Metal source set does not
define - the shape that passed phase 1's two-world symbol comparison and broke the Mac's link.  The fixtures are
mini repos whose host sources are compiled with the box's C++ compiler in the Mac-approximation world at -O2 and
whose objects' undefined symbols are the reference set; the dead-code and constant-folded cases prove that set is
the link's, not the source's (what rc2's verify.cpp and the -O2 Mac build each drop).  The textual sides - the
declared set, the definitions, the CUDA/HIP callers - need no compiler and are tested without one.  No GPU, no
Apple toolchain, nothing run.

    python -m unittest tools.test_check_non_linux

The stub-syntax phase (check_non_linux's phase 3) gets the beta.11 shape's own fixtures: a shared header's class
member and the kernel library's out-of-line stub for it, in step or drifted - the drifted stub (the declaration
gained a defaulted parameter, the stub kept the old one) is an error only where declaration and definition are
compiled together, so the phase's -fsyntax-only compile is the catch, and a generated file's fail names the
generator's regeneration path.  StubSyntaxPhase covers both verdicts and the phase's skips (a header this box
does not have, a source that compiles only as it lands).

Also (gate-parallel-scratch): two release gates started at once from one tree must not share the check's work
folder - 12-18 (mangonel + paul, beta.5) they both wrote scratch/check-non-linux/*.o and one gate refused to deploy
on an "nm failed" its parallel run had caused.  Every run now takes a fresh tempfile.mkdtemp folder under the
tree's scratch/ (main), shared by its phases and removed after; TwoRunsAtOnce runs two mains at once against a
mini repo with the compile replaced by a recorder.
"""
from contextlib import redirect_stdout
import io
import re
import sys
import tempfile
import contextlib
import shutil
import threading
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

CALLER_CPP = """#include "saguaro_qfn/kernels/fixture.hpp"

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

DEFS_CU = """#include "saguaro_qfn/kernels/fixture.hpp"

namespace strata::kernels {
namespace dp4a {
void block_bytes(int x) { (void) x; }   // defined under src: the CUDA/HIP side finds it
}
void f_cuda_only(int x) { (void) x; }
void f_dead(int x) { (void) x; }
void f_folded(int x) { (void) x; }
"""

STUBS_CPP = """#include "saguaro_qfn/kernels/fixture.hpp"

namespace strata::kernels {
void f_metal_only(int x) { (void) x; }   // Metal's own definition: the CUDA/HIP side must still flag it
namespace dp4a {
void block_bytes(int x) { (void) x; }    // ... and dp4a's block_bytes, stubbed for the Mac
}
"""

GENERATE_CPP = """#include "saguaro_qfn/kernels/fixture.hpp"
int main() { strata::kernels::f_shared(0); return 0; }
"""

# MU-8: the Mac build's host sources are read from engines/qfn's one source list - every set the check needs,
# the fixture's entries in the ones it fills (an empty set(...) is a legal entry: the parser takes its empty list)
QFN_SRC_SETS = ("SAGUARO_QFN_SRC_CORE", "SAGUARO_QFN_SRC_ENGINE", "SAGUARO_QFN_SRC_ENGINE_METAL",
                "SAGUARO_QFN_SRC_PREFILL_HOST", "SAGUARO_QFN_SRC_NGRAM", "SAGUARO_QFN_SRC_SPEC",
                "SAGUARO_QFN_SRC_TURBO", "SAGUARO_QFN_SRC_SCHED", "SAGUARO_QFN_SRC_SCHED_GPU",
                "SAGUARO_QFN_SRC_PLATFORM", "SAGUARO_QFN_SRC_OBS", "SAGUARO_QFN_SRC_MODEL",
                "SAGUARO_QFN_SRC_MEM", "SAGUARO_QFN_SRC_SERVE", "SAGUARO_QFN_SRC_CONV",
                "SAGUARO_QFN_SRC_EXEC", "SAGUARO_QFN_SRC_METAL_EXTRA")


def qfn_sources_cmake(entries_by_set: dict) -> str:
    out = []
    for v in QFN_SRC_SETS:
        entries = entries_by_set.get(v)
        out.append(f"set({v})" if not entries else f"set({v}\n  " + "\n  ".join(entries) + ")")
    return "\n".join(out) + "\n"


METAL_CMAKE = qfn_sources_cmake({"SAGUARO_QFN_SRC_CORE": ["src/core/caller.cpp", "src/core/ggml_user.cpp"]})

# phase 3's fixtures: the beta.11 shape - a shared header's class member and the kernel library's out-of-line
# stub for it, either in step (STUB_OK_CPP) or drifted (STUB_DRIFTED_CPP: the declaration's trailing defaulted
# parameter never reached the stub, so the stub matches no declaration - an error only where the two are
# compiled together, the Mac's build)
STUB_HDR_HPP = """#pragma once
#include <cstdint>
namespace strata::prefill {
class Gemm {
public:
    void native(const uint16_t* X, int64_t n, const char* tensor_name = nullptr);
};
}
"""

STUB_OK_CPP = """#include "saguaro_qfn/prefill/stub_fixture.hpp"
namespace strata::metal_engine { void missing(const char* name); }
auto strata::prefill::Gemm::native(const uint16_t* p0, int64_t p1, const char* p2) -> void {
    strata::metal_engine::missing("strata::prefill::Gemm::native");
}
"""

STUB_DRIFTED_CPP = """#include "saguaro_qfn/prefill/stub_fixture.hpp"
namespace strata::metal_engine { void missing(const char* name); }
auto strata::prefill::Gemm::native(const uint16_t* p0, int64_t p1) -> void {
    strata::metal_engine::missing("strata::prefill::Gemm::native");
}
"""


def fixture(root: Path, fixed: bool = False):
    """a mini repo in the rc2 shape (fixed=False) or the rc3 shape (fixed=True: the stubs and the CUDA sources
    between them define everything the host sources reference).  The host set is caller.cpp and ggml_user.cpp (the
    ggml one is skipped for want of a checkout, as on a box without third_party/llama.cpp); generate.cpp is the
    strata executable; metal/src/engine/stubs.cpp is the Metal stub library; src/kernels/cuda/defs.cu the CUDA
    side's definitions."""
    qfn = root / "engines" / "qfn"
    (qfn / "include" / "saguaro_qfn" / "kernels").mkdir(parents=True)
    (qfn / "metal" / "include" / "metal_compat").mkdir(parents=True)
    (qfn / "metal" / "src" / "engine").mkdir(parents=True)
    (qfn / "src" / "core").mkdir(parents=True)
    (qfn / "src" / "kernels" / "cuda").mkdir(parents=True)
    (qfn / "src" / "program").mkdir(parents=True)
    (qfn / "include" / "saguaro_qfn" / "kernels" / "fixture.hpp").write_text(FIXTURE_HPP)
    (qfn / "cmake").mkdir(parents=True, exist_ok=True)
    (qfn / "cmake" / "qfn_host_sources.cmake").write_text(METAL_CMAKE)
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
    (qfn / "cmake").mkdir(parents=True, exist_ok=True)
    (qfn / "cmake" / "qfn_host_sources.cmake").write_text(
        qfn_sources_cmake({"SAGUARO_QFN_SRC_PLATFORM": ["src/platform/plat.cpp"],
                           "SAGUARO_QFN_SRC_CORE": ["src/core/cor.cpp"]}))
    plat = ("namespace strata::platform {\n"
            + ("#if defined(__linux__)\nint plat_fn(int x) { return x; }\n#else\nint plat_fn(long x) { return (int) x; }\n#endif\n"
               if drifted else "int plat_fn(int x) { return x; }\n")
            + "}\n")
    (qfn / "src" / "platform" / "plat.cpp").write_text(plat)
    (qfn / "src" / "core" / "cor.cpp").write_text("namespace strata::core { int cor_fn(int x) { return x; } }\n")


def phase3_fixture(root: Path, stub_body: str, generated: bool = False):
    """a mini repo for phase 3: the shared header declaring a class member (the Gemm::native shape) and
    engines/qfn/metal/src/engine/stubs.cpp defining it out of line - the stub in step with the declaration
    (stub_body=STUB_OK_CPP) or drifted (STUB_DRIFTED_CPP, beta.11's shape).  generated=True carries the
    generator's header comment, so a fail names the regeneration path."""
    qfn = root / "engines" / "qfn"
    (qfn / "include" / "saguaro_qfn" / "prefill").mkdir(parents=True)
    (qfn / "metal" / "include" / "metal_compat").mkdir(parents=True)
    (qfn / "metal" / "src" / "engine").mkdir(parents=True)
    (qfn / "include" / "saguaro_qfn" / "prefill" / "stub_fixture.hpp").write_text(STUB_HDR_HPP)
    head = ("// metal/src/engine/stubs.cpp - GENERATED by metal/tools/gen_stubs.py: do not edit.\n"
            if generated else "")
    (qfn / "metal" / "src" / "engine" / "stubs.cpp").write_text(head + stub_body)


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
            cmake = root / "engines" / "qfn" / "cmake" / "qfn_host_sources.cmake"
            moved = cmake.read_text().replace("set(SAGUARO_QFN_SRC_CORE", "set(SOME_OTHER_SET")
            cmake.write_text(moved)
            with self.assertRaises(SystemExit):
                C.host_sources_full(root)
            cmake.write_text(METAL_CMAKE.replace("caller.cpp", "ghost.cpp"))
            with self.assertRaises(SystemExit):
                C.host_sources_full(root)


@unittest.skipUnless(HAS_CC, "no C++ compiler (c++ / g++ / clang++) on this box")
class DefinitionsPhaseEndToEnd(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux"), "compares the Linux world with -U__linux__: on another system the two are the same")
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
            cmake = root / "engines" / "qfn" / "cmake" / "qfn_host_sources.cmake"
            cmake.write_text(METAL_CMAKE.replace("set(SAGUARO_QFN_SRC_CORE", "set(SOME_OTHER_SET"))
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

    @unittest.skipUnless(sys.platform.startswith("linux"), "compares the Linux world with -U__linux__: on another system the two are the same")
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


@unittest.skipUnless(HAS_CC, "no C++ compiler (c++ / g++ / clang++) on this box")
class StubSyntaxPhase(unittest.TestCase):
    def test_a_stub_in_step_with_its_declaration_passes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            phase3_fixture(root, STUB_OK_CPP)
            out = io.StringIO()
            with redirect_stdout(out):
                rc = C.stub_syntax_phase(root, C.compiler(), None)
            self.assertEqual(rc, 0, out.getvalue())
            self.assertIn("1 of 1 source(s)", out.getvalue())

    def test_a_drifted_member_stub_fails(self):
        # (beta.11's shape: the declaration gained tensor_name, the stub kept the old one - an out-of-line
        # member definition that matches no declaration; silent on Linux until now, the Mac's compile breaks)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            phase3_fixture(root, STUB_DRIFTED_CPP)
            out = io.StringIO()
            with redirect_stdout(out):
                rc = C.stub_syntax_phase(root, C.compiler(), None)
            self.assertEqual(rc, 1)
            self.assertIn("native", out.getvalue())
            self.assertNotIn("gen_stubs.py", out.getvalue(),
                             "a hand-written file's fail does not carry the generator's note")

    def test_a_generated_file_fail_names_the_generator(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            phase3_fixture(root, STUB_DRIFTED_CPP, generated=True)
            out = io.StringIO()
            with redirect_stdout(out):
                rc = C.stub_syntax_phase(root, C.compiler(), None)
            self.assertEqual(rc, 1)
            self.assertIn("gen_stubs.py", out.getvalue())

    @unittest.skipUnless(sys.platform.startswith("linux"), "compares the Linux world with -U__linux__: on another system the two are the same")
    def test_a_header_this_box_does_not_have_is_a_named_skip(self):
        # (<mach-o/dyld.h>'s shape - stream.cpp and window.cpp's - a header only another system provides;
        # a name no box has, so the verdict does not depend on the box)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            phase3_fixture(root, STUB_OK_CPP)
            (root / "engines/qfn/metal/src/engine/needs_sdk.cpp").write_text(
                "#include <zzz_stub_fixture_no_such_header.h>\nint sdk_user(int x) { return x; }\n")
            out = io.StringIO()
            with redirect_stdout(out):
                rc = C.stub_syntax_phase(root, C.compiler(), None)
            self.assertEqual(rc, 0, out.getvalue())
            self.assertIn("SKIP", out.getvalue())
            self.assertIn("needs_sdk.cpp", out.getvalue())
            self.assertIn("1 of 2 source(s)", out.getvalue())

    def test_a_source_that_fails_in_both_worlds_is_a_fail(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            phase3_fixture(root, STUB_OK_CPP)
            (root / "engines/qfn/metal/src/engine/broken.cpp").write_text(
                'int broken(int x) { return "not an int"; }\n')
            out = io.StringIO()
            with redirect_stdout(out):
                rc = C.stub_syntax_phase(root, C.compiler(), None)
            self.assertEqual(rc, 1)
            self.assertIn("broken.cpp", out.getvalue())

    @unittest.skipUnless(sys.platform.startswith("linux"), "compares the Linux world with -U__linux__: on another system the two are the same")
    def test_a_source_that_compiles_only_as_it_lands_is_a_named_skip(self):
        # (a platform header's branchless world, pool_affinity_linux.hpp's shape: the Mac-approximation world
        # leaves it empty, the as-landed world compiles it)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            phase3_fixture(root, STUB_OK_CPP)
            (root / "engines/qfn/metal/src/engine/plat.cpp").write_text(
                "#if defined(__linux__)\nint plat_fn(int x) { return x; }\n#else\n"
                'int plat_fn(int x) { return "no"; }\n#endif\n')
            out = io.StringIO()
            with redirect_stdout(out):
                rc = C.stub_syntax_phase(root, C.compiler(), None)
            self.assertEqual(rc, 0, out.getvalue())
            self.assertIn("SKIP", out.getvalue())
            self.assertIn("plat.cpp", out.getvalue())

    def test_no_compiler_skips_the_phase(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            phase3_fixture(root, STUB_OK_CPP)
            out = io.StringIO()
            with redirect_stdout(out):
                rc = C.stub_syntax_phase(root, None, None)
            self.assertEqual(rc, 0)
            self.assertIn("SKIP", out.getvalue())

    def test_a_moved_stub_set_is_a_fail(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            phase3_fixture(root, STUB_OK_CPP)
            shutil.rmtree(root / "engines/qfn/metal/src/engine")
            out = io.StringIO()
            with redirect_stdout(out):
                rc = C.stub_syntax_phase(root, C.compiler(), None)
            self.assertEqual(rc, 1)
            self.assertIn("FAIL stub syntax", out.getvalue())


class MissingHeaderVerdicts(unittest.TestCase):
    """PLAN-old-compiler-gate item 5: a source skipped for a missing header is a skip only when the header is
    one another system provides; a header the tree HAS means the check's own include list lacks the path that
    resolves it (generate.cpp was skipped for src/strata_fmt/sf_json.h, which is in the tree) - a FAIL, never
    a skip.  The verdicts run against a fake compiler that answers with the compile's fatal-error line."""

    def _fake_cc(self, root: Path, missing: str) -> str:
        fake = root / "fake-cc"
        fake.write_text(f'#!/bin/bash\necho "gen.cpp:1:10: fatal error: {missing}: No such file or directory" '
                        f'>&2\nexit 1\n', encoding="utf-8")
        fake.chmod(fake.stat().st_mode | 0o111)
        return str(fake)

    def _mini_repo(self, root: Path, in_tree: bool):
        (root / "src").mkdir(parents=True)
        if in_tree:
            (root / "src" / "found_hdr.h").write_text("#pragma once\n")
        stubs = root / "stubs"
        stubs.mkdir()
        src = root / "engines" / "qfn" / "src" / "program" / "gen.cpp"
        src.parent.mkdir(parents=True)
        src.write_text('#include "found_hdr.h"\nint x;\n')
        return src, stubs

    @unittest.skipIf(sys.platform == "win32", "the fake compiler is a shell script")
    def test_a_missing_header_that_is_in_the_tree_is_a_fail(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src, stubs = self._mini_repo(root, in_tree=True)
            base = {"repo": root, "cc": self._fake_cc(root, "found_hdr.h"), "stubs": str(stubs)}
            path, status, detail = C._compile_metal_one((src, str(root / "out"), base, None))
            self.assertEqual(path, src)
            self.assertEqual(status, "fail")
            self.assertIn("found_hdr.h", detail)
            self.assertIn("src/found_hdr.h", detail, "the fail names the tree's file")

    @unittest.skipIf(sys.platform == "win32", "the fake compiler is a shell script")
    def test_a_missing_header_no_box_has_is_still_a_skip(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src, stubs = self._mini_repo(root, in_tree=False)
            base = {"repo": root, "cc": self._fake_cc(root, "zzz_no_such_header.h"), "stubs": str(stubs)}
            _path, status, detail = C._compile_metal_one((src, str(root / "out"), base, None))
            self.assertEqual(status, "skip")
            self.assertIn("this box does not have", detail)

    def test_the_tree_json_reader_is_found_by_the_include_it_was_written_with(self):
        # (the plan's case: generate.cpp reaches it as "strata_fmt/sf_json.h", the tree keeps it at
        # src/strata_fmt/sf_json.h, and the check's include list lacked the repo root's src/)
        got = C.header_in_tree(REPO, "strata_fmt/sf_json.h")
        self.assertEqual(got, REPO / "src" / "strata_fmt" / "sf_json.h")
        self.assertIsNone(C.header_in_tree(REPO, "zzz_no_such_header.h"))
        self.assertIsNone(C.header_in_tree(REPO, "<mach-o/dyld.h>"))

    def test_host_includes_carries_the_repo_src(self):
        inc = C.host_includes(REPO / "engines" / "qfn" / "src" / "program" / "generate.cpp",
                              {"repo": REPO, "stubs": str(REPO)}, None)
        self.assertIn(f"-I{REPO / 'src'}", inc)
        self.assertIn(f"-I{REPO / 'runtime' / 'platform' / 'include'}", inc,
                      "generate.cpp's saguaro/platform/lock.hpp (the qfn build carries this path)")
        self.assertIn(f"-I{REPO / 'runtime' / 'conv' / 'include'}", inc,
                      "generate.cpp's saguaro/conv/claims.hpp (strata's own target_include_directories)")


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


def scratch_fixture(root: Path):
    """a mini repo: one platform/ source in the metal build's host set and the metal_compat stub folder it
    copies from - enough for main() to reach check_one, which the test replaces.  The kernel library's source
    folder is there but empty: phase 3 runs in main() too and finds no source to compile."""
    (root / "engines/qfn/metal/include/metal_compat").mkdir(parents=True)
    (root / "engines/qfn/metal/src/engine").mkdir(parents=True)
    (root / "engines/qfn/src/platform").mkdir(parents=True)
    (root / "engines/qfn/cmake").mkdir(parents=True, exist_ok=True)
    (root / "engines/qfn/cmake/qfn_host_sources.cmake").write_text(
        qfn_sources_cmake({"SAGUARO_QFN_SRC_PLATFORM": ["src/platform/dummy.cpp"]}))
    (root / "engines/qfn/src/platform/dummy.cpp").write_text("// the non-Linux world's stub\n")
    (root / "engines/qfn/metal/include/metal_compat/dummy.h").write_text("#pragma once\n")


class TwoRunsAtOnce(unittest.TestCase):
    def setUp(self):
        (REPO / "scratch").mkdir(exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="cnl-fixture-", dir=REPO / "scratch"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        scratch_fixture(self.tmp)
        self.calls = []                     # (out_dir, stubs, existed_while_checking) each run's check_one saw
        self.errors = []
        self.returns = []                   # (B3 / gate-parallel-scratch #3: each run's main() return - a
                                            #  regression making main() exit non-zero on a clean run must
                                            #  fail the test, and the base discarded it)
        self.barrier = threading.Barrier(2, timeout=60)
        self._patch(C, "compiler", lambda: "c++")     # (a compiler on the box or the run SKIPs, never reaching
                                                       #  check_one - and no compiler is run: the recorder is)
        self._patch(C, "check_one", self.record)
        self.defs_work = []                 # the work folder each run's phase 2 was handed (int-14g: shared)
        self._patch(C, "backend_definitions_phase", lambda repo, cc, ggml, work=None: self.defs_work.append(work) or 0)

    def _patch(self, module, name, value):
        real = getattr(module, name)
        setattr(module, name, value)
        self.addCleanup(setattr, module, name, real)

    def record(self, args):
        """the recorder in place of the compile: it notes the run's work folder and its stub copy while the run
        holds them, waits for the other run to be here too (the two mains overlap for real), then passes."""
        out_dir, stubs = Path(args[1]), Path(args[2]["stubs"])
        self.calls.append((out_dir, stubs, out_dir.is_dir()))
        try:
            self.barrier.wait()
        except threading.BrokenBarrierError as e:
            self.errors.append(str(e))
        return args[0], "ok", ""

    def run_main(self):
        self.returns.append(C.main([str(self.tmp)]))

    def test_two_runs_at_once_use_different_folders(self):
        # (gate-parallel-scratch #1: one redirect_stdout for both threads - two concurrent ones cross, each
        #  swapping the process-global sys.stdout, so one run's output could land in the other's capture)
        with contextlib.redirect_stdout(io.StringIO()):
            threads = [threading.Thread(target=self.run_main) for _ in range(2)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=120)
        self.assertEqual(self.errors, [], "the two runs did not overlap (the barrier broke)")
        self.assertEqual(sorted(self.returns), [0, 0],
                         "each run's main() must return 0 on the clean fixture (B3 / gate-parallel-scratch "
                         "#3: the base discarded the return values, so a regression making main() exit "
                         "non-zero on a clean run passed)")
        self.assertEqual(len(self.calls), 2, "each run must reach check_one once (one source in the fixture)")
        first, second = (call[0] for call in self.calls)
        self.assertNotEqual(first, second, "two runs at once shared one work folder")
        for out_dir, stubs, existed in self.calls:
            self.assertTrue(existed, f"the run's work folder {out_dir} was not there while it checked")
            self.assertTrue(stubs.is_relative_to(out_dir),
                            f"the stub copy {stubs} is not inside the run's own folder {out_dir}")
            self.assertFalse(out_dir.exists(), f"the run's work folder {out_dir} was left behind")
        self.assertEqual(sorted(map(str, self.defs_work)), sorted(str(c[0]) for c in self.calls),
                         "each run's backend-definitions phase must use that run's own work folder")
        leftovers = [p for p in (self.tmp / "scratch").glob("check-non-linux-*")]
        self.assertEqual(leftovers, [], f"work folders left in the tree's scratch/: {leftovers}")


if __name__ == "__main__":
    unittest.main()