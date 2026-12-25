"""tools/test_check_pre75.py - the Pascal-tier engines' CUDA sources must keep every sm_70+ device intrinsic inside
a guard an sm_61 pass does not compile (1.2.5 shipped saguaro-ik2 with an unguarded __nanosleep and the P40 build
broke; GitHub's runners cannot build CUDA for sm_61 to catch it).  No GPU, no toolkit.

    python -m unittest tools.test_check_pre75
"""
from pathlib import Path
import re
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_pre75 as C  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def fixture(root: Path):
    """a mini repo: one ik2-shaped and one ling-shaped target in the root CMakeLists.txt, one strata-shaped build
    target plus one CUDA test target under engines/qfn, a guarded / unguarded / nested / #else case per world, and a
    .cuh reached only through an include."""
    (root / "src" / "ik2").mkdir(parents=True)
    (root / "src" / "ling").mkdir(parents=True)
    (root / "CMakeLists.txt").write_text(
        "add_library(ik2_kernels STATIC src/ik2/kern.cu)\n"
        "add_executable(saguaro-ik2 src/ik2/main.cu)\n"
        "target_link_libraries(saguaro-ik2 PRIVATE ik2_kernels Threads::Threads)\n"
        "add_executable(saguaro-ling src/ling/ling_main.cu)\n")
    (root / "src" / "ik2" / "kern.cu").write_text(
        "__device__ void spin() {\n"
        "#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700   // (the house guard: fine)\n"
        "    __nanosleep(200);\n"
        "#endif\n"
        "#if defined(MAYA_USE_HIP)\n"
        "    __nanosleep(1);                      // HIP only: fine\n"
        "#else\n"
        "    __nanosleep(1);                      // CUDA only - an sm_61 pass compiles it: offender\n"
        "#endif\n"
        "#ifndef SAGUARO_PRE75_BUILD\n"
        "    __nanosleep(1);                      // the ik2 build does not define that: offender\n"
        "#endif\n"
        "}\n")
    (root / "src" / "ik2" / "main.cu").write_text(
        '#include "helpers.cuh"\n'
        "int main() { return 0; }\n")
    (root / "src" / "ik2" / "helpers.cuh").write_text(
        "#pragma once\n"
        "__device__ void h() { __nanosleep(4); }   // reached through the include: offender\n")
    (root / "src" / "ling" / "ling_main.cu").write_text(
        "__global__ void tc() {\n"
        "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700\n"
        "    __trap();                            // the hy4 L5 shape: trap branch: fine\n"
        "#else\n"
        "    nvcuda::wmma::mma_sync(c, a, b, c);  // the >= 700 branch: fine\n"
        "#endif\n"
        "#if defined(MAYA_LING_SWIGLU)\n"
        "    __nanosleep(1);                      // the ling tier defines it: offender\n"
        "#endif\n"
        "}\n")
    qfn = root / "engines" / "qfn"
    (qfn / "src" / "kernels" / "cuda").mkdir(parents=True)
    (qfn / "src" / "program").mkdir(parents=True)
    (qfn / "CMakeLists.txt").write_text(
        "set(_k_srcs src/kernels/cuda/a.cu)\n"
        "add_library(qfn_kernels STATIC ${_k_srcs} src/kernels/cuda/b.cu)\n"
        "add_executable(strata src/program/generate.cpp)\n"
        "target_link_libraries(strata PRIVATE qfn_kernels)\n"
        "add_executable(parity_test src/program/parity_test.cu)\n")   # a CUDA test target, not a build target
    (qfn / "src" / "kernels" / "cuda" / "a.cu").write_text(
        "#include \"more.cuh\"\n"
        "__global__ void tc() {\n"
        "#if __CUDA_ARCH__ >= 750\n"
        "    wmma::mma_sync(c, a, b, c);          // a per-arch branch: fine\n"
        "#endif\n"
        "#ifdef SAGUARO_PRE75_BUILD\n"
        "    __nanosleep(1);                      // strata's sm_61 build defines it: offender\n"
        "#endif\n"
        "    puts(\"cp.async would be fine here: it is a string\");\n"
        "}\n")
    (qfn / "src" / "kernels" / "cuda" / "b.cu").write_text(
        "__device__ void cp(void* s, const void* g) {\n"
        "    asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\\n\" ::\"r\"(1), \"l\"(g));\n"
        "}\n"
        "__device__ unsigned m(unsigned msk, unsigned v) {\n"
        "    return __match_any_sync(msk, v);     // sm_70: offender\n"
        "}\n")
    (qfn / "src" / "kernels" / "cuda" / "more.cuh").write_text(
        "#pragma once\n"
        "__device__ void wmma_here() {\n"
        "#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700\n"
        "    wmma::fill_fragment(f, 0.f);         // guarded after all: fine\n"
        "#endif\n"
        "    asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0}, [%1];\\n\"\n"
        "                 : \"=r\"(r) : \"r\"(a));   // the PTX is on the next line: offender\n"
        "}\n")
    (qfn / "src" / "program" / "generate.cpp").write_text("int main() { return 0; }\n")
    (qfn / "src" / "kernels" / "cuda" / "not_built.cu").write_text(
        "__device__ void x() { __nanosleep(1); }  // no target names this file: not scanned\n")
    (qfn / "src" / "program" / "parity_test.cu").write_text(
        "__device__ void spin_wait() { __nanosleep(200); }   // a CUDA test target's own source: offender\n")


class CheckPre75(unittest.TestCase):
    def test_the_check_passes_on_this_tree(self):
        # 1.2.6's base carries the ik2 mailbox fix (1a4b5a427): if it is not on the base, this is the line that fails
        bad = C.check(REPO)
        self.assertEqual(bad, [], "\n".join(f"{f}:{n}: {what}" for f, n, _name, what in bad))

    def test_the_ik2_mailbox_guard_is_load_bearing(self):
        text = (REPO / "src" / "ik2" / "ik2_kernels.cu").read_text(encoding="utf-8")
        self.assertEqual([name for _, name, _ in C.offenders("src/ik2/ik2_kernels.cu", text, C.WORLD_IK2)], [])
        unguarded = re.sub(r"#if[^\n]*__CUDA_ARCH__[^\n]*\n(\s*__nanosleep\([^)]*\);)\n#endif", r"\1", text)
        self.assertNotEqual(unguarded, text, "the 1a4b5a427 guard moved: adapt this test to its new form")
        # (what 1.2.5 was: take the guard away and the check must name the line)
        self.assertEqual([name for _, name, _ in C.offenders("src/ik2/ik2_kernels.cu", unguarded, C.WORLD_IK2)],
                         ["__nanosleep"])

    def test_the_targets_are_read_from_the_cmakelists(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            got = {(f, name) for f, _, name, _what in C.check(root)}
            self.assertEqual(got, {
                ("src/ik2/kern.cu", "__nanosleep"),            # the #else of a HIP block, the pre75 #ifndef
                ("src/ik2/helpers.cuh", "__nanosleep"),        # through the include of a target's source
                ("src/ling/ling_main.cu", "__nanosleep"),      # the ling world defines MAYA_LING_SWIGLU; the trap
                ("engines/qfn/src/kernels/cuda/a.cu", "__nanosleep"),   # inside SAGUARO_PRE75_BUILD: strata's sm_61
                ("engines/qfn/src/kernels/cuda/b.cu", "inline PTX"),    # cp.async
                ("engines/qfn/src/kernels/cuda/b.cu", "__match_*_sync"),
                ("engines/qfn/src/kernels/cuda/more.cuh", "inline PTX"),   # ldmatrix: the asm body's own line
                ("engines/qfn/src/program/parity_test.cu", "__nanosleep"),   # a CUDA test target's source: scanned
            }, f"{sorted(got)}")   # and nothing from not_built.cu: no target lists it

    def test_the_exception_list_quiets_a_named_pair(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            key = ("src/ik2/kern.cu", "__nanosleep")
            C.EXCEPTIONS[key] = "test: the whole file stays"
            try:
                got = {(f, name) for f, _, name, _what in C.check(root)}
                self.assertNotIn(key, got)
                self.assertIn(("engines/qfn/src/kernels/cuda/b.cu", "__match_*_sync"), got)
            finally:
                del C.EXCEPTIONS[key]

    def test_the_hy4_wmma_trap_guard_is_load_bearing(self):
        # (1.2.8 l5: saguaro-ling links src/hy4/hy4_kernels.cu - the 12-02 P40 build died on its ungarded wmma)
        rel = "src/hy4/hy4_kernels.cu"
        text = (REPO / rel).read_text(encoding="utf-8")
        self.assertEqual([name for _, name, _ in C.offenders(rel, text, C.WORLD_LING)], [])
        unguarded = re.sub(r"#if defined\(__CUDA_ARCH__\) && __CUDA_ARCH__ < 700\n\s*__trap\(\);[^\n]*\n#else\n",
                           "", text)
        self.assertNotEqual(unguarded, text, "the L5 trap guard moved: adapt this test to its new form")
        self.assertIn("wmma", [name for _, name, _ in C.offenders(rel, unguarded, C.WORLD_LING)])

    def test_the_ling_targets_are_read_from_the_cmakelists(self):
        got = {f for f, worlds in C.cuda_files(REPO).items() if C.WORLD_LING in worlds}
        self.assertTrue({"src/hy4/hy4_kernels.cu", "src/ling/ling_main.cu", "src/ds4/ds4_iq.cu",
                         "tests/ling_kernels_test.cu", "tests/ling_mixed_gu_test.cu",
                         "tests/ling_mv_heads_parity_test.cu"} <= got, sorted(got)[:8])

    def test_the_ds4_targets_are_read_from_the_cmakelists(self):
        # (1.2.8 p3: saguaro-ds4's Pascal tier - the engine's own CUDA sources and its linked libraries,
        #  read under a plain 610 pass: the maya-ds4 target defines nothing of its own)
        got = {f for f, worlds in C.cuda_files(REPO).items() if C.WORLD_DS4 in worlds}
        self.assertTrue({"src/ds4/ds4_kernels.cu", "src/ds4/ds4_iq.cu", "src/ds4/ds4_gguf.cu",
                         "src/ds4/ds4_model.cu", "src/ds4/ds4_vision.cu", "src/ds4/ds4_pcie.cuh"} <= got,
                        sorted(got)[:8])

    def test_the_qfn_test_executables_are_read_from_the_cmakelists(self):
        # (sm61-nanosleep-test #4: engines/qfn's test executables were outside the scanned set -
        #  SAGUARO_BUILD_TESTS defaults ON where tests/ and bench/micro exist, so a default Pascal build
        #  compiles them; the target list is read from the CMakeLists, so a new test target is covered)
        got = {f for f, worlds in C.cuda_files(REPO).items() if C.WORLD_QFN in worlds}
        self.assertTrue({"engines/qfn/src/prefill/gdn_rec_parity.cu",
                         "engines/qfn/tests/kernels/p40_gdn_step_test.cu",
                         "engines/qfn/src/basinkv/basinkv_test.cu"} <= got, sorted(got)[:8])

    def test_the_ds4_wmma_trap_guard_is_load_bearing(self):
        # (the L5 trap shape in ds4_iq.cu's set_tc_kernel: take it away and the Pascal pass compiles the WMMA body)
        rel = "src/ds4/ds4_iq.cu"
        text = (REPO / rel).read_text(encoding="utf-8")
        self.assertEqual([name for _, name, _ in C.offenders(rel, text, C.WORLD_DS4)], [])
        unguarded = re.sub(r"#elif defined\(__CUDA_ARCH__\) && __CUDA_ARCH__ < 700\n\s*__trap\(\);[^\n]*\n",
                           "", text)
        self.assertNotEqual(unguarded, text, "the P3 trap guard moved: adapt this test to its new form")
        self.assertIn("wmma", [name for _, name, _ in C.offenders(rel, unguarded, C.WORLD_DS4)])

    def test_nested_guards_and_the_neutral_ases_stay_clear(self):
        src = (
            "#if defined(SOME)\n"
            "#if __CUDA_ARCH__ >= 700\n"
            "  __nanosleep(1);                  // nested inside a >= 700: fine\n"
            "#endif\n"
            "#endif\n"
            "#if __CUDA_ARCH__ >= 800\n"
            "#ifdef MESH\n"
            "  asm volatile(\"mma.sync.aligned.x\" :: );\n"   # only for sm_80+: fine
            "#endif\n"
            "#else\n"
            "  asm volatile(\"redux.sync.add.u32 %0, %1, %2;\" : : \"r\"(a), \"r\"(b));\n"   # not on the list: fine
            "#endif\n"
            "#ifndef __CUDA_ARCH__\n"
            "  __nanosleep(1);                  // host only: fine\n"
            "#endif\n"
            "#define NO_SLEEP\n"
            "#ifdef NO_SLEEP\n"
            "  __nanosleep(1);                  // the file's own define is tracked: compiled, offender\n"
            "#endif\n"
            "__device__ void g() { cg::this_grid().sync(); }   // offender\n")
        self.assertEqual(sorted(name for _, name, _ in C.offenders("x.cu", src, C.WORLD_IK2)),
                         ["__nanosleep", "grid sync"])

    def test_the_sm60_pass_flags_a_raw_dp4a(self):
        """GP100 (cc 6.0) has no __dp4a: the sm_60 world flags a raw call, the sm_61 world and STRATA_DP4A do not"""
        src = ("#include \"saguaro_qfn/kernels/dp4a.hpp\"\n"
               "__device__ int f(int a, int b) {\n"
               "    int s = STRATA_DP4A(a, b, 0);          // the house form: fine\n"
               "#if __CUDA_ARCH__ >= 610\n"
               "    s = __dp4a(a, b, s);                   // guarded to 6.1+: fine\n"
               "#endif\n"
               "    return __dp4a(a, b, s);                // raw: an sm_60 offender\n"
               "}\n")
        self.assertEqual([(no, name) for no, name, _ in C.offenders("x.cu", src, C.WORLD_QFN60)], [(7, "__dp4a")])
        self.assertEqual([(no, name) for no, name, _ in C.offenders("x.cu", src, C.WORLD_IK2_60)], [(7, "__dp4a")])
        self.assertEqual(C.offenders("x.cu", src, C.WORLD_QFN), [])
        # every engines/qfn source is read in the sm_60 world too, and the real dp4a header's sm_60 branch is clean
        files = C.cuda_files(REPO)
        qfn = {f for f, worlds in files.items() if C.WORLD_QFN in worlds}
        self.assertTrue(qfn)
        self.assertEqual({f for f in qfn if C.WORLD_QFN60 not in files[f]}, set())
        hdr = "engines/qfn/include/saguaro_qfn/kernels/dp4a.hpp"
        self.assertEqual(C.offenders(hdr, (REPO / hdr).read_text(), C.WORLD_QFN60), [])


if __name__ == "__main__":
    unittest.main()
