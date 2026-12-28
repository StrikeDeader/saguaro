"""tools/hip_syntax_check.py's static scan and command shapes, without a compiler: the scan names every
engine library of the HIP build whose sources reach <cuda_runtime.h> without the GPU runtime target's
interface (beta.11's strata_exec class) and passes on the tree as it stands; the sweep runs each database
entry's own flags with -fsyntax-only; the configure carries the toolchain adaptations documented in the tool.

    python -m unittest tools.test_hip_syntax_check -v
"""
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hip_syntax_check as H  # noqa: E402

REPO = H.REPO
SCRATCH = REPO / "scratch"

# A fixture engine tree: the GPU gate holds a library that reaches <cuda_runtime.h> through its header, the
# same source linked through the runtime target, the same linked to hip::host directly (strata_mmq's shape) and
# through a PUBLIC chain; a library that reaches nothing; a CUDA-only library that reaches (the HIP build never
# configures it); an executable that reaches (the plan's wording is libraries; the sweep covers executables).
FIXTURE_CMAKE = """\
if(SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP)
  add_library(reach_bad STATIC src/bad.cpp)
  add_library(reach_good STATIC src/good.cpp)
  target_link_libraries(reach_good PRIVATE ${_strata_gpu_runtime_target})
  add_library(reach_host STATIC src/good.cpp)
  target_link_libraries(reach_host PUBLIC hip::host)
  add_library(reach_chain STATIC src/good.cpp)
  target_link_libraries(reach_chain PUBLIC mid_lib)
  add_library(mid_lib STATIC src/mid.cpp)
  target_link_libraries(mid_lib PUBLIC ${_strata_gpu_runtime_target})
  add_library(no_reach STATIC src/plain.cpp)
  add_executable(reach_exe src/bad.cpp)
endif()
if(SAGUARO_ENABLE_CUDA)
  add_library(cuda_only STATIC src/bad.cpp)
endif()
"""
REACH_HPP = '#pragma once\n#include <cuda_runtime.h>\n'
MID_HPP = '#pragma once\n#include "reach.hpp"\n'


class Fixture(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(exist_ok=True)
        self.root = Path(tempfile.mkdtemp(dir=str(SCRATCH)))
        qfn = self.root / "engines" / "qfn"
        (qfn / "src").mkdir(parents=True)
        (qfn / "include").mkdir(parents=True)
        (qfn / "CMakeLists.txt").write_text(FIXTURE_CMAKE, encoding="utf-8")
        (qfn / "src" / "bad.cpp").write_text('#include "reach.hpp"\nint bad() { return 0; }\n', encoding="utf-8")
        (qfn / "src" / "good.cpp").write_text('#include "reach.hpp"\nint good() { return 0; }\n', encoding="utf-8")
        (qfn / "src" / "mid.cpp").write_text('#include "mid.hpp"\nint mid() { return 0; }\n', encoding="utf-8")
        (qfn / "src" / "plain.cpp").write_text('#include <vector>\nint plain() { return 0; }\n', encoding="utf-8")
        (qfn / "include" / "reach.hpp").write_text(REACH_HPP, encoding="utf-8")
        (qfn / "include" / "mid.hpp").write_text(MID_HPP, encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def scan(self):
        return H.scan_missing_gpu_runtime_links(self.root)


class ScanTests(Fixture):
    def test_missing_link_is_flagged(self):
        # (the beta.11 class: a library whose sources reach <cuda_runtime.h> without the runtime target)
        self.assertEqual(self.scan(), [("reach_bad", "src/bad.cpp")])

    def test_runtime_target_link_passes(self):
        self.assertNotIn(("reach_good", "src/good.cpp"), self.scan())

    def test_direct_hip_host_link_passes(self):
        # (strata_mmq's HIP branch links hip::host itself - the ROCm include path without the runtime variable)
        self.assertNotIn(("reach_host", "src/good.cpp"), self.scan())

    def test_public_chain_to_the_runtime_target_passes(self):
        self.assertNotIn(("reach_chain", "src/good.cpp"), self.scan())

    def test_source_that_reaches_nothing_passes_without_a_link(self):
        self.assertNotIn(("no_reach", "src/plain.cpp"), self.scan())

    def test_cuda_only_target_is_out_of_scope(self):
        # (the HIP build never configures it: its missing link is not the HIP build's defect)
        self.assertNotIn(("cuda_only", "src/bad.cpp"), self.scan())

    def test_a_host_guarded_target_is_out_of_scope(self):
        # (saguaro_qfn_host's shape: guarded on SAGUARO_QFN_HOST, which the scan takes as off; the
        #  compile check builds it - its runtime link is indirect through ${_qfn_program_libs}, which the scan
        #  cannot see through, so the guard has to decide it out of scope rather than over-scan it)
        qfn = self.root / "engines" / "qfn"
        (qfn / "CMakeLists.txt").write_text(
            FIXTURE_CMAKE + "\nif(SAGUARO_QFN_HOST)\n  add_library(host_bad STATIC src/bad.cpp)\n"
            "  target_link_libraries(host_bad PUBLIC ${_qfn_program_libs})\nendif()\n",
            encoding="utf-8")
        self.assertNotIn(("host_bad", "src/bad.cpp"), self.scan())
        self.assertIn(("reach_bad", "src/bad.cpp"), self.scan())   # (the unguarded defect still flags)

    def test_executables_are_not_scanned(self):
        # (the plan's wording is the engine's libraries; the sweep compiles every configured entry, executables included)
        self.assertNotIn(("reach_exe", "src/bad.cpp"), self.scan())

    def test_reach_is_transitive_through_a_header(self):
        # (bad.cpp -> reach.hpp is one hop; the fixture's mid.hpp -> reach.hpp -> <cuda_runtime.h> is the chain
        #  stage_serve.hpp -> verify.hpp -> <cuda_runtime.h> walks)
        qfn = self.root / "engines" / "qfn"
        (qfn / "src" / "deep.cpp").write_text('#include "mid.hpp"\nint deep() { return 0; }\n', encoding="utf-8")
        (qfn / "CMakeLists.txt").write_text(FIXTURE_CMAKE + "\nadd_library(deep_bad STATIC src/deep.cpp)\n",
                                            encoding="utf-8")
        self.assertIn(("deep_bad", "src/deep.cpp"), self.scan())

    def test_the_real_tree_is_clean(self):
        self.assertEqual(H.scan_missing_gpu_runtime_links(REPO), [])

    def test_a_target_defined_twice_carries_the_union_of_both_definitions(self):
        # (hip-full-build-check #2: the second add_library overwrote the first's sources - strata_mmq's shape,
        #  a CUDA branch listing real sources and a HIP branch a variable - leaving the first unscanned)
        qfn = self.root / "engines" / "qfn"
        (qfn / "CMakeLists.txt").write_text(
            FIXTURE_CMAKE + "\nadd_library(twice STATIC src/bad.cpp)\nadd_library(twice STATIC src/plain.cpp)\n",
            encoding="utf-8")
        self.assertIn(("twice", "src/bad.cpp"), self.scan())     # the first definition's source is scanned too

    def test_each_definition_of_a_target_is_guarded_on_its_own_line(self):
        # (the union must not let one definition's guard silence the other's sources: the CUDA-branch
        #  definition is out of the HIP build, the unguarded one is still scanned)
        qfn = self.root / "engines" / "qfn"
        (qfn / "CMakeLists.txt").write_text(
            FIXTURE_CMAKE + "\nif(SAGUARO_ENABLE_CUDA)\n  add_library(twice2 STATIC src/plain.cpp)\nendif()\n"
            "add_library(twice2 STATIC src/bad.cpp)\n", encoding="utf-8")
        self.assertIn(("twice2", "src/bad.cpp"), self.scan())
        # (and the mirror: a guarded bad definition does not flag when the unguarded one reaches nothing)
        (qfn / "CMakeLists.txt").write_text(
            FIXTURE_CMAKE + "\nif(SAGUARO_ENABLE_CUDA)\n  add_library(twice3 STATIC src/bad.cpp)\nendif()\n"
            "add_library(twice3 STATIC src/plain.cpp)\n", encoding="utf-8")
        self.assertNotIn(("twice3", "src/bad.cpp"), self.scan())


class GuardReaderTests(unittest.TestCase):
    def test_branch_chains(self):
        lines = ["if(SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP)",
                 "  add_library(a STATIC x.cpp)",
                 "  if(SAGUARO_ENABLE_CUDA)",
                 "    add_library(b STATIC x.cpp)",
                 "  elseif(SAGUARO_PREFILL_MMQ)",
                 "    add_library(c STATIC x.cpp)",
                 "  else()",
                 "    add_library(d STATIC x.cpp)",
                 "  endif()",
                 "  add_library(e STATIC x.cpp)",
                 "endif()",
                 "add_library(f STATIC x.cpp)"]
        chains = H._guard_chains(lines)
        self.assertEqual(chains[2], ["SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP"])
        self.assertEqual(chains[4], ["SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP", "SAGUARO_ENABLE_CUDA"])
        self.assertEqual(chains[6], ["SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP", "SAGUARO_PREFILL_MMQ"])
        self.assertEqual(chains[8], ["SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP", "ELSE"])
        self.assertEqual(chains[10], ["SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP"])
        self.assertEqual(chains[12], [])

    def test_condition_reader_decides_the_backends_and_refuses_the_rest(self):
        k = H.HIP_CONFIG
        self.assertIs(H._eval("SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP", k), True)
        self.assertIs(H._eval("SAGUARO_ENABLE_CUDA", k), False)
        self.assertIs(H._eval("SAGUARO_QFN_HOST", k), False)   # (for the static scan; the compile check builds the host library)
        self.assertIs(H._eval("NOT SAGUARO_ENABLE_CUDA", k), True)
        self.assertIs(H._eval("SAGUARO_ENABLE_CUDA AND SAGUARO_ENABLE_HIP", k), False)
        self.assertIsNone(H._eval("_saguaro_kq_dso", k))            # (an unknown variable: undecided)
        self.assertIsNone(H._eval('x STREQUAL "y"', k))              # (a form the reader does not decide)

    def test_a_variable_with_and_or_not_in_its_name_is_not_split(self):
        # (hip-full-build-check #1: split_top split OR/AND at any non-alphanumeric boundary, `_` included -
        #  a variable named X_OR_Y was read as two fragments, X_ and _Y)
        self.assertIsNone(H._eval("X_OR_Y", {"X_": True, "_Y": True}))   # (old shape: True via the fragments)
        self.assertIs(H._eval("SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP", H.HIP_CONFIG), True)
        self.assertIs(H._eval("SAGUARO_ENABLE_CUDA AND SAGUARO_PREFILL_MMQ", H.HIP_CONFIG), False)

    def test_multiline_condition(self):
        chains = H._guard_chains(["if(SAGUARO_ENABLE_CUDA", "   AND SAGUARO_NATIVE_EXPERTS)",
                                  "add_library(a STATIC x.cpp)", "endif()"])
        self.assertEqual(chains[3], ["SAGUARO_ENABLE_CUDA AND SAGUARO_NATIVE_EXPERTS"])
        self.assertIs(H._eval(chains[3][0], H.HIP_CONFIG), False)   # (CUDA off in the HIP build)


class CommandShapeTests(unittest.TestCase):
    def test_entry_command_swaps_the_object_for_a_syntax_pass(self):
        entry = {"command": "/opt/rocm/llvm/bin/clang++ -DX=1 -Iinc -o CMakeFiles/t.dir/src/a.cu.o "
                            "-c /repo/src/a.cu"}
        self.assertEqual(H.entry_command(entry),
                         ["/opt/rocm/llvm/bin/clang++", "-DX=1", "-Iinc", "/repo/src/a.cu", "-fsyntax-only"])

    def test_entry_command_keeps_the_recorded_flags_verbatim(self):
        entry = {"command": '/usr/bin/c++ -DSTRATA_VERSION=\\"0.1\\" -include /repo/shim.h -o o.o -c /repo/a.cpp'}
        cmd = H.entry_command(entry)
        self.assertIn("-DSTRATA_VERSION=\"0.1\"", cmd)
        self.assertEqual(cmd[-4:], ["-include", "/repo/shim.h", "/repo/a.cpp", "-fsyntax-only"])

    def test_entry_command_reads_the_arguments_form(self):
        entry = {"arguments": ["/usr/bin/cc", "-DZ=2", "-c", "/repo/a.c", "-o", "a.o"]}
        self.assertEqual(H.entry_command(entry), ["/usr/bin/cc", "-DZ=2", "/repo/a.c", "-fsyntax-only"])

    def test_tree_groups(self):
        self.assertEqual(H._tree("engines/qfn/src/core/device.cu"), "engines/qfn")
        self.assertEqual(H._tree("src/core/device.cu"), "src/")
        self.assertEqual(H._tree("models/nemochonk/x.cu"), "models/")
        self.assertEqual(H._tree("tests/hip/intrinsics.cpp"), "tests/")
        self.assertEqual(H._tree("../toolchains/llama.cpp-3cf03257/ggml/src/ggml-cuda/quantize.cu"), "ggml")


class ConfigureShapeTests(unittest.TestCase):
    def test_configure_args_carry_the_builds_own_hip_line_and_the_adaptations(self):
        info = {"clang": Path("/rocm/llvm/bin/clang++"), "prefix": ["/rocm", "/work/cmake-prefix"],
                "detect_root": "/work/rocm-root"}
        args = H.configure_args(Path("/work/configure"), Path("/rocm"), Path("/ggml"), "gfx1201", info)
        for want in ["-DMAYA_ENABLE_HIP=ON", "-DSAGUARO_QFN=ON", "-DSAGUARO_QFN_HOST=ON",
                     "-DCMAKE_HIP_ARCHITECTURES=gfx1201",
                     f"-DCMAKE_HIP_COMPILER={Path('/rocm/llvm/bin/clang++')}",
                     "-DCMAKE_HIP_COMPILER_ROCM_ROOT=/work/rocm-root",
                     "-DCMAKE_PREFIX_PATH=/rocm;/work/cmake-prefix",
                     f"-DCMAKE_HIP_FLAGS={H.HIP_FLAGS}", f"-DCMAKE_CXX_FLAGS={H.CXX_FLAGS}",
                     "-DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY",
                     f"-DMAYA_GGML_DIR={Path('/ggml')}", f"-DSAGUARO_QFN_GGML_DIR={Path('/ggml')}",
                     "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", "-G", "Ninja"]:
            self.assertIn(want, args, f"the configure lacks {want}")
        self.assertIn("-nogpulib", H.HIP_FLAGS)
        self.assertIn("-x", H.HIP_FLAGS)
        self.assertIn("-std=c++20", H.HIP_FLAGS)
        self.assertIn("-D__HIP_PLATFORM_AMD__=1", H.CXX_FLAGS)
        self.assertIn("-D__HIP_ROCclr__=1", H.CXX_FLAGS)


class PrepareTests(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(exist_ok=True)
        self.root = Path(tempfile.mkdtemp(dir=str(SCRATCH)))
        self.rocm = self.root / "rocm"
        self.work = self.root / "work"
        (self.rocm / "llvm" / "bin").mkdir(parents=True)
        (self.rocm / "include" / "hip").mkdir(parents=True)
        (self.rocm / "llvm" / "bin" / "clang++").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        (self.rocm / "llvm" / "bin" / "clang++").chmod(0o755)
        (self.rocm / "include" / "hip" / "hip_runtime.h").write_text("#pragma once\n", encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_a_rocm_without_clang_fails_loudly(self):
        empty = self.root / "no-rocm"
        empty.mkdir()
        with self.assertRaises(FileNotFoundError) as cm:
            H.prepare(empty, self.work)
        self.assertIn("no ROCm clang", str(cm.exception))

    def test_a_rocm_without_headers_fails_loudly(self):
        bare = self.root / "bare"
        (bare / "llvm" / "bin").mkdir(parents=True)
        (bare / "llvm" / "bin" / "clang++").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        with self.assertRaises(FileNotFoundError) as cm:
            H.prepare(bare, self.work)
        self.assertIn("no ROCm HIP headers", str(cm.exception))

    def test_the_syntax_toolchain_gets_the_package_configs_and_the_device_pipeline(self):
        self.work.mkdir(parents=True, exist_ok=True)
        info = H.prepare(self.rocm, self.work)
        self.assertEqual(info["prefix"], [str(self.rocm), str(self.work / "cmake-prefix")])
        for pkg in ("hip", "hipblas", "hipblaslt", "rocblas"):
            f = self.work / "cmake-prefix" / "lib" / "cmake" / pkg / f"{pkg}-config.cmake"
            self.assertTrue(f.is_file(), f"{pkg}-config.cmake not written")
            self.assertIn(f'"{self.rocm}"', f.read_text(encoding="utf-8"))   # (the rocm root baked in)
        self.assertTrue((self.work / "rocm-root" / "lib" / "cmake" / "hip-lang"
                         / "hip-lang-config.cmake").is_file())
        self.assertEqual(info["detect_root"], str(self.work / "rocm-root"))
        self.assertEqual(info["shim_bin"], str(self.work / "bin"))
        for name in ("lld", "clang-offload-bundler"):
            p = self.work / "bin" / name
            self.assertTrue(p.is_file() and os.access(p, os.X_OK), f"{name} stand-in not executable")
        self.assertEqual(info["path"].split(os.pathsep)[:2],
                         [str(self.rocm / "llvm" / "bin"), str(self.work / "bin")])   # (stand-ins last, before the system PATH)
        self.assertEqual(info["env"]["TMPDIR"], str(self.work / "tmp"))

    def test_a_full_rocm_synthesizes_nothing(self):
        full = self.rocm
        (full / "lib" / "cmake" / "hip").mkdir(parents=True)
        (full / "lib" / "cmake" / "hip" / "hip-config.cmake").write_text("# real\n", encoding="utf-8")
        (full / "lib" / "cmake" / "hip-lang").mkdir(parents=True)
        (full / "lib" / "cmake" / "hip-lang" / "hip-lang-config.cmake").write_text("# real\n", encoding="utf-8")
        (full / "llvm" / "bin" / "lld").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        self.work.mkdir(parents=True, exist_ok=True)
        info = H.prepare(full, self.work)
        self.assertEqual(info["prefix"], [str(full)])
        self.assertEqual(info["detect_root"], str(full))
        self.assertIsNone(info["shim_bin"])
        self.assertFalse((self.work / "cmake-prefix").exists())
        self.assertFalse((self.work / "rocm-root").exists())
        self.assertFalse((self.work / "bin").exists())


class DefaultJobsTests(unittest.TestCase):
    def test_default_jobs_is_min_8_quarter_the_cores_with_a_floor_of_1(self):
        # (the -j default the plan gave the check, extracted to default_jobs() so it can be pinned here:
        #  min(8, cpus/4), at least 1, and the `or 4` fallback when cpu_count() is None -
        #  PLAN-tools-suite-fast.md.  main() fills it in only when -j was not given, so an explicit -j wins.)
        real = os.cpu_count
        try:
            for cpus, want in [(1, 1), (2, 1), (4, 1), (8, 2), (16, 4), (32, 8), (40, 8), (None, 1)]:
                os.cpu_count = lambda c=cpus: c
                self.assertEqual(H.default_jobs(), want, f"with cpus={cpus}")
        finally:
            os.cpu_count = real


if __name__ == "__main__":
    unittest.main()