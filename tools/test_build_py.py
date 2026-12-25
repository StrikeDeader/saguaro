"""tools/test_build_py.py - U4 step 3: the configure lines tools/build.py generates for each backend are the
setup's own (it calls saguaro.py's compile_engine / compile_engine_hip / compile_engine_metal_qfn /
compile_vision_qfn with the build dir patched in), and the refusals come before anything runs.  i4 (issue #3):
a fresh clone's missing third_party/llama.cpp is fetched through the setup's own getter (patched here - no
network), and cmake / ninja are found in the repo's .venv/bin
before PATH, with a clear stop naming the setup when one is in neither.  Driven with cmake_steps and pick_cmake
patched: no compiler runs, no GPU, no network - the lines are read, not built.

    python -m unittest tools.test_build_py -v
"""
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import saguaro as SG  # noqa: E402
import build as BD  # noqa: E402  the tool under test

FAKE_CLANG_CL = r"C:\fake-llvm\bin\clang-cl.exe"    # (D-021: on Windows the engines' C++ is clang-cl's - a
                                                     #  patched-in one, the machine's real install is no business)


def setUpModule():
    BD._SRC = "test-src"                     # (the engine source hash reads the whole tree: not this test's job)


class Captured:
    """cmake_steps' place: the configure and build lines as they were handed, then stop the build."""
    def __init__(self):
        self.conf = []
        self.build = []

    def __call__(self, conf, build_cmd, env, bat_name, **kw):
        self.conf.append(conf)
        self.build.append(build_cmd)
        return None


class FakeBuildBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.bdir = self.root / "build-dev"
        self.llama = self.root / "llama"
        (self.llama / "ggml").mkdir(parents=True)
        (self.llama / "ggml" / "CMakeLists.txt").write_text("", encoding="utf-8")
        self.exe = self.root / "saguaro-qfn"
        self.exe.touch()
        self.nvcc = self.root / "cuda-12.8" / "bin" / "nvcc"     # (a toolkit's shape, nothing behind it)
        self.nvcc.parent.mkdir(parents=True)
        self.nvcc.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        self.nvcc.chmod(0o755)
        self.cap = Captured()
        self.quiet = io.StringIO()
        # build.py reassigns the setup's build-folder globals (that is how a dev dir takes their place):
        # put them back after each test, whatever it ran
        for name in ("BUILD", "STAMP", "QFN_VBUILD", "QFN_VSTAMP", "metal_cpp_step"):
            old = getattr(SG, name)
            self.addCleanup(setattr, SG, name, old)

    def enter(self, *ctxs):
        for c in ctxs:
            c.start()
            self.addCleanup(c.stop)

    def common(self):
        self.bdir.mkdir(parents=True, exist_ok=True)   # (what cmake would have made: the stamp lands in it)
        real_venv_tool = SG.venv_tool
        return (patch.object(SG, "cmake_steps", self.cap),
                patch.object(SG, "pick_cmake", lambda: "cmake"),
                # BLD-1: the compile lines need a ninja for -DCMAKE_MAKE_PROGRAM; the test's own, whatever the
                # machine running the tests has (the other tools' lookups stay the machine's, as they were)
                patch.object(SG, "venv_tool", lambda n: "/fake-venv/ninja" if n == "ninja" else real_venv_tool(n)),
                patch.object(SG, "mem_gb", lambda: (192, 128)),
                patch.object(SG, "qfn_exe", lambda: self.exe),
                patch.object(SG, "find_clang_cl", lambda: FAKE_CLANG_CL),
                patch.object(BD, "tool", lambda n: f"/usr/bin/{n}"),   # (issue #3's check: hermetic, the real
                patch.object(SG, "toolchain_for", lambda archs, nv, hc: (nv or str(self.nvcc), None)))
                                                     #  cmake/ninja are this machine's, not the test's business)

    def run_main(self, *args, **kw):
        extra = kw.pop("extra", [])
        with redirect_stdout(self.quiet):
            return BD.main([*[str(a) for a in args], "--llama-dir", str(self.llama),
                            "--nvcc", str(self.nvcc), *extra])


class CudaLines(FakeBuildBase):
    def test_the_dev_build_is_the_setup_s_configure_line(self):
        """sm_75, the measured T4 pair: the top project with -DSAGUARO_QFN=ON, the target saguaro-qfn - the
        same line compile_engine writes for the setup (engines/qfn's own options - the MMQ-tab types, the KQ-tab
        types, the tests, the kq libraries - the top CMakeLists names, see test_qfn_cmake)."""
        self.enter(*self.common())
        self.assertEqual(self.run_main(self.bdir, "--arch", "75"), 0)
        conf = self.cap.conf[0]
        for want in (str(SG.ROOT), "-DCMAKE_BUILD_TYPE=Release", "-DMAYA_ENABLE_CUDA=ON",
                     "-DCMAKE_CUDA_ARCHITECTURES=75", "-DMAYA_NATIVE_EXPERTS=ON", "-DMAYA_BUILD_TESTS=OFF",
                     f"-DCMAKE_CUDA_COMPILER={self.nvcc}", f"-DCUDAToolkit_ROOT={self.root / 'cuda-12.8'}",
                     "-DSAGUARO_QFN=ON", f"-DSAGUARO_QFN_GGML_DIR={self.llama.as_posix()}"):
            self.assertIn(want, conf)
        self.assertEqual(conf[conf.index("-S") + 1], str(SG.ROOT))
        self.assertEqual(conf[conf.index("-B") + 1], str(self.bdir))
        self.assertEqual(self.cap.build[0][:3], ["cmake", "--build", str(self.bdir)])
        self.assertEqual(self.cap.build[0][self.cap.build[0].index("--target") + 1], "saguaro-qfn")

    def test_pascal_archs_and_the_isa_floor_the_probe_names(self):
        """An all-pre-Turing list with an AVX1-only CPU: the setup's qfn_isa_floor probe names 'avx'
        (-DSAGUARO_QFN_ISA_FLOOR=avx reaches engines/qfn through the top project's Pascal branch), and the
        host compiler goes with the nvcc one (host_compiler_defs: POSIX names C and C++ on the same g++; on
        Windows the engines' C++ is clang-cl's - D-021 - and compile_engine names it for both)."""
        self.enter(*self.common(),
                   patch.object(SG, "toolchain_for", lambda archs, nv, hc: (str(self.nvcc), "g++-12")),
                   patch.object(SG.S, "cpu_info", lambda: ("Ivy Bridge", False, False)),
                   patch.object(SG.S, "cpu_avx1", lambda: True),
                   patch.object(SG.S, "ARM", False),
                   patch.object(SG.shutil, "which", lambda n: f"/usr/bin/{n}"))
        self.assertEqual(self.run_main(self.bdir, "--arch", "61"), 0)
        conf = self.cap.conf[0]
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=61", conf)
        self.assertIn("-DSAGUARO_QFN_ISA_FLOOR=avx", conf)
        self.assertIn("-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12", conf)
        if SG.WIN:
            self.assertIn(f"-DCMAKE_C_COMPILER={FAKE_CLANG_CL}", conf)
            self.assertIn(f"-DCMAKE_CXX_COMPILER={FAKE_CLANG_CL}", conf)
        else:
            self.assertIn("-DCMAKE_C_COMPILER=/usr/bin/gcc-12", conf)
            self.assertIn("-DCMAKE_CXX_COMPILER=/usr/bin/g++-12", conf)

    def test_isa_floor_given_is_passed_as_it_is(self):
        self.enter(*self.common())
        self.assertEqual(self.run_main(self.bdir, "--isa-floor", "none"), 0)
        self.assertIn("-DSAGUARO_QFN_ISA_FLOOR=none", self.cap.conf[0])

    def test_the_default_arch_is_the_measured_t4_pair(self):
        self.enter(*self.common())
        self.assertEqual(self.run_main(self.bdir), 0)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=75", self.cap.conf[0])

    def test_cuda_13_with_pascal_is_refused_before_anything_runs(self):
        """The refusal tools/qfn/build.sh carried on its own is the setup's now (cuda_arch_refusal, in
        toolchain_for): a CUDA 13 toolkit given for sm_61 stops with the reason and where 12.x lives - before
        the llama.cpp guard, before any build folder is made."""
        with patch.object(SG.S, "nvcc_version", lambda c: (13, 1)):
            with self.assertRaises(SystemExit):
                with redirect_stdout(self.quiet):
                    BD.main([str(self.bdir), "--arch", "61", "--nvcc", str(self.nvcc),
                             "--llama-dir", str(self.llama)])
        out = self.quiet.getvalue()
        self.assertIn("CUDA 13 dropped Pascal", out)
        self.assertIn("cuda-toolkit-12-8", out)
        self.assertIn("nvidia-cuda-toolkit", out)
        self.assertFalse(self.bdir.exists())
        self.assertEqual(self.cap.conf, [])

    def test_a_bad_arch_says_so(self):
        with self.assertRaises(SystemExit):
            with redirect_stdout(self.quiet):
                BD.main([str(self.bdir), "--arch", "banana", "--llama-dir", str(self.llama)])
        self.assertIn("not a list of CUDA compute capabilities", self.quiet.getvalue())

    def test_the_setup_s_own_build_folder_is_refused(self):
        with self.assertRaises(SystemExit):
            with redirect_stdout(self.quiet):
                BD.main([str(SG.BUILD), "--llama-dir", str(self.llama)])
        self.assertIn("the setup's build folder", self.quiet.getvalue())

    def test_no_llama_cpp_checkout_says_so(self):
        with self.assertRaises(SystemExit):     # (the toolkit probe stands first: a PC without CUDA, a Mac, stops there)
            with redirect_stdout(self.quiet), patch.object(BD, "resolve_cuda", return_value=(str(self.nvcc), None)):
                BD.main([str(self.bdir), "--llama-dir", str(self.root / "nowhere")])
        self.assertIn("no llama.cpp checkout", self.quiet.getvalue())

    def test_geo_is_gone(self):
        """One saguaro-qfn for Flash-Next and Qwen4 (the shape is read from the GGUF): no --geo switch."""
        with self.assertRaises(SystemExit):
            with redirect_stderr(self.quiet):
                BD.main([str(self.bdir), "--geo", "qwen4", "--llama-dir", str(self.llama)])


class FreshCloneAndTools(FakeBuildBase):
    """issue #3: a fresh clone (no third_party/llama.cpp, maybe no cmake/ninja on PATH) builds without anything
    by hand - the pinned checkout is fetched through the setup's own getter, and the tools are found in this
    repo's .venv/bin first (the setup's step 3 pip-installs them there), then PATH."""

    def test_a_fresh_clone_fetches_the_pin_itself(self):
        calls = []

        def fake_get():
            calls.append(True)
            llama = self.root / "third_party" / "llama.cpp"      # (what the setup's getter unpacks into)
            (llama / "ggml").mkdir(parents=True)
            (llama / "ggml" / "CMakeLists.txt").write_text("", encoding="utf-8")
            return llama

        self.enter(*self.common(), patch.object(BD, "ROOT", self.root),
                   patch.object(BD, "get_llama_cpp", fake_get))
        with redirect_stdout(self.quiet):
            rc = BD.main([str(self.bdir), "--nvcc", str(self.nvcc)])   # (no --llama-dir: the default, missing)
        self.assertEqual(rc, 0, self.quiet.getvalue())
        self.assertEqual(calls, [True])
        self.assertIn("fetching it at the pin", self.quiet.getvalue())
        self.assertIn(f"-DSAGUARO_QFN_GGML_DIR={(self.root / 'third_party' / 'llama.cpp').as_posix()}",
                      self.cap.conf[0])

    def test_an_existing_checkout_is_not_refetched(self):
        self.enter(*self.common(), patch.object(BD, "ROOT", self.root),
                   patch.object(BD, "get_llama_cpp",
                                lambda: self.fail("a checkout that is there is not fetched again")))
        (self.root / "third_party" / "llama.cpp" / "ggml").mkdir(parents=True)
        (self.root / "third_party" / "llama.cpp" / "ggml" / "CMakeLists.txt").write_text("", encoding="utf-8")
        with redirect_stdout(self.quiet):
            rc = BD.main([str(self.bdir), "--nvcc", str(self.nvcc)])
        self.assertEqual(rc, 0, self.quiet.getvalue())

    def test_a_tool_in_neither_the_venv_nor_path_says_where_to_get_it(self):
        self.enter(*self.common(), patch.object(BD, "ROOT", self.root),
                   patch.object(BD, "tool", lambda n: None))
        with self.assertRaises(SystemExit):
            with redirect_stdout(self.quiet):
                BD.main([str(self.bdir), "--llama-dir", str(self.llama)])
        out = self.quiet.getvalue()
        self.assertIn("no cmake and no ninja", out)
        self.assertIn(str(self.root / ".venv" / ("Scripts" if SG.WIN else "bin")), out)   # (the venv's own shape)
        self.assertIn("--setup", out)
        self.assertEqual(self.cap.conf, [])                      # (nothing configured: the check is before)

    def test_the_repos_venv_comes_before_path(self):
        vbin = self.root / ".venv" / ("Scripts" if SG.WIN else "bin")
        vbin.mkdir(parents=True)
        name = "cmake.exe" if SG.WIN else "cmake"        # (tool() looks for the .exe name on Windows)
        (vbin / name).touch()
        with patch.object(BD, "ROOT", self.root):
            self.assertEqual(BD.tool("cmake"), str(vbin / name))

    def test_without_a_venv_tool_falls_to_path(self):
        # hermetic: the running Python's own bin is the wrapper's .venv (ninja lives there, so the test failed under
        # it) - sys.executable points at an empty folder of this test's, leaving the repo's .venv and PATH alone
        with patch.object(BD, "ROOT", self.root), \
                patch.object(sys, "executable", str(self.root / "fake-venv" / "bin" / "python")), \
                patch.object(BD.shutil, "which", lambda n: f"/usr/bin/{n}"):
            self.assertEqual(BD.tool("ninja"), "/usr/bin/ninja")


class HipLines(FakeBuildBase):
    def rocm(self):
        r = self.root / "rocm"
        (r / "llvm" / "bin").mkdir(parents=True)
        (r / "llvm" / "bin" / "clang++").touch()
        return r

    def test_the_hip_dev_build_is_the_setup_s_configure_line(self):
        root = self.rocm()
        self.enter(*self.common())
        with redirect_stdout(self.quiet):
            rc = BD.main([str(self.bdir), "--backend", "hip", "--rocm", str(root), "--llama-dir", str(self.llama)])
        self.assertEqual(rc, 0)
        conf = self.cap.conf[0]
        for want in ("-DMAYA_ENABLE_HIP=ON", "-DMAYA_ENABLE_CUDA=OFF", "-DMAYA_PREFILL_MMQ=ON",
                     "-DCMAKE_HIP_ARCHITECTURES=gfx1201",
                     f"-DCMAKE_HIP_COMPILER={(root / 'llvm/bin/clang++').as_posix()}",
                     f"-DCMAKE_PREFIX_PATH={root.as_posix()}", "-DSAGUARO_QFN=ON",
                     f"-DSAGUARO_QFN_GGML_DIR={self.llama.as_posix()}"):
            self.assertIn(want, conf)
        self.assertEqual(self.cap.build[0][:3], ["cmake", "--build", str(self.bdir)])
        self.assertEqual(self.cap.build[0][self.cap.build[0].index("--target") + 1], "saguaro-qfn")

    def test_no_rocm_says_so(self):
        self.enter(*self.common())
        with self.assertRaises(SystemExit):
            with redirect_stdout(self.quiet):
                BD.main([str(self.bdir), "--backend", "hip", "--rocm", str(self.root / "nope"),
                         "--llama-dir", str(self.llama)])
        self.assertIn("no ROCm at", self.quiet.getvalue())


class MetalLines(FakeBuildBase):
    def test_the_metal_dev_build_is_the_setup_s_configure_line(self):
        """engines/qfn's one CMake with SAGUARO_BACKEND=metal (MU-8; engines/qfn/cmake/backend_metal.cmake
        replaced metal/'s own project) - the setup's Metal path for QFN (compile_engine_metal_qfn) - into
        <dir>/qfn, target strata (its OUTPUT_NAME is saguaro-qfn)."""
        self.enter(*self.common(), patch.object(SG, "metal_cpp_step", lambda: self.root / "metal-cpp"))
        with redirect_stdout(self.quiet):
            rc = BD.main([str(self.bdir), "--backend", "metal", "--llama-dir", str(self.llama)])
        self.assertEqual(rc, 0)
        conf = self.cap.conf[0]
        self.assertEqual(conf[conf.index("-S") + 1], str(SG.ROOT / "engines" / "qfn"))
        self.assertIn("-DSAGUARO_BACKEND=metal", conf)
        self.assertEqual(conf[conf.index("-B") + 1], str(self.bdir / "qfn"))
        self.assertIn(f"-DMETAL_CPP_DIR={self.root / 'metal-cpp'}", conf)
        self.assertIn(f"-DSAGUARO_GGML_DIR={self.llama}", conf)
        self.assertEqual(self.cap.build[0][self.cap.build[0].index("--target") + 1], "strata")


class VisionLines(FakeBuildBase):
    def test_the_picture_reader_is_the_setup_s_step_7_line(self):
        vdir = self.root / "build-dev-vision"                 # (run_vision's <dir>-vision)
        (vdir / "bin").mkdir(parents=True)
        (vdir / "bin" / "vision-qfn").touch()                 # (what a compiled build leaves)
        self.enter(*self.common())
        a = type("A", (), {"build_dir": str(self.bdir), "backend": "cuda", "nvcc": str(self.nvcc), "arch": None})()
        meta = {"archs": [75], "nvcc": str(self.nvcc), "host_compiler": None}
        with redirect_stdout(self.quiet):
            BD.run_vision(a, self.llama, meta)
        conf = self.cap.conf[0]
        self.assertEqual(conf[conf.index("-S") + 1], str(SG.ROOT / "engines" / "qfn" / "tools" / "vision"))
        for want in ("-DCMAKE_BUILD_TYPE=Release", f"-DLLAMA_DIR={self.llama}", "-DSAGUARO_PORTABLE=OFF",
                     "-DSAGUARO_VISION_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75",
                     f"-DCMAKE_CUDA_COMPILER={self.nvcc}"):
            self.assertIn(want, conf)
        self.assertEqual(self.cap.build[0][self.cap.build[0].index("--target") + 1], "strata-vision")


class PrintMode(FakeBuildBase):
    def test_print_shows_every_backend_s_lines_and_runs_nothing(self):
        for backend, want in (("cuda", "-DSAGUARO_QFN=ON"), ("hip", "-DMAYA_ENABLE_HIP=ON"),
                              ("metal", "-DMETAL_CPP_DIR")):
            self.quiet = io.StringIO()
            with patch.object(SG, "cmake_steps",
                              side_effect=AssertionError("nothing may run under --print")), \
                    redirect_stdout(self.quiet):
                rc = BD.main([str(self.bdir), "--backend", backend, "--print", "--llama-dir", str(self.llama)])
            self.assertEqual(rc, 0, backend)
            out = self.quiet.getvalue()
            self.assertIn("configure:", out)
            self.assertIn(want, out)
            self.assertFalse(self.bdir.exists(), f"{backend}: --print made {self.bdir}")


if __name__ == "__main__":
    unittest.main(verbosity=2)