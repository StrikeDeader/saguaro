#!/usr/bin/env python3
"""tools/test_shared_build_clean.py - v1.4.0-beta.5's missing saguaro-qfn (mangonel's release gate, 12-18), CPU only.

Two faults, both pinned here:

  * the clean rebuild of ONE engine in the shared build/ folder used `cmake --build --target X --clean-first`, which
    on Ninja is the folder's whole `clean`: since the one-CMake build (engines/qfn is build/qfn, a sub-build of the
    top project) maya-ds4's rebuild after saguaro-qfn's in the same --update deleted saguaro-qfn and its
    libsaguaro_kq*.so ("Cleaning... 301 files").  The clean is `ninja -t clean <target>` now (target_clean_step),
    run once between the configure and the build.  A real CMake + Ninja project shows both: --clean-first takes the
    other engine, the target clean does not.
  * --update called an engine "already up to date" on a matching build stamp alone, over a binary that was gone.
    engine_outputs_missing (the binary + the runtime libraries the build graph makes beside it) now sends a missing
    output to the clean rebuild, and an engine still missing after its build step fails that config.

    python -m unittest tools.test_shared_build_clean -v
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import saguaro as SG  # noqa: E402
import build_stamp as BS  # noqa: E402
from test_update_cli import FakeInstall, HAVE_GIT  # noqa: E402


def _scratch() -> Path:
    d = ROOT / "scratch"
    d.mkdir(exist_ok=True)
    return d


def _tool(name: str):
    p = Path(sys.executable).parent / name
    return str(p) if p.exists() else shutil.which(name)


CMAKE, NINJA, CC = _tool("cmake"), _tool("ninja"), shutil.which("cc") or shutil.which("gcc")

TOP = """cmake_minimum_required(VERSION 3.20)
project(two_engines C)
add_library(shared_base STATIC base.c)
add_executable(saguaro-ds4 ds4.c)
target_link_libraries(saguaro-ds4 shared_base)
add_subdirectory(qfn_src qfn)
"""
SUB = """add_library(saguaro_kq SHARED kq.c)
set_target_properties(saguaro_kq PROPERTIES SUFFIX .so)
add_executable(saguaro-qfn qfn.c)
target_link_libraries(saguaro-qfn shared_base)
add_dependencies(saguaro-qfn saguaro_kq)
"""


@unittest.skipUnless(CMAKE and NINJA and CC, "cmake, ninja and a C compiler are needed")
class RealNinjaFolder(unittest.TestCase):
    """One Ninja build folder, two engines - the top project's and a sub-build's with a library beside it - built
    for real, as build/ holds saguaro-ds4 and build/qfn/saguaro-qfn + libsaguaro_kq.so since the one-CMake build."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="shared-clean-", dir=_scratch()))
        self.addCleanup(shutil.rmtree, self.dir, True)
        src = self.dir / "src"
        (src / "qfn_src").mkdir(parents=True)
        (src / "CMakeLists.txt").write_text(TOP)
        (src / "base.c").write_text("int base(void) { return 1; }\n")
        (src / "ds4.c").write_text("int base(void);\nint main(void) { return base() - 1; }\n")
        (src / "qfn_src" / "CMakeLists.txt").write_text(SUB)
        (src / "qfn_src" / "kq.c").write_text("int kq(void) { return 2; }\n")
        (src / "qfn_src" / "qfn.c").write_text("int base(void);\nint main(void) { return base() - 1; }\n")
        self.src, self.build = src, self.dir / "build"
        self.run_ok([CMAKE, "-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={NINJA}", "-S", str(src), "-B", str(self.build)])
        self.run_ok([CMAKE, "--build", str(self.build), "--target", "saguaro-qfn"])
        self.run_ok([CMAKE, "--build", str(self.build), "--target", "saguaro-ds4"])
        # (.exe on Windows: add_executable's target there builds saguaro-qfn.exe / saguaro-ds4.exe; and CMake's
        #  shared-library prefix is "lib" on Unix but empty on Windows, so the .so is named there without it)
        ext = ".exe" if os.name == "nt" else ""
        self.qfn = self.build / "qfn" / f"saguaro-qfn{ext}"
        self.kq = self.build / "qfn" / (("libsaguaro_kq.so" if os.name != "nt" else "saguaro_kq.so"))
        self.ds4 = self.build / f"saguaro-ds4{ext}"
        for f in (self.qfn, self.kq, self.ds4):
            self.assertTrue(f.is_file(), f)

    def run_ok(self, cmd):
        r = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_clean_first_takes_the_other_engine_with_it(self):
        # (the cause, as it happened on mangonel: --clean-first is the whole folder's clean on Ninja)
        self.run_ok([CMAKE, "--build", str(self.build), "--target", "saguaro-ds4", "--clean-first"])
        self.assertTrue(self.ds4.is_file())
        self.assertFalse(self.qfn.exists())
        self.assertFalse(self.kq.exists())

    def test_the_target_clean_keeps_the_other_engine(self):
        with patch.object(SG, "venv_tool", side_effect=lambda n: NINJA if n == "ninja" else None):
            clean = SG.target_clean_step(self.build, "saguaro-ds4")
        self.assertEqual(clean, [NINJA, "-C", str(self.build), "-t", "clean", "saguaro-ds4"])
        before = self.ds4.stat().st_mtime_ns
        self.run_ok(clean)
        self.assertFalse(self.ds4.exists())                 # (the target's own output is dropped ...)
        self.assertTrue(self.qfn.is_file())                 # (... the other engine and its library are not)
        self.assertTrue(self.kq.is_file())
        self.run_ok([CMAKE, "--build", str(self.build), "--target", "saguaro-ds4"])
        self.assertTrue(self.ds4.is_file())
        self.assertGreaterEqual(self.ds4.stat().st_mtime_ns, before)
        self.assertTrue(self.qfn.is_file() and self.kq.is_file())

    def test_missing_outputs_are_read_from_the_real_graph(self):
        with patch.object(SG, "BUILD", self.build):
            self.assertEqual(SG.engine_outputs_missing(self.qfn), [])
            self.assertEqual(SG.engine_outputs_missing(self.ds4), [])   # (no kq library is built beside it)
            self.kq.unlink()
            self.assertEqual(SG.engine_outputs_missing(self.qfn), [self.kq])
            self.qfn.unlink()
            self.assertEqual(SG.engine_outputs_missing(self.qfn), [self.qfn, self.kq])


class CleanStep(unittest.TestCase):
    """cmake_steps runs the clean once, between the configure and the build - never again on the build's retry."""

    def test_order_and_once(self):
        with tempfile.TemporaryDirectory(dir=_scratch()) as t:
            rec = Path(t) / "rec"

            def step(name, fail_first=False):
                code = (f"import sys\nopen({str(rec)!r}, 'a').write({name!r} + '\\n')\n" +
                        (f"sys.exit(1 if open({str(rec)!r}).read().count({name!r}) == 1 else 0)\n"
                         if fail_first else ""))
                return [sys.executable, "-c", code]

            with patch.object(SG, "ROOT", Path(t)), patch.object(SG, "WIN", False), \
                    patch.dict(os.environ, {}), redirect_stdout(io.StringIO()):
                os.environ.pop("SAGUARO_BUILD_OUTPUT", None)
                stopped = SG.cmake_steps(step("conf"), step("build", fail_first=True), None, "",
                                         clean=step("clean"))
                self.assertIsNone(stopped)
                self.assertEqual(rec.read_text().split(), ["conf", "clean", "build", "build"])
                rec.unlink()
                self.assertIsNone(SG.cmake_steps(step("conf"), step("build"), None, ""))
                self.assertEqual(rec.read_text().split(), ["conf", "build"])
                rec.unlink()
                bad = [sys.executable, "-c", "import sys; sys.exit(3)"]
                self.assertEqual(SG.cmake_steps(step("conf"), step("build"), None, "", clean=bad), "compiling")
                self.assertEqual(rec.read_text().split(), ["conf"])     # (a failed clean builds nothing)


class CompileLines(unittest.TestCase):
    """The clean rebuild's build line carries no --clean-first on any backend; the clean is the target's own."""

    def test_no_clean_first_anywhere(self):
        self.assertNotIn('"--clean-first"', (ROOT / "saguaro.py").read_text(encoding="utf-8"))

    def test_cuda_clean_rebuild_cleans_only_its_target(self):
        with tempfile.TemporaryDirectory(dir=_scratch()) as t:
            root = Path(t)
            build = root / "build"
            build.mkdir()
            got = []
            with patch.object(SG, "BUILD", build), patch.object(SG, "STAMP", build / "MAYA-BUILD.json"), \
                    patch.object(SG, "ROOT", root), patch.object(SG, "DS4_EXE", build / "saguaro-ds4"), \
                    patch.object(SG, "pick_cmake", return_value="cmake"), \
                    patch.object(SG, "cached_generator", return_value=None), \
                    patch.object(SG, "venv_tool", side_effect=lambda n: "/venv/ninja" if n == "ninja" else None), \
                    patch.object(SG, "toolkit_root_defs", return_value=[]), \
                    patch.object(SG, "cuda_lib_dirs", return_value=[]), \
                    patch.object(SG.BS, "compute_stamp", return_value="f" * 32), \
                    patch.object(SG, "cmake_steps", side_effect=lambda *a, **k: got.append((a, k)) or None), \
                    patch.object(SG, "say"), patch.object(SG, "ok"):
                SG.compile_engine(["75"], [0], "/nvcc", None, root / "llama", "src", soft=True,
                                  target="maya-ds4", clean=True)
                SG.compile_engine(["75"], [0], "/nvcc", None, root / "llama", "src", soft=True,
                                  target="maya-ds4", clean=False)
            (a1, k1), (a2, k2) = got
            self.assertNotIn("--clean-first", a1[1])
            self.assertEqual(k1["clean"], ["/venv/ninja", "-C", str(build), "-t", "clean", "maya-ds4"])
            self.assertNotIn("clean", k2)                    # (no clean asked: the line is as it always was)

    def test_a_qwen_build_makes_the_model_host_too(self):
        def lines(root, target, archs, hip=False, clean=False):
            build, got = root / "build", []
            with contextlib.ExitStack() as st:
                for name, val in (("BUILD", build), ("STAMP", build / "MAYA-BUILD.json"), ("ROOT", root),
                                  ("MODEL_HOST_EXE", build / "saguaro-model"), ("EXE", build / "saguaro-glm"), ("WIN", False)):
                    st.enter_context(patch.object(SG, name, val))
                for name, val in (("pick_cmake", "cmake"), ("cached_generator", None), ("toolkit_root_defs", []),
                                  ("cuda_lib_dirs", []), ("say", None), ("ok", None), ("venv_tool", "/venv/ninja"),
                                  ("hip_toolchain", (Path("/opt/rocm"), Path("/opt/rocm/bin/clang++"), Path("/opt/rocm/bin"), {}))):
                    st.enter_context(patch.object(SG, name, return_value=val))
                st.enter_context(patch.object(SG.BS, "compute_stamp", side_effect=lambda r, t, o: t.ljust(32, "0")))
                st.enter_context(patch.object(SG, "cmake_steps", side_effect=lambda *a, **k: got.append((a, k)) or None))
                if hip:
                    SG.compile_engine_hip({"archs": archs, "gpus": [{"index": 0}]}, root / "llama", "src", target=target, clean=clean)
                else:
                    SG.compile_engine(archs, [0], "/nvcc", None, root / "llama", "src", target=target, clean=clean)
            conf, line = got[0][0][0], got[0][0][1]
            made = line[line.index("--target") + 1:line.index("-j")]
            return made, "-DSAGUARO_QFN_HOST=ON" in conf, got[0][1].get("clean"), \
                sorted(p.stem for p in build.glob("*.stamp")), conf

        both = ["saguaro-qfn", "saguaro-model"]
        for hip, archs in ((False, ["75"]), (True, ["gfx1201"])):
            with tempfile.TemporaryDirectory(dir=_scratch()) as t:
                root = Path(t)
                (root / "build").mkdir()
                made, on, _, stamps, conf = lines(root, "saguaro-model", archs, hip)    # (no Qwen here: the host alone)
                self.assertEqual((made, on, stamps), (["saguaro-model"], False, ["saguaro-model"]))
                made, on, _, stamps, conf = lines(root, "saguaro-qfn", archs, hip)
                self.assertEqual((made, on, stamps), (both, True, sorted(both)))
                self.assertIn("-DSAGUARO_BUILD_STAMP=" + "saguaro-qfn".ljust(32, "0"), conf)
                (root / "build/qfn").mkdir()
                (root / "build/qfn/saguaro-qfn").write_text("x")
                made, on, clean, _, _ = lines(root, "saguaro-model", archs, hip, clean=True)   # (Qwen is installed: it stays in)
                self.assertEqual((made, on, clean[-3:]), (both, True, ["clean"] + both))
        for hip, archs in ((False, ["75"]), (True, ["gfx1201"])):                       # (Windows: saguaro-qfn alone)
            with patch.object(SG, "WIN", True):
                self.assertEqual(SG.engine_targets("saguaro-qfn", "hip" if hip else "cuda", archs), ["saguaro-qfn"])
        with tempfile.TemporaryDirectory(dir=_scratch()) as t:                          # (a P100: saguaro-qfn alone)
            (Path(t) / "build").mkdir()
            self.assertEqual(lines(Path(t), "saguaro-qfn", ["60"])[:2], (["saguaro-qfn"], False))

    def test_metal_clean_rebuild_cleans_only_its_target(self):
        with tempfile.TemporaryDirectory(dir=_scratch()) as t:
            build = Path(t) / "build-metal"
            build.mkdir()
            got = []
            with patch.object(SG, "BUILD", build), patch.object(SG, "STAMP", build / "MAYA-BUILD.json"), \
                    patch.object(SG, "pick_cmake", return_value="cmake"), \
                    patch.object(SG, "cached_generator", return_value=None), \
                    patch.object(SG, "venv_tool", side_effect=lambda n: "/venv/ninja" if n == "ninja" else None), \
                    patch.object(SG.BS, "compute_stamp", return_value="f" * 32), \
                    patch.object(SG, "maya_version", return_value="x"), \
                    patch.object(SG, "cmake_steps", side_effect=lambda *a, **k: got.append((a, k)) or None), \
                    patch.object(SG, "say"), patch.object(SG, "ok"):
                SG.compile_engine_metal(Path(t) / "llama", "src", soft=True, clean=True)
            (a, k), = got
            self.assertNotIn("--clean-first", a[1])
            self.assertEqual(k["clean"], ["/venv/ninja", "-C", str(build), "-t", "clean", "maya-metal"])


GRAPH = """rule CXX_EXECUTABLE_LINKER
  command = x
build qfn/saguaro-qfn: CXX_EXECUTABLE_LINKER qfn/a.o | qfn/libsaguaro_kq.so
build qfn/libsaguaro_kq.so: CXX_SHARED_LIBRARY_LINKER qfn/kq.o
build libsaguaro_kq.so: phony qfn/libsaguaro_kq.so
build saguaro-ds4: CXX_EXECUTABLE_LINKER d.o
build saguaro-qfn: phony qfn/saguaro-qfn
"""


class OutputsMissing(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="outputs-missing-", dir=_scratch()))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.build = self.dir / "build"
        (self.build / "qfn").mkdir(parents=True)
        (self.build / "build.ninja").write_text(GRAPH)
        self.qfn = self.build / "qfn" / "saguaro-qfn"
        self.ds4 = self.build / "saguaro-ds4"

    def missing(self, exe, aside=None):
        with patch.object(SG, "BUILD", self.build):
            return SG.engine_outputs_missing(exe, aside)

    def test_the_binary_and_the_libraries_the_graph_builds_beside_it(self):
        # (mangonel 12-18: build/qfn held only the stamps and the link manifests)
        self.assertEqual(self.missing(self.qfn), [self.qfn, self.build / "qfn" / "libsaguaro_kq.so"])
        self.qfn.write_text("engine")
        self.assertEqual(self.missing(self.qfn), [self.build / "qfn" / "libsaguaro_kq.so"])
        (self.build / "qfn" / "libsaguaro_kq.so").write_text("lib")
        self.assertEqual(self.missing(self.qfn), [])

    def test_a_phony_alias_is_not_an_output(self):
        # (CMake's `build libsaguaro_kq.so: phony qfn/libsaguaro_kq.so` names no file at the top of build/)
        self.ds4.write_text("engine")
        self.assertEqual(self.missing(self.ds4), [])

    def test_no_graph_checks_the_binary_only(self):
        (self.build / "build.ninja").unlink()
        self.assertEqual(self.missing(self.qfn), [self.qfn])
        self.qfn.write_text("engine")
        self.assertEqual(self.missing(self.qfn), [])

    def test_a_binary_moved_aside_counts(self):
        (self.build / "qfn" / "libsaguaro_kq.so").write_text("lib")
        aside = self.dir / "saguaro-qfn.in-use"
        aside.write_text("running engine")
        self.assertEqual(self.missing(self.qfn, aside), [])


@unittest.skipUnless(HAVE_GIT, "git is not installed")
class UpdateOverAMissingEngine(unittest.TestCase):
    """--update with a build stamp that IS the tree's and the engine binary gone."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(dir=_scratch()))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.inst = FakeInstall(self.tmp / "prod", models=("glm",))
        self.inst.write_stamp({"src": "new", "archs": ["70"], "nvcc": str(self.inst.nvcc), "gpu_ids": [0],
                               "llama": str(self.inst.root / "llama"), "targets": ["maya"]})
        BS.write_stamp(self.inst.build / "maya.stamp", "maya", {}, BS.compute_stamp(self.inst.root, "maya", {}))

    def update(self, built, extra=()):
        warns, oks = [], []
        with contextlib.ExitStack() as stack:
            for p in self.inst.patches(built):
                stack.enter_context(p)
            for p in extra:
                stack.enter_context(p)
            stack.enter_context(patch.object(SG, "say"))
            stack.enter_context(patch.object(SG, "ok", side_effect=oks.append))
            stack.enter_context(patch.object(SG, "warn", side_effect=warns.append))
            rc = SG.do_update(self.inst.args())
        return rc, warns, oks

    def test_a_current_stamp_with_its_engine_builds_nothing(self):
        built = []
        rc, warns, oks = self.update(built)
        self.assertEqual((rc, built), (0, []))
        self.assertTrue(any("engine already up to date" in x for x in oks), oks)

    def test_a_missing_engine_is_rebuilt_despite_the_matching_stamp(self):
        self.inst.exe["glm"].unlink()
        built = []
        rc, warns, oks = self.update(built)
        self.assertEqual((rc, built), (0, ["maya"]))
        self.assertEqual(self.inst.exe["glm"].read_text(), "engine-maya-after")
        self.assertFalse(any("already up to date" in x for x in oks), oks)
        self.assertTrue(any("engine rebuilt" in x for x in oks), oks)

    def test_an_engine_still_missing_after_its_build_fails_the_config(self):
        # (the build step "worked" and left no binary: never "[ok] ... engine already up to date")
        self.inst.exe["glm"].unlink()
        built = []
        rc, warns, oks = self.update(built, extra=(patch.object(SG, "compile_engine", return_value={}),))
        self.assertEqual(rc, 1)
        self.assertFalse(any("already up to date" in x for x in oks), oks)
        self.assertFalse(any("configs current" in x and "1/1" in x for x in oks), oks)


if __name__ == "__main__":
    unittest.main()
