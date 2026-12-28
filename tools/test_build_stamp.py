#!/usr/bin/env python3
"""tools/test_build_stamp.py - the engine build stamp (PLAN-build-stamp-1310), CPU only: no engine, no card, no
compile.  It pins the plan's item 4 and the mechanism items 1, 2 and 5 rest on:

  * the stamp moves when ANY input of an engine target moves - a source .cu, a header, an included .cu, a CMake
    file - and an unchanged tree keeps it (the whole point: the depfile missed an include and an update linked a
    stale object, 7aeacdff52; the stamp is the general guard against that class);
  * the stamp is per engine target (engines/qfn's tree moving does not move maya's, and vice versa) and carries the
    build's options record (backend / archs / toolkit / compilers), so a different build of the same tree is a
    different stamp;
  * --update's verdict: a matching stamp is "current" (seconds, nothing compiled), a differing one - or none at
    all (the plan: "differs (or is missing)") - is "rebuild" (a clean build dir), and an engine this version does
    not stamp, or an engine file built elsewhere, is "unknown" (the source-hash refresh answers as before);
  * --update with a mismatching stamp chooses the CLEAN rebuild on a fake build dir: saguaro-qfn's own build/qfn
    folder is moved aside and deleted after a successful build, the shared-build/ engines rebuild after a
    clean of their own target (target_clean_step: `ninja -t clean <target>`, never --clean-first) - on every backend (UPDATE 1: a stamp mismatch NEVER rebuilds incrementally, Metal and Intel
    included);
  * the bench/card guard refuses the arms on a stamp that is not the tree's (item 5).

Every temp file stays under the worktree's git-ignored scratch/ (the house _scratch_root rule); nothing reaches
/tmp, a card, a port or a process that is not its own.

    python3 -m unittest tools.test_build_stamp -v
"""
from __future__ import annotations

import contextlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import build_stamp as BS  # noqa: E402
import saguaro as SG      # noqa: E402  (nothing runs on import)

HERE = Path(__file__).resolve().parent


def _scratch_root():
    """Temp files stay under the worktree's git-ignored scratch/ (the run rules), never the system temp."""
    scratch = ROOT / "scratch"
    scratch.mkdir(exist_ok=True)
    return str(scratch)


class ScratchDir(unittest.TestCase):
    """A temp folder under scratch/, removed after the test."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="build-stamp-test-", dir=_scratch_root()))
        self.addCleanup(shutil.rmtree, self.dir, True)


def _fake_tree(root: Path, qfn=True, top=True):
    """A tree with the files each engine target's stamp walks: the top project's CMakeLists/src/include/cmake and
    engines/qfn's own.  Returns root."""
    if top:
        (root / "cmake").mkdir(parents=True, exist_ok=True)
        (root / "src").mkdir(parents=True, exist_ok=True)
        (root / "include").mkdir(parents=True, exist_ok=True)
        (root / "CMakeLists.txt").write_text("project(maya)\n")
        (root / "cmake" / "build_id.cmake").write_text("# build id\n")
        (root / "src" / "kernels.cu").write_text("__global__ void k() {}\n")
        (root / "include" / "maya.hpp").write_text("#pragma once\n")
    if qfn:
        for d in ("engines/qfn/src", "engines/qfn/include", "engines/qfn/cmake", "engines/qfn/third_party",
                  "engines/qfn/metal"):
            (root / d).mkdir(parents=True, exist_ok=True)
        (root / "engines/qfn" / "CMakeLists.txt").write_text("project(strata)\n")
        (root / "engines/qfn" / "src" / "iq_kernels.cu").write_text("__global__ void iq() {}\n")
        (root / "engines/qfn" / "src" / "iq_kernels_qwen4.cu").write_text("#include \"iq_kernels.cu\"\n")
        (root / "engines/qfn" / "include" / "strata.hpp").write_text("#pragma once\n")
    return root


OPTS = {"backend": "cuda", "build_type": "Release", "archs": ["75"], "ggml": "deadbeef"}


class StampComputationTest(unittest.TestCase):
    """Item 4: touching any included .cu / header / CMake file changes the stamp; an unchanged tree keeps it."""

    def test_unchanged_tree_keeps_the_stamp(self):
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = _fake_tree(Path(d))
            a = BS.compute_stamp(root, "maya", OPTS)
            b = BS.compute_stamp(root, "maya", OPTS)
            self.assertEqual(a, b)
            self.assertEqual(len(a), BS.STAMP_LEN)

    def test_touching_an_included_cu_changes_the_stamp(self):
        # the bug class: iq_kernels_qwen4.cu #includes iq_kernels.cu; the depfile missed it, so editing the base
        # left the copy stale.  The stamp walks the tree, so editing the base moves it.
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = _fake_tree(Path(d))
            before = BS.compute_stamp(root, "saguaro-qfn", OPTS)
            (root / "engines/qfn" / "src" / "iq_kernels.cu").write_text("__global__ void iq() { /* changed */ }\n")
            after = BS.compute_stamp(root, "saguaro-qfn", OPTS)
            self.assertNotEqual(before, after)

    def test_touching_a_header_changes_the_stamp(self):
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = _fake_tree(Path(d))
            before = BS.compute_stamp(root, "saguaro-qfn", OPTS)
            (root / "engines/qfn" / "include" / "strata.hpp").write_text("#pragma once\n// changed\n")
            self.assertNotEqual(before, BS.compute_stamp(root, "saguaro-qfn", OPTS))

    def test_touching_a_cmake_file_changes_the_stamp(self):
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = _fake_tree(Path(d))
            before = BS.compute_stamp(root, "saguaro-qfn", OPTS)
            (root / "engines/qfn" / "CMakeLists.txt").write_text("project(strata)\n# changed\n")
            self.assertNotEqual(before, BS.compute_stamp(root, "saguaro-qfn", OPTS))
            # and the top project's CMake files move the top engines' stamp too
            top_before = BS.compute_stamp(root, "maya", OPTS)
            (root / "CMakeLists.txt").write_text("project(maya)\n# changed\n")
            self.assertNotEqual(top_before, BS.compute_stamp(root, "maya", OPTS))

    def test_stamp_is_per_target(self):
        # engines/qfn's tree moving does not move maya's stamp (maya does not compile it), and the top tree moving
        # does not move saguaro-qfn's beyond the shared CMakeLists/cmake the qfn stamp also walks
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = _fake_tree(Path(d))
            maya0 = BS.compute_stamp(root, "maya", OPTS)
            qfn0 = BS.compute_stamp(root, "saguaro-qfn", OPTS)
            (root / "engines/qfn" / "src" / "iq_kernels.cu").write_text("__global__ void iq() { /* x */ }\n")
            self.assertEqual(maya0, BS.compute_stamp(root, "maya", OPTS))      # maya unmoved by a qfn source edit
            self.assertNotEqual(qfn0, BS.compute_stamp(root, "saguaro-qfn", OPTS))

    def test_options_record_moves_the_stamp(self):
        # the same tree built for different archs / with a different toolkit is a different engine
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = _fake_tree(Path(d))
            a = BS.compute_stamp(root, "maya", OPTS)
            b = BS.compute_stamp(root, "maya", {**OPTS, "archs": ["80"]})
            c = BS.compute_stamp(root, "maya", {**OPTS, "toolkit": "cuda 13.1"})
            self.assertNotEqual(a, b)
            self.assertNotEqual(a, c)

    def test_missing_input_parts_are_skipped(self):
        # a fresh clone has no third_party/llama.cpp, a fake install has no src/: the walk skips what is not there
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = Path(d)
            (root / "CMakeLists.txt").write_text("project(maya)\n")
            s = BS.compute_stamp(root, "maya", OPTS)          # no src/, include/, cmake/, third_party/
            self.assertEqual(len(s), BS.STAMP_LEN)


class VerdictTest(unittest.TestCase):
    """Item 2's decision: current / rebuild / unknown (tools/build_stamp.verdict + saguaro's wrapper)."""

    def test_verdict_current_rebuild_unknown(self):
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = _fake_tree(Path(d))
            # no record -> rebuild (the engine cannot be shown to be this tree's)
            self.assertEqual(BS.verdict(root, "maya", None), ("rebuild", None))
            # a record whose stamp is the tree's -> current
            rec = {"stamp": BS.compute_stamp(root, "maya", OPTS), "options": OPTS}
            self.assertEqual(BS.verdict(root, "maya", rec), ("current", rec["stamp"]))
            # a record whose stamp is not the tree's -> rebuild
            self.assertEqual(BS.verdict(root, "maya", {"stamp": "0" * 32, "options": OPTS})[0], "rebuild")
            # a record of another target copied here (its stamp matches that target's tree) -> rebuild
            other = {"stamp": BS.compute_stamp(root, "maya-ds4", OPTS), "options": OPTS}
            self.assertEqual(BS.verdict(root, "maya", {**other, "target": "maya-ds4"})[0], "rebuild")
            # a stamp built with other options is not this build's -> rebuild
            self.assertEqual(BS.verdict(root, "maya", {"stamp": BS.compute_stamp(root, "maya", {**OPTS, "archs": ["80"]}),
                                                       "options": OPTS})[0], "rebuild")
            # a target this version does not stamp -> unknown
            self.assertEqual(BS.verdict(root, "not-an-engine", None), ("unknown", None))

    def test_saguaro_verdict_rebuild_when_no_record(self):
        # --update's wrapper: an engine with no stamp record is "rebuild" - the plan's "(or is missing)": the
        # engine cannot be shown to be this tree's, so it is rebuilt from a clean build dir
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = _fake_tree(Path(d))
            build = root / "build"
            build.mkdir()
            cfg = {"exe": str(build / "saguaro-qfn"), "backend": "cuda"}
            with mock.patch.object(SG, "ROOT", root), mock.patch.object(SG, "BUILD", build), \
                    mock.patch.object(SG, "STAMP", build / "MAYA-BUILD.json"), \
                    mock.patch.object(SG, "version_engine_targets",
                                      return_value={(build / "saguaro-qfn").resolve(): "saguaro-qfn"}):
                verdict, target, expected = SG.engine_stamp_verdict(cfg)
            self.assertEqual((verdict, target), ("rebuild", "saguaro-qfn"))
            self.assertIsNone(expected)

    def test_saguaro_verdict_current_and_rebuild(self):
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = _fake_tree(Path(d))
            build = root / "build"
            build.mkdir()
            (build / "qfn").mkdir()
            (build / "qfn" / "saguaro-qfn").write_text("engine")   # the verdict needs the binary present
            cfg = {"exe": str(build / "qfn" / "saguaro-qfn"), "backend": "cuda"}
            rec = {"format": BS.STAMP_FORMAT, "target": "saguaro-qfn", "options": OPTS,
                   "stamp": BS.compute_stamp(root, "saguaro-qfn", OPTS)}
            (build / "saguaro-qfn.stamp").write_text(json.dumps(rec))
            with mock.patch.object(SG, "ROOT", root), mock.patch.object(SG, "BUILD", build), \
                    mock.patch.object(SG, "STAMP", build / "MAYA-BUILD.json"), \
                    mock.patch.object(SG, "MODEL_HOST_EXE", build / "saguaro-model"), \
                    mock.patch.object(SG, "version_engine_targets",
                                      return_value={(build / "qfn" / "saguaro-qfn").resolve(): "saguaro-qfn"}):
                # (saguaro-model serves this config: missing, or another tree's, is not current)
                self.assertEqual(SG.engine_stamp_verdict(cfg)[0], "rebuild")
                (build / "saguaro-model").write_text("host")
                self.assertEqual(SG.engine_stamp_verdict(cfg)[0], "rebuild")
                BS.write_stamp(build / "saguaro-model.stamp", "saguaro-model", OPTS,
                               BS.compute_stamp(root, "saguaro-model", OPTS))
                self.assertEqual(SG.engine_stamp_verdict(cfg)[0], "current")
                # (cards the model host does not run on, a Mac, a prebuilt package: saguaro-qfn alone)
                (build / "saguaro-model").unlink()
                for meta in ({"archs": ["60"]}, {"backend": "metal"}, {"prebuilt": True}):
                    (build / "MAYA-BUILD.json").write_text(json.dumps(meta))
                    self.assertEqual(SG.engine_stamp_verdict(cfg)[0], "current", meta)
                # the tree moves: the stamp is no longer the tree's
                (root / "engines/qfn" / "src" / "iq_kernels.cu").write_text("__global__ void iq() { /* x */ }\n")
                v, t, exp = SG.engine_stamp_verdict(cfg)
            self.assertEqual((v, t), ("rebuild", "saguaro-qfn"))
            self.assertEqual(exp, BS.compute_stamp(root, "saguaro-qfn", OPTS))

    def test_saguaro_verdict_unknown_for_unstamped_engine(self):
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = _fake_tree(Path(d))
            build = root / "build"
            build.mkdir()
            cfg = {"exe": str(build / "some-custom-engine"), "backend": "cuda"}
            with mock.patch.object(SG, "ROOT", root), mock.patch.object(SG, "BUILD", build), \
                    mock.patch.object(SG, "STAMP", build / "MAYA-BUILD.json"), \
                    mock.patch.object(SG, "version_engine_targets", return_value={}):
                verdict, target, expected = SG.engine_stamp_verdict(cfg)
            self.assertEqual((verdict, target, expected), ("unknown", None, None))

    def test_saguaro_verdict_unknown_for_an_engine_built_elsewhere(self):
        # (M1: the config names a stamped program's name but a file that is NOT one of this version's builds -
        # a custom path: the stamp verdict has nothing to compare here; refresh_engine's M1 answer stands)
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = _fake_tree(Path(d))
            build = root / "build"
            build.mkdir()
            cfg = {"exe": str(root / "elsewhere" / "saguaro-glm"), "backend": "cuda"}
            with mock.patch.object(SG, "ROOT", root), mock.patch.object(SG, "BUILD", build), \
                    mock.patch.object(SG, "STAMP", build / "MAYA-BUILD.json"), \
                    mock.patch.object(SG, "version_engine_targets",
                                      return_value={(build / "saguaro-glm").resolve(): "maya"}):
                verdict, target, expected = SG.engine_stamp_verdict(cfg)
            self.assertEqual((verdict, target, expected), ("unknown", "maya", None))


class CleanRebuildTest(unittest.TestCase):
    """Item 2 + item 4: --update with a mismatching stamp chooses the clean rebuild on a fake build dir."""

    def _meta(self, root, **over):
        (root / "nvcc").write_text("fake nvcc\n")     # the clean rebuild checks the compiler is still there
        meta = {"src": "old", "archs": ["75"], "nvcc": str(root / "nvcc"), "host_compiler": None,
                "gpu_ids": [0], "llama": str(root / "llama"), "backend": "cuda"}
        meta.update(over)
        return meta

    def test_qfn_moves_its_build_folder_aside_and_deletes_it(self):
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = _fake_tree(Path(d))
            build = root / "build"
            (build / "qfn").mkdir(parents=True)
            (build / "qfn" / "saguaro-qfn").write_text("old engine")
            stamp = build / "MAYA-BUILD.json"
            stamp.write_text(json.dumps(self._meta(root)))
            cfg = {"exe": str(build / "qfn" / "saguaro-qfn"), "backend": "cuda", "gpu": [0]}
            rec = {"format": BS.STAMP_FORMAT, "target": "saguaro-qfn", "options": OPTS, "stamp": "0" * 32}
            (build / "saguaro-qfn.stamp").write_text(json.dumps(rec))
            (root / "llama" / "ggml").mkdir(parents=True, exist_ok=True)
            (root / "llama" / "ggml" / "CMakeLists.txt").touch()

            calls = []

            def fake_compile(archs, gpu_ids, nvcc, hc, llama, src, soft=False, target="maya",
                             isa_floor=None, clean=False):
                calls.append({"target": target, "clean": clean})
                (build / "qfn").mkdir(parents=True, exist_ok=True)     # the fresh configure recreates the folder
                (build / "qfn" / "saguaro-qfn").write_text("new engine")     # the fresh build lands here
                return {}

            with mock.patch.object(SG, "ROOT", root), mock.patch.object(SG, "BUILD", build), \
                    mock.patch.object(SG, "STAMP", stamp), \
                    mock.patch.object(SG, "version_engine_targets",
                                      return_value={(build / "qfn" / "saguaro-qfn").resolve(): "saguaro-qfn"}), \
                    mock.patch.object(SG, "S", SimpleNamespace(
                        source_hash=lambda *_: "new", ENGINE_SOURCES=("src",),
                        LLAMA_CPP_COMMIT="deadbeef", WIN=False, nvcc_version=lambda _nvcc: (13, 1))), \
                    mock.patch.object(SG, "compile_engine", side_effect=fake_compile), \
                    mock.patch.object(SG, "say"), mock.patch.object(SG, "ok"), mock.patch.object(SG, "warn"):
                verdict, target, expected = SG.engine_stamp_verdict(cfg)
                self.assertEqual((verdict, target), ("rebuild", "saguaro-qfn"))
                SG.stamp_clean_rebuild(cfg, target, expected)

            self.assertEqual(calls, [{"target": "saguaro-qfn", "clean": False}])   # the folder move IS the clean
            self.assertFalse((build / "qfn.stamp-prev").exists())                  # the folder from before is gone
            self.assertEqual((build / "qfn" / "saguaro-qfn").read_text(), "new engine")

    def test_qfn_puts_the_folder_back_when_the_build_fails(self):
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = _fake_tree(Path(d))
            build = root / "build"
            (build / "qfn").mkdir(parents=True)
            (build / "qfn" / "saguaro-qfn").write_text("old engine")
            stamp = build / "MAYA-BUILD.json"
            stamp.write_text(json.dumps(self._meta(root)))
            cfg = {"exe": str(build / "qfn" / "saguaro-qfn"), "backend": "cuda", "gpu": [0]}
            rec = {"format": BS.STAMP_FORMAT, "target": "saguaro-qfn", "options": OPTS, "stamp": "0" * 32}
            (build / "saguaro-qfn.stamp").write_text(json.dumps(rec))
            (root / "llama" / "ggml").mkdir(parents=True, exist_ok=True)
            (root / "llama" / "ggml" / "CMakeLists.txt").touch()

            def boom(*a, **k):
                raise SystemExit("the compile failed")

            with mock.patch.object(SG, "ROOT", root), mock.patch.object(SG, "BUILD", build), \
                    mock.patch.object(SG, "STAMP", stamp), \
                    mock.patch.object(SG, "S", SimpleNamespace(
                        source_hash=lambda *_: "new", ENGINE_SOURCES=("src",),
                        LLAMA_CPP_COMMIT="deadbeef", WIN=False, nvcc_version=lambda _nvcc: (13, 1))), \
                    mock.patch.object(SG, "compile_engine", side_effect=boom), \
                    mock.patch.object(SG, "say"), mock.patch.object(SG, "warn"):
                with self.assertRaises(SystemExit):
                    SG.stamp_clean_rebuild(cfg, "saguaro-qfn", "f" * 32)
            # the folder from before is back where it was (the update's rollback then restores the engine over it)
            self.assertTrue((build / "qfn" / "saguaro-qfn").is_file())
            self.assertFalse((build / "qfn.stamp-prev").exists())

    def test_top_level_engine_rebuilds_with_clean_first(self):
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = _fake_tree(Path(d))
            build = root / "build"
            build.mkdir(parents=True)
            stamp = build / "MAYA-BUILD.json"
            stamp.write_text(json.dumps(self._meta(root)))
            cfg = {"exe": str(build / "saguaro-ds4"), "backend": "cuda", "gpu": [0]}
            rec = {"format": BS.STAMP_FORMAT, "target": "maya-ds4", "options": OPTS, "stamp": "0" * 32}
            (build / "maya-ds4.stamp").write_text(json.dumps(rec))
            (root / "llama" / "ggml").mkdir(parents=True, exist_ok=True)
            (root / "llama" / "ggml" / "CMakeLists.txt").touch()

            calls = []

            def fake_compile(archs, gpu_ids, nvcc, hc, llama, src, soft=False, target="maya",
                             isa_floor=None, clean=False):
                calls.append({"target": target, "clean": clean})
                return {}

            with mock.patch.object(SG, "ROOT", root), mock.patch.object(SG, "BUILD", build), \
                    mock.patch.object(SG, "STAMP", stamp), \
                    mock.patch.object(SG, "version_engine_targets",
                                      return_value={(build / "saguaro-ds4").resolve(): "maya-ds4"}), \
                    mock.patch.object(SG, "S", SimpleNamespace(
                        source_hash=lambda *_: "new", ENGINE_SOURCES=("src",),
                        LLAMA_CPP_COMMIT="deadbeef", WIN=False, nvcc_version=lambda _nvcc: (13, 1))), \
                    mock.patch.object(SG, "compile_engine", side_effect=fake_compile), \
                    mock.patch.object(SG, "say"), mock.patch.object(SG, "ok"), mock.patch.object(SG, "warn"):
                verdict, target, expected = SG.engine_stamp_verdict(cfg)
                self.assertEqual((verdict, target), ("rebuild", "maya-ds4"))
                SG.stamp_clean_rebuild(cfg, target, expected)

            # the shared build/ folder cannot be moved aside per engine: the target's own clean drops its outputs
            self.assertEqual(calls, [{"target": "maya-ds4", "clean": True}])
            self.assertFalse((build / "qfn.stamp-prev").exists())

    def test_no_build_info_at_all_falls_back_to_the_source_refresh(self):
        # (an engine with no stamp record AND no MAYA-BUILD.json: nothing names the compiler, the archs or
        #  llama.cpp - a clean rebuild cannot run, and refresh_engine's "no build stamp, nothing to compare"
        #  answer stands, as it always has: the "engine not checked" path)
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = _fake_tree(Path(d))
            build = root / "build"
            build.mkdir(parents=True)
            cfg = {"exe": str(build / "saguaro-ds4"), "backend": "cuda", "gpu": [0]}
            with mock.patch.object(SG, "ROOT", root), mock.patch.object(SG, "BUILD", build), \
                    mock.patch.object(SG, "STAMP", build / "MAYA-BUILD.json"), \
                    mock.patch.object(SG, "refresh_engine", return_value=None) as re_mock, \
                    mock.patch.object(SG, "compile_engine") as ce_mock:
                SG.stamp_clean_rebuild(cfg, "maya-ds4", None)
            re_mock.assert_called_once_with(cfg)
            ce_mock.assert_not_called()

    def test_metal_qfn_moves_its_build_folder_aside(self):
        # (UPDATE 1: a stamp mismatch rebuilds from a clean build dir on EVERY backend, never incrementally -
        #  Metal's saguaro-qfn builds into its own build-metal/qfn: moved aside whole, as on CUDA)
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = _fake_tree(Path(d))
            build = root / "build-metal"
            (build / "qfn").mkdir(parents=True)
            (build / "qfn" / "saguaro-qfn").write_text("old engine")
            stamp = build / "MAYA-BUILD.json"
            stamp.write_text(json.dumps(self._meta(root, backend="metal")))
            cfg = {"exe": str(build / "qfn" / "saguaro-qfn"), "backend": "metal", "gpu": [0]}
            (root / "llama" / "ggml").mkdir(parents=True, exist_ok=True)
            (root / "llama" / "ggml" / "CMakeLists.txt").touch()

            calls = []

            def fake_metal(llama, src, soft=False, target="maya", clean=False):
                calls.append({"target": target, "clean": clean})
                (build / "qfn").mkdir(parents=True, exist_ok=True)     # the fresh configure recreates the folder
                (build / "qfn" / "saguaro-qfn").write_text("new engine")
                return {}

            with mock.patch.object(SG, "ROOT", root), mock.patch.object(SG, "BUILD", build), \
                    mock.patch.object(SG, "STAMP", stamp), \
                    mock.patch.object(SG, "S", SimpleNamespace(
                        source_hash=lambda *_: "new", ENGINE_SOURCES=("src",),
                        LLAMA_CPP_COMMIT="deadbeef", WIN=False, find_oneapi=lambda: None)), \
                    mock.patch.object(SG, "compile_engine_metal", side_effect=fake_metal), \
                    mock.patch.object(SG, "say"), mock.patch.object(SG, "ok"), mock.patch.object(SG, "warn"):
                SG.stamp_clean_rebuild(cfg, "saguaro-qfn", "f" * 32)

            self.assertEqual(calls, [{"target": "saguaro-qfn", "clean": False}])   # the folder move IS the clean
            self.assertFalse((build / "qfn.stamp-prev").exists())                  # the folder from before is gone
            self.assertEqual((build / "qfn" / "saguaro-qfn").read_text(), "new engine")

    def test_maya_metal_rebuilds_with_clean_first(self):
        # (maya-metal shares build-metal/ with the other targets: its target's own clean, the shared-folder equivalent)
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = _fake_tree(Path(d))
            build = root / "build-metal"
            build.mkdir(parents=True)
            stamp = build / "MAYA-BUILD.json"
            stamp.write_text(json.dumps(self._meta(root, backend="metal")))
            cfg = {"exe": str(build / "maya-metal"), "backend": "metal", "gpu": [0]}
            (root / "llama" / "ggml").mkdir(parents=True, exist_ok=True)
            (root / "llama" / "ggml" / "CMakeLists.txt").touch()

            calls = []

            def fake_metal(llama, src, soft=False, target="maya", clean=False):
                calls.append({"target": target, "clean": clean})
                return {}

            with mock.patch.object(SG, "ROOT", root), mock.patch.object(SG, "BUILD", build), \
                    mock.patch.object(SG, "STAMP", stamp), \
                    mock.patch.object(SG, "S", SimpleNamespace(
                        source_hash=lambda *_: "new", ENGINE_SOURCES=("src",),
                        LLAMA_CPP_COMMIT="deadbeef", WIN=False, find_oneapi=lambda: None)), \
                    mock.patch.object(SG, "compile_engine_metal", side_effect=fake_metal), \
                    mock.patch.object(SG, "say"), mock.patch.object(SG, "ok"), mock.patch.object(SG, "warn"):
                SG.stamp_clean_rebuild(cfg, "maya-metal", "f" * 32)

            self.assertEqual(calls, [{"target": "maya-metal", "clean": True}])
            self.assertFalse((build / "qfn.stamp-prev").exists())

    def test_intel_rebuilds_with_clean_first(self):
        # (UPDATE 1 on the Intel path too: never the incremental refresh_engine fallback)
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = _fake_tree(Path(d))
            build = root / "build-sycl"
            build.mkdir(parents=True)
            stamp = build / "MAYA-BUILD.json"
            stamp.write_text(json.dumps(self._meta(root, backend="intel")))
            cfg = {"exe": str(build / "saguaro-ik2"), "backend": "intel", "gpu": [0]}
            (root / "llama" / "ggml").mkdir(parents=True, exist_ok=True)
            (root / "llama" / "ggml" / "CMakeLists.txt").touch()
            one = {"compiler": "/opt/intel/oneapi/bin/icpx", "root": "/opt/intel/oneapi", "lib_dirs": []}

            calls = []

            def fake_intel(pc, llama, src, soft=False, target="saguaro-ik2", clean=False):
                calls.append({"target": target, "clean": clean, "oneapi": pc["oneapi"]["root"]})
                return {}

            with mock.patch.object(SG, "ROOT", root), mock.patch.object(SG, "BUILD", build), \
                    mock.patch.object(SG, "STAMP", stamp), \
                    mock.patch.object(SG, "S", SimpleNamespace(
                        source_hash=lambda *_: "new", ENGINE_SOURCES=("src",),
                        LLAMA_CPP_COMMIT="deadbeef", WIN=False, find_oneapi=lambda: one)), \
                    mock.patch.object(SG, "compile_engine_intel", side_effect=fake_intel), \
                    mock.patch.object(SG, "say"), mock.patch.object(SG, "ok"), mock.patch.object(SG, "warn"):
                SG.stamp_clean_rebuild(cfg, "saguaro-ik2", "f" * 32)

            self.assertEqual(calls, [{"target": "saguaro-ik2", "clean": True,
                                      "oneapi": "/opt/intel/oneapi"}])
            self.assertFalse((build / "qfn.stamp-prev").exists())


class CleanMarkerTest(ScratchDir):
    """BLD-3 / PERF-8: the stock build writes <BUILD>/<target>.clean (the record's stamp) after a build from a clean
    build dir - the clean step ran or the dir held nothing - and every build drops it before building, so an
    incremental build leaves none (what tools/gate/run.py's GS reads)."""

    def setUp(self):
        super().setUp()
        self.build = self.dir / "build"
        self.build.mkdir()
        self.seen = []                                    # (the marker's presence when each build step ran)

    def steps(self, rc=None):
        def fake(*a, **k):
            self.seen.append(BS.clean_marker_path(self.build, self.target).exists())
            return rc
        return fake

    def patches(self, rc=None):
        st = contextlib.ExitStack()
        for obj, name, kw in ((SG, "BUILD", {"new": self.build}),
                              (SG, "STAMP", {"new": self.build / "MAYA-BUILD.json"}),
                              (SG, "ROOT", {"new": self.dir}),
                              (SG, "pick_cmake", {"return_value": "cmake"}),
                              (SG, "venv_tool", {"return_value": "/venv/ninja"}),
                              (SG, "toolkit_root_defs", {"return_value": []}),
                              (SG, "cuda_lib_dirs", {"return_value": []}),
                              (SG, "engine_stamp_options", {"return_value": {"backend": "x"}}),
                              (SG, "drop_stale_kq_libs", {}),
                              # (the env carries the device-lib path: on Windows compile_engine_hip reads it
                              #  from the toolchain's env for the cmake line - a real toolchain always has it)
                              (SG, "hip_toolchain", {"return_value": (Path("/opt/rocm"), Path("/opt/rocm/clang"),
                                                                     Path("/opt/rocm/bin"),
                                                                     {"HIP_DEVICE_LIB_PATH": "/opt/rocm/amdgcn/bitcode"})}),
                              (SG.BS, "compute_stamp", {"return_value": "c" * 32}),
                              (SG, "cmake_steps", {"side_effect": self.steps(rc)}),
                              (SG, "say", {}), (SG, "ok", {})):
            st.enter_context(mock.patch.object(obj, name, **kw))
        return st

    def cuda(self, target, clean, rc=None):
        self.target = target
        with self.patches(rc):
            SG.compile_engine(["75"], [0], "/nvcc", None, self.dir / "llama", "src", soft=True, target=target,
                              clean=clean)

    def hip(self, target, clean):
        self.target = target
        with self.patches():
            SG.compile_engine_hip({"archs": ["gfx1201"], "gpus": [{"index": 0}], "rocm": "/opt/rocm"},
                                  self.dir / "llama", "src", soft=True, target=target, clean=clean)

    def marker(self, target):
        return BS.read_clean_marker(self.build, target)

    def test_a_fresh_build_dir_writes_the_marker_with_the_records_stamp(self):
        self.cuda("maya-ds4", clean=False)                # (no CMakeCache.txt yet: the dir is fresh)
        rec = BS.read_stamp(self.build / "maya-ds4.stamp")
        self.assertEqual(self.marker("maya-ds4"), rec["stamp"])

    def test_an_incremental_build_drops_the_marker_before_it_builds(self):
        BS.write_clean_marker(self.build, "maya-ds4", "c" * 32)
        (self.build / "CMakeCache.txt").write_text("# configured\n")
        self.cuda("maya-ds4", clean=False)
        self.assertEqual(self.seen, [False])              # (gone before the build step ran)
        self.assertIsNone(self.marker("maya-ds4"))
        self.assertIsNotNone(BS.read_stamp(self.build / "maya-ds4.stamp"))   # (the record is still written)

    def test_the_clean_step_writes_the_marker(self):
        (self.build / "CMakeCache.txt").write_text("# configured\n")
        self.cuda("maya-ds4", clean=True)
        self.assertEqual(self.marker("maya-ds4"), "c" * 32)

    def test_a_failed_build_leaves_no_marker(self):
        BS.write_clean_marker(self.build, "maya-ds4", "c" * 32)
        with self.assertRaises(SystemExit):
            with mock.patch.object(SG, "fail", side_effect=SystemExit):
                self.cuda("maya-ds4", clean=True, rc="compiling")
        self.assertIsNone(self.marker("maya-ds4"))

    def test_qfn_is_clean_when_its_own_folder_is_fresh(self):
        (self.build / "CMakeCache.txt").write_text("# configured\n")
        (self.build / "qfn").mkdir()
        (self.build / "qfn" / "a.o").write_text("")
        self.cuda(SG.QFN_TARGET, clean=False)             # (build/qfn holds objects: incremental)
        self.assertIsNone(self.marker(SG.QFN_TARGET))
        shutil.rmtree(self.build / "qfn")                 # (moved aside by --update's clean rebuild)
        self.cuda(SG.QFN_TARGET, clean=False)
        self.assertEqual(self.marker(SG.QFN_TARGET), "c" * 32)

    def test_hip_writes_and_drops_the_marker(self):
        (self.build / "CMakeCache.txt").write_text("# configured\n")
        self.hip(SG.QFN_TARGET, clean=False)              # (build-hip/qfn missing: a fresh folder)
        self.assertEqual(self.marker(SG.QFN_TARGET), "c" * 32)
        (self.build / "qfn").mkdir()
        (self.build / "qfn" / "a.o").write_text("")
        self.hip(SG.QFN_TARGET, clean=False)
        self.assertIsNone(self.marker(SG.QFN_TARGET))
        self.hip("maya", clean=True)
        self.assertEqual(self.marker("maya"), "c" * 32)

    def test_setup_rebuild_is_a_clean_build(self):
        got = {}
        a = SimpleNamespace(rebuild=True, nvcc=None, host_compiler=None, isa_floor=None)
        pc = {"backend": "cuda", "archs": ["75"], "gpus": [{"index": 0}], "nvcc": "/nvcc"}
        with mock.patch.object(SG, "BUILD", self.build), \
                mock.patch.object(SG, "STAMP", self.build / "MAYA-BUILD.json"), \
                mock.patch.object(SG, "step"), mock.patch.object(SG.S, "source_hash", return_value="src"), \
                mock.patch.object(SG, "toolchain_for", return_value=("/nvcc", None)), \
                mock.patch.object(SG, "build_folder_generator", return_value=None), \
                mock.patch.object(SG, "compile_engine", side_effect=lambda *x, **k: got.update(k) or {}):
            SG.build_step(a, pc, self.dir / "llama", target="maya-ds4")
        self.assertIs(got.get("clean"), True)

    def test_gate_reads_what_the_build_writes(self):
        sys.path.insert(0, str(ROOT / "tools" / "gate"))
        import run as GATE  # noqa: E402
        _fake_tree(self.dir)
        self.target = SG.QFN_TARGET
        real = BS.compute_stamp
        with self.patches(), mock.patch.object(SG.BS, "compute_stamp", side_effect=real):
            SG.compile_engine(["75"], [0], "/nvcc", None, self.dir / "llama", "src", soft=True,
                              target=SG.QFN_TARGET)
        cfg = {"exe": str(self.build / "qfn" / "saguaro-qfn")}
        self.assertEqual(GATE.clean_build_refusal(cfg, self.build / "qfn", root=self.dir), "")
        (self.dir / "engines/qfn/src/iq_kernels.cu").write_text("// moved\n")     # (the tree moved on)
        self.assertIn("void", GATE.clean_build_refusal(cfg, self.build / "qfn", root=self.dir))


class BenchGuardTest(unittest.TestCase):
    """Item 5: the bench/card harness refuses the arms on a stamp that is not the tree's."""
    def setUp(self):
        sys.path.insert(0, str(ROOT / "bench" / "card-1310"))
        sys.path.insert(0, str(ROOT / "tools" / "card_tests"))
        import run_batch  # noqa: E402  (imports arms/ports/table/cardrun - all CPU, nothing runs)
        self.rb = run_batch

    def test_guard_refuses_a_mismatching_stamp(self):
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = _fake_tree(Path(d))
            build = root / "build"
            build.mkdir()
            exe = build / "saguaro-qfn"
            exe.write_text("engine")
            rec = {"format": BS.STAMP_FORMAT, "target": "saguaro-qfn", "options": OPTS, "stamp": "0" * 32}
            (build / "saguaro-qfn.stamp").write_text(json.dumps(rec))
            cfg = {"exe": str(exe)}
            with mock.patch.object(self.rb.cardrun, "ROOT", root), \
                    mock.patch.object(self.rb.os.environ, "SAGUARO_TEST_EXE", "", create=True):
                with self.assertRaises(SystemExit) as cm:
                    self.rb.stamp_guard(cfg)
            self.assertIn("build stamp is not the tree's", str(cm.exception))

    def test_guard_allows_a_matching_stamp(self):
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = _fake_tree(Path(d))
            build = root / "build"
            build.mkdir()
            exe = build / "saguaro-qfn"
            exe.write_text("engine")
            rec = {"format": BS.STAMP_FORMAT, "target": "saguaro-qfn", "options": OPTS,
                   "stamp": BS.compute_stamp(root, "saguaro-qfn", OPTS)}
            (build / "saguaro-qfn.stamp").write_text(json.dumps(rec))
            cfg = {"exe": str(exe)}
            with mock.patch.object(self.rb.cardrun, "ROOT", root), \
                    mock.patch.object(self.rb.os.environ, "SAGUARO_TEST_EXE", "", create=True), \
                    mock.patch.object(self.rb, "print"):
                self.rb.stamp_guard(cfg)   # no SystemExit: the arms may run

    def test_guard_skips_an_unstamped_engine(self):
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = _fake_tree(Path(d))
            cfg = {"exe": str(root / "build" / "some-custom-engine")}
            with mock.patch.object(self.rb.cardrun, "ROOT", root), \
                    mock.patch.object(self.rb.os.environ, "SAGUARO_TEST_EXE", "", create=True):
                self.rb.stamp_guard(cfg)   # no SystemExit: nothing to compare


class StampFileTest(unittest.TestCase):
    """The stamp file's shape and the record lookup the server's /health and the bench guard read."""

    def test_write_read_round_trip(self):
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            p = Path(d) / "build" / "saguaro-qfn.stamp"
            BS.write_stamp(p, "saguaro-qfn", OPTS, "abc123")
            rec = BS.read_stamp(p)
            self.assertEqual(rec["target"], "saguaro-qfn")
            self.assertEqual(rec["stamp"], "abc123")
            self.assertEqual(rec["options"], OPTS)
            self.assertEqual(rec["format"], BS.STAMP_FORMAT)

    def test_read_stamp_missing_or_broken_is_none(self):
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            p = Path(d) / "nope.stamp"
            self.assertIsNone(BS.read_stamp(p))
            p.write_text("not json")
            self.assertIsNone(BS.read_stamp(p))
            p.write_text(json.dumps({"no": "stamp"}))
            self.assertIsNone(BS.read_stamp(p))

    def test_stamp_record_for_finds_the_file_beside_the_engine(self):
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = _fake_tree(Path(d))
            build = root / "build"
            (build / "qfn").mkdir(parents=True)
            exe = build / "qfn" / "saguaro-qfn"
            exe.write_text("engine")
            BS.write_stamp(build / "saguaro-qfn.stamp", "saguaro-qfn", OPTS, "abc")
            BS.write_stamp(build / "maya-ds4.stamp", "maya-ds4", OPTS, "def")
            rec = BS.stamp_record_for(exe)                 # build/qfn/saguaro-qfn -> build/saguaro-qfn.stamp
            self.assertEqual(rec["stamp"], "abc")
            self.assertIsNone(BS.stamp_record_for(build / "saguaro-glm"))   # no maya.stamp there

    def test_target_for_program(self):
        self.assertEqual(BS.target_for_program("saguaro-qfn"), "saguaro-qfn")
        self.assertEqual(BS.target_for_program("saguaro-ds4"), "maya-ds4")
        self.assertEqual(BS.target_for_program("saguaro-glm"), "maya")
        self.assertEqual(BS.target_for_program("saguaro-ds4.exe"), "maya-ds4")
        self.assertEqual(BS.target_for_program("saguaro-model"), "saguaro-model")
        self.assertIsNone(BS.target_for_program("some-custom-engine"))


class StampCoversTheTree(unittest.TestCase):
    """A fix whose only change lies in a folder no list names would be answered "already up to date" and leave the
    old engine running under the new version (found on the Mac 2026-12-23: runtime/ was in no list)."""

    REPO = Path(__file__).resolve().parents[1]

    def test_every_compiled_folder_is_in_the_list(self):
        need = {"maya": ("src", "include", "runtime"), "maya-ds4": ("src", "include", "runtime"),
                "saguaro-model": ("src", "include", "runtime", "app", "models/nemochonk", "models/glimmer"),
                "saguaro-qfn": ("src", "include", "runtime", "engines/qfn/src", "engines/qfn/include")}
        for target, parts in need.items():
            for part in parts:
                self.assertTrue((self.REPO / part).is_dir(), part)
                self.assertIn(part, BS.ENGINE_STAMP_INPUTS[target], f"{target}: {part}")

    def test_every_model_family_the_cmake_compiles_is_in_the_list(self):
        """The families are read out of the CMake files, so the next one cannot be forgotten: a models/<family> source
        in an engine's own target, and a family library an engine links."""
        import re
        import setup as SU
        cmake = {p: re.sub(r"(?m)#.*$", "", p.read_text(encoding="utf-8"))
                 for p in [self.REPO / "CMakeLists.txt", *sorted((self.REPO / "models").glob("*/CMakeLists.txt"))]}
        top = cmake[self.REPO / "CMakeLists.txt"]
        lib_of = {lib: p.parent.name for p, s in cmake.items() if p.parent != self.REPO
                  for lib in re.findall(r"add_library\(\s*([\w-]+)", s)}
        found = set()
        for target, body in re.findall(r"(?:add_executable|target_sources|target_link_libraries)\(\s*([\w-]+)([^)]*)\)", top):
            if target not in BS.ENGINE_STAMP_INPUTS:
                continue
            fams = set(re.findall(r"\bmodels/([\w-]+)/", body)) | {lib_of[w] for w in body.split() if w in lib_of}
            for fam in fams - {"fake"}:
                found.add((target, fam))
                self.assertIn(f"models/{fam}", BS.ENGINE_STAMP_INPUTS[target], target)
                self.assertIn(f"models/{fam}", SU.ENGINE_SOURCES, target)
        self.assertLessEqual({("maya-ds4", "ds4"), ("saguaro-model", "qfn"),
                              ("saguaro-model", "nemochonk"), ("saguaro-model", "glimmer")}, found)   # (the reading works)

    def test_the_ported_families_are_the_same_everywhere(self):
        """A family on the model host is a name in the CMake list, a row in families.hpp, a name in HOST_FAMILIES and a
        folder in the setup's list; every switch is off by default."""
        import re
        import setup as SU
        top = (self.REPO / "CMakeLists.txt").read_text(encoding="utf-8")
        names = re.search(r"set\(SAGUARO_HOST_FAMILIES ([\w ]+)\)", top).group(1).split()
        self.assertEqual(names, list(BS.HOST_FAMILIES))
        rows = (self.REPO / "app" / "model_host" / "families.hpp").read_text(encoding="utf-8")
        self.assertEqual(names, [f.lower() for f in re.findall(r'#if defined\(SAGUARO_HOST_(\w+)\)\n    \{"', rows)])
        self.assertEqual(names, re.findall(r'\n    \{"(\w+)", &model::', rows))
        for f in names:
            self.assertIn(f"add_subdirectory(models/{f})", top)
            self.assertIn("models/" + f, BS.ENGINE_STAMP_INPUTS["saguaro-model"])
            self.assertIn("models/" + f, SU.ENGINE_SOURCES)
        self.assertRegex(top, r'option\(SAGUARO_HOST_\$\{_F\} "[^"]*" OFF\)')

    def test_every_folder_qfns_cmake_reaches_outside_its_own_is_in_the_list(self):
        import re
        s = (self.REPO / "engines" / "qfn" / "CMakeLists.txt").read_text(encoding="utf-8")
        s = re.sub(r"(?m)^\s*#.*$", "", s)
        tops = {m.split("/")[0] for m in re.findall(r'include_directories\([^)]*?\.\./\.\./([A-Za-z_][\w/]*)"?\)', s)}
        self.assertTrue(tops)
        self.assertLessEqual(tops, set(BS.ENGINE_STAMP_INPUTS["saguaro-qfn"]))

    def test_every_engine_program_is_stamped(self):
        import saguaro as SGR
        for exe, target in SGR.version_engine_targets().items():
            self.assertIn(target, BS.ENGINE_STAMP_INPUTS, str(exe))

    def test_setups_own_source_list_names_the_same_folders(self):
        import setup as SU
        for part in ("src", "include", "runtime", "app", "models/nemochonk", "models/glimmer", "engines/qfn/src", "engines/qfn/include"):
            self.assertIn(part, SU.ENGINE_SOURCES)

    def test_no_list_reaches_the_downloaded_models(self):
        """An install keeps its models in models/<name>: a list that names models/ reads every one of them into memory
        at each start (2026-12-24: 56 GB on a 91 GB PC, the server never answered)."""
        import setup as SU
        lists = dict(BS.ENGINE_STAMP_INPUTS, setup=SU.ENGINE_SOURCES)
        for name, parts in lists.items():
            for part in parts:
                self.assertNotIn(part.rstrip("/"), ("", ".", "models"), name)
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = _fake_tree(Path(d))
            was = {t: BS.compute_stamp(root, t, {}) for t in BS.ENGINE_STAMP_INPUTS}
            (root / "models" / "Some-Model").mkdir(parents=True)
            (root / "models" / "Some-Model" / "x.gguf").write_bytes(b"weights")
            self.assertEqual(was, {t: BS.compute_stamp(root, t, {}) for t in BS.ENGINE_STAMP_INPUTS})

    def test_a_change_under_runtime_moves_the_stamp(self):
        with tempfile.TemporaryDirectory(dir=_scratch_root()) as d:
            root = _fake_tree(Path(d))
            f = root / "runtime" / "mem" / "x.hpp"
            f.parent.mkdir(parents=True)
            f.write_text("a")
            old = {t: BS.compute_stamp(root, t, {}) for t in BS.ENGINE_STAMP_INPUTS}
            f.write_text("b")
            for t, was in old.items():
                self.assertNotEqual(was, BS.compute_stamp(root, t, {}), t)


if __name__ == "__main__":
    unittest.main()
