#!/usr/bin/env python3
"""Start vs the per-target stamp (PLAN-start-stamp-143): refresh_engine trusts engine_stamp_verdict - the same
verdict --update uses - so a start whose per-target stamp matches the checked-out tree does not build, however
stale the one shared MAYA-BUILD.json looks.  Every way the stamp can be wrong (other source, other options, binary
missing, binary older than its stamp, stamp of another target) rebuilds.  CPU only: no engine, no card, no compile.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import build_stamp as BS  # noqa: E402
import saguaro as SG      # noqa: E402


def _scratch_root():
    scratch = ROOT / "scratch"
    scratch.mkdir(exist_ok=True)
    return str(scratch)


def _fake_tree(root: Path) -> Path:
    for d in ("cmake", "src", "include"):
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / "CMakeLists.txt").write_text("project(maya)\n")
    (root / "cmake" / "build_id.cmake").write_text("# build id\n")
    (root / "src" / "kernels.cu").write_text("__global__ void k() {}\n")
    (root / "include" / "maya.hpp").write_text("#pragma once\n")
    return root


def _meta(root, **over):
    (root / "nvcc").write_text("fake nvcc\n")
    (root / "llama" / "ggml").mkdir(parents=True, exist_ok=True)
    (root / "llama" / "ggml" / "CMakeLists.txt").touch()
    meta = {"src": "new", "archs": ["75"], "nvcc": str(root / "nvcc"), "host_compiler": None,
            "gpu_ids": [0], "llama": str(root / "llama"), "targets": ["maya"], "backend": "cuda"}
    meta.update(over)
    return meta


class StartStampTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="start-stamp-test-", dir=_scratch_root()))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.root = _fake_tree(self.dir)
        self.build = self.root / "build"
        self.build.mkdir()
        self.exe = self.build / "saguaro-glm"     # a real program name: the stamp table maps it to target "maya"
        self.cfg = {"exe": str(self.exe), "backend": "cuda", "gpu": [0]}

    def _write_stamp(self, target="maya", options=None, exe=True):
        if exe:
            self.exe.write_text("engine")
        rec = {"format": BS.STAMP_FORMAT, "target": target, "options": options or {},
               "stamp": BS.compute_stamp(self.root, target, options or {})}
        (self.build / f"{target}.stamp").write_text(json.dumps(rec))
        return rec

    def _refresh(self, meta=None):
        if meta is not None:
            (self.build / "MAYA-BUILD.json").write_text(json.dumps(meta))
        with mock.patch.object(SG, "ROOT", self.root), mock.patch.object(SG, "BUILD", self.build), \
                mock.patch.object(SG, "STAMP", self.build / "MAYA-BUILD.json"), \
                mock.patch.object(SG, "version_engine_targets", return_value={self.exe.resolve(): "maya"}), \
                mock.patch.object(SG.S, "source_hash", return_value="new"), \
                mock.patch.object(SG, "compile_engine") as compile_engine, \
                mock.patch.object(SG, "compile_engine_hip") as compile_hip, \
                mock.patch.object(SG, "compile_engine_intel") as compile_intel, \
                mock.patch.object(SG, "compile_engine_metal") as compile_metal, \
                mock.patch.object(SG, "say") as say, mock.patch.object(SG, "warn"), mock.patch.object(SG, "ok"):
            result = SG.refresh_engine(self.cfg)
        return result, compile_engine, compile_hip, compile_intel, compile_metal, say

    def test_current_per_target_stamp_starts_without_building(self):
        # the reported bug: the shared record says old source / no targets, but this target's stamp is current
        self._write_stamp()
        result, *compiles, _say = self._refresh(meta=_meta(self.root, src="old", targets=[]))
        self.assertIsNone(result)
        for c in compiles:
            c.assert_not_called()

    def test_no_per_target_stamp_rebuilds_and_says_so(self):
        result, compile_engine, *rest, say = self._refresh(meta=_meta(self.root))
        self.assertIsNone(result)
        compile_engine.assert_called_once()
        self.assertEqual(compile_engine.call_args.kwargs["target"], "maya")
        for c in rest:
            c.assert_not_called()
        self.assertTrue(any("supervisor" in str(a) and "--update first" in str(a)
                            for call in say.call_args_list for a in call.args))

    def test_rebuild_when_the_binary_is_missing(self):
        self._write_stamp(exe=False)
        _result, compile_engine, *_ = self._refresh(meta=_meta(self.root))
        compile_engine.assert_called_once()

    def test_rebuild_when_the_binary_is_older_than_its_stamp(self):
        self._write_stamp()
        old = time.time() - 7200
        os.utime(self.exe, (old, old))
        _result, compile_engine, *_ = self._refresh(meta=_meta(self.root))
        compile_engine.assert_called_once()

    def test_rebuild_when_the_stamp_is_another_targets(self):
        # a maya-ds4 record copied beside maya's binary, with its own (matching) stamp
        self._write_stamp(target="maya-ds4")
        # the file must sit where maya's verdict reads it
        (self.build / "maya.stamp").write_text((self.build / "maya-ds4.stamp").read_text())
        _result, compile_engine, *_ = self._refresh(meta=_meta(self.root))
        compile_engine.assert_called_once()

    def test_rebuild_when_the_source_moved(self):
        self._write_stamp()
        (self.root / "src" / "kernels.cu").write_text("__global__ void k() { /* changed */ }\n")
        _result, compile_engine, *_ = self._refresh(meta=_meta(self.root))
        compile_engine.assert_called_once()

    def test_rebuild_when_the_options_differ(self):
        # the record's stamp was computed for archs ["80"] but the record carries archs ["75"] options
        rec = {"format": BS.STAMP_FORMAT, "target": "maya", "options": {"archs": ["75"]},
               "stamp": BS.compute_stamp(self.root, "maya", {"archs": ["80"]})}
        self.exe.write_text("engine")
        (self.build / "maya.stamp").write_text(json.dumps(rec))
        with mock.patch.object(SG, "ROOT", self.root), mock.patch.object(SG, "BUILD", self.build), \
                mock.patch.object(SG, "version_engine_targets", return_value={self.exe.resolve(): "maya"}):
            self.assertEqual(SG.engine_stamp_verdict(self.cfg)[0], "rebuild")

    def test_unknown_falls_back_to_the_shared_record(self):
        with mock.patch.object(SG, "engine_stamp_verdict", return_value=("unknown", "maya", None)), \
                mock.patch.object(SG, "read_json", return_value=None):
            self.assertIn("no build stamp", SG.refresh_engine(self.cfg))
        with mock.patch.object(SG, "engine_stamp_verdict", return_value=("unknown", "maya", None)), \
                mock.patch.object(SG, "read_json", return_value=_meta(self.root)), \
                mock.patch.object(SG, "version_engine_targets", return_value={self.exe.resolve(): "maya"}), \
                mock.patch.object(SG.S, "source_hash", return_value="new"), \
                mock.patch.object(SG, "compile_engine") as compile_engine:
            self.assertIsNone(SG.refresh_engine(self.cfg))
            compile_engine.assert_not_called()

    def test_rebuild_start_refreshes_the_picture_reader(self):
        # an engine rebuild must not leave a stale/missing reader behind: the reader is refreshed after it
        cfg = {**self.cfg, "vision": {"exe": str(self.build / "vision-glm")}}
        with mock.patch.object(SG, "engine_stamp_verdict", return_value=("rebuild", "maya", None)), \
                mock.patch.object(SG, "read_json", return_value=_meta(self.root)), \
                mock.patch.object(SG, "_rebuild_engine_from_meta") as rebuild, \
                mock.patch.object(SG, "refresh_start_vision") as vision:
            self.assertIsNone(SG.refresh_engine(cfg))
            rebuild.assert_called_once()
            vision.assert_called_once_with(cfg)

    def test_unknown_fallback_rebuild_refreshes_the_picture_reader(self):
        cfg = {**self.cfg, "vision": {"exe": str(self.build / "vision-glm")}}
        with mock.patch.object(SG, "engine_stamp_verdict", return_value=("unknown", "maya", None)), \
                mock.patch.object(SG, "read_json", return_value=_meta(self.root, src="old")), \
                mock.patch.object(SG, "version_engine_targets", return_value={self.exe.resolve(): "maya"}), \
                mock.patch.object(SG.S, "source_hash", return_value="new"), \
                mock.patch.object(SG, "_rebuild_engine_from_meta") as rebuild, \
                mock.patch.object(SG, "refresh_start_vision") as vision:
            self.assertIsNone(SG.refresh_engine(cfg))
            rebuild.assert_called_once()
            vision.assert_called_once_with(cfg)

    def test_current_start_refreshes_the_picture_reader(self):
        cfg = {**self.cfg, "vision": {"exe": str(self.build / "vision-glm")}}
        with mock.patch.object(SG, "engine_stamp_verdict", return_value=("current", "maya", None)), \
                mock.patch.object(SG, "refresh_vision", return_value=True) as vision:
            self.assertIsNone(SG.refresh_engine(cfg))
            vision.assert_called_once_with(cfg, build_missing=True, at_start=True)

    def test_glimmer_vision_exe_is_refreshed_at_a_start(self):
        # a Glimmer config names its reader as top-level "vision_exe" (no "vision" dict): the start must
        # still rebuild a stale/missing vision-glimmer, as --update's refresh_vision does
        cfg = {**self.cfg, "vision_exe": str(self.build / "vision-glimmer")}
        with mock.patch.object(SG, "refresh_vision", return_value=True) as vision:
            self.assertIsNone(SG.refresh_start_vision(cfg))
            vision.assert_called_once_with(cfg, build_missing=True, at_start=True)
        other = {**self.cfg, "vision_exe": str(self.build / "vision-qfn")}
        with mock.patch.object(SG, "refresh_vision", return_value=True) as vision:
            SG.refresh_start_vision(other)
            vision.assert_not_called()
        metal = {**self.cfg, "backend": "metal", "vision_exe": str(self.build / "vision-glimmer")}
        with mock.patch.object(SG, "refresh_vision", return_value=True) as vision:
            SG.refresh_start_vision(metal)
            vision.assert_not_called()

    def test_vision_only_build_at_a_start_says_so_with_the_supervisor_line(self):
        # engine current, reader missing: the start builds only the reader - the supervisor line still prints
        cfg = {**self.cfg, "vision": {"exe": str(self.build / "vision-glm")}}
        meta = _meta(self.root)
        with mock.patch.object(SG, "read_json",
                               side_effect=lambda p: meta if str(p).endswith("MAYA-BUILD.json") else {}), \
                mock.patch.object(SG.S, "source_hash", return_value="src"), \
                mock.patch.object(SG, "compile_vision", return_value=True) as compile_vision, \
                mock.patch.object(SG, "say") as say:
            self.assertTrue(SG.refresh_vision(cfg, build_missing=True, at_start=True))
            compile_vision.assert_called_once()
            self.assertTrue(any("Building the picture reader first" in str(a) and "supervisor" in str(a)
                                and "--update first" in str(a)
                                for call in say.call_args_list for a in call.args))

    def test_vision_build_at_an_update_does_not_print_the_supervisor_line(self):
        cfg = {**self.cfg, "vision": {"exe": str(self.build / "vision-glm")}}
        self.exe.write_text("engine")  # (a never-built reader is left to setup without build_missing)
        (self.build / "vision-glm").write_text("reader")
        meta = _meta(self.root)
        with mock.patch.object(SG, "read_json",
                               side_effect=lambda p: meta if str(p).endswith("MAYA-BUILD.json") else {}), \
                mock.patch.object(SG.S, "source_hash", return_value="src"), \
                mock.patch.object(SG, "compile_vision", return_value=True) as compile_vision, \
                mock.patch.object(SG, "say") as say:
            self.assertTrue(SG.refresh_vision(cfg))
            compile_vision.assert_called_once()
            self.assertFalse(any("supervisor" in str(a) for call in say.call_args_list for a in call.args))

    def test_ik2_metal_current_rejects_a_binary_older_than_its_stamp(self):
        build = self.root / "build-metal" / "ik2-metal"
        build.mkdir(parents=True)
        exe = build / "saguaro-ik2-metal"
        exe.write_text("engine")
        stamp = build / "saguaro-ik2-metal.json"
        stamp.write_text(json.dumps({"src": "now"}))
        with mock.patch.object(SG, "BUILD", self.root / "build-metal"), \
                mock.patch.object(SG.S, "source_hash", return_value="now"):
            self.assertTrue(SG.ik2_metal_current())
            old = time.time() - 7200
            os.utime(exe, (old, old))
            self.assertFalse(SG.ik2_metal_current())


if __name__ == "__main__":
    unittest.main()
