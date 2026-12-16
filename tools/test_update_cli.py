"""tools/test_update_cli.py - U1: the stock update path for a supervised install (llama-swap / systemd),
./saguaro.sh --update, on a fake install (a throwaway git repo + build dirs + stamp files): it moves the checkout
to the ref, rebuilds every engine whose build stamp record is not the tree's - or has none (the plan's "differs
(or is missing)": a clean rebuild, never incremental) - and keeps the engine from before when a build fails
(the vision binaries' stamp rule too), handles several configs (the install's own and the ones a supervisor names with
--config / --configs-dir), and two installs on one box do not touch each other's files.  The server's stale-engine
warning (U1 step 2) is checked where it lives: serve/update.py's engine_stale_note, and serve/server.py's wiring of
it.  H: the Windows file-in-use rule (a running engine .exe cannot be replaced there, though it can be renamed -
--update moves it aside and builds the new engine at the config's path) is checked with WIN and the probe mocked
(Linux cannot lock a file the way Windows locks a running .exe); every file move is the real one.  No GPU, no real
compile: cmake is replaced.

    python -m unittest tools.test_update_cli -v
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import saguaro as SG  # noqa: E402
import build_stamp as BS  # noqa: E402  the engine build stamp records the fake installs carry

HAVE_GIT = shutil.which("git") is not None


def sh(cwd, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=main", *args],
                   cwd=cwd, check=True, capture_output=True)


def tree_snapshot(root: Path) -> dict:
    """Every file under root as (size, sha256): what an update must not touch in another install."""
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(root))] = (p.stat().st_size,
                                             hashlib.sha256(p.read_bytes()).hexdigest())
    return out


class FakeInstall:
    """A throwaway install: a git repo (two commits, two release tags), a build/ with one engine per config, the
    shared stamp at the source before the update, and the configs naming those engines.  ext: the engines' name
    suffix - ".exe" for a Windows install (select_build_backend derives the .exe names under WIN)."""

    def __init__(self, root: Path, models=("glm", "ds4"), ext=""):
        self.root = root
        self.ext = ext
        root.mkdir(parents=True)
        sh(root, "init")
        (root / "VERSION").write_text("1.0.0\n")
        sh(root, "add", "VERSION")
        sh(root, "commit", "-m", "1.0.0")
        sh(root, "tag", "-a", "v1.0.0", "-m", "v1.0.0")
        (root / "VERSION").write_text("1.0.1\n")          # (the "new code" a git pull brings)
        sh(root, "commit", "-am", "1.0.1")
        sh(root, "tag", "-a", "v1.0.1", "-m", "v1.0.1")
        sh(root, "checkout", "-q", "v1.0.0")              # (the install sits at the older release)
        self.build = root / "build"
        self.build.mkdir()
        self.nvcc = root / "nvcc"
        self.nvcc.touch()
        (root / "llama" / "ggml").mkdir(parents=True)
        (root / "llama" / "ggml" / "CMakeLists.txt").touch()
        self.exe = {"glm": self.build / f"saguaro-glm{ext}", "ds4": self.build / f"saguaro-ds4{ext}"}
        for m in models:
            self.exe[m].write_text(f"engine-{m}-before")
        self.configs = {}
        for m in models:
            self.configs[m] = root / f"saguaro-{m}.json"
            self.configs[m].write_text(json.dumps({"exe": str(self.exe[m]), "gpu": [0], "model_name": m}))
        self.stamp = self.build / "MAYA-BUILD.json"
        self.write_stamp({"src": "old", "archs": ["70"], "nvcc": str(self.nvcc), "gpu_ids": [0],
                          "llama": str(root / "llama"),
                          "targets": sorted(f"maya{'-ds4' if m == 'ds4' else ''}" for m in models)})

    def write_stamp(self, meta):
        self.stamp.write_text(json.dumps(meta, indent=1), encoding="utf-8")

    def stamp_meta(self):
        return json.loads(self.stamp.read_text(encoding="utf-8"))

    def args(self, **over):
        a = {"update": True, "ref": None, "config_paths": [], "configs_dir": None}
        a.update(over)
        return SimpleNamespace(**a)

    def patches(self, built, fail=False, src="new"):
        """saguaro.py's globals pointed at this install; cmake replaced (the build recorded, or failing)."""
        def fake_steps(conf, build_cmd, env, bat, nvcc=None):
            target = build_cmd[build_cmd.index("--target") + 1]
            if fail:
                return "compiling"                      # (a failed build: cmake_steps returns its output)
            built.append(target)
            name = {"maya": "saguaro-glm", "maya-ds4": "saguaro-ds4",
                    "maya-mm3": "saguaro-mm3"}.get(target)
            if name:
                (self.build / (name + self.ext)).write_text(f"engine-{target}-after")
            return None

        fakeS = SimpleNamespace(ARM=False, ENGINE_SOURCES=("src",), source_hash=lambda *_: src,
                                arm_cpu_arch=lambda: None)
        return [
            patch.object(SG, "ROOT", self.root), patch.object(SG, "BUILD", self.build),
            patch.object(SG, "STAMP", self.stamp), patch.object(SG, "VBUILD", self.root / "build-vision"),
            patch.object(SG, "VSTAMP", self.root / "build-vision" / "MAYA-BUILD.json"),
            patch.object(SG, "QFN_VBUILD", self.root / "build-vision-qfn"),
            patch.object(SG, "QFN_VSTAMP", self.root / "build-vision-qfn" / "MAYA-BUILD.json"),
            patch.object(SG, "EXE", self.exe["glm"]), patch.object(SG, "DS4_EXE", self.exe["ds4"]),
            patch.object(SG, "MM3_EXE", self.build / "saguaro-mm3"),
            patch.object(SG, "HY4_EXE", self.build / "saguaro-hy4"),
            patch.object(SG, "IK2_EXE", self.build / "saguaro-ik2"),
            patch.object(SG, "LING_EXE", self.build / "saguaro-ling"),
            patch.object(SG, "S", fakeS),
            patch.object(SG, "mem_gb", return_value=(64.0, 48.0)),   # (macOS reads it through S.out(vm_stat))
            patch.object(SG, "pick_cmake", return_value="cmake"),
            patch.object(SG, "cached_generator", return_value=None),
            patch.object(SG, "venv_tool", return_value=None),
            patch.object(SG, "toolkit_root_defs", return_value=[]),
            patch.object(SG, "cuda_lib_dirs", return_value=[]),
            patch.object(SG, "cmake_steps", side_effect=fake_steps),
        ]

    def run_update(self, built, **over):
        import contextlib
        with contextlib.ExitStack() as stack:
            for p in self.patches(built, **{k: v for k, v in over.items() if k in ("fail", "src")}):
                stack.enter_context(p)
            stack.enter_context(patch.object(SG, "say"))
            stack.enter_context(patch.object(SG, "ok"))
            stack.enter_context(patch.object(SG, "warn"))
            rc = SG.do_update(self.args(**over))
        return rc


@unittest.skipUnless(HAVE_GIT, "git is not installed")
class UpdateOnAFakeInstall(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_update_moves_to_the_latest_release_and_rebuilds_both_engines(self):
        inst = FakeInstall(self.tmp / "prod")
        built = []
        rc = inst.run_update(built)
        self.assertEqual(rc, 0)
        self.assertEqual(sorted(built), ["maya", "maya-ds4"])       # (both engines were the old source's)
        self.assertEqual(head(inst.root), "v1.0.1")                 # (the default ref: the latest release tag)
        self.assertEqual((inst.root / "VERSION").read_text().strip(), "1.0.1")
        self.assertEqual(inst.stamp_meta()["src"], "new")
        self.assertEqual(sorted(inst.stamp_meta()["targets"]), ["maya", "maya-ds4"])
        self.assertEqual(inst.exe["glm"].read_text(), "engine-maya-after")
        self.assertEqual(inst.exe["ds4"].read_text(), "engine-maya-ds4-after")
        self.assertFalse(list(inst.build.glob("*.update-prev")))    # (no backup left behind)

    def test_a_second_update_builds_nothing(self):
        inst = FakeInstall(self.tmp / "prod")
        built = []
        inst.run_update(built)
        built2 = []
        rc = inst.run_update(built2)
        self.assertEqual((rc, built2), (0, []))                     # (the stamp says current: nothing to compile)

    def test_only_the_stale_target_is_rebuilt(self):
        inst = FakeInstall(self.tmp / "prod")
        inst.write_stamp({"src": "new", "archs": ["70"], "nvcc": str(inst.nvcc), "gpu_ids": [0],
                          "llama": str(inst.root / "llama"), "targets": ["maya"]})
        # (GLM's engine carries the build stamp record of THIS tree - its build stamp says current; DeepSeek's has
        #  none, so the plan's "(or is missing)" rebuilds it from a clean build dir)
        BS.write_stamp(inst.build / "maya.stamp", "maya", {}, BS.compute_stamp(inst.root, "maya", {}))
        built = []
        rc = inst.run_update(built)
        self.assertEqual((rc, built), (0, ["maya-ds4"]))
        self.assertEqual(sorted(inst.stamp_meta()["targets"]), ["maya", "maya-ds4"])

    def test_a_mismatching_stamp_record_rebuilds_through_do_update(self):
        """(REVIEW NIT 4: do_update's verdict wiring itself, driven end to end on the fake install - a record
        that differs from the tree's takes the clean rebuild, a record that is the tree's builds nothing.)"""
        inst = FakeInstall(self.tmp / "prod")
        BS.write_stamp(inst.build / "maya.stamp", "maya", {}, "0" * 32)            # (not the tree's)
        BS.write_stamp(inst.build / "maya-ds4.stamp", "maya-ds4", {},
                       BS.compute_stamp(inst.root, "maya-ds4", {}))                # (the tree's)
        built = []
        rc = inst.run_update(built)
        self.assertEqual(rc, 0)
        self.assertEqual(built, ["maya"])                                          # (only the differing
        self.assertEqual(inst.exe["glm"].read_text(), "engine-maya-after")         #  record's engine ...)
        self.assertEqual(inst.exe["ds4"].read_text(), "engine-ds4-before")         #  (... is rebuilt)

    def test_a_failed_build_keeps_the_previous_engine(self):
        inst = FakeInstall(self.tmp / "prod")
        built = []
        rc = inst.run_update(built, fail=True)
        self.assertEqual(rc, 1)                                      # (non-zero: the update did not happen)
        self.assertEqual(inst.exe["glm"].read_text(), "engine-glm-before")
        self.assertEqual(inst.exe["ds4"].read_text(), "engine-ds4-before")
        self.assertEqual(inst.stamp_meta()["src"], "old")            # (the stamp still names what IS built)
        self.assertFalse(list(inst.build.glob("*.update-prev")))

    def test_configs_a_supervisor_names_are_rebuilt_too(self):
        inst = FakeInstall(self.tmp / "prod")
        elsewhere = self.tmp / "swap-configs"                        # (llama-swap's own folder of configs)
        elsewhere.mkdir()
        (elsewhere / "saguaro-mm3.json").write_text(json.dumps(
            {"exe": str(inst.build / "saguaro-mm3"), "gpu": [0], "model_name": "minimax"}))
        inst.build.joinpath("saguaro-mm3").write_text("engine-mm3-before")
        inst.write_stamp({"src": "new", "archs": ["70"], "nvcc": str(inst.nvcc), "gpu_ids": [0],
                          "llama": str(inst.root / "llama"), "targets": ["maya", "maya-ds4"]})
        for t in ("maya", "maya-ds4"):                               # (the install's own engines are current:
            BS.write_stamp(inst.build / f"{t}.stamp", t, {},         #  their build stamp records say so - only
                           BS.compute_stamp(inst.root, t, {}))       #  the named config's engine is stale)
        built = []
        rc = inst.run_update(built, config_paths=[elsewhere / "saguaro-mm3.json"], configs_dir=elsewhere)
        self.assertEqual(rc, 0)
        self.assertEqual(built, ["maya-mm3"])                       # (only the named config was stale; the named
        self.assertEqual((inst.build / "saguaro-mm3").read_text(), "engine-maya-mm3-after")   #  twice: --config
                                                                       #  and --configs-dir name it once)

    def test_a_ref_can_be_named(self):
        inst = FakeInstall(self.tmp / "prod")
        built = []
        rc = inst.run_update(built, ref="v1.0.0")
        self.assertEqual(rc, 0)
        self.assertEqual((inst.root / "VERSION").read_text().strip(), "1.0.0")   # (stayed at the older release)
        self.assertEqual(sorted(built), ["maya", "maya-ds4"])         # (the engines are still rebuilt: their
                                                                       #  source moved past the stamp either way)

    def test_a_dirty_folder_is_refused(self):
        inst = FakeInstall(self.tmp / "prod")
        (inst.root / "VERSION").write_text("mine\n")
        built = []
        with self.assertRaises(SystemExit):
            inst.run_update(built)
        self.assertEqual(built, [])
        self.assertEqual(head(inst.root), "v1.0.0")

    def hip_install(self, inst):
        """(H1: an AMD / Mac / Intel install - the stamp and the engines live in build-hip/, not build/: a config
        naming them must be checked and rebuilt against that folder.)"""
        hip = inst.root / "build-hip"
        hip.mkdir()
        (self.tmp / "rocm").mkdir()
        hexe = hip / "saguaro-glm"
        hexe.write_text("engine-glm-before")
        hstamp = hip / "MAYA-BUILD.json"
        hstamp.write_text(json.dumps({"src": "old", "archs": ["gfx906"], "rocm": str(self.tmp / "rocm"),
                                      "llama": str(inst.root / "llama"), "targets": ["maya"]}))
        inst.configs["glm"].write_text(json.dumps({"exe": str(hexe), "backend": "hip", "gpu": [0],
                                                   "model_name": "glm"}))
        return hip, hexe, hstamp

    def test_a_hip_config_is_rebuilt_in_its_own_build_folder(self):
        """(H1: without selecting the config's backend first, do_update read build/'s stamp - absent on a HIP host -
        and every config was "already up to date" with nothing checked and nothing rebuilt, silently.)"""
        inst = FakeInstall(self.tmp / "prod", models=("glm",))
        hip, hexe, hstamp = self.hip_install(inst)
        built = []

        def fake_compile_hip(pc, llama, src, soft=False, target="maya", clean=False):
            built.append(target)
            hexe.write_text("engine-maya-after")
            hstamp.write_text(json.dumps({"src": src, "archs": pc["archs"], "rocm": pc["rocm"],
                                          "llama": str(llama), "targets": [target]}))

        with patch.object(SG, "hip_clang", return_value=str(self.tmp / "rocm" / "bin" / "hipcc")), \
                patch.object(SG, "compile_engine_hip", side_effect=fake_compile_hip):
            rc = inst.run_update(built)
        self.assertEqual(rc, 0)
        self.assertEqual(built, ["maya"])                              # (the HIP engine was compiled ...)
        self.assertEqual(hexe.read_text(), "engine-maya-after")
        self.assertEqual(json.loads(hstamp.read_text())["src"], "new")
        self.assertEqual(inst.stamp_meta()["src"], "old")              #  ... from build-hip's stamp: build/'s is
        self.assertFalse(list(hip.glob("*.update-prev")))              #  untouched and no backup is left behind)

    def test_a_hip_config_whose_build_fails_restores_its_own_build_folder(self):
        """(H1's rollback half: a failed HIP build keeps the engine and the stamp from before - both from
        build-hip/, the folder this config's engine is in.)"""
        inst = FakeInstall(self.tmp / "prod", models=("glm",))
        hip, hexe, hstamp = self.hip_install(inst)
        built = []
        with patch.object(SG, "hip_clang", return_value=str(self.tmp / "rocm" / "bin" / "hipcc")), \
                patch.object(SG, "compile_engine_hip", side_effect=SystemExit(1)):
            rc = inst.run_update(built)
        self.assertEqual(rc, 1)
        self.assertEqual(built, [])
        self.assertEqual(hexe.read_text(), "engine-glm-before")        # (the engine from before is back in place)
        self.assertEqual(json.loads(hstamp.read_text())["src"], "old") # (and build-hip's stamp went back with it)
        self.assertEqual(inst.stamp_meta()["src"], "old")              # (build/'s was never touched)
        self.assertFalse(list(hip.glob("*.update-prev")))
        self.assertFalse(list(inst.build.glob("*.update-prev")))

    def test_a_config_whose_engine_is_not_one_of_this_versions_says_so(self):
        """(M1: a config naming an engine built elsewhere - a custom path, or a target this saguaro version does
        not know - cannot be checked or rebuilt here: the run says so instead of "already up to date" in silence.)"""
        inst = FakeInstall(self.tmp / "prod", models=("glm",))
        other = self.tmp / "elsewhere" / "saguaro-glm"
        other.parent.mkdir()
        other.write_text("engine-before")
        cfg = json.loads(inst.configs["glm"].read_text())
        cfg["exe"] = str(other)
        inst.configs["glm"].write_text(json.dumps(cfg))
        rc, warns, oks = self.update_said(inst)
        self.assertEqual(rc, 0)
        self.assertEqual(other.read_text(), "engine-before")   # (untouched: there is nothing here to check or rebuild)
        self.assertTrue(any("elsewhere" in w for w in warns), warns)
        # (the review's L1: no "already up to date" after it - the config is said as not checked, not counted current)
        self.assertFalse(any("already up to date" in x for x in oks), oks)
        self.assertTrue(any("saguaro-glm.json: engine not checked" in w for w in warns), warns)
        self.assertTrue(any("0/1 configs current" in x for x in oks), oks)

    def test_no_build_stamp_says_not_checked(self):
        """(The review's L2: an engine whose build stamp is gone has nothing to be compared with - the run says so
        instead of "already up to date", rc 0, the engine untouched.)"""
        inst = FakeInstall(self.tmp / "prod", models=("glm",))
        inst.stamp.unlink()
        rc, warns, oks = self.update_said(inst)
        self.assertEqual(rc, 0)
        self.assertEqual(inst.exe["glm"].read_text(), "engine-glm-before")
        self.assertFalse(any("already up to date" in x for x in oks), oks)
        self.assertTrue(any("engine not checked (no build stamp" in w for w in warns), warns)

    def test_a_qwen4_config_on_the_old_engine_is_moved_before_the_check(self):
        """(1.3.2: an install whose configs are all Qwen4 on 1.3.1's saguaro-qfn-qwen4 - --update moves each to
        saguaro-qfn as the start does, then checks and rebuilds THAT engine; before, it said "not one of this
        version's builds" and rebuilt nothing, and a supervised start never compiles.)"""
        inst = FakeInstall(self.tmp / "prod", models=("glm",))
        old = inst.build / "qfn-qwen4" / "saguaro-qfn-qwen4"
        old.parent.mkdir()
        old.write_text("engine-qwen4-before")
        inst.configs["glm"].write_text(json.dumps({"exe": str(old), "gpu": [0], "model_name": "qwen4",
                                                   "installer": {"family": "qfn", "qwen4_engine": "saguaro-qfn-qwen4"}}))
        checked = []
        new = inst.build / "qfn" / "saguaro-qfn"
        # (the renamed engine has no build stamp record: --update's clean rebuild compiles IT - the engine the
        #  config now names - and that is the one checked here)
        with patch.object(SG, "compile_engine",
                          side_effect=lambda *a, **k: checked.append(str(new)) or {}), \
                patch.object(SG, "refresh_vision", return_value=True):
            rc, warns, oks = self.update_said(inst)
        self.assertEqual(rc, 0)
        self.assertEqual(checked, [str(new)])                        # (the engine rebuilt is the new one)
        cfg = json.loads(inst.configs["glm"].read_text())
        self.assertEqual(cfg["exe"], str(new))                       # (and the config says so on disk)
        self.assertNotIn("qwen4_engine", cfg["installer"])
        self.assertTrue(any("Qwen4 runs on saguaro-qfn now" in x for x in oks), oks)

    def test_the_update_continues_as_the_new_version(self):
        """(1.3.2: the rest of an update runs as the checked-out version's saguaro.py - re-exec'd once, the ref
        pinned - so a release's own update rules apply to the update that brings it, not only to the next one.)"""
        inst = FakeInstall(self.tmp / "prod", models=("glm",))
        execs = []

        class Exec(Exception):
            pass

        def fake_execv(exe, argv):
            execs.append(argv)
            raise Exec()

        env = {k: v for k, v in os.environ.items() if k != "SAGUARO_UPDATE_REEXEC"}
        with patch.object(SG, "HERE", inst.root), patch.object(SG.os, "execv", side_effect=fake_execv), \
                patch.dict(os.environ, env, clear=True), patch.object(SG.sys, "argv", ["saguaro.py", "--update"]):
            with self.assertRaises(Exec):
                self.update_said(inst)
            self.assertEqual(os.environ.get("SAGUARO_UPDATE_REEXEC"), "1")
        self.assertEqual(len(execs), 1)
        self.assertEqual(execs[0][1:], [str(inst.root / "saguaro.py"), "--update", "--ref", "v1.0.1"])
        with patch.object(SG, "HERE", inst.root), patch.object(SG.os, "execv", side_effect=fake_execv), \
                patch.dict(os.environ, {"SAGUARO_UPDATE_REEXEC": "1"}):
            rc, _, _ = self.update_said(FakeInstall(self.tmp / "again", models=("glm",)))
        self.assertEqual((rc, len(execs)), (0, 1))                   # (once: the new version's run does not again)

    @staticmethod
    def update_said(inst):
        import contextlib
        warns, oks = [], []
        with contextlib.ExitStack() as stack:
            for p in inst.patches([]):
                stack.enter_context(p)
            stack.enter_context(patch.object(SG, "say"))
            stack.enter_context(patch.object(SG, "ok", side_effect=oks.append))
            stack.enter_context(patch.object(SG, "warn", side_effect=warns.append))
            rc = SG.do_update(inst.args())
        return rc, warns, oks


@unittest.skipUnless(HAVE_GIT, "git is not installed")
class UpdateWithAPictureReader(unittest.TestCase):
    """--update for a config that has a picture reader: the reader's build is part of the run - one that does not
    compile fails it, as the engine's does (docs/SETUP.md promises the exit code, M1) - and a reader that dies
    mid-build leaves the engine it was built with: engine, stamp and reader stay one consistent state (H2: the old
    code rolled the engine back under a stamp that said the new source was built, and the install was stale
    silently, for ever)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.inst = FakeInstall(self.tmp / "prod", models=("glm",))
        self.vexe = self.inst.root / "build-vision" / "bin" / "vision-glm"
        self.vexe.parent.mkdir(parents=True)
        self.vexe.write_text("reader-before")
        cfg = json.loads(self.inst.configs["glm"].read_text())
        cfg["vision"] = {"exe": str(self.vexe)}
        self.inst.configs["glm"].write_text(json.dumps(cfg))

    def test_a_reader_that_dies_mid_build_keeps_the_engine_it_was_built_with(self):
        built = []
        with patch.object(SG, "compile_vision", side_effect=KeyError("rocm")):
            rc = self.inst.run_update(built)
        self.assertEqual(rc, 1)                                             # (the run fails: the reader is not current)
        self.assertEqual(built, ["maya"])                                   # (the engine was built ...)
        self.assertEqual(self.inst.exe["glm"].read_text(), "engine-maya-after")   # (... and stays - rolling it back
        self.assertEqual(self.inst.stamp_meta()["src"], "new")              #  under the new stamp is the stale-for-
        self.assertEqual(self.vexe.read_text(), "reader-before")            #  ever state H2 was; M2: the reader
        self.assertFalse(list(self.inst.root.rglob("*.update-prev")))       #  from before is back, no backup left)

    def test_the_update_after_a_failed_reader_build_rebuilds_no_engine(self):
        built = []
        with patch.object(SG, "compile_vision", side_effect=KeyError("rocm")):
            self.inst.run_update(built)
        built2 = []
        with patch.object(SG, "compile_vision", return_value=True):
            rc = self.inst.run_update(built2)
        self.assertEqual((rc, built2), (0, []))                             # (the engine is current - the stamp says
        self.assertEqual(self.inst.exe["glm"].read_text(), "engine-maya-after")   #  so; only the reader retries)

    def test_a_reader_that_does_not_compile_fails_the_run(self):
        built = []
        with patch.object(SG, "compile_vision", return_value=False):
            rc = self.inst.run_update(built)
        self.assertEqual(rc, 1)                                             # (M1: a failed build exits non-zero, as
        self.assertEqual(self.inst.exe["glm"].read_text(), "engine-maya-after")   #  the engine's does)
        self.assertEqual(self.inst.stamp_meta()["src"], "new")
        self.assertEqual(self.vexe.read_text(), "reader-before")

    def test_a_failed_engine_build_puts_the_stamp_back_with_the_engine(self):
        """(H2's other half: whatever stops the engine build, the stamp goes back with the engine - the install is
        never left with a stamp that says the new source is built over an engine that is not.)"""
        def writes_a_stamp_then_dies(*args, **kwargs):
            self.inst.write_stamp({"src": "new", "archs": ["70"], "nvcc": str(self.inst.nvcc), "gpu_ids": [0],
                                   "llama": str(self.inst.root / "llama"), "targets": ["maya"]})
            raise SystemExit(1)
        built = []
        with patch.object(SG, "compile_engine", side_effect=writes_a_stamp_then_dies):
            rc = self.inst.run_update(built)
        self.assertEqual(rc, 1)
        self.assertEqual(self.inst.exe["glm"].read_text(), "engine-glm-before")
        self.assertEqual(self.inst.stamp_meta()["src"], "old")              # (the stamp from before, with the engine)
        self.assertEqual(self.vexe.read_text(), "reader-before")
        self.assertFalse(list(self.inst.root.rglob("*.update-prev")))


@unittest.skipUnless(HAVE_GIT, "git is not installed")
class UpdateKeepsTheEngineFromBefore(unittest.TestCase):
    """(1.3.5-rc4's Mac gate: a failed engine compile during --update left NO engine.  The build's own steps take
    the folder they rebuild with them - a linker deletes its target before writing it, and fresh_qfn_build drops a
    whole build folder whose cache names the old STRATA_* options - so the copy from before kept BESIDE the engine
    (the old `.update-prev`, inside the build folder) could be gone by the time the failed build's rollback needed
    it, and "the engine from before is back in place" was a message with nothing to put back.  The update now keeps
    the engine from before AND the runtime libraries beside it (QFN's K-quant MMQ's, which the engine dlopens from
    its own folder) at the build folder's own root - UPDATE_PREV_DIR, out of the build's reach - and restores them.
    This fakes the build that fails worst: one that deletes the engine's whole folder, leaves a partial output, and
    exits 1.  No GPU, no real compile: the build is replaced.)"""

    # (the K-quant library names beside the engine: the post-rename set a current engine dlopens - the ABI
    #  names in mmq_kq_abi.hpp; the pre-rename generation is the subclass's)
    KQ_NAMES = ("libsaguaro_kq.so", "libsaguaro_kq_tab.so")

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.inst = FakeInstall(self.tmp / "prod", models=())        # (no glm/ds4: a Qwen3.8-Flash-Next install)
        self.qdir = self.inst.build / "qfn"
        self.qdir.mkdir()
        self.exe = self.qdir / "saguaro-qfn"
        self.exe.write_bytes(b"engine-qfn-before")
        self.kq = self.qdir / self.KQ_NAMES[0]                       # (the K-quant MMQ's, beside the engine)
        self.kq.write_bytes(b"kq-lib-before")
        self.kqtab = self.qdir / self.KQ_NAMES[1]
        self.kqtab.write_bytes(b"kq-tab-lib-before")
        self.inst.configs["qfn"] = self.inst.root / "saguaro-qfn.json"
        self.inst.configs["qfn"].write_text(json.dumps(
            {"exe": str(self.exe), "gpu": [0], "model_name": "qwen38-flash-next"}))
        self.inst.write_stamp({"src": "old", "archs": ["75"], "nvcc": str(self.inst.nvcc), "gpu_ids": [0],
                               "llama": str(self.inst.root / "llama"), "targets": ["maya"]})

    def run_update_with_build(self, build_fn):
        import contextlib
        warns, oks = [], []
        with contextlib.ExitStack() as stack:
            for p in self.inst.patches([]):
                stack.enter_context(p)
            stack.enter_context(patch.object(SG, "compile_engine", side_effect=build_fn))
            stack.enter_context(patch.object(SG, "say"))
            stack.enter_context(patch.object(SG, "ok", side_effect=oks.append))
            stack.enter_context(patch.object(SG, "warn", side_effect=warns.append))
            rc = SG.do_update(self.inst.args())
        return rc, warns, oks

    def build_takes_the_folder_and_leaves_a_partial(self, *args, **kwargs):
        shutil.rmtree(self.qdir, ignore_errors=True)      # (the build takes its whole folder with it: the
        self.qdir.mkdir()                                  #  linker's target deletion, fresh_qfn_build's drop)
        self.exe.write_bytes(b"partial")                   # (the partial output the failed link left behind)
        raise SystemExit(1)                                # (fail()'s exit: the build stopped)

    def build_takes_the_folder_and_gone(self, *args, **kwargs):
        shutil.rmtree(self.qdir, ignore_errors=True)      # (the folder is gone and STAYS gone: the rollback has
        raise SystemExit(1)                                #  to make it back to put the engine at its path)

    def test_a_build_that_deletes_its_folder_keeps_the_engine_and_its_libraries(self):
        rc, warns, oks = self.run_update_with_build(self.build_takes_the_folder_and_leaves_a_partial)
        self.assertEqual(rc, 1)                                           # (the update did not happen)
        self.assertEqual(self.exe.read_bytes(), b"engine-qfn-before")      # (the engine from before, byte-identical,
        self.assertEqual(self.kq.read_bytes(), b"kq-lib-before")           #  over the partial the build left)
        self.assertEqual(self.kqtab.read_bytes(), b"kq-tab-lib-before")    # (its K-quant library set is back too)
        # (the message is true: the engine IS back in place, not a claim - and the run does not say it could not be)
        self.assertTrue(any("the engine from before is back in place" in w for w in warns), warns)
        self.assertFalse(any("could not be put back" in w for w in warns), warns)
        self.assertFalse((self.inst.build / SG.UPDATE_PREV_DIR).exists())   # (the staging folder is cleaned up)
        self.assertFalse(list(self.inst.build.glob("*.update-prev")))       # (no copy left beside the engine)

    def test_a_build_that_takes_the_folder_with_it_still_puts_the_engine_back_at_its_path(self):
        rc, warns, oks = self.run_update_with_build(self.build_takes_the_folder_and_gone)
        self.assertEqual(rc, 1)
        self.assertTrue(self.qdir.is_dir())                                   # (the rollback made the folder back)
        self.assertEqual(self.exe.read_bytes(), b"engine-qfn-before")          # (the engine from before is AT the
        self.assertEqual(self.kq.read_bytes(), b"kq-lib-before")               #  config's path - not left wherever
        self.assertEqual(self.kqtab.read_bytes(), b"kq-tab-lib-before")        #  the build dropped it - with its set)
        self.assertTrue(any("the engine from before is back in place" in w for w in warns), warns)
        self.assertFalse(any("could not be put back" in w for w in warns), warns)
        self.assertFalse((self.inst.build / SG.UPDATE_PREV_DIR).exists())


@unittest.skipUnless(HAVE_GIT, "git is not installed")
class UpdateKeepsTheEngineFromBeforePreRename(UpdateKeepsTheEngineFromBefore):
    """(the rollback's other generation: an install whose engine predates the kq-lib-rename dlopens the pre-rename
    names, and --update rolling back to it has to keep those - ENGINE_RUNTIMES carries both name sets so the update
    works whichever side of the rename the install sits on: the post-rename set alone would fix the 1.3.6-onward
    updates and break the 1.3.5-to-1.3.6 one.)"""

    KQ_NAMES = ("libstrata_kq.so", "libstrata_kq_tab.so")   # (the pre-rename set drop_stale_kq_libs removes)


@unittest.skipUnless(HAVE_GIT, "git is not installed")
class UpdateWithAnEngineInUse(unittest.TestCase):
    """(H: the stock update path on Windows - START-SAGUARO.bat --update: a running engine .exe cannot be
    replaced in place there, though it can be renamed, so --update moves the one from before aside
    (<exe>.update-running), builds the new engine at the config's path, and the running process keeps its file
    until the supervisor restarts it.  Mocked: WIN on and the in-use probe - Linux cannot lock a file the way
    Windows locks a running .exe; every file move, copy and rename is the real one.  The busy set names what a
    process holds: the engine's file under its own name AND under the aside it was moved to.)"""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    @staticmethod
    def aside_of(p: Path) -> Path:
        return p.with_name(p.name + ".update-running")

    def run_win(self, inst, busy, built, win=True, **over):
        """do_update with WIN pinned to `win` (always patched: the tools suite also runs on a Windows runner, where
        the off case must still mean Linux semantics) and the probe answering from `busy`."""
        import contextlib
        warns, oks = [], []
        with contextlib.ExitStack() as stack:
            for pth in inst.patches(built, **{k: v for k, v in over.items() if k in ("fail", "src")}):
                stack.enter_context(pth)
            stack.enter_context(patch.object(SG, "WIN", win))
            stack.enter_context(patch.object(SG, "file_in_use", side_effect=lambda q: str(q) in busy))
            stack.enter_context(patch.object(SG, "say"))
            stack.enter_context(patch.object(SG, "ok", side_effect=oks.append))
            stack.enter_context(patch.object(SG, "warn", side_effect=warns.append))
            rc = SG.do_update(inst.args(**over))
        return rc, warns, oks

    def test_a_running_engine_is_moved_aside_and_the_new_engine_built_in_its_place(self):
        inst = FakeInstall(self.tmp / "prod", models=("glm",), ext=".exe")
        built = []
        exe = inst.exe["glm"]
        rc, warns, oks = self.run_win(inst, {str(exe), str(self.aside_of(exe))}, built)
        self.assertEqual(rc, 0)
        self.assertEqual(built, ["maya"])                              # (the stale engine was rebuilt ...)
        self.assertEqual(exe.read_text(), "engine-maya-after")         #  ... at the config's path
        self.assertEqual(self.aside_of(exe).read_text(), "engine-glm-before")   # (the running one kept its file)
        self.assertTrue(any("still in use" in w for w in warns), warns)         # (and its file is said, not hidden)
        self.assertTrue(any("engine rebuilt" in x for x in oks), oks)
        self.assertFalse(list(inst.build.glob("*.update-prev")))       # (no backup left behind)

    def test_a_running_engine_that_is_up_to_date_moves_back(self):
        inst = FakeInstall(self.tmp / "prod", models=("glm",), ext=".exe")
        inst.write_stamp({"src": "new", "archs": ["70"], "nvcc": str(inst.nvcc), "gpu_ids": [0],
                          "llama": str(inst.root / "llama"), "targets": ["maya"]})
        BS.write_stamp(inst.build / "maya.stamp", "maya", {}, BS.compute_stamp(inst.root, "maya", {}))
        built = []
        exe = inst.exe["glm"]
        rc, warns, oks = self.run_win(inst, {str(exe), str(self.aside_of(exe))}, built)
        self.assertEqual((rc, built), (0, []))                         # (nothing to compile: the stamp says current)
        self.assertEqual(exe.read_text(), "engine-glm-before")         # (the engine from before is back at its place)
        self.assertFalse(self.aside_of(exe).exists())
        self.assertTrue(any("already up to date" in x for x in oks), oks)

    def test_an_engine_that_cannot_be_moved_aside_fails_only_that_config(self):
        inst = FakeInstall(self.tmp / "prod", ext=".exe")                          # (two configs: one held, one free)
        built = []
        exe = inst.exe["glm"]
        real_replace = os.replace

        def refuse_aside(src, dst, *a, **kw):
            if str(dst).endswith(".update-running"):
                raise PermissionError(13, "Access is denied.")         # (Windows: even the rename is refused)
            return real_replace(src, dst, *a, **kw)

        with patch.object(SG.os, "replace", side_effect=refuse_aside):
            rc, warns, oks = self.run_win(inst, {str(exe), str(self.aside_of(exe))}, built)
        self.assertEqual(rc, 1)
        self.assertTrue(any("could not be moved aside" in w and "stop the server" in w for w in warns), warns)
        self.assertEqual(exe.read_text(), "engine-glm-before")         # (the held engine is untouched)
        self.assertFalse(self.aside_of(exe).exists())
        self.assertEqual(built, ["maya-ds4"])                          # (the free config still updated)
        self.assertEqual(inst.exe["ds4"].read_text(), "engine-maya-ds4-after")

    def test_a_running_engine_whose_build_fails_keeps_the_old_engine(self):
        inst = FakeInstall(self.tmp / "prod", models=("glm",), ext=".exe")
        built = []
        exe = inst.exe["glm"]
        rc, warns, oks = self.run_win(inst, {str(exe), str(self.aside_of(exe))}, built, fail=True)
        self.assertEqual(rc, 1)                                        # (non-zero: the update did not happen)
        self.assertEqual(exe.read_text(), "engine-glm-before")         # (the engine from before is back in place -
        self.assertFalse(self.aside_of(exe).exists())                  #  by the rename, not a replace over the
        self.assertEqual(inst.stamp_meta()["src"], "old")              #  file a process runs)
        self.assertFalse(list(inst.build.glob("*.update-prev")))       # (and the redundant copy is gone)

    def test_the_resident_picture_reader_moves_aside_too(self):
        """(the image encoder is a resident .exe on Windows like the engine: the same rule, and its rebuild
        still runs - a reader moved aside is not 'never built here')"""
        inst = FakeInstall(self.tmp / "prod", models=("glm",), ext=".exe")
        vexe = inst.root / "build-vision" / "bin" / "vision-glm.exe"
        vexe.parent.mkdir(parents=True)
        vexe.write_text("reader-before")
        cfg = json.loads(inst.configs["glm"].read_text())
        cfg["vision"] = {"exe": str(vexe)}
        inst.configs["glm"].write_text(json.dumps(cfg))
        built = []

        def compile_reader(pc, meta_, llama, src):
            vexe.write_text("reader-after")
            return True

        with patch.object(SG, "compile_vision", side_effect=compile_reader):
            rc, warns, oks = self.run_win(inst, {str(inst.exe["glm"]), str(self.aside_of(inst.exe["glm"])),
                                                 str(vexe), str(self.aside_of(vexe))}, built)
        self.assertEqual(rc, 0)
        self.assertEqual(vexe.read_text(), "reader-after")             # (the new reader at the config's path)
        self.assertEqual(self.aside_of(vexe).read_text(), "reader-before")   # (the running one kept its file)
        self.assertEqual(len([w for w in warns if "still in use" in w]), 2)  # (engine and reader, said)

    def test_a_running_reader_that_is_up_to_date_moves_back(self):
        inst = FakeInstall(self.tmp / "prod", models=("glm",), ext=".exe")
        vexe = inst.root / "build-vision" / "bin" / "vision-glm.exe"
        vexe.parent.mkdir(parents=True)
        vexe.write_text("reader-before")
        cfg = json.loads(inst.configs["glm"].read_text())
        cfg["vision"] = {"exe": str(vexe)}
        inst.configs["glm"].write_text(json.dumps(cfg))
        (inst.root / "build-vision").mkdir(exist_ok=True)
        (inst.root / "build-vision" / "MAYA-BUILD.json").write_text(   # (the reader's own stamp: current)
            json.dumps({"src": "new", "archs": ["70"]}), encoding="utf-8")
        built = []
        called = []
        with patch.object(SG, "compile_vision", side_effect=lambda *a: called.append(1) or True):
            rc, warns, oks = self.run_win(inst, {str(inst.exe["glm"]), str(self.aside_of(inst.exe["glm"])),
                                                 str(vexe), str(self.aside_of(vexe))}, built)
        self.assertEqual(rc, 0)
        self.assertEqual(called, [])                                   # (nothing stale: no reader compile)
        self.assertEqual(vexe.read_text(), "reader-before")            # (the reader from before is back at its place)
        self.assertFalse(self.aside_of(vexe).exists())
        self.assertEqual(built, ["maya"])                              # (the engine still rebuilt)

    def test_a_reader_that_cannot_be_moved_aside_undoes_the_engines_move(self):
        """(the reader-refusal undo: the engine's move is undone by the rename and the config is left exactly
        as the update found it - the one piece of the rule no other test touches)"""
        inst = FakeInstall(self.tmp / "prod", models=("glm",), ext=".exe")
        vexe = inst.root / "build-vision" / "bin" / "vision-glm.exe"
        vexe.parent.mkdir(parents=True)
        vexe.write_text("reader-before")
        cfg = json.loads(inst.configs["glm"].read_text())
        cfg["vision"] = {"exe": str(vexe)}
        inst.configs["glm"].write_text(json.dumps(cfg))
        built = []
        exe = inst.exe["glm"]
        real_replace = os.replace

        def refuse_reader_aside(src, dst, *a, **kw):
            if str(dst) == str(self.aside_of(vexe)):
                raise PermissionError(13, "Access is denied.")         # (Windows: even the reader's rename is refused)
            return real_replace(src, dst, *a, **kw)

        with patch.object(SG.os, "replace", side_effect=refuse_reader_aside):
            rc, warns, oks = self.run_win(inst, {str(exe), str(self.aside_of(exe)),
                                                 str(vexe), str(self.aside_of(vexe))}, built)
        self.assertEqual(rc, 1)
        self.assertTrue(any("picture reader" in w and "could not be moved aside" in w for w in warns), warns)
        self.assertEqual(exe.read_text(), "engine-glm-before")         # (the engine's move is undone ...)
        self.assertFalse(self.aside_of(exe).exists())
        self.assertEqual(vexe.read_text(), "reader-before")            #  ... and the reader is untouched
        self.assertFalse(self.aside_of(vexe).exists())
        self.assertEqual(built, [])                                    # (nothing was built: the config failed at its start)
        self.assertFalse(list(inst.build.glob("*.update-prev")))       # (the engine's backup copy went with it)

    def test_a_failed_engine_build_puts_the_moved_aside_reader_back(self):
        """(the engine-phase rollback with a reader in the config: the reader from before, moved aside because
        a process ran it, goes back by the rename and its copy goes)"""
        inst = FakeInstall(self.tmp / "prod", models=("glm",), ext=".exe")
        vexe = inst.root / "build-vision" / "bin" / "vision-glm.exe"
        vexe.parent.mkdir(parents=True)
        vexe.write_text("reader-before")
        cfg = json.loads(inst.configs["glm"].read_text())
        cfg["vision"] = {"exe": str(vexe)}
        inst.configs["glm"].write_text(json.dumps(cfg))
        built = []
        exe = inst.exe["glm"]
        rc, warns, oks = self.run_win(inst, {str(exe), str(self.aside_of(exe)),
                                             str(vexe), str(self.aside_of(vexe))}, built, fail=True)
        self.assertEqual(rc, 1)
        self.assertEqual(exe.read_text(), "engine-glm-before")         # (the engine from before is back in place ...)
        self.assertFalse(self.aside_of(exe).exists())
        self.assertEqual(vexe.read_text(), "reader-before")            #  ... and the reader from before, moved aside,
        self.assertFalse(self.aside_of(vexe).exists())                 #  is back by the rename too
        self.assertEqual(inst.stamp_meta()["src"], "old")              # (the stamp goes back with the engine)
        self.assertFalse(list(inst.build.glob("*.update-prev")))       # (both copies went)
        self.assertFalse(list((inst.root / "build-vision").glob("*.update-prev")))

    def test_a_failed_reader_build_puts_the_reader_from_before_back(self):
        """(the vision-phase failure after a successful engine build: the engine stays, and the reader from
        before - moved aside because a process ran it - goes back by the rename a running .exe allows)"""
        inst = FakeInstall(self.tmp / "prod", models=("glm",), ext=".exe")
        vexe = inst.root / "build-vision" / "bin" / "vision-glm.exe"
        vexe.parent.mkdir(parents=True)
        vexe.write_text("reader-before")
        cfg = json.loads(inst.configs["glm"].read_text())
        cfg["vision"] = {"exe": str(vexe)}
        inst.configs["glm"].write_text(json.dumps(cfg))
        built = []
        exe = inst.exe["glm"]

        def compile_reader_fails(pc, meta_, llama, src):
            return False                                               # (the reader's build fails)

        with patch.object(SG, "compile_vision", side_effect=compile_reader_fails):
            rc, warns, oks = self.run_win(inst, {str(exe), str(self.aside_of(exe)),
                                                 str(vexe), str(self.aside_of(vexe))}, built)
        self.assertEqual(rc, 1)
        self.assertEqual(built, ["maya"])                              # (the engine built and stays)
        self.assertEqual(exe.read_text(), "engine-maya-after")
        self.assertEqual(self.aside_of(exe).read_text(), "engine-glm-before")   # (the running one kept its file ...)
        self.assertEqual(vexe.read_text(), "reader-before")            #  ... and the reader from before is back
        self.assertFalse(self.aside_of(vexe).exists())
        self.assertTrue(any("picture reader from before is back in place" in w for w in warns), warns)
        self.assertTrue(any("still in use" in w for w in warns), warns)         # (the engine's aside, said and left)
        self.assertFalse(list(inst.build.glob("*.update-prev")))
        self.assertFalse(list((inst.root / "build-vision").glob("*.update-prev")))

    def test_a_leftover_aside_is_cleared_when_nothing_holds_it(self):
        """(the next --update clears the file from before an interrupted (or warned) one left: an aside a
        process no longer runs goes at the start, not after)"""
        inst = FakeInstall(self.tmp / "prod", models=("glm",), ext=".exe")
        inst.write_stamp({"src": "new", "archs": ["70"], "nvcc": str(inst.nvcc), "gpu_ids": [0],
                          "llama": str(inst.root / "llama"), "targets": ["maya"]})
        BS.write_stamp(inst.build / "maya.stamp", "maya", {}, BS.compute_stamp(inst.root, "maya", {}))
        leftover = self.aside_of(inst.exe["glm"])
        leftover.write_text("engine-glm-older")
        built = []
        rc, warns, oks = self.run_win(inst, set(), built)              # (nothing runs any more)
        self.assertEqual(rc, 0)
        self.assertFalse(leftover.exists())
        self.assertEqual(inst.exe["glm"].read_text(), "engine-glm-before")
        self.assertEqual(built, [])

    def test_linux_never_moves_anything_even_when_a_process_holds_the_file(self):
        """(Linux replaces a running program's file fine: with WIN off the aside path is dead code even when
        the probe would say every file is held)"""
        inst = FakeInstall(self.tmp / "prod", models=("glm",))
        built = []
        exe = inst.exe["glm"]
        rc, warns, oks = self.run_win(inst, {str(exe), str(self.aside_of(exe))}, built, win=False)
        self.assertEqual(rc, 0)
        self.assertEqual(built, ["maya"])
        self.assertEqual(exe.read_text(), "engine-maya-after")
        self.assertFalse(self.aside_of(exe).exists())
        self.assertFalse(any("in use" in w for w in warns), warns)

    def test_the_probe_reads_a_file_no_one_may_write(self):
        """The probe itself, stood in for on Linux: a file nobody may write - what a running .exe is on
        Windows - reads as in use; a free file and a missing one do not."""
        with patch.object(SG, "WIN", True):
            free = self.tmp / "free"
            free.write_text("x")
            self.assertFalse(SG.file_in_use(free))
            self.assertFalse(SG.file_in_use(self.tmp / "missing"))
            if getattr(os, "geteuid", lambda: 0)() == 0:
                self.skipTest("root writes every file: the stand-in cannot make one unwritable")
            locked = self.tmp / "locked"
            locked.write_text("x")
            locked.chmod(0o444)
            self.addCleanup(locked.chmod, 0o644)
            self.assertTrue(SG.file_in_use(locked))


class VisionRefresh(unittest.TestCase):
    """--update's picture-reader half (refresh_vision): the compile it runs gets what that compile asks for - the
    engine stamp's ROCm root and bin on an AMD box, where the vision build's hip_toolchain reads them (without the
    root in pc, a Windows HIP install died with a KeyError on every --update that had a picture reader, #345)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.build = self.tmp / "build"
        self.build.mkdir()
        (self.tmp / "llama" / "ggml").mkdir(parents=True)
        (self.tmp / "llama" / "ggml" / "CMakeLists.txt").touch()
        (self.tmp / "rocm" / "llvm" / "bin").mkdir(parents=True)
        self.vexe = self.tmp / "build-vision" / "bin" / "vision-glm"
        self.vexe.parent.mkdir(parents=True)
        self.vexe.write_text("reader-before")

    def refresh(self, cfg, meta, vmeta=None):
        """refresh_vision with nothing built and the compile's pc captured (vmeta: the reader's own stamp, if any)."""
        import contextlib
        captured = []
        fakeS = SimpleNamespace(source_hash=lambda *_: "new")
        qfn = Path(str(cfg["vision"]["exe"])).name.startswith("vision-qfn")
        vstamp = self.tmp / ("build-vision-qfn" if qfn else "build-vision") / "MAYA-BUILD.json"
        if vmeta is not None:
            vstamp.parent.mkdir(parents=True, exist_ok=True)
            vstamp.write_text(json.dumps(vmeta), encoding="utf-8")
        with contextlib.ExitStack() as stack:
            for p in (patch.object(SG, "ROOT", self.tmp), patch.object(SG, "BUILD", self.build),
                      patch.object(SG, "STAMP", self.build / "MAYA-BUILD.json"),
                      patch.object(SG, "VBUILD", self.tmp / "build-vision"),
                      patch.object(SG, "VSTAMP", self.tmp / "build-vision" / "MAYA-BUILD.json"),
                      patch.object(SG, "QFN_VBUILD", self.tmp / "build-vision-qfn"),
                      patch.object(SG, "QFN_VSTAMP", self.tmp / "build-vision-qfn" / "MAYA-BUILD.json"),
                      patch.object(SG, "S", fakeS),
                      patch.object(SG, "compile_vision",
                                   side_effect=lambda pc, meta_, llama, src: captured.append(pc) or True),
                      patch.object(SG, "compile_vision_qfn",
                                   side_effect=lambda pc, meta_, llama, src: captured.append(pc) or True),
                      patch.object(SG, "say"), patch.object(SG, "warn")):
                stack.enter_context(p)
            self.build.joinpath("MAYA-BUILD.json").write_text(json.dumps(meta), encoding="utf-8")
            SG.refresh_vision(cfg)
        return captured

    def test_a_hip_config_gives_the_vision_build_the_roots_from_the_engine_stamp(self):
        captured = self.refresh({"exe": str(self.build / "saguaro-glm"), "backend": "hip",
                                 "vision": {"exe": str(self.vexe)}},
                                {"backend": "hip", "rocm": str(self.tmp / "rocm"), "archs": ["gfx906"],
                                 "llama": str(self.tmp / "llama")})
        self.assertEqual(len(captured), 1)                        # (the stale reader was compiled ...)
        self.assertEqual(captured[0]["backend"], "hip")
        self.assertEqual(captured[0]["rocm"], str(self.tmp / "rocm"))   #  ... with what its HIP build asks for

    def test_a_qfn_reader_gets_the_same(self):
        qfn = self.tmp / "build-vision-qfn" / "bin" / "vision-qfn"
        qfn.parent.mkdir(parents=True)
        qfn.write_text("reader-before")
        captured = self.refresh({"exe": str(self.build / "saguaro-qfn"), "backend": "hip",
                                 "vision": {"exe": str(qfn)}},
                                {"backend": "hip", "rocm": str(self.tmp / "rocm"), "archs": ["gfx906"],
                                 "llama": str(self.tmp / "llama")})
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["rocm"], str(self.tmp / "rocm"))

    def test_a_cuda_config_needs_no_rocm(self):
        captured = self.refresh({"exe": str(self.build / "saguaro-glm"), "backend": "cuda",
                                 "vision": {"exe": str(self.vexe)}},
                                {"backend": "cuda", "nvcc": "/usr/local/cuda/bin/nvcc", "archs": ["75"],
                                 "llama": str(self.tmp / "llama")})
        self.assertEqual(len(captured), 1)
        self.assertNotIn("rocm", captured[0])

    def test_a_reader_whose_stamp_misses_the_current_archs_is_compiled_again(self):
        """(L3: --update's currency rule is the start's one now - a stamp from this source but for other archs is
        stale, as vision_encoder_ready / qfn_vision_reader have always read it.)"""
        captured = self.refresh({"exe": str(self.build / "saguaro-glm"), "backend": "hip",
                                 "vision": {"exe": str(self.vexe)}},
                                {"backend": "hip", "rocm": str(self.tmp / "rocm"), "archs": ["gfx1030"],
                                 "llama": str(self.tmp / "llama")},
                                vmeta={"src": "new", "archs": ["gfx906"]})
        self.assertEqual(len(captured), 1)

    def test_a_qfn_reader_whose_stamp_names_another_backend_is_compiled_again(self):
        qfn = self.tmp / "build-vision-qfn" / "bin" / "vision-qfn"
        qfn.parent.mkdir(parents=True)
        qfn.write_text("reader-before")
        captured = self.refresh({"exe": str(self.build / "saguaro-qfn"), "backend": "hip",
                                 "vision": {"exe": str(qfn)}},
                                {"backend": "hip", "rocm": str(self.tmp / "rocm"), "archs": ["gfx906"],
                                 "llama": str(self.tmp / "llama")},
                                vmeta={"src": "new", "backend": "cuda", "archs": ["gfx906"]})
        self.assertEqual(len(captured), 1)

    def test_a_current_reader_is_left_alone(self):
        captured = self.refresh({"exe": str(self.build / "saguaro-glm"), "backend": "hip",
                                 "vision": {"exe": str(self.vexe)}},
                                {"backend": "hip", "rocm": str(self.tmp / "rocm"), "archs": ["gfx906"],
                                 "llama": str(self.tmp / "llama")},
                                vmeta={"src": "new", "archs": ["gfx906", "gfx1030"]})
        self.assertEqual(captured, [])


def head(root: Path) -> str:
    """What the checkout is at, by tag when it names one (v1.0.1), else the short sha."""
    r = subprocess.run(["git", "-C", str(root), "describe", "--tags", "--exact-match", "HEAD"],
                       capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else \
        subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                       capture_output=True, text=True).stdout.strip()


@unittest.skipUnless(HAVE_GIT, "git is not installed")
class TwoInstalls(unittest.TestCase):
    """The owner's rule (12-04): a second install side by side (/opt/llm/saguaro-beta) has its own configs, build
    dirs and state and never touches the production install's - and the other way round."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_each_update_touches_only_its_own_install(self):
        prod = FakeInstall(self.tmp / "prod", models=("glm",))
        beta = FakeInstall(self.tmp / "beta", models=("glm",))
        beta.exe["glm"].write_text("beta-engine-before")
        built = []
        self.assertEqual(prod.run_update(built), 0)
        prod_after = tree_snapshot(prod.root)
        self.assertEqual(built, ["maya"])
        built2 = []
        self.assertEqual(beta.run_update(built2), 0)
        self.assertEqual(built2, ["maya"])
        self.assertEqual(tree_snapshot(prod.root), prod_after)      # (the beta update left production exactly as
        self.assertEqual((beta.root / "VERSION").read_text().strip(), "1.0.1")   #  its own update had it)
        self.assertEqual((prod.root / "VERSION").read_text().strip(), "1.0.1")
        self.assertEqual(beta.exe["glm"].read_text(), "engine-maya-after")


@unittest.skipUnless(HAVE_GIT, "git is not installed")
class CheckoutRef(unittest.TestCase):
    """--ref goes with --setup too (the owner's rule, 12-04: a beta / development branch sets up exactly like a
    release): the checkout moves to the ref first, then the normal setup runs."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.inst = FakeInstall(self.tmp / "prod")

    def test_checkout_ref_moves_and_names_the_ref(self):
        with patch.object(SG, "ROOT", self.inst.root), patch.object(SG, "say"), patch.object(SG, "ok"):
            ref = SG.checkout_ref("v1.0.1")
        self.assertEqual(ref, "v1.0.1")
        self.assertEqual(head(self.inst.root), "v1.0.1")
        self.assertEqual((self.inst.root / "VERSION").read_text().strip(), "1.0.1")

    def test_the_default_ref_is_the_latest_release_tag(self):
        with patch.object(SG, "ROOT", self.inst.root), patch.object(SG, "say"), patch.object(SG, "ok"):
            self.assertEqual(SG.checkout_ref(None), "v1.0.1")

    def test_a_dirty_folder_is_refused(self):
        (self.inst.root / "VERSION").write_text("mine\n")
        with patch.object(SG, "ROOT", self.inst.root), patch.object(SG, "say"), \
                patch.object(SG, "fail", side_effect=SystemExit) as f:
            with self.assertRaises(SystemExit):
                SG.checkout_ref(None)
        self.assertIn("changed by hand", f.call_args.args[0])

    def work_and_clone(self):
        """A clone of a repo whose origin can move ahead of it: work/ is origin, clone/ the install."""
        work = self.tmp / "work"
        sh(self.tmp, "init", "work")
        (work / "VERSION").write_text("1.0.0\n")
        sh(work, "add", "VERSION")
        sh(work, "commit", "-m", "1.0.0")
        sh(self.tmp, "clone", str(work.resolve()), "clone")
        return work, self.tmp / "clone"

    def test_a_local_branch_moves_to_its_remote_tip(self):
        """(H2: the normal state of a host that tracks a branch - git fetch updates the remote-tracking ref, never
        the local branch, so a bare `git checkout <branch>` is a no-op: the run printed a version move and rebuilt
        engines from the old source, silently.  The branch moves to origin's tip now.)"""
        work, prod = self.work_and_clone()
        (work / "VERSION").write_text("1.0.1\n")
        sh(work, "commit", "-am", "1.0.1")                  # (origin moves ahead of the clone's local main)
        with patch.object(SG, "ROOT", prod), patch.object(SG, "say"), patch.object(SG, "ok"):
            ref = SG.checkout_ref("main")
        self.assertEqual(ref, "main")
        tip = subprocess.run(["git", "-C", str(work), "rev-parse", "HEAD"],
                             capture_output=True, text=True).stdout.strip()
        at = subprocess.run(["git", "-C", str(prod), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
        self.assertEqual(at, tip)                           # (HEAD ends at origin's tip, not where it sat)
        self.assertEqual((prod / "VERSION").read_text().strip(), "1.0.1")

    def test_a_local_branch_with_commits_of_its_own_is_refused_not_left_silently(self):
        """(H2's other half: the branch cannot fast-forward - local commits and origin's moved apart.  The old
        code left HEAD where it was with a success exit; now the run refuses, as the dashboard's Update does.)"""
        work, prod = self.work_and_clone()
        (work / "VERSION").write_text("1.0.1\n")
        sh(work, "commit", "-am", "1.0.1")
        (prod / "VERSION").write_text("mine\n")
        sh(prod, "commit", "-am", "mine")
        with patch.object(SG, "ROOT", prod), patch.object(SG, "say"), patch.object(SG, "ok"), \
                patch.object(SG, "fail", side_effect=SystemExit) as f:
            with self.assertRaises(SystemExit):
                SG.checkout_ref("main")
        self.assertIn("can't move straight", f.call_args.args[0])

    def test_a_branch_only_here_stays_where_it_is(self):
        """(A local branch origin does not know has nothing to move to: checked out as before, no refusal.)"""
        _, prod = self.work_and_clone()
        sh(prod, "checkout", "-q", "-b", "topic")
        with patch.object(SG, "ROOT", prod), patch.object(SG, "say"), patch.object(SG, "ok"):
            ref = SG.checkout_ref("topic")
        self.assertEqual(ref, "topic")
        self.assertEqual(head(prod), head(self.tmp / "work"))


@unittest.skipUnless(HAVE_GIT, "git is not installed")
class LatestReleaseTag(unittest.TestCase):
    """latest_release_tag compares by numbers, not text (L10): v1.10.0 is newer than v1.9.3 (text would pick
    v1.9.3, and a v1.9.10 would sort under v1.9.3), and a tag that is not a version is ignored."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        repo = self.tmp / "repo"
        repo.mkdir()
        sh(repo, "init")
        (repo / "VERSION").write_text("1.0.0\n")
        sh(repo, "add", "VERSION")
        sh(repo, "commit", "-m", "1.0.0")
        for t in ("v1.9.3", "v1.9.10", "v1.10.0", "v1.2.0", "not-a-version"):
            sh(repo, "tag", "-a", t, "-m", t)
        self.repo = repo

    def test_the_highest_version_wins_not_the_last_in_text(self):
        self.assertEqual(SG.latest_release_tag(self.repo), "v1.10.0")

    def test_a_repository_without_a_release_tag_has_none(self):
        (self.tmp / "bare").mkdir()
        sh(self.tmp / "bare", "init")
        (self.tmp / "bare" / "VERSION").write_text("1.0.0\n")
        sh(self.tmp / "bare", "add", "VERSION")
        sh(self.tmp / "bare", "commit", "-m", "1.0.0")
        self.assertIsNone(SG.latest_release_tag(self.tmp / "bare"))


class ServerStaleWarning(unittest.TestCase):
    """U1 step 2: the warning a supervised start prints (and the dashboard's About shows) is engine_stale_note's -
    the config's engine's build stamp against the folder's source - and serve/server.py wires it into the start and
    into /health."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.build = self.tmp / "build"
        self.build.mkdir()
        (self.tmp / "src").mkdir()
        (self.tmp / "src" / "engine.cpp").write_text("int main() {}\n")
        import setup as S
        self._root, self._sources = S.ROOT, S.ENGINE_SOURCES
        S.ROOT, S.ENGINE_SOURCES = self.tmp, ("src",)
        self.addCleanup(self._restore, S)
        self.S = S

    def _restore(self, S):
        S.ROOT, S.ENGINE_SOURCES = self._root, self._sources

    def note(self, stamp_src, cfg=None, backend="cuda"):
        if stamp_src is not None:
            (self.build / "MAYA-BUILD.json").write_text(json.dumps({"src": stamp_src}), encoding="utf-8")
        from serve import update as U
        return U.engine_stale_note(self.tmp, cfg if cfg is not None else {"exe": str(self.build / "saguaro-glm"),
                                                                          "backend": backend})

    def test_a_changed_source_says_the_command(self):
        note = self.note("0123456789abcdef")
        self.assertIsNotNone(note)
        self.assertIn("--update", note)
        self.assertIn("0123456789abcdef", note)

    def test_a_matching_stamp_says_nothing(self):
        self.assertIsNone(self.note(self.S.source_hash(self.S.ENGINE_SOURCES)))

    def test_no_stamp_nothing_to_compare(self):
        self.assertIsNone(self.note(None))

    def test_the_backend_picks_the_build_folder(self):
        (self.tmp / "build-hip").mkdir()
        (self.tmp / "build-hip" / "MAYA-BUILD.json").write_text(json.dumps({"src": "gone"}), encoding="utf-8")
        self.assertIsNotNone(self.note(None, backend="hip"))         # (HIP's stamp lives in build-hip/)

    def test_server_py_prints_it_under_a_supervisor_and_says_it_in_health(self):
        src = (ROOT / "serve" / "server.py").read_text(encoding="utf-8")
        self.assertIn("engine_stale_note", src)                      # (the one function the note comes from)
        self.assertIn("svc.engine_stale = engine_stale_note(ROOT, cfg)", src)
        self.assertIn("ENGINE STALE", src)                           # (the loud line, under a supervisor only)
        self.assertIn('"engine_stale": svc.engine_stale', src)       # (/health carries it to the dashboard)


if __name__ == "__main__":
    unittest.main()
