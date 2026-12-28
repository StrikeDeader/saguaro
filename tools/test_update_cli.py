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
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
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

    card = "75"          # the install's card 0, a T4

    def __init__(self, root: Path, models=("glm", "ds4"), ext=None):
        self.root = root
        # (.exe on a Windows install: do_update's select_build_backend derives the .exe names there, so a config
        #  naming an extension-less engine would not be one of this version's builds - and the rebuild skipped)
        self.ext = ext if ext is not None else (".exe" if SG.WIN else "")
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
        self.exe = {"glm": self.build / f"saguaro-glm{self.ext}", "ds4": self.build / f"saguaro-ds4{self.ext}"}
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

    def patches(self, built, fail=False, src="new", gen_cache=None):
        """saguaro.py's globals pointed at this install; cmake replaced (the build recorded, or failing).
        gen_cache: None - every folder's cached generator is patched to none (the default: a Ninja folder or no
        cache, so nothing migrates); "real" - the real cached_generator reads each folder's CMakeCache.txt (the test
        writes one, so the generator migration sees the folder's real generator); any other string - every folder is
        reported with that generator."""
        def fake_steps(conf, build_cmd, env, bat, nvcc=None, clean=None):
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
        out = [
            patch("setup.gpus", lambda: [{"index": 0, "arch": self.card}]),   # (not this machine's own cards)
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
            patch.object(SG, "venv_tool", side_effect=lambda n: "/venv/ninja" if n == "ninja" else None),
            patch.object(SG, "toolkit_root_defs", return_value=[]),
            patch.object(SG, "cuda_lib_dirs", return_value=[]),
            # (D-021: on Windows every target's compile names clang-cl; the path is only recorded in the
            #  configure line - the fake build never runs it.  Linux never asks.)
            patch.object(SG, "find_clang_cl", return_value=r"C:\Program Files\LLVM\bin\clang-cl.exe"),
            patch.object(SG, "cmake_steps", side_effect=fake_steps),
        ]
        if gen_cache is None:
            out.append(patch.object(SG, "cached_generator", return_value=None))
        elif gen_cache != "real":
            out.append(patch.object(SG, "cached_generator", return_value=gen_cache))
            #  ("real" leaves the real cached_generator: the test writes the folder's CMakeCache.txt)
        return out

    def run_update(self, built, **over):
        import contextlib
        with contextlib.ExitStack() as stack:
            for p in self.patches(built, **{k: v for k, v in over.items()
                                            if k in ("fail", "src", "gen_cache")}):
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

    def test_a_qwen_config_s_two_programs_are_updated_and_go_back_together(self):
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as t:
                inst = FakeInstall(Path(t) / "prod", models=())
                host, qfn = inst.build / f"saguaro-model{inst.ext}", inst.build / "qfn" / f"saguaro-qfn{inst.ext}"
                qfn.parent.mkdir()
                host.write_text("host-before")
                qfn.write_text("qfn-before")
                (inst.root / "saguaro-q.json").write_text(json.dumps(
                    {"exe": str(qfn), "family": "qfn", "gpu": [0], "model_name": "Q", "args": []}))
                inst.write_stamp({"src": "old", "archs": ["75"], "nvcc": str(inst.nvcc), "gpu_ids": [0],
                                  "llama": str(inst.root / "llama"), "targets": ["saguaro-model", "saguaro-qfn"]})
                for x in ("saguaro-qfn", "saguaro-model"):
                    (inst.build / f"{x}.stamp").write_text("{}")

                def steps(conf, build_cmd, env, bat, nvcc=None, clean=None):
                    self.assertIn("-DSAGUARO_QFN_HOST=ON", conf)
                    host.write_text("host-after")                # (a failed build can leave one new program)
                    if fail:
                        return "compiling"
                    qfn.parent.mkdir(exist_ok=True)
                    qfn.write_text("qfn-after")
                    return None

                with contextlib.ExitStack() as st:
                    for p in (*inst.patches([]), patch.object(SG, "MODEL_HOST_EXE", host), patch.object(SG, "cmake_steps", steps),
                              patch.object(SG, "plan_verdict", return_value=(None, "a fake engine")),
                              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
                        st.enter_context(p)
                    rc = SG.do_update(inst.args())
                end = "before" if fail else "after"
                self.assertEqual((rc, host.read_text(), qfn.read_text()), (int(fail), f"host-{end}", f"qfn-{end}"))
                self.assertEqual((inst.build / "saguaro-model.stamp").read_text() == "{}", fail)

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
        def compile_new(*a, **k):
            checked.append(str(new))
            new.parent.mkdir(parents=True, exist_ok=True)
            new.write_text("engine-qfn-after")                        # (the build writes the engine it names)
            return {}

        with patch.object(SG, "compile_engine", side_effect=compile_new), \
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

    def test_a_models_live_turbo_is_declared_in_its_config(self):
        """(PLAN-p6-turbo item 2: a model that ran Turbo from the sidecar beside its config - mortar's GLM Maya-L
        at drop 3 - has that level folded into the config by --update, so the model says for itself that Turbo
        is available and at what level (SPEC DET-6).  The sidecar is kept: it is still the page's own default.)"""
        inst = FakeInstall(self.tmp / "prod", models=("glm",))
        side = inst.root / "saguaro-glm.turbo.json"
        side.write_text(json.dumps({"drop": 3, "skip": "off"}), encoding="utf-8")
        rc, warns, oks = self.update_said(inst)
        self.assertEqual((rc, warns), (0, []))
        cfg = json.loads(inst.configs["glm"].read_text())
        self.assertEqual(cfg["settings"]["turbo"], {"available": True, "level": {"drop": 3, "skip": "off"}})
        self.assertTrue(any("Turbo is available" in x for x in oks), oks)
        self.assertEqual(json.loads(side.read_text()), {"drop": 3, "skip": "off"})   # (the sidecar is kept)
        before = inst.configs["glm"].read_text()
        rc, warns, oks = self.update_said(inst)                              # (and again: idempotent)
        self.assertEqual((rc, inst.configs["glm"].read_text()), (0, before))

    def test_a_model_with_no_live_turbo_is_left_alone(self):
        """(no sidecar, or one that says off: nothing says the config makes Turbo available - the button stays
        hidden and --update writes nothing.)"""
        for live in (None, {"drop": 0, "skip": "off"}):
            with self.subTest(live=live):
                inst = FakeInstall(self.tmp / f"prod-{live}", models=("glm",))
                if live is not None:
                    (inst.root / "saguaro-glm.turbo.json").write_text(json.dumps(live), encoding="utf-8")
                before = inst.configs["glm"].read_text()
                rc, warns, _ = self.update_said(inst)
                self.assertEqual((rc, inst.configs["glm"].read_text()), (0, before))

    def test_the_live_config_migration_drops_a_tuning_equal_key_and_reports(self):
        """(PLAN-p6-live-config-migrate item 1's do_update wiring - the branch review's N1: the migration's own
        module tests pin the rules, this pins --update's live branch, which no in-tree test exercised: a fake
        install whose config carries an env block.  The tuning-equal key drops (the engines inject the same
        values themselves), the config's old copy is kept as .bak-<date>-pre-live-config, the report says the
        drop and every kept key, and a second update has nothing to do.)"""
        inst = FakeInstall(self.tmp / "prod-live", models=("glm",))
        cfg = {"exe": str(inst.exe["glm"]), "gpu": [0], "model_name": "glm",
               "env": {"SAGUARO_MMQ_DIRECT": "1", "SAGUARO_NO_SUCH_SWITCH": "7"}}
        inst.configs["glm"].write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        original = inst.configs["glm"].read_text()
        import contextlib
        oks, says, warns = [], [], []
        # (the config's cards pinned - sm_75, the row MMQ_DIRECT=1 belongs to: a test never asks the real driver)
        card = patch.object(SG.migrate_live_config, "config_archs", return_value=frozenset({"sm_75"}))
        with contextlib.ExitStack() as stack:
            stack.enter_context(card)
            for p in inst.patches([]):
                stack.enter_context(p)
            stack.enter_context(patch.object(SG, "say", side_effect=lambda *a: says.append(" ".join(map(str, a)))))
            stack.enter_context(patch.object(SG, "ok", side_effect=oks.append))
            stack.enter_context(patch.object(SG, "warn", side_effect=warns.append))
            rc = SG.do_update(inst.args())
        self.assertEqual((rc, warns), (0, []))
        new = json.loads(inst.configs["glm"].read_text())
        self.assertNotIn("SAGUARO_MMQ_DIRECT", new["env"])               # (the sm_75 row's own value, dropped)
        self.assertEqual(new["env"], {"SAGUARO_NO_SUCH_SWITCH": "7"})    # (the unknown key stays)
        baks = sorted(inst.root.glob("saguaro-glm.json.bak-*-pre-live-config"))
        self.assertEqual(len(baks), 1, baks)
        self.assertEqual(baks[0].read_text(), original)                  # (the old copy, verbatim)
        self.assertTrue(any("the tuning table already gives SAGUARO_MMQ_DIRECT=1" in x for x in oks), oks)
        self.assertTrue(any("SAGUARO_NO_SUCH_SWITCH=7" in x for x in says), says)
        before = inst.configs["glm"].read_text()                         # (and again: idempotent)
        oks2, says2 = [], []
        with contextlib.ExitStack() as stack:
            for p in inst.patches([]):
                stack.enter_context(p)
            stack.enter_context(patch.object(SG, "say", side_effect=lambda *a: says2.append(" ".join(map(str, a)))))
            stack.enter_context(patch.object(SG, "ok", side_effect=oks2.append))
            stack.enter_context(patch.object(SG, "warn", side_effect=warns.append))
            rc = SG.do_update(inst.args())
        self.assertEqual((rc, inst.configs["glm"].read_text()), (0, before))
        self.assertEqual(sorted(inst.root.glob("saguaro-glm.json.bak-*-pre-live-config")), baks)

    def test_a_p40s_update_keeps_the_switch_only_the_t4_row_gives(self):
        """(GitHub #34: --update on 2x P40 removed SAGUARO_MMQ_DIRECT=1, which only the sm_75 row carries.)"""
        inst = FakeInstall(self.tmp / "prod-p40", models=("glm",))
        inst.card = "61"
        cfg = {"exe": str(inst.exe["glm"]), "gpu": [0], "model_name": "glm",
               "env": {"SAGUARO_MMQ_DIRECT": "1", "SAGUARO_DENSE_F32": "1"}}
        inst.configs["glm"].write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        rc, _, _ = self.update_said(inst)
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(inst.configs["glm"].read_text())["env"], {"SAGUARO_MMQ_DIRECT": "1"})

    def test_a_config_whose_only_env_keys_are_kept_is_still_reported(self):
        """(The rc2-upgrade-rehearsal's unknown-key and tail-skip cases: a config carrying only keys both
        migrations keep - an unknown switch and a tail skip the engines still read - used to go through --update
        in silence (the report lived inside the "the config was rewritten" branch), against both migrations'
        "kept AND reported" rule.  The keeps are reported whatever the config's fate: the line names every kept
        key and why it stays, the config is untouched (no rewrite, no .bak), and a second update reports the
        same and changes nothing.)"""
        inst = FakeInstall(self.tmp / "prod-keeps", models=("glm",))
        cfg = {"exe": str(inst.exe["glm"]), "gpu": [0], "model_name": "glm",
               "env": {"SAGUARO_NO_SUCH_SWITCH": "7", "SAGUARO_ROUTE_TAIL_SKIP": "1"}}
        inst.configs["glm"].write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        original = inst.configs["glm"].read_text()
        import contextlib
        says = []

        def run():
            with contextlib.ExitStack() as stack:
                for p in inst.patches([]):
                    stack.enter_context(p)
                stack.enter_context(
                    patch.object(SG, "say", side_effect=lambda *a: says.append(" ".join(map(str, a)))))
                stack.enter_context(patch.object(SG, "ok"))
                stack.enter_context(patch.object(SG, "warn"))
                return SG.do_update(inst.args())

        rc = run()
        self.assertEqual(rc, 0)
        self.assertEqual(inst.configs["glm"].read_text(), original)             # (kept: the config is untouched)
        self.assertEqual(sorted(inst.root.glob("saguaro-glm.json.bak-*")), [])  # (nothing rewritten: no .bak)
        line = ("2 env key(s) kept, reported: SAGUARO_NO_SUCH_SWITCH=7 (no home yet); "
                "SAGUARO_ROUTE_TAIL_SKIP=1 (no home yet)")
        self.assertTrue(any(line in x for x in says), says)
        says.clear()
        self.assertEqual(run(), 0)                                              # (and again: the same report)
        self.assertEqual(inst.configs["glm"].read_text(), original)
        self.assertTrue(any(line in x for x in says), says)

    def test_a_renamed_env_switch_moves_into_the_settings_block_and_reports(self):
        """(D-063 / GitHub #34's do_update wiring: a 1.3.13 P40 config carrying the plan's env block -
        SAGUARO_SPEC_PIPE=1, SAGUARO_P40_EXPERT=1, SAGUARO_SM61_DENSE_MMQ=1 and one dead name - has every
        renamed switch moved into the config's settings block at its schema type, the dead name dropped,
        the config's old copy kept beside it, one line per key, and a second update has nothing to do.
        The migration's own rules are pinned in tools/test_migrate_renamed_env.py.)"""
        inst = FakeInstall(self.tmp / "prod-renamed", models=("glm",))
        cfg = {"exe": str(inst.exe["glm"]), "gpu": [0, 1], "model_name": "glm",
               "env": {"SAGUARO_SPEC_PIPE": "1", "SAGUARO_P40_EXPERT": "1",
                       "SAGUARO_SM61_DENSE_MMQ": "1", "SAGUARO_ALLOWED_HOSTS": "10.0.0.0/8"}}
        inst.configs["glm"].write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        original = inst.configs["glm"].read_text()
        import contextlib
        oks, says, warns = [], [], []
        with contextlib.ExitStack() as stack:
            for p in inst.patches([]):
                stack.enter_context(p)
            stack.enter_context(patch.object(SG, "say", side_effect=lambda *a: says.append(" ".join(map(str, a)))))
            stack.enter_context(patch.object(SG, "ok", side_effect=oks.append))
            stack.enter_context(patch.object(SG, "warn", side_effect=warns.append))
            rc = SG.do_update(inst.args())
        self.assertEqual(rc, 0)
        new = json.loads(inst.configs["glm"].read_text())
        self.assertEqual(new["settings"], {"spec_pipe": True, "p40_expert": True, "sm61_dense_mmq": True})
        self.assertEqual(new["env"], {})
        baks = sorted(inst.root.glob("saguaro-glm.json.bak-*-pre-live-config"))
        self.assertEqual(len(baks), 1, baks)
        self.assertEqual(baks[0].read_text(), original)                  # (the old copy, verbatim)
        for line in ("saguaro-glm.json: SAGUARO_SPEC_PIPE=1 -> settings.spec_pipe = true",
                     "saguaro-glm.json: SAGUARO_P40_EXPERT=1 -> settings.p40_expert = true",
                     "saguaro-glm.json: SAGUARO_SM61_DENSE_MMQ=1 -> settings.sm61_dense_mmq = true"):
            self.assertTrue(any(line in x for x in oks), (line, oks))
        self.assertTrue(any("SAGUARO_ALLOWED_HOSTS=10.0.0.0/8 dropped (no 1.4 setting)" in x for x in warns), warns)
        before = inst.configs["glm"].read_text()                         # (and again: idempotent)
        oks2, says2, warns2 = [], [], []
        with contextlib.ExitStack() as stack:
            for p in inst.patches([]):
                stack.enter_context(p)
            stack.enter_context(patch.object(SG, "say", side_effect=lambda *a: says2.append(" ".join(map(str, a)))))
            stack.enter_context(patch.object(SG, "ok", side_effect=oks2.append))
            stack.enter_context(patch.object(SG, "warn", side_effect=warns2.append))
            rc = SG.do_update(inst.args())
        self.assertEqual((rc, inst.configs["glm"].read_text()), (0, before))
        self.assertFalse(any("-> settings." in x for x in oks2), oks2)     # (no move reported again)
        self.assertFalse(any("dropped (no 1.4 setting)" in x for x in warns2), warns2)
        self.assertEqual(sorted(inst.root.glob("saguaro-glm.json.bak-*-pre-live-config")), baks)

    def test_a_renamed_env_switch_moves_when_a_deleted_name_comes_first(self):
        """(D-063 / GitHub #34's do_update wiring on REVIEW-RESULT.md's F1 shape: a no-settings 1.3.x config
        whose env lists the dead name BEFORE the renamed switch - the reverse of the plan config's order,
        which used to abort --update with KeyError 'settings' (do_update calls the migration unguarded).
        The move still lands, the dead name still drops, the old copy is kept, one line per key, and a
        second update has nothing to do.)"""
        inst = FakeInstall(self.tmp / "prod-renamed-first", models=("glm",))
        cfg = {"exe": str(inst.exe["glm"]), "gpu": [0], "model_name": "glm",
               "env": {"SAGUARO_ALLOWED_HOSTS": "10.0.0.0/8", "SAGUARO_SPEC_PIPE": "1"}}
        inst.configs["glm"].write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        original = inst.configs["glm"].read_text()
        import contextlib
        oks, warns = [], []
        with contextlib.ExitStack() as stack:
            for p in inst.patches([]):
                stack.enter_context(p)
            stack.enter_context(patch.object(SG, "say"))
            stack.enter_context(patch.object(SG, "ok", side_effect=oks.append))
            stack.enter_context(patch.object(SG, "warn", side_effect=warns.append))
            rc = SG.do_update(inst.args())
        self.assertEqual(rc, 0)
        new = json.loads(inst.configs["glm"].read_text())
        self.assertEqual(new["settings"], {"spec_pipe": True})
        self.assertEqual(new["env"], {})
        baks = sorted(inst.root.glob("saguaro-glm.json.bak-*-pre-live-config"))
        self.assertEqual(len(baks), 1, baks)
        self.assertEqual(baks[0].read_text(), original)                  # (the old copy, verbatim)
        self.assertTrue(any("saguaro-glm.json: SAGUARO_SPEC_PIPE=1 -> settings.spec_pipe = true" in x
                            for x in oks), oks)
        self.assertTrue(any("SAGUARO_ALLOWED_HOSTS=10.0.0.0/8 dropped (no 1.4 setting)" in x for x in warns), warns)
        before = inst.configs["glm"].read_text()                         # (and again: idempotent)
        oks2, warns2 = [], []
        with contextlib.ExitStack() as stack:
            for p in inst.patches([]):
                stack.enter_context(p)
            stack.enter_context(patch.object(SG, "say"))
            stack.enter_context(patch.object(SG, "ok", side_effect=oks2.append))
            stack.enter_context(patch.object(SG, "warn", side_effect=warns2.append))
            rc = SG.do_update(inst.args())
        self.assertEqual((rc, inst.configs["glm"].read_text()), (0, before))
        self.assertFalse(any("-> settings." in x for x in oks2), oks2)
        self.assertFalse(any("dropped (no 1.4 setting)" in x for x in warns2), warns2)
        self.assertEqual(sorted(inst.root.glob("saguaro-glm.json.bak-*-pre-live-config")), baks)

    def test_a_refused_config_is_not_migrated_before_the_manager_fixes_it(self):
        """(PLAN-rc2-merge-review item 4's "a config that needs two of them at once": a config carrying BOTH the
        settings block this version refuses to start with (a connection key nothing reads there) AND a renamed env
        switch.  The refusal check runs before anything is built or changed - and before the env move - so the
        update stops with rc 1, names the refusal, and leaves the config exactly as it was: the renamed switch
        still in env, the settings block untouched, no .bak, no move reported.  A partial migration first would
        leave the config changed for a run that stops.)"""
        inst = FakeInstall(self.tmp / "prod-refused-and-renamed", models=("glm",))
        cfg = {"exe": str(inst.exe["glm"]), "gpu": [0], "model_name": "glm",
               "env": {"SAGUARO_SPEC_PIPE": "1"},
               "settings": {"host": "0.0.0.0"}}
        inst.configs["glm"].write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        original = inst.configs["glm"].read_text()
        import contextlib
        says, oks, warns = [], [], []
        with contextlib.ExitStack() as stack:
            for p in inst.patches([]):
                stack.enter_context(p)
            stack.enter_context(patch.object(SG, "say", side_effect=says.append))
            stack.enter_context(patch.object(SG, "ok", side_effect=oks.append))
            stack.enter_context(patch.object(SG, "warn", side_effect=warns.append))
            rc = SG.do_update(inst.args())
        self.assertEqual(rc, 1)
        self.assertEqual(inst.configs["glm"].read_text(), original)      # (untouched: no move, no rewrite)
        self.assertEqual(sorted(inst.root.glob("saguaro-glm.json.bak-*-pre-live-config")), [])
        self.assertFalse(any("-> settings." in x for x in oks), oks)
        self.assertTrue(any("does not start with it" in x and "host" in x for x in warns), warns)
        self.assertTrue(any("the update stopped, no engine was built" in x for x in says), says)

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
class UpdateMigratesAnotherGenerator(unittest.TestCase):
    """(update-ninja-migrate / BLD-1: --update on a 1.3.x install whose build folder was configured with another
    generator - Unix Makefiles, or Visual Studio on Windows.  CMake refuses a second generator in one folder, and the
    stock update used to stop naming the folder ("delete build-hip and run --setup again").  It migrates it now: the
    folder moves aside whole, is configured fresh with Ninja and every target that lived in it rebuilt, and the folder
    from before is deleted only after all of them built - put back when one did not, so the update's rollback keeps
    working, and a running server's engine keeps its file (the folder moves, it is never overwritten in place).  No
    GPU, no real compile: the build is replaced; the folder's CMakeCache.txt is the real one the migration reads
    (gen_cache="real"), so cached_generator and the migration see the folder's true generator.)"""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def migration_install(self, inst, generator, ext=""):
        """A HIP install whose build-hip/ cache names `generator` (a 1.3.x folder) and holds one engine."""
        hip = inst.root / "build-hip"
        hip.mkdir()
        (hip / "CMakeCache.txt").write_text(f"CMAKE_GENERATOR:INTERNAL={generator}\n")
        (self.tmp / "rocm").mkdir()
        hexe = hip / f"saguaro-glm{ext}"
        hexe.write_text("engine-glm-before")
        (hip / "MAYA-BUILD.json").write_text(json.dumps(
            {"src": "old", "archs": ["gfx906"], "rocm": str(self.tmp / "rocm"),
             "llama": str(inst.root / "llama"), "targets": ["maya"]}))
        inst.configs["glm"].write_text(json.dumps(
            {"exe": str(hexe), "backend": "hip", "gpu": [0], "model_name": "glm"}))
        return hip, hexe

    def run_migrate(self, inst, built, fail_build=False, win=False):
        """do_update over the install with the HIP build replaced by fake_compile_hip: it configures the (moved)
        build folder fresh with Ninja and writes the engine + stamp, or - fail_build - leaves a partial folder and
        fails.  file_in_use answers from an empty set (nothing runs), WIN pinned to `win`."""
        import contextlib
        warns, oks = [], []

        def fake_compile_hip(pc, llama, src, soft=False, target="maya", clean=False):
            if fail_build:
                SG.BUILD.mkdir(parents=True, exist_ok=True)         # (a partial configure, then the compiler dies)
                (SG.BUILD / "partial.o").write_text("stale")
                raise SystemExit(1)
            built.append(target)
            SG.BUILD.mkdir(parents=True, exist_ok=True)
            name = {"maya": "saguaro-glm", "maya-ds4": "saguaro-ds4",
                    "maya-mm3": "saguaro-mm3"}.get(target, target)
            (SG.BUILD / f"{name}{inst.ext}").write_text(f"engine-{target}-after")
            (SG.BUILD / "CMakeCache.txt").write_text("CMAKE_GENERATOR:INTERNAL=Ninja\n")   # (configured fresh)
            (SG.BUILD / "MAYA-BUILD.json").write_text(json.dumps(
                {"src": src, "backend": "hip", "archs": pc["archs"], "rocm": pc["rocm"],
                 "llama": str(llama), "targets": [target]}))

        with contextlib.ExitStack() as stack:
            for p in inst.patches(built, gen_cache="real"):
                stack.enter_context(p)
            stack.enter_context(patch.object(SG, "WIN", win))
            stack.enter_context(patch.object(SG, "file_in_use", side_effect=lambda q: False))
            stack.enter_context(patch.object(SG, "hip_clang",
                                             return_value=str(self.tmp / "rocm" / "bin" / "hipcc")))
            stack.enter_context(patch.object(SG, "compile_engine_hip", side_effect=fake_compile_hip))
            stack.enter_context(patch.object(SG, "say"))
            stack.enter_context(patch.object(SG, "ok", side_effect=oks.append))
            stack.enter_context(patch.object(SG, "warn", side_effect=warns.append))
            rc = SG.do_update(inst.args())
        return rc, warns, oks

    def test_a_makefiles_configured_folder_is_migrated_to_ninja(self):
        inst = FakeInstall(self.tmp / "prod", models=("glm",))
        hip, hexe = self.migration_install(inst, "Unix Makefiles")
        built = []
        rc, warns, oks = self.run_migrate(inst, built)
        self.assertEqual(rc, 0)
        self.assertEqual(built, ["maya"])                           # (the one target that lived in it ...
        self.assertFalse((self.tmp / "prod" / "build-hip.stamp-prev").exists())   # (... rebuilt: the folder from
        self.assertEqual(hexe.read_text(), "engine-maya-after")      #  before is deleted and the engine is new)
        self.assertIn("Ninja", (hip / "CMakeCache.txt").read_text())  # (configured fresh with Ninja ...)
        self.assertNotIn("Unix Makefiles", (hip / "CMakeCache.txt").read_text())   #  ... not the old generator)
        self.assertEqual(json.loads((hip / "MAYA-BUILD.json").read_text())["src"], "new")
        self.assertFalse((hip / "update-prev-backup").exists())      # (no backup left behind)

    def setup_after_a_card_change(self, backend, old, pc, **flags):
        """--setup's build step over a Makefiles folder built for another card: every compile's arguments."""
        root = self.tmp / f"setup-{backend}-{bool(old)}"
        build = root / "build"
        build.mkdir(parents=True)
        (build / "CMakeCache.txt").write_text("CMAKE_GENERATOR:INTERNAL=Unix Makefiles\n")
        if old:
            (build / "MAYA-BUILD.json").write_text(json.dumps(old))
        got = []

        def compiled(*args, **kw):
            build.mkdir(exist_ok=True)
            got.append((args, kw))
        a = SimpleNamespace(**{"rebuild": False, "nvcc": None, "host_compiler": None, "isa_floor": None, **flags})
        with patch.object(SG, "BUILD", build), patch.object(SG, "STAMP", build / "MAYA-BUILD.json"), \
                patch.object(SG, "exe_for_target", side_effect=lambda t: build / t), patch.object(SG, "say"), \
                patch.object(SG, "step"), patch.object(SG.S, "source_hash", return_value="new"), \
                patch.object(SG, "toolchain_for", side_effect=lambda archs, n, h: (n or pc.get("nvcc"), h)), \
                patch.object(SG, "compile_engine_hip", side_effect=compiled), \
                patch.object(SG, "compile_engine", side_effect=compiled):
            SG.build_step(a, {"backend": backend, **pc}, self.tmp / "llama", target=SG.QFN_TARGET)
        return got

    def test_a_setup_after_a_card_change_builds_for_the_new_amd_card(self):
        old = {"backend": "hip", "src": "old", "archs": ["gfx1100"], "rocm": "/old/rocm", "targets": ["maya"]}
        pc = {"archs": ["gfx1201"], "rocm": "/opt/rocm", "gpus": [{"index": 1}]}
        for record, targets in ((old, ["maya", SG.QFN_TARGET]), ({}, [SG.QFN_TARGET])):
            got = self.setup_after_a_card_change("hip", record, pc)
            self.assertEqual([kw["target"] for _, kw in got], targets)      # (every engine of the folder)
            for (built, *_), _kw in got:
                self.assertEqual((built["archs"], built["rocm"], built["gpus"]),
                                 (["gfx1201"], "/opt/rocm", [{"index": 1}]))

    def test_a_setup_after_a_card_change_builds_for_the_new_nvidia_card_and_its_flags_count(self):
        for n in ("old-nvcc", "new-nvcc", "given-nvcc"):
            (self.tmp / n).touch()
        old = {"src": "old", "archs": ["61"], "nvcc": str(self.tmp / "old-nvcc"), "host_compiler": "g++-11",
               "gpu_ids": [0], "targets": [SG.QFN_TARGET]}
        pc = {"archs": ["120"], "nvcc": str(self.tmp / "new-nvcc"), "gpus": [{"index": 2}]}
        for record in (old, {}):
            (args, kw), = self.setup_after_a_card_change("cuda", record, dict(pc))
            self.assertEqual(args[:4], (["120"], [2], str(self.tmp / "new-nvcc"), None))
            self.assertNotIn("isa_floor", kw)
        shutil.rmtree(self.tmp / "setup-cuda-True")
        (args, kw), = self.setup_after_a_card_change("cuda", old, dict(pc), nvcc=str(self.tmp / "given-nvcc"),
                                                     host_compiler="g++-13", isa_floor="avx")
        self.assertEqual((args[2], args[3], kw["isa_floor"]), (str(self.tmp / "given-nvcc"), "g++-13", "avx"))

    def test_a_failed_migration_puts_the_folder_back(self):
        inst = FakeInstall(self.tmp / "prod", models=("glm",))
        hip, hexe = self.migration_install(inst, "Unix Makefiles")
        built = []
        rc, warns, oks = self.run_migrate(inst, built, fail_build=True)
        self.assertEqual(rc, 1)                                      # (non-zero: the update did not happen)
        self.assertEqual(built, [])
        self.assertEqual(hexe.read_text(), "engine-glm-before")      # (the folder from before is back - engine ...)
        self.assertEqual(json.loads((hip / "MAYA-BUILD.json").read_text())["src"], "old")   #  ... and stamp ...
        self.assertIn("Unix Makefiles", (hip / "CMakeCache.txt").read_text())               #  ... and cache)
        self.assertFalse((hip / "partial.o").exists())               # (the partial fresh folder is gone)
        self.assertFalse((self.tmp / "prod" / "build-hip.stamp-prev").exists())   # (moved back, not left aside)
        self.assertFalse((hip / "update-prev-backup").exists())

    def test_a_visual_studio_configured_folder_is_migrated_too(self):
        inst = FakeInstall(self.tmp / "prod", models=("glm",))
        hip, hexe = self.migration_install(inst, "Visual Studio 17 2022")
        built = []
        rc, warns, oks = self.run_migrate(inst, built)
        self.assertEqual(rc, 0)
        self.assertEqual(built, ["maya"])
        self.assertIn("Ninja", (hip / "CMakeCache.txt").read_text())
        self.assertNotIn("Visual Studio", (hip / "CMakeCache.txt").read_text())
        self.assertFalse((self.tmp / "prod" / "build-hip.stamp-prev").exists())

    def test_a_windows_install_with_a_visual_studio_folder_is_migrated(self):
        inst = FakeInstall(self.tmp / "prod", models=("glm",), ext=".exe")
        hip, hexe = self.migration_install(inst, "Visual Studio 17 2022", ext=".exe")
        built = []
        rc, warns, oks = self.run_migrate(inst, built, win=True)
        self.assertEqual(rc, 0)
        self.assertEqual(built, ["maya"])
        self.assertEqual(hexe.read_text(), "engine-maya-after")
        self.assertIn("Ninja", (hip / "CMakeCache.txt").read_text())
        self.assertFalse((self.tmp / "prod" / "build-hip.stamp-prev").exists())

    def test_ninja_defs_refuses_a_folder_it_will_not_rebuild(self):
        """(update-ninja-migrate step 2: ninja_defs keeps refusing a folder configured with another generator - the
        paths that DO rebuild it (--update, --setup) migrate it first - and a Ninja folder, or none, takes the line.)"""
        folder = self.tmp / "build-hip"
        folder.mkdir()
        (folder / "CMakeCache.txt").write_text("CMAKE_GENERATOR:INTERNAL=Unix Makefiles\n")
        with patch.object(SG, "venv_tool", side_effect=lambda n: "/venv/ninja" if n == "ninja" else None):
            with self.assertRaises(SystemExit):
                SG.ninja_defs(folder)
        (folder / "CMakeCache.txt").write_text("CMAKE_GENERATOR:INTERNAL=Ninja\n")
        with patch.object(SG, "venv_tool", side_effect=lambda n: "/venv/ninja" if n == "ninja" else None):
            defs = SG.ninja_defs(folder)
        self.assertEqual(defs[:2], ["-G", "Ninja"])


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
    until the supervisor restarts it.  Mocked: WIN on, the in-use probe and find_clang_cl - Linux cannot lock a
    file the way Windows locks a running .exe, and D-021 (every Windows target's C++ compiled by clang-cl) has no
    LLVM to find in a simulated Windows install; every file move, copy and rename is the real one.  The busy set
    names what a process holds: the engine's file under its own name AND under the aside it was moved to.)"""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    @staticmethod
    def aside_of(p: Path) -> Path:
        return p.with_name(p.name + ".update-running")

    def run_win(self, inst, busy, built, win=True, **over):
        """do_update with WIN pinned to `win` (always patched: the tools suite also runs on a Windows runner, where
        the off case must still mean Linux semantics), the probe answering from `busy`, and find_clang_cl a
        stand-in (D-021: every Windows target's compile names clang-cl; the path is only recorded in the
        configure line - the fake build never runs it)."""
        import contextlib
        warns, oks = [], []
        with contextlib.ExitStack() as stack:
            for pth in inst.patches(built, **{k: v for k, v in over.items() if k in ("fail", "src")}):
                stack.enter_context(pth)
            stack.enter_context(patch.object(SG, "WIN", win))
            stack.enter_context(patch.object(SG, "find_clang_cl",
                                             return_value=r"C:\Program Files\LLVM\bin\clang-cl.exe"))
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

    def test_a_stale_reader_without_its_llama_source_is_not_silent(self):
        # step 3: a stale reader whose llama.cpp source is gone cannot be built - refresh_vision says so (False),
        # so --update names the config instead of leaving the next start to build it
        import contextlib
        fakeS = SimpleNamespace(source_hash=lambda *_: "new")
        with contextlib.ExitStack() as stack:
            for p in (patch.object(SG, "ROOT", self.tmp), patch.object(SG, "BUILD", self.build),
                      patch.object(SG, "STAMP", self.build / "MAYA-BUILD.json"),
                      patch.object(SG, "VBUILD", self.tmp / "build-vision"),
                      patch.object(SG, "VSTAMP", self.tmp / "build-vision" / "MAYA-BUILD.json"),
                      patch.object(SG, "QFN_VBUILD", self.tmp / "build-vision-qfn"),
                      patch.object(SG, "QFN_VSTAMP", self.tmp / "build-vision-qfn" / "MAYA-BUILD.json"),
                      patch.object(SG, "S", fakeS), patch.object(SG, "say"), patch.object(SG, "warn")):
                stack.enter_context(p)
            compile_vision = stack.enter_context(patch.object(SG, "compile_vision"))
            self.build.joinpath("MAYA-BUILD.json").write_text(json.dumps(
                {"backend": "cuda", "nvcc": "/usr/local/cuda/bin/nvcc", "archs": ["75"],
                 "llama": str(self.tmp / "missing-llama")}), encoding="utf-8")
            self.assertFalse(SG.refresh_vision({"exe": str(self.build / "saguaro-glm"), "backend": "cuda",
                                                "vision": {"exe": str(self.vexe)}}))
            compile_vision.assert_not_called()
        # a reader that was never built here is still left alone (the setup builds those)
        self.vexe.unlink()
        self.assertTrue(SG.refresh_vision({"exe": str(self.build / "saguaro-glm"), "backend": "cuda",
                                           "vision": {"exe": str(self.vexe)}}))

    def test_a_glimmer_vision_exe_whose_stamp_is_stale_is_compiled_again(self):
        """(gl-pictures-141: a Glimmer config names its reader as top-level "vision_exe" + "mmproj", not a
        "vision" dict - --update's refresh_vision used to see no reader there at all, so a source or arch
        change left vision-glimmer stale for ever.  The stale stamp is compiled again, with the HIP roots
        a HIP build asks for.)"""
        import contextlib
        from types import SimpleNamespace as NS
        vexe = self.tmp / "build-vision-glimmer" / "bin" / "vision-glimmer"
        vexe.parent.mkdir(parents=True)
        vexe.write_text("reader-before")
        vstamp = self.tmp / "build-vision-glimmer" / "MAYA-BUILD.json"
        vstamp.write_text(json.dumps({"src": "old", "archs": ["gfx906"], "backend": "hip"}),
                          encoding="utf-8")
        captured = []
        with contextlib.ExitStack() as stack:
            for p in (patch.object(SG, "ROOT", self.tmp), patch.object(SG, "BUILD", self.build),
                      patch.object(SG, "STAMP", self.build / "MAYA-BUILD.json"),
                      patch.object(SG, "GLIMMER_VBUILD", self.tmp / "build-vision-glimmer"),
                      patch.object(SG, "GLIMMER_VSTAMP", vstamp),
                      patch.object(SG, "S", NS(source_hash=lambda *_: "new")),
                      patch.object(SG, "compile_vision_glimmer",
                                   side_effect=lambda pc, meta_, llama, src: captured.append(pc) or True),
                      patch.object(SG, "say"), patch.object(SG, "warn")):
                stack.enter_context(p)
            self.build.joinpath("MAYA-BUILD.json").write_text(json.dumps(
                {"backend": "hip", "rocm": str(self.tmp / "rocm"), "archs": ["gfx1030"],
                 "llama": str(self.tmp / "llama")}), encoding="utf-8")
            self.assertTrue(SG.refresh_vision(
                {"exe": str(self.build / "saguaro-model"), "backend": "hip",
                 "mmproj": str(self.tmp / "mm.gguf"), "vision_exe": str(vexe)}))
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["rocm"], str(self.tmp / "rocm"))


class VisionReaderFolderMigrates(unittest.TestCase):
    """update-ninja-migrate 1: the readers' build folders are not the engine's - --setup's and --update's engine
    migration never touches them - so a folder configured with another generator stopped the reader's compile at
    ninja_defs' refusal, whose text said --update or --setup "migrates" the folder: neither did.  compile_vision
    and compile_vision_qfn now move such a folder aside themselves and build it fresh with Ninja - the folder from
    before goes once the build works, back when it does not."""

    def compile_qfn(self, generator, build_ok):
        """compile_vision_qfn over a build folder named `generator`, cmake_steps faked: the (moved) folder is
        configured fresh with Ninja when build_ok, else the build stops."""
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        vbuild = root / "build-vision-qfn"
        vbuild.mkdir()
        (vbuild / "CMakeCache.txt").write_text(f"CMAKE_GENERATOR:INTERNAL={generator}\n")
        (vbuild / "old.o").write_text("stale")
        said = []

        def fake_steps(conf, build, env, bat_name, **kw):
            vbuild.mkdir(exist_ok=True)
            if build_ok:
                (vbuild / "CMakeCache.txt").write_text("CMAKE_GENERATOR:INTERNAL=Ninja\n")
                return None
            return "the compiler died"

        with patch.object(SG, "QFN_VBUILD", vbuild), patch.object(SG, "QFN_VSTAMP", root / "stamp.json"), \
                patch.object(SG, "pick_cmake", return_value="/usr/bin/cmake"), \
                patch.object(SG, "venv_tool", return_value="/usr/bin/ninja"), \
                patch.object(SG, "mem_gb", return_value=(64.0, 64.0)), \
                patch.object(SG, "cmake_steps", side_effect=fake_steps), \
                patch.object(SG, "say", side_effect=lambda m="": said.append(m)):
            SG.compile_vision_qfn({"backend": "cuda", "archs": ["86"], "nvcc": "/usr/bin/nvcc"},
                                  {}, root / "llama", "src")
        return vbuild, root, said

    def compile_glm(self, generator, build_ok):
        """compile_vision over a build folder named `generator`, the same fakes."""
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        vbuild = root / "build-vision"
        vbuild.mkdir()
        (vbuild / "CMakeCache.txt").write_text(f"CMAKE_GENERATOR:INTERNAL={generator}\n")
        (vbuild / "old.o").write_text("stale")

        def fake_steps(conf, build, env, bat_name, **kw):
            vbuild.mkdir(exist_ok=True)
            if build_ok:
                (vbuild / "CMakeCache.txt").write_text("CMAKE_GENERATOR:INTERNAL=Ninja\n")
                return None
            return "the compiler died"

        with patch.object(SG, "VBUILD", vbuild), patch.object(SG, "VEXE", vbuild / "bin" / "vision-glm"), \
                patch.object(SG, "VSTAMP", root / "stamp.json"), \
                patch.object(SG, "pick_cmake", return_value="/usr/bin/cmake"), \
                patch.object(SG, "venv_tool", return_value="/usr/bin/ninja"), \
                patch.object(SG, "mem_gb", return_value=(64.0, 64.0)), \
                patch.object(SG, "run"), patch.object(SG, "cmake_steps", side_effect=fake_steps), \
                patch.object(SG, "say"):
            SG.compile_vision({"backend": "cuda", "archs": ["86"], "nvcc": "/usr/bin/nvcc"},
                              {}, root / "llama", "src")
        return vbuild, root

    def test_a_makefiles_folder_is_moved_aside_and_built_fresh(self):
        vbuild, root, said = self.compile_qfn("Unix Makefiles", build_ok=True)
        self.assertTrue(any("Unix Makefiles" in s for s in said), said)   # (the line names what happened)
        self.assertEqual((vbuild / "CMakeCache.txt").read_text(), "CMAKE_GENERATOR:INTERNAL=Ninja\n")
        self.assertFalse((root / "build-vision-qfn.prev").exists())       # (the folder from before went with it)

    def test_a_ninja_folder_is_left_alone(self):
        vbuild, root, said = self.compile_qfn("Ninja", build_ok=True)
        self.assertFalse(any("moving it aside" in s for s in said), said)
        self.assertEqual((vbuild / "CMakeCache.txt").read_text(), "CMAKE_GENERATOR:INTERNAL=Ninja\n")
        self.assertFalse((root / "build-vision-qfn.prev").exists())

    def test_a_failed_build_puts_the_folder_back(self):
        vbuild, root, said = self.compile_qfn("Unix Makefiles", build_ok=False)
        self.assertFalse((root / "build-vision-qfn.prev").exists())       # (the folder from before is back ...)
        self.assertEqual((vbuild / "CMakeCache.txt").read_text(),
                         "CMAKE_GENERATOR:INTERNAL=Unix Makefiles\n")     # (... as it was, not the fresh one)
        self.assertEqual((vbuild / "old.o").read_text(), "stale")

    def test_the_glm_reader_migrates_the_same_way(self):
        vbuild, root = self.compile_glm("Visual Studio 17 2022", build_ok=True)
        self.assertEqual((vbuild / "CMakeCache.txt").read_text(), "CMAKE_GENERATOR:INTERNAL=Ninja\n")
        self.assertFalse((root / "build-vision.prev").exists())

    def compile_glimmer(self, generator, build_ok):
        """compile_vision_glimmer over a build folder named `generator`, cmake_steps faked: the (moved)
        folder is configured fresh with Ninja when build_ok, else the build stops."""
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        vbuild = root / "build-vision-glimmer"
        vbuild.mkdir()
        (vbuild / "CMakeCache.txt").write_text(f"CMAKE_GENERATOR:INTERNAL={generator}\n")
        (vbuild / "old.o").write_text("stale")

        def fake_steps(conf, build, env, bat_name, **kw):
            vbuild.mkdir(exist_ok=True)
            if build_ok:
                (vbuild / "CMakeCache.txt").write_text("CMAKE_GENERATOR:INTERNAL=Ninja\n")
                return None
            return "the compiler died"

        with patch.object(SG, "GLIMMER_VBUILD", vbuild), \
                patch.object(SG, "GLIMMER_VSTAMP", root / "stamp.json"), \
                patch.object(SG, "pick_cmake", return_value="/usr/bin/cmake"), \
                patch.object(SG, "venv_tool", return_value="/usr/bin/ninja"), \
                patch.object(SG, "mem_gb", return_value=(64.0, 64.0)), \
                patch.object(SG, "cmake_steps", side_effect=fake_steps), \
                patch.object(SG, "say"):
            SG.compile_vision_glimmer({"backend": "cuda", "archs": ["86"], "nvcc": "/usr/bin/nvcc"},
                                      {}, root / "llama", "src")
        return vbuild, root

    def test_the_glimmer_reader_migrates_the_same_way(self):
        # (gl-pictures-141: compile_vision_glimmer is the third reader's build - a folder configured
        #  with another generator must move aside and build fresh, as the other two do, or every
        #  --setup --rebuild on such a folder fails and Glimmer stays text-only.)
        vbuild, root = self.compile_glimmer("Unix Makefiles", build_ok=True)
        self.assertEqual((vbuild / "CMakeCache.txt").read_text(), "CMAKE_GENERATOR:INTERNAL=Ninja\n")
        self.assertFalse((root / "build-vision-glimmer.prev").exists())

    def test_a_failed_glimmer_build_puts_the_folder_back(self):
        vbuild, root = self.compile_glimmer("Unix Makefiles", build_ok=False)
        self.assertFalse((root / "build-vision-glimmer.prev").exists())
        self.assertEqual((vbuild / "CMakeCache.txt").read_text(),
                         "CMAKE_GENERATOR:INTERNAL=Unix Makefiles\n")
        self.assertEqual((vbuild / "old.o").read_text(), "stale")

    def test_a_fail_between_the_move_and_the_ending_puts_the_folder_back(self):
        """NIT-1 (ref/review-nits-setup.md): a fail() SystemExit between the move and the ending - ninja_defs'
        "Ninja is needed", the Windows HIP hip_toolchain path - used to strand the folder from before in .prev
        with the original path empty and nothing putting it back; the guard migrate_build_folder already has
        around the engine's migration puts it back here too."""
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        vbuild = root / "build-vision-qfn"
        vbuild.mkdir()
        (vbuild / "CMakeCache.txt").write_text("CMAKE_GENERATOR:INTERNAL=Unix Makefiles\n")
        (vbuild / "old.o").write_text("stale")
        with patch.object(SG, "QFN_VBUILD", vbuild), patch.object(SG, "QFN_VSTAMP", root / "stamp.json"), \
                patch.object(SG, "pick_cmake", return_value="/usr/bin/cmake"), \
                patch.object(SG, "venv_tool", return_value="/usr/bin/ninja"), \
                patch.object(SG, "mem_gb", return_value=(64.0, 64.0)), \
                patch.object(SG, "ninja_defs", side_effect=SystemExit("Ninja is needed")), \
                patch.object(SG, "say"):
            with self.assertRaises(SystemExit):
                SG.compile_vision_qfn({"backend": "cuda", "archs": ["86"], "nvcc": "/usr/bin/nvcc"},
                                      {}, root / "llama", "src")
        self.assertFalse((root / "build-vision-qfn.prev").exists())       # (the folder from before is back ...)
        self.assertEqual((vbuild / "CMakeCache.txt").read_text(),
                         "CMAKE_GENERATOR:INTERNAL=Unix Makefiles\n")     # (... as it was, not the fresh one)
        self.assertEqual((vbuild / "old.o").read_text(), "stale")

    def test_a_fail_between_the_move_and_the_ending_puts_the_glm_folder_back(self):
        """NIT-1's guard on the vision-glm reader too (compile_vision): the same fail() SystemExit between the
        move and the ending puts the folder from before back rather than stranding it in .prev."""
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        vbuild = root / "build-vision"
        vbuild.mkdir()
        (vbuild / "CMakeCache.txt").write_text("CMAKE_GENERATOR:INTERNAL=Visual Studio 17 2022\n")
        (vbuild / "old.o").write_text("stale")
        with patch.object(SG, "VBUILD", vbuild), patch.object(SG, "VEXE", vbuild / "bin" / "vision-glm"), \
                patch.object(SG, "VSTAMP", root / "stamp.json"), \
                patch.object(SG, "pick_cmake", return_value="/usr/bin/cmake"), \
                patch.object(SG, "venv_tool", return_value="/usr/bin/ninja"), \
                patch.object(SG, "mem_gb", return_value=(64.0, 64.0)), \
                patch.object(SG, "run"), \
                patch.object(SG, "ninja_defs", side_effect=SystemExit("Ninja is needed")), \
                patch.object(SG, "say"):
            with self.assertRaises(SystemExit):
                SG.compile_vision({"backend": "cuda", "archs": ["86"], "nvcc": "/usr/bin/nvcc"},
                                  {}, root / "llama", "src")
        self.assertFalse((root / "build-vision.prev").exists())       # (the folder from before is back ...)
        self.assertEqual((vbuild / "CMakeCache.txt").read_text(),
                         "CMAKE_GENERATOR:INTERNAL=Visual Studio 17 2022\n")
        self.assertEqual((vbuild / "old.o").read_text(), "stale")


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
class UpdateAsidesStaleShadows(unittest.TestCase):
    """update-stale-shadow (12-22 mangonel production 1.3.13 -> 1.4.0-rc1): an UNTRACKED include/strata/ - a
    hand-made install's copy, Nov 18 - sat at the top of the tree through the update, and the QFN build's include
    path (engines/qfn/../../include) resolved the stale core/pinned.hpp ahead of the tracked
    engines/qfn/include/strata/core/pinned.hpp: 83 errors in pinned.cu, the update dead.  git walks over an
    untracked leftover (the checkout never touches one, the dirty check never sees it); the compiler does not
    know it is a leftover.  The checkout's git half now moves the leftovers that sit on a build include / source
    path - or that would shadow a tracked path through one - into .update-aside-<date>/ at the install's root:
    kept, never deleted, one line per move naming what moved; a --check run lists them, moves nothing."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.root = self.tmp / "prod"
        self.root.mkdir()
        sh(self.root, "init")
        # (the tracked layout the builds resolve through: the top's include/, the engine's own include/, the
        #  runtime's include roots - as in the real tree)
        (self.root / "include" / "maya" / "hip_compat").mkdir(parents=True)
        (self.root / "include" / "maya" / "hip_compat" / "cuda_runtime.h").write_text("// tracked top header\n")
        (self.root / "engines" / "qfn" / "include" / "strata" / "core").mkdir(parents=True)
        (self.root / "engines" / "qfn" / "include" / "strata" / "core" / "pinned.hpp").write_text(
            "// tracked engine header\n")
        (self.root / "runtime" / "mem" / "include" / "saguaro" / "mem").mkdir(parents=True)
        (self.root / "runtime" / "mem" / "include" / "saguaro" / "mem" / "ledger.hpp").write_text(
            "// tracked runtime header\n")
        (self.root / "VERSION").write_text("1.0.0\n")
        sh(self.root, "add", "-A")
        sh(self.root, "commit", "-m", "1.0.0")
        sh(self.root, "tag", "-a", "v1.0.0", "-m", "v1.0.0")
        (self.root / "VERSION").write_text("1.0.1\n")
        sh(self.root, "commit", "-am", "1.0.1")
        sh(self.root, "tag", "-a", "v1.0.1", "-m", "v1.0.1")
        sh(self.root, "checkout", "-q", "v1.0.0")              # (the install sits at the older release)
        self.lines: list = []

    def leftovers(self):
        """The 12-22 shape and its neighbours: the untracked include/strata/ over the tracked engine header, a
        stray file inside a tracked folder, a shadow under a runtime include root, and untracked files off
        every build path that must stay."""
        (self.root / "include" / "strata" / "core").mkdir(parents=True)
        (self.root / "include" / "strata" / "core" / "pinned.hpp").write_text("// STALE copy\n")
        (self.root / "include" / "strata" / "core" / "pad_map.hpp").write_text("// STALE copy 2\n")
        (self.root / "engines" / "qfn" / "include" / "strata" / "core" / "stale.hpp").write_text("// stray\n")
        (self.root / "runtime" / "mem" / "include" / "strata" / "core").mkdir(parents=True)
        (self.root / "runtime" / "mem" / "include" / "strata" / "core" / "pinned.hpp").write_text("// shadow\n")
        (self.root / "notes.txt").write_text("off every build path\n")
        (self.root / "tuning").mkdir()
        (self.root / "tuning" / "notes.txt").write_text("off every build path too\n")

    def checkout(self, dry=False):
        with patch.object(SG, "ROOT", self.root), patch.object(SG, "say", lambda m="": self.lines.append(m)), \
                patch.object(SG, "ok"), patch.object(SG, "warn"):
            return SG.checkout_ref("v1.0.1", dry=dry)

    def aside(self):
        return self.root / f".update-aside-{time.strftime('%Y-%m-%d')}"

    def test_the_stale_folder_moves_aside_whole_and_kept(self):
        """(The 12-22 shape: the whole untracked leftover folder goes as one move - contents kept at their own
        relative path under .update-aside-<date>/, never deleted - and the tracked tree is untouched.)"""
        self.leftovers()
        self.assertEqual(self.checkout(), "v1.0.1")
        self.assertEqual(head(self.root), "v1.0.1")
        self.assertFalse((self.root / "include" / "strata").exists(), "the stale folder left the tree")
        self.assertEqual((self.aside() / "include" / "strata" / "core" / "pinned.hpp").read_text(),
                         "// STALE copy\n")                      # (kept, byte for byte)
        self.assertEqual((self.aside() / "include" / "strata" / "core" / "pad_map.hpp").read_text(),
                         "// STALE copy 2\n")
        self.assertEqual((self.root / "include" / "maya" / "hip_compat" / "cuda_runtime.h").read_text(),
                         "// tracked top header\n")              # (the tracked tree is untouched)
        self.assertEqual((self.root / "engines" / "qfn" / "include" / "strata" / "core" / "pinned.hpp").read_text(),
                         "// tracked engine header\n")
        moved = [ln for ln in self.lines if ln.strip().startswith("moved ")]
        self.assertEqual(len(moved), 3, "one line per moved item")   # (the folder, the stray file, the shadow)
        self.assertTrue(any("include/strata" in ln for ln in moved), "the line names what moved")

    def test_a_stray_file_inside_a_tracked_folder_moves_alone(self):
        """(A leftover file in a folder that holds tracked files moves by itself - the folder stays, the tracked
        files with it.)"""
        self.leftovers()
        self.checkout()
        self.assertFalse((self.root / "engines" / "qfn" / "include" / "strata" / "core" / "stale.hpp").exists())
        self.assertTrue((self.root / "engines" / "qfn" / "include" / "strata" / "core").is_dir(),
                        "the tracked folder stays")
        self.assertEqual((self.aside() / "engines" / "qfn" / "include" / "strata" / "core" / "stale.hpp")
                         .read_text(), "// stray\n")

    def test_a_leftover_under_a_runtime_include_root_moves_when_it_shadows(self):
        """(The shadow rule beyond the four build paths: a leftover under a runtime include root at the path a
        tracked header holds under another root moves - the compiler reaches the runtime root first.)"""
        self.leftovers()
        self.checkout()
        self.assertFalse((self.root / "runtime" / "mem" / "include" / "strata").exists())
        self.assertEqual((self.aside() / "runtime" / "mem" / "include" / "strata" / "core" / "pinned.hpp")
                         .read_text(), "// shadow\n")
        self.assertTrue(any("shadow" in ln for ln in self.lines), "the line says why it moved")
        self.assertEqual((self.root / "runtime" / "mem" / "include" / "saguaro" / "mem" / "ledger.hpp").read_text(),
                         "// tracked runtime header\n")

    def test_untracked_files_off_the_build_paths_stay(self):
        """(The scan is for build include / source paths and their shadows - an install's other untracked files
        are none of the update's business.)"""
        self.leftovers()
        self.checkout()
        self.assertEqual((self.root / "notes.txt").read_text(), "off every build path\n")
        self.assertEqual((self.root / "tuning" / "notes.txt").read_text(), "off every build path too\n")

    def test_a_check_run_lists_the_leftovers_and_moves_nothing(self):
        """(--check's dry list: the same subjects, the tree untouched, no aside folder made.)"""
        self.leftovers()
        self.checkout(dry=True)
        self.assertEqual(head(self.root), "v1.0.1")              # (the checkout itself is not a dry run's)
        self.assertTrue((self.root / "include" / "strata" / "core" / "pinned.hpp").exists(),
                        "dry moves nothing")
        self.assertFalse(self.aside().exists(), "no aside folder on a check run")
        self.assertTrue(any(ln.strip().startswith("would move ") and "include/strata" in ln
                            for ln in self.lines), "the list names what would move")

    def test_a_second_run_finds_nothing_left_to_move(self):
        """(do_update's re-exec runs the checkout's git half twice; the second run must be a no-op - the
        leftovers are aside, and the aside folder is not a build path.)"""
        self.leftovers()
        self.checkout()
        with patch.object(SG, "ROOT", self.root), patch.object(SG, "say", lambda m="": self.lines.append(m)):
            self.assertEqual(SG.stale_shadows(), [])

    def test_a_same_day_second_move_of_a_path_takes_a_dot_suffix(self):
        """(update-stale-shadow N1: the same path can move aside twice in one day - do_update's re-exec, a
        second --update the same day.  The first copy keeps its place, the second takes .1 and a third .2:
        kept, never overwritten.)"""
        self.leftovers()
        with patch.object(SG, "ROOT", self.root), patch.object(SG, "say", lambda m="": self.lines.append(m)):
            SG.stale_shadows()
            for note in ("again", "a third"):
                (self.root / "include" / "strata" / "core").mkdir(parents=True)
                (self.root / "include" / "strata" / "core" / "pinned.hpp").write_text(f"// STALE copy {note}\n")
                SG.stale_shadows()
        self.assertEqual((self.aside() / "include" / "strata" / "core" / "pinned.hpp").read_text(),
                         "// STALE copy\n")                          # (the first copy keeps its place)
        self.assertEqual((self.aside() / "include" / "strata.1" / "core" / "pinned.hpp").read_text(),
                         "// STALE copy again\n")                    # (the second takes .1 ...)
        self.assertEqual((self.aside() / "include" / "strata.2" / "core" / "pinned.hpp").read_text(),
                         "// STALE copy a third\n")                  # (... and a third .2)
        self.assertFalse((self.root / "include" / "strata").exists())

    def test_an_untracked_file_the_ref_tracks_moves_aside_before_the_checkout(self):
        """(The rc2-upgrade-rehearsal's step 4 collision: a stale untracked file under the NEW folder names -
        a copy-in deploy's leftover - sits at a path the ref tracks: `git checkout` aborts with git's "would be
        overwritten" list (not among git's last lines, so the run showed "Aborting" and nothing the user could
        act on), and a re-run aborts the same way.  The leftover goes aside BEFORE the checkout, by
        stale_shadows' own rule: kept, never deleted, one line naming it.)"""
        # (the ref adds the header the install's leftover will sit at - the rename's shape: the old tree tracks
        #  include/maya/, the new one include/saguaro/, and a deploy left new-name files untracked)
        (self.root / "include" / "saguaro" / "core").mkdir(parents=True)
        (self.root / "include" / "saguaro" / "core" / "pinned.hpp").write_text("// the ref's own header\n")
        (self.root / "VERSION").write_text("1.0.2\n")
        sh(self.root, "add", "-A")
        sh(self.root, "commit", "-m", "1.0.2")
        sh(self.root, "tag", "-a", "v1.0.2", "-m", "v1.0.2")
        sh(self.root, "checkout", "-q", "v1.0.0")               # (the install back at the old release)
        (self.root / "include" / "saguaro" / "core").mkdir(parents=True)
        (self.root / "include" / "saguaro" / "core" / "pinned.hpp").write_text("// STALE copy-in leftover\n")
        with patch.object(SG, "ROOT", self.root), patch.object(SG, "say", lambda m="": self.lines.append(m)), \
                patch.object(SG, "ok"), patch.object(SG, "warn"):
            ref = SG.checkout_ref("v1.0.2")
        self.assertEqual(ref, "v1.0.2")
        self.assertEqual(head(self.root), "v1.0.2")
        self.assertEqual((self.root / "include" / "saguaro" / "core" / "pinned.hpp").read_text(),
                         "// the ref's own header\n")             # (the ref's own file is in place)
        self.assertEqual((self.aside() / "include" / "saguaro" / "core" / "pinned.hpp").read_text(),
                         "// STALE copy-in leftover\n")           # (the leftover, kept byte for byte)
        moved = [ln for ln in self.lines if ln.strip().startswith("moved ")]
        self.assertTrue(any("include/saguaro" in ln for ln in moved), moved)

    def test_the_real_gitignore_keeps_the_aside_folders_out_of_status(self):
        """(The aside folders are kept, not source: the tree's .gitignore keeps them out of git status, so a
        kept leftover never reads as a dirty folder to the next update's check.)"""
        self.assertIn(".update-aside-*/", (ROOT / ".gitignore").read_text(encoding="utf-8"))


class QfnIncludeOrder(unittest.TestCase):
    """update-stale-shadow's build half (engines/qfn/CMakeLists.txt): the engine's own include dir must join the
    include path AHEAD of the top's (../../include).  CMake puts directory-scope include_directories() on a
    target's compile line before the target's own target_include_directories() entries (which append), and the
    engine's own include was added by the targets only - so the top's dir came first and a stale untracked
    include/strata/ shadowed the tracked engines/qfn/include/strata/ headers through it (the 12-22 mangonel
    update's 83 pinned.cu errors).  This pins the order in the file; the semantics were verified on a standalone
    CPU-only configure (a target's compile line lists engines/qfn/include before engines/qfn/../../include)."""

    def test_the_engine_own_include_precedes_the_top_include(self):
        text = (ROOT / "engines" / "qfn" / "CMakeLists.txt").read_text(encoding="utf-8")
        own = text.find("include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)")
        top = text.find("include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../include)")
        self.assertNotEqual(own, -1, "the engine's own include dir is not on the include path")
        self.assertNotEqual(top, -1, "the top's include dir is not on the include path")
        self.assertLess(own, top, "the engine's own include must come before the top's (a shadow cannot win)")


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

    def test_the_started_server_prints_it_under_a_supervisor_and_says_it_in_health(self):
        # (was a pin over serve/server.py's text - the four wiring strings; P1 item 7: it runs - the real server
        #  starts (the mock engine, no GPU) over a stale build stamp under a supervisor (SAGUARO_SUPERVISOR):
        #  its start log carries the loud ENGINE STALE line, and the loaded /health answers with the note -
        #  the wiring from engine_stale_note(ROOT, cfg) into both, end to end.  The stamp fixture lives in
        #  build/ (gitignored) and goes away with the test - this worktree builds nothing.)
        import socket
        import time
        import urllib.error
        import urllib.request
        build = ROOT / "build"
        stamp = build / "MAYA-BUILD.json"
        made_dir = not build.is_dir()
        had_stamp = stamp.is_file()
        saved = stamp.read_text(encoding="utf-8") if had_stamp else None
        stale = "0123456789abcdef"                       # (a stamp the folder's source is not at)
        scratch = ROOT / "scratch"
        scratch.mkdir(exist_ok=True)
        proc = log = None
        try:
            build.mkdir(exist_ok=True)
            stamp.write_text(json.dumps({"src": stale}), encoding="utf-8")
            with tempfile.TemporaryDirectory(dir=scratch) as d:
                cfg = Path(d) / "stale-cfg.json"
                cfg.write_text(json.dumps({"exe": str(build / "saguaro-mock"), "backend": "cuda"}),
                               encoding="utf-8")
                with socket.socket() as s:
                    s.bind(("127.0.0.1", 0))
                    port = s.getsockname()[1]
                env = dict(os.environ, SAGUARO_SUPERVISOR="llama-swap")
                log = tempfile.NamedTemporaryFile(dir=scratch, prefix="stale-server-", suffix=".log", delete=False)
                proc = subprocess.Popen([sys.executable, "-m", "serve.server", "--engine", "mock",
                                         "--config", str(cfg), "--port", str(port)],
                                        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
                log.close()
                base = f"http://127.0.0.1:{port}"
                health = None
                deadline = time.time() + 60.0
                while time.time() < deadline:
                    if proc.poll() is not None:
                        raise RuntimeError("the mock server died: " + Path(log.name).read_text()[-2000:])
                    try:
                        with urllib.request.urlopen(base + "/health", timeout=2) as r:
                            if r.status == 200:
                                health = json.loads(r.read().decode("utf-8"))
                                break
                    except urllib.error.HTTPError as e:   # (503 while loading: the port answers, the model does not)
                        if e.code != 503:
                            raise
                    except OSError:
                        pass
                    time.sleep(0.3)
                self.assertIsNotNone(health, "the mock server never answered /health with 200")
                said = Path(log.name).read_text(encoding="utf-8")
                self.assertIn("ENGINE STALE", said, "the supervised start no longer prints the loud line")
                self.assertIn(stale, said)
                note = health.get("engine_stale")
                self.assertIsNotNone(note, "/health no longer carries engine_stale")
                self.assertIn(stale, note)                # (the build's stamp: the fixture's, not the folder's)
                self.assertIn("--update", note)           # (the fix the note names)
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
            if log is not None:
                Path(log.name).unlink(missing_ok=True)
            if had_stamp:
                stamp.write_text(saved, encoding="utf-8")
            elif stamp.is_file():
                stamp.unlink(missing_ok=True)
            if made_dir:
                try:
                    build.rmdir()
                except OSError:
                    pass


if __name__ == "__main__":
    unittest.main()
