"""tools/test_update_check.py - CTX-8 / D-033 (P3 item 12): --update's plan check on a fake install (a
throwaway git repo + build dirs + stamp files, as tools/test_update_cli.py's): after the new engines build and
before the update reports success, every config's engine answers `--plan --settings-file <config> --json` - the
format p3-plan-at-load's --plan adds.  Here the engines are fake --plan scripts (the verdict file's JSON, the
exit 0 valid / 1 invalid like mem-plan): the three branches (valid -> as before; invalid + terminal -> the three
D-033 choices, the backup written before the config is rewritten; invalid + unattended -> stop without asking),
that a cancel leaves the old checkout + the engine + the stamp untouched (the failed build's restore path,
UPDATE_PREV_DIR's copies, the checkout back at the ref the run moved it from), that the block is logged and noted
in .saguaro-update-blocked.json, and the /health field (serve/server.py's read_update_blocked + LoadState's
update_blocked).  No GPU, no real compile: cmake is replaced.

    python -m unittest tools.test_update_check -v
"""
# @rule CTX-8   (the whole file is CTX-8 / D-033: --update's plan check and its three branches)
from __future__ import annotations

import contextlib
import json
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

HAVE_GIT = shutil.which("git") is not None


def sh(cwd, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=main", *args],
                   cwd=cwd, check=True, capture_output=True)


def head_sha(root: Path) -> str:
    """The full sha the checkout is at (the cancel's restore is compared by sha: a detached HEAD names no tag)."""
    return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


class FakeInstall:
    """A throwaway install: a git repo (two commits, two release tags), a build/ with one engine per config, the
    shared stamp at the source before the update, and the configs naming those engines.  The engines the build
    writes are fake --plan scripts (self.verdict / self.rc below); the engine from before is plain text (never
    asked - the check runs on the engine just built)."""

    VALID = {"valid": True}
    INVALID = {"valid": False, "need": "30.87 GiB", "have": "25.00 GiB", "shortfall": "5.87 GiB",
               "largest": "unified K/V", "suggestions": {"max_context": 262144}}

    def __init__(self, root: Path, context="131072", planned=True):
        self.root = root
        # (.exe on a Windows install: do_update's select_build_backend derives the .exe names there, so a config
        #  naming an extension-less engine would not be one of this version's builds - and the rebuild skipped)
        self.ext = ".exe" if SG.WIN else ""
        self.planned = planned                    # False: the build writes a plain-text engine (no --plan)
        self.verdict = dict(self.VALID)
        self.rc = 0
        self.verdict_path = root / "plan-verdict.json"
        self.arglog = root / "plan-argv.txt"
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
        self.before = head_sha(root)
        self.build = root / "build"
        self.build.mkdir()
        self.nvcc = root / "nvcc"
        self.nvcc.touch()
        (root / "llama" / "ggml").mkdir(parents=True)
        (root / "llama" / "ggml" / "CMakeLists.txt").touch()
        self.exe = {"glm": self.build / f"saguaro-glm{self.ext}"}
        self.exe["glm"].write_text("engine-glm-before")
        self.configs = {}
        self.configs["glm"] = root / "saguaro-glm.json"
        self.configs["glm"].write_text(json.dumps(
            {"exe": str(self.exe["glm"]), "gpu": [0], "model_name": "glm",
             "args": ["--gguf", str(root / "model.gguf"), "--max-context", context]}))
        self.stamp = self.build / "MAYA-BUILD.json"
        self.write_stamp({"src": "old", "archs": ["70"], "nvcc": str(self.nvcc), "gpu_ids": [0],
                          "llama": str(root / "llama"), "targets": ["maya"]})

    def write_stamp(self, meta):
        self.stamp.write_text(json.dumps(meta, indent=1), encoding="utf-8")

    def stamp_meta(self):
        return json.loads(self.stamp.read_text(encoding="utf-8"))

    def invalid(self):
        """The install's engine answers the invalid verdict (the CTX-8 case: the new release's planner is short)."""
        self.verdict = dict(self.INVALID)
        self.rc = 1

    def write_plan_engine(self, path: Path) -> None:
        """The engine as a fake --plan script: it logs its arguments, prints the verdict file's JSON and exits
        with its rc - 0 valid, 1 invalid (mem-plan's rule; the strata-device main exits 2 on an unknown argument,
        which is why a no-planner engine is a spoken skip and never a refusal).  `self.crash` makes it print
        a valid-looking verdict and then kill itself by a signal (a crash is never read as "fits")."""
        self.verdict_path.write_text(json.dumps(self.verdict), encoding="utf-8")
        if getattr(self, "crash", False):
            path.write_text("#!/bin/sh\n"
                            f'printf \'%s\\n\' "$@" > "{self.arglog}"\n'
                            "echo '{\"valid\": true}'\n"
                            "kill -SEGV $$\n", encoding="utf-8")
        else:
            path.write_text("#!/bin/sh\n"
                            f'printf \'%s\\n\' "$@" > "{self.arglog}"\n'
                            f'cat "{self.verdict_path}"\n'
                            f"exit {self.rc}\n", encoding="utf-8")
        path.chmod(0o755)

    def argv(self) -> list:
        """The arguments the engine was asked with (the last run's): --plan --settings-file <config> --json."""
        return self.arglog.read_text(encoding="utf-8").splitlines()

    def args(self, **over):
        a = {"update": True, "ref": None, "config_paths": [], "configs_dir": None, "yes": False}
        a.update(over)
        return SimpleNamespace(**a)

    def patches(self, built, fail=False, src="new"):
        """saguaro.py's globals pointed at this install; cmake replaced (the build recorded, or failing)."""
        def fake_steps(conf, build_cmd, env, bat, nvcc=None, clean=None):
            target = build_cmd[build_cmd.index("--target") + 1]
            if fail:
                return "compiling"                      # (a failed build: cmake_steps returns its output)
            built.append(target)
            name = {"maya": "saguaro-glm", "maya-ds4": "saguaro-ds4",
                    "maya-mm3": "saguaro-mm3"}.get(target)
            if name:
                engine = self.build / (name + self.ext)
                if self.planned:
                    self.write_plan_engine(engine)      # (the new engine answers --plan)
                else:
                    engine.write_text(f"engine-{target}-after", encoding="utf-8")
            return None

        fakeS = SimpleNamespace(ARM=False, ENGINE_SOURCES=("src",), source_hash=lambda *_: src,
                                arm_cpu_arch=lambda: None)
        out = [
            patch.object(SG, "ROOT", self.root), patch.object(SG, "BUILD", self.build),
            patch.object(SG, "STAMP", self.stamp), patch.object(SG, "VBUILD", self.root / "build-vision"),
            patch.object(SG, "VSTAMP", self.root / "build-vision" / "MAYA-BUILD.json"),
            patch.object(SG, "QFN_VBUILD", self.root / "build-vision-qfn"),
            patch.object(SG, "QFN_VSTAMP", self.root / "build-vision-qfn" / "MAYA-BUILD.json"),
            patch.object(SG, "EXE", self.exe["glm"]),
            patch.object(SG, "DS4_EXE", self.build / "saguaro-ds4"),
            patch.object(SG, "MM3_EXE", self.build / "saguaro-mm3"),
            patch.object(SG, "HY4_EXE", self.build / "saguaro-hy4"),
            patch.object(SG, "IK2_EXE", self.build / "saguaro-ik2"),
            patch.object(SG, "LING_EXE", self.build / "saguaro-ling"),
            patch.object(SG, "S", fakeS),
            patch.object(SG, "mem_gb", return_value=(64.0, 48.0)),   # (macOS reads it through S.out(vm_stat))
            patch.object(SG, "pick_cmake", return_value="cmake"),
            patch.object(SG, "cached_generator", return_value=None),
            patch.object(SG, "venv_tool", side_effect=lambda n: "/venv/ninja" if n == "ninja" else None),
            patch.object(SG, "toolkit_root_defs", return_value=[]),
            patch.object(SG, "cuda_lib_dirs", return_value=[]),
            # (D-021: on Windows every target's compile names clang-cl; the path is only recorded in the
            #  configure line - the fake build never runs it.  Linux never asks.)
            patch.object(SG, "find_clang_cl", return_value=r"C:\Program Files\LLVM\bin\clang-cl.exe"),
            patch.object(SG, "cmake_steps", side_effect=fake_steps),
        ]
        if SG.WIN:
            # (Windows: the fake --plan engine is a POSIX shell script and cannot be run there - a text file
            #  named .exe is no Win32 application.  plan_verdict's subprocess boundary is faked to answer the
            #  same way (the argv it logs, the verdict's JSON, the no-planner engine's silence); every branch
            #  of do_update below the check is the real one.  Linux runs the real script and the real
            #  plan_verdict.)
            def fake_plan_verdict(exe, cfg_path, timeout=120):
                if not self.planned:
                    return None, "the engine could not be run (a Windows run fakes the plan check)"
                self.arglog.write_text("--plan\n--settings-file\n" + str(cfg_path) + "\n--json\n",
                                       encoding="utf-8")
                return dict(self.verdict), ""
            out.append(patch.object(SG, "plan_verdict", side_effect=fake_plan_verdict))
        return out

    def run_update(self, built, ask_answer=None, unattended_attended=True, **over):
        """SG.do_update on this install; the terminal's ask answers ask_answer (a run that asks with nobody to
        answer fails), unattended_attended pins the terminal/unattended question (True: patch
        unattended_start to attended - the default for a run under a test runner whose stdin may not be a tty;
        False: the real function, for the --yes run).  Returns (rc, says, oks, warns, asks)."""
        says, oks, warns, asks = [], [], [], []

        def fake_ask(question, choices, default, yes):
            asks.append((question, choices, default))
            if ask_answer is None:
                raise AssertionError("the update asked with nobody to answer (unattended?)")
            return ask_answer

        with contextlib.ExitStack() as stack:
            for p in self.patches(built, **{k: v for k, v in over.items() if k in ("fail", "src")}):
                stack.enter_context(p)
            # (say() is also called with no argument - the summary's blank line)
            stack.enter_context(patch.object(SG, "say", side_effect=lambda *a: says.append(str(a[0]) if a else "")))
            stack.enter_context(patch.object(SG, "ok", side_effect=lambda *a: oks.append(str(a[0]) if a else "")))
            stack.enter_context(patch.object(SG, "warn", side_effect=lambda *a: warns.append(str(a[0]) if a else "")))
            stack.enter_context(patch.object(SG, "ask", side_effect=fake_ask))
            if unattended_attended:
                stack.enter_context(patch.object(SG, "unattended_start", return_value=None))
            rc = SG.do_update(self.args(**over))
        return rc, says, oks, warns, asks

    def note(self):
        """The CTX-8 block note as JSON, or None when there is none."""
        p = self.root / SG.UPDATE_BLOCKED
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


@unittest.skipUnless(HAVE_GIT, "git is not installed")
class UpdatePlanCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_a_valid_config_updates_as_before(self):
        """(valid: the update goes on as it did before the check - the engine is rebuilt, the stamp says the new
        source, the checkout moved; the check ran: the engine was asked --plan --settings-file <config> --json.)"""
        inst = FakeInstall(self.tmp / "prod")
        built = []
        rc, says, oks, warns, asks = inst.run_update(built)
        self.assertEqual((rc, asks), (0, []))
        self.assertEqual(built, ["maya"])
        self.assertEqual(inst.argv(), ["--plan", "--settings-file", str(inst.configs["glm"]), "--json"])
        self.assertNotEqual(head_sha(inst.root), inst.before)          # (the checkout moved to the new release)
        self.assertEqual(inst.stamp_meta()["src"], "new")
        self.assertTrue(inst.exe["glm"].is_file())
        self.assertIsNone(inst.note())                                 # (nothing blocked: no note)
        self.assertFalse(any("does not fit" in s for s in says), says)
        self.assertFalse((inst.build / SG.UPDATE_PREV_DIR).exists())   # (no staging folder left behind)

    def test_an_engine_without_the_planner_is_said_and_the_update_goes_on(self):
        """(an engine from before the planner - it answers no --plan verdict: the strata-device main exits 2 on
        an unknown argument before any device work - is a spoken skip, not a refusal: the update goes on.)"""
        inst = FakeInstall(self.tmp / "prod", planned=False)
        built = []
        rc, says, oks, warns, asks = inst.run_update(built)
        self.assertEqual((rc, asks), (0, []))
        self.assertEqual(built, ["maya"])
        self.assertTrue(any("cannot answer the plan check" in s for s in says), says)
        self.assertIsNone(inst.note())

    @unittest.skipIf(SG.WIN, "the crash fake is a POSIX shell script; Windows fakes plan_verdict")
    def test_a_crashing_plan_engine_restores_the_old_engine_and_fails_the_update(self):
        """(plan-check-143: the new engine prints a valid-looking verdict and then dies by a signal - a crash
        is never read as "fits": the engine and stamp from before go back, the run exits non-zero, and there
        is no block note (that note is for a config that does not fit, not for an engine that crashed).)"""
        inst = FakeInstall(self.tmp / "prod")
        inst.crash = True
        built = []
        rc, says, oks, warns, asks = inst.run_update(built)
        self.assertEqual((rc, asks), (1, []))
        self.assertEqual(built, ["maya"])
        self.assertEqual(inst.exe["glm"].read_text(), "engine-glm-before")
        self.assertEqual(inst.stamp_meta()["src"], "old")
        self.assertTrue(any("plan check failed" in w and "crash:" in w for w in warns), warns)
        self.assertIsNone(inst.note())
        self.assertFalse((inst.build / SG.UPDATE_PREV_DIR).exists())

    def test_a_refusing_plan_engine_restores_the_old_engine_and_fails_the_update(self):
        """(plan-check-143: a planner engine that exits 1 with no verdict refused the check - plan_verdict
        names that "refusal:" (PlanVerdictKinds pins the real engine's answer), and the update restores the
        engine from before and fails, as on a crash, rather than going on as if it fit.  plan_verdict is
        patched here because this install's config is a non-planner family, whose exit 1 is the ordinary
        no-planner - the refusal prefix is what the caller acts on.)"""
        inst = FakeInstall(self.tmp / "prod")
        built = []
        with patch.object(SG, "plan_verdict",
                          return_value=(None, "refusal: the engine refused the plan check (exit 1) with no verdict")):
            rc, says, oks, warns, asks = inst.run_update(built)
        self.assertEqual((rc, asks), (1, []))
        self.assertEqual(inst.exe["glm"].read_text(), "engine-glm-before")
        self.assertEqual(inst.stamp_meta()["src"], "old")
        self.assertTrue(any("plan check failed" in w and "refusal:" in w for w in warns), warns)
        self.assertIsNone(inst.note())

    def test_an_invalid_config_at_a_terminal_offers_the_three_choices_and_cancel_restores(self):
        """(D-033's three branches' middle: invalid + terminal - show the shortfall, offer the three choices;
        (3) cancel restores the files from before: the engine and the stamp (UPDATE_PREV_DIR's copies, the failed
        build's own path) and the checkout back at the ref the run moved it from, and the run exits non-zero.
        The block is logged (update_blocked) and noted for /health.)"""
        inst = FakeInstall(self.tmp / "prod")
        inst.invalid()
        built = []
        rc, says, oks, warns, asks = inst.run_update(built, ask_answer="3")
        self.assertEqual(rc, 1)                                        # (the update did not happen)
        self.assertEqual(len(asks), 1)                                 # (the offer was made, once)
        self.assertEqual(list(asks[0][1]), ["1", "2", "3"])
        self.assertEqual(asks[0][2], "3")                              # (the default is the safe choice)
        self.assertTrue(any("does not fit" in s for s in says), says)  # (the shortfall was shown)
        self.assertTrue(any("short 5.87 GiB" in s for s in says), says)
        # (the restore: the engine and the stamp from before are back, untouched by the build)
        self.assertEqual(inst.exe["glm"].read_text(), "engine-glm-before")
        self.assertEqual(inst.stamp_meta()["src"], "old")
        # (the checkout is back where it was - D-033's "stay on the current release")
        self.assertEqual(head_sha(inst.root), inst.before)
        self.assertEqual((inst.root / "VERSION").read_text().strip(), "1.0.0")
        # (the block: logged, noted, nothing half-updated left)
        self.assertTrue(any(w.startswith("update_blocked:") for w in warns), warns)
        note = inst.note()
        self.assertIsNotNone(note)
        self.assertEqual(note["config"], str(inst.configs["glm"]))
        self.assertEqual(note["shortfall"], "5.87 GiB")
        self.assertEqual(len(note["choices"]), 3)
        self.assertFalse((inst.build / SG.UPDATE_PREV_DIR).exists())

    def test_the_update_after_a_cancelled_one_builds_the_engine_again(self):
        """(the cancel put the engine and MAYA-BUILD.json back but left the new build/<target>.stamp: the next --update
        read "up to date" from it and kept the old engine under the new version.)"""
        inst = FakeInstall(self.tmp / "prod")
        record, marker = inst.build / "maya.stamp", inst.build / "maya.clean"
        for before in (None, b'{"stamp": "from-before"}'):          # (no record yet, as 1.3.x's older engines; and one)
            for f in (record, marker):
                f.unlink(missing_ok=True) if before is None else f.write_bytes(before)
            inst.invalid()
            built = []
            self.assertEqual(inst.run_update(built, ask_answer="3")[0], 1)
            self.assertEqual(built, ["maya"])
            for f in (record, marker):
                self.assertEqual(f.read_bytes() if f.exists() else None, before, f.name)
        inst.verdict, inst.rc = dict(inst.VALID), 0
        built = []
        self.assertEqual(inst.run_update(built)[0], 0)
        self.assertEqual(built, ["maya"])
        self.assertNotEqual(inst.exe["glm"].read_text(), "engine-glm-before")

    def test_a_cancel_puts_the_picture_readers_stamp_back_with_the_reader(self):
        """(else the next --update takes the old reader for the new one and never compiles it.)"""
        for folder, name in (("build-vision", "vision-glm"), ("build-vision-qfn", "vision-qfn")):
            for before in (None, b'{"src": "old-reader"}'):
                with self.subTest(reader=name, stamp=before):
                    inst = FakeInstall(self.tmp / f"{name}-{before is None}")
                    inst.invalid()
                    vexe = inst.root / folder / "bin" / name
                    vexe.parent.mkdir(parents=True)
                    vexe.write_text("reader-before")
                    vstamp = inst.root / folder / "MAYA-BUILD.json"
                    if before is not None:
                        vstamp.write_bytes(before)
                    cfg = json.loads(inst.configs["glm"].read_text())
                    inst.configs["glm"].write_text(json.dumps({**cfg, "vision": {"exe": str(vexe)}}))

                    def build(*_a, **_k):
                        vexe.write_text("reader-after")
                        vstamp.write_text('{"src": "new"}')
                        return True
                    with patch.object(SG, "compile_vision", side_effect=build) as a, \
                            patch.object(SG, "compile_vision_qfn", side_effect=build) as b:
                        self.assertEqual(inst.run_update([], ask_answer="3")[0], 1)
                    self.assertEqual(a.call_count + b.call_count, 1)         # (the reader was built, then taken back)
                    self.assertEqual(vexe.read_text(), "reader-before")
                    self.assertEqual(vstamp.read_bytes() if vstamp.exists() else None, before)

    def test_an_invalid_config_unattended_stops_without_asking(self):
        """(D-033's unattended half: --yes (or a service, or no tty) - the update stops before switching without
        asking, the files from before go back, and the note says the choice needed (the log names it too)."""
        inst = FakeInstall(self.tmp / "prod")
        inst.invalid()
        built = []
        rc, says, oks, warns, asks = inst.run_update(built, unattended_attended=False, yes=True)
        self.assertEqual((rc, asks), (1, []))                          # (nobody was asked)
        self.assertEqual(inst.exe["glm"].read_text(), "engine-glm-before")
        self.assertEqual(inst.stamp_meta()["src"], "old")
        self.assertEqual(head_sha(inst.root), inst.before)
        self.assertTrue(any(w.startswith("update_blocked:") and "unattended (--yes)" in w for w in warns), warns)
        note = inst.note()
        self.assertEqual(note["why"], "--yes")
        self.assertEqual(note["config"], str(inst.configs["glm"]))

    def test_an_over_allocated_config_unattended_goes_on_with_a_warning(self):
        """(D-041: over-allocation is reported, never refused - an invalid verdict that is over-allocation only
        (every card ok, the context's full depth short of host RAM; mangonel's 16 x 1M, 12-19) does not stop an
        unattended update: it warns with the numbers and goes on; no block note.)"""
        inst = FakeInstall(self.tmp / "prod")
        inst.invalid()
        inst.verdict = {"valid": False, "overallocated": True, "shortfall_bytes": 100216714035,
                        "largest_term": "pinned total", "devices": [{"id": 0, "ok": True}, {"id": 1, "ok": True}],
                        "configured": {"g": 16, "context": 1048576}, "guaranteed": {"g": 16, "context": 742351}}
        built = []
        rc, says, oks, warns, asks = inst.run_update(built, unattended_attended=False, yes=True)
        self.assertEqual((rc, asks), (0, []))
        self.assertIsNone(inst.note())
        self.assertEqual(head_sha(inst.root) != inst.before, True)
        self.assertTrue(any("over-allocated" in w and "93.33 GiB" in w and "guaranteed 16 x 742351" in w
                            for w in warns), warns)

    def test_an_invalid_config_a_card_cannot_hold_still_stops_unattended(self):
        """(over-allocation only goes on; a card that cannot hold its share is still invalid and stops.)"""
        inst = FakeInstall(self.tmp / "prod")
        inst.invalid()
        inst.verdict = {"valid": False, "overallocated": True, "shortfall_bytes": 1 << 30,
                        "devices": [{"id": 0, "ok": False}]}
        rc, says, oks, warns, asks = inst.run_update([], unattended_attended=False, yes=True)
        self.assertEqual(rc, 1)
        self.assertIsNotNone(inst.note())

    def test_the_terminal_choice_1_writes_the_suggested_context_with_a_backup_first(self):
        """(the offer's (1): the suggested valid context is written to the config (the planner's own suggestion -
        not a silent shrink: it was shown and chosen), and the config from before is kept beside it.)"""
        inst = FakeInstall(self.tmp / "prod", context="131072")
        inst.invalid()
        built = []
        rc, says, oks, warns, asks = inst.run_update(built, ask_answer="1")
        self.assertEqual(rc, 0)                                        # (the update went on with the fix)
        self.assertEqual(len(asks), 1)                                 # (the offer was made, once)
        cfg = json.loads(inst.configs["glm"].read_text())
        self.assertEqual(cfg["args"][cfg["args"].index("--max-context") + 1], "262144")   # (the suggestion)
        baks = sorted(inst.root.glob("saguaro-glm.json.bak-*-pre-update-plan"))
        self.assertEqual(len(baks), 1)                                 # (the backup, written before the fix)
        old = json.loads(baks[0].read_text())
        self.assertEqual(old["args"][old["args"].index("--max-context") + 1], "131072")   # (the config from before)
        self.assertEqual(head_sha(inst.root) != inst.before, True)     # (the checkout moved: the update happened)
        self.assertEqual(inst.stamp_meta()["src"], "new")
        self.assertIsNone(inst.note())
        self.assertTrue(any("--max-context 262144 written" in x for x in oks), oks)

    def test_the_terminal_choice_2_keeps_the_config_and_forces_nothing(self):
        """(the offer's (2): the config is kept exactly as it is - p3-force UPDATE 1 (Ken 12-17, D-041):
        over-allocation is reported, never refused, and there is no force flag to set any more; the update
        goes on with the config the user chose.)"""
        inst = FakeInstall(self.tmp / "prod")
        inst.invalid()
        built = []
        before = inst.configs["glm"].read_text()
        rc, says, oks, warns, asks = inst.run_update(built, ask_answer="2")
        self.assertEqual(rc, 0)                                        # (the update went on with the config)
        self.assertEqual(len(asks), 1)                                 # (the offer was made, once)
        self.assertEqual(inst.configs["glm"].read_text(), before)      # (kept exactly as it was)
        self.assertEqual(list(inst.root.glob("saguaro-glm.json.bak-*-pre-update-plan")), [])
        self.assertEqual(head_sha(inst.root) != inst.before, True)     # (the checkout moved: the update happened)
        self.assertIsNone(inst.note())
        self.assertTrue(any("kept as it is" in x for x in oks), oks)

    def test_a_completed_update_clears_a_stale_block_note(self):
        """(/health shows the block until an update completes: a completed --update removes the note.)"""
        inst = FakeInstall(self.tmp / "prod")
        (inst.root / SG.UPDATE_BLOCKED).write_text(json.dumps({"config": "old", "shortfall": "x",
                                                               "choices": ["y"], "time": 0.0}), encoding="utf-8")
        built = []
        rc, *_ = inst.run_update(built)
        self.assertEqual(rc, 0)
        self.assertIsNone(inst.note())

    def test_health_shows_the_update_block(self):
        """(the /health field: an update that stopped on an invalid config notes it (saguaro.py's
        write_update_blocked_note), and the server's health() shows it - update_blocked{config, shortfall,
        choices} (D-033: the log and /health name the choice); no note, no field.)"""
        import serve.server as SV
        from serve.server import LoadState
        inst = FakeInstall(self.tmp / "prod")
        inst.invalid()
        built = []
        rc, *_ = inst.run_update(built, unattended_attended=False, yes=True)
        self.assertEqual(rc, 1)
        state = LoadState("glm-5.3-flash")
        with patch.object(SV, "ROOT", inst.root):
            blocked = SV.read_update_blocked()
            self.assertEqual(blocked["config"], str(inst.configs["glm"]))
            self.assertEqual(blocked["shortfall"], "5.87 GiB")
            self.assertEqual(len(blocked["choices"]), 3)
            out = state.health()
            self.assertEqual(out["update_blocked"], blocked)
        other = FakeInstall(self.tmp / "clear")          # (no note there: the field is absent)
        with patch.object(SV, "ROOT", other.root):
            self.assertIsNone(SV.read_update_blocked())
            self.assertNotIn("update_blocked", LoadState("glm-5.3-flash").health())


if __name__ == "__main__":
    unittest.main()