#!/usr/bin/env python3
"""tools/gate/test_gate_run.py - PLAN-p0-gate-run item 4: the GS checks' CPU tests with fakes, one per refusal.
No card, no model, no server: every check of tools/gate/run.py is the pure decision between its inputs, and the
inputs are faked here - the build dir is a scratch folder with the marker and stamp files written by hand, the
card log is a fake status file under scratch/ (never /tmp/gpu-status, never any path outside the worktree), the
clock-status runner is a lambda answering what a real `llm-gpu-clocks status` would, and the tree stamp is the
placeholder's own (a git rev-parse of the checkout - CPU-only, in-repo) or a literal.

What is pinned, per PLAN item 2's four refusals and item 3's two asks:
  * the clean-build marker / stamp record missing, disagreeing, or of another tree each refuse, and the refusal
    names the fix (rebuild clean / rebuild from this tree) - the files laid out as the stock build writes them:
    <BUILD>/<target>.stamp (tools/build_stamp's JSON record) + <BUILD>/<target>.clean (its stamp), found from
    the exe's own folder (BUILD/qfn for saguaro-qfn) and the record judged by tools/build_stamp.verdict;
  * Turbo on refuses; a plain config passes - and a config still naming force_config passes too (the setting
    is withdrawn, Ken 12-17 p3-force UPDATE 1 D-041: the gate has no force_config handling);
    p3-force UPDATE 1 (VER-4): the RUNNING engine's /health is read too - an over-allocated or pin-failed
    engine refuses even over a clean config file (the config-edited-after-the-load case), and the check runs
    only when a health is named;
  * a missing card log, and a log with another run's CLAIM, refuse; this run's CLAIM line passes - and the tag
    the check wants ("CLAIM gate-<G>-<host>:") is said in --help and in the refusal's fix line (PLAN
    gate-run-preflight item 3);
  * clocks unlocked, or the status unreadable, refuse on a multi-card NVIDIA host; locked passes - and the
    parser reads the REAL `llm-gpu-clocks status` per-card CSV ("0, 1590 MHz, 42.51 W, 44.50", mangonel-g4.out:
    no "locked" word): locked when EVERY card reads the pinned SM clock, the pin from SAGUARO_CLOCK_PIN_MHZ or
    the per-host table (never hard-coded in the check), unknown - refusing - on anything else (idle clocks, a
    card off the pin, no pin named); AMD and single-card hosts skip with a note (PERF-6's own exception);
  * PLAN gs-clock-under-load: the LOCK is read first, not the live SM clock - a locked card under a
    production's load reads below the pin (mangonel's 70 W T4s, 930-1470 MHz), so the driver's own report
    (`nvidia-smi -q -d CLOCK`: the "Locked Clocks" / "Applications Clocks" / "Clocks Event Reasons" /
    "Clock Policy" lines, and the event-reason query's CSV) answers first, the live CSV is the fallback for
    when idle, and a driver that reports no lock state (mangonel's 620.70.06: Applications Clocks deprecated,
    no Locked section - checked 12-22, read-only) falls to the fallback instead of refusing a busy box on its
    own silence;
  * every refusal string carries "fix:" (PLAN item 3);
  * --dry-run prints every check with its verdict and writes nothing;
  * the entry refuses the gate P0 has not landed (GM) with where it lands; G0-G4 are folded in under P1
    (test_gate_fold.py pins their inputs, pass rules and JSON) and refuse on their own missing inputs;
  * PLAN-p2-mac-gate (PLAN-migration P2 item 10): the mac host entry - what it runs on Metal (the QFN Metal
    engine, IQ3_XXS, the production config shape 2 x 512K at parallel 2), the handoff (the Mac runs it locally
    and posts the result file; no ssh), every GATES row listed applies-or-N/A with its reason (N/A: G0's
    eq-compare method is the CUDA build's, G2's row is E1/HIP's), a bar for every applying row, and run_gate
    refusing an N/A row on mac with the entry's reason while the applying rows reach the GS checks.

    /opt/llm/saguaro/.venv/bin/python tools/gate/test_gate_run.py    (or python3; stdlib only)"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as G  # noqa: E402
import build_stamp as BS  # noqa: E402  (run.py put tools/ on the path)
import hold_unloaded as HOLD  # noqa: E402  (its CH: the card hold the --hold-unloaded runs take)

ROOT = HERE.parents[1]
THIS = "this-tree"            # write_build: the stamp the checkout's tree compiles (the stock build's record)
_STAMPS = {}


def this_stamp(target: str = "saguaro-qfn") -> str:
    if target not in _STAMPS:
        _STAMPS[target] = BS.compute_stamp(G.ROOT, target, {})
    return _STAMPS[target]
WORK = ROOT / "scratch" / f"gate-tests-{os.getpid()}"


def fake_cfg(**over) -> dict:
    cfg = {"exe": str(WORK / "bin" / "saguaro-qfn"), "gpu": [0, 1]}
    cfg.update(over)
    return cfg


# The real `llm-gpu-clocks status` answers (mangonel-g4.out, 12-18): per-card CSV - card, SM clock, power,
# temperature - with NO "locked" word for a word-based parser to find.  The helper pins with
# `nvidia-smi -lgc 1590,1590`; unlocked idle T4s read 300-585 MHz.
REAL_LOCKED = ("0, 1590 MHz, 42.51 W, 44.50\n"
               "1, 1590 MHz, 40.10 W, 43.80\n"
               "2, 1590 MHz, 41.02 W, 44.10\n"
               "3, 1590 MHz, 39.77 W, 43.50\n")
REAL_IDLE = ("0, 300 MHz, 42.51 W, 44.50\n"
             "1, 585 MHz, 40.10 W, 43.80\n"
             "2, 300 MHz, 41.02 W, 44.10\n"
             "3, 450 MHz, 39.77 W, 43.50\n")

# PLAN gs-clock-under-load: the live SM clock sags below the pin under a production's load even on a LOCKED
# card - mangonel's 70 W T4s read 930-1470 MHz while serving (12-22, read-only) - so the live CSV alone cannot
# vouch for the lock on a busy box.  This is that live CSV, under load.
UNDER_LOAD = ("0, 1050 MHz, 65.00 W, 60.0\n"
              "1, 1245 MHz, 68.00 W, 61.0\n"
              "2, 975 MHz, 69.00 W, 62.0\n"
              "3, 1470 MHz, 61.00 W, 59.0\n")

# `nvidia-smi -q -d CLOCK` on a driver that reports the lock (the plan's "Locked" lines): every card's Locked
# Clocks at the pin while the live clock sags under the load.
LOCKED_Q = ("GPU 00000000:03:00.0\n"
            "    Clocks\n"
            "        Graphics                                       : 1050 MHz\n"
            "        SM                                             : 1050 MHz\n"
            "    Locked Clocks\n"
            "        Graphics                                       : 1590 MHz\n"
            "        Memory                                         : 5000 MHz\n"
            "GPU 00000000:04:00.0\n"
            "    Clocks\n"
            "        Graphics                                       : 1245 MHz\n"
            "    Locked Clocks\n"
            "        Graphics                                       : 1590 MHz\n"
            "        Memory                                         : 5000 MHz\n")

# The REAL mangonel driver's -q -d CLOCK shape (620.70.06, checked 12-22 read-only): Applications Clocks
# deprecated, NO "Locked" section, Clock Policy only Auto Boost N/A - the -lgc lock is invisible to nvidia-smi
# there, so the lock reading vouches for nothing and the live-clock fallback decides.
REAL_Q_NO_LOCK_REPORT = ("GPU 00000000:03:00.0\n"
                         "    Clocks\n"
                         "        Graphics                                       : 1590 MHz\n"
                         "        SM                                             : 1590 MHz\n"
                         "        Memory                                         : 5000 MHz\n"
                         "    Applications Clocks\n"
                         "        Graphics                                       : Requested functionality has been deprecated\n"
                         "        Memory                                         : Requested functionality has been deprecated\n"
                         "    Default Applications Clocks\n"
                         "        Graphics                                       : Requested functionality has been deprecated\n"
                         "    Max Clocks\n"
                         "        Graphics                                       : 1590 MHz\n"
                         "    Clock Policy\n"
                         "        Auto Boost                                     : N/A\n"
                         "        Auto Boost Default                             : N/A\n"
                         "GPU 00000000:04:00.0\n"
                         "    Clocks\n"
                         "        Graphics                                       : 1590 MHz\n"
                         "    Applications Clocks\n"
                         "        Graphics                                       : Requested functionality has been deprecated\n"
                         "    Clock Policy\n"
                         "        Auto Boost                                     : N/A\n")


def locked_ok():
    return (0, REAL_LOCKED)


def unlocked():
    return (0, "Graphics clocks: unlocked")


class GateTest(unittest.TestCase):
    def setUp(self):
        if WORK.exists():
            shutil.rmtree(WORK)
        (WORK / "bin").mkdir(parents=True)
        self.tree = "a" * 40
        self.build = WORK / "build"
        self.build.mkdir()
        self.status = WORK / "gpu-status"
        # PLAN gs-clock-under-load: the clock check reads the driver's lock report first - the CPU tests never
        # run nvidia-smi (no card, the house rule), so the lock reading answers "no report" here and the
        # injected live-clock runner decides; the lock-path tests below patch this per test.  (The seam is the
        # FACTORY - clocks_lock_runner() returns the answer callable - so the fake returns one.)
        patcher = mock.patch.object(G, "clocks_lock_runner", lambda: (lambda: (None, "")))
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        shutil.rmtree(WORK, ignore_errors=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(WORK, ignore_errors=True)

    def write_build(self, marker: str | None, stamp: str | None, target: str = "saguaro-qfn"):
        """The stock build's layout: <BUILD>/<target>.clean (plain stamp) + <BUILD>/<target>.stamp (the JSON
        record, tools/build_stamp.write_stamp).  None: no file; THIS: the checkout's own stamp; else a literal."""
        if marker is not None:
            BS.write_clean_marker(self.build, target, this_stamp(target) if marker == THIS else marker)
        if stamp is not None:
            BS.write_stamp(self.build / f"{target}.stamp", target, {},
                           this_stamp(target) if stamp == THIS else stamp)

    # ---------------------------------------------------------------- the tree stamp (the result's identity)
    def test_tree_stamp_is_a_git_tree_hash(self):
        t = G.tree_stamp()
        self.assertRegex(t, r"^[0-9a-f]{40}$")

    def test_tree_stamp_doc_names_the_build_stamp(self):
        doc = G.tree_stamp.__doc__ or ""
        self.assertIn("build_stamp.verdict", doc)

    def test_tree_stamp_uncomputable_refuses_with_the_fix(self):
        real = G.tree_stamp
        G.tree_stamp = lambda: (_ for _ in ()).throw(RuntimeError("not a git repository"))
        try:
            checks, refusals, _, tree = G.gs_checks(fake_cfg(), "mangonel", build_dir=self.build,
                                                    status_path=self.status, tree=None)
        finally:
            G.tree_stamp = real
        self.assertIsNone(tree)
        self.assertEqual([n for n, _ in refusals], ["tree stamp"])
        self.assertIn("git checkout", refusals[0][1])
        self.assertIn("fix:", refusals[0][1])

    def test_tree_stamp_uncomputable_dry_run_lists_skipped_checks(self):
        # N6 (REVIEW-RESULT): the tree-stamp refusal short-circuited the dry-run to 1 of 5 lines; the remaining
        # checks now get skipped rows, so --dry-run prints every check either way (PLAN item 3's contract).
        real = G.tree_stamp
        G.tree_stamp = lambda: (_ for _ in ()).throw(RuntimeError("not a git repository"))
        try:
            ok, lines = G.run_gate("GS", "mangonel", self.make_config(), build_dir=str(self.build),
                                   status_path=self.status, tree=None, dry_run=True)
        finally:
            G.tree_stamp = real
        self.assertFalse(ok)
        self.assertEqual(sum(1 for l in lines if l.startswith("  REFUSE [tree stamp]")), 1)
        self.assertEqual(sum(1 for l in lines if l.startswith("  SKIP  ")), 4)
        for name in ("clean build", "config", "gpu claim", "clock lock"):
            self.assertTrue(any(l.startswith("  SKIP  ") and f"[{name}]" in l for l in lines), name)
        # N6 (p3-force review): the skip list keeps the checks' normal order - with a health named,
        # "over-allocated engine" sits between config and gpu claim, not appended after the four
        real = G.tree_stamp
        G.tree_stamp = lambda: (_ for _ in ()).throw(RuntimeError("not a git repository"))
        try:
            checks, refusals, _, tree = G.gs_checks(fake_cfg(), "mangonel", build_dir=self.build,
                                                    status_path=self.status, tree=None, health={})
        finally:
            G.tree_stamp = real
        self.assertIsNone(tree)
        self.assertEqual([n for n, _, _ in checks],
                         ["tree stamp", "clean build", "config", "over-allocated engine", "gpu claim", "clock lock"])
        self.assertTrue(all(not ok for _, ok, _ in checks))
        self.assertEqual([n for n, _ in refusals], ["tree stamp"])   # the skips are rows, not refusals

    # ---------------------------------------------------------------- refusal 1: clean build + stamp (PERF-8)
    def test_clean_marker_missing_refuses(self):
        self.write_build(marker=None, stamp=THIS)            # an incremental build: the record, no marker
        why = G.clean_build_refusal(fake_cfg(), self.build)
        self.assertIn("clean build dir", why)
        self.assertIn("saguaro-qfn.clean", why)
        self.assertIn("fix:", why)

    def test_stamp_file_missing_refuses(self):
        self.write_build(marker=THIS, stamp=None)
        why = G.clean_build_refusal(fake_cfg(), self.build)
        self.assertIn("saguaro-qfn.stamp", why)
        self.assertIn("fix:", why)

    def test_a_plain_text_stamp_file_is_not_a_record(self):
        self.write_build(marker=THIS, stamp=None)
        (self.build / "saguaro-qfn.stamp").write_text(this_stamp())    # the old guessed layout: not a record
        why = G.clean_build_refusal(fake_cfg(), self.build)
        self.assertIn("not a stamp record", why)

    def test_marker_and_stamp_disagree_refuses(self):
        self.write_build(marker="x" * 32, stamp=THIS)
        why = G.clean_build_refusal(fake_cfg(), self.build)
        self.assertIn("disagree", why)
        self.assertIn("fix:", why)

    def test_stamp_of_another_tree_refuses_and_names_both(self):
        self.write_build(marker=THIS, stamp=THIS)
        other = WORK / "other-tree"                          # another checkout: one engine file differs
        (other / "engines" / "qfn" / "src").mkdir(parents=True)
        (other / "engines" / "qfn" / "src" / "x.cpp").write_text("int x;\n")
        expected = BS.compute_stamp(other, "saguaro-qfn", {})
        why = G.clean_build_refusal(fake_cfg(), self.build, root=other)
        self.assertIn(this_stamp()[:12], why)
        self.assertIn(expected[:12], why)
        self.assertIn("void", why)
        self.assertIn("fix:", why)

    def test_clean_build_of_this_tree_passes(self):
        self.write_build(marker=THIS, stamp=THIS)
        self.assertEqual(G.clean_build_refusal(fake_cfg(), self.build), "")

    def test_the_stock_layout_is_found_from_the_qfn_exe_folder(self):
        # the install's config names <BUILD>/qfn/saguaro-qfn; the stock build writes <BUILD>/saguaro-qfn.{stamp,clean}
        install = WORK / "install"
        bhip = install / "build-hip"
        (bhip / "qfn").mkdir(parents=True)
        BS.write_stamp(bhip / "saguaro-qfn.stamp", "saguaro-qfn", {}, this_stamp())
        cfg = {"exe": str(bhip / "qfn" / "saguaro-qfn"), "gpu": [0]}
        bdir = G.resolve_build_dir(cfg, None)
        self.assertEqual(bdir, bhip / "qfn")
        why = G.clean_build_refusal(cfg, bdir)
        self.assertIn(str(bhip / "saguaro-qfn.clean"), why)  # the marker is looked for where the build writes it
        BS.write_clean_marker(bhip, "saguaro-qfn", this_stamp())
        self.assertEqual(G.clean_build_refusal(cfg, bdir), "")
        self.assertEqual(G.tree_stamp_short(cfg, bdir), this_stamp()[:12])

    def test_files_are_named_by_the_exe_target(self):
        self.assertEqual(G.engine_of(fake_cfg()), "qfn")
        self.assertEqual(G.engine_of({"exe": "bin/saguaro-ds4"}), "deepseek")
        self.write_build(marker=THIS, stamp=THIS, target="maya-ds4")
        self.assertEqual(G.clean_build_refusal({"exe": str(self.build / "saguaro-ds4")}, self.build), "")

    def test_an_unstamped_engine_refuses(self):
        why = G.clean_build_refusal({"exe": "bin/some-other-engine"}, self.build)
        self.assertIn("not one this version's build stamps", why)
        self.assertIn("fix:", why)

    # ---------------------------------------------------------------- refusal 2: the config (VER-4)
    def test_a_config_naming_force_config_passes(self):
        """p3-force UPDATE 1 (Ken 12-17, D-041): force_config is withdrawn - the gate has no force_config
        handling any more.  An old config still naming it (top level or the "settings" block) is the settings
        code's warning-and-ignore case, not the gate's: the config check passes it."""
        self.assertEqual(G.config_refusal(fake_cfg(force_config=True)), "")
        self.assertEqual(G.config_refusal(fake_cfg(settings={"force_config": True})), "")
        self.assertEqual(G.config_refusal(fake_cfg(settings={"force_config": False})), "")
        self.assertEqual(G.config_refusal(fake_cfg(settings={})), "")
        self.assertEqual(G.config_refusal(fake_cfg(settings=None)), "")

    def test_overallocated_health_refuses_the_engine_the_file_cannot_see(self):
        """p3-force UPDATE 1 (Ken 12-17, D-041; VER-4): the RUNNING engine's /health says overallocated or
        pin_failed - a config edited after the load leaves the engine unguaranteed and the file check above
        cannot see it.  Absent / false / nothing running: no refusal."""
        why = G.overallocated_health_refusal({"overallocated": True})
        self.assertIn("overallocated", why)
        self.assertIn("fix:", why)
        why = G.overallocated_health_refusal({"pin_failed": True})
        self.assertIn("pin_failed", why)
        self.assertIn("fix:", why)
        self.assertEqual(G.overallocated_health_refusal({"overallocated": False}), "")
        self.assertEqual(G.overallocated_health_refusal({"pin_failed": False}), "")
        self.assertEqual(G.overallocated_health_refusal({}), "")          # the server omits the keys unless set
        self.assertEqual(G.overallocated_health_refusal(None), "")        # nothing running: the check does not run
        self.assertEqual(G.overallocated_health_refusal("not a dict"), "")

    def test_turbo_on_refuses(self):
        why = G.config_refusal(fake_cfg(turbo={"since": "2026-12-15", "drop": 3}))
        self.assertIn("Turbo", why)
        self.assertIn("fix:", why)

    def test_plain_config_passes(self):
        self.assertEqual(G.config_refusal(fake_cfg()), "")
        self.assertEqual(G.config_refusal(fake_cfg(turbo=None)), "")

    # ---------------------------------------------------------------- refusal 3: the GPU claim
    def test_claim_file_missing_refuses(self):
        why = G.claim_refusal(self.status, "gate-GS-mangonel")   # the file does not exist
        self.assertIn("CLAIM", why)
        self.assertIn("gate-GS-mangonel", why)
        self.assertIn("fix:", why)

    def test_another_runs_claim_does_not_stand_in(self):
        self.status.write_text("CLAIM release-gate: v1.3.10 2026-12-15\nCLAIM ik2-agent: bench 12:00\n")
        why = G.claim_refusal(self.status, "gate-GS-mangonel")
        self.assertIn("no GPU CLAIM line", why)

    def test_this_runs_claim_passes(self):
        self.status.write_text(f"CLAIM {G.claim_tag('mangonel')}: gate run 2026-12-15\n")
        self.assertEqual(G.claim_refusal(self.status, "gate-GS-mangonel"), "")
        self.status.write_text(f"CLAIM {G.claim_tag('mangonel')} gate run 2026-12-15\n")   # no colon: still a match
        self.assertEqual(G.claim_refusal(self.status, "gate-GS-mangonel"), "")

    def test_claim_tag_substring_does_not_stand_in(self):
        # N5 (REVIEW-RESULT): the tag must be a whole token - a CLAIM line whose tag merely CONTAINS this run's
        # tag is another run's claim.
        self.status.write_text("CLAIM gate-GS-mangonel-extra: another run\nCLAIM gate-GS-mangonelx: another run\n")
        why = G.claim_refusal(self.status, "gate-GS-mangonel")
        self.assertIn("no GPU CLAIM line", why)

    def test_claim_tag_shape(self):
        self.assertEqual(G.claim_tag("mangonel"), "gate-GS-mangonel")
        self.assertEqual(G.claim_tag("mortar", "GM"), "gate-GM-mortar")

    def test_claim_tag_shape_is_stated_in_help_and_in_the_fix_line(self):
        # PLAN gate-run-preflight item 3: the check wants "CLAIM gate-<G>-<host>:" - say so in --help and in
        # the refusal's fix line, so an operator who hits the refusal knows the line to write.
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()) as buf:
            G.main(["tools/gate/run.py", "--help"])
        help_text = " ".join(buf.getvalue().split())     # argparse wraps; the shape must survive the wrap
        self.assertIn("CLAIM gate-<G>-<host>:", help_text)
        why = G.claim_refusal(self.status, "gate-GS-mangonel")
        self.assertIn("gate-<G>-<host>", why)
        self.assertIn("fix:", why)

    def test_claim_tag_override_names_the_callers_own_tag(self):
        # release_gate.py's claim block writes "CLAIM release-gate: ...": a caller that holds the cards itself
        # names its own tag, and the default tag must NOT match that line.
        self.write_build(marker=THIS, stamp=THIS)
        self.status.write_text("CLAIM release-gate: v1.3.10 2026-12-15\n")
        ok, _ = G.run_gate("GS", "mangonel", self.make_config(), out=WORK / "out", build_dir=str(self.build),
                           status_path=self.status, tree=self.tree, clocks_run=locked_ok,
                           claim_tag_override="release-gate")
        self.assertTrue(ok)
        ok, lines = G.run_gate("GS", "mangonel", self.make_config(), out=WORK / "out2",
                               build_dir=str(self.build), status_path=self.status, tree=self.tree,
                               clocks_run=locked_ok)
        self.assertFalse(ok)
        self.assertTrue(any(l.startswith("REFUSE [gpu claim]") for l in lines))

    # ---------------------------------------------------------------- refusal 4: the clock lock (PERF-6)
    def test_clocks_unlocked_refuses_on_multi_card_nvidia(self):
        why, note = G.clocks_refusal(fake_cfg(), "mangonel", unlocked)
        self.assertIn("not locked", why)
        self.assertIn("PERF-6", why)
        self.assertIn("fix:", why)
        self.assertEqual(note, "clocks: unlocked")

    def test_clocks_status_unreadable_refuses(self):
        for runner in ((1, "boom"), (None, "command not found"), (0, "the clocks do whatever they want")):
            why, note = G.clocks_refusal(fake_cfg(), "mangonel", lambda r=runner: r)
            self.assertIn("cannot be read", why)
            self.assertIn("fix:", why)
            self.assertEqual(note, "clocks: unknown")

    def test_clocks_failed_command_does_not_vouch(self):
        # N1 (REVIEW-RESULT): rc != 0 (or None from the runner's error path) refuses even when the output
        # happens to contain "locked" - the command's failure, not its wording, decides.
        for runner in ((1, "Graphics clocks: locked at 1590 MHz"), (None, "Graphics clocks: locked")):
            why, note = G.clocks_refusal(fake_cfg(), "mangonel", lambda r=runner: r)
            self.assertIn("cannot be read", why)
            self.assertEqual(note, "clocks: unknown")

    def test_clocks_locked_passes(self):
        # the REAL locked output (per-card CSV, every card at the T4's 1590 pin) answers locked on mangonel
        why, note = G.clocks_refusal(fake_cfg(), "mangonel", locked_ok)
        self.assertEqual(why, "")
        self.assertEqual(note, "clocks: locked")

    # ------------------------------------------- PLAN gate-run-preflight item 1: the real CSV + the pin's source
    def test_clocks_idle_real_output_refuses(self):
        # the REAL idle output (unlocked T4s read 300-585 MHz): readable, not pinned -> unknown, refuses
        why, note = G.clocks_refusal(fake_cfg(), "mangonel", lambda: (0, REAL_IDLE))
        self.assertIn("cannot be read", why)
        self.assertIn("1590 MHz", why)          # the refusal names what locked would have to read
        self.assertIn("fix:", why)
        self.assertEqual(note, "clocks: unknown")

    def test_clocks_partially_pinned_refuses(self):
        some = REAL_LOCKED.replace("2, 1590 MHz", "2, 585 MHz")
        why, note = G.clocks_refusal(fake_cfg(), "mangonel", lambda: (0, some))
        self.assertIn("cannot be read", why)
        self.assertEqual(note, "clocks: unknown")

    def test_clocks_state_pin_is_the_source_of_locked(self):
        self.assertTrue(G.clocks_state(0, REAL_LOCKED, 1590))
        self.assertIsNone(G.clocks_state(0, REAL_IDLE, 1590))       # readable, not pinned: unknown
        self.assertIsNone(G.clocks_state(0, REAL_LOCKED, None))     # no pin named: unknown
        self.assertIsNone(G.clocks_state(0, REAL_LOCKED, 1500))     # wrong pin: every card "off the pin"
        self.assertIsNone(G.clocks_state(1, REAL_LOCKED, 1590))     # a failed command cannot vouch
        self.assertIsNone(G.clocks_state(None, REAL_LOCKED, 1590))
        self.assertFalse(G.clocks_state(0, "Graphics clocks: unlocked", 1590))   # a plain word still reads
        self.assertTrue(G.clocks_state(0, "0, 1500 MHz, 40.0 W, 44.0\n1, 1500 MHz, 41.0 W, 44.0", 1500))
        self.assertIsNone(G.clocks_state(0, "", 1590))              # an empty answer: unknown

    def test_malformed_clock_number_is_unknown_not_a_traceback(self):
        # (gate-run-preflight N1: the old `[\d.]+` matched "1.2.3" and float() then raised an uncaught
        #  ValueError - a traceback where the unknown verdict belongs)
        self.assertIsNone(G.clocks_state(0, "0, 1.2.3 MHz, 40.0 W, 44.0", 1590))
        self.assertIsNone(G.clocks_state(0, "0, . MHz, 40.0 W, 44.0", 1590))
        self.assertIsNone(G._lock_block_state(["Locked Clocks", "  Graphics : 1.2.3 MHz"], 1590))
        self.assertTrue(G.clocks_state(0, "0, 1590.0 MHz, 40.0 W, 44.0", 1590))   # a decimal still reads

    def test_a_malformed_pin_env_names_the_malformed_value(self):
        # (gate-run-preflight N2: a set but malformed SAGUARO_CLOCK_PIN_MHZ is not "no pinned SM clock is
        #  named" - that wording sent the reader to the wrong lever)
        cfg = {"exe": "bin/saguaro-glm", "gpu": [0, 1], "env": {"CUDA_VISIBLE_DEVICES": "0,1"}}
        old = os.environ.get(G.CLOCK_PIN_ENV)
        os.environ[G.CLOCK_PIN_ENV] = "not-a-number"
        try:
            why, note = G.clocks_refusal(cfg, "somebox", locked_ok)
            self.assertEqual(note, "clocks: unknown")
            self.assertIn("is set but malformed", why)
            self.assertIn("'not-a-number'", why)
            self.assertNotIn("no pinned SM clock is named", why)
        finally:
            if old is None:
                os.environ.pop(G.CLOCK_PIN_ENV, None)
            else:
                os.environ[G.CLOCK_PIN_ENV] = old
        self.assertIsNone(G.clocks_state(0, "1590 MHz\n1590 MHz", 1590))   # no CSV commas: unknown

    # ------------------------------------------- PLAN gs-clock-under-load: the LOCK is read, not the live clock
    def test_a_locked_card_under_load_passes_on_the_drivers_lock_reading(self):
        # the plan's own case: clocks locked, production serving, the live SM clock below the pin (mangonel's
        # 70 W T4s read 930-1470 MHz) - the live reading alone refused; the driver's lock reading vouches
        why, note = G.clocks_refusal(fake_cfg(), "mangonel", lambda: (0, UNDER_LOAD),
                                     lock_run=lambda: (0, LOCKED_Q))
        self.assertEqual(why, "")
        self.assertEqual(note, "clocks: locked")

    def test_the_lock_reading_off_the_pin_refuses(self):
        wrong = LOCKED_Q.replace("1590 MHz", "1500 MHz")          # locked, but off the pin: contradicts
        why, note = G.clocks_refusal(fake_cfg(), "mangonel", locked_ok, lock_run=lambda: (0, wrong))
        self.assertIn("not locked", why)
        self.assertIn("PERF-6", why)
        self.assertIn("fix:", why)
        self.assertEqual(note, "clocks: unlocked")

    def test_a_driver_without_a_lock_report_falls_back_to_the_live_clock(self):
        # mangonel's 620.70.06 (checked 12-22, read-only): Applications Clocks deprecated, no "Locked"
        # section, Clock Policy only Auto Boost N/A - the lock reading vouches for nothing and the live CSV
        # (the fallback for when idle) decides
        why, note = G.clocks_refusal(fake_cfg(), "mangonel", locked_ok,
                                     lock_run=lambda: (0, REAL_Q_NO_LOCK_REPORT))
        self.assertEqual(why, "")
        self.assertEqual(note, "clocks: locked")                  # the idle live reading vouches
        why, note = G.clocks_refusal(fake_cfg(), "mangonel", lambda: (0, REAL_IDLE),
                                     lock_run=lambda: (0, REAL_Q_NO_LOCK_REPORT))
        self.assertIn("cannot be read", why)                      # an unlocked idle card: the fallback cannot vouch
        self.assertIn("fix:", why)
        self.assertEqual(note, "clocks: unknown")
        # the refusal names BOTH readings and the fix
        why, _ = G.clocks_refusal(fake_cfg(), "mangonel", lambda: (None, "gone"),
                                  lock_run=lambda: (None, "no nvidia-smi here"))
        self.assertIn("nvidia-smi -q -d CLOCK", why)
        self.assertIn("llm-gpu-clocks", why)

    def test_the_event_reason_reading_vouches_only_when_active(self):
        event = ("GPU 0\n    Clocks Event Reasons\n        Idle                            : Not Active\n"
                 "        Applications Clocks Setting     : Active\n"
                 "GPU 1\n    Clocks Event Reasons\n        Idle                            : Not Active\n"
                 "        Applications Clocks Setting     : Active\n")
        why, note = G.clocks_refusal(fake_cfg(), "mangonel", lambda: (0, UNDER_LOAD),
                                     lock_run=lambda: (0, event))
        self.assertEqual((why, note), ("", "clocks: locked"))
        # "Not Active" vouches for nothing either way (the reason is the -ac setting's, and the boxes' lock is
        # -lgc): the under-load live CSV then reads unknown, and unknown refuses
        not_active = event.replace(": Active", ": Not Active")
        why, note = G.clocks_refusal(fake_cfg(), "mangonel", lambda: (0, UNDER_LOAD),
                                     lock_run=lambda: (0, not_active))
        self.assertIn("cannot be read", why)
        self.assertEqual(note, "clocks: unknown")
        # the CSV form (SAGUARO_CLOCK_LOCK_CMD's query) floors at cards too (nit N1): one "Active" row for a
        # 2-card config cannot vouch for every card - unknown, and the under-load live CSV then refuses
        why, note = G.clocks_refusal(fake_cfg(), "mangonel", lambda: (0, UNDER_LOAD),
                                     lock_run=lambda: (0, "Active\n"))
        self.assertIn("cannot be read", why)
        self.assertEqual(note, "clocks: unknown")

    def test_clocks_lock_state_reads_the_shapes(self):
        self.assertTrue(G.clocks_lock_state(0, LOCKED_Q, 1590, cards=2))
        self.assertIsNone(G.clocks_lock_state(0, LOCKED_Q, 1590, cards=4))   # fewer blocks than cards: cannot vouch
        self.assertFalse(G.clocks_lock_state(0, LOCKED_Q.replace("1590 MHz", "1500 MHz"), 1590, cards=2))
        self.assertIsNone(G.clocks_lock_state(0, REAL_Q_NO_LOCK_REPORT, 1590, cards=2))  # no evidence: unknown
        self.assertIsNone(G.clocks_lock_state(1, LOCKED_Q, 1590))            # a failed command cannot vouch
        self.assertIsNone(G.clocks_lock_state(None, LOCKED_Q, 1590))
        self.assertIsNone(G.clocks_lock_state(0, LOCKED_Q, None))            # no pin named
        self.assertIsNone(G.clocks_lock_state(0, "", 1590))
        # the event-reason query's CSV form: every card "Active" vouches; "Not Active" vouches for nothing
        self.assertTrue(G.clocks_lock_state(0, "Active\nActive\n", 1590))
        self.assertIsNone(G.clocks_lock_state(0, "Active\nNot Active\n", 1590))
        # ... and the CSV form floors at cards like the -q form does (the branch review's nit N1): fewer rows
        # than cards cannot vouch for every card - unknown, the fallback decides
        self.assertIsNone(G.clocks_lock_state(0, "Active\n", 1590, cards=2))
        self.assertTrue(G.clocks_lock_state(0, "Active\nActive\n", 1590, cards=2))
        self.assertIsNone(G.clocks_lock_state(0, "Active\n", 1590, cards=4))
        # a "Clock Policy" line that says locked vouches; one that says unlocked contradicts
        policy = "GPU 0\n    Clock Policy\n        Clock State                      : Locked\n"
        self.assertTrue(G.clocks_lock_state(0, policy, 1590))
        self.assertFalse(G.clocks_lock_state(0, policy.replace("Locked", "Unlocked"), 1590))

    def test_clocks_verdict_layers_the_readings(self):
        state, source = G.clocks_verdict((0, LOCKED_Q), (0, UNDER_LOAD), 1590, cards=2)
        self.assertEqual((state, source), (True, "lock"))         # the lock outranks the under-load live reading
        state, source = G.clocks_verdict((0, REAL_Q_NO_LOCK_REPORT), (0, REAL_LOCKED), 1590)
        self.assertEqual((state, source), (True, "live"))         # a silent driver falls to the live CSV
        state, source = G.clocks_verdict(None, (None, "gone"), 1590)
        self.assertEqual((state, source), (None, "live"))         # both unreadable: unknown

    def test_the_lock_runner_is_a_read_only_nvidia_smi_query(self):
        self.assertEqual(G.CLOCK_LOCK_CMD_DEFAULT, "nvidia-smi -q -d CLOCK")   # read-only: a -q query
        self.assertEqual(G.CLOCK_LOCK_CMD_ENV, "SAGUARO_CLOCK_LOCK_CMD")       # ... and another command's seam

    def test_gs_under_load_with_a_locked_driver_passes_end_to_end(self):
        # the plan's scenario end to end: GS on mangonel while production serves - the live CSV reads under the
        # pin, the driver's lock reading vouches the lock, and the gate passes with "clocks: locked"
        self.write_build(marker=THIS, stamp=THIS)
        self.status.write_text(f"CLAIM {G.claim_tag('mangonel')}: x\n")
        with mock.patch.object(G, "clocks_lock_runner", lambda: (lambda: (0, LOCKED_Q))):
            ok, lines = G.run_gate("GS", "mangonel", self.make_config(), out=WORK / "out-load",
                                   build_dir=str(self.build), status_path=self.status, tree=self.tree,
                                   clocks_run=lambda: (0, UNDER_LOAD))
        self.assertTrue(ok, lines)
        self.assertTrue(any(l.startswith("PASS: GS on mangonel") and l.endswith("clocks: locked") for l in lines))

    def test_clock_pin_env_and_table(self):
        # the pin comes from SAGUARO_CLOCK_PIN_MHZ or the per-host table - never hard-coded in the check
        self.assertEqual(G.HOST_CLOCK_PINS.get("mangonel"), 1590)   # the T4s' pinned SM clock
        self.assertIsNone(G.clock_pin("somebox"))
        old = os.environ.get(G.CLOCK_PIN_ENV)
        os.environ[G.CLOCK_PIN_ENV] = "1500"
        try:
            self.assertEqual(G.clock_pin("somebox"), 1500.0)
            self.assertEqual(G.clock_pin("mangonel"), 1500.0)       # the env names it for any host
            os.environ[G.CLOCK_PIN_ENV] = "not-a-number"
            self.assertIsNone(G.clock_pin("mangonel"))              # malformed: unknown, not a silent fallback
            del os.environ[G.CLOCK_PIN_ENV]
            self.assertEqual(G.clock_pin("mangonel"), 1590)         # back to the table
        finally:
            if old is None:
                os.environ.pop(G.CLOCK_PIN_ENV, None)
            else:
                os.environ[G.CLOCK_PIN_ENV] = old

    def test_clocks_unknown_host_without_a_pin_refuses(self):
        # a multi-card NVIDIA host the table does not name and the env does not pin: unknown, refuses (the
        # refusal names the fix - SAGUARO_CLOCK_PIN_MHZ or a HOST_CLOCK_PINS row)
        cfg = {"exe": "bin/saguaro-glm", "gpu": [0, 1], "env": {"CUDA_VISIBLE_DEVICES": "0,1"}}
        why, note = G.clocks_refusal(cfg, "somebox", locked_ok)
        self.assertIn("cannot be read", why)
        self.assertIn("SAGUARO_CLOCK_PIN_MHZ", why)
        self.assertIn("HOST_CLOCK_PINS", why)
        self.assertEqual(note, "clocks: unknown")
        # with the pin named by env, the same real output passes
        old = os.environ.get(G.CLOCK_PIN_ENV)
        os.environ[G.CLOCK_PIN_ENV] = "1590"
        try:
            why, note = G.clocks_refusal(cfg, "somebox", locked_ok)
            self.assertEqual(why, "")
            self.assertEqual(note, "clocks: locked")
        finally:
            if old is None:
                os.environ.pop(G.CLOCK_PIN_ENV, None)
            else:
                os.environ[G.CLOCK_PIN_ENV] = old

    def test_clocks_skipped_on_amd_host(self):
        why, note = G.clocks_refusal(fake_cfg(), "mortar", unlocked)
        self.assertEqual(why, "")
        self.assertIn("not NVIDIA", note)

    def test_clocks_skipped_on_single_card(self):
        why, note = G.clocks_refusal(fake_cfg(gpu=[1]), "p40", unlocked)
        self.assertEqual(why, "")
        self.assertIn("single-card", note)

    def test_paul_is_known_single_card(self):
        # N3 (REVIEW-RESULT): paul is in the vendor table (a single P40, ARCH 17/15.1) and must be in the card
        # table too, or a run naming no gpu list would skip with the untruthful "the host is unknown" note.
        self.assertEqual(set(G.HOST_VENDORS), set(G.HOST_CARDS))
        why, note = G.clocks_refusal({"exe": "bin/saguaro-qfn"}, "paul", unlocked)
        self.assertEqual(why, "")
        self.assertIn("single-card", note)
        self.assertNotIn("unknown", note)

    def test_clocks_skipped_when_vendor_unknown(self):
        why, note = G.clocks_refusal({"exe": "bin/saguaro-glm"}, "somebox", unlocked)
        self.assertEqual(why, "")
        self.assertIn("not NVIDIA", note)

    def test_clocks_applied_by_cuda_env_inference(self):
        cfg = {"exe": "bin/saguaro-glm", "gpu": [0, 1], "env": {"CUDA_VISIBLE_DEVICES": "0,1"}}
        why, _ = G.clocks_refusal(cfg, "somebox", unlocked)
        self.assertIn("not locked", why)          # CUDA_* env says NVIDIA, two cards: the check applies

    def test_clocks_skipped_with_a_note_when_the_card_count_is_unknown(self):
        why, note = G.clocks_refusal({"exe": "bin/saguaro-qfn", "env": {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}},
                                     "somebox", unlocked)
        self.assertEqual(why, "")
        self.assertIn("skipped", note)

    def test_gpu_count_spellings(self):
        self.assertEqual(G.gpu_count(fake_cfg()), 2)
        self.assertEqual(G.gpu_count({"args": ["--gpus", "4"]}), 4)
        self.assertEqual(G.gpu_count({"args": ["--gpus=3"]}), 3)
        self.assertIsNone(G.gpu_count({"args": ["--gpus"]}))
        self.assertIsNone(G.gpu_count({}))

    # ---------------------------------------------------------------- item 3: every refusal names its fix
    def test_every_refusal_names_its_fix(self):
        self.write_build(marker=None, stamp=None)
        refusals = [
            G.clean_build_refusal(fake_cfg(), self.build),
            G.config_refusal(fake_cfg(turbo={})),
            G.overallocated_health_refusal({"overallocated": True}),
            G.overallocated_health_refusal({"pin_failed": True}),
            G.claim_refusal(self.status, "gate-GS-x"),
            G.clocks_refusal(fake_cfg(), "mangonel", unlocked)[0],
            G.clocks_refusal(fake_cfg(), "mangonel", lambda: (None, "gone"))[0],
        ]
        self.write_build(marker="b" * 32, stamp=THIS)
        refusals.append(G.clean_build_refusal(fake_cfg(), self.build))
        for why in refusals:
            self.assertTrue(why)
            self.assertIn("fix:", why)

    # ---------------------------------------------------------------- the checks' order and the entry
    def test_gs_checks_run_in_order_and_report_every_check(self):
        self.write_build(marker=THIS, stamp=THIS)
        self.status.write_text(f"CLAIM {G.claim_tag('mangonel')}: x\n")
        checks, refusals, notes, tree = G.gs_checks(fake_cfg(), "mangonel", build_dir=self.build,
                                                    status_path=self.status, tree=self.tree, clocks_run=locked_ok)
        self.assertEqual([n for n, _, _ in checks],
                         ["tree stamp", "clean build", "config", "gpu claim", "clock lock"])
        self.assertEqual(refusals, [])
        self.assertEqual(len(notes), 5)
        self.assertEqual(tree, self.tree)   # F1: the resolved stamp comes back to the caller

    def test_gs_checks_keep_going_past_a_refusal(self):
        self.write_build(marker=THIS, stamp=THIS)
        self.status.write_text(f"CLAIM {G.claim_tag('mangonel')}: x\n")
        checks, refusals, _, _ = G.gs_checks(fake_cfg(turbo={}), "mangonel", build_dir=self.build,
                                             status_path=self.status, tree=self.tree, clocks_run=locked_ok)
        self.assertEqual([n for n, ok, _ in checks if not ok], ["config"])
        self.assertEqual([n for n, _ in refusals], ["config"])
    # ------------------------------------------------- p3-force UPDATE 1 (Ken 12-17, VER-4): the running engine's /health
    def test_overallocated_engine_check_runs_only_with_a_health(self):
        """The check reads the RUNNING engine's /health - it runs when the caller names one (a config edited
        after the load leaves the engine over-allocated and the file check cannot see it), and does not run
        when nothing is running (the config check covers the file; the five-check list stays the five-check
        list)."""
        self.write_build(marker=THIS, stamp=THIS)
        self.status.write_text(f"CLAIM {G.claim_tag('mangonel')}: x\n")
        # nothing running: the check does not run - the order and the count stand as they were
        checks, refusals, _, _ = G.gs_checks(fake_cfg(), "mangonel", build_dir=self.build,
                                             status_path=self.status, tree=self.tree, clocks_run=locked_ok)
        self.assertEqual([n for n, _, _ in checks],
                         ["tree stamp", "clean build", "config", "gpu claim", "clock lock"])
        self.assertEqual(refusals, [])
        # a running engine that says the setup is guaranteed: the check runs and passes
        checks, refusals, notes, _ = G.gs_checks(fake_cfg(), "mangonel", build_dir=self.build,
                                                 status_path=self.status, tree=self.tree, clocks_run=locked_ok,
                                                 health={})
        self.assertEqual([n for n, _, _ in checks],
                         ["tree stamp", "clean build", "config", "over-allocated engine", "gpu claim", "clock lock"])
        self.assertEqual(refusals, [])
        self.assertTrue(any(n.startswith("over-allocated engine:") for n in notes))
        # a running engine that says overallocated: the gate refuses it even though the config file is clean
        checks, refusals, _, _ = G.gs_checks(fake_cfg(), "mangonel", build_dir=self.build,
                                             status_path=self.status, tree=self.tree, clocks_run=locked_ok,
                                             health={"overallocated": True})
        self.assertEqual([n for n, ok, _ in checks if not ok], ["over-allocated engine"])
        self.assertEqual([n for n, _ in refusals], ["over-allocated engine"])
        self.assertIn("fix:", refusals[0][1])
        # ... and so one that says pin_failed (UPDATE 1's second fact)
        checks, refusals, _, _ = G.gs_checks(fake_cfg(), "mangonel", build_dir=self.build,
                                             status_path=self.status, tree=self.tree, clocks_run=locked_ok,
                                             health={"pin_failed": True})
        self.assertEqual([n for n, ok, _ in checks if not ok], ["over-allocated engine"])
        self.assertIn("pin_failed", refusals[0][1])

    def test_run_gate_refuses_an_overallocated_engine_over_a_clean_config(self):
        """The entry, end to end with a fake health: a clean config but an over-allocated running engine
        refuses (UPDATE 1, VER-4 - the gate never tests an unguaranteed setup), before any measurement."""
        self.write_build(marker=THIS, stamp=THIS)
        self.status.write_text(f"CLAIM {G.claim_tag('mangonel')}: x\n")
        ok, lines = G.run_gate("GS", "mangonel", self.make_config(), build_dir=str(self.build),
                               status_path=self.status, tree=self.tree, clocks_run=locked_ok,
                               health={"overallocated": True})
        self.assertFalse(ok)
        self.assertTrue(any(l.startswith("REFUSE [over-allocated engine]:") and "fix:" in l for l in lines))
        ok, lines = G.run_gate("GS", "mangonel", self.make_config(), build_dir=str(self.build),
                               status_path=self.status, tree=self.tree, clocks_run=locked_ok,
                               health={"overallocated": False})
        self.assertTrue(ok)

    def make_config(self, **over) -> Path:
        p = WORK / "cfg.json"
        p.write_text(json.dumps(fake_cfg(**over)))
        return p

    def test_run_gate_pass_writes_the_result_json(self):
        self.write_build(marker=THIS, stamp=THIS)
        self.status.write_text(f"CLAIM {G.claim_tag('mangonel')}: x\n")
        out = WORK / "out"
        ok, lines = G.run_gate("GS", "mangonel", self.make_config(), out=out, build_dir=str(self.build),
                               status_path=self.status, tree=self.tree, clocks_run=locked_ok)
        self.assertTrue(ok)
        self.assertTrue(any(l.startswith("PASS: GS on mangonel") and l.endswith("clocks: locked") for l in lines))
        result = json.loads((out / f"gate-GS-mangonel-{G.config_hash(self.make_config())}.json").read_text())
        self.assertEqual(result["verdict"], "PASS")
        self.assertEqual(result["gate"], "GS")
        self.assertEqual(result["host"], "mangonel")
        self.assertEqual(result["engine"], "qfn")
        self.assertEqual(len(result["config"]["sha256"]), 16)
        self.assertEqual(result["tree_stamp"], self.tree)   # F1: the result JSON carries the stamp
        self.assertEqual([c["name"] for c in result["checks"]],
                         ["tree stamp", "clean build", "config", "gpu claim", "clock lock"])

    def test_run_gate_tree_none_resolves_and_records_the_stamp(self):
        # F1 (REVIEW-RESULT): the CLI path (main) passes no tree - the resolved stamp must still land in the
        # result JSON, or a consumer reading result["tree_stamp"] silently gets nothing (PERF-8's audit point).
        real = G.tree_stamp()                        # the checkout's own git-tree hash (CPU-only, in-repo)
        self.write_build(marker=THIS, stamp=THIS)
        self.status.write_text(f"CLAIM {G.claim_tag('mangonel')}: x\n")
        out = WORK / "out-none"
        ok, lines = G.run_gate("GS", "mangonel", self.make_config(), out=out, build_dir=str(self.build),
                               status_path=self.status, tree=None, clocks_run=locked_ok)
        self.assertTrue(ok, lines)
        result = json.loads((out / f"gate-GS-mangonel-{G.config_hash(self.make_config())}.json").read_text())
        self.assertEqual(result["tree_stamp"], real)

    def test_run_gate_pass_line_on_amd_does_not_claim_clocks_verified(self):
        # N2 (REVIEW-RESULT): on mortar the clock check skips with a note - the PASS line must print the note,
        # not "clocks verified".
        self.write_build(marker=THIS, stamp=THIS)
        self.status.write_text(f"CLAIM {G.claim_tag('mortar')}: x\n")
        ok, lines = G.run_gate("GS", "mortar", self.make_config(), out=WORK / "out-amd",
                               build_dir=str(self.build), status_path=self.status, tree=self.tree,
                               clocks_run=locked_ok)
        self.assertTrue(ok)
        pass_line = next(l for l in lines if l.startswith("PASS: GS on mortar"))
        self.assertIn("not NVIDIA", pass_line)
        self.assertNotIn("clocks verified", pass_line)

    def test_run_gate_refusal_writes_nothing(self):
        self.write_build(marker=THIS, stamp=THIS)   # no CLAIM line: the claim refuses
        out = WORK / "out"
        ok, lines = G.run_gate("GS", "mangonel", self.make_config(), out=out, build_dir=str(self.build),
                               status_path=self.status, tree=self.tree, clocks_run=locked_ok)
        self.assertFalse(ok)
        self.assertTrue(any(l.startswith("REFUSE [gpu claim]") and "fix:" in l for l in lines))
        self.assertFalse(out.exists())

    def test_run_gate_dry_run_prints_every_check_and_writes_nothing(self):
        self.write_build(marker=THIS, stamp=THIS)
        self.status.write_text(f"CLAIM {G.claim_tag('somebox')}: x\n")
        out = WORK / "out"
        ok, lines = G.run_gate("GS", "somebox", self.make_config(), out=out, build_dir=str(self.build),
                               status_path=self.status, tree=self.tree, clocks_run=unlocked, dry_run=True)
        self.assertTrue(ok)                      # somebox: the vendor is unknown, the clock check skips (noted)
        for name in ("tree stamp", "clean build", "config", "gpu claim", "clock lock"):
            self.assertTrue(any(l.startswith("  OK") and f"[{name}]" in l for l in lines), name)
        self.assertTrue(any(l.startswith("DRY-RUN: all GS checks pass") for l in lines))
        self.assertFalse(out.exists())

    def test_run_gate_dry_run_would_refuse_exit(self):
        self.write_build(marker=THIS, stamp=THIS)
        self.status.write_text(f"CLAIM {G.claim_tag('mangonel')}: x\n")
        out = WORK / "out"
        ok, lines = G.run_gate("GS", "mangonel", self.make_config(), out=out, build_dir=str(self.build),
                               status_path=self.status, tree=self.tree, clocks_run=unlocked, dry_run=True)
        self.assertFalse(ok)
        self.assertTrue(any(l.startswith("DRY-RUN: the gate would refuse") for l in lines))
        self.assertEqual(sum(1 for l in lines if l.startswith("  REFUSE [clock lock]")), 1)
        self.assertFalse(out.exists())

    def test_g0_g4_folded_in_and_gm_still_pending(self):
        # P1 (PLAN-migration item 14) folded G0-G4 under the entry: they no longer refuse as "not landed yet" -
        # with no gate options they refuse on their own missing inputs or on the GS checks, and GM stays pending.
        for gate in ("G0", "G1", "G2", "G3", "G4"):
            ok, lines = G.run_gate(gate, "mangonel", self.make_config())
            self.assertFalse(ok, gate)
            self.assertFalse(any("not landed yet" in l for l in lines), gate)
            self.assertTrue(any(l.startswith("REFUSE") for l in lines), (gate, lines))
        ok, lines = G.run_gate("GM", "mangonel", self.make_config())
        self.assertFalse(ok)
        self.assertTrue(any(l.startswith("REFUSE: gate GM is not landed yet")
                            and "tools/release_gate.py" in l for l in lines))

    def test_unknown_gate_refuses(self):
        ok, lines = G.run_gate("G9", "mangonel", self.make_config())
        self.assertFalse(ok)
        self.assertTrue(any("unknown gate" in l for l in lines))

    def test_arms_are_recorded_not_used(self):
        self.write_build(marker=THIS, stamp=THIS)
        self.status.write_text(f"CLAIM {G.claim_tag('mangonel')}: x\n")
        ok, lines = G.run_gate("GS", "mangonel", self.make_config(), out=WORK / "out",
                               build_dir=str(self.build), status_path=self.status, tree=self.tree,
                               clocks_run=locked_ok, arms="a,b")
        self.assertTrue(ok)
        self.assertTrue(any("NOTE: --arms a,b" in l for l in lines))

    # ---------------------------------------------------------------- N7: the CLI surface (main/argparse)
    @contextlib.contextmanager
    def fake_status_file(self):
        """Point the module's STATUS_FILE at the scratch fake for the duration - the tests never read or write
        the real /tmp/gpu-status (and the host/config below make the clock check skip, so the real clock
        runner is never called either)."""
        real = G.STATUS_FILE
        G.STATUS_FILE = self.status
        try:
            yield
        finally:
            G.STATUS_FILE = real

    def test_main_pass_writes_the_result_json_with_the_tree_stamp(self):
        # N7 + F1's CLI path: main() passes no tree and the real STATUS_FILE - the result JSON must still carry
        # the stamp gs_checks resolved.
        real = G.tree_stamp()
        self.write_build(marker=THIS, stamp=THIS)
        self.status.write_text(f"CLAIM {G.claim_tag('somebox')}: cli test\n")
        out = WORK / "cli-out"
        with self.fake_status_file(), contextlib.redirect_stdout(io.StringIO()):
            rc = G.main(["tools/gate/run.py", "--gate", "GS", "--host", "somebox",
                         "--config", str(self.make_config()), "--build-dir", str(self.build),
                         "--out", str(out), "--arms", "a,b"])
        self.assertEqual(rc, 0)
        result = json.loads((out / f"gate-GS-somebox-{G.config_hash(self.make_config())}.json").read_text())
        self.assertEqual(result["tree_stamp"], real)
        self.assertEqual(result["verdict"], "PASS")
        self.assertEqual(result["arms"], "a,b")

    def test_main_dry_run_writes_nothing(self):
        real = G.tree_stamp()
        self.write_build(marker=THIS, stamp=THIS)
        self.status.write_text("CLAIM somebox: the caller's own tag (the --claim-tag seam)\n")
        out = WORK / "cli-out"
        with self.fake_status_file(), contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = G.main(["tools/gate/run.py", "--gate", "GS", "--host", "somebox",
                         "--config", str(self.make_config()), "--build-dir", str(self.build),
                         "--out", str(out), "--dry-run", "--claim-tag", "somebox"])
        self.assertEqual(rc, 0)
        self.assertIn("DRY-RUN: all GS checks pass", buf.getvalue())
        self.assertFalse(out.exists())

    def test_main_refusal_exits_one(self):
        real = G.tree_stamp()
        self.write_build(marker=THIS, stamp=THIS)   # no CLAIM line for somebox: the claim refuses
        out = WORK / "cli-out"
        with self.fake_status_file(), contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = G.main(["tools/gate/run.py", "--gate", "GS", "--host", "somebox",
                         "--config", str(self.make_config()), "--build-dir", str(self.build),
                         "--out", str(out)])
        self.assertEqual(rc, 1)
        self.assertIn("REFUSE [gpu claim]", buf.getvalue())
        self.assertFalse(out.exists())

    # ---------------------------------------------------------------- p3-force N2 (nits-checks-141 B3): the CLI's health seam
    def test_main_health_json_runs_the_over_allocated_check(self):
        # the check needed the RUNNING engine's /health and no caller passed it - it never ran; --health-json
        # is the command line's seam, and an overallocated engine refuses over a clean config file.
        self.write_build(marker=THIS, stamp=THIS)
        self.status.write_text(f"CLAIM {G.claim_tag('somebox')}: cli test\n")
        hf = WORK / "health-over.json"
        hf.write_text(json.dumps({"overallocated": True}))
        out = WORK / "cli-out"
        with self.fake_status_file(), contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = G.main(["tools/gate/run.py", "--gate", "GS", "--host", "somebox",
                         "--config", str(self.make_config()), "--build-dir", str(self.build),
                         "--out", str(out), "--health-json", str(hf)])
        self.assertEqual(rc, 1)
        self.assertIn("REFUSE [over-allocated engine]", buf.getvalue())
        self.assertFalse(out.exists())

    def test_main_health_json_clean_passes_and_records_the_check(self):
        self.write_build(marker=THIS, stamp=THIS)
        self.status.write_text(f"CLAIM {G.claim_tag('somebox')}: cli test\n")
        hf = WORK / "health-ok.json"
        hf.write_text(json.dumps({"overallocated": False, "pin_failed": False}))
        out = WORK / "cli-out"
        with self.fake_status_file(), contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = G.main(["tools/gate/run.py", "--gate", "GS", "--host", "somebox",
                         "--config", str(self.make_config()), "--build-dir", str(self.build),
                         "--out", str(out), "--health-json", str(hf)])
        self.assertEqual(rc, 0, buf.getvalue())
        result = json.loads((out / f"gate-GS-somebox-{G.config_hash(self.make_config())}.json").read_text())
        self.assertIn("over-allocated engine", [c["name"] for c in result["checks"]])

    def test_main_health_json_malformed_or_missing_refuses_with_the_fix(self):
        self.write_build(marker=THIS, stamp=THIS)
        self.status.write_text(f"CLAIM {G.claim_tag('somebox')}: cli test\n")
        bad = WORK / "health-bad.json"
        bad.write_text("[1, 2]")                     # a JSON object is what /health answers
        out = WORK / "cli-out"
        for path in (bad, WORK / "health-gone.json"):
            with self.fake_status_file(), contextlib.redirect_stdout(io.StringIO()) as buf:
                rc = G.main(["tools/gate/run.py", "--gate", "GS", "--host", "somebox",
                             "--config", str(self.make_config()), "--build-dir", str(self.build),
                             "--out", str(out), "--health-json", str(path)])
            self.assertEqual(rc, 1)
            self.assertIn("REFUSE [health-json]", buf.getvalue())
            self.assertIn("fix:", buf.getvalue())
            self.assertFalse(out.exists())

    def test_resolve_build_dir(self):
        cfg = fake_cfg()
        self.assertEqual(G.resolve_build_dir(cfg, str(self.build)), self.build)
        self.assertEqual(G.resolve_build_dir(cfg, None), WORK / "bin")
        old = os.environ.get("SAGUARO_TEST_EXE")
        (WORK / "testbuild").mkdir()
        os.environ["SAGUARO_TEST_EXE"] = str(WORK / "testbuild")
        try:
            self.assertEqual(G.resolve_build_dir(cfg, None), WORK / "testbuild")
        finally:
            if old is None:
                del os.environ["SAGUARO_TEST_EXE"]
            else:
                os.environ["SAGUARO_TEST_EXE"] = old
        self.assertEqual(G.resolve_build_dir({"exe": "saguaro-qfn"}, None), ROOT / "build")

    # ---------------------------------------------------------------- PLAN-p2-mac-gate: the mac host entry
    # (PLAN-migration P2 item 10: the Mac in the gate set for QFN from this phase.  The entry is data; these pin
    # its shape, its handoff, its gate rows with reasons, its bars - and that run_gate enforces an N/A row.)
    def test_mac_host_entry_what(self):
        e = G.host_entry("mac")
        self.assertIsNotNone(e)
        self.assertEqual(e["vendor"], "apple")
        what = e["what"]
        self.assertEqual(what["engine"], "qfn")                    # the QFN Metal engine
        self.assertEqual(what["engine_path"], "engines/qfn/metal")
        self.assertEqual(what["exe"], "build-metal/qfn/saguaro-qfn")
        self.assertEqual(what["backend"], "metal")
        self.assertEqual(what["quant"], "UD-IQ3_XXS")              # IQ3_XXS, the plan's quant
        cfg = what["config"]
        self.assertEqual(cfg["max_context"], 524288)               # 512K
        self.assertEqual(cfg["parallel"], 2)                       # parallel 2
        self.assertEqual(cfg["guarantee"], "2 x 512K")             # the production config shape

    def test_mac_handoff_is_local_with_no_ssh(self):
        h = G.host_entry("mac")["handoff"]
        self.assertFalse(h["ssh"])                                 # no ssh: the manager never reaches in
        self.assertIn("locally", h["how"])                         # the Mac runs it locally
        self.assertIn("posts the result file", h["how"])           # and posts the result file back
        self.assertIn("gate-", h["result"])                        # the posted file is the run's result JSON
        self.assertIn("mac", h["result"])

    def test_mac_gates_every_row_listed_with_a_verdict_and_a_reason(self):
        gates = G.host_entry("mac")["gates"]
        self.assertEqual(set(gates), set(G.GATES))                 # nothing left unlisted
        for name, row in gates.items():
            self.assertIn(row[0], ("applies", "na"), name)
            self.assertTrue(row[1].strip(), name)                  # every row carries its reason

    def test_mac_na_rows_are_g0_and_g2_and_name_their_reasons(self):
        gates = G.host_entry("mac")["gates"]
        na = {n for n, (v, _r) in gates.items() if v == "na"}
        self.assertEqual(na, {"G0", "G2"})
        self.assertIn(".nv_fatbin", gates["G0"][1])                # G0's method is the CUDA build's
        self.assertIn("cuobjdump", gates["G0"][1])
        self.assertIn("E1", gates["G2"][1])                        # G2's row applies to E1 engines / HIP QFN
        self.assertIn("parity", gates["G2"][1])                    # the Metal engine's own suite judges it

    def test_mac_bars_for_every_applying_gate(self):
        e = G.host_entry("mac")
        for name, (verdict, _reason) in e["gates"].items():
            if verdict == "applies":
                self.assertIn(name, e["bars"], name)
                self.assertTrue(e["bars"][name].strip(), name)

    def test_mac_entry_consistent_with_the_vendor_and_card_tables(self):
        e = G.host_entry("mac")
        self.assertEqual(G.HOST_VENDORS["mac"], e["vendor"])
        self.assertEqual(G.HOST_CARDS["mac"], 1)

    def test_host_entry_of_an_unlisted_host_is_none(self):
        self.assertIsNone(G.host_entry("somebox"))
        self.assertIsNone(G.host_entry("mangonel"))                # the card boxes' facts live in the harness

    def test_run_gate_refuses_an_na_row_on_the_entrys_host(self):
        # G0 and G2 are N/A on the Mac per the entry: the refusal names the gate, the host and the reason - and
        # carries the fix (the file's refusal convention)
        for gate in ("G0", "G2"):
            ok, lines = G.run_gate(gate, "mac", self.make_config())
            self.assertFalse(ok, (gate, lines))
            self.assertTrue(any(l.startswith(f"REFUSE [{gate}]") and "N/A" in l and "mac" in l for l in lines),
                            (gate, lines))
            self.assertTrue(any(l.startswith(f"REFUSE [{gate}]") and "fix:" in l for l in lines), (gate, lines))
            self.assertIn("cuobjdump" if gate == "G0" else "E1", lines[0])

    def test_run_gate_applies_rows_on_mac_reach_the_gs_checks(self):
        # the host entry's refusal is its N/A rows only: GS on mac runs its checks - the clock check skips with
        # its note (one Apple device, not a multi-card NVIDIA host) and the run passes on a clean build
        self.write_build(marker=THIS, stamp=THIS)
        self.status.write_text(f"CLAIM {G.claim_tag('mac')}: gate run 2026-12-16\n")
        ok, lines = G.run_gate("GS", "mac", self.make_config(), out=WORK / "out-mac", build_dir=str(self.build),
                               status_path=self.status, tree=self.tree)
        self.assertTrue(ok, lines)
        self.assertTrue(any(l.startswith("PASS: GS on mac") for l in lines))
        self.assertTrue(any("not NVIDIA" in l for l in lines))     # the clock note, not a locked-clocks claim

    def test_mac_ci_row_names_the_metal_build(self):
        self.assertIn("macos.yml", G.host_entry("mac")["ci"])


class G1HostRule(unittest.TestCase):
    """G1's run mode hands the batch run.py's host and G1's own prompt set: Paul keeps GPU 1 only, every other
    host runs on the config's gpu list (the 1.4.0 exit: mortar's G1 died on the P40-only guard)."""

    def plan_for(self, host):
        import g1 as M1
        from argparse import Namespace
        inp = M1.inputs({}, host, engine="qfn", build_dir=WORK, out=None, a=Namespace())
        return M1.plan(inp)[0]

    def test_plan_passes_host_and_g1_prompt_set(self):
        for host in ("mangonel", "mortar", "paul", "mac"):
            cmd = self.plan_for(host)
            self.assertEqual(cmd[cmd.index("--host") + 1], host)
            self.assertEqual(cmd[cmd.index("--prompt-set") + 1], "g1")

    def test_g1_fresh_reaches_the_batch(self):
        """PLAN-g1-no-stale-resume: --g1-fresh is the batch's --fresh - start over instead of resuming runs
        another tree, config or build recorded (the 12-22 exit judged beta.16 on beta.10's arm A)."""
        import g1 as M1
        from argparse import Namespace
        plain = M1.plan(M1.inputs({}, "mortar", engine="qfn", build_dir=WORK, out=None,
                                  a=Namespace()))[0]
        self.assertNotIn("--fresh", plain)
        fresh = M1.plan(M1.inputs({}, "mortar", engine="qfn", build_dir=WORK, out=None,
                                  a=Namespace(g1_fresh=True)))[0]
        self.assertIn("--fresh", fresh)

    def test_a_fresh_run_is_recorded_in_the_measure(self):
        import g1 as M1
        line = {"arm": "A", "run": 1, "probes": [{"p": p, "sha": "s", "text": "t"} for p in M1.PROMPTS]}
        for fresh, want in ((True, True), (False, False)):
            td = WORK / ("g1-fresh-%s" % fresh)
            if td.exists():
                shutil.rmtree(td)
            td.mkdir(parents=True)
            self.addCleanup(shutil.rmtree, td, True)

            def runner(cmd, env=None):
                (td / "g1").mkdir(exist_ok=True)
                (td / "g1" / "runs.jsonl").write_text(json.dumps(line) + "\n")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            inp = {"mode": "run", "host": "mortar", "runs": None, "maxt": None, "arms": "", "fresh": fresh}
            _ok, _detail, measure = M1.run(inp, runner=runner, out=td, cfg_path="c.json")
            self.assertEqual(measure["fresh"], want)

    def test_batch_guard_per_host(self):
        sys.path.insert(0, str(HERE.parent / "card_tests"))
        import p40_repeatability as B
        self.assertEqual(B.gpu_guard({"gpu": [0]}, 1, False, False, host="mortar"), "")
        self.assertEqual(B.gpu_guard({"gpu": [0, 1, 2, 3]}, 1, False, False, host="mangonel"), "")
        with self.assertRaises(SystemExit):
            B.gpu_guard({"gpu": [0]}, 1, False, False, host="paul")

    def test_a_stopped_batch_fails(self):
        """beta.10's P3 exit: arm B stopped the batch (exit 1) and G1 PASSED on arm A's cells alone."""
        import g1 as M1
        import tempfile
        from types import SimpleNamespace
        line = {"arm": "A", "run": 1, "probes": [{"p": p, "sha": "s", "text": "t"} for p in M1.PROMPTS]}
        for rc, want in ((1, False), (0, True)):
            with tempfile.TemporaryDirectory() as td:
                def runner(cmd, env=None):
                    (Path(td) / "g1" / "runs.jsonl").write_text(json.dumps(line) + "\n")
                    return SimpleNamespace(returncode=rc, stdout="", stderr="")
                inp = {"mode": "run", "host": "mangonel", "runs": None, "maxt": None, "arms": ""}
                ok, detail, _m = M1.run(inp, runner=runner, out=Path(td), cfg_path="c.json")
                self.assertEqual(ok, want, detail)
                if not want:
                    self.assertIn("exited 1", detail)


class HoldWiring(unittest.TestCase):
    """PLAN-bench-hold-unloaded step 2: the --hold-unloaded wiring of run_gate.  The fronting server is the
    FAKE HTTP server of tools/gate/test_hold_unloaded.py (127.0.0.1, no card, no real llama-swap): the card
    hold (PLAN card-hold: a production start refuses while the measurement runs) and the pre-unload wrap the
    measuring gates' run, a model loaded at the end marks the run "disturbed" in the result JSON, a quiet run is
    not, and a malformed spec refuses BEFORE anything runs.  The hold lives in this test's own file."""

    def setUp(self):
        if WORK.exists():
            shutil.rmtree(WORK)
        (WORK / "bin").mkdir(parents=True)
        self.tree = "a" * 40
        self.build = WORK / "build"
        self.build.mkdir()
        self.status = WORK / "gpu-status"
        stamp = this_stamp()                        # the stock build's record of this tree
        BS.write_stamp(self.build / "saguaro-qfn.stamp", "saguaro-qfn", {}, stamp)
        BS.write_clean_marker(self.build, "saguaro-qfn", stamp)
        self.status.write_text(f"CLAIM {G.claim_tag('somebox', 'G3')}: hold wiring test\n")
        from test_hold_unloaded import KEY
        self.keyfile = WORK / "key"
        self.keyfile.write_text(KEY + "\n")         # the fake front's own key
        self.hold_file = WORK / "cards.hold.d"        # (the card hold: this test's file, never the box's)
        env = mock.patch.dict(os.environ, {HOLD.CH.DIR_ENV: str(self.hold_file)})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(HOLD.CH.TOKEN_ENV, None)

    def tearDown(self):
        shutil.rmtree(WORK, ignore_errors=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(WORK, ignore_errors=True)

    def make_config(self) -> Path:
        p = WORK / "cfg.json"
        p.write_text(json.dumps(fake_cfg()))
        return p

    def g3_args(self):
        return Namespace(g3_baseline="v1.3.10", g3_tolerance=0.05, g3_rounds=2, g3_lines=None)

    def runner(self, on_call=None):
        calls = []

        def run(cmd, env=None, timeout=None):
            calls.append(cmd)
            if on_call is not None:
                on_call()
            return SimpleNamespace(returncode=0, stdout="decode 55.3 vs 56.0 -1.2%\n", stderr="")
        return run, calls

    def hold_spec(self, swap):
        from test_hold_unloaded import MODEL
        return f"{swap.url},{MODEL},{self.keyfile}"

    def test_a_g3_run_holds_the_model_unloaded_and_a_reloaded_one_marks_the_run_disturbed(self):
        from test_hold_unloaded import FakeSwap
        swap = FakeSwap()
        self.addCleanup(swap.stop)
        held = []

        def reload_during():
            # mid-measurement: a production start refuses (the card hold), the measurement's own passes
            held.append(HOLD.CH.check_start(None, env={HOLD.CH.DIR_ENV: str(self.hold_file)})[0])
            held.append(HOLD.CH.check_start(None)[0])
            swap.reload()                           # a production that does not read the hold came back

        run, calls = self.runner(on_call=reload_during)
        out = WORK / "out"
        ok, lines = G.run_gate("G3", "somebox", self.make_config(), out=out, build_dir=str(self.build),
                               status_path=self.status, tree=self.tree, runner=run, gate_args=self.g3_args(),
                               hold_unloaded=self.hold_spec(swap), hold_interval=0.05)
        self.assertTrue(ok, lines)
        self.assertTrue(calls)                      # the measurement ran
        result = json.loads((out / f"gate-G3-somebox-{G.config_hash(self.make_config())}.json").read_text())
        hu = result["hold_unloaded"]
        self.assertEqual(hu["model"], "Qwen4-35B-A3B-UD-Q4_K_XL")
        self.assertEqual(hu["keyfile"], str(self.keyfile))
        self.assertTrue(hu["disturbed"])
        self.assertTrue(any(e["action"] == "unload[pre]" for e in hu["events"]))
        self.assertTrue(any(e["action"] == "running[end]" for e in hu["events"]))
        self.assertTrue(all("t" in e for e in hu["events"]))     # each event logged with its time
        self.assertTrue(any("disturbed" in ln for ln in lines))
        self.assertFalse(swap.loaded)               # the end unloaded it; nothing reloaded it
        self.assertIn("cards held for testing by gate --hold-unloaded", held[0])
        self.assertIsNone(held[1])
        self.assertFalse(HOLD.CH.hold_files(self.hold_file))   # released at the end

    def test_a_quiet_g3_run_is_not_disturbed(self):
        from test_hold_unloaded import FakeSwap
        swap = FakeSwap()
        self.addCleanup(swap.stop)
        run, calls = self.runner()
        out = WORK / "out"
        ok, lines = G.run_gate("G3", "somebox", self.make_config(), out=out, build_dir=str(self.build),
                               status_path=self.status, tree=self.tree, runner=run, gate_args=self.g3_args(),
                               hold_unloaded=self.hold_spec(swap), hold_interval=0.05)
        self.assertTrue(ok, lines)
        result = json.loads((out / f"gate-G3-somebox-{G.config_hash(self.make_config())}.json").read_text())
        hu = result["hold_unloaded"]
        self.assertFalse(hu["disturbed"])
        self.assertFalse(any(e["action"] == "running[end]" for e in hu["events"]))
        self.assertFalse(any("disturbed" in ln for ln in lines))

    def test_a_malformed_spec_or_a_missing_keyfile_refuses_before_anything_runs(self):
        from test_hold_unloaded import FakeSwap, MODEL
        swap = FakeSwap()
        self.addCleanup(swap.stop)
        run, calls = self.runner(on_call=lambda: self.fail("the runner ran on a refused spec"))
        for bad in ("bad", f"{swap.url},{MODEL}", f"{swap.url},{MODEL},{WORK / 'missing'}"):
            ok, lines = G.run_gate("G3", "somebox", self.make_config(), out=WORK / "out-ref",
                                   build_dir=str(self.build), status_path=self.status, tree=self.tree,
                                   runner=run, gate_args=self.g3_args(), hold_unloaded=bad)
            self.assertFalse(ok)
            self.assertTrue(lines[0].startswith("REFUSE [hold-unloaded]"), lines)
        self.assertEqual(calls, [])
        self.assertFalse((WORK / "out-ref").exists())          # a refusal writes no result JSON

    def test_dry_run_with_a_hold_touches_nothing(self):
        from test_hold_unloaded import FakeSwap
        swap = FakeSwap()
        self.addCleanup(swap.stop)
        run, calls = self.runner(on_call=lambda: self.fail("the runner ran on a dry run"))
        ok, lines = G.run_gate("G3", "somebox", self.make_config(), out=WORK / "out-dry",
                               build_dir=str(self.build), status_path=self.status, tree=self.tree,
                               runner=run, gate_args=self.g3_args(), hold_unloaded=self.hold_spec(swap),
                               dry_run=True)
        self.assertTrue(ok, lines)
        self.assertTrue(any("hold-unloaded" in ln for ln in lines))
        self.assertEqual(calls, [])
        self.assertEqual(swap.requests, [])            # no pre-unload: the hold runs only for real
        self.assertFalse(HOLD.CH.hold_files(self.hold_file))      # and no card hold
        self.assertFalse((WORK / "out-dry").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)