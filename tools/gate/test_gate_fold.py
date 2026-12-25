#!/usr/bin/env python3
"""tools/gate/test_gate_fold.py - PLAN-p1-gate-fold item 3: the CPU tests of the G0-G4 fold - argument parsing,
each gate's pass/fail rule on RECORDED sample results, and the result JSON's shape.  No card, no model, no server,
no subprocess: every gate module's rule is the pure decision between its inputs, the recorded samples stand in
for the tools' output (a runs.jsonl, compare lines, KL numbers, section hashes, step exit codes), and the entry's
runner is a fake that records what it was asked - so a test can prove the judge modes and the refusals never run
anything.

What is pinned (PLAN item 3, ARCH 15.1):
  * the CLI surface: --engine and every gate's own options parse; a gate runs through main() end to end in
    judge mode;
  * G0: equal sections + kernel list pass; a differing, a missing or a kernel-list difference fails and names it;
  * G1: every cell identical and the fixed prompt set (short, 32k, 120k, picture) covered passes; a differing
    cell, a missing prompt or an empty batch fails and names it;
  * G2: the bar (kl <= max(1.5x floor, 1e-3 nats)) passes within and fails beyond; CHECK/FAIL verdict words are
    read out of the tools' lines and CHECK is not a pass; a family without a runner is refused with the fix;
  * G3: the compare line parses to arms; within tolerance passes, beyond fails naming the worst arm; empty fails;
    the PERF-3 arms today's tools do not measure are reported, never passed silently;
  * G4: every step's rc == 0 passes; a failure names step, rule tag and rc; mortar-pressure runs only on mortar
    or when named; an unknown step name is refused with the fix; the steps' own session saves go when the step
    ends (PLAN-g4-pressure-cleanup: run() sweeps every step's folder after it, --keep-work rides through to the
    shell steps and stands the sweep down);
  * the entry: the GS checks run BEFORE any measurement (a GS refusal means the runner is never called and no
    result JSON is written); a measured gate answers with one verdict line and a result JSON carrying gate, host,
    engine, rule, the config sha256, the tree stamp, the GS checks and the measurement - PASS or FAIL;
  * the clean-build check binds only the gates that report numbers (GS, G2, G3 - PERF-8: a number only from a
    known build): G0/G1/G4 run without it, the check listed as "not a timing gate" in the result JSON (PLAN
    gate-run-preflight item 2);
  * --engine names the engine in the result JSON; the build-dir files are the exe target's
    (<BUILD>/saguaro-qfn.stamp + .clean, as the stock build writes them).

    /opt/llm/saguaro/.venv/bin/python tools/gate/test_gate_fold.py    (or python3; stdlib only)"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as G  # noqa: E402
import g0 as M0  # noqa: E402
import g1 as M1  # noqa: E402
import g2 as M2  # noqa: E402
import g3 as M3  # noqa: E402
import g4 as M4  # noqa: E402
import build_stamp as BS  # noqa: E402  (run.py put tools/ on the path)

ROOT = HERE.parents[1]
WORK = ROOT / "scratch" / f"gate-fold-tests-{os.getpid()}"


class FakeRunner:
    """The runner seam: records every command, answers with a canned result.  A test that expects NOTHING to run
    passes exploding=False and any call fails the test."""

    def __init__(self, results=None, exploding=False):
        self.calls = []
        self.results = results or {}
        self.exploding = exploding

    def __call__(self, cmd, env=None, timeout=None):
        self.calls.append(([str(c) for c in cmd], dict(env or {})))
        if self.exploding:
            raise AssertionError(f"the runner was called but nothing should run: {cmd}")
        joined = " ".join(str(c) for c in cmd)
        for key, r in self.results.items():
            if key in joined:
                return r
        return SimpleNamespace(returncode=0, stdout="", stderr="")


_STAMP = []


def this_stamp() -> str:
    if not _STAMP:
        _STAMP.append(BS.compute_stamp(G.ROOT, "saguaro-qfn", {}))
    return _STAMP[0]


def fake_cfg(**over) -> dict:
    cfg = {"exe": str(WORK / "bin" / "saguaro-qfn"), "gpu": [0, 1]}
    cfg.update(over)
    return cfg


class GateFoldTest(unittest.TestCase):
    def setUp(self):
        if WORK.exists():
            shutil.rmtree(WORK)
        (WORK / "bin").mkdir(parents=True)
        self.tree = G.tree_stamp()               # the checkout's own git-tree hash (CPU-only, in-repo)
        self.build = WORK / "build"
        self.build.mkdir()
        self.status = WORK / "gpu-status"
        stamp = this_stamp()                                     # the stock build's record of this tree
        BS.write_stamp(self.build / "saguaro-qfn.stamp", "saguaro-qfn", {}, stamp)
        BS.write_clean_marker(self.build, "saguaro-qfn", stamp)
        self.status.write_text("".join(f"CLAIM {G.claim_tag('somebox', g)}: gate-fold test\n"
                                       for g in ("GS", "G0", "G1", "G2", "G3", "G4")))

    def tearDown(self):
        shutil.rmtree(WORK, ignore_errors=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(WORK, ignore_errors=True)

    def make_config(self, **over) -> Path:
        p = WORK / "cfg.json"
        p.write_text(json.dumps(fake_cfg(**over)))
        return p

    @contextlib.contextmanager
    def fake_status_file(self):
        real = G.STATUS_FILE
        G.STATUS_FILE = self.status
        try:
            yield
        finally:
            G.STATUS_FILE = real

    def gs_pass(self, gate="GS", **kw):
        """run_gate with the GS checks passing (the setUp's marker/stamp/claim + somebox's clock skip)."""
        return G.run_gate(gate, "somebox", self.make_config(), build_dir=str(self.build),
                          status_path=self.status, tree=self.tree, **kw)


    # ---------------------------------------------------------------- argument parsing (PLAN item 3)
    def test_engine_override_names_the_engine_everywhere(self):
        self.assertEqual(G.engine_of(fake_cfg(), "myengine"), "myengine")
        self.assertEqual(G.engine_of(fake_cfg()), "qfn")
        ok, lines = self.gs_pass(engine="myengine", out=WORK / "out-eng")
        self.assertTrue(ok, lines)
        result = json.loads((WORK / "out-eng" / f"gate-GS-somebox-{G.config_hash(self.make_config())}.json")
                            .read_text())
        self.assertEqual(result["engine"], "myengine")
        self.assertTrue(any(l.startswith("PASS: GS on somebox") for l in lines))

    def test_main_g2_judge_end_to_end(self):
        kl = WORK / "kl.json"
        kl.write_text(json.dumps({"kl_mean": 0.001, "floor_mean": 0.0008}))
        out = WORK / "out"
        with self.fake_status_file(), contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = G.main(["tools/gate/run.py", "--gate", "G2", "--host", "somebox",
                         "--config", str(self.make_config()), "--engine", "qfn",
                         "--build-dir", str(self.build),
                         "--g2-kl-json", str(kl), "--out", str(out)])
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertIn("PASS: G2 on somebox", buf.getvalue())
        result = json.loads((out / f"gate-G2-somebox-{G.config_hash(self.make_config())}.json").read_text())
        self.assertEqual(result["engine"], "qfn")

    def test_every_gate_module_adds_its_options(self):
        import argparse
        ap = argparse.ArgumentParser()
        for mod in (M0, M1, M2, M3, M4):
            mod.add_args(ap)
        text = ap.format_help()
        for flag in ("--g0-base", "--g1-runs-jsonl", "--g1-fresh", "--g2-kl-json", "--g3-baseline", "--g4-only"):
            self.assertIn(flag, text)

    # ---------------------------------------------------------------- G0: the eq-compare rule
    def g0_rec(self, section_delta=None, kernel_delta=False, drop=None):
        secs = {".text": "a" * 64, ".rodata": "b" * 64, ".nv_fatbin": "c" * 64}
        base = {"path": "base/saguaro-qfn", "sections": dict(secs), "kernels": ["k1.elf", "k2.elf"]}
        cand = {"path": "cand/saguaro-qfn", "sections": dict(secs), "kernels": ["k1.elf", "k2.elf"]}
        if section_delta:
            cand["sections"][".text"] = "d" * 64
        if kernel_delta:
            cand["kernels"] = ["k1.elf", "k3.elf"]
        if drop:
            cand["sections"].pop(drop)
        return {"base": base, "cand": cand}

    def test_g0_equal_passes(self):
        ok, detail = M0.pass_rule(self.g0_rec())
        self.assertTrue(ok)
        self.assertIn("byte-equal", detail)

    def test_g0_differing_section_fails_and_names_it(self):
        ok, detail = M0.pass_rule(self.g0_rec(section_delta=True))
        self.assertFalse(ok)
        self.assertIn(".text", detail)

    def test_g0_missing_section_fails(self):
        ok, detail = M0.pass_rule(self.g0_rec(drop=".nv_fatbin"))
        self.assertFalse(ok)
        self.assertIn(".nv_fatbin", detail)
        self.assertIn("candidate", detail)

    def test_g0_kernel_list_difference_fails(self):
        ok, detail = M0.pass_rule(self.g0_rec(kernel_delta=True))
        self.assertFalse(ok)
        self.assertIn("kernel lists differ", detail)

    def test_g0_load_cmp_rejects_a_half_record(self):
        p = WORK / "cmp.json"
        p.write_text(json.dumps({"base": {}}))
        with self.assertRaises(ValueError):
            M0.load_cmp(p)

    def test_g0_section_sha_reads_a_zero_byte_extraction_as_absent(self):
        # (int-14a H2 / p1-gate-fold MEDIUM-1: objcopy exits 0 with a 0-byte file for a section the binary
        #  does not have (measured: binutils 2.44), so the empty file's sha256 made a section missing on
        #  BOTH sides read as byte-equal - the missing-section detection never fired in run mode)
        d = WORK / "g0-section-sha"
        d.mkdir(parents=True, exist_ok=True)

        def fake_objcopy(cmd):
            Path(cmd[-1]).write_bytes(b"" if ".absent" in cmd[3] else b"\x7f\x45\x4c\x46")
            return SimpleNamespace(returncode=0)

        self.assertIsNone(M0.section_sha(fake_objcopy, Path("base.bin"), ".absent", d))
        self.assertIsNotNone(M0.section_sha(fake_objcopy, Path("base.bin"), ".text", d))

    def test_g0_missing_section_on_both_sides_fails(self):
        # p1-gate-fold MEDIUM-1: objcopy exits 0 with an EMPTY file for a section that is not there, so two
        # builds missing the same section used to compare "byte-equal"; a missing section fails the rule on
        # either side, both included (the measurement records None for it now - see the seams test below).
        rec = self.g0_rec()
        rec["base"]["sections"][".nv_fatbin"] = None
        rec["cand"]["sections"][".nv_fatbin"] = None
        ok, detail = M0.pass_rule(rec)
        self.assertFalse(ok)
        self.assertIn(".nv_fatbin", detail)
        self.assertIn("missing", detail)

    def test_g0_kernel_lister_failure_fails_not_equals(self):
        # p1-gate-fold MEDIUM-1: a lister failing on BOTH sides used to compare equal as "0 kernel entries
        # equal"; a null kernel list (the lister did not answer) fails on either side.
        rec = self.g0_rec()
        rec["base"]["kernels"] = None
        rec["cand"]["kernels"] = None
        ok, detail = M0.pass_rule(rec)
        self.assertFalse(ok)
        self.assertIn("kernel list is missing", detail)
        rec = self.g0_rec()
        rec["cand"]["kernels"] = None
        ok, detail = M0.pass_rule(rec)
        self.assertFalse(ok)
        self.assertIn("candidate", detail)

    def test_g0_measurement_seams_read_the_tools_not_the_exit_code(self):
        """p1-gate-fold MEDIUM-1 at the measurement's two seams: objcopy's exit-0 empty file for a section
        that is not there records None (never the empty bytes' sha two sides "share"), and a failing lister
        records None (never [] two sides "match" with)."""
        import tempfile
        tmp = Path(tempfile.mkdtemp(dir=str(WORK)))
        binary = tmp / "saguaro-qfn"
        binary.write_bytes(b"\x7fELF fake")

        def objcopy_missing(cmd):          # objcopy's real shape for a section that is not in the binary
            Path(cmd[-1]).write_bytes(b"")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        def objcopy_real(cmd):             # a section that IS there: its bytes land in dest
            Path(cmd[-1]).write_bytes(b"\xc3\x28")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        def lister_fail(cmd):
            return SimpleNamespace(returncode=1, stdout="", stderr="boom")

        def lister_ok(cmd):
            return SimpleNamespace(returncode=0, stdout="k2.elf\nk1.elf\n", stderr="")

        self.assertIsNone(M0.section_sha(objcopy_missing, binary, ".nv_fatbin", tmp))
        self.assertEqual(M0.section_sha(objcopy_real, binary, ".text", tmp),
                         hashlib.sha256(b"\xc3\x28").hexdigest())
        self.assertIsNone(M0.kernels(lister_fail, binary))
        self.assertEqual(M0.kernels(lister_ok, binary), ["k1.elf", "k2.elf"])

    # ---------------------------------------------------------------- G1: the greedy-identical rule
    def g1_line(self, arm, run_i, prompt, sha, text="hello"):
        return {"arm": arm, "run": run_i,
                "probes": [{"p": prompt, "text": text, "sha": sha, "tokens": 5, "finish": "stop"}]}

    def g1_runs(self, differ=None, drop_prompt=None):
        runs = []
        for i in range(2):
            for prompt in M1.PROMPTS:
                if drop_prompt and prompt == drop_prompt:
                    continue
                sha = "f" * 16
                text = "hello"
                if differ == (i, prompt):
                    sha, text = "e" * 16, "hellp"
                runs.append(self.g1_line("C", i, prompt, sha, text))
        return runs

    def test_g1_all_identical_and_covered_passes(self):
        ok, detail = M1.judge(self.g1_runs())
        self.assertTrue(ok, detail)
        self.assertIn("identical", detail)

    def test_g1_differing_cell_fails_and_names_it(self):
        ok, detail = M1.judge(self.g1_runs(differ=(1, "32k")))
        self.assertFalse(ok)
        self.assertIn("NOT identical", detail)
        self.assertIn("32k", detail)

    def test_g1_missing_prompt_of_the_set_fails(self):
        ok, detail = M1.judge(self.g1_runs(drop_prompt="picture"))
        self.assertFalse(ok)
        self.assertIn("picture", detail)

    def test_g1_empty_batch_fails(self):
        ok, detail = M1.judge([])
        self.assertFalse(ok)
        self.assertIn("no probe lines", detail)

    def test_g1_judge_mode_through_run_gate(self):
        runs = WORK / "runs.jsonl"
        runs.write_text("".join(json.dumps(r) + "\n" for r in self.g1_runs()))
        ok, lines = self.gs_pass("G1", out=WORK / "out", gate_args=Namespace(g1_runs_jsonl=str(runs)),
                                 runner=FakeRunner(exploding=True))
        self.assertTrue(ok, lines)
        result = json.loads((WORK / "out" / f"gate-G1-somebox-{G.config_hash(self.make_config())}.json").read_text())
        self.assertEqual(result["measure"]["lines"], 8)
        self.assertTrue(any(l.startswith("PASS: G1 on somebox") for l in lines))

    # ---------------------------------------------------------------- G2: the KL bar
    def test_g2_bar_within_passes_beyond_fails(self):
        ok, _ = M2.pass_rule(0.001, 0.0008)
        self.assertTrue(ok)
        ok, detail = M2.pass_rule(0.02, 0.0008)
        self.assertFalse(ok)
        self.assertIn("BEYOND", detail)

    def test_g2_tiny_floor_uses_the_nat_floor(self):
        ok, detail = M2.pass_rule(0.0005, 0.0)
        self.assertTrue(ok)
        self.assertTrue("1e-3" in detail or "0.001" in detail)
        ok, _ = M2.pass_rule(0.002, 0.0)
        self.assertFalse(ok)

    def test_g2_verdict_word_out_of_the_tools_lines(self):
        self.assertEqual(M2.verdict_word("PASS: mean KL 0.001 within"), "PASS")
        self.assertEqual(M2.verdict_word("verdict: CHECK (bar: 1.5 x the floor's mean KL, or 1e-3 nats)"), "CHECK")
        self.assertEqual(M2.verdict_word("FAIL: prompts diverged"), "FAIL")
        self.assertIsNone(M2.verdict_word("no verdict here"))

    def test_g2_check_is_not_a_pass(self):
        kl = WORK / "kl.json"
        kl.write_text(json.dumps({"kl_mean": 0.9, "floor_mean": 0.0008}))
        ok, lines = self.gs_pass("G2", out=WORK / "out", gate_args=Namespace(g2_kl_json=str(kl)),
                                 runner=FakeRunner(exploding=True))
        self.assertFalse(ok)
        self.assertTrue(any(l.startswith("FAIL: G2 on somebox") for l in lines))

    def test_g2_family_without_a_runner_is_refused_with_the_fix(self):
        for engine in ("glm", "minimax", "ik2"):   # the .sh is DS4's own (it refuses other engines); minimax has none
            with self.assertRaises(ValueError) as cm:
                M2.inputs(fake_cfg(), "somebox", engine=engine, build_dir=self.build, out=None,
                          a=Namespace(g2_kl_json=None, g2_ref=None, g2_test=None, g2_floor=None, g2_bar_ratio=1.5))
            self.assertIn("fix:", str(cm.exception))

    def test_g2_qfn_without_dumps_is_refused_with_the_fix(self):
        with self.assertRaises(ValueError) as cm:
            M2.inputs(fake_cfg(), "somebox", engine="qfn", build_dir=self.build, out=None,
                      a=Namespace(g2_kl_json=None, g2_ref=None, g2_test=None, g2_floor=None, g2_bar_ratio=1.5))
        self.assertIn("--g2-ref", str(cm.exception))
        self.assertIn("fix:", str(cm.exception))

    def test_g2_ds4_asks_the_floor_in_the_same_session(self):
        inp = M2.inputs(fake_cfg(), "mortar", engine="deepseek", build_dir=self.build, out=None,
                        a=Namespace(g2_kl_json=None, g2_ref=None, g2_test=None, g2_floor=None, g2_bar_ratio=1.5))
        self.assertEqual(inp["mode"], "ds4")
        self.assertEqual(M2.DS4_ARMS, "off floor on")

    # ---------------------------------------------------------------- G3: the speed rule
    COMPARE_LINE = ("compare v1.3.11 vs v1.3.10 | exact: identical | decode 55.3 vs 56.0 -1.2% | "
                    "2K 900 vs 910 -1.1% | 8K 850 vs 860 -1.2%")

    def test_g3_compare_line_parses_to_arms(self):
        rows = M3.parse_lines(self.COMPARE_LINE)
        self.assertEqual([r["arm"] for r in rows], ["decode", "2K read", "8K read"])
        self.assertAlmostEqual(rows[0]["pct"], -1.2)
        self.assertEqual(rows[0]["cand"], 55.3)

    def test_g3_within_tolerance_passes(self):
        ok, detail = M3.pass_rule(M3.parse_lines(self.COMPARE_LINE))
        self.assertTrue(ok, detail)

    def test_g3_beyond_tolerance_fails_naming_the_worst_arm(self):
        rows = M3.parse_lines(self.COMPARE_LINE.replace("8K 850 vs 860 -1.2%", "8K 800 vs 860 -7.0%"))
        ok, detail = M3.pass_rule(rows)
        self.assertFalse(ok)
        self.assertIn("8K read", detail)
        self.assertIn("-7.0%", detail)

    def test_g3_empty_rows_fail(self):
        ok, detail = M3.pass_rule([])
        self.assertFalse(ok)
        self.assertIn("nothing was measured", detail)

    def test_g3_uncovered_perf3_arms_are_reported_not_passed(self):
        note = M3.uncovered_note()
        for arm in ("32K read", "TTFT under load", "decode during a 65K read", "resume", "edits"):
            self.assertIn(arm, note)
        self.assertIn("decode 1", " ".join(M3.COVERAGE))

    def test_g3_baseline_required(self):
        with self.assertRaises(ValueError) as cm:
            M3.inputs(fake_cfg(), "somebox", engine="qfn", build_dir=self.build, out=None,
                      a=Namespace(g3_lines=None, g3_baseline=None, g3_tolerance=0.05, g3_rounds=2))
        self.assertIn("--g3-baseline", str(cm.exception))

    def test_g3_judge_mode_through_run_gate(self):
        lines = WORK / "compare.txt"
        lines.write_text(self.COMPARE_LINE + "\n")
        ok, detail_lines = self.gs_pass("G3", out=WORK / "out",
                                        gate_args=Namespace(g3_lines=str(lines), g3_baseline=None,
                                                            g3_tolerance=0.05, g3_rounds=2),
                                        runner=FakeRunner(exploding=True))
        self.assertTrue(ok, detail_lines)
        result = json.loads((WORK / "out" / f"gate-G3-somebox-{G.config_hash(self.make_config())}.json").read_text())
        self.assertEqual(len(result["measure"]["rows"]), 3)
        self.assertIn("32K read", result["measure"]["note"])

    # ---------------------------------------------------------------- G4: the feature steps
    def test_g4_all_steps_zero_passes(self):
        steps = [{"name": n, "rc": 0, "rule": t} for n, _k, _s, t in M4.STEPS]
        ok, detail = M4.pass_rule(steps)
        self.assertTrue(ok, detail)
        self.assertIn("7 step(s) passed", detail)

    def test_g4_one_failure_names_step_rule_and_rc(self):
        steps = [{"name": "pause", "rc": 0, "rule": "SCHED"}, {"name": "save-restore", "rc": 1, "rule": "PERS"}]
        ok, detail = M4.pass_rule(steps)
        self.assertFalse(ok)
        self.assertIn("save-restore", detail)
        self.assertIn("PERS", detail)
        self.assertIn("rc 1", detail)

    def test_g4_not_applicable_step_is_a_skip_not_a_fail(self):
        # b10 on mortar: park-beside declines a qfn config - rc 77 is SKIP, the gate passes on the steps that ran
        steps = [{"name": "pause", "rc": 0, "rule": "SCHED"},
                 {"name": "park-beside", "rc": M4.SKIP_RC, "rule": "SCHED"}]
        ok, detail = M4.pass_rule(steps)
        self.assertTrue(ok, detail)
        self.assertIn("1 step(s) passed (pause)", detail)
        self.assertIn("SKIP (not applicable to this engine): park-beside", detail)
        ok, detail = M4.pass_rule([dict(steps[1])])
        self.assertFalse(ok)                                   # only skips: nothing ran, nothing passed
        steps.append({"name": "layer-pause", "rc": 1, "rule": "SCHED"})
        ok, detail = M4.pass_rule(steps)
        self.assertFalse(ok)
        self.assertIn("layer-pause", detail)

    def test_g4_empty_steps_fail(self):
        ok, detail = M4.pass_rule([])
        self.assertFalse(ok)

    def test_g4_mortar_pressure_only_on_mortar_or_named(self):
        names = [n for n, _k, _s, _t in M4.steps_for("mangonel", "")]
        self.assertNotIn("mortar-pressure", names)
        self.assertIn("mortar-pressure", [n for n, _k, _s, _t in M4.steps_for("mortar", "")])
        self.assertIn("mortar-pressure",
                      [n for n, _k, _s, _t in M4.steps_for("mangonel", "pause,mortar-pressure")])

    def test_g4_unknown_step_refused_with_the_fix(self):
        with self.assertRaises(ValueError) as cm:
            M4.steps_for("mangonel", "pause,nosuchstep")
        self.assertIn("nosuchstep", str(cm.exception))
        self.assertIn("fix:", str(cm.exception))

    def test_g4_judge_mode_through_run_gate(self):
        steps = WORK / "steps.json"
        steps.write_text(json.dumps([{"name": "pause", "rc": 0, "rule": "SCHED"},
                                     {"name": "save-restore", "rc": 0, "rule": "PERS"}]))
        ok, lines = self.gs_pass("G4", out=WORK / "out", gate_args=Namespace(g4_steps_json=str(steps)),
                                 runner=FakeRunner(exploding=True))
        self.assertTrue(ok, lines)
        result = json.loads((WORK / "out" / f"gate-G4-somebox-{G.config_hash(self.make_config())}.json").read_text())
        self.assertEqual(len(result["measure"]["steps"]), 2)

    # ------------------------------- PLAN-g4-pressure-cleanup: a step's own saved conversations go when the
    # step ends (the gate sweeps every step's folder after it - the cardrun steps have no trap of their own, the
    # shell steps' sweep is a no-op backstop), and --keep-work keeps them
    def test_clean_step_sessions_removes_the_saves_and_keeps_the_rest(self):
        d = WORK / "sweep"
        (d / "sessions").mkdir(parents=True)
        (d / "sessions" / "conv.json").write_text("{}")
        (d / "serve.log").write_text("log")          # the logs, the prompts and the JSON stay
        (d / "prompt.txt").write_text("hi")
        self.assertEqual(M4.clean_step_sessions(d), (["sessions"], []))
        self.assertFalse((d / "sessions").exists())
        self.assertTrue((d / "serve.log").exists())
        self.assertTrue((d / "prompt.txt").exists())
        self.assertEqual(M4.clean_step_sessions(WORK / "sweep-missing"), ([], []))   # a folder that is not there

    def test_a_failed_removal_is_recorded_not_silent(self):
        # (PLAN-g4-pressure-cleanup N1: a sessions/ dir that cannot be removed used to vanish - the record
        #  showed sessions_removed: [], indistinguishable from --keep-work)
        d = WORK / "sweep-failed"
        (d / "sessions").mkdir(parents=True)
        orig = M4.shutil.rmtree
        M4.shutil.rmtree = lambda *a, **k: None          # the removal "fails": the dir is still there
        try:
            removed, failed = M4.clean_step_sessions(d)
        finally:
            M4.shutil.rmtree = orig
        self.assertEqual(removed, [])
        self.assertEqual(failed, ["sessions"])           # named in the record, not silent
        self.assertTrue((d / "sessions").exists())       # left for a second look, untouched

    def test_clean_step_sessions_finds_the_arms_nested_session_dirs(self):
        d = WORK / "sweep-nested"                     # park-beside's shape: one sessions/ per arm
        for arm in ("on", "off"):
            (d / arm / "sessions").mkdir(parents=True)
            (d / arm / "sessions" / "conv.json").write_text("{}")
        self.assertEqual(sorted(M4.clean_step_sessions(d)[0]), ["off/sessions", "on/sessions"])
        self.assertFalse((d / "on" / "sessions").exists())
        self.assertFalse((d / "off" / "sessions").exists())

    def test_g4_keep_work_flag_reaches_inputs(self):
        a = Namespace(g4_steps_json=None, g4_only="pause", g4_port_base=8190, keep_work=True)
        self.assertTrue(M4.inputs(fake_cfg(), "mangonel", engine="qfn", build_dir=self.build, out=None,
                                  a=a)["keep_work"])
        a = Namespace(g4_steps_json=None, g4_only="pause", g4_port_base=8190)   # no attribute at all
        self.assertFalse(M4.inputs(fake_cfg(), "mangonel", engine="qfn", build_dir=self.build, out=None,
                                   a=a)["keep_work"])

    def test_g4_keep_work_rides_to_the_shell_steps_not_the_cardrun_ones(self):
        steps = M4.steps_for("mangonel", "pause,layer-pause")        # one cardrun step, one shell step
        inp = {"mode": "run", "steps": steps, "host": "mangonel", "port_base": 8190, "keep_work": True}
        by_name = {c["name"]: c["cmd"] for c in M4.plan(inp, self.make_config(), sys.executable, WORK / "plan")}
        self.assertIn("--keep-work", by_name["layer-pause"])          # the shell step keeps its saves itself
        self.assertNotIn("--keep-work", by_name["pause"])             # the cardrun shape takes no --keep-work
        inp["keep_work"] = False
        by_name = {c["name"]: c["cmd"] for c in M4.plan(inp, self.make_config(), sys.executable, WORK / "plan")}
        self.assertNotIn("--keep-work", by_name["layer-pause"])

    def test_g4_run_sweeps_the_saved_conversations_after_every_step(self):
        class LeavesSaves:
            """A fake runner that leaves saved conversations in the step's --out folder (neither self-cleans, so
            the gate's sweep is what deletes them) and records the commands, so the sweep and the --keep-work
            ride-through can both be read off."""
            def __init__(self):
                self.cmds = []
            def __call__(self, cmd, env=None, timeout=None):
                cmd = [str(c) for c in cmd]
                self.cmds.append(cmd)
                out = Path(cmd[cmd.index("--out") + 1])
                (out / "sessions").mkdir(parents=True, exist_ok=True)
                (out / "sessions" / "conv.json").write_text("{}")
                (out / "prompt.txt").write_text("hi")                 # a log/prompt that must stay
                return SimpleNamespace(returncode=0, stdout="", stderr="")

        steps = M4.steps_for("mangonel", "pause,layer-pause")
        runner = LeavesSaves()
        ok, detail, measure = M4.run({"mode": "run", "steps": steps, "host": "mangonel", "port_base": 8190,
                                      "keep_work": False},
                                     runner=runner, out=WORK / "run-out", cfg_path=self.make_config(),
                                     python=sys.executable)
        self.assertTrue(ok, detail)
        for row in measure["steps"]:
            self.assertFalse((Path(row["out"]) / "sessions").exists(), row["name"])   # the sweep deleted them
            self.assertTrue((Path(row["out"]) / "prompt.txt").exists(), row["name"])  # the prompts stay
            self.assertEqual(row["sessions_removed"], ["sessions"], row["name"])
            self.assertEqual(row["sessions_failed"], [], row["name"])    # (the field is in the record, N1)
        runner = LeavesSaves()
        ok, detail, measure = M4.run({"mode": "run", "steps": steps, "host": "mangonel", "port_base": 8190,
                                      "keep_work": True},
                                     runner=runner, out=WORK / "run-keep", cfg_path=self.make_config(),
                                     python=sys.executable)
        self.assertTrue(ok, detail)
        for row in measure["steps"]:
            self.assertTrue((Path(row["out"]) / "sessions").exists(), row["name"])    # --keep-work: they stay
            self.assertEqual(row["sessions_removed"], [], row["name"])
            self.assertEqual(row["sessions_failed"], [], row["name"])    # (--keep-work removed nothing, failed nothing)
        sh_cmd = next(c for c in runner.cmds if "layer_pause.sh" in " ".join(c))
        py_cmd = next(c for c in runner.cmds if "card_tests/pause.py" in " ".join(c))
        self.assertIn("--keep-work", sh_cmd)                              # the shell step was told to keep
        self.assertNotIn("--keep-work", py_cmd)                           # the cardrun step takes no such flag

    # ---------------------------------------------------------------- the entry: GS first, one verdict, JSON shape
    def test_gs_refusal_means_no_measurement_and_no_json(self):
        self.status.write_text("CLAIM release-gate: someone else\n")   # not this run's claim
        runner = FakeRunner(exploding=True)
        ok, lines = G.run_gate("G4", "somebox", self.make_config(), out=WORK / "out", build_dir=str(self.build),
                               status_path=self.status, tree=self.tree, runner=runner,
                               gate_args=Namespace(g4_steps_json=None, g4_only="", g4_port_base=8190))
        self.assertFalse(ok)
        self.assertTrue(any(l.startswith("REFUSE [gpu claim]") for l in lines))
        self.assertEqual(runner.calls, [])
        self.assertFalse((WORK / "out").exists())

    def test_dry_run_writes_nothing_and_runs_nothing(self):
        lines_file = WORK / "compare.txt"
        lines_file.write_text(self.COMPARE_LINE + "\n")
        ok, lines = self.gs_pass("G3", out=WORK / "out", dry_run=True,
                                 gate_args=Namespace(g3_lines=str(lines_file), g3_baseline=None,
                                                     g3_tolerance=0.05, g3_rounds=2),
                                 runner=FakeRunner(exploding=True))
        self.assertTrue(ok, lines)
        self.assertTrue(any(l.startswith("DRY-RUN: G3 would run") for l in lines))
        self.assertFalse((WORK / "out").exists())

    # p1-gate-fold NIT-1, NIT-2, NIT-4: the gate-entry nits (run.py's dry-run print and inputs error path, g4's
    # scratch fallback).  Each fails on the code as it was before the fix and passes on the fix.
    def test_g4_dry_run_prints_the_cfg_env_of_the_shell_steps(self):
        # NIT-2: g4's shell steps carry CFG= in their env; the dry run prints each step the way a run issues it,
        # so a dropped env would show a command that is not the one run() actually issues
        ok, lines = self.gs_pass("G4", out=WORK / "out-g4dry", dry_run=True,
                                 gate_args=Namespace(g4_steps_json=None, g4_only="", g4_port_base=8190),
                                 runner=FakeRunner(exploding=True))
        self.assertTrue(ok, lines)
        self.assertTrue(any(l.startswith("  plan:") and "CFG=" in l for l in lines), lines)
        self.assertFalse((WORK / "out-g4dry").exists())

    def test_an_input_error_does_not_hide_the_gs_refusals(self):
        # NIT-1: the gate's own inputs erroring must not swallow the GS refusals - the GS checks ran first and
        # their refusals are facts the operator needs, printed before why the gate's inputs were rejected
        self.status.write_text("CLAIM release-gate: someone else\n")   # the gpu claim refuses for somebox
        ok, lines = G.run_gate("G4", "somebox", self.make_config(), out=WORK / "out-nit1",
                               build_dir=str(self.build), status_path=self.status, tree=self.tree,
                               runner=FakeRunner(exploding=True),
                               gate_args=Namespace(g4_steps_json=None, g4_only="no-such-step", g4_port_base=8190))
        self.assertFalse(ok)
        self.assertTrue(any(l.startswith("REFUSE [gpu claim]") for l in lines), lines)        # the GS refusal survives
        self.assertTrue(any(l.startswith("REFUSE [G4]:") and "no-such-step" in l for l in lines), lines)
        self.assertFalse((WORK / "out-nit1").exists())

    def test_g4_plan_with_no_out_falls_back_to_the_repo_scratch(self):
        # NIT-4: with no --out the plan's step folders are under the repo root's scratch/ (the same folder a run()
        # with no --out uses), not a scratch/ beside whatever folder the gate was invoked from
        steps = M4.steps_for("somebox", "pause,layer-pause")
        inp = {"mode": "run", "steps": steps, "host": "somebox", "port_base": 8190, "keep_work": False}
        for c in M4.plan(inp, self.make_config(), sys.executable, None):
            self.assertEqual(Path(c["cmd"][c["cmd"].index("--out") + 1]).parent, ROOT / "scratch" / "gate-g4")

    def test_result_json_shape_of_a_measured_gate(self):
        kl = WORK / "kl.json"
        kl.write_text(json.dumps({"kl_mean": 0.001, "floor_mean": 0.0008}))
        ok, lines = self.gs_pass("G2", out=WORK / "out", gate_args=Namespace(g2_kl_json=str(kl)),
                                 runner=FakeRunner(exploding=True))
        self.assertTrue(ok, lines)
        self.assertEqual(sum(1 for l in lines if l.startswith(("PASS", "FAIL"))), 1)   # one verdict line
        result = json.loads((WORK / "out" / f"gate-G2-somebox-{G.config_hash(self.make_config())}.json").read_text())
        for key in ("gate", "host", "verdict", "engine", "rule", "config", "build_dir", "tree_stamp",
                    "checks", "notes", "measure"):
            self.assertIn(key, result)
        self.assertEqual(result["gate"], "G2")
        self.assertEqual(result["verdict"], "PASS")
        self.assertEqual(result["tree_stamp"], self.tree)
        self.assertEqual(len(result["config"]["sha256"]), 16)
        self.assertEqual([c["name"] for c in result["checks"]],
                         ["tree stamp", "clean build", "config", "gpu claim", "clock lock"])

    def test_missing_gate_inputs_refuse_before_the_gs_checks_measure(self):
        ok, lines = G.run_gate("G0", "somebox", self.make_config(), build_dir=str(self.build),
                               status_path=self.status, tree=self.tree,
                               gate_args=Namespace(g0_base=None, g0_cand=None, g0_sections="", g0_cmp_json=None))
        self.assertFalse(ok)
        self.assertTrue(any(l.startswith("REFUSE [G0]") and "--g0-base" in l for l in lines))

    # ------------------------------- PLAN gate-run-preflight item 2: the clean-build check binds only the
    # gates that report numbers (GS, G2, G3); the behaviour/identity gates run without it
    # - listed as "not a timing gate" in the result JSON, never faked
    def unmark(self):
        BS.drop_clean_marker(self.build, "saguaro-qfn")
        (self.build / "saguaro-qfn.stamp").unlink()

    def test_timing_gates_binding(self):
        self.assertEqual(set(G.TIMING_GATES), {"GS", "G2", "G3"})
        self.unmark()
        for gate, binds in (("GS", True), ("G2", True), ("G3", True), ("G0", False), ("G1", False), ("G4", False)):
            checks, refusals, _, _ = G.gs_checks(fake_cfg(), "somebox", build_dir=self.build,
                                                 status_path=self.status, tree=self.tree, gate=gate)
            cb = next(c for c in checks if c[0] == "clean build")
            if binds:
                self.assertFalse(cb[1], gate)                # the marker is missing: the bound gate refuses
                self.assertEqual([n for n, _ in refusals], ["clean build"], gate)
                self.assertIn("fix:", cb[2], gate)          # ... with its fix
            else:
                self.assertTrue(cb[1], gate)
                self.assertEqual(refusals, [], gate)
                self.assertIn("not a timing gate", cb[2], gate)

    def test_g4_runs_without_a_clean_build_marker(self):
        self.unmark()
        steps = WORK / "steps.json"
        steps.write_text(json.dumps([{"name": "pause", "rc": 0, "rule": "SCHED"}]))
        ok, lines = self.gs_pass("G4", out=WORK / "out-g4", gate_args=Namespace(g4_steps_json=str(steps)),
                                 runner=FakeRunner(exploding=True))
        self.assertTrue(ok, lines)
        result = json.loads((WORK / "out-g4" / f"gate-G4-somebox-{G.config_hash(self.make_config())}.json").read_text())
        cb = next(c for c in result["checks"] if c["name"] == "clean build")
        self.assertTrue(cb["ok"])
        self.assertIn("not a timing gate", cb["detail"])
        self.assertTrue(any(l.startswith("PASS: G4 on somebox") for l in lines))

    def test_g3_reports_numbers_so_it_still_refuses_without_the_marker(self):
        self.unmark()
        lines_f = WORK / "compare.txt"
        lines_f.write_text(self.COMPARE_LINE + "\n")
        ok, lines = self.gs_pass("G3", out=WORK / "out-g3",
                                 gate_args=Namespace(g3_lines=str(lines_f), g3_baseline=None,
                                                     g3_tolerance=0.05, g3_rounds=2),
                                 runner=FakeRunner(exploding=True))
        self.assertFalse(ok)
        self.assertTrue(any(l.startswith("REFUSE [clean build]") and "fix:" in l for l in lines))
        self.assertFalse((WORK / "out-g3").exists())

    def test_g2_reports_numbers_so_it_still_refuses_without_the_marker(self):
        self.unmark()
        kl = WORK / "kl.json"
        kl.write_text(json.dumps({"kl_mean": 0.001, "floor_mean": 0.0008}))
        ok, lines = self.gs_pass("G2", out=WORK / "out-g2", gate_args=Namespace(g2_kl_json=str(kl)),
                                 runner=FakeRunner(exploding=True))
        self.assertFalse(ok)
        self.assertTrue(any(l.startswith("REFUSE [clean build]") for l in lines))
        self.assertFalse((WORK / "out-g2").exists())

    def test_gs_is_the_stamp_gate_so_it_still_refuses_without_the_marker(self):
        self.unmark()
        ok, lines = self.gs_pass("GS", out=WORK / "out-gs")
        self.assertFalse(ok)
        self.assertTrue(any(l.startswith("REFUSE [clean build]") for l in lines))
        self.assertFalse((WORK / "out-gs").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)