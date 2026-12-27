#!/usr/bin/env python3
"""tools/card_tests/rc2_window/test_window.py - the whole window runner walked on THIS box, with no card:
a fake server (fakes.py fake_server: the HTTP shapes cardrun speaks, the done line in the engine log) and a
fake ctest (fakes.py fake_ctest) stand in for the model host and the device tests.

Pinned here (PLAN-rc2-window-scripts.md's "Test" line, and PLAN-rc2-window-faster.md's "Tests" line): the
whole runner goes through - every step, the resumable results.jsonl, the per-step logs, the summary table -
including a FAILING step (a fake ctest that fails), a TIMEOUT (a hanging fake server ends at the step's
limit and its process group is stopped, own pids only) and a RESTART IN THE MIDDLE (the runner is killed
mid-step; the restart skips the finished step and finishes the rest).  Plus the guard's two refusals (the
cards not held by us, the clock lock not taken), the "not here yet" file (a GGUF off disk is not a
failure), the summary's verdict rule (a switch that answers differently or is slower ships "turn OFF by
default"), and the faster window's five items: --plan (the plan's loads are exactly the loads the run
starts), the shared default arm (a switch whose real default IS one of its arms loads that side once, off
the model's default load - and an unverifiable claim loads both sides), the drift pair (a gain inside the
two default loads' difference ships "not decided", never "faster"), the resume per file, the per-file and
per-arm limits, and the two files that load at once (never a timed number).

Nothing touches a GPU: the test's PATH names no nvidia-smi / rocm-smi (the busy sampler reads "none"), the
clock lock is `true`, the card hold lives in the test's own SAGUARO_HOLD_DIR under scratch/.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import loads as L  # noqa: E402
import window as W  # noqa: E402

WINDOW = str(HERE / "window.py")
FAKES = str(HERE / "fakes.py")
SCRATCH = ROOT / "scratch" / "rc2_window_tests"


def wait_for(path: Path, timeout: float = 30.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if path.exists():
            return True
        time.sleep(0.1)
    return False


class WindowCase(unittest.TestCase):
    def setUp(self):
        self.name = self.id().split(".")[-1]
        self.dir = SCRATCH / self.name
        if self.dir.exists():
            shutil.rmtree(self.dir)
        self.dir.mkdir(parents=True)
        (self.dir / "holds").mkdir()
        (self.dir / "build").mkdir()
        fakebin = self.dir / "bin"
        fakebin.mkdir()
        for tool in ("true", "false", "sleep", "cat"):
            real = shutil.which(tool)
            if real:
                (fakebin / tool).symlink_to(real)
        self.env = dict(os.environ)
        self.env["SAGUARO_HOLD_DIR"] = str(self.dir / "holds")
        self.env["SAGUARO_HOLD_TOKEN"] = ""
        self.env.pop("SAGUARO_HOLD_TOKEN")
        self.env["PATH"] = str(fakebin)
        self.nc_file = self.dir / "nc-primary.gguf"
        self.nc_file.write_bytes(b"not a real gguf, only a file on disk")
        self.gl_file = self.dir / "gl-primary.gguf"
        self.gl_file.write_bytes(b"not a real gguf, only a file on disk")
        self.nc_cfg = self.dir / "nc.json"
        self.nc_cfg.write_text(json.dumps({"exe": "saguaro-model-fake",
                                           "args": ["--serve", "--model", "placeholder.gguf"]}))
        self.gl_cfg = self.dir / "gl.json"
        self.gl_cfg.write_text(json.dumps({"exe": "saguaro-model-fake",
                                           "args": ["--serve", "--model", "placeholder.gguf"]}))
        self.out = self.dir / "out"
        self.switches = self.dir / "switches.json"
        self.switches.write_text(json.dumps([
            {"model": "nc", "item": "FAKE_SWITCH",
             "off": {"env": {"FAKE_ARM": "off", "FAKE_ANSWER": "same", "FAKE_DELAY": "0"}},
             "on": {"env": {"FAKE_ARM": "on", "FAKE_ANSWER": "same", "FAKE_DELAY": "0"}},
             "reload": True}]))
        self.layouts = self.dir / "layouts.json"
        self.layouts.write_text(json.dumps([
            {"name": "default", "chats": [1, 2]},
            {"name": "tp2x2", "chats": [1, 2], "keys": {"layout": "tp-stages"}}]))

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def server_cmd(self, extra=()) -> str:
        return (f"{sys.executable} {FAKES} fake_server --port {{port}} --engine-log {{log}} "
                "--config {config} "
                "--answer-from-env FAKE_ANSWER --tok-delay-from-env FAKE_DELAY "
                "--completion-tokens 8 --lifetime 120 " + " ".join(extra))

    def base_args(self, extra=()) -> list:
        return [sys.executable, WINDOW,
                "--nc-config", str(self.nc_cfg), "--gl-config", str(self.gl_cfg),
                "--build-dir", str(self.dir / "build"),
                "--nc-files", str(self.nc_file), str(self.dir / "nc-missing.gguf"),
                "--gl-files", str(self.gl_file),
                "--out", str(self.out),
                "--switches", str(self.switches), "--layouts", str(self.layouts),
                "--ctest-bin", f"{sys.executable} {FAKES} fake_ctest",
                "--clocks-cmd", "true",
                "--server-cmd", self.server_cmd(),
                "--measure-tokens", "8", "--measure-rounds", "1",
                "--answer-tokens", "8",
                "--load-timeout", "30", "--ask-timeout", "30"] + list(extra)

    def run_runner(self, extra=(), expect=None, timeout=240):
        p = subprocess.run(self.base_args(extra), env=self.env, capture_output=True, text=True,
                           timeout=timeout, cwd=str(ROOT))
        if expect is not None:
            self.assertEqual(p.returncode, expect, f"rc {p.returncode}\nstdout:\n{p.stdout}\nstderr:\n{p.stderr}")
        return p

    def results(self) -> list:
        path = self.out / "results.jsonl"
        if not path.is_file():
            return []
        return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]

    def by_step(self) -> dict:
        return {r["step"]: r for r in self.results()}

    def plan(self, extra=()) -> list:
        a = W.parse_args(self.base_args(extra)[2:])
        return L.plan_for(a)

    def records(self) -> list:
        d = self.out / "shared"
        return sorted(q.stem for q in d.glob("*.json")) if d.is_dir() else []

    def record(self, key: str) -> dict:
        return json.loads((self.out / "shared" / f"{key}.json").read_text())


class TestFullRun(WindowCase):
    def test_the_whole_runner_goes_through(self):
        p = self.run_runner(expect=0)
        done = self.by_step()
        self.assertEqual(set(done), {"device-parity", "files-load", "switches", "layouts", "glimmer"})
        for name, r in done.items():
            self.assertEqual(r["status"], "pass", f"{name}: {r}")
        files = {e["file"]: e["status"] for e in done["files-load"]["files"]}
        self.assertEqual(files[str(self.nc_file)], "pass")
        self.assertEqual(files[str(self.dir / "nc-missing.gguf")], "not-here")
        self.assertEqual(files[str(self.gl_file)], "pass")
        self.assertTrue((self.out / "answers" / "nemochonk-nc-primary.txt").is_file())
        self.assertTrue((self.out / "answers" / "glimmer-gl-primary.txt").is_file())
        self.assertTrue((self.out / "logs" / "switches.log").is_file())
        sw = done["switches"]["switches"][0]
        self.assertTrue(sw["identical"])
        # the verdict must follow the recorded numbers (both fakes run at the same speed, so which side
        # measures faster is wall-time noise - the rule itself is pinned deterministically by TestVerdicts)
        if sw["on"] is not None and sw["off"] and sw["on"] < sw["off"]:
            self.assertEqual(sw["verdict"], "turn OFF by default")
        else:
            self.assertEqual(sw["verdict"], "ON by default")
        gl = done["glimmer"]
        self.assertEqual([v["rows"] for v in gl["verify_rows"]], [4, 8, 16])
        self.assertTrue(all(v["done"] for v in gl["verify_rows"]))
        self.assertTrue(gl["drafted_vs_undrafted"]["identical"])
        self.assertEqual([c["chats"] for c in gl["chats"]], [1, 2])
        lay = done["layouts"]["layouts"]
        self.assertEqual([r["item"] for r in lay], ["nc:default", "nc:tp2x2"])
        for r in lay:
            self.assertEqual(len(r["loads"]), 2, "two loads each (PLAN-speed-matrix-141's step 2)")
            kinds = [(x["kind"], x.get("chats"), x.get("tokens"))
                     for ld in r["loads"] for x in ld["rows"]]
            self.assertEqual(kinds, [("decode", 1, None), ("decode", 2, None),
                                     ("read", None, 2048), ("read", None, 8192)] * 2,
                             "each load: one chat, two chats, a 2K and an 8K read")
            self.assertIsNotNone(r["ms_step"], "the step's ms come off the engine's done line")
            self.assertIsNotNone(r["drafter"], "the drafter acceptance comes off the done line too")
        self.assertTrue(lay[1]["identical"], "the texts must compare per text, not list-to-list")
        self.assertEqual(lay[0]["off"], lay[0]["on"], "the baseline row carries itself as off")
        self.assertEqual(lay[0]["change_pct"], 0.0)
        self.assertEqual(lay[0]["verdict"], "OK")
        summary = (self.out / "summary.md").read_text()
        base_line = next(ln for ln in summary.splitlines() if ln.startswith("| nc:default |"))
        self.assertNotIn("None", base_line, "the baseline row must not render as Nones")
        self.assertTrue((self.out / "summary.md").is_file())
        self.assertIn("| item | off | on | change % | identical? | verdict |",
                      (self.out / "summary.md").read_text())
        # the plan's loads are exactly the loads the run started: one record per planned load, no more
        loads = self.plan()
        self.assertEqual(self.records(), sorted(l["key"] for l in loads),
                         "every planned load ran once and every record it wrote is its own")
        # PLAN-speed-matrix-141's step 4: the table at the end - the best setup on this run's machine and
        # what each switch is worth there
        self.assertIn("## the matrix - quad", summary)
        self.assertIn("best setup on quad:", summary)
        self.assertTrue(any(ln.startswith("| nc:") and "| pass |" in ln for ln in summary.splitlines()),
                        "the matrix lists every layout arm with its status")
        self.assertIn("what each switch is worth on quad:", summary)
        # the manager's ruling (PLAN-speed-matrix-141, 12-24): "launches a step" is not measured by the
        # harness - the column stays null with its reason, and the table names the profiler figure as the
        # source (no launch counter goes into the engine)
        for r in lay:
            self.assertIsNone(r["launches_per_step"])
            self.assertIn("NEXT-nc-speed", r["launches_why"])
        self.assertIn("ref/NEXT-nc-speed.md", summary)


class TestFailingStep(WindowCase):
    def test_a_failing_ctest_step_is_recorded_and_the_run_goes_on(self):
        p = self.run_runner(["--steps", "1,2",
                             "--ctest-bin", f"{sys.executable} {FAKES} fake_ctest --rc 8 --fail glimmer_kernel_test"],
                            expect=1)
        done = self.by_step()
        self.assertEqual(done["device-parity"]["status"], "fail")
        self.assertEqual(done["files-load"]["status"], "pass")
        tails = "\n".join(ln for r in done["device-parity"]["runs"] for ln in (r.get("tail") or []))
        self.assertIn("1 tests failed", tails)


class TestTimeout(WindowCase):
    def test_a_hanging_step_ends_at_its_limit_and_its_group_is_stopped(self):
        cmd = self.base_args(["--steps", "switches", "--limit", "switches=4",
                              "--server-cmd", self.server_cmd(["--hang"])])
        t0 = time.monotonic()
        proc = subprocess.run(cmd, env=self.env, capture_output=True, text=True, timeout=180, cwd=str(ROOT))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertLess(time.monotonic() - t0, 120)
        done = self.by_step()
        self.assertEqual(done["switches"]["status"], "timeout")
        pids = []
        for cfg in (self.out / "switches").rglob("serve.pid"):
            pids.append(int(cfg.read_text().strip()))
        self.assertTrue(pids)
        for pid in pids:
            time.sleep(0.5)
            with self.assertRaises(OSError):
                os.kill(pid, 0)


class TestRestart(WindowCase):
    def test_a_restart_skips_the_finished_step_and_finishes(self):
        slow = self.server_cmd(["--ready-delay", "300"])
        cmd1 = self.base_args(["--steps", "1,3", "--limit", "switches=60",
                               "--server-cmd", slow])
        proc = subprocess.Popen(cmd1, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, cwd=str(ROOT), start_new_session=True)
        try:
            self.assertTrue(wait_for(self.out / "results" / "device-parity.json", 60),
                            "the first step never finished")
            time.sleep(1.0)
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=60)
        finally:
            if proc.poll() is None:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                proc.wait(timeout=30)
        first = self.results()
        self.assertEqual([r["step"] for r in first], ["device-parity"])
        cmd2 = self.base_args(["--steps", "1,3"])
        p2 = subprocess.run(cmd2, env=self.env, capture_output=True, text=True, timeout=240, cwd=str(ROOT))
        self.assertEqual(p2.returncode, 0, p2.stdout + p2.stderr)
        self.assertIn("skip", p2.stdout)
        done = self.results()
        self.assertEqual([r["step"] for r in done], ["device-parity", "switches"])
        self.assertEqual(done[1]["status"], "pass")


class TestGuard(WindowCase):
    def take_foreign_hold(self, token="aabbccddeeff001122"):
        sys.path.insert(0, str(ROOT / "tools"))
        import card_hold as CH
        return CH.take("someone else's window", cards="0,1,2,3", for_s=600, token=token,
                       pid=os.getpid(), env={"SAGUARO_HOLD_DIR": str(self.dir / "holds")})

    def test_the_run_refuses_when_the_cards_are_held_by_someone_else(self):
        self.take_foreign_hold()
        p = self.run_runner(["--steps", "1"], expect=3)
        self.assertIn("not held by us", p.stderr)
        self.assertEqual(self.results(), [])

    def test_the_run_starts_when_the_hold_is_ours(self):
        hold = self.take_foreign_hold()
        self.env["SAGUARO_HOLD_TOKEN"] = hold["token"]
        p = self.run_runner(["--steps", "1"], expect=0)
        self.assertNotIn("not held by us", p.stderr)

    def test_the_run_refuses_when_the_clock_lock_does_not_take(self):
        p = self.run_runner(["--steps", "1", "--clocks-cmd", "false"], expect=3)
        self.assertIn("clock lock", p.stderr)
        p = self.run_runner(["--steps", "1", "--clocks-cmd", "false", "--allow-unlocked-clocks"], expect=0)
        self.assertIn("WARNING", p.stderr)


class TestMachines(WindowCase):
    """PLAN-speed-matrix-141's step 1: the machines (quad / pair / single) and the layout arms of each -
    an arm runs only on its own machine, every result carries the machine."""

    def matrix(self):
        self.layouts.write_text(json.dumps([
            {"name": "q-layers", "machine": "quad", "model": "nc", "chats": [1],
             "keys": {"layout": "layer-split"}},
            {"name": "p-layers", "machine": "pair", "model": "nc", "chats": [1],
             "keys": {"layout": "layer-split"}},
            {"name": "p-tp2", "machine": "pair", "model": "nc", "chats": [1],
             "keys": {"layout": "tp"}},
            {"name": "s", "machine": "single", "model": "nc", "chats": [1]},
            {"name": "any", "chats": [1]}]))

    def test_a_pair_run_takes_only_the_pair_arms(self):
        self.matrix()
        p = self.run_runner(["--steps", "layouts", "--cards", "0,1"], expect=0)
        rows = self.by_step()["layouts"]["layouts"]
        self.assertEqual([r["item"] for r in rows], ["nc:p-layers", "nc:p-tp2", "nc:any"])
        self.assertEqual(self.by_step()["layouts"]["machine"], "pair")
        for r in rows:
            self.assertEqual(r["machine"], "pair")

    def test_a_single_run_takes_only_the_single_arms(self):
        self.matrix()
        self.run_runner(["--steps", "layouts", "--cards", "0"], expect=0)
        rows = self.by_step()["layouts"]["layouts"]
        self.assertEqual([r["item"] for r in rows], ["nc:s", "nc:any"])
        self.assertEqual(self.by_step()["layouts"]["machine"], "single")

    def test_a_quad_run_takes_the_quad_arms(self):
        self.matrix()
        self.run_runner(["--steps", "layouts", "--cards", "0,1,2,3"], expect=0)
        rows = self.by_step()["layouts"]["layouts"]
        self.assertEqual([r["item"] for r in rows], ["nc:q-layers", "nc:any"])
        self.assertEqual(self.by_step()["layouts"]["machine"], "quad")

    def test_machine_can_be_named_against_the_cards(self):
        self.matrix()
        self.run_runner(["--steps", "layouts", "--cards", "0,1", "--machine", "quad"], expect=0)
        rows = self.by_step()["layouts"]["layouts"]
        self.assertEqual([r["item"] for r in rows], ["nc:q-layers", "nc:any"])


class TestLayoutLine(WindowCase):
    """PLAN-speed-matrix-141's step 3: the engine says its layout at load; an arm whose line does not
    match what was asked is NOT-RUN, never a number."""

    def arms(self):
        self.layouts.write_text(json.dumps([
            {"name": "want-tp", "chats": [1], "keys": {"layout": "tp-stages"}},
            {"name": "any", "chats": [1]}]))

    def test_a_line_that_says_another_layout_is_not_run(self):
        self.arms()
        line = "layout: name=single (fake) stages=0:[0]b0-32 head=0 mtp=on ep=on pair-split=on"
        self.run_runner(["--steps", "layouts", "--server-cmd",
                         self.server_cmd([f'--layout-line="{line}"'])], expect=1)
        rows = {r["item"]: r for r in self.by_step()["layouts"]["layouts"]}
        self.assertEqual(rows["nc:want-tp"]["status"], "not-run")
        self.assertIsNone(rows["nc:want-tp"]["tok_s"], "NOT-RUN never carries a number")
        self.assertIn("single", rows["nc:want-tp"]["why"])
        self.assertEqual(rows["nc:any"]["status"], "pass", "the arm the line answers for still measures")

    def test_a_silent_engine_is_not_run(self):
        self.arms()
        self.run_runner(["--steps", "layouts", "--server-cmd",
                         self.server_cmd(["--layout-line="])], expect=1)
        rows = {r["item"]: r for r in self.by_step()["layouts"]["layouts"]}
        for r in rows.values():
            self.assertEqual(r["status"], "not-run")
            self.assertIsNone(r["tok_s"])
        self.assertIn("did not say", rows["nc:any"]["why"])

    def test_a_matching_line_measures(self):
        self.arms()
        self.run_runner(["--steps", "layouts"], expect=0)
        rows = {r["item"]: r for r in self.by_step()["layouts"]["layouts"]}
        self.assertEqual(rows["nc:want-tp"]["status"], "pass")
        self.assertIsNotNone(rows["nc:want-tp"]["tok_s"])

    def test_a_multi_stage_line_is_parsed_stage_by_stage(self):
        """REVIEW-RESULT F3: the real engines print MULTI-stage lines for the tp-stages / tp layouts (NC
        tp-stages on 4 cards: stages=0:[0,1]b0-32tp2;1:[2,3]b33-64tp2; GL tp2x2 likewise, with a drafter=;
        a layer split is four single-card stages) - pin the shape the engine actually prints, not only the
        single-stage line the fake synthesises."""
        sys.path.insert(0, str(HERE))
        import steps
        nc = ("[host]   note: layout: name=tp-stages stages=0:[0,1]b0-32tp2;1:[2,3]b33-64tp2 "
              "head=3 mtp=on ep=off pair-split=off")
        got = steps.parse_layout_line(nc)
        self.assertEqual(got["name"], "tp-stages")
        self.assertEqual(got["stages"], [{"cards": [0, 1], "b0": 0, "b1": 32, "tp": 2},
                                         {"cards": [2, 3], "b0": 33, "b1": 64, "tp": 2}])
        self.assertEqual(got["head"], 3)
        self.assertEqual(got["ep"], "off")
        gl = ("[host]   note: layout: name=tp-stages (mangonel-tp2x2) "
              "stages=0:[0,1]b0-32tp2;1:[2,3]b33-64tp2 head=1 drafter=0")
        got = steps.parse_layout_line(gl)
        self.assertEqual(got["name"], "tp-stages")
        self.assertEqual(got["row"], "mangonel-tp2x2")
        self.assertEqual(len(got["stages"]), 2)
        self.assertEqual(got["drafter"], 0)
        split = ("[host]   note: layout: name=layer-split stages=0:[0]b0-16;1:[1]b17-32;"
                 "2:[2]b33-48;3:[3]b49-64 head=3 mtp=on ep=on pair-split=on")
        got = steps.parse_layout_line(split)
        self.assertEqual([st["cards"] for st in got["stages"]], [[0], [1], [2], [3]])
        self.assertEqual([st["tp"] for st in got["stages"]], [1, 1, 1, 1])
        self.assertEqual([(st["b0"], st["b1"]) for st in got["stages"]],
                         [(0, 16), (17, 32), (33, 48), (49, 64)])


class TestLateDoneLine(WindowCase):
    """REVIEW-RESULT F2: the engine writes its done line as the request ends, so the log can lag the API's
    answer by a moment - the matrix rows poll for the line (wait_done_line, scoped to their own mark) and
    never lose ms a step or the drafter acceptance to that lag."""

    def test_a_done_line_that_lags_the_answer_still_fills_the_row(self):
        self.run_runner(["--steps", "layouts", "--server-cmd",
                         self.server_cmd(["--done-delay", "0.4"])], expect=0)
        rows = self.by_step()["layouts"]["layouts"]
        self.assertTrue(rows)
        for r in rows:
            for ld in r["loads"]:
                for row in ld["rows"]:
                    if row["kind"] == "decode":
                        self.assertIsNotNone(row["ms_step"],
                                             "the done line lagged the answer; the row polls for it")
                        self.assertIsNotNone(row["drafter"], "the drafter acceptance comes off the same line")
                    else:
                        self.assertIsNotNone(row["done"],
                                             "the read's done line lagged the answer; the row polls for it")


class TestVerdicts(WindowCase):
    def test_a_switch_that_answers_differently_or_is_slower_ships_off(self):
        self.switches.write_text(json.dumps([
            {"model": "nc", "item": "DIFFERENT",
             "off": {"env": {"FAKE_ANSWER": "one", "FAKE_DELAY": "0"}},
             "on": {"env": {"FAKE_ANSWER": "two", "FAKE_DELAY": "0"}},
             "reload": True},
            {"model": "nc", "item": "SLOWER",
             "off": {"env": {"FAKE_ANSWER": "same", "FAKE_DELAY": "0"}},
             "on": {"env": {"FAKE_ANSWER": "same", "FAKE_DELAY": "0.05"}},
             "reload": True}]))
        self.run_runner(["--steps", "switches"], expect=0)
        rows = {r["item"]: r for r in self.by_step()["switches"]["switches"]}
        self.assertFalse(rows["nc:DIFFERENT"]["identical"])
        self.assertEqual(rows["nc:DIFFERENT"]["verdict"], "turn OFF by default")
        self.assertTrue(rows["nc:SLOWER"]["identical"])
        self.assertLess(rows["nc:SLOWER"]["on"], rows["nc:SLOWER"]["off"])
        self.assertEqual(rows["nc:SLOWER"]["verdict"], "turn OFF by default")
        summary = (self.out / "summary.md").read_text()
        self.assertIn("turn OFF by default", summary)

    def test_a_layout_arm_that_answered_nothing_is_not_identical(self):
        # REVIEW-RESULT nit 4: an arm whose texts are empty (None/"") must not pass the identical check -
        # that ships the safe "turn OFF by default", never an "OK" for an arm that answered nothing
        self.layouts.write_text(json.dumps([
            {"name": "default", "chats": [1]},
            {"name": "empty", "chats": [1, 2], "env": {"FAKE_ANSWER": ""}}]))
        self.run_runner(["--steps", "4"], expect=0)
        rows = {r["name"]: r for r in self.by_step()["layouts"]["layouts"]}
        self.assertIs(rows["empty"]["identical"], False)
        self.assertEqual(rows["empty"]["verdict"], "turn OFF by default")
        self.assertTrue(rows["default"]["identical"])


class TestSummaryOnly(WindowCase):
    def test_summary_only_rebuilds_without_running(self):
        self.run_runner(["--steps", "1"], expect=0)
        before = self.results()
        (self.out / "summary.md").unlink()
        p = self.run_runner(["--summary-only"], expect=0)
        self.assertEqual(self.results(), before)
        self.assertIn("device-parity: pass", (self.out / "summary.md").read_text())
        self.assertIn("files-load: not run", p.stdout)


# ----------------------------------------------------------------------- PLAN-rc2-window-faster item 1: --plan
class TestPlan(WindowCase):
    def test_the_plan_lists_every_load_with_its_minutes_and_the_total(self):
        p = self.run_runner(["--plan"], expect=0)
        self.assertIn("TOTAL", p.stdout)
        self.assertIn("| # | load | model | cards | measures | min |", p.stdout)
        self.assertIn("min |", p.stdout)
        self.assertEqual(self.results(), [], "--plan runs nothing")
        self.assertFalse((self.out / "shared").exists(), "--plan writes no record")
        self.assertFalse((self.out / "logs").exists(), "--plan starts no step")

    def test_the_plan_minutes_can_be_overridden(self):
        p = self.run_runner(["--plan", "--plan-minutes", "load_nc_min=40"], expect=0)
        self.assertIn("load_nc_min=40", p.stdout)
        bad = self.run_runner(["--plan", "--plan-minutes", "nope=1"], expect=2)
        self.assertIn("nope", bad.stderr)


# --------------------------------------- item 2: one load several measurements; the default arm measured once
class TestSharedDefault(WindowCase):
    CLAIMED = {"model": "nc", "item": "NEMOCHONK_MMVQ_IL",
               "off": {"env": {"NEMOCHONK_MMVQ_IL": "0", "FAKE_DELAY": "0"}},
               "on": {"env": {"NEMOCHONK_MMVQ_IL": "1", "FAKE_DELAY": "0"}},
               "reload": True, "default_arm": "on", "default_value": "1",
               "default_evidence": "models/nemochonk/kernels/mm_il_table.hpp:il_on"}

    def test_the_side_that_is_the_default_rides_the_models_one_default_load(self):
        self.switches.write_text(json.dumps([self.CLAIMED]))
        self.run_runner(["--steps", "3,4"], expect=0)
        self.assertEqual(self.records(), ["nc-default", "nc-default-drift", "nc-layout-default-r1",
                                          "nc-layout-default-r2", "nc-layout-tp2x2-r1", "nc-layout-tp2x2-r2",
                                          "nc-nemochonk_mmvq_il-off"])
        row = self.by_step()["switches"]["switches"][0]
        self.assertEqual(row["default_arm"], "on")
        self.assertEqual(row["sources"]["on"], "nc-default", "the on side is the default load, not its own")
        self.assertEqual(row["sources"]["off"], "nc-nemochonk_mmvq_il-off")
        self.assertTrue(row["identical"])
        self.assertEqual(self.record("nc-default")["default"], True)
        # the layout arms alternate over loads of their own: none rides the default load
        self.assertNotIn("reused", (self.out / "logs" / "layouts.log").read_text())

    def test_the_layout_rounds_alternate(self):
        keys = [l["key"] for l in self.plan(["--steps", "4"])]
        self.assertEqual(keys, ["nc-layout-default-r1", "nc-layout-tp2x2-r1", "nc-layout-tp2x2-r2",
                                "nc-layout-default-r2"])

    def test_an_unverifiable_default_claim_loads_both_sides(self):
        bad = dict(self.CLAIMED, default_evidence="tools/card_tests/rc2_window/layouts.json:1")
        self.switches.write_text(json.dumps([bad]))
        self.run_runner(["--steps", "3"], expect=0)
        self.assertEqual(self.records(), ["nc-nemochonk_mmvq_il-off", "nc-nemochonk_mmvq_il-on"])
        row = self.by_step()["switches"]["switches"][0]
        self.assertIsNone(row["default_arm"])
        self.assertIn("does not name", row["default_why"])

    def test_an_evidence_marker_the_file_does_not_have_loads_both_sides(self):
        # (the marker form's own failure: the file is there, the reader function it names is not)
        bad = dict(self.CLAIMED,
                   default_evidence="models/nemochonk/kernels/mm_il_table.hpp:no_such_reader")
        self.switches.write_text(json.dumps([bad]))
        self.run_runner(["--steps", "3"], expect=0)
        self.assertEqual(self.records(), ["nc-nemochonk_mmvq_il-off", "nc-nemochonk_mmvq_il-on"])
        row = self.by_step()["switches"]["switches"][0]
        self.assertIsNone(row["default_arm"])
        self.assertIn("does not name", row["default_why"])

    def test_a_reload_false_switch_keeps_both_sides_on_two_servers_one_record(self):
        self.switches.write_text(json.dumps([
            {"model": "nc", "item": "LIVE",
             "off": {"env": {"FAKE_ARM": "off", "FAKE_ANSWER": "same"}},
             "on": {"env": {"FAKE_ARM": "on", "FAKE_ANSWER": "same"}}, "reload": False}]))
        self.run_runner(["--steps", "3", "--measure-rounds", "2"], expect=0)
        self.assertEqual(self.records(), ["nc-live-pair"],
                         "one record for the pair: both sides' servers, the rounds interleaved")
        row = self.by_step()["switches"]["switches"][0]
        self.assertEqual(row["sources"], {"off": "nc-live-pair", "on": "nc-live-pair"})
        self.assertEqual(row["off_texts"], 2)
        self.assertEqual(row["on_texts"], 2)
        self.assertTrue(row["identical"])
        self.assertEqual(len(list((self.out / "switches").rglob("serve.pid"))), 2,
                         "two servers up at once - the switch is read at load, so neither side can flip")

    def test_the_shipped_switch_tables_claims_all_hold_in_the_tree(self):
        cfg = {"exe": "x", "args": ["--serve", "--model", "p.gguf"]}
        table = json.loads((HERE / "switches.json").read_text())
        self.assertEqual(len(table), 5)
        for sw in table:
            side, why = L.default_side(sw, cfg)
            self.assertEqual(side, sw["default_arm"], f"{sw['item']}: {why}")

    def test_the_glimmer_draft_width_shares_arms(self):
        # Glimmer's verify16 (draft 16 - 1) IS the drafted arm (draft --draft-width 15): one load
        loads = self.plan(["--steps", "3,4,5"])
        by_what = {}
        for l in loads:
            for role in l["serves"]:
                by_what.setdefault(role.get("what") or role.get("arm"), []).append(l["key"])
        self.assertEqual(by_what.get("default"), ["nc-layout-default-r1", "nc-layout-default-r2"])
        self.assertEqual(by_what.get("drafted"), ["gl-verify16"],
                         "the drafted arm (draft 15) rides the 16-row verify load (draft 16 - 1)")
        self.assertEqual(by_what.get("chats1"), ["gl-verify16"])
        self.assertEqual(by_what.get("verify4"), ["gl-verify4"])


# ------------------------------------------- item 2's drift pair: a gain inside the drift is "not decided"
class TestDrift(WindowCase):
    SWITCH = {"model": "nc", "item": "NEMOCHONK_MMVQ_IL",
              "off": {"env": {"NEMOCHONK_MMVQ_IL": "0", "FAKE_ANSWER": "same", "FAKE_DELAY": "0.002"}},
              "on": {"env": {"NEMOCHONK_MMVQ_IL": "1", "FAKE_ANSWER": "same", "FAKE_DELAY": "0"}},
              "reload": True, "default_arm": "on", "default_value": "1",
              "default_evidence": "models/nemochonk/kernels/mm_il_table.hpp:il_on"}

    def test_a_gain_inside_the_drift_of_the_two_default_loads_ships_not_decided(self):
        self.switches.write_text(json.dumps([self.SWITCH]))
        # the default arm's load carries no env of its own, so the fake's answer comes from the runner's
        # environment: both sides must answer the SAME text - the drift rule only ever touches a row that
        # is identical (a row that answers differently already ships "turn OFF by default")
        self.env["FAKE_ANSWER"] = "same"
        cmd = self.server_cmd(["--out", "{out}", "--slow-out-contains", "default-drift",
                               "--slow-delay", "0.05"])
        self.run_runner(["--steps", "3", "--server-cmd", cmd], expect=0)
        row = self.by_step()["switches"]["switches"][0]
        self.assertTrue(row["identical"], "the scenario: the row's two sides answer the same text")
        self.assertGreater(row["change_pct"], 0, "the row must claim a gain for the rule to bite")
        drift = L.drift_report(L.Book(self.out))["nc"]
        self.assertGreaterEqual(drift["drift_factor"], 1.0 + row["change_pct"] / 100.0,
                                "the box moved more between its two default loads than the row claims")
        self.assertEqual(sorted(self.records()),
                         ["nc-default", "nc-default-drift", "nc-nemochonk_mmvq_il-off"])
        summary = (self.out / "summary.md").read_text()
        line = next(ln for ln in summary.splitlines() if ln.startswith("| nc:NEMOCHONK_MMVQ_IL |"))
        self.assertIn("not decided", line)
        self.assertIn("## the drift pair", summary)

    def test_a_drift_pair_that_never_passes_says_so_in_the_summary(self):
        # REVIEW-RESULT nit 5: a timed-out drift pair used to leave no signal at all - the step passed,
        # the summary showed no drift section, and every gain shipped unguarded in silence
        self.switches.write_text(json.dumps([self.SWITCH]))
        cmd = self.server_cmd(["--out", "{out}", "--hang-out-contains", "default-drift"])
        self.run_runner(["--steps", "3", "--arm-limit", "3", "--server-cmd", cmd], expect=0)
        self.assertEqual(self.records(), ["nc-default", "nc-nemochonk_mmvq_il-off"],
                         "the timed-out drift load writes no record (a fail/timeout record is re-run)")
        summary = (self.out / "summary.md").read_text()
        self.assertIn("## the drift pair", summary)
        self.assertIn("never measured", summary)
        self.assertIn("unguarded", summary)


class TestDriftRule(unittest.TestCase):
    """apply_drift on its own: the rule the summary applies, pinned without a run."""

    ROW = {"item": "nc:X", "model": "nc", "off": 10.0, "on": 10.5, "change_pct": 5.0,
           "verdict": "ON by default"}

    def verdict(self, row, drift):
        return L.apply_drift([row], drift)[0]["verdict"]

    def test_a_gain_inside_the_drift_is_not_decided_and_a_gain_outside_it_stands(self):
        self.assertEqual(self.verdict(self.ROW, {"nc": {"drift_factor": 1.11, "drift_pct": 10.0,
                                                        "identity_same": True}}), "not decided")
        self.assertEqual(self.verdict(self.ROW, {"nc": {"drift_factor": 1.02, "drift_pct": 2.0,
                                                        "identity_same": True}}), "ON by default")
        self.assertEqual(self.verdict(self.ROW, {"nc": {"drift_factor": None, "drift_pct": None,
                                                        "identity_same": True}}), "ON by default")

    def test_only_a_speedup_claim_is_touched_and_a_differing_identity_is_always_not_decided(self):
        slower = dict(self.ROW, change_pct=-20.0, verdict="turn OFF by default")
        self.assertEqual(self.verdict(slower, {"nc": {"drift_factor": 1.5, "drift_pct": -33.0,
                                                      "identity_same": False}}),
                         "turn OFF by default", "the safe direction stands")
        flat = dict(self.ROW, change_pct=0.0, verdict="ON by default")
        self.assertEqual(self.verdict(flat, {"nc": {"drift_factor": 1.5, "drift_pct": -33.0,
                                                    "identity_same": True}}),
                         "ON by default", "no gain claimed, nothing to decide")
        differing = dict(self.ROW, verdict="turn OFF by default", identical=False)
        self.assertEqual(self.verdict(differing, {"nc": {"drift_factor": 1.5, "drift_pct": 33.0,
                                                         "identity_same": True}}),
                         "turn OFF by default", "a row that answers differently already ships off - "
                         "the drift rule never softens it to 'not decided'")
        self.assertEqual(self.verdict(self.ROW, {"nc": {"drift_factor": 1.001, "drift_pct": 0.1,
                                                        "identity_same": False}}), "not decided")
        self.assertEqual(self.verdict(self.ROW, {}), "ON by default", "no default pair, no rule")


class TestResumePerFile(WindowCase):
    def test_a_second_run_loads_only_the_file_the_first_one_did_not(self):
        self.run_runner(["--steps", "2"], expect=0)
        first = {e["file"]: e["status"] for e in self.by_step()["files-load"]["files"]}
        self.assertEqual(first[str(self.dir / "nc-missing.gguf")], "not-here")
        self.assertEqual(self.records(),
                         ["gl-file-gl-primary", "nc-file-nc-missing", "nc-file-nc-primary"])
        # the missing file arrives: the second run loads it and reuses the two records it already has
        (self.dir / "nc-missing.gguf").write_bytes(b"here now")
        p = self.run_runner(["--steps", "2"], expect=0)
        self.assertIn("reused", p.stdout)
        second = {e["file"]: e["status"] for e in self.by_step()["files-load"]["files"]}
        self.assertEqual(second[str(self.dir / "nc-missing.gguf")], "pass")
        self.assertTrue((self.out / "answers" / "nemochonk-nc-missing.txt").is_file())
        self.assertEqual(self.record("nc-file-nc-missing")["status"], "pass")

    def test_force_runs_the_files_again(self):
        self.run_runner(["--steps", "2"], expect=0)
        p = self.run_runner(["--steps", "2", "--force"], expect=0)
        self.assertNotIn("reused", p.stdout)


class TestUnitLimits(WindowCase):
    def test_one_hung_file_costs_that_file_and_the_step_goes_on(self):
        cmd = self.base_args(["--steps", "2", "--file-limit", "2",
                              "--server-cmd", self.server_cmd(["--ready-delay", "300"])])
        t0 = time.monotonic()
        p = subprocess.run(cmd, env=self.env, capture_output=True, text=True, timeout=180, cwd=str(ROOT))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertLess(time.monotonic() - t0, 120)
        entries = self.by_step()["files-load"]["files"]
        self.assertEqual([e["status"] for e in entries], ["not-here", "timeout", "timeout"],
                         "the file that is not here is recorded, the two that hang end at their limit")
        self.assertIn("TIMEOUT", p.stdout)
        for cfg in (self.out / "files-load").rglob("serve.pid"):
            time.sleep(0.3)
            with self.assertRaises(OSError):
                os.kill(int(cfg.read_text().strip()), 0)

    def test_one_hung_arm_costs_that_arm_and_the_step_goes_on(self):
        self.switches.write_text(json.dumps([
            {"model": "nc", "item": "HUNG",
             "off": {"env": {"FAKE_ARM": "off", "FAKE_ANSWER": "same"}},
             "on": {"env": {"FAKE_ARM": "on", "FAKE_ANSWER": "same"}}, "reload": True}]))
        p = self.run_runner(["--steps", "3", "--arm-limit", "2",
                             "--server-cmd", self.server_cmd(["--ready-delay", "300"])], expect=1)
        self.assertIn("TIMEOUT", p.stdout + (self.out / "logs" / "switches.log").read_text())
        rows = self.by_step()["switches"]["switches"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["verdict"], "no measurement", "a side that never answered is no verdict")
        self.assertIsNone(rows[0]["identical"])

    def test_a_finished_load_is_kept_when_a_later_one_times_out(self):
        self.switches.write_text(json.dumps([
            {"model": "nc", "item": "FAST",
             "off": {"env": {"FAKE_ARM": "off", "FAKE_ANSWER": "same"}},
             "on": {"env": {"FAKE_ARM": "on", "FAKE_ANSWER": "same"}}, "reload": True}]))
        hang = self.server_cmd(["--out", "{out}", "--hang-out-contains", "fast-on"])
        self.run_runner(["--steps", "3", "--arm-limit", "3", "--server-cmd", hang], expect=1)
        self.assertEqual(self.records(), ["nc-fast-off"], "the finished load's record is kept")
        self.assertEqual(self.record("nc-fast-off")["status"], "pass")
        p2 = self.run_runner(["--steps", "3"], expect=0)
        self.assertIn("reused", p2.stdout)
        self.assertEqual(self.record("nc-fast-off")["status"], "pass")

    def test_a_dead_lane_fails_the_step_instead_of_truncating(self):
        # REVIEW-RESULT finding 2: a lane thread that died (e.g. the timeout path racing the other lane's
        # _live mutation) used to leave the step "pass" with the lane's remaining files skipped silently;
        # run_lanes now re-raises, so the step fails
        import steps as S
        run = S.Run.__new__(S.Run)
        seen = []

        def lane(step, loads, sink):
            seen.append(loads)
            if len(seen) == 1:
                raise RuntimeError("boom")
            sink.append({"key": "y"})

        run.lane = lane
        with self.assertRaises(RuntimeError):
            run.run_lanes("files-load", [{"key": "x"}, {"key": "y"}],
                          [[{"key": "x"}], [{"key": "y"}]])


class TestTwoAtOnce(WindowCase):
    """item 3: two files that fit a card pair load on both card pairs at once - and only there."""

    def test_the_files_that_fit_a_pair_load_on_both_pairs_and_pin_themselves(self):
        big = self.dir / "nc-big.gguf"
        big.write_bytes(b"x" * 1024)
        p = self.run_runner(["--steps", "2", "--nc-files", str(self.nc_file), str(big)], expect=0)
        pins = {}
        for cfg in sorted((self.out / "files-load").rglob("config.json")):
            pins[cfg.parent.name] = json.loads(cfg.read_text()).get("gpu")
        self.assertEqual(len(pins), 3, "all three offered files loaded")
        self.assertEqual(sorted({str(v) for v in pins.values()}), ["[0, 1]", "[2, 3]"],
                         "the two lanes pin the two card pairs")
        self.assertIn("cards 0,1", p.stdout)
        self.assertEqual(self.by_step()["files-load"]["status"], "pass")

    def test_a_file_too_big_for_a_pair_runs_alone_on_every_card(self):
        big = self.dir / "nc-huge.gguf"
        big.write_bytes(b"x" * 4096)
        self.run_runner(["--steps", "2", "--nc-files", str(self.nc_file), str(big),
                         "--pair-fit-gb", "0.0000001"], expect=0)
        cfg = json.loads((self.out / "files-load" / "file-nc-huge" / "config.json").read_text())
        self.assertIsNone(cfg.get("gpu"), "a file too big for a pair is not pinned to a pair")

    def test_no_speed_number_is_ever_measured_two_at_a_time(self):
        # the switch, layout and Glimmer steps run one load at a time: their records carry no card pin and
        # the runner starts one server per load (a second one beside it would move the number)
        self.run_runner(["--steps", "3"], expect=0)
        for cfg in (self.out / "switches").rglob("config.json"):
            self.assertIsNone(json.loads(cfg.read_text()).get("gpu"))
        self.assertEqual(len(list((self.out / "switches").rglob("serve.pid"))), 2,
                         "one server per load, none beside it")


class TestLanesKeepEveryFile(WindowCase):
    """REVIEW-RESULT finding 1: lanes() placed only the files a card PAIR took - every other fitting file
    (a one-file batch, a box with fewer than four cards, fitting indices with no even index) vanished from
    the run with no lane, no record and a "pass" step.  Every present offered file must land in exactly one
    lane: pairing promotes files, it never filters them."""

    def present_and_args(self, extra=()):
        a = W.parse_args(self.base_args(extra)[2:])
        loads = L.plan_for(a)
        return [l for l in loads if l["role"]["kind"] == "file" and l.get("present")], a

    def assert_every_file_in_one_lane(self, present, a):
        lane_lists = L.lanes(present, a)
        seen = [l["key"] for ln in lane_lists for l in ln]
        self.assertEqual(sorted(seen), sorted(l["key"] for l in present),
                         "every present offered file is in exactly one lane - none dropped, none doubled")
        self.assertEqual(len(seen), len(set(seen)))
        return lane_lists

    def test_one_present_file_on_four_cards_is_not_dropped(self):
        present, a = self.present_and_args(["--nc-files", str(self.nc_file), "--gl-files"])
        self.assertEqual([l["key"] for l in present], ["nc-file-nc-primary"],
                         "the scenario: a batch with exactly one file present")
        self.assert_every_file_in_one_lane(present, a)

    def test_fewer_than_four_cards_runs_every_file_alone(self):
        present, a = self.present_and_args(["--cards", "0,1"])
        lane_lists = self.assert_every_file_in_one_lane(present, a)
        self.assertTrue(all(l.get("cards") is None for ln in lane_lists for l in ln),
                        "no pairing with fewer than four cards - and no file dropped")

    def test_fits_with_no_even_index_are_not_dropped(self):
        # four present files, only the ODD indices fit a pair: the pairing branch's lane_a is empty, so the
        # old code dropped both fitting files (neither in rest nor in a lane)
        big_a = self.dir / "nc-big-a.gguf"
        big_a.write_bytes(b"x" * 40960)
        big_b = self.dir / "gl-big-b.gguf"
        big_b.write_bytes(b"x" * 40960)
        present, a = self.present_and_args(["--nc-files", str(big_a), str(self.nc_file),
                                            "--gl-files", str(big_b), str(self.gl_file),
                                            "--pair-fit-gb", "0.00001"])
        self.assertEqual([l["key"] for l in present],
                         ["nc-file-nc-big-a", "nc-file-nc-primary", "gl-file-gl-big-b", "gl-file-gl-primary"])
        lane_lists = self.assert_every_file_in_one_lane(present, a)
        self.assertTrue(all(l.get("cards") is None for ln in lane_lists for l in ln),
                        "a fitting file pairing could not place runs alone, it is not dropped")

    def test_a_one_file_batch_end_to_end_records_and_answers_it(self):
        # the review's end-to-end probe: one present file, four cards - the old run "pass"ed with no
        # records and a restart skipped the step, so the file was never loaded, ever
        self.run_runner(["--steps", "2", "--nc-files", str(self.nc_file), "--gl-files"], expect=0)
        done = self.by_step()["files-load"]
        self.assertEqual({e["file"]: e["status"] for e in done["files"]}, {str(self.nc_file): "pass"})
        self.assertEqual(self.records(), ["nc-file-nc-primary"])
        self.assertEqual(self.record("nc-file-nc-primary")["status"], "pass")
        self.assertTrue((self.out / "answers" / "nemochonk-nc-primary.txt").is_file())


class WindowsAbsentSignals(unittest.TestCase):
    """The runner's stop machinery where Windows has none of it (signal.SIGHUP, os.killpg, signal.SIGKILL):
    _on_term and _end_child must not die on the missing attributes.  Simulated here on any platform by
    taking them away for the duration of the test."""

    def setUp(self):
        sys.path.insert(0, str(HERE))
        import window
        self.window = window

    def test_on_term_registers_sigterm_and_skips_a_missing_sighup(self):
        sighup = getattr(signal, "SIGHUP", None)
        if sighup is not None:
            del signal.SIGHUP
        term = signal.getsignal(signal.SIGTERM)
        try:
            self.window._on_term(self.window._worker_term)
            self.assertIs(signal.getsignal(signal.SIGTERM), self.window._worker_term)
        finally:
            signal.signal(signal.SIGTERM, term if term is not None else signal.SIG_DFL)
            if sighup is not None:
                signal.SIGHUP = sighup

    def test_end_child_ends_a_live_child_without_killpg(self):
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        killpg, getpgid = os.killpg, os.getpgid
        del os.killpg
        del os.getpgid
        try:
            self.window._end_child(p)
            p.wait(timeout=30)
            self.assertIsNotNone(p.poll())          # (the child was ended by the stop)
        finally:
            os.killpg, os.getpgid = killpg, getpgid


if __name__ == "__main__":
    unittest.main(verbosity=2)