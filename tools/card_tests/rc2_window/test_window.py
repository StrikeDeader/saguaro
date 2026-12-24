#!/usr/bin/env python3
"""tools/card_tests/rc2_window/test_window.py - the whole window runner walked on THIS box, with no card:
a fake server (fakes.py fake_server: the HTTP shapes cardrun speaks, the done line in the engine log) and a
fake ctest (fakes.py fake_ctest) stand in for the model host and the device tests.

Pinned here (PLAN-rc2-window-scripts.md's "Test" line): the whole runner goes through - every step, the
resumable results.jsonl, the per-step logs, the summary table - including a FAILING step (a fake ctest that
fails), a TIMEOUT (a hanging fake server ends at the step's limit and its process group is stopped, own pids
only) and a RESTART IN THE MIDDLE (the runner is killed mid-step; the restart skips the finished step and
finishes the rest).  Plus the guard's two refusals (the cards not held by us, the clock lock not taken), the
"not here" file (a GGUF off disk is not a failure), and the summary's verdict rule (a switch that answers
differently or is slower ships "turn OFF by default").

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
             "off": {"env": {"FAKE_ANSWER": "same", "FAKE_DELAY": "0"}},
             "on": {"env": {"FAKE_ANSWER": "same", "FAKE_DELAY": "0"}},
             "reload": True}]))
        self.layouts = self.dir / "layouts.json"
        self.layouts.write_text(json.dumps([
            {"name": "default", "chats": [1]},
            {"name": "tp2x2", "chats": [1, 2], "keys": {"layout": "tp-stages"}}]))

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def server_cmd(self, extra=()) -> str:
        return (f"{sys.executable} {FAKES} fake_server --port {{port}} --engine-log {{log}} "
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
        self.assertEqual([len(x["texts"]) for x in lay[1]["arms"]], [1, 2],
                         "the 2-chat arm must actually run two chats")
        self.assertTrue(lay[1]["identical"], "the 2-chat arm's texts must compare per text, not list-to-list")
        self.assertEqual(lay[0]["off"], lay[0]["on"], "the baseline row carries itself as off")
        self.assertEqual(lay[0]["change_pct"], 0.0)
        self.assertEqual(lay[0]["verdict"], "OK")
        summary = (self.out / "summary.md").read_text()
        base_line = next(ln for ln in summary.splitlines() if ln.startswith("| nc:default |"))
        self.assertNotIn("None", base_line, "the baseline row must not render as Nones")
        self.assertTrue((self.out / "summary.md").is_file())
        self.assertIn("| item | off | on | change % | identical? | verdict |",
                      (self.out / "summary.md").read_text())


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
        cmd = self.base_args(["--steps", "switches", "--limit", "switches=8",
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


class TestSummaryOnly(WindowCase):
    def test_summary_only_rebuilds_without_running(self):
        self.run_runner(["--steps", "1"], expect=0)
        before = self.results()
        (self.out / "summary.md").unlink()
        p = self.run_runner(["--summary-only"], expect=0)
        self.assertEqual(self.results(), before)
        self.assertIn("device-parity: pass", (self.out / "summary.md").read_text())
        self.assertIn("files-load: not run", p.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)