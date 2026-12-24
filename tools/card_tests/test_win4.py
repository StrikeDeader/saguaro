#!/usr/bin/env python3
"""tools/card_tests/test_win4.py - the card window's claim race fix and its cleanup, on CPU, with
no card, no server and no GPU (PLAN-harness-flock).

    /opt/llm/saguaro/.venv/bin/python tools/card_tests/test_win4.py

The 12-06 incident: two windows started within seconds and BOTH passed the CLAIM check, because
the check and the write of the CLAIM line were separate steps.  win4.sh does both under
`flock $GPU_STATUS_LOCK` and holds the lock for the whole window.  These tests run two windows
TOGETHER against a status file and a lock file under scratch/ (never the real /tmp ones) and
check what the plan asks:

  * one takes the cards, the other waits - and at no moment are two CLAIM lines in the file
    (the monitor thread counts the peak while both run);
  * with --refuse the second exits 9 NAMING THE HOLDER;
  * --dry makes no systemctl / sudo / clock call at all (a fake bin on PATH logs any that tries);
  * the cleanup trap kills ONLY the 8091-8099 test servers THIS window started (the recorded
    pids die; an unrecorded process on the same box survives), and win4_serve refuses a port
    outside 8091-8099.
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WIN4 = ROOT / "tools" / "card_tests" / "harness" / "win4.sh"


@unittest.skipUnless(shutil.which("flock"), "win4.sh takes its lock with flock(1): none here (macOS has none)")
class Win4Case(unittest.TestCase):
    def setUp(self):
        self.d = ROOT / "scratch" / ("win4-test-%d-%s" % (os.getpid(), self.id().rsplit(".", 1)[-1]))
        if self.d.exists():
            shutil.rmtree(self.d)
        self.d.mkdir(parents=True)
        (self.d / "fakebin").mkdir()
        # a fake bin: any systemctl / sudo / clock call in a --dry window lands here and fails
        for tool in ("systemctl", "sudo", "llm-gpu-clocks", "nvidia-smi"):
            p = self.d / "fakebin" / tool
            p.write_text('#!/bin/sh\necho "%s $@" >> "%s/calls.log"\nexit 1\n' % (tool, self.d))
            p.chmod(0o755)
        self.status = self.d / "gpu-status"
        self.lock = self.d / "gpu-status.lock"
        self.procs = []          # windows started, for tearDown
        self.strays = []         # pids the tests started directly, for tearDown

    def tearDown(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()
        for pid in self.strays:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        for p in self.procs:
            try:
                p.wait(timeout=5)
            except Exception:
                pass
        shutil.rmtree(self.d, ignore_errors=True)

    def env(self, name):
        return dict(os.environ,
                    PATH="%s:%s" % (self.d / "fakebin", os.environ["PATH"]),
                    GPU_STATUS_FILE=str(self.status),
                    GPU_STATUS_LOCK=str(self.lock),
                    WIN_PIDFILE=str(self.d / ("win4-%s.pids" % name)),
                    WIN_WAIT_SECS="1")

    def window(self, name, cmd, extra_env=None, refuse=False):
        env = self.env(name)
        if extra_env:
            env.update(extra_env)
        args = ["bash", str(WIN4), name]
        if refuse:
            args.append("--refuse")
        args += ["--dry", "--"] + cmd
        p = subprocess.Popen(args, env=env, cwd=str(ROOT),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.procs.append(p)
        return p

    def claims(self):
        if not self.status.exists():
            return []
        return [l for l in self.status.read_text().splitlines() if l.startswith("CLAIM win4-")]

    def wait_claim(self, name, timeout=15):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if any(l.startswith("CLAIM win4-%s:" % name) for l in self.claims()):
                return
            time.sleep(0.05)
        self.fail("win4-%s never claimed the cards" % name)

    def assert_no_system_calls(self):
        log = self.d / "calls.log"
        self.assertFalse(log.exists(), "a --dry window called systemctl/sudo/clocks: %s"
                         % (log.read_text() if log.exists() else ""))


class TestClaimRace(Win4Case):
    def test_two_windows_together_one_takes_the_other_waits(self):
        """The plan's test: two windows started together - one takes the cards, the other waits,
        and the status file never carries two CLAIM lines at once (the 12-06 incident)."""
        gate = self.d / "gate"
        outs = {}

        def start(name, hold):
            script = ('until [ -f %s ]; do sleep 0.01; done; '
                      'exec bash %s %s --dry -- sleep %d' % (gate, WIN4, name, hold))
            p = subprocess.Popen(["bash", "-c", script], env=self.env(name), cwd=str(ROOT),
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.procs.append(p)
            return p

        a = start("raceA", 3)
        b = start("raceB", 0)
        time.sleep(0.3)                      # both are up at the gate
        peak = [0]
        stop = [False]

        def monitor():
            while not stop[0]:
                peak[0] = max(peak[0], len(self.claims()))
                time.sleep(0.01)

        m = threading.Thread(target=monitor, daemon=True)
        m.start()
        gate.touch()                         # both windows start within milliseconds of each other
        ao = a.communicate(timeout=60)[0]
        bo = b.communicate(timeout=60)[0]
        stop[0] = True
        m.join(timeout=5)
        self.assertEqual(a.returncode, 0, ao)
        self.assertEqual(b.returncode, 0, bo)
        self.assertEqual(peak[0], 1, "two CLAIM lines were in the file at once (the 12-06 race): %s" % ao + bo)
        waited = [o for o in (ao, bo) if "waiting for the cards" in o]
        self.assertEqual(len(waited), 1, "exactly one window must have waited: %s | %s" % (ao, bo))
        # the holder's line names it; a window that looks mid-claim (lock held, line not written
        # yet) gets the honest placeholder - either way the waiter never takes the cards twice
        self.assertTrue("held by: CLAIM win4-race" in waited[0] or "mid-claim" in waited[0],
                        "the waiter must say who holds the cards: %s" % waited[0])
        self.assert_no_system_calls()
        self.assertEqual(self.claims(), [], "the windows must give the cards back")

    def test_refuse_names_the_holder(self):
        a = self.window("refA", ["sleep", "3"])
        self.wait_claim("refA")
        b = self.window("refB", ["true"], refuse=True)
        bo = b.communicate(timeout=15)[0]
        self.assertEqual(b.returncode, 9, bo)
        self.assertIn("refused", bo)
        self.assertIn("win4-refA", bo, "the refusal must name the holder: %s" % bo)
        a.communicate(timeout=30)
        self.assertEqual(a.returncode, 0)
        self.assert_no_system_calls()
        self.assertEqual(self.claims(), [])

    def test_waiter_takes_the_cards_after_the_holder(self):
        a = self.window("waitA", ["sleep", "2"])
        self.wait_claim("waitA")
        b = self.window("waitB", ["true"])
        bo = b.communicate(timeout=30)[0]
        self.assertEqual(b.returncode, 0, bo)
        self.assertIn("waiting for the cards - held by: CLAIM win4-waitA", bo)
        a.communicate(timeout=30)
        self.assertEqual(a.returncode, 0)
        self.assert_no_system_calls()
        self.assertEqual(self.claims(), [])


class TestCleanup(Win4Case):
    def test_trap_kills_only_the_recorded_server(self):
        """The cleanup trap kills ONLY the 8091-8099 test servers THIS window started: the
        recorded pid dies with the window, an unrecorded process survives it."""
        unrec = self.d / "unrec.pid"
        # both sleeps close the window's stdout: an orphan holding the pipe would keep
        # communicate() waiting for an EOF that only the window's own exit can bring
        script = ('win4_serve 8091 -- bash -c "exec sleep 30 1>&- 2>&-"; '
                  'sleep 30 1>&- 2>&- & echo $! > %s; '
                  'sleep 0.5' % unrec)
        w = self.window("clnA", ["bash", "-c", script])
        out = w.communicate(timeout=30)[0]
        self.assertEqual(w.returncode, 0, out)
        pids = [int(l.split()[0]) for l in (self.d / "win4-clnA.pids").read_text().splitlines() if l.strip()]
        self.assertEqual(len(pids), 1, out)
        unrec_pid = int(unrec.read_text().strip())
        self.strays.append(unrec_pid)
        t0 = time.time()
        while time.time() - t0 < 10:                     # the recorded server must be gone
            try:
                os.kill(pids[0], 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            self.fail("the window's own recorded server (pid %d) survived its cleanup" % pids[0])
        os.kill(unrec_pid, 0)                            # must still be alive (raises if not)
        self.assert_no_system_calls()

    def test_win4_serve_refuses_a_port_outside_8091_8099(self):
        w = self.window("prtA", ["bash", "-c", "win4_serve 8080 -- true; echo rc=$?"])
        out = w.communicate(timeout=30)[0]
        self.assertEqual(w.returncode, 0, out)
        self.assertIn("rc=2", out)
        self.assertIn("8091-8099", out)
        self.assert_no_system_calls()


class TestDry(Win4Case):
    def test_dry_window_claims_and_releases_without_system_calls(self):
        w = self.window("dryA", ["true"])
        out = w.communicate(timeout=30)[0]
        self.assertEqual(w.returncode, 0, out)
        self.assertIn("cards claimed", out)
        self.assertIn("(dry) llama-swap stop skipped", out)
        self.assertIn("(dry) clock lock skipped", out)
        self.assert_no_system_calls()
        self.assertEqual(self.claims(), [])

    def test_unknown_option_is_a_usage_error(self):
        p = subprocess.run(["bash", str(WIN4), "optB", "--nope", "--", "true"],
                           env=self.env("optB"), cwd=str(ROOT), capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn("unknown option", p.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)