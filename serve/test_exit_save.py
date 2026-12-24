"""issue #4: the engine's exit save - its budget, the config key, the supervisor's stop timeout and close()'s waits.

    python -m unittest serve.test_exit_save
"""
from __future__ import annotations

import io
import os
import subprocess
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from unittest import mock

from serve import qfn_engine as QE
from serve import test_models as TM        # (the Served harness: the real server on the mock engine, no GPU)
import serve.server as SV                  # (the line driver: finding 2's guard)


class Budget(unittest.TestCase):
    def test_the_engines_rule(self):
        self.assertEqual(QE.exit_save_budget_s(0), QE.EXIT_SAVE_MIN_S)
        self.assertAlmostEqual(QE.exit_save_budget_s(7.57e9, 1.5e9), 7.57 / 1.5 * 1.5 + 5.0)   # NVMe, measured
        self.assertAlmostEqual(QE.exit_save_budget_s(7.57e9), 7.57e9 / 100e6 * 1.5 + 5.0)        # assumed 100 MB/s
        self.assertEqual(QE.exit_save_budget_s(1e13), QE.EXIT_SAVE_MAX_S)

    def test_release(self):
        self.assertEqual(QE.release_budget_s(0), QE.RELEASE_BASE_S)
        self.assertAlmostEqual(QE.release_budget_s(20 * 2**30), QE.RELEASE_BASE_S + 20 * QE.RELEASE_S_PER_GIB)
        self.assertEqual(QE.release_budget_s(1 << 50), QE.RELEASE_MAX_S)


class ConfigKey(unittest.TestCase):
    def test_auto_and_seconds(self):
        self.assertEqual(QE.exit_save_timeout_arg({"args": []}), [])
        self.assertEqual(QE.exit_save_timeout_arg({"args": [], "exit_save_timeout_s": "auto"}), [])
        self.assertEqual(QE.exit_save_timeout_arg({"args": [], "exit_save_timeout_s": 90}),
                         ["--session-dir-exit-s", "90"])
        self.assertEqual(QE.exit_save_timeout_arg({"args": [], "exit_save_timeout_s": "45.5"}),
                         ["--session-dir-exit-s", "45.5"])
        # the args' own flag wins; a bad value is auto, said once
        self.assertEqual(QE.exit_save_timeout_arg({"args": ["--session-dir-exit-s", "5"], "exit_save_timeout_s": 90}),
                         [])
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(QE.exit_save_timeout_arg({"args": [], "exit_save_timeout_s": "soon"}), [])
        self.assertIn("exit_save_timeout_s", out.getvalue())

    def test_engine_args_carry_it(self):
        a = QE.engine_args({"args": ["--pack", "p"], "exit_save_timeout_s": 120})
        self.assertEqual(a[a.index("--session-dir-exit-s") + 1], "120")
        self.assertNotIn("--session-dir-exit-s", QE.engine_args({"args": ["--pack", "p"]}))


class Supervisor(unittest.TestCase):
    def test_spans(self):
        self.assertEqual(QE.parse_systemd_span("2min"), 120.0)
        self.assertEqual(QE.parse_systemd_span("1min 30s"), 90.0)
        self.assertEqual(QE.parse_systemd_span("90"), 90.0)
        self.assertEqual(QE.parse_systemd_span("500ms"), 0.5)
        self.assertEqual(QE.parse_systemd_span("infinity"), float("inf"))
        self.assertIsNone(QE.parse_systemd_span(""))
        self.assertIsNone(QE.parse_systemd_span("2 fortnights"))

    def test_note_when_too_short(self):
        # Qwen4 at 1M: ~13.8 KB a token -> 14.5 GB at the assumed rate = 222 s, + 30 GiB freed = 40 s
        info = {"kv_bytes_token": "13824", "context": "1048576"}
        note = QE.stop_time_note(info, 30 * 2**30, found=("llama-swap.service", 120.0))
        self.assertIn("llama-swap.service's stop timeout (TimeoutStopSec, 120 s)", note)
        self.assertIn("TimeoutStopSec=300", note)
        self.assertIsNone(QE.stop_time_note(info, 30 * 2**30, found=("saguaro.service", 600.0)))
        self.assertIsNone(QE.stop_time_note(info, 30 * 2**30, found=("saguaro.service", float("inf"))))
        self.assertIsNone(QE.stop_time_note({}, 0, found=("saguaro.service", 1.0)))   # (nothing to judge by)
        with mock.patch.object(QE, "systemd_stop_timeout", return_value=None):          # (not under systemd)
            self.assertIsNone(QE.stop_time_note(info, 0))


class FakeProc:
    """An engine that ends `quit_s` after QUIT, or (never) - and `reap_s` after SIGKILL."""

    def __init__(self, quit_s=None, reap_s=0.0, on_quit=None):
        self.quit_s, self.reap_s, self.on_quit = quit_s, reap_s, on_quit
        self.t_quit = self.t_kill = None
        self.pid = 999999999
        self.returncode = None
        self.killed = False
        outer = self

        class In(io.StringIO):
            def flush(self):
                if "QUIT" in self.getvalue() and outer.t_quit is None:
                    outer.t_quit = time.monotonic()
                    if outer.on_quit:
                        outer.on_quit()

            def close(self):
                pass

        self.stdin, self.stdout = In(), io.StringIO()

    def poll(self):
        now = time.monotonic()
        if self.t_kill is not None and now >= self.t_kill + self.reap_s:
            self.returncode = -9
        elif self.t_quit is not None and self.quit_s is not None and now >= self.t_quit + self.quit_s:
            self.returncode = 0
        return self.returncode

    def wait(self, timeout=None):
        end = time.monotonic() + (timeout or 0)
        while self.poll() is None:
            if time.monotonic() >= end:
                raise subprocess.TimeoutExpired("engine", timeout)
            time.sleep(0.01)
        return self.returncode

    def kill(self):
        self.killed = True
        self.t_kill = time.monotonic()


def engine(proc):
    e = QE.StrataEngine.__new__(QE.StrataEngine)
    e.proc, e.pump, e.err_pump, e.log = proc, None, None, None
    return e


class BlockedStdout:
    """A pipe a reader thread stays blocked on - the Windows zombie shape (the engine is gone, a helper child that
    inherited the write end holds the pipe): readline waits until the gate is set, close() is recorded."""

    def __init__(self):
        self.gate = threading.Event()
        self.was_closed = False

    def readline(self):
        self.gate.wait()
        return ""

    def close(self):
        self.was_closed = True


class TrackedStdout(io.StringIO):
    def __init__(self, text=""):
        super().__init__(text)
        self.was_closed = False

    def close(self):
        self.was_closed = True
        super().close()


class FakeLog:
    def __init__(self):
        self.was_closed = False

    def write(self, s):
        return len(s)

    def flush(self):
        pass

    def close(self):
        self.was_closed = True


class RefusedKillProc(FakeProc):
    """Windows: TerminateProcess raises PermissionError (WinError 5) when the child is stuck in ExitProcess - but
    this one ends a moment later anyway (reap_s after the refused kill)."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.kills = 0

    def kill(self):
        self.kills += 1
        self.t_kill = time.monotonic()
        raise PermissionError(5, "Access is denied")


class ZombieProc(RefusedKillProc):
    """The child will not end: the kill is refused and poll() keeps saying it runs."""

    def poll(self):
        return None


class StubProc:
    """restart()'s guard: an engine either still running (wait raises at once, poll says so) or gone."""

    def __init__(self, alive):
        self.alive, self.pid, self.returncode = alive, 424242, None
        self.stdout = []                      # _ready_pump: an instant EOF

    def poll(self):
        return None if self.alive else 0

    def wait(self, timeout=None):
        if self.alive:
            raise subprocess.TimeoutExpired("engine", timeout)
        self.returncode = 0
        return 0


class Close(unittest.TestCase):
    def run_close(self, e, shutdown="0.3", kill_wait=0.3, rss=0):
        with mock.patch.dict("os.environ", {"SAGUARO_SHUTDOWN_S": shutdown}), \
                mock.patch.object(QE, "ENGINE_KILL_WAIT_S", kill_wait), \
                mock.patch.object(QE, "RELEASE_BASE_S", 0.0), \
                mock.patch.object(QE, "process_rss_bytes", return_value=rss), \
                redirect_stdout(io.StringIO()) as out:
            try:
                e.close()
                err = None
            except QE.EngineStuck as x:
                err = x
        return out.getvalue(), err

    def test_the_save_note_extends_the_grace(self):
        # the engine saves for 0.8 s (past the 0.3 s grace) after saying a 2 s budget: waited for, not killed
        proc = FakeProc(quit_s=0.8)
        e = engine(proc)
        proc.on_quit = lambda: setattr(e, "exit_save", {"s": 2.0, "bytes": 7_570_000_000, "at": time.monotonic()})
        out, err = self.run_close(e)
        self.assertIsNone(err)
        self.assertFalse(proc.killed)
        self.assertIn("the engine ended on QUIT", out)
        self.assertIn("its save (2 s)", out)
        self.assertIsNone(e.proc)

    def test_no_note_kills_after_the_grace(self):
        proc = FakeProc(quit_s=None, reap_s=0.1)
        e = engine(proc)
        out, err = self.run_close(e)
        self.assertIsNone(err)
        self.assertTrue(proc.killed)
        self.assertIn("killed and reaped", out)

    def test_a_slow_release_after_the_kill_is_waited_for_by_its_size(self):
        # 0.5 s to reap: the 0.3 s floor alone would give up; 1 GiB at 1 s a GiB covers it
        proc = FakeProc(quit_s=None, reap_s=0.5)
        e = engine(proc)
        out, err = self.run_close(e, rss=2**30)
        self.assertIsNone(err)
        self.assertIn("killed and reaped", out)

    def test_still_running_is_one_line_and_engine_stuck(self):
        proc = FakeProc(quit_s=None, reap_s=60.0)
        e = engine(proc)
        out, err = self.run_close(e)
        self.assertIsInstance(err, QE.EngineStuck)
        self.assertIn("still runs", out)
        self.assertNotIn("Traceback", out)

    # -- the Windows shutdown-deadlock class (upstream basalt 720f7f35c / c9b7991e5) --------------------------

    def test_a_live_pump_keeps_its_pipe_and_the_log(self):
        # the engine is gone (poll says so) but the pump thread still blocks on stdout - a Windows helper child
        # holds the pipe's write end.  Closing stdout under the blocked reader hangs the close: it is left to
        # the thread, and so is the log its ERR lines would write to
        proc = FakeProc()
        proc.returncode = 0                       # ended: close() goes straight to the cleanup
        out, log = BlockedStdout(), FakeLog()
        proc.stdout = out
        e = engine(proc)
        e.log = log
        pump = threading.Thread(target=lambda: list(iter(out.readline, "")), daemon=True)
        e.pump = pump
        pump.start()
        self.addCleanup(pump.join, 5)             # (LIFO: the gate goes first, then the join)
        self.addCleanup(out.gate.set)
        _out, err = self.run_close(e)
        self.assertIsNone(err)
        self.assertFalse(out.was_closed)
        self.assertFalse(log.was_closed)
        self.assertIsNone(e.proc)
        self.assertTrue(e.ended)

    def test_a_finished_pump_lets_the_streams_go(self):
        proc = FakeProc()
        proc.returncode = 0
        out = TrackedStdout("DONE 2 3 1.0 1.0 stop 0 0 0 0 0\n")
        proc.stdout = out
        e = engine(proc)
        e.log = FakeLog()
        pump = threading.Thread(target=lambda: list(proc.stdout), daemon=True)
        e.pump = pump
        pump.start()
        pump.join(5)
        _out, err = self.run_close(e)
        self.assertIsNone(err)
        self.assertTrue(out.was_closed)
        self.assertTrue(e.log.was_closed)
        self.assertIsNone(e.proc)

    def test_a_live_err_pump_keeps_the_log(self):
        # the stderr copy thread (piped logs) still blocks: the log stays for it, stdout (no pump) goes
        proc = FakeProc()
        proc.returncode = 0
        out = TrackedStdout("")
        proc.stdout = out
        e = engine(proc)
        e.log = FakeLog()
        err_stream = BlockedStdout()
        err = threading.Thread(target=lambda: list(iter(err_stream.readline, "")), daemon=True)
        e.err_pump = err
        err.start()
        self.addCleanup(err.join, 5)
        self.addCleanup(err_stream.gate.set)
        _out, err2 = self.run_close(e)
        self.assertIsNone(err2)
        self.assertTrue(out.was_closed)
        self.assertFalse(e.log.was_closed)
        self.assertIsNone(e.proc)

    def test_a_refused_kill_is_waited_for(self):
        # TerminateProcess refused (WinError 5, a child stuck in ExitProcess) - but the child ends anyway:
        # the wait runs and close() succeeds (upstream basalt c9b7991e5)
        proc = RefusedKillProc(quit_s=None, reap_s=0.1)
        e = engine(proc)
        out, err = self.run_close(e)
        self.assertIsNone(err)
        self.assertEqual(proc.kills, 1)
        self.assertIn("killed and reaped", out)
        self.assertIsNone(e.proc)

    def test_a_refused_kill_that_never_ends_is_engine_stuck(self):
        # the old shape returned here as a success while the zombie held the GPU - the next request would
        # have spawned a second engine beside it
        proc = ZombieProc(quit_s=None)
        e = engine(proc)
        out, err = self.run_close(e)
        self.assertIsInstance(err, QE.EngineStuck)
        self.assertEqual(proc.kills, 1)
        self.assertIsNotNone(e.proc)              # not cleaned up: it is still running


class StartGuard(unittest.TestCase):
    """A start whose engine is STILL running never spawns another one beside it (upstream basalt c9b7991e5)."""

    def test_init_raises_when_the_engine_will_not_end(self):
        e = QE.StrataEngine.__new__(QE.StrataEngine)
        proc = StubProc(alive=True)
        with mock.patch.object(QE, "popen", return_value=proc) as spawn, \
                mock.patch.object(QE, "end_leftover_engines"), \
                redirect_stdout(io.StringIO()) as out:
            with self.assertRaises(QE.EngineStuck) as ctx:
                QE.StrataEngine("fake/saguaro-qfn", [])
        self.assertEqual(spawn.call_count, 1)     # no retry beside the running engine
        self.assertIn("still releasing GPU/RAM", str(ctx.exception))

    def test_restart_raises_instead_of_trying_again(self):
        e = QE.StrataEngine.__new__(QE.StrataEngine)
        e.proc, e.pump, e.err_pump, e.log = StubProc(alive=True), None, None, None
        e.info, e.max_context, e.spawn = {}, 0, ("fake/saguaro-qfn", [])
        with mock.patch.object(QE.StrataEngine, "close", return_value=None), \
                mock.patch.object(QE.StrataEngine, "__init__", side_effect=QE.EngineDied("boom")) as init, \
                mock.patch.object(QE.StrataEngine, "RESTART_RETRY_S", 0.01), \
                redirect_stdout(io.StringIO()):
            with self.assertRaises(QE.EngineStuck):
                e.restart(tries=2)
        self.assertEqual(init.call_count, 1)      # the second start never happened

    def test_restart_tries_again_when_the_engine_is_gone(self):
        e = QE.StrataEngine.__new__(QE.StrataEngine)
        e.proc, e.pump, e.err_pump, e.log = StubProc(alive=False), None, None, None
        e.info, e.max_context, e.spawn = {}, 0, ("fake/saguaro-qfn", [])
        with mock.patch.object(QE.StrataEngine, "close", return_value=None), \
                mock.patch.object(QE.StrataEngine, "__init__",
                                 side_effect=[QE.EngineDied("boom"), None]) as init, \
                mock.patch.object(QE.StrataEngine, "RESTART_RETRY_S", 0.01), \
                redirect_stdout(io.StringIO()):
            e.restart(tries=3)
        self.assertEqual(init.call_count, 2)


class LineRestartGuard(unittest.TestCase):
    """The line driver's restart (server.py's StrataEngine): an engine that is STILL running after the kill and
    the wait - Windows' refused TerminateProcess (WinError 5) on a child stuck in ExitProcess - never gets a
    second engine spawned beside it (REVIEW-RESULT finding 2; the shape c9b7991e5 guards, StartGuard's QFN
    counterpart)."""

    class Proc(StubProc):
        def kill(self):        # the line driver's restart kills the old engine itself (QFN's kills in close())
            pass

    def engine(self):
        e = SV.StrataEngine.__new__(SV.StrataEngine)
        e.info, e.max_context, e.spawn = {}, 0, ("fake/saguaro-glm", [])
        e._routes, e._routes_lock, e._sent, e._rids = {}, threading.Lock(), {}, None
        e.ended = e.stalled = True
        return e

    def test_restart_raises_when_the_engine_will_not_end(self):
        e = self.engine()
        e.proc = self.Proc(alive=True)
        with redirect_stdout(io.StringIO()) as out:
            with self.assertRaises(SV.EngineDied) as ctx:
                e.restart()
        self.assertIn("still releasing GPU/RAM", str(ctx.exception))
        self.assertNotIn("Traceback", out)

    def test_restart_starts_again_when_the_engine_is_gone(self):
        e = self.engine()
        e.proc = self.Proc(alive=False)
        with mock.patch.object(SV, "wait_gpu_release") as gpu, \
                mock.patch.object(SV.StrataEngine, "__init__", return_value=None) as init, \
                redirect_stdout(io.StringIO()):
            e.restart()
        self.assertEqual(init.call_count, 1)          # (the normal path: kill, wait, start again)
        gpu.assert_called_once_with(e.proc.pid)


class FailedStartLog(unittest.TestCase):
    """REVIEW-RESULT nit 3: __init__'s failed-start path gated its log close on ready_pump - but the log's only
    writer there is err_pump (the stderr copy; ready_pump only queues lines, and its session notes never touch
    the log).  The log now goes when err_pump has ended - so the failed engine's last stderr lines reach the log
    the crash diagnostics read (start_log_tail / start_failure_hint) - and stays for it while it lives, as
    close() does; a ready_pump still blocked no longer keeps the log open across the retry recursion's new start."""

    class Proc:
        """The engine exited before READY: poll says so, its stdout an instant EOF, its stderr as given."""

        def __init__(self, stderr):
            self.stderr, self.stdin = stderr, io.StringIO()
            self.stdout, self.pid, self.returncode = TrackedStdout(""), 424242, 1

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            return self.returncode

        def kill(self):
            pass

    def run_failed_start(self, stderr):
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "engine.log")
            with mock.patch.object(QE.logctx, "ENABLED", True), \
                    mock.patch.object(QE, "popen", return_value=self.Proc(stderr)), \
                    mock.patch.object(QE, "end_leftover_engines"), \
                    mock.patch.object(QE, "transient_start_failure", return_value=False), \
                    mock.patch.object(QE.logctx.StampedLog, "close") as log_close, \
                    redirect_stdout(io.StringIO()):
                with self.assertRaises(QE.EngineDied):
                    QE.StrataEngine("fake/saguaro-qfn", [], log=log)
            return log_close

    def test_a_live_err_pump_keeps_the_log(self):
        # the stderr copier still blocks (Windows: a helper child holds the write end): the log stays for it,
        # its lines still landing - the old code closed it under the thread, dropping exactly those lines
        stream = BlockedStdout()
        self.addCleanup(stream.gate.set)
        self.run_failed_start(stream).assert_not_called()

    def test_a_finished_err_pump_lets_the_log_go(self):
        self.run_failed_start(io.StringIO("")).assert_called_once()


class UnloadStuck(TM.Served):
    """An unload that finds the engine still releasing GPU/RAM (Windows: a child stuck in ExitProcess holds the
    card) answers 503 with the one line at BOTH unload call sites - /models/unload's, and the Ollama /api's
    keep_alive 0 behind it - never a dropped connection (REVIEW-RESULT finding 1's twin sites, nit 5)."""

    def setUp(self):
        super().setUp()
        self.svc.model_management = True
        self.stuck = QE.EngineStuck("Strata is still releasing GPU/RAM; retry unloading after it exits")

    def test_models_unload_answers_503(self):
        with mock.patch.object(self.svc, "unload", side_effect=self.stuck):
            s, b = self.req("POST", "/models/unload", {})
        self.assertEqual(s, 503)
        self.assertIn("still releasing GPU/RAM", b["error"]["message"])

    def test_ollama_keep_alive_zero_answers_503(self):
        with mock.patch.object(self.svc, "unload", side_effect=self.stuck):
            s, b = self.req("POST", "/api/chat", {"messages": [], "keep_alive": 0})
        self.assertEqual(s, 503)
        self.assertIn("still releasing GPU/RAM", b["error"]["message"])   # (the one envelope of serve/errors.py)


if __name__ == "__main__":
    unittest.main()
