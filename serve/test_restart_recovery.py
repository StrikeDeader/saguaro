"""serve/test_restart_recovery.py - F2: the server recovers after its engine's restarts fail.

    python -m unittest serve.test_restart_recovery -v

The P40, 12-04: the card was held by another program, all three engine restart tries failed, and the server stayed
at max_context 0 - from then on every request got 503 "the model is starting" and no start was ever tried again
(only a manual server restart recovered it).  And the first request right after a kill -9 ended with an empty
body instead of a clear error: the driver's own EngineDied (and the line driver's EngineStartFailed) are not this
server's EngineDied, so no handler caught them and the connection ended with nothing.

Both, over HTTP, on both drivers the shared server runs - the line driver (StrataEngine) and the generated QFN one
(serve/qfn_engine.py, via _qfn_engine_class) - with fake engines (the #351 and StaleDoneAfterErr pattern)."""
from __future__ import annotations

import json
import os
import shutil
import signal
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import qfn_engine as QE                                     # noqa: E402
from serve.frontend import ChatTemplate                                # noqa: E402
from serve.server import ByteTokenizer, Service, _qfn_engine_class, serve   # noqa: E402
import serve.server as server_module                                   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# The fake engine: a start that "cannot get the card" (the marker file exists) exits before READY, as the real
# engine does when another program holds the GPU; otherwise it reports READY and answers a BGEN (its one slot, the read beside it) with two tokens.
# F2_DYING=1 makes it kill itself right after a BGEN - the engine that dies mid-request.
ENGINE = r'''
import os, signal, sys
from pathlib import Path
if Path(os.environ["F2_MARKER"]).exists():
    sys.exit(1)
dying = os.environ.get("F2_DYING") == "1"
print("INFO batch_slots=1 slot_cache=1", flush=True)
print("READY 4096 stop", flush=True)
for line in sys.stdin:
    if not line.startswith(("GEN", "BGEN")):
        continue
    if dying:
        os.kill(os.getpid(), signal.SIGKILL)
        sys.exit(0)
    if line.startswith("GEN"):                   # (the line driver's own GEN; the QFN driver sends only BGEN)
        print("T 66", "T 67", "DONE 2 3 1.0 1.0 stop 0 0 0 0 0", sep="\n", flush=True)
        continue
    print("BPLACE 0 new none", "BQ 0 1", "BRA 0 1 prompt=3 reused=0 read_ms=1.0 wait_ms=0.0",
          "BT 0 66", "BT 0 67", "BDONE 0 2 stop 1.0", sep="\n", flush=True)
'''


def post(base, body, timeout=60):
    """(status, text) of a non-streaming /v1/chat/completions; (None, words) when no answer came at all - the
    empty body F2 is about (a dropped connection), which used to be what an uncaught engine exception left."""
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        with e:
            return e.code, e.read().decode()
    except Exception as e:                                            # noqa: BLE001 - the point is that this happens
        return None, f"{type(e).__name__}: {e}"


BODY = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}


def _kill_and_wait(eng):
    """Best-effort end of a fake engine: it may be gone already (reaped by exit_code's wait), and that is fine."""
    try:
        eng.proc.kill()
    except Exception:                                                # noqa: BLE001 - best effort
        pass
    try:
        eng.proc.wait(timeout=10)
    except Exception:                                                # noqa: BLE001 - best effort
        pass


class RestartRecovery:
    """The whole cycle on one driver: a request answers; the engine is killed and cannot start (the card is held);
    the request gets a clean 503 with the reason - never an empty body; within the back-off no start is tried
    again and the 503 says when the next try is; after it a request starts the engine and answers.  A mixin the
    two driver classes below pair with unittest.TestCase."""

    def make_engine(self, d):
        raise NotImplementedError

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)          # (added first: runs last, after the engine is ended)
        d = Path(self.tmp.name)
        self.marker = d / "gone"
        os.environ["F2_MARKER"] = str(self.marker)
        exe = d / "engine"
        exe.write_text(f"#!{sys.executable}\n" + ENGINE)
        exe.chmod(0o755)
        self.exe = str(exe)
        self._patchers = [
            mock.patch.object(server_module, "START_RETRY_S", 30.0),
        ]
        for p in self._patchers:
            p.start()
            self.addCleanup(p.stop)
        self.eng = self.make_engine(d)
        self.tok = ByteTokenizer()
        self.svc = Service(self.eng, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.addCleanup(self.httpd.shutdown)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.close_engine)
        self.addCleanup(os.environ.pop, "F2_MARKER", None)
        self.addCleanup(os.environ.pop, "F2_DYING", None)

    def close_engine(self):
        _kill_and_wait(self.eng)

    def test_cycle(self):
        code, text = post(self.base, BODY)
        self.assertEqual(code, 200, text)
        self.assertEqual(json.loads(text)["usage"]["completion_tokens"], 2)

        os.kill(self.eng.proc.pid, signal.SIGKILL)                    # the engine is killed, the card is held
        self.eng.proc.wait(timeout=10)
        self.marker.touch()
        code, text = post(self.base, BODY)
        self.assertEqual(code, 503, text)                             # a clean 503, not an empty body
        self.assertIn("the engine did not start", text)
        self.assertIn("the engine exited before it was ready", text)  # the reason the last start failed
        self.assertGreater(self.eng.max_context, 0)                   # (F2: the context survives the failed start)

        self.marker.unlink()                                          # the card is free again
        code, text = post(self.base, BODY)
        self.assertEqual(code, 503, text)                             # ... but the back-off holds the next try
        self.assertIn("the engine did not start", text)
        self.assertIn("trying again", text)
        self.assertFalse(self.eng.alive())                            # (no start was tried in the window)

        with mock.patch.object(server_module, "START_RETRY_S", 0.0):  # after it, a request starts it again
            code, text = post(self.base, BODY)
        self.assertEqual(code, 200, text)
        self.assertEqual(json.loads(text)["usage"]["completion_tokens"], 2)   # an answer, not an empty one
        self.assertTrue(self.eng.alive())

    def test_dead_engine_restarts_on_request(self):
        """(F2's second half) the engine is killed and CAN start again: the request that finds it dead gets the
        restarted engine's answer - never an empty body (the driver's own EngineDied used to escape every handler
        and end the connection with nothing)."""
        os.kill(self.eng.proc.pid, signal.SIGKILL)
        self.eng.proc.wait(timeout=10)
        time.sleep(0.3)                              # (the pump marks the engine ended)
        code, text = post(self.base, BODY)
        self.assertEqual(code, 200, text)
        self.assertEqual(json.loads(text)["usage"]["completion_tokens"], 2)
        self.assertTrue(self.eng.alive())


@unittest.skipUnless(os.name == "posix", "the fake engine is a script with a #! line")
class LineDriverRestartRecovery(RestartRecovery, unittest.TestCase):
    """The maya line driver under the shared server."""

    def make_engine(self, d):
        from serve.server import StrataEngine
        return StrataEngine(self.exe, [])


@unittest.skipUnless(os.name == "posix", "the fake engine is a script with a #! line")
class QfnDriverRestartRecovery(RestartRecovery, unittest.TestCase):
    """The generated QFN driver under the shared server (_qfn_engine_class, as start_qfn builds it): its restart
    tries three times (RESTART_RETRY_S between them) and its own EngineDied is not this server's."""

    def make_engine(self, d):
        import subprocess
        real = subprocess.Popen
        patcher = mock.patch.object(QE.subprocess, "Popen",
                                    lambda cmd, **kw: real([sys.executable, self.exe, *cmd[1:]], **kw))
        patcher.start()
        self.addCleanup(patcher.stop)
        for p in (mock.patch.object(QE.StrataEngine, "RESTART_RETRY_S", 0.01),
                  mock.patch.object(QE, "START_RETRIES", 0)):
            p.start()
            self.addCleanup(p.stop)
        return _qfn_engine_class()(self.exe, [])


@unittest.skipUnless(os.name == "posix", "the fake engine is a script with a #! line")
class EngineDiesMidRequest(unittest.TestCase):
    """The engine dies while a request is being answered (a kill -9, the OOM killer): the request ends with a
    clean 503 that says so - the QFN driver's own EngineDied used to escape every handler and leave the client
    an empty body (F2, the P40 12-04)."""

    def test_mid_request_death_is_a_clean_503(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            os.environ["F2_MARKER"] = str(d / "gone")                 # (never created: it starts fine)
            os.environ["F2_DYING"] = "1"
            exe = d / "engine"
            exe.write_text(f"#!{sys.executable}\n" + ENGINE)
            exe.chmod(0o755)
            import subprocess
            real = subprocess.Popen
            patcher = mock.patch.object(QE.subprocess, "Popen",
                                        lambda cmd, **kw: real([sys.executable, str(exe), *cmd[1:]], **kw))
            patcher.start()
            self.addCleanup(patcher.stop)
            self.addCleanup(os.environ.pop, "F2_MARKER", None)
            self.addCleanup(os.environ.pop, "F2_DYING", None)
            eng = _qfn_engine_class()(str(exe), [])
            self.addCleanup(_kill_and_wait, eng)
            svc = Service(eng, ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))
            httpd = serve(svc, port=0)
            self.addCleanup(httpd.shutdown)
            self.addCleanup(httpd.server_close)
            code, text = post(f"http://127.0.0.1:{httpd.server_address[1]}", BODY)
        self.assertEqual(code, 503, text)
        self.assertIn("the engine stopped unexpectedly", text)
        self.assertIn("exit code -9", text)


@unittest.skipUnless(os.name == "posix", "the fake engine is a script with a #! line")
class DeletedLogFolderRestart(unittest.TestCase):
    """#2334 (basalt 7731f3b1): the engine log's folder deleted under a running server - the start/restart recreates
    it instead of failing every try.  open() creates the file, not its folder, and restart() re-enters __init__ with
    the stored spawn, so a deleted folder used to raise FileNotFoundError from every start (ours: caught and
    re-raised with the state restored - #351 - so the server answers a clean error, but no start succeeds until an
    operator recreates the folder).  Both drivers: the line driver's Engine and the QFN driver's own StrataEngine."""

    def _check(self, make):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            os.environ["F2_MARKER"] = str(d / "gone")
            self.addCleanup(os.environ.pop, "F2_MARKER", None)
            exe = d / "engine"
            exe.write_text(f"#!{sys.executable}\n" + ENGINE)
            exe.chmod(0o755)
            logdir = d / "logs"
            logdir.mkdir()
            log = str(logdir / "engine.log")
            eng = make(str(exe), log)
            self.addCleanup(_kill_and_wait, eng)
            self.assertTrue(eng.alive())                      # the first start wrote the log
            shutil.rmtree(logdir)                             # the folder is deleted from under it
            os.kill(eng.proc.pid, signal.SIGKILL)
            eng.proc.wait(timeout=10)
            time.sleep(0.3)                                   # (the pump marks the engine ended)
            eng.restart()                                     # re-enters the start: the folder comes back
            self.assertTrue(eng.alive())
            self.assertTrue(Path(log).exists())               # and the log is there again

    def test_line_driver(self):
        from serve.server import StrataEngine
        self._check(lambda exe, log: StrataEngine(exe, [], log=log))

    def test_qfn_driver(self):
        import subprocess
        real = subprocess.Popen

        def make(exe, log):
            patcher = mock.patch.object(QE.subprocess, "Popen",
                                        lambda cmd, **kw: real([sys.executable, exe, *cmd[1:]], **kw))
            patcher.start()
            self.addCleanup(patcher.stop)
            for p in (mock.patch.object(QE.StrataEngine, "RESTART_RETRY_S", 0.01),
                      mock.patch.object(QE, "START_RETRIES", 0)):
                p.start()
                self.addCleanup(p.stop)
            return _qfn_engine_class()(exe, [], log=log)

        self._check(make)


if __name__ == "__main__":
    unittest.main()