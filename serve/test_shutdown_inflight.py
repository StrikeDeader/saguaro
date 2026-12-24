"""serve/test_shutdown_inflight.py - a stop mid-answer never answers 400 "I/O operation on closed file".

    python -m unittest serve.test_shutdown_inflight -v

The two incidents (PLAN-shutdown-inflight): a SIGTERM / a stall gate's restart runs the STOP/QUIT shutdown while a
request is still in flight; close() closes the engine's stdin under it, and the request's next write to that pipe
raised ValueError("I/O operation on closed file.") - which the generation loop logged as "the engine reported an
error" and do_POST answered as a 400 invalid_request_error carrying the Python exception text.  A request the
server's own stop cuts now ends deliberately: a clean 503 naming the shutdown, with a Retry-After when no token
went out yet - and the closed pipe is a death (EngineDied) at its source, never a raw ValueError.

The fake engines: CUT answers one token then hangs (the STOP/QUIT leaves it mid-answer; it ignores STOP and exits
on QUIT without a DONE); LASTWORD answers its STOP with an ERR (the engine's last word) and exits on QUIT; CLEAN
answers its STOP with its DONE (the answer ends cleanly with the tokens so far); LINGER outlives its stdin's
closing (the write tests).  Over HTTP the generated QFN driver (_qfn_engine_class), as serve/test_engine_stopped.py
does."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import qfn_engine as QE                                     # noqa: E402
from serve.frontend import ChatTemplate                                # noqa: E402
from serve.server import ByteTokenizer, EngineDied, Service, _qfn_engine_class, serve   # noqa: E402
from serve.test_restart_recovery import BODY, _kill_and_wait           # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# BGEN (its one slot, the read beside it): the request's marker (SEEN); the token out (TOKEN).  CUT then answers nothing more - STOP is ignored, QUIT
# ends it with no DONE (the engine the shutdown leaves mid-answer).  LASTWORD answers its STOP with an ERR (the
# engine's last word) and exits on QUIT.  CLEAN answers its STOP with its DONE (the answer ends cleanly with the
# tokens so far) and exits on QUIT.  LINGER never answers: it lingers after its stdin closes, until killed.
CUT = r'''
import os, sys
from pathlib import Path
print("INFO batch_slots=1 slot_cache=1", flush=True)
print("READY 4096 stop", flush=True)
while True:
    line = sys.stdin.readline()
    if not line or line.startswith("QUIT"):
        sys.exit(0)
    if line.startswith("BGEN"):
        Path(os.environ["SEEN"]).touch()
        print("BPLACE 0 new none", "BQ 0 1", "BRA 0 1 prompt=3 reused=0 read_ms=1.0 wait_ms=0.0", "BT 0 66",
              sep="\n", flush=True)
        Path(os.environ["TOKEN"]).touch()
'''

LASTWORD = r'''
import os, sys
from pathlib import Path
print("INFO batch_slots=1 slot_cache=1", flush=True)
print("READY 4096 stop", flush=True)
while True:
    line = sys.stdin.readline()
    if not line:
        sys.exit(0)
    if line.startswith("QUIT"):
        sys.exit(0)
    if line.startswith(("STOP", "BSTOP")):
        print("ERR stopped by the server", flush=True)
        continue
    if line.startswith("BGEN"):
        Path(os.environ["SEEN"]).touch()
        print("BPLACE 0 new none", "T 66", sep="\n", flush=True)   # (its token on the control lines: the ERR is its)
        Path(os.environ["TOKEN"]).touch()
'''

CLEAN = r'''
import os, sys
from pathlib import Path
print("INFO batch_slots=1 slot_cache=1", flush=True)
print("READY 4096 stop", flush=True)
while True:
    line = sys.stdin.readline()
    if not line:
        sys.exit(0)
    if line.startswith("QUIT"):
        sys.exit(0)
    if line.startswith(("STOP", "BSTOP")):
        print("BDONE 0 1 length 1.0", flush=True)
        continue
    if line.startswith("BGEN"):
        Path(os.environ["SEEN"]).touch()
        print("BPLACE 0 new none", "BQ 0 1", "BRA 0 1 prompt=3 reused=0 read_ms=1.0 wait_ms=0.0", "BT 0 66",
              sep="\n", flush=True)
        Path(os.environ["TOKEN"]).touch()
'''

LINGER = r'''
import sys, time
print("INFO batch_slots=1 slot_cache=1", flush=True)
print("READY 4096 stop", flush=True)
while True:
    line = sys.stdin.readline()
    if line.startswith("QUIT"):
        sys.exit(0)
    if not line:
        time.sleep(0.1)          # a stop closed the stdin: linger until killed
        continue
'''


def post_h(base, body, timeout=60):
    """(status, headers, text) of a non-streaming /v1/chat/completions - the headers for the Retry-After."""
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.headers, r.read().decode()
    except urllib.error.HTTPError as e:
        with e:
            return e.code, e.headers, e.read().decode()
    except Exception as e:                                            # noqa: BLE001 - the point is that this happens
        return None, {}, f"{type(e).__name__}: {e}"


@unittest.skipUnless(os.name == "posix", "the fake engines are scripts with a #! line")
class ShutdownInflight(unittest.TestCase):
    def start(self, script):
        """The fake engine running, the server over it: (engine, Service, base URL)."""
        d = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.seen, self.token = d / "seen", d / "token"
        exe = d / "engine"
        exe.write_text(f"#!{sys.executable}\n" + script)
        exe.chmod(0o755)
        for k, v in (("SEEN", str(self.seen)), ("TOKEN", str(self.token))):
            os.environ[k] = v
            self.addCleanup(os.environ.pop, k, None)
        import subprocess
        real = subprocess.Popen
        for p in (mock.patch.object(QE.subprocess, "Popen",
                                    lambda cmd, **kw: real([sys.executable, str(exe), *cmd[1:]], **kw)),
                  mock.patch.object(QE.StrataEngine, "RESTART_RETRY_S", 0.01), mock.patch.object(QE, "START_RETRIES", 0)):
            p.start()
            self.addCleanup(p.stop)
        eng = _qfn_engine_class()(str(exe), [])
        self.addCleanup(_kill_and_wait, eng)
        return eng

    def serve_over(self, eng):
        self.svc = Service(eng, ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.start_telemetry = lambda: None                        # (no GPU readings: NVML may hang here)
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"
        self.log = io.StringIO()
        self.enterContext(contextlib.redirect_stdout(self.log))

    def ask_and_wait_for_the_token(self):
        """A non-streaming request in the background, waited for until the engine has its token out (mid-answer)."""
        got = {}
        th = threading.Thread(target=lambda: got.update(r=post_h(self.base, BODY)))
        th.start()
        t0 = time.monotonic()
        while not self.token.exists() and time.monotonic() - t0 < 30:
            time.sleep(0.02)
        self.assertTrue(self.token.exists(), "the engine never answered a token")
        return th, got

    def test_the_stop_cuts_a_request_with_a_503_not_a_400(self):
        """The shutdown's STOP/QUIT ends the engine mid-answer (it exits with no DONE): the request gets the 503
        naming the shutdown, with a Retry-After - never a 400, never the pipe's or the death's words."""
        eng = self.start(CUT)
        self.serve_over(eng)
        th, got = self.ask_and_wait_for_the_token()
        self.svc.stopping = True                                       # (as serve.server.main on SIGTERM)
        self.svc.stop_why = "the server is shutting down"
        eng.close()
        th.join(60)
        code, headers, text = got["r"]
        self.assertEqual(code, 503, text)
        self.assertEqual(headers.get("Retry-After"), "5", text)
        self.assertIn("stopped: the server is shutting down", text)
        self.assertNotIn("invalid_request_error", text)
        self.assertNotIn("I/O operation on closed file", text)
        self.assertNotIn("unexpectedly", text)
        log = self.log.getvalue()
        self.assertIn("[saguaro] a request ended: the server is shutting down", log)
        self.assertNotIn("the engine reported an error", log)

    def test_the_engine_s_last_word_while_stopping_is_not_a_400(self):
        """The engine's ERR while the server stops (its last word with the STOP): the request ends as the stop's
        503 - the ERR is the log's business, not the client's 400."""
        eng = self.start(LASTWORD)
        self.serve_over(eng)
        th, got = self.ask_and_wait_for_the_token()
        self.svc.stopping = True
        self.svc.stop_why = "the server is shutting down"
        eng.close()
        th.join(60)
        code, headers, text = got["r"]
        self.assertEqual(code, 503, text)
        self.assertEqual(headers.get("Retry-After"), "5", text)
        self.assertIn("stopped: the server is shutting down", text)
        self.assertNotIn("invalid_request_error", text)
        self.assertNotIn("I/O operation on closed file", text)
        log = self.log.getvalue()
        self.assertIn("[saguaro] a request ended: the server is shutting down", log)
        self.assertIn("the engine's last word: stopped by the server", log)
        self.assertNotIn("the engine reported an error", log)

    def test_the_stop_lets_an_answer_finish_cleanly(self):
        """The engine honours the STOP with its DONE: the stop finishes the answer in flight - the tokens so far with
        a proper finish ("length"-like), a 200 the client keeps - not a cut, not a 503."""
        eng = self.start(CLEAN)
        self.serve_over(eng)
        th, got = self.ask_and_wait_for_the_token()
        self.svc.stopping = True
        self.svc.stop_why = "the server is shutting down"
        eng.close()
        th.join(60)
        code, headers, text = got["r"]
        self.assertEqual(code, 200, text)
        body = json.loads(text)
        self.assertNotIn("error", body)
        self.assertEqual(body["choices"][0]["finish_reason"], "length", text)
        self.assertNotIn("I/O operation on closed file", text)
        self.assertNotIn("the engine reported an error", self.log.getvalue())

    def test_a_write_to_a_closed_pipe_is_a_death_not_a_value_error(self):
        """The incident's source: a stop closed the engine's stdin under the request, and its next write raised
        ValueError("I/O operation on closed file.").  Both write paths - the batch driver's _send and the solo
        generate's GEN - now raise EngineDied, which the server words by its stop_why."""
        eng = self.start(LINGER)
        eng.proc.stdin.close()                                         # (what close() does under the request)
        eng.ended = True                                               # (the exit code is not waited for: the test's pace)
        with self.assertRaises(QE.EngineDied):
            eng._send("STOP")
        eng2 = self.start(LINGER)
        eng2.proc.stdin.close()
        with self.assertRaises(EngineDied):                            # (the wrapper's: the driver's as this server's)
            next(eng2.generate([1, 2, 3], 8, {}, threading.Event()))


class CloseQuietly(unittest.TestCase):
    """The stop's closes (D-054): one that fails is said in one line and the stop goes on - the server never ends
    over a closing hiccup, and the closes after it still run."""

    def test_a_failing_close_is_one_line_and_the_next_closes_still_run(self):
        from serve.server import close_quietly
        ran = []

        def bad():
            raise RuntimeError("the pipe is gone")

        def good():
            ran.append(1)

        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            close_quietly("the engine", bad)
            close_quietly("the vision encoder", good)          # (the close after the failing one still runs)
        text = log.getvalue()
        self.assertIn("the engine did not end cleanly (RuntimeError: the pipe is gone)", text)
        self.assertNotIn("Traceback", text)
        self.assertEqual(ran, [1])

    def test_a_clean_close_says_nothing(self):
        from serve.server import close_quietly
        ran = []
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            close_quietly("an MCP server", lambda: ran.append(1))
        self.assertEqual(ran, [1])
        self.assertEqual(log.getvalue(), "")


if __name__ == "__main__":
    unittest.main()