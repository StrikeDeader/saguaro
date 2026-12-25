"""serve/test_engine_stopped.py - a stop the server itself began is not a crash.

    python -m unittest serve.test_engine_stopped -v

llama-swap's SIGTERM (an unload, a model switch) ends the engine on purpose, and every request it cut was logged as
"the engine stopped unexpectedly (exit code None). The usual cause is running out of RAM ..." - wrong and alarming.
A request the server's own stop ends (or one still waiting) gets a 503 that says why; a real death keeps the crash
words and the RAM hint.  Over HTTP, the generated QFN driver (_qfn_engine_class) with a fake engine."""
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
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import qfn_engine as QE                                     # noqa: E402
from serve.frontend import ChatTemplate                                # noqa: E402
from serve.server import ByteTokenizer, Service, _qfn_engine_class, serve   # noqa: E402
from serve.test_restart_recovery import BODY, _kill_and_wait, post      # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# BGEN: STOP_MODE=hang answers nothing until QUIT (a long answer under way); STOP_MODE=crash exits with code 3 (an
# engine that dies by itself); STOP_MODE=gpu exits as a Mac's engine does when macOS ends its GPU work; after a restart (the marker exists) it answers.  Every BGEN touches STOP_SEEN.
ENGINE = r'''
import os, sys
from pathlib import Path
mode = os.environ["STOP_MODE"]
again = Path(os.environ["STOP_SEEN"]).exists()
print("INFO batch_slots=1 slot_cache=1", flush=True)
print("READY 4096 stop", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        sys.exit(0)
    if not line.startswith("BGEN"):
        continue
    Path(os.environ["STOP_SEEN"]).touch()
    if again:
        print("BPLACE 0 new none", "BQ 0 1", "BRA 0 1 prompt=3 reused=0 read_ms=1.0 wait_ms=0.0",
              "BT 0 66", "BT 0 67", "BDONE 0 2 stop 1.0", sep="\n", flush=True)
    elif mode == "crash":
        os._exit(3)
    elif mode == "gpu":
        print("mtl: command buffer failed: Impacting Interactivity (0000000e) - macOS ended it", file=sys.stderr, flush=True)
        os._exit(5)
'''


@unittest.skipUnless(os.name == "posix", "the fake engine is a script with a #! line")
class EngineStoppedOnPurpose(unittest.TestCase):
    def start(self, mode):
        d = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.seen = d / "seen"
        exe = d / "engine"
        exe.write_text(f"#!{sys.executable}\n" + ENGINE)
        exe.chmod(0o755)
        for k, v in (("STOP_MODE", mode), ("STOP_SEEN", str(self.seen))):
            os.environ[k] = v
            self.addCleanup(os.environ.pop, k, None)
        import subprocess
        real = subprocess.Popen
        for p in (mock.patch.object(QE.subprocess, "Popen",
                                    lambda cmd, **kw: real([sys.executable, str(exe), *cmd[1:]], **kw)),
                  mock.patch.object(QE.StrataEngine, "RESTART_RETRY_S", 0.01), mock.patch.object(QE, "START_RETRIES", 0)):
            p.start()
            self.addCleanup(p.stop)
        self.eng = _qfn_engine_class()(str(exe), [], log=str(d / "engine.log") if mode == "gpu" else None)
        self.addCleanup(_kill_and_wait, self.eng)
        self.svc = Service(self.eng, ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.start_telemetry = lambda: None                        # (no GPU readings: NVML may hang here)
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"
        self.log = io.StringIO()
        self.enterContext(contextlib.redirect_stdout(self.log))

    def ask_in_background(self):
        got = {}
        th = threading.Thread(target=lambda: got.update(r=post(self.base, BODY)))
        th.start()
        t0 = time.monotonic()
        while not self.seen.exists() and time.monotonic() - t0 < 30:   # (the engine has the request)
            time.sleep(0.02)
        self.assertTrue(self.seen.exists())
        return th, got

    def test_shutdown_cuts_a_request_with_a_clean_503(self):
        """The server's own stop (main's shutdown: stopping, then the engine's QUIT): the request it cuts gets a 503
        naming the shutdown, the log says so, no exit code and no RAM hint; a request after it is refused alike."""
        self.start("hang")
        th, got = self.ask_in_background()
        self.svc.stopping = True                                       # (as serve.server.main on SIGTERM)
        self.svc.stop_why = "the server is shutting down"
        self.eng.close()
        th.join(60)
        code, text = got["r"]
        self.assertEqual(code, 503, text)
        self.assertIn("stopped: the server is shutting down", text)
        self.assertNotIn("unexpectedly", text)
        code, text = post(self.base, BODY)                             # (one that arrives now: not started)
        self.assertEqual(code, 503, text)
        self.assertIn("stopped: the server is shutting down", text)
        log = self.log.getvalue()
        self.assertIn("[saguaro] a request ended: the server is shutting down", log)
        self.assertNotIn("unexpectedly", log)
        self.assertNotIn("running out of RAM", log)

    def test_a_real_death_keeps_the_crash_words(self):
        """The engine dies by itself mid-request: the crash line with its exit code and the RAM hint, as before."""
        self.start("crash")
        code, text = post(self.base, BODY)
        self.assertEqual(code, 503, text)
        self.assertIn("the engine stopped unexpectedly", text)
        log = self.log.getvalue()
        self.assertIn("the engine stopped unexpectedly (exit code 3)", log)
        self.assertIn("running out of RAM", log)
        self.assertNotIn("a request ended:", log)

    def test_gpu_work_ended_by_macos_is_named(self):
        """The log says what macOS did, not "running out of RAM"; the client gets a 503, and its next try an answer."""
        self.start("gpu")
        code, text = post(self.base, BODY)
        self.assertEqual(code, 503, text)
        log = self.log.getvalue()
        self.assertIn("The Mac's GPU did not finish the engine's work: Impacting Interactivity", log)
        self.assertNotIn("running out of RAM", log)
        code, text = post(self.base, BODY)
        self.assertEqual(code, 200, text)

    def test_after_an_unload_a_death_is_a_death_again(self):
        """An unload marks the stop as the server's; the next start clears it, so a later crash is not called one."""
        self.start("hang")
        self.assertEqual(self.svc.unload(), "unloaded")
        self.assertEqual(self.svc.stop_why, "the model was unloaded")
        self.seen.touch()                                              # (the next start answers)
        code, text = post(self.base, BODY)                             # (loads again)
        self.assertEqual(code, 200, text)
        self.assertIsNone(self.svc.stop_why)


if __name__ == "__main__":
    unittest.main()
