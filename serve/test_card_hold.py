"""serve/test_card_hold.py - the server's side of the card hold (PLAN card-hold): serve/server.py's main refuses a
start the hold covers BEFORE any GPU work and before its engine runs (exit 75, the line on stderr and in the log -
what llama-swap reports as a failed load), lets the holder's own start and a start on other cards through, the
start again after an idle unload refuses the same way (a 503 with the holder's words, the engine not started),
and the load's first request is logged with who sent it.  The hold lives in a temporary file; the engine is a
script that only writes a marker - no GPU, no model.

    python -m unittest serve.test_card_hold
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import card_hold as CH  # noqa: E402
from serve.server import ByteTokenizer, ChatTemplate, EngineDied, Service, serve  # noqa: E402
from serve.test_server import LifecycleEngine  # noqa: E402

CTX = 4096


class StartRefusal(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="card-hold-serve-"))
        self.addCleanup(lambda: __import__("shutil").rmtree(self.d, ignore_errors=True))
        self.hold = self.d / "cards.hold.d"
        self.marker = self.d / "engine-ran"
        eng = self.d / "fake-engine.py"                 # the "engine": proof it ran, nothing else
        eng.write_text(f"#!{sys.executable}\nopen({str(self.marker)!r}, 'w').write('ran')\n")
        eng.chmod(0o755)
        self.log = self.d / "engine.log"
        self.cfg = self.d / "saguaro-test.json"
        self.cfg.write_text(json.dumps({"exe": str(eng), "args": [], "gpu": 1, "model_name": "test",
                                        "log": str(self.log), "tokenizer": str(self.d / "no-tokenizer")}))

    def start(self, token=None):
        env = dict(os.environ, **{CH.DIR_ENV: str(self.hold)})
        env.pop(CH.TOKEN_ENV, None)
        if token:
            env[CH.TOKEN_ENV] = token
        return subprocess.run([sys.executable, "-m", "serve.server", "--config", str(self.cfg), "--port", "0"],
                              cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120)

    def test_a_held_start_ends_at_once_before_the_engine(self):
        CH.take("Q6 A/B", who="manager", cards="0,1", for_s=600, env={CH.DIR_ENV: str(self.hold)})
        t0 = time.monotonic()
        r = self.start()
        self.assertEqual(r.returncode, CH.EXIT_HELD, r.stdout + r.stderr)
        self.assertLess(time.monotonic() - t0, 60)
        self.assertIn("[saguaro] does not start: cards held for testing by manager until", r.stderr)
        self.assertIn(": Q6 A/B", r.stderr)
        self.assertIn("does not start: cards held for testing by manager", self.log.read_text())
        self.assertFalse(self.marker.exists())          # the engine never ran
        self.assertNotIn("loading", r.stdout)           # nor did the load begin

    def test_the_holders_own_start_and_a_start_on_other_cards_go_past_it(self):
        h = CH.take("test", who="manager", cards="1", for_s=600, env={CH.DIR_ENV: str(self.hold)})
        for token, gpu in ((h["token"], 1), (None, 2)):
            cfg = json.loads(self.cfg.read_text())
            cfg["gpu"] = gpu
            self.cfg.write_text(json.dumps(cfg))
            r = self.start(token)
            # past the hold, the next check stops it: this test's config has no tokenizer
            self.assertNotEqual(r.returncode, CH.EXIT_HELD, r.stderr)
            self.assertNotIn("cards held", r.stderr)
            self.assertIn("tokenizer is missing", r.stderr)

    def test_an_expired_hold_is_ignored_and_said(self):
        self.hold.mkdir()
        (self.hold / "t.json").write_text(json.dumps({"who": "old test", "reason": "x", "cards": "all",
                                         "until": "2020-01-01T00:00:00+00:00", "token": "t"}))
        r = self.start()
        self.assertNotEqual(r.returncode, CH.EXIT_HELD)
        self.assertIn("the card hold by old test expired", r.stdout)


class ReloadAndAsker(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="card-hold-svc-"))
        self.addCleanup(lambda: __import__("shutil").rmtree(self.d, ignore_errors=True))
        env = mock.patch.dict(os.environ, {CH.DIR_ENV: str(self.d / "cards.hold.d")})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(CH.TOKEN_ENV, None)
        self.tok = ByteTokenizer()
        self.engine = LifecycleEngine(self.tok, "</think>\n\nok", max_context=CTX)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.card_hold_cfg = {"gpu": 0}

    def test_a_start_again_after_an_idle_unload_refuses_while_held(self):
        self.assertEqual(self.svc.unload(), "unloaded")
        h = CH.take("a test", who="manager", cards="0", for_s=600)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(EngineDied) as cm:
            self.svc.ensure_engine()
        self.assertIn("cards held for testing by manager", str(cm.exception))
        self.assertEqual(self.engine.restarts, 0)       # nothing started
        self.assertIn("the model is not loaded again", out.getvalue())
        CH.release(h["token"])
        with contextlib.redirect_stdout(io.StringIO()):
            self.svc.ensure_engine()                    # the hold over: the next request loads it
        self.assertEqual(self.engine.restarts, 1)

    def test_every_start_after_the_first_passes_the_gate(self):
        """Review H2.2: the restart after a death mid-request and the context reload went straight to
        engine.restart(); every start is Service.restart_engine now - the hold first."""
        import re
        for f in ("serve/server.py", "serve/admin.py", *[str(p.relative_to(ROOT)) for p in (ROOT / "serve" / "driver").glob("*.py")]):
            text = (ROOT / f).read_text(encoding="utf-8")
            body = text.split("def restart_engine(self):", 1)
            calls = [m.start() for m in re.finditer(r"\.engine\.restart\(\)", body[0])]
            if len(body) > 1:                        # (the one call inside restart_engine itself)
                calls += [m.start() for m in re.finditer(r"\.engine\.restart\(\)", body[1].split("\n    def ", 1)[1])]
            self.assertEqual(calls, [], f"{f}: an engine start that skips the card hold")
        h = CH.take("a test", who="manager", cards="0", for_s=600)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(EngineDied):
            self.svc.restart_engine()
        self.assertEqual(self.engine.restarts, 0)
        CH.release(h["token"])

    def test_a_context_reload_is_refused_up_front(self):
        from serve import admin, driver
        CH.take("a test", who="manager", cards="0", for_s=600)
        with self.assertRaises(driver.CardsHeld) as cm:
            admin.set_context(self.svc, 8192)
        self.assertIn("cards held for testing by manager", str(cm.exception))
        self.assertTrue(self.engine.alive())            # nothing stopped
        self.assertFalse(getattr(self.svc, "reload", None))

    def test_a_model_switch_is_refused_before_it_takes_production_down(self):
        """Review H2.3: the switch ended this server into a start that refused - production down; now a 503 first
        and the model running stays."""
        from serve import driver, models
        target = self.d / "saguaro-other.json"
        target.write_text(json.dumps({"gpu": 0, "model_name": "other"}))
        self.svc.models_root = lambda: self.d
        CH.take("a test", who="manager", cards="0", for_s=600)
        with mock.patch.object(threading, "Thread") as th, self.assertRaises(driver.CardsHeld):
            driver._restart_into(self.svc, target, "switch")
        th.assert_not_called()
        self.assertFalse((self.d / models.SWITCH_FILE).exists())
        target.write_text(json.dumps({"gpu": 2, "model_name": "other"}))   # (another card: the switch goes on)
        with mock.patch.object(threading, "Thread"):
            driver._restart_into(self.svc, target, "switch")
        self.assertTrue((self.d / models.SWITCH_FILE).exists())

    def test_a_hold_taken_in_the_switch_window_cancels_the_switch(self):
        """Review R4: _restart_into gated, then the restart thread exits 0.5 s later - a hold taken in between made
        the re-exec refuse and production stayed down.  Now the switch is cancelled and this server stays up."""
        from serve import driver, models
        target = self.d / "saguaro-other.json"
        target.write_text(json.dumps({"gpu": 0, "model_name": "other"}))
        self.svc.models_root = lambda: self.d
        (self.d / models.SWITCH_FILE).write_text("{}")
        self.svc.model_restart = {"to": target.name}
        CH.take("a test", who="manager", cards="0", for_s=600)
        out = io.StringIO()
        with mock.patch.object(driver.os, "_exit") as ex, mock.patch.object(driver.time, "sleep"), \
                contextlib.redirect_stdout(out):
            driver._restart_for_models(self.svc, target.name, "switch")
        ex.assert_not_called()
        self.assertTrue(self.engine.alive())
        self.assertIsNone(self.svc.model_restart)
        self.assertFalse((self.d / models.SWITCH_FILE).exists())
        self.assertIn("is cancelled", out.getvalue())

    def test_the_context_route_answers_503_while_held(self):
        CH.take("a test", who="manager", cards="0", for_s=600)
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        port = httpd.server_address[1]
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/context", data=b'{"max_context": 8192}',
                                     headers={"Content-Type": "application/json",
                                              "Origin": f"http://127.0.0.1:{port}"})
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req, timeout=30)
        self.assertEqual(cm.exception.code, 503, cm.exception.read())

    def test_a_hold_taken_between_restart_tries_ends_the_ladder(self):
        """Review R3: the restart's retry ladder (3 tries, 15 s apart) checked the hold before the first try only."""
        import functools
        from types import SimpleNamespace
        from serve import qfn_engine as QE
        from serve.engine_client import EngineClient
        eng = object.__new__(QE.StrataEngine)
        eng.spawn, eng.info, eng.max_context, eng.known_ctx = (), {}, 0, 0
        eng.proc = mock.Mock(poll=lambda: 0, wait=lambda timeout=None: 0)
        eng.close = lambda: None
        eng._client = lambda: SimpleNamespace(reconnect=functools.partial(EngineClient.reconnect, None))
        eng.RESTART_RETRY_S = 0
        tries = []

        def fail_start(*a):
            tries.append(1)
            raise RuntimeError("the card's memory is not back yet")
        eng.start_gate = self.svc._card_hold_gate
        CH.take("a test", who="manager", cards="0", for_s=600)
        with mock.patch.object(QE.StrataEngine, "__init__", fail_start), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError) as cm:
            eng.restart()
        self.assertEqual(len(tries), 1)                  # the second try met the hold
        self.assertIn("cards held for testing by manager", str(cm.exception))

    def test_no_check_without_a_production_config(self):
        self.svc.card_hold_cfg = None                   # (an in-process server - the tests')
        self.svc.unload()
        CH.take("a test", who="manager", for_s=600)
        with contextlib.redirect_stdout(io.StringIO()):
            self.svc.ensure_engine()
        self.assertEqual(self.engine.restarts, 1)

    def test_the_first_request_after_the_load_is_logged_with_who_sent_it(self):
        self.svc.asker_pending = "the first request since the load"
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        url = f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions"
        body = json.dumps({"model": "Qwen4-test", "messages": [{"role": "user", "content": "hi"}],
                           "max_tokens": 4}).encode()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            for _ in range(2):
                req = urllib.request.Request(url, data=body, headers={
                    "Content-Type": "application/json", "User-Agent": "opencode/9", "X-Title": "agent 3",
                    "X-Forwarded-For": "192.168.41.10"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    r.read()
        lines = [ln for ln in out.getvalue().splitlines() if "the first request since the load" in ln]
        self.assertEqual(len(lines), 1, out.getvalue())   # once, the first one
        self.assertIn("for model 'Qwen4-test' from 192.168.41.10 via 127.0.0.1", lines[0])
        self.assertIn("User-Agent 'opencode/9'", lines[0])
        self.assertIn("X-Title 'agent 3'", lines[0])


if __name__ == "__main__":
    unittest.main()
