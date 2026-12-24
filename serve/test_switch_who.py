"""serve/test_switch_who.py - F6: the server says WHO switched the model, and can be pinned.

Every switch logs one line - the path it came by (Models page / OpenAI load-by-name / Ollama /api), the client's
address, its User-Agent, the name the request gave and the config it resolved to - and an unload by request logs one
like it.  "pin_model": true (or --pin-model) refuses the switches by request with a 409 naming the loaded model; the
Models page's own Switch still works (the owner's choice).  Against the mock engine, no GPU.

    python -m unittest serve.test_switch_who -v
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import model_api  # noqa: E402
from serve.server import Service, pin_model_setting  # noqa: E402
from serve.test_models import Served  # noqa: E402

GOOD = [{"role": "user", "content": "hi"}]
UA = {"User-Agent": "who-test/1.0"}


class Setting(unittest.TestCase):
    """pin_model_setting: off unless the run config has "pin_model": true."""

    def test_default_off(self):
        self.assertFalse(pin_model_setting(None))
        self.assertFalse(pin_model_setting({}))
        self.assertFalse(pin_model_setting({"pin_model": False}))
        self.assertFalse(pin_model_setting({"pin_model": 0}))

    def test_config_on(self):
        self.assertTrue(pin_model_setting({"pin_model": True}))


class Who(Served):
    """The one line each switch path writes, and each unload by request: the path, the client's address, its
    User-Agent, the name the request gave and the config it resolved to."""

    def setUp(self):
        super().setUp()
        self.svc.model_management = True
        self.svc.load_by_name = True
        os.environ["SAGUARO_RESTART_ON_UPDATE"] = "1"
        restart = mock.patch.object(Service, "_restart_into")     # (the switch is mocked: it never ends this process)
        restart.start()
        self.addCleanup(restart.stop)
        self.run_name = model_api.public_name(self.cfg)
        self.other_public = model_api.public_name(self.other)

    def logged(self, method, path, body=None, headers=None):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            s, b = self.req(method, path, body, headers)
        return s, b, buf.getvalue()

    def one_line(self, log, kind):
        lines = [l for l in log.splitlines() if kind in l]
        self.assertEqual(len(lines), 1, log)
        return lines[0]

    def test_the_models_page_load_says_who(self):
        s, b, log = self.logged("POST", "/models/load", {"model": self.other_public}, UA)
        self.assertEqual((s, b["loading"]), (200, True))
        line = self.one_line(log, "model switch:")
        for want in ("Models page", self.other_public, self.other.name, "127.0.0.1", "who-test/1.0"):
            self.assertIn(want, line)

    def test_openai_load_by_name_says_who(self):
        s, b, log = self.logged("POST", "/v1/chat/completions",
                                {"model": self.other_public, "messages": GOOD, "stream": False, "max_tokens": 8}, UA)
        self.assertEqual(s, 503)                                   # (the switch ends this server: retry once it is up)
        line = self.one_line(log, "model switch:")
        for want in ("OpenAI load-by-name", self.other_public, self.other.name, "127.0.0.1", "who-test/1.0"):
            self.assertIn(want, line)
        self.assertNotIn("requested by a chat", log)               # (the old line, replaced by the one above)

    def test_ollama_api_says_who(self):
        s, b, log = self.logged("POST", "/api/chat", {"model": self.other_public, "messages": GOOD}, UA)
        self.assertEqual(s, 503)
        line = self.one_line(log, "model switch:")
        for want in ("Ollama /api", self.other_public, self.other.name, "127.0.0.1", "who-test/1.0"):
            self.assertIn(want, line)

    def test_the_models_pages_own_switch_says_who(self):
        s, b, log = self.logged("POST", "/api/models/switch", {"file": self.other.name}, UA)
        self.assertEqual((s, b["to"]), (202, self.other.name))
        line = self.one_line(log, "model switch:")
        for want in ("Models page", self.other.name, "127.0.0.1", "who-test/1.0"):
            self.assertIn(want, line)

    def test_an_unload_by_request_says_who(self):
        with mock.patch.object(Service, "unload", return_value="unloaded"):   # (the mock engine cannot unload)
            s, b, log = self.logged("POST", "/models/unload", {}, UA)
            self.assertEqual((s, b["status"]["value"]), (200, "unloaded"))
            line = self.one_line(log, "model unload:")
            for want in ("Models page", "127.0.0.1", "who-test/1.0"):
                self.assertIn(want, line)
            s, b, log = self.logged("POST", "/api/generate", {"model": self.run_name, "keep_alive": 0}, UA)
            self.assertEqual((s, b["done_reason"]), (200, "unload"))
            line = self.one_line(log, "model unload:")
            for want in ("Ollama /api", "127.0.0.1", "who-test/1.0"):
                self.assertIn(want, line)

    def test_a_request_for_the_loaded_model_logs_no_switch(self):
        s, b, log = self.logged("POST", "/api/chat", {"model": self.run_name, "messages": GOOD, "stream": False}, UA)
        self.assertEqual(s, 200)
        self.assertNotIn("model switch:", log)


class Pinned(Served):
    """"pin_model": true: the switches by request are refused with a 409 naming the loaded model; the Models page's
    own Switch still works, and the loaded model still answers."""

    def setUp(self):
        super().setUp()
        self.svc.model_management = True
        self.svc.load_by_name = True
        self.svc.pin_model = True
        self.run_name = model_api.public_name(self.cfg)
        self.other_public = model_api.public_name(self.other)

    def test_pin_refuses_load_by_name(self):
        s, b = self.req("POST", "/v1/chat/completions",
                        {"model": self.other_public, "messages": GOOD, "stream": False, "max_tokens": 8})
        msg = b["error"]["message"]
        self.assertEqual((s, "pinned" in msg, self.cfg.name in msg, self.other.name in msg),
                         (409, True, True, True))
        self.assertFalse(getattr(self.svc, "model_restart", None))            # (nothing switched)

    def test_pin_refuses_ollama_api(self):
        s, b = self.req("POST", "/api/chat", {"model": self.other_public, "messages": GOOD})
        self.assertEqual((s, self.cfg.name in b["error"]["message"], self.other.name in b["error"]["message"]),
                         (409, True, True))
        self.assertFalse(getattr(self.svc, "model_restart", None))

    def test_pin_refuses_models_load(self):
        s, b = self.req("POST", "/models/load", {"model": self.other_public})
        self.assertEqual((s, self.cfg.name in b["error"]["message"], self.other.name in b["error"]["message"]),
                         (409, True, True))
        self.assertFalse(getattr(self.svc, "model_restart", None))

    def test_pin_allows_the_models_pages_own_switch(self):
        s, b = self.req("POST", "/api/models/switch", {"file": self.other.name})
        self.assertEqual((s, b["to"]), (202, self.other.name))                # (the owner's choice: it works)

    def test_pin_lets_the_loaded_model_answer(self):
        s, b = self.req("POST", "/api/chat", {"model": self.run_name, "messages": GOOD, "stream": False})
        self.assertEqual(s, 200)
        s, b = self.req("POST", "/v1/chat/completions",
                        {"model": self.run_name, "messages": GOOD, "stream": False, "max_tokens": 8})
        self.assertEqual(s, 200)                                              # (the loaded model by its config name)

    def test_pin_leaves_an_unload_alone(self):
        with mock.patch.object(Service, "unload", return_value="unloaded"):
            s, b = self.req("POST", "/models/unload", {})
            self.assertEqual((s, b["status"]["value"]), (200, "unloaded"))    # (not a switch: it still works)


if __name__ == "__main__":
    unittest.main()