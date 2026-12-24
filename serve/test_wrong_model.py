"""serve/test_wrong_model.py - F11: a request naming another model must never be answered by the loaded one.

The 12-04 fault: mortar answered an agent's requests for "Qwen4-35B-A3B-UD-Q4_K_XL" with Qwen3.8-Flash-Next for
half an hour, silently.  The rule, on every answer path - /v1/chat/completions, /v1/responses, /v1/messages, the
Ollama /api/chat and /api/generate:

* the loaded model's own names - its /v1/models id, the config's stem (with ":latest" / ".json" / the leading
  family name), the model's own name, an "aliases" one - are answered, and the reply's "model" field is the model
  that answered;
* a name no installed model has (a client's own: Claude Code's "claude-...", "gpt-4o", "default", or under
  llama-swap its own id for this model): answered by the loaded model, supervised or not, one log line per
  distinct name - /models/load alone answers it with a 404 naming the loaded model;
* another installed model: the switch (the chat routes under "load_by_name", the Ollama /api as ever), or a 409
  naming the loaded model when this server may not switch (pinned, under a supervisor that owns the switches,
  load-by-name off, or not started by saguaro.sh);
* every refusal logs one line naming the caller, as a switch does.

Against the mock engine, no GPU.

    python -m unittest serve.test_wrong_model -v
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
from serve.server import Service  # noqa: E402
from serve.test_models import Served  # noqa: E402

GOOD = [{"role": "user", "content": "hi"}]
UA = {"User-Agent": "f11-test/1.0"}
UNKNOWN = "Qwen4-35B-A3B-UD-Q4_K_XL"          # the 12-04 fault's name: no installed model has it here

# the five answer paths, each with the body that gets it answered (a name is added to each)
CHATS = (("/v1/chat/completions", {"messages": GOOD, "max_tokens": 8, "stream": False}),
         ("/v1/responses", {"input": "hi", "max_output_tokens": 8, "stream": False}),
         ("/v1/messages", {"messages": GOOD, "max_tokens": 8, "stream": False}))
OLLAMA = (("/api/chat", {"messages": GOOD, "stream": False}),
          ("/api/generate", {"prompt": "hi", "stream": False}))
ALL = CHATS + OLLAMA


class Gate(Served):
    """The rule with no switching on: the loaded model's own names and names no installed model has are
    answered, another installed model is a 409 naming the loaded model, logged once, and no answer ever claims
    another model."""

    def setUp(self):
        super().setUp()
        self.svc.model_management = True
        self.run_name = model_api.public_name(self.cfg)            # (maya-maya-m: the loaded config's stem)
        self.other_public = model_api.public_name(self.other)      # (maya-gguf-q8: another installed model)

    def logged(self, method, path, body):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            s, b = self.req(method, path, body, UA)
        return s, b, buf.getvalue()

    def refusal_lines(self, log):
        lines = [l for l in log.splitlines() if "model refusal:" in l]
        self.assertEqual(len(lines), 1, log)
        return lines[0]

    def answered_model(self, path, body):
        """The "model" field of the answer: the model that answered, never another."""
        s, b = self.req("POST", path, body, UA)
        self.assertEqual(s, 200, b)
        if path == "/api/chat" or path == "/api/generate":
            self.assertEqual(b["model"], self.run_name + ":latest")   # (the loaded model by its Ollama name)
            self.assertTrue(b["done"])
        elif path == "/v1/chat/completions":
            self.assertEqual(b["model"], self.svc.model)
        elif path == "/v1/messages":
            self.assertEqual(b["model"], self.svc.model)
        else:                                                       # /v1/responses: the response object
            self.assertEqual(b["model"], self.svc.model)

    def test_no_model_named_is_answered_by_the_loaded_one(self):
        for path, body in ALL:
            with self.subTest(path=path):
                self.answered_model(path, dict(body))

    def test_the_loaded_models_own_names_are_answered(self):
        names = (self.svc.model, self.run_name, self.run_name + ":latest", self.run_name + ".json",
                 "maya-m", "glm-5.3-flash", "GLM-5.3-FLASH:latest", "glm-5.3-flash:latest")
        for path, body in ALL:
            for name in names:
                with self.subTest(path=path, name=name):
                    self.answered_model(path, {**body, "model": name})

    def test_an_alias_is_one_of_the_models_own_names(self):
        self.svc.set_aliases(["flashy", self.svc.model])            # (the model's own name is never added twice)
        self.assertEqual(self.svc.aliases, ["flashy"])
        for path, body in ALL:
            for name in ("flashy", "FLASHY:latest", " flashy "):
                with self.subTest(path=path, name=name):
                    self.answered_model(path, {**body, "model": name})
        s, b = self.req("GET", "/v1/models")                        # (each alias listed under its own id, as QFN's)
        ids = {m["id"]: m for m in b["data"]}
        self.assertEqual((ids["flashy"]["alias_of"], ids[self.svc.model].get("alias_of")), (self.svc.model, None))
        self.assertEqual(ids[self.svc.model]["aliases"], ["flashy"])
        self.assertEqual(self.req("GET", "/props?model=flashy")[0], 200)
        self.assertEqual(self.req("GET", "/props?model=no-such-model")[0], 404)

    def test_an_alias_that_shadows_another_installed_model(self):
        """N2: the gate answers the loaded model's own names first, so an alias equal to another installed
        config's name shadows it on the answer paths - the loaded model answers (and loads) that name.  A
        misconfiguration: main() warns about it at startup (alias_collisions); the loaded model's own stem and a
        free name collide with nothing, and the shadowed model stays reachable through the Models page."""
        self.svc.set_aliases([self.other_public, self.run_name, "flashy"])
        self.assertEqual(self.svc.alias_collisions(), [(self.other_public, self.other.name)])
        self.answered_model("/v1/chat/completions",          # (the shadowing alias: answered by the loaded model)
                            {"messages": GOOD, "max_tokens": 8, "stream": False, "model": self.other_public})

    def test_an_unknown_name_is_answered_by_the_loaded_model(self):
        """Claude Code, OpenAI SDK tools and agents send their own names: no installed model has them, so the
        loaded model answers (the reply's "model" is the loaded one), and each distinct name logs one line - the
        first time it is seen, not per request."""
        names = (UNKNOWN, "claude-sonnet-4-5", "gpt-4o", "default")
        for name in names:
            for i, (path, body) in enumerate(ALL):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    self.answered_model(path, {**body, "model": name})
                log = buf.getvalue()
                with self.subTest(path=path, name=name):
                    self.assertNotIn("model refusal:", log)
                    lines = [l for l in log.splitlines() if "is not installed here" in l]
                    self.assertEqual(len(lines), 1 if i == 0 else 0, log)
                    for want in ([name, "answered by", self.svc.model, path, "127.0.0.1", "f11-test/1.0"]
                                 if i == 0 else ()):
                        self.assertIn(want, lines[0])
        buf = io.StringIO()                                          # (the same name again, case and ":latest" aside:
        with contextlib.redirect_stdout(buf):                        #  no second line)
            self.answered_model("/v1/chat/completions",
                                {**CHATS[0][1], "model": "GPT-4o:latest"})
        self.assertNotIn("is not installed here", buf.getvalue())

    def test_another_installed_model_is_a_409_naming_the_loaded_model(self):
        """load-by-name off (the default) and the Ollama path with no restart here: the request is refused, never
        answered by the loaded model - and the refusal names the loaded one."""
        for path, body in CHATS:
            s, b, log = self.logged("POST", path, {**body, "model": self.other_public})
            with self.subTest(path=path):
                self.assertEqual(s, 409)
                msg = b["error"]["message"]
                for want in (self.other_public, "load-by-name", self.svc.model):
                    self.assertIn(want, msg)
                for want in (path, self.other_public, "409"):
                    self.assertIn(want, self.refusal_lines(log))
        for path, body in OLLAMA:
            s, b, log = self.logged("POST", path, {**body, "model": self.other_public})
            with self.subTest(path=path):
                self.assertEqual(s, 409)                            # (not started by saguaro.sh: cannot switch)
                for want in (self.other_public, self.svc.model):
                    self.assertIn(want, b["error"]["message"])      # (the one envelope of serve/errors.py)
                self.refusal_lines(log)

    def test_a_bad_model_field_is_not_a_refusal(self):
        """A "model" that is no string is no name: one rule reads it as no model named, on every path - the loaded
        model answers the chat routes (/v1/responses alone has a model-type validation of its own, which answers
        those first with a 400, as it always did), and the two /models ops load and unload the loaded model (as an
        empty body does) - not a 404 on one op and an answer on the other."""
        for value in ({}, 5):
            with self.subTest(value=value):
                s, b = self.req("POST", "/v1/responses", {"model": value, "input": "hi"})
                self.assertEqual((s, b["error"]["type"]), (400, "invalid_request_error"))
        for path, body in ALL:
            if path == "/v1/responses":
                continue                                            # (its own validation answers, asserted above)
            with self.subTest(path=path):
                self.answered_model(path, {**body, "model": 5})
        s, b = self.req("POST", "/models/load", {"model": 5})
        self.assertEqual((s, b["status"]["value"], b["model"]), (200, "loaded", self.svc.model))
        s, b = self.req("POST", "/models/unload", {"model": 5})     # (the mock engine cannot unload: the op reached
        self.assertEqual((s, b["error"]["message"]), (400, "this engine cannot unload"))   #  the loaded model, not a 404)

    def test_models_load_and_unload_follow_the_same_names(self):
        s, b = self.req("POST", "/models/load", {"model": self.svc.model})
        self.assertEqual((s, b["status"]["value"]), (200, "loaded"))
        s, b, log = self.logged("POST", "/models/load", {"model": UNKNOWN})
        self.assertEqual(s, 404)                                    # (a name no installed model has)
        self.assertIn(UNKNOWN, b["error"]["message"])               # (the rule's 404 names the loaded model, in the
        self.assertIn(self.svc.model, b["error"]["message"])        #  endpoint's own {"error": {"message": ...}},
        for want in ("/models/load", UNKNOWN, "404"):               #  as its 404s and /models/unload's always were)
            self.assertIn(want, self.refusal_lines(log))
        s, b = self.req("POST", "/models/unload", {"model": self.other_public})
        self.assertEqual((s, b["error"]["message"]), (404, "model not found"))   # (only the loaded model unloads)
        s, b = self.req("POST", "/models/load", {"model": self.run_name})
        self.assertEqual((s, b["status"]["value"], b["model"]), (200, "loaded", self.svc.model))


class Switching(Served):
    """Another installed model, with the switch on (the chat routes' "load_by_name", the Ollama /api as ever) and
    this server started by saguaro.sh (the restart mocked): the switch starts, the request gets the 503 +
    Retry-After to retry it once the new model is up, and the switch logs who asked - as before F11."""

    def setUp(self):
        super().setUp()
        self.svc.model_management = True
        self.svc.load_by_name = True
        os.environ["SAGUARO_RESTART_ON_UPDATE"] = "1"
        restart = mock.patch.object(Service, "_restart_into")      # (the switch is mocked: it never ends this process)
        restart.start()
        self.addCleanup(restart.stop)
        self.other_public = model_api.public_name(self.other)

    def logged(self, method, path, body):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            s, b = self.req(method, path, body, UA)
        return s, b, buf.getvalue()

    def test_load_by_name_starts_the_switch_on_the_chat_routes(self):
        for path, body in CHATS:
            s, b, log = self.logged("POST", path, {**body, "model": self.other_public})
            with self.subTest(path=path):
                self.assertEqual((s, b["error"]["type"]), (503, "server_error"))   # (ERR-7, serve/errors.py)
                self.assertIn("starts again with it", b["error"]["message"])
                line = [l for l in log.splitlines() if "model switch:" in l]
                self.assertEqual(len(line), 1, log)
                for want in ("OpenAI load-by-name", self.other_public, self.other.name, "127.0.0.1", "f11-test/1.0"):
                    self.assertIn(want, line[0])

    def test_the_ollama_apis_switch_as_they_always_did(self):
        for path, body in OLLAMA:
            s, b, log = self.logged("POST", path, {**body, "model": self.other_public})
            with self.subTest(path=path):
                self.assertEqual(s, 503)
                self.assertIn("loading", b["error"])   # (the one envelope: `loading` rides inside error now)
                self.assertIn("starts again with it", b["error"]["message"])   # (the one envelope)
                line = [l for l in log.splitlines() if "model switch:" in l]
                self.assertEqual(len(line), 1, log)
                self.assertIn("Ollama /api", line[0])

    def test_a_supervisor_owns_the_switch_and_gets_a_409(self):
        self.svc.supervisor = "llama-swap"
        for path, body in ALL:
            s, b, log = self.logged("POST", path, {**body, "model": self.other_public})
            with self.subTest(path=path):
                self.assertEqual(s, 409)
                err = b["error"]
                msg = err if isinstance(err, str) else err["message"]
                for want in ("llama-swap", self.other_public, self.svc.model):
                    self.assertIn(want, msg)
                self.refusal(self.refusal_lines(log), path, self.other_public)

    def test_an_unknown_name_is_answered_with_switching_on(self):
        # a name no installed model has never starts a switch: the loaded model answers it
        for path, body in ALL:
            s, b, log = self.logged("POST", path, {**body, "model": "claude-opus-4-1"})
            with self.subTest(path=path):
                self.assertEqual(s, 200, b)
                self.assertNotIn("model switch:", log)
        self.assertFalse(getattr(self.svc, "model_restart", None))

    def test_a_supervisor_s_own_ids_for_the_loaded_model_are_answered(self):
        # llama-swap routes by its own ids and aliases ("qwen4-35b-a3b", "qwen4:35b") and passes the name through:
        # a name no config here has is the supervisor's name for the loaded model
        self.svc.supervisor = "llama-swap"
        for path, body in ALL:
            s, b, log = self.logged("POST", path, {**body, "model": "qwen4:35b-swap-alias"})
            with self.subTest(path=path):
                self.assertEqual(s, 200, b)
                self.assertNotIn("model refusal:", log)

    def refusal(self, line, path, name):
        for want in ("model refusal:", path, name, "409"):
            self.assertIn(want, line)

    def refusal_lines(self, log):
        lines = [l for l in log.splitlines() if "model refusal:" in l]
        self.assertEqual(len(lines), 1, log)
        return lines[0]

    def test_pin_model_refuses_every_answer_path(self):
        self.svc.pin_model = True
        for path, body in ALL:
            s, b, log = self.logged("POST", path, {**body, "model": self.other_public})
            with self.subTest(path=path):
                self.assertEqual(s, 409)
                err = b["error"]
                msg = err if isinstance(err, str) else err["message"]
                for want in ("pinned", self.cfg.name, self.other.name):
                    self.assertIn(want, msg)
                self.refusal(self.refusal_lines(log), path, self.other_public)
        self.assertFalse(getattr(self.svc, "model_restart", None))     # (nothing switched)

    def test_a_server_that_cannot_restart_itself_refuses_with_a_409(self):
        os.environ.pop("SAGUARO_RESTART_ON_UPDATE")
        for path, body in ALL:
            s, b, log = self.logged("POST", path, {**body, "model": self.other_public})
            with self.subTest(path=path):
                self.assertEqual(s, 409)
                err = b["error"]
                msg = err if isinstance(err, str) else err["message"]
                for want in ("not started by saguaro.sh", self.svc.model):
                    self.assertIn(want, msg)
                self.refusal(self.refusal_lines(log), path, self.other_public)


if __name__ == "__main__":
    unittest.main()