"""serve/test_cache_clear.py - POST /v1/cache/clear (Basalt #2576's shape, the ops idea for the long-running
serve): the endpoint empties this server's conversation cache while the engine runs - off without
SAGUARO_CACHE_CLEAR_API=1 (a 501 naming the switch, like the disk-session API without --slot-save-path), on it
takes the Conversations rows and the client sessions' records, keeps a row with a turn running (counted as
in_flight) and answers what was cleared, what stayed and what the engine still held (engine_held - the slots'
K/V and the session folder are the engine's own, on its idle policy and its folder cap).  Against the mock
engine (no GPU, no pack).

    cd serve && python -m unittest -q test_cache_clear
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SWITCH = "SAGUARO_CACHE_CLEAR_API"


class CacheClearEnv(unittest.TestCase):
    """The switch in and out of the environment around every test: the endpoint reads it per request, so a test
    sets it live - and leaves the host's environment as it found it."""

    def setUp(self):
        self._was = os.environ.get(SWITCH)
        os.environ.pop(SWITCH, None)

    def tearDown(self):
        if self._was is None:
            os.environ.pop(SWITCH, None)
        else:
            os.environ[SWITCH] = self._was


class CacheClearApi(CacheClearEnv):
    """The endpoint over HTTP: the 501 without the switch, the rows and the sessions' records cleared with it,
    the engine-held figure counted when the engine says it holds, a body read and set aside."""

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "hello there")
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def post(self, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body or {}).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def metrics(self):
        with urllib.request.urlopen(self.base + "/metrics", timeout=15) as r:
            return json.loads(r.read())

    def chat(self, user, headers=None):
        return self.post("/v1/chat/completions", {"messages": [{"role": "user", "content": user}]}, headers)

    def row_of(self, words):
        """The Conversations row whose label starts with `words` (None: no such row)."""
        for c in self.metrics()["live"]["conversations"]:
            if c.get("words", "").startswith(words):
                return c
        return None

    def test_without_the_switch_it_is_a_501_naming_the_switch(self):
        s, b = self.post("/v1/cache/clear")
        self.assertEqual(s, 501, b[:200])
        self.assertIn(SWITCH, json.loads(b)["error"]["message"])
        os.environ[SWITCH] = "0"                          # (and not just unset: any other value stays off)
        s, b = self.post("/v1/cache/clear")
        self.assertEqual(s, 501, b[:200])
        self.assertIn(SWITCH, json.loads(b)["error"]["message"])

    def test_with_the_switch_it_clears_the_idle_rows_and_the_sessions(self):
        os.environ[SWITCH] = "1"
        s, b = self.chat("clear me one", {"X-Session-Id": "sess-clear"})
        self.assertEqual(s, 200, b[:200])
        row = self.row_of("clear me one")
        self.assertIsNotNone(row, "the chat never reached the Conversations rows")
        self.assertIn("sess-clear", self.svc.conv_sessions)
        # (the engine's own holding, said: a row the engine holds is counted - and still cleared, the holding
        #  being the engine's to give back)
        self.engine.holds_conversation = lambda conv_id: True
        try:
            s, b = self.post("/v1/cache/clear", {"note": "a body is read and set aside"})
        finally:
            del self.engine.holds_conversation
        self.assertEqual(s, 200, b[:200])
        out = json.loads(b)
        self.assertEqual(out["cleared"]["conversations"], 1, out)
        self.assertEqual(out["cleared"]["sessions"], 1, out)
        self.assertEqual(out["in_flight"], 0, out)
        self.assertEqual(out["engine_held"], 1, out)
        self.assertIsNone(self.row_of("clear me one"), "the cleared row is still listed")
        self.assertNotIn("sess-clear", self.svc.conv_sessions, "the cleared session record stayed")

    def test_an_empty_cache_clears_to_zeroes(self):
        os.environ[SWITCH] = "1"
        self.post("/v1/cache/clear")                     # (whatever an earlier test left: this one reads zeroes)
        s, b = self.post("/v1/cache/clear")
        self.assertEqual(s, 200, b[:200])
        out = json.loads(b)
        self.assertEqual(out, {"cleared": {"conversations": 0, "sessions": 0},
                               "in_flight": 0, "engine_held": 0}, out)

    def test_the_service_call_itself(self):
        """The same clear without HTTP: a finished turn's row and its session's record go, the figures say so."""
        os.environ[SWITCH] = "1"
        tok = ByteTokenizer()
        eng = MockEngine(tok, "a short answer")
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        ids, thinking, max_new = svc.prepare([{"role": "user", "content": "direct call one"}], None,
                                             {"enable_thinking": False}, 256)
        text = ""
        for kind, val in svc.run(ids, thinking, None, max_new, {}, threading.Event()):
            if kind == "event" and val.kind == "content":
                text += val.text
        self.assertTrue(text)
        self.assertEqual(len(svc.convs), 1)
        out = svc.clear_conversation_cache()
        self.assertEqual(out, {"cleared": {"conversations": 1, "sessions": 0},
                               "in_flight": 0, "engine_held": 0}, out)
        self.assertEqual(dict(svc.convs), {})


class CacheClearInFlight(CacheClearEnv):
    """The row with a turn running stays: a clear mid-answer counts it as in_flight and leaves it, and the next
    clear takes it once its turn is over."""

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "slow one "*40, tok_s=30)      # (a few seconds: the clear lands mid-turn)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def post(self, path):
        req = urllib.request.Request(self.base + path, data=b"{}",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def metrics(self):
        with urllib.request.urlopen(self.base + "/metrics", timeout=15) as r:
            return json.loads(r.read())

    def test_a_row_with_a_turn_running_is_kept_and_counted(self):
        os.environ[SWITCH] = "1"
        ids, thinking, max_new = self.svc.prepare([{"role": "user", "content": "slow one running"}], None,
                                                  {"enable_thinking": False}, 4096)
        done = threading.Event()

        def run():
            try:
                for kind, val in self.svc.run(ids, thinking, None, max_new, {}, threading.Event()):
                    pass
            finally:
                done.set()

        t = threading.Thread(target=run, daemon=True)
        t.start()
        deadline = time.monotonic() + 15
        rid = None
        while time.monotonic() < deadline:               # (its row, with a turn, as the Monitor lists it)
            live = [c for c in self.metrics()["live"]["conversations"] if "turn" in c]
            if live:
                rid = live[0]["id"]
                break
            time.sleep(0.05)
        if rid is None:
            t.join(timeout=5)
            self.fail("the slow answer never reached the Conversations rows")
        s, b = self.post("/v1/cache/clear")
        self.assertEqual(s, 200, b[:200])
        out = json.loads(b)
        self.assertEqual(out["in_flight"], 1, out)
        self.assertEqual(out["cleared"]["conversations"], 0, out)
        still = [c for c in self.metrics()["live"]["conversations"] if c.get("id") == rid]
        self.assertEqual(len(still), 1, "the in-flight row left the table mid-turn")
        done.wait(timeout=30)
        t.join(timeout=5)
        s, b = self.post("/v1/cache/clear")
        self.assertEqual(s, 200, b[:200])
        out = json.loads(b)
        self.assertEqual(out["cleared"]["conversations"], 1, out)
        self.assertEqual(out["in_flight"], 0, out)


if __name__ == "__main__":
    unittest.main()