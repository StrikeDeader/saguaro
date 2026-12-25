"""serve/test_rank_http.py - P5 item 4's documented sentences over HTTP (docs/SETTINGS.md's *Request rank*
section, docs/USING.md's Ranks bullet): the body's "rank" and the X-Saguaro-Rank header (the body winning) reach
the engine's call as the request's "_rank", a request that names no rank runs at the default 5, the principal's
ceiling - the key's "max_rank", else the run config's "rank_ceiling" - lowers a higher ask (never refuses it, and
says so once per key), a lower ask is kept, and a bad value of either is a 400 that names the field.  The two
Ollama routes read the header only: there the body's "rank" is dropped (the request runs at the default 5, and a
bad body value is not a 400), and a request that names no rank takes its level's (8 / 5 / 2) under the ceiling.  A real
Service and a real HTTP server (serve(), port 0) against the mock engine - CPU only, no engine, no GPU.

    python -m unittest serve.test_rank_http -v
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate                                   # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve        # noqa: E402
from serve.test_fair import ROOT                                          # noqa: E402


class RankEngine(MockEngine):
    """MockEngine that records each request's sampling - the rank the server computed (the body's "rank" / the
    X-Saguaro-Rank header, under the principal's ceiling) rides it to the engine's call, as the wire's field."""

    def __init__(self, tokenizer, script: str = "ok"):
        super().__init__(tokenizer, script)
        self.calls: list[dict] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls.append(dict(sampling or {}))
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class RankHttp(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = RankEngine(self.tok)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        # (the key with its own ceiling - "max_rank": 2, named "agents" for the clamp's log line - and a plain one)
        self.svc.api_key = [{"key": "k-agents", "max_rank": 2, "name": "agents"}, "k-plain"]
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, body, key="k-plain", headers=None):
        return self.post_path("/v1/chat/completions",
                              {"messages": [{"role": "user", "content": "hi"}], **body}, key=key, headers=headers)

    def post_path(self, path, body, key="k-plain", headers=None):
        h = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
        h.update(headers or {})
        r = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), headers=h)
        with urllib.request.urlopen(r, timeout=30) as resp:
            return resp.status, json.loads(resp.read())

    def rank_of(self, body, key="k-plain", headers=None):
        status, _ = self.post(body, key=key, headers=headers)
        self.assertEqual(status, 200)
        return self.engine.calls[-1].get("_rank")

    def test_the_body_rank_reaches_the_engine(self):
        self.assertEqual(self.rank_of({"rank": 2}), 2)
        self.assertEqual(self.rank_of({"rank": 0}), 0)
        self.svc.rank_ceiling = 9
        self.assertEqual(self.rank_of({"rank": 9}), 9)      # (under a ceiling that allows it: kept as asked)

    def test_a_request_that_names_no_rank_runs_at_the_default_5(self):
        self.assertEqual(self.rank_of({}), 5)

    def test_the_header_lowers_it_too(self):
        self.assertEqual(self.rank_of({}, headers={"X-Saguaro-Rank": "3"}), 3)

    def test_the_body_wins_over_the_header(self):
        self.assertEqual(self.rank_of({"rank": 2}, headers={"X-Saguaro-Rank": "4"}), 2)

    def test_the_key_ceiling_lowers_a_higher_ask_and_says_so_once_per_key(self):
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            self.assertEqual(self.rank_of({"rank": 8}, key="k-agents"), 2)
            self.assertEqual(self.rank_of({"rank": 7}, key="k-agents"), 2)     # the same key: no second line
        text = log.getvalue()
        self.assertEqual(text.count("for key 'agents'"), 1)
        self.assertIn("rank 8 asked, kept to the ceiling 2", text)

    def test_a_lower_ask_under_the_key_ceiling_is_kept(self):
        self.assertEqual(self.rank_of({"rank": 1}, key="k-agents"), 1)

    def test_the_config_ceiling_lowers_a_higher_ask(self):
        self.svc.rank_ceiling = 3
        self.assertEqual(self.rank_of({"rank": 8}), 3)
        self.assertEqual(self.rank_of({"rank": 2}), 2)

    def test_a_bad_body_rank_is_a_400_that_names_the_field(self):
        for bad in ("high", 3.5, "3.5", True, 10, -1):
            with self.assertRaises(urllib.error.HTTPError) as cm:
                self.post({"rank": bad})
            self.assertEqual(cm.exception.code, 400)
            body = json.loads(cm.exception.read())
            self.assertIn("rank", body["error"]["message"])

    def test_a_bad_header_rank_is_a_400_that_names_the_field(self):
        for bad in ("x", "3.5", "10"):
            with self.assertRaises(urllib.error.HTTPError) as cm:
                self.post({}, headers={"X-Saguaro-Rank": bad})
            self.assertEqual(cm.exception.code, 400)
            body = json.loads(cm.exception.read())
            self.assertIn("X-Saguaro-Rank", body["error"]["message"])

    def test_the_ollama_routes_read_the_header_only(self):
        # the body's "rank" is dropped on /api/chat and /api/generate - the request runs at the
        # default 5 - while the X-Saguaro-Rank header works there as everywhere; docs/SETTINGS.md's Request rank
        self.svc.model_management = True          # (the two Ollama routes' gate, serve/server.py's _mapi_gate)
        routes = (("/api/chat", {"messages": [{"role": "user", "content": "hi"}], "stream": False}),
                  ("/api/generate", {"prompt": "hi", "stream": False}))
        for path, body in routes:
            status, _ = self.post_path(path, {**body, "rank": 2})
            self.assertEqual(status, 200)
            self.assertEqual(self.engine.calls[-1].get("_rank"), 5, path)   # the body value: dropped
            status, _ = self.post_path(path, body, headers={"X-Saguaro-Rank": "2"})
            self.assertEqual(status, 200)
            self.assertEqual(self.engine.calls[-1].get("_rank"), 2, path)   # the header: taken
        for path, body in routes:                                           # (a bad body value is dropped there,
            status, _ = self.post_path(path, {**body, "rank": "high"})      #  not a 400 - unlike the /v1 routes)
            self.assertEqual(status, 200, path)
            self.assertEqual(self.engine.calls[-1].get("_rank"), 5, path)

    def test_a_level_names_the_rank_when_the_request_does_not(self):
        self.assertEqual(self.rank_of({"priority": "low"}), 2)
        self.assertEqual(self.rank_of({"priority": "high"}), 5)              # (8, kept to the default ceiling)
        self.svc.rank_ceiling = 9
        self.assertEqual(self.rank_of({"priority": "high"}), 8)
        self.assertEqual(self.rank_of({"priority": "high", "rank": 2}, headers={"X-Saguaro-Rank": "4"}), 2)


if __name__ == "__main__":
    unittest.main()