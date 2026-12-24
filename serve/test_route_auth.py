"""serve/test_route_auth.py - the route table's auth requirements, pinned (PLAN-p11-server-split-b).

Every route the server answers, and what it takes to reach it: the API key's door (Authorization:
Bearer or x-api-key, when the server has a key set - serve/server.py's Handler._authorized), the
open routes (the web app, /health - no key), the model management gate (a key, or this PC - the
_mapi_gate's manage rule), the own-page checks (application/json, no foreign Origin) and the
CSRF door (do_POST / do_DELETE's foreign-Origin refusal).

The table is walked three ways:
  * with a key set - every keyed route answers 401 (serve/errors.py's ERR-3 envelope) to a request
    without one, every open route answers without it;
  * with a key set and the right key - the safe routes pass the door (their traced statuses);
  * with NO key set - no route answers 401 (the key check says nothing when no key is configured).

The split's move-only commits (serve/admin.py and serve/auth.py out of serve/server.py) must keep
this file green untouched: every route keeps exactly today's key/admin checks.

No GPU, no engine, no pack, no network: a MockEngine behind serve.server.serve on 127.0.0.1, port
0.  Run: python -m unittest serve.test_route_auth -v
"""
from __future__ import annotations

import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# The route table: (method, path, requirement, body, status_with_key, run_without_key).
#   requirement: "key" - the API key's door (401 without one while a key is set);
#                "open" - no key: answered to anyone.
#   body: the JSON body for POST/DELETE (None for GET/OPTIONS).
#   status_with_key: the exact status a correct key gets where the route's path is traced here;
#       None where the keyed request is not run (an SSE stream, a network call, a side effect) -
#       those rows still pin the keyless 401 on the keyed server.
#   run_without_key: False where the request must not run on the no-key server (it would start a
#       pull, reach the network, or run a full answer's pipeline twice over) - on that server the
#       rule walked is "no route answers 401".
# The rows mirror serve/server.py's do_GET / do_POST / do_DELETE / do_OPTIONS blocks (and the API
# table of docs/USING.md, which tools/test_api_doc.py matches against the code).
KEY = "route-table-key"
ROUTES = (
    # ---- GET -----------------------------------------------------------------------------
    ("GET", "/", "open", None, 200, True),
    ("GET", "/health", "open", None, 200, True),
    ("GET", "/fonts/outfit-latin-wght.woff2", "open", None, 200, True),
    ("GET", "/web", "open", None, None, True),                 # a 302 up to the page (urllib follows it)
    ("GET", "/web/app.css", "open", None, 200, True),
    ("OPTIONS", "/v1/chat/completions", "open", None, 403, True),   # the CORS preflight: no key; 403 with no cors_origins
    ("GET", "/models/sse", "key", None, None, False),          # an SSE stream: the keyless 401 only
    ("GET", "/api/tags", "key", None, None, True),             # a listing of this folder's configs
    ("GET", "/api/ps", "key", None, 200, True),
    ("GET", "/api/version", "key", None, 200, True),
    ("GET", "/api/catalog", "key", None, None, False),        # it reads the PC's cards: the keyless 401 only
    ("GET", "/api/pull/status", "key", None, 200, True),
    ("GET", "/v1/responses/no-such-response", "key", None, 404, True),
    ("GET", "/metrics", "key", None, 200, True),
    ("GET", "/metrics/turns", "key", None, 200, True),
    ("GET", "/metrics/prometheus", "key", None, 200, True),
    ("GET", "/settings", "key", None, 200, True),
    ("GET", "/mcp", "key", None, 200, True),
    ("GET", "/api/context", "key", None, 200, True),
    ("GET", "/api/thinking-budget", "key", None, 200, True),
    ("GET", "/api/port", "key", None, 200, True),
    ("GET", "/api/network", "key", None, 200, True),
    ("GET", "/api/turbo", "key", None, 200, True),
    ("GET", "/api/turbo/options", "key", None, 200, True),
    ("GET", "/api/models", "key", None, None, True),           # a listing of this folder's configs
    ("GET", "/api/savings", "key", None, 200, True),
    ("GET", "/api/update", "key", None, None, False),          # the network (GitHub): the keyless 401 only
    ("GET", "/api/report", "key", None, 200, True),
    ("GET", "/status", "key", None, 200, True),
    ("GET", "/v1/models", "key", None, 200, True),
    ("GET", "/models", "key", None, 200, True),
    ("GET", "/props", "key", None, 200, True),
    ("GET", "/slots", "key", None, 200, True),
    ("GET", "/v1/status", "key", None, 200, True),
    ("GET", "/v1/strata/stream", "key", None, 404, True),      # no ?id=: no such answer
    # ---- POST (the door: the key, then no foreign Origin) ----------------------------------
    ("POST", "/models/load", "key", {}, 200, True),            # the mock engine: "loaded"
    ("POST", "/models/unload", "key", {}, 400, True),          # the mock engine cannot unload
    ("POST", "/v1/responses/no-such-response/cancel", "key", {}, 404, True),
    ("POST", "/api/show", "key", {"model": "no-such-model-xyz"}, 404, True),
    ("POST", "/api/pull", "key", {"model": "no-such-model-xyz"}, None, False),   # it would pull: the keyless 401 only
    ("POST", "/api/pull/cancel", "key", {}, 200, True),        # nothing running: cancelled false
    ("POST", "/api/delete", "key", {"model": "no-such-model-xyz"}, 404, True),
    ("POST", "/api/chat", "key", {"model": "x", "messages": []}, None, False),   # the NDJSON stream: keyless 401 only
    ("POST", "/api/generate", "key", {"model": "x", "prompt": ""}, None, False),
    ("POST", "/settings", "key", {"defaults": {}}, None, False),   # it sets the shared defaults: keyless 401 only
    ("POST", "/v1/strata/cancel", "key", {"id": ""}, 200, True),
    ("POST", "/v1/cache/clear", "key", {}, 501, True),         # off without SAGUARO_CACHE_CLEAR_API=1
    ("POST", "/slots/auto?action=save", "key", {}, 501, True), # off without --slot-save-path
    ("POST", "/api/context", "key", {}, 400, True),            # no max_context: the 400 before any reload
    ("POST", "/api/conversations/no-such-conv/priority", "key", {"priority": "high"}, 404, True),
    ("POST", "/api/port", "key", {}, 400, True),               # no port: the 400 before any move
    ("POST", "/api/network", "key", {}, 400, True),            # neither allow nor priority_idle_s
    ("POST", "/api/thinking-budget", "key", {}, 400, True),    # no budget
    ("POST", "/api/update", "key", {}, None, False),           # the network: the keyless 401 only
    ("POST", "/api/turbo", "key", {"on": True}, None, False),  # it flips the button: keyless 401 only
    ("POST", "/api/turbo/options", "key", {}, None, False),    # it sets the live Turbo: keyless 401 only
    ("POST", "/api/models/settings", "key", {}, None, False),  # a config rewrite: keyless 401 only
    ("POST", "/api/models/switch", "key", {}, None, False),
    ("POST", "/api/models/delete", "key", {}, None, False),
    ("POST", "/api/models/leftovers", "key", {}, None, False),
    ("POST", "/api/savings/reset", "key", {}, 400, True),      # nothing is counted here
    ("POST", "/api/savings/prices", "key", {}, 400, True),
    ("POST", "/api/savings/live", "key", {}, 400, True),
    ("POST", "/api/tokens", "key", {"messages": [{"role": "user", "content": "hi"}]}, 200, True),
    ("POST", "/tokenize", "key", {"content": "hi"}, 200, True),
    ("POST", "/detokenize", "key", {"tokens": [1, 2]}, 200, True),
    ("POST", "/v1/chat/completions", "key", {"messages": [{"role": "user", "content": "hi"}], "stream": False},
     200, True),
    ("POST", "/v1/responses", "key", {"model": "x", "input": "hi"}, None, False),   # the full pipeline: keyless 401 only
    ("POST", "/v1/messages", "key", {"model": "x", "messages": []}, None, False),
    # ---- DELETE (the door: no foreign Origin first, then the key) --------------------------
    ("DELETE", "/v1/responses/no-such-response", "key", {}, 404, True),
    ("DELETE", "/api/delete", "key", {"model": "no-such-model-xyz"}, 404, True),
    ("DELETE", "/no-such-route", "key", {}, 404, True),        # the door, then the 404
)


class _ServerCase(unittest.TestCase):
    """A served Service on 127.0.0.1 with a MockEngine, for the table's walks."""

    api_key = None                      # the class sets it: set, or unset

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, ["hello there"])
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.svc.api_key = cls.api_key if cls.api_key is not None else ""
        cls.svc.model_management = True          # the management routes reach their key gate, not a 404 first
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def request(self, method, path, body=None, key=None, headers=None):
        """One request; (status, the parsed JSON body or None).  No redirect following's surprises:
        the table's 302 (/web) is taken as it comes."""
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        if key:
            req.add_header("Authorization", "Bearer " + key)
        for name, value in (headers or {}).items():
            req.add_header(name, value)
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                raw = r.read()
                try:
                    return r.status, json.loads(raw)
                except ValueError:
                    return r.status, None
        except urllib.error.HTTPError as e:
            with e:
                raw = e.read()
                try:
                    return e.code, json.loads(raw)
                except ValueError:
                    return e.code, None

    def keyed(self, path):
        return self.request("GET", path, key=KEY)


class RouteAuthWithKeySet(_ServerCase):
    """A key is set: the keyed routes refuse the keyless, the open ones do not."""

    api_key = KEY

    def test_every_keyed_route_refuses_a_keyless_request(self):
        for method, path, requirement, body, _with_key, _without in ROUTES:
            if requirement != "key":
                continue
            status, err = self.request(method, path, body)
            self.assertEqual(status, 401, f"{method} {path}: {status} {err}")
            self.assertEqual(err["error"]["type"], "authentication_error", f"{method} {path}: {err}")
            self.assertEqual(err["error"]["saguaro_code"], "ERR-3", f"{method} {path}: {err}")

    def test_every_open_route_answers_without_a_key(self):
        for method, path, requirement, body, with_key, _without in ROUTES:
            if requirement != "open":
                continue
            status, _err = self.request(method, path, body)
            self.assertNotEqual(status, 401, f"{method} {path}")
            if with_key is not None:
                self.assertEqual(status, with_key, f"{method} {path}")

    def test_the_key_passes_the_door_in_either_form(self):
        status, _body = self.request("GET", "/v1/models", key=KEY)          # Authorization: Bearer
        self.assertEqual(status, 200)
        status, _body = self.request("GET", "/v1/models",
                                     headers={"x-api-key": KEY})            # x-api-key
        self.assertEqual(status, 200)
        status, _err = self.request("GET", "/v1/models", key="wrong-key")
        self.assertEqual(status, 401)
        status, _err = self.request("GET", "/v1/models")
        self.assertEqual(status, 401)

    def test_the_keyed_routes_pass_with_the_key(self):
        for method, path, requirement, body, with_key, _without in ROUTES:
            if requirement != "key" or with_key is None:
                continue
            status, _err = self.request(method, path, body, key=KEY)
            self.assertEqual(status, with_key, f"{method} {path}: {status} {_err}")

    def test_the_csrf_door(self):
        # a foreign Origin: refused before anything runs - on the POSTs after the key, on the
        # DELETEs before it (do_DELETE checks the Origin first), and never on a GET
        status, err = self.request("POST", "/tokenize", {"content": "hi"}, key=KEY,
                                   headers={"Origin": "http://evil.example"})
        self.assertEqual(status, 403)
        self.assertEqual(err["error"]["type"], "permission_error")
        status, _err = self.request("DELETE", "/api/delete", {"model": "no-such-model-xyz"},
                                    headers={"Origin": "http://evil.example"})
        self.assertEqual(status, 403)                          # no key at all: still the Origin's 403
        status, _err = self.request("GET", "/health", headers={"Origin": "http://evil.example"})
        self.assertEqual(status, 200)                          # a GET has no CSRF door

    def test_the_own_page_check(self):
        # the settings routes take JSON only (a cross-site "simple" request cannot send it)
        status, _err = self.request("POST", "/api/context", None, key=KEY,
                                    headers={"Content-Type": "text/plain"})
        self.assertEqual(status, 415)
        status, _err = self.request("POST", "/api/context", {}, key=KEY,
                                    headers={"Origin": "http://evil.example"})
        self.assertEqual(status, 403)                          # the door first: the foreign Origin


class RouteAuthNoKeySet(_ServerCase):
    """No key is set: the key check says nothing - no route answers 401."""

    api_key = ""

    def test_no_route_answers_401_without_a_key_set(self):
        for method, path, _requirement, body, _with_key, without in ROUTES:
            if not without:
                continue
            status, _err = self.request(method, path, body)
            self.assertNotEqual(status, 401, f"{method} {path} answered 401 with no key set")

    def test_management_is_this_pc_only_but_reachable_without_a_key(self):
        # the manage rule with no key configured: this PC may pull/delete/switch - the loopback
        # client here gets past the gate (a name nothing matches: the 404, not a refusal)
        status, _err = self.request("POST", "/api/delete", {"model": "no-such-model-xyz"})
        self.assertEqual(status, 404)


if __name__ == "__main__":
    unittest.main()