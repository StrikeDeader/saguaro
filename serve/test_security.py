"""serve/test_security.py - the R7 (1.2.5) server security review: tests for the defects it found and fixed.

    python -m unittest serve.test_security -v

No GPU, no pack, no network beyond a 127.0.0.1 test server.  Each class belongs to one finding of
REPORT-r7-server-security-review.md:

  KeyPriorityCeilingOnConversationControl - the Monitor's POST /api/conversations/<id>/priority let a key
      whose entry says "max_priority" lift a conversation's queue level above its own ceiling: that level
      then beats every request's own body/header/default, so it bypassed exactly what max_priority exists
      to cap (serve/server.py, Service.check_request).  The control now holds the asked level to the
      ceiling of the key that authenticated the request.

  DeepJsonBodyGetsFourHundred - a request body (or tool-call argument) nested deeper than Python's
      recursion limit makes json.loads raise RecursionError, which no handler caught: the connection was
      dropped without an answer and a traceback printed per try.  do_POST answers 400 now.

  MediaDownloadSizeLimit - the server's own download of an http(s) image or video URL read the answer
      into RAM without a limit: a key holder could make the server pull a body of any size, far past the
      SAGUARO_MAX_BODY_MIB limit that guards every request body.  The download is capped at body_limit().
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (ByteTokenizer, MockEngine, PRIORITY_LOW, Service, Vision,  # noqa: E402
                          body_limit, serve)

ROOT = Path(__file__).resolve().parents[1]


class KeyPriorityCeilingOnConversationControl(unittest.TestCase):
    """POST /api/conversations/<id>/priority under keys with and without a "max_priority" ceiling."""

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, ["hello there"])
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, body, key=None):
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = "Bearer " + key
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def new_row(self, key):
        """One chat answer from `key`: its conversation row, parked in the cache, is the Monitor's row."""
        s, b = self.post("/v1/chat/completions",
                         {"messages": [{"role": "user", "content": "hi"}], "stream": False},
                         key=key)
        self.assertEqual(s, 200, b)
        with self.svc.status_lock:
            return self.svc.latest_request.conv.id

    def row_level(self, cid):
        with self.svc.status_lock:
            return self.svc.convs[str(cid)].priority

    def test_a_capped_key_cannot_lift_a_row_past_its_ceiling(self):
        self.svc.api_key = [{"key": "sk-admin-one", "name": "panel"},
                            {"key": "sk-agent-two", "priority": "low", "max_priority": "low",
                             "name": "agents"}]
        try:
            cid = self.new_row("sk-admin-one")
            # the ceiling holds here too: the row's level beats body, header and default, so setting it
            # is asking for that level - and it gets the ceiling, like a request's own "priority" does.
            # (W3: the answer now also says "capped" - the level it was allowed and why, for the control)
            s, b = self.post(f"/api/conversations/{cid}/priority", {"priority": "high"}, key="sk-agent-two")
            self.assertEqual(s, 200, b)
            self.assertEqual(b, {"id": cid, "priority": "low", "priority_set": True, "capped": True})
            self.assertEqual(self.row_level(cid), PRIORITY_LOW)
            # normal is above low as well: capped the same way
            s, b = self.post(f"/api/conversations/{cid}/priority", {"priority": "normal"}, key="sk-agent-two")
            self.assertEqual((s, b["priority"]), (200, "low"))
            # and a level at or under the ceiling is taken as asked
            s, b = self.post(f"/api/conversations/{cid}/priority", {"priority": "low"}, key="sk-agent-two")
            self.assertEqual((s, b["priority"]), (200, "low"))
            # a key without a ceiling: the control works as it always did
            s, b = self.post(f"/api/conversations/{cid}/priority", {"priority": "high"}, key="sk-admin-one")
            self.assertEqual((s, b["priority"]), (200, "high"))
            self.assertEqual(self.row_level(cid), 2)
            # a wrong level: the same 400 a request's field gets, ceiling or not, nothing half-set
            s, b = self.post(f"/api/conversations/{cid}/priority", {"priority": "urgent"}, key="sk-agent-two")
            self.assertEqual(s, 400)
            self.assertIn('priority: "high", "normal" or "low"', b["error"]["message"])
        finally:
            self.svc.api_key = ""

    def test_plain_keys_and_no_key_keep_the_control_as_it_was(self):
        # (never weaken an existing check: without ceilings nothing changed)
        self.svc.api_key = "sekret"
        try:
            cid = self.new_row("sekret")
            s, b = self.post(f"/api/conversations/{cid}/priority", {"priority": "high"}, key="sekret")
            self.assertEqual((s, b["priority"]), (200, "high"))
            s, b = self.post(f"/api/conversations/{cid}/priority", {"priority": "high"})
            self.assertEqual((s, b["error"]["type"]), (401, "authentication_error"))
        finally:
            self.svc.api_key = ""
        cid = self.new_row(None)
        s, b = self.post(f"/api/conversations/{cid}/priority", {"priority": "high"})
        self.assertEqual((s, b["priority"]), (200, "high"))     # no key configured: the Monitor's own page


class DeepJsonBodyGetsFourHundred(unittest.TestCase):
    """A body nested past Python's recursion depth: json.loads raises RecursionError, which no handler
    used to catch - the connection died without an answer and the log got a traceback per try."""

    DEEP = b"[" * 200000 + b"]" * 200000

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.svc = Service(MockEngine(cls.tok, ["hello there"]), cls.tok,
                          ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.svc.api_key = "sekret"
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def send(self, method, path, raw):
        req = urllib.request.Request(self.base + path, data=raw, method=method,
                                     headers={"Content-Type": "application/json",
                                              "Authorization": "Bearer sekret"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read()

    def test_chat_route_answers_400(self):
        s, b = self.send("POST", "/v1/chat/completions", self.DEEP)
        self.assertEqual(s, 400)                       # not a dropped connection, not a traceback
        self.assertIn("nested too deeply", json.loads(b)["error"]["message"])

    def test_settings_and_the_model_api_answer_400(self):
        # the same json.loads on two other routes: /settings parses in its own handler, and
        # DELETE /api/delete parses in _mapi_post - outside do_POST's try, hence its own catch
        s, b = self.send("POST", "/settings", self.DEEP)
        self.assertEqual(s, 400)
        self.assertIn("nested too deeply", json.loads(b)["error"]["message"])
        s, b = self.send("DELETE", "/api/delete", self.DEEP)
        self.assertEqual(s, 400)
        self.assertIn("nested too deeply", json.loads(b)["error"]["message"])


class MediaDownloadSizeLimit(unittest.TestCase):
    """Vision.load's own http(s) download: a request may carry an image or video URL and the SERVER fetches
    it.  It read the answer with r.read(), no limit: any key holder could make the server pull a body of
    any size into RAM, past the SAGUARO_MAX_BODY_MIB limit that guards every request body."""

    @classmethod
    def setUpClass(cls):
        import http.server

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == "/small":
                    body = b"p" * 3072
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:                                  # /big: media that keeps coming, no length said
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.end_headers()
                    try:
                        while True:
                            self.wfile.write(b"0" * (1 << 20))
                            self.wfile.flush()
                    except OSError:                    # (the reader stopped and hung up: that is the point)
                        pass

        class Server(http.server.ThreadingHTTPServer):
            daemon_threads = True

        cls.httpd = Server(("127.0.0.1", 0), Handler)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_download_is_capped_at_the_body_limit(self):
        was = os.environ.get("SAGUARO_MAX_BODY_MIB")
        if was is None:
            self.assertEqual(body_limit(), 256 << 20)  # (the documented default the cap follows)
        os.environ["SAGUARO_MAX_BODY_MIB"] = "1"       # a 1 MiB world: the endless stream must stop there
        try:
            with self.assertRaises(ValueError) as cm:
                Vision.load(self.base + "/big")
            self.assertIn("larger than 1 MiB", str(cm.exception))
            self.assertEqual(Vision.load(self.base + "/small"), b"p" * 3072)   # a real picture still loads
        finally:
            if was is None:
                os.environ.pop("SAGUARO_MAX_BODY_MIB", None)
            else:
                os.environ["SAGUARO_MAX_BODY_MIB"] = was


class NetworkImagePathRefused(unittest.TestCase):
    r"""Vision.load's local-file branch: the QFN engine's loader (serve/qfn_engine.py) refuses a source that
    names another computer - on Windows the first look at \\host\share connects and signs in with this
    PC's NTLM credentials, so a request can harvest hashes from any host it names.  The shared server's
    loader read those paths happily (\host\share, //host/share, \\?\UNC\.. and file://host/...)."""

    def test_network_paths_are_refused_and_local_ones_are_read(self):
        for src in ("\\\\attacker\\share\\x.png", "//attacker/share/x.png",
                    "file://attacker/share/x.png", "\\\\?\\UNC\\attacker\\share\\x.png",
                    "file://192.168.40.9/share/x.png"):
            with self.assertRaises(ValueError) as cm:
                Vision.load(src)
            self.assertIn("network paths", str(cm.exception))       # refused before anything looks at them
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.png"
            p.write_bytes(b"\x89PNG fake")
            self.assertEqual(Vision.load(str(p)), b"\x89PNG fake")  # a path on this PC reads as before
            self.assertEqual(Vision.load("file://" + str(p)), b"\x89PNG fake")


if __name__ == "__main__":
    unittest.main()
