#!/usr/bin/env python3
"""tools/card_tests/test_picture_beside.py - picture_beside's logic on a fake Saguaro, no card and no GPU.

The card run (the manager's, on a real model) needs a loaded picture model and traffic; the check logic does not.
This drives tools/card_tests/picture_beside.py against a fake HTTP server that speaks the handful of routes the
script uses (/health, /status, /v1/models, /v1/chat/completions) and answers from scripts, not a model:

  * the pictures it decodes back to their solid colour (the same struct + zlib the script writes with), so #35's
    "the answer names the colour" is tested for real - and a "wrong colour" arm proves a dropped picture FAILs;
  * the reuse figures (#36) under three scripts - "fixed" (a picture conversation resumes past its first picture,
    the re-read is the new turn's only), "broken" (the pre-fix re-read from before the first picture) and "none"
    (the server reports no reuse figures) - plus the "another picture" request that must not reuse past the picture;
  * #37's three long prompts finishing, and an arm where one aborts with the stall watch's "no progress" words.

It also pins the parts that need no server: the solid PNG's bytes round-trip, the filler's determinism, read_figures'
three spellings of the reuse, colour_of_answer, with_other_picture, the preflight refusals (busy, not ready, no
model, a bad --only), the key never being printed, and the time limit.  Run:

    python3 tools/card_tests/test_picture_beside.py        (or: python -m unittest tools.card_tests.test_picture_beside)

Under 30 s, CPU only: no GPU, no engine, no network beyond 127.0.0.1.
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
import struct
import sys
import threading
import time
import unittest
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import picture_beside as PB  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = ROOT / "scratch" / "test_picture_beside"

# The fake server's stand-in for a picture's encoded tokens: a constant per image, so the prompt grows by the same
# amount every turn and #36's growth arithmetic is clean.
IMAGE_TOKENS = 200


# --------------------------------------------------------------------------------------------- PNG decoding

def decode_solid_png(data: bytes):
    """The solid colour and size a picture_beside.solid_png wrote, read back with struct + zlib (the test's own
    decoder - if the script's PNG were malformed this would raise and the picture checks would fail)."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    pos, ihdr, idat = 8, None, b""
    while pos + 8 <= len(data):
        (ln,) = struct.unpack(">I", data[pos:pos + 4])
        tag, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + ln]
        if tag == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", body)
        elif tag == b"IDAT":
            idat += body
        pos += 12 + ln
        if tag == b"IEND":
            break
    w, h, depth, ctype = ihdr[0], ihdr[1], ihdr[2], ihdr[3]
    assert (depth, ctype) == (8, 2), f"expected 8-bit truecolour, got depth {depth} type {ctype}"
    raw = zlib.decompress(idat)
    assert raw[0] == 0, "expected filter byte 0"
    stride = w * 3
    assert len(raw) >= 1 + stride, "truncated scanline"
    return tuple(raw[1:4]), (w, h)


def rgb_to_name(rgb):
    for name, c, _aliases in PB.COLORS:
        if c == tuple(rgb):
            return name
    return ""


def first_picture_rgb(messages):
    """The solid colour of the first picture part in a request's messages."""
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            for part in content:
                if part.get("type") == "image_url":
                    url = part["image_url"]["url"]
                    return decode_solid_png(base64.b64decode(url.split(",", 1)[1]))[0]
    return None


def last_message_text(messages):
    content = messages[-1].get("content") if messages else ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if p.get("type") == "text")
    return ""


def prompt_tokens_of(messages):
    """The fake server's prompt-token count: ~4 characters a token, IMAGE_TOKENS per picture."""
    n = 0
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            n += len(content) // 4 + 1
        elif isinstance(content, list):
            for part in content:
                if part.get("type") == "text":
                    n += len(part.get("text", "")) // 4 + 1
                elif part.get("type") == "image_url":
                    n += IMAGE_TOKENS
    return n


def tokens_of(messages):
    return prompt_tokens_of(messages)


# --------------------------------------------------------------------------------------------- the fake server

class FakeState:
    """What one fake server is configured to be, for one test."""

    def __init__(self, **kw):
        self.health_status = kw.get("health_status", "ok")
        self.health_images = kw.get("health_images", True)
        self.health_max_context = kw.get("health_max_context", 32768)
        self.model = kw.get("model", "fake-qwen4")
        self.no_model = kw.get("no_model", False)
        self.status_busy = kw.get("status_busy", False)
        self.status_queued = kw.get("status_queued", 0)
        self.require_key = kw.get("require_key", False)
        self.key = kw.get("key", "secret-key-abc")
        self.picture_answer = kw.get("picture_answer", "correct")   # correct | wrong
        self.reuse_mode = kw.get("reuse_mode", "fixed")             # fixed | broken | none
        self.abort_long = kw.get("abort_long", False)
        self.chat_delay = kw.get("chat_delay", 0.0)
        self.lock = threading.Lock()
        self.inflight = 0
        self.requests = []                                          # every chat body, for the assertions


class FakeHandler(BaseHTTPRequestHandler):
    server_version = "FakeSaguaro/1.0"

    def log_message(self, *a):                                        # silence the request log
        pass

    @property
    def st(self):
        return self.server.st

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self):
        if not self.st.require_key:
            return True
        auth = self.headers.get("Authorization", "")
        given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
        return given == self.st.key

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/")
        if path == "/health":
            if self.st.health_status != "ok":
                return self._send(503, {"status": self.st.health_status})
            return self._send(200, {"status": "ok", "model": "" if self.st.no_model else self.st.model,
                                    "max_context": self.st.health_max_context, "images": self.st.health_images,
                                    "version": "test"})
        if path == "/status":
            if not self._authorized():
                return self._send(401, {"error": {"message": "missing key"}})
            with self.st.lock:
                busy = self.st.status_busy or self.st.inflight > 0
                queued = self.st.status_queued
            return self._send(200, {"busy": busy, "queued": queued})
        if path in ("/v1/models", "/models"):
            if not self._authorized():
                return self._send(401, {"error": {"message": "missing key"}})
            return self._send(200, {"data": [] if self.st.no_model else [{"id": self.st.model}]})
        return self._send(404, {"error": {"message": "not found"}})

    def do_POST(self):
        path = self.path.split("?")[0].rstrip("/")
        if path != "/v1/chat/completions":
            return self._send(404, {"error": {"message": "not found"}})
        if not self._authorized():
            return self._send(401, {"error": {"message": "missing or wrong API key"}})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
        except (ValueError, TypeError):
            return self._send(400, {"error": {"message": "bad body"}})
        with self.st.lock:
            self.st.inflight += 1
            self.st.requests.append(body)
        try:
            self._chat(body)
        finally:
            with self.st.lock:
                self.st.inflight -= 1

    def _chat(self, body):
        st = self.st
        if st.chat_delay:
            time.sleep(st.chat_delay)
        messages = body.get("messages") or []
        text = last_message_text(messages)
        has_picture = any(isinstance(m.get("content"), list)
                          and any(p.get("type") == "image_url" for p in m["content"]) for m in messages)
        prompt = prompt_tokens_of(messages)

        # #37's stall arm: a long prompt the engine's stall watch ends with "no progress".
        if st.abort_long and "Summarise the passage" in text:
            return self._send(500, {"error": {"message":
                "the engine stopped: no progress for 60 s during a request (reading a prompt into a batch slot)"}})

        # #36's "another picture": the first picture was replaced - answer the NEW colour, reuse nothing past it.
        if has_picture and "was replaced" in text:
            rgb = first_picture_rgb(messages)
            return self._answer(answers_name(rgb) if rgb else "unknown", prompt, reused=0)

        if has_picture:
            if st.picture_answer == "wrong":
                answer = "white"
            else:
                rgb = first_picture_rgb(messages)
                answer = answers_name(rgb) if rgb else "unknown"
            reused = self.reused_for(prompt, messages, has_picture=True)
        else:
            answer = "ready"
            reused = self.reused_for(prompt, messages, has_picture=False)
        self._answer(answer, prompt, reused=reused)

    def reused_for(self, prompt, messages, has_picture):
        """The reuse figure this server reports.  Text always reuses correctly (the fix leaves text matching as it
        was); a picture conversation follows the test's reuse_mode."""
        if not has_picture or self.st.reuse_mode == "fixed":
            new = tokens_of(messages[-1:])
            return max(0, prompt - new)
        if self.st.reuse_mode == "broken":
            return min(20, prompt)
        return None                                                    # "none": no figure at all

    def _answer(self, answer, prompt, reused):
        out = {"id": "chatcmpl-fake", "object": "chat.completion", "model": self.st.model,
               "choices": [{"index": 0, "message": {"role": "assistant", "content": answer},
                            "finish_reason": "stop"}],
               "usage": {"prompt_tokens": prompt, "completion_tokens": len(answer.split()),
                         "total_tokens": prompt + len(answer.split())}}
        if self.st.reuse_mode != "none" or reused is not None:
            out["usage"]["prompt_tokens_details"] = {"cached_tokens": reused or 0}
            out["timings"] = {"cache_n": reused or 0, "prompt_n": max(0, prompt - (reused or 0)),
                              "prompt_ms": 1.0, "predicted_n": 1, "predicted_ms": 1.0}
        self._send(200, out)


def answers_name(rgb):
    name = rgb_to_name(rgb)
    return (name or "unknown") + "."


class FakeServer:
    """A fake Saguaro on an ephemeral port, configured by a FakeState."""

    def __init__(self, **kw):
        self.st = FakeState(**kw)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeHandler)
        self.httpd.st = self.st
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        return False

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"


def run_script(args, timeout_state=None):
    """Run picture_beside.main(argv) with stdout/stderr captured; return (rc, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = PB.main(args)
    return rc, out.getvalue(), err.getvalue()


BASE = ["--ready-timeout", "0", "--busy-wait", "0.4", "--text-tokens", "120", "--turn-tokens", "120",
        "--long-tokens", "400", "--img-size", "32", "--img-max-tokens", "8", "--request-timeout", "20"]


# --------------------------------------------------------------------------------------------- the tests

class TestPureFunctions(unittest.TestCase):
    def test_solid_png_round_trips(self):
        for name, rgb, _ in PB.COLORS:
            png = PB.solid_png(40, 30, rgb)
            got, size = decode_solid_png(png)
            self.assertEqual(got, tuple(rgb), name)
            self.assertEqual(size, (40, 30))

    def test_solid_png_is_a_real_png(self):
        png = PB.solid_png(8, 8, (1, 2, 3))
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertIn(b"IHDR", png)
        self.assertIn(b"IEND", png)

    def test_filler_is_deterministic_and_varies_by_seed(self):
        self.assertEqual(PB.filler(60, "a"), PB.filler(60, "a"))
        self.assertNotEqual(PB.filler(60, "a"), PB.filler(60, "b"))
        self.assertGreater(len(PB.filler(60, "a")), 60 * 4)          # ~4 chars a token, at least

    def test_read_figures_spellings(self):
        self.assertEqual(PB.read_figures({"usage": {"prompt_tokens": 100,
                                                    "prompt_tokens_details": {"cached_tokens": 40}}}), (100, 40, 60))
        self.assertEqual(PB.read_figures({"usage": {"prompt_tokens": 100}, "timings": {"cache_n": 30}}),
                         (100, 30, 70))
        self.assertEqual(PB.read_figures({"usage": {"prompt_tokens": 100}}), (100, None, None))
        self.assertEqual(PB.read_figures({}), (None, None, None))

    def test_colour_of_answer(self):
        self.assertTrue(PB.colour_of_answer("Red.", PB.COLORS[0]))
        self.assertTrue(PB.colour_of_answer("The image is violet.", PB.COLORS[5]))
        self.assertTrue(PB.colour_of_answer("mostly ORANGE", PB.COLORS[4]))
        self.assertFalse(PB.colour_of_answer("blue", PB.COLORS[0]))
        self.assertFalse(PB.colour_of_answer("", PB.COLORS[0]))

    def test_with_other_picture_swaps_only_the_picture(self):
        m = PB.picture_message((220, 20, 20), "q", 16)
        m2 = PB.with_other_picture(m, (30, 60, 220), 16)
        self.assertEqual(m2["content"][1], m["content"][1])           # the question is kept
        self.assertNotEqual(m2["content"][0]["image_url"]["url"], m["content"][0]["image_url"]["url"])
        self.assertEqual(rgb_to_name(decode_solid_png(
            base64.b64decode(m2["content"][0]["image_url"]["url"].split(",", 1)[1]))[0]), "blue")

    def test_with_other_picture_needs_a_picture(self):
        with self.assertRaises(ValueError):
            PB.with_other_picture({"role": "user", "content": "plain"}, (0, 0, 0), 16)


class TestPreflight(unittest.TestCase):
    def test_refuses_when_another_request_is_running(self):
        with FakeServer(status_busy=True) as srv:
            rc, out, err = run_script(["--url", srv.url, *BASE, "--only", "35"])
        self.assertEqual(rc, 2)
        self.assertIn("refusing", err)
        self.assertIn("another request is running", err)

    def test_refuses_when_queued(self):
        with FakeServer(status_queued=2) as srv:
            rc, out, err = run_script(["--url", srv.url, *BASE, "--only", "35"])
        self.assertEqual(rc, 2)
        self.assertIn("refusing", err)

    def test_refuses_when_not_ready(self):
        with FakeServer(health_status="loading") as srv:
            rc, out, err = run_script(["--url", srv.url, *BASE, "--only", "35"])
        self.assertEqual(rc, 2)
        self.assertIn("refusing", err)

    def test_refuses_when_no_model_is_named(self):
        with FakeServer(no_model=True) as srv:
            rc, out, err = run_script(["--url", srv.url, *BASE, "--only", "35"])
        self.assertEqual(rc, 2)
        self.assertIn("no model", err)

    def test_unknown_check_is_a_usage_error(self):
        with FakeServer() as srv:
            rc, out, err = run_script(["--url", srv.url, *BASE, "--only", "99"])
        self.assertEqual(rc, 2)
        self.assertIn("unknown check", err)

    def test_refuses_when_the_key_file_is_missing(self):
        with FakeServer() as srv:
            rc, out, err = run_script(["--url", srv.url, *BASE, "--key-file", "no/such/key", "--only", "35"])
        self.assertEqual(rc, 2)
        self.assertIn("key-file", err)


class TestCheck35(unittest.TestCase):
    def test_pass_when_every_colour_is_named_beside_traffic(self):
        # chat_delay long enough that the two text requests are still in flight when the picture is sent, so the
        # "picture sent while the server was busy" path is the one exercised.
        with FakeServer(chat_delay=0.3) as srv:
            rc, out, err = run_script(["--url", srv.url, *BASE, "--only", "35"])
        self.assertEqual(rc, 0, out + err)
        self.assertIn("PASS 35 picture beside traffic", out)
        self.assertIn("6/6 colours named", out)
        self.assertIn("busy in", out)
        self.assertNotIn("busy in 0/6", out)          # the picture really arrived beside running traffic
        self.assertIn("PASS 35 two pictures at once", out)
        self.assertIn("2/2 named", out)

    def test_fail_when_the_picture_is_dropped(self):
        with FakeServer(chat_delay=0.05, picture_answer="wrong") as srv:
            rc, out, err = run_script(["--url", srv.url, *BASE, "--only", "35"])
        self.assertEqual(rc, 1, out + err)
        self.assertIn("FAIL 35 picture beside traffic", out)
        self.assertIn("0/6 colours named", out)

    def test_skip_when_the_server_serves_no_pictures(self):
        with FakeServer(health_images=False) as srv:
            rc, out, err = run_script(["--url", srv.url, *BASE, "--only", "35"])
        self.assertEqual(rc, 0, out + err)
        self.assertIn("SKIP 35 picture beside traffic", out)
        self.assertIn("SKIP 35 two pictures at once", out)


class TestCheck36(unittest.TestCase):
    def test_pass_when_the_chat_resumes_past_its_first_picture(self):
        with FakeServer() as srv:
            rc, out, err = run_script(["--url", srv.url, *BASE, "--only", "36", "--chat-turns", "3"])
        self.assertEqual(rc, 0, out + err)
        self.assertIn("PASS 36 picture chat reuse", out)
        self.assertIn("PASS 36 another picture", out)
        self.assertIn("PASS 36 text chat reuse", out)

    def test_fail_when_a_turn_re_reads_from_before_the_picture(self):
        with FakeServer(reuse_mode="broken") as srv:
            rc, out, err = run_script(["--url", srv.url, *BASE, "--only", "36", "--chat-turns", "3"])
        self.assertEqual(rc, 1, out + err)
        self.assertIn("FAIL 36 picture chat reuse", out)
        self.assertIn("TOO MUCH", out)

    def test_skip_when_no_reuse_figures_are_reported(self):
        with FakeServer(reuse_mode="none") as srv:
            rc, out, err = run_script(["--url", srv.url, *BASE, "--only", "36", "--chat-turns", "3"])
        self.assertEqual(rc, 0, out + err)
        self.assertIn("SKIP 36 picture chat reuse", out)
        self.assertIn("no reuse figures", out)

    def test_another_picture_is_named_and_not_reused(self):
        with FakeServer() as srv:
            rc, out, err = run_script(["--url", srv.url, *BASE, "--only", "36", "--chat-turns", "2"])
        self.assertEqual(rc, 0, out + err)
        line = [l for l in out.splitlines() if l.startswith("PASS 36 another picture") or
                l.startswith("FAIL 36 another picture")]
        self.assertTrue(line, out)
        self.assertIn("names the new colour yellow", line[0])


class TestCheck37(unittest.TestCase):
    def test_pass_when_all_three_long_prompts_finish(self):
        with FakeServer() as srv:
            rc, out, err = run_script(["--url", srv.url, *BASE, "--only", "37"])
        self.assertEqual(rc, 0, out + err)
        self.assertIn("PASS 37 encoder idle stop beside long reads", out)
        self.assertIn("3/3 long prompts finished", out)
        self.assertIn("vision.elastic_idle_s", out)                    # the hint names the setting

    def test_fail_when_a_long_prompt_hits_the_stall_watch(self):
        with FakeServer(abort_long=True) as srv:
            rc, out, err = run_script(["--url", srv.url, *BASE, "--only", "37"])
        self.assertEqual(rc, 1, out + err)
        self.assertIn("FAIL 37 encoder idle stop beside long reads", out)
        self.assertIn("no progress", out)

    def test_skip_when_the_context_is_too_small(self):
        with FakeServer(health_max_context=512) as srv:
            rc, out, err = run_script(["--url", srv.url, *BASE, "--only", "37", "--long-tokens", "4000"])
        self.assertEqual(rc, 0, out + err)
        self.assertIn("SKIP 37 encoder idle stop beside long reads", out)
        self.assertIn("too small", out)


class TestKeyHandling(unittest.TestCase):
    def test_key_is_sent_and_never_printed(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        key_file = SCRATCH / "key"
        key_file.write_text("secret-key-abc\n", encoding="utf-8")
        with FakeServer(require_key=True, key="secret-key-abc", chat_delay=0.0) as srv:
            rc, out, err = run_script(["--url", srv.url, *BASE, "--key-file", str(key_file), "--only", "35"])
        self.assertEqual(rc, 0, out + err)
        self.assertNotIn("secret-key-abc", out)
        self.assertNotIn("secret-key-abc", err)
        # the server saw the key on its requests
        self.assertTrue(srv.st.requests)

    def test_missing_key_fails_the_requests(self):
        with FakeServer(require_key=True, key="secret-key-abc") as srv:
            rc, out, err = run_script(["--url", srv.url, *BASE, "--only", "35"])
        self.assertNotIn("secret-key-abc", out)
        self.assertNotIn("secret-key-abc", err)
        self.assertEqual(rc, 1, out + err)                              # the requests were refused -> FAIL


class TestTimeLimit(unittest.TestCase):
    def test_zero_limit_skips_everything(self):
        with FakeServer() as srv:
            rc, out, err = run_script(["--url", srv.url, *BASE, "--total-timeout", "0", "--only", "35,36,37"])
        self.assertEqual(rc, 0, out + err)
        self.assertIn("time limit was reached", out)


class ReviewNits(unittest.TestCase):
    def test_violet_names_the_purple_picture(self):
        purple = next(c for c in PB.COLORS if c[0] == "purple")
        self.assertTrue(PB.colour_of_answer("It is violet.", purple))
        self.assertFalse(PB.colour_of_answer("It is blue.", purple))

    def test_nobody_listening_is_a_refusal(self):
        with self.assertRaises(PB.Refused):
            PB.Client("http://127.0.0.1:9", request_timeout=3).health()


if __name__ == "__main__":
    unittest.main(verbosity=2)