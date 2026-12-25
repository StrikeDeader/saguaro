#!/usr/bin/env python3
"""tools/card_tests/picture_beside.py - one script that proves GitHub PRs #35, #36 and #37 on a real card.

The three fixes (ref/PR35.md, ref/PR36.md, ref/PR37.md; the code itself lives on saguaro/q1-pr-35-37 and is NOT
copied here) are each about a PICTURE meeting TRAFFIC, which is why a single-request smoke test never caught them
and why a card running several conversations at once is the only place they can be shown:

  #35  a picture prompt no longer joins the reads beside the slots, where its picture was dropped.  Before: with
       other requests running the picture was read through the queued pieces WITHOUT its embeddings, so the model
       answered about a blank picture ("majoritairement blanche" for a red one).  Shown here: two text requests
       answering, a third carrying a picture arriving beside them - the answer must name the picture's colour -
       over six solid colours, then two picture requests at once.

  #36  a picture conversation resumes past its first picture on the slot admission path.  Before: every turn of a
       picture chat was re-read from the checkpoint BEFORE its first picture.  Shown here: a ~4K-token picture chat
       of four turns where each turn's re-read tokens (usage / timings, whatever the server returns) are the new
       turn's only; then the same history with ANOTHER picture (same size, so the same tokens) that must NOT reuse
       past the picture and whose answer names the new colour; a text chat beside it keeps its reuse.

  #37  a VRECLAIM no longer holds the reads that hold the loan it waits for.  Before: the elastic picture encoder's
       idle stop (30 s without a picture) while several prompts are being read could hang the engine until the stall
       watch ended it ("no progress for 60 s during a request").  Shown here: one picture (the encoder starts), then
       three long (~20K-token) different prompts while that idle stop comes - all three finish, no "no progress"
       abort, the server still healthy.

It talks to a RUNNING Saguaro over HTTP only - stdlib only (urllib, json, zlib, struct), no engine, no GPU, no
third-party package - so the same file runs from any python on a T4, a P40, an RX 9070 XT box and the Mac.  It asks
/health first (readiness, the model, the context, whether pictures are served at all) and refuses while another
request is running (/status), so its own measurements are not polluted by unrelated traffic.  It never prints the
API key (--key-file); the key rides only in the Authorization / x-api-key header.

    picture_beside.py --url http://127.0.0.1:8093 [--key-file F] [--only 35,36,37]
                      [--total-timeout 600] [--request-timeout 300] [--ready-timeout 120]
                      [--text-tokens 1200] [--chat-target-tokens 4000] [--chat-turns 4]
                      [--long-tokens 20000] [--reuse-fraction 0.5] [--reuse-margin 64]
                      [--img-size 384] [--thinking off]

One line per check, PASS / FAIL / SKIP with its numbers; exit 0 when nothing failed (a SKIP is not a failure - it
names what was not exercised), 1 on any FAIL, 2 on a refusal (server busy, not ready, bad arguments).  The picture
encoder's idle stop is 30 s by default; the setting that shortens it - the run config's vision.elastic_idle_s - is
printed as a hint for #37 and is NEVER changed by this script.

The card run (the manager's; REPORT-rc2-picture-cardtest.md carries the exact commands): start a TEST COPY of the
model's config on a spare port with at least two conversations at once ("parallel" >= 2, so #35's and #37's traffic
is real), wait for /health to be ok, then point this script at it.  The picture bytes, the reuse arithmetic and the
check logic are unit-tested without a card, a server or a GPU by tools/card_tests/test_picture_beside.py (a fake
Saguaro, under 30 s).
"""
from __future__ import annotations

import argparse
import base64
import json
import random
import socket
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib

# The six solid colours #35 asks about.  Each is a saturated, unmistakable RGB; the last field lists the words the
# model's answer must contain (case-insensitive) for the round to pass.  All pictures share one size (--img-size), so
# #36's "another picture" really is the same size and the same token count.
COLORS = (
    ("red",    (220,  20,  20), ("red",)),
    ("green",  ( 20, 175,  45), ("green",)),
    ("blue",   ( 30,  60, 220), ("blue",)),
    ("yellow", (240, 210,  20), ("yellow",)),
    ("orange", (240, 130,  20), ("orange",)),
    ("purple", (140,  40, 200), ("purple", "violet")),
)

# A deterministic word pool for the filler (#36's growth and #37's long prompts), ~4 characters a token as the other
# card prompts assume (tools/card_tests/p40_repeatability.py).  The exact count does not matter - every check reads
# the server's OWN token figures, never a guess.
WORDS = (
    "the of and a to in is you that it was for on are as with his they i at be this have from or one had by word "
    "but not what all were we when your can said there use an each which she do how their if will up other about "
    "out many then them these so some her would make like him into time has look two more write go see number no "
    "way could people my than first water been call who oil its now find long down day did get come made may part "
    "over new sound take only little work know place year live me back give most very after thing our just name "
    "good sentence man think say great where help through much before line right too means old any same tell boy "
    "follow came want show also around form three small set put end does another well large must big even such "
    "because turn here why ask went men read need land different home us move try kind hand picture again animal "
    "point mother world near build self earth father head stand own page should country found answer school grow "
    "study still learn plant cover food sun four keep face final education something event open matter eye every "
    "letter field door policy course role best love reason month car heart money service mouth police river size "
    "home hand large small next early important few public bad able water light voice town road arm rule pair miss "
    "farm wind coast fact garden village metal lift root paint fall mountain church island forest square ship "
    "value fight solution truth season interest state problem hand mind dark side east west north south light "
).split()

THINK_OFF_KWARGS = {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "off"}
THINK_ON_KWARGS = {}


# --------------------------------------------------------------------------------------------- the pictures

def solid_png(w: int, h: int, rgb: tuple) -> bytes:
    """A truecolour PNG of one solid colour, written with struct + zlib (no image library): colour type 2 (RGB), bit
    depth 8, filter 0 per row - the shape the vision reader accepts (tools/qwen4/vision_smoke.py builds its pictures
    the same way)."""
    r, g, b = rgb
    row = bytes((r, g, b)) * w
    raw = bytearray()
    for _ in range(h):
        raw.append(0)                      # the filter byte: none
        raw.extend(row)

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b""))


def data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


def picture_part(rgb: tuple, size: int) -> dict:
    return {"type": "image_url", "image_url": {"url": data_url(solid_png(size, size, rgb))}}


def picture_message(rgb: tuple, question: str, size: int) -> dict:
    """The OpenAI image turn: a picture part and the question, as serve/preprocess and the card tools send them."""
    return {"role": "user", "content": [picture_part(rgb, size), {"type": "text", "text": question}]}


def with_other_picture(message: dict, rgb: tuple, size: int) -> dict:
    """The same message with its picture replaced by another colour (same size, so the same tokens) - #36's 'another
    picture is never taken for the first one'."""
    if not isinstance(message.get("content"), list):
        raise ValueError("the picture message carries no picture parts")
    content = [picture_part(rgb, size) if p.get("type") == "image_url" else p for p in message["content"]]
    return {**message, "content": content}


def colour_of_answer(answer: str, colour: tuple) -> bool:
    """Did the model name this colour?  (case-insensitive; a bare word or a sentence both pass)."""
    low = (answer or "").lower()
    return any(name in low for name in colour[2])


# --------------------------------------------------------------------------------------------- the filler

def filler(n_tokens: int, seed: str) -> str:
    """About n_tokens of deterministic prose (~4 characters a token), for #36's growth and #37's long prompts.  A fixed
    seed makes the text reproducible; different seeds make #37's three prompts genuinely different."""
    rng = random.Random(seed)
    out, got = [], 0
    while got < n_tokens * 4:
        w = rng.choice(WORDS)
        out.append(w)
        got += len(w) + 1
    return " ".join(out)


# --------------------------------------------------------------------------------------------- the HTTP client

class Refused(Exception):
    """The server will not take the request: an HTTP error answer, or a body that is not what was asked.  An HTTP
    error also carries the code as `.status` (post_stream sets it; a check can count a 503 as such)."""


class StreamClosed(Exception):
    """A stream's connection was closed on purpose (its stop event was set): the server reads the dropped
    connection as the client going away and cancels its own request (serve/server.py's watch_client) - so a tool
    that stops cancels what it started, and the stream ends as StreamClosed instead of an error."""


def _drop_stream(r) -> None:
    """Shut a stream's connection down AT ONCE from another thread, so a read blocked on the network ends at once
    and the server's client-watch reads the FIN as the client going away (it cancels its own request).

    shutdown(SHUT_RDWR) only - NOT close(): closing the response from here races the read it is meant to end (the
    reader wakes on the empty socket and closes the connection itself, a plain close() from here doubles up on it
    and http.client trips on the already-cleared file - measured: AttributeError on 3.13).  The blocked read comes
    back empty and the response closes on the streaming thread's own path.  The socket is found through the
    response's buffered reader (fp.raw._sock, http.client's own shape); without it there is nothing to shut down
    and the stream runs on (the stop still ends it at the next line boundary)."""
    try:
        sock = getattr(getattr(r, "fp", None), "raw", None)
        sock = getattr(sock, "_sock", None)
        if sock is not None:
            sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


class Client:
    """The script's whole side of HTTP: the base URL, the key (never printed), and the calls the checks make.  Every
    request carries the key when one was given; every read has a timeout; an HTTP error answer is returned as
    (status, body) so a check can report the server's own words instead of dying."""

    def __init__(self, url: str, key: str = "", request_timeout: float = 300.0):
        self.base = url.rstrip("/")
        self.key = key
        self.request_timeout = request_timeout

    def _headers(self, ctype: bool = False) -> dict:
        h = {"Content-Type": "application/json"} if ctype else {}
        if self.key:
            h["Authorization"] = "Bearer " + self.key
            h["x-api-key"] = self.key
        return h

    def _open(self, req: urllib.request.Request, timeout: float):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            try:
                body = json.loads(e.read().decode("utf-8", "replace"))
            except Exception:                                      # noqa: BLE001
                body = {}
            return e.code, body
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:   # (nobody listens, or no answer in time)
            raise Refused(f"no answer from {self.base}: {getattr(e, 'reason', e)}") from None

    def get(self, path: str, timeout: float | None = None):
        return self._open(urllib.request.Request(self.base + path, headers=self._headers()),
                          timeout or self.request_timeout)

    def post(self, path: str, body: dict, timeout: float | None = None):
        data = json.dumps(body, ensure_ascii=False).encode()
        return self._open(urllib.request.Request(self.base + path, data=data, headers=self._headers(ctype=True)),
                          timeout or self.request_timeout)

    def post_stream(self, path: str, body: dict, timeout: float | None = None, stop=None):
        """POST a body and yield the answer's lines as they arrive (the SSE stream of /v1/chat/completions with
        stream=True), instead of waiting for the whole answer - the streaming half of `post`, on the same client.
        `stop`: a threading.Event; while it is unset the stream runs, when it is set the connection is closed (the
        server reads the drop as the client going away and cancels its own request) and `StreamClosed` ends the
        stream.  An HTTP error answer raises `Refused` carrying the status as `.status`, as everywhere here."""
        data = json.dumps(body, ensure_ascii=False).encode()
        req = urllib.request.Request(self.base + path, data=data, headers=self._headers(ctype=True))
        try:
            r = urllib.request.urlopen(req, timeout=timeout or self.request_timeout)
        except urllib.error.HTTPError as e:
            try:
                payload = json.loads(e.read().decode("utf-8", "replace"))
            except Exception:                                      # noqa: BLE001
                payload = {}
            msg = (payload.get("error") or {}).get("message") if isinstance(payload, dict) else None
            err = Refused(f"HTTP {e.code}: {msg or json.dumps(payload)[:200]}")
            err.status = e.code
            raise err from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:   # (nobody listens, or no answer in time)
            raise Refused(f"no answer from {self.base}: {getattr(e, 'reason', e)}") from None
        done = threading.Event()
        if stop is not None:
            def _watch():
                while not done.wait(0.25):
                    if stop.is_set():
                        _drop_stream(r)     # the server's watch reads the drop and cancels the request
                        return
            threading.Thread(target=_watch, daemon=True, name="stream-stop").start()
        try:
            with r:
                for raw in r:
                    yield raw.decode("utf-8", "replace")
        except (OSError, ValueError):
            if stop is not None and stop.is_set():
                raise StreamClosed() from None
            raise
        finally:
            done.set()
        # the underlying stream ended on its own: when a stop was set that end is OUR close (the socket was shut
        # down, so the read came back empty), not the answer's natural [DONE] - say it was cut, do not pass it off
        # as a whole answer.  A natural end leaves stop unset and falls through.
        if stop is not None and stop.is_set():
            raise StreamClosed()

    def health(self) -> dict:
        code, body = self.get("/health", timeout=min(30.0, self.request_timeout))
        if code != 200 or not isinstance(body, dict):
            raise Refused(f"/health answered HTTP {code}, not the ready page")
        return body

    def status(self) -> dict | None:
        code, body = self.get("/status", timeout=min(15.0, self.request_timeout))
        return body if code == 200 and isinstance(body, dict) else None

    def chat(self, model: str, messages: list, max_tokens: int, thinking: bool = False,
             timeout: float | None = None) -> dict:
        body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
                **(THINK_OFF_KWARGS if not thinking else THINK_ON_KWARGS)}
        code, resp = self.post("/v1/chat/completions", body, timeout=timeout or self.request_timeout)
        if code != 200:
            msg = (resp.get("error") or {}).get("message") if isinstance(resp, dict) else None
            raise Refused(f"HTTP {code}: {msg or json.dumps(resp)[:200]}")
        if not isinstance(resp, dict):
            raise Refused(f"the answer is not a JSON object: {str(resp)[:120]}")
        return resp

    def model_id(self) -> str:
        code, body = self.get("/v1/models", timeout=min(30.0, self.request_timeout))
        if code == 200 and isinstance(body, dict):
            data = body.get("data") or []
            if data and isinstance(data[0], dict) and data[0].get("id"):
                return str(data[0]["id"])
        return ""


def answer_text(reply: dict) -> str:
    """The answer's text from a chat-completions reply ("" when there is none)."""
    try:
        return (reply["choices"][0]["message"].get("content") or "").strip()
    except (KeyError, IndexError, TypeError, AttributeError):
        return ""


def read_figures(reply: dict):
    """(prompt_tokens, reused, read) from a reply's usage / timings - the reuse under whatever name the server carries
    it: timings.cache_n, else usage.prompt_tokens_details.cached_tokens.  read = prompt - reused.  reused and read are
    None when the server reports no reuse figure (the check then SKIPs its reuse half)."""
    usage = reply.get("usage") if isinstance(reply.get("usage"), dict) else {}
    prompt = usage.get("prompt_tokens")
    timings = reply.get("timings") if isinstance(reply.get("timings"), dict) else {}
    reused = None
    for src in (timings.get("cache_n"), (usage.get("prompt_tokens_details") or {}).get("cached_tokens")):
        if isinstance(src, int):
            reused = src
            break
    if not isinstance(prompt, int):
        return None, None, None
    if reused is None:
        return prompt, None, None
    return prompt, reused, max(0, prompt - reused)


# --------------------------------------------------------------------------------------------- the run

class Run:
    """One run's state and voice: the deadline, the emit of one PASS/FAIL/SKIP line per check, the counters."""

    def __init__(self, client: Client, opts, model: str, health: dict):
        self.client = client
        self.opts = opts
        self.model = model
        self.health = health
        self.t0 = time.time()
        self.n_pass = self.n_fail = self.n_skip = 0

    def elapsed(self) -> float:
        return time.time() - self.t0

    def time_left(self) -> float:
        return self.opts.total_timeout - self.elapsed()

    def out_of_time(self) -> bool:
        return self.time_left() <= 0

    def emit(self, status: str, name: str, detail: str) -> None:
        print(f"{status} {name}: {detail}", flush=True)
        if status == "PASS":
            self.n_pass += 1
        elif status == "FAIL":
            self.n_fail += 1
        else:
            self.n_skip += 1

    def ctx_room(self) -> int:
        mc = self.health.get("max_context")
        return mc if isinstance(mc, int) else 0


def _fire(client: Client, model: str, messages: list, max_tokens: int, thinking: bool = False):
    """Start one chat request in a daemon thread; return (thread, box) whose box['res'] becomes ('ok', reply) or
    ('refused'/'error', text) when it finishes.  Used wherever several requests must be in flight at once."""
    box: dict = {}

    def go():
        try:
            box["res"] = ("ok", client.chat(model, messages, max_tokens, thinking=thinking))
        except Refused as e:
            box["res"] = ("refused", str(e))
        except Exception as e:                                     # noqa: BLE001
            box["res"] = ("error", f"{type(e).__name__}: {e}")

    t = threading.Thread(target=go, daemon=True)
    t.start()
    return t, box


def _take(t, box, run: Run) -> tuple:
    """Join the thread behind a _fire (bounded by the run's time left and the request timeout) and answer its result:
    ('ok', reply) / ('refused'|'error', text) / (None, 'no answer in time')."""
    t.join(max(0.1, min(run.time_left(), run.opts.request_timeout + 10.0)))
    return box.get("res") or (None, "no answer in time")


def _wait_busy(run: Run, wait_s: float) -> bool:
    """Wait until /status shows a request running (the ones this check just fired), so the next request truly arrives
    beside them.  True when seen, False when the wait ran out (the request still goes; the check reports what it saw)."""
    deadline = time.time() + wait_s
    while time.time() < deadline:
        st = run.client.status()
        if st and (st.get("busy") or (st.get("queued") or 0) > 0):
            return True
        time.sleep(0.2)
    return False


def run35(run: Run) -> None:
    """#35 - the picture seen beside traffic.  Six rounds: two text requests started, a picture request sent while
    they run, all three answering - the picture's answer must name its colour.  Then two picture requests at once."""
    if not run.health.get("images"):
        run.emit("SKIP", "35 picture beside traffic", "the server serves no pictures (/health images=false)")
        run.emit("SKIP", "35 two pictures at once", "the server serves no pictures (/health images=false)")
        return
    o = run.opts
    q = "What colour is this picture? Answer with the colour only."
    named = refused = busy_rounds = text_ok = text_total = 0
    wrong = []                                       # what a picture was called instead: the FAIL line's evidence
    for colour in COLORS:
        name, rgb, _names = colour
        if run.out_of_time():
            run.emit("SKIP", "35 picture beside traffic",
                     f"the {o.total_timeout:g} s time limit was reached after {named}/{len(COLORS)} colours")
            run.emit("SKIP", "35 two pictures at once", f"the {o.total_timeout:g} s time limit was reached")
            return
        # A long and a short text request: the short one frees a slot first, so the picture is admitted and read while
        # the long one is still reading or decoding - the traffic-beside picture #35 is about.
        long_p = filler(o.text_tokens, f"35L-{name}") + "\nReply with the single word: ready."
        short_p = filler(max(200, o.text_tokens // 3), f"35S-{name}") + "\nReply with the single word: ready."
        t_long, b_long = _fire(run.client, run.model, [{"role": "user", "content": long_p}], o.img_max_tokens, o.thinking)
        t_short, b_short = _fire(run.client, run.model, [{"role": "user", "content": short_p}], o.img_max_tokens, o.thinking)
        busy = _wait_busy(run, o.busy_wait)
        busy_rounds += 1 if busy else 0
        t_pic, b_pic = _fire(run.client, run.model, [picture_message(rgb, q, o.img_size)], o.img_max_tokens, o.thinking)
        for t, b in ((t_long, b_long), (t_short, b_short)):
            res = _take(t, b, run)
            text_total += 1
            if res[0] == "ok" and answer_text(res[1]):
                text_ok += 1
        res = _take(t_pic, b_pic, run)
        if res[0] == "ok":
            if colour_of_answer(answer_text(res[1]), colour):
                named += 1
            else:
                wrong.append(f"{name}: {answer_text(res[1])[:30]!r}")
        elif res[0] in ("refused", "error"):
            refused += 1
    # Two picture requests at once (two colours, both in flight together).
    pair_named = pair_refused = 0
    if not run.out_of_time():
        a, b = COLORS[0], COLORS[3]
        jobs = [_fire(run.client, run.model, [picture_message(c[1], q, o.img_size)], o.img_max_tokens, o.thinking)
                for c in (a, b)]
        for colour, (t, box) in ((a, jobs[0]), (b, jobs[1])):
            res = _take(t, box, run)
            if res[0] == "ok" and colour_of_answer(answer_text(res[1]), colour):
                pair_named += 1
            elif res[0] == "ok":
                wrong.append(f"pair {colour[0]}: {answer_text(res[1])[:30]!r}")
            elif res[0] in ("refused", "error"):
                pair_refused += 1
    else:
        run.emit("SKIP", "35 two pictures at once", f"the {o.total_timeout:g} s time limit was reached")
        return
    ok = named == len(COLORS) and not refused and pair_named == 2 and not pair_refused
    run.emit("PASS" if ok else "FAIL", "35 picture beside traffic",
             f"{named}/{len(COLORS)} colours named beside running text (text answered {text_ok}/{text_total}; "
             f"picture sent while the server was busy in {busy_rounds}/{len(COLORS)} rounds; "
             f"{refused} picture request(s) refused){'; wrong: ' + ', '.join(wrong) if wrong else ''}")
    run.emit("PASS" if (pair_named == 2 and not pair_refused) else "FAIL", "35 two pictures at once",
             f"{pair_named}/2 named their colour beside each other ({pair_refused} refused) ({run.elapsed():.0f} s)")


def run36(run: Run) -> None:
    """#36 - the picture conversation resumes past its first picture.  A ~4K-token picture chat of four turns: each
    turn's re-read tokens are the new turn's only.  Then the same history with ANOTHER picture: no reuse past the
    picture, and the answer names the new colour.  A text chat beside it keeps its reuse."""
    if not run.health.get("images"):
        for nm in ("36 picture chat reuse", "36 another picture", "36 text chat reuse"):
            run.emit("SKIP", nm, "the server serves no pictures (/health images=false)")
        return
    o = run.opts
    name_a, rgb_a, _ = COLORS[0]
    name_b, rgb_b, _ = COLORS[3]                     # the other picture: same size, a different colour

    # The text chat beside, in its own thread: two turns, the second must reuse the first (the fix leaves text
    # matching as it was).  Two filler turns so the reuse figures are substantial, not a handful of tokens.
    tbox: dict = {}

    def text_chat():
        try:
            m = [{"role": "user",
                  "content": filler(o.turn_tokens, "36-text1") + "\nWhat is the capital of France? One word."}]
            r1 = run.client.chat(run.model, m, o.img_max_tokens, thinking=o.thinking)
            m = m + [{"role": "assistant", "content": answer_text(r1) or "Paris."},
                     {"role": "user",
                      "content": filler(o.turn_tokens, "36-text2") + "\nAnd its country? One word."}]
            r2 = run.client.chat(run.model, m, o.img_max_tokens, thinking=o.thinking)
            tbox["res"] = ("ok", r1, r2)
        except Refused as e:
            tbox["res"] = ("refused", str(e))
        except Exception as e:                                     # noqa: BLE001
            tbox["res"] = ("error", f"{type(e).__name__}: {e}")

    tt = threading.Thread(target=text_chat, daemon=True)
    tt.start()

    # The picture chat, turn by turn.  Each turn's re-read (read) must be the new turn's only: at most the prompt's
    # growth over the previous turn (+ a margin for the template), with the previous prompt reused.
    msgs = [picture_message(rgb_a, "What colour is this picture? Answer with the colour only.", o.img_size)]
    prev_prompt = None
    turn_lines = []
    reuse_ok = True
    reuse_measured = False
    first_named = False
    hard_fail = ""
    for turn in range(1, o.chat_turns + 1):
        if run.out_of_time():
            run.emit("SKIP", "36 picture chat reuse", f"the {o.total_timeout:g} s time limit was reached at turn {turn}")
            tt.join(max(0.1, run.time_left()))
            run.emit("SKIP", "36 another picture", f"the {o.total_timeout:g} s time limit was reached")
            run.emit("SKIP", "36 text chat reuse", f"the {o.total_timeout:g} s time limit was reached")
            return
        try:
            reply = run.client.chat(run.model, msgs, o.img_max_tokens, thinking=o.thinking)
        except Refused as e:
            hard_fail = f"turn {turn}: {e}"
            break
        answer = answer_text(reply)
        prompt, reused, read = read_figures(reply)
        if turn == 1:
            first_named = colour_of_answer(answer, COLORS[0])
            turn_lines.append(f"turn 1 read {read if read is not None else '?'} of "
                              f"{prompt if prompt is not None else '?'} (the whole prompt, as a first turn must), "
                              f"answer {answer[:20]!r}")
        else:
            if prompt is not None and read is not None and prev_prompt is not None:
                reuse_measured = True
                growth = prompt - prev_prompt
                turn_ok = read <= growth + o.reuse_margin and (reused or 0) >= prev_prompt - o.reuse_margin
                reuse_ok = reuse_ok and turn_ok
                turn_lines.append(f"turn {turn} re-read {read} of {prompt} (growth {growth}, reused {reused}) "
                                  f"{'ok' if turn_ok else 'TOO MUCH - did not resume past the picture'}")
            else:
                turn_lines.append(f"turn {turn}: no reuse figures (prompt {prompt})")
        prev_prompt = prompt if prompt is not None else prev_prompt
        msgs = msgs + [{"role": "assistant", "content": answer or "ready."}]
        if turn < o.chat_turns:            # the next user turn is only appended when another turn follows, so the
            msgs = msgs + [{"role": "user",                           # history never ends on an unanswered user turn
                            "content": filler(o.turn_tokens, f"36-t{turn}")
                            + "\nReply with the single word: ready."}]

    tt.join(max(0.1, min(run.time_left(), o.request_timeout + 10.0)))
    tres = tbox.get("res")

    if hard_fail:
        run.emit("FAIL", "36 picture chat reuse", hard_fail)
        run.emit("FAIL", "36 another picture", f"not run - the picture chat failed ({hard_fail})")
        run.emit("FAIL", "36 text chat reuse", f"not run - the picture chat failed ({hard_fail})")
        return
    if not first_named:
        run.emit("FAIL", "36 picture chat reuse",
                 f"turn 1's answer does not name {name_a}: the picture was not seen ({'; '.join(turn_lines)})")
    elif not reuse_measured:
        run.emit("SKIP", "36 picture chat reuse",
                 "the server reports no reuse figures (usage / timings); turn 1 named the colour but the reuse "
                 "arithmetic could not be read")
    else:
        run.emit("PASS" if reuse_ok else "FAIL", "36 picture chat reuse",
                 "; ".join(turn_lines) + f" ({run.elapsed():.0f} s)")

    # The same history with ANOTHER picture: it must not reuse past the picture, and the answer names the new colour.
    if run.out_of_time():
        run.emit("SKIP", "36 another picture", f"the {o.total_timeout:g} s time limit was reached")
    else:
        swapped = [with_other_picture(msgs[0], rgb_b, o.img_size)] + msgs[1:]
        swapped = swapped + [{"role": "user",
                              "content": "The FIRST picture above was replaced. What colour is it NOW? One word."}]
        try:
            reply = run.client.chat(run.model, swapped, o.img_max_tokens, thinking=o.thinking)
            answer = answer_text(reply)
            prompt, reused, read = read_figures(reply)
            named_b = colour_of_answer(answer, COLORS[3])
            # not reused past the picture: little of the (changed) prompt may come from a stale state.  When the server
            # reports no figures the semantic check alone carries it.
            not_reused = (reused is None) or (prompt is not None and reused < o.reuse_fraction * prompt)
            ok = named_b and not_reused
            run.emit("PASS" if ok else "FAIL", "36 another picture",
                     f"answer {answer[:20]!r} {'names' if named_b else 'DOES NOT NAME'} the new colour {name_b}; "
                     f"reused {reused if reused is not None else '?'} of {prompt if prompt is not None else '?'} "
                     f"({'not ' if not_reused else ''}reused past the picture)")
        except Refused as e:
            run.emit("FAIL", "36 another picture", str(e))

    # The text chat's reuse.
    if not isinstance(tres, tuple) or tres[0] != "ok":
        run.emit("SKIP", "36 text chat reuse", f"the text chat did not complete: {tres[1] if tres else 'no result'}")
    else:
        _r1, r2 = tres[1], tres[2]
        p1, c1, _read1 = read_figures(_r1)
        p2, c2, read2 = read_figures(r2)
        if read2 is None or p1 is None or p2 is None:
            run.emit("SKIP", "36 text chat reuse", "the server reports no reuse figures for the text chat")
        else:
            growth = p2 - p1
            ok = read2 <= growth + o.reuse_margin and (c2 or 0) >= p1 - o.reuse_margin
            run.emit("PASS" if ok else "FAIL", "36 text chat reuse",
                     f"turn 2 re-read {read2} of {p2} (growth {growth}, reused {c2}, turn 1 prompt {p1})")


def run37(run: Run) -> None:
    """#37 - the picture encoder's idle stop beside three long reads.  One picture (the encoder starts), then three
    ~20K-token different prompts at once while that stop comes: all three finish, no 'no progress' abort, the server
    still healthy.  The setting that shortens the stop is printed as a hint and never changed."""
    if not run.health.get("images"):
        run.emit("SKIP", "37 encoder idle stop beside long reads", "the server serves no pictures (/health images=false)")
        return
    o = run.opts
    room = run.ctx_room()
    if room and room < o.long_tokens + o.img_max_tokens + 512:
        run.emit("SKIP", "37 encoder idle stop beside long reads",
                 f"the context ({room}) is too small for ~{o.long_tokens}-token prompts")
        return
    hint = ("the elastic picture encoder stops after 30 s without a picture by default; the run config's "
            "vision.elastic_idle_s shortens that - lower it on the test server's copy so the stop lands inside this "
            "test (this script never changes a config)")
    try:
        run.client.chat(run.model, [picture_message(COLORS[0][1], "What colour is this picture? One word.", o.img_size)],
                        o.img_max_tokens, thinking=o.thinking)
    except Refused as e:
        run.emit("FAIL", "37 encoder idle stop beside long reads", f"the opening picture failed: {e}; hint: {hint}")
        return
    prompts = [(f"Passage {i}.\n" + filler(o.long_tokens, f"37-{i}") +
                "\nSummarise the passage above in one sentence.") for i in range(3)]
    if run.out_of_time():
        run.emit("SKIP", "37 encoder idle stop beside long reads", f"the {o.total_timeout:g} s time limit was reached")
        return
    t_sent = time.time()
    jobs = [_fire(run.client, run.model, [{"role": "user", "content": p}], o.img_max_tokens, o.thinking)
            for p in prompts]
    finished = 0
    aborts = []
    for i, (t, box) in enumerate(jobs):
        res = _take(t, box, run)
        if res[0] == "ok" and answer_text(res[1]):
            finished += 1
        else:
            why = str(res[1])
            if "no progress" in why:
                aborts.append(why)
    healthy, health_note = True, ""
    try:
        h = run.client.health()
        healthy = h.get("status") == "ok"
        health_note = f"/health status {h.get('status')!r}"
    except Refused as e:
        healthy, health_note = False, str(e)
    span = time.time() - t_sent
    ok = finished == 3 and not aborts and healthy
    run.emit("PASS" if ok else "FAIL", "37 encoder idle stop beside long reads",
             f"{finished}/3 long prompts finished (~{o.long_tokens} tokens each, {span:.0f} s of reads beside the "
             f"idle stop); aborts: {aborts[0][:80] if aborts else 'none'}; server {health_note} | hint: {hint}")


CHECKS = {"35": run35, "36": run36, "37": run37}


# --------------------------------------------------------------------------------------------- the entry

def load_key(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        return fh.read().strip()


def wait_ready(client: Client, timeout: float) -> dict:
    """Poll /health until it is the ready page (status ok), or the timeout passes.  Always looks at least once, so a
    zero timeout means "one look, no waiting" rather than "no look at all"."""
    deadline = time.time() + timeout
    last = None
    while True:
        try:
            h = client.health()
            if h.get("status") == "ok":
                return h
            last = h.get("status")
        except Refused as e:
            last = str(e)
        left = deadline - time.time()
        if left <= 0:
            break
        time.sleep(min(2.0, left))
    raise Refused(f"/health was not ok within {timeout:g} s (last: {last})")


def refuse_if_busy(client: Client) -> str:
    """'' when nothing else is running, else the words that say otherwise.  /status carries busy / queued; an
    unreadable /status is not a refusal (the manager started a dedicated test server - nothing else should be on it)."""
    st = client.status()
    if st is None:
        return ""
    busy = bool(st.get("busy"))
    queued = st.get("queued") or 0
    if busy or (isinstance(queued, int) and queued > 0):
        return f"another request is running on the server (busy={busy}, queued={queued})"
    return ""


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="picture_beside.py", description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="the running server, e.g. http://127.0.0.1:8093")
    ap.add_argument("--key-file", default="", help="a file holding the server's API key (sent, never printed)")
    ap.add_argument("--only", default="35,36,37", help="comma-separated checks to run (default 35,36,37)")
    ap.add_argument("--total-timeout", type=float, default=600.0, help="the whole run's limit in s (default 600)")
    ap.add_argument("--request-timeout", type=float, default=300.0, help="one request's limit in s (default 300)")
    ap.add_argument("--ready-timeout", type=float, default=120.0, help="the /health wait in s (default 120)")
    ap.add_argument("--busy-wait", type=float, default=3.0,
                    help="#35's wait for the server to show the text requests running, in s (default 3)")
    ap.add_argument("--text-tokens", type=int, default=1200, help="#35's long text prompt size (default 1200)")
    ap.add_argument("--img-max-tokens", type=int, default=16, help="the short answers' max_tokens (default 16)")
    ap.add_argument("--chat-target-tokens", type=int, default=4000, help="#36's picture chat target (default 4000)")
    ap.add_argument("--chat-turns", type=int, default=4, help="#36's picture chat turns (default 4)")
    ap.add_argument("--turn-tokens", type=int, default=0, help="#36's per-turn filler (default: the target / turns)")
    ap.add_argument("--long-tokens", type=int, default=20000, help="#37's long-prompt size (default 20000)")
    ap.add_argument("--reuse-fraction", type=float, default=0.5, help="#36's 'another picture' reuse threshold (default 0.5)")
    ap.add_argument("--reuse-margin", type=int, default=64, help="#36's token margin (default 64)")
    ap.add_argument("--img-size", type=int, default=384, help="the pictures' size in px (default 384)")
    ap.add_argument("--thinking", choices=("off", "on"), default="off", help="the model's thinking (default off)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    opts = parse_args(argv)
    only = [s.strip() for s in opts.only.split(",") if s.strip()]
    bad = [s for s in only if s not in CHECKS]
    if bad:
        print(f"picture_beside: unknown check(s) {', '.join(bad)} (the checks are 35, 36, 37)", file=sys.stderr)
        return 2
    # #36's per-turn filler: the chat's total is its first turn (picture + question, ~300) plus (turns - 1) filler
    # turns, so the filler that lands the chat on --chat-target-tokens is (target - 300) / (turns - 1).
    opts.turn_tokens = opts.turn_tokens or max(200, (opts.chat_target_tokens - 300) // max(1, opts.chat_turns - 1))
    opts.thinking = opts.thinking == "on"
    key = ""
    if opts.key_file:
        try:
            key = load_key(opts.key_file)
        except OSError as e:
            print(f"picture_beside: cannot read --key-file {opts.key_file}: {e}", file=sys.stderr)
            return 2
    client = Client(opts.url, key, opts.request_timeout)
    try:
        health = wait_ready(client, opts.ready_timeout)
    except Refused as e:
        print(f"picture_beside: refusing - {e}", file=sys.stderr)
        return 2
    why = refuse_if_busy(client)
    if why:
        print(f"picture_beside: refusing - {why}; stop the other traffic or point this at an idle test server",
              file=sys.stderr)
        return 2
    model = str(health.get("model") or "") or client.model_id()
    if not model:
        print("picture_beside: refusing - the server named no model (/health, /v1/models)", file=sys.stderr)
        return 2
    run = Run(client, opts, model, health)
    print(f"picture_beside: {opts.url} - model {model}, context {health.get('max_context') or '?'}, "
          f"pictures {'yes' if health.get('images') else 'no'}, version {health.get('version') or '?'}", flush=True)
    for name in only:
        if run.out_of_time():
            run.emit("SKIP", f"{name} (not run)", f"the {opts.total_timeout:g} s time limit was reached")
            continue
        CHECKS[name](run)
    print(f"picture_beside: {run.n_pass} PASS / {run.n_fail} FAIL / {run.n_skip} SKIP in {run.elapsed():.0f} s",
          flush=True)
    return 1 if run.n_fail else 0


if __name__ == "__main__":
    sys.exit(main())