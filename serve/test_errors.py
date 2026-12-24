"""serve/test_errors.py - PLAN-p5-errors-envelope's tests, the plan's three areas:

1. the closed set's envelope + HTTP status per kind (serve/errors.py): every kind's envelope shape (OpenAI's
   message/type/code plus the stable saguaro_code), its status, ERR-7's Retry-After, the conversions
   (from_exception, SaguaroError), and the set's own word - ERR-8 (gpu_busy) is gone (D-038), ERR-12/ERR-13 are
   not request answers; plus the wire: a 404 (ERR-5), a bad body (ERR-2), a missing key (ERR-3), the loading
   gate's 503 (ERR-7 + Retry-After: 5).
2. the ERR lint (tools/lint/err_lint.py) on fixtures: an error response built outside serve/errors.py and a
   memory-refusal kind named in the server's response code both fail it; the allowlist quiets a listed file,
   expires at its phase, and may only shrink; the lint passes on this tree.
3. SCHED-11a's keep-alive for non-streaming requests: a request that waited gets its 200 and headers early and
   a space until the JSON body, and an error after the headers rides in the body as the ERR envelope.

    python -m unittest serve.test_errors -v

CPU only: no GPU, no engine, no nvidia-smi.
"""
from __future__ import annotations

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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "lint"))

from serve import errors as E                                    # noqa: E402
from serve.frontend import ChatTemplate                          # noqa: E402
from serve.server import (ByteTokenizer, LoadState, MockEngine, Service, serve,  # noqa: E402
                          serve_loading, wait_event_seconds, wait_space_seconds)
import err_lint as L                                             # noqa: E402

TOOL = ROOT / "tools" / "lint" / "err_lint.py"
SCRATCH = ROOT / "scratch"


def req(base, method, path, body=None, headers=None, timeout=30):
    h = {"Content-Type": "application/json"} if body is not None else {}
    h.update(headers or {})
    r = urllib.request.Request(base + path, method=method, headers=h,
                               data=json.dumps(body).encode() if body is not None else None)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        with e:
            return e.code, dict(e.headers), e.read()


def scratch_dir() -> Path:
    """a directory under scratch/ (the repo's own temp place, never /tmp)."""
    SCRATCH.mkdir(exist_ok=True)
    return SCRATCH


# -------------------------------------------------------------------------------------------- 1. the closed set
# the SPEC's ERR-* table (ref/SPEC-saguaro.md): kind -> (saguaro_code, OpenAI type, OpenAI code, status,
# Retry-After).  ERR-8 is absent - gpu_busy is gone (D-038: such a request waits, never refused).
TABLE = {
    "context_length_exceeded": ("ERR-1", "invalid_request_error", "context_length_exceeded", 400, None),
    "invalid_request": ("ERR-2", "invalid_request_error", None, 400, None),
    "authentication": ("ERR-3", "authentication_error", None, 401, None),
    "permission": ("ERR-4", "permission_error", None, 403, None),
    "not_found": ("ERR-5", "invalid_request_error", None, 404, None),
    "conflict": ("ERR-6", "invalid_request_error", None, 409, None),
    "model_loading": ("ERR-7", "server_error", "model_loading", 503, 5),
    "engine_fault": ("ERR-9", "server_error", "engine_fault", 500, None),
    "wait_expired": ("ERR-10", "server_error", "wait_expired", 503, None),
    "storage_full": ("ERR-11", "server_error", "storage_full", 507, None),
    "storage_error": ("ERR-11", "server_error", "storage_error", 500, None),
    "config_invalid": ("ERR-12", "server_error", "config_invalid", None, None),
    "cancelled": ("ERR-13", "server_error", "cancelled", None, None),
}


class ClosedSet(unittest.TestCase):
    def test_the_set_is_exactly_the_spec_table(self):
        self.assertEqual(set(E.KINDS), set(TABLE))
        self.assertEqual(len(E.KINDS), 13)
        for name, (code, type_, openai_code, status, retry) in TABLE.items():
            k = E.KINDS[name]
            self.assertEqual((k.saguaro_code, k.type, k.code, k.status, k.retry_after),
                             (code, type_, openai_code, status, retry), name)

    def test_err_8_is_gone(self):
        # (D-038, Ken 12-15: gpu_busy is not an error kind any more - the request waits with heartbeats)
        self.assertFalse(any(k.saguaro_code == "ERR-8" for k in E.KINDS.values()))
        self.assertNotIn("gpu_busy", {k.name for k in E.KINDS.values()})

    def test_err_12_and_13_are_not_request_answers(self):
        for name in ("config_invalid", "cancelled"):
            k = E.KINDS[name]
            self.assertFalse(k.request_time, name)
            self.assertIsNone(k.status, name)
            with self.assertRaises(ValueError):               # (no status to give, and none to bend to)
                E.status_of(k)
            self.assertEqual(E.status_of(k, 500), 500)        # (an explicit default is the site's own word)

    def test_envelope_shape_per_kind(self):
        for name, (_code, type_, openai_code, _status, _retry) in TABLE.items():
            body = E.envelope(name, "something went wrong")
            err = body["error"]
            self.assertEqual(err["message"], "something went wrong", name)
            self.assertEqual(err["type"], type_, name)
            self.assertEqual(err["saguaro_code"], TABLE[name][0], name)
            if openai_code is None:
                self.assertNotIn("code", err, name)
            else:
                self.assertEqual(err["code"], openai_code, name)
            json.dumps(body)                                  # (the envelope is JSON)

    def test_the_code_is_stable_and_the_extras_ride(self):
        # (the stable saguaro_code is the client's handle on the kind; a site's own fields ride alongside)
        a, b = E.envelope(E.MODEL_LOADING, "x"), E.envelope(E.MODEL_LOADING, "y")
        self.assertEqual(a["error"]["saguaro_code"], b["error"]["saguaro_code"])
        self.assertEqual(a["error"]["saguaro_code"], "ERR-7")
        pub = E.envelope(E.STORAGE_ERROR, "x", published=True)
        self.assertTrue(pub["error"]["published"])
        self.assertEqual(pub["error"]["saguaro_code"], "ERR-11")

    def test_status_and_retry_after_per_kind(self):
        for name, (_c, _t, _oc, status, retry) in TABLE.items():
            if status is not None:
                self.assertEqual(E.status_of(name), status, name)
            self.assertEqual(E.retry_after_of(name), retry, name)

    def test_from_exception(self):
        class Overflow(ValueError):                           # (serve/server.py's ContextOverflow's shape: #432)
            code = "context_length_exceeded"
        self.assertEqual(E.from_exception(Overflow("too long"))["error"]["saguaro_code"], "ERR-1")
        self.assertEqual(E.from_exception(Overflow("too long"))["error"]["code"], "context_length_exceeded")

        class Named(ValueError):
            kind = E.WAIT_EXPIRED
        self.assertEqual(E.from_exception(Named("deadline"))["error"]["saguaro_code"], "ERR-10")

        plain = ValueError("the request body must be a JSON object")
        self.assertEqual(E.from_exception(plain)["error"]["saguaro_code"], "ERR-2")
        self.assertEqual(E.from_exception(plain, default=E.ENGINE_FAULT)["error"]["saguaro_code"], "ERR-9")

    def test_saguaro_error(self):
        e = E.SaguaroError("it ended badly")
        self.assertEqual((str(e), e.kind, e.status), ("it ended badly", E.INVALID_REQUEST, 400))
        self.assertIsInstance(e, RuntimeError)
        e2 = E.SaguaroError("waited too long", E.WAIT_EXPIRED, 503)
        self.assertEqual((e2.kind.name, e2.status), ("wait_expired", 503))

    def test_kind_of_is_closed(self):
        self.assertIs(E.kind_of("not_found"), E.NOT_FOUND)
        self.assertIs(E.kind_of(E.NOT_FOUND), E.NOT_FOUND)
        with self.assertRaises(KeyError):
            E.kind_of("gpu_busy")                             # (the set is closed: ERR-8 is not in it)
        with self.assertRaises(KeyError):
            E.envelope("something_else", "x")


class OnTheWire(unittest.TestCase):
    """A few envelopes over the wire: the statuses and the stable codes a client reads."""

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.svc = Service(MockEngine(cls.tok, ["hi"]), cls.tok,
                          ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_a_missing_route_is_err_5(self):
        s, _h, b = req(self.base, "GET", "/nope")
        err = json.loads(b)["error"]
        self.assertEqual((s, err["saguaro_code"], err["type"]), (404, "ERR-5", "invalid_request_error"))

    def test_a_bad_body_is_err_2(self):
        s, _h, b = req(self.base, "POST", "/v1/chat/completions", {"messages": "not a list"})
        self.assertEqual((s, json.loads(b)["error"]["saguaro_code"]), (400, "ERR-2"))

    def test_a_missing_key_is_err_3(self):
        self.svc.api_key = "sekret"
        try:
            s, _h, b = req(self.base, "GET", "/metrics")
            err = json.loads(b)["error"]
            self.assertEqual((s, err["saguaro_code"], err["type"]), (401, "ERR-3", "authentication_error"))
        finally:
            self.svc.api_key = ""

    def test_the_loading_gate_is_err_7_with_retry_after(self):
        state = LoadState("glm-5.3-flash")
        httpd = serve_loading(state, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            s, h, b = req(base, "POST", "/v1/chat/completions", {})
            err = json.loads(b)["error"]
            self.assertEqual((s, h.get("Retry-After")), (503, "5"))
            self.assertEqual((err["message"], err["saguaro_code"], err["type"], err["code"]),
                             ("the model is loading", "ERR-7", "server_error", "model_loading"))
        finally:
            httpd.shutdown()
            httpd.server_close()


# -------------------------------------------------------------------------------------------- 2. the lint
def lint_fixture(root: Path):
    """a mini serve/: an offender under each lint rule, the clean neighbours, and the files the scan leaves
    alone (a test, the generated driver, the envelope's home)."""
    (root / "serve").mkdir(parents=True)
    (root / "serve" / "bad_body.py").write_text(
        "def answer(self):\n"
        "    self._json(400, {\"error\": {\"message\": \"hand-built\"}})\n"
        "    return self._json(404, {\"error\": \"plain string, as ever\"})\n")
    (root / "serve" / "bad_memory.py").write_text(
        "from serve import qfn_engine as QE\n"
        "def refuse(self, e):\n"
        "    if isinstance(e, QE.EngineOutOfVram):\n"
        "        return self._json(400, {\"error\": {\"message\": str(e)}})\n"
        "    if type(e).__name__ == \"EngineOutOfRam\":\n"
        "        pass\n"
        "    raise EngineOutOfRam(\"no RAM is left\")\n")
    (root / "serve" / "good.py").write_text(
        "from serve import errors\n"
        "def answer(self):\n"
        "    self._err(errors.INVALID_REQUEST, \"bad body\")\n"
        "    return errors.envelope(errors.NOT_FOUND, \"not found\")\n")
    (root / "serve" / "errors.py").write_text(
        "def envelope(kind, message):\n"
        "    return {\"error\": {\"message\": message}}\n")        # (the home: its own body is no offender)
    (root / "serve" / "test_bad.py").write_text(
        "def test(self):\n"
        "    self._json(400, {\"error\": {\"message\": \"a test builds what it tests\"}})\n"
        "    raise EngineOutOfVram(\"x\")\n")                        # (tests are not scanned)
    (root / "serve" / "qfn_engine.py").write_text(
        "class EngineOutOfVram(ValueError):\n"
        "    pass\n"
        "class EngineOutOfRam(EngineOutOfVram):\n"
        "    pass\n"
        "def refuse():\n"
        "    raise EngineOutOfVram(\"no VRAM is left\")\n")          # (the generated driver is not scanned)


class ErrLint(unittest.TestCase):
    def test_the_lint_passes_on_this_tree(self):
        bad = L.check(ROOT)
        self.assertEqual(bad, [], "\n".join(bad))

    def test_the_tool_exits_zero_on_this_tree(self):
        r = subprocess.run([sys.executable, str(TOOL), str(ROOT)], capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("err_lint:", r.stdout)

    def test_the_allowlist_is_exactly_the_known_cases(self):
        self.assertEqual(set(L.ERROR_BODY_ALLOWLIST), {"serve/model_pull.py"})
        self.assertEqual(set(L.MEMORY_KIND_ALLOWLIST), {"serve/server.py"})
        for allow in (L.ERROR_BODY_ALLOWLIST, L.MEMORY_KIND_ALLOWLIST):
            for rel, (why, expires) in allow.items():
                self.assertTrue(why.strip(), f"{rel}: the entry has no reason")
                self.assertIn(expires, L.PHASES, f"{rel}: unknown expiry phase {expires!r}")
                self.assertGreaterEqual(L.PHASES.index(expires), L.PHASES.index(L.CURRENT_PHASE),
                                        f"{rel}: expired at {expires}, current phase {L.CURRENT_PHASE}")

    def test_every_entry_is_still_live(self):
        # (a fix that lands takes its entry with it: dead weight this test refuses)
        self.assertEqual(L.stale_entries(ROOT), [])

    def test_an_unlisted_error_body_and_memory_kind_fail(self):
        with tempfile.TemporaryDirectory(dir=scratch_dir()) as d:
            root = Path(d)
            lint_fixture(root)
            bodies = L.find_error_bodies(root)
            self.assertEqual({(rel, no) for rel, no in bodies},
                             {("serve/bad_body.py", 2), ("serve/bad_body.py", 3),
                              ("serve/bad_memory.py", 4)},
                             f"{sorted(bodies)}")   # (the envelope's home, the test and the driver are not read)
            kinds = L.find_memory_kinds(root)
            self.assertEqual({(rel, no) for rel, no in kinds},
                             {("serve/bad_memory.py", 3), ("serve/bad_memory.py", 7)},
                             f"{sorted(kinds)}")
            bad = L.check(root)
            self.assertEqual(len(bad), 5, "\n".join(bad))
            self.assertTrue(all("serve/bad_" in m for m in bad), bad)
            r = subprocess.run([sys.executable, str(TOOL), str(root)], capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            for rel in ("serve/bad_body.py:2", "serve/bad_body.py:3", "serve/bad_memory.py:3",
                        "serve/bad_memory.py:4", "serve/bad_memory.py:7"):
                self.assertIn(rel, r.stdout)

    def test_the_allowlist_quiets_a_listed_file(self):
        with tempfile.TemporaryDirectory(dir=scratch_dir()) as d:
            root = Path(d)
            lint_fixture(root)
            L.ERROR_BODY_ALLOWLIST["serve/bad_body.py"] = ("test: the fixture's listed case", "P11")
            L.ERROR_BODY_ALLOWLIST["serve/bad_memory.py"] = ("test: the fixture's listed case", "P11")
            L.MEMORY_KIND_ALLOWLIST["serve/bad_memory.py"] = ("test: the fixture's listed case", "P11")
            try:
                bad = L.check(root)
                self.assertEqual(len(bad), 0, "\n".join(bad))
            finally:
                del L.ERROR_BODY_ALLOWLIST["serve/bad_body.py"]
                del L.ERROR_BODY_ALLOWLIST["serve/bad_memory.py"]
                del L.MEMORY_KIND_ALLOWLIST["serve/bad_memory.py"]

    def test_an_expired_entry_fails_the_lint(self):
        with tempfile.TemporaryDirectory(dir=scratch_dir()) as d:
            root = Path(d)
            lint_fixture(root)
            L.ERROR_BODY_ALLOWLIST["serve/bad_body.py"] = ("test: an entry that expires", "P5")
            try:
                bad = L.check(root, phase="P6")
                self.assertTrue(any(m.startswith("serve/bad_body.py: allowlist entry expired at P5") for m in bad),
                                bad)
                self.assertNotIn("expired", "\n".join(L.check(root, phase="P5")))
            finally:
                del L.ERROR_BODY_ALLOWLIST["serve/bad_body.py"]
            with self.assertRaises(ValueError):
                L.check(root, phase="P99")

    def test_the_allowlists_may_only_shrink_against_git(self):
        base = L._baseline_dicts(ROOT)
        if base is None:
            self.skipTest("no git history for the tool's first commit (a shallow clone)")
        self.assertEqual(L.allowlist_growth(ROOT), [])
        # (the rule itself, on hand-built lists: removal and an earlier expiry are the shrink; an added entry or
        #  a later expiry is growth)
        b = {"a.py": ("why", "P5")}
        self.assertEqual(L.growth_messages(b, {"a.py": ("why", "P5")}, "error-body"), [])
        self.assertEqual(L.growth_messages(b, {}, "error-body"), [])
        self.assertEqual(L.growth_messages(b, {"a.py": ("why", "P4")}, "error-body"), [])
        self.assertEqual(len(L.growth_messages(b, {"a.py": ("why", "P5"), "c.py": ("why", "P5")}, "x")), 1)
        self.assertEqual(len(L.growth_messages(b, {"a.py": ("why", "P6")}, "error-body")), 1)


# -------------------------------------------------------------------------------------------- 3. SCHED-11a
class GateEngine(MockEngine):
    """The request that arrives while `hold_next` is set (the test sets it before the holder arrives) holds the
    engine until `release` is set, then answers - the request behind it waits (queues), which is SCHED-11a's
    keep-alive's trigger.  A request that is not the holder raises `boom` when set (the error case)."""

    def __init__(self, tokenizer, script="hi"):
        super().__init__(tokenizer, script)
        self.release = threading.Event()
        self.hold_next = False
        self.boom = None

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        if self.hold_next:
            self.hold_next = False
            # one token first: the request registers (current_requests) and its first-token phase closes, so the
            # hold below is engine silence, not a prompt that never starts - then the engine is this request's
            # until `release`, and the request behind it queues (SCHED-11a's keep-alive's trigger)
            gen = super().generate(ids, max_new, sampling, cancel, embeddings)
            try:
                yield next(gen)
            except StopIteration:
                return
            if not self.release.wait(30):
                raise TimeoutError("the test never released the engine")
            yield from gen
            return
        if self.boom is not None:
            raise self.boom
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class KeepAlive(unittest.TestCase):
    """SCHED-11a (ref/SPEC-saguaro.md, DECIDED Ken 12-15): a non-streaming request that has waited gets its 200
    and headers early, one space byte while it waits (JSON allows leading whitespace), and an error after that
    point in the body as the ERR envelope - the status already went."""

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = GateEngine(self.tok, "hello there")
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
        self._env = {k: os.environ.get(k) for k in ("SAGUARO_WAIT_SPACE_S", "SAGUARO_WAIT_EVENT_S")}
        os.environ["SAGUARO_WAIT_SPACE_S"] = "0.2"          # (the spec's 10 s, fast for the test)
        os.environ["SAGUARO_WAIT_EVENT_S"] = "0.1"
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, body):
        r = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(r, timeout=60) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read()

    def wait_for(self, pred, what, timeout=30):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if pred():
                return
            time.sleep(0.02)
        self.fail(f"timed out waiting for {what}")

    def queued(self, out_box):
        out_box["r"] = self.post("/v1/chat/completions",
                                 {"stream": False, "messages": [{"role": "user", "content": "wait one"}]})

    def test_the_defaults_are_the_spec_beat(self):
        # (SCHED-11a: the 200 at 10 s of waiting, a space every 10 s - the env overridable as ever)
        saved = {k: os.environ.pop(k, None) for k in ("SAGUARO_WAIT_SPACE_S", "SAGUARO_WAIT_EVENT_S")}
        try:
            self.assertEqual(wait_space_seconds(), 10.0)
            self.assertEqual(wait_event_seconds(), 10.0)
        finally:
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v

    def test_a_queued_nonstream_request_gets_its_headers_early_and_a_space_until_the_json(self):
        body = {"stream": False, "messages": [{"role": "user", "content": "hi"}]}
        plain = json.loads(self.post("/v1/chat/completions", body)[1])   # (undisturbed: the whole answer)
        self.engine.hold_next = True
        holder = threading.Thread(target=self.post, args=("/v1/chat/completions", body))
        holder.start()
        self.wait_for(lambda: bool(self.svc.current_requests), "the holder to register")
        time.sleep(0.1)                                    # (it is inside generate: it holds the engine)
        out_box = {}
        t = threading.Thread(target=self.queued, args=(out_box,))
        t.start()
        self.wait_for(lambda: any(getattr(s, "had_to_wait", False) for s in list(self.svc.waiting)),
                      "the request to queue")
        time.sleep(0.5)                                    # (past SAGUARO_WAIT_SPACE_S 0.2: the headers went)
        self.engine.release.set()
        holder.join(60)
        t.join(60)
        s, out = out_box["r"]
        self.assertEqual(s, 200)
        self.assertTrue(out.startswith(b" "), out[:40])   # (spaces while it waited, valid before the JSON)
        self.assertEqual(json.loads(out)["choices"][0]["message"]["content"],
                         plain["choices"][0]["message"]["content"])   # (the wait changed the answer in no way)

    def test_an_error_after_the_headers_rides_in_the_body_as_the_err_envelope(self):
        self.engine.boom = RuntimeError("the engine died mid-answer")
        body = {"stream": False, "messages": [{"role": "user", "content": "hi"}]}
        self.engine.hold_next = True
        holder = threading.Thread(target=self.post, args=("/v1/chat/completions", body))
        holder.start()
        self.wait_for(lambda: bool(self.svc.current_requests), "the holder to register")
        time.sleep(0.1)
        out_box = {}
        t = threading.Thread(target=self.queued, args=(out_box,))
        t.start()
        self.wait_for(lambda: any(getattr(s, "had_to_wait", False) for s in list(self.svc.waiting)),
                      "the request to queue")
        time.sleep(0.5)                                    # (past SAGUARO_WAIT_SPACE_S 0.2: the headers went)
        self.engine.release.set()
        holder.join(60)
        t.join(60)
        s, out = out_box["r"]
        self.assertEqual(s, 200)                           # (the status went with the headers: it cannot change)
        self.assertTrue(out.startswith(b" "), out[:40])
        err = json.loads(out)["error"]
        self.assertEqual((err["saguaro_code"], err["type"], err["message"], err["code"]),
                         ("ERR-9", "server_error", "the engine died mid-answer", "engine_fault"))


if __name__ == "__main__":
    unittest.main()