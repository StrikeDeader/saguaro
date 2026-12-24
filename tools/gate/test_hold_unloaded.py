#!/usr/bin/env python3
"""tools/gate/test_hold_unloaded.py - PLAN-bench-hold-unloaded: the hold-unloaded mechanism's CPU tests against
a FAKE HTTP SERVER on 127.0.0.1 - no card, no real llama-swap, no GPU.  The fake stands in for the fronting
server: POST /api/models/unload/<MODEL> unloads it (and answers 401 when the x-api-key header does not match),
GET /api/models/running lists the loaded model, and the test can reload it at will (the 12-20 incident: a client
request reloaded production Qwen4 two minutes into an A/B).

What is pinned, per the plan's asks:
  * parse_spec: URL,MODEL,KEYFILE parses; a wrong part count, an empty part or a non-http URL is a ValueError
    carrying "fix:";
  * read_key: the file's content (stripped); a missing file is a ValueError with the fix; an empty file is
    allowed (a server that takes no key, no header sent);
  * the pre-unload: start() POSTs <URL>/api/models/unload/<MODEL> with the key as the x-api-key HEADER from the
    file - the key is never in the URL, never in a log line, never in an event or the summary;
  * the card hold (PLAN card-hold): start() takes it before the pre-unload - while it lasts a production start
    (tools/card_hold.check_start) refuses, the measurement's own (the token in its environment) passes - and
    stop() releases it; no watcher polls during the run;
  * the end: one read of the running list - the model there is logged with its time, unloaded once, and
    disturbed() says so (the result JSON's flag); with the model staying off nothing more is sent and disturbed()
    stays False;
  * an unreadable running list (server down / non-2xx) is unknown, never a crash and never a false "not
    running";
  * stop() releases the hold and NOTHING is reloaded (the caller does that);
  * the summary carries the spec (the keyfile's PATH, never its content), the disturbed flag and the events.

    /opt/llm/saguaro/.venv/bin/python tools/gate/test_hold_unloaded.py    (or python3; stdlib only)"""
from __future__ import annotations

import http.server
import json
import os
import shutil
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hold_unloaded as HU  # noqa: E402

ROOT = HERE.parents[1]
WORK = ROOT / "scratch" / f"hold-unloaded-tests-{os.getpid()}"
MODEL = "Qwen4-35B-A3B-UD-Q4_K_XL"
KEY = "s3cr3t-key-never-logged"


class FakeSwap:
    """The fake fronting server: a real http.server on 127.0.0.1 (port 0), its state the test controls -
    `loaded` (the running list), `key` (the x-api-key it demands) and `requests` (every request it saw, with
    its headers, for the key-leak assertions)."""

    def __init__(self, key: str | None = KEY):
        self.loaded = False
        self.key = key
        self.requests = []
        swap = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _serve(self):
                body = b""
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    body = self.rfile.read(length)
                swap.requests.append({"method": self.command, "path": self.path,
                                      "headers": {k.lower(): v for k, v in self.headers.items()},
                                      "body": body.decode("utf-8", "replace")})
                if self.path == f"/api/models/unload/{MODEL}":
                    if swap.key is not None and self.headers.get(HU.KEY_HEADER) != swap.key:
                        self.send_response(401)
                    else:
                        swap.loaded = False
                        self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"status":"ok"}')
                elif self.path == "/api/models/running":
                    if swap.key is not None and self.headers.get(HU.KEY_HEADER) != swap.key:
                        self.send_response(401)
                    else:
                        data = [{"id": MODEL, "loaded": True}] if swap.loaded else []
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(json.dumps({"data": data}).encode())
                else:
                    self.send_response(404)
                    self.end_headers()

            do_GET = _serve
            do_POST = _serve

            def log_message(self, *args):        # silence the server's own stderr
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def reload(self):
        """The 12-20 incident: something (a client request through the swap) loads the model again."""
        self.loaded = True

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


class HoldTest(unittest.TestCase):
    def setUp(self):
        if WORK.exists():
            shutil.rmtree(WORK)
        WORK.mkdir(parents=True)
        self.keyfile = WORK / "key"
        self.keyfile.write_text(KEY + "\n")
        self.logs = []
        # the card hold in this test's own file - never the box's (a live hold there would refuse production)
        self.hold_file = WORK / "cards.hold.d"
        env = mock.patch.dict(os.environ, {HU.CH.DIR_ENV: str(self.hold_file)})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(HU.CH.TOKEN_ENV, None)

    def tearDown(self):
        shutil.rmtree(WORK, ignore_errors=True)

    def spec(self, url="http://127.0.0.1:1"):
        return HU.parse_spec(f"{url},{MODEL},{self.keyfile}")

    def make_hold(self, swap, interval=0.05, **kw):
        hold = HU.UnloadHold(self.spec(swap.url), interval=interval,
                             log=self.logs.append, **kw)
        self.addCleanup(hold.stop)
        return hold

    def wait_for(self, pred, timeout=5.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if pred():
                return True
            time.sleep(0.02)
        return False

    # -------------------------------------------------------------------------------- the spec and the key
    def test_parse_spec(self):
        spec = HU.parse_spec(f"http://127.0.0.1:8080/, {MODEL} ,{self.keyfile}")
        self.assertEqual(spec, {"url": "http://127.0.0.1:8080", "model": MODEL, "keyfile": str(self.keyfile)})

    def test_a_malformed_spec_refuses_with_the_fix(self):
        for bad in ("", "http://x/y", f"{MODEL},{self.keyfile}",
                    f"http://x,{MODEL}", f"http://x,{MODEL},", "ftp://x,y,z",
                    f"http://x,,{self.keyfile}"):
            with self.assertRaises(ValueError, msg=bad) as cm:
                HU.parse_spec(bad)
            self.assertIn("fix:", str(cm.exception))

    def test_read_key(self):
        self.assertEqual(HU.read_key(str(self.keyfile)), KEY)
        empty = WORK / "empty"
        empty.write_text("")
        self.assertEqual(HU.read_key(str(empty)), "")
        with self.assertRaises(ValueError) as cm:
            HU.read_key(str(WORK / "missing"))
        self.assertIn("fix:", str(cm.exception))

    def test_a_missing_keyfile_refuses_before_any_request(self):
        swap = FakeSwap()
        self.addCleanup(swap.stop)
        with self.assertRaises(ValueError):
            HU.UnloadHold(HU.parse_spec(f"{swap.url},{MODEL},{WORK / 'missing'}"))
        self.assertEqual(swap.requests, [])        # nothing was sent: the refusal comes first

    # -------------------------------------------------------------------------------- the pre-unload
    def test_start_unloads_before_the_measurement_with_the_key_as_a_header(self):
        swap = FakeSwap()
        self.addCleanup(swap.stop)
        swap.reload()                               # production is loaded when the run starts
        hold = self.make_hold(swap)
        self.assertTrue(hold.start())
        self.assertFalse(swap.loaded)               # the model is off before the measurement begins
        pre = [e for e in hold.events if e["action"] == "unload[pre]"]
        self.assertEqual(len(pre), 1)
        self.assertTrue(pre[0]["ok"])
        self.assertIn("t", pre[0])                  # the event carries its time
        post = [r for r in swap.requests if r["method"] == "POST"]
        self.assertEqual(len(post), 1)
        self.assertEqual(post[0]["path"], f"/api/models/unload/{MODEL}")
        self.assertEqual(post[0]["headers"].get(HU.KEY_HEADER), KEY)   # the key: a header, from the file

    def test_the_key_is_never_in_a_url_a_log_line_or_the_summary(self):
        swap = FakeSwap()
        self.addCleanup(swap.stop)
        swap.reload()
        hold = self.make_hold(swap)
        hold.start()
        swap.reload()
        hold.stop()
        everything = (json.dumps(hold.summary()) + "\n".join(self.logs)
                      + json.dumps([r["path"] + json.dumps(r["body"]) for r in swap.requests]))
        self.assertNotIn(KEY, everything)
        self.assertNotIn(KEY, hold.url)

    def test_an_empty_keyfile_sends_no_header_and_a_server_without_a_key_answers(self):
        swap = FakeSwap(key=None)                   # the front takes no key
        self.addCleanup(swap.stop)
        empty = WORK / "empty"
        empty.write_text("")
        hold = HU.UnloadHold(HU.parse_spec(f"{swap.url},{MODEL},{empty}"), interval=0.05)
        self.addCleanup(hold.stop)
        swap.reload()
        self.assertTrue(hold.start())
        self.assertFalse(swap.loaded)
        self.assertEqual([e["action"] for e in hold.events], ["card-hold", "unload[pre]"])

    # -------------------------------------------------------------------------------- the card hold
    def test_start_takes_the_card_hold_and_stop_releases_it(self):
        swap = FakeSwap()
        self.addCleanup(swap.stop)
        hold = self.make_hold(swap, cards=[0, 1])
        hold.start()
        self.assertEqual(hold.events[0]["action"], "card-hold")      # the hold first, then the unload
        self.assertEqual(hold.events[1]["action"], "unload[pre]")
        prod = {HU.CH.DIR_ENV: str(self.hold_file)}                  # a production start: no token
        why, _ = HU.CH.check_start([1], env=prod)
        self.assertIn("cards held for testing by gate --hold-unloaded", why)
        self.assertIsNone(HU.CH.check_start([2], env=prod)[0])        # another card: not held
        self.assertIsNone(HU.CH.check_start([0], env=dict(os.environ))[0])   # the run's own servers pass
        hold.stop()
        self.assertFalse(HU.CH.hold_files(self.hold_file))
        self.assertIsNone(HU.CH.check_start([1], env=prod)[0])
        self.assertNotIn(HU.CH.TOKEN_ENV, os.environ)

    def test_no_watcher_polls_during_the_run(self):
        swap = FakeSwap()
        self.addCleanup(swap.stop)
        hold = self.make_hold(swap)
        hold.start()
        n = len(swap.requests)
        time.sleep(0.3)                             # the old watcher polled every 0.05 s here
        self.assertEqual(len(swap.requests), n)

    def test_a_model_loaded_at_the_end_marks_the_run_disturbed_and_is_unloaded(self):
        swap = FakeSwap()
        self.addCleanup(swap.stop)
        hold = self.make_hold(swap)
        hold.start()
        self.assertFalse(swap.loaded)
        swap.reload()                               # a production that does not read the hold came back
        hold.stop()
        self.assertFalse(swap.loaded)
        ends = [e for e in hold.events if e["action"] in ("running[end]", "unload[end]")]
        self.assertEqual([e["action"] for e in ends], ["running[end]", "unload[end]"])
        self.assertTrue(all("t" in e for e in ends))      # logged with its time
        self.assertTrue(hold.disturbed())
        self.assertTrue(any("hold-unloaded" in ln and MODEL in ln for ln in self.logs))

    def test_a_quiet_run_is_not_disturbed(self):
        swap = FakeSwap()
        self.addCleanup(swap.stop)
        hold = self.make_hold(swap)
        hold.start()
        hold.stop()
        self.assertFalse(hold.disturbed())
        self.assertEqual([e for e in hold.events if e["action"].endswith("[end]")], [])

    def test_an_unreachable_server_is_logged_never_fatal(self):
        hold = HU.UnloadHold(self.spec("http://127.0.0.1:1"), interval=0.05, log=self.logs.append)
        self.addCleanup(hold.stop)
        self.assertFalse(hold.start())              # the pre-unload failed: logged, the run may go on
        hold.stop()                                 # the end's read of a dead port: unknown, no crash
        self.assertFalse(hold.disturbed())
        self.assertEqual(hold.events[1]["action"], "unload[pre]")
        self.assertFalse(hold.events[1]["ok"])

    def test_stop_reloads_nothing(self):
        swap = FakeSwap()
        self.addCleanup(swap.stop)
        hold = self.make_hold(swap)
        hold.start()
        hold.stop()
        n = len(swap.requests)
        hold.stop()                                 # idempotent
        time.sleep(0.2)
        self.assertEqual(len(swap.requests), n)     # no further request
        self.assertFalse(swap.loaded)               # and nothing was reloaded on the way out

    def test_a_hold_someone_else_has_refuses_the_start(self):
        swap = FakeSwap()
        self.addCleanup(swap.stop)
        HU.CH.take("another test", who="someone", pid=os.getpid(), env={HU.CH.DIR_ENV: str(self.hold_file)})
        hold = self.make_hold(swap)
        with self.assertRaises(HU.CH.HeldError):
            hold.start()
        self.assertEqual(swap.requests, [])         # nothing unloaded for a run that does not have the cards

    # -------------------------------------------------------------------------------- the record
    def test_the_summary_carries_the_spec_the_flag_and_the_events(self):
        swap = FakeSwap()
        self.addCleanup(swap.stop)
        hold = self.make_hold(swap)
        hold.start()
        swap.reload()
        hold.stop()
        self.assertTrue(hold.disturbed())
        s = hold.summary()
        self.assertEqual(s["url"], swap.url)
        self.assertEqual(s["model"], MODEL)
        self.assertEqual(s["keyfile"], str(self.keyfile))
        self.assertTrue(s["disturbed"])
        self.assertTrue(s["events"])
        self.assertNotIn(KEY, json.dumps(s))        # the key's content is never in the record

    def test_running_reads_the_list(self):
        swap = FakeSwap()
        self.addCleanup(swap.stop)
        hold = self.make_hold(swap)
        self.assertFalse(hold.running())
        swap.reload()
        self.assertTrue(hold.running())

    def test_a_longer_id_does_not_match_a_shorter_model_name(self):
        hold = HU.UnloadHold(self.spec())
        self.assertTrue(hold._names_model(json.dumps({"data": [{"id": MODEL}]})))
        self.assertFalse(hold._names_model(json.dumps({"data": [{"id": MODEL + "-NVFP4"}]})))
        self.assertFalse(hold._names_model('{"data": []}'))
        self.assertFalse(hold._names_model(""))


if __name__ == "__main__":
    unittest.main(verbosity=2)