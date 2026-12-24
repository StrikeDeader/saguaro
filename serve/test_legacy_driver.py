"""serve/test_legacy_driver.py - PLAN-p5-legacy-driver's tests (PLAN-migration P5 item 7): a fake legacy
engine process (scripted lines, serve/fake_legacy_engine.py) drives LegacyDriver through the plan's four
scenarios - a request, a cancel, an engine error, an engine crash - and the seams around them: the line
protocol mapped onto wire-3 frames (every event a schema message, the token / done / err fields the schema
names), the one error envelope (serve/errors.py) over the driver's failures, ranks degrading to arrival
order with the no-rank-support line said once, paused / resumed absent, the handshake, the keep-alive and
the backoff.  "The server's request path is identical for both drivers from the handler's side": the
HandlerPath class runs the handler's consumption - Service.run's shape over the Engine protocol - against
the driver and nothing else (EngineClient is in review, not in this tree; the events the handler reads are
the wire-3 names both drivers carry, which the frame tests pin).  CPU only: no GPU, no engine, no card.

    /opt/llm/saguaro/.venv/bin/python -m unittest serve.test_legacy_driver -v
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import errors
from serve import legacy_driver as LD
from serve import wire

FAKE = str(ROOT / "serve" / "fake_legacy_engine.py")


def spawn(env: dict | None = None) -> subprocess.Popen:
    """The fake legacy engine process (the scenario is the environment's; the other FL_* never leak in)."""
    e = {k: v for k, v in os.environ.items() if not k.startswith("FL_")}
    e.update(env or {})
    return subprocess.Popen([sys.executable, FAKE, "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1, env=e)


def close_engine(proc) -> None:
    """End the engine process (the house cleanup: its stdin closed, then waited for; killed if it lingers;
    the read end closed after - the driver's reader is at its end by now)."""
    try:
        proc.stdin.close()
    except (OSError, ValueError):
        pass
    try:
        proc.wait(timeout=5)
    except Exception:                                       # noqa: BLE001 - cleanup never fails a test
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:                                   # noqa: BLE001
            pass
    try:
        proc.stdout.close()
    except (OSError, ValueError):
        pass


class DriverCase(unittest.TestCase):
    env: dict = {}

    def setUp(self):
        self.proc = spawn(self.env)
        self.driver = LD.LegacyDriver(self.proc)
        self.addCleanup(close_engine, self.proc)

    def _engine(self, env: dict | None = None) -> LD.LegacyDriver:
        """Another engine process for this test (with its own cleanup): the driver over it."""
        proc = spawn({**self.env, **(env or {})})
        self.addCleanup(close_engine, proc)
        return LD.LegacyDriver(proc)

    def _ready(self):
        state, ctx, words = self.driver.wait_ready(timeout=10)
        self.assertEqual(state, "ready", f"the handshake did not come ready: {state} {ctx}")
        self.driver.open()
        return ctx, words


# ------------------------------------------------------------------------------------ the mapping (pure)

class MapLine(unittest.TestCase):
    def test_a_token_line_is_a_token_frame(self):
        self.assertEqual(LD.map_line("T 42"), ("token", {"req": 0, "tokens": [42], "flags": 0}))
        self.assertEqual(LD.map_line("T -1"), ("token", {"req": 0, "tokens": [-1], "flags": 0}))

    def test_a_done_line_carries_the_usage(self):
        self.assertEqual(LD.map_line("DONE 3 12 1.5 6.0 stop 0 0 0 3 7"),
                         ("done", {"produced": 3, "prompt": 12, "prompt_ms": 1.5, "decode_ms": 6.0,
                                   "finish": "stop", "draft_accepted": 0, "draft_offered": 0, "resume": 0,
                                   "hits": 3, "lookups": 7}))
        self.assertEqual(LD.map_line("DONE 5 9 0.5 25.0 length")[1]["finish"], "length")
        self.assertIsNone(LD.map_line("DONE broken"))

    def test_an_err_line_is_an_err_frame(self):
        self.assertEqual(LD.map_line("ERR no room"), ("err", {"msg": "no room"}))
        self.assertEqual(LD.map_line("ERR the engine failed mid-answer")[1]["msg"],
                         "the engine failed mid-answer")

    def test_the_facts_and_progress_lines_map(self):
        self.assertEqual(LD.map_line("PP 5 20 12.5 40.0 new_read=15 read_ms=12.0 rid=0"),
                         ("pp", {"done": 5, "total": 20, "ms": 12.5, "rate": 40.0, "new_read": 15,
                                 "read_ms": 12.0, "rid": 0}))
        self.assertEqual(LD.map_line("RESUME 7 128"), ("resume", {"reused": 128}))
        rhb = LD.map_line("RHB rid=0 stage=read done=5 new=15 reused=0 pass=1/3 ms=120.0 stage_ms=0.0 "
                          "pos0=-1 chunk=0")
        self.assertEqual(rhb[0], "rhb")
        self.assertEqual(rhb[1]["pass_i"], 1)
        self.assertEqual(rhb[1]["pass_n"], 3)
        self.assertEqual(rhb[1]["rid"], 0)
        self.assertEqual(LD.map_line("STAT tok_s=12.5 ms_tok=80.0 active=1"),
                         ("stat", {"tok_s": 12.5, "ms_tok": 80.0, "active": 1}))
        self.assertEqual(LD.map_line("INFO engine=fake kv_gb=0.66 n=3"),
                         ("info", {"entries": {"engine": "fake", "kv_gb": 0.66, "n": 3}}))
        self.assertEqual(LD.map_line("BIDLE 2"), ("bidle", {"slot": 2}))

    def test_every_event_the_mapping_names_is_a_schema_message(self):
        lines = ["T 42", "DONE 3 12 1.5 6.0 stop 0 0 0 3 7", "ERR no room",
                 "PP 5 20 12.5 40.0 new_read=15 read_ms=12.0 rid=0", "RESUME 7 128",
                 "RHB rid=0 stage=read done=5 new=15 reused=0 pass=1/3 ms=120.0",
                 "STAT tok_s=12.5", "INFO engine=fake", "BIDLE 2"]
        for line in lines:
            self.assertIn(LD.map_line(line)[0], wire.BY_NAME)

    def test_a_multi_line_names_its_request(self):
        self.assertEqual(LD.map_line("T 3 42", multi=True), ("token", {"req": 3, "tokens": [42], "flags": 0}))
        self.assertEqual(LD.map_line("ERR 3 the request failed", multi=True)[1]["msg"], "the request failed")
        self.assertEqual(LD.map_line("DONE 3 2 12 1.5 6.0 stop", multi=True)[1]["produced"], 2)
        self.assertEqual(LD.map_line("T 42"), ("token", {"req": 0, "tokens": [42], "flags": 0}))

    def test_paused_and_resumed_are_absent(self):
        # (P3's interim BPAUSE lines are QFN's; a legacy engine has no paused / resumed lifecycle at all.
        #  Since P5 item 10 the schema names paused / resumed / bwait as wire-3 frames, but no legacy line
        #  maps to any of them - the driver's event vocabulary stays clear of the lifecycle.)
        self.assertIsNone(LD.map_line("BPAUSE 1 oom 512"))
        self.assertIsNone(LD.map_line("BRESUME 1 512"))
        self.assertIsNone(LD.map_line("BWAIT 1 2 deadlock_break"))
        emitted = {ev[0] for ev in (LD.map_line(line) for line in
                   ("T 42", "DONE 3 12 1.5 6.0 stop 0 0 0 3 7", "ERR no room", "PP 5 20 12.5",
                    "RESUME 7 128", "RHB rid=0", "STAT tok_s=1", "INFO engine=fake", "BIDLE 2",
                    "LP 7 -0.25 8:0.1", "BPAUSE 1 oom 512", "BRESUME 1 512", "BWAIT 1 2 deadlock_break"))
                   if ev}
        self.assertFalse(emitted & {"paused", "resumed", "bwait"})

    def test_a_line_the_schema_does_not_name_is_nothing(self):
        self.assertIsNone(LD.map_line("LP 7 -0.25 8:0.1 9:-0.5"))     # (logprobs: no wire-3 message; on_line's)
        self.assertIsNone(LD.map_line("decode stats: 3 tokens, 1 expert hits, 2 misses"))
        self.assertIsNone(LD.map_line("NOTE the conversation was kept"))
        self.assertIsNone(LD.map_line(""))


# ------------------------------------------------------------------------------------ the handshake

class Handshake(DriverCase):
    def test_ready_carries_the_facts(self):
        state, ctx, words = self.driver.wait_ready(timeout=10)
        self.assertEqual(state, "ready")
        self.assertEqual(ctx, 4096)
        self.assertEqual(words, ("stop", "pause"))
        self.assertEqual(self.driver.max_context, 4096)
        self.assertTrue(self.driver.can_stop)
        self.assertTrue(self.driver.can_pause)
        self.assertEqual(self.driver.info.get("engine"), "fake")
        self.assertEqual(self.driver.info.get("version"), "0.0.0-fake")

    def test_an_engine_that_never_comes_up_times_out(self):
        driver = self._engine({"FL_SILENT": "1"})
        state, ctx, words = driver.wait_ready(timeout=0.3)
        self.assertEqual(state, "timeout")
        self.assertEqual((ctx, words), (0, ()))

    def test_an_engine_that_dies_before_ready(self):
        driver = self._engine({"FL_DIE_EARLY": "1"})
        state, ctx, words = driver.wait_ready(timeout=10)
        self.assertEqual(state, "eof")
        self.assertEqual((ctx, words), (0, ()))


# ------------------------------------------------------------------------------------ a request

class Request(DriverCase):
    def test_a_request_streams_its_tokens_and_usage(self):
        self._ready()
        out = [t for t in self.driver.generate([5, 6, 7], 3, {}, threading.Event()) if t is not None]
        self.assertEqual(out, [1000, 1001, 1002])
        self.assertEqual(self.driver.last["produced"], 3)
        self.assertEqual(self.driver.last["prompt"], 3)
        self.assertEqual(self.driver.last["finish"], "length")
        self.assertEqual(self.driver.last["hits"], 3)
        self.assertEqual(self.driver.last["lookups"], 7)
        self.assertGreater(self.driver.last["decode_ms"], 0.0)

    def test_the_events_are_wire_3_frames(self):
        self._ready()
        self.driver.request([5, 6, 7], 3)
        events = []
        while True:
            ev = self.driver.lines.get(timeout=10)
            self.assertIsNotNone(ev, "the stream ended before the request's DONE")
            events.append(ev)
            if ev[0] == "done":
                break
        names = [ev[0] for ev in events]
        self.assertEqual(names[0], "pp")
        self.assertEqual(names.count("token"), 3)
        self.assertEqual(names[-1], "done")
        for name, _ in events:
            self.assertIn(name, wire.BY_NAME)      # (every event is a wire-3 message, as EngineClient's are)
        self.assertEqual(events[1], ("token", {"req": 0, "tokens": [1000], "flags": 0}))
        self.assertEqual(events[-1][1]["produced"], 3)
        self.assertEqual(events[-1][1]["finish"], "length")

    def test_no_paused_or_resumed_event_rides_a_request(self):
        self._ready()
        self.driver.request([5], 3)
        while True:
            ev = self.driver.lines.get(timeout=10)
            self.assertIsNotNone(ev, "the stream ended before the request's DONE")
            self.assertNotIn(ev[0], ("paused", "resumed"))
            if ev[0] == "done":
                break

    def test_a_request_to_a_dead_engine_is_the_engine_died(self):
        self._ready()
        self.proc.kill()                           # (the engine is gone before the request: it hears the end)
        self.proc.wait(timeout=5)
        time.sleep(0.2)
        with self.assertRaises(LD.LegacyDied):
            list(self.driver.generate([5], 3, {}, threading.Event()))


class MultiRequest(DriverCase):
    env = {"FL_MULTI": "2", "FL_TOKENS": "2"}

    def test_a_multi_engine_routes_each_request_to_its_own(self):
        state, _, _ = self.driver.wait_ready(timeout=10)
        self.assertEqual(state, "ready")
        self.assertEqual(self.driver.multi, 2)
        self.driver.open()
        results: dict = {}

        def run(rid: int):
            out = [t for t in self.driver.generate([5], 2, {}, threading.Event(), rid=rid) if t is not None]
            results[rid] = out

        threads = [threading.Thread(target=run, args=(r,), daemon=True) for r in (1, 2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)
        self.assertFalse(any(t.is_alive() for t in threads), "a request never ended: the rid routing lost it")
        self.assertEqual(sorted(results), [1, 2])
        for rid, tokens in results.items():
            self.assertEqual(len(tokens), 2)
            for t in tokens:
                self.assertEqual((t - 1000) % 100 // 10, rid)   # (the scripted ids name the request's rid)


# ------------------------------------------------------------------------------------ a cancel

class Cancel(DriverCase):
    env = {"FL_TOKENS": "20", "FL_TOKEN_DELAY": "0.05"}

    def test_a_cancel_stops_the_request(self):
        self._ready()
        cancel = threading.Event()
        tokens, error = [], []

        def run():
            try:
                for t in self.driver.generate([5], 20, {}, cancel):
                    if t is not None:
                        tokens.append(t)
                        if len(tokens) == 2:
                            cancel.set()
            except Exception as e:                                  # noqa: BLE001 - the test asserts on it
                error.append(e)

        th = threading.Thread(target=run, daemon=True)
        th.start()
        th.join(timeout=20)
        self.assertFalse(th.is_alive())
        self.assertEqual(error, [])
        self.assertGreaterEqual(len(tokens), 2)
        self.assertLess(len(tokens), 20, "the cancelled request ran to its end")
        self.assertEqual(self.driver.last.get("finish"), "stop")    # (the engine honoured the STOP)


# ------------------------------------------------------------------------------------ an engine error

class EngineError(DriverCase):
    env = {"FL_ERR": "1"}

    def test_an_engine_error_ends_the_request_with_the_envelope(self):
        self._ready()
        with self.assertRaises(LD.EngineErr) as cm:
            list(self.driver.generate([5], 3, {}, threading.Event()))
        e = cm.exception
        self.assertEqual(str(e), "the fake engine refuses this request")
        body = errors.from_exception(e)                 # (the one conversion: the one envelope)
        self.assertEqual(body["error"]["saguaro_code"], "ERR-9")
        self.assertEqual(body["error"]["type"], "server_error")
        self.assertEqual(body["error"]["code"], "engine_fault")
        self.assertEqual(errors.status_of(e.kind), 500)

    def test_the_engine_goes_on_after_an_error(self):
        self._ready()
        with self.assertRaises(LD.EngineErr):
            list(self.driver.generate([5], 3, {}, threading.Event()))
        self.assertFalse(self.driver.ended)             # (an ERR ends the request, not the engine)
        out = [t for t in self.driver.generate([5], 3, {}, threading.Event()) if t is not None]
        self.assertEqual(out, [1100, 1101, 1102])       # (the next request's own answer)


class EngineErrorMidAnswer(DriverCase):
    env = {"FL_ERR_AFTER": "1"}

    def test_an_error_mid_answer(self):
        self._ready()
        tokens = []
        with self.assertRaises(LD.EngineErr):
            for t in self.driver.generate([5], 3, {}, threading.Event()):
                if t is not None:
                    tokens.append(t)
        self.assertEqual(tokens, [1000])


# ------------------------------------------------------------------------------------ an engine crash

class EngineCrashEarly(DriverCase):
    env = {"FL_DIE": "1"}                          # (the engine ends right after its READY)

    def test_a_crash_before_any_output_is_retryable(self):
        self._ready()
        with self.assertRaises(LD.LegacyDied) as cm:
            list(self.driver.generate([5], 3, {}, threading.Event()))
        e = cm.exception
        self.assertFalse(e.started)
        self.assertEqual(errors.from_exception(e)["error"]["saguaro_code"], "ERR-7")   # (retryable: 503)
        self.assertEqual(errors.status_of(e.kind), 503)
        self.assertTrue(self.driver.ended)


class EngineCrashMidAnswer(DriverCase):
    env = {"FL_DIE_AFTER": "1"}                    # (the engine ends after one token of its answer)

    def test_a_crash_after_output_started_is_a_fault(self):
        self._ready()
        tokens = []
        with self.assertRaises(LD.LegacyDied) as cm:
            for t in self.driver.generate([5], 3, {}, threading.Event()):
                if t is not None:
                    tokens.append(t)
        self.assertEqual(tokens, [1000])
        self.assertTrue(cm.exception.started)
        self.assertEqual(errors.from_exception(cm.exception)["error"]["saguaro_code"], "ERR-9")

    def test_the_next_request_hears_the_engine_is_gone(self):
        self._ready()
        with self.assertRaises(LD.LegacyDied):
            list(self.driver.generate([5], 3, {}, threading.Event()))
        with self.assertRaises(LD.LegacyDied):
            list(self.driver.generate([5], 3, {}, threading.Event()))


# ------------------------------------------------------------------------------------ ranks

class Ranks(DriverCase):
    def test_ranks_degrade_to_arrival_order(self):
        self._ready()
        self.assertFalse(LD.LegacyDriver.serves_ranks)       # (a legacy engine admits none by rank)
        self.driver.request([5], 1, rank=9)                  # (the high rank arrives first...)
        self.driver.request([6], 1, rank=0)                  # (... and the low rank second)
        self.assertEqual(self.driver.arrived, 2)
        tokens = []
        dones = 0
        while dones < 2:
            ev = self.driver.lines.get(timeout=10)
            self.assertIsNotNone(ev, "the stream ended before both requests' DONE")
            if ev[0] == "token":
                tokens.append(ev[1]["tokens"][0])
            elif ev[0] == "done":
                dones += 1
        self.assertEqual(tokens, [1000, 1100])               # (the first arrival's answer first, whatever the ranks)

    def test_the_no_rank_support_line_is_said_once(self):
        self._ready()
        buf = StringIO()
        with redirect_stdout(buf):
            self.driver.request([5], 1, rank=3)
            self.driver.request([6], 1, rank=7)
            self.driver.request([7], 1)                      # (a request with no rank says nothing)
            self.driver.request([8], 1, rank=1)
        said = [ln for ln in buf.getvalue().splitlines() if "no rank support" in ln]
        self.assertEqual(len(said), 1, "the log says the engine has no rank support once per connection")
        self.assertIn("arrival order", said[0])


# ------------------------------------------------------------------------------------ keep-alive and backoff

class KeepAlive(DriverCase):
    def test_quiet_grows_and_the_beat_comes_due(self):
        self._ready()
        q1 = self.driver.quiet_s()
        time.sleep(0.05)
        self.assertGreater(self.driver.quiet_s(), q1)
        beat = time.monotonic()
        self.assertFalse(self.driver.heartbeat_due(beat))
        self.assertTrue(self.driver.heartbeat_due(beat - 11.0))          # (the 10 s cadence)
        self.assertFalse(self.driver.heartbeat_due(beat - 5.0))
        self.assertTrue(self.driver.heartbeat_due(beat - 0.02, interval=0.01))

    def test_a_gone_pipe_is_engine_gone(self):
        self._ready()
        self.proc.stdin.close()
        with self.assertRaises(LD.EngineGone):
            self.driver.send("GEN 1 5")


class Backoff(unittest.TestCase):
    def test_start_backoff_is_2_4_8(self):
        self.assertEqual([LD.LegacyDriver.start_backoff_s(a) for a in range(3)], [2.0, 4.0, 8.0])

    def test_reconnect_retries_then_raises(self):
        calls = []

        def start():
            calls.append(1)
            raise RuntimeError("the engine did not start")

        with self.assertRaises(RuntimeError):
            LD.LegacyDriver(None).reconnect(start, tries=3, retry_s=0.0)
        self.assertEqual(len(calls), 3)

    def test_reconnect_stops_at_a_start_it_must_not_retry(self):
        calls = []

        class Stuck(RuntimeError):
            pass

        def start():
            calls.append(1)
            raise Stuck("the engine still holds the GPU")

        with self.assertRaises(Stuck):
            LD.LegacyDriver(None).reconnect(start, tries=3, retry_s=0.0,
                                            retryable=lambda e: not isinstance(e, Stuck))
        self.assertEqual(len(calls), 1)

    def test_reconnect_returns_when_the_start_works(self):
        calls = []
        LD.LegacyDriver(None).reconnect(lambda: calls.append(1), tries=3, retry_s=0.0)
        self.assertEqual(calls, [1])


# ------------------------------------------------------------------------------------ the handler's side

def handler_run(engine, ids, max_new, cancel):
    """The handler's request path (Service.run's shape over the Engine protocol): the tokens out, the
    heartbeats past, the end as the one envelope.  It knows nothing of which driver speaks behind it."""
    tokens, envelope = [], None
    try:
        for chunk in engine.generate(ids, max_new, {}, cancel):
            if chunk is not None:
                tokens.append(chunk)
    except Exception as e:                                                  # noqa: BLE001 - as StreamJob's
        envelope = errors.from_exception(e)
    return tokens, envelope


class HandlerPath(DriverCase):
    def test_the_handler_path_needs_only_the_driver_surface(self):
        self._ready()
        tokens, envelope = handler_run(self.driver, [5, 6, 7], 3, threading.Event())
        self.assertEqual(tokens, [1000, 1001, 1002])
        self.assertIsNone(envelope)

    def test_the_driver_presents_the_engine_protocol(self):
        self._ready()
        self.assertTrue(callable(self.driver.generate))
        self.assertIsInstance(self.driver.max_context, int)
        self.assertEqual(self.driver.max_context, 4096)


class HandlerPathError(DriverCase):
    env = {"FL_ERR": "1"}

    def test_the_handler_path_answers_the_failure_with_the_one_envelope(self):
        self._ready()
        tokens, envelope = handler_run(self.driver, [5], 3, threading.Event())
        self.assertEqual(tokens, [])
        self.assertEqual(envelope["error"]["saguaro_code"], "ERR-9")        # (the stream's error event's kind)


if __name__ == "__main__":
    unittest.main()