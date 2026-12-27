"""serve/test_vision_elastic.py - the elastic QFN picture encoder in the shared server (no GPU, no engine): the first
picture makes the expert engine lend elastic_mib of VRAM (VLEND on an engine that says vision_lend=1, its old
vram_reserve otherwise) and only then starts the encoder; after elastic_idle_s without one it stops and the room is
reclaimed (VRECLAIM), while conversations keep decoding when the engine lends.

    cd serve && python -m unittest -q test_vision_elastic
"""
from __future__ import annotations

import contextlib
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, LendTimeout, MockEngine, Service  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CTX = 4096


class ElasticVision(unittest.TestCase):
    """What the service does around the encode turn, with a fake engine and a fake reader (qfn_engine.Vision's shape)."""

    class Engine(MockEngine):
        """QFN's engine here: a vram_reserve that records its numbers (refuse: one without --vram-elastic)."""

        def __init__(self, tok, log, refuse=False):
            super().__init__(tok, "ok", max_context=CTX)
            self.log, self.refuse, self.vram_calls = log, refuse, []

        def vram_reserve(self, reserve_mib):
            self.log.append(("vram", reserve_mib))
            self.vram_calls.append(reserve_mib)
            if self.refuse:
                raise ValueError("VRAM needs an engine started with --vram-elastic (one NVIDIA GPU, --serve)")
            return {"expert_cache_mib": 12288, "expert_cache_full_mib": 13312}

    class LendEngine(MockEngine):
        """A QFN engine that supports VLEND / VRECLAIM (its INFO says vision_lend=1): it lends CUDA0's VRAM while the
        batch slots decode (refuse: one that answers ERR VLEND, its cache at its smallest size)."""

        def __init__(self, tok, log, refuse=False):
            super().__init__(tok, "ok", max_context=CTX)
            self.log, self.refuse = log, refuse
            self.info = {"logit_bias": 1, "vision_lend": 1}
            self.lend_calls, self.reclaim_calls = [], []

        def vision_lend(self, mib, timeout=45.0):
            self.log.append(("lend", mib))
            self.lend_calls.append(mib)
            if self.refuse:
                raise ValueError("VLEND: CUDA0's expert cache is at its smallest size of 128 slots: 900 of 1696 MiB free")
            return {"free_mib": 1700, "cache_mib": 11008}

        def vision_reclaim(self, timeout=45.0):
            self.log.append(("reclaim",))
            self.reclaim_calls.append(True)
            return {"cache_mib": 12544}

    class PausingLendEngine(LendEngine):
        """A QFN engine whose batch slots keep decoding: its give step runs at the next CUDA0 window boundary
        (PLAN-vision-fast-start's pause), so vision_lend is answered one window later - not when decoding stops."""

        window_s = 0.1

        def __init__(self, tok, log):
            super().__init__(tok, log)
            self.ticks, self.stop = 0, threading.Event()
            threading.Thread(target=self.decode, daemon=True).start()

        def decode(self):
            while not self.stop.wait(self.window_s):
                self.ticks += 1                     # (the fake slots' windows: the pipeline is never all-quiet)

        def vision_lend(self, mib, timeout=45.0):
            self.log.append(("lend", mib))
            self.lend_calls.append(mib)
            t = self.ticks                          # (the engine pauses CUDA0 at the next boundary and answers there)
            while not self.stop.is_set() and self.ticks == t:
                self.stop.wait(0.02)
            return {"free_mib": 1700, "cache_mib": 11008}

    class ReadingLendEngine(LendEngine):
        """A QFN engine whose serve loop is busy for 30 s with a long prompt read, yet answers VLEND within about a
        second (PLAN-vision-fast-start review 4): its reader thread reads the command off stdin itself, so the lend is
        not left unread in the input queue behind the read - the answer comes at the next settle, not when the read ends."""

        def __init__(self, tok, log, busy_s=30.0):
            super().__init__(tok, log)
            self.busy_until = time.monotonic() + busy_s
            self.stop = threading.Event()
            self.busy = threading.Event()
            self.busy.set()                         # (the long prompt read: the serve loop is out of the command loop)
            threading.Thread(target=self._read, daemon=True).start()

        def _read(self):
            while time.monotonic() < self.busy_until and not self.stop.is_set():
                time.sleep(0.02)                    # (the serve loop keeps reading the prompt; 30 s of it)

        def vision_lend(self, mib, timeout=45.0):
            self.log.append(("lend", mib))
            self.lend_calls.append(mib)
            # the reader thread took the command the instant it arrived and answers on the next settle - it does not
            # wait for the busy serve loop to come back to the command loop (that wait was the 46 s of live 11-20)
            return {"free_mib": 1700, "cache_mib": 11008}

    class TimeoutingLendEngine(LendEngine):
        """A QFN engine that answers VLEND after `timeouts` no-answers (review 4): the first `timeouts` calls raise
        LendTimeout (the 45 s wait expired), then it answers.  timeouts very large: it never answers (the second wait
        too - the encoder must not start on a card with no room)."""

        def __init__(self, tok, log, timeouts=1):
            super().__init__(tok, log)
            self.timeouts = timeouts

        def vision_lend(self, mib, timeout=45.0):
            self.log.append(("lend", mib))
            self.lend_calls.append(mib)
            if len(self.lend_calls) <= self.timeouts:
                raise LendTimeout(f"the engine did not answer the VLEND command ({len(self.lend_calls)})")
            return {"free_mib": 1700, "cache_mib": 11008}

    class Reader:
        """The elastic encoder: alive/restart/unload, the elastic numbers, an encode that records; no active()."""

        def __init__(self, d, log, elastic_idle_s=3600.0):
            self.dir = Path(d)
            self.rows = self.dir / "img.sve"
            self.rows.write_bytes(b"rows")
            self.log = log
            self.elastic = True
            self.elastic_mib = 1536
            self.elastic_idle_s = elastic_idle_s
            self.running = False
            self.kept = 0

        def alive(self):
            return self.running

        def restart(self):
            self.log.append(("start",))
            self.running = True

        def unload(self):
            self.log.append(("unload",))
            self.running = False

        def keep_hot(self):
            self.kept += 1        # (not in the log: the recorded order is the stop's protocol, this is its side)

        def encode(self, source):
            self.log.append(("encode",))
            return self.rows, 3

    class Resident:
        """The shared server's own encoder shape (no "elastic"): active() around the encode, no alive/restart/unload."""

        def __init__(self, d, log):
            self.dir = Path(d)
            self.rows = self.dir / "img.sve"
            self.rows.write_bytes(b"rows")
            self.log = log
            self.owed = False

        def encode(self, source):
            self.log.append(("encode",))
            return self.rows, 3

        def active(self):
            return contextlib.nullcontext(self)

    def make(self, refuse=False, elastic_idle_s=3600.0, resident=False, lend=False):
        tok = ByteTokenizer()
        log, d = [], tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        if resident:
            engine, vision = MockEngine(tok, "ok", max_context=CTX), self.Resident(d.name, log)
        elif lend:
            engine, vision = self.LendEngine(tok, log, refuse), self.Reader(d.name, log, elastic_idle_s)
        else:
            engine, vision = self.Engine(tok, log, refuse), self.Reader(d.name, log, elastic_idle_s)
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=vision)
        self.addCleanup(lambda: getattr(svc.embeddings, "path", None)
                        and svc.embeddings.path.unlink(missing_ok=True))
        return svc, log

    def picture(self, svc):
        msgs = [{"role": "user", "content": [{"type": "text", "text": "what is this?"},
                                             {"type": "image", "source": "x.png"}]}]
        return svc.prepare(msgs, None, {})

    def test_no_encoder_until_a_picture(self):
        svc, log = self.make()
        self.assertFalse(svc.vision.running)                    # "elastic": true: the start built nothing
        self.assertEqual(svc._vision_idle_down(force=True), "nothing")
        self.assertEqual(log, [])

    def test_first_picture_keeps_room_then_starts_then_encodes(self):
        svc, log = self.make()
        self.picture(svc)
        self.assertEqual(log, [("vram", 1536), ("start",), ("encode",)])   # the room first, the encoder after it
        self.assertTrue(svc.vision.running)
        self.assertTrue(svc.vision_held)
        self.assertGreater(svc.last_image_at, 0.0)
        self.assertEqual(svc.fifo._used, 0)                     # the turn was given back with the encode

    def test_the_engine_gets_the_pictures_keys(self):
        svc, _ = self.make(lend=True)
        name = "0123456789abcdef0123456789abcdef.sve"
        svc.vision.rows = svc.vision.rows.rename(svc.vision.dir / name)
        seen = []
        def generate(ids, max_new, sampling, cancel, embeddings=None):
            seen.append((sampling.get("strata_img_keys"), embeddings))
            yield from ()
        svc.engine.generate = generate
        ids = self.picture(svc)[0]
        path = svc.embeddings.path
        list(svc.run(ids, False, None, 4, {"strata_img_keys": ["dead"]}, threading.Event()))
        self.assertEqual(seen, [(["0123456789abcdef"], path)])  # (ours, not what a client put there)
        self.assertEqual(svc.picture_keys, {})
        svc.embeddings.path = None
        list(svc.run([1, 2], False, None, 4, {"strata_img_keys": ["dead"]}, threading.Event()))
        self.assertIsNone(seen[1][1])
        self.assertIsNone(seen[1][0])                  # (a text request: a client's own keys never reach the engine)
        # an encoder that names its files another way: the engine hashes the rows itself
        svc.vision.rows = svc.vision.rows.rename(svc.vision.dir / "img.sve")
        self.picture(svc)
        self.assertEqual(svc.picture_keys, {str(svc.embeddings.path): []})  # (no server keys for this file)
        list(svc.run(ids, False, None, 4, {"strata_img_keys": ["dead"]}, threading.Event()))
        self.assertIsNone(seen[2][0])

    def test_idle_stops_the_encoder_and_gives_the_vram_back(self):
        svc, log = self.make()
        self.picture(svc)
        self.assertEqual(svc._vision_idle_down(force=True), "down")
        self.assertEqual([e[0] for e in log], ["vram", "start", "encode", "unload", "vram"])
        self.assertEqual(svc.engine.vram_calls, [1536, 0])      # the encoder's room goes back to the cache
        self.assertFalse(svc.vision.running)
        self.assertFalse(svc.vision_held)

    def test_a_picture_that_just_came_keeps_it_up(self):
        svc, log = self.make()                                  # elastic_idle_s 3600: far from idle
        self.picture(svc)
        self.assertEqual(svc._vision_idle_down(), "busy")
        self.assertTrue(svc.vision.running)
        self.assertEqual(svc.engine.vram_calls, [1536])

    def test_a_turn_with_only_known_pictures_starts_nothing(self):
        # (a client sends the conversation's pictures again with every turn: the encoder came up for 2.9 s for none)
        svc, log = self.make(lend=True)
        known = {}
        svc.vision.load, svc.vision.normalize = lambda s: s.encode(), lambda d: d
        svc.vision.cached, svc.vision.known = known.get, known.__setitem__
        self.picture(svc)
        self.assertEqual(log, [("lend", 1536), ("start",), ("encode",)])
        self.assertEqual(svc._vision_idle_down(force=True), "down")
        del log[:]
        last = svc.last_image_at
        ids = self.picture(svc)[0]
        self.assertEqual(log, [])
        self.assertEqual(svc.last_image_at, last)               # (nor does it keep a running encoder up)
        self.assertFalse(svc.vision_held)
        self.assertEqual(svc.embeddings.path.read_bytes(), b"rows")
        self.assertTrue(ids)
        # one new picture among them: the encoder starts once, for that one
        known.clear()
        self.picture(svc)
        self.assertEqual(log, [("lend", 1536), ("start",), ("encode",)])

    def test_the_reader_answers_a_known_picture_without_its_process(self):
        from serve.qfn_engine import Vision
        v = Vision({"exe": "e", "mmproj": "m", "model": "g", "elastic": True})
        self.addCleanup(lambda: shutil.rmtree(v.dir, ignore_errors=True))
        self.assertIsNone(v.cached(b"a"))
        rows = v.dir / "aa.sve"
        rows.write_bytes(b"rows")
        v.cache["aa"], v.cache["bb"] = (rows, 7), (rows, 1)
        v.known(b"a", (rows, 7))
        self.assertEqual(v.cached(b"a"), (rows, 7))
        self.assertEqual(list(v.cache), ["bb", "aa"])           # (most recently used last, as encode() keeps it)
        self.assertIsNone(v.cached(b"b"))
        rows.unlink()
        self.assertIsNone(v.cached(b"a"))                       # its file is gone: encoded again
        self.assertNotIn("aa", v.cache)

    def test_a_known_picture_is_not_scaled_again(self):
        from serve import vision_scale
        svc, log = self.make(lend=True)
        known, calls = {}, []
        svc.vision.max_pixels = 100
        svc.vision.load, svc.vision.normalize = lambda s: s.encode(), lambda d: d
        svc.vision.cached, svc.vision.known = known.get, known.__setitem__
        scale, vision_scale.scale_to_tower = vision_scale.scale_to_tower, lambda d, m: (calls.append(d) or d, 0, 0)
        self.addCleanup(setattr, vision_scale, "scale_to_tower", scale)
        self.picture(svc)
        self.picture(svc)
        self.assertEqual(calls, [b"x.png"])
        self.assertEqual(log, [("lend", 1536), ("start",), ("encode",)])

    def test_a_request_holding_the_engine_keeps_it_up(self):
        svc, log = self.make(elastic_idle_s=0.0)                # idle time passed: the FIFO is what says busy
        self.picture(svc)
        self.assertTrue(svc.fifo.acquire())                     # a conversation has the engine: no VRAM command now
        try:
            self.assertEqual(svc._vision_idle_down(), "busy")
        finally:
            svc.fifo.release()
        self.assertTrue(svc.vision.running)
        self.assertEqual(svc.engine.vram_calls, [1536])

    def test_a_picture_chat_s_respelled_reply_is_recognised(self):
        # (the prompt as sent has a picture's placeholder once for each of its tokens, the next one as rendered once)
        from serve.qfn_engine import TurnReuse
        svc, _ = self.make(lend=True)
        svc.engine.turn_reuse = turns = TurnReuse()
        msgs = [{"role": "user", "content": [{"type": "text", "text": "what is this?"}, {"type": "image", "source": "x.png"}]}]
        kw = {}
        ids, _, _ = svc.prepare(msgs, None, kw)
        gen = svc.tok.encode("a  cat")
        turns.remember(ids, gen, kw["_gen_tail"], kw["_turn"])
        svc.embeddings.path.unlink()
        msgs = msgs + [{"role": "assistant", "content": "a cat"}, {"role": "user", "content": "sure?"}]
        ids2, _, _ = svc.prepare(msgs, None, {})
        self.assertEqual(turns.figures()["hits"], 1)
        self.assertEqual(ids2[:len(ids) + len(gen)], ids + gen)

    def test_a_cache_that_cannot_shrink_still_gets_its_encoder(self):
        svc, log = self.make(refuse=True)                       # an engine without --vram-elastic
        self.picture(svc)                                       # the refusal costs a log line, not the request
        self.assertEqual(log, [("vram", 1536), ("start",), ("encode",)])
        self.assertTrue(svc.vision.running)
        self.assertFalse(svc.vision_held)                       # nothing was held, so idle-down gives nothing back
        self.assertEqual(svc._vision_idle_down(force=True), "down")
        self.assertEqual(svc.engine.vram_calls, [1536])

    def test_the_idle_thread_stops_an_idle_encoder(self):
        svc, log = self.make(elastic_idle_s=0.5)                # the thread the server starts, on its own clock
        svc.start_vision_idle()
        self.picture(svc)
        deadline = time.time() + 6.0                            # it looks at least once a second
        while svc.engine.vram_calls != [1536, 0] and time.time() < deadline:
            time.sleep(0.05)
        self.assertEqual(svc.engine.vram_calls, [1536, 0])      # stopped and given back by the thread, not by us
        self.assertFalse(svc.vision.running)
        self.assertFalse(svc.vision_held)

    def test_a_resident_encoder_is_left_exactly_as_it_was(self):
        svc, log = self.make(resident=True)                     # no "elastic": the GLM/Qwen path, untouched
        self.assertEqual(svc._vision_idle_down(force=True), "nothing")
        self.picture(svc)
        self.assertEqual(log, [("encode",)])                    # active() around it, no engine commands, no clock
        self.assertFalse(svc.vision_held)

    # ---- the VLEND / VRECLAIM path (the engine says vision_lend=1): the encoder lives beside the decoding slots

    def test_lend_first_picture_lends_room_then_starts_then_encodes(self):
        svc, log = self.make(lend=True)
        self.picture(svc)
        self.assertEqual([e[0] for e in log], ["lend", "start", "encode"])   # the room first, the encoder after it
        self.assertEqual(svc.engine.lend_calls, [1536])
        self.assertTrue(svc.vision.running)
        self.assertTrue(svc.vision_held)
        self.assertEqual(svc.fifo._used, 0)                     # the turn was given back with the encode

    def test_lend_encode_takes_only_its_own_fifo_place(self):
        svc, log = self.make(lend=True)
        svc.fifo.set_capacity(8)                                # the --batch 8 engine: seven conversations decode
        for _ in range(7):
            self.assertTrue(svc.fifo.acquire(units=1))
        try:
            th = threading.Thread(target=lambda: self.picture(svc), daemon=True)
            th.start()
            th.join(timeout=10.0)                               # (with units=None it would sit there: seven used)
            self.assertEqual([e[0] for e in log], ["lend", "start", "encode"])
        finally:
            for _ in range(7):
                svc.fifo.release(units=1)

    def test_lend_idle_down_reclaims_while_a_slot_decodes(self):
        svc, log = self.make(lend=True)
        self.picture(svc)
        self.assertTrue(svc.fifo.acquire())                     # a conversation decodes: VRECLAIM works anyway
        try:
            self.assertEqual(svc._vision_idle_down(force=True), "down")
        finally:
            svc.fifo.release()
        self.assertEqual([e[0] for e in log], ["lend", "start", "encode", "unload", "reclaim"])
        self.assertFalse(svc.vision.running)
        self.assertFalse(svc.vision_held)

    def test_lend_running_encode_keeps_the_encoder_up(self):
        svc, log = self.make(lend=True, elastic_idle_s=0.0)     # idle long ago: the encode lock is what says busy
        self.picture(svc)
        self.assertTrue(svc._vision_enc.acquire(blocking=False))  # an encode is running on the encoder
        try:
            self.assertEqual(svc._vision_idle_down(), "busy")
        finally:
            svc._vision_enc.release()
        self.assertTrue(svc.vision.running)
        self.assertEqual(svc.engine.reclaim_calls, [])

    def test_lend_refusal_is_still_followed_by_a_reclaim(self):
        svc, log = self.make(lend=True, refuse=True)            # ERR VLEND: the cache is at its smallest already
        self.picture(svc)                                       # the refusal costs a log line, not the request
        self.assertEqual([e[0] for e in log], ["lend", "start", "encode"])
        # a refused / timed-out VLEND may still leave the engine's floor raised: the idle stop reclaims after any VLEND
        self.assertTrue(svc.vision_held)
        self.assertEqual(svc._vision_idle_down(force=True), "down")
        self.assertEqual([e[0] for e in log], ["lend", "start", "encode", "unload", "reclaim"])
        self.assertEqual(svc.engine.reclaim_calls, [True])
        self.assertFalse(svc.vision.running)
        self.assertFalse(svc.vision_held)

    def test_the_idle_thread_stops_a_lent_encoder(self):
        svc, log = self.make(lend=True, elastic_idle_s=0.5)     # the thread the server starts, on its own clock
        svc.start_vision_idle()
        self.picture(svc)
        deadline = time.time() + 6.0
        while not svc.engine.reclaim_calls and time.time() < deadline:
            time.sleep(0.05)
        self.assertEqual(svc.engine.reclaim_calls, [True])      # stopped and reclaimed by the thread, not by us
        self.assertFalse(svc.vision.running)
        self.assertFalse(svc.vision_held)

    def test_lend_answer_arrives_within_the_pause_budget_while_slots_decode(self):
        # PLAN-vision-fast-start: the engine pauses CUDA0 at the next window boundary and answers VLEND there -
        # the encoder starts within the pause budget while the seven batch slots keep decoding (it never waits
        # for the pipeline to go quiet on its own, which once cost 17 s)
        tok = ByteTokenizer()
        log, d = [], tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        eng, vision = self.PausingLendEngine(tok, log), self.Reader(d.name, log)
        self.addCleanup(eng.stop.set)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=vision)
        self.addCleanup(lambda: getattr(svc.embeddings, "path", None) and svc.embeddings.path.unlink(missing_ok=True))
        svc.fifo.set_capacity(8)
        for _ in range(7):                                      # seven conversations decode
            self.assertTrue(svc.fifo.acquire(units=1))
        try:
            ticks0 = eng.ticks
            t0 = time.monotonic()
            self.picture(svc)                                   # the eighth place: the picture turn, VLEND included
            took = time.monotonic() - t0
        finally:
            for _ in range(7):
                svc.fifo.release(units=1)
        self.assertLess(took, 1.0)                              # the pause budget: a window boundary, not the decode
        self.assertGreater(eng.ticks, ticks0)                   # ... the fake slots kept decoding through it
        self.assertEqual([e[0] for e in log], ["lend", "start", "encode"])

    def _with_engine(self, eng, log):
        tok = ByteTokenizer()
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.addCleanup(lambda: getattr(eng, "stop", None) and eng.stop.set())
        vision = self.Reader(d.name, log)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=vision)
        self.addCleanup(lambda: getattr(svc.embeddings, "path", None)
                        and svc.embeddings.path.unlink(missing_ok=True))
        return svc

    def test_lend_answered_while_the_serve_loop_is_busy(self):
        # PLAN-vision-fast-start review 4: a long prompt read keeps the engine's serve loop out of the command loop for
        # 30 s, but its reader thread reads VLEND off stdin itself and answers at the next settle - so the picture turn
        # (lend -> start -> encode) finishes in well under a second, not after the read (which cost 46 s live 11-20)
        tok = ByteTokenizer()
        log = []
        eng = self.ReadingLendEngine(tok, log, busy_s=30.0)
        svc = self._with_engine(eng, log)
        t0 = time.monotonic()
        self.picture(svc)
        took = time.monotonic() - t0
        self.assertLess(took, 1.0)                              # answered while the serve loop is still busy
        self.assertTrue(eng.busy.is_set())                      # ... and that read was still running
        self.assertEqual([e[0] for e in log], ["lend", "start", "encode"])

    def test_lend_timeout_waits_once_then_starts(self):
        # review 4: a 45 s no-answer is retried once (logged), not given up on - the engine that answers on the second
        # wait gets its room and its encoder, the turn never starting without room on a lending engine
        tok = ByteTokenizer()
        log = []
        eng = self.TimeoutingLendEngine(tok, log, timeouts=1)
        svc = self._with_engine(eng, log)
        self.picture(svc)
        self.assertEqual([e[0] for e in log], ["lend", "lend", "start", "encode"])   # the retry, then the room
        self.assertEqual(eng.lend_calls, [1536, 1536])
        self.assertTrue(svc.vision.running)
        self.assertTrue(svc.vision_held)

    def test_lend_still_timeout_does_not_start_without_room(self):
        # review 4: a lending engine (vision_lend=1) that does not answer even the second wait: the encoder is NOT
        # started without room (the vision_lend=0 "start anyway" is the other, non-lending path); the turn errors, and
        # the held floor is reclaimed by the idle stop (vision_held stays set so VRECLAIM still goes out)
        tok = ByteTokenizer()
        log = []
        eng = self.TimeoutingLendEngine(tok, log, timeouts=10)
        svc = self._with_engine(eng, log)
        with self.assertRaises(ValueError):
            self.picture(svc)
        self.assertEqual([e[0] for e in log], ["lend", "lend"])   # the two waits, never the encoder
        self.assertFalse(svc.vision.running)
        self.assertTrue(svc.vision_held)                           # the floor may be raised: a reclaim is owed after it

    def test_the_idle_stop_keeps_the_weights_hot_for_a_cheap_restart(self):
        svc, log = self.make(lend=True)                         # VRAM back at elastic_idle_s, the hot file cache kept
        self.picture(svc)
        self.assertEqual(svc.vision.kept, 0)                    # while it runs there is nothing to keep hot
        self.assertEqual(svc._vision_idle_down(force=True), "down")
        self.assertEqual(svc.vision.kept, 1)                    # the cheap-restart state outlives the stop

    def test_the_vram_path_stop_keeps_the_weights_hot_too(self):
        svc, log = self.make()                                  # the old reserve path gets the same cheap restart
        self.picture(svc)
        self.assertEqual(svc._vision_idle_down(force=True), "down")
        self.assertEqual(svc.vision.kept, 1)


class LendProtocol(unittest.TestCase):
    """The adapter's answer routing (server.py's _VlenLines and QfnEngine._vlen_command): a VLENT that arrives late,
    after the request lines of the batch readers, still reaches vision_lend; the answer to an already-timed-out
    command is dropped before the next one."""

    @staticmethod
    def engine():
        import queue
        from serve.server import _VlenLines, _qfn_engine_class

        base = _qfn_engine_class()

        class Stub(base):                           # (no engine process here: only the line plumbing)
            def __init__(self):
                self.vlen_lines = queue.Queue()
                self.lines = _VlenLines(self.vlen_lines)
                self.info = {"vision_lend": 1}
                self.ended = False
                self.sent = []

            def alive(self):
                return True

            def _send(self, text):
                self.sent.append(text)

        return Stub()

    def test_vlent_answer_arrives_after_other_lines(self):
        eng = self.engine()

        def late():                                 # (what the engine's pump does while the batch requests run)
            eng.lines.put("KMEM 1 0 1103 900 500\n")            # an ordinary line of the batch readers
            time.sleep(0.3)
            eng.lines.put("VLENT free_mib=1700 cache_mib=11008\n")

        threading.Thread(target=late, daemon=True).start()
        out = eng.vision_lend(1536, timeout=10.0)
        self.assertEqual(out, {"free_mib": 1700, "cache_mib": 11008})
        self.assertEqual(eng.sent, ["VLEND 1536"])
        self.assertEqual(eng.lines.get_nowait(), "KMEM 1 0 1103 900 500\n")   # its line stayed with the readers

    def test_stale_answer_is_dropped_before_the_next_command(self):
        eng = self.engine()
        eng.vlen_lines.put("VLENT free_mib=1 cache_mib=1\n")    # the answer to an earlier, timed-out VLEND

        def late():
            time.sleep(0.2)
            eng.lines.put("VRECLAIMED cache_mib=12544\n")

        threading.Thread(target=late, daemon=True).start()
        out = eng.vision_reclaim(timeout=10.0)
        self.assertEqual(out, {"cache_mib": 12544})             # the fresh answer, not the stale one
        self.assertEqual(eng.sent, ["VRECLAIM"])


if __name__ == "__main__":
    unittest.main()


class InfoAfterReady(unittest.TestCase):
    """The live engine prints INFO vision_lend=1 after READY (its batch setup): it must reach engine.info, not a request."""

    def test_info_line_after_ready_joins_the_info(self):
        import queue as _q
        from serve.server import _VlenLines
        info = {"kv_bytes_token": 12672}
        lines = _VlenLines(_q.Queue(), info)
        lines.put("INFO vision_lend=1")
        lines.put("T 0 42")
        self.assertEqual(info.get("vision_lend"), 1)
        self.assertEqual(lines.get_nowait(), "T 0 42")
        self.assertTrue(lines.empty())


class VramLinesFollowTheCards(unittest.TestCase):
    """PLAN-vram-live: the engine re-prints `VRAM dev=...` mid-batch when a card's split moves.  The adapter diverts
    those lines into the Monitor's GPU map, the way it diverts the VLEND answers: they never reach a request's line
    stream, and they are never taken for the answer to a `VRAM <mib>` command (whose own answer carries no dev=)."""

    @staticmethod
    def engine():
        import queue
        from serve.server import _VlenLines, _qfn_engine_class

        base = _qfn_engine_class()

        class Stub(base):                           # (no engine process here: only the line plumbing)
            def __init__(self):
                self.vlen_lines = queue.Queue()
                self.info = {}
                self.vram = []
                self.lines = _VlenLines(self.vlen_lines, self.info, self._vram_follow)

        return Stub()

    def line(self, kv, pool):
        G = 1 << 20
        return (f"VRAM dev=0 pci=0000:01:00.0 total={15360 * G} free={100 * G} weights={4000 * G} kv={kv * G} "
                f"kv_ram=0 act={200 * G} drafter=0 window=0 pool={pool * G} tail=0 borrow=0 vision=0 slots=1231 "
                f"ctx=32768 layers=0-45\n")

    def test_mid_batch_line_follows_the_map_and_misses_the_requests(self):
        eng = self.engine()
        eng._vram_follow(self.line(1000, 9000))      # (the start-up line, as _ready_pump took it)
        eng.lines.put("T 0 42")
        eng.lines.put(self.line(1500, 8500))         # the card's split moved: CUDA0's cache gave the slots room
        eng.lines.put("T 0 43")
        self.assertEqual([eng.lines.get_nowait(), eng.lines.get_nowait()], ["T 0 42", "T 0 43"])
        self.assertTrue(eng.lines.empty())           # (no request ever sees the VRAM line)
        self.assertEqual(eng.vram[0]["kv"], 1500 * (1 << 20))
        self.assertEqual(eng.vram[0]["pool"], 8500 * (1 << 20))
        self.assertIsNotNone(eng.vram[0].get("at"))  # (the map knows how fresh the split is)
        eng.lines.put("VRAM reserve_mib=700 expert_slots=900 vram_free_mib=123\n")   # the command's own answer
        self.assertTrue(eng.lines.get_nowait().startswith("VRAM reserve_mib="))      # still reaches vram()


class MapWhileLent(unittest.TestCase):
    """While the encoder holds VRAM the engine gave up (VLEND), CUDA0's engine parts shrink to the engine's NVML total:
    the card is never drawn fuller than it is (it showed 16/16 live)."""

    def test_parts_follow_the_engine_total(self):
        from serve import gpu_map
        G = 1 << 20
        rep = [{"dev": 0, "pci": "0000:01:00", "total": 15360 * G, "free": 200 * G, "weights": 4000 * G,
                "kv": 2000 * G, "act": 0, "pool": 9000 * G, "act_own": 1}]
        cards = [{"pci": "0000:01:00", "index": 0, "total": 15360 * G, "used": 15200 * G,
                  "procs": {10: 13634 * G, 11: 1196 * G}}]
        v = gpu_map.view(rep, cards, 10, 11)[0]
        p = v["parts"]
        self.assertEqual(p["weights"] + p["kv"] + p["pool"] + p["act"], 13634 * G)   # the engine as NVML lists it
        self.assertEqual(p["vision"], 1196 * G)
        self.assertLessEqual(sum(p.values()), 15360 * G)


class ProductionWiring(unittest.TestCase):
    """The seam __init__ actually starts (the p5-engine-client review's F1): the LendProtocol and
    VramLinesFollowTheCards stubs above build the _VlenLines wrapping by hand; these drive the real wiring -
    the real QfnEngine.__init__ over a fake line engine (the real text handshake up to READY, the real reader
    thread started through the self._pump seam) - and its VLENT answers, the ERR answering one, and the VRAM
    dev= lines (the start-up capture and the periodic follow) are diverted exactly as production diverts them:
    never into a request's line stream."""

    G = 1 << 20

    class LineProc:
        """A fake engine's process: the scripted lines on its stdout, then it answers what its stdin is written
        (VLEND -> the VLENT line, VRECLAIM -> the VRECLAIMED line; `answers` overrides), until the test ends it
        (EOF then, as a real engine's output closes).  The scripted lines and the answers are one stream: the
        handshake reads up to READY, the reader takes the rest - one reader at a time, as in production."""

        def __init__(self, lines, answers=None):
            import queue
            self.scripted = list(lines)
            self.answers = answers if answers is not None else {
                "VLEND": ["VLENT free_mib=1700 cache_mib=11008\n"],
                "VRECLAIM": ["VRECLAIMED cache_mib=12544\n"]}
            self.commands: queue.Queue = queue.Queue()
            self.pid, self.returncode = 999999999, None
            self._end = threading.Event()
            outer = self

            class In:
                def __init__(self):
                    self.written, self.buf = "", ""

                def write(self, text):
                    self.written += text
                    self.buf += text
                    while "\n" in self.buf:
                        line, _, self.buf = self.buf.partition("\n")
                        if line.strip():
                            outer.commands.put(line.strip())

                def flush(self):
                    pass

                def close(self):
                    pass

            self.stdin = In()

            def out():
                yield from self.scripted
                while not self._end.is_set():
                    try:
                        cmd = self.commands.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    for answer in self.answers.get(cmd.split()[0], ()):
                        yield answer

            self.stdout = out()

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            return self.returncode

        def kill(self):
            self.returncode = -9

        def ended(self):
            self._end.set()

    def engine(self, lines, answers=None):
        """The real QfnEngine over the fake process: the real __init__ - the handshake up to READY, then the
        reader thread through the _pump seam - with the start bounded so a failure cannot hang the suite."""
        import io
        import unittest.mock as mock
        from serve import qfn_engine as QE
        from serve.server import _qfn_engine_class

        proc = self.LineProc(lines, answers)
        with mock.patch.object(QE, "popen", return_value=proc), \
                mock.patch.object(QE, "end_leftover_engines"), \
                mock.patch.object(QE, "ENGINE_READY_S", 30.0), \
                mock.patch.dict("os.environ", {"SAGUARO_KEEP_LEFTOVERS": "1"}), \
                contextlib.redirect_stdout(io.StringIO()):
            eng = _qfn_engine_class()("fake/saguaro-qfn", ["--max-context", "4096"])
        self.addCleanup(lambda: eng.pump.join(timeout=5) if eng.pump is not None else None)
        self.addCleanup(proc.ended)                    # (LIFO: the end first, so the join has something to reach)
        return eng, proc

    def vram(self, kv, pool):
        return (f"VRAM dev=0 pci=0000:01:00.0 total={15360 * self.G} free={100 * self.G} weights={4000 * self.G} "
                f"kv={kv * self.G} kv_ram=0 act={200 * self.G} drafter=0 window=0 pool={pool * self.G} tail=0 "
                f"borrow=0 vision=0 slots=1231 ctx=32768 layers=0-45\n")

    def test_a_lend_answer_reaches_the_lend_and_no_request(self):
        eng, proc = self.engine(["INFO vision_lend=1\n", "READY 4096 stop\n"])
        self.assertEqual(eng.info.get("vision_lend"), 1)               # (the handshake's INFO fact)
        out = eng.vision_lend(1536, timeout=10.0)
        self.assertEqual(out, {"free_mib": 1700, "cache_mib": 11008})
        self.assertIn("VLEND 1536", proc.stdin.written)
        self.assertEqual(eng.lines.qsize(), 0)                         # the answer never reached a request's lines
        out = eng.vision_reclaim(timeout=10.0)
        self.assertEqual(out, {"cache_mib": 12544})
        self.assertIn("VRECLAIM", proc.stdin.written)
        self.assertEqual(eng.lines.qsize(), 0)

    def test_an_err_vlend_is_the_command_s_own_refusal(self):
        # (the review's F1(a): an ERR VLEND: answer is the lend command's own refusal, diverted to the lend queue -
        # on the raw control queue it would raise engine_refusal against an in-flight request)
        eng, proc = self.engine(["READY 4096 stop\n"],
                                answers={"VLEND": ["ERR VLEND: no room on the card\n"]})
        with self.assertRaises(ValueError):
            eng.vision_lend(1536, timeout=10.0)
        self.assertEqual(eng.lines.qsize(), 0)                         # the refusal never reached a request's lines

    def test_the_start_up_vram_lines_become_the_monitor_s_map(self):
        eng, proc = self.engine([self.vram(1000, 9000), "INFO vision_lend=1\n", "READY 4096 stop\n"])
        self.assertEqual(len(eng.vram), 1)                             # (the handshake read it: the capture is done)
        self.assertEqual(eng.vram[0]["dev"], 0)
        self.assertEqual(eng.vram[0]["kv"], 1000 * self.G)
        self.assertEqual(eng.vram[0].get("act_own"), 1)                # (the base's _ready_pump gave it these)
        self.assertIsNotNone(eng.vram[0].get("at"))
        self.assertEqual(eng.lines.qsize(), 0)

    def test_a_periodic_vram_line_follows_the_cards(self):
        eng, proc = self.engine([self.vram(1000, 9000), "READY 4096 stop\n", self.vram(1500, 8500)])
        end = time.monotonic() + 10.0
        while time.monotonic() < end and eng.vram[0].get("kv") != 1500 * self.G:
            time.sleep(0.01)
        self.assertEqual(eng.vram[0]["kv"], 1500 * self.G)             # the card's split moved: the follow answered
        self.assertEqual(eng.vram[0]["pool"], 8500 * self.G)
        self.assertIsNotNone(eng.vram[0].get("at"))
        self.assertEqual(eng.lines.qsize(), 0)                         # (no request ever saw the VRAM line)
