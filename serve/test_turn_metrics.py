"""serve/test_turn_metrics.py - the per-turn record (serve/turn_record.py, schema 1): its fields, the ring behind
GET /metrics/turns (?since=, &limit=), the optional JSONL file, and the server filling a record from what each
engine family reports - a plain engine, one that reports its own read / slot / staging / drafts through the
drivers' hooks, an error, and the real QFN batch driver (serve/qfn_engine.py) against a fake engine's BGEN / BRA /
BDONE lines.  CPU only, fake engines.

    CUDA_VISIBLE_DEVICES= python -m unittest serve.test_turn_metrics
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
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve import qfn_engine as QE  # noqa: E402
from serve import turn_record as TR  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, _qfn_engine_class, serve  # noqa: E402

TEMPLATE = ROOT / "serve/chat_template.jinja"


class RecordShape(unittest.TestCase):
    def test_every_field_always_present_and_schema_1(self):
        r = TR.record(prompt_tokens=10)
        self.assertEqual(tuple(r), TR.FIELDS)
        self.assertEqual(r["schema"], 1)
        self.assertEqual(r["prompt_tokens"], 10)
        self.assertIsNone(r["read_ms"])

    def test_normalised_numbers(self):
        r = TR.record(read_ms=12.345, queue_ms=-3, generated_tokens=5.0, reused_tokens="7", slot=True,
                      drafts_offered=8, drafts_accepted=6, time=1.23456789, error=ValueError("x"))
        self.assertEqual(r["read_ms"], 12.3)
        self.assertIsNone(r["queue_ms"])             # (negative: unknown, never a guess)
        self.assertEqual((r["generated_tokens"], r["reused_tokens"]), (5, 7))
        self.assertIsNone(r["slot"])                 # (a bool is not a number)
        self.assertEqual(r["draft_acceptance"], 0.75)
        self.assertEqual(r["time"], 1.235)
        self.assertEqual(r["error"], "x")

    def test_unknown_field_refused(self):
        with self.assertRaises(TypeError):
            TR.record(prompt=1)

    def test_ring_since_limit(self):
        log = TR.TurnLog(size=3)
        for t in range(5):
            log.add(TR.record(time=float(t)))
        self.assertEqual([r["time"] for r in log.query()], [2.0, 3.0, 4.0])      # bounded, newest last
        self.assertEqual([r["time"] for r in log.query(since=2.0)], [3.0, 4.0])  # strictly after
        self.assertEqual([r["time"] for r in log.query(limit=1)], [4.0])         # the newest
        self.assertEqual(log.query(limit=0), [])

    def test_answer_parses_and_refuses(self):
        log = TR.TurnLog()
        log.add(TR.record(time=5.0))
        code, body = TR.answer(log, {"since": ["4"], "limit": ["10"]})
        self.assertEqual((code, body["schema"], body["count"]), (200, 1, 1))
        self.assertEqual(TR.answer(log, {"since": ["x"]})[0], 400)
        self.assertEqual(TR.answer(log, {"limit": ["-1"]})[0], 400)

    def test_jsonl_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "sub" / "m-turns.jsonl"
            log = TR.TurnLog(path=p)
            log.add(TR.record(time=1.0, finish="stop"))
            log.add(TR.record(time=2.0, finish="length"))
            log.close()
            rows = [json.loads(x) for x in p.read_text().splitlines()]
            self.assertEqual([r["finish"] for r in rows], ["stop", "length"])
            self.assertTrue(all(r["schema"] == 1 for r in rows))

    def test_file_path_from_config(self):
        self.assertIsNone(TR.turns_file_path({"log": "/x/m.log"}))
        self.assertIsNone(TR.turns_file_path({"turn_log": False, "log": "/x/m.log"}))
        self.assertEqual(TR.turns_file_path({"turn_log": True, "log": "/x/m.log"}), Path("/x/m-turns.jsonl"))
        self.assertEqual(TR.turns_file_path({"turn_log": "/y/t.jsonl"}), Path("/y/t.jsonl"))


class HookEngine(MockEngine):
    """A mock engine that reports what a real driver reports through the server's thread-local hooks: its read
    starting at the engine, the batch slot, its K/V staging time, its own read figures - and a DONE's figures."""

    def __init__(self, tok, script, **kw):
        super().__init__(tok, script, **kw)
        self._tls = threading.local()
        self.fail = None

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        tls = self._tls
        tls.on_read_start()
        tls.on_turn(slot=2)
        tls.on_turn(restore_ms=12.5)
        tls.on_read(len(ids) - 5, None, True, False, 30.0)     # (exact: the engine's own read figures)
        if self.fail:
            raise ValueError(self.fail)
        self.last = {"generated": 3, "prompt_tokens": len(ids), "prompt_ms": 31.0, "decode_ms": 9.0,
                     "reused": 5, "drafts_offered": 4, "drafts_accepted": 3, "finish": "stop"}
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class ThroughHttp(unittest.TestCase):
    def start(self, engine, api_key=None):
        tok = engine.tok
        self.svc = Service(engine, tok, ChatTemplate(TEMPLATE), model_name="test-model")
        self.svc.config_path = "/cfg/test-model.json"
        if api_key:
            self.svc.api_key = api_key
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def post(self, text, max_tokens=8):
        body = json.dumps({"max_tokens": max_tokens, "temperature": 0,
                           "messages": [{"role": "user", "content": text}]}).encode()
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=30).read())

    def turns(self, query="", headers=None):
        req = urllib.request.Request(self.base + "/metrics/turns" + query, headers=headers or {})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read())

    def test_mock_engine_turns(self):
        tok = ByteTokenizer()
        self.start(MockEngine(tok, "hello", tok_s=2000))
        self.post("abc")
        self.post("defgh")
        body = self.turns()
        self.assertEqual((body["schema"], body["count"]), (1, 2))
        a, b = body["turns"]
        self.assertLess(a["time"], b["time"])                   # newest last
        for r in (a, b):
            self.assertEqual(tuple(r), TR.FIELDS)
            self.assertEqual((r["source"], r["model"], r["config"]), ("server", "test-model", "/cfg/test-model.json"))
            self.assertEqual(r["finish"], "stop")
            self.assertIsNone(r["error"])
            self.assertEqual(r["generated_tokens"], 6)          # ("hello" and the end of the turn)
            self.assertGreater(r["prompt_tokens"], 0)
            self.assertIsNotNone(r["queue_ms"])
            self.assertIsNotNone(r["first_token_ms"])
            self.assertIsNotNone(r["write_ms"])
            self.assertGreaterEqual(r["end"], r["time"])
        self.assertGreater(b["prompt_tokens"], a["prompt_tokens"])
        self.assertEqual(self.turns(f"?since={a['time']}")["turns"], [b])
        self.assertEqual(self.turns("?limit=1")["turns"], [b])
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.turns("?since=soon")
        self.assertEqual(e.exception.code, 400)

    def test_engine_figures_land_in_the_record(self):
        tok = ByteTokenizer()
        self.start(HookEngine(tok, "ok"))
        self.post("abcdefghij")
        r = self.turns()["turns"][-1]
        self.assertEqual(r["slot"], 2)
        self.assertEqual(r["restore_ms"], 12.5)
        self.assertEqual(r["reused_tokens"], 5)
        self.assertEqual(r["read_tokens"], r["prompt_tokens"] - 5)
        self.assertEqual(r["read_ms"], 30.0)                    # the engine's own read time beats its prompt_ms
        self.assertEqual((r["engine_generated"], r["engine_write_ms"]), (3, 9.0))
        self.assertEqual((r["drafts_offered"], r["drafts_accepted"], r["draft_acceptance"]), (4, 3, 0.75))
        self.assertEqual(r["generated_tokens"], 3)
        self.assertIsNotNone(r["conversation"])
        self.assertEqual(r["api"], "openai")

    def test_error_turn(self):
        tok = ByteTokenizer()
        eng = HookEngine(tok, "ok")
        eng.fail = "the engine said no"
        self.start(eng)
        with self.assertRaises(urllib.error.HTTPError):
            self.post("abc")
        r = self.turns()["turns"][-1]
        self.assertEqual(r["finish"], "error")
        self.assertIn("the engine said no", r["error"])
        self.assertEqual(r["generated_tokens"], 0)

    def test_key_required(self):
        tok = ByteTokenizer()
        self.start(MockEngine(tok, "hi"), api_key="sekrit")
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.turns()
        self.assertEqual(e.exception.code, 401)
        self.assertEqual(self.turns(headers={"Authorization": "Bearer sekrit"})["count"], 0)

    def test_jsonl_beside_the_log(self):
        tok = ByteTokenizer()
        self.start(MockEngine(tok, "hi"))
        with tempfile.TemporaryDirectory() as d:
            path = TR.turns_file_path({"turn_log": True, "log": str(Path(d) / "m.log")})
            self.svc.turns = TR.TurnLog(path=path)
            self.post("abc")
            self.svc.turns.close()
            rows = [json.loads(x) for x in path.read_text().splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0], self.turns()["turns"][0])


# the QFN batch driver's engine side: a GEN alone answers on the control lines; a BGEN reads beside in a slot
# (BQ, BRA with its staging time), writes BT tokens and ends with BDONE carrying the slot's drafts
FAKE_QFN = r'''import sys
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1])
print(f"INFO engine=0.1.50 batch_slots={slots} slot_cache=1 batch_groups={slots} slot_admit=1 slot_keep=1", flush=True)
print("READY 1048576 stop", flush=True)
REPLY = [104, 105, 257]
busy = set()          # the engine's own view of its occupied slots (PLAN-p5-conv-identity: the engine places;
                      #  TESTBUSY injects one for a test, BDONE frees the placed slot)
for line in sys.stdin:
    line = line.strip()
    if line == "QUIT":
        break
    if not line or line == "STOP" or line.startswith(("BSTOP", "BYIELD")):
        continue
    f = line.split()
    ids = [int(x) for x in f[-1].split(",")]
    if f[0] == "TESTBUSY":
        busy.add(int(f[1]))
        continue
    if f[0] == "GEN":
        for t in REPLY:
            print(f"T {t}", flush=True)
        print(f"DONE {len(REPLY)} {len(ids)} 5.0 1.0 stop 2 4 0", flush=True)
        continue
    max_new = int(f[1])   # (the BGEN names no slot any more: the engine places - PLAN-p5-conv-identity item 5)
    free = [b for b in range(slots) if b not in busy]
    slot = free[0] if free else 0
    busy.add(slot)
    print(f"BPLACE {slot} new none", flush=True)
    print(f"BQ {slot} 1", flush=True)
    print(f"BRA {slot} 1 prompt={len(ids)} reused=0 read_ms=7.0 stage_ms=2.5 wait_ms=1.0", flush=True)
    for t in REPLY:
        print(f"BT {slot} {t}", flush=True)
    print(f"BDONE {slot} {len(REPLY)} stop 3.0 0 0 5 6", flush=True)
    busy.discard(slot)
'''


class QfnBatchDriver(unittest.TestCase):
    """The real QFN driver under the real Service: every turn runs in a batch slot (PLAN-solo-mode-flag - a lone
    conversation too, decoding at solo speed in place) and records the slot, the BRA's staging time and the slot's
    own drafts."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        script = Path(self.tmp.name) / "fake_qfn.py"
        script.write_text(FAKE_QFN, encoding="utf-8")
        eos = mock.patch.object(QE, "EOS_IDS", QE.EOS_IDS | {257})   # (the byte tokenizer's end of turn is QFN's)
        eos.start()
        self.addCleanup(eos.stop)
        real = QE.subprocess.Popen
        with mock.patch.object(QE.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.eng = _qfn_engine_class()("saguaro-qfn", ["--batch", "3"])
        self.addCleanup(self.eng.unload)
        tok = ByteTokenizer()
        self.eng.tokenizer = tok
        self.svc = Service(self.eng, tok, ChatTemplate(TEMPLATE), model_name="qfn-test")

    def run_turn(self, ids):
        out = list(self.svc.run(ids, False, None, 8, {}, threading.Event()))
        self.assertEqual(out[-1][0], "done")
        return self.svc.turns.query()[-1]

    def test_solo_turn(self):
        # PLAN-solo-mode-flag: a lone conversation runs in a slot of its own (the engine decodes it at solo speed
        # in place), so the turn records the slot and the slot leg's figures - not the main context's DONE's
        r = self.run_turn([1, 2, 3, 4, 5])
        self.assertEqual(r["slot"], 0)
        self.assertEqual((r["mode"], r["tier"]), ("new", "none"))   # BPLACE's placement report rides the turn record
        #  (PLAN-p5-conv-identity item 5): the fake places a fresh conversation in an empty slot - mode new, tier none
        self.assertEqual((r["prompt_tokens"], r["generated_tokens"], r["finish"]), (5, 3, "stop"))
        self.assertEqual((r["drafts_offered"], r["drafts_accepted"]), (6, 5))   # the slot's own (BDONE), not the DONE's
        self.assertEqual(r["restore_ms"], 2.5)                                   # the BRA's staging time
        self.assertEqual(r["read_ms"], 4.5)                                      # the BRA's read time less its staging

    def test_slot_turn(self):
        stop = threading.Event()
        orig = self.eng.generate_batched

        def via_slot(ids, max_new, sampling, cancel, embeddings=None):
            # another conversation holds the engine (a busy slot): this turn is admitted to a slot of its own -
            # the engine's own view of it (PLAN-p5-conv-identity item 5: the engine places, the driver follows
            # its BPLACE), not the driver's mirror
            self.eng._send("TESTBUSY 0")
            try:
                yield from orig(ids, max_new, sampling, cancel, embeddings)
            finally:
                stop.set()
        with mock.patch.object(self.eng, "generate_batched", via_slot):
            r = self.run_turn([1, 2, 3, 4, 5, 6])
        self.assertTrue(stop.is_set())
        self.assertEqual(r["slot"], 1)
        self.assertEqual(r["restore_ms"], 2.5)
        self.assertEqual((r["drafts_offered"], r["drafts_accepted"]), (6, 5))
        self.assertEqual((r["prompt_tokens"], r["read_tokens"], r["generated_tokens"]), (6, 6, 3))
        self.assertEqual(r["engine_write_ms"], 3.0)


if __name__ == "__main__":
    unittest.main()
