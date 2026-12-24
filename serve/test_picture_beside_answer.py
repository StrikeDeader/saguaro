"""serve/test_picture_beside_answer.py - a picture question must not wait for a running text answer.

Seen on the Mac (1.3.13 / 1.4, 12-22): a text reply running (2500 tokens, 62-71 s), then a picture question -
its first token came ~1.8 s AFTER the text reply ended, and the engine log showed the picture's BGEN arriving
only then ("1 ms queued").  The hold was in serve/ before the engine: the picture's encode turn took every FIFO
place (serve/server.py's prepare, units=None - the GLM-era rule that the engine and the encoder must not run on
the GPU at the same time), so it waited for the running answer to end.  A QFN batch engine reads a new prompt
into its slot beside the decoding slots (INFO slot_admit=1, the batch driver's slot admission), and the picture's
encode runs beside decode the way the VLEND path already does - so the picture's turn takes its OWN place, like
any text request's, and one encode still runs at a time on the encoder.

The real QFN driver + the real Service + a fake engine speaking the batch protocol (BGEN admission, BPLACE / BQ,
BRA / BT / BDONE), over HTTP: a long text reply starts, a picture question goes in beside it, and the picture's
encode and its BGENI must reach the engine while the text reply is still streaming.

    cd serve && python -m unittest -q test_picture_beside_answer
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve import qfn_engine as QE  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, Service, _qfn_engine_class, serve  # noqa: E402

# The fake engine: a batch machine of `slots` slots.  Every BGEN / BGENI is placed by the engine (BPLACE) and
# answered BQ 1 - the read runs beside the decoding slots, on the slot's own lines (INFO slot_admit=1) - then the
# slot reads (a short pause), says BRA and decodes its tokens.  The text request decodes long and slow (the
# running answer the picture must not wait for); the picture's BGENI decodes fast.  Every event lands in the
# state file with its wall-clock time, so the test compares the picture's arrival with the text reply's end.
FAKE = r'''import json, queue, sys, threading, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1])
STATE = "@STATE@"
TEXT_TOKENS, TEXT_STEP = 40, 0.15      # the long text reply: ~6 s of decode
lock = threading.Lock()

def note(ev, **kw):
    with lock:
        with open(STATE, "a") as f:
            f.write(json.dumps({"ev": ev, "t": time.time(), **kw}) + "\n")

def say(*lines):
    with lock:
        for s in lines:
            print(s, flush=True)

busy = set()

def handle(line):
    f = line.split()
    img = f[0] == "BGENI"
    ids = [int(x) for x in f[-1].split(",")]
    with lock:
        free = [b for b in range(slots) if b not in busy]
        s = free[0] if free else 0
        busy.add(s)
    note("bgeni" if img else "bgen")
    say(f"INFO ctx_source=none ctx_reused=0 ctx_prompt={len(ids)}", "RESUME 0",
        f"BPLACE {s} new none", f"BQ {s} 1")
    time.sleep(0.1)                                    # the prompt read
    n, step = (3, 0.05) if img else (TEXT_TOKENS, TEXT_STEP)
    say(f"BRA {s} 1 prompt={len(ids)} reused=0 read_ms=100.0 wait_ms=0.0")
    for i in range(n):
        time.sleep(step)
        if not img and i == 0:
            note("text_first")
        say(f"BT {s} 11")
    say(f"BDONE {s} {n} stop 1.0")
    note("pic_done" if img else "text_done")
    with lock:
        busy.discard(s)

lines = queue.Queue()

def reader():
    for l in sys.stdin:
        lines.put(l.strip())
    lines.put(None)
threading.Thread(target=reader, daemon=True).start()
print(f"INFO batch_slots={slots} slot_cache=1 layer_pause=1 slot_admit=1", flush=True)
print("INFO context=8192 kv=int8 kv_resident=0 kv_bytes_token=15360 mtp=0 turbo=0 engine=0.1.49.2", flush=True)
print("READY 8192 stop pause keepread", flush=True)
while True:
    line = lines.get()
    if line is None or line == "QUIT":
        break
    if not line or line.startswith(("STOP", "BSTOP", "BYIELD")):
        continue
    f = line.split()
    if not f or f[0] not in ("BGEN", "BGENI"):
        continue
    threading.Thread(target=handle, args=(line,), daemon=True).start()
'''


class Reader:
    """The picture encoder's shape the service drives (no "elastic": the resident reader): encode() records when
    it ran (the service's clock) and answers with an embeddings file of 3 image tokens."""

    def __init__(self, d, spans, hold_s=0.0):
        self.dir = Path(d)
        self.rows = self.dir / "img.sve"
        self.rows.write_bytes(b"rows")
        self.spans, self.hold_s = spans, hold_s

    def encode(self, source):
        t0 = time.time()
        if self.hold_s:
            time.sleep(self.hold_s)
        self.spans.append((t0, time.time()))
        return self.rows, 3


class Stack:
    """The real QFN driver over the fake engine, the real Service and a fake reader, over HTTP (a mixin: the
    two cases below differ only in how long an encode takes)."""

    HOLD_S = 0.0                       # an encode that takes a moment (the overlap case)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.state = Path(self.tmp.name) / "state.jsonl"
        script = Path(self.tmp.name) / "fake_qfn.py"
        script.write_text(FAKE.replace("@STATE@", str(self.state)), encoding="utf-8")
        real = QE.subprocess.Popen
        with mock.patch.object(QE.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.eng = _qfn_engine_class()("saguaro-qfn", ["--batch", "4"])
        tok = ByteTokenizer()
        self.eng.tokenizer = tok
        self.spans = []                                       # the encoder's own (start, end) per encode
        self.reader = Reader(self.tmp.name, self.spans, self.HOLD_S)
        self.svc = Service(self.eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=self.reader)
        self.addCleanup(lambda: getattr(self.svc.embeddings, "path", None)
                        and Path(self.svc.embeddings.path).unlink(missing_ok=True))
        self.svc.fifo.set_capacity(4)                         # the --batch 4 engine: room beside one decoding slot
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.eng.unload()

    def post(self, body):
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=90).read()

    def picture_body(self):
        return {"max_tokens": 8, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "what is this?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}]}

    def events(self):
        out = {}
        try:
            for ln in self.state.read_text().splitlines():
                e = json.loads(ln)
                out.setdefault(e["ev"], e["t"])
        except OSError:
            pass
        return out

    def wait_event(self, name, timeout=30.0):
        end = time.time() + timeout
        while time.time() < end and name not in self.events():
            time.sleep(0.05)
        return name in self.events()

    def start_text(self):
        th = threading.Thread(target=self.post,
                              args=({"max_tokens": 64, "messages": [{"role": "user", "content": "a long story"}]},),
                              daemon=True)
        th.start()
        self.assertTrue(self.wait_event("text_first"), "the text reply never started decoding")
        return th


class PictureBesideAnswer(Stack, unittest.TestCase):
    def test_a_picture_encodes_and_reaches_the_engine_beside_a_running_answer(self):
        text = self.start_text()
        t_send = time.time()
        pic = threading.Thread(target=self.post, args=(self.picture_body(),), daemon=True)
        pic.start()
        pic.join(90)
        text.join(90)
        self.assertFalse(pic.is_alive() or text.is_alive(), "a request never finished")
        ev = self.events()
        self.assertIn("bgeni", ev)
        self.assertIn("text_done", ev)
        self.assertIn("pic_done", ev)
        # the picture's BGEN reached the engine while the text reply was still streaming - not after it ended
        self.assertLess(ev["bgeni"], ev["text_done"],
                        f"the picture's BGEN arrived after the text reply ended: {ev}")
        # ... and it did not merely arrive early by luck: it went out within the reply's first seconds
        self.assertLess(ev["bgeni"] - t_send, 2.0, f"the picture waited {ev['bgeni'] - t_send:.1f} s: {ev}")
        # the encode itself ran beside the reply too
        self.assertTrue(self.spans, "the picture was never encoded")
        self.assertLess(self.spans[0][0], ev["text_done"], f"the encode ran after the text reply ended: {ev}")


class OneEncodeAtATime(Stack, unittest.TestCase):
    """The one-encode-at-a-time rule stands: two pictures beside the same running answer encode one after the
    other (the encoder reads one ENC at a time), never at once."""

    HOLD_S = 0.4

    def test_two_pictures_never_encode_at_once(self):
        text = self.start_text()
        pics = [threading.Thread(target=self.post, args=(self.picture_body(),), daemon=True) for _ in range(2)]
        for p in pics:
            p.start()
        for p in pics:
            p.join(90)
        text.join(90)
        self.assertFalse(any(p.is_alive() for p in pics) or text.is_alive(), "a request never finished")
        self.assertEqual(len(self.spans), 2, self.spans)
        (s1, e1), (s2, e2) = sorted(self.spans)
        self.assertGreaterEqual(s2, e1 - 0.05, f"two encodes ran at once: {self.spans}")


if __name__ == "__main__":
    unittest.main()