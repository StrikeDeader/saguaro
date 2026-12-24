"""serve/test_qfn_read_beats.py - Qwen4: the live prompt-read rate while a read runs.  A chunk is 4096 tokens on a split (seconds of work):
the engine reports the read between its chunks with RHB beats (`RHB rid=0 stage=read done= new= reused= pass=i/n
ms= stage_ms=0 pos0= chunk= slot=`, QFN's heartbeat format) and BRP lines on the slot's own lines, so the Monitor's
row, /metrics' live.prefill_tok_s and the server's "reading the prompt" log line carry a rate during the read -
not 0 / nothing until the first chunk ends.

The real QFN driver + the real Service, against a fake engine speaking the compiled engine's lines (BGEN admission,
BPLACE / BQ, RHB, BRP, BRA, BT / BDONE)."""
import contextlib
import io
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
from tools import engine_lines  # noqa: E402

FAKE = r'''import sys, threading, queue, time, random
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1])
CH, CHUNK_S, LAYERS = 2048, 1.6, 40
lines = queue.Queue()
def reader():
    for l in sys.stdin:
        l = l.strip()
        if l == "STOP" or l.startswith(("BSTOP", "BYIELD")):
            continue
        lines.put(l)
    lines.put("QUIT")
threading.Thread(target=reader, daemon=True).start()
print(f"INFO batch_slots={slots} slot_cache=1 layer_pause=1 slot_admit=1", flush=True)
print("INFO context=262144 kv=int8 kv_resident=0 kv_bytes_token=15360 mtp=0 turbo=0 engine=0.1.49.2", flush=True)
print("READY 262144 stop pause keepread", flush=True)
busy = set()          # the engine's own view of its occupied slots (PLAN-p5-conv-identity: the engine places)
while True:
    line = lines.get()
    if line == "QUIT":
        break
    f = line.split()
    if not f or f[0] not in ("BGEN", "BGENI"):
        continue
    ids = [int(x) for x in f[-1].split(",")]
    # the engine places (PLAN-p5-conv-identity item 5, D-003): BPLACE goes out before the read and BQ 1 is the
    # control line's only normal answer - the read then runs on the slot's own lines (PLAN-takeover-dead-code
    # item 2: the control-line PP/RDONE read and the BADM hand-off are gone)
    free = [b for b in range(slots) if b not in busy]
    s = free[0] if free else 0
    busy.add(s)
    print(f"INFO ctx_source=none ctx_reused=0 ctx_prompt={len(ids)}", flush=True)
    print("RESUME 0", flush=True)
    print(f"BPLACE {s} new none", flush=True)
    print(f"BQ {s} 1", flush=True)
    fresh, got, t0 = len(ids), 0, time.time()
    while got < fresh:
        T = min(CH, fresh - got)
        for i in range(1, 7):                       # beats inside the chunk: its layers passed so far
            time.sleep(CHUNK_S / 7)
            ms = (time.time() - t0) * 1000
            print(f"RHB rid=0 stage=read done={got} new={fresh} reused=0 pass={i * LAYERS // 7}/{LAYERS} ms={ms:.0f} "
                  f"stage_ms=0 pos0={got} chunk={T} slot={s}", flush=True)
        time.sleep(CHUNK_S / 7)
        got += T
        ms = (time.time() - t0) * 1000
        print(f"BRP {s} {got} {fresh} {ms:.0f} {got / max(ms, 1e-3) * 1000:.1f} new_read={got} read_ms={ms:.1f}", flush=True)
    ms = (time.time() - t0) * 1000
    print(f"BRA {s} 1 prompt={len(ids)} reused=0 read_ms={ms:.1f} wait_ms=0.0", flush=True)
    print(f"BT {s} 11", flush=True)
    print(f"BDONE {s} 1 stop 1.0", flush=True)
    busy.discard(s)
'''


class Qwen4LiveReadRate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_q36.py"
        script.write_text(FAKE, encoding="utf-8")
        real = QE.subprocess.Popen
        with mock.patch.object(QE.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.eng = _qfn_engine_class()("saguaro-qfn", ["--batch", "4"])
        tok = ByteTokenizer()
        self.eng.tokenizer = tok
        self.svc = Service(self.eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.fifo.set_capacity(4)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.eng.unload()
        self.tmp.cleanup()

    def test_rate_shows_inside_the_first_chunk_and_in_the_log_line(self):
        body = json.dumps({"max_tokens": 1, "temperature": 0,
                           "messages": [{"role": "user", "content": "abcdefgh" * 520}]}).encode()   # ~4.2K tokens: 3 chunks
        out = io.StringIO()
        reply = {}

        def post():
            req = urllib.request.Request(self.base + "/v1/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"})
            reply["r"] = urllib.request.urlopen(req, timeout=60).read()

        with contextlib.redirect_stdout(out):
            th = threading.Thread(target=post)
            th.start()
            seen = []
            t0 = time.monotonic()
            while time.monotonic() - t0 < 1.5:          # inside the first chunk (1.6 s): no PP line yet
                time.sleep(0.1)
            m = json.loads(urllib.request.urlopen(self.base + "/metrics", timeout=10).read())
            live = m["live"]
            rows = [c for c in live.get("chats", []) if c.get("state") == "reading"]
            seen.append((live.get("prefill_tok_s"), [c.get("prefill_tok_s") for c in rows]))
            th.join(60)
        self.assertIn("r", reply)
        rate, row_rates = seen[0]
        self.assertTrue(rate and rate > 0, seen)           # the engine-total live figure inside chunk 1
        self.assertTrue(row_rates and row_rates[0] and row_rates[0] > 0, seen)   # and the chat's own row
        lines = [ln for ln in out.getvalue().splitlines() if "reading the prompt:" in ln]
        self.assertTrue(lines, out.getvalue()[-2000:])
        self.assertTrue(any(" tok/s, " in ln for ln in lines), lines)   # the log line carries the rate

    def test_the_engine_speaks_it(self):
        """(was a pin over generate.cpp's batch RHB format string; P1 item 7: it runs the engine's own printer.)

        The batch slot's read-heartbeat statement, host-compiled and run (CPU only, no engine build): the line
        the fake engine above speaks - RHB rid=0 stage= done= new= reused= pass= ms= stage_ms= pos0= chunk=
        slot= - with the engine's own format and argument list, the read's staging time (stage_ms=) beside its
        read clock (ms=) and the unit in flight's position and length (pos0=, chunk=)."""
        if engine_lines.compiler() is None:
            self.skipTest("a host C++ compiler is needed")
        src = (ROOT / "engines/qfn/src/program/generate.cpp").read_text(encoding="utf-8")
        b0 = src.index('"RHB rid=0 stage=%s done=%lld')
        batch = engine_lines.between(src, "strata::platform::protocol_printf(",
                                     "adm_stage_ms(j), (long long) pos0, (long long) chunk, b);",
                                     src.rfind("strata::platform::protocol_printf(", 0, b0))
        fixture = r'''
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <saguaro_qfn/platform/protocol_out.hpp>   // (the engine's own writer: before protocol_init() it writes fd 1, the captured stdout)
using Clock = std::chrono::steady_clock;
struct FakeProg { long long done() const { return 1234; } };
struct FakeJob { FakeProg prog; long long resume = 100; double read_ms = 900.0; };
static double adm_stage_ms(const FakeJob&) { return 12.0; }
int main() {
    FakeJob j;
    const bool staged = true;
    const int64_t n = 2048, pos0 = 0;
    const long long pass_i = 3, pass_n = 7, chunk = 256;
    const int b = 2;
    const auto t_read = Clock::now();
    const auto now = Clock::now();
BATCH
    return 0;
}
'''.replace("BATCH", batch)
        run = engine_lines.run_fixture(fixture, includes=(ROOT / "engines" / "qfn" / "include",))
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.strip(),
                         "RHB rid=0 stage=stage done=1234 new=1948 reused=100 pass=3/7 ms=900 stage_ms=12 "
                         "pos0=0 chunk=256 slot=2", run.stdout)


if __name__ == "__main__":
    unittest.main()
