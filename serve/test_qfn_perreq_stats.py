"""PLAN-qfn-per-request-read-stats: the driver reads the engine's PER-REQUEST figures.

Every request is a BGEN into a batch slot: the engine places it (BPLACE), queues its read beside the
decoding slots (BQ 1), and answers on the slot's own lines - BRP progress and BRA's reused= / read_ms= /
wait_ms= for the read, the BT tokens and BDONE's figures for the decode (BATCHING.md's protocol table).
The fake engine below speaks that protocol behind the real StrataEngine: the request's tokens come
through, a restored conversation reads exactly like any other one, and the periodic STAT line carries
the tier layout for the shared server.  (The old GEN path's PP / RDONE - and the driver's parsers for
them - went with that path, PLAN-p3-delete-solo-session + PLAN-takeover-dead-code: no request is a GEN,
so the driver reads none and the per-request figures ride the slot's lines.)"""
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve.qfn_engine import StrataEngine

# BGEN (its one slot, the read beside it): the read's figures on BRA, three tokens on the slot's lines and a BDONE.
FAKE = r'''import queue, sys, threading, time
lines, quit_ = queue.Queue(), threading.Event()
def reader():
    for l in sys.stdin:
        l = l.strip()
        if l == "QUIT":
            quit_.set()
        elif l:
            lines.put(l)
    lines.put(None)
threading.Thread(target=reader, daemon=True).start()
print("INFO engine=0.1.50 batch_slots=1 slot_cache=1", flush=True)
print("INFO engine_kind=qwen experts=74432 vram_slots=4096 vram_gb=15.3 ram_slots=74432 ram_gb=61.0", flush=True)
print("READY 4096 stop", flush=True)
print("STAT tok_s=0.00 ms_tok=0.00 vram_hit=1.0000 ram_fetch=0.000 disk=0.000 vram_used=3800 vram_slots=4096 "
      "ram_used=70632 ram_gb=61.0 vram_gb=15.3 disk_gb=0.0 draft_acc=0 draft_off=0 active=0", flush=True)
while not quit_.is_set():
    try:
        line = lines.get(timeout=0.05)
    except queue.Empty:
        continue
    f = line.split()
    if f[0] in ("BGEN", "BGENI"):
        ids = [int(x) for x in f[-1].split(",")]
        max_new = int(f[1])
        print("BPLACE 0 new none", "BQ 0 1", f"BRA 0 1 prompt={len(ids)} reused=8 read_ms=158.0 wait_ms=1.0",
              sep="\n", flush=True)
        n = min(max_new, 3)
        for i in range(n):
            time.sleep(0.02)
            print(f"BT 0 {500 + i}", flush=True)
        print(f"BDONE 0 {n} stop 60.0", flush=True)
print("bye", flush=True)
'''


def start_engine():
    """A real StrataEngine over the fake script; -> (engine, tmp dir)."""
    import serve.qfn_engine as server
    tmp = tempfile.TemporaryDirectory()
    script = Path(tmp.name) / "fake_perreq.py"
    script.write_text(FAKE, encoding="utf-8")
    real = server.subprocess.Popen
    args = []
    with mock.patch.object(server.subprocess, "Popen",
                           lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
        engine = StrataEngine("strata", args)
    return engine, tmp


# (SoloReadStats - the GEN path's PP / RDONE on the driver's own attributes - went with that path,
#  PLAN-p3-delete-solo-session: every request is a slot's.  The drivers' _pp_new / _rdone parsers went
#  too, PLAN-takeover-dead-code item 2: the driver sends no GEN, so no PP / RDONE ever reaches it.)


class ParityStats(unittest.TestCase):
    """PLAN items 13/14: INFO names the engine's tier layout (engine_kind=qwen, the page's TIER_SETS.qwen) and
    the periodic STAT line carries what that layout reads - ram_fetch and disk=0 (QFN has no SSD tier) for the
    tiles, and the residency (vram_used / vram_slots / ram_used, vram_gb / ram_gb / disk_gb) for the bar."""

    def test_info_names_the_qwen_layout(self):
        engine, tmp = start_engine()
        self.addCleanup(tmp.cleanup)
        self.assertEqual(engine.info.get("engine_kind"), "qwen")     # the page picks TIER_SETS.qwen on this
        self.assertEqual(engine.info.get("experts"), 74432)
        self.assertEqual(engine.info.get("vram_slots"), 4096)
        engine.proc.kill()

    def test_stat_carries_the_tier_fields(self):
        engine, tmp = start_engine()
        self.addCleanup(tmp.cleanup)
        toks = [t for t in engine.generate(list(range(508)), 3, {}, threading.Event()) if t is not None]
        self.assertEqual(toks, [500, 501, 502])                      # the STAT line is no request's line
        st = engine.stat
        self.assertIsNotNone(st)                                     # the pump routed it to the tiers parser
        for k in ("ram_fetch", "disk", "vram_used", "vram_slots", "ram_used", "ram_gb", "vram_gb", "disk_gb"):
            self.assertIn(k, st)
        self.assertEqual(st["disk"], 0.0)                            # no SSD tier: disk stays 0
        self.assertEqual(st["ram_fetch"], 0.0)
        self.assertEqual(st["vram_used"], 3800.0)                    # experts resident in the VRAM caches
        self.assertEqual(st["ram_used"], 70632.0)                    # ... vs the RAM-only ones (74432 - 3800)
        toks = [t for t in engine.generate(list(range(508)), 3, {}, threading.Event()) if t is not None]
        self.assertEqual(toks, [500, 501, 502])                      # the STAT line is no request's line
        engine.proc.kill()


if __name__ == "__main__":
    unittest.main()
