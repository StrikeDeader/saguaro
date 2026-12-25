"""PLAN-qfn-park-budget, the server's side: the engine's VRAM lines carry how many conversations are parked and what
they may hold right now (the shared pool less the live K/V), /metrics' context shows both, and the engine's notes
about a released conversation or an appended session file become plain lines.  W2 (PLAN-w2-ram-alert): the engine's
own RAM share (INFO park_pinned_mib / park_credit_mib) folds into the engine's facts and reaches /metrics, where the
page's pressure line reads it.  Fake engines only.

    python -m unittest serve.test_park_budget -v
"""
from __future__ import annotations

import queue
import unittest

from serve import gpu_map
from serve import qfn_engine as QE
from serve.server import _VlenLines
from serve.test_context_panel import CTX, KBT, FakeEngine, service, vram_line


def park_line(dev=0, parked=0, parked_n=0, park_budget=0, parked_tok=None):
    return vram_line(dev=dev, kv_ram_room=100 * KBT, parked=parked,
                     parked_tok=parked_tok, parked_n=parked_n, park_budget=park_budget)


class ParkFields(unittest.TestCase):
    def test_parse_and_merge(self):
        r = gpu_map.parse(park_line(parked=3 * KBT, parked_n=2, park_budget=90 * KBT))
        self.assertEqual((r["parked"], r["parked_n"], r["park_budget"]), (3 * KBT, 2, 90 * KBT))
        # the engine's own figures on every card's line: two parts of a split never add them up
        m = gpu_map.merge([gpu_map.parse(park_line(parked=3 * KBT, parked_n=2, park_budget=90 * KBT)),
                           gpu_map.parse(park_line(parked=3 * KBT, parked_n=2, park_budget=90 * KBT))])[0]
        self.assertEqual((m["parked"], m["parked_n"], m["park_budget"]), (3 * KBT, 2, 90 * KBT))

    def test_metrics_context(self):
        rows = [gpu_map.parse(park_line(dev=d, parked=3 * KBT, parked_n=2, park_budget=90 * KBT, parked_tok=3))
                for d in range(4)]
        svc = service(FakeEngine(batch=8, vram=rows))
        ctx = svc._engine_context([])
        self.assertEqual(ctx["parked"], {"bytes": 3 * KBT, "tokens": 3, "conversations": 2, "budget_bytes": 90 * KBT})
        self.assertEqual(ctx["capacity"]["positional"], 8 * CTX)
        svc.metrics()                                    # (the whole page builds with the new fields)

    def test_an_engine_without_the_fields(self):
        # (PLAN-context-panel-idle: no parked_tok= either - an engine that does not report the parked positions
        #  claims none; the bytes over kv_bytes_token is never the claim)
        svc = service(FakeEngine(batch=8, vram=[gpu_map.parse(vram_line(parked=5 * KBT))]))
        self.assertEqual(svc._engine_context([])["parked"], {"bytes": 5 * KBT})
        svc.metrics()

    def test_nothing_parked(self):
        svc = service(FakeEngine(batch=8, vram=[gpu_map.parse(park_line(park_budget=90 * KBT))]))
        self.assertEqual(svc._engine_context([])["parked"], {"bytes": 0, "conversations": 0, "budget_bytes": 90 * KBT})


class ParkRamFacts(unittest.TestCase):
    """W2 (PLAN-w2-ram-alert): the engine's own RAM share reaches the page, so its "RAM is nearly full" line can
    follow the engine's rule instead of the raw reading.  The park tick says the share as INFO (park_pinned_mib,
    and park_credit_mib: what the engine credits right now, 0 at the hard floor or while the swap moves); the
    batch driver's queue folds an INFO after READY into the engine's facts and never into a request; /metrics'
    engine section carries them to memoryPressure() (serve/test_dashboard.py runs the page's rule)."""

    def test_an_info_after_ready_joins_the_engine_facts(self):
        info = {"park_free_mib": 11776}
        q = _VlenLines(queue.Queue(), info)
        q.put("INFO park_pinned_mib=81920 park_credit_mib=0")
        self.assertEqual(info, {"park_free_mib": 11776, "park_pinned_mib": 81920, "park_credit_mib": 0})
        self.assertTrue(q.empty())                          # (a fact, never a request's line)
        q.put("INFO park_credit_mib=81920")                 # (the credit back on: the pair updates in place)
        self.assertEqual(info["park_credit_mib"], 81920)

    def test_metrics_carries_the_share(self):
        fake = FakeEngine(batch=8, vram=[gpu_map.parse(park_line(park_budget=90 * KBT))],
                          info={"kv_bytes_token": KBT, "kv_resident": 0, "park_free_mib": 11776,
                                "park_pinned_mib": 81920, "park_credit_mib": 0})
        eng = service(fake).metrics()["engine"]
        self.assertEqual((eng["park_free_mib"], eng["park_pinned_mib"], eng["park_credit_mib"]),
                         (11776, 81920, 0))                 # (mortar's shape: a stopped credit, a big share)

    def test_an_engine_that_says_nothing_reports_nothing(self):
        eng = service(FakeEngine(batch=8, vram=[gpu_map.parse(park_line(park_budget=90 * KBT))])).metrics()["engine"]
        self.assertNotIn("park_pinned_mib", eng)            # (no share: the page keeps its low-RAM line to itself)


class RamPressureStage(unittest.TestCase):
    """PLAN-bl31 (QEngine survey idea 2): the engine's staged host-RAM pressure response says its stage as an
    INFO line (INFO ram_pressure_stage=N, from its 1 Hz monitor, on change only - the monitor thread and the
    stages themselves are the engine's, tested there); the batch driver's queue folds an INFO after READY into
    the engine's facts and never into a request, /metrics' engine section carries the stage, and
    /metrics/prometheus exports it as the saguaro_ram_pressure_stage gauge.  Fake engines only."""

    def test_an_info_after_ready_joins_the_engine_facts(self):
        info = {"park_free_mib": 11776}
        q = _VlenLines(queue.Queue(), info)
        q.put("INFO ram_pressure_stage=2")
        self.assertEqual(info, {"park_free_mib": 11776, "ram_pressure_stage": 2})
        self.assertTrue(q.empty())                          # (a fact, never a request's line)
        q.put("INFO ram_pressure_stage=0")                  # (the calm's recovery updates it in place)
        self.assertEqual(info["ram_pressure_stage"], 0)

    def test_metrics_carries_the_stage(self):
        fake = FakeEngine(batch=8, vram=[gpu_map.parse(park_line(park_budget=90 * KBT))],
                          info={"kv_bytes_token": KBT, "kv_resident": 0, "ram_pressure_stage": 4})
        eng = service(fake).metrics()["engine"]
        self.assertEqual(eng["ram_pressure_stage"], 4)       # (the top stage: the lent RAM-tier slots are back)

    def test_prometheus_carries_the_gauge(self):
        fake = FakeEngine(batch=8, vram=[gpu_map.parse(park_line(park_budget=90 * KBT))],
                          info={"kv_bytes_token": KBT, "kv_resident": 0, "ram_pressure_stage": 3})
        text = service(fake).prometheus()
        self.assertIn("# TYPE saguaro_ram_pressure_stage gauge", text)
        self.assertIn("saguaro_ram_pressure_stage 3", text)

    def test_an_engine_that_says_nothing_reports_nothing(self):
        fake = FakeEngine(batch=8, vram=[gpu_map.parse(park_line(park_budget=90 * KBT))])
        eng = service(fake).metrics()["engine"]
        self.assertNotIn("ram_pressure_stage", eng)          # (an older build, or SAGUARO_RAM_PRESSURE=0)
        self.assertNotIn("saguaro_ram_pressure_stage", service(fake).prometheus())


class Notes(unittest.TestCase):
    def text(self, **f):
        return QE.session_event_text({k: str(v) for k, v in f.items()}, {"files": 3})

    def test_released(self):
        base = dict(sess_event="dropped", sess_tokens=319032, sess_bytes=5242514720, sess_ms=0)
        self.assertEqual(self.text(**base, sess_why="pressure"),
                         "released a 319,032-token conversation parked in RAM (5.24 GB): the host is short of RAM")
        self.assertIn("the live conversations need its room", self.text(**base, sess_why="budget"))
        self.assertIn("idle past the limit", self.text(**base, sess_why="idle"))
        self.assertIn("NOT on disk yet", self.text(**base, sess_why="unsaved"))

    def test_appended(self):
        t = self.text(sess_event="wrote", sess_tokens=149134, sess_bytes=350_000_000, sess_ms=900, sess_why="appended")
        self.assertEqual(t, "saved a 149,134-token conversation to disk: 350 MB appended to its file (0.9 s)")
        whole = self.text(sess_event="wrote", sess_tokens=149134, sess_bytes=2400 << 20, sess_ms=2700, sess_why="background")
        self.assertIn("in the background", whole)

    def test_too_many_files(self):
        f = dict(sess_event="deleted", sess_tokens="12000", sess_bytes="400000000", sess_ms="0", sess_why="count")
        t = QE.session_event_text(f, {"max_files": 64, "max_bytes": 68_700_000_000})
        self.assertIn("at most 64 conversations", t)
        self.assertNotIn("68.7", t)                          # (the size was not the limit it hit)

    def test_turn_saved(self):
        t = self.text(sess_event="turn_saved", sess_tokens=149134, sess_bytes=310_000_000, sess_ms=420, sess_why="slot4")
        self.assertEqual(t, "saved a 149,134-token conversation after its turn (slot4): 310 MB appended (0.4 s, in the background)")
        self.assertIn("saved whole", self.text(sess_event="turn_skipped", sess_tokens=5, sess_bytes=0, sess_ms=0, sess_why="main"))

    def test_turn_saves_reach_metrics(self):
        eng = QE.StrataEngine.__new__(QE.StrataEngine)
        for place, n in (("main", 1000), ("slot4", 149134), ("main", 1200)):
            self.assertTrue(eng._session_note(f"INFO sess_event=turn_saved sess_tokens={n} sess_bytes=5 sess_ms=7 sess_why={place}"))
        self.assertEqual({k: v["tokens"] for k, v in eng.turn_saves.items()}, {"main": 1200, "slot4": 149134})
        fake = FakeEngine(batch=8, vram=[gpu_map.parse(park_line())])
        self.assertNotIn("turn_saves", service(fake)._engine_context([]))      # an engine that reports none
        fake.turn_saves = eng.turn_saves
        svc = service(fake)
        self.assertEqual(svc._engine_context([])["turn_saves"]["slot4"]["tokens"], 149134)
        svc.metrics()

    def test_turn_dropped(self):                          # save-tuning: a turn save the policy dropped
        t = self.text(sess_event="turn_dropped", sess_tokens=149134, sess_bytes=0, sess_ms=0, sess_why="went on")
        self.assertEqual(t, "dropped the turn save of a 149,134-token conversation (went on); "
                            "its next save re-bases on the file")
        self.assertIn("budget", self.text(sess_event="turn_dropped", sess_tokens=5, sess_bytes=0, sess_ms=0,
                                          sess_why="budget"))

    def test_ckpt_use(self):                              # save-tuning: the checkpoint kind a restore used
        base = dict(sess_event="ckpt_use", sess_tokens=120000, sess_bytes=0, sess_ms=0)
        self.assertEqual(self.text(**base, sess_why="disk_live"), "restore used the whole conversation from disk")
        self.assertEqual(self.text(**base, sess_why="disk_ckpt"), "restore used a checkpoint read back from disk")
        self.assertEqual(self.text(**base, sess_why="slot_grid"), "restore used the checkpoint a slot keeps")
        self.assertEqual(self.text(**base, sess_why="rewind"), "restore used its own reply rewritten")
        self.assertEqual(self.text(**base, sess_why="something_else"), "restore used something_else")

    def test_unknown_event(self):
        self.assertIsNone(self.text(sess_event="something_new", sess_tokens=1, sess_bytes=1, sess_ms=1, sess_why="x"))


if __name__ == "__main__":
    unittest.main()
