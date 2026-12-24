"""serve/test_vision_scale_server.py - P3 item 10 (the server half of MEM-13): pictures scaled to the tower's
maximum input, the planned loan from the stored peak, and the overrun - logged, counted, absorbed (VOVER), the peak
raised, the >2x case flagged without a raise, and the encode never stopped.  No GPU, no engine process.

    cd serve && python -m unittest -q test_vision_scale_server
"""
# @rule MEM-13   (the whole file is MEM-13's server half: the sizing, the loan, the overrun, the >2x flag)
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import vision_scale as VS                          # noqa: E402
from serve.server import (ByteTokenizer, MockEngine, Service, Vision,  # noqa: E402
                          scale_elastic_vision, vision_cache_key, vision_loan_args, vision_loan_mib,
                          vision_max_cap, vision_overrun, vision_raise_peak)
from serve.frontend import ChatTemplate as FT                 # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CTX = 4096


def png(w: int, h: int, color=(10, 20, 30)) -> bytes:
    from PIL import Image
    b = io.BytesIO()
    Image.new("RGB", (w, h), color).save(b, format="PNG")
    return b.getvalue()


class ScalingBound(unittest.TestCase):
    """The one helper every family's preprocessor shares scales a picture DOWN to the tower maximum, never up."""

    def test_a_picture_over_the_maximum_is_scaled_down_inside_it(self):
        budget = 1000 * 1000
        out, w, h = VS.scale_to_tower(png(4000, 3000), budget)
        self.assertLessEqual(w * h, budget)                   # the bound holds
        self.assertLess(w * h, 4000 * 3000)                   # ... and it really scaled
        self.assertAlmostEqual(w / h, 4000 / 3000, delta=0.05)   # aspect kept

    def test_a_picture_inside_the_maximum_passes_through_untouched(self):
        data = png(100, 100)
        out, w, h = VS.scale_to_tower(data, 1000 * 1000)
        self.assertEqual(out, data)                           # the original bytes, not re-encoded
        self.assertEqual((w, h), (100, 100))

    def test_no_budget_means_no_scaling(self):
        data = png(2000, 2000)
        out, _w, _h = VS.scale_to_tower(data, None)
        self.assertEqual(out, data)

    def test_grid_snap_keeps_the_sides_on_the_patch_grid(self):
        out, w, h = VS.scale_to_tower(png(4000, 3000), 1000 * 1000, grid=28)
        self.assertEqual(w % 28, 0)
        self.assertEqual(h % 28, 0)
        self.assertLessEqual(w * h, 1000 * 1000)

    def test_tower_max_pixels_reads_the_config(self):
        self.assertEqual(VS.tower_max_pixels(explicit=123), 123)          # the explicit budget wins
        self.assertEqual(VS.tower_max_pixels(max_tokens=1024), 1024 * 28 * 28)   # the token cap on the grid
        self.assertIsNone(VS.tower_max_pixels())                           # neither: the tower sizes it itself

    def test_scaled_size_never_enlarges(self):
        self.assertEqual(VS.scaled_size(100, 100, 1000 * 1000), (100, 100))
        w, h = VS.scaled_size(4000, 3000, 1000 * 1000)
        self.assertLessEqual(w * h, 1000 * 1000)

    def test_a_grid_larger_than_the_budget_keeps_the_budget(self):
        """N5: an absurdly small budget where one grid cell alone is over it - no snapped size fits, so the bound
        wins over the snap (the walk used to end at grid x grid, past the budget)."""
        w, h = VS.scaled_size(1000, 1000, 100, grid=28)      # 28*28 = 784 > 100: no snapped size fits
        self.assertLessEqual(w * h, 100)


class VisionScalesToTower(unittest.TestCase):
    """The Qwen4/QFN tower's encoder (serve/server.py Vision) scales every picture to the tower maximum before the
    encode, so the encoder never sees more input than the stored peak was measured at."""

    def _vision(self, cfg):
        return Vision(dict(cfg), start=False)

    def test_max_pixels_comes_from_the_config(self):
        v = self._vision({"exe": "x", "mmproj": "m", "max_tokens": 1024})
        self.assertEqual(v.max_pixels, 1024 * 28 * 28)
        v2 = self._vision({"exe": "x", "mmproj": "m", "max_pixels": 777})
        self.assertEqual(v2.max_pixels, 777)
        v3 = self._vision({"exe": "x", "mmproj": "m"})
        self.assertIsNone(v3.max_pixels)                       # nothing to bound: the tower sizes it

    def test_encode_scales_a_picture_over_the_maximum(self):
        captured = {}

        class CapStdin:
            def write(self, s):
                if s.startswith("ENC "):
                    captured["img"] = Path(s.split()[1])

            def flush(self):
                pass

        class CapStdout:
            def readline(self):
                if captured.get("img"):                        # the picture file still exists here (encode unlinks after)
                    captured["bytes"] = captured["img"].read_bytes()
                return "OK 5\n"

        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        v = self._vision({"exe": "x", "mmproj": "m", "max_tokens": 256})   # 256*784 = 200704 px budget
        v.dir = Path(d.name)
        v.proc = type("P", (), {"pid": 1, "stdin": CapStdin(), "stdout": CapStdout()})()
        src = Path(d.name) / "big.png"
        src.write_bytes(png(2000, 2000))                       # 4 Mpx, far over the 200704 px budget
        _out, _tokens = v.encode(str(src))
        from PIL import Image
        w, h = Image.open(io.BytesIO(captured["bytes"])).size
        self.assertLessEqual(w * h, 256 * 28 * 28)             # the encoder got a picture inside the budget
        self.assertLess(w * h, 2000 * 2000)                    # ... scaled, not the original
        self.assertEqual(v.last_picture_wh, (w, h))            # ... and the overrun's picture_wh is what it saw


class ElasticReaderScales(unittest.TestCase):
    """The QFN elastic reader (serve/qfn_engine.py's Vision - its source, not hand-edited): the tower's maximum input
    rides on it at the start (start_qfn's scale_elastic_vision) and Service.prepare scales every picture to it before
    the reader's encode sees it - the one helper - so the reader never runs above the input its stored peak was
    measured at, and last_picture_wh names the picture it got (the overrun's picture_wh)."""

    class Engine(MockEngine):
        """A QFN engine that lends (vision_lend=1), as the elastic setup runs on."""

        def __init__(self, tok):
            super().__init__(tok, "ok", max_context=CTX)
            self.info = {"vision_lend": 1}

        def vision_lend(self, mib, timeout=45.0):
            return {"free_mib": 1700, "cache_mib": 11008}

    def _elastic(self, d):
        from serve import qfn_engine as QE
        mm = Path(d) / "mmproj.gguf"
        mm.write_bytes(b"x" * 10)
        return QE.Vision({"exe": "vision-qfn", "mmproj": str(mm), "model": str(mm), "gpu": True,
                          "max_tokens": 256, "elastic": True}, lazy=True)

    def test_the_tower_maximum_rides_on_the_reader_at_the_start(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        v = self._elastic(d.name)
        scale_elastic_vision(v, {})                           # the reader's own token limit on the 28x28 grid
        self.assertEqual(v.max_pixels, 256 * 28 * 28)
        self.assertIsNone(v.last_picture_wh)
        scale_elastic_vision(v, {"max_pixels": 777})          # the config's explicit budget wins, as everywhere
        self.assertEqual(v.max_pixels, 777)
        v.shutdown()

    def test_prepare_scales_the_picture_before_the_elastic_reader_sees_it(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        v = self._elastic(d.name)
        scale_elastic_vision(v, {})                           # the budget start_qfn gives it: 256*784 = 200704 px
        captured = {}

        class CapStdin:
            def write(self, s):
                if s.startswith("ENC "):
                    captured["img"], captured["out"] = s.split()[1], s.split()[2]

            def flush(self):
                pass

        class CapStdout:
            def readline(self):
                # the reader's own flow: the picture file is on disk while the ENC line is answered, and the
                # embeddings file exists by the time the turn copies it
                captured["bytes"] = (v.dir / captured["img"]).read_bytes()
                (v.dir / captured["out"]).write_bytes(b"rows")
                return "OK 5\n"

        v.proc = type("P", (), {"pid": 1, "stdin": CapStdin(), "stdout": CapStdout(),
                                "poll": lambda self: None, "wait": lambda self, timeout=None: None,
                                "kill": lambda self: None})()
        v.stopped = False                                     # (alive(): the fake process runs, so _vision_up is a no-op)
        tok = ByteTokenizer()
        svc = Service(self.Engine(tok), tok, FT(ROOT / "serve/chat_template.jinja"), vision=v)
        self.addCleanup(lambda: getattr(svc.embeddings, "path", None) and svc.embeddings.path.unlink(missing_ok=True))
        self.addCleanup(v.shutdown)
        src = Path(d.name) / "big.png"
        src.write_bytes(png(2000, 2000))                      # 4 Mpx, far over the 200704 px budget
        msgs = [{"role": "user", "content": [{"type": "text", "text": "what is this?"},
                                             {"type": "image", "source": str(src)}]}]
        svc.prepare(msgs, None, {})                           # the encoder is up and the encode ran
        from PIL import Image
        w, h = Image.open(io.BytesIO(captured["bytes"])).size
        self.assertLessEqual(w * h, 256 * 28 * 28)            # the reader got a picture inside the budget
        self.assertLess(w * h, 2000 * 2000)                   # ... scaled, not the original
        self.assertEqual(v.last_picture_wh, (w, h))           # ... and the overrun's picture_wh is what it saw


class LoanPlan(unittest.TestCase):
    """The planned loan is the peak stored in vision-memory.json at the tower's maximum input, exposed to the engine
    as --vision-loan-mib; an overrun raises that stored peak (only ever up)."""

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)
        self.mm = self.dir / "mmproj.gguf"
        self.mm.write_bytes(b"x" * 4321)
        self.vcfg = {"mmproj": str(self.mm), "max_tokens": 2048}
        self.cache = self.dir / "vision-memory.json"
        self.gpu = 0
        self.key = vision_cache_key(self.vcfg, self.gpu, vision_max_cap(self.vcfg))

    def test_no_measurement_means_no_loan(self):
        self.assertIsNone(vision_loan_mib(self.vcfg, self.cache, self.gpu))
        self.assertEqual(vision_loan_args(self.vcfg, self.cache, self.gpu), [])
        self.assertIsNone(vision_loan_mib(None, self.cache, self.gpu))

    def test_the_stored_peak_at_the_maximum_input_is_the_loan(self):
        self.cache.write_text(json.dumps({self.key: {"bytes": 2048 << 20, "total": 16 << 30}}))
        self.assertEqual(vision_loan_mib(self.vcfg, self.cache, self.gpu), 2048)
        self.assertEqual(vision_loan_args(self.vcfg, self.cache, self.gpu), ["--vision-loan-mib", "2048"])

    def test_a_damaged_file_is_no_loan(self):
        self.cache.write_text("{not json")
        self.assertIsNone(vision_loan_mib(self.vcfg, self.cache, self.gpu))

    def test_raise_peak_stores_the_measured_one_and_never_lowers(self):
        self.cache.write_text(json.dumps({self.key: {"bytes": 1000 << 20, "total": 16 << 30}}))
        self.assertTrue(vision_raise_peak(self.cache, self.key, 1500))
        self.assertEqual(json.loads(self.cache.read_text())[self.key]["bytes"], 1500 << 20)
        vision_raise_peak(self.cache, self.key, 900)           # a smaller measurement never lowers it
        self.assertEqual(json.loads(self.cache.read_text())[self.key]["bytes"], 1500 << 20)

    def test_raise_peak_creates_the_entry_when_there_is_none(self):
        self.assertTrue(vision_raise_peak(self.cache, self.key, 1200))
        entry = json.loads(self.cache.read_text())[self.key]
        self.assertEqual(entry["bytes"], 1200 << 20)
        # the created entry is a VALID measurement (bytes>0 AND total>0, vision_footprint's check), so the next
        # on-demand load plans the raised peak instead of measuring again and overwriting it (MEM-13)
        self.assertIsInstance(entry["total"], int)
        self.assertGreater(entry["total"], 0)

    def test_a_raise_that_found_the_peak_already_higher_reports_the_stored_one(self):
        """N2: the file already at or above is not a raise to the smaller use - the entry's stored peak is what the
        caller's in-memory peak moves to, so it never drifts below the stored one."""
        self.cache.write_text(json.dumps({self.key: {"bytes": 3000 << 20, "total": 16 << 30}}))
        self.assertEqual(vision_raise_peak(self.cache, self.key, 2500), 3000)
        self.assertEqual(json.loads(self.cache.read_text())[self.key]["bytes"], 3000 << 20)   # untouched

    def test_the_loan_is_read_at_the_cap_the_measurement_chosen(self):
        """M1: on the on-demand path the measurement is stored under the cap it CHOSE and vision_plan re-stamps the
        config's max_tokens to it; the loan must be read from that normalized config - the raw config's 4096 default
        names a key never written on a card whose chosen cap is below 4096, and the loan would be missed."""
        import serve.server as SV
        raw = {"exe": "vision-glm", "mmproj": str(self.mm), "gpu": True}   # no max_tokens: the raw cap defaults to 4096
        cfg = {"exe": "saguaro-glm", "gpu": [0], "args": [], "vision": raw}
        with mock.patch.object(SV, "vision_footprint", return_value=(2048, 1800 << 20)):
            vcfg, venv, on_demand, fp, engine_env = SV.vision_plan(cfg, {}, self.cache)
        self.assertTrue(on_demand)
        self.assertEqual(vcfg["max_tokens"], 2048)                     # re-stamped to the cap the measurement chose
        key = vision_cache_key(vcfg, self.gpu, 2048)
        self.cache.write_text(json.dumps({key: {"bytes": 1800 << 20, "total": 8 << 30}}))
        self.assertIsNone(vision_loan_mib(raw, self.cache, self.gpu))  # the raw config: a key never written (M1's bug)
        self.assertEqual(vision_loan_mib(vcfg, self.cache, self.gpu), 1800)   # the normalized config: the stored peak
        self.assertEqual(vision_loan_args(vcfg, self.cache, self.gpu), ["--vision-loan-mib", "1800"])
        self.assertEqual(vision_cache_key(vcfg, self.gpu, vision_max_cap(vcfg)), key)   # the svc's peak key: the same entry


class OverrunLogic(unittest.TestCase):
    """vision_overrun: the measured use past the loan is logged, counted, absorbed (VOVER) and raises the stored
    peak - unless it wants more than ~2x the peak, which is flagged and does NOT raise.  The encode is never stopped."""

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)
        self.mm = self.dir / "mmproj.gguf"
        self.mm.write_bytes(b"x" * 10)
        self.vcfg = {"mmproj": str(self.mm)}
        self.cache = self.dir / "vision-memory.json"
        self.key = vision_cache_key(self.vcfg, 0, vision_max_cap(self.vcfg))
        self.cache.write_text(json.dumps({self.key: {"bytes": 1000 << 20, "total": 16 << 30}}))
        self.sent, self.logs = [], []
        self.vover = lambda line: self.sent.append(line)

    def run_overrun(self, used, loan=1000, wh=(64, 64)):
        return vision_overrun(used, loan, wh, proc="4242", cache_file=self.cache, peak_key=self.key,
                              send_vover=self.vover, log=self.logs.append)

    def test_within_the_loan_is_not_an_overrun(self):
        r = self.run_overrun(500)
        self.assertFalse(r["overrun"])
        self.assertEqual(self.sent, [])
        self.assertEqual(json.loads(self.cache.read_text())[self.key]["bytes"], 1000 << 20)

    def test_no_loan_planned_means_nothing_to_overrun(self):
        r = self.run_overrun(5000, loan=None)
        self.assertFalse(r["overrun"])
        self.assertEqual(self.sent, [])

    def test_an_overrun_raises_the_peak_and_sends_vover(self):
        r = self.run_overrun(1500)                             # 500 MiB past the 1000 MiB loan, under 2x
        self.assertTrue(r["overrun"])
        self.assertEqual(r["excess_mib"], 500)
        self.assertFalse(r["suspect"])
        self.assertTrue(r["peak_raised"])
        self.assertEqual(r["new_peak_mib"], 1500)
        self.assertEqual(self.sent, ["VOVER 500"])             # the excess, absorbed by the engine
        self.assertEqual(json.loads(self.cache.read_text())[self.key]["bytes"], 1500 << 20)
        self.assertTrue(any("loan_overrun" in line for line in self.logs))
        self.assertFalse(any("suspect_bug" in line for line in self.logs))

    def test_more_than_double_is_flagged_without_raising(self):
        r = self.run_overrun(4000)                             # 4x the loan: a probable vision bug
        self.assertTrue(r["overrun"])
        self.assertTrue(r["suspect"])
        self.assertFalse(r["peak_raised"])                     # ... but the peak is NOT raised
        self.assertEqual(r["new_peak_mib"], None)
        self.assertEqual(self.sent, ["VOVER 3000"])            # the excess is still absorbed
        self.assertEqual(json.loads(self.cache.read_text())[self.key]["bytes"], 1000 << 20)
        self.assertTrue(any("suspect_bug" in line for line in self.logs))
        self.assertTrue(any("loan_overrun" in line for line in self.logs))

    def test_exactly_double_is_not_flagged(self):
        r = self.run_overrun(2000)                             # 2x exactly: the bound is "above ~2x"
        self.assertFalse(r["suspect"])
        self.assertTrue(r["peak_raised"])

    def test_a_vover_that_never_lands_never_breaks_the_overrun(self):
        def bad(line):
            raise RuntimeError("the engine is gone")
        r = vision_overrun(1500, 1000, (8, 8), cache_file=self.cache, peak_key=self.key,
                           send_vover=bad, log=self.logs.append)
        self.assertTrue(r["overrun"])
        self.assertTrue(r["peak_raised"])                      # the peak still goes up; the encode carries on


class Reader:
    """The elastic encoder's shape (serve/test_vision_elastic's Reader): alive/restart/unload, an encode that records."""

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
        # the encoder's process (N7): the in-prepare overrun trigger reads its device bytes off the Monitor's card
        # snapshot - a Service without telemetry still reads nothing, so the other tests' trigger stays a no-op
        self.proc = type("Proc", (), {"pid": 4242})()

    def alive(self):
        return self.running

    def restart(self):
        self.log.append(("start",))
        self.running = True

    def unload(self):
        self.log.append(("unload",))
        self.running = False

    def keep_hot(self):
        self.kept += 1

    def encode(self, source):
        self.log.append(("encode",))
        return self.rows, 3


class ServiceOverrun(unittest.TestCase):
    """The Service's overrun check on a lending engine: it sends the VOVER line, counts the overrun, raises the
    stored peak - and never stops the encode that overran."""

    class Engine(MockEngine):
        """A QFN engine that lends (vision_lend=1) and records the VOVER lines it is sent."""

        def __init__(self, tok, log):
            super().__init__(tok, "ok", max_context=CTX)
            self.log = log
            self.info = {"vision_lend": 1}
            self.vover_calls, self.reclaim_calls, self.lend_calls = [], [], []
            self._stopped = False

        def alive(self):
            return not self._stopped

        def vision_lend(self, mib, timeout=45.0):
            self.lend_calls.append(mib)
            return {"free_mib": 1700, "cache_mib": 11008}

        def vision_reclaim(self, timeout=45.0):
            self.reclaim_calls.append(True)
            return {"cache_mib": 12544}

        def vision_overrun(self, mib):
            self.vover_calls.append(mib)

        def _send(self, text):
            self.log.append(("send", text))

    def make(self, loan_mib, peak_mib):
        tok = ByteTokenizer()
        log, d = [], tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        engine, vision = self.Engine(tok, log), Reader(d.name, log)
        svc = Service(engine, tok, FT(ROOT / "serve/chat_template.jinja"), vision=vision)
        self.addCleanup(lambda: getattr(svc.embeddings, "path", None) and svc.embeddings.path.unlink(missing_ok=True))
        # the loan the load planned, and the vision-memory.json entry an overrun raises
        mm = Path(d.name) / "mmproj.gguf"
        mm.write_bytes(b"x" * 10)
        vcfg = {"mmproj": str(mm)}
        cache = Path(d.name) / "vision-memory.json"
        key = vision_cache_key(vcfg, 0, vision_max_cap(vcfg))
        cache.write_text(json.dumps({key: {"bytes": (peak_mib or loan_mib or 0) << 20, "total": 16 << 30}}))
        svc.vision_loan_mib = loan_mib
        svc.vision_peak_mib = peak_mib
        svc.vision_cache_file = cache
        svc.vision_peak_key = key
        return svc, log, engine, cache, key

    def picture(self, svc):
        msgs = [{"role": "user", "content": [{"type": "text", "text": "what is this?"},
                                             {"type": "image", "source": "x.png"}]}]
        return svc.prepare(msgs, None, {})

    def test_an_overrun_during_an_encode_sends_vover_and_never_stops_it(self):
        svc, log, engine, cache, key = self.make(loan_mib=1000, peak_mib=1000)
        self.picture(svc)                                      # the encoder is up and the encode ran
        self.assertIn(("encode",), log)
        self.assertTrue(svc.vision.running)
        # the encoder's measured use passes the loan while the encode is still held
        self.assertTrue(svc._vision_enc.acquire(blocking=False))
        try:
            out = svc._vision_overrun(used_mib=1400, picture_wh=(1024, 768))
        finally:
            svc._vision_enc.release()
        self.assertTrue(out["overrun"])
        self.assertEqual(engine.vover_calls, [400])            # VOVER 400: the excess, absorbed
        self.assertEqual(svc.vision_overrun_counts["total"], 1)
        self.assertEqual(json.loads(cache.read_text())[key]["bytes"], 1400 << 20)   # the peak went up
        # the encode was NOT stopped: the encoder still runs, nothing unloaded, nothing reclaimed
        self.assertTrue(svc.vision.running)
        self.assertNotIn(("unload",), log)
        self.assertEqual(engine.reclaim_calls, [])

    def test_a_suspect_overrun_is_counted_without_raising_the_peak(self):
        svc, log, engine, cache, key = self.make(loan_mib=1000, peak_mib=1000)
        self.picture(svc)
        out = svc._vision_overrun(used_mib=3000, picture_wh=(2048, 2048))   # 3x: a probable vision bug
        self.assertTrue(out["suspect"])
        self.assertEqual(svc.vision_overrun_counts["total"], 1)
        self.assertEqual(svc.vision_overrun_counts["suspect"], 1)
        self.assertEqual(engine.vover_calls, [2000])           # still absorbed
        self.assertEqual(json.loads(cache.read_text())[key]["bytes"], 1000 << 20)   # ... but NOT raised
        self.assertTrue(svc.vision.running)                    # the encode carries on

    def test_a_use_inside_the_loan_counts_nothing(self):
        svc, log, engine, cache, key = self.make(loan_mib=1000, peak_mib=1000)
        self.picture(svc)
        out = svc._vision_overrun(used_mib=800, picture_wh=(100, 100))
        self.assertFalse(out["overrun"])
        self.assertEqual(svc.vision_overrun_counts["total"], 0)
        self.assertEqual(engine.vover_calls, [])
        self.assertEqual(json.loads(cache.read_text())[key]["bytes"], 1000 << 20)

    def test_the_in_memory_peak_moves_to_the_stored_one_and_never_drifts_below_it(self):
        """N2: the stored peak was raised by another writer while this server's loan was planned from the old one;
        the overrun's raise finds the file already above the measured use, and the in-memory peak moves up to the
        stored peak - it does not drift below it to the smaller use."""
        svc, log, engine, cache, key = self.make(loan_mib=1000, peak_mib=1000)
        self.picture(svc)
        cache.write_text(json.dumps({key: {"bytes": 3000 << 20, "total": 16 << 30}}))   # another writer raised it
        out = svc._vision_overrun(used_mib=1800, picture_wh=(10, 10))
        self.assertTrue(out["overrun"])
        self.assertFalse(out["suspect"])
        self.assertTrue(out["peak_raised"])
        self.assertEqual(out["new_peak_mib"], 3000)                        # the stored peak, not the 1800 use
        self.assertEqual(svc.vision_peak_mib, 3000)                        # ... and the in-memory peak follows it
        self.assertEqual(json.loads(cache.read_text())[key]["bytes"], 3000 << 20)       # untouched
        self.assertEqual(engine.vover_calls, [800])                        # the excess over the loan, absorbed

    def test_the_prometheus_counter_follows_the_overruns(self):
        svc, log, engine, cache, key = self.make(loan_mib=1000, peak_mib=1000)
        self.picture(svc)
        svc._vision_overrun(used_mib=1400, picture_wh=(10, 10))
        svc._vision_overrun(used_mib=5000, picture_wh=(10, 10))
        prom = svc.prometheus()
        self.assertIn("saguaro_vision_overrun_total 2", prom)
        self.assertIn("saguaro_vision_suspect_bug_total 1", prom)

    def test_the_in_prepare_trigger_fires_on_the_encoders_measured_use(self):
        """N7: the trigger prepare runs after the pictures encode - not only _vision_overrun driven by hand - fires
        on the encoder's measured use: the reader's process is on the Monitor's card snapshot."""
        svc, log, engine, cache, key = self.make(loan_mib=1000, peak_mib=1000)

        class Tel:
            def snapshot(self):
                return {"now": {"vram": [{"procs": {4242: 1400 << 20}}]}}

        svc.telemetry = Tel()
        self.picture(svc)                                      # the encode ran; the trigger read the encoder's use
        self.assertIn(("encode",), log)
        self.assertEqual(engine.vover_calls, [400])            # VOVER 400: the excess over the 1000 MiB loan
        self.assertEqual(svc.vision_overrun_counts["total"], 1)
        self.assertEqual(json.loads(cache.read_text())[key]["bytes"], 1400 << 20)   # the peak was raised
        self.assertTrue(svc.vision.running)                    # the encode was NOT stopped


class VideoTurnPictureWh(unittest.TestCase):
    """N4: the overrun line names the pictures THIS turn encoded - a video-only turn does not carry the previous
    turn's picture size."""

    def test_a_video_only_turn_resets_the_picture_size(self):
        class Tokenizer(ByteTokenizer):
            SPECIALS = ByteTokenizer.SPECIALS + ["<|video_pad|>"]

        class Vision:
            def __init__(self, directory):
                self.dir = directory
                self.last_picture_wh = (111, 222)             # (the previous turn's picture)

            def encode_video(self, source):
                path = self.dir / "vid.sve"
                path.write_bytes(b"v")
                return path, [2]

        tok = Tokenizer()
        msgs = [{"role": "user", "content": [{"type": "text", "text": "watch"},
                                             {"type": "video", "source": "data:video/mp4;base64,dmlkZW8="}]}]
        with tempfile.TemporaryDirectory() as d:
            v = Vision(Path(d))
            svc = Service(MockEngine(tok, "ok", max_context=8192), tok,
                          FT(ROOT / "serve/chat_template.jinja"), vision=v)
            svc.prepare(msgs, None, {}, 10)
            self.assertIsNone(v.last_picture_wh)              # (the overrun line names (0, 0): no picture this turn)


if __name__ == "__main__":
    unittest.main()