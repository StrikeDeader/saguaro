"""serve/test_mem_ledger.py - PLAN-migration P2 item 5: the engine's Ledger per owner per device at /metrics and in
the load line.

The engine reports its Ledger over one INFO mem= line - a line every driver already parses into engine.info (the
batch driver's ready loop and pump included, so serve/qfn_engine.py needs no change) - and serve/mem_ledger.py
parses it into /metrics' "mem" section, the saguaro_mem_bytes{device,owner} gauges and the one load print (the
owner x device MiB table).

    python -m unittest serve.test_mem_ledger -v

No GPU, no real engine: the parse and the table are units; the driver side runs over the test_dashboard
QfnStatsToMonitor pattern (the real QFN driver's _pump over fixture lines, a Service over a SimpleNamespace), and
the load line over a fake engine behind the real QfnEngine (the test_qfn_batch_stats pattern)."""
from __future__ import annotations

import contextlib
import io
import json
import queue
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import mem_ledger  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, Service  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# The report a ledger-carrying engine prints at load: weights and kv on CUDA0, the blas workspace on CUDA0, weights
# on CUDA1, a pinned host row - the shapes the ledger's fixed owner tags and the engine's devices take.
REPORT = ("weights@0:6678575104,kv@0:665719603,blas_ws@0:536870912,"
          "weights@1:6678575104,kv@host0:1073741824")
MEM_INFO = "INFO mem=" + REPORT


class ParseReport(unittest.TestCase):
    def test_the_report_parses(self):
        self.assertEqual(mem_ledger.parse_report(REPORT),
                         {"0": {"weights": 6678575104, "kv": 665719603, "blas_ws": 536870912},
                          "1": {"weights": 6678575104},
                          "host0": {"kv": 1073741824}})

    def test_the_order_the_engine_reported_is_kept(self):
        # (the ledger's table() walks its slots and owners in a fixed order; the table and the metrics follow it)
        table = mem_ledger.parse_report("kv@1:1,weights@1:2,kv@0:3")
        self.assertEqual(list(table), ["1", "0"])
        self.assertEqual(list(table["1"]), ["kv", "weights"])

    def test_a_malformed_row_is_skipped_not_fatal(self):
        # (an engine's line must not break /metrics or a load: every broken shape drops its own row, the rest stand)
        got = mem_ledger.parse_report("weights,weights@,weights@0:,weights@0:x,weights@0:-5,weights@0:5.5,"
                                      "@0:7,weights@0:7,x@0:7,weights@0:0")
        self.assertEqual(got, {"0": {"weights": 0, "x": 7}})   # (the last weights row stands: a repeat keeps the last)

    def test_a_label_unsafe_word_is_skipped(self):
        # (a quote, a brace, a backslash or a space in an engine line could not be told from the format's own
        #  separators, and must never reach a metric label or the table's columns)
        for bad in ('we"irds@0:5', 'weights@0"}:5', "weights@0\\:5", "wei ghts@0:5", "weights@0 :5",
                    'weights@0:5"x', "weights@0{a}:5", "weights@0:5}"):
            self.assertIsNone(mem_ledger.parse_report(bad), bad)

    def test_a_repeated_row_keeps_the_last(self):
        # (a later report corrects an earlier one - the whole table rides one line, so this is one line's own repeat)
        self.assertEqual(mem_ledger.parse_report("weights@0:5,weights@0:7"), {"0": {"weights": 7}})

    def test_no_report_is_none(self):
        for value in (None, "", "   ", 0, 7, "weights", ",", ",,,", "weights@0:x"):
            self.assertIsNone(mem_ledger.parse_report(value), repr(value))

    def test_an_all_digits_value_is_no_report(self):
        # (an INFO value that is all digits arrives as an INT from the drivers' parser - "INFO mem=0" - and is no
        #  report: the shape the parse must not mistake for one)
        self.assertIsNone(mem_ledger.parse_report(0))


class LoadTable(unittest.TestCase):
    def test_the_table_is_owner_by_device_in_mib(self):
        table = mem_ledger.parse_report("weights@0:104857600,kv@0:52428800,weights@1:20971520")
        self.assertEqual(mem_ledger.load_table_lines(table),
                         ["  owner              0         1",
                          "  weights        100.0      20.0",
                          "  kv              50.0         -",
                          "  total          150.0      20.0"])

    def test_a_device_holding_nothing_of_an_owner_is_a_dash(self):
        table = mem_ledger.parse_report("weights@0:104857600,pinned_staging@host0:1048576")
        lines = mem_ledger.load_table_lines(table)
        self.assertEqual(lines[1].split(), ["weights", "100.0", "-"])
        self.assertEqual(lines[2].split(), ["pinned_staging", "-", "1.0"])

    def test_no_table_is_no_lines(self):
        self.assertEqual(mem_ledger.load_table_lines(None), [])
        self.assertEqual(mem_ledger.load_table_lines({}), [])


class CopyTotals(unittest.TestCase):
    """copies-figures-141 step 1: several copies' ledgers summed into the totals, each copy kept by itself."""

    def test_prom_rows_without_a_copy_is_the_old_series(self):
        self.assertEqual(mem_ledger.prom_rows({"0": {"weights": 5}}),
                         [('saguaro_mem_bytes{device="0",owner="weights"}', 5)])

    def test_prom_rows_with_a_copy_carries_a_copy_label(self):
        self.assertEqual(mem_ledger.prom_rows({"0": {"weights": 5}}, copy=1),
                         [('saguaro_mem_bytes{copy="1",device="0",owner="weights"}', 5)])

    def test_sum_tables_adds_per_device_per_owner_in_first_seen_order(self):
        got = mem_ledger.sum_tables([{"0": {"weights": 5, "kv": 1}}, {"0": {"weights": 7}, "1": {"kv": 2}}, None, {}])
        self.assertEqual(got, {"0": {"weights": 12, "kv": 1}, "1": {"kv": 2}})
        self.assertEqual(list(got), ["0", "1"])

    def test_format_report_round_trips_a_table(self):
        table = {"0": {"weights": 12, "kv": 1}, "1": {"kv": 2}}
        self.assertEqual(mem_ledger.format_report(table), "weights@0:12,kv@0:1,kv@1:2")
        self.assertEqual(mem_ledger.parse_report(mem_ledger.format_report(table)), table)
        self.assertEqual(mem_ledger.format_report(None), "")


class SayLoadTable(unittest.TestCase):
    class Engine:
        def __init__(self, info):
            self.info = info

    def test_the_table_prints_once(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            mem_ledger.say_load_table(self.Engine({"mem": "weights@0:104857600"}))
        self.assertEqual(out.getvalue().splitlines(),
                         ["[saguaro] memory at load (MiB), the engine's ledger by owner and device:",
                          "[saguaro]   owner              0",
                          "[saguaro]   weights        100.0",
                          "[saguaro]   total          100.0"])

    def test_an_engine_that_says_nothing_prints_nothing(self):
        for info in ({}, {"engine_kind": "qfn"}, {"mem": ""}, {"mem": "weights@0:x"}):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                mem_ledger.say_load_table(self.Engine(info))
            self.assertEqual(out.getvalue(), "", repr(info))

    def test_a_broken_engine_never_ends_a_load(self):
        # (the info is read off the engine with getattr; a raise on the way out is swallowed - a print is never
        #  worth a start)
        class Broken:
            @property
            def info(self):
                raise RuntimeError("no facts here")

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            mem_ledger.say_load_table(Broken())
        self.assertEqual(out.getvalue(), "")


class MetricsSection(unittest.TestCase):
    """The Service side: a QFN engine's facts (the test_dashboard pattern - the real driver's _pump over fixture
    lines, a Service over a SimpleNamespace) at /metrics and /metrics/prometheus."""

    class FakeProc:
        def __init__(self, lines):
            self.stdout = iter(lines)

        def kill(self):
            pass

    def driver(self, lines):
        from serve.server import _qfn_engine_class
        eng = _qfn_engine_class().__new__(_qfn_engine_class())   # (the real driver, its real _pump, a fake engine)
        eng.info, eng.vram, eng.vlen_lines = {}, [], None
        eng.lines, eng.slot_q, eng.log = queue.Queue(), [], None
        eng.proc = self.FakeProc(lines)
        eng._pump()
        return eng

    def service(self, info):
        eng = SimpleNamespace(max_context=4096, info=info, vram=[], multi=0, batch=0, proc=None, progress=None,
                              stat=None, stat_history=[], turn_saves=None)
        return Service(eng, ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))

    def test_the_drivers_parse_puts_the_report_in_the_facts(self):
        # (the wire the engine speaks: one INFO line, before or after READY - the pump's generic INFO handling is
        #  what carries it, with no driver change; it never reaches a request's line stream: the queue holds the
        #  pump's end marker and nothing else)
        eng = self.driver(["INFO engine_kind=qfn", MEM_INFO])
        self.assertEqual(eng.info["mem"], REPORT)
        self.assertEqual(list(eng.lines.queue), [None])

    def test_metrics_carries_the_table_and_not_the_raw_line(self):
        eng = self.driver(["INFO engine_kind=qfn", MEM_INFO])
        m = self.service(dict(eng.info)).metrics()
        json.dumps(m)                                    # (the section serialises into /metrics)
        self.assertEqual(m["mem"], {"0": {"weights": 6678575104, "kv": 665719603, "blas_ws": 536870912},
                                    "1": {"weights": 6678575104},
                                    "host0": {"kv": 1073741824}})
        self.assertNotIn("mem", m["engine"])             # (the raw report rides the structured section, never twice)
        self.assertEqual(m["engine"]["engine_kind"], "qfn")   # (the other facts stand)

    def test_metrics_without_a_report_say_nothing(self):
        m = self.service({"engine_kind": "qfn"}).metrics()
        json.dumps(m)
        self.assertIsNone(m["mem"])

    def test_prometheus_carries_the_metric_names(self):
        text = self.service({"mem": REPORT}).prometheus()
        self.assertIn("# HELP saguaro_mem_bytes", text)
        self.assertIn("# TYPE saguaro_mem_bytes gauge", text)
        for sample in ('saguaro_mem_bytes{device="0",owner="weights"} 6678575104',
                       'saguaro_mem_bytes{device="0",owner="kv"} 665719603',
                       'saguaro_mem_bytes{device="0",owner="blas_ws"} 536870912',
                       'saguaro_mem_bytes{device="1",owner="weights"} 6678575104',
                       'saguaro_mem_bytes{device="host0",owner="kv"} 1073741824'):
            self.assertIn(sample, text)

    def test_prometheus_without_a_report_carries_no_mem_metric(self):
        text = self.service({"engine_kind": "qfn"}).prometheus()
        self.assertNotIn("saguaro_mem_bytes", text)

    def test_without_copies_it_shows_and_exports_exactly_as_before(self):
        # (copies-figures-141 point 5: no copies_view / copy_infos on the engine - no "copies" key, no
        #  saguaro_copy_* series, no copy-labelled mem or over-allocation series, the totals as reported)
        info = {"mem": REPORT, "over_allocated": 1, "overallocation_short_host_bytes": 42}
        m = self.service(info).metrics()
        json.dumps(m)
        self.assertNotIn("copies", m)
        self.assertEqual(m["mem"], {"0": {"weights": 6678575104, "kv": 665719603, "blas_ws": 536870912},
                                    "1": {"weights": 6678575104},
                                    "host0": {"kv": 1073741824}})
        text = self.service(info).prometheus()
        self.assertNotIn("saguaro_copy_", text)
        self.assertNotIn('saguaro_mem_bytes{copy=', text)
        self.assertNotIn("saguaro_overallocated{copy=", text)
        self.assertIn('saguaro_mem_bytes{device="0",owner="weights"} 6678575104', text)
        self.assertIn("saguaro_overallocated 1\n", text)
        self.assertIn('saguaro_overallocation_shortfall_bytes{where="host"} 42', text)


class LoadLine(unittest.TestCase):
    """The one load print, end to end: a fake engine behind the real QfnEngine (the test_qfn_batch_stats pattern)
    says its report at load, and the server prints the table once when the engine is ready."""

    FAKE = r'''import sys, threading, time
quit_ = threading.Event()
def reader():
    for line in sys.stdin:
        if line.strip() == "QUIT":
            quit_.set()
threading.Thread(target=reader, daemon=True).start()
print("%s", flush=True)
print("READY 4096 stop", flush=True)
while not quit_.is_set():
    time.sleep(0.05)
'''

    def start(self, first_line):
        import serve.qfn_engine as QE
        from serve.server import _qfn_engine_class
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script = Path(tmp.name) / "fake_strata.py"
        script.write_text(self.FAKE % first_line, encoding="utf-8")
        real = subprocess.Popen
        out = io.StringIO()
        with mock.patch.object(QE.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            with contextlib.redirect_stdout(out):
                engine = _qfn_engine_class()("strata", [])
        self.addCleanup(engine.close)
        return engine, out.getvalue()

    def test_the_load_prints_the_table_once(self):
        engine, said = self.start(MEM_INFO)
        self.assertEqual(engine.info["mem"], REPORT)     # (the report reached the facts through the ready loop)
        heads = [x for x in said.splitlines() if "memory at load" in x]
        self.assertEqual(heads, ["[saguaro] memory at load (MiB), the engine's ledger by owner and device:"])
        for line in mem_ledger.load_table_lines(mem_ledger.parse_report(REPORT)):
            self.assertIn("[saguaro] " + line, said)
        self.assertIn("6369.2", said)                    # (6678575104 bytes = 6369.2 MiB: the weights' MiB figure)
        self.assertIn("1024.0", said)                    # (the host row, in its own column)

    def test_an_engine_without_a_report_loads_silent(self):
        engine, said = self.start("INFO engine=0.1.50")
        self.assertNotIn("memory at load", said)
        self.assertNotIn("mem", engine.info)

    def test_the_report_never_reaches_a_requests_stream(self):
        engine, _ = self.start(MEM_INFO)
        self.assertTrue(engine.lines.empty())           # (the INFO line was consumed before READY: no request sees it)


class CopiesPrometheus(unittest.TestCase):
    """copies-figures-141 step 1 at the Service: HostCopies' aggregated `info` (the totals) plus its
    per-copy views - saguaro_mem_bytes unlabelled is the sum, copy-labelled is each copy, and the
    over-allocation flag and shortfalls likewise."""

    def service(self, info, view, infos):
        eng = SimpleNamespace(max_context=4096, info=info, vram=[], multi=4, batch=0, proc=None, progress=None,
                              stat=None, stat_history=[], turn_saves=None,
                              copies_view=lambda: view, copy_infos=lambda: infos)
        return Service(eng, ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))

    def test_mem_totals_and_each_copy(self):
        info = {"mem": "weights@0:300,kv@0:80"}     # (the sum HostCopies.info carries: 100+200, 50+30)
        view = [{"copy": 0, "state": "ready", "chats": 0, "waiting": 0, "unread_tokens": 0, "requests": 0, "moved_in": 0, "starts": 1, "mem": {"0": {"weights": 100, "kv": 50}}},
                {"copy": 1, "state": "ready", "chats": 0, "waiting": 0, "unread_tokens": 0, "requests": 0, "moved_in": 0, "starts": 1, "mem": {"0": {"weights": 200, "kv": 30}}}]
        text = self.service(info, view, [dict(info), dict(info)]).prometheus()
        self.assertIn('saguaro_mem_bytes{device="0",owner="weights"} 300', text)
        self.assertIn('saguaro_mem_bytes{device="0",owner="kv"} 80', text)
        self.assertIn('saguaro_mem_bytes{copy="0",device="0",owner="weights"} 100', text)
        self.assertIn('saguaro_mem_bytes{copy="1",device="0",owner="weights"} 200', text)
        self.assertIn('saguaro_mem_bytes{copy="1",device="0",owner="kv"} 30', text)

    def test_over_allocated_any_copy_with_each_copy_labelled(self):
        info = {"over_allocated": 1, "overallocation_short_host_bytes": 150}   # (the sum: 100 + 50)
        view = [{"copy": k, "state": "ready", "chats": 0, "waiting": 0, "unread_tokens": 0, "requests": 0, "moved_in": 0, "starts": 1, "mem": None} for k in (0, 1)]
        infos = [{"over_allocated": 1, "overallocation_short_host_bytes": 100}, {"overallocation_short_host_bytes": 50}]
        text = self.service(info, view, infos).prometheus()
        self.assertIn("saguaro_overallocated 1\n", text)
        self.assertIn('saguaro_overallocated{copy="0"} 1', text)
        self.assertIn('saguaro_overallocated{copy="1"} 0', text)
        self.assertIn('saguaro_overallocation_shortfall_bytes{where="host"} 150', text)
        self.assertIn('saguaro_overallocation_shortfall_bytes{copy="0",where="host"} 100', text)
        self.assertIn('saguaro_overallocation_shortfall_bytes{copy="1",where="host"} 50', text)

    def test_prometheus_carries_waiting_per_copy(self):
        # (copies-figures-141 step 2: waiting was /health and /metrics only; Prometheus now carries it per copy)
        view = [{"copy": k, "state": "ready", "chats": 0, "waiting": w, "unread_tokens": 0, "requests": 0,
                 "moved_in": 0, "starts": 1, "mem": None} for k, w in ((0, 2), (1, 0))]
        text = self.service({}, view, [{}, {}]).prometheus()
        self.assertIn("# TYPE saguaro_copy_waiting gauge", text)
        self.assertIn('saguaro_copy_waiting{copy="0"} 2', text)
        self.assertIn('saguaro_copy_waiting{copy="1"} 0', text)

    def test_one_copy_exports_no_copy_labelled_series(self):
        info = {"mem": "weights@0:100", "over_allocated": 1, "overallocation_short_host_bytes": 10}
        text = self.service(info, [{"copy": 0, "state": "ready", "chats": 0, "waiting": 0, "unread_tokens": 0, "requests": 0, "moved_in": 0, "starts": 1, "mem": {"0": {"weights": 100}}}],
                            [{"mem": "weights@0:100", "over_allocated": 1,
                              "overallocation_short_host_bytes": 10}]).prometheus()
        for labelled in ('saguaro_mem_bytes{copy=', 'saguaro_overallocated{copy=',
                         'saguaro_overallocation_shortfall_bytes{copy='):
            self.assertNotIn(labelled, text)
        self.assertIn('saguaro_mem_bytes{device="0",owner="weights"} 100', text)


if __name__ == "__main__":
    unittest.main()