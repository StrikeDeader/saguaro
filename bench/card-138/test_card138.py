#!/usr/bin/env python3
"""bench/card-138/test_card138.py - the card batch's GRADING and PROTOCOL DECISIONS, CPU only: no server,
no card, no GPU, nothing run.  Run: python3 bench/card-138/test_card138.py -v  (or unittest discover with
this folder the top level).

The plan (PLAN-card-runner-fixes.md) asks for unit tests for the two things the 12-13 runs proved wrong:

  * the GRADING (table.py): the verdict rule over ALL FOUR figures - the decode, the 8K/32K reads and the
    resumed TTFT (gap 3: a port that wins reads by >= 3 % beyond the noise band with decode flat is
    KEEP-WIN - Dense F32 on the P40, +7 % reads and decode flat, read neutral under the decode-only rule;
    one that loses ANY of them beyond the band is the DROP candidate) - plus the FAIL-LOAD word (gap 2) and
    the keep/drop lines that carry both;
  * the PROTOCOL DECISIONS (run_batch.py): the per-host production-off steps the batch now RUNS (gap 1) -
    the nvidia-smi compute-app parse, the quiet log's age, the production process's choice (the llm-owned
    serve/server.py, the excludes, GPU 0 never touched), the keyed requests' decisions (the key read into a
    variable, never printed), the FAIL-LOAD record and its port mapping, the --python / --exe defaults, and
    the dry run's step-by-step protocol print.

Every temp file stays under the worktree's git-ignored scratch/ (the house _scratch_root rule), and every
I/O the decisions touch is stubbed or pointed at scratch/: no test reaches /tmp, a port, a card or a
process that is not its own.
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "tools" / "card_tests"))

import ports            # noqa: E402
import run_batch as rb  # noqa: E402
import table            # noqa: E402


def _scratch_root():
    """Temp files stay under the worktree's git-ignored scratch/ (the run rules), never the system temp.
    HERE is bench/card-138/, so the repo root is HERE.parents[1]."""
    scratch = HERE.parents[1] / "scratch"
    scratch.mkdir(exist_ok=True)
    return str(scratch)


def _fig(dec_off, dec_on, r8_off, r8_on, r32_off, r32_on, ttft_off=42.0, ttft_on=40.0, identical=True):
    """A port's figures the way port_figure builds them: the off/on arms with the four graded fields."""
    return {"off": {"decode_tps": dec_off, "read8k_tps": r8_off, "read32k_tps": r32_off, "ttft_ms": ttft_off},
            "on": {"decode_tps": dec_on, "read8k_tps": r8_on, "read32k_tps": r32_on, "ttft_ms": ttft_on,
                   "chats_total_tps": 120.0},
            "identical": identical,
            "decode_delta": table.delta_pct(dec_off, dec_on),
            "first_diff": None}


class ScratchDir(unittest.TestCase):
    """A temp folder under scratch/, removed after the test."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="card138-test-", dir=_scratch_root()))
        self.addCleanup(shutil.rmtree, self.dir, True)


# ------------------------------------------------------------------------------------------------ the grading
class GradingTest(unittest.TestCase):
    """The plan's gap 3: the grade reads decode AND the 8K/32K reads AND the resumed TTFT."""

    def setUp(self):
        self.port = ports.by_name("p40-dense-f32")          # exact: True, the plan's KEEP-WIN example
        self.cfg_port = ports.by_name("mtp-q4-minp")        # exact: False
        self.no_switch = ports.by_name("ple-reopen-hang")   # read_at: none

    def test_metric_deltas(self):
        d = table.metric_deltas(_fig(90, 90.2, 900, 963, 800, 856))
        self.assertAlmostEqual(d["decode"], 0.2222, places=3)
        self.assertAlmostEqual(d["read8k"], 7.0, places=6)
        self.assertAlmostEqual(d["read32k"], 7.0, places=6)
        self.assertAlmostEqual(d["ttft"], -4.7619, places=3)

    def test_metric_deltas_unmeasured(self):
        d = table.metric_deltas(_fig(None, None, None, None, None, None, ttft_off=None, ttft_on=None))
        self.assertEqual(d, {"decode": None, "read8k": None, "read32k": None, "ttft": None})

    def test_plan_case_keep_win(self):
        # the plan's own example: Dense F32 on the P40 - +7 % reads, decode flat - was graded neutral
        self.assertEqual(table.verdict(_fig(90, 90.2, 900, 963, 800, 856), self.port), "KEEP-WIN")

    def test_decode_win_still_keep(self):
        self.assertEqual(table.verdict(_fig(90, 95, 900, 905, 800, 810), self.port), "KEEP")

    def test_neutral_inside_the_band(self):
        self.assertEqual(table.verdict(_fig(90, 90, 900, 905, 800, 810), self.port), "KEEP-NEUTRAL")

    def test_loss_on_any_figure_is_the_drop_candidate(self):
        self.assertEqual(table.verdict(_fig(90, 85, 900, 905, 800, 810), self.port), "KEEP-SLOWER")   # decode
        self.assertEqual(table.verdict(_fig(90, 90, 900, 850, 800, 810), self.port), "KEEP-SLOWER")   # 8K read
        self.assertEqual(table.verdict(_fig(90, 90, 900, 905, 800, 740), self.port), "KEEP-SLOWER")   # 32K read
        self.assertEqual(table.verdict(_fig(90, 90, 900, 905, 800, 810, ttft_on=45.0), self.port),
                         "KEEP-SLOWER")                                                             # TTFT up

    def test_loss_beats_win(self):
        # a read win with a 32K loss beyond the band: the DROP candidate stands (the plan: loses ANY)
        self.assertEqual(table.verdict(_fig(90, 90, 900, 963, 800, 750), self.port), "KEEP-SLOWER")

    def test_win_threshold_is_max_of_3_and_the_band(self):
        self.assertEqual(table.verdict(_fig(90, 90, 900, 922.5, 800, 810), self.port), "KEEP-NEUTRAL")  # +2.5 % < 3
        self.assertEqual(table.verdict(_fig(90, 90, 900, 927, 800, 810), self.port, band=5.0),
                         "KEEP-NEUTRAL")                                                                # +3 % inside band 5
        self.assertEqual(table.verdict(_fig(90, 90, 900, 954, 800, 810), self.port, band=5.0),
                         "KEEP-WIN")                                                                   # +6 % > max(3, 5)

    def test_reads_only_pass_still_grades(self):
        # the two-pass --arms workflow measures the reads without the decode: None grades nothing, the win stands
        self.assertEqual(table.verdict(_fig(None, None, 900, 963, 800, 856), self.port), "KEEP-WIN")

    def test_nothing_measured(self):
        self.assertEqual(table.verdict(_fig(None, None, None, None, None, None, ttft_off=None,
                                            ttft_on=None), self.port), "NOT-MEASURED")
        self.assertEqual(table.verdict(None, self.port), "NOT-MEASURED")

    def test_exactness_words_unchanged(self):
        self.assertEqual(table.verdict(_fig(90, 90, 900, 963, 800, 856, identical=False), self.port),
                         "DROP-DIFFERS")
        self.assertEqual(table.verdict(_fig(90, 95, 900, 963, 800, 856), self.cfg_port), "NEEDS-KL")

    def test_fail_load_beats_everything(self):
        self.assertEqual(table.verdict(_fig(90, 95, 900, 963, 800, 856), self.port, 2.0, "boom"), "FAIL-LOAD")
        self.assertEqual(table.verdict(None, self.port, 2.0, "boom"), "FAIL-LOAD")

    def test_lost_metrics_names(self):
        lost = dict(table.lost_metrics(_fig(90, 85, 900, 850, 800, 810, ttft_on=45.0), 2.0))
        self.assertAlmostEqual(lost["decode"], -5.5556, places=3)
        self.assertAlmostEqual(lost["read8k"], -5.5556, places=3)
        self.assertAlmostEqual(lost["ttft"], 7.1429, places=3)
        self.assertNotIn("read32k", lost)                       # +1.25 % is inside the band

    def test_keep_drop_lines(self):
        line = table.keep_drop_line(self.port, "p40", _fig(90, 90.2, 900, 963, 800, 856))
        self.assertIn("KEEP-WIN", line)
        self.assertIn("+7.0%", line)
        line = table.keep_drop_line(self.port, "p40", _fig(90, 85, 900, 905, 800, 810))
        self.assertIn("DROP candidate", line)
        self.assertIn("decode", line)
        line = table.keep_drop_line(self.port, "p40", None, 2.0, False, "RuntimeError: the load failed")
        self.assertIn("FAIL-LOAD", line)
        self.assertIn("went on with the next load", line)
        line = table.keep_drop_line(self.port, "p40", _fig(90, 95, 900, 905, 800, 810))
        self.assertIn("KEEP and flip the default", line)

    def test_row_and_render_carry_fail_load(self):
        row = table.row(self.port, "p40", None, 2.0, "", "RuntimeError: refused to start")
        self.assertIn("FAIL-LOAD", row)
        self.assertIn("RuntimeError: refused to start", row)
        out = table.render("p40", [(self.port, None, "")], 2.0,
                           fails={self.port["name"]: "RuntimeError: refused to start"})
        self.assertIn("FAIL-LOAD", out)
        self.assertIn("## keep / drop", out)

    def test_demo_shows_the_plan_case(self):
        rows = ports.in_scope("p40")
        self.assertIn("p40-dense-f32", [p["name"] for p in rows])
        fig = table._demoFig(90.0, 90.2, reads=(900.0, 963.0, 800.0, 856.0))
        self.assertEqual(table.verdict(fig, self.port), "KEEP-WIN")


# ------------------------------------------------------------------------------------------------ the protocol decisions
class ProtocolDecisionTest(unittest.TestCase):
    """The pure decisions the per-host protocol runs on (gap 1)."""

    def test_compute_apps_rows(self):
        rows = rb.compute_apps_rows("1234, saguaro-qfn, 12345 MiB\n5678, other, 10 MiB\nbad,row\n"
                                    "9, saguaro-qfn,\n\n")
        self.assertEqual(rows, [(1234, "saguaro-qfn", "12345 MiB"), (5678, "other", "10 MiB"),
                                (9, "saguaro-qfn", "")])
        self.assertEqual(rb.compute_apps_rows(""), [])

    def test_prod_engine_rows(self):
        rows = [(1, "saguaro-qfn", "x"), (2, "python", "y"), (3, "saguaro-qfn-x", "z")]
        self.assertEqual([r[0] for r in rb.prod_engine_rows(rows)], [1, 3])

    def test_log_quiet_s(self):
        now = time.mktime(time.strptime("2026-12-13 08:37:00", "%Y-%m-%d %H:%M:%S"))
        log = ("2026-12-13 08:31:22 [saguaro] done: 512 tokens\n"
               "2026-12-13 08:32:00 saguaro serve: prompt 8192\n"
               "2026-12-13 08:33:00 RAM pressure line\n")            # housekeeping is not use
        self.assertEqual(rb.log_quiet_s(log, now), 300.0)
        self.assertIsNone(rb.log_quiet_s("nothing here", now))
        self.assertIsNone(rb.log_quiet_s("", now))
        self.assertIsNone(rb.log_quiet_s(None, now))
        self.assertEqual(rb.log_quiet_s("2026-12-13 08:36:30 [saguaro] done: x", now), 30.0)

    def test_prod_server_pids(self):
        cfg = "saguaro-qwen4-35b-a3b-ud-q4_k_xl"
        entries = [
            (100, f"/usr/bin/python /opt/llm/saguaro/serve/server.py --config /opt/llm/saguaro/{cfg}.json "
                  f"--port 8080", 1000),                                     # production: the target
            (101, "/usr/bin/python -m serve.server --config scratch/card-138-p40/loads/b/config.json "
                  "--port 8091", 1000),                                      # the batch's own: not this shape
            (102, f"/usr/bin/python /opt/llm/saguaro-beta/serve/server.py --config /opt/llm/saguaro-beta/"
                  f"{cfg}.json", 1000),                                      # the beta install: excluded by name
            (103, f"/usr/bin/python /opt/llm/saguaro/serve/server.py --config /opt/llm/saguaro/{cfg}.json",
             0),                                                             # not llm-owned: never
            (104, f"/usr/bin/python /opt/llm/saguaro/serve/server.py --config /opt/llm/saguaro/{cfg}.json "
                  f"--port 8091", 1000),                                     # the batch's port: excluded
        ]
        pids = rb.prod_server_pids(entries, cfg, 1000,
                                   exclude=["scratch/card-138-p40", "--port 8091", "saguaro-beta"])
        self.assertEqual(pids, [100])
        self.assertEqual(rb.prod_server_pids(entries, cfg, 1000, exclude=[]), [100, 102, 104])

    def test_models_loaded(self):
        self.assertTrue(rb.models_loaded({"data": [{"id": "m", "status": {"value": "loaded"}}]}))
        self.assertFalse(rb.models_loaded({"data": [{"id": "m", "status": {"value": "unloaded"}}]}))
        self.assertFalse(rb.models_loaded({"data": []}))
        self.assertFalse(rb.models_loaded({}))
        self.assertTrue(rb.models_loaded({"data": [{"id": "m", "status": {"value": "unloaded"}},
                                                   {"id": "alias", "status": {"value": "loaded"}}]}))

    def test_protocol_steps_mangonel(self):
        args = type("A", (), {"no_claim": False, "no_clocks": False})()
        pre, post = rb.protocol_steps("mangonel", args)
        text = "\n".join(pre + post)
        self.assertIn("/tmp/mangonel.hold", text)
        self.assertIn("/api/models/unload/", text)
        self.assertIn("wait until no saguaro-qfn", text)
        self.assertIn("before EVERY load", text)
        self.assertIn("llm-gpu-clocks lock", text)
        self.assertIn("restore", text)
        self.assertIn("ONE keyed request", text)
        self.assertIn("unclaim", text)

    def test_protocol_steps_mortar(self):
        args = type("A", (), {"no_claim": False, "no_clocks": False})()
        pre, post = rb.protocol_steps("mortar", args)
        text = "\n".join(pre + post)
        self.assertIn("ONLY if a model is loaded", text)
        self.assertIn("/models/unload", text)
        self.assertIn("before EVERY load", text)
        self.assertIn("nothing owed", text)

    def test_protocol_steps_p40(self):
        args = type("A", (), {"no_claim": True, "no_clocks": True})()
        pre, post = rb.protocol_steps("p40", args)
        text = "\n".join(pre + post)
        self.assertIn("llm-owned serve/server.py", text)
        self.assertIn("no request for 5 min", text)
        self.assertIn("SIGTERM", text)
        self.assertIn("NEVER", text)
        self.assertIn("GPU 0", text)
        self.assertIn("before EVERY load", text)
        self.assertEqual([s for s in pre if s.startswith("claim:")], [])     # --no-claim: no claim step
        self.assertEqual([s for s in post if s.startswith("unclaim")], [])

    def test_dry_run_shows_each_protocol_step(self):
        for host, needle in (("mangonel", "production off: touch /tmp/mangonel.hold"),
                             ("mortar", "ONLY if a model is loaded"),
                             ("p40", "SIGTERM")):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = rb.main(["--host", host, "--dry-run"])
            self.assertEqual(rc, 0, host)
            out = buf.getvalue()
            self.assertIn(needle, out, host)
            self.assertIn("before EVERY load", out, host)
            self.assertIn("the table and the keep/drop lines printed", out, host)


# ------------------------------------------------------------------------------------------------ the protocol I/O, stubbed
class ProtocolIOTest(ScratchDir):
    """The steps' decisions with their I/O stubbed or pointed at scratch/: no /tmp, no port, no card."""

    def test_read_key(self):
        f = self.dir / "key"
        f.write_text("secret-key\n", encoding="utf-8")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(rb.read_key(str(f)), "secret-key")
        self.assertEqual(buf.getvalue(), "")                       # the key is never printed
        self.assertEqual(rb.read_key(""), "")
        with self.assertRaises(SystemExit):
            rb.read_key(str(self.dir / "missing"))

    def test_pick_python(self):
        self.assertEqual(rb.pick_python(self.dir, "/usr/bin/python3"), ("/usr/bin/python3", ""))
        venv = self.dir / ".venv" / "bin"
        venv.mkdir(parents=True)
        (venv / "python").write_text("", encoding="utf-8")
        path, note = rb.pick_python(self.dir)
        self.assertEqual(path, str(self.dir / ".venv" / "bin" / "python"))
        self.assertEqual(note, "")
        path, note = rb.pick_python(self.dir / "nowhere")
        self.assertEqual(path, sys.executable)
        self.assertIn("jinja2", note)

    def test_owed_needs_no_exe(self):
        cfg = self.dir / "cfg.json"
        cfg.write_text("{}", encoding="utf-8")
        args = type("A", (), {"config": str(cfg), "exe": None})()
        self.assertEqual(rb.owed(args), [])                        # the plan: --exe defaults to the config's
        args = type("A", (), {"config": None, "exe": None})()
        self.assertTrue(any("--config" in o for o in rb.owed(args)))

    def test_mangonel_unload_refusal_says_the_key(self):
        prod = {"key": ""}
        with mock.patch.object(rb, "http_request", return_value=(401, "no key")) as hr:
            with self.assertRaises(SystemExit) as cm:
                rb.mangonel_unload(prod, print)
        self.assertIn("--api-key-file", str(cm.exception))
        hr.assert_called_once()
        self.assertEqual(hr.call_args.kwargs.get("key", ""), "")
        with mock.patch.object(rb, "http_request", return_value=(200, "ok")):
            rb.mangonel_unload({"key": "k"}, print)                # 2xx: done

    def test_mangonel_off_then_restore(self):
        hold = self.dir / "mangonel.hold"
        calls = []
        with mock.patch.object(rb, "MANGONEL_HOLD", str(hold)), \
             mock.patch.object(rb, "compute_apps", return_value=[]), \
             mock.patch.object(rb, "http_request",
                               side_effect=lambda method, url, **kw: calls.append((method, url)) or (200, "{}")):
            prod = {"host": "mangonel", "hold": False, "off_started": False, "key": "k"}
            rb.prod_off_mangonel(prod, type("A", (), {"port": 8091})(), print)
            self.assertTrue(prod["hold"])
            self.assertTrue(hold.exists())
            self.assertEqual(calls, [("POST", rb.MANGONEL_UNLOAD)])
            rb.prod_restore("mangonel", prod, type("A", (), {"port": 8091})(), print)
            self.assertFalse(hold.exists())                        # the hold is out
            self.assertEqual(calls[-1], ("GET", rb.MANGONEL_RELOAD))   # ...and the one keyed request went

    def test_restore_never_raises_and_skips_when_never_off(self):
        calls = []
        with mock.patch.object(rb, "http_request", side_effect=lambda *a, **kw: calls.append(a) or (0, "x")):
            rb.prod_restore("mangonel", {"off_started": False}, None, print)
            self.assertEqual(calls, [])                            # never off: nothing to restore
            rb.prod_restore("mortar", {"off_started": True}, None, print)
            self.assertEqual(calls, [])                            # mortar owes no restore
            rb.prod_restore("p40", {"off_started": True}, None, print)
            self.assertEqual(calls, [])

    def test_mortar_has_model_decisions(self):
        prod = {"key": "k"}
        loaded = json.dumps({"data": [{"id": "m", "status": {"value": "loaded"}}]})
        with mock.patch.object(rb, "http_request", return_value=(200, loaded)):
            self.assertTrue(rb.mortar_has_model(prod, print))
        with mock.patch.object(rb, "http_request", return_value=(401, "no")):
            with self.assertRaises(SystemExit):
                rb.mortar_has_model(prod, print)
        buf = io.StringIO()
        with mock.patch.object(rb, "http_request", return_value=(0, "refused")):
            with contextlib.redirect_stdout(buf):
                self.assertFalse(rb.mortar_has_model(prod, print))
        self.assertIn("NOTE", buf.getvalue())

    def test_http_request_connection_refused_is_status_0(self):
        status, reason = rb.http_request("GET", "http://127.0.0.1:1/nothing", timeout=2)
        self.assertEqual(status, 0)
        self.assertTrue(reason)


# ------------------------------------------------------------------------------------------------ the FAIL-LOAD records
class FailLoadTest(ScratchDir):
    """The plan's gap 2: one failed load marks its ports FAIL-LOAD and the batch goes on."""

    def test_failed_record(self):
        ld = ports.Load("baseline", "baseline", {"SAGUARO_X": "0"}, ports=["p1", "p2"])
        rec = rb.failed_record(type("A", (), {"port": 8091})(), ld, self.dir / "missing",
                               RuntimeError("the load failed; see logs"))
        self.assertTrue(rec["failed"])
        self.assertIn("RuntimeError: the load failed", rec["error"])
        self.assertEqual(rec["load_ports"], ["p1", "p2"])
        self.assertIsNone(rec["config"])                           # the config copy never got written
        self.assertTrue(rec["serve_log"].endswith("serve.log"))
        self.assertTrue(rec["engine_log"].endswith("engine.log"))

    def test_fail_by_port_first_wins(self):
        loads = [{"load": "baseline", "failed": True, "error": "first", "load_ports": ["a", "b"]},
                 {"load": "on/a", "failed": True, "error": "second", "load_ports": ["a"]},
                 {"load": "on/b", "failed": False, "load_ports": ["b"]}]
        self.assertEqual(rb.fail_by_port(loads), {"a": "first", "b": "first"})
        self.assertEqual(rb.fail_by_port([{"load": "x", "failed": False, "load_ports": ["a"]}]), {})


# ------------------------------------------------------------------------------------------------ the figures
class PortFigureTest(unittest.TestCase):
    """port_figure carries the deltas the verdict grades (gap 3), not the decode's alone."""

    def test_deltas(self):
        base = {"decode512": {"decode_tps": 90.0}, "read8k": {"read_tps": 900.0},
                "read32k": {"read_tps": 800.0}, "resumed": {"ttft_ms": 42.0}}
        on = {"decode512": {"decode_tps": 90.2}, "read8k": {"read_tps": 963.0},
              "read32k": {"read_tps": 856.0}, "resumed": {"ttft_ms": 40.0},
              "chats2-total": {"total_tps": 120.0}}
        fig = rb.port_figure(base, on, ports.by_name("p40-dense-f32"))
        self.assertAlmostEqual(fig["read8k_delta"], 7.0, places=6)
        self.assertAlmostEqual(fig["read32k_delta"], 7.0, places=6)
        self.assertAlmostEqual(fig["ttft_delta"], -4.7619, places=3)
        self.assertIsNotNone(fig["decode_delta"])
        self.assertIsNone(rb.port_figure(None, on, ports.by_name("p40-dense-f32")))
        self.assertIsNone(rb.port_figure(base, None, ports.by_name("p40-dense-f32")))


if __name__ == "__main__":
    unittest.main(verbosity=2)