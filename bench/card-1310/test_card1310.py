#!/usr/bin/env python3
"""bench/card-1310/test_card1310.py - the card batch's GRADING and PROTOCOL DECISIONS, CPU only: no server,
no card, no GPU, nothing run.  Run: python3 bench/card-1310/test_card1310.py -v  (or unittest discover with
this folder the top level).

This is the card-138 test module (its 36 checks, which pin the grading and the protocol decisions the
12-13 runs proved wrong) carried over to the 1.3.10 batch, plus the new arm kinds PLAN-card-prep-1310.md
adds:

  * the GRADING (table.py): the verdict rule over ALL FOUR figures - the decode, the 8K/32K reads and the
    resumed TTFT (a port that wins reads by >= 3 % beyond the noise band with decode flat is KEEP-WIN; one
    that loses ANY of them beyond the band is the DROP candidate) - plus the FAIL-LOAD word and the
    keep/drop lines that carry both;
  * the PROTOCOL DECISIONS (run_batch.py): the per-host production-off steps the batch RUNS - the nvidia-smi
    compute-app parse, the quiet log's age, the production process's choice (the llm-owned serve/server.py,
    the excludes, GPU 0 never touched), the keyed requests' decisions (the key read into a variable, never
    printed), the FAIL-LOAD record and its port mapping, the --python / --exe defaults, and the dry run's
    step-by-step protocol print;
  * the 1.3.10 ARM KINDS (Arm1310Test): the cross load kind - a port crossed with a partner switch (the
    baseline / on / pon / cross arms of sfx-skip's and grid-pad's 2x2, q8-onecopy's negative arm, and the
    collapse of two crosses that share one partner-alone server state) - and the four mode verdicts
     (TOOL-ARM / FUNCTIONAL / CONFIG-AB / NOT-RUNNABLE) with their keep/drop lines.  The 1.3.10 table's own
     shape (the nine rows plus the manager's two p40 rows, their modes, the hosts each is owed on) is
     pinned too;
   * the SELECTION decisions (OutOfScopeTest - bug 2): --only/--except leaves a switch outside the
     selection UNSET in every load; a cross partner that is no row's switch keeps its off pin, and a
     partner that IS a row follows that row's own scope;
   * the DECODE REPS and the INTERLEAVE (FoldDecodeTest, InterleaveTest - bug 3): the decode arm's
     repeated answers folded to the median with every sample and the spread riding along, the A B A B
     schedule (every on-load bracketed by its own baseline instance, the cross/ and config/ loads
     following) and the figure pairing (each on-load graded against the baseline beside it);
   * the FRESH-PROMPT decisions (FreshPromptTest, ReusedAssertTest - bug 1): the per-rep nonce at the
     very start of every prompt (unique per rep and per decode run, stable across loads so the exactness
     compare stays valid), the engine log's per-request reused parse, and the '0 reused' assertion (the
     resumed arm's turn 2 the one request allowed a nonzero).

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

import arms             # noqa: E402
import ports            # noqa: E402
import run_batch as rb  # noqa: E402
import table            # noqa: E402


def _scratch_root():
    """Temp files stay under the worktree's git-ignored scratch/ (the run rules), never the system temp.
    HERE is bench/card-1310/, so the repo root is HERE.parents[1]."""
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
        self.dir = Path(tempfile.mkdtemp(prefix="card1310-test-", dir=_scratch_root()))
        self.addCleanup(shutil.rmtree, self.dir, True)


# ------------------------------------------------------------------------------------------------ the grading
class GradingTest(unittest.TestCase):
    """The plan's gap 3: the grade reads decode AND the 8K/32K reads AND the resumed TTFT."""

    def setUp(self):
        # a 1.3.10 row that is a clean exact switch A/B (mode None): the grade rule is the card-138 one and
        # is pinned here over it (the card-138 example was p40-dense-f32, which 1.3.10 does not carry)
        self.port = ports.by_name("cache-root-run")         # exact: True, mode None, read_at engine
        # the p40 rows (sm61-table, sm61-expert-grp) do claim exact=False (the KL gate), but the grading
        # rule is pinned here over a test-only row so the rule's own pins stay independent of the table
        self.cfg_port = {"name": "test-not-exact", "source": "test", "branch": None,
                         "switch": "SAGUARO_TEST", "on": "1", "off": "0", "read_at": "engine",
                         "hosts": (), "exact": False, "companion": {}, "independent": False,
                         "mode": None, "gate": "", "note": ""}
        # ernie-bench is read_at=none but mode=not_runnable (-> NOT-RUNNABLE), so the NO-SWITCH arm is a
        # test-only row too
        self.no_switch = {"name": "test-no-switch", "source": "test", "branch": None,
                          "switch": None, "on": None, "off": None, "read_at": "none",
                          "hosts": (), "exact": None, "companion": {}, "independent": False,
                          "mode": None, "gate": "", "note": ""}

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
        # the read-win/decode-flat case the card-138 rule exists for (Dense F32 on the P40) still grades
        # KEEP-WIN over a 1.3.10 exact row; p40's scope is now the manager's overnight 12-15 decode rows
        rows = ports.in_scope("mortar")
        self.assertIn("grid-pad", [p["name"] for p in rows])
        self.assertEqual([p["name"] for p in ports.in_scope("p40")], ["sm61-table", "sm61-expert-grp"])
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
            (101, "/usr/bin/python -m serve.server --config scratch/card-1310-p40/loads/b/config.json "
                  "--port 8091", 1000),                                      # the batch's own: not this shape
            (102, f"/usr/bin/python /opt/llm/saguaro-beta/serve/server.py --config /opt/llm/saguaro-beta/"
                  f"{cfg}.json", 1000),                                      # the beta install: excluded by name
            (103, f"/usr/bin/python /opt/llm/saguaro/serve/server.py --config /opt/llm/saguaro/{cfg}.json",
             0),                                                             # not llm-owned: never
            (104, f"/usr/bin/python /opt/llm/saguaro/serve/server.py --config /opt/llm/saguaro/{cfg}.json "
                  f"--port 8091", 1000),                                     # the batch's port: excluded
        ]
        pids = rb.prod_server_pids(entries, cfg, 1000,
                                   exclude=["scratch/card-1310-p40", "--port 8091", "saguaro-beta"])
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

    def test_decode_reps_below_one_is_rejected(self):
        # LOW-3: 0 would send ONE answer while the estimate multiplies by 0; negative makes it negative
        for bad in ("0", "-1"):
            with self.assertRaises(SystemExit):
                rb.main(["--host", "mortar", "--decode-reps", bad, "--dry-run"])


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
        fig = rb.port_figure(base, on, ports.by_name("cache-root-run"))
        self.assertAlmostEqual(fig["read8k_delta"], 7.0, places=6)
        self.assertAlmostEqual(fig["read32k_delta"], 7.0, places=6)
        self.assertAlmostEqual(fig["ttft_delta"], -4.7619, places=3)
        self.assertIsNotNone(fig["decode_delta"])
        self.assertIsNone(rb.port_figure(None, on, ports.by_name("cache-root-run")))
        self.assertIsNone(rb.port_figure(base, None, ports.by_name("cache-root-run")))


# ------------------------------------------------------------------------------------------------ the 1.3.10 arm kinds
class Arm1310Test(unittest.TestCase):
    """The new arm kinds the 1.3.10 rows need (the plan: add tests for any new arm kind): the cross load
    kind - a port crossed with a partner switch (q8-onecopy's negative arm, sfx-skip's and grid-pad's 2x2) -
    and the four mode verdicts (tool / functional / config_ab / not_runnable)."""

    def test_cross_port_emits_on_pon_and_cross(self):
        # sfx-skip is crossed with SAGUARO_MTP_DRAFT_PASSES (partner_arm True): the 2x2 cross needs the
        # baseline (0,0), on/sfx-skip (1,0), pon/sfx-skip (0,1) and cross/sfx-skip (1,1)
        rows = ports.in_scope("mortar")
        sched = {ld.name: ld for ld in ports.loads("mortar", rows)}
        self.assertIn("on/sfx-skip", sched)
        self.assertIn("pon/sfx-skip", sched)
        self.assertIn("cross/sfx-skip", sched)
        # the partner's off value is in the baseline AND the on-arm (so the A/B is clean); the pon/ and
        # cross/ arms set the partner on
        self.assertEqual(sched["baseline"].env.get("SAGUARO_MTP_DRAFT_PASSES"), "0")
        self.assertEqual(sched["on/sfx-skip"].env.get("SAGUARO_MTP_DRAFT_PASSES"), "0")
        self.assertEqual(sched["on/sfx-skip"].env.get("SAGUARO_SFX_SKIP"), "1")
        self.assertEqual(sched["pon/sfx-skip"].env.get("SAGUARO_MTP_DRAFT_PASSES"), "1")
        self.assertEqual(sched["pon/sfx-skip"].env.get("SAGUARO_SFX_SKIP"), "0")
        self.assertEqual(sched["cross/sfx-skip"].env.get("SAGUARO_MTP_DRAFT_PASSES"), "1")
        self.assertEqual(sched["cross/sfx-skip"].env.get("SAGUARO_SFX_SKIP"), "1")
        self.assertEqual(sched["cross/sfx-skip"].kind, "cross")

    def test_negative_arm_is_both_on_without_partner_arm(self):
        # q8-onecopy's negative arm: Q8_ONE_COPY=1 WITH DENSE_MMQ=1, and NO partner-alone (pon/) load
        # (partner_arm False) - the cross load IS the negative arm
        rows = ports.in_scope("mortar")
        sched = {ld.name: ld for ld in ports.loads("mortar", rows)}
        self.assertIn("cross/q8-onecopy", sched)
        self.assertNotIn("pon/q8-onecopy", sched)
        self.assertEqual(sched["cross/q8-onecopy"].env.get("SAGUARO_Q8_ONE_COPY"), "1")
        self.assertEqual(sched["cross/q8-onecopy"].env.get("SAGUARO_DENSE_MMQ"), "1")
        self.assertEqual(sched["baseline"].env.get("SAGUARO_DENSE_MMQ"), "0")   # the partner's off, written

    def test_identical_cross_arms_collapse(self):
        # sfx-skip's and grid-pad's partner-alone arm are the SAME server state on mortar (both just
        # MTP_DRAFT_PASSES=1, every other switch off): the planner collapses them into one load carrying
        # both ports, so the batch does not start the same server twice
        rows = ports.in_scope("mortar")
        sched = ports.loads("mortar", rows)
        names = [ld.name for ld in sched]
        self.assertIn("pon/sfx-skip", names)
        self.assertNotIn("pon/grid-pad", names)
        pon = next(ld for ld in sched if ld.name == "pon/sfx-skip")
        self.assertIn("sfx-skip", pon.ports)
        self.assertIn("grid-pad", pon.ports)

    def test_planned_modes_carry_no_standard_load(self):
        # the tool / functional / not_runnable rows carry NO standard load (the manager runs them their own
        # way), but the schedule text still lists them as planned so the schedule says they are owed
        rows = ports.in_scope("mangonel")
        names = [ld.name for ld in ports.loads("mangonel", rows)]
        for planned in ("ckpt-live-reuse", "cache-clear-api"):
            self.assertFalse(any(planned in n for n in names), planned)
        text = ports.schedule_text("mangonel", rows)
        self.assertIn("[planned/tool] ckpt-live-reuse", text)
        self.assertIn("[planned/functional] cache-clear-api", text)

    def test_mode_verdicts(self):
        self.assertEqual(table.verdict(None, ports.by_name("ernie-bench")), "NOT-RUNNABLE")
        self.assertEqual(table.verdict(None, ports.by_name("ckpt-live-reuse")), "TOOL-ARM")
        self.assertEqual(table.verdict(None, ports.by_name("cache-clear-api")), "FUNCTIONAL")
        self.assertEqual(table.verdict(None, ports.by_name("engram-table")), "CONFIG-AB")
        # a FAIL-LOAD beats the mode word (a failed load is recorded as such whatever the row is)
        self.assertEqual(table.verdict(None, ports.by_name("ckpt-live-reuse"), 2.0, "boom"), "FAIL-LOAD")

    def test_mode_keep_drop_lines(self):
        line = table.keep_drop_line(ports.by_name("ernie-bench"), "mangonel", None)
        self.assertIn("NOT RUNNABLE", line)
        line = table.keep_drop_line(ports.by_name("ckpt-live-reuse"), "mangonel", None)
        self.assertIn("TOOL ARM", line)
        self.assertIn("ckpt_reuse_bench.py", line)
        line = table.keep_drop_line(ports.by_name("cache-clear-api"), "mangonel", None)
        self.assertIn("FUNCTIONAL CHECK", line)
        line = table.keep_drop_line(ports.by_name("engram-table"), "mangonel", None)
        self.assertIn("CONFIG A/B", line)

    def test_crossed_port_grades_by_the_standard_rule(self):
        # a crossed port (mode None + a cross field) is NOT a mode verdict: it grades by the standard
        # four-figure rule over its baseline-vs-on arm (the pon/ and cross/ arms' byte-equal compare is the
        # manager's multi-arm gate the row names)
        grid = ports.by_name("grid-pad")
        self.assertIsNone(grid.get("mode"))
        self.assertIn("cross", grid)
        self.assertEqual(table.verdict(_fig(90, 95, 900, 905, 800, 810), grid), "KEEP")
        self.assertEqual(table.verdict(_fig(90, 90, 900, 963, 800, 856), grid), "KEEP-WIN")

    def test_1310_table_shape(self):
        # the table's own shape: the eleven rows (the nine 1.3.10 ports plus the manager's overnight
        # 12-15 P40 decode rows), their modes, and the hosts each is owed on
        names = {p["name"] for p in ports.PORTS}
        self.assertEqual(names, {"q8-onecopy", "sfx-skip", "grid-pad", "cache-root-run", "ckpt-live-reuse",
                                 "ernie-bench", "arena-prefault", "cache-clear-api", "engram-table",
                                 "sm61-table", "sm61-expert-grp"})
        self.assertEqual(ports.by_name("sm61-table")["hosts"], ("p40",))
        self.assertEqual(ports.by_name("sm61-expert-grp")["hosts"], ("p40",))
        self.assertEqual(ports.by_name("sm61-expert-grp")["companion"], {"SAGUARO_SM61_DEFAULTS": "1"})
        self.assertEqual(ports.by_name("q8-onecopy")["hosts"], ("mortar",))
        self.assertEqual(set(ports.by_name("sfx-skip")["hosts"]), {"mangonel", "mortar"})
        self.assertEqual(ports.by_name("arena-prefault")["hosts"], ("mortar",))
        self.assertEqual(ports.by_name("ernie-bench")["hosts"], ())          # not runnable on any host
        self.assertEqual(ports.by_name("ernie-bench")["mode"], "not_runnable")
        self.assertEqual(ports.by_name("ckpt-live-reuse")["mode"], "tool")
        self.assertTrue(ports.by_name("ckpt-live-reuse")["separate_long"])
        self.assertEqual(ports.by_name("cache-clear-api")["mode"], "functional")
        self.assertEqual(ports.by_name("engram-table")["mode"], "config_ab")


# ------------------------------------------------------------------------------------------------ the selection (bug 2)
class OutOfScopeTest(unittest.TestCase):
    """Bug 2: --only/--except - a load must not write the OFF values of rows OUTSIDE the selection; an
    out-of-scope switch stays UNSET (the mortar run wrote GFX12_DEFAULTS=0 into every load for a row
    outside the selection).  A cross partner that is NO row's switch keeps its off pin (the cross's (0,x)
    arm); a partner that IS a row follows that row's own scope."""

    @staticmethod
    def _row(name, switch, cross_switch=None):
        row = {"name": name, "source": "test", "branch": None, "switch": switch, "on": "1", "off": "0",
               "read_at": "engine", "hosts": ("testhost",), "exact": True, "companion": {},
               "independent": False, "mode": None, "gate": "", "note": ""}
        if cross_switch:
            row["cross"] = {"switch": cross_switch, "on": "1", "off": "0", "partner_arm": True,
                            "role": "cross"}
        return row

    def test_partner_that_is_an_out_of_scope_row_stays_unset(self):
        # row-a is crossed with SAGUARO_B, which is row-b's switch; row-b is outside the selection
        a = self._row("row-a", "SAGUARO_A", cross_switch="SAGUARO_B")
        b = self._row("row-b", "SAGUARO_B")
        with mock.patch.object(ports, "PORTS", [a, b]):
            sched = {ld.name: ld for ld in ports.loads("testhost", [a])}
        self.assertEqual(sched["baseline"].env.get("SAGUARO_A"), "0")
        self.assertNotIn("SAGUARO_B", sched["baseline"].env)          # the row's off value: NOT written
        self.assertNotIn("SAGUARO_B", sched["on/row-a"].env)          # ...in the baseline NOR the on-arm
        # the cross arms still set the partner ON - that is the arm's own definition, not an off value
        self.assertEqual(sched["pon/row-a"].env.get("SAGUARO_B"), "1")
        self.assertEqual(sched["cross/row-a"].env.get("SAGUARO_B"), "1")

    def test_partner_that_is_an_in_scope_row_gets_its_own_off(self):
        a = self._row("row-a", "SAGUARO_A", cross_switch="SAGUARO_B")
        b = self._row("row-b", "SAGUARO_B")
        with mock.patch.object(ports, "PORTS", [a, b]):
            sched = {ld.name: ld for ld in ports.loads("testhost", [a, b])}
        self.assertEqual(sched["baseline"].env.get("SAGUARO_A"), "0")
        self.assertEqual(sched["baseline"].env.get("SAGUARO_B"), "0")   # row-b's own off value, in scope

    def test_partner_that_is_no_row_keeps_its_off_pin(self):
        # the real table's shape: sfx-skip's MTP_DRAFT_PASSES and q8-onecopy's DENSE_MMQ are cross
        # partners that are NO row's switch - their off pins stay (they pin the cross's (0,x) arm)
        a = self._row("row-a", "SAGUARO_A", cross_switch="SAGUARO_X")
        with mock.patch.object(ports, "PORTS", [a]):
            sched = {ld.name: ld for ld in ports.loads("testhost", [a])}
        self.assertEqual(sched["baseline"].env.get("SAGUARO_X"), "0")

    def test_the_real_table_only_writes_the_selected_rows_switches(self):
        # --only sfx-skip on mortar: the baseline carries SAGUARO_SFX_SKIP (the row) and SAGUARO_MTP_DRAFT
        # _PASSES (the pin - no row), and NO other row's switch
        rows = ports.in_scope("mortar", only={"sfx-skip"})
        sched = {ld.name: ld for ld in ports.loads("mortar", rows)}
        self.assertEqual(sched["baseline"].env, {"SAGUARO_SFX_SKIP": "0", "SAGUARO_MTP_DRAFT_PASSES": "0"})
        # --except sfx-skip on mortar: sfx-skip's switch is written nowhere
        rows = ports.in_scope("mortar", except_={"sfx-skip"})
        sched = ports.loads("mortar", rows)
        for ld in sched:
            self.assertNotIn("SAGUARO_SFX_SKIP", ld.env)


# ------------------------------------------------------------------------------------------------ the decode reps and the interleave (bug 3)
class FoldDecodeTest(unittest.TestCase):
    """Bug 3: the decode arm answers --decode-reps times per run; the row grades the MEDIAN and the
    record and the table carry the spread (one 512-token answer is +-47 % on an unlocked card)."""

    @staticmethod
    def _rec(tps, sha="abc"):
        return {"arm": "decode512", "wall_s": 20.0, "src": "timings",
                "request": {"decode_tps": tps, "sha": sha, "text": "t"}}

    def test_median_and_spread(self):
        folded = arms.fold_decode([self._rec(90.0), self._rec(80.0), self._rec(100.0)])
        req = folded["request"]
        self.assertEqual(req["decode_tps"], 90.0)            # the median, not the mean (90, not 93.33)
        self.assertEqual(req["decode_samples"], [90.0, 80.0, 100.0])
        self.assertEqual((req["decode_min"], req["decode_max"]), (80.0, 100.0))
        self.assertAlmostEqual(req["decode_spread_pct"], round((100.0 - 80.0) / 90.0 * 100.0, 2), places=2)
        self.assertEqual(req["decode_reps"], 3)
        self.assertEqual(req["sha"], "abc")                  # run 0's answer stays the exactness anchor
        self.assertEqual(folded["wall_s"], 60.0)

    def test_a_sample_that_is_none_does_not_break_the_median(self):
        folded = arms.fold_decode([self._rec(None), self._rec(90.0), self._rec(110.0)])
        self.assertEqual(folded["request"]["decode_tps"], 100.0)
        self.assertEqual(folded["request"]["decode_samples"], [None, 90.0, 110.0])

    def test_no_sample_at_all_keeps_the_first_record(self):
        folded = arms.fold_decode([self._rec(None)])
        self.assertIsNone(folded["request"]["decode_tps"])
        self.assertEqual(folded["request"]["decode_reps"], 1)


class InterleaveTest(unittest.TestCase):
    """Bug 3's --interleave: the baseline and the on-loads alternate A B A B - every on-load bracketed by
    its own baseline instance - and the figures pair each on-load with the baseline beside it."""

    def test_mortar_alternates(self):
        rows = ports.in_scope("mortar")
        sched = ports.loads("mortar", rows, interleave=True)
        names = [ld.name for ld in sched]
        self.assertEqual(names[0], "baseline")
        for i, ld in enumerate(sched):
            if ld.kind == "on":                              # every on-load (on/ and pon/) is bracketed
                self.assertEqual(sched[i - 1].kind, "baseline", ld.name)
        baselines = [ld for ld in sched if ld.kind == "baseline"]
        on = [ld for ld in sched if ld.kind == "on"]
        self.assertEqual(len(baselines), len(on))            # one baseline instance per on-load ...
        self.assertEqual(len({ld.name for ld in baselines}), len(baselines))   # ... distinct server starts
        self.assertEqual(names[-1], "cross/grid-pad")        # the cross/ loads follow, in order
        self.assertEqual([ld.name for ld in sched if ld.kind == "cross"],
                         ["cross/q8-onecopy", "cross/sfx-skip", "cross/grid-pad"])

    def test_plain_schedule_unchanged_and_single_on_untouched(self):
        rows = ports.in_scope("mortar")
        plain = ports.loads("mortar", rows)
        self.assertEqual(sum(1 for ld in plain if ld.kind == "baseline"), 1)
        # one on-load: the schedule is already A B - the interleave leaves it alone
        one = ports.loads("mortar", ports.in_scope("mortar", only={"arena-prefault"}), interleave=True)
        self.assertEqual([ld.name for ld in one], ["baseline", "on/arena-prefault"])

    def test_baseline_for_pairs_the_on_load_with_its_bracket(self):
        rows = ports.in_scope("mortar")
        sched = ports.loads("mortar", rows, interleave=True)
        self.assertEqual(rb.baseline_for(sched, "on/q8-onecopy"), "baseline")
        self.assertEqual(rb.baseline_for(sched, "on/sfx-skip"), "baseline-2")
        self.assertEqual(rb.baseline_for(sched, "pon/sfx-skip"), "baseline-6")
        # a cross/ load's bracket is the first baseline (the interleaved block ends before it)
        self.assertEqual(rb.baseline_for(sched, "cross/q8-onecopy"), "baseline")
        # the plain schedule: every load pairs with the one baseline
        plain = ports.loads("mortar", rows)
        self.assertEqual(rb.baseline_for(plain, "on/sfx-skip"), "baseline")
        self.assertEqual(rb.baseline_for(plain, "cross/grid-pad"), "baseline")

    def test_table_row_carries_the_median_and_spread(self):
        fig = _fig(90.0, 92.0, 900, 905, 800, 810)
        fig["off"]["decode_samples"] = [90.0, 80.0, 100.0]
        row = table.row(ports.by_name("cache-root-run"), "p40", fig, 2.0)
        self.assertIn("decode median of 3", row)
        self.assertIn("80.0-100.0", row)
        # no samples: the cell is the plain off->on (delta)
        row = table.row(ports.by_name("cache-root-run"), "p40", _fig(90.0, 92.0, 900, 905, 800, 810), 2.0)
        self.assertNotIn("median", row)


# ------------------------------------------------------------------------------------------------ the fresh prompts (bug 1)
class FreshPromptTest(unittest.TestCase):
    """Bug 1: with --reps > 1 every rep must send a FRESH prompt - a unique nonce at the very start - so
    rep 2+ never reuses rep 1's saved conversation, and the load asserts '0 reused' from the engine log."""

    PROMPTS = {"read8k": [{"role": "user", "content": "Passage x, about 8192 tokens.\nbody\nSummarize."}],
               "resumed1": [{"role": "user", "content": "turn one"}]}

    def test_nonce_at_the_very_start(self):
        out = arms.rep_prompts(self.PROMPTS, 2)
        self.assertTrue(out["read8k"][0]["content"].startswith(f"{arms.NONCE_PREFIX} rep 2 run 0\n"))
        self.assertTrue(out["read8k"][0]["content"].endswith("Summarize."))
        self.assertEqual(self.PROMPTS["read8k"][0]["content"],
                         "Passage x, about 8192 tokens.\nbody\nSummarize.")     # the input is untouched
        self.assertEqual(out["resumed1"][0]["content"], f"{arms.NONCE_PREFIX} rep 2 run 0\nturn one")

    def test_unique_per_rep_stable_across_loads(self):
        # the nonce is a function of the rep (and the decode arm's run) alone: the same rep of ANOTHER
        # load sends the SAME prompt, so the exactness compare across a port's off and on arms stays
        # valid; a different rep (or a different decode run) is a different prompt
        a = arms.rep_prompts(self.PROMPTS, 1)
        self.assertEqual(a, arms.rep_prompts(self.PROMPTS, 1))
        self.assertNotEqual(a, arms.rep_prompts(self.PROMPTS, 2))
        self.assertNotEqual(arms.rep_prompts(self.PROMPTS, 1, 0), arms.rep_prompts(self.PROMPTS, 1, 1))

    def test_every_prompt_key_carries_the_nonce(self):
        prompts = arms.build_prompts()               # the dry-run shape: no server, nominal slices
        out = arms.rep_prompts(prompts, 0)
        self.assertEqual(set(out), set(prompts))
        for msgs in out.values():
            self.assertTrue(msgs[0]["content"].startswith(arms.NONCE_PREFIX))


class ReusedAssertTest(unittest.TestCase):
    """Bug 1's assertion: the engine's own per-request line, parsed from the rep's slice of the engine
    log, must show 0 reused - the resumed arm's turn 2 (the request that MEASURES the reuse) the one
    exception."""

    def test_reused_counts_parse(self):
        log = ("saguaro serve: prompt 8192 tokens = 0 reused + 8192 read in 9000 ms (910.2 tok/s), "
               "512 generated in 6000 ms (85.3 tok/s)\n"
               "a housekeeping line\n"
               "saguaro serve: prompt 32768 tokens = 32768 reused + 0 of 32768 read in 800 ms (0.0 tok/s)\n"
               "RHB rid=0 stage=read done=5 new=100 reused=95 pass=0/1 ms=10\n")   # not the prompt line
        self.assertEqual(arms.reused_counts(log), [0, 32768])
        self.assertEqual(arms.reused_counts(""), [])
        self.assertEqual(arms.reused_counts(None), [])

    def test_reused_check_verdicts(self):
        self.assertEqual(arms.reused_check(1, [0, 0, 0]), "")
        self.assertEqual(arms.reused_check(1, [0, 512], resumed=True), "")    # the resumed turn 2 measures it
        self.assertNotEqual(arms.reused_check(1, [0, 512]), "")               # no resumed arm: any reuse is the bug
        self.assertNotEqual(arms.reused_check(2, [0, 512, 8192], resumed=True), "")
        why = arms.reused_check(2, [0, 8192])
        self.assertIn("rep 2", why)
        self.assertIn("cache hits", why)

    def test_reused_note_says_when_the_assertion_checked_nothing(self):
        # LOW-1: an empty/unparseable slice makes reused_check pass vacuously - the record must SAY so
        self.assertEqual(arms.reused_check(0, []), "")                        # vacuous, by itself
        note = arms.reused_note(0, [], sent=True)
        self.assertIn("rep 0", note)
        self.assertIn("checked nothing", note)
        self.assertEqual(arms.reused_note(0, [0, 0], sent=True), "")          # lines parsed: nothing to say
        self.assertEqual(arms.reused_note(1, [], sent=False), "")             # a rep that sent nothing


if __name__ == "__main__":
    unittest.main(verbosity=2)