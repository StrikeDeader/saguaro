#!/usr/bin/env python3
"""tools/test_decode_branches.py - tools/qfn/decode_branches.py against synthetic engine logs: the four branches'
stage mapping (gates = ab+z+gate, indexer = q8+kv-idx + q+q-idx + scores+topk + kv-resolve, "kv+idx append" kept
out), the per-window-width blocks and the ms/window fallback, the decode-timing draft share, the park / PP stage_ms
conversation-cache figures (and their stderr/stdout twins counted once), the by-rows and window-cost lines, and a
log with none of it.

    python -m unittest tools.test_decode_branches -v
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tools" / "qfn")]
import decode_branches as db  # noqa: E402

BY_T_BLOCK = "\n".join([
    "GPU stages per window width (ms):",
    "T1 (n=10): GDN[ hc-read0 0.100 qkv gemv 0.200 conv 0.050 ab 0.030 z 0.040 rec 0.100 out-proj 0.060 "
    "router+plan 0.020 head 0.050 ] | QSA[ hc-read0 0.100 qkv gemv 0.200 q8+kv-idx 0.030 k/v+norm-rope 0.040 "
    "kv+idx append 0.020 q+q-idx 0.025 scores+topk 0.035 kv-resolve 0.010 attention 0.080 gate 0.015 out-proj "
    "0.060 router+plan 0.020 ] | total 1.23 ms",
    "T2 (n=5): GDN[ ab 0.030 z 0.040 ] | QSA[ q8+kv-idx 0.030 q+q-idx 0.025 scores+topk 0.035 kv-resolve 0.010 "
    "gate 0.015 ] | total 1.45 ms",
    "T4 (n=3): GDN[ ab 0.030 z 0.040 ] | QSA[ q8+kv-idx 0.030 q+q-idx 0.025 scores+topk 0.035 kv-resolve 0.010 "
    "gate 0.015 ] | total 1.90 ms",
])

DEC_TIMING = ("saguaro decode timing: 100 windows, avg T 1.50, 1.80 tokens/window, 45.67 ms/window = verify 40.00 "
              "(GPU-reach wait 2.00 + per-layer host 36.00 [plan 0.10 actq 0.20 jobs 0.30 CPU 1.00] + stage 34.00) "
              "+ commit/emit 1.00 + draft 4.67; per layer-window: CPU experts 0.50 (0.10 entries), VRAM hits 1.00, "
              "PCIe 0.20; adapt wait 0.00 join 0.00, 0.0 swaps/window")

STAGE_MS_LINE = ("saguaro decode GPU stages (ms/window): GDN layers: hc-read0 0.10 ab 0.03 z 0.04 | QSA layers: "
                 "q8+kv-idx 0.03 scores+topk 0.04 gate 0.02 | total 1.23 ms/window over 18 windows")

PARK_LINE = ("saguaro serve: conversation cache: parked 1024 tokens in 12.3 ms; parked=3 bytes=123 evictions=0 "
             "snapshot_bytes=100 reused_kv_bytes=50; main")
SESS_LINE = "INFO sess_event=parked sess_tokens=1024 sess_bytes=123 sess_ms=12 sess_why=ram"
ELASTIC_LINE = ("saguaro batch: elastic idle: slot 3 idle 60 s (SAGUARO_ELASTIC_IDLE_S): its 512 tokens parked in "
                "8 ms (drain 2 ms); freed CUDA0 100 MiB")
ELASTIC_GIVEBACK = ("saguaro batch: elastic idle: slot 4 idle 60 s (SAGUARO_ELASTIC_IDLE_S): its 512 tokens given "
                    "back (already saved on disk); freed CUDA0 100 MiB (drain 2 ms)")
PP_LINE = "PP 100 2048 5000 12.3 new_read=100 read_ms=4000.0 rid=42 stage_ms=123.4"
MTP_LINE = "mtp                        4.123 ms/round drafting (100 rounds), MTP prompt 12.3 ms, 456 MiB of VRAM"
WINDOW_COST = "window cost (ms/round)   T1:12.34(n=100) T2:14.50(n=50)"
SPECULATION = ("speculation              100 rounds of 3, drafts accepted 150 of 200 (0.750), 2.50 tokens per round")
BY_ROWS = "saguaro batch: stage 0 by rows: 1r:12.34ms(x100) 2r:13.50ms(x50) 4r:15.20ms(x20)"
BATCH_SUMMARY = ("saguaro batch (pipelined, 2 groups of 4): 100 group-steps, 400 rows in 5000 ms = 80.0 rows/s "
                 "(admissions included)")
BATCH_MTP = ("saguaro batch (pipelined): MTP proposals accepted 150 of 200 (75.0%); 100 windows of 4.00 rows avg, "
             "45.6 ms launch to picks, drafts 4.1 ms after; 2.50 tokens per window")
BATCH_MS_WINDOW = ("saguaro batch: ms/window: launch to picks 45.67 (CUDA0 GPU-reach wait 2.00 + CPU experts 1.00), "
                   "drafts 4.12, to the next launch 3.00; per window: CPU experts 1.0, PCIe 0.5; routed entries: "
                   "VRAM 1.0 (50.0%), PCIe 0.5 (25.0%), CPU 0.5 (25.0%); adaptive tier: 0 rounds, 0 experts swapped in")
BATCH_BY_T = "\n".join([
    "saguaro batch GPU stages per window width, stage 0 (ms):",
    "T2 (n=7): GDN[ ab 0.030 z 0.040 ] | QSA[ q8+kv-idx 0.030 scores+topk 0.035 ] | total 2.00 ms",
])


class ParseText(unittest.TestCase):
    def test_by_t_block(self):
        rec = db.parse_text(BY_T_BLOCK)
        self.assertEqual(sorted(rec["by_t"]), [1, 2, 4])
        self.assertEqual(rec["by_t"][1]["n"], 10)
        gdn = rec["by_t"][1]["GDN"]
        qsa = rec["by_t"][1]["QSA"]
        self.assertAlmostEqual(gdn["ab"], 0.030 * 10)
        self.assertAlmostEqual(gdn["z"], 0.040 * 10)
        self.assertAlmostEqual(qsa["gate"], 0.015 * 10)
        self.assertAlmostEqual(qsa["scores+topk"], 0.035 * 10)
        self.assertAlmostEqual(rec["by_t"][1]["total"], 1.23 * 10)
        pooled = db._pooled(rec["by_t"][1])
        self.assertAlmostEqual(pooled["GDN"]["ab"], 0.030)
        self.assertAlmostEqual(pooled["total"], 1.23)

    def test_interleaved_merged_capture_keeps_the_by_t_block(self):
        # (p9-branch-decode-measure 2: the flag was reset by ANY line between the header and its T block,
        #  so a merged capture interleaving other lines - a timing line, a blank line - dropped the block)
        text = "\n".join(["GPU stages per window width (ms):", DEC_TIMING, "",
                          BY_T_BLOCK.split("\n", 1)[1]])
        rec = db.parse_text(text)
        self.assertEqual(sorted(rec["by_t"]), [1, 2, 4])
        self.assertEqual(rec["by_t"][1]["n"], 10)

    def test_merged_captures_pool_their_t_lines(self):
        # (two captures' blocks in one text: the same width's lines pool - n and the stage sums add)
        rec = db.parse_text(BY_T_BLOCK + "\n" + BATCH_BY_T)
        self.assertEqual(rec["by_t"][2]["n"], 12)          # 5 from the first capture, 7 from the second
        self.assertEqual(sorted(rec["headers"]), sorted(["GPU stages per window width (ms):",
                                                         "saguaro batch GPU stages per window width, stage 0 (ms):"]))

    def test_stage_ms_line(self):
        rec = db.parse_text(STAGE_MS_LINE)
        slot = rec["stage_ms"]["all"]
        self.assertEqual(slot["n"], 18)
        self.assertAlmostEqual(slot["GDN"]["ab"], 0.03 * 18)
        self.assertAlmostEqual(slot["QSA"]["scores+topk"], 0.04 * 18)
        self.assertAlmostEqual(slot["total"], 1.23 * 18)

    def test_decode_timing_groups(self):
        rec = db.parse_text(DEC_TIMING)
        d = rec["dec_timings"][0]
        self.assertEqual(d["windows"], 100)
        self.assertAlmostEqual(d["ms_per_window"], 45.67)
        self.assertAlmostEqual(d["stage"], 34.00)
        self.assertAlmostEqual(d["commit"], 1.00)
        self.assertAlmostEqual(d["draft"], 4.67)

    def test_park_twins_counted_once(self):
        rec = db.parse_text(PARK_LINE + "\n" + SESS_LINE)
        self.assertEqual(len(rec["parks"]), 1)
        self.assertEqual(len(rec["parks_sess"]), 1)
        res = db.analyze(rec, [1])
        self.assertEqual(res["conv_cache"]["parks"], 1)
        self.assertAlmostEqual(res["conv_cache"]["park_ms"], 12.3)

    def test_pp_and_elastic(self):
        rec = db.parse_text(PP_LINE + "\n" + ELASTIC_LINE + "\n" + ELASTIC_GIVEBACK)
        self.assertEqual(rec["stage_ms_pp"], [(4000.0, 123.4)])
        self.assertEqual(rec["elastic_parks"], [(512, 8.0)])
        self.assertEqual(rec["elastic_givebacks"], 1)

    def test_batch_lines(self):
        rec = db.parse_text("\n".join([BY_ROWS, BATCH_SUMMARY, BATCH_MTP, BATCH_MS_WINDOW, BATCH_BY_T]))
        self.assertEqual(rec["by_rows"][0][1], (12.34 * 100, 100))
        self.assertEqual(rec["by_rows"][0][4][1], 20)
        self.assertEqual(rec["batch_summary"]["rows_s"], 80.0)
        self.assertAlmostEqual(rec["batch_mtp"]["draft_ms"], 4.1)
        self.assertAlmostEqual(rec["batch_ms_window"]["gap"], 3.00)
        self.assertIn(2, rec["by_t"])

    def test_mtp_and_window_cost_and_speculation(self):
        rec = db.parse_text("\n".join([MTP_LINE, WINDOW_COST, SPECULATION]))
        self.assertEqual(rec["mtp"], [("mtp", 4.123, 100)])
        self.assertEqual(rec["window_cost"][1], (12.34, 100))
        self.assertEqual(rec["speculation"]["accept_rate"], 0.750)


class Analyze(unittest.TestCase):
    def test_branch_shares(self):
        rec = db.parse_text(BY_T_BLOCK)
        res = db.analyze(rec, [1, 2, 4])
        r1 = res["rows"][1]
        self.assertAlmostEqual(r1["gates_ms"], 0.085)
        self.assertAlmostEqual(r1["indexer_ms"], 0.100)
        self.assertAlmostEqual(r1["indep_ms"], 0.185)
        self.assertAlmostEqual(r1["indep_pct"], 100.0 * 0.185 / 1.23, places=6)
        self.assertAlmostEqual(r1["total_ms"], 1.23)
        self.assertEqual(r1["windows"], 10)
        self.assertAlmostEqual(r1["ops"]["kv+idx append"], 0.020)
        self.assertEqual(sorted(res["rows"]), [1, 2, 4])

    def test_decode_timing_draft_share_and_wall(self):
        rec = db.parse_text(BY_T_BLOCK + "\n" + DEC_TIMING)
        res = db.analyze(rec, [1])
        self.assertAlmostEqual(res["mtp"]["pct_step"], 100.0 * 4.67 / 45.67, places=6)
        self.assertAlmostEqual(res["rows"][1]["wall_ms"], 45.67)
        self.assertAlmostEqual(res["rows"][1]["indep_pct_step"], 100.0 * 0.185 / 45.67, places=6)

    def test_stage_ms_fallback_and_note(self):
        rec = db.parse_text(STAGE_MS_LINE)
        res = db.analyze(rec, [1, 2])
        self.assertAlmostEqual(res["rows"][1]["gates_ms"], 0.09)
        self.assertAlmostEqual(res["rows"][2]["gates_ms"], 0.09)
        self.assertTrue(any("all-widths" in n for n in res["notes"]))

    def test_mtp_line_and_window_cost(self):
        rec = db.parse_text(MTP_LINE + "\n" + WINDOW_COST)
        res = db.analyze(rec, [1, 2])
        self.assertAlmostEqual(res["mtp"]["ms_per_round"], 4.123)
        self.assertAlmostEqual(res["mtp"]["pct_by_rows"][1], 100.0 * 4.123 / 12.34, places=6)

    def test_conv_cache_share_of_decode(self):
        rec = db.parse_text(PARK_LINE + "\n" + PP_LINE + "\n" + DEC_TIMING)
        res = db.analyze(rec, [1])
        c = res["conv_cache"]
        self.assertEqual(c["parks"], 1)
        self.assertAlmostEqual(c["park_ms_per_token"], 12.3 / 1024, places=6)
        self.assertAlmostEqual(c["decode_ms"], 45.67 * 100, places=6)
        self.assertAlmostEqual(c["park_pct_step"], 100.0 * 12.3 / 4567.0, places=6)
        self.assertAlmostEqual(c["restore_pct_step"], 100.0 * 123.4 / 4567.0, places=6)

    def test_empty_log(self):
        res = db.analyze(db.parse_text("hello\n"), [1, 2, 4])
        self.assertEqual(res["rows"], {})
        self.assertIsNone(res["mtp"])
        self.assertIsNone(res["conv_cache"])
        self.assertTrue(res["notes"])
        self.assertIn("no GPU stage profile found", db.render(["x.log"], res))

    def test_render_has_every_branch(self):
        rec = db.parse_text(BY_T_BLOCK + "\n" + DEC_TIMING + "\n" + PARK_LINE + "\n" + PP_LINE + "\n" + BY_ROWS)
        text = db.render(["run.err"], db.analyze(rec, [1, 2, 4]))
        for token in ("gates", "indexer", "MTP head", "conversation-cache copies", "by rows", "T=1", "ab 0.030"):
            self.assertIn(token, text)

    def test_trace_recognition_and_parse(self):
        trace = "1 0 0 12.345 0.9000 0.1000\n1 1 0 11.000\n2 0 0 14.500 0.8000\n2 0 0 15.500\n"
        self.assertTrue(db.is_trace(trace))
        self.assertFalse(db.is_trace(BY_T_BLOCK))
        self.assertFalse(db.is_trace(""))
        tw = db.parse_trace(trace)
        self.assertEqual(tw[1], (12.345 + 11.000, 2))
        self.assertEqual(tw[2], (14.500 + 15.500, 2))
        db.merge_trace(tw, {1: (1.0, 1)})
        self.assertEqual(tw[1], (24.345, 3))

    def test_trace_wall_is_the_step_wall(self):
        rec = db.parse_text(BY_T_BLOCK)
        res = db.analyze(rec, [1, 2], {1: (24.69, 2), 2: (30.0, 2)})
        self.assertAlmostEqual(res["rows"][1]["wall_ms"], 12.345)
        self.assertAlmostEqual(res["rows"][2]["wall_ms"], 15.0)
        self.assertAlmostEqual(res["rows"][1]["indep_pct_step"], 100.0 * 0.185 / 12.345, places=6)
        self.assertAlmostEqual(res["rows"][1]["gates_pct_step"], 100.0 * 0.085 / 12.345, places=6)


class MainEndToEnd(unittest.TestCase):
    def test_main_writes_json(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "run.err"
            log.write_text(BY_T_BLOCK + "\n" + DEC_TIMING + "\n" + PARK_LINE + "\n")
            out = Path(td) / "out.json"
            rc = db.main([str(log), "--rows", "1,2,4", "--json", str(out)])
            self.assertEqual(rc, 0)
            data = json.loads(out.read_text())
            self.assertEqual(data["files"], [str(log)])
            self.assertEqual(data["trace_files"], [])
            self.assertIn("1", data["rows"])
            self.assertAlmostEqual(data["rows"]["1"]["indep_ms"], 0.185)

    def test_main_merges_stderr_stdout_and_trace(self):
        with tempfile.TemporaryDirectory() as td:
            err = Path(td) / "run.err"
            err.write_text(BY_T_BLOCK + "\n" + DEC_TIMING + "\n")
            out = Path(td) / "run.out"
            out.write_text(MTP_LINE + "\n" + SPECULATION + "\n")
            trace = Path(td) / "run.trace"
            trace.write_text("1 0 0 12.345\n2 0 0 14.500\n4 0 0 16.500\n")
            res_json = Path(td) / "out.json"
            rc = db.main([str(err), str(out), str(trace), "--json", str(res_json)])
            self.assertEqual(rc, 0)
            data = json.loads(res_json.read_text())
            self.assertEqual(data["trace_files"], [str(trace)])
            self.assertAlmostEqual(data["rows"]["1"]["wall_ms"], 12.345)
            self.assertAlmostEqual(data["rows"]["4"]["wall_ms"], 16.5)
            self.assertIsNotNone(data["mtp"])
            self.assertIsNotNone(data["speculation"])

    def test_main_missing_file(self):
        rc = db.main([str(Path(tempfile.gettempdir()) / "no_such_log_xyz.log")])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()