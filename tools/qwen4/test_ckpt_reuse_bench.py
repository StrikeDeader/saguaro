#!/usr/bin/env python3
"""tools/qwen4/test_ckpt_reuse_bench.py - the log parser's unit tests (PLAN-ckpt-reuse-workload: "Unit-test
the log parser on log lines copied from /opt/llm/saguaro/saguaro-qwen4-35b-a3b-ud-q4_k_xl.log").  The plan
names the production log, but the run rules keep this run inside the worktree and the log is in neither the
worktree nor its git history (the same finding the rc1-soak runs recorded: e43bc40392, 5147313c03), so the
fixture lines below are RECONSTRUCTED from the engines' own printf format strings - every line cites its
emitting site - and from the in-tree test fixtures that pin the same shapes from real runs
(serve/test_read_rate.py:373's BRA line is Ken's live log's, serve/test_qfn_engine_stats.py:38-51's PP/
DONE shapes, serve/qfn_engine.py:851-863's human lines).  Each parser gets its exact shape, a variant, and
junk; the scans get a multi-line sample; the pure halves (percentiles, the seeded gap schedule, the filler,
the URL completion, the dry run, the bad-shape exits) are tested without any HTTP.  CPU only: no server, no
engine, no GPU, no nvidia-smi; the one file the tests write is a scratch/ temp folder (never /tmp).

    cd <repo root> && /opt/llm/saguaro/.venv/bin/python -m unittest tools.qwen4.test_ckpt_reuse_bench -v
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from tools.qwen4 import ckpt_reuse_bench as b

ROOT = Path(__file__).resolve().parents[2]

# The fixture lines, one per shape, each cited to its emitting site.

# generate.cpp:12837 (engine stderr)
CKPT_USE_RAM = ("saguaro serve: ckpt_use kind=ram sub=live tokens=5210 end=5210 gap=0 age_s=12.3 "
                "src=ram serial=7 rewind=0")
CKPT_USE_DISK_DEEP = ("saguaro serve: ckpt_use kind=disk sub=deep tokens=48120 end=52100 gap=3980 "
                      "age_s=-1.0 src=disk serial=0 rewind=1")
CKPT_USE_CHAIN = ("saguaro serve: ckpt_use kind=chain sub=- tokens=900 end=5210 gap=4310 age_s=0.0 "
                  "src=ram serial=0 rewind=0")
# session_dir.cpp:697 via the generate.cpp:19495 prefix (engine stderr)
TURN_SAVE_DELTA = ("saguaro serve: session dir: turn save (main): 5210 tokens, 47 MiB written, "
                   "118 MiB already in its file, 12 MiB hashed, 226 MiB compared with its file, "
                   "8300.0 ms in the background; the capture took the serve thread 950.0 ms")
TURN_SAVE_WHOLE = ("saguaro serve: session dir: turn save (slot3): 9100 tokens, 300 MiB written, "
                   "236 MiB already in its file, 300 MiB hashed, 0 MiB compared with its file, "
                   "12000.0 ms in the background; the capture took the serve thread 1500.0 ms "
                   "(whole capture)")
# session_dir.cpp:585 / :594 / :472 (dropped), :664 (skipped), :713 (failed)
TURN_SAVE_DROPPED_MIN = ("saguaro serve: session dir: turn save (main) dropped: shorter than 500 tokens "
                         "(SAGUARO_TURN_SAVE_MIN_TOKENS); its next turn is saved when it is longer")
TURN_SAVE_DROPPED_BUDGET = ("saguaro serve: session dir: turn save (main) dropped: the day's write budget "
                            "(64.0 GiB) is spent; the conversation's next save re-bases on its file")
TURN_SAVE_SKIPPED = ("saguaro serve: session dir: turn save (main) skipped: the turn save before it did "
                     "not land; the next one is written whole")
TURN_SAVE_FAILED = ("saguaro serve: session dir: turn save (main) failed: session log: no space left; "
                    "the next one is written whole")
# session_dir.cpp:751 (engine stderr)
APPENDED = ("saguaro serve: session dir: appended 5210 tokens: 47 MiB written, 236 MiB already in its "
            "file (300 MiB) in 1.5 s (1 older file of it dropped)")
# generate.cpp:27385 (engine stdout)
RDONE = "RDONE rid=0 new=1142 ms=9897.0 stage_ms=500.0"
# generate.cpp:18497/:21664/:22520 (engine stdout); the line's shape is serve/test_read_rate.py:373's
BRA = "BRA 7 1 prompt=196374 reused=195936 read_ms=9897.0 wait_ms=75.0"
BRA_STAGE = "BRA 1 1 prompt=8000 reused=0 read_ms=1000.0 wait_ms=5.0 stage_ms=2.5"
# generate.cpp:14160/:25918 (engine stdout); the shape is serve/test_qfn_engine_stats.py:38-53's
PP = "PP 3000 5000 1000.0 2000.0 new_read=2000 read_ms=1000.0 rid=1 stage_ms=10.0"
PP_OLD = "PP 208 508 40 6000.0"
# session_dir.cpp:1278 (serve stdout) and generate.cpp:25153/:25533/:25606
SESS_TURN_SAVED = "INFO sess_event=turn_saved sess_tokens=5210 sess_bytes=49283072 sess_ms=8300.0 sess_why=main"
SESS_CKPT_USE_DISK_LIVE = "INFO sess_event=ckpt_use sess_tokens=5210 sess_bytes=0 sess_ms=0 sess_why=disk_live"
SESS_CKPT_USE_REWIND = "INFO sess_event=ckpt_use sess_tokens=900 sess_bytes=0 sess_ms=0 sess_why=rewind"
SESS_PARKED = "INFO sess_event=parked sess_tokens=100 sess_bytes=0 sess_ms=0 sess_why=ram sess_blocks=1/2/3"
SESS_RESTORED = "INFO sess_event=restored sess_tokens=5210 sess_bytes=12345 sess_ms=250.0 sess_why=ram"
# qfn_engine.py:851-863 (the human lines the prior A/B counted)
HUMAN_SAVED = ("saved a 5,210-token conversation after its turn (main): 47 MiB appended (8.3 s, "
               "in the background)")
HUMAN_RESTORE = "restore used the whole conversation from disk"
HUMAN_DROPPED = ("dropped the turn save of a 5,210-token conversation (went on); its next save re-bases "
                 "on the file")

ENGINE_SAMPLE = "\n".join([
    "some start line",
    CKPT_USE_RAM,
    CKPT_USE_DISK_DEEP,
    TURN_SAVE_DELTA,
    TURN_SAVE_WHOLE,
    TURN_SAVE_DROPPED_MIN,
    TURN_SAVE_SKIPPED,
    TURN_SAVE_FAILED,
    APPENDED,
    RDONE,
    BRA,
    PP,
    "saguaro serve: ckpt_use kind=bogus",       # junk: no match, counted nowhere
    "",
])

SERVE_SAMPLE = "\n".join([
    SESS_TURN_SAVED,
    SESS_CKPT_USE_DISK_LIVE,
    SESS_CKPT_USE_REWIND,
    SESS_PARKED,
    SESS_RESTORED,
    HUMAN_SAVED,
    HUMAN_RESTORE,
    HUMAN_DROPPED,
    "unrelated INFO line",
])


class Parsers(unittest.TestCase):
    def test_ckpt_use(self):
        r = b.parse_ckpt_use("x " + CKPT_USE_RAM)          # the prefix-agnostic search
        self.assertEqual(r["kind"], "ram")
        self.assertEqual(r["sub"], "live")
        self.assertEqual((r["tokens"], r["end"], r["gap"]), (5210, 5210, 0))
        self.assertEqual(r["age_s"], 12.3)
        self.assertEqual(r["src"], "ram")
        self.assertEqual(r["serial"], 7)
        self.assertFalse(r["rewind"])
        r = b.parse_ckpt_use(CKPT_USE_DISK_DEEP)
        self.assertEqual((r["kind"], r["sub"], r["gap"], r["age_s"], r["rewind"]),
                         ("disk", "deep", 3980, -1.0, True))
        r = b.parse_ckpt_use(CKPT_USE_CHAIN)
        self.assertEqual((r["kind"], r["sub"], r["src"]), ("chain", "-", "ram"))
        self.assertIsNone(b.parse_ckpt_use("saguaro serve: ckpt_use kind=bogus"))
        self.assertIsNone(b.parse_ckpt_use(CKPT_USE_RAM.replace("tokens=", "tok=")))
        self.assertIsNone(b.parse_ckpt_use(""))

    def test_turn_save(self):
        r = b.parse_turn_save(TURN_SAVE_DELTA)
        self.assertEqual(r["label"], "main")
        self.assertEqual(r["tokens"], 5210)
        self.assertEqual((r["written_mib"], r["reused_mib"], r["hashed_mib"], r["compared_mib"]),
                         (47, 118, 12, 226))
        self.assertEqual((r["bg_ms"], r["capture_ms"]), (8300.0, 950.0))
        self.assertFalse(r["whole"])
        r = b.parse_turn_save(TURN_SAVE_WHOLE)
        self.assertTrue(r["whole"])
        self.assertEqual((r["label"], r["written_mib"]), ("slot3", 300))
        self.assertIsNone(b.parse_turn_save(TURN_SAVE_DROPPED_MIN))     # a drop is not a save
        self.assertIsNone(b.parse_turn_save("turn save (main): junk"))

    def test_turn_save_bad(self):
        for line, want in ((TURN_SAVE_DROPPED_MIN, ("main", "dropped")),
                           (TURN_SAVE_DROPPED_BUDGET, ("main", "dropped")),
                           (TURN_SAVE_SKIPPED, ("main", "skipped")),
                           (TURN_SAVE_FAILED, ("main", "failed"))):
            r = b.parse_turn_save_bad(line)
            self.assertIsNotNone(r, line)
            self.assertEqual((r["label"], r["what"]), want)
            self.assertTrue(r["why"])
        self.assertIsNone(b.parse_turn_save_bad(TURN_SAVE_DELTA))
        self.assertIsNone(b.parse_turn_save_bad("nothing here"))

    def test_appended(self):
        r = b.parse_appended(APPENDED)
        self.assertEqual((r["tokens"], r["written_mib"], r["reused_mib"], r["file_mib"], r["s"],
                          r["dropped_files"]), (5210, 47, 236, 300, 1.5, 1))
        self.assertIsNone(b.parse_appended(APPENDED.replace("already in its file", "in the file")))

    def test_rdone_bra_pp(self):
        r = b.parse_rdone(RDONE)
        self.assertEqual((r["rid"], r["new"], r["ms"], r["stage_ms"]), (0, 1142, 9897.0, 500.0))
        self.assertIsNone(b.parse_rdone("RDONE rid=x new=y"))
        r = b.parse_bra(BRA)
        self.assertEqual((r["slot"], r["prompt"], r["reused"], r["read_ms"], r["wait_ms"]),
                         (7, 196374, 195936, 9897.0, 75.0))
        r = b.parse_bra(BRA_STAGE)
        self.assertEqual((r["slot"], r["prompt"], r["reused"]), (1, 8000, 0))
        self.assertIsNone(b.parse_bra("BRA 7 0 cancel"))                # the refusal shape: not this one
        r = b.parse_pp(PP)
        self.assertEqual((r["pos"], r["total"], r["new_read"], r["rid"], r["stage_ms"]),
                         (3000, 5000, 2000, 1, 10.0))
        r = b.parse_pp(PP_OLD)                                          # the old four-field shape
        self.assertEqual((r["pos"], r["new_read"], r["rid"]), (208, None, None))
        self.assertIsNone(b.parse_pp("PP done=x"))

    def test_sess_event(self):
        r = b.parse_sess_event(SESS_TURN_SAVED)
        self.assertEqual(r["what"], "turn_saved")
        self.assertEqual((r["sess_tokens"], r["sess_why"]), ("5210", "main"))
        r = b.parse_sess_event(SESS_CKPT_USE_DISK_LIVE)
        self.assertEqual((r["what"], r["sess_why"], r["sess_tokens"]), ("ckpt_use", "disk_live", "5210"))
        r = b.parse_sess_event(SESS_PARKED)                             # the extra field rides along
        self.assertEqual((r["what"], r["sess_blocks"]), ("parked", "1/2/3"))
        self.assertIsNone(b.parse_sess_event("INFO other_event x=1"))
        self.assertIsNone(b.parse_sess_event("no INFO here"))


class Scans(unittest.TestCase):
    def test_scan_engine_log(self):
        s = b.scan_engine_log(ENGINE_SAMPLE)
        self.assertEqual(s["ckpt_use"]["total"], 2)
        self.assertEqual(s["ckpt_use"]["by_kind"], {"ram": 1, "disk": 1})
        self.assertEqual(s["ckpt_use"]["by_sub"], {"live": 1, "deep": 1})
        self.assertEqual(s["ckpt_use"]["gap_sum"], 3980)
        ts = s["turn_save"]
        self.assertEqual(ts["saved"], 2)
        self.assertEqual(ts["whole"], 1)
        self.assertEqual(ts["written_mib"], 47 + 300)
        self.assertEqual(ts["reused_mib"], 118 + 236)       # the reuse's own figure: grows on the arm
        self.assertEqual(ts["hashed_mib"], 12 + 300)
        self.assertEqual(ts["compared_mib"], 226)
        self.assertEqual((ts["dropped"], ts["skipped"], ts["failed"]), (1, 1, 1))
        self.assertEqual(s["appended"]["n"], 1)
        self.assertEqual(s["appended"]["written_mib"], 47)
        self.assertEqual(s["appended"]["reused_mib"], 236)
        self.assertEqual(s["reread"]["rdone_new"], 1142)
        self.assertEqual(s["reread"]["bra_read"], 196374 - 195936)
        self.assertEqual(s["reread"]["pp_new_read"], 2000)
        self.assertEqual(b.scan_engine_log("")["ckpt_use"]["total"], 0)

    def test_scan_serve_log(self):
        s = b.scan_serve_log(SERVE_SAMPLE)
        self.assertEqual(s["events"]["turn_saved"], 1)
        self.assertEqual(s["events"]["ckpt_use"], 2)
        self.assertEqual(s["events"]["parked"], 1)
        self.assertEqual(s["ckpt_use_why"], {"disk_live": 1, "rewind": 1})
        self.assertEqual(s["restored"], 1)
        self.assertEqual((s["human_restore_used"], s["human_turn_saved"], s["human_turn_dropped"]),
                         (1, 1, 1))
        self.assertEqual(b.scan_serve_log("")["events"], {})


class Pure(unittest.TestCase):
    def test_agg_nearest_rank(self):
        self.assertEqual(b.agg([]), {"n": 0, "p50": 0.0, "p90": 0.0, "max": 0.0, "mean": 0.0})
        a = b.agg([1.0, 2.0, 3.0, 4.0])
        # nearest-rank: p50's index is round(0.5 * 3) = 2 -> vals[2] = 3.0 (the house _pct rule)
        self.assertEqual((a["n"], a["p50"], a["max"], a["mean"]), (4, 3.0, 4.0, 2.5))
        self.assertEqual(b._pct([], 0.5), 0.0)
        self.assertEqual(b._pct([5.0], 0.9), 5.0)

    def test_gap_schedule(self):
        g1 = b.gap_schedule(6, 4, 20.0, 60.0, 11)
        g2 = b.gap_schedule(6, 4, 20.0, 60.0, 11)
        g3 = b.gap_schedule(6, 4, 20.0, 60.0, 12)
        self.assertEqual(g1, g2)                                    # same seed, same traffic
        self.assertNotEqual(g1, g3)
        self.assertEqual(len(g1), 6)
        for row in g1:
            self.assertEqual(len(row), 4)
            self.assertEqual(row[0], 0.0)                           # turn 1 has no gap
            for g in row[1:]:
                self.assertGreaterEqual(g, 20.0)
                self.assertLessEqual(g, 60.0)

    def test_filler_and_system(self):
        f1 = b.filler(3, 2, 400, 11)
        self.assertEqual(f1, b.filler(3, 2, 400, 11))
        self.assertNotEqual(f1, b.filler(3, 2, 400, 12))
        self.assertGreater(len(f1.split()) * 4 // 3, 300)           # ~400 tokens' worth of words
        s = b.system_prompt(200, 11)
        self.assertTrue(s.startswith("You are a background worker"))
        self.assertLessEqual(len(s.split()), 400)
        t = b.tool_message(1, 2, 100, 11)
        self.assertTrue(t.startswith("Tool result for item conv1-step2"))

    def test_url_completion(self):
        self.assertEqual(b.completions_url("http://h:1"), "http://h:1/v1/chat/completions")
        self.assertEqual(b.completions_url("http://h:1/"), "http://h:1/v1/chat/completions")
        self.assertEqual(b.completions_url("http://h:1/v1"), "http://h:1/v1/chat/completions")
        self.assertEqual(b.completions_url("http://h:1/v1/chat/completions"),
                         "http://h:1/v1/chat/completions")
        self.assertEqual(b.base_url("http://h:1/v1"), "http://h:1")
        self.assertEqual(b.base_url("http://h:1/v1/chat/completions"), "http://h:1")
        self.assertEqual(b.base_url("http://h:1"), "http://h:1")

    def test_bad_shape(self):
        # every case is refused BEFORE any HTTP: the replay never runs (no network in these tests)
        for argv in (["--turns", "1"], ["--convs", "0"], ["--gap-min", "5", "--gap-max", "4"],
                     ["--sys-tokens", "0"]):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                rc = b.main(["ckpt_reuse_bench.py", "--url", "http://h:1"] + argv)
            self.assertEqual(rc, 2, argv)
            self.assertIn("bad shape", err.getvalue())
        with contextlib.redirect_stderr(io.StringIO()) as err:      # no url, no dry-run, no report-only
            self.assertEqual(b.main(["ckpt_reuse_bench.py"]), 2)
            self.assertIn("bad shape", err.getvalue())
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(b.main(["ckpt_reuse_bench.py", "--report-only"]), 2)

    def test_dry_run(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = b.main(["ckpt_reuse_bench.py", "--url", "http://h:1", "--dry-run",
                         "--convs", "3", "--turns", "3", "--gap-min", "20", "--gap-max", "60"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("the plan (dry run", out)
        self.assertIn("3 conversations x 3 turns", out)
        self.assertIn("conv  0:", out)
        self.assertIn("http://h:1/v1/chat/completions", out)
        self.assertIn("EXACTLY as answered", out)

    def test_folder_bytes(self):
        self.assertEqual(b.folder_bytes(None), 0)
        self.assertEqual(b.folder_bytes(str(ROOT / "scratch" / "no-such-folder-xyz")), 0)
        parent = ROOT / "scratch" / "ckpt-reuse"
        parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=parent))
        try:
            (tmp / "a.session.log").write_bytes(b"\0" * 1000)
            sub = tmp / "sub"
            sub.mkdir()
            (sub / "b.session.log").write_bytes(b"\0" * 23)
            self.assertEqual(b.folder_bytes(str(tmp)), 1023)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class Report(unittest.TestCase):
    def test_build_and_print(self):
        replay = {"requests": [{"turn": 1, "resume": False, "ttft_s": 1.0, "err": None},
                               {"turn": 2, "resume": True, "ttft_s": 3.0, "err": None}],
                  "errors": 0, "wall_s": 10.0, "first_ttft": b.agg([1.0]),
                  "resume_ttft": b.agg([3.0])}
        engine = b.scan_engine_log(ENGINE_SAMPLE)
        serve = b.scan_serve_log(SERVE_SAMPLE)
        rep = b.build_report(replay, engine, serve, 12.5)
        self.assertEqual(rep["ckpt_use"], 2)
        self.assertEqual(rep["session_mib_written"], 47 + 300 + 47)
        self.assertEqual(rep["session_mib_already_in_file"], 118 + 236 + 236)
        self.assertEqual(rep["ttft_resume"]["p50"], 3.0)
        self.assertEqual(rep["reread_tokens"]["rdone_new"], 1142)
        self.assertEqual(rep["folder_growth_mib"], 12.5)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            b.print_report(rep)
        out = buf.getvalue()
        self.assertIn("ckpt_use: 2", out)
        self.assertIn("ttft_resume", out)
        self.assertIn("session-file MiB written", out)
        self.assertIn("re-read tokens", out)
        self.assertIn("folder growth", out)

    def test_report_only_round_trip(self):
        replay = {"requests": [], "errors": 0, "wall_s": 0.0,
                  "first_ttft": b.agg([]), "resume_ttft": b.agg([])}
        parent = ROOT / "scratch" / "ckpt-reuse"
        parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=parent))
        try:
            req = tmp / "run.json"
            req.write_text(json.dumps({"replay": replay, "report": {}}), encoding="utf-8")
            log = tmp / "engine.log"
            log.write_text(ENGINE_SAMPLE, encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = b.main(["ckpt_reuse_bench.py", "--report-only", "--requests", str(req),
                             "--engine-log", str(log)])
            self.assertEqual(rc, 0)
            self.assertIn("ckpt_use: 2", buf.getvalue())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()