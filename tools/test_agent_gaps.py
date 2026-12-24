"""tools/measure/agent_gaps.py over small synthetic logs and turn records built here (D-027's P0 measurement):
the tagged server log pairs its done lines by conv tag, the turn records pair by `conversation`, the untagged log
(the shape the real excerpt serve/fixtures/mangonel-p124q-refusals.txt keeps) is refused with the turn records
named, the client kinds join from the new-conversation lines' User-Agents, and the window, the percentiles and
the proposed recent_s follow the pinned rules.  No server, no GPU, no engine: the log is opened, never written;
the temp files live under TMPDIR (scratch/ in the run).

    python -m unittest tools.test_agent_gaps
"""
from __future__ import annotations

import datetime as dt
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tools" / "measure")]
import agent_gaps as AG  # noqa: E402
import soak_report as SR  # noqa: E402

BASE = dt.datetime(2026, 12, 1, 0, 0, 0)          # the synthetic log's midnight; every stamp is BASE + offset


def ts(seconds: float, ms: int = 0) -> str:
    """A log stamp `seconds` after BASE (the local-time rule parse_stamp reads)."""
    t = BASE + dt.timedelta(seconds=seconds)
    return t.strftime("%Y-%m-%d %H:%M:%S") + (".%03d " % ms if ms else " ")


def epoch(seconds: float) -> float:
    return BASE.timestamp() + seconds


# A tagged log in the shape logctx.py's docstring and tools/test_soak_report.py's fixture keep: done lines with
# `[req ... conv ... slot ...]` tags beside engine noise.  Conversation aaaa11: ends at +0 (10 s long), +100
# (20 s) and +300 (5 s) - arrivals +0, +80, +295, so the gaps are 80 and 195.  Conversation bbbb22: ends at +50
# (4 s) and +60 (6 s) - arrival +54, one gap of 4.  The untagged done line at +400 and the engine lines are noise.
TAGGED_LOG = "\n".join([
    ts(0) + "saguaro generate: session is up (engine 0.1.66)",
    ts(0) + "[req r1 conv aaaa11 slot 0] [saguaro] done: 100 tokens in 10 s (10.0 tok/s) (stop, cancel=False)",
    ts(5) + "saguaro prefill: 4096 tokens in 2048-token chunks over 4 stages (--prefill-pipe 1536: b/a)",
    ts(40) + "[saguaro] sessions: parked an 8,000-token conversation in RAM (1.2 s)",
    ts(50) + "[req r2 conv bbbb22 slot 1] [saguaro] done: 50 tokens in 4 s (12.5 tok/s) (stop, cancel=False)",
    ts(60) + "[req r3 conv bbbb22 slot 1] [saguaro] done: 60 tokens in 6 s (10.0 tok/s) (length, cancel=False)",
    ts(100) + "[req r4 conv aaaa11 slot 0] [saguaro] done: 200 tokens in 20 s (10.0 tok/s) (stop, cancel=False),"
              " expert cache 80.0% hit",
    ts(300) + "[req r5 conv aaaa11 slot 2] [saguaro] done: 5 tokens in 5 s (1.0 tok/s) (error, cancel=False)",
    ts(400) + "[saguaro] done: 7 tokens in 7 s (1.0 tok/s) (stop, cancel=False)",
    "",
])

# The untagged shape: the real 11-28 excerpt's done lines (serve/fixtures/mangonel-p124q-refusals.txt) - a stamp,
# then the line; no conversation identity anywhere.
UNTAGGED_LOG = "\n".join([
    ts(0) + "saguaro batch: slot 0: the prompt read failed: prefill: the K/V staging and the backed context hold"
            " 196608 cells",
    ts(1) + "[saguaro] done: 0 tokens in 1 s (0.0 tok/s) (error, cancel=False)",
    ts(120) + "[saguaro] done: 40 tokens in 5 s (8.0 tok/s) (stop, cancel=False)",
    "",
])

# A log with tags but no conv key (the conv is optional in logctx.tags()): nothing to pair by either.
NOCONV_LOG = ts(0) + "[req r1 slot 0] [saguaro] done: 10 tokens in 2 s (5.0 tok/s) (stop, cancel=False)\n"

# A client identity log (SAGUARO_LOG_CLIENT_META=1): one new-conversation line per conversation.
CLIENT_LOG = "\n".join([
    ts(0) + "[saguaro] conv 1: new conversation from openai: user-agent=opencode/1.18 ai-sdk"
           " x-session-id=sess-aaa x-title=Fix the build",
    ts(1) + "[saguaro] conv 2: new conversation from anthropic: user-agent=Hermes/2.0 (cli)",
    ts(2) + "[saguaro] conv 3: new conversation from web: user-agent=Mozilla/5.0 (X11; Linux x86_64)",
    "",
])


def turn(conv, time, end, model="qwen4-35b-a3b", api="openai", finish="stop", source="server", schema=1, **extra):
    rec = {"schema": schema, "time": time, "end": end, "source": source, "model": model,
           "config": "/opt/llm/saguaro/configs/qwen4.json", "label": None, "request": 1,
           "conversation": conv, "slot": 0, "api": api, "finish": finish, "error": None}
    rec.update(extra)
    return json.dumps(rec)


# Conversation 1 (opencode, qwen4): turns ending +10 and +130, the next arriving +100 -> one gap of 90.
# Conversation 2 (Hermes, deepseek): ends +20, next arrives +52 -> gap 32.  Conversation 3 (web): one gap of 7.
# Conversation 4: a negative gap (the next arrives +40, before the +50 end: skipped).  Conversation 5 (route
# openai, no client line): ends +5, next arrives +100 -> gap 95.  A bench turn and a conversation-less turn are
# left out.
TURNS = "\n".join([
    turn(1, epoch(0), epoch(10)),
    turn(1, epoch(100), epoch(130)),
    turn(2, epoch(20), epoch(20), model="deepseek-v41-flash", api="anthropic"),
    turn(2, epoch(52), epoch(60), model="deepseek-v41-flash", api="anthropic"),
    turn(3, epoch(0), epoch(3), api="web"),
    turn(3, epoch(10), epoch(12), api="web"),
    turn(4, epoch(0), epoch(50)),                                   # the next arrives +40 < end +50: negative
    turn(4, epoch(40), epoch(41)),
    turn(5, epoch(0), epoch(5)),
    turn(5, epoch(100), epoch(110)),
    turn(1, epoch(200), epoch(210), source="bench", label="decode 1"),
    json.dumps({"schema": 1, "time": epoch(0), "end": epoch(1), "source": "server", "model": "qwen4",
                "conversation": None, "api": "openai", "finish": "stop"}),
    "",
])


class TempFile:
    def __init__(self, name: str, text: str):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / name
        self.path.write_text(text, encoding="utf-8")

    def cleanup(self):
        self.dir.cleanup()


class TestShapes(unittest.TestCase):
    def test_parse_stamp(self):
        self.assertAlmostEqual(AG.parse_stamp(ts(0)), epoch(0), places=3)
        self.assertAlmostEqual(AG.parse_stamp(ts(90, 250)), epoch(90) + 0.25, places=3)
        self.assertIsNone(AG.parse_stamp("saguaro batch: slot 0 admitted"))

    def test_family_of(self):
        self.assertEqual(AG.family_of("qwen4-35b-a3b-ud-q4_k_xl"), "qwen4")
        self.assertEqual(AG.family_of("Qwen3.8-Flash-Next-UD-Q4_K_XL"), "qwen3.8")
        self.assertEqual(AG.family_of("deepseek-v41-flash"), "deepseek")
        self.assertEqual(AG.family_of("saguaro-qwen4-35b-a3b-ud-q4_k_xl.log"), "qwen4")
        self.assertEqual(AG.family_of(None), "unknown")
        self.assertEqual(AG.family_of(""), "unknown")

    def test_kind_from_ua_and_api(self):
        self.assertEqual(AG.kind_from_ua("opencode/1.18 ai-sdk"), "opencode")
        self.assertEqual(AG.kind_from_ua("Hermes/2.0 (cli)"), "hermes")
        self.assertEqual(AG.kind_from_ua("claude-cli/2.0"), "claude-code")
        self.assertEqual(AG.kind_from_ua("Mozilla/5.0 (X11)"), "web-ui")
        self.assertEqual(AG.kind_from_ua("curl/8.5.0"), "curl")
        self.assertEqual(AG.kind_from_ua("some-tool-with-a-very-long-name/1.0"), "some-tool-with-a-very-lo")
        self.assertEqual(AG.kind_from_ua(None), "unknown")
        self.assertEqual(AG.kind_from_api("web"), "web-ui")
        self.assertEqual(AG.kind_from_api("openai"), "api/openai")
        self.assertEqual(AG.kind_from_api("anthropic"), "api/anthropic")
        self.assertEqual(AG.kind_from_api(None), "unknown")

    def test_parse_meta_values_with_spaces(self):
        meta = AG.parse_meta("user-agent=opencode/1.18 ai-sdk x-session-id=sess-aaa x-title=Fix the build")
        self.assertEqual(meta["user-agent"], "opencode/1.18 ai-sdk")
        self.assertEqual(meta["x-session-id"], "sess-aaa")
        self.assertEqual(meta["x-title"], "Fix the build")

    def test_percentile_is_soak_reports_rule(self):
        vals = [4.0, 80.0, 195.0, 1234.5]
        for p in (50, 90, 99):
            self.assertEqual(AG.percentile(vals, p), SR.percentile(vals, p))

    def test_propose_recent_s_rounds_up(self):
        self.assertEqual(AG.propose_recent_s(89.0), 90)
        self.assertEqual(AG.propose_recent_s(90.0), 90)
        self.assertEqual(AG.propose_recent_s(90.1), 120)
        self.assertEqual(AG.propose_recent_s(0.0), 0)
        self.assertIsNone(AG.propose_recent_s(None))


class TestLogMode(unittest.TestCase):
    def setUp(self):
        self.tagged = TempFile("saguaro-qwen4-test.log", TAGGED_LOG)
        self.untagged = TempFile("untagged.log", UNTAGGED_LOG)
        self.noconv = TempFile("noconv.log", NOCONV_LOG)

    def tearDown(self):
        for t in (self.tagged, self.untagged, self.noconv):
            t.cleanup()

    def test_tagged_log_pairs_by_conv(self):
        facts = AG.read_log(self.tagged.path)
        self.assertEqual(len(facts.dones), 6)                 # every done line, tagged or not
        gaps, stats = AG.gaps_from_dones(facts.dones, "qwen4", None)
        self.assertEqual(sorted(g.gap for g in gaps), [4.0, 80.0, 195.0])
        self.assertEqual(stats["convs"], 2)
        self.assertEqual(stats["unpairable"], 1)              # the untagged done at +400
        self.assertEqual(stats["negative"], 0)

    def test_arrival_comes_from_the_line_own_duration(self):
        facts = AG.read_log(self.tagged.path)
        gaps, _ = AG.gaps_from_dones(facts.dones, "qwen4", None)
        by_end = {g.end: g.gap for g in gaps}
        self.assertAlmostEqual(by_end[epoch(0)], 80.0)        # +0 end, next arrives +100-20
        self.assertAlmostEqual(by_end[epoch(100)], 195.0)     # +100 end, next arrives +300-5
        self.assertAlmostEqual(by_end[epoch(50)], 4.0)        # +50 end, next arrives +60-6

    def test_finish_filter(self):
        facts = AG.read_log(self.tagged.path)
        gaps, stats = AG.gaps_from_dones(facts.dones, "qwen4", {"stop"})
        self.assertEqual([g.gap for g in gaps], [80.0])       # the error- and length-ended turns are out
        self.assertEqual(stats["convs"], 2)

    def test_untagged_log_is_refused_naming_the_turn_records(self):
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            rc = AG.main([str(self.untagged.path)])
        self.assertEqual(rc, 2)
        self.assertIn("turn records", err.getvalue())
        self.assertIn("turn_log", err.getvalue())

    def test_tag_without_conv_key_is_refused(self):
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            rc = AG.main([str(self.noconv.path)])
        self.assertEqual(rc, 2)

    def test_main_renders_the_table(self):
        out = io.StringIO()
        with redirect_stdout(out):
            rc = AG.main([str(self.tagged.path), "--family", "qwen4"])
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("gaps: n=3 over 2 conversation(s)", text)
        self.assertIn("qwen4", text)
        self.assertIn("proposed recent_s:", text)
        self.assertIn("unknown", text)                        # the log tells no client kind

    def test_main_json(self):
        out = io.StringIO()
        with redirect_stdout(out):
            rc = AG.main([str(self.tagged.path), "--family", "qwen4", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(out.getvalue())
        self.assertEqual(data["pooled"]["pooled"]["n"], 3)
        self.assertAlmostEqual(data["pooled"]["pooled"]["p50"], 80.0)
        self.assertEqual(data["pooled"]["by_family"]["qwen4"]["n"], 3)
        self.assertEqual(len(data["inputs"][0]["gaps"]), 3)     # the raw gaps ride along for cross-run pooling
        self.assertGreaterEqual(data["proposed_recent_s"], data["pooled"]["pooled"]["p90"])

    def test_window_keeps_the_recent_gaps_only(self):
        # the +300 end is 5 minutes after the +0 one: a 1-minute window from the newest end keeps only the last
        gaps = [AG.Gap(epoch(0), 80.0, "qwen4", "unknown"), AG.Gap(epoch(300), 195.0, "qwen4", "unknown")]
        kept = AG.in_window(gaps, 1.0 / 1440.0, epoch(300))
        self.assertEqual([g.gap for g in kept], [195.0])
        self.assertEqual(len(AG.in_window(gaps, 1.0, epoch(300))), 2)


class TestTurnsMode(unittest.TestCase):
    def setUp(self):
        self.turns = TempFile("qwen4-turns.jsonl", TURNS)
        self.client = TempFile("saguaro-qwen4-test.log", CLIENT_LOG)

    def tearDown(self):
        for t in (self.turns, self.client):
            t.cleanup()

    def test_records_pair_by_conversation(self):
        recs = AG.read_turns(self.turns.path)
        self.assertEqual(len(recs), 11)                           # the bench turn is out
        gaps, stats = AG.gaps_from_records(recs, {}, None)
        self.assertEqual(sorted(g.gap for g in gaps), [7.0, 32.0, 90.0, 95.0])
        self.assertEqual(stats["convs"], 5)
        self.assertEqual(stats["unattributable"], 1)              # the conversation-less record
        self.assertEqual(stats["negative"], 1)                    # conversation 4's next arrives before the end

    def test_client_kinds_join_the_new_conversation_lines(self):
        recs = AG.read_turns(self.turns.path)
        kinds = AG.read_client_log(self.client.path)
        self.assertEqual(kinds, {1: "opencode", 2: "hermes", 3: "web-ui"})
        gaps, _ = AG.gaps_from_records(recs, kinds, None)
        by_kind = {}
        for g in gaps:
            by_kind.setdefault(g.kind, []).append(g.gap)
        self.assertEqual(sorted(by_kind["opencode"]), [90.0])
        self.assertEqual(sorted(by_kind["hermes"]), [32.0])
        self.assertEqual(sorted(by_kind["web-ui"]), [7.0])
        # conversation 5's record (no client line names it) falls back to its route
        self.assertEqual(sorted(by_kind["api/openai"]), [95.0])

    def test_family_comes_from_the_model_field(self):
        recs = AG.read_turns(self.turns.path)
        gaps, _ = AG.gaps_from_records(recs, {}, None)
        fams = {g.family for g in gaps}
        self.assertIn("qwen4", fams)
        self.assertIn("deepseek", fams)

    def test_finish_filter(self):
        recs = AG.read_turns(self.turns.path)
        text = json.dumps({"schema": 1, "time": epoch(0), "end": epoch(2), "source": "server", "model": "qwen4",
                           "conversation": 9, "api": "openai", "finish": "length"})
        recs.append(json.loads(text))
        recs.append(json.loads(turn(9, epoch(100), epoch(110), finish="stop")))
        gaps, _ = AG.gaps_from_records(recs, {}, {"stop"})
        self.assertEqual([g.gap for g in gaps if g.end == epoch(2)], [])      # the length-ended turn is out
        gaps, _ = AG.gaps_from_records(recs, {}, None)
        self.assertEqual([g.gap for g in gaps if g.end == epoch(2)], [98.0])

    def test_main_with_client_log(self):
        out = io.StringIO()
        with redirect_stdout(out):
            rc = AG.main([str(self.turns.path), "--client-log", str(self.client.path)])
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("opencode", text)
        self.assertIn("hermes", text)
        self.assertIn("client kinds joined for 3 conversation(s)", text)

    def test_second_input_pools_with_the_first(self):
        other = TempFile("deepseek-turns.jsonl", "\n".join([
            turn(1, epoch(0), epoch(10), model="deepseek-v41-flash", api="openai"),
            turn(1, epoch(40), epoch(50), model="deepseek-v41-flash", api="openai"),
            "",
        ]))
        try:
            out = io.StringIO()
            with redirect_stdout(out):
                rc = AG.main([str(self.turns.path), str(other.path), "--json"])
            self.assertEqual(rc, 0)
            d = json.loads(out.getvalue())
            self.assertEqual(len(d["inputs"]), 2)
            self.assertEqual(d["pooled"]["pooled"]["n"], 5)          # the first file's four gaps + the second's one
            fams = d["pooled"]["by_family"]
            self.assertEqual(fams["qwen4"]["n"], 3)                  # conv 1, 3, 5 of the first file
            self.assertEqual(fams["deepseek"]["n"], 2)               # conv 2 of the first + the second file's one
            self.assertGreaterEqual(d["proposed_recent_s"], d["pooled"]["pooled"]["p90"])
        finally:
            other.cleanup()

    def test_a_refused_input_does_not_stop_the_rest(self):
        untagged = TempFile("untagged.log", UNTAGGED_LOG)
        err = io.StringIO()
        out = io.StringIO()
        try:
            with redirect_stdout(out), redirect_stderr(err):
                rc = AG.main([str(untagged.path), str(self.turns.path), "--json"])
            self.assertEqual(rc, 0)
            self.assertIn("carrying a conversation identity", err.getvalue())
            self.assertEqual(json.loads(out.getvalue())["pooled"]["pooled"]["n"], 4)
            self.assertEqual(len(json.loads(out.getvalue())["failures"]), 1)
        finally:
            untagged.cleanup()

    def test_jsonl_positional_is_the_records(self):
        out = io.StringIO()
        with redirect_stdout(out):
            rc = AG.main([str(self.turns.path)])
        self.assertEqual(rc, 0)
        self.assertIn("turn records", out.getvalue())

    def test_empty_records_refused(self):
        empty = TempFile("empty.jsonl", "")
        try:
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                rc = AG.main([str(empty.path)])
            self.assertEqual(rc, 2)
        finally:
            empty.cleanup()

    def test_window_from_the_newest_end(self):
        # every record here is on 2026-12-01 and the newest gap ends at +20 s: a 0.0001-day window (8.6 s) keeps
        # only that one, the full default keeps all four
        out = io.StringIO()
        with redirect_stdout(out):
            AG.main([str(self.turns.path), "--days", "0.0001", "--json"])
        d = json.loads(out.getvalue())
        self.assertEqual(d["pooled"]["pooled"]["n"], 1)
        out2 = io.StringIO()
        with redirect_stdout(out2):
            AG.main([str(self.turns.path), "--json"])
        self.assertEqual(json.loads(out2.getvalue())["pooled"]["pooled"]["n"], 4)


if __name__ == "__main__":
    unittest.main()