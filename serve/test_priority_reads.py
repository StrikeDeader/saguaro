"""serve/test_priority_reads.py - P4 steps 1 and 4: a third level "high" end to end, and per-priority metrics.

The queue's three levels (high / normal / low) and their API field, header and per-key map already existed
(R122, 1.2.5); what step 1 adds is the model-id suffix an agent can set when it cannot set a request field:
"<model>:high" / ":normal" / ":low" carries the queue level on the model id (opencode's provider config, an
OpenAI-compatible client pointed at a model id).  These are the CPU tests for that: the suffix parse, the request
rewrite, and where the level it names sits in the precedence body > header > model-id > key > config.  Step 4 adds
the per-priority metrics (the bucket reads tok/s / read time / waits off its sums) so the 8-agent test can split
the night's tally by priority.

    /opt/llm/saguaro/.venv/bin/python -m unittest serve.test_priority_reads -v
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import time
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]

from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (  # noqa: E402
    ByteTokenizer, MockEngine, RequestStat, Service, serve,
    apply_model_priority, model_priority_suffix, priority_reads_on, queue_wait_ms,
    prio_bucket, prio_log, prio_note, prio_rate,
    PRIORITY_HIGH, PRIORITY_NORMAL, PRIORITY_LOW,
)

CTX = 4096


def svc() -> Service:
    tok = ByteTokenizer()
    return Service(MockEngine(tok, "</think>\n\nhello", max_context=CTX), tok,
                   ChatTemplate(ROOT / "serve/chat_template.jinja"))


class PrioReadsOn(unittest.TestCase):
    """SAGUARO_PRIORITY_READS on for the duration of each test.  P4-wire (F3/G) put the model-id level suffix, the
    done: prio= tag and the /metrics totals.by_priority behind the flag, so the tests that exercise them turn it on
    here (the flag is read live from the environment at each decision, and unittest runs the tests one at a time, so
    a per-test set/restore is exact)."""

    def setUp(self):
        super().setUp()
        self._saved_reads = os.environ.get("SAGUARO_PRIORITY_READS")
        os.environ["SAGUARO_PRIORITY_READS"] = "1"

    def tearDown(self):
        if self._saved_reads is None:
            os.environ.pop("SAGUARO_PRIORITY_READS", None)
        else:
            os.environ["SAGUARO_PRIORITY_READS"] = self._saved_reads
        super().tearDown()


class ModelSuffix(unittest.TestCase):
    def test_each_level_off_the_id(self):
        self.assertEqual(model_priority_suffix("glm-5.3-flash:high"), ("glm-5.3-flash", PRIORITY_HIGH))
        self.assertEqual(model_priority_suffix("glm-5.3-flash:low"), ("glm-5.3-flash", PRIORITY_LOW))
        self.assertEqual(model_priority_suffix("glm-5.3-flash:normal"), ("glm-5.3-flash", PRIORITY_NORMAL))

    def test_case_insensitive(self):
        self.assertEqual(model_priority_suffix("Qwen3.8:HIGH")[1], PRIORITY_HIGH)
        self.assertEqual(model_priority_suffix("qwen:Low")[1], PRIORITY_LOW)

    def test_latest_is_not_a_priority(self):
        # ":latest" belongs to the model matcher, not to the queue level: the name and its absence of a level stand.
        self.assertEqual(model_priority_suffix("glm:latest"), ("glm:latest", None))
        self.assertEqual(model_priority_suffix("glm"), ("glm", None))
        self.assertEqual(model_priority_suffix(""), ("", None))
        self.assertEqual(model_priority_suffix(None), ("", None))

    def test_unknown_suffix_is_left_alone(self):
        # only the three words are read; anything else stays part of the model name (a quant or a tag).
        self.assertEqual(model_priority_suffix("glm:urgent"), ("glm:urgent", None))
        self.assertEqual(model_priority_suffix("glm:latest:high"), ("glm:latest", PRIORITY_HIGH))


class ApplyModelPriority(unittest.TestCase):
    def test_it_rewrites_the_model_and_stashes_the_level(self):
        req = {"model": "glm:high", "messages": []}
        self.assertEqual(apply_model_priority(req), PRIORITY_HIGH)
        self.assertEqual(req["model"], "glm")               # the loaded model still matches the bare name
        self.assertEqual(req["_priority_model"], PRIORITY_HIGH)

    def test_nothing_to_strip(self):
        req = {"model": "glm", "messages": []}
        self.assertIsNone(apply_model_priority(req))
        self.assertEqual(req, {"model": "glm", "messages": []})   # untouched

    def test_idempotent(self):
        req = {"model": "glm:low", "messages": []}
        apply_model_priority(req)
        req["model"] = "glm"                                # a later route re-runs it on the cleaned request
        self.assertEqual(apply_model_priority(req), PRIORITY_LOW)   # the level it found stays
        self.assertEqual(req["model"], "glm")               # and the name is not chopped twice

    def test_absent_model(self):
        self.assertIsNone(apply_model_priority({"messages": []}))
        self.assertIsNone(apply_model_priority({"model": None}))
        self.assertIsNone(apply_model_priority(None))


class Precedence(PrioReadsOn):
    """body "priority" > X-Saguaro-Priority header > a "glm:high" model id > the key's default > the config's
    default > normal; then the key's ceiling caps whatever came of it.  (P4-wire: the model-id level is behind
    SAGUARO_PRIORITY_READS, so these run with the flag on - PrioReadsOn.)"""

    def setUp(self):
        super().setUp()
        self.svc = svc()

    def test_model_id_beats_key_and_config(self):
        req = {"model": "glm:high", "messages": [], "_key_priority": PRIORITY_LOW}
        self.svc.check_request(req)
        self.assertEqual(req["_priority"], PRIORITY_HIGH)          # the model id beats the key's default

    def test_header_beats_model_id(self):
        req = {"model": "glm:high", "messages": [], "_priority_header": "low"}
        self.svc.check_request(req)
        self.assertEqual(req["_priority"], PRIORITY_LOW)           # the header beats the model id

    def test_body_beats_model_id(self):
        req = {"model": "glm:low", "messages": [], "priority": "high"}
        self.svc.check_request(req)
        self.assertEqual(req["_priority"], PRIORITY_HIGH)          # the body beats the model id

    def test_model_id_strips_before_the_match(self):
        # check_request takes the suffix off so the loaded model still matches the id the client sent.
        req = {"model": "glm:high", "messages": []}
        self.svc.check_request(req)
        self.assertEqual(req["model"], "glm")
        self.assertEqual(req["_priority"], PRIORITY_HIGH)

    def test_ceiling_caps_a_model_high(self):
        req = {"model": "glm:high", "messages": [], "_key_max_priority": PRIORITY_LOW}
        self.svc.check_request(req)
        self.assertEqual(req["_priority"], PRIORITY_LOW)           # a ceiling caps a model-id "high" too

    def test_no_suffix_is_unchanged(self):
        req = {"model": "glm", "messages": []}
        self.svc.check_request(req)
        self.assertEqual(req["_priority"], PRIORITY_NORMAL)

    # nits-g4-141 C6 (p4-priority-reads-wire N2): the chain's adjacent links the tests above left open.  They
    # pinned body/header against the model id and the model id against the key, but never the top link (body
    # against the header - both present at once), never key against config, and never the config default at all
    # (priority_default was set by no test, so server.py's `self.priority_default` branch was uncovered).  With
    # these the whole order body > header > model-id > key > config > normal has a unit test per link.
    def test_body_beats_header(self):
        req = {"model": "glm", "messages": [], "priority": "high", "_priority_header": "low"}
        self.svc.check_request(req)
        self.assertEqual(req["_priority"], PRIORITY_HIGH)          # the body wins over the header, both present

    def test_key_beats_config(self):
        req = {"model": "glm", "messages": [], "_key_priority": PRIORITY_HIGH}
        self.svc.priority_default = PRIORITY_LOW
        self.svc.check_request(req)
        self.assertEqual(req["_priority"], PRIORITY_HIGH)          # the key's default beats the config's

    def test_config_default_is_the_floor(self):
        req = {"model": "glm", "messages": []}
        self.svc.priority_default = PRIORITY_HIGH
        self.svc.check_request(req)
        self.assertEqual(req["_priority"], PRIORITY_HIGH)          # a request naming no level runs at the config's, not normal


class PriorityReadsFlag(unittest.TestCase):
    def test_default_off(self):
        self.assertFalse(priority_reads_on({}))

    def test_on_words(self):
        for v in ("1", "on", "TRUE", "yes", " On "):
            self.assertTrue(priority_reads_on({"SAGUARO_PRIORITY_READS": v}), v)

    def test_off_words(self):
        for v in ("0", "off", "false", "no", "", "  "):
            self.assertFalse(priority_reads_on({"SAGUARO_PRIORITY_READS": v}), v)


class PrioMetrics(unittest.TestCase):
    """P4 step 4: per-priority tok/s, read time and waits, read off the bucket's SUMS."""

    def test_rates_off_the_sums(self):
        b = prio_bucket()
        prio_note(b, 100, 2000.0, 600, 400.0, 120.0)      # 100 out over 2 s decode, 600 read over 0.4 s, one wait
        r = prio_rate(b)
        self.assertEqual(r["decode_tok_s"], 50.0)         # 100 / 2.0 s
        self.assertEqual(r["read_tok_s"], 1500.0)         # 600 / 0.4 s
        self.assertEqual(r["wait_ms_mean"], 120)

    def test_two_requests_sum(self):
        b = prio_bucket()
        prio_note(b, 100, 1000.0, 200, 100.0, None)       # no wait recorded
        prio_note(b, 100, 1000.0, 200, 100.0, None)
        r = prio_rate(b)
        self.assertEqual((r["requests"], r["output_tokens"], r["decode_tok_s"]), (2, 200, 100.0))
        self.assertIsNone(r["wait_ms_mean"])              # nothing waited: no mean

    def test_none_figures_count_as_zero(self):
        b = prio_bucket()
        prio_note(b, None, None, None, None, None)        # a request that reported nothing
        self.assertEqual(b["requests"], 1)
        self.assertIsNone(prio_rate(b)["decode_tok_s"])   # no time to divide by

    def test_wait_none_is_not_a_wait(self):
        b = prio_bucket()
        prio_note(b, 1, 1.0, 1, 1.0, None)
        self.assertEqual(b["waits"], 0)
        prio_note(b, 1, 1.0, 1, 1.0, 50.0)
        self.assertEqual((b["waits"], b["wait_ms"]), (1, 50.0))

    def test_log_splits_three_levels(self):
        by = {"high": prio_bucket(), "normal": prio_bucket(), "low": prio_bucket()}
        prio_note(by["high"], 90, 3000.0, 10, 100.0, None)
        prio_note(by["low"], 9, 3000.0, 10, 100.0, None)
        line = prio_log(by)
        self.assertTrue(line.startswith("priority tally - high:"))
        self.assertIn("high:", line) and self.assertIn("normal:", line) and self.assertIn("low:", line)
        self.assertIn("30.0 tok/s", line)                 # 90/3.0 s for high; 3.0 for low

    def test_service_note_prio_buckets_by_level(self):
        s = svc()
        self.assertEqual(set(s.prio_stats), {"high", "normal", "low"})
        s._note_prio(PRIORITY_HIGH, 100, 2000.0, 600, 400.0, 120.0)
        s._note_prio(PRIORITY_LOW, 50, 1000.0, 100, 200.0)          # no wait
        self.assertEqual(prio_rate(s.prio_stats["high"])["decode_tok_s"], 50.0)
        self.assertEqual(s.prio_stats["high"]["requests"], 1)
        self.assertEqual(s.prio_stats["low"]["requests"], 1)
        self.assertEqual(s.prio_stats["high"]["waits"], 1)
        self.assertEqual(s.prio_stats["low"]["waits"], 0)

    def test_note_prio_unknown_level_is_normal(self):
        s = svc()
        s._note_prio(99, 10, 100.0, 5, 50.0)              # a level outside the three (never resolved)
        self.assertEqual(s.prio_stats["normal"]["requests"], 1)
        self.assertEqual(s.prio_stats["high"]["requests"], 0)


class QueueWait(unittest.TestCase):
    """Review F1: the wait the tally books is the QUEUE wait - the FIFO entry (`queued_at`) to the engine take
    (`started`) - never `engine_t0`, the read leg's clock, which is re-based on every resumed read leg."""

    def test_entry_to_take_is_the_wait(self):
        s = RequestStat()
        s.queued_at, s.started, s.engine_t0 = 100.0, 103.5, 103.6   # 3.5 s in the queue; its read leg opens after
        self.assertEqual(queue_wait_ms(s), 3500.0)

    def test_engine_t0_does_not_move_it(self):
        # a read paused and resumed far from its take: the queue wait stands, the read-leg clock would book minutes
        s = RequestStat()
        s.queued_at, s.started, s.engine_t0 = 100.0, 100.25, 140.0
        self.assertAlmostEqual(queue_wait_ms(s), 250.0)

    def test_no_take_no_wait(self):
        s = RequestStat()
        s.queued_at = 100.0                               # queued but never taken (a cancel while waiting)
        self.assertIsNone(queue_wait_ms(s))
        s.started = s.queued_at                           # not strictly after the entry: no wait to book
        self.assertIsNone(queue_wait_ms(s))


class MetricsSnapshot(PrioReadsOn):
    """Review F5: the GET /metrics totals snapshot carries the buckets (the helper tests above never went
    through `metrics()`).  P4-wire (F3): by_priority is behind SAGUARO_PRIORITY_READS, so this runs with the flag
    on (PrioReadsOn)."""

    def test_totals_carry_by_priority(self):
        s = svc()
        s._note_prio(PRIORITY_HIGH, 100, 2000.0, 600, 400.0, 120.0)
        by = s.metrics()["totals"]["by_priority"]
        self.assertEqual(set(by), {"high", "normal", "low"})
        self.assertEqual(by["high"]["requests"], 1)
        self.assertEqual(by["high"]["wait_ms_mean"], 120)
        self.assertEqual(by["normal"]["requests"], 0)
        self.assertIsNone(by["normal"]["wait_ms_mean"])   # nothing waited: no mean, not zero


class HttpWiring(PrioReadsOn):
    """Review F5: the wiring the helper tests do not reach, over a real socket - the handler-level model-id strip
    on the chat routes, the `prio=` tag on the `done:` line, and the /metrics `by_priority` tally of a request
    that came in as "<model>:HIGH".  P4-wire (F3/G) put all three behind SAGUARO_PRIORITY_READS, so this runs with
    the flag on (PrioReadsOn); HttpWiringOff below is its byte-identical-OFF counterpart."""

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.svc = Service(MockEngine(cls.tok, "</think>\n\nhello there", max_context=CTX), cls.tok,
                          ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def test_a_suffixed_id_runs_stripped_and_is_booked_high(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            req = urllib.request.Request(
                self.base + "/v1/chat/completions",
                data=json.dumps({"model": "m:HIGH", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                out = json.loads(r.read())
            self.assertIn("choices", out)                 # the loaded model answered: the id still matched, stripped
            deadline = time.time() + 5                    # the done: line is written in the handler's finally
            while "prio=" not in buf.getvalue() and time.time() < deadline:
                time.sleep(0.05)
        line = buf.getvalue()
        self.assertIn("done:", line)
        self.assertIn("prio=high", line)                  # the model-id suffix, not the normal default
        by = None
        deadline = time.time() + 5                        # (/metrics: the tally the night's split reads)
        while time.time() < deadline:
            with urllib.request.urlopen(self.base + "/metrics", timeout=15) as r:
                by = json.loads(r.read())["totals"]["by_priority"]
            if by["high"]["requests"]:
                break
            time.sleep(0.05)
        self.assertEqual(by["high"]["requests"], 1)       # booked at the level the suffix asked for
        self.assertEqual(by["normal"]["requests"], 0)
        self.assertEqual(by["high"]["waits"], 1)          # its queue wait booked too (F1: entry to take)


class PrioReadsOff(unittest.TestCase):
    """P4-wire (F3/G): with SAGUARO_PRIORITY_READS OFF - the default - the model-id level suffix is not read and
    /metrics carries no by_priority, so the OFF path is exactly the base's (byte-identical).  The flag is read live
    from the environment; these tests pin it off explicitly (a prior test may have set it)."""

    def setUp(self):
        super().setUp()
        self._saved_reads = os.environ.get("SAGUARO_PRIORITY_READS")
        os.environ.pop("SAGUARO_PRIORITY_READS", None)

    def tearDown(self):
        if self._saved_reads is None:
            os.environ.pop("SAGUARO_PRIORITY_READS", None)
        else:
            os.environ["SAGUARO_PRIORITY_READS"] = self._saved_reads
        super().tearDown()

    def test_model_suffix_is_left_alone_when_off(self):
        s = svc()
        req = {"model": "glm:high", "messages": []}
        s.check_request(req)
        self.assertEqual(req["model"], "glm:high")            # the suffix is part of the name, not stripped
        self.assertNotIn("_priority_model", req)              # no level read off the id
        self.assertEqual(req["_priority"], PRIORITY_NORMAL)   # the default, as before P4

    def test_body_priority_still_works_when_off(self):
        # the body's priority is R122, not P4: it is read whatever the flag says (only the model-id suffix is gated)
        s = svc()
        req = {"model": "glm", "messages": [], "priority": "high"}
        s.check_request(req)
        self.assertEqual(req["_priority"], PRIORITY_HIGH)

    def test_no_by_priority_when_off(self):
        s = svc()
        s._note_prio(PRIORITY_HIGH, 100, 2000.0, 600, 400.0, 120.0)   # the bucket still fills internally...
        totals = s.metrics()["totals"]
        self.assertNotIn("by_priority", totals)              # ...but /metrics carries no key while it is off


class HttpWiringOff(unittest.TestCase):
    """P4-wire (F3/G): the byte-identical-OFF counterpart of HttpWiring, over a real socket with the flag off - a
    "<model>:HIGH" id reaches the matcher unstripped, the done: line carries no prio= tag, and /metrics carries no
    by_priority (the loaded model still answers: the name matches no installed model, as it always did)."""

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.svc = Service(MockEngine(cls.tok, "</think>\n\nhello there", max_context=CTX), cls.tok,
                          ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def setUp(self):
        super().setUp()
        self._saved_reads = os.environ.get("SAGUARO_PRIORITY_READS")
        os.environ.pop("SAGUARO_PRIORITY_READS", None)      # off for the whole test

    def tearDown(self):
        if self._saved_reads is None:
            os.environ.pop("SAGUARO_PRIORITY_READS", None)
        else:
            os.environ["SAGUARO_PRIORITY_READS"] = self._saved_reads
        super().tearDown()

    def test_a_suffixed_id_is_unstripped_and_untagged_when_off(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            req = urllib.request.Request(
                self.base + "/v1/chat/completions",
                data=json.dumps({"model": "m:HIGH", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                out = json.loads(r.read())
            self.assertIn("choices", out)                 # the loaded model answered (the name matches nothing)
            deadline = time.time() + 5
            while "done:" not in buf.getvalue() and time.time() < deadline:
                time.sleep(0.05)
        line = buf.getvalue()
        self.assertIn("done:", line)
        self.assertNotIn("prio=", line)                   # no tag while the flag is off: the base's line
        with urllib.request.urlopen(self.base + "/metrics", timeout=15) as r:
            totals = json.loads(r.read())["totals"]
        self.assertNotIn("by_priority", totals)           # no key while the flag is off


if __name__ == "__main__":
    unittest.main()
