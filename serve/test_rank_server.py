"""serve/test_rank_server.py - P5 item 4's server side (PLAN-p5-ranks step 3; SPEC SCHED-4, ref/DECISIONS.md
D-018/D-035): the principal's ceiling (the run config's "rank_ceiling", a key's "max_rank", the default 5), the
lowering-only rank (the body's "rank", the X-Saguaro-Rank header, the body winning), refusing a raise (a higher
ask is clamped to the ceiling and logged, one line per key), and the 400s (a bad value of either).  Against a
real Service (the test_priority harness: MockEngine + ByteTokenizer + the real chat template), CPU only - no
engine, no GPU.

    python -m unittest serve.test_rank_server -v
"""
from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import ranks                                                   # noqa: E402
from serve.frontend import ChatTemplate                                   # noqa: E402
from serve.server import (ByteTokenizer, MockEngine, Service,            # noqa: E402
                          key_entries, rank_ceiling_setting)
from serve.test_fair import ROOT                                          # noqa: E402


class ParseRank(unittest.TestCase):
    def test_an_int_in_0_to_9_is_kept(self):
        for r in range(10):
            self.assertEqual(ranks.parse_rank(r), r)

    def test_a_numeric_string_is_read(self):
        self.assertEqual(ranks.parse_rank("3"), 3)
        self.assertEqual(ranks.parse_rank(" 7 "), 7)
        self.assertEqual(ranks.parse_rank("0"), 0)

    def test_a_bool_is_refused(self):
        for bad in (True, False):
            with self.assertRaises(ValueError):
                ranks.parse_rank(bad)

    def test_a_fraction_is_refused_never_truncated(self):
        for bad in (3.5, "3.5", 2.0, "2.0"):
            with self.assertRaises(ValueError):
                ranks.parse_rank(bad)

    def test_out_of_range_is_refused(self):
        for bad in (-1, 10, 99, "-1", "10"):
            with self.assertRaises(ValueError):
                ranks.parse_rank(bad)

    def test_nothing_else_is_a_rank(self):
        for bad in (None, [], {}, "x", "", "  "):
            with self.assertRaises(ValueError):
                ranks.parse_rank(bad)

    def test_the_error_names_the_field(self):
        with self.assertRaises(ValueError) as cm:
            ranks.parse_rank("high", "X-Saguaro-Rank header")
        self.assertIn("X-Saguaro-Rank header", str(cm.exception))


class RankCeilingSetting(unittest.TestCase):
    def test_absent_is_none_the_default_5_stands(self):
        self.assertIsNone(rank_ceiling_setting({}))
        self.assertIsNone(rank_ceiling_setting(None))
        self.assertEqual(ranks.CEILING_DEFAULT, 5)

    def test_a_ceiling_in_0_to_9_is_read(self):
        self.assertEqual(rank_ceiling_setting({"rank_ceiling": 8}), 8)
        self.assertEqual(rank_ceiling_setting({"rank_ceiling": "2"}), 2)
        self.assertEqual(rank_ceiling_setting({"rank_ceiling": 0}), 0)

    def test_a_bad_ceiling_refuses_to_start(self):
        for bad in ({"rank_ceiling": "high"}, {"rank_ceiling": 3.5}, {"rank_ceiling": 10}, {"rank_ceiling": -1}):
            with self.assertRaises(SystemExit):
                rank_ceiling_setting(bad)


class KeyEntriesRank(unittest.TestCase):
    def test_a_key_may_carry_its_own_ceiling(self):
        e = key_entries([{"key": "k1", "max_rank": 2, "name": "agents"}])
        self.assertEqual(e[0]["max_rank"], 2)
        self.assertEqual(e[0]["name"], "agents")

    def test_a_plain_key_carries_none(self):
        e = key_entries("k1,k2")
        self.assertTrue(all(x["max_rank"] is None for x in e))
        self.assertEqual(set(key_entries([{"key": "k"}])[0]),
                         {"key", "priority", "max_priority", "max_rank", "name"})

    def test_a_bad_ceiling_is_a_startup_error(self):
        for bad in ("high", 3.5, 10, -1, True):
            with self.assertRaises(ValueError):
                key_entries([{"key": "k1", "max_rank": bad}])


class CheckRequestRank(unittest.TestCase):
    """Service.check_request's rank block: the body's "rank", else the X-Saguaro-Rank header (the body wins),
    else the default 5 - under the principal's ceiling (the key's "max_rank", else the run config's, else 5)."""

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "ok")
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))

    def rank_of(self, req):
        self.svc.check_request(req)
        return req["_rank"]

    def test_a_request_that_names_no_rank_runs_at_the_default_5(self):
        self.assertEqual(self.rank_of({}), 5)

    def test_a_lower_rank_is_kept(self):
        self.assertEqual(self.rank_of({"rank": 2}), 2)
        self.assertEqual(self.rank_of({"rank": 0}), 0)

    def test_the_header_lowers_it_too(self):
        self.assertEqual(self.rank_of({"_rank_header": "3"}), 3)

    def test_the_body_wins_over_the_header(self):
        self.assertEqual(self.rank_of({"rank": 2, "_rank_header": "4"}), 2)

    def test_a_raise_above_the_ceiling_is_refused_and_clamped(self):
        self.svc.rank_ceiling = 3
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            self.assertEqual(self.rank_of({"rank": 8}), 3)
        self.assertIn("rank 8 asked, kept to the ceiling 3", log.getvalue())

    def test_a_lower_rank_under_a_lower_ceiling_is_kept(self):
        self.svc.rank_ceiling = 3
        self.assertEqual(self.rank_of({"rank": 2}), 2)

    def test_the_key_ceiling_caps_what_the_body_asks(self):
        self.assertEqual(self.rank_of({"rank": 5, "_key_max_rank": 2}), 2)
        self.assertEqual(self.rank_of({"rank": 1, "_key_max_rank": 2}), 1)

    def test_the_key_ceiling_is_the_principals_own(self):
        # (the key's "max_rank" IS the principal's ceiling - the run config's is the default when it names none)
        self.svc.rank_ceiling = 3
        self.assertEqual(self.rank_of({"rank": 8, "_key_max_rank": 8}), 8)

    def test_a_bad_rank_is_a_400(self):
        for bad in ({"rank": "high"}, {"rank": 3.5}, {"rank": True}, {"rank": 10}, {"rank": -1}):
            with self.assertRaises(ValueError):
                self.svc.check_request(bad)

    def test_a_bad_header_is_a_400(self):
        for bad in ({"_rank_header": "x"}, {"_rank_header": "3.5"}, {"_rank_header": "10"}):
            with self.assertRaises(ValueError):
                self.svc.check_request(bad)

    def test_the_clamp_is_logged_once_per_key(self):
        self.svc.rank_ceiling = 3
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            self.rank_of({"rank": 8, "_key_label": "agents"})
            self.rank_of({"rank": 7, "_key_label": "agents"})     # the same key: no second line
            self.rank_of({"rank": 9, "_key_label": "browser"})    # another key: its own line
            self.rank_of({"rank": 6})                             # no key: the server's own ceiling, said so
        text = log.getvalue()
        self.assertEqual(text.count("for key 'agents'"), 1)
        self.assertIn("for key 'browser'", text)
        self.assertIn("no key: the server's rank ceiling", text)

    def test_the_priority_cap_and_the_ranks_do_not_hide_each_other(self):
        # (a key capped on its priority still gets its rank's line - the two once-per-key sets are separate)
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            self.svc._note_priority_cap("agents", 2, 1)           # the priority's own line
            self.rank_of({"rank": 8, "_key_label": "agents", "_key_max_rank": 3})
        text = log.getvalue()
        self.assertIn("priority high asked", text)
        self.assertIn("rank 8 asked, kept to the ceiling 3 for key 'agents'", text)


class CheckRequestLegacyRank(unittest.TestCase):
    """rank-share-141 (D-018's old-class map): when the request names no rank, its queue level names it -
    high / normal / low map to 8 / 5 / 2 (ranks.LEGACY_RANKS).  An explicit rank is never remapped; the
    principal's ceiling clamps the derived rank like any ask (SCHED-4)."""

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "ok")
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))

    def rank_of(self, req):
        self.svc.check_request(req)
        return req["_rank"]

    def test_high_maps_to_8(self):
        self.svc.rank_ceiling = 8   # (the run's ceiling authorises rank 8; at the default 5 the map's 8 is
        self.assertEqual(self.rank_of({"priority": "high"}), 8)   # (clamped - the test below pins that case)

    def test_low_maps_to_2(self):
        self.assertEqual(self.rank_of({"priority": "low"}), 2)

    def test_normal_maps_to_the_default_5(self):
        self.assertEqual(self.rank_of({"priority": "normal"}), 5)
        self.assertEqual(self.rank_of({}), 5)   # (no level named either: the run's default normal)

    def test_the_header_level_maps_too(self):
        self.svc.rank_ceiling = 9
        self.assertEqual(self.rank_of({"_priority_header": "high"}), 8)
        self.assertEqual(self.rank_of({"_priority_header": "low"}), 2)

    def test_an_explicit_rank_is_never_remapped(self):
        self.svc.rank_ceiling = 9
        self.assertEqual(self.rank_of({"priority": "high", "rank": 3}), 3)
        self.assertEqual(self.rank_of({"priority": "low", "rank": 4}), 4)
        self.assertEqual(self.rank_of({"priority": "high", "_rank_header": "4"}), 4)

    def test_the_ceiling_clamps_the_mapped_rank(self):
        self.svc.rank_ceiling = 5
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            self.assertEqual(self.rank_of({"priority": "high"}), 5)
        self.assertIn("rank 8 from the queue level, kept to the ceiling 5", log.getvalue())

    def test_the_key_ceiling_clamps_the_mapped_rank(self):
        self.assertEqual(self.rank_of({"priority": "high", "_key_max_rank": 6}), 6)
        self.assertEqual(self.rank_of({"priority": "low", "_key_max_rank": 1}), 1)

    def test_a_capped_level_maps_at_its_cap(self):
        # (the priority cap runs first: a key capped at normal maps its request at 5)
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            self.assertEqual(self.rank_of({"priority": "high", "_key_max_priority": 1}), 5)


if __name__ == "__main__":
    unittest.main()