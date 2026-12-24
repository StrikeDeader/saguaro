"""serve/test_expert_counters.py - PLAN-migration P5 item 8 (SPEC SCHED-7 / OBS-3): the per-rank expert counters.

The counters are the monotonic (reset-free) per-rank ledger of VRAM expert hits, misses and bytes moved, keyed by
rank; until P5 item 4 gives requests a rank every request counts under rank 5 (the ceiling's default).  They ride
/metrics ("expert_ranks" + "expert_totals") and /metrics/prometheus (saguaro_expert_*_total{rank}).

    python -m unittest serve.test_expert_counters -v

No GPU, no engine: the counters are units, and the /metrics side runs over a Service on a SimpleNamespace engine (the
test_mem_ledger MetricsSection pattern)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import expert_counters  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, RequestStat, Service  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MIB = 1024 * 1024


class RankOf(unittest.TestCase):
    def test_the_default_rank_is_5(self):
        self.assertEqual(expert_counters.DEFAULT_RANK, 5)

    def test_a_rank_in_0_to_9_is_kept(self):
        for r in range(10):
            self.assertEqual(expert_counters.rank_of(r), r)

    def test_a_missing_rank_is_the_default(self):
        self.assertEqual(expert_counters.rank_of(None), 5)

    def test_a_non_integer_rank_is_the_default(self):
        for bad in ("five", 3.5, [], {}):
            self.assertEqual(expert_counters.rank_of(bad), 5)

    def test_an_out_of_range_rank_is_the_default(self):
        for bad in (-1, 10, 99, -100):
            self.assertEqual(expert_counters.rank_of(bad), 5)


class ExpertCounters(unittest.TestCase):
    def test_the_counts_add_up_to_the_totals(self):
        # (the plan's first test: the per-rank counts add up to the existing totals - the snapshot's ranks sum to
        #  totals() for every figure, so the breakdown never loses or doubles an entry)
        c = expert_counters.ExpertCounters()
        c.record(3, hits=10, misses=2, nbytes=100)
        c.record(5, hits=20, misses=1, nbytes=200)
        c.record(None, hits=5, misses=5, nbytes=50)          # (no rank -> rank 5)
        snap, tot = c.snapshot(), c.totals()
        for field in ("hits", "misses", "bytes"):
            self.assertEqual(sum(row[field] for row in snap.values()), tot[field], field)
        self.assertEqual(tot, {"hits": 35, "misses": 8, "bytes": 350})

    def test_a_request_with_no_rank_counts_under_5(self):
        # (the plan's second test: a request with no rank counts under 5)
        c = expert_counters.ExpertCounters()
        counted_under = c.record_request({"hits": 7, "lookups": 10}, rank=None)
        self.assertEqual(counted_under, 5)
        self.assertEqual(c.snapshot()[5], {"hits": 7, "misses": 3, "bytes": 0})
        self.assertEqual(c.totals(), {"hits": 7, "misses": 3, "bytes": 0})

    def test_record_without_a_rank_counts_under_5(self):
        c = expert_counters.ExpertCounters()
        self.assertEqual(c.record(None, hits=1), 5)
        self.assertEqual(c.snapshot()[5]["hits"], 1)

    def test_record_request_pulls_the_figures_out_of_the_report(self):
        # (hits and lookups give the hits and the misses; file_mb is the bytes moved when no explicit bytes)
        c = expert_counters.ExpertCounters()
        c.record_request({"hits": 7, "lookups": 10, "file_mb": 2.0})
        self.assertEqual(c.snapshot()[5], {"hits": 7, "misses": 3, "bytes": 2 * MIB})

    def test_explicit_bytes_win_over_file_mb(self):
        c = expert_counters.ExpertCounters()
        c.record_request({"hits": 1, "lookups": 1, "bytes": 999, "file_mb": 2.0})
        self.assertEqual(c.snapshot()[5]["bytes"], 999)

    def test_a_report_with_no_hit_fields_counts_nothing(self):
        # (an engine that reported no expert cache: hits 0, lookups 0 - the entry stands, all zero)
        c = expert_counters.ExpertCounters()
        c.record_request({"generated": 5})
        self.assertEqual(c.totals(), {"hits": 0, "misses": 0, "bytes": 0})

    def test_a_non_dict_report_counts_nothing(self):
        c = expert_counters.ExpertCounters()
        c.record_request(None)
        self.assertEqual(c.totals(), {"hits": 0, "misses": 0, "bytes": 0})

    def test_the_misses_are_never_negative(self):
        # (lookups below hits - a malformed report - clamps the misses at 0, never a negative count)
        c = expert_counters.ExpertCounters()
        c.record_request({"hits": 10, "lookups": 4})
        self.assertEqual(c.snapshot()[5]["misses"], 0)

    def test_the_counters_are_monotonic(self):
        # (reset-free: a later reading is never smaller than an earlier one, for any rank and figure)
        c = expert_counters.ExpertCounters()
        before = c.snapshot()
        c.record(5, hits=3, misses=1, nbytes=10)
        c.record(0, hits=1)
        after = c.snapshot()
        for r in before:
            for field in before[r]:
                self.assertGreaterEqual(after[r][field], before[r][field], (r, field))
        self.assertEqual(after[5], {"hits": 3, "misses": 1, "bytes": 10})
        self.assertEqual(after[0], {"hits": 1, "misses": 0, "bytes": 0})

    def test_the_snapshot_carries_every_rank_0_to_9(self):
        c = expert_counters.ExpertCounters()
        self.assertEqual(sorted(c.snapshot()), list(range(10)))
        self.assertEqual(c.snapshot()[5], {"hits": 0, "misses": 0, "bytes": 0})

    def test_the_ledger_rows_are_only_the_ranks_with_a_count(self):
        c = expert_counters.ExpertCounters()
        self.assertEqual(c.ledger_rows(), [])
        c.record(5, hits=2, misses=1, nbytes=7)
        self.assertEqual(c.ledger_rows(), [(5, 2, 1, 7)])
        c.record(0, hits=1)
        self.assertEqual(c.ledger_rows(), [(0, 1, 0, 0), (5, 2, 1, 7)])   # (rank order)


class RequestStatHasNoRank(unittest.TestCase):
    def test_a_request_stat_carries_no_rank_so_it_counts_under_5(self):
        # (the wiring reads getattr(stat, "rank", None); until P5 item 4 a RequestStat has no rank, so the request
        #  counts under the default - this pins that assumption)
        self.assertIsNone(getattr(RequestStat(), "rank", None))


class MetricsExposure(unittest.TestCase):
    """The Service side: a Service over a SimpleNamespace engine (the test_mem_ledger MetricsSection pattern) at
    /metrics and /metrics/prometheus."""

    def service(self, info=None):
        eng = SimpleNamespace(max_context=4096, info=info or {}, vram=[], multi=0, batch=0, proc=None, progress=None,
                              stat=None, stat_history=[], turn_saves=None)
        return Service(eng, ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))

    def test_metrics_carries_the_ranks_and_the_totals(self):
        svc = self.service()
        svc.expert_counters.record_request({"hits": 7, "lookups": 10, "file_mb": 2.0})
        m = svc.metrics()
        json.dumps(m)                                    # (the section serialises into /metrics)
        self.assertEqual(m["expert_totals"], {"hits": 7, "misses": 3, "bytes": 2 * MIB})
        self.assertEqual(m["expert_ranks"][5], {"hits": 7, "misses": 3, "bytes": 2 * MIB})
        self.assertEqual(len(m["expert_ranks"]), 10)

    def test_metrics_before_any_request_is_all_zero(self):
        m = self.service().metrics()
        json.dumps(m)
        self.assertEqual(m["expert_totals"], {"hits": 0, "misses": 0, "bytes": 0})
        self.assertEqual(len(m["expert_ranks"]), 10)

    def test_prometheus_carries_the_per_rank_series(self):
        svc = self.service()
        svc.expert_counters.record_request({"hits": 7, "lookups": 10, "file_mb": 2.0})
        text = svc.prometheus()
        for name in ("saguaro_expert_hits_total", "saguaro_expert_misses_total", "saguaro_expert_bytes_total"):
            self.assertIn(f"# HELP {name}", text)
            self.assertIn(f"# TYPE {name} counter", text)
        self.assertIn('saguaro_expert_hits_total{rank="5"} 7', text)
        self.assertIn('saguaro_expert_misses_total{rank="5"} 3', text)
        self.assertIn('saguaro_expert_bytes_total{rank="5"} 2097152', text)

    def test_prometheus_has_no_expert_series_before_any_request(self):
        text = self.service().prometheus()
        self.assertNotIn("saguaro_expert_hits_total", text)
        self.assertNotIn("saguaro_expert_misses_total", text)
        self.assertNotIn("saguaro_expert_bytes_total", text)


if __name__ == "__main__":
    unittest.main()