"""serve/expert_counters.py - per-rank expert counters (PLAN-migration P5 item 8; SPEC SCHED-7 / OBS-3).

P5 ships per-rank counters on /metrics: VRAM expert hits and misses per rank, and the expert bytes moved (SCHED-7's
"expert copies"; OBS-3's "per-rank expert hits").  Ranks 0-9 arrive end to end in P5 item 4 (the Principal ceiling,
the X-Saguaro-Rank header, the rank-ordered queue, the engine RankPolicy); this module is item 8's side of that: the
counters and their exposure, keyed by rank, so that when item 4 lands the figures are already there to weight (S-7's
"build the weighting only on a measured gap" reads these).

Until item 4 lands no request carries a rank, so every request is counted at DEFAULT_RANK (5) - the rank the ceiling
defaults to.  A request that does carry one (once item 4 gives it) is counted under that rank; a request with no rank
- None, a non-integer, or one outside 0..9 - falls back to DEFAULT_RANK, never an error and never a drop: the
counters are a ledger, and a ledger does not lose an entry over a bad label.

The counters are monotonic (reset-free): they only ever grow, for the life of the server, and a later reading is
never smaller than an earlier one - the property SCHED-7's gap test needs (a per-rank hit rate compared across ranks
must not move under it).  They are a ledger in that sense: an append-only record per rank, exposed on /metrics.

The figures ride the engine's per-request report (the DONE / BDONE hit fields the drivers already parse into
engine.last): hits and lookups give the hits and the misses (lookups - hits, clamped at 0), and the bytes moved are
the engine's byte report for the request when it gives one (an explicit `bytes`, else its `file_mb` of expert blobs
read in MiB), else 0.  Nothing here touches the engine: it is the server-side tally of what the engine reported."""
from __future__ import annotations

import threading

DEFAULT_RANK = 5            # the rank every request counts under until P5 item 4 gives requests theirs
RANK_MIN, RANK_MAX = 0, 9   # ranks 0-9 (PLAN-migration P5 item 4)
RANKS = tuple(range(RANK_MIN, RANK_MAX + 1))
MIB = 1024 * 1024
FIELDS = ("hits", "misses", "bytes")


def _int(value, default=0) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        return default
    return n if n >= 0 else default


def rank_of(rank) -> int:
    """The rank a request counts under: `rank` when it is an integer in 0..9, else DEFAULT_RANK.  A missing rank, a
    non-integer (a string, a list, a fractional number such as 3.5), a bool or an out-of-range one is a fallback,
    never an error - the counters keep the entry under the default rather than truncate a bad label into a real rank."""
    if isinstance(rank, bool) or not isinstance(rank, (int, float)):
        return DEFAULT_RANK
    value = float(rank)
    if not value.is_integer():                 # 3.5 is not a rank; truncating it to 3 would misattribute the request
        return DEFAULT_RANK
    r = int(value)
    return r if RANK_MIN <= r <= RANK_MAX else DEFAULT_RANK


class ExpertCounters:
    """The monotonic per-rank expert ledger: hits, misses and bytes moved per rank, for the life of the server.

    One lock guards the table (the server answers requests on many threads); a reading is a copy, so /metrics never
    sees a half-updated rank.  `record` adds to one rank; `record_request` pulls a request's figures out of the
    engine's per-request report and adds them; `snapshot` is the per-rank table for /metrics and `totals` the sum
    across the ranks - the two agree by construction (the snapshot's ranks add up to the totals)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._by_rank = {r: {"hits": 0, "misses": 0, "bytes": 0} for r in RANKS}

    def record(self, rank, hits=0, misses=0, nbytes=0) -> int:
        """Add one request's expert figures to `rank`'s row (None / non-integer / out-of-range -> DEFAULT_RANK).
        Monotonic: the row only grows.  Returns the rank it counted under."""
        r = rank_of(rank)
        with self._lock:
            row = self._by_rank[r]
            row["hits"] += _int(hits)
            row["misses"] += _int(misses)
            row["bytes"] += _int(nbytes)
        return r

    def record_request(self, last, rank=None) -> int:
        """Count one finished request: its expert hits / misses / bytes out of the engine's per-request report `last`
        (the DONE / BDONE fields the drivers parse into engine.last), under `rank` (None -> DEFAULT_RANK).  A report
        with no hit fields counts nothing (an engine that reported no expert cache: hits 0, lookups 0)."""
        if not isinstance(last, dict):
            last = {}
        hits = _int(last.get("hits"))
        lookups = _int(last.get("lookups"))
        misses = max(0, lookups - hits)          # the asks the VRAM cache did not have (never negative)
        return self.record(rank, hits=hits, misses=misses, nbytes=_moved_bytes(last))

    def snapshot(self) -> dict:
        """/metrics' per-rank table: {rank: {"hits", "misses", "bytes"}} for every rank 0-9, in rank order.  A copy,
        so a reader never sees a rank mid-update."""
        with self._lock:
            return {r: dict(row) for r, row in sorted(self._by_rank.items())}

    def totals(self) -> dict:
        """The ledger's totals across every rank: {"hits", "misses", "bytes"}.  The snapshot's ranks add up to this -
        the invariant the per-rank breakdown is checked against."""
        with self._lock:
            return {f: sum(row[f] for row in self._by_rank.values()) for f in FIELDS}

    def ledger_rows(self) -> list:
        """One (rank, hits, misses, bytes) per rank that has any count, in rank order - the ledger's non-empty rows,
        for a Prometheus exposition (one sample per rank per figure)."""
        snap = self.snapshot()
        return [(r, row["hits"], row["misses"], row["bytes"])
                for r, row in snap.items() if any(row[f] for f in FIELDS)]


def _moved_bytes(last: dict) -> int:
    """The expert bytes a request moved, from the engine's report: an explicit `bytes` when it gives one, else its
    `file_mb` (the expert blobs read from file, in MiB) in bytes, else 0.  Never negative."""
    if "bytes" in last:
        return _int(last.get("bytes"))
    file_mb = last.get("file_mb")
    if file_mb is not None:
        try:
            return max(0, int(round(float(file_mb) * MIB)))
        except (TypeError, ValueError):
            return 0
    return 0