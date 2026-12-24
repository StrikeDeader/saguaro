"""serve/turn_record.py - the per-turn record: one JSON object per answered turn, the same fields for every engine
family (QFN's batch protocol, the GEN/STOP engines) and for --bench.  It is the machine-readable interface to a
turn's figures (GET /metrics/turns, the optional turns JSONL file, saguaro-bench.json); the engine log's prose
lines are not - they are reworded between releases.  Field list and meanings: docs/USING.md, "Per-turn records".

Schema 1.  A field the engine did not report is null, never a guess; a new field may be added within a schema
number, a renamed or re-meant one bumps it."""
from __future__ import annotations

import collections
import json
import threading
import time
from pathlib import Path

from serve import errors

SCHEMA = 1
RING = 1000                                     # the records GET /metrics/turns keeps, oldest dropped first

# every key of a record, in this order (a record always carries all of them; unknown = None)
# mode / tier (after slot): the engine's placement report for the turn (BPLACE, PLAN-p5-conv-identity item 5) - the
#  conversation's mode (continue / branch / new, the continuation match's answer) and the tier the prefix came from as
#  the placement saw it at intake (slot: the row's own held state served the prompt's start; none: a fresh read).
#  Both null for an engine that does not report a placement (every engine but QFN today) - never a guess.
FIELDS = ("schema", "time", "end", "source", "model", "config", "label", "request", "conversation", "slot", "mode",
          "tier", "api", "prompt_tokens", "reused_tokens", "read_tokens", "read_ms", "queue_ms", "restore_ms",
          "first_token_ms", "generated_tokens", "write_ms", "engine_generated", "engine_write_ms",
          "drafts_offered", "drafts_accepted", "draft_acceptance", "finish", "error")

_INT = {"slot", "prompt_tokens", "reused_tokens", "read_tokens", "generated_tokens", "engine_generated",
        "drafts_offered", "drafts_accepted"}
_MS = {"read_ms", "queue_ms", "restore_ms", "first_token_ms", "write_ms", "engine_write_ms"}


def _num(v, kind):
    if v is None or isinstance(v, bool):
        return None
    try:
        x = kind(v)
    except (TypeError, ValueError):
        return None
    if kind is float and x != x:                # (NaN: unknown)
        return None
    return x


def record(**kw) -> dict:
    """One turn's record: every FIELDS key present, numbers normalised (counts int, times ms rounded to 0.1,
    negative times and counts read as unknown), draft_acceptance worked out from the two counts when not given."""
    out = dict.fromkeys(FIELDS)
    unknown = set(kw) - set(FIELDS)
    if unknown:
        raise TypeError("not a turn record field: " + ", ".join(sorted(unknown)))
    out.update(kw)
    out["schema"] = SCHEMA
    for k in _INT:
        v = _num(out[k], float)
        out[k] = int(v) if v is not None and v >= 0 else None
    for k in _MS:
        v = _num(out[k], float)
        out[k] = round(v, 1) if v is not None and v >= 0 else None
    for k in ("time", "end"):
        v = _num(out[k], float)
        out[k] = round(v, 3) if v is not None else None
    if out["draft_acceptance"] is None and out["drafts_offered"]:
        out["draft_acceptance"] = round((out["drafts_accepted"] or 0) / out["drafts_offered"], 4)
    if out["error"] is not None:
        out["error"] = str(out["error"])[:2000]
    return out


def ms_between(t0, t1):
    """Milliseconds from t0 to t1 (time.time() seconds); None when either is unknown or they run backwards."""
    if t0 is None or t1 is None or t1 < t0:
        return None
    return (t1 - t0) * 1000.0


class TurnLog:
    """The server's ring of the last RING turn records, newest last, and - when a path is given - an append-only
    JSONL file of every record (one line each, flushed per record).  Thread-safe; add() never raises."""

    def __init__(self, size: int = RING, path: str | Path | None = None):
        self.ring = collections.deque(maxlen=max(1, int(size)))
        self.lock = threading.Lock()
        self.path = Path(path) if path else None
        self._file = None
        self._file_err = False

    def add(self, rec: dict) -> None:
        with self.lock:
            self.ring.append(rec)
            if self.path is None or self._file_err:
                return
            try:
                if self._file is None:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    self._file = open(self.path, "a", encoding="utf-8")
                self._file.write(json.dumps(rec, separators=(",", ":")) + "\n")
                self._file.flush()
            except OSError as e:                # (said once; the ring goes on, the answer is never touched)
                self._file_err = True
                print(f"[saguaro] the turn records file {self.path} cannot be written ({e}); "
                      "GET /metrics/turns still has them", flush=True)

    def query(self, since: float | None = None, limit: int | None = None) -> list:
        """The kept records with time > since (all when None), newest last; limit keeps the newest that many."""
        with self.lock:
            rows = list(self.ring)
        if since is not None:
            rows = [r for r in rows if (r.get("time") or 0) > since]
        if limit is not None and limit >= 0:
            rows = rows[len(rows) - limit:] if limit else []
        return rows

    def close(self) -> None:
        with self.lock:
            if self._file is not None:
                try:
                    self._file.close()
                except OSError:
                    pass
                self._file = None


def turns_file_path(cfg: dict) -> Path | None:
    """The config's "turn_log": true -> <the engine log's folder>/<its stem>-turns.jsonl (beside the log; with no
    "log", saguaro-turns.jsonl in the working folder); a string -> that path; unset / false -> None (off)."""
    v = cfg.get("turn_log")
    if not v:
        return None
    if isinstance(v, str):
        return Path(v).expanduser()
    log = cfg.get("log")
    if log:
        p = Path(log).expanduser()
        return p.with_name(p.stem + "-turns.jsonl")
    return Path("saguaro-turns.jsonl")


def answer(log: TurnLog, query: dict) -> tuple[int, dict]:
    """GET /metrics/turns?since=<unix seconds>&limit=<n>: (status, body).  limit defaults to 100, at most RING."""
    try:
        since = float(query["since"][0]) if query.get("since") and query["since"][0] != "" else None
        limit = int(query["limit"][0]) if query.get("limit") and query["limit"][0] != "" else 100
    except (ValueError, TypeError):
        return 400, errors.envelope(errors.INVALID_REQUEST,
                                    "since must be a number (unix seconds) and limit an integer")
    if limit < 0:
        return 400, errors.envelope(errors.INVALID_REQUEST, "limit must be 0 or more")
    limit = min(limit, RING)
    rows = log.query(since, limit)
    return 200, {"schema": SCHEMA, "now": round(time.time(), 3), "kept": RING, "count": len(rows),
                 "file": str(log.path) if log.path else None, "turns": rows}
