"""serve/ranks.py - P5 item 4: ranks 0-9 (SPEC SCHED-4..6, SCHED-8; ref/DECISIONS.md D-004, D-018, D-032,
D-035).  The one place the rank policy lives, shared by the server (the principal's ceiling, the lowering-only
X-Saguaro-Rank header / "rank" body field) and the engine driver (the rank-ordered admission, the rank-0 idle
rule, the decode share weights), and pure: no I/O, no locks, no clock of its own - every time-dependent rule
takes `now`/`waited_s` from the caller, so a test can run it on a fake clock.

Ranks 0-9 replace the old high/normal/low classes: higher = more precedence, rank 5 the default (the ceiling's
default behind llama-swap, D-018/D-035), rank 0 idle time only (SCHED-8).  A client may ask for a LOWER rank
than its principal's ceiling, never a higher one; a higher ask is clamped and logged (SCHED-4).  Aging
(SCHED-5, D-032) affects ADMISSION order only: a waiting request's effective rank rises by 1 per age_step_s
(60 s), capped at its base rank + 3 and at 9, and rank 0 never ages; once admitted a request is at its BASE
rank for shares and everything after admission.  The decode share weight (SCHED-6, D-018) is
w(r) = 2^((r-5)/2) - rank 5 = 1, rank 9 = 4, rank 1 = 0.25 - by BASE rank."""
from __future__ import annotations

import os

RANK_MIN, RANK_MAX = 0, 9
RANK_DEFAULT = 5          # D-018: the default rank; D-035: the ceiling with no principal (no auth, llama-swap)
CEILING_DEFAULT = RANK_DEFAULT
AGE_STEP_S = 60.0         # SCHED-5: a waiting request's effective rank rises by 1 per this many seconds
AGE_CAP = 3               # D-018: ... capped at base + 3 ...
AGE_RANK_MAX = RANK_MAX   # ... and at 9; rank 0 never ages
IDLE_GRACE_DEFAULT = 5.0  # SCHED-8: the rank-0 idle rule's grace, today's SAGUARO_PRIORITY_IDLE_S
LEGACY_RANKS = {"low": 2, "normal": 5, "high": 8}   # D-018: the old classes map to these ranks


def parse_rank(value, field: str = "rank") -> int:
    """One rank 0-9 as an int, or a ValueError naming the field (the server's 400).  A number sent as a string
    ("3", the header's form) is read; a bool, a fraction ("3.5" is never truncated into rank 3), a float and
    anything outside 0-9 is refused - a ledger and a queue do not misattribute a bad label into a real rank."""
    if isinstance(value, bool):
        raise ValueError(f"{field}: an integer 0-9")
    if isinstance(value, int):
        rank = value
    elif isinstance(value, str) and value.strip():
        try:
            rank = int(value.strip())
        except ValueError:
            raise ValueError(f"{field}: an integer 0-9") from None
    else:
        raise ValueError(f"{field}: an integer 0-9")
    if not RANK_MIN <= rank <= RANK_MAX:
        raise ValueError(f"{field}: an integer 0-9")
    return rank


def clamp_rank(asked: int, ceiling: int) -> int:
    """SCHED-4 / D-035: the effective rank of an ask under a principal's ceiling - a client may lower its rank,
    never raise it above the ceiling; the ask itself is refused (a 400) before this, by parse_rank."""
    return min(asked, ceiling)


def effective_rank(base, waited_s: float) -> int:
    """SCHED-5: the rank a WAITING request counts at now - its base rank aged up by 1 per AGE_STEP_S of waiting,
    capped at base + AGE_CAP and at AGE_RANK_MAX; rank 0 never ages, and a request with no rank (None) counts at
    the default.  Admission order only: once admitted a request is at its BASE rank (D-032)."""
    base = RANK_DEFAULT if base is None else base
    if base <= RANK_MIN:
        return base
    steps = int(waited_s // AGE_STEP_S) if waited_s > 0 else 0
    return min(base + steps, base + AGE_CAP, AGE_RANK_MAX)


def ordering_active(ranks) -> bool:
    """Whether rank ordering changes anything for these waiters: some waiter carries an explicit rank other than
    the default 5.  All default (or no rank at all): the plain FIFO's order stands - the feature is neutral
    (today's behaviour byte-identical) when every request is rank 5."""
    return any(r is not None and r != RANK_DEFAULT for r in ranks)


def share_weight(rank) -> float:
    """SCHED-6 / D-018: the decode share weight w(r) = 2^((r-5)/2) by BASE rank - rank 5 = 1, rank 9 = 4,
    rank 1 = 0.25.  A request with no rank (None) weighs at the default's."""
    return 2.0 ** (((RANK_DEFAULT if rank is None else rank) - RANK_DEFAULT) / 2.0)


def shares(ranks) -> list[float]:
    """SCHED-6: the decode share each rank gets when the step cannot serve every row at full width - the weights
    normalised over the given ranks (they sum to 1; [] for no ranks).  Draft tokens per step are split by these;
    the weights live here, in the compiled policy, not a user setting (D-018)."""
    weights = [share_weight(r) for r in ranks]
    total = sum(weights)
    return [w / total for w in weights] if total > 0 else []


def idle_grace_s() -> float:
    """SCHED-8: the rank-0 idle rule's grace - SAGUARO_PRIORITY_IDLE_S (today's value: 5 s; 0 = no grace).
    Unset, empty or unparseable: the default; nothing here goes below 0."""
    raw = os.environ.get("SAGUARO_PRIORITY_IDLE_S")
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return IDLE_GRACE_DEFAULT


def rank0_may_run(waiting_ranks, busy: bool, idle_for_s: float, grace_s: float | None = None) -> bool:
    """SCHED-8: whether a rank-0 request may be admitted - only when no rank >= 1 request is active (`busy`) or
    queued (any waiting base rank >= 1) AND idle_grace_s has passed since the last rank >= 1 request ended
    (`idle_for_s`).  A rank-0 request is never refused for waiting, only held for idle time.  `grace_s` overrides
    the environment's grace (a test's fake clock); None reads SAGUARO_PRIORITY_IDLE_S."""
    if busy:
        return False
    # a waiter with no rank counts at the default 5 (rank >= 1): it holds the rank-0 one, as any rank >= 1 does
    if any((RANK_DEFAULT if r is None else r) > RANK_MIN for r in waiting_ranks):
        return False
    grace = idle_grace_s() if grace_s is None else grace_s
    return idle_for_s >= grace
