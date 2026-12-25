"""serve/queues.py - rank order and heartbeats, out of serve/server.py
(PLAN-p11-server-split-d; ref/ARCH-16-server-split.md's serve/queue.py line: rank order, heartbeats).

The module is serve/queues.py, not the plan's serve/queue.py: a serve/queue.py shadows the stdlib `queue`
for every process that runs with serve/ on its sys.path (serve/server.py run as a script, the fake engines
spawned as scripts) - `import queue` there finds it and `queue.Queue` dies (the serve suite's 33 failures +
3 errors proved it; the house's precedent for a forced rename is part A's gpu_map.py).  serve/queues.py shadows nothing.

The Service's queue and rank surface as functions of the Service: `start_queue_watch` (the watchdog that says
so when the FIFO has stopped moving), `set_conv_priority` (a conversation's own queue priority, the control's
reordering), `_progress` (the server window's progress line while a request runs) and `_turn` (the engine's
turn for one request - the FIFO place taken and given back).  serve/server.py's Service methods are the thin
delegators - move-only, no behaviour changed.

`_queue_wait` (the first-turn wait's keep-alives) stays serve/server.py's: the int-p3d branch edits it (its
SCHED-11 deadline), the plan's "one an active branch edits stays put".  The names the moved code reads from
serve/server.py - the QUEUE_* watchdog constants, the priority helpers - are read lazily inside the functions
(the house pattern: serve/server.py imports this module at its top, so a top-level read would be circular).

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

import contextlib
import threading
import time

from serve import ranks


def start_queue_watch(svc):
    """A queue that has stopped moving says so, every QUEUE_WARN_S, with what holds the engine and what is waiting:
    a FIFO place that is never given back (a request waiting on an engine line that never came, a place leaked by
    an error) makes every later request wait for ever, and until this line appeared nothing said anything - the
    server looked idle, the requests piled up, and none of them expired."""
    from serve.server import QUEUE_TICK_S, QUEUE_WEDGED_S, QUEUE_WARN_S
    #  (the watchdog constants live in serve/server.py; server.py imports this module, so the read cannot be at the top)
    if getattr(svc, "_queue_watch", None) is not None:
        return

    def loop():
        warned = 0.0
        while True:
            time.sleep(QUEUE_TICK_S)
            try:
                oldest, waiting = svc.fifo.oldest_wait(), svc.fifo.waiting()
                low_only = svc.fifo.all_low_waiting()   # (R122: a low request waiting long behind the
                #  people is the no-aging rule, not a wedge: the WARNING is for the line a person waits in)
            except Exception:  # noqa: BLE001 - a diagnostic must never end the thread
                continue
            if not waiting or oldest < QUEUE_WEDGED_S or low_only \
                    or time.monotonic() - warned < QUEUE_WARN_S:
                continue
            warned = time.monotonic()
            with svc.status_lock:
                s = dict(svc.status)
                active = svc.active
            doing = (f"a request is running ({s.get('phase') or 'working'}, {s.get('generated')} tokens so far)"
                     if s.get("busy") else "nothing is running")
            print(f"[saguaro] WARNING: {waiting} request(s) have waited for the engine for up to {oldest:.0f} s and "
                  f"{doing}; {svc.fifo.held_by()}, {active} request(s) counted active. A request that holds the "
                  f"engine and waits on it for ever stops every request behind it - SAGUARO_REQUEST_QUIET_S / "
                  f"SAGUARO_DRAIN_S bound those waits, so this line is what a wedged FIFO would look like. "
                  f"Queue state: GET /status, /metrics (queued, active).", flush=True)

    svc._queue_watch = threading.Thread(target=loop, daemon=True, name="strata-queue-watch")
    svc._queue_watch.start()


def level_rank(stat, level: int) -> None:
    """A turn's queue level moved: its rank with it, under the caller's ceiling - unless the client named the rank."""
    from serve.server import PRIORITY_NAMES
    if stat.rank_cap is not None:
        stat.rank = ranks.clamp_rank(ranks.LEGACY_RANKS[PRIORITY_NAMES[level]], stat.rank_cap)


def set_conv_priority(svc, cid, value, ceiling=None, key_label=None) -> dict | None:
    """(task f1, ADDENDUM 4; W3: the ceiling and the queue) A conversation's OWN queue priority, keyed by the
    id its Monitor row shows: it beats what the conversation's requests ask for (their "priority" field,
    header or config default) for its next turns, and an answer running now takes it at its next pause point
    - _sliced decides at stat.prio, which this updates, and moves the request's grant with it there
    (regrade_held).  A turn that is still WAITING moves now: its place in line is found by its tag and
    regraded (`FairLock.regrade_queued`), so raising a queued turn to high puts it in front of the normals
    that arrived before it - it is the waiting request the control is pressed for.  `ceiling` (W3, g9's rule
    for keys): the highest level the caller may set, from the API key that authenticated the call - an ask
    above it is kept to it, one line per key in the log, exactly as a request's own level is; `key_label` is
    what that line calls the key.  It lives on the conversation's row: kept while the conversation is in a
    slot or parked (idle in the table), gone when the row leaves the cache - the requests' own levels apply
    again as usual.  Exactly the three names, anything else a ValueError naming the field (a 400); an id the
    Monitor does not show: None (a 404).  Returns the row's new level - the level it was ALLOWED, which
    /metrics carries back to the control - plus "capped" when the ceiling held the ask down."""
    from serve.server import PRIORITY_NAMES, priority_level
    #  (the priority helpers live in serve/server.py; server.py imports this module, so the read cannot be at the top)
    p = priority_level(value)
    capped = ceiling is not None and p > ceiling
    if capped:                          # (g9) a key may not raise a conversation above its own ceiling;
        svc._note_priority_cap(key_label, p, ceiling, "conversation priority")
        p = ceiling                     #  the row gets the level it was allowed, and says so back
    with svc.status_lock:
        c = svc.convs.get(str(cid))
        if c is None:
            return None
        c.priority = p
        # (round-1 finding 3) EVERY turn the row carries takes the level, not just its newest: _conv_open
        #  hands c.stat to the latest request while an older one still queues or runs, and a turn decides
        #  at its OWN stat.prio - skip it and that turn runs its whole turn at its request's own level,
        #  its ticks and pause points never seeing the set. A stat is in `waiting` until its turn starts
        #  and in `running` from there on, both moved under this lock, so the two sets are every live
        #  turn. Only the decision level moves here, and the queue claim right below (never under this
        #  lock: the FIFO is nobody's guest); an answer that already has its grant keeps stat.fifo_prio
        #  naming the level that grant was taken at until its own thread regrades it at the next pause
        #  point (regrade_held)
        turns = [st for st in list(svc.waiting) + list(svc.running) if st.conv is c]
        for st in turns:
            st.prio = p
            st.priority = PRIORITY_NAMES[p]
            level_rank(st, p)           # (read at the turn's next engine call)
    # (W3) and the place each waiting turn stands in: an entry still in the line moves to the new level,
    #  which is the reordering the control asks for; one already granted is its runner's own to move, at
    #  its next pause point. A moved entry means the grant it wins will be taken at p, so the release that
    #  names that grant has to name p too (stat.fifo_prio) - the two are only ever apart while the entry
    #  waits, exactly as a running turn's are between a set and its pause point
    for st in turns:
        if svc.fifo.regrade_queued(st, p):
            st.fifo_prio = p
    out = {"id": c.id, "priority": PRIORITY_NAMES[p], "priority_set": True}
    if capped:
        out["capped"] = True
    return out


def _progress(svc, last_print, stat, every=1.0):
    """A progress line in the server window every `every` seconds while a request runs - its own figures (with
    several at once the shared status mixed one request's count with another's clock)."""
    now = time.time()
    pp = getattr(getattr(svc.engine, "_tls", None), "own_pp", None)   # (this thread's prompt progress, its rate)
    with svc.status_lock:
        if pp and stat.first_token is None:
            stat.progress, stat.prefill_tok_s = pp
        if now - last_print < every:
            return last_print
        svc._sample_rates(now)                     # (PLAN-f8: the line's rate is a fresh per-second sample)
        r = stat.view(now)
        rate = None
        if stat.first_token is None:                # (the read's own per-second sample, the Monitor row's figure)
            try:
                rate = svc._own_read_rate(stat, now, svc._read_counted(stat))
            except Exception:                       # (a log line never fails the request it describes)
                rate = None
    el = r["elapsed_s"] or 0
    if stat.first_token is None:
        pr = stat.progress or getattr(svc.engine, "progress", None)   # (position reached, prompt tokens): a reused
        done = f"{pr[0]:,} of {pr[1]:,}" if pr and pr[1] else f"{r['prompt_tokens']:,}"   # prefix counts as read (#29)
        speed = f", {rate:,.0f} tok/s" if rate and rate > 0 else ""
        print(f"[saguaro] reading the prompt: {done} tokens{speed}, {el:.0f} s so far", flush=True)
    else:
        rate = r["generated"] / max(1e-6, now - stat.first_token)
        print(f"[saguaro] {r['phase']}: {r['generated']} of max {r['max_tokens']} tokens, {rate:.1f} tok/s, "
              f"{el:.0f} s", flush=True)
    return now


@contextlib.contextmanager
def _turn(svc, hold, cancel=None, units=1, priority=None, stat=None):
    """The engine's turn for one request: the FIFO, given back at the end unless a fair slice already did.  The
    place is taken (and given up) inside the try: an exception while waiting - a FIFO that throws instead of
    waiting - left it in the line for ever, and every request behind it waited for a turn nothing would take.
    `stat` (task f1): the request's own record - its release is named by the level its grant was taken at
    (stat.fifo_prio), which a conversation-priority set moves at the pause points, not by the level the
    request opened with; without a stat (a maintenance path, an encode) the level given is the one to name.
    And (task W3) the tag its place in line carries, which is how `set_conv_priority` finds that place again
    to move it while the request still waits."""
    place = None
    try:
        if hold[0]:
            pass                                    # (the turn taken already: _queue_wait's, with keep-alives)
        elif cancel is None:
            svc.fifo.acquire(units=units, priority=priority, tag=stat)
            hold[0] = True
        else:
            place = svc.fifo.enqueue(units, priority, stat)
            while not cancel.is_set():
                if svc.fifo.wait_turn(place, timeout=0.05):
                    hold[0] = True
                    break
        yield
    finally:
        if place is not None:
            svc.fifo.leave(place)
        if hold[0]:
            hold[0] = False
            # (R122: its level - a normal or high request that ends here is a finished answer: the idle
            #  rule's grace for the low queue starts with it.  Task f1: the level its GRANT was taken at,
            #  which a conversation-priority set moved with each pause point - naming the opening level
            #  instead would look for a _held entry that is no longer at that level)
            svc.fifo.release(units=units, priority=stat.fifo_prio if stat is not None else priority)
