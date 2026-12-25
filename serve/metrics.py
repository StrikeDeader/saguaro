"""serve/metrics.py - metrics, status, and rate tracking (P11 server split part A).

Moved from serve/server.py: metrics, v1_status, _gpu_map, read/write rate group, _note_hb.
prometheus stays in server.py (edited by active branches).
Service keeps thin delegating methods so callers and tests do not change.
"""

import collections
import time

from serve import gpu_map, mem_ledger, turn_record


# The live tok/s is a rate over a window, not a mean since the first token: a mean reads ~1/elapsed at the first
# token (the Monitor showed five-digit numbers) and then undershoots for the first second of every answer.  5 s: drafted
# tokens come in bursts of 1-4 a step, and over 2 s the rate swung +-25% around the engine's steady one
RATE_WINDOW_S = 5.0
READ_BEAT_STALE_S = 1.5      # P124v: an engine that beats (~4 a second) older than this is silence: a stalled
#  read's rate then falls with it and drains to nothing past the window, instead of freezing at the last beat


class MetricsTracker:
    """Metrics and rate tracking for the Service."""

    def __init__(self, service):
        """Initialize with the Service instance."""
        self.service = service

    def _tok_s(self):
        """PLAN-f8: the engine-total WRITE rate - the tokens actually emitted per second over the last sampled
        second, summed over every chat (the drivers' token hooks feed it, as the reads feed _prefill_tok_s).
        One sample per second (RATE_SAMPLE_S), no window averaging; a second with no token samples 0.  The sample
        is returned even when the answer has just ended: the last second's tokens were written in that second.
        A per-second figure above the peak becomes the peak (_note_peak: ungated)."""
        with self.service.status_lock:
            self._sample_rates(time.time())
            return self.service._rs_write.rate

    def _note_peak(self, tok_s, tokens, when, engine=False):
        """The Monitor's peak decode (status_lock held): the highest per-second write sample seen (PLAN-f8: no
        gating - with correct per-second data the peak comes out right on its own) - rounded as shown
        (0.1 tok/s).  engine=True records the separate peak_decode_engine: the engine TOTAL's per-second sample
        over several chats writing at once; peak_decode itself is only ever one chat's own speed."""
        tok_s = round(tok_s or 0.0, 1)
        key = "peak_decode_engine" if engine else "peak_decode"
        peak = self.service.totals.get(key)
        if tok_s > 0 and (peak is None or tok_s > peak["tok_s"]):
            self.service.totals[key] = {"tok_s": tok_s, "tokens": tokens, "time": when}

    def _tok_s_mean(self):
        """The whole-request mean since the first token (the old formula), kept so the two can be compared."""
        with self.service.status_lock:
            s = dict(self.service.status)
            r = self.service.latest_request if self.service.latest_request in self.service.current_requests else None
        if not s.get("busy") or r is None:
            return 0.0
        return s["generated"] / max(1e-6, time.time() - r.first_token)

    def _prefill_tok_s_mean(self):
        """Engine-reported mean over newly read tokens, excluding the cached prefix."""
        with self.service.status_lock:
            reading = self.service.status.get("busy") and self.service.latest_request not in self.service.current_requests
        return getattr(self.service.engine, "prefill_tok_s_mean", None) if reading else 0.0

    def _prefill_tok_s(self):
        """PLAN-f8: the engine-total READ rate - the tokens actually finished per second over the last sampled
        second, summed over every read in flight.  The bookings come from the drivers' read hooks (_note_read /
        _note_hb): QFN's RHB done= is counted per layer over every card of a split (read_progress.hpp), plus the
        in-flight unit's passed share where done still stands at its start (an older engine), and the PP / BRP /
        BRA lines the reads' whole chunks.  One sample per second (RATE_SAMPLE_S), no window averaging: 0 in a
        second in which nothing advanced - a stalled read shows 0, never a frozen figure - and no spike at a
        read's end: its tokens were booked second by second while it ran.  A read shorter than a second (most
        agent turns on a cached prefix) still shows: the sample is returned after the read ended - its tokens
        were read in that second."""
        with self.service.status_lock:
            now = time.time()
            self._sample_rates(now)
            for st in self.service.running:                     # a read whose answer started is over: close its interval
                if st.first_token is not None:          # (from now on its tokens spread across the read itself)
                    self._read_close(st, st.first_token)
            return self.service._rs_read.rate

    def _sample_rates(self, now):
        """(status_lock held; PLAN-f8) the per-second samples (RateSampler): the engine totals (every read in
        flight's booked tokens; every token emitted) and each chat's own read and write.  Between samples the last
        value stands; a second in which nothing advanced reads 0.  The peaks are the highest samples seen, ungated:
        peak_prefill / peak_decode one chat's own, the *_engine ones the totals."""
        going = [st for st in self.service.running if st.first_token is None and (st.read_cur or (0, 0, 0))[2] is None]
        d = self.service._rs_read.sample(now, bool(going))   # (each peak keeps the tokens its second counted)
        if d:
            self._note_peak_read(self.service._rs_read.rate, d, now, engine=True)
        d = self.service._rs_write.sample(now)
        if d:
            self._note_peak(self.service._rs_write.rate, d, now, engine=True)
        for st in self.service.running:
            d = st.rs_read.sample(now, st in going)
            if d:
                self._note_peak_read(st.rs_read.rate, d, now)
            d = st.rs_write.sample(now)
            if d:
                self._note_peak(st.rs_write.rate, d, now)

    def _book_read(self, stat, n_read, now):
        """(status_lock held; PLAN-f8) a read step - the request's read tokens so far, n_read (a beat's done +
        share, a PP / BRP / BRA step): what it adds above the request's high-water mark (its booked count) goes into
        the request's and the engine's per-second samplers.  Booked against the high-water mark, never as a step's
        delta: a split read's BRP (whole chunks the last card finished) trails the beats' per-layer done=, and a
        step that corrects read_pos down would have its tokens booked again on the way back up.  A real re-read
        (the restart branch, or a new admission leg starting below the mark) resets the mark."""
        if stat.read_book_leg:                          # a new admission leg's first step: below the mark it is
            stat.read_book_leg = False                  #  a retry reading again (a slice's next leg counts on
            if n_read < stat.read_book_hw:              #  from its base, at or above the mark)
                stat.read_book_hw = 0
        d = n_read - stat.read_book_hw
        if d > 0:
            stat.read_book_hw = n_read
            ms = getattr(stat, "read_eng_ms", None) or 0.0      # (the engine's clock of this read: no pause, no staging)
            if ms < stat.read_book_ms or n_read < stat.read_book_at:   # (read again: its clock starts over)
                stat.read_book_ms, stat.read_book_at = 0.0, 0
            took, of = (ms - stat.read_book_ms) / 1000.0, n_read - stat.read_book_at
            if took > 0:
                stat.read_book_ms, stat.read_book_at = ms, n_read
            stat.rs_read.book(d, now, took, of)
            self.service._rs_read.book(d, now, took, of, own=False)

    def _book_write(self, stat, n, now):
        """(status_lock held; PLAN-f8) the write counterpart of _book_read: the answer's tokens so far, n."""
        d = n - stat.rs_write.cum
        if d > 0:
            stat.rs_write.book(d, now)
            self.service._rs_write.book(d, now)

    def _read_open(self, stat, now):
        """One read of one request begins: its interval joins the list the window spreads reads over."""
        stat.read_cur = [stat, now, None, None, collections.deque(maxlen=4096), stat.read_pos]   # (stat, t_start,
        self.service.reads.append(stat.read_cur)                        #  t_end, tokens, steps (time, counted tokens), and
        self._read_prune(now)                                   #  the count the read started from (a leg's prefix)
        return stat.read_cur

    def _read_close(self, stat, at=None):
        """(status_lock held) the read is over - its answer's first token, a retry, or the request ending: the whole
        count stands with its span for the window to spread it over."""
        r = getattr(stat, "read_cur", None)
        if r is None or r[2] is not None:
            return
        r[3] = max(0, stat.read_pos - r[5])             # (what THIS read counted, not the absolute position: a
        r[2] = max(r[1], (time.time() if at is None else at) - 0.0)   #  slice's next leg starts from the held prefix)
        stat.read_leg_ms += 1000.0 * (r[2] - r[1])      # (P124v2: the read's own elapsed span sums its legs)
        self._read_prune(time.time())

    def _read_exact(self, stat, tokens):
        """(status_lock held) the engine's exact new tokens for this request's read stand as its count, spread over
        the read's real span (the engine taking it -> its first token) - progress steps only ever previewed it."""
        if not tokens or stat.engine_t0 is None or stat.first_token is None or stat.first_token <= stat.engine_t0:
            return
        mine = [r for r in self.service.reads if r[0] is stat]
        r = mine[-1] if mine else None
        if r is None:
            return
        r[1], r[2], r[3] = stat.engine_t0, stat.first_token, tokens

    def _read_prune(self, now):
        """(status_lock held) closed reads no window can reach anymore leave the list; an open one always stays."""
        while self.service.reads and self.service.reads[0][2] is not None and self.service.reads[0][2] < now - 2 * RATE_WINDOW_S:
            self.service.reads.popleft()

    def _read_span_s(self, stat, now) -> float:
        """P124v2: the read's own elapsed span on the server's clock - the closed legs' wall time plus
        the open leg's OWN time (from its own start: read_leg_ms already sums the closed legs, so a leg
        re-opened after a close WITHOUT a start hook - a late step after BRA / after the first token -
        must not re-count the closed legs' time from engine_t0; review round 5 nit),  with the staging
        time (the engine's stage_ms: the reused prefix's RAM -> VRAM copy, not read time) left out.
        0.0 when the server never saw the read's start (no start hook: the engine's own pair is the
        figure then); a closed read's span stands at its end."""
        if getattr(stat, "engine_t0", None) is None:
            return 0.0
        r = getattr(stat, "read_cur", None)
        wall = stat.read_leg_ms / 1000.0 + (max(0.0, now - r[1])
                                            if r is not None and r[2] is None else 0.0)
        stage = ((getattr(stat, "read_hb", None) or {}).get("stage_ms") or 0.0) / 1000.0
        return max(0.0, wall - min(wall, stage))

    def _own_read_rate(self, st, now, n_own) -> float:
        """One chat's live read rate (PLAN-f8): its own per-second sample - the prompt tokens this chat's read
        actually finished in the last sampled second (booked by _note_hb / _note_read from the engine's RHB
        beats and PP lines), 0.0 in a second in which nothing advanced.  The cumulative readout this replaces
        (counted tokens over the read's own span) is what showed ~0 during a read and a spike at its end: a
        pipelined read's tokens only landed in done= when its chunks retired, and the span divided them by the
        read's whole age.  `n_own` is kept for the callers and ignored - the sample needs no bookkeeping."""
        return float(getattr(st, "read_rate_1s", 0.0) or 0.0)

    def _read_counted(self, stat) -> int:
        """The prompt tokens this request's reads have counted (closed intervals plus an open one's steps) - what
        the Monitor's figures and the tests read back.  int(): the -> int annotation stands even if a booking
        ever hands a fractional step (the RHB share at _note_hb is already booked whole)."""
        n = sum(r[3] or 0 for r in self.service.reads if r[0] is stat and r[2] is not None)
        r = getattr(stat, "read_cur", None)
        return int(n + (max(0, stat.read_pos - r[5]) if r is not None and r[2] is None else 0))

    def _read_start(self, stat):
        """(a driver's hook) the engine took this request - a QFN admission after its wait for a slot says so too:
        its read's interval starts HERE (a queue wait inside the turn is no read time), the previous leg closes."""
        now = time.time()
        with self.service.status_lock:
            self._read_close(stat, now)
            stat.engine_t0 = now
            if stat.engine_first is None:
                stat.engine_first = now
            stat.read_book_leg = True                   # (f8: the booking's high-water mark checks the leg's start)
            stat.read_hb = None                         # (round 3 nit, round 4 commit: the previous read's last
            #  beat is not this read's - _read_span_s subtracts read_hb's stage_ms from the span and the
            #  _note_read belt keys on its done/chunk; both belong to the interval that just closed)
            stat.read_share_unit, stat.read_split_share = None, False   # (round 5: a fresh read shares its units
            #  again until a split's two cards show themselves on it)
            #  (PLAN-f8: read_count_reset is NOT cleared HERE.  It marked the tokens a mid-read restart dropped
            #  from the old cumulative readout's numerator; the per-second samples divide only the tokens booked
            #  in each sampled second, so a restart cannot put the abandoned attempt's tokens over the retry's
            #  span any more.  The field stays as the history figure's marker and ages with the closed
            #  intervals it counts against - without a restart it is 0, so a plain slice leg is unchanged.)
            self._read_open(stat, now)

    def _note_read_safe(self, *a):
        """_note_read for the drivers' read callbacks: a Monitor figure must never fail the request it watches."""
        try:
            self._note_read(*a)
        except Exception as e:                          # (logged once a kind, the answer goes on)
            if type(e).__name__ not in getattr(self.service, "_note_read_errs", set()):
                self.service._note_read_errs = getattr(self.service, "_note_read_errs", set()) | {type(e).__name__}
                print(f"[saguaro] read-rate bookkeeping failed ({type(e).__name__}: {e}); the request goes on", flush=True)

    def _turn_record(self, stat, ids, n, finish, err, last, read_n, eng_read, end) -> None:
        """(status_lock held) this turn's record into self.turns (serve/turn_record.py, schema 1): the server's own
        clocks for the queue, first token and writing; the engine's own figures (its DONE / BDONE / BRA / RDONE) for
        what it reused, read and drafted.  Bookkeeping only: a fault here is said once and never fails the turn."""
        try:
            arrived = stat.queued_at
            took = stat.engine_first or stat.started
            first = stat.first_token
            if eng_read and eng_read[1] > 0:
                read_ms = eng_read[1]                   # (the engine's own time for this request's read)
            elif last.get("prompt_ms") is not None:
                read_ms = last.get("prompt_ms")
            else:
                read_ms = turn_record.ms_between(took, first)
            reused = last.get("reused")
            if reused is not None:
                reused = min(max(0, int(reused)), len(ids))
            if err is not None and finish not in ("error", "cancel", "disconnect"):
                finish = "error"
            conv = getattr(stat, "conv", None)
            self.service.turns.add(turn_record.record(
                time=arrived, end=end, source="server", model=self.service.model,
                config=str(self.service.config_path) if getattr(self.service, "config_path", None) else None,
                request=stat.id, conversation=getattr(conv, "id", None), slot=stat.slot,
                mode=getattr(stat, "mode", None), tier=getattr(stat, "tier", None), api=stat.api,
                prompt_tokens=len(ids), reused_tokens=reused, read_tokens=read_n, read_ms=read_ms,
                queue_ms=turn_record.ms_between(arrived, took), restore_ms=stat.restore_ms,
                first_token_ms=turn_record.ms_between(arrived, first),
                generated_tokens=n, write_ms=turn_record.ms_between(first, end) if n else None,
                engine_generated=last.get("generated"), engine_write_ms=last.get("decode_ms"),
                drafts_offered=last.get("drafts_offered"), drafts_accepted=last.get("drafts_accepted"),
                finish=finish, error=err))
        except Exception as e:                          # (never the request's problem)
            if not getattr(self.service, "_turn_record_err", False):
                self.service._turn_record_err = True
                print(f"[saguaro] a turn record could not be made ({type(e).__name__}: {e}); the answer goes on",
                      flush=True)

    def _note_hb_safe(self, *a):
        """_note_hb for the drivers' heartbeat hook: a Monitor figure must never fail the request it watches."""
        try:
            self._note_hb(*a)
        except Exception as e:                          # (logged once a kind, the answer goes on)
            if type(e).__name__ not in getattr(self.service, "_note_hb_errs", set()):
                self.service._note_hb_errs = getattr(self.service, "_note_hb_errs", set()) | {type(e).__name__}
                print(f"[saguaro] read-heartbeat bookkeeping failed ({type(e).__name__}: {e}); the request goes on",
                      flush=True)

    def _note_hb(self, stat, hb):
        """(a driver's hook, PLAN-u5-read-heartbeat + PLAN-p124v-read-rate) the engine's own ~four-times-a-second
        report of a read in flight: its stage (staging the reused prefix from RAM, or new tokens being read),
        done / new (new tokens done of the total), reused, and the read's own clocks - ms over its whole read
        time and rt = ms - stage_ms over the part of it actually spent READING.  It refreshes the chat's live
        figures every beat and books the counted tokens in as a normal read step, pairing them with the READ's
        own time (rt): the request's live rate is then done / rt - the tokens really read over the time the read
        really ran, with no staging / restore / queue / decode time mixed in (that mixing is what showed
        single-digit tok/s during a read that runs at 100-800).  The beat's own interval rate is NOT a peak
        candidate: only the readout itself feeds the peaks.  Nothing counts while it stages (the share is of a
        chunk being READ); while a chunk is being read its passed share counts (P124v2, below)."""
        stat.read_hb = dict(hb, at=time.time())
        sm = hb.get("stage_ms")
        if isinstance(sm, (int, float)) and sm > 0 and sm > (stat.restore_ms or 0):
            stat.restore_ms = float(sm)                 # (the turn record's restore_ms: the longest staging said)
        n = hb.get("done") or 0
        # P124v2 (PLAN-p124v2-read-rate-true): done= counts WHOLE units (chunks - or pieces, when the
        # read pipelines) and never the unit in flight; the line's pass=<i>/<n> counts that unit's layer
        # passes, and its pos0=/chunk= say the unit being read: pos0 - reused is where done stands when
        # only whole units are done.  The readout then adds the in-flight unit's share,
        # done + chunk x pass_i/pass_n - so the read's first chunk shows its true rate, never 0.0
        # (the recorded mangonel sat at 0.0 for the first 1.8 s, and saw-toothed 1,178 -> 801 -> 1,214
        # around a true 1,568 with whole chunks landing only at their ends).  When done stands further
        # along than the reporting card's unit start - once some boundary above it has been revealed,
        # a split read's cross-card figure already holds the share - nothing is added; between revealed
        # boundaries done == the unit start for EVERY card (round 5, P2 - the flag below).  A beat
        # whose tokens are only the share counts too.
        chunk, pr, pos0 = hb.get("chunk") or 0, hb.get("pass"), hb.get("pos0")
        new = hb.get("new") or 0
        if chunk > 0 and pr and pr[1] > 0 and hb.get("stage") != "stage" and new > n and pos0 is not None \
                and pos0 - (hb.get("reused") or 0) == n:
            # (leftover t5 - what the RHB line's pass= means: pr[0] is the 0-based, card-relative index of the
            #  layer that has JUST finished this unit's chunk, not how many layers are done.  The engine's host
            #  point fires after layer l saying `the layers up through l have read this chunk and layer l + 1
            #  has not` (prefill.cpp, P125j) and sends pass = l - LB, so a card that has finished k layers
            #  reports k - 1; read_progress.hpp's report() words it "finished `pass` of its `passes` layers",
            #  one short of the value sent.  The engine's own part-credit (refresh_: the in-flight chunk's
            #  tokens x pass) and the share booked here take that figure as it comes, so frac lags the unit's
            #  true completion by one layer by design - the layer-by-layer read the engine itself reports, the
            #  P124v2 refinement that keeps a read's rate off 0.0 mid-chunk, not the final count (done= comes
            #  from the chunk boundaries and report_full, never from this share).  Kept as the engine's figure
            #  rather than bumped to (pass + 1) / passes: that would lead the engine's own and move the pinned
            #  read-rate figures.)
            frac = min(1.0, max(0.0, pr[0] / pr[1]))
            # P124v2 (review round 5, P2): on a layer split this guard holds for EVERY card beating the
            # unit in flight (read_progress.hpp:89-101: no part credit while no boundary above the
            # reporting card's position has been revealed, so done stands exactly at the unit start for
            # all of them) - and the belt below keeps the MAX of their shares, so the counter would
            # follow the leading card, up to a whole unit of tokens over the engine's own cross-card
            # figure.  A pass fraction that comes back DOWN on the SAME unit is two cards reporting it
            # (one card's passes never go back): flag the read - from the flag on no share is added
            # anywhere in it and the counter follows the engine's own figure, which is never behind its
            # own steps.  Until a lower fraction lands the cards are indistinguishable from a single
            # card (the line carries no card id) - what was booked for that unit stands, and a later
            # step below it corrects DOWN in _note_read, it does not re-open the read (P1).
            unit = getattr(stat, "read_share_unit", None)
            if unit is None or unit[0] != pos0:
                unit = [pos0, frac]
            elif frac < unit[1]:
                stat.read_split_share = True
            if frac > unit[1]:
                unit[1] = frac
            stat.read_share_unit = unit
            if not getattr(stat, "read_split_share", False):
                n = int(min(new, n + min(chunk, new - n) * frac))
        if n > 0:
            if n < stat.read_pos:
                # P124v2 (review round 2): the booking is belted like the engine belts done= - a beat never
                # books a step BACKWARDS.  On a split read the guard above holds for every card working the
                # unit in flight while their pass= fractions differ: the lead card books done + chunk x share,
                # the lagging card's next beat (or either card's once done moves off the boundary and the
                # guard fails and only the shared done= books) would book below that - and a booked decrease
                # is _note_read's engine-counter-went-backwards signal: close the interval, double the closed
                # leg in _read_counted, re-baseline engine_t0 mid-read - the span collapse this plan is about.
                # Real restarts stand: _rhb belts done per new/rid and starts that belt over on a new read, a
                # retry's or slice's first PP / BRP steps book below read_pos through the unbelted _note_read
                # path (its restart branch resets read_pos, releasing this belt), BRA's exact figures correct.
                n = stat.read_pos
            rt = hb.get("rt")
            self._note_read(stat, n, None, False, False, rt if rt and rt > 0 else hb.get("ms"))

    def _note_read(self, stat, n_read, tok_s=None, exact=False, prov=False, read_ms=None):
        """A read step of one request: the drivers' PP lines and the batch slots' read counters call this (through
        the hook run() installs on the engine's thread-local) with the prompt tokens IT has read now - the reused
        prefix left out.  It counts into THIS request's read interval (the engine's on_read_start, or its first
        step, opens one) - which is how the engine-total window spreads it - and the request's own read span.
        exact=True: the engine's own final figures for this read (its BRA line): they stand as THE count, topping the
        steps' suggestion up or correcting it, negative included - and they END the read: its interval closes here,
        so its tokens spread over the read itself instead of piling into the window it finished in.
        prov=True: a slot admission's BRP step: its progress may count from the prompt's start, so it only gives
        the live figure (the engine's own tok/s) and the read's wall span - it never counts tokens or a peak.
        read_ms (PLAN-qfn-per-request-read-stats): the engine's OWN milliseconds this request's read has run
        (PP/BRP read_ms=, RDONE / BRA ms=) beside its own counted tokens - when it comes, the request's rate IS
        new_read / read_ms: no shared reader's clock, no wall time since the engine took it."""
        now = time.time()
        if read_ms is not None and not prov:            # (a prov step is a position, not a counted read: no pair)
            if exact:
                prev = stat.read_engine
                # a leg of one request adds to it (BRA's read_ms is its own leg); a restarted read replaces it
                stat.read_engine = (n_read, prev[1] + read_ms) if prev and n_read >= prev[0] else (n_read, read_ms)
                stat.read_eng_n, stat.read_eng_ms = n_read, stat.read_engine[1]
            else:
                # the request's own pair: its tokens so far over the time its read has run - the finished legs'
                # clock included, the held time never (read_ms is only what ran)
                base_ms = stat.read_engine[1] if stat.read_engine and n_read >= stat.read_engine[0] else 0.0
                stat.read_eng_n, stat.read_eng_ms = n_read, base_ms + read_ms
        with self.service.status_lock:
            r = stat.read_cur
            if r is not None and r[2] is not None:      # (this read's interval closed with the answer: a new one)
                r = None
            if prov:
                if r is None:
                    r = self._read_open(stat, now)
                if stat.read_t0 is None:
                    stat.read_t0 = now
                stat.read_t1 = now
                if tok_s is not None:
                    stat.read_avg = tok_s
                    stat.read_prov = True
                return
            if exact:
                if r is None:
                    r = self._read_open(stat, now)
                stat.read_prov = False                  # (the engine's own count and clock from here)
                if sum(1 for x in self.service.running if x.at_engine and x.first_token is None) > 1:
                    stat.read_shared = True             # (two admissions read at once: label the request's own rate)
                if tok_s is not None:
                    stat.read_avg = tok_s             # (the engine's own mean over the read, shown in the row)
                if stat.read_t0 is None:
                    stat.read_t0 = now
                stat.read_t1 = now
                d = n_read - stat.read_pos
                if d:
                    stat.read_pos = n_read
                    r[4].append((now, n_read))
                self._book_read(stat, n_read, now)    # (PLAN-f8: a correction below the booked figure books
                #  nothing: the tokens it takes back were booked by beats that stood)
                self._read_close(stat, now)             # (the engine's BRA ENDS this read: from here its tokens
                return                                  #  spread over the read itself, never at its end)
            was_open = r is not None                    # (the fall handling and the restart branch are for an
            if r is None:                               #  OPEN read - a read whose interval closed opens a
                r = self._read_open(stat, now)          #  fresh one first, exactly as before this branch)
            if was_open and n_read < stat.read_pos:     # the engine's counter went back (round 2's restart
                hb = getattr(stat, "read_hb", None)     #  signal) - or it merely lags the share its beats booked
                if not (hb is not None                  # P124v2 round 5 (the review's P1): NOT a restart while a
                        and now - hb.get("at", 0.0)     #  fresh live beat of THIS read (routed to this stat by its
                        <= RATE_WINDOW_S + READ_BEAT_STALE_S   #  slot; its driver belt restarts with new/rid) says
                        and n_read >= (hb.get("chunk") or 0)    #  so: at least one WHOLE unit stands closed in the
                        and stat.read_pos - n_read      #  engine's counter (n_read >= its unit's chunk= - a
                                <= 3 * (hb.get("chunk") or 0)):  #  restart of a read whose beats booked only the
                    # P124v2 (review round 2): a real restart of this request's prompt (a retry, a slice's leg).  #  share of a still-OPEN first unit has n_read = 0
                    # The engine's counter went back below the live beat's own figure, over one unit's size, or  #  behind that gate and takes the branch below),
                    # with no live beat: close the interval, reset the counter, the engine pair and the span,    #  and the fall is at most that unit's size.  Then
                    # re-baseline engine_t0, and count from nothing again - the share-booking belt in _note_hb   #  the engine's cumulative figure simply runs behind
                    # never wraps these steps: that is what keeps this branch alive.                             #  the in-flight share the beats booked (a split
                    self._read_close(stat, now)          #  read's cross-card figure, P2).  Nothing closes: the
                    stat.read_pos, stat.read_avg, stat.read_last, stat.read_prev_t = 0, None, None, None
                    stat.read_eng_n, stat.read_eng_ms = 0, None   # (the engine's live pair restarts with the read)
                    stat.read_leg_ms = 0.0              # (P124v2: and so does its own elapsed span)
                    stat.read_count_reset = self._read_counted(stat)   # (P124v2 review round 6, kept as the
                    #  history figure's marker: PLAN-f8's per-second samples divide only the tokens booked in
                    #  each sampled second, so the abandoned attempt's closed intervals - which stay in
                    #  _read_counted as history - can never divide the retry's span any more)
                    stat.read_hb = None                 # (round 3 nit: and its last beat goes too - _read_span_s
                    #  subtracts read_hb's stage_ms, and the PREVIOUS read's stale staging figure would shrink the
                    #  new read's span; the gate above keys on the beat's done/chunk alike)
                    stat.read_share_unit, stat.read_split_share = None, False   # (round 5: the split-share flag and
                    #  the unit tracker belong to the read that just ended - the retried read's beats share again)
                    if stat.engine_t0 is not None:
                        # (P124v2 review nit 3: the open leg's start re-baselines too - _read_span_s adds
                        #  now - engine_t0 to the span, and the counter going backwards mid-admission would
                        #  otherwise carry the PREVIOUS read's whole time into the new read's span)
                        stat.engine_t0 = now
                    self._read_open(stat, now)          # (counts from nothing again; the engine's counter reset)
                    stat.read_book_hw = 0               # (f8: the retry's tokens are read again - booked anew)
                # (f8: a layer split's BRP - the chunks the LAST card finished - trails the beats' cross-card done= by
                #  up to (cards - 1) chunks; the production replay read every such BRP as a restart.  A fall within
                #  3 units of a fresh beat is that lag.)
                # else (round 5, replacing round 4's belt-UP): let the step book as it came - read_pos corrects
                # DOWN to the engine's own figure below.  Belting it up kept a split read's leading card above
                # the engine's cross-card figure until BRA's exact (the review's P2); the cumulative readout of
                # round 4 already took the interval spike out, without the belt.
            d = n_read - stat.read_pos
            stat.read_pos = n_read
            self._book_read(stat, n_read, now)        # (PLAN-f8: into the per-second samples' counters)
            if stat.read_t0 is None:
                stat.read_t0 = now
            stat.read_t1 = now
            if stat.read_prev_t is not None and now > stat.read_prev_t and stat.read_prev_n <= n_read:
                stat.read_last = (n_read - stat.read_prev_n) / (now - stat.read_prev_t)   # (its last interval's rate)
            stat.read_prev_t, stat.read_prev_n = now, n_read
            if tok_s is not None:                       # the engine's own mean over THIS request's read (its PP line)
                stat.read_avg = tok_s
            if d <= 0:
                return
            if sum(1 for x in self.service.running if x.at_engine and x.first_token is None) > 1:
                stat.read_shared = True                 # two chats read at once: neither's engine clock is just its own
            stat.read_cur[4].append((now, n_read))

    def _note_peak_read(self, tok_s, tokens, when, span=None, engine=False):
        """The Monitor's peak Prefill (status_lock held): the highest per-second READ sample seen (PLAN-f8: no
        gating - with correct per-second data the peak comes out right on its own), rounded as shown.  The
        samples are the booked tokens over the second they actually finished in, so the peak is a read's true
        speed - never a burst read as a rate, never a summed figure mislabelled as one chat's.  engine=True
        records the separate peak_prefill_engine: the engine TOTAL over several reads at once; peak_prefill
        itself is only ever ONE read's own speed.  (`span` is accepted and ignored: the old minimum-window gate
        is gone.)"""
        tok_s = round(tok_s or 0.0, 1)
        if tok_s <= 0:
            return
        key = "peak_prefill_engine" if engine else "peak_prefill"
        peak = self.service.totals.get(key)
        if peak is None or tok_s > peak["tok_s"]:
            self.service.totals[key] = {"tok_s": tok_s, "tokens": tokens, "time": when}

    def metrics(self, all_requests=False) -> dict:
        """GET /metrics: what the Monitor tab shows - the engine's facts, what it is doing, the last requests, and
        the hardware (with a minute of history per series)."""
        from serve.server import (SAGUARO_VERSION, prio_rate, priority_reads_on,
                                  speculation_modes)
        rate = self._tok_s()                            # (first: a live rate above the peak is the peak in `totals`)
        pre_rate = self._prefill_tok_s()                # (the same for the read: 0.0 while nothing reads)
        with self.service.status_lock:
            s = dict(self.service.status)
            reading_n = sum(1 for r in self.service.running if r.at_engine and r.first_token is None)
            read_s, decode_s = self.service._wall_seconds()     # (the totals line divides by these, not by summed prompt_ms)
            hist = list(self.service.history)
            totals = dict(self.service.totals, read_s=read_s, decode_s=decode_s)
            # P4 step 4: the same tallies by queue level (written / read tok/s, read time, waits), so the 8-agent
            # test can split the night's tally by priority (GET /metrics totals.by_priority).  P4-wire (F3): behind
            # SAGUARO_PRIORITY_READS - off (the default), totals carries no by_priority key at all, so the OFF path
            # is byte-identical to the base (the buckets still fill internally; nothing reads them while it is off).
            if priority_reads_on():
                totals["by_priority"] = {k: prio_rate(v)
                                         for k, v in getattr(self.service, "prio_stats", {}).items()}
            guard = dict(self.service.loop_guard_counts, on=bool(self.service.loop_guard))   # (what the loop guard did since start)
            active = self.service.active
            writing = len(self.service.current_requests)        # (of the active ones, those past their prompt)
            spec_off = bool(self.service.current_requests) and all(r.spec_off for r in self.service.current_requests)
            prios = {r.priority for r in self.service.running}  # (R122: the live state says at which priority it runs,
            priority = prios.pop() if len(self.service.running) == 1 else None   #  and the Monitor tags high/low)
            paused = any(r.paused_for_priority for r in self.service.running)
            now = time.time()
            convs = self.service._convs_list(now)               # (one entry per conversation: the Monitor's Conversations)
            # PLAN-conv-titles step 4: the grouping - one entry per client session with a conversation in the
            # table, carrying its label, its compaction story and the summaries of its engine conversations
            # (the Monitor groups its rows by it; /metrics carries it so other tools can group too)
            in_table = {e["session"] for e in convs if e.get("session")}
            sessions = []
            for sid, rec in self.service.conv_sessions.items():
                if sid not in in_table:
                    continue
                sc = [dict(s) for s in rec["convs"].values()]
                sessions.append({"session": sid, "label": rec["label"],
                                 # the turn count continuing across compactions: every conversation of the
                                 # session's turns, not just the current one's
                                 "turns": sum(s["turns"] for s in sc),
                                 "compacted": rec.get("compacted", 0),
                                 "last_compaction_at": rec.get("last_at"),
                                 "last_compaction_ctx": rec.get("last_ctx"),
                                 "convs": sc})
            ended = list(self.service.ended)
            chats = self.service._chats_list(now)               # (every chat queued or with the engine, its own figures)
        progress = getattr(self.service.engine, "progress", None)
        if s.get("busy") and reading_n:
            state = "reading"                           # (aggregate for older code: any chat reading is reading)
        elif s.get("busy"):
            state = "generating"
        else:
            state = "unloaded" if self.service.unloaded else "idle"
        live = {"state": state, "queued": s.get("queued", 0), "active": active,   # (answering at once: --parallel)
                "writing": writing, "spec_off": spec_off,   # (the request(s) running asked for no drafting)
                "priority": priority, "paused_for_priority": paused,   # (R122: whose turn this is, and whether an
                #  answer is sitting out for one above it - the chats rows carry each request's own)
                "phase": s.get("phase") if s.get("busy") else None,
                "prompt_tokens": s.get("prompt_tokens") if s.get("busy") else None,
                "prompt_read": None, "prompt_total": None, "generated": s.get("generated") if s.get("busy") else None,
                "max_tokens": s.get("max_tokens") if s.get("busy") else None,
                "elapsed_s": round(now - s["started"], 1) if s.get("busy") and s.get("started") else None,
                "tok_s": round(rate, 1) if s.get("busy") and writing else None,
                "tok_s_mean": round(self._tok_s_mean(), 1) if state == "generating" else None,
                "prefill_tok_s_mean": getattr(self.service.engine, "prefill_tok_s_mean", None) if s.get("busy") else None,
                # the engine-total read rate (every chat reading, both drivers) and how many are: the Monitor's live
                # Prefill figure and its label - the mean above stays what one chat's engine reported (as before)
                "prefill_tok_s": round(pre_rate, 1) if s.get("busy") else None,
                "reading_n": reading_n,
                "chats": chats,                         # (every chat queued or with the engine: the "Now" rows)
                "tok_s_window_s": RATE_WINDOW_S if s.get("busy") and writing else None}
        progress = getattr(self.service.engine, "progress", None)
        if state == "reading":
            rd = [c for c in chats if c["state"] == "reading" and c.get("prompt_total")]
            if rd:
                live["prompt_read"], live["prompt_total"] = rd[-1]["prompt_read"], rd[-1]["prompt_total"]
            elif reading_n == 1 and progress:           # (its PP line has not reached the view yet: the engine's own)
                live["prompt_read"], live["prompt_total"] = progress[0], progress[1]
        # U5 read heartbeat (PLAN-u5-read-heartbeat): what the reads in flight report about once a second -
        # stage (staging the reused prefix from RAM, or reading new tokens), done/new (new tokens done of the
        # total) and reused.  A mostly-reused read shows its stage and done/new on the Now card's row by these,
        # and keeps the Throughput card's Prefill slot at "–" while nothing has been read yet (M1: fixed labels).
        live["read_states"] = [{"stage": c["read_stage"], "done": c.get("read_done"), "new": c.get("read_new"),
                                "reused": c.get("read_reused")}
                               for c in chats if c["state"] == "reading" and c.get("read_stage")]
        # several conversations at once: each running one's own figures (Conversations), and the counts summed over them
        live["conversations"], live["ended"] = convs, ended
        live["conversation_sessions"] = sessions        # (PLAN-conv-titles step 4: the rows grouped by client session)
        running_turns = [c["turn"] for c in convs if c.get("turn")]
        if len(running_turns) > 1:
            live["generated"] = sum(t["generated"] for t in running_turns)
        # the prompt the conversation cache already held (the Monitor's Context bar), from the engine's PP lines
        live["prompt_reused"] = progress[2] if s.get("busy") and progress and len(progress) > 2 else None
        engine = {"model": self.service.model, "model_label": self.service.model_label, "max_context": self.service.engine.max_context,
                  "model_name_pretty": self.service.model_name_pretty, "model_quant": self.service.model_quant,
                  "images": self.service.vision is not None,
                  # (the engine's INFO facts - minus the ledger's raw report line (P2 item 5): it rides the
                  #  structured "mem" section below, never twice)
                  **{k: v for k, v in (getattr(self.service.engine, "info", {}) or {}).items() if k != "mem"},
                  "saguaro_version": SAGUARO_VERSION,
                  "trained_context": self.service.trained_context,
                  **({"dspark": self.service.dspark} if self.service.dspark is not None else {})}
        # the drafters on (empty: drafting is off): the Monitor's Speculation says "off", or the draft acceptance
        engine["speculation"] = speculation_modes(engine, lookup=self.service.lookup)
        with self.service.status_lock:
            reload = dict(self.service.reload) if self.service.reload else None
        tel = self.service.telemetry.snapshot() if getattr(self.service, "telemetry", None) else {"now": {}, "history": {}, "static": {}}
        # the GLM engine's expert tiers (STAT lines): the latest reading and the recent series for the sparklines
        tiers = None
        stat = getattr(self.service.engine, "stat", None)
        if stat:
            sh = list(getattr(self.service.engine, "stat_history", []) or [])
            tiers = {"now": stat, "history": {k: [s.get(k) for s in sh] for k in
                                              ("tok_s", "ms_tok", "vram_hit", "ram_fetch", "disk", "promo",
                                               "cpu", "ram", "disk_mb", "engram_ms")}}   # (the last four: DeepSeek's)
            gb = self.service._gaveback.poll(getattr(self.service.engine, "log_path", None),
                                     getattr(self.service.engine, "log_start", None))   # (ADDENDUM 6, from its log lines)
            if gb > 0:
                tiers["ram_gaveback_gb"] = round(gb, 2)
        hw = dict(tel["now"])
        cards = hw.pop("vram", None)                      # (each card's processes: for the GPU map only)
        return {"engine": engine, "live": live, "tiers": tiers, "gpu_map": self._gpu_map(cards),
                "mem": mem_ledger.section(getattr(self.service.engine, "info", None)),   # (P2 item 5: the ledger per owner;
                #  None until the engine reports - every build before the ledger's says nothing)
                # P5 item 8 (SCHED-7 / OBS-3): the per-rank expert ledger - hits / misses / bytes per rank (monotonic),
                # and the sum across the ranks (the per-rank table adds up to it).  Each request counts under its own
                # rank (P5 item 4); one with no rank counts under rank 5.
                "expert_ranks": self.service.expert_counters.snapshot(),
                "expert_totals": self.service.expert_counters.totals(),
                # one row per copy of the model (serve/host_copies.py); absent for a single engine
                **({"copies": self.service.engine.copies_view()} if hasattr(self.service.engine, "copies_view") else {}),
                "context": self.service._engine_context(convs),   # (the engine's Context panel: PLAN-context-panel)
                "requests": hist[::-1][:None if all_requests else 12],
                "requests_kept": len(hist), "totals": totals, "loop_guard": guard, "hardware": hw,
                "hardware_static":
                tel["static"], "history": tel["history"], "time": now, "reload": reload, "storage": self.service.storage(),
                "savings": self.service.savings.summary() if self.service.savings is not None else None}

    def v1_status(self) -> dict:
        """GET /v1/status: what this server is and does, for a client that would rather ask than guess (a front-end
        that polls its OpenAI-compatible server's status, collabosm's for one): the model and its window, images,
        the APIs, what is running, and the last request's timings in llama.cpp's names.  /metrics has the rest."""
        with self.service.status_lock:
            s, totals = dict(self.service.status), dict(self.service.totals)
            last_t, last_at = (dict(self.service.last_timings) if self.service.last_timings else None), self.service.last_request_at
            active = self.service.active
        tel = self.service.telemetry.snapshot() if getattr(self.service, "telemetry", None) else {"now": {}, "static": {}}
        hw, static = tel.get("now") or {}, tel.get("static") or {}
        places = max(1, int(getattr(self.service.engine, "multi", 0) or 0))   # requests the engine answers at once

        def scaled(v, unit, digits=0):
            return round(v / unit, digits) if isinstance(v, (int, float)) else None

        busy, ctx = bool(s.get("busy")), self.service.engine.max_context
        images = self.service.vision is not None
        return {
            "service": "maya", "model": self.service.model,
            "engine": (getattr(self.service.engine, "info", {}) or {}).get("version"),
            "started": int(self.service.started_at), "uptime_s": int(time.time() - self.service.started_at),
            "cache_max_tokens": ctx,
            "context": {"native": ctx, "max_positions": ctx},
            "concurrency": {"serving": places, "requested": places},   # more than that wait their turn
            "dialects": ["/v1/chat/completions", "/v1/responses", "/v1/messages"],
            "responses": {"cache": self.service.responses.stats(), "jobs": self.service.response_jobs.stats(),
                          "structured_outputs": {"mode": "validate-before-publish", "schema_draft": "2020-12",
                                                 "constrained_decoding": False}},
            "vision": {"enabled": images, "available": images,
                       "error": None if images or (getattr(self.service.engine, "info", {}) or {}).get("vision") != "off"
                       else "the model's vision tower did not load (the server's log says why)"},
            # (a Windows APU: Windows' commit - the page file - kept experts off the GPU; either engine's NOTE says so)
            "memory_note": (lambda i: None if not i.get("gpu_commit_capped_gb") else
                            f"{i['gpu_commit_capped_gb']} GB of experts stay off the GPU: Windows' page file is too small; "
                            f"a page file of {i.get('pagefile_hint_gb')} GB keeps them on the GPU")(
                                getattr(self.service.engine, "info", {}) or {}),
            "activity": {"requests": totals["requests"] + max(int(busy), active),
                         "in_flight": max(int(busy), active) + int(s.get("queued") or 0),
                         # the FIFO's state: a queue whose first waiter is old while nothing runs is stuck, not busy
                         "queue": {"waiting": int(s.get("queued") or 0),
                                   "first_waited_s": round(self.service.fifo.oldest_wait(), 1),
                                   "places": self.service.fifo.capacity},
                         "last_request_at": int(last_at) if last_at else None},
            "last_timings": last_t,
            "machine": {
                "at": int(time.time()),
                "gpu": {"name": static.get("gpu_name"), "used_mib": scaled(hw.get("gpu_mem_used"), 2 ** 20),
                        "total_mib": scaled(hw.get("gpu_mem_total"), 2 ** 20), "util_pct": hw.get("gpu_util"),
                        "temp_c": hw.get("gpu_temp"), "power_w": hw.get("gpu_power")} if static.get("gpu_name") else None,
                "ram": {"used_gib": scaled(hw.get("ram_used"), 2 ** 30, 1),
                        "total_gib": scaled(hw.get("ram_total"), 2 ** 30, 1)} if hw.get("ram_total") else None}}

    def _gpu_map(self, cards):
        """What fills each GPU (serve/gpu_map.py): the engine's VRAM lines and NVML's cards, with the engine's and the
        vision encoder's processes told apart from other programs; None for an engine without VRAM lines."""
        report = getattr(self.service.engine, "vram", None)
        if not report:
            return None
        proc = getattr(self.service.engine, "proc", None)
        v = self.service.vision
        vproc = getattr(v, "proc", None) if v is not None else None
        lent = v is not None and getattr(v, "lend", None) is not None and (vproc is not None or getattr(v, "owed", False))
        listed = {pid for c in cards or [] for pid in c.get("procs") or {}}
        return gpu_map.view(report, cards, gpu_map.nvml_pids(proc.pid if proc is not None else None, listed),
                            gpu_map.nvml_pids(vproc.pid if vproc is not None else None, listed), lent, now=time.monotonic())
