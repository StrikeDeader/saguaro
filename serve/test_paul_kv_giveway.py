"""paul-kv-giveway-164k (Ken 12-15 RULE: the context wins over the caches): a ~164K conversation on Paul's 24 GB
P40 was refused 72 times - "batch admission failed: elastic slots: the slot budget (SAGUARO_ELASTIC_SLOTS_MIB) has
no room for 164374 cells in slot 0" - because the admission's give of the expert cache stopped at its 128-slot
floor (give_floor) and the driver then turned the refusal into EngineOutOfVram ("try it again").  The fix (step 2):
admission, a decoding slot's grow, the solo session's VRAM window and a conversation's YaRN rows give the expert
cache down to its working minimum (0: evicted experts compute from the RAM tier - slower, never refused), the budget
refusal says what the give-way had done, and the start says the card's guaranteed context (step 5's engine half);
the setup prices the give-way room at load (step 5: a card configured with 1M context had better handle what it is
configured with - decided at setup, never mid-conversation).

The properties below, CPU-only (a fake engine speaking the compiled engine's lines, plus the two sources pinned):
  * the admission in its slot: a request is queued on its slot's lines (BPLACE + BQ, the read silent, BRA 1 -
    PLAN-takeover-dead-code item 2: no control-line PP/RDONE/T/DONE/BADM), the slot decodes on its own BT lines
    and its own BDONE - the answer completes, every token counted;
  * the 164K case's shape at driver level (Paul's rig: one card, no "parallel", --batch 1, a 1M-context engine):
    the conversation completes; and a first admission the card refuses while another request runs goes on in the
    slot on the retry once that request's memory is coming back - no permanent refusal while the engine can give;
  * two long conversations at once (--batch 2): both hand over and complete;
  * the engine source pins: the admission's fits and a decoding slot's grow give to floor 0, the refusal carries
    the give-way's tail after the prefix the server classifies on, and the start states the guaranteed context with
    a loud WARNING when the configured --max-context is past it;
  * the RCA's items A and E (paul-kv-giveway-164k-2): the admission rests the solo session's VRAM ring before the
    slot's fit - one owner per conversation's K/V, never charged twice - and DS4 and GLM give the expert cache
    beyond the load-sized room / down to its working minimum before any refusal stands (source pins);
  * the load-time plan (saguaro.py's qfn_parallel_slot_check with the give-way room priced): Paul's 24 GB card at
    1M passes; a 16 GB card that cannot reach it is refused AT SETUP with the numbers and the context that fits;
    two conversations at once are priced together; the legacy scope (no room priced) is unchanged.

    python -m unittest serve.test_paul_kv_giveway -v
"""
import contextlib
import io
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path[:0] = [str(ROOT)]

from serve import qfn_engine as QE

# Paul's rig's own lines: one P40, Qwen4-35B-A3B UD-Q4_K_XL, --max-context 1048576, --kv-resident 32768,
# --resident-budget-gib 8, SAGUARO_ELASTIC_SLOTS/_GIVE on, no "parallel" (the server passes --batch 1).
FAKE = r'''import sys, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1])
refuse_first = "--refuse-first" in args
log = open(args[args.index("--log") + 1], "a")
print(f"INFO batch_slots={slots} slot_cache=1 layer_pause=1 slot_admit=1", flush=True)
print("INFO context=1048576 kv=int8 kv_resident=32768 kv_bytes_token=10560 mtp=0 turbo=0 engine=0.1.49.2", flush=True)
print("READY 1048576 stop pause keepread", flush=True)
made = 0
nt = 0                       # the fake's token clock (varied across requests, never out of range)
REPLY = [11, 12, 257]
prev = None                  # the last request's prompt, and the tokens made for it (a retry continues it)
sent = 0
busy = set()         # the engine's own view of its occupied slots (PLAN-p5-conv-identity: the engine places)
CH = 512
tries = 0
while True:
    line = sys.stdin.readline()
    if not line:
        break
    line = line.strip()
    if not line or line == "QUIT" or line.startswith(("STOP", "BSTOP", "BYIELD")):
        continue
    f = line.split()
    if f[0] in ("GEN", "GENI"):
        log.write("BROKEN: the driver sent GEN - the solo leg is gone (PLAN-solo-loop-removal step 4)\n")
        log.flush()
        continue
    ids = [int(x) for x in f[-1].split(",")]
    free = [b for b in range(slots) if b not in busy]   # the engine places (PLAN-p5-conv-identity item 5, D-003)
    slot = free[0] if free else 0
    busy.add(slot)
    print(f"BPLACE {slot} new none", flush=True)
    print(f"BQ {slot} 1", flush=True)            # (PLAN-takeover-dead-code item 2: the request is queued - its
    log.write(f"BGEN {slot} {len(ids)}\n")       #  read runs on the slot's own lines)
    log.flush()
    got = 0
    while got < len(ids):                       # the read, in chunks (silent: the read's own answer is the BRA;
        got = min(len(ids), got + CH)           #  the retry's re-read reads nothing new)
        time.sleep(0.005)
    tries += 1
    made = 0                                    # the tokens THIS leg makes
    resume = prev is not None and len(ids) >= len(prev) and ids[:len(prev)] == prev
    want = len(REPLY) - sent if resume else len(REPLY)
    if refuse_first and tries == 1 and not resume:
        # the card's first word on this conversation: the budget refused it (the engine's new tail says what the
        # give-way had done - the driver classifies on the marker alone, field 3 of BRA)
        print(f"BRA {slot} 0 solo", flush=True)
        prev = ids                              # (the refusal read nothing in and made no token: the retry
        busy.discard(slot)                      #  answers the whole conversation)
        continue
    if want <= 0:                               # (the conversation already has its tokens: nothing more to make)
        print(f"BRA {slot} 1 prompt={len(ids)} reused=0 read_ms=1.0 wait_ms=0.0", flush=True)
        print(f"BDONE {slot} 0 stop 1.0", flush=True)
        busy.discard(slot)
        continue
    # the admission goes on in the slot: its tokens ride the slot's own BT lines
    print(f"BRA {slot} 1 prompt={len(ids)} reused=0 read_ms=1.0 wait_ms=0.0", flush=True)
    for _ in range(want):
        time.sleep(0.01)
        print(f"BT {slot} {REPLY[nt % 3]}", flush=True)
        nt, made = nt + 1, made + 1
    sent, prev = sent + made, ids
    print(f"BDONE {slot} {made} stop 1.0", flush=True)
    busy.discard(slot)
'''

PROMPT = [1000 + i % 90 for i in range(2000)]       # a long conversation's prompt (the fake reads it fast)
MAX_NEW = 8
REPLY = [11, 12, 257]


class Handover(unittest.TestCase):
    """The driver against the fake engine: the admission in the slot and the refusals around it."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = Path(self.tmp.name) / "requests.log"
        self.script = Path(self.tmp.name) / "fake_qfn.py"
        self.script.write_text(FAKE, encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def run_request(self, refuse_first=False, busy_other=False, ids=None, max_new=MAX_NEW, batch=1):
        """One request against the fake engine (`refuse_first`: its first admission refuses with the 'solo'
        marker, the retry goes on).  `busy_other`: another slot is busy for a moment, so a refusal waits for it.
        Returns (tokens, the engine's last figures, printed, exception, the slot_busy map)."""
        real = QE.subprocess.Popen
        said = io.StringIO()
        extra = ["--refuse-first"] if refuse_first else []

        def popen(cmd, **kw):
            return real([sys.executable, str(self.script), *extra, *cmd[1:]], **kw)

        with mock.patch.object(QE.subprocess, "Popen", popen), \
                contextlib.redirect_stdout(said):
            eng = QE.StrataEngine("saguaro-qfn", ["--batch", str(batch), "--log", str(self.log)])
            out, raised, last, busy = [], None, {}, []
            try:
                self.freed_at = None
                if busy_other:
                    other = 1 if batch > 1 else 0
                    eng.slot_busy[other] = True
                    def end():
                        with eng.slot_cv:
                            eng.slot_busy[other] = False
                            self.freed_at = time.monotonic()
                            eng.slot_cv.notify_all()
                    threading.Timer(0.6, end).start()
                try:
                    for t in eng.generate_batched(list(ids if ids is not None else PROMPT), max_new,
                                                  {}, threading.Event()):
                        if t is not None:
                            out.append(t)
                except QE.EngineOutOfVram as e:
                    raised = e
            finally:
                last = dict(eng.last or {})
                busy = list(eng.slot_busy)
                eng.unload()
        return out, last, said.getvalue(), raised, busy

    def test_the_solo_to_batch_handover_completes_the_answer(self):
        """Paul's shape's happy path: the request is queued on its slot's lines (BPLACE + BQ), its read runs there
        silently and the slot takes the conversation at BRA 1, decoding the rest on its own lines - the answer
        COMPLETES (not its first token with finish length, the 1.3.4/1.3.9 bug's shape), its end the slot's own
        (stop), every token counted, and the slot is free after."""
        out, last, said, raised, busy = self.run_request()
        self.assertIsNone(raised)
        self.assertEqual(out, REPLY)
        self.assertEqual(last["finish"], "stop")
        self.assertEqual(last["generated"], len(REPLY))
        self.assertFalse(any(busy))
        log = self.log.read_text().splitlines()
        self.assertEqual(len([ln for ln in log if ln.startswith("BGEN")]), 1)
        self.assertFalse([ln for ln in log if ln.startswith(("GEN", "BROKEN"))], log)

    def test_the_164k_case_on_pauls_rig_completes(self):
        """The 164K case's driver-level shape on Paul's rig (one card, --batch 1, a 1M-context engine): the
        conversation completes - with the engine's deep give (pinned below) the admission does not refuse a
        conversation the card can back, and the driver's hand-over answers it."""
        out, last, said, raised, busy = self.run_request()
        self.assertIsNone(raised)
        self.assertEqual(out, REPLY)
        self.assertEqual(last["finish"], "stop")
        self.assertEqual(last["prompt_tokens"], len(PROMPT))

    def test_a_refusal_while_another_request_runs_goes_on_on_the_retry(self):
        """A first admission the card refuses while another request runs: the driver waits for that request to
        end (its memory is coming back), tries a slot again - the prompt reads again into it - and the answer
        completes.  No permanent refusal while the engine can still give way."""
        out, last, said, raised, busy = self.run_request(refuse_first=True, busy_other=True, batch=2)
        self.assertIsNone(raised)
        self.assertEqual(out, REPLY)
        self.assertEqual(last["finish"], "stop")
        self.assertIn("waits for one of 1 running requests", said)
        self.assertIsNotNone(self.freed_at)
        self.assertFalse(any(busy))
        log = self.log.read_text().splitlines()
        self.assertEqual(len([ln for ln in log if ln.startswith("BGEN")]), 2)   # the refusal and the retry
        self.assertFalse([ln for ln in log if ln.startswith(("GEN", "BROKEN"))], log)

    def test_two_long_conversations_at_once(self):
        """--parallel 2 on the one card: two conversations hand over together and both complete - the budget's
        two claims (pinned at setup with the give-way room priced) and the slot hand-over, side by side."""
        real = QE.subprocess.Popen
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "log"
            with mock.patch.object(QE.subprocess, "Popen",
                                   lambda cmd, **kw: real([sys.executable, str(self.script), *cmd[1:]], **kw)), \
                    contextlib.redirect_stdout(io.StringIO()):
                eng = QE.StrataEngine("saguaro-qfn", ["--batch", "2", "--log", str(log)])
                out, err = {}, {}

                def one(k):
                    try:
                        out[k] = [t for t in eng.generate_batched([1000 * k + i % 90 for i in range(2000)],
                                                                  MAX_NEW, {}, threading.Event()) if t is not None]
                        err[k] = None
                    except QE.EngineOutOfVram as e:
                        out[k], err[k] = [], e
                try:
                    th = [threading.Thread(target=one, args=(k,), daemon=True) for k in range(2)]
                    for t in th:
                        t.start()
                    for t in th:
                        t.join(60)
                    state = (any(eng.slot_busy), eng.alive())
                    lines = log.read_text().splitlines()
                finally:
                    eng.unload()
        self.assertEqual(err, {0: None, 1: None})
        self.assertEqual(out, {0: REPLY, 1: REPLY})
        self.assertEqual(state, (False, True))          # (every slot free, the engine on)
        self.assertEqual(len([ln for ln in lines if ln.startswith("BGEN")]), 2)
        self.assertFalse([ln for ln in lines if ln.startswith(("GEN", "BROKEN"))], lines)


class EngineSpeaksTheGiveway(unittest.TestCase):
    """The engine half, pinned at its source (engines/qfn/src/program/generate.cpp, and - for the expert
    give-way's loop - engines/qfn/src/program/evict_experts.cpp, where p3-evict-experts moved it into the
    Evictable): the K/V growth paths give the expert cache down to its working minimum before any refusal,
    the refusal says what the give-way had done, and the start states the card's guaranteed context."""

    @classmethod
    def setUpClass(cls):
        cls.src = (ROOT / "engines/qfn/src/program/generate.cpp").read_text(encoding="utf-8")
        # p3-evict-experts: the expert give-way's loop moved out of main() into ExpertVramEvictable::give
        # (the band's lo/top moved in place - the builder passes &v.lo/&v.top), so the loop's pin follows it.
        cls.exp = (ROOT / "engines/qfn/src/program/evict_experts.cpp").read_text(encoding="utf-8")

    def test_the_admission_and_a_decoding_slots_grow_give_to_the_working_minimum(self):
        """pin: "no refusal path while any cache can still give way" - the admission and a decoding slot's
        grow run through the give-way Broker (p3-grow-path items 2-3; REVIEW-RESULT round 3 F3): the
        Broker's rank-7 seat is sized for the working minimum 0 (every evicted expert computes from the
        RAM tier) and slot_fit keeps ONLY the backing call the Broker's releases feed - the fit's own
        floor give is back as slot_fit_card.hpp's card_fit (beta.5: the Broker's ask under-counts chunk rounding), floor 0
        for admissions and grows; the working-minimum give rides the table's order first.  The routine gives keep
        give_floor.  The 128-slot floor stopping an admission is what left Paul's 164K read refused."""
        self.assertIn("grow_glue.admit(ckey, upto, o.max_new, o.max_context, grow_targets)", self.src)  # the admission walks the table
        self.assertIn("grow_gvev[k] = make_vram_evictable(k, 0);", self.src)   # the Broker's rank-7 seat: working minimum 0
        self.assertIn("slot_fit(b, upto + 1, true, all_quiet, 0)", self.src)      # admission's own fits (x2)
        self.assertIn("slot_fit(b, need, false, quiet, 0)", self.src)             # slot_grow_or_end (x2)
        self.assertIn("int64_t floor) -> int64_t", self.src)                   # give_body takes the floor
        self.assertIn("while (freeable() < need && *lo_ > floor)", self.exp)   # the give loop honours it (p3-evict-experts: moved into the Evictable)
        self.assertIn("const int64_t give_floor = 128;", self.src)             # the routine floor is unchanged
        self.assertIn("give(k, n - spare, give_floor)", self.src)              # free_to_driver: routine
        # F3: slot_fit keeps only the backing call - its floor give is gone (the Broker's rank-7 seat
        # carries the working-minimum give through the table's order, Q7/D-002)
        self.assertNotIn("if (!give_on || gv[k].lo <= floor) return 1;", self.src)
        # a refusal while the cache can still give is gone: the admission's give reaches floor 0 through the table
        self.assertNotIn("if (!give_on || gv[k].lo <= give_floor) return 1;", self.src)

    def test_the_memory_refusal_wording_is_gone(self):
        """pin (p3-delete-engine-refusals-2 rows 3+4): the budget refusal's RAM / VRAM / slot-budget wording and its
        give_tail are gone - a memory shortfall is a wait, and the slot is marked solo (the CTX-1 wait the server
        continues in the main context), never refused with memory wording.  The neutral classification itself is
        host-compiled in serve/test_batch_admit_fallback.py's test_the_engine_speaks_it; the deletion is also pinned
        in tools/test_delete_engine_refusals.py."""
        self.assertNotIn("give_tail", self.src)                                                # row 3: the diagnostic tail is gone
        self.assertNotIn("the slot budget (SAGUARO_ELASTIC_SLOTS_MIB) has no room", self.src)   # row 4: the budget refusal
        self.assertIn('e = "elastic slots: the slot is not backed for this conversation";', self.src)   # the neutral line

    def test_the_start_states_the_guaranteed_context(self):
        """pin (step 5's engine half, Ken 12-15): the load says what the card can guarantee - the budget made at
        load plus the expert cache's give-way room - and warns loudly when the configured --max-context is past
        it: the box decides at setup, a conversation is never discovered mid-answer."""
        self.assertIn("the guaranteed context is", self.src)
        self.assertIn("be reached on this card even after the expert cache gives all it can", self.src)
        self.assertIn("gv[k].cache->bytes_of(gv[k].top)", self.src)   # (the give-way room: every slot the cache can give)

    def test_the_admission_rests_the_solo_ring_before_the_fit(self):
        """(RCA item A, paul-kv-giveway-164k-2: ONE OWNER PER CONVERSATION'S K/V - the solo session's ring rested before
        copy_to_slot fitted the slot.)  PLAN-p3-delete-solo-session: no admission reads in the main context, so the
        copy and the rest are gone: every admission reads into its slot, the conversation charged there only."""
        self.assertNotIn("auto copy_to_slot = [&]", self.src)
        self.assertNotIn("solo_ring_rest", self.src)


class LoadTimePlan(unittest.TestCase):
    """saguaro.py's qfn_parallel_slot_check with the give-way room priced (step 5, Ken 12-15 binding): the
    configured limit is known at load - a card configured with 1M context had better handle what it is configured
    with, or the setup says so WITH THE NUMBERS, not the engine mid-conversation."""

    def check(self, **kw):
        import saguaro as maya
        said = []
        with mock.patch.object(maya, "fail", side_effect=lambda msg, hint="": said.append((msg, hint))):
            maya.qfn_parallel_slot_check(**kw)
        return said[0] if said else None

    def paul(self, **kw):
        """Paul's rig: one P40 (24 GB), Qwen4-35B-A3B UD-Q4_K_XL at 1M, no "parallel" (--batch 1), the elastic
        slots' default 1024 MiB budget, and the card's expert cache's give-way room (its auto-sized cache: the
        VRAM left after the must-stay part - here priced at 17 GiB, qwen4_fit's own figure for the P40)."""
        kw.setdefault("shown", "Qwen4-35B-A3B-UD-Q4_K_XL")
        kw.setdefault("par", 1)
        kw.setdefault("ctx", 1048576)
        kw.setdefault("kv_bytes", 10560)           # (Qwen4-35B-A3B: 10 QSA layers x 1,056 B, qwen4_fit)
        kw.setdefault("n_cards", 1)
        kw.setdefault("env", {})
        kw.setdefault("give_room_mib", 17 * 1024)
        return kw

    def test_pauls_card_reaches_its_configured_context(self):
        """The regression's own config: one P40, 1M context, --batch 1 (no "parallel" key).  The budget alone
        (1 GiB) cannot back a 164K conversation's K/V - the cache's give-way room can (11.07 GB needed against
        1 GiB + 17 GiB), and the engine now gives it at admission (pinned above): the setup writes the config."""
        self.assertIsNone(self.check(**self.paul()))
        self.assertIsNone(self.check(**self.paul(ctx=163909)))   # the conversation that failed 72 times

    def test_a_card_that_cannot_reach_it_is_refused_at_setup_with_the_numbers(self):
        """A 16 GB card whose cache leaves 8 GiB of give-way room cannot reach 1M (11.07 GB of K/V against
        1 GiB + 8 GiB): refused AT SETUP - the numbers, and the context that fits - never mid-conversation."""
        got = self.check(**self.paul(ctx=1048576, give_room_mib=8 * 1024))
        self.assertIsNotNone(got)
        msg, hint = got
        self.assertIn("does not reach", msg)
        self.assertIn("1M", msg)
        self.assertIn("1024", msg)                       # (the budget, named)
        self.assertIn("give-way room", msg)
        self.assertIn("or less", hint)                   # (the way out: the context that fits)

    def test_two_conversations_at_once_are_priced_together(self):
        """--parallel 2: each slot holds its conversation's whole K/V, so the need is par x ctx x the K/V a
        token costs - against the budget plus the give-way room."""
        self.assertIsNone(self.check(**self.paul(par=2, ctx=262144, give_room_mib=6 * 1024)))
        got = self.check(**self.paul(par=2, ctx=262144, give_room_mib=2 * 1024))
        self.assertIsNotNone(got)
        self.assertIn("answers at once", got[0])           # (the two claims priced together)
        self.assertIn("or less", got[1])

    def test_the_legacy_scope_is_unchanged_without_a_priced_room(self):
        """No give-way room priced (a caller that cannot): the batch-admit-fallback's own scope - --parallel N > 1
        against the budget alone, parallel 1 passes.  (serve/test_batch_admit_fallback.py pins this scope's own
        behaviour; this says the new parameter did not change it.)"""
        self.assertIsNone(self.check(**{k: v for k, v in self.paul(give_room_mib=None).items()}))
        got = self.check(**{k: v for k, v in self.paul(par=2, ctx=262144, give_room_mib=None).items()})
        self.assertIsNotNone(got)
        self.assertIn("--parallel 2", got[0])
        self.assertIn("--parallel 1", got[1])            # (the way out, as before)

    def test_lean_or_off_slots_and_several_cards_pass(self):
        self.assertIsNone(self.check(**self.paul(env={"SAGUARO_ELASTIC_SLOTS": "lean"})))
        self.assertIsNone(self.check(**self.paul(env={"SAGUARO_ELASTIC_SLOTS": "0"})))
        self.assertIsNone(self.check(**self.paul(n_cards=2)))   # (each card its own budget)

    def test_qwen4_fits_price_the_expert_rooms_give_way(self):
        """qwen4_fit.fit carries the card's expert room (the auto-sized cache's size - what the engine's give
        path may evict experts for): the number the setup check prices above reads from it."""
        from families import qwen4 as Q4F
        f = Q4F.fit("35b-a3b", "ud-q4_k_xl", [24.0], 32.0)
        self.assertIn("expert_room_gib", f)
        self.assertGreater(f["expert_room_gib"], 0.0)
        d = Q4F.fit("35b-a3b", "ud-q4_k_xl", [24.0], 32.0)   # (the same card: the figure is stable)
        self.assertEqual(d["expert_room_gib"], f["expert_room_gib"])


class Ds4GlmGiveway(unittest.TestCase):
    """The same audit's other engines (RCA item E), pinned at their sources - the refusal-while-cache-holds paths
    the first job's REPORT step 4 listed: DS4's conversation growth asked the expert cache only as far as the
    load-sized take room (el_rmax) allowed, and GLM's fixed-part activation never asked the pool at all while
    pool_give kept a route's experts and the spares.  Both now give the cache down to its working minimum - the
    same minimum QFN's admission gives to (the step 2 above) - slower, never refused.  GPU verification is the
    manager's (the REPORT's card steps)."""

    @classmethod
    def setUpClass(cls):
        cls.ds4 = (ROOT / "src/ds4/ds4_model.cu").read_text(encoding="utf-8")
        cls.glm = (ROOT / "src/core/glm_multi.cu").read_text(encoding="utf-8")

    def test_ds4_asks_the_cache_beyond_the_load_sized_take_room(self):
        """pin: seq_reserve's grow failure steps the take band's floor down (el_deep_take - the expert cache
        beyond the load-sized el_rmax room gives too; what is given is re-indexed with the floor) and retries the
        grow before any refusal stands, and the refusal says the cache gave all it can.  DS4_ELASTIC_TAKE=0's
        opt-out and the load's shape checks (DS4_RECENT, DS4_COPY_SWAP, a read in flight) stand, and a
        tensor-parallel group's members step together (bl20: a member never gives alone)."""
        self.assertIn("size_t el_deep_take(size_t di, size_t bytes)", self.ds4)
        self.assertIn("if (el == nullptr || di >= elt.size() || bytes == 0 || !el_take_env()) return 0;", self.ds4)
        self.assertIn("q.floor -= X;", self.ds4)                       # (the band steps down)
        self.assertIn("q.spg[i + shift] = old_spg[i];", self.ds4)      # (the given granules re-indexed with it)
        self.assertIn("el_group_take_refusal(di, false)", self.ds4)    # (the group's shape, minus the load's room)
        body = self.ds4.split("bool seq_reserve(int s, int64_t tokens, std::string& err) {")[1] \
                        .split("// conversation s's backing back to the pool")[0]
        self.assertIn("el_deep_take(di, (lack - have) * el->gran)", body)
        self.assertIn("if (deep) ok = el->grow(s, tokens, added);", body)
        self.assertIn("the expert cache beyond the load's take room gave all it can", body)

    def test_glm_the_fixed_part_asks_the_pool_and_the_pool_gives_to_its_minimum(self):
        """pin: seq_activate's fixed-part budget check consults the pool first (el_grow_room - the hand-over
        seq_grow's granule loop and seq_reserve_all already used), so a conversation's fixed part no longer
        refuses while the pool holds slots; pool_give steps its floor to the working minimum (0: a route's
        experts compute from the RAM tier or the file) before any refusal stands, and the refusal says every
        expert slot has gone."""
        body = self.glm.split("bool Glm5Model::seq_activate(int s, std::string& err) {")[1] \
                        .split("bool Glm5Model::seq_active(int s) const {")[0]
        self.assertIn("el_backed_ + e.fixed > el_budget_ && !el_grow_room(e.fixed, err)", body)
        self.assertIn("the expert pool gave all it can", body)
        give = self.glm.split("bool Glm5Model::pool_give(size_t bytes, std::string& err) {")[1] \
                        .split("// #8 (ksanislo/saguaro): the budget covers")[0]
        self.assertIn("floor_slots = 0;", give)                        # (the floor steps to the minimum)
        self.assertIn("down to its working minimum: the %d slots a layer it kept", give)
        self.assertIn("every expert slot given - the pool is at its working minimum", give)


if __name__ == "__main__":
    unittest.main()