"""paul-kv-180k-2 (Ken's binding, SPEC MEM-7's give-way order, D-002's recency split, CTX-1): v1.3.10-rc2 STILL
refused ~180K on Paul's 24 GB P40 (./ref/paul-rc2-refusal-context.txt): slot 0's answer ended, "slot 0 keeps its
172520 tokens, trimmed to 172524 cells on CUDA0" (a parked batch slot holding its K/V window, follow pools and
backing); a SECOND conversation was restored ("pre-read 164,699 tokens ... from disk") and grew to ~180K on the
SOLO path; 0.2 s later "ERR no VRAM is left for this request's context (180268 tokens)" - the solo_vram_fit
check's line, WITHOUT the cache suffix, so the expert cache's deep give (paul-kv-180k) had run and still left the
request short: what still held the VRAM was the idle slot 0's conversation, and nothing in rc2's give-way reached
it.  The fix (pinned below): before that refusal an IDLE conversation's VRAM gives way (SPEC MEM-7) - vram_reclaim
parks the idle slot's ring (its K/V pages), follow pools and backing to the host tier (the conversation saved
FIRST - disk / the RAM conversation cache - and resumes from there later: no loss), D-002's recency split: the
idle conversation used longest ago first, the slot asking keeps its place - then the fit retries; only a device
fault ends the request.

The properties below, CPU-only (a fake engine speaking the compiled engine's lines, a mirror of the give-way
order's arithmetic, and the engine source pinned):
  * the rc2 sequence at driver level: conversation A is answered and slot 0 keeps it; conversation B is restored
    and grows - the fixed engine parks slot 0 (its park line + BIDLE) and ANSWERS B; A later resumes from the
    host tier / disk and is answered too (no loss); the rc2 engine, the same sequence, refuses B with the
    engine's own numbers (its ValueError - the driver no longer re-casts an ERR text into a memory-refusal class,
    p3-qe-refusals-reland: the classes are D-053's last resort only) - the tests reproduce the failure they fix;
  * the give-way order's arithmetic (the mirror of the engine's): the budget's spare, then fresh room, then the
    expert cache's deep give, then - the LAST customer before a refusal - the idle conversations' parks (D-002:
    oldest first); a refusal stands only where every customer is exhausted; Paul's shape fits with the park and
    is refused without it (rc2's give-way);
  * the driver consumes the park line: BIDLE empties the slot's held conversation (the Monitor's row stops
    claiming its K/V);
  * the engine source pins: the vram_reclaim give-way (saved before it is parked, BIDLE, the busy guards'
    2-not-now, the D-002 selection, the keep exclusion, the ring-only candidacy), the solo_vram_fit's retry loop
    after the cache's deep give, and the refusal site's sticky check (only a device fault ends the request).

    python -m unittest serve.test_paul_kv_180k_2 -v
"""
import contextlib
import io
import queue
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path[:0] = [str(ROOT)]

from serve import qfn_engine as QE

MI = 1 << 20
# Paul's rig (the 1.3.10-rc2 gate's run, ./ref/paul-rc2-refusal-context.txt): one P40, Qwen4-35B-A3B UD-Q4_K_XL,
# --max-context 1048576, --kv-resident 32768, SAGUARO_ELASTIC_SLOTS/_GIVE on.  The model's int8 K/V is 10560 B a
# token over its 10 QSA layers (the engine's own INFO kv_bytes_token= figure).
RING_B_PER_TOK = 10560
KEPT_TOKENS = 172520               # "slot 0 keeps its 172520 tokens, trimmed to 172524 cells on CUDA0"
KEPT_CELLS = 172524
REFUSED_TOKENS = 180268            # "ERR no VRAM is left for this request's context (180268 tokens)"
RESTORED_TOKENS = 164699           # "pre-read 164,699 tokens ... from disk"

# The fake engine: Paul's rc2 sequence - conversation A answered, slot 0 KEEPS it; conversation B restored and
# grown while the card is short.  `--rc2`: the 1.3.10-rc2 give-way (the budget's spare and the cache's deep give,
# then the refusal - the idle slot's ring never gives).  Without it, the fix: the idle conversation parks (its
# park line + BIDLE, the conversation saved first), the fit retries and B is answered; A resumes from disk after.
FAKE = r'''import sys, time
args = sys.argv[1:]
rc2 = "--rc2" in args
KEPT_TOKENS = 172520        # "slot 0 keeps its 172520 tokens, trimmed to 172524 cells on CUDA0"
KEPT_CELLS = 172524
RESTORED_TOKENS = 164699    # "pre-read 164,699 tokens ... from disk"
log = open(args[args.index("--log") + 1], "a")
print("INFO batch_slots=1 slot_cache=1 layer_pause=1 slot_admit=1", flush=True)
print("INFO context=1048576 kv=int8 kv_resident=32768 kv_bytes_token=10560 mtp=0 turbo=0 engine=0.1.49.2", flush=True)
print("READY 1048576 stop pause keepread", flush=True)
REPLY = [11, 12, 257]
CH = 512
held = None        # the conversation slot 0 keeps (its ring, follow pools and backing on CUDA0)
parked = None      # the parked conversation (saved first: the host tier / disk)

def answer(ids):
    got, t0 = 0, time.time()
    while got < len(ids):                       # the read, in chunks (the read runs on the slot's own lines:
        got = min(len(ids), got + CH)           #  PLAN-takeover-dead-code item 2 - the control-line PP/RDONE
        time.sleep(0.002)                       #  read and the BADM hand-off are gone)
    ms = (time.time() - t0) * 1000
    print(f"BRA 0 1 prompt={len(ids)} reused=0 read_ms={ms:.1f} wait_ms=0.0", flush=True)
    for t in REPLY:
        time.sleep(0.005)
        print(f"BT 0 {t}", flush=True)
    print(f"BDONE 0 {len(REPLY)} stop 1.0", flush=True)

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
    conv = ids[0]                               # the conversation's fingerprint: A starts 1000, B starts 5000
    log.write(f"BGEN 0 {len(ids)}\n")
    if conv == 5000:                            # conversation B: restored from disk, grown on the way in
        log.write(f"sessions: reading a {RESTORED_TOKENS}-token conversation back from disk (4.59 GB, 0.7 s)\n")
        log.write("serve: session dir: pre-read %d tokens on the reader pool in 0.7 s\n" % RESTORED_TOKENS)
        log.flush()
        if held == "A" and parked is None:      # slot 0 keeps A and the card is short for B's fit
            if rc2:
                # 1.3.10-rc2's give-way: the budget's spare and the cache's deep give ran, the idle slot's ring
                # never gave, and the request died 0.2 s after the restore
                print("ERR no VRAM is left for this request's context (180268 tokens)", flush=True)
                continue
            # the fix (SPEC MEM-7): the idle conversation's VRAM gives way before any request is refused -
            # the conversation saved FIRST (disk / the RAM conversation cache), then its ring, follow pools and
            # backing go back to the budget (D-002: the idle conversation used longest ago first)
            log.write("batch: no VRAM left for the solo session's context: idle slot 0 parks its %d tokens - "
                      "its K/V window, follow pools and backing give way to the host tier; it resumes from "
                      "there, nothing lost\n" % KEPT_TOKENS)
            log.write("batch: saving slot 0's conversation (%d tokens) before it gives its VRAM to another "
                      "conversation\n" % KEPT_TOKENS)
            log.flush()
            print("BIDLE 0", flush=True)        # (the server: the slot holds nothing now)
            sys.stdout.flush()
            log.write("BIDLE 0\n")
            log.flush()
            time.sleep(0.05)                    # the driver takes the BIDLE before the hand-off
            held, parked = None, "A"
    if conv == 1000 and parked == "A":          # conversation A resumes from the host tier / disk: no loss
        log.write(f"sessions: reading a {KEPT_TOKENS}-token conversation back from disk (4.59 GB, 0.7 s)\n")
        log.flush()
        parked = None
    print("BPLACE 0 new none", flush=True)      # the engine places (PLAN-p5-conv-identity item 5): one slot, row 0,
                                                #  after any give-way parked the idle conversation (BIDLE rides first)
    print("BQ 0 1", flush=True)                 # the request is queued - its read answers on the slot's own lines
    answer(ids)
    held = "A" if conv == 1000 else "B"         # the slot keeps the answered conversation (the rc2 line follows)
    log.write("batch: slot 0 keeps its %d tokens, trimmed to %d cells on CUDA0: its K/V residency starts over\n"
              % (KEPT_TOKENS if conv == 1000 else len(ids), KEPT_CELLS if conv == 1000 else len(ids) + 4))
    log.flush()
'''

PROMPT_A = [1000 + i % 90 for i in range(2000)]     # conversation A (the one slot 0 keeps)
PROMPT_B = [5000 + i % 90 for i in range(2600)]     # conversation B (restored + grown: longer than A)
MAX_NEW = 8
REPLY = [11, 12, 257]


def vram_giveway(need_bytes, spare_bytes, fresh_bytes, cache_room_bytes, idle_slots, park_on=True, give_on=True):
    """The mirror of the engine's give-way order before a VRAM refusal (paul-kv-180k-2, SPEC MEM-7's give-way
    order): the budget's spare, then fresh room the card holds, then the expert cache's deep give (down to its
    working minimum 0), then - the LAST customer before a refusal - the IDLE conversations' VRAM parks
    (D-002's recency split: the idle conversation used longest ago first).  Returns (fits, order, made): `order`
    names the customers in the order the engine asks them; a refusal stands only where every customer is
    exhausted.  `park_on=False` is 1.3.10-rc2's give-way (no vram_reclaim: the idle ring never gives).
    `idle_slots`: [{"slot": b, "bytes": n, "t0": seconds}] - the rings the idle slots keep (the slot asking is
    excluded by the caller, as the engine's `keep` excludes it)."""
    order = ["budget-spare"]
    made = spare_bytes
    if made >= need_bytes:
        return True, order, made
    order.append("fresh-room")
    made += fresh_bytes
    if made >= need_bytes:
        return True, order, made
    if give_on:
        order.append("expert-cache")
        made += cache_room_bytes
        if made >= need_bytes:
            return True, order, made
    if park_on:
        for s in sorted(idle_slots, key=lambda s: s["t0"]):   # D-002's recency split
            order.append("park-slot-%d" % s["slot"])
            made += s["bytes"]
            if made >= need_bytes:
                return True, order, made
    return False, order, made


class PaulsSequenceAtDriverLevel(unittest.TestCase):
    """The driver against the fake engine: the rc2 sequence - slot kept + second conversation restored + grows -
    ANSWERED with the fix (the idle conversation parks, the fit retries, the parked one resumes), refused with
    1.3.10-rc2's give-way.  The tests reproduce the failure they fix."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = Path(self.tmp.name) / "requests.log"
        self.script = Path(self.tmp.name) / "fake_qfn.py"
        self.script.write_text(FAKE, encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def run_requests(self, rc2=False):
        """The three requests against the fake engine (A answered and kept; B restored and grown; A resumed).
        Returns (per-request (tokens, finish, exception), the engine log's text)."""
        real = QE.subprocess.Popen
        extra = ["--rc2"] if rc2 else []

        def popen(cmd, **kw):
            return real([sys.executable, str(self.script), *extra, *cmd[1:]], **kw)

        results = []
        with mock.patch.object(QE.subprocess, "Popen", popen), \
                contextlib.redirect_stdout(io.StringIO()):
            eng = QE.StrataEngine("saguaro-qfn", ["--batch", "1", "--log", str(self.log)])
            try:
                for prompt in (PROMPT_A, PROMPT_B, PROMPT_A):
                    out, raised, finish = [], None, None
                    try:
                        for t in eng.generate_batched(list(prompt), MAX_NEW, {}, threading.Event()):
                            if t is not None:
                                out.append(t)
                        finish = (eng.last or {}).get("finish")
                    except ValueError as e:          # (p3-qe-refusals-reland: the driver no longer re-casts the
                        raised = e                   #  engine's ERR text into a memory-refusal class - it reaches
                                                     #  the caller as the engine's own ValueError; the classes are
                                                     #  D-053's last resort only, _leave_slot's bound)
                    results.append((out, finish, raised))
            finally:
                eng.unload()
        return results, self.log.read_text(encoding="utf-8")

    def test_the_fixed_engine_answers_the_restored_and_grown_conversation(self):
        """The plan's shape: slot 0 keeps its ~172.5K-token conversation; a second conversation is restored from
        disk and grows past what the card's spare and the expert cache can give; the fix parks the idle slot's
        VRAM (saved first - no loss) and the request is ANSWERED - never refused while an idle conversation holds
        the card's VRAM (SPEC MEM-7, CTX-1)."""
        results, log = self.run_requests(rc2=False)
        for i, (out, finish, raised) in enumerate(results):
            self.assertIsNone(raised, f"request {i} was refused: {raised}")
            self.assertEqual(out, REPLY)
            self.assertEqual(finish, "stop")
        # the park ran, the conversation was saved first, and the refusal line never appears
        self.assertIn("idle slot 0 parks its 172520 tokens", log)
        self.assertIn("saving slot 0's conversation", log)
        self.assertIn("BIDLE 0", log)
        self.assertNotIn("no VRAM is left for this request's context", log)

    def test_the_parked_conversation_resumes_with_no_loss(self):
        """The parked conversation resumes from the host tier / disk later - no loss: conversation A's turn after
        the park reads back from disk and is answered (its tokens the engine's own keep line names)."""
        results, log = self.run_requests(rc2=False)
        self.assertIsNone(results[2][2])
        self.assertEqual(results[2][0], REPLY)   # (A answered after the park: the resume, not a refusal)
        self.assertIn("reading a 172520-token conversation back from disk", log)

    def test_the_rc2_give_way_refuses_the_same_sequence(self):
        """1.3.10-rc2's give-way (the budget's spare + the cache's deep give, no park) refuses conversation B
        with the engine's own numbers - the test reproduces the failure the fix repairs (./ref/paul-rc2-refusal-
        context.txt's line).  p3-qe-refusals-reland: the refusal reaches the caller as the engine's ValueError
        carrying "180268" - the driver no longer re-casts it into a memory-refusal class (the classes are D-053's
        last resort only, _leave_slot's bound); the fixed engine never prints the line at all (pinned above)."""
        results, log = self.run_requests(rc2=True)
        self.assertEqual(results[0][0], REPLY)   # (A is answered and kept, as in the run)
        out, finish, raised = results[1]
        self.assertIsNotNone(raised)
        self.assertIsInstance(raised, ValueError)
        self.assertNotIsInstance(raised, QE.EngineNonFinite)   # (never the #879 retry-once path)
        self.assertIn("180268", str(raised))
        self.assertEqual(out, [])
        self.assertIsNone(finish)


class BidleEmptiesTheHeldConversation(unittest.TestCase):
    """The driver's half of the park line: BIDLE <slot> empties the slot's held conversation (the Monitor's row
    stops claiming its K/V; a slot that holds nothing claims nothing)."""

    def test_bidle_empties_slot_held(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "engine.log"
            eng = QE.StrataEngine.__new__(QE.StrataEngine)

            class Proc:
                stdout = iter(["BIDLE 0\n", "BIDLE 1\n"])

            eng.proc, eng.lines, eng.slot_q = Proc(), queue.Queue(), []
            eng.slot_held = [[1, 2, 3], [4, 5]]
            eng.slot_busy = [False, False]
            eng.slot_cv = threading.Condition()
            eng.log = open(p, "a", encoding="utf-8")
            t = threading.Thread(target=eng._pump)
            t.start()
            t.join(5)
            eng.log.close()
        self.assertEqual(eng.slot_held, [[], []])

    def test_bidle_leaves_a_busy_slots_conversation(self):
        """(the driver's own rule: a slot busy with a request keeps its booked conversation - the BIDLE is taken
        at the slot's rest.)"""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "engine.log"
            eng = QE.StrataEngine.__new__(QE.StrataEngine)

            class Proc:
                stdout = iter(["BIDLE 0\n"])

            eng.proc, eng.lines, eng.slot_q = Proc(), queue.Queue(), []
            eng.slot_held = [[1, 2, 3]]
            eng.slot_busy = [True]
            eng.slot_cv = threading.Condition()
            eng.log = open(p, "a", encoding="utf-8")
            t = threading.Thread(target=eng._pump)
            t.start()
            t.join(5)
            eng.log.close()
        self.assertEqual(eng.slot_held, [[1, 2, 3]])


class GiveWayOrderArithmetic(unittest.TestCase):
    """The give-way order's mirror (the engine's solo_vram_fit + vram_reclaim): the order of the customers and
    the verdict - a refusal stands only where every customer is exhausted."""

    def test_pauls_shape_fits_with_the_park_and_is_refused_without_it(self):
        """Paul's P40 at 04:18:57: the request needs 180268 tokens' ring (1.77 GiB); the budget's spare and
        fresh room give 96 MiB, the expert cache - given down to its working minimum while slot 0's ring grew -
        gives nothing more.  1.3.10-rc2's give-way stops there: refused.  With the idle conversation's park (the
        172524 cells' ring slot 0 keeps) the request FITS: answered, never refused (SPEC MEM-7, CTX-1)."""
        need = REFUSED_TOKENS * RING_B_PER_TOK
        spare_fresh = 96 * MI
        cache_room = 0                           # (the cache's give-way room already went to slot 0's ring)
        idle = [{"slot": 0, "bytes": KEPT_CELLS * RING_B_PER_TOK, "t0": 1.0}]
        fits, order, made = vram_giveway(need, 64 * MI, 32 * MI, cache_room, idle, park_on=True)
        self.assertTrue(fits)
        self.assertEqual(order, ["budget-spare", "fresh-room", "expert-cache", "park-slot-0"])
        self.assertGreaterEqual(made, need)
        fits, order, made = vram_giveway(need, 64 * MI, 32 * MI, cache_room, idle, park_on=False)
        self.assertFalse(fits)                   # (rc2's give-way: the idle ring never gives)
        self.assertEqual(order, ["budget-spare", "fresh-room", "expert-cache"])
        self.assertLess(made, need)

    def test_the_cache_gives_before_any_conversation_parks(self):
        """MEM-7's order: the expert cache's deep give runs before the idle conversations' VRAM gives - the
        cache is the first to give way, the conversation the last customer before a refusal."""
        need = 100 * MI
        idle = [{"slot": 0, "bytes": 200 * MI, "t0": 1.0}]
        fits, order, _ = vram_giveway(need, 0, 0, 150 * MI, idle)
        self.assertTrue(fits)
        self.assertEqual(order, ["budget-spare", "fresh-room", "expert-cache"])   # (the cache alone covers it)
        fits, order, _ = vram_giveway(need, 0, 0, 50 * MI, idle)
        self.assertTrue(fits)
        self.assertEqual(order[-1], "park-slot-0")                                  # (the cache short: the park)

    def test_d002_the_idle_conversation_used_longest_ago_parks_first(self):
        """D-002's recency split: two idle conversations hold the card's VRAM; the one used longest ago (t0) is
        asked first - and the order the engine runs is the order the mirror names."""
        need = 180 * MI
        idle = [{"slot": 1, "bytes": 100 * MI, "t0": 5.0},      # (used more recently)
                {"slot": 0, "bytes": 100 * MI, "t0": 1.0}]      # (used longest ago)
        fits, order, _ = vram_giveway(need, 0, 0, 0, idle)
        self.assertTrue(fits)
        self.assertEqual(order, ["budget-spare", "fresh-room", "expert-cache", "park-slot-0", "park-slot-1"])
        self.assertLess(order.index("park-slot-0"), order.index("park-slot-1"))
        # one park does not cover it: both park, oldest first, and the request still fits exactly
        fits, order, made = vram_giveway(200 * MI, 0, 0, 0, idle)
        self.assertTrue(fits)
        self.assertEqual(made, 200 * MI)

    def test_the_refusal_stands_only_when_every_customer_is_exhausted(self):
        """A refusal is the last resort: no spare, no fresh room, no cache room, no idle conversation holding
        VRAM - then, and only then, the request is refused (the engine says so, as today)."""
        need = 100 * MI
        fits, order, made = vram_giveway(need, 10 * MI, 5 * MI, 0, [])
        self.assertFalse(fits)
        self.assertEqual(order, ["budget-spare", "fresh-room", "expert-cache"])
        self.assertLess(made, need)
        # ... and with one idle conversation left to park, it is not a refusal any more
        fits, order, _ = vram_giveway(need, 10 * MI, 5 * MI, 0, [{"slot": 0, "bytes": 90 * MI, "t0": 1.0}])
        self.assertTrue(fits)
        self.assertEqual(order[-1], "park-slot-0")

    def test_a_give_that_covers_at_the_spare_never_asks_the_others(self):
        """The cheapest customer first: the budget's spare alone covers the request - the cache and the idle
        conversations are never asked (their bytes stay put)."""
        fits, order, made = vram_giveway(50 * MI, 60 * MI, 0, 100 * MI,
                                         [{"slot": 0, "bytes": 100 * MI, "t0": 1.0}])
        self.assertTrue(fits)
        self.assertEqual(order, ["budget-spare"])


class EngineSourcePins(unittest.TestCase):
    """The engine half, pinned at its source (engines/qfn/src/program/generate.cpp): the solo_vram_fit's give-way
    ends with the idle conversation's park and retries; vram_reclaim saves before it parks, tells the server
    (BIDLE), keeps the asking slot's place, asks the longest-idle conversation first, and answers 2 - not now -
    while a read or window is in flight; only a device fault ends the request."""

    @classmethod
    def setUpClass(cls):
        # main() after its load half
        cls.src = ((ROOT / "models/qfn/qfn_engine.cpp").read_text(encoding="utf-8")
                   + (ROOT / "engines/qfn/src/program/generate.cpp").read_text(encoding="utf-8"))
        cls.batch_src = (ROOT / "engines/qfn/include/saguaro_qfn/obs/batch_stats.hpp").read_text(encoding="utf-8")

    def test_the_solo_vram_fit_parks_idle_conversations_and_retries(self):
        """(PLAN-p3-delete-solo-session: the fit is main_vram_fit, a GEN 1 measurement read's; the same give-way.)
        pin: after the budget's spare and the cache's deep give, the fit asks vram_reclaim and RETRIES
        the fit after every park; the refusal stands only where the park loop ended with nothing fitted.  The
        rc2 shape - the cache's give and then an immediate refusal, the idle ring never reached - is gone."""
        self.assertIn("while (vram_reclaim && !fit && vram_reclaim(k, -1, false) == 0) {", self.src)
        self.assertIn("fit = strata::core::session_vram_fit(u, cells, rope_cells);", self.src)
        self.assertIn("if (!fit) return false;", self.src)
        # the cache's deep give is now a step, not the last word (the old early return is gone)
        self.assertIn("if (give_on && gv[k].lo > 0) {", self.src)
        self.assertNotIn("if (!give_on || gv[k].lo <= 0) return false;", self.src)
        # the plan's binding, named where it binds
        self.assertIn("SPEC MEM-7's give-way order, D-002's recency split, CTX-1", self.src)

    def test_vram_reclaim_saves_before_it_parks_and_tells_the_server(self):
        """pin: the park saves the conversation FIRST (persist_slot - disk / the RAM conversation cache), then
        gives its ring, follow pools and backing back (session_slot_fit to 1 cell + session_zero), then tells
        the server (BIDLE - the driver empties the slot's held conversation) and refills the caches."""
        body = self.src.split("vram_reclaim = [&](size_t k, int keep, bool may_lose) -> int {")[1] \
                        .split("struct RamReclaimScope")[0]
        i_save = body.find('save_for_give(c, "it gives its VRAM to another conversation", keep, direct)')
        i_trim = body.find("(void) strata::core::session_slot_fit(u, 1, true);")
        i_zero = body.find("strata::core::session_zero(u, g, nullptr, nullptr);", i_trim)   # (the CUDA branch's: mac-slotgive's Metal #if branch parks with window_kv_give and zeroes with its own session_zero earlier in the body, so this pin - the CUDA give-way's order - finds its zero past the trim)
        i_bidle = body.find('strata::platform::protocol_printf("BIDLE %d\\n", j);')
        i_refill = body.find("elastic_idle(q, false, -1);")   # (q1-rc3-fixes: settle only, no take-back)
        self.assertGreater(i_save, 0)
        self.assertLess(i_save, i_trim)           # (saved before it is parked: no loss)
        self.assertLess(i_trim, i_zero)
        self.assertLess(i_zero, i_bidle)
        self.assertLess(i_bidle, i_refill)
        self.assertIn("it resumes from there, nothing lost", body)

    def test_vram_reclaims_selection_and_guards(self):
        """pin: the slot asking keeps its place (keep); the idle conversation used longest ago (D-002, sl.t0)
        parks first; only a slot holding a ring on the short card is a candidate (a resting slot's ring is at 1,
        a host-copy-only slot has no VRAM to give); a read or window in flight answers 2 - not now."""
        body = self.src.split("vram_reclaim = [&](size_t k, int keep, bool may_lose) -> int {")[1] \
                        .split("struct RamReclaimScope")[0]
        # (q1-rc3-fixes: the choice moved to vram_park_pick.hpp - the admission's own slot is a candidate too,
        #  serve/test_paul_kv_rc3.py.  p3-evict-conversations: the candidates are the conversations'
        #  evictables' face (ConvCand, cc) and the pick is idle_vram_pick's - vram_park_pick's rules over
        #  them, the same pick as before; the busy set only grew - paused, reading and stopping slots too)
        self.assertIn("cc[(size_t) b].busy = sl.active || sl.reading || sl.partial || adm_queued[(size_t) b] ||", body)
        self.assertIn("cc[(size_t) b].holds = bslot_ss[k][(size_t) b]->slot_cells > 1 || bslot_ss[k][(size_t) b]->resting;", body)
        self.assertIn("cc, slot_saves, keep, may_lose, sdir ? sdir->bytes() : 0, park_clock(),", body)
        self.assertIn("if (conc_serving || in_prompt_read || adm_active ||", body)
        self.assertIn("share_live || cy_held_n > 0 || pipe_inflight()) return 2;", body)
        # the declaration beside ram_reclaim's, with the same 0/1/2 contract
        self.assertIn("std::function<int(size_t, int, bool)>& vram_reclaim = state_.vram_reclaim;", self.src)

    def test_only_a_device_fault_ends_the_request(self):
        """pin: the refusal site keeps the sticky check BEFORE the ERR (a poisoned context names the fault and
        ends the process; only a living context is told it ran out of memory) - the park's own sync failure
        answers as ram_reclaim's, into that same check."""
        # (PLAN-p3-delete-solo-session: the solo request path's ERR is gone - D-001/CTX-1, no refusals; the sticky
        #  check stays before the measurement read's own)
        i_sticky = self.src.find('strata::core::device_fatal_if_sticky("main_vram_fit before the measurement read");')
        self.assertGreater(i_sticky, 0)
        self.assertNotIn("ERR no VRAM is left for this request's context", self.src)
        body = self.src.split("vram_reclaim = [&](size_t k, int keep, bool may_lose) -> int {")[1] \
                        .split("struct RamReclaimScope")[0]
        self.assertIn("if (strata::core::device_sync() != cudaSuccess) return 1;", body)
        # and the scope ends vram_reclaim's captures with ram_reclaim's
        self.assertIn("~RamReclaimScope() { f = nullptr; v = nullptr; }", self.src)
        self.assertIn("ram_reclaim_scope{ram_reclaim, vram_reclaim};", self.src)

    def test_a_host_clear_regrows_the_tier_capped_and_off_the_serve_thread(self):
        """paul-oom-followups item 2 (review M1): the beta.8 floor crossings were the host-pressure CLEAR's
        Broker::regrow - the whole trimmed tier re-read into all of MemAvailable on the serve thread (an 11.8 s
        "park tick" stall, then the OOM kill).  The clear no longer calls it; it asks the tier's background
        take-back for one round cut by clear_take_back_bytes (D-019's reserve + the K/V's room to the guarantee).
        The pressure tick's quiet guard is unchanged: the tick never runs mid-read (the serve thread is inside the
        read), so the dead read-time gate is gone."""
        self.assertNotIn("hbroker->regrow()", self.src)
        self.assertIn("strata::core::host_grow::clear_take_back_bytes(", self.src)
        self.assertIn("if (want > 0 && src.take_back_request(want)) gb_last_take = Clock::now();", self.src)
        self.assertIn("gb_fake < 2 && !conc_serving && !in_prompt_read && !share_live", self.src)
        self.assertNotIn("read_live", self.src)
        self.assertNotIn("mid-read under the host reserve", self.src)

    def test_the_ledger_and_the_guarantee_count_the_turn_save_images(self):
        """paul-oom-followups item 3: the run-3 ledger's "other" column (3-6 GiB) was the session folder's
        write-behind turn saves (the captured SessionLogTurn images queued for its writer - a whole capture
        holds the conversation's whole K/V once more) and the PLE row cache's resident rows.  The ledger now
        names both (sdir->pending_bytes(), the folder's own count) and the host guarantee counts the turn
        save's whole capture beside the park pool's image (two conversation images a cell)."""
        self.assertIn("const uint64_t saves = stats.sdir != nullptr ? stats.sdir->pending_bytes() : 0;", self.batch_src)
        self.assertIn("stats.ple_table.row_cache_rows() * stats.ple_table.row_bytes()", self.batch_src)
        self.assertIn("turn saves %.2f, the PLE rows %.2f", self.batch_src)
        self.assertIn("const uint64_t image = kv_host_one_conv + kv_host_one_conv;", self.src)
        self.assertIn("whole capture %.1f KiB", self.src)


if __name__ == "__main__":
    unittest.main()