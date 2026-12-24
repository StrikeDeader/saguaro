"""serve/test_saguaro_fake.py - the saguaro-fake stand-in (PLAN-p1-gpu-fake item 2; ARCH-saguaro 15's L2 line:
"server suites against saguaro-fake (no mocks of the engine protocol)"): the real driver (serve/qfn_engine.py's
StrataEngine) against models/fake/saguaro_fake.py - no GPU, no engine build, no inline fake in the test.

What the stand-in owes the server, and what these pin:
  * it starts and says what it is (the INFO facts, READY with its capability words), so a config that names it
    loads like any engine;
  * a request is answered with the fake model's tokens (models/fake: logits = hash(tokens)) - the same tokens the
    model declares, so a test can pin them without a card;
  * an admission refused once is waited out and ANSWERED on the retry (BRA 0 solo -> the engine's own give
    completes within NO_ROOM_WAIT_S, a slot is tried again - paul-kv-giveway-164k-2's RCA item C: a conversation
    within the context is not failed for one refusal);
  * a card that can NEVER hold the prompt's K/V - the need past everything the card can free (the capacity rule
    itself, not just the knob) - ends the request with the clear error carrying the numbers within seconds, not a
    wait for ever (wait-forever-refusal: the int-14a hang's shape - the 1.3.10 driver retried such a refusal for
    ever, 319 identical retries in ref/fake-requests.log);
  * a long prompt read gives way to a shorter queued admission within its own admission (the engine's give-way:
    PAUSED/RESUMED in its log - nothing is answered YIELDED and the driver resends nothing, PLAN-takeover-dead-code
    item 2), and the read goes on from where it stopped - the give-way's shape on the fakes (the plan's item 1:
    what serve/ and the QFN admission/give-way path need).

    python -m unittest serve.test_saguaro_fake -v
"""
import os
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
from serve.qfn_engine import EngineOutOfVram
import models.fake as MF

SCRIPT = ROOT / "models" / "fake" / "saguaro_fake.py"
KNOBS = ("SAGUARO_FAKE_VRAM_MIB", "SAGUARO_FAKE_ADMIT_FAIL", "SAGUARO_FAKE_ADMIT_WHY",
         "SAGUARO_FAKE_CHUNK", "SAGUARO_FAKE_CHUNK_MS", "SAGUARO_PRIORITY_READS")
TRANSCRIPT = ROOT / "serve" / "fixtures" / "priority-reads-off-transcript.txt"


class SaguaroFakeTest(unittest.TestCase):
    """The driver against the stand-in: each test starts its own engine (the knobs go in BEFORE the start - the
    stand-in is a child and reads them from the environment at its start)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log = Path(self.tmp.name) / "requests.log"
        for key in KNOBS:                       # every knob restored to what it was, whatever a test sets
            old = os.environ.get(key)

            def restore(key=key, old=old):
                if old is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = old

            self.addCleanup(restore)
        self.eng = None
        self.addCleanup(self._unload)

    def _unload(self):
        if self.eng is not None:
            self.eng.unload()

    def start(self, **knobs):
        """Start the stand-in under the real driver (the Popen mock swaps the executable for the script)."""
        for k, v in knobs.items():
            os.environ["SAGUARO_FAKE_" + k] = str(v)
        real = QE.subprocess.Popen
        with mock.patch.object(QE.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(SCRIPT), *cmd[1:]], **kw)):
            self.eng = QE.StrataEngine("saguaro-fake", ["--batch", "2", "--log", str(self.log)])

    def ask(self, ids, max_new=8):
        """One request through the real driver; returns its tokens."""
        return [t for t in self.eng.generate_batched(list(ids), max_new, {}, threading.Event()) if t is not None]

    def ask_first(self, ids, max_new=8, sampling=None):
        """One request through the real driver; returns (the monotonic time its FIRST token arrived, its tokens).
        P4's read-scheduling tests compare first-token times: what priority changes is when a read's first token
        lands, not whether the answer is right (the fake's tokens are the model's own either way)."""
        first, out = None, []
        for t in self.eng.generate_batched(list(ids), max_new, dict(sampling or {}), threading.Event()):
            if t is not None:
                if first is None:
                    first = time.monotonic()
                out.append(t)
        return first, out

    def log_lines(self):
        """The engine's request-log lines (the deterministic transcript: admissions, yields, refusals)."""
        return self.log.read_text(encoding="utf-8").splitlines() if self.log.exists() else []

    def wait_for_log(self, text, timeout=15):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.log.exists() and text in self.log.read_text(encoding="utf-8"):
                return True
            time.sleep(0.02)
        return False

    def test_it_starts_and_says_what_it_is(self):
        self.start()
        self.assertTrue(self.eng.alive(), "the stand-in started")
        self.assertEqual(self.eng.info.get("batch_slots"), 2)
        self.assertEqual(self.eng.info.get("context"), 262144)
        self.assertEqual(self.eng.info.get("kv_bytes_token"), MF.SPEC.kv_bytes_token)
        self.assertEqual(self.eng.info.get("engine"), "saguaro-fake")
        self.assertEqual(self.eng.max_context, 262144)
        self.assertIn("stop", self.eng.ready_words)
        self.assertTrue(self.eng.can_stop)

    def test_a_request_is_answered_with_the_fake_model_s_tokens(self):
        self.start()
        ids = [1000 + i % 90 for i in range(64)]
        tokens = self.ask(ids, 8)
        self.assertEqual(tokens, MF.answer_tokens(ids, 8), "the model's own tokens, hash and all")
        self.assertEqual(self.eng.last.get("generated"), 8)
        self.assertEqual(self.eng.last.get("prompt_tokens"), 64)
        self.assertEqual(self.eng.last.get("finish"), "length")

    def test_an_admission_refused_once_is_waited_out_and_answered_on_the_retry(self):
        # RCA item C (paul-kv-giveway-164k-2): one refusal is the engine's own give completing - the request waits
        # it out (heartbeats), tries a slot again, and is ANSWERED; it is not failed for the refusal.  The bound
        # wait-forever-refusal adds counts refusals in a row with nothing running: ONE is item C's course, not the
        # end (ROOM_IDLE_REFUSALS_MAX is two).
        self.start(ADMIT_FAIL=1)
        self.assertEqual(self.ask([7, 8, 9], 4), MF.answer_tokens([7, 8, 9], 4))
        self.assertTrue(self.wait_for_log("refused=solo"), "the refusal is in the engine's log")
        # the engine goes on: the next request is answered (the knob refused ONE admission)
        self.assertEqual(self.ask([1, 2, 3], 2), MF.answer_tokens([1, 2, 3], 2))

    def test_a_card_that_can_never_hold_the_prompt_ends_with_the_numbers_not_a_wait(self):
        # 1 MiB of card: a 128-token prompt's K/V (128 x 15360 = 1966080 B) is more than the card can EVER free -
        # the capacity rule refuses every admission and the need is past everything the engine can give.  The
        # request ends with the clear error carrying the numbers within seconds (wait-forever-refusal: the 1.3.10
        # driver waited for ever - the int-14a hang's 319 identical retries), and the engine goes on for what fits.
        self.start(VRAM_MIB=1)
        ids = list(range(128))
        self.assertGreater(MF.SPEC.prompt_bytes(len(ids)), 1 << 20)
        t0 = time.monotonic()
        with self.assertRaises(EngineOutOfVram) as cm:
            self.ask(ids, 4)
        took = time.monotonic() - t0
        self.assertLess(took, 30.0, "the hopeless wait ran past seconds - the bound did not fire")
        msg = str(cm.exception)
        for needle in ("128", "262,144", "waiting for a slot cannot answer it"):
            self.assertIn(needle, msg)
        self.assertTrue(self.wait_for_log("refused=solo free=1048576 need=1966080"),
                        "the engine's own numbers are in its log")
        # the engine goes on: a prompt the card CAN hold is answered (only this conversation's need was hopeless)
        self.assertEqual(self.ask([4, 5, 6], 2), MF.answer_tokens([4, 5, 6], 2))

    def test_a_long_read_gives_way_to_a_shorter_one(self):
        self.start(CHUNK=64, CHUNK_MS=10)
        long_ids = [1000 + i % 90 for i in range(4000)]     # 63 chunks at 10 ms: about 0.6 s of reading
        short_ids = [2000 + i % 90 for i in range(200)]
        done = {}

        def ask(name, ids):
            out = self.ask(ids, 8)
            done[name] = (time.monotonic(), out)

        a = threading.Thread(target=ask, args=("long", long_ids))
        a.start()
        self.assertTrue(self.wait_for_log("BGEN 0 4000"), "the long read started")
        time.sleep(0.15)                                    # the long read is under way
        b = threading.Thread(target=ask, args=("short", short_ids))
        b.start()
        a.join(60)
        b.join(60)
        self.assertEqual(done["long"][1], MF.answer_tokens(long_ids, 8))
        self.assertEqual(done["short"][1], MF.answer_tokens(short_ids, 8))
        self.assertLess(done["short"][0], done["long"][0], "the short one was answered during the long read")
        log = self.log.read_text(encoding="utf-8").splitlines()
        # the engine's own give-way (PLAN-takeover-dead-code item 2: the read gives way within its own admission -
        # nothing is answered YIELDED, the driver resends nothing): PAUSED at the chunk boundary, the shorter
        # admission served within the pause, RESUMED at the same token - and the long read's one BGEN note.
        y = [ln for ln in log if ln.startswith("PAUSED")]
        self.assertEqual(len(y), 1, log)
        slot, at = int(y[0].split()[1]), int(y[0].split()[2])
        self.assertGreater(at, 0)
        self.assertLess(at, 4000)
        r = [ln for ln in log if ln.startswith("RESUMED")]
        self.assertEqual(len(r), 1, log)
        self.assertEqual(int(r[0].split()[2]), at, "it went on where it gave way, nothing re-read")
        bg = [ln for ln in log if ln.startswith(f"BGEN {slot} 4000")]
        self.assertEqual(len(bg), 1, log)                   # (the driver resends nothing: one admission)

    def test_priority_on_a_high_read_goes_before_a_longer_normal_one(self):
        # P4-wire step 3: SAGUARO_PRIORITY_READS on, a high request's read goes ahead of a lower-priority one
        # already in flight - the brief's "paused, keeping what it read, when a high request arrives".  The normal
        # read is LONGER (4000 vs 3000 tokens), so #656's shorter-waiter rule stays quiet: only the high level cuts
        # it, which is exactly the new behaviour the flag arms.
        os.environ["SAGUARO_PRIORITY_READS"] = "1"
        self.start(CHUNK=64, CHUNK_MS=10)
        normal_ids = [1000 + i % 90 for i in range(4000)]    # 63 chunks at 10 ms: about 0.6 s of reading
        high_ids = [2000 + i % 90 for i in range(3000)]      # not under half of 4000: #656 would not cut for it
        done = {}

        def run(name, ids, prio):
            done[name] = self.ask_first(ids, 8, {"_priority": prio})

        a = threading.Thread(target=run, args=("normal", normal_ids, QE.PRIO_NORMAL))
        a.start()
        self.assertTrue(self.wait_for_log("BGEN 0 4000"), "the normal read started")
        time.sleep(0.15)                                     # the normal read is under way
        b = threading.Thread(target=run, args=("high", high_ids, QE.PRIO_HIGH))
        b.start()
        a.join(60)
        b.join(60)
        self.assertEqual(done["normal"][1], MF.answer_tokens(normal_ids, 8))
        self.assertEqual(done["high"][1], MF.answer_tokens(high_ids, 8))
        # the high one's first token landed first: it cut the longer normal read, which gave way and went on
        self.assertLess(done["high"][0], done["normal"][0],
                        "the high request's first token came before the longer normal read's")
        log = self.log_lines()
        y = [ln for ln in log if ln.startswith("YIELDED")]
        self.assertEqual(len(y), 1, log)                     # the normal read gave way once, for the high one
        slot, at = int(y[0].split()[1]), int(y[0].split()[2])
        self.assertGreater(at, 0, "it gave way part-way, keeping what it read")
        resend = [ln for ln in log if ln.startswith(f"BGEN {slot} 4000")]
        self.assertTrue(resend, log)
        self.assertEqual(int(resend[-1].split("reused=")[1]), at,
                         "the normal read went on where it gave way, nothing re-read")

    def test_priority_off_the_high_read_waits_its_turn(self):
        # P4-wire step 3, the OFF half: with SAGUARO_PRIORITY_READS unset (the default), the same two requests - a
        # high one arriving into a longer normal read - schedule exactly as before P4.  #656 stays quiet (the high
        # prompt is not under half), nothing gives way, and the normal read's first token lands first.
        os.environ.pop("SAGUARO_PRIORITY_READS", None)
        self.start(CHUNK=64, CHUNK_MS=10)
        normal_ids = [1000 + i % 90 for i in range(4000)]
        high_ids = [2000 + i % 90 for i in range(3000)]
        done = {}

        def run(name, ids, prio):
            done[name] = self.ask_first(ids, 8, {"_priority": prio})

        a = threading.Thread(target=run, args=("normal", normal_ids, QE.PRIO_NORMAL))
        a.start()
        self.assertTrue(self.wait_for_log("BGEN 0 4000"), "the normal read started")
        time.sleep(0.15)
        b = threading.Thread(target=run, args=("high", high_ids, QE.PRIO_HIGH))
        b.start()
        a.join(60)
        b.join(60)
        self.assertEqual(done["normal"][1], MF.answer_tokens(normal_ids, 8))
        self.assertEqual(done["high"][1], MF.answer_tokens(high_ids, 8))
        self.assertLess(done["normal"][0], done["high"][0],
                        "off, the normal read ran on and its first token landed first")
        self.assertEqual([ln for ln in self.log_lines() if ln.startswith("YIELDED")], [],
                         "off, nothing gives way for a high request")

    def test_a_slot_placed_again_never_hands_its_old_answer_s_tokens_to_the_new_one(self):
        # The engine frees a slot at its BDONE and may place the next BGEN there before the old request's consumer
        # has read its last tokens (a slow client).  Each placement reads its own slot lines: A's tail stays A's,
        # B's lines are B's - never A ending on B's tokens, never B eating A's BDONE.
        self.start()
        a_ids = [1000 + i % 90 for i in range(64)]
        b_ids = [2000 + i % 90 for i in range(64)]
        a = self.eng.generate_batched(list(a_ids), 8, {}, threading.Event())
        a_out = [next(t for t in a if t is not None)]         # A answered on slot 0, its consumer pauses here
        deadline = time.monotonic() + 15
        while not any(str(x).startswith("BDONE 0 ") for x in list(self.eng.slot_q[0].queue)):
            self.assertLess(time.monotonic(), deadline, "A's BDONE never came")
            time.sleep(0.01)
        b = self.eng.generate_batched(list(b_ids), 8, {}, threading.Event())
        b_out = [next(t for t in b if t is not None)]         # B placed on slot 0 too (the fake's first free row)
        self.assertEqual([ln for ln in self.log_lines() if ln.startswith("BGEN ")], ["BGEN 0 64 reused=0"] * 2,
                         "B was placed on A's slot")
        got = {}

        def drain(name, gen, out):
            out.extend(t for t in gen if t is not None)
            got[name] = out

        ta = threading.Thread(target=drain, args=("a", a, a_out), daemon=True)
        tb = threading.Thread(target=drain, args=("b", b, b_out), daemon=True)
        ta.start()
        ta.join(20)
        tb.start()
        tb.join(20)
        self.assertEqual(got.get("a"), MF.answer_tokens(a_ids, 8), "A's consumer read only A's tokens")
        self.assertEqual(got.get("b"), MF.answer_tokens(b_ids, 8), "B's consumer read only B's tokens")

    def test_off_engine_lines_match_the_recorded_transcript(self):
        # P4-wire step 3: with the flag off, the engine's own lines are byte-identical to the base's.  The
        # transcript was recorded from the pre-wiring base (a 4000-token normal read under way, a 3000-token high
        # arriving into it, a 500-token low after); this re-runs the same scenario and requires the same lines - no
        # yield, the reads one after another, all on slot 0.
        os.environ.pop("SAGUARO_PRIORITY_READS", None)
        self.start(CHUNK=64, CHUNK_MS=10)
        self.assertTrue(TRANSCRIPT.exists(), "the recorded OFF transcript fixture is missing")
        want = TRANSCRIPT.read_text(encoding="utf-8").splitlines()
        normal_ids = [1000 + i % 90 for i in range(4000)]
        high_ids = [2000 + i % 90 for i in range(3000)]
        low_ids = [3000 + i % 90 for i in range(500)]
        done = {}

        def run(name, ids, prio):
            done[name] = self.ask_first(ids, 8, {"_priority": prio})

        a = threading.Thread(target=run, args=("normal", normal_ids, QE.PRIO_NORMAL))
        a.start()
        self.assertTrue(self.wait_for_log("BGEN 0 4000"), "the normal read started")
        time.sleep(0.15)
        b = threading.Thread(target=run, args=("high", high_ids, QE.PRIO_HIGH))
        b.start()
        a.join(60)
        b.join(60)
        run("low", low_ids, QE.PRIO_LOW)                      # sequential, after both ended
        self.assertEqual(done["normal"][1], MF.answer_tokens(normal_ids, 8))
        self.assertEqual(done["high"][1], MF.answer_tokens(high_ids, 8))
        self.assertEqual(self.log_lines(), want,
                         "off, the engine's lines are exactly the base's recorded transcript")


if __name__ == "__main__":
    unittest.main()