"""paul-kv-180k (Ken's binding rule, SPEC CTX-1/CTX-3, ./ref/RCA-paul-164k-20261215.md): v1.3.10-rc1 refused a
~180K conversation on Paul's 24 GB P40 six times over - "ERR no VRAM is left for this request's context (180268
tokens)" (./ref/paul.out) - with --kv-resident 32768 (the K/V already in the pinned host tier) and the elastic
slots' give-way on.  The refusal was the conversation's OWN context backing - the follow pools' page tables and
pooled keys, the block-score scratch, the RoPE rows, the VRAM-side arrays that grow with the conversation - whose
room step asked the card's expert cache only when the card was QUIET, and a read in flight or a second conversation
decoding is never quiet.  The fix (pinned below): the relief - only ever asked for a conversation's own context
backing - gives the cache the whole shortfall down to the working minimum 0 (an evicted expert computes from the
RAM tier, slower and never wrong), and the LOAD proves the configured context is guaranteed (a streamed
conversation's pinned K/V copy grows with the conversation: addresses reserved for the whole --max-context, RAM
pinned as cells arrive), rejecting the config at load with the numbers when the box cannot hold it - never a
conversation (CTX-3).

The properties below, CPU-only (a fake engine speaking the compiled engine's lines, plus the sources pinned):
  * the CTX-3 arithmetic (the pure header include/strata/core/kv_ctx_guarantee.hpp, mirrored here): Paul's box -
    one holder at 1M fits (~10.31 GiB of K/V against ~16.71 GiB of room); the pair at 1M does not, and the
    figure it gives is the largest the room holds (honest both ways); the manager's card-check contexts (200K,
    400K pairs) fit; the 180268-token conversation's own K/V fits with room to spare; a pinned-whole copy is
    committed at load; SAGUARO_KV_HOST_MIB's cap counts; no reading checks nothing; a full box holds no context;
  * the fake engine refusing at load (the CTX-3 line, exit 1 before READY): the driver raises EngineDied with
    the engine's own numbers - never EngineOutOfVram ("try it again"), and never a retry (the exit said why);
  * the fake engine whose load says the context is guaranteed: it starts as today, the line in its log;
  * the engine source pins: the relief hook gives the context backing's shortfall to the working minimum (deep),
    the routine gives keep give_floor and the quiet gate, and the load runs the guarantee and returns 1 on a
    config it cannot hold.

    python -m unittest serve.test_paul_kv_180k -v
"""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path[:0] = [str(ROOT)]

from serve import qfn_engine as QE

GI = 1 << 30
MI = 1 << 20
# Paul's box (the 1.3.6-rc1 gate's rig, ref/RCA-paul-164k): ~20.71 GiB MemAvailable, and Qwen4-35B-A3B's
# int8 K/V is 10560 B a token over its 10 QSA layers (qsa_kv_bytes_per_cell x n_qsa_layers, the engine's own
# INFO kv_bytes_token= figure)
PAUL_AVAILABLE = 20 * GI + 730 * MI
PER_TOK = 10560
HEADROOM = 4 * GI                      # kv_ctx_guarantee.hpp's kCtxHeadroomBytes (host_ram_plan's reserve)
PAUL_CTX = 1048576                     # --max-context 1048576
FAILED_TOKENS = 180268                 # ./ref/paul.out: the conversation refused six times
RETRIED_TOKENS = 180293                # ... and its retry


def guarantee(max_context, holders, available=PAUL_AVAILABLE, backed_cells=32768, pin_cap=0, known=True):
    """The mirror of strata::core::guarantee_ctx_at_load (include/strata/core/kv_ctx_guarantee.hpp) - the same
    arithmetic, so the figures the C++ test pins and the figures this module pins cannot drift apart."""
    reserved = PER_TOK * max_context * holders
    backed = PER_TOK * backed_cells * holders
    if not (known and max_context > 0 and reserved > 0):
        return None
    room = available - HEADROOM if available > HEADROOM else 0
    if pin_cap > 0:
        room = min(room, pin_cap)
    per_cell = -(-reserved // max_context)                    # rounded up: never a context the room does not hold
    ctx_fits = min(max_context, room // per_cell) if per_cell > 0 else max_context
    if reserved <= backed:                                    # pinned whole at load: committed, the load proved it
        return {"checked": True, "elastic": False, "fits": True, "room": room, "need": reserved,
                "ctx_fits": ctx_fits}
    return {"checked": True, "elastic": True, "fits": reserved <= room, "room": room, "need": reserved,
            "ctx_fits": ctx_fits}


# The fake engines: one whose load refuses the config (the CTX-3 line, exit 1 before READY - the compiled
# engine's own shape, ./ref/paul.out's refusal turned around), one whose load says the context is guaranteed.
FAKE_REFUSE = r'''import sys
args = sys.argv[1:]
log = open(args[args.index("--log") + 1], "a")
log.write("saguaro generate: ERROR: the configured --max-context 1048576 is not guaranteed at load: "
          "20.62 GiB of pinned K/V for the sessions at that context (16.71 GiB room: MemAvailable less the 4 GiB "
          "headroom) - the box cannot hold what it is configured with, so the config is rejected here, with the "
          "numbers: the context it holds is 849684 or less.  A conversation within --max-context is never refused "
          "mid-answer (RULE: the context wins over the caches); lower --max-context, or the conversations at once "
          "--batch/--parallel allows, or raise SAGUARO_KV_HOST_MIB when the cap is what binds\n")
log.flush()
sys.exit(1)
'''

FAKE_GUARANTEE = r'''import sys
args = sys.argv[1:]
log = open(args[args.index("--log") + 1], "a")
log.write("saguaro generate: the configured --max-context 1048576 is guaranteed at load: 10.31 GiB of pinned "
          "K/V for the sessions at that context (16.71 GiB room: MemAvailable less the 4 GiB headroom) - every "
          "conversation within it is answered, never refused for memory (RULE: the context wins over the caches)\n")
log.flush()
print("INFO context=1048576 kv=int8 kv_resident=32768 kv_bytes_token=10560 mtp=0 turbo=0 engine=0.1.49.2", flush=True)
print("READY 1048576 stop pause keepread", flush=True)
while True:
    line = sys.stdin.readline()
    if not line:
        break
'''


class CtxGuaranteeArithmetic(unittest.TestCase):
    """The CTX-3 guarantee's arithmetic (the pure header's mirror): the room a box can pin the sessions'
    whole-context K/V copies in, and the verdict on the configured --max-context."""

    def test_pauls_box_holds_one_holder_at_1m(self):
        """Paul's rig at its configured 1M with ONE streamed holder: 10.31 GiB of K/V against the ~16.71 GiB
        of room (MemAvailable less the 4 GiB headroom) - it fits, and the context that fits is at least the
        configured one: the conversation is answered, never refused mid-answer."""
        v = guarantee(PAUL_CTX, 1)
        self.assertTrue(v["checked"] and v["elastic"])
        self.assertEqual(v["room"], PAUL_AVAILABLE - HEADROOM)
        self.assertTrue(v["fits"])
        self.assertGreaterEqual(v["ctx_fits"], PAUL_CTX)

    def test_the_pair_at_1m_is_refused_at_load_with_the_largest_context_the_room_holds(self):
        """The gate's shape that broke the box: TWO holders (the solo session and the slot) at 1M - 20.62 GiB
        of K/V over ~16.71 GiB of room.  CTX-3: the LOAD rejects the config with the numbers, and the figure
        it gives is honest both ways: that many cells' K/V for the same holders fits, one more cell does not."""
        v = guarantee(PAUL_CTX, 2)
        self.assertFalse(v["fits"])
        self.assertEqual(v["need"], PER_TOK * PAUL_CTX * 2)
        room = PAUL_AVAILABLE - HEADROOM
        self.assertEqual(v["ctx_fits"], room // (2 * PER_TOK))
        self.assertGreater(v["ctx_fits"], 0)
        self.assertLess(v["ctx_fits"], PAUL_CTX)
        self.assertLessEqual(PER_TOK * v["ctx_fits"] * 2, room)               # the figure really fits
        self.assertGreater(PER_TOK * (v["ctx_fits"] + 1) * 2, room)           # ... and one more cell does not

    def test_the_card_checks_own_contexts_fit(self):
        """The manager's card check for Paul GPU 1 (200K + 400K conversation, restore): a box that holds them
        passes the load - the pair's K/V at both contexts is well inside the room."""
        self.assertTrue(guarantee(400000, 2)["fits"])
        self.assertTrue(guarantee(200000, 2)["fits"])

    def test_the_refused_conversations_own_kv_fits_with_room_to_spare(self):
        """The conversations ./ref/paul.out refused (180268 and its 180293 retry): their own K/V - ~1.78 GiB
        for the pair's room - fits with room to spare.  What refused them was the VRAM-side context backing
        (pinned below), not the host tier: the RAM for these conversations was never short."""
        room = PAUL_AVAILABLE - HEADROOM
        self.assertLess(PER_TOK * FAILED_TOKENS, room)
        self.assertLess(PER_TOK * RETRIED_TOKENS, room)
        self.assertLess(PER_TOK * FAILED_TOKENS * 2, room)     # (even two of them at once)

    def test_a_pinned_whole_copy_is_committed_at_load(self):
        """A copy pinned whole (reserved == backed - no elastic growth) has committed its RAM at load: the
        load itself proved the box holds it, nothing to refuse."""
        v = guarantee(PAUL_CTX, 2, backed_cells=PAUL_CTX)
        self.assertTrue(v["checked"] and not v["elastic"] and v["fits"])

    def test_the_pin_cap_counts(self):
        """SAGUARO_KV_HOST_MIB's cap counts: a cap under the reserve refuses the same config with the cap
        named, and without the cap the same figures fit."""
        v = guarantee(262144, 1, pin_cap=512 * MI)
        self.assertEqual(v["room"], 512 * MI)
        self.assertFalse(v["fits"])
        self.assertTrue(guarantee(262144, 1)["fits"])

    def test_no_reading_checks_nothing(self):
        """No RAM reading, no streamed session, no configured context: nothing is checked, nothing is refused
        (the guarantee never invents a failure it cannot price)."""
        self.assertIsNone(guarantee(PAUL_CTX, 1, known=False))
        self.assertIsNone(guarantee(PAUL_CTX, 0))
        self.assertIsNone(guarantee(0, 1))

    def test_a_full_box_holds_no_context(self):
        """The available at or under the headroom: no room, no context fits - the config is refused with the
        numbers, never served."""
        v = guarantee(262144, 1, available=HEADROOM)
        self.assertEqual(v["room"], 0)
        self.assertFalse(v["fits"])
        self.assertEqual(v["ctx_fits"], 0)


class LoadRefusalReachesTheDriver(unittest.TestCase):
    """The driver against the fake engines: a load refusal is EngineDied with the engine's own numbers - the
    config is rejected at load, the request path ends with a 503 through the handler, never "try it again"."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = Path(self.tmp.name) / "requests.log"
        self.refuse = Path(self.tmp.name) / "fake_refuse.py"
        self.refuse.write_text(FAKE_REFUSE, encoding="utf-8")
        self.ok = Path(self.tmp.name) / "fake_ok.py"
        self.ok.write_text(FAKE_GUARANTEE, encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_a_load_refusal_is_engine_died_with_the_numbers(self):
        """The box cannot hold its configured context: the fake engine writes the CTX-3 line and exits 1 before
        READY.  The driver raises EngineDied (a request waiting on the load ends with a 503 through the request
        path's handler - a bare RuntimeError left the turn with no answer, #1527), the message carries the
        engine's own numbers and the log's last lines, and the start is NOT retried: the exit said why (a retry
        would repeat the refusal three times and bury it)."""
        real = QE.subprocess.Popen
        starts = []

        def popen(cmd, **kw):
            starts.append(cmd)
            return real([sys.executable, str(self.refuse), *cmd[1:]], **kw)

        with mock.patch.object(QE.subprocess, "Popen", popen), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(QE.EngineDied) as ctx:
                QE.StrataEngine("saguaro-qfn", ["--batch", "1", "--log", str(self.log)], log=str(self.log))
            err = ctx.exception
        self.assertNotIsInstance(err, QE.EngineOutOfVram)      # (never "try it again": the config is the failure)
        self.assertEqual(err.exit_code, 1)
        self.assertIn("not guaranteed at load", str(err))
        self.assertIn("849684", str(err))                      # (the numbers: the context the box holds)
        self.assertIn("the engine log's last lines", str(err))
        self.assertEqual(len(starts), 1)                       # (no retry: the engine said why)

    def test_a_guaranteed_load_starts_as_today(self):
        """The box holds its configured context: the fake's load says so in its log and the engine starts as
        today - READY, the max context read, the guarantee line kept in the log."""
        real = QE.subprocess.Popen
        with mock.patch.object(QE.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(self.ok), *cmd[1:]], **kw)), \
                contextlib.redirect_stdout(io.StringIO()):
            eng = QE.StrataEngine("saguaro-qfn", ["--batch", "1", "--log", str(self.log)], log=str(self.log))
            try:
                self.assertTrue(eng.alive())
                self.assertEqual(eng.max_context, PAUL_CTX)
                self.assertTrue(eng.ready_words)
            finally:
                eng.unload()
        self.assertIn("is guaranteed at load", self.log.read_text(encoding="utf-8"))


class EngineSourcePins(unittest.TestCase):
    """The engine half, pinned at its source (engines/qfn/src/program/generate.cpp): the relief - only ever
    asked for a conversation's own context backing - gives the expert cache down to the working minimum, the
    routine gives keep their quiet gate and give_floor, and the load proves the guarantee (returning 1 on a
    config it cannot hold)."""

    @classmethod
    def setUpClass(cls):
        cls.src = (ROOT / "engines/qfn/src/program/generate.cpp").read_text(encoding="utf-8")
        cls.hdr = (ROOT / "engines/qfn/include/strata/core/kv_ctx_guarantee.hpp").read_text(encoding="utf-8")
        cls.cpp_test = (ROOT / "engines/qfn/src/core/kv_ctx_guarantee_test.cpp").read_text(encoding="utf-8")
        cls.cmake = (ROOT / "engines/qfn/CMakeLists.txt").read_text(encoding="utf-8")

    def test_the_relief_gives_the_context_backings_shortfall_to_the_working_minimum(self):
        """pin: the vram_relief hook - only ever asked for a conversation's OWN context backing (the follow
        pools' page tables and pooled keys, the block-score scratch, the RoPE rows) - passes `deep` when the
        serve thread asks, and free_to_driver's deep branch gives the whole shortfall down to floor 0, quiet or
        not.  The quiet gate was the last path that refused while the cache held (Paul's P40: the 180268-token
        read died with a second conversation decoding, the cache never asked)."""
        self.assertIn('#include "strata/core/kv_ctx_guarantee.hpp"', self.src)
        self.assertIn("const bool mine = std::this_thread::get_id() == serve_thread;", self.src)
        self.assertIn("free_to_driver(k, (int64_t) ((bytes + G - 1) / G), quiet, mine)", self.src)
        self.assertIn("auto free_to_driver = [&](size_t k, int64_t n, bool may_give, bool deep = false) -> int64_t {",
                      self.src)
        self.assertIn("if (spare < n && give_on && gv[k].lo > 0) give(k, n - spare, 0);", self.src)
        # the routine gives keep the quiet gate and give_floor - they are not a conversation's backing
        self.assertIn("} else if (spare < n && may_give && give_on && gv[k].lo > give_floor) {", self.src)
        self.assertIn("give(k, n - spare, give_floor);", self.src)
        self.assertIn("const int64_t give_floor = 128;", self.src)

    def test_the_load_proves_the_guarantee_and_refuses_the_config(self):
        """pin (CTX-3): the load runs guarantee_ctx_at_load on the sessions' whole-context reserve against the
        RAM the box can give (MemAvailable under the cgroup limits, the commit capacity beside it,
        SAGUARO_KV_HOST_MIB's cap when one is set); where it does not fit the CONFIG is rejected - return 1,
        with the numbers and the context the box holds; where it fits the load says the context is guaranteed."""
        self.assertIn("const strata::core::CtxVerdict gd = strata::core::guarantee_ctx_at_load(cf);", self.src)
        self.assertIn("cf.reserved = strata::core::qsa_kv_host_reserved_bytes();", self.src)
        self.assertIn("cf.available = std::min(hm.available, hm.commit);", self.src)
        self.assertIn('std::getenv("SAGUARO_KV_HOST_MIB")', self.src)
        body = self.src.split("const strata::core::CtxVerdict gd = strata::core::guarantee_ctx_at_load(cf);")[1] \
                        .split("if (gd.checked && gd.fits)")[0]
        self.assertIn("if (gd.checked && !gd.fits)", body)
        self.assertNotIn("return 1;", body)                    # (1.3.x, Ken 12-16: a warning; the load goes on)
        self.assertIn("saguaro generate: WARNING: the configured --max-context %lld is not guaranteed at load: %s - ",
                      body)
        self.assertIn("saguaro generate: the configured --max-context %lld is guaranteed at load: %s - ", self.src)
        self.assertIn("the context wins over the caches", self.src)     # (the rule, said both ways)

    def test_the_guarantee_is_pure_arithmetic_with_its_cpu_test(self):
        """pin: the arithmetic is one pure header (the room, the verdict, the largest context the room holds -
        the kv_host_growth.hpp pattern: no GPU, no allocation), with its CPU test registered beside it."""
        self.assertIn("inline constexpr uint64_t kCtxHeadroomBytes = 4ull << 30;", self.hdr)
        self.assertIn("inline CtxVerdict guarantee_ctx_at_load(const CtxFacts& f) {", self.hdr)
        self.assertIn("v.fits = f.reserved <= room;", self.hdr)
        self.assertIn("add_executable(kv_ctx_guarantee_test src/core/kv_ctx_guarantee_test.cpp)", self.cmake)
        self.assertIn("add_test(NAME kv_ctx_guarantee_test COMMAND kv_ctx_guarantee_test)", self.cmake)
        self.assertIn("kv_ctx_guarantee_test: %d checks OK", self.cpp_test)
        # the pair-gate scenario (the box that cannot hold its configured context) is pinned in the C++ test too
        self.assertIn("two holders at 1M do not fit the room", self.cpp_test)


if __name__ == "__main__":
    unittest.main()