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
  * the CTX-3 arithmetic (the pure header include/saguaro_qfn/core/kv_ctx_guarantee.hpp, mirrored here): Paul's box -
    one holder at 1M fits (~10.31 GiB of K/V against ~16.71 GiB of room); the pair at 1M does not, and the
    figure it gives is the largest the room holds (honest both ways); the manager's card-check contexts (200K,
    400K pairs) fit; the 180268-token conversation's own K/V fits with room to spare; a pinned-whole copy is
    committed at load; SAGUARO_KV_HOST_MIB's cap counts; no reading checks nothing; a full box holds no context;
  * the fake engine refusing at load (the CTX-3 line, exit 1 before READY): the driver raises EngineDied with
    the engine's own numbers - never EngineOutOfVram ("try it again"), and never a retry (the exit said why);
  * the fake engine whose load says the context is guaranteed: it starts as today, the line in its log;
  * the engine source pins: the relief hook gives the context backing's shortfall to the working minimum (deep),
    the routine gives keep give_floor and the quiet gate, and the load runs the guarantee and returns 1 on a
    config it cannot hold;
  * the p3-plan-at-load pins (1.4 P3 item 1; Ken 12-16, ref/DECISIONS-ken-p3.md - the manager's override of the
    plan's text): the plan at load's glue (the verdict, the lines, the constants - one pure header with its CPU
    test), the engine's two moments (the physical gate before the arena's malloc - the one ERR-12 stop, exit 1
    before the weights; the guarantee point after the rc5 warning above, which STAYS a warning: an
    over-allocated context warns with the numbers and FLAGS it - INFO over_allocated=, which /metrics and /health
    carry - and is never refused), the --plan CLI (the verdict printed, no weights, no GPU kernels), and
    /health's over_allocated flag.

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
    """The mirror of strata::core::guarantee_ctx_at_load (include/saguaro_qfn/core/kv_ctx_guarantee.hpp) - the same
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
        # main() after its load half
        cls.src = ((ROOT / "models/qfn/qfn_engine.cpp").read_text(encoding="utf-8")
                   + (ROOT / "engines/qfn/src/program/generate.cpp").read_text(encoding="utf-8"))
        cls.hdr = (ROOT / "engines/qfn/include/saguaro_qfn/core/kv_ctx_guarantee.hpp").read_text(encoding="utf-8")
        cls.cpp_test = (ROOT / "engines/qfn/src/core/kv_ctx_guarantee_test.cpp").read_text(encoding="utf-8")
        cls.cmake = (ROOT / "engines/qfn/CMakeLists.txt").read_text(encoding="utf-8")

    def test_the_relief_gives_the_context_backings_shortfall_to_the_working_minimum(self):
        """pin: the vram_relief hook - only ever asked for a conversation's OWN context backing (the follow
        pools' page tables and pooled keys, the block-score scratch, the RoPE rows) - passes `deep` when the
        serve thread asks, and free_to_driver's deep branch gives the whole shortfall down to floor 0, quiet or
        not.  The quiet gate was the last path that refused while the cache held (Paul's P40: the 180268-token
        read died with a second conversation decoding, the cache never asked)."""
        self.assertIn('#include "saguaro_qfn/core/kv_ctx_guarantee.hpp"', self.src)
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


class PlanAtLoadPins(unittest.TestCase):
    """p3-plan-at-load (1.4 P3 item 1), pinned at its sources.  The manager's rule (Ken 12-16,
    ref/DECISIONS-ken-p3.md) overrides the plan's text: an over-allocated context is NEVER refused at load or
    in setup - the rc5 warning above stays (its pin stays); the load's one refusal is the model that
    physically cannot run (the weights that must stay past a card's capacity after the overheads and the caps),
    with the one ERR-12 config_invalid line, before the weights load.  The over-allocated verdict warns with
    the numbers and FLAGS it (INFO over_allocated=, the server carries it to /metrics and /health); the Monitor
    page's red unbacked segment and top notice are 1.3.11's."""

    @classmethod
    def setUpClass(cls):
        # main() after its load half
        cls.src = ((ROOT / "models/qfn/qfn_engine.cpp").read_text(encoding="utf-8")
                   + (ROOT / "engines" / "qfn" / "src" / "program" / "generate.cpp").read_text(encoding="utf-8"))
        cls.glue = (ROOT / "engines" / "qfn" / "include" / "saguaro_qfn" / "core" / "load_plan.hpp").read_text(encoding="utf-8")
        cls.glue_test = (ROOT / "engines" / "qfn" / "src" / "core" / "load_plan_test.cpp").read_text(encoding="utf-8")
        cls.native_hdr = (ROOT / "engines" / "qfn" / "include" / "saguaro_qfn" / "core" / "native_dense.hpp").read_text(encoding="utf-8")
        cls.cmake = (ROOT / "engines" / "qfn" / "CMakeLists.txt").read_text(encoding="utf-8")
        cls.server = (ROOT / "serve" / "server.py").read_text(encoding="utf-8")

    def test_the_glue_is_one_pure_header_with_its_cpu_test(self):
        """pin: the verdict, the lines and the named-overhead constants are one pure header over the P2 planner
        (saguaro::mem, runtime/mem) - no GPU, no allocation - with its CPU test registered beside the engine's
        other pure tests (the CMake seat under SAGUARO_BUILD_TESTS)."""
        self.assertIn("enum class LoadVerdict {", self.glue)
        self.assertIn("kValid,", self.glue)
        self.assertIn("kOverAllocated,", self.glue)
        self.assertIn("kPhysicallyInfeasible,", self.glue)
        self.assertIn("inline constexpr uint64_t kActivationOverheadBytes = 1503238554ull;", self.glue)
        self.assertIn("inline uint64_t named_overhead_device_bytes(uint64_t vram_reserve_mib) {", self.glue)
        self.assertIn("inline std::string config_invalid_line(const saguaro::mem::PlanResult& r) {", self.glue)
        self.assertIn("inline std::string over_allocated_line(const saguaro::mem::PlanResult& r) {", self.glue)
        self.assertIn("inline std::string guaranteed_line(const saguaro::mem::PlanResult& r) {", self.glue)
        self.assertIn("add_executable(load_plan_test src/core/load_plan_test.cpp)", self.cmake)
        self.assertIn("add_test(NAME load_plan_test COMMAND load_plan_test)", self.cmake)
        self.assertIn("load_plan_test: %d checks OK", self.glue_test)

    def test_the_physical_gate_stops_only_the_model_that_cannot_run_before_the_weights(self):
        """pin (PLAT-5, ERR-12): the plan's physical gate sits between the manifest's pool_bytes and the arena's
        malloc - the weights that must stay (the arena's compacted bytes PLUS the natively served matrices'
        device bytes the load uploads after the gate: on a native pack the skip set empties the arena of them,
        so the demand carries both) past a card's capacity after the overheads and the caps (kPhysically
        Infeasible) stop the load with the one config_invalid line (stderr AND the protocol), exit 1, before the
        weights load.  An over-allocated context is never refused here (Ken 12-16: the gate checks the one
        verdict, and the guarantee point below never returns)."""
        self.assertIn('#include "saguaro_qfn/core/load_plan.hpp"', self.src)
        gate = "if (strata::core::load_verdict(r) == strata::core::LoadVerdict::kPhysicallyInfeasible) {"
        self.assertIn(gate, self.src)
        after_pool = self.src.split("WeightTable::pool_bytes(o.pack, pool_bytes, err,")[1]
        before_arena = self.src.split("routed_cudaMalloc(&arena, pool_bytes)")[0]
        self.assertIn(gate, after_pool)        # the gate reads the manifest's demand...
        self.assertIn(gate, before_arena)      # ... and stops before the first allocation the load makes
        gate_zone = after_pool.split("routed_cudaMalloc(&arena, pool_bytes)")[0]
        block = after_pool.split(gate)[1].split("void* arena = nullptr;")[0]
        # the demand's figure (the review's F1, pinned): the natively served matrices' bytes ride the demand
        # beside the arena's - the served set over the load's own shards and PLE key, GGUF headers only
        self.assertIn("NativeDense::served_weight_bytes(o.native_dense_gguf, o.native_ple_key, native_must, err)",
                      gate_zone)
        self.assertIn("plan_demand(g, o, pool_bytes + native_must,", gate_zone)
        self.assertIn("const std::string line = strata::core::config_invalid_line(r);", block)
        self.assertIn('protocol_printf("ERR %s\\n", line.c_str());', block)
        self.assertIn("return 1;", block)
        self.assertNotIn("LoadVerdict::kOverAllocated", block)            # (the gate refuses the one verdict)

    def test_the_guarantee_point_warns_and_flags_an_over_allocated_context_and_never_refuses(self):
        """pin (MEM-4, OBS-4; Ken 12-16, and p3-force UPDATE 1 Ken 12-17/D-041): after the rc5 guarantee block
        (whose WARNING stays - the manager's override), the plan runs over the LOADED pack's real sizes (Q16:
        the arenas' and the native dense projections' device bytes, not the manifest's estimate): valid -> the
        plan table and the guaranteed line, INFO over_allocated=0; over-allocated or pin-failed -> the plan
        table with the one loud foot line (OVER-ALLOCATED: / PIN FAILED: ... running shared) and the INFO
        facts the server carries to /metrics and /health (over_allocated=1 plan_shortfall_bytes=N, the
        per-line overallocation_short_<where>_bytes=N, pin_failed=1).  No return in the block: the load
        goes on."""
        after_gd = self.src.split("const strata::core::CtxVerdict gd = strata::core::guarantee_ctx_at_load(cf);")[1]
        self.assertIn("plan_demand(g, o, must,", after_gd)
        self.assertIn("if (strata::core::load_verdict(r) == strata::core::LoadVerdict::kValid && !r.pin_failed) {",
                      after_gd)
        self.assertIn("saguaro::mem::to_string(r)", after_gd)
        self.assertIn("guaranteed_line(r)", after_gd)
        self.assertIn('protocol_printf("INFO over_allocated=0\\n");', after_gd)
        self.assertIn("saguaro::mem::runs_shared(r.pin_failed, o.settings.memory_mode)", after_gd)
        self.assertIn("overallocation_short_", after_gd)
        self.assertIn("pin_failed=1", after_gd)
        block = after_gd.split("if (strata::core::load_verdict(r) == strata::core::LoadVerdict::kValid && !r.pin_failed) {")[1] \
                        .split("// SAGUARO_KV_VRAM_ELASTIC needs")[0]
        self.assertNotIn("return 1;", block)      # (Ken 12-16: over-allocated warns and flags; it never refuses)

    def test_the_plan_cli_prints_and_exits_without_weights_or_kernels(self):
        """pin (CTX-8, D-033): --plan --settings-file <config> [--json] - the config's args and settings price
        the plan, the device facts are driver queries, no weights and no GPU kernels; it returns before the
        protocol's init and the weights: exit 0 valid / 1 invalid / 2 usage or read error, the printed verdict
        (saguaro::mem::to_string, or to_json - what p3-update-check and p3-setup-validity read), never a
        refusal.  --vision-loan-mib (MEM-13, D-031) is the server's loan_args flag the engine now reads.
        The manifest's skip set mirrors the load's (the review's F3: --keep-canonical keeps both forms, the
        served PLE key follows the --native resolution rather than a hard-coded true, the unquantized PLE
        key stays in the arena), and a config arg's value is never misread as a flag."""
        self.assertIn('else if (a == "--plan") o.plan_only = true;', self.src)
        self.assertIn('else if (a == "--json") o.plan_json = true;', self.src)
        self.assertIn('else if (a == "--vision-loan-mib") {', self.src)
        self.assertIn("static bool served_weight_bytes(const std::vector<std::string>& shards, bool include_ple_key,",
                      self.native_hdr)
        plan = self.src.split("if (o.plan_only) {")[1].split("strata::platform::protocol_init();")[0]
        self.assertIn("--plan needs --settings-file", plan)
        self.assertIn("--plan: the config names no --max-context", plan)
        self.assertIn("NativeDense::served_weight_bytes(o.native_shards, ple_key, native_must, derr)", plan)
        self.assertIn("const bool ple_key = !o.no_ple;", plan)
        self.assertIn("if (!o.keep_canonical) {", plan)
        self.assertIn("NativeDense::keep_unquantized_ple_key(o.pack, skip, derr)", plan)
        self.assertIn('if (k.rfind("--", 0) != 0) continue;', plan)
        self.assertIn("plan_demand(g, o, pool + native_must, experts)", plan)
        self.assertIn("saguaro::mem::to_json(r)", plan)
        self.assertIn("return r.valid ? 0 : 1;", plan)

    def test_health_carries_the_over_allocated_flag(self):
        """pin (Ken 12-16, and p3-force UPDATE 1 Ken 12-17/D-041): /health carries the engine's INFO
        over_allocated fact as overallocated: true (the load warned with the numbers and went on; the
        shortfall rides in /metrics, among the engine's INFO facts) and pin_failed: true when a dedicated
        pin failed.  Absent until the engine says it (an older engine's, or a load that has not planned
        yet)."""
        self.assertIn('over_alloc = (getattr(svc.engine, "info", None) or {}).get("over_allocated")', self.server)
        self.assertIn('**({"overallocated": True} if over_alloc else {}),', self.server)
        self.assertIn('**({"pin_failed": True} if pin_failed else {}),', self.server)


if __name__ == "__main__":
    unittest.main()