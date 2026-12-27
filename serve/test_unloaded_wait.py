"""serve/test_unloaded_wait.py - PLAN-p3-unloaded-wait (P3 item 11, the server half): a request arriving while the
model is unloaded and a foreign process holds the card WAITS (MEM-9's unloaded clause, D-038) - heartbeats carrying
the reason "card in use by another program" - and the load starts by itself when the memory frees; the client's own
deadline (SCHED-11: X-Saguaro-Max-Wait / max_wait_s) ends the wait as wait_expired (ERR-10, 503); no load is
attempted while the foreign process holds the memory (the game wins).  A start failure that is not memory keeps
today's F2 shape, and without a plan need or a free-memory reading the start is today's.

PLAN-wait-for-card-real (1.4.1) makes the wait work with the REAL engines.  Two things it pins here, both of which
the old code got wrong and the old tests could not see:

  * the question.  The server asked the engine `--plan --json` alone; the real Qwen engine exits 2 there
    ("--plan needs --settings-file <config>"), so the need came back unknown and the wait NEVER STARTED
    (ref/finding.txt 1).  It now asks the way the setup does (saguaro.py's plan_verdict): `--plan
    --settings-file <config> --json` in the engine's own environment, whose CUDA_VISIBLE_DEVICES /
    HIP_VISIBLE_DEVICES are the config's cards.
  * what is compared.  The plan's need is not a figure a healthy machine can be waited on.  What is compared is
    each card's MUST-STAY part (`devices[].must_bytes`) against that card's free memory, and the free figure
    counts what this server's own engine gives back.

The stand-in answers EXACTLY the way the real engine answers - the same exit codes and the same JSON shape, pinned
against a recorded real answer (serve/fixtures/mem_plan_real.json, a real engine's `--plan --facts --json`), and
one test runs the real binary when it is there (SAGUARO_REAL_ENGINE, else build/ or scratch/qfnbuild/).

The foreign holder is the telemetry's free-memory figure (a stand-in the test sets and releases - the card cannot
be read on a CPU box, and the check reads exactly that figure).  Everything runs against saguaro-fake through the
real driver and the real server - no GPU, no engine build, no mocks of the engine protocol (ARCH-saguaro 15's L2
line).

    python -m unittest serve.test_unloaded_wait -v
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path[:0] = [str(ROOT)]

from serve.frontend import ChatTemplate  # noqa: E402
from serve import qfn_engine as QE
from serve.server import (CARD_IN_USE, ByteTokenizer, CardInUse, EngineDied, Service, WaitExpired,  # noqa: E402
                          serve)
import serve.server as SV  # noqa: E402

SCRIPT = ROOT / "models" / "fake" / "saguaro_fake.py"
RECORDED = ROOT / "serve" / "fixtures" / "mem_plan_real.json"
# The one line the engine's WeightTable::pool_bytes reads from a pack (tools/pack_index.py's header) - the pack
# figure the recorded answer was priced with.  A real engine's --plan prices the pack's dense tensors, so the
# real-binary test writes this beside the config it records with.
RECORDED_PACK_INDEX = "# align 256 pool 6442450944 tensors 1\n"
KNOBS = ("SAGUARO_FAKE_VRAM_MIB", "SAGUARO_FAKE_ADMIT_FAIL", "SAGUARO_FAKE_ADMIT_WHY",
         "SAGUARO_FAKE_CHUNK", "SAGUARO_FAKE_CHUNK_MS", "SAGUARO_FAKE_PLAN_MIB", "SAGUARO_FAKE_PLAN_MUST_MIB")
CARD_MIB = 24576          # the stand-in's card (its plan need: the whole of it)
MIB = 1 << 20

# The real engine, when it is there: the env var first, then the two conventional build places of this tree.
_REAL_EXE = next((p for p in (os.environ.get("SAGUARO_REAL_ENGINE"),
                              str(ROOT / "build" / "saguaro-qfn"),
                              str(ROOT / "scratch" / "qfnbuild" / "saguaro-qfn")) if p and Path(p).is_file()), None)


class FakeProc:
    """A stand-in for the engine's Popen: the pid the card-room check reads to tell this server's own memory from a
    foreign process's."""

    def __init__(self, pid):
        self.pid = pid


class FakeTelemetry:
    """The server's telemetry stand-in: the card's own readings - the Monitor's map of a GPU's source, what the
    card-room check reads - with this much free of the card's total.  `ours_mib` is the memory this server's own
    engine still holds on it (an idle unload's give-back, counted as free) and `pid` the process holding it.
    `touch()` is the sampler's wake the wait uses to keep the reading fresh."""

    def __init__(self, free_mib, total_mib=CARD_MIB, index=0, ours_mib=0, pid=0):
        self.free_mib, self.total_mib = free_mib, total_mib
        self.index, self.ours_mib, self.pid = index, ours_mib, pid
        self.touchs = 0

    @property
    def now(self):
        """The card's readings as NVML gives them: `used` is everything on the card, this server's own engine's
        bytes among them (`ours_mib`, listed under `pid` in `procs`) - so the free figure the check reads is
        `free_mib` plus whatever it counts back."""
        if self.free_mib is None:
            return {}
        total = self.total_mib << 20
        used = total - (self.free_mib << 20)
        return {"gpu_mem_total": total, "gpu_mem_used": used,
                "vram": [{"index": self.index, "pci": None, "name": "fake", "used": used, "total": total,
                          "procs": ({self.pid: self.ours_mib << 20} if self.ours_mib else None)}]}

    def touch(self):
        self.touchs += 1


class FakeTok(ByteTokenizer):
    """The byte tokenizer that reads the stand-in's vocabulary: the fake model's tokens are ids over the whole
    vocab, past the byte tokenizer's specials - each of those is one byte here.  The answer's text is not what
    these tests pin (that it comes back is); it only must not crash the decode."""

    def decode(self, ids, errors="replace"):
        raw = bytearray()
        for t in ids:
            raw += self.SPECIALS[t - 256].encode() if 256 <= t < 256 + len(self.SPECIALS) else bytes([t & 0xFF])
        return raw.decode("utf-8", errors=errors)


def shape(obj):
    """The key structure of a JSON answer: the sorted tuple of its unique (path, type) pairs.  What "answers
    exactly like the real one" means here - the same keys at the same places, whatever the figures and whatever
    the number of entries an array carries (the stand-in plans one card, the real engine one per card)."""
    out = set()

    def walk(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                out.add((f"{path}.{k}", "object" if isinstance(v, (dict, list)) else type(v).__name__))
                walk(v, f"{path}.{k}")
        elif isinstance(o, list):
            for v in o:
                walk(v, f"{path}[]")

    walk(obj, "")
    return tuple(sorted(out))


class UnloadedWait(unittest.TestCase):
    """The server against saguaro-fake: each test starts its own engine (the knobs go in BEFORE the start - the
    stand-in is a child and reads them from the environment at its start) and its own telemetry stand-in."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log = Path(self.tmp.name) / "requests.log"
        for key in KNOBS + ("SAGUARO_QUEUE_PING_S",):     # every knob restored to what it was, whatever a test sets
            old = os.environ.get(key)

            def restore(key=key, old=old):
                if old is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = old

            self.addCleanup(restore)
        os.environ["SAGUARO_QUEUE_PING_S"] = "0.05"       # the wait's heartbeats come fast in a test
        # the model config the engine is spawned with: --settings-file is what the engine's --plan needs (the
        # server passes the config's absolute path, CFG-1's qfn_settings_args)
        self.cfg = Path(self.tmp.name) / "saguaro-fake.json"
        self.cfg.write_text(json.dumps({"model": "saguaro-fake", "args": ["--max-context", "4096"]}),
                            encoding="utf-8")
        real = QE.subprocess.Popen
        self.real_popen = real                           # (the stand-in's start replaces Popen for the whole test;
        patcher = mock.patch.object(QE.subprocess, "Popen",
                                    lambda cmd, **kw: real([sys.executable, str(SCRIPT), *cmd[1:]], **kw))
        patcher.start()                                  #  the real-binary test puts it back for its own run)
        self.addCleanup(patcher.stop)
        self.tok = FakeTok()
        self.eng = QE.StrataEngine("saguaro-fake", ["--batch", "2", "--log", str(self.log),
                                                    "--settings-file", str(self.cfg)], lazy=True)
        self.addCleanup(self.eng.unload)
        self.svc = Service(self.eng, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.unloaded = True                          # the model is unloaded: the request's load is the story
        self.svc.telemetry = FakeTelemetry(CARD_MIB)      # the card free: no wait unless a test holds it

    def hold(self, free_mib=1024):
        """The foreign process holds the card: this much free of the plan's need."""
        self.svc.telemetry = FakeTelemetry(free_mib)

    def run_request(self, ids, max_new=4, sampling=None):
        """A request as its own thread: (items, errors) - the items as they come, the exception if one ended it."""
        items, errors = [], []
        cancel = threading.Event()

        def run():
            try:
                for item in self.svc.run(list(ids), False, None, max_new, sampling if sampling is not None else {},
                                         cancel):
                    items.append(item)
            except BaseException as e:                    # noqa: BLE001 - the test asserts what happened
                errors.append(e)

        th = threading.Thread(target=run, daemon=True)
        th.start()
        return items, errors, th, cancel

    def wait_for(self, pred, timeout=10.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not pred():
            time.sleep(0.02)
        return pred()

    def spawn(self):
        """The engine's spawn tuple, as the card-room check reads it."""
        return self.eng.spawn

    # ---- the question: the one the setup asks ----------------------------------------------------------

    # @rule MEM-9
    def test_the_old_question_gets_nothing_and_the_new_one_answers(self):
        """PLAN-wait-for-card-real step 1, the bug itself: `--plan --json` with no --settings-file is exit 2 on the
        real engine (and the stand-in answers exactly as the real one does now), so the need came back unknown and
        the wait never started.  The question the server asks carries the config, and its answer carries the
        per-card must-stay figure."""
        old = subprocess.run([sys.executable, str(SCRIPT), "--plan", "--json"], capture_output=True, text=True)
        self.assertEqual(old.returncode, 2, "the engine refuses the question without the config")
        self.assertIn("--plan needs --settings-file", old.stderr)
        self.assertNotIn("devices", old.stdout)
        new = subprocess.run([sys.executable, str(SCRIPT), "--plan", "--settings-file", str(self.cfg), "--json"],
                             capture_output=True, text=True)
        self.assertEqual(new.returncode, 0, new.stderr)
        plan = json.loads(new.stdout)
        self.assertIn("must_bytes", plan["devices"][0], "the answer carries the must-stay part")

    def test_the_plan_question_is_asked_with_the_config_and_the_engines_own_environment(self):
        """(what _ask_plan_cards runs: --settings-file from the spawn's argv, the spawn's environment - the config's
        cards in it - and its own folder)."""
        spawn = (self.eng.spawn[0], self.eng.spawn[1], self.eng.spawn[2], self.eng.spawn[3],
                 {"CUDA_VISIBLE_DEVICES": "2,5"}, False, None)
        self.eng.spawn = spawn
        seen = {}

        def fake_run(cmd, **kw):
            seen["cmd"], seen["env"], seen["cwd"], seen["stdin"] = cmd, kw.get("env"), kw.get("cwd"), kw.get("stdin")
            raise SV.subprocess.TimeoutExpired(cmd, 1)

        with mock.patch.object(SV.subprocess, "run", fake_run):
            self.assertIsNone(self.svc._plan_cards())
        self.assertEqual(seen["cmd"], [str(spawn[0]), "--plan", "--settings-file", str(self.cfg), "--json"],
                         "the question is the setup's own (saguaro.py's plan_verdict)")
        self.assertEqual(seen["env"], spawn[4], "the engine's own environment: the config's cards in it")
        self.assertEqual(seen["cwd"], spawn[2])
        self.assertIs(seen["stdin"], SV.subprocess.DEVNULL)
        self.svc._plan_need_key = None                    # (the timeout's empty answer is not cached away)

    def test_a_config_the_command_names_nothing_is_no_wait(self):
        """(an engine spawned without --settings-file: no config for the plan to read - today's start, the card
        held or not)."""
        args = [a for a in self.eng.spawn[1] if a not in ("--settings-file", str(self.cfg))]
        self.eng.spawn = (self.eng.spawn[0], args, *self.eng.spawn[2:])
        self.hold()
        self.assertIsNone(self.svc._plan_cards())
        self.svc._check_card_room()                       # (no CardInUse: nothing to measure against)

    # ---- what is compared: the must-stay part, card by card --------------------------------------------

    # @rule MEM-9
    def test_the_must_stay_part_is_compared_and_the_room_the_experts_would_take_is_not(self):
        """Step 2: the plan's need is not a figure a healthy machine can be waited on - a card whose must fits but
        whose need does not loads now, where the old code (which compared the whole need) waited for ever."""
        os.environ["SAGUARO_FAKE_PLAN_MIB"] = str(CARD_MIB)        # the need: the card's whole
        os.environ["SAGUARO_FAKE_PLAN_MUST_MIB"] = "8192"          # the must-stay part: 8 GiB of it
        self.hold(free_mib=10000)                                  # 10 GiB free: the must fits, the need does not
        cards = self.svc._plan_cards()
        self.assertEqual([c["must_mib"] for c in cards], [8192], cards)
        self.svc._check_card_room()                                # (no CardInUse: the load starts)
        items, errors, th, cancel = self.run_request(self.tok.encode("hi"))
        th.join(60)
        self.assertFalse(th.is_alive())
        self.assertFalse(errors, errors)
        self.assertTrue(self.eng.alive(), "the load started: the experts' room is never waited for")

    def test_a_card_that_can_never_hold_its_must_is_not_waited_for(self):
        """Step 3: a card whose must-stay part is over its own capacity can never hold the load - waiting cannot
        help, and the start's own line speaks (D-041: over-allocation is reported, never refused)."""
        os.environ["SAGUARO_FAKE_PLAN_MUST_MIB"] = str(CARD_MIB + 4096)
        self.hold()
        self.svc._check_card_room()                                # (no CardInUse)
        items, errors, th, cancel = self.run_request(self.tok.encode("hi"))
        th.join(60)
        self.assertFalse(th.is_alive())
        self.assertFalse(errors, errors)
        self.assertTrue(self.eng.alive())

    def test_the_plan_s_device_is_the_card_the_environment_names(self):
        """(the engine's device 0 is CUDA_VISIBLE_DEVICES' first, not the driver's 0: a two-card run's plan is
        priced per card and read per card)."""
        idx = self.svc._plan_card_index
        self.assertEqual(idx(0, {"CUDA_VISIBLE_DEVICES": "2,5"}), 2)
        self.assertEqual(idx(1, {"CUDA_VISIBLE_DEVICES": "2,5"}), 5)
        self.assertEqual(idx(0, {"HIP_VISIBLE_DEVICES": "1"}), 1)
        self.assertEqual(idx(0, {}), 0, "no variable: the engine sees every card in the driver's order")
        self.assertIsNone(idx(3, {"CUDA_VISIBLE_DEVICES": "2,5"}), "a device past the list is no card")
        self.assertIsNone(idx("x", {}))

    def test_the_free_figure_counts_what_this_server_s_own_engine_gives_back(self):
        """Step 3: an idle unload's engine is gone but the driver may still list its memory - those bytes are ours,
        not a foreign process's, and a card they fill is not "held by another program"."""
        pid = 4242
        saved = self.eng.proc
        self.addCleanup(setattr, self.eng, "proc", saved)
        self.eng.proc = FakeProc(pid)
        os.environ["SAGUARO_FAKE_PLAN_MUST_MIB"] = "8192"
        self.svc._plan_need_key = None
        self.svc.telemetry = FakeTelemetry(free_mib=1024, ours_mib=8192, pid=pid)
        self.assertEqual(self.svc._cards_free_mib(), {0: (1024 + 8192, CARD_MIB)})
        self.svc._check_card_room()                       # (ours gives the card back: 9216 free over the 8192 must)
        self.svc.telemetry = FakeTelemetry(free_mib=1024, pid=pid)
        with self.assertRaises(CardInUse):
            self.svc._check_card_room()                   # (a foreign process holds it: the card is short)

    def test_the_model_host_is_asked_with_its_own_command_line(self):
        """(it has no --settings-file: host_args is the whole question.  A card too full to be opened answers 0 for its
        size, and is still waited for)."""
        from serve import model_host
        cfg = {"engine": "model-host", "exe": "/i/saguaro-model", "pack": "/m/q.gguf", "family": "qfn", "gpu": [0], "devices": [0],
               "max_context": 65536}
        with mock.patch.object(model_host.ModelHostEngine, "_start", lambda e: None):
            host = model_host.ModelHostEngine(cfg, env={"CUDA_VISIBLE_DEVICES": "0"})
        host.alive = lambda: False
        starts = []
        host.restart = lambda: starts.append(1)
        self.svc.engine = host
        for have in (0, CARD_MIB * MIB):
            asked = []
            answer = mock.Mock(returncode=0, stdout=json.dumps(
                {"valid": bool(have), "devices": [{"id": 0, "must_bytes": 8192 * MIB, "have_bytes": have}]}))
            self.svc._plan_need_key = None
            self.hold(free_mib=27)
            with mock.patch.object(SV.subprocess, "run", lambda cmd, **kw: (asked.append((cmd, kw["env"])), answer)[1]):
                with self.assertRaises(CardInUse):
                    self.svc.ensure_engine()
            self.assertEqual(asked, [(model_host.host_args(cfg) + ["--plan", "--json"], {"CUDA_VISIBLE_DEVICES": "0"})])
            self.assertEqual(starts, [])
        self.svc.telemetry = FakeTelemetry(CARD_MIB)
        self.svc.ensure_engine()
        self.assertEqual(starts, [1])

    def test_the_plan_answer_without_a_must_field_is_no_wait(self):
        """(an engine whose planner predates devices[].must_bytes: no wait - the additive field is what is read)."""
        old = mock.Mock(returncode=0,
                        stdout=json.dumps({"valid": True,
                                           "devices": [{"id": 0, "need_bytes": 1 << 30, "have_bytes": 2 << 30}]}))
        self.hold()
        with mock.patch.object(SV.subprocess, "run", mock.Mock(return_value=old)):
            self.assertIsNone(self.svc._plan_cards())
            self.svc._check_card_room()                   # (no CardInUse: the old engine's plan says nothing)
        self.svc._plan_need_key = None

    # ---- the shape: the stand-in answers exactly like the real engine ----------------------------------

    def test_the_stand_in_answers_the_recorded_real_answer_s_shape(self):
        """Step 5: the fake engine must answer exactly like the real one - the recorded answer of a real engine's
        `--plan --settings-file <config> --json --facts <recorded cards>` (serve/fixtures/mem_plan_real.json) is
        the fixture.  The old stand-in answered {"need_mib": N}, a shape no real engine has: that is why the old
        tests passed while the wait never started."""
        self.assertTrue(RECORDED.is_file(), f"the recorded real answer is missing ({RECORDED})")
        real = json.loads(RECORDED.read_text(encoding="utf-8"))
        r = subprocess.run([sys.executable, str(SCRIPT), "--plan", "--settings-file", str(self.cfg), "--json"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        fake = json.loads(r.stdout)
        self.assertEqual(shape(fake), shape(real),
                         "the stand-in's answer and the real engine's do not carry the same keys")
        self.assertIn("must_bytes", fake["devices"][0])
        self.assertNotIn("need_mib", fake, "the old, invented shape is gone")

    @unittest.skipUnless(_REAL_EXE, "the real engine is not built here (SAGUARO_REAL_ENGINE=<path to saguaro-qfn>)")
    def test_the_real_engine_answers_the_plan_the_same_way(self):
        """(the real binary when it is there: the recorded answer re-recorded from it, and the stand-in's shape
        against it.  `--facts` is the recorded machine, so this needs no GPU and no driver - the planner is pure
        arithmetic over the config and the facts, which is why it is testable at all)."""
        facts = ROOT / "serve" / "fixtures" / "mem_plan_real_facts.json"
        pack = Path(self.tmp.name) / "pack" / "full"
        pack.mkdir(parents=True)
        (pack / "index.txt").write_text(RECORDED_PACK_INDEX, encoding="utf-8")
        cfg = Path(self.tmp.name) / "recorded.json"
        cfg.write_text(json.dumps({"args": ["--max-context", "32768", "--batch", "1", "--pack", str(pack)]}),
                       encoding="utf-8")
        with mock.patch.object(SV.subprocess, "Popen", self.real_popen):    # (not the stand-in's start)
            r = subprocess.run([_REAL_EXE, "--plan", "--settings-file", str(cfg), "--json", "--facts", str(facts)],
                               capture_output=True, text=True, timeout=300)
            f = subprocess.run([sys.executable, str(SCRIPT), "--plan", "--settings-file", str(cfg), "--json"],
                               capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        real = json.loads(r.stdout)
        self.assertEqual(real, json.loads(RECORDED.read_text(encoding="utf-8")),
                         "the real engine no longer answers what was recorded (the fixture is stale)")
        self.assertEqual(f.returncode, 0, f.stderr)
        self.assertEqual(shape(json.loads(f.stdout)), shape(real),
                         "the stand-in's answer and the real engine's do not carry the same keys")

    # ---- the wait itself --------------------------------------------------------------------------------

    # @rule MEM-9
    # @rule SCHED-11
    # @rule ERR-8
    def test_a_request_waits_with_the_reason_and_the_load_starts_when_the_memory_frees(self):
        # MEM-9 (the unloaded clause) / D-038: the model is unloaded, the card's free memory is below the plan's
        # need - the request WAITS (heartbeats carrying the reason; it is never refused - ERR-8), no load is
        # attempted while the foreign process holds the memory (the game wins), and the load starts by itself when
        # the memory frees.
        self.hold()
        ids = self.tok.encode("hi")
        items, errors, th, cancel = self.run_request(ids)
        self.assertTrue(self.wait_for(lambda: sum(1 for k, _ in items if k == "wait") >= 2),
                        "the request waits: a heartbeat every QUEUE_PING_S")
        waits = [x for k, x in items if k == "wait"]
        self.assertTrue(all(x.get("reason") == CARD_IN_USE for x in waits), waits)
        self.assertFalse(self.eng.alive(), "no load is attempted while the foreign process holds the memory")
        self.assertFalse(self.log.exists(), "the engine was never started while the card is held")
        self.assertTrue(th.is_alive(), "the request is still waiting")
        # the game ends: the memory frees - the load starts by itself and the request is answered
        self.svc.telemetry = FakeTelemetry(CARD_MIB)
        th.join(60)
        self.assertFalse(th.is_alive(), "the request went on once the memory freed")
        self.assertFalse(errors, errors)
        dones = [x for k, x in items if k == "done"]
        self.assertTrue(dones, items)
        self.assertEqual((dones[-1]["finish"], dones[-1]["completion_tokens"]), ("length", 4))
        self.assertTrue(self.eng.alive(), "the load started by itself when the memory freed")
        self.assertTrue(self.wait_for(lambda: self.log.exists() and "BGEN" in self.log.read_text(encoding="utf-8")),
                        "the engine ran (its own log says so)")

    # @rule SCHED-11
    def test_the_clients_deadline_ends_the_wait_as_wait_expired(self):
        # SCHED-11 / ERR-10: the client's own deadline (the body's max_wait_s - check_request reads it, _answer puts
        # it on the cancel) ends the wait as wait_expired, a 503 the client may retry.  No server default: without
        # one the request above waits as long as it must.
        self.hold()
        req = {"max_wait_s": 0.5}
        self.svc.check_request(req)
        self.assertEqual(req["_max_wait_s"], 0.5)
        t0 = time.monotonic()
        with self.assertRaises(WaitExpired) as ctx:
            for _ in self.svc.run(self.tok.encode("hi"), False, None, 4, req, threading.Event()):
                pass
        self.assertEqual(ctx.exception.code, "wait_expired")
        self.assertGreaterEqual(time.monotonic() - t0, 0.4, "it waited its deadline out, not less")
        self.assertFalse(self.log.exists(), "nothing loaded while the card is held")

    def test_the_fifo_wait_ends_on_the_clients_deadline(self):
        # (the same deadline on the FIFO's own wait: _queue_wait ends it as wait_expired too)
        cancel = threading.Event()
        cancel._strata_queue_deadline = time.monotonic() - 1
        with self.assertRaises(WaitExpired):
            for _ in self.svc._queue_wait([False], cancel):
                pass

    def test_a_bad_max_wait_s_is_the_400(self):
        for bad in ("warm", 0, -1, True):
            with self.assertRaises(ValueError):
                self.svc.check_request({"max_wait_s": bad})
        self.svc.check_request({"max_wait_s": "2.5"})     # (a number as a string is read, as elsewhere)

    def test_the_max_wait_header_is_the_deadline_when_the_body_has_none(self):
        # SCHED-11's header half (nits-g4-141 C7 / p3-unloaded-wait 5): Handler._max_wait_header stamps the
        # X-Saguaro-Max-Wait header as _max_wait_header, and check_request reads it as the client's deadline when
        # the body's max_wait_s is absent (server.py:4848-4850).  The header path was untested - every max_wait
        # test above used the body - so this is the rank header's pattern (test_rank_server's _rank_header tests).
        req = {"_max_wait_header": "0.5"}
        self.svc.check_request(req)
        self.assertEqual(req["_max_wait_s"], 0.5)          # the header's value, read as the body's would be

    def test_the_body_max_wait_beats_the_header(self):
        req = {"max_wait_s": 1.5, "_max_wait_header": "0.5"}
        self.svc.check_request(req)
        self.assertEqual(req["_max_wait_s"], 1.5)          # the body wins over the header, as the priority's does

    def test_a_http_request_gets_the_wait_expired_503(self):
        # (the 503 end to end: the body's max_wait_s, the deadline, the error's code - ERR-10)
        self.hold()
        self.svc.start_telemetry = lambda: None           # (no GPU readings: NVML may hang here)
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        body = json.dumps({"model": "", "messages": [{"role": "user", "content": "hi"}],
                           "max_tokens": 4, "max_wait_s": 0.5}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions", body,
                                     {"Content-Type": "application/json"})
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                self.fail(f"the request was answered ({r.status}) while the card is held and no deadline had run")
        except urllib.error.HTTPError as e:
            out = json.loads(e.read() or b"{}")
            self.assertEqual(e.code, 503)
            self.assertEqual(out["error"].get("code"), "wait_expired")
        self.assertGreaterEqual(time.monotonic() - t0, 0.4)
        self.assertFalse(self.log.exists(), "nothing loaded while the card is held")

    def test_an_ollama_body_s_max_wait_s_is_the_deadline_too(self):
        # (PLAN-wait-for-card-real step 4: /api/chat and /api/generate honour max_wait_s in the body as well -
        # docs/USING.md says every route does; the Ollama bodies went through without it)
        from serve import model_api
        for body in ({"messages": [{"role": "user", "content": "hi"}], "max_wait_s": 3},
                     {"prompt": "hi", "max_wait_s": "3"}):
            out = model_api.chat_to_openai(body) if "messages" in body else model_api.generate_to_openai(body)
            self.assertEqual(out["max_wait_s"], body["max_wait_s"], body)
        self.assertNotIn("max_wait_s", model_api.chat_to_openai({"messages": []}))

    def test_an_ollama_clients_body_deadline_ends_the_wait_too(self):
        # (p3-unloaded-wait 3, end to end: /api/chat's body max_wait_s used to be dropped by the Ollama->OpenAI
        #  translation, so an Ollama client's deadline was ignored; it rides the translation now and the deadline
        #  ends the wait as wait_expired - ERR-10, the same 503 the OpenAI path's test above pins)
        self.hold()
        self.svc.start_telemetry = lambda: None           # (no GPU readings: NVML may hang here)
        self.svc.model_management = True                  # (the /api routes' own gate; the request itself is F11's:
        httpd = serve(self.svc, port=0)                   #  a name no installed model has, answered by the loaded one)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        body = json.dumps({"model": "nope", "messages": [{"role": "user", "content": "hi"}],
                           "stream": False, "max_wait_s": 0.5}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/api/chat", body,
                                     {"Content-Type": "application/json"})
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                self.fail(f"the request was answered ({r.status}) while the card is held and no deadline had run")
        except urllib.error.HTTPError as e:
            out = json.loads(e.read() or b"{}")
            self.assertEqual(e.code, 503)
            self.assertEqual(out["error"].get("code"), "wait_expired")
        self.assertGreaterEqual(time.monotonic() - t0, 0.4)
        self.assertFalse(self.log.exists(), "nothing loaded while the card is held")

    def test_a_request_s_model_name_asks_no_gpu_driver(self):
        """(nvidia-smi stood still for over 30 s while other programs loaded: the request hung before its own wait)."""
        from serve import models
        path = Path(self.tmp.name) / "saguaro-qwen4-35b-a3b-ud-q4_k_xl.json"
        path.write_text(json.dumps({"exe": "/i/build/qfn/saguaro-qfn", "model_name": "Q", "gpu": [0], "backend": "cuda",
                                    "args": ["--native", "/m/q.gguf", "--max-context", "65536", "--kv", "int8", "--batch", "2"]}))
        with mock.patch.object(models, "machine_gpus", side_effect=AssertionError("the GPU driver was asked")), \
                mock.patch.object(models, "config_paths", lambda root: [path]):
            self.assertEqual([m["file"] for m in self.svc.model_listing()], [path.name])

    def test_a_request_after_an_idle_unload_waits_too(self):
        # (the story as it happens: the model was loaded and the idle unload ended it - the card held, the next
        #  request waits; the driver's own release wait is not part of this)
        self.eng.restart()                                # (start it: the model is loaded)
        self.assertTrue(self.eng.alive())
        with mock.patch.object(SV, "wait_gpu_release", lambda *a, **k: None):
            self.assertEqual(self.svc.unload(), "unloaded")
        self.hold()
        items, errors, th, cancel = self.run_request(self.tok.encode("hi"))
        self.assertTrue(self.wait_for(lambda: sum(1 for k, _ in items if k == "wait") >= 1))
        self.assertFalse(self.eng.alive())
        self.svc.telemetry = FakeTelemetry(CARD_MIB)
        th.join(60)
        self.assertFalse(th.is_alive())
        self.assertFalse(errors, errors)
        self.assertTrue(self.eng.alive(), "the load started by itself when the memory freed")

    def test_the_card_check_refuses_the_load_while_held(self):
        # (the check itself - what the paths that cannot wait with heartbeats (image preparation, a load on
        #  request) get: CardInUse, the 503 with the reason)
        self.hold()
        with self.assertRaises(CardInUse) as ctx:
            self.svc.ensure_engine()
        self.assertIn(CARD_IN_USE, str(ctx.exception))
        self.assertFalse(self.log.exists(), "no load was attempted")

    def test_a_float_telemetry_reading_is_read_not_refused(self):
        # (p3-unloaded-wait 2: the guard accepts a float reading - the figure must come back as MiB, not a
        #  TypeError from `float >> int` that would escape _ensure_engine (it catches only CardInUse) as a 400
        #  "malformed request", a wrong answer from a telemetry reading)
        cards = [{k: float(v) if k in ("used", "total") else v for k, v in c.items()}
                 for c in FakeTelemetry(1024).now["vram"]]
        self.svc.telemetry = mock.Mock(now={"vram": cards})
        self.assertEqual(self.svc._cards_free_mib(), {0: (1024, CARD_MIB)})
        with self.assertRaises(CardInUse):        # (and the check still refuses while held, on the float reading)
            self.svc.ensure_engine()
        self.assertFalse(self.log.exists(), "no load was attempted")

    def test_the_plan_query_runs_outside_the_start_lock(self):
        # (p3-unloaded-wait 4: the engine's --plan query - up to PLAN_NEED_QUERY_S on a slow or stuck one - used
        #  to run inside the _engine_start lock (the card check's first read): the lock was held for the query's
        #  full span before the start began, every request waiting for the start queued behind it, and /api/ps'
        #  "weights are loading" (lock.locked()) claimed a load that had not begun.  The query now warms the
        #  cache before the lock; the card check inside reads the cache - the query runs once, outside.)
        seen = []
        real = self.svc._ask_plan_cards

        def spy(spawn):
            seen.append(self.svc._engine_start.locked())
            return real(spawn)

        self.svc._ask_plan_cards = spy
        self.svc.restart_engine = lambda: None          # (the start itself is not this test's story)
        self.svc.ensure_engine()
        self.assertEqual(seen, [False], "the plan query ran inside the start lock")
        self.svc.ensure_engine()                        # (the second start: the cache answers, no second query)
        self.assertEqual(seen, [False])

    def test_without_a_plan_need_the_start_is_todays(self):
        # (the engine answers no plan need - a build without --plan: today's start, the card held or not)
        os.environ["SAGUARO_FAKE_PLAN_MIB"] = "0"         # (the stand-in's plan says no need)
        self.hold()
        items, errors, th, cancel = self.run_request(self.tok.encode("hi"))
        th.join(60)
        self.assertFalse(th.is_alive())
        self.assertFalse(errors, errors)
        self.assertTrue(self.eng.alive(), "today's start loads the engine regardless")
        dones = [x for k, x in items if k == "done"]
        self.assertEqual(dones[-1]["finish"], "length")

    def test_without_a_free_memory_reading_the_start_is_todays(self):
        # (the telemetry cannot say - no readings: nothing to measure against, today's start)
        self.svc.telemetry = FakeTelemetry(None)
        items, errors, th, cancel = self.run_request(self.tok.encode("hi"))
        th.join(60)
        self.assertFalse(th.is_alive())
        self.assertFalse(errors, errors)
        self.assertTrue(self.eng.alive())

    def test_a_start_failure_that_is_not_memory_keeps_todays_f2(self):
        # (item 3: a crash, a missing file - the F2 shape stands: the failure is remembered for START_RETRY_S and
        #  the request gets the 503 with the reason; no start is tried again inside the back-off)
        calls = []

        def fail(*a, **k):
            calls.append(1)
            raise RuntimeError("the engine did not start: boom")

        self.eng.restart = fail
        with self.assertRaises(EngineDied) as ctx:
            self.svc.ensure_engine()
        self.assertIn("boom", str(ctx.exception))
        with self.assertRaises(EngineDied) as ctx:
            self.svc.ensure_engine()
        self.assertEqual(len(calls), 1, "no start is tried again inside the back-off")
        self.assertIn("boom", str(ctx.exception))
        self.assertIsNotNone(self.svc._start_failure, "the failure is remembered (F2)")


if __name__ == "__main__":
    unittest.main()