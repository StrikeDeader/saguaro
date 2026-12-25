#!/usr/bin/env python3
"""models/fake/saguaro_fake.py - the `saguaro-fake` engine stand-in (PLAN-p1-gpu-fake item 2; ARCH-saguaro 15's L2
line: "server suites against saguaro-fake (no mocks of the engine protocol)").

It speaks the engine protocol serve/qfn_engine.py's StrataEngine drives - the batch lines the compiled engine
writes (INFO, READY, RESUME, BPLACE, BQ, BRP, BRA, BT, BDONE, ERR) - and answers with the fake model's tokens
(models/fake: logits = hash(tokens)), so the server tests run with no GPU and no engine build.  The line shapes
are the compiled engine's, as the reference fakes in serve/test_batch_admit_fallback.py and
serve/test_qwen4_yield.py spell them (PLAN-takeover-dead-code item 2: the read runs on the slot's own lines -
BPLACE + BQ queue it, BRP reports it, BRA answers it; no control-line PP/RDONE/T/DONE/BADM); the admission and
the give-way behave the way the plan's item 1 asks of the fake: the card's memory is accounted (a prompt the
card cannot hold is refused with BRA <slot> 0 solo, and a read that gives way to a shorter queued admission
pauses within its own admission - PAUSED/RESUMED in its log, the engine's own give-way - and goes on from where
it stopped), on the same rules gpu::fake (src/gpu/fake) gives the C++ side.

Usage (the driver spawns `exe --serve <args>`; --serve is accepted and ignored):
    python models/fake/saguaro_fake.py --serve --batch 2 --max-context 262144 --log requests.log

Knobs (environment; the stand-in is a child, so a test sets them before it starts):
    SAGUARO_FAKE_VRAM_MIB    the fake card's VRAM (default 24576 - a fake 24 GB P40)
    SAGUARO_FAKE_ADMIT_FAIL  refuse the first N admissions (default 0: none) - the refusal path on demand
    SAGUARO_FAKE_ADMIT_WHY   the refusal's marker (default "solo"; "ram" is the other the driver knows)
    SAGUARO_FAKE_CHUNK       prompt tokens per read chunk (default 128)
    SAGUARO_FAKE_CHUNK_MS    wall milliseconds per chunk (default 2.0)
    SAGUARO_FAKE_PLAN_MIB    the `--plan` need in MiB (default: the fake card's whole - its expert cache fills it)
    SAGUARO_FAKE_PLAN_MUST_MIB  the `--plan` MUST-STAY part in MiB (default: the need's figure) - the bytes the
                             load puts in VRAM whatever the room, the figure the server's card wait compares with
                             the card's free memory (PLAN-wait-for-card-real step 2)

Modes:
    --serve <args>           the engine protocol (the default; what the driver spawns)
    --plan --settings-file <config> [--json]
                             the memory plan without loading (PLAN-p3-unloaded-wait / MEM-9: the server measures
                             the card's free memory against it before a load).  Answered EXACTLY the way the real
                             engine answers it - the same exit codes (2 without --settings-file, 0 valid,
                             1 invalid) and the same JSON shape as runtime/mem's to_json, pinned against the
                             recorded real answer in serve/fixtures/mem_plan_real.json
"""

from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.fake import SPEC, answer_tokens  # noqa: E402


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _prio_of(f: list[str]) -> int:
    """A BGEN line's prio= key (P4, SAGUARO_PRIORITY_READS): 0-2, else -1 (none sent - the switch off)."""
    for x in f[2:-1]:
        if x.startswith("prio="):
            try:
                v = int(x[5:])
            except ValueError:
                return -1
            return v if 0 <= v <= 2 else -1
    return -1


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


class FakeCard:
    """The fake card's memory (gpu::fake's semantics in miniature): a total, what the conversations hold, and the
    free figure the admission reads.  take() is the slot's K/V landing; give() is its memory coming back."""

    def __init__(self, total_bytes: int):
        self.total = total_bytes
        self.used = 0
        self._lock = threading.Lock()

    def free(self) -> int:
        with self._lock:
            return self.total - self.used

    def take(self, n: int) -> bool:
        with self._lock:
            if n > self.total - self.used:
                return False
            self.used += n
            return True

    def give(self, n: int) -> None:
        with self._lock:
            self.used = max(0, self.used - n)


class SaguaroFake:
    def __init__(self, slots: int, max_context: int, log_path: str | None):
        self.slots = slots
        self.max_context = max_context
        self.card = FakeCard(_env_int("SAGUARO_FAKE_VRAM_MIB", 24576) << 20)
        self.admit_fail = _env_int("SAGUARO_FAKE_ADMIT_FAIL", 0)
        self.admit_why = os.environ.get("SAGUARO_FAKE_ADMIT_WHY", "") or "solo"
        self.chunk = max(1, _env_int("SAGUARO_FAKE_CHUNK", 128))
        self.chunk_ms = _env_float("SAGUARO_FAKE_CHUNK_MS", 2.0)
        self.log = open(log_path, "a", encoding="utf-8") if log_path else None
        self.held: dict[int, list[int]] = {}      # slot -> the prompt prefix the slot holds
        self.held_bytes: dict[int, int] = {}      # slot -> the card bytes its hold costs
        self.busy: set[int] = set()               # slots being served now (PLAN-p5-conv-identity: the engine places)
        self.lines: queue.Queue = queue.Queue()
        self.quit = threading.Event()
        self.out_lock = threading.Lock()

    # ---- the protocol's lines (stdout, flushed: the driver reads them live)
    def say(self, text: str) -> None:
        with self.out_lock:
            sys.stdout.write(text + "\n")
            sys.stdout.flush()

    def note(self, text: str) -> None:
        if self.log is not None:
            self.log.write(text + "\n")
            self.log.flush()

    # ---- the stdin reader: BYIELD is ignored (the engine's give-way is its own - a shorter queued admission
    # admitted within a longer read's pause, never a driver signal); STOP/BSTOP/PAUSE are ignored (the tests do
    # not cancel); QUIT or a closed stdin ends the engine.
    def reader(self) -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            if line == "QUIT":
                self.quit.set()
                return
            if line == "STOP" or line.startswith(("BSTOP", "BYIELD")) or line.startswith("PAUSE"):
                continue
            self.lines.put(line)
        self.quit.set()

    # ---- one request: BGEN <max_new> [keys] <ids> (the batch path - the engine places the row, PLAN-p5-conv-identity
    # item 5, and answers BPLACE naming it before the read).  GEN is no line the driver sends any more (every
    # request is a slot's - PLAN-solo-loop-removal): it owes no answer.
    def serve(self, line: str) -> None:
        f = line.split()
        if not f:
            return
        if f[0] != "BGEN":
            return   # an unknown line is nothing the stand-in owes an answer (the driver sends none of these)
        max_new = int(f[1])
        ids = [int(x) for x in f[-1].split(",")]
        prio = _prio_of(f)
        slot = self.place(ids)
        self.busy.add(slot)
        reuse = self.held_prefix(slot, ids)
        self.say(f"BPLACE {slot} {'continue' if reuse else 'new'} "
                 f"{'slot' if self.held.get(slot) else 'none'}")
        self.request(slot, max_new, ids, prio)

    def place(self, ids: list[int]) -> int:
        """The row this prompt is placed into (PLAN-p5-conv-identity item 5, D-003): the slot whose held prefix it
        continues - the conversation's own row, so the next turn lands back on it - else the first slot not being
        served.  The driver's admission gate keeps BGENs to room, so a free row is there."""
        best, best_len = None, 0
        for s in range(self.slots):
            h = self.held.get(s)
            if h:
                n = 0
                while n < len(h) and n < len(ids) and h[n] == ids[n]:
                    n += 1
                if n > best_len:
                    best, best_len = s, n
        if best is not None and best_len > 0:
            return best
        for s in range(self.slots):
            if s not in self.busy:
                return s
        return 0

    def held_prefix(self, slot: int, ids: list[int]) -> int:
        """The tokens the slot already holds that this prompt continues from (the next turn's resume)."""
        h = self.held.get(slot)
        if not h:
            return 0
        n = 0
        while n < len(h) and n < len(ids) and h[n] == ids[n]:
            n += 1
        return n

    def take_high(self) -> str | None:
        """P4 (SAGUARO_PRIORITY_READS): the queued high admission (prio=2) a low or normal read is cut for - the
        engine's adm_find_cut.  Only the queue's head is looked at, as take_shorter."""
        try:
            head = self.lines.queue[0]
        except IndexError:
            return None
        f = head.split()
        if not f or f[0] != "BGEN" or _prio_of(f) != 2:
            return None
        return self.lines.get_nowait()

    def take_shorter(self, remaining: int) -> str | None:
        """The queued admission the engine's give-way would pull out (adm_find_short's rule: a shorter one, at
        most half of what this read has left) - None when nothing shorter waits.  Only the queue's head is looked
        at, and a head that is not the shorter admission stays where it is (no reordering)."""
        try:
            head = self.lines.queue[0]
        except IndexError:
            return None
        f = head.split()
        if not f or f[0] != "BGEN" or remaining <= self.chunk:
            return None
        try:
            n = len([int(x) for x in f[-1].split(",")])
        except ValueError:
            return None
        return self.lines.get_nowait() if n * 2 <= remaining else None

    def request(self, slot: int, max_new: int, ids: list[int], prio: int = -1) -> None:
        reuse = self.held_prefix(slot, ids)
        fresh = len(ids) - reuse
        # a different conversation taking the slot lets the old one's hold go first (the slot keeps one
        # conversation); a resume keeps its own: the next turn continues on it
        if reuse == 0 and self.held.get(slot):
            self.card.give(self.held_bytes.get(slot, 0))
            self.held_bytes[slot] = 0
            self.held[slot] = []
        # the admission (gpu::fake's rule: an allocation the card cannot hold refuses - here BRA <slot> 0 with
        # the marker, answered on the slot's lines after the BQ that queues it).  The slot reserves the prompt's
        # whole K/V at its first admission; a resume (the next turn) pays only for what the reservation does not
        # cover yet.  The on-demand refusal knob (SAGUARO_FAKE_ADMIT_FAIL) refuses the first N whatever the card
        # says - the refusal path's test shape.
        held_for_conv = self.held_bytes.get(slot, 0)
        incremental = max(0, SPEC.prompt_bytes(len(ids)) - held_for_conv)
        if self.admit_fail > 0:
            self.admit_fail -= 1
            self.note(f"BGEN {slot} {len(ids)} reused={reuse} refused={self.admit_why}")
            self.say(f"BQ {slot} 1")
            self.say(f"BRA {slot} 0 {self.admit_why}")
            self.busy.discard(slot)        # (refused with nothing read: its row is free again)
            return
        if incremental > self.card.free():
            self.note(f"BGEN {slot} {len(ids)} reused={reuse} "
                      f"refused={self.admit_why} free={self.card.free()} need={incremental}")
            self.say(f"BQ {slot} 1")
            self.say(f"BRA {slot} 0 {self.admit_why}")
            self.busy.discard(slot)        # (refused with nothing read: its row is free again)
            return
        self.card.take(incremental)
        self.held_bytes[slot] = held_for_conv + incremental
        self.note(f"BGEN {slot} {len(ids)} reused={reuse}")
        # the read: queued on the slot's lines (BQ), reported by its BRP lines, a shorter queued admission
        # admitted within this one's pause (the engine's own give-way), then answered by BRA 1 - the read's
        # figures on it (serve/qfn_engine.py's _admission_wait), the tokens on the slot's own BT lines
        self.say(f"INFO ctx_source={'gpu' if reuse else 'none'} ctx_reused={reuse} ctx_prompt={len(ids)}")
        self.say(f"RESUME {reuse}")
        self.say(f"BQ {slot} 1")
        got, t0 = 0, time.time()
        while got < fresh:
            got = min(fresh, got + self.chunk)
            time.sleep(self.chunk_ms / 1000.0)
            ms = (time.time() - t0) * 1000.0
            self.say(f"BRP {slot} {reuse + got} {len(ids)} {ms:.0f} "
                     f"{got / max(ms, 1e-3) * 1000.0:.1f} new_read={got} read_ms={ms:.1f}")
            # (P4: a high read - prio=2 - never gives way; no prio= sent, the switch off: as before)
            shorter = self.take_shorter(fresh - got) if prio != 2 else None
            if shorter is None and 0 <= prio < 2 and got < fresh:
                high = self.take_high()
                if high is not None:
                    # the engine's priority cut (adm_find_cut): the read stops at this chunk boundary keeping what it
                    # read (G10) and answers BRA 0 yield kept=<n>; the high admission is placed and read while this
                    # slot is still the read's, then the driver sends this prompt again and it goes on here
                    at = reuse + got
                    self.held[slot] = ids[:at]
                    self.note(f"YIELDED {slot} {at}")
                    self.say(f"BRA {slot} 0 yield kept={at}")
                    self.serve(high)
                    self.busy.discard(slot)
                    return
            if shorter is not None:
                self.note(f"PAUSED {slot} {reuse + got}")
                self.serve(shorter)        # (the shorter admission, in full, within this one's pause)
                self.note(f"RESUMED {slot} {reuse + got}")
        self.held[slot] = ids[:reuse + got]
        # the answer: the fake model's tokens (hash(tokens)), the slot's own BT lines, then its BDONE - the
        # admission's BRA 1 carries the read's figures (serve/qfn_engine.py's generate_batched reads exactly this)
        tokens = answer_tokens(ids, max(0, max_new))
        finish = "length"   # the fake model never stops on its own: it answers its whole budget
        ms = (time.time() - t0) * 1000.0
        self.say(f"BRA {slot} 1 prompt={len(ids)} reused={reuse} read_ms={ms:.1f} wait_ms=0.0")
        for t in tokens:
            self.say(f"BT {slot} {t}")
        self.say(f"BDONE {slot} {len(tokens)} {finish} 1.0")
        self.busy.discard(slot)        # (answered: the row is free for the next admission; it KEEPS this
                                       #  conversation's hold, so the next turn's held-prefix placement lands back)
        # the slot keeps the conversation and its bytes (the next turn's read resumes on them; a different
        # conversation's admission lets them go - the card's figure stays bounded by the slots)

    def run(self) -> None:
        threading.Thread(target=self.reader, daemon=True).start()
        self.say(f"INFO batch_slots={self.slots} slot_cache=1 layer_pause=1 slot_admit=1")
        self.say(f"INFO context={self.max_context} kv=int8 kv_resident=0 kv_bytes_token={SPEC.kv_bytes_token} "
                 f"mtp=0 turbo=0 engine=saguaro-fake")
        self.say(f"READY {self.max_context} stop pause keepread")
        # every request queued before the end still gets its answer (QUIT closes the stdin, not the queue)
        while not self.lines.empty() or not self.quit.is_set():
            try:
                line = self.lines.get(timeout=0.2)
            except queue.Empty:
                continue
            self.serve(line)


def _flag_value(args: list[str], name: str) -> str | None:
    """The value of `name <value>` in argv, or None when the flag is not there (the last argument is a flag with
    no value: the real engine's `next()` would run off the end, and so does this)."""
    for i, a in enumerate(args[:-1]):
        if a == name:
            return args[i + 1]
    return None


def _int_flag(args: list[str], name: str, default: int) -> int:
    """An integer flag's value in argv (`--name N`), or the default."""
    v = _flag_value(args, name)
    if v is None:
        return default
    try:
        return int(v)
    except ValueError:
        return default


def _config_args(path: str):
    """The model config's `args` array - what the real engine reads the model and the context from at --plan
    (engines/qfn/src/program/generate.cpp's plan_only block) - or None when the file cannot be read or is not a
    JSON object (the caller answers with the engine's exit 2, as the engine does)."""
    try:
        root = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(root, dict):
        return None
    args = root.get("args")
    return [str(a) for a in args] if isinstance(args, list) else []


def plan_answer(argv: list[str]) -> int:
    """`--plan [--settings-file <config>] [--json]`: the memory plan without loading, answered EXACTLY the way
    the real engine answers it (PLAN-wait-for-card-real step 5) - the same contract and the same JSON shape:

      * no --settings-file: the engine's own line on stderr and exit 2 ("--plan needs --settings-file <config>").
        This is the bug the wait never started with: serve/server.py asked `--plan --json` alone, the real Qwen
        engine exited 2, the need stayed unknown and no request ever waited (ref/finding.txt 1).
      * a config that cannot be read or is not a JSON object: exit 2, as the engine's is.
      * otherwise one line of the runtime/mem planner's to_json - devices[].need_bytes / have_bytes / must_bytes /
        expert_vram_bytes / ok, the pools, the experts, the nodes, the pinned line, the shortfall, the largest term
        and the suggestions - and exit 0 when the plan is valid, 1 when it is not: the exit codes the engine gives,
        never a refusal.

    The figures are the stand-in's, from the environment (the knobs below); the SHAPE is the real one, pinned
    against the recorded answer in serve/fixtures/mem_plan_real.json (a real engine's --plan --facts --json)."""
    cfg = _flag_value(argv, "--settings-file")
    if cfg is None:
        sys.stderr.write("saguaro generate: --plan needs --settings-file <config>: the config's args name the model "
                         "and the context, its settings block the planner's knobs\n")
        return 2
    cfg_args = _config_args(cfg)
    if cfg_args is None:
        sys.stderr.write(f"saguaro generate: cannot open the settings file {cfg}\n")
        return 2
    # the config's own args, an explicit flag winning (the engine's rule: "an explicit argv flag wins")
    argv_eff = list(argv) + list(cfg_args)
    context = _int_flag(argv_eff, "--max-context", SPEC.context)
    slots = max(1, _int_flag(argv_eff, "--batch", _int_flag(argv_eff, "--slots", 1)))
    card_mib = _env_int("SAGUARO_FAKE_VRAM_MIB", 24576)
    need_mib = _env_int("SAGUARO_FAKE_PLAN_MIB", card_mib)
    must_mib = _env_int("SAGUARO_FAKE_PLAN_MUST_MIB", need_mib)
    card, need, must, have = card_mib << 20, need_mib << 20, must_mib << 20, card_mib << 20
    ok = need <= have
    expert_vram = max(0, have - need)
    kv_total = slots * context * SPEC.kv_bytes_token
    plan = {"valid": ok,
            "guarantee": {"conversations": slots, "context": context},
            "pools": {"kv_slots": slots, "kv_cells": context, "kv_total_bytes": kv_total,
                      "kv_window_bytes": kv_total, "kv_pinned_bytes": kv_total, "weights_must_bytes": must,
                      "expert_bytes": 0, "overheads_bytes": 0, "vision_loan_bytes": 0},
            "experts": {"vram_bytes": expert_vram, "ram_bytes": 0, "ssd_bytes": 0},
            "unified": False, "unified_capacity_bytes": 0, "host_capacity_bytes": card,
            "host_pinned_capacity_bytes": card,
            "devices": [{"id": 0, "need_bytes": need, "have_bytes": have, "must_bytes": must,
                         "expert_vram_bytes": expert_vram, "ok": ok}],
            "nodes": [{"id": 0, "need_bytes": kv_total, "have_bytes": card, "ok": kv_total <= card}],
            "pinned": {"need_bytes": 0, "have_bytes": card},
            "shortfall_bytes": 0 if ok else need - have,
            "largest_term": "" if ok else "device 0",
            "suggestions": {"max_g": slots, "max_context": context, "pair_g": slots, "pair_context": context}}
    if "--json" in argv:
        print(json.dumps(plan))
    else:
        # NOT the real engine's non-JSON contract - the fake's own one-line placeholder, for a human reading a
        # terminal.  Nothing parses this form: the server (_ask_plan_cards) and saguaro.py's plan_verdict both
        # ask with --json, and the shape test pins only the --json answer (the real engine's non-JSON output
        # differs - a reader must not take this line for a contract).
        print(f"VERDICT: {'valid' if ok else 'invalid'}  need {need_mib} MiB / have {have >> 20} MiB "
              f"(must {must_mib} MiB, experts {expert_vram >> 20} MiB)")
    return 0 if ok else 1


def main(argv: list[str]) -> int:
    args = argv[1:]
    slots, max_context, log_path = 1, SPEC.context, None
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--batch" and i + 1 < len(args):
            slots = max(1, int(args[i + 1]))
            i += 2
        elif a == "--max-context" and i + 1 < len(args):
            max_context = int(args[i + 1])
            i += 2
        elif a == "--log" and i + 1 < len(args):
            log_path = args[i + 1]
            i += 2
        elif a == "--serve":
            i += 1   # the driver's own flag: accepted, nothing to do
        else:
            i += 1   # any other flag: ignored (the stand-in answers the protocol, not the engine's full CLI)
    if "--plan" in args:
        return plan_answer(args)
    SaguaroFake(slots, max_context, log_path).run()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))