#!/usr/bin/env python3
"""tools/qwen4/restore_check.py - displaced conversations on the compiled QFN engine (engines/qfn's saguaro-qfn, the
batch protocol serve/qfn_engine.py drives), on the cards: a restore from disk must not stop the other conversations, a
displaced one comes back from RAM or from the session folder, the text is the same.  Greedy, the engine's own --serve
line protocol straight through the tool's own small driver (READY / BGEN / BADM / BT / BDONE / BSTOP, the INFO lines'
ctx_source= and sess_event= fields - the way serve/qfn_engine.py starts and talks to it), sessions in --session-dir.
The chat-template token ids are read from the model's own GGUF tokenizer (detok.py reads the same metadata), none
hard-coded.

Items (one PASS / FAIL line each; the answers into <work>/answers.json for --compare):
  beside  --conversation-cache-mib 0 (displacement = disk only): long conversations A and B read into slots 0 / 1,
          then displaced by short ones (each turn saved to the folder behind the engine's back, SAGUARO_TURN_SAVE);
          4 short conversations decode in slots 2-5; A's next turn comes in on slot 0 - it is read back from
          --session-dir (ctx_source=disk, the folder's sess_event=read and the engine's sess_event=restored) while
          slots 2-5 keep emitting tokens: PASS when the short slots' longest silence during the restore stays under
          --max-gap s (the old build: the whole read)
  ram     --conversation-cache-mib auto, the item's OWN folder: A seeded into it (the shared folder a beside run
          leaves behind holds a deeper copy of this conversation - its restore turn's save - and a file beats the
          parked copy only when it is NOT deeper, generate.cpp's disk-wins-if-strictly-deeper, so in a shared folder
          the RAM restore would never be observable), displaced by a short one (parked in RAM, sess_event=parked),
          A's next turn on slot 6: ctx_source=ram and the engine's restore under --ram-ms
  alone   a fresh engine, A's next turn with nothing else running (read back from disk in line): its answer, and the
          other items' answers to the same prompt, recorded
  many    F10: --many conversations (default 6) seeded one at a time (every conversation its own prompt length, so
          each context line and each read is attributed to it), each turn saved to --session-dir, their next turns
          run once on the live engine (the unbroken answers - the same slots, the same batch shape the reload runs
          in), then the engine is RESTARTED and all of their next turns are sent at once: their files read together
          on the folder's reader pool while the serve loop is elsewhere.  Reported per conversation: ctx source, time
          to its context line, first token, its read's time and kind (sess_event=read, prefetch or inline), its
          restore's time (sess_event=restored), and whether its answer is the unbroken run's - whether it recalls the
          conversation's own code - plus the cards' idle seconds (every card under 10 %).  PASS: all resumed from
          disk, the window from the first send to the last context line under --many-ratio of the total read time
          (serialized reads give ~1.0, reads together well under it - the reference box, six serialized: first
          tokens 26 -> 288 s, the cards under 10 % for 249 of 368 s), and every answer identical to the unbroken
          run's.  The answers go into answers.json as M<k>_next_disk_many (and M<k>_next_unbroken), for --compare
          against another build's run

    restore_check.py --model SHARD1.gguf --exe build/saguaro-qfn [--gpu 0,1,2,3] [--parallel 8] [--long 110000]
                     [--engine-args '--layer-split auto --kv-resident 32768'] [--items beside,ram,alone,many]
                     [--work DIR] [--many 6] [--many-ratio 0.75]
    restore_check.py --compare OLD/answers.json NEW/answers.json     (identical text: every answer, first difference)

Exit 0 when every item passes.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import queue
import re
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import detok   # noqa: E402  (the GGUF's own byte-level vocab: byte_decoder, and its GGUF reader)

PROMPTS = pathlib.Path(__file__).with_name("mtp_check_prompts.json")

# The GGUF stores byte-level tokens through GPT-2's byte map (detok.py decodes them back), so "\n" is stored as its
# mapped character and the specials literally.
B2U = {b: c for c, b in detok.byte_decoder().items()}


def stored(text: str) -> str:
    """A string in the form the GGUF's token table stores it: each byte through the byte map."""
    return "".join(B2U[b] for b in text.encode())


class Chat:
    """The chat-template token ids the prompts are built from, read from the model's own GGUF tokenizer (the
    metadata detok.py decodes with): no id is hard-coded, so the ids follow the model file."""

    NEED = ("<|im_start|>", "<|im_end|>", "assistant", "\n", "\n\n", "<think>", "</think>")

    def __init__(self, model: pathlib.Path):
        meta = detok.GGUFFile(model).metadata
        toks = meta.get("tokenizer.ggml.tokens")
        if not toks:
            raise SystemExit(f"{model}: no tokenizer.ggml.tokens in its metadata - not a GGUF with a tokenizer?")
        where = {t: i for i, t in enumerate(toks)}
        got = {}
        for s in self.NEED:
            if stored(s) not in where:
                raise SystemExit(f"{model}: the model's tokenizer has no {s!r} - not a Qwen4 chat-template model?")
            got[s] = where[stored(s)]
        self.im_start, self.im_end = got["<|im_start|>"], got["<|im_end|>"]
        self.assistant, self.nl, self.nlnl = got["assistant"], got["\n"], got["\n\n"]
        self.think, self.unthink = got["<think>"], got["</think>"]
        eos = meta.get("tokenizer.ggml.eos_token_id")
        self.eos = {self.im_end, int(eos)} if isinstance(eos, int) else {self.im_end}


class Engine:
    """One compiled-engine process on its own --serve line protocol - the batch protocol serve/qfn_engine.py drives
    (INFO facts and READY at the start, then a BGEN per slot answered with BADM / BT / BDONE, BSTOP to cut a slot
    mid-answer, STOP + QUIT to end): the tool's small driver of it - the process, the READY wait, the INFO lines and
    the line queue."""

    def __init__(self, exe: str, args: list, env: dict, log: pathlib.Path, timeout: float):
        self.log = open(log, "a")
        self.p = subprocess.Popen([exe, "--serve", *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.log, text=True, bufsize=1, env=env)
        self.q: queue.Queue = queue.Queue()
        self.info: list = []
        threading.Thread(target=self._pump, daemon=True).start()
        end = time.time() + timeout
        while True:
            line = self.get(max(1.0, end - time.time()))
            if line is None:
                raise SystemExit(f"the engine ended before READY (see {log})")
            if line.startswith("READY"):
                self.ready = line.split()
                break

    def _pump(self):
        for line in self.p.stdout:
            line = line.rstrip("\n")
            if line.startswith("INFO "):
                self.info.append(line)
                continue
            self.q.put(line)
        self.q.put(None)

    def get(self, timeout: float = 900.0):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            raise SystemExit("the engine said nothing for %.0f s" % timeout)

    def send(self, line: str):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def quit(self, timeout: float = 120.0):
        # (qfn_engine.py's close(): STOP + QUIT - the engine saves its conversations and frees its memory itself)
        try:
            self.send("STOP")
            self.send("QUIT")
            self.p.wait(timeout=timeout)
        except Exception:   # noqa: BLE001
            self.p.kill()
            self.p.wait()
        self.log.close()


def turn_prompts(chat: Chat) -> tuple:
    """Three user turns (chat-template ids, thinking off) from mtp_check's prompts: ~2.6K tokens of docs, prose, code."""
    d = json.loads(PROMPTS.read_text())

    def user(ids):   # [<|im_start|> user \n ... <|im_end|> \n]
        end = ids.index(chat.im_end)
        return ids[:end + 2]
    head = [chat.im_start, chat.assistant, chat.nl, chat.think, chat.nlnl, chat.unthink, chat.nlnl]
    return user(d["long"]), user(d["prose"]), user(d["code"]), head


def history(chat: Chat, users: list, answers: list, head: list) -> list:
    """The prompt of turn len(answers) + 1 as a chat template renders it: past replies WITHOUT their <think></think>
    (the reply the engine wrote held them: the next turn diverges at the reply's start - a restore point's case)."""
    ids = []
    for i, u in enumerate(users[:len(answers) + 1]):
        ids += u
        if i < len(answers):
            body = [t for t in answers[i] if t not in chat.eos]
            ids += [chat.im_start, chat.assistant, chat.nl] + body + [chat.im_end, chat.nl]
    return ids + head


def ok(name: str, good: bool, why: str, results: list):
    results.append(good)
    print(f"{'PASS' if good else 'FAIL'} {name}: {why}", flush=True)


def first_diff(a: list, b: list) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return -1 if len(a) == len(b) else min(len(a), len(b))


# The engine's session-folder and context lines (INFO on stdout): sess_event=read|restored|parked|wrote|turn_saved
# and the per-request ctx_source= line.  sess_tokens is the file's (or the restored image's) token count, sess_ms the
# read's / the restore's milliseconds, sess_why prefetch|request for a read, disk|ram for a restore, main|slotN for a
# turn save; ctx_prompt is the request's prompt length - the conversations carry their own lengths, so every line is
# attributed to its conversation by these counts.
SESS_EVENT = re.compile(r"sess_event=(\w+) sess_tokens=(\d+) sess_bytes=(\d+) sess_ms=(\d+) sess_why=(\w+)")
CTX_LINE = re.compile(r"ctx_source=(\S+) ctx_reused=(\d+) ctx_prompt=(\d+)")
PARKED_LINE = re.compile(r"conversation cache: parked (\d+) tokens in ([\d.]+) ms")
RESTORED_LINE = re.compile(r"conversation cache: restored (\d+) tokens \((?:live|checkpoint)\) in ([\d.]+) ms")
BUDGET_LINE = re.compile(r"conversation cache: (?:one pool with the live K/V \([^)]*\), )?(\d+) MiB for up to"
                         r" (\d+) parked conversations")


def long_prompt(chat: Chat, start: list, body: list, n: int, head: list) -> list:
    ids = list(start)
    while len(ids) < n:
        ids += body
    return ids[:n] + [chat.im_end, chat.nl] + head


def wait_saved(r, tokens: int, timeout: float, tol: int = 8):
    """The session folder (or the RAM cache) holding this conversation: the turn save behind the engine's back
    (sess_event=turn_saved), a direct write (the cache off: sess_event=wrote) or a park (the cache on:
    sess_event=parked), with the conversation's token count.  The event's name, or None when it never came."""
    end = time.time() + timeout
    mark = 0
    while time.time() < end:
        for i in r.e.info[mark:]:
            m = SESS_EVENT.search(i)
            if m and m.group(1) in ("turn_saved", "wrote", "parked") and abs(int(m.group(2)) - tokens) <= tol:
                return m.group(1)
        mark = len(r.e.info)
        time.sleep(0.05)
    return None


class Run:
    def __init__(self, eng: Engine, log: pathlib.Path):
        self.e, self.log = eng, log
        self.bt: dict = {}         # slot -> [times]
        self.out: dict = {}        # slot -> tokens
        self.done: set = set()
        self.done_t: dict = {}     # slot -> when its BDONE came

    def log_mark(self) -> int:
        return self.log.stat().st_size

    def log_since(self, mark: int) -> str:
        with open(self.log, "rb") as f:
            f.seek(mark)
            return f.read().decode(errors="replace")

    def line(self, timeout=1800.0):
        ln = self.e.get(timeout)
        if ln is None:
            raise SystemExit("the engine ended")
        f = ln.split()
        if f and f[0] == "BT":
            s = int(f[1])
            self.bt.setdefault(s, []).append(time.time())
            self.out.setdefault(s, []).append(int(f[2]))
        elif f and f[0] == "BDONE":
            self.done.add(int(f[1]))
            self.done_t[int(f[1])] = time.time()
        elif f and f[0] == "ERR":
            raise SystemExit(f"engine: {ln}")
        return ln, f

    def admit(self, slot: int, ids: list, n: int) -> dict:
        """BGEN <slot>: to its BADM; the ctx line (where the context came from) and when it came."""
        self.done.discard(slot)
        self.out[slot] = []
        t0 = time.time()
        self.e.send(f"BGEN {slot} {n} " + ",".join(map(str, ids)))
        r = {"t0": t0, "src": None, "reused": 0, "t_ctx": None}
        n_info = len(self.e.info)
        while True:
            ln, f = self.line()
            for i in self.e.info[n_info:]:
                m = re.search(r"ctx_source=(\S+) ctx_reused=(\d+)", i)
                if m and r["src"] is None:
                    r["src"], r["reused"], r["t_ctx"] = m.group(1), int(m.group(2)), time.time()
            n_info = len(self.e.info)
            if f and f[0] == "T":
                self.out[slot] = [int(f[1])]
            if f and f[0] == "BADM":
                r["cont"] = f[2] == "1"
                if not r["cont"]:
                    self.done.add(slot)
                r["t_badm"] = time.time()
                return r

    def until_done(self, slots: set, timeout=3600.0):
        end = time.time() + timeout
        while not slots <= self.done:
            if time.time() > end:
                raise SystemExit("slots did not finish")
            self.line()


def max_gap(times: list, a: float, b: float) -> float:
    """The longest stretch in [a, b] without a token."""
    pts = [a] + [t for t in times if a < t < b] + [b]
    return max(y - x for x, y in zip(pts, pts[1:]))


class GpuIdle:
    """nvidia-smi utilization of the cards, one sample per second, for the idle-seconds metric (F10's "many":
    the cards must not sit idle while the restores read).  Without nvidia-smi the metric is None (n/a)."""

    def __init__(self, gpus: str, below: int = 10):
        self.ids = [g.strip() for g in gpus.split(",") if g.strip()]
        self.below = below
        self.samples: list = []        # (t, every card under `below`)
        self.ok = bool(self.ids)
        self._stop = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        q = f"--query-gpu=utilization.gpu --format=csv,noheader,nounits -i {','.join(self.ids)}"
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", q], capture_output=True, text=True, timeout=10).stdout
            except Exception:                                    # (no nvidia-smi on this box: the metric is n/a)
                self.ok = False
                return
            try:
                us = [int(x.strip()) for x in out.strip().split("\n") if x.strip()]
            except ValueError:
                us = []
            if len(us) == len(self.ids):
                self.samples.append((time.time(), all(u < self.below for u in us)))
            self._stop.wait(1.0)

    def start(self):
        if self.ok:
            self.th.start()

    def stop(self):
        self._stop.set()
        if self.ok:
            self.th.join(timeout=15)

    def idle_s(self, a: float, b: float):
        """Seconds within [a, b] when every card was under the threshold (1 s samples; None without samples)."""
        s = [x for x in self.samples if a <= x[0] <= b]
        if len(s) < 2:
            return None
        tot = 0.0
        for (t0, low), (t1, _) in zip(s, s[1:]):
            if low:
                tot += min(t1, b) - max(t0, a)
        t_last, low_last = s[-1]
        if low_last and b > t_last:
            tot += b - t_last
        return tot


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=pathlib.Path)
    ap.add_argument("--exe", type=pathlib.Path)
    ap.add_argument("--gpu", default="0,1,2,3")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--long", type=int, default=110000, help="tokens of each long conversation")
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--short-n", type=int, default=3000, help="tokens the short conversations decode")
    ap.add_argument("--n", type=int, default=48, help="tokens of the long conversations' answers")
    ap.add_argument("--engine-args", default="--layer-split auto --kv-resident 32768")
    ap.add_argument("--items", default="beside,ram,alone")
    ap.add_argument("--max-gap", type=float, default=2.0)
    ap.add_argument("--ram-ms", type=float, default=1000.0)
    ap.add_argument("--many", type=int, default=6, help="conversations the 'many' item seeds and resumes at once")
    ap.add_argument("--many-ratio", type=float, default=0.75,
                    help="'many' passes under this share of the total read time as its window (serialized: ~1.0)")
    ap.add_argument("--work", type=pathlib.Path, default=None)
    ap.add_argument("--load-timeout", type=float, default=1200.0)
    ap.add_argument("--save-timeout", type=float, default=900.0,
                    help="seconds a conversation's save may take to reach the session folder")
    ap.add_argument("--compare", nargs=2, type=pathlib.Path)
    a = ap.parse_args()
    if a.compare:
        x, y = (json.loads(p.read_text()) for p in a.compare)
        good = True
        for k in sorted(set(x) | set(y)):
            if k not in x or k not in y:
                print(f"SKIP {k}: only in one file")
                continue
            d = first_diff(x[k], y[k])
            print(f"{'PASS' if d < 0 else 'FAIL'} {k}: " + ("identical" if d < 0 else f"first difference at token {d}"))
            good = good and d < 0
        return 0 if good else 1
    if not a.model or not a.exe:
        ap.error("--model and --exe (or --compare)")
    chat = Chat(a.model)
    work = a.work or pathlib.Path(f"/data/llm/logs/restore-check-{time.strftime('%Y%m%d-%H%M%S')}")
    work.mkdir(parents=True, exist_ok=True)
    sess = work / "sessions"
    sess.mkdir(exist_ok=True)
    env = dict(os.environ, SAGUARO_NO_LARGEPAGES="1")
    env["CUDA_VISIBLE_DEVICES"] = env["HIP_VISIBLE_DEVICES"] = a.gpu
    items = set(a.items.split(","))
    u_long, u_prose, u_code, head = turn_prompts(chat)
    body = u_long[3:-2]
    A = long_prompt(chat, u_long[:-2], body, a.long, head)
    B = long_prompt(chat, u_code[:-2], body, a.long, head)
    shorts = [u_prose + head, u_code + head, history(chat, [u_prose, u_code], [[chat.nl]], head), u_long + head,
              history(chat, [u_code, u_prose], [[chat.nl]], head), history(chat, [u_long, u_prose], [[chat.nl]], head)]
    answers, results = {}, []
    log = work / "engine.log"
    base = ["--native", str(a.model), "--max-context", str(a.ctx), "--batch", str(a.parallel), "--session-dir", str(sess),
            "--conversation-cache-min-tokens", "1024"] + a.engine_args.split()

    def nxt(prompt: list, ans: list) -> list:   # the conversation's next turn
        return prompt + [t for t in ans if t not in chat.eos] + [chat.im_end, chat.nl] + u_prose + head

    a_ans = None
    if items & {"beside", "ram"}:
        eng = Engine(str(a.exe), base + ["--conversation-cache-mib", "0"], env, log, a.load_timeout)
        r = Run(eng, log)
        print(f"reading A and B ({a.long} tokens each) ...", flush=True)
        r.admit(0, A, a.n)
        r.until_done({0})
        a_ans = list(r.out[0])
        answers["A_first"] = a_ans
        if wait_saved(r, len(A) + len(a_ans), a.save_timeout) is None:
            print(f"NOTE beside: A's turn never reached the session folder (see {log})", flush=True)
        r.admit(1, B, a.n)
        r.until_done({1})
        if wait_saved(r, len(B) + len(r.out[1]), a.save_timeout) is None:
            print(f"NOTE beside: B's turn never reached the session folder (see {log})", flush=True)
        r.admit(0, shorts[0], 4)   # A and B displaced: with the cache off, only on disk now
        r.admit(1, shorts[1], 4)
        r.until_done({0, 1})
        for s in range(2, 6):
            r.admit(s, shorts[s], a.short_n)
        end = time.time() + 300.0   # (decoding when the restore is asked for: every short slot has written a token)
        while any(not r.bt.get(s) for s in range(2, 6)) and time.time() < end:
            r.line()
        while eng.q.qsize():
            r.line()
        mark = r.log_mark()
        live = [s for s in range(2, 6) if s not in r.done]
        ra = r.admit(0, nxt(A, a_ans), a.n)
        t_end = ra["t_ctx"] or ra["t_badm"]
        # each slot's silence up to the restore's end, or its own end when it finished meanwhile (EOS)
        gaps = {s: max_gap(r.bt.get(s, []), ra["t0"], min(t_end, r.done_t.get(s, t_end))) for s in live}
        toks = {s: sum(1 for t in r.bt.get(s, []) if ra["t0"] < t < t_end) for s in range(2, 6)}
        lg = r.log_since(mark)
        m = RESTORED_LINE.search(lg)
        took = t_end - ra["t0"]
        worst = max(gaps.values()) if gaps else float("inf")
        if not live:
            print("NOTE beside: no short slot was decoding when the restore came (raise --short-n)")
        ok("beside", ra["src"] == "disk" and worst < a.max_gap,
              f"ctx_source={ra['src']} reused={ra['reused']}; the restore took {took:.1f} s to its context line"
              f" ({m.group(0) if m else 'no restore line'}); the short slots"
              f" wrote {toks} tokens meanwhile, longest silence {worst:.2f} s (max {a.max_gap}; per slot"
              f" { {k: round(v, 2) for k, v in gaps.items()} }, a slot that ended counted to its end)", results)
        r.until_done({0})
        answers["A_next_disk_beside"] = list(r.out[0])
        for s in range(2, 6):
            if s not in r.done:
                eng.send(f"BSTOP {s}")
        r.until_done(set(range(2, 6)))
        eng.quit()
    if "ram" in items:
        # (the item's own folder: a beside run leaves a deeper copy of this conversation in the shared one - its
        # restore turn's save - and a file beats the parked copy only when it is NOT deeper, so in a shared folder
        # the slot-6 turn would come back from disk and the RAM restore would never be observable)
        ram_sess = work / "sessions-ram"
        ram_sess.mkdir(exist_ok=True)
        ram_base = [str(ram_sess) if x == str(sess) else x for x in base]
        mark0 = log.stat().st_size if log.exists() else 0
        eng = Engine(str(a.exe), ram_base + ["--conversation-cache-mib", "auto"], env, log, a.load_timeout)
        r = Run(eng, log)
        r.admit(0, A, a.n)
        r.until_done({0})
        a_ans = list(r.out[0])
        answers["A_first"] = a_ans
        if wait_saved(r, len(A) + len(a_ans), a.save_timeout) is None:
            print(f"NOTE ram: A's turn never reached the session folder (see {log})", flush=True)
        mark = r.log_mark()
        r.admit(0, shorts[0], 4)   # A displaced: parked in RAM
        r.until_done({0})
        parked = PARKED_LINE.search(r.log_since(mark))
        budget = BUDGET_LINE.search(r.log_since(mark0))
        mark = r.log_mark()
        rb = r.admit(6 % a.parallel, nxt(A, a_ans), a.n)
        r.until_done({6 % a.parallel})
        lg = r.log_since(mark)
        m = RESTORED_LINE.search(lg)
        ms = float(m.group(2)) if m else float("inf")
        ok("ram", rb["src"] == "ram" and ms < a.ram_ms,
              f"ctx_source={rb['src']} reused={rb['reused']}; {m.group(0) if m else 'no restore line'}"
              f" (max {a.ram_ms:.0f} ms); {parked.group(0) if parked else 'no park line'};"
              f" {budget.group(0) if budget else 'no budget line'}", results)
        answers["A_next_ram"] = list(r.out[6 % a.parallel])
        eng.quit()
    if "alone" in items:
        if a_ans is None:
            # (no item ran before: seed A on its own engine, wait for the folder, then the fresh engine reads it back)
            eng = Engine(str(a.exe), base + ["--conversation-cache-mib", "0"], env, log, a.load_timeout)
            r = Run(eng, log)
            r.admit(0, A, a.n)
            r.until_done({0})
            a_ans = list(r.out[0])
            answers["A_first"] = a_ans
            if wait_saved(r, len(A) + len(a_ans), a.save_timeout) is None:
                print(f"NOTE alone: A's turn never reached the session folder (see {log})", flush=True)
            eng.quit()
        eng = Engine(str(a.exe), base + ["--conversation-cache-mib", "0"], env, log, a.load_timeout)
        r = Run(eng, log)
        ra = r.admit(0, nxt(A, a_ans), a.n)
        r.until_done({0})
        answers["A_next_disk_alone"] = list(r.out[0])
        ok("alone", ra["src"] == "disk", f"ctx_source={ra['src']} reused={ra['reused']}", results)
        eng.quit()
    if "many" in items:
        # F10: --many conversations seeded one at a time (every turn saved to --session-dir behind the engine's
        # back), their next turns run once on the live engine - the unbroken answers, the same slots and the same
        # batch shape the reload runs in - the engine restarted, and all of their next turns sent at once: their
        # files read together on the folder's reader pool.  Every conversation has its own prompt length
        # (ctx_prompt) and its own saved token count (sess_tokens), so each context line, restore and read is
        # attributed to its conversation.
        if a.parallel < a.many:
            raise SystemExit(f"many: --parallel {a.parallel} < --many {a.many}: each conversation needs its own slot")

        def rot(lst: list, k: int) -> list:
            k %= len(lst)
            return lst[k:] + lst[:k]

        starts = [u_long[:-2], u_code[:-2], u_prose[:-2]]
        # (one start per conversation, rotated by k: rot(starts, k) handed long_prompt the whole list of starts and
        # nested three lists into the ids - a BGEN line of "[248045,..."; each conversation's start must be a flat
        # list of tokens, and the rotation keeps every conversation's prompt diverging from the others' early)
        many_ids = [long_prompt(chat, rot(starts[k % len(starts)], k), rot(body, k * 1013), a.long - k * 997, head)
                    for k in range(a.many)]
        slot_of = {k: k % a.parallel for k in range(a.many)}
        log1 = work / "engine-many-save.log"
        print(f"many: seeding {a.many} conversations ...", flush=True)
        eng = Engine(str(a.exe), base + ["--conversation-cache-mib", "0"], env, log1, a.load_timeout)
        r = Run(eng, log1)
        ans: dict = {}
        for k in range(a.many):
            s = slot_of[k]
            r.admit(s, many_ids[k], a.n)
            r.until_done({s})
            ans[k] = list(r.out[s])
            if wait_saved(r, len(many_ids[k]) + len(ans[k]), a.save_timeout) is None:
                raise SystemExit(f"many: conversation {k}'s turn never reached the session folder (see {log1})")
        print(f"many: the unbroken next turns ({a.many} at once) ...", flush=True)
        ref: dict = {}
        for k in range(a.many):
            s = slot_of[k]
            r.done.discard(s)
            r.out[s] = []
            eng.send(f"BGEN {s} {a.n} " + ",".join(map(str, nxt(many_ids[k], ans[k]))))
        while not set(slot_of.values()) <= r.done:
            ln, f = r.line()
            if f and f[0] == "BADM" and len(f) > 2 and int(f[1]) in slot_of.values() and f[2] != "1":
                r.done.add(int(f[1]))   # (refused: the answer is what the slot wrote, the item fails on it below)
        for k in range(a.many):
            ref[k] = list(r.out[slot_of[k]])
            deep = len(nxt(many_ids[k], ans[k])) + len(ref[k])
            if wait_saved(r, deep, a.save_timeout) is None:
                raise SystemExit(f"many: conversation {k}'s next turn never reached the session folder (see {log1})")
        eng.quit()
        # the restart: every conversation comes back from the folder, nothing is held in RAM
        log2 = work / "engine-many-reload.log"
        eng = Engine(str(a.exe), base + ["--conversation-cache-mib", "0"], env, log2, a.load_timeout)
        r = Run(eng, log2)
        gpu = GpuIdle(a.gpu)
        gpu.start()
        n_info = len(eng.info)
        res: dict = {}
        for k in range(a.many):
            s = slot_of[k]
            r.done.discard(s)
            r.out[s] = []
            res[s] = {"k": k, "t0": time.time(), "src": None, "reused": None, "t_ctx": None,
                      "restore_ms": None, "read": None}
            eng.send(f"BGEN {s} {a.n} " + ",".join(map(str, nxt(many_ids[k], ans[k]))))
        t_first = min(v["t0"] for v in res.values())
        exp_prompt = {slot_of[k]: len(nxt(many_ids[k], ans[k])) for k in range(a.many)}
        exp_read = {slot_of[k]: len(nxt(many_ids[k], ans[k])) + len(ref[k]) for k in range(a.many)}
        ctx_disk = 0
        while not set(slot_of.values()) <= r.done:
            ln, f = r.line()
            for i in eng.info[n_info:]:
                m = CTX_LINE.search(i)
                if m:
                    if m.group(1) == "disk":
                        ctx_disk += 1
                    pr = int(m.group(3))
                    open_s = [s for s in res if res[s]["t_ctx"] is None]
                    hit = min(open_s, key=lambda s: abs(exp_prompt[s] - pr), default=None)
                    if hit is not None and abs(exp_prompt[hit] - pr) <= 64:   # (the conversations differ by >= 997)
                        res[hit]["src"], res[hit]["reused"], res[hit]["t_ctx"] = m.group(1), int(m.group(2)), time.time()
                    continue
                m = SESS_EVENT.search(i)
                if not m:
                    continue
                what, tk, ms, why = m.group(1), int(m.group(2)), int(m.group(4)), m.group(5)
                if what == "restored":
                    open_s = [s for s in res if res[s]["restore_ms"] is None]
                    hit = min(open_s, key=lambda s: abs(exp_prompt[s] - tk), default=None)
                    if hit is not None and abs(exp_prompt[hit] - tk) <= 64:
                        res[hit]["restore_ms"] = ms
                elif what == "read":
                    open_s = [s for s in res if res[s]["read"] is None]
                    hit = min(open_s, key=lambda s: abs(exp_read[s] - tk), default=None)
                    if hit is not None and abs(exp_read[hit] - tk) <= 300:
                        res[hit]["read"] = {"ms": ms, "why": why}
            n_info = len(eng.info)
            if f and f[0] == "BADM" and len(f) > 2 and int(f[1]) in res and f[2] != "1":
                r.done.add(int(f[1]))   # refused: it re-reads from 0, not a restore - the item fails on src below
        gpu.stop()
        t_ctxs = [v["t_ctx"] for v in res.values() if v["t_ctx"] is not None]
        span = (max(t_ctxs) - t_first) if t_ctxs else float("inf")
        t_win = max(t_ctxs) if t_ctxs else t_first
        # the folder's read events (the pool's pre-reads and the inline reads alike)
        reads = []
        for i in eng.info:
            m = SESS_EVENT.search(i)
            if m and m.group(1) == "read":
                reads.append({"tokens": int(m.group(2)), "ms": int(m.group(4)), "why": m.group(5)})
        read_secs = sum(rd["ms"] for rd in reads) / 1000.0
        pre = sum(1 for rd in reads if rd["why"] == "prefetch")
        ratio = span / read_secs if read_secs > 0 else float("inf")
        idle = gpu.idle_s(t_first, t_win)
        disk = sum(1 for v in res.values() if v["src"] == "disk")
        recalled = 0
        parts = []
        for v in sorted(res.values(), key=lambda v: v["k"]):
            s = slot_of[v["k"]]
            ts = r.bt.get(s)
            to_ctx = "?" if v["t_ctx"] is None else "%.1fs" % (v["t_ctx"] - v["t0"])
            ttft = "?" if not ts else "%.1fs" % (ts[0] - v["t0"])
            rd_s = "-" if v["read"] is None else "%.1fs %s" % (v["read"]["ms"] / 1000.0, v["read"]["why"])
            rs = "-" if v["restore_ms"] is None else "%.0f ms" % v["restore_ms"]
            d = first_diff(list(r.out.get(s, [])), ref[v["k"]])
            recalled += d < 0
            parts.append("M%d slot %d: src=%s reused=%s to-ctx=%s ttft=%s read=%s restore=%s recall=%s"
                         % (v["k"], s, v["src"], v["reused"], to_ctx, ttft, rd_s, rs,
                            "identical" if d < 0 else f"differs at token {d}"))
        ok("many", disk == a.many and ratio < a.many_ratio and recalled == a.many,
              "%d/%d resumed from disk (ctx_source=disk lines: %d); the %d sent at once: first send to last context"
              " line %.1f s over %.1f s of reads (ratio %.2f, passes under %.2f; serialized reads give ~1.00); %d of"
              " %d read(s) on the pool; cards all under 10 %% for %s; %d/%d answers identical to the unbroken run's;"
              " %s"
              % (disk, a.many, ctx_disk, a.many, span, read_secs, ratio, a.many_ratio, pre, len(reads),
                 "n/a" if idle is None else "%.0f of %.0f s" % (idle, t_win - t_first), recalled, a.many,
                 "; ".join(parts)), results)
        for k in range(a.many):
            answers["M%d_next_disk_many" % k] = list(r.out.get(slot_of[k], []))
            answers["M%d_next_unbroken" % k] = list(ref[k])
        eng.quit()
    for k in ("A_next_disk_beside", "A_next_ram"):
        if k in answers and "A_next_disk_alone" in answers:
            d = first_diff(answers[k], answers["A_next_disk_alone"])
            print(f"{'SAME' if d < 0 else 'DIFF'} {k} vs A_next_disk_alone: "
                  + ("identical" if d < 0 else f"first difference at token {d} (batch shape: other slots decoding)"))
    (work / "answers.json").write_text(json.dumps(answers))
    print(f"answers: {work / 'answers.json'}; engine log: {log}")
    return 0 if results and all(results) else 1


if __name__ == "__main__":
    sys.exit(main())