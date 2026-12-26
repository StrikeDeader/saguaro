#!/usr/bin/env python3
"""tools/card_tests/read_turns_stream.py - a long read beside a running answer while shorter prompts keep coming
(SAGUARO_READ_TURNS; the P40 box: an engine whose answers wait for each read).

    SAGUARO_TEST_EXE=<saguaro-qfn> ./tools/card_tests/read_turns_stream.py CONFIG --port 8097 [--gpu 1] [--dry-run]

A test copy of the config with 4 slots (cardrun.py: own port, log and sessions under --out).  Stop the box's own model
first.  About 5 minutes after the engine's start (--work-s at most).

  - an answer is being written all the time
  - a 56K prompt is read
  - for --stream-s seconds prompts of 6K, 12K and 18K tokens come, each as soon as the one before begins to answer
  - one more 18K prompt is cancelled while the answers have their turn (its client goes away)

Fails when the long read stands still for --max-still seconds (60), a running answer for --max-gap (8), an answer does not
name its own code, or the cancel did not land in a turn (3 tries)."""
from __future__ import annotations

import argparse
import http.client
import json
import signal
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cardrun                     # noqa: E402
import host_grow_edge as H         # noqa: E402
import room_refusal as R           # noqa: E402

SLOTS, LONG, SIZES, GONE = 4, 56000, (6000, 12000, 18000), 18500
TURNS_ON = "a long read and the answers take turns"
CUT_IN_TURN, CUT = "its paused read was cancelled", "its read was stopped"


class Still:
    """The longest a figure that only grows did not grow."""
    def __init__(self, now: float):
        self.t, self.best, self.worst = now, 0, 0.0

    def note(self, now: float, value: int) -> None:
        self.worst = max(self.worst, now - self.t)
        if value > self.best:
            self.best, self.t = value, now


def read_of(metrics: dict, tokens: int) -> int | None:
    """How far the read of the prompt of about `tokens` tokens is (None: no such prompt is being read)."""
    for c in (metrics.get("live") or {}).get("chats") or []:
        if c.get("state") == "reading" and abs((c.get("prompt_tokens") or 0) - tokens) <= tokens // 50:
            return max(c.get("prompt_read") or 0, c.get("read_done") or 0)
    return None


class Writer(threading.Thread):
    """An answer is being written all the time: when one ends, the next begins."""
    def __init__(self, port: int):
        super().__init__(daemon=True)
        self.port, self.stop, self.all = port, threading.Event(), []

    def run(self):
        while not self.stop.is_set():
            ans = H.Answer(self.port, [{"role": "user", "content": f"Write long story {len(self.all) + 1} about a lighthouse "
                                                                   "keeper, several thousand words."}], 12000)
            self.all.append(ans)
            ans.start()
            while ans.is_alive() and not self.stop.is_set():
                time.sleep(0.05)
            if ans.error or not ans.at:
                return
        self.all[-1].leave()

    def last(self) -> float:
        return max((a.at[-1] for a in self.all[-2:] if a.at), default=0.0)

    def tokens(self) -> int:
        return sum(len(a.at) for a in self.all)

    def longest_gap(self, until: float) -> float:
        return max((a.longest_gap(a.at[0], until if a is self.all[-1] else a.at[-1]) for a in self.all if a.at), default=0.0)


class Test:
    def __init__(self, run: H.Run, a):
        self.run, self.a, self.bad, self.asked = run, a, [], []
        self.still, self.gap, self.cut_in_turn, self.long_error = 0.0, 0.0, False, None

    def metrics(self) -> dict:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.a.port}/metrics", timeout=30) as r:
            return json.loads(r.read())

    def start(self, seed: str, message: dict) -> H.Answer:
        ans = H.Answer(self.a.port, [message], 1500)
        ans.body["reasoning_effort"] = "low"
        self.asked.append((seed, ans))
        ans.start()
        return ans

    def cancel_in_turn(self, message: dict, writer: Writer) -> None:
        """The client of a prompt being read goes away just as the running answer writes again after a pause."""
        mark = self.run.mark()
        c = http.client.HTTPConnection("127.0.0.1", self.a.port, timeout=300)
        c.request("POST", "/v1/chat/completions", json.dumps({"model": "m", "messages": [message], "max_tokens": 50,
                                                              "stream": True}), {"Content-Type": "application/json"})
        try:
            end, before = time.monotonic() + 40, writer.last()
            while time.monotonic() < end:
                now = writer.last()
                if now - before > 1.0 and read_of(self.metrics(), GONE):
                    break
                before = now
                time.sleep(0.02)
        finally:
            c.sock.close() if c.sock else None
            c.close()
        self.run.wait_log(f"{CUT_IN_TURN}|{CUT}", mark, 20)
        log = self.run.since(mark)
        self.cut_in_turn = CUT_IN_TURN in log
        print(f"  a prompt was cancelled: {'in a turn' if self.cut_in_turn else 'in its own chunk' if CUT in log else 'not seen in the log'}",
              flush=True)

    def stream(self, prompts: list, gone: list, writer: Writer, long: H.Answer) -> None:
        end, n = time.monotonic() + self.a.stream_s, 0
        for seed, message in prompts:
            if time.monotonic() > end or long.at or not long.is_alive():
                break
            ans, t0 = self.start(seed, message), time.monotonic()
            ans.wait_tokens(1, 200)
            n += 1
            print(f"  prompt {seed}: first token after {ans.at[0] - t0:.0f} s", flush=True)
            if gone and not self.cut_in_turn:
                self.cancel_in_turn(gone.pop(0), writer)
        print(f"  {n} shorter prompts", flush=True)

    def steps(self) -> None:
        p = self.a.port
        long_message = R.user(p, "L", LONG)
        prompts = [(f"S{i}", R.user(p, f"S{i}", SIZES[i % 3])) for i in range(12)]
        gone = [R.user(p, f"G{i}", GONE) for i in range(3)]
        writer = Writer(p)
        writer.start()
        t0 = time.monotonic()
        while writer.tokens() < 20:
            if time.monotonic() - t0 > 120:
                raise RuntimeError("no running answer within 120 s")
            time.sleep(0.1)
        long, t0 = self.start("L", long_message), time.monotonic()
        still, problems = Still(t0), []

        def streaming():
            try:
                self.stream(prompts, gone, writer, long)
            except (RuntimeError, OSError) as e:
                problems.append(f"the shorter prompts: {e}")
        feeder = threading.Thread(target=streaming, daemon=True)
        feeder.start()
        try:
            while long.is_alive() and not long.at:
                got = read_of(self.metrics(), LONG)
                still.note(time.monotonic(), got or 0)
                if still.worst > self.a.max_still:
                    raise RuntimeError(f"the long read stood still for {still.worst:.0f} s at {still.best} tokens")
                time.sleep(0.5)
        finally:
            self.still = still.worst
            self.gap = writer.longest_gap(time.monotonic())
            print(f"  the long read: {time.monotonic() - t0:.0f} s, it stood still for {self.still:.1f} s at most; the running "
                  f"answer: {writer.tokens()} tokens, longest pause {self.gap:.1f} s", flush=True)
            self.bad += [f"the running answer ended with {a.error[:200]}" for a in writer.all if a.error]
            writer.stop.set()
        feeder.join(60)
        self.bad += problems
        for _, ans in self.asked:
            ans.join(60)

    def verdict(self) -> list:
        log = self.run.since((0, 0))
        bad = [f"the log says '{w}'" for w in H.BAD if w in log] + self.bad
        if TURNS_ON not in log:
            bad.append("this engine's reads take no turns: the set-up tests nothing")
        if self.still > self.a.max_still:
            bad.append(f"the long read stood still for {self.still:.0f} s")
        if self.gap > self.a.max_gap:
            bad.append(f"the running answer stood still for {self.gap:.1f} s")
        if not self.cut_in_turn:
            bad.append("no cancel landed in a turn")
        for seed, ans in self.asked:
            if ans.error or R.code(seed) not in "".join(ans.text):
                bad.append(f"prompt {seed}: {ans.error or 'the answer does not hold its code'}")
        return bad


def one_run(a, exe: str) -> list:
    def out_of_time(*_):
        raise RuntimeError(f"not done after {a.work_s} s")
    signal.signal(signal.SIGALRM, out_of_time)
    try:
        with H.Run(a, exe, {}, "stream") as run:
            test, stopped = Test(run, a), []
            signal.alarm(a.work_s)
            try:
                test.steps()
            except (RuntimeError, OSError) as e:
                stopped = [str(e)]
            signal.alarm(0)
            return stopped or test.verdict()
    except (RuntimeError, OSError) as e:
        return [str(e)]
    finally:
        signal.alarm(0)


def four_slots(cfg: dict) -> dict:
    cfg = json.loads(json.dumps(cfg))
    cfg.pop("api_key", None)
    cfg["parallel"] = SLOTS
    if "--parallel" in (cfg.get("args") or []):
        cfg["args"] = cardrun.set_flag(cfg["args"], "--parallel", str(SLOTS))
    return cfg


def main(argv: list) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", default="scratch/read-turns-stream")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--stream-s", type=float, default=120)
    ap.add_argument("--max-still", type=float, default=60)
    ap.add_argument("--max-gap", type=float, default=8)
    ap.add_argument("--work-s", type=int, default=330, help="the longest it may take after the engine's start")
    ap.add_argument("--dry-run", action="store_true", help="check the set-up and say the plan; start nothing")
    a = ap.parse_args(argv[1:])
    a.leave_mib = a.base_exe = None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = four_slots(json.loads(Path(a.config).read_text(encoding="utf-8")))
    a.config = str(out / "four-slots.json")
    Path(a.config).write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    bad = R.plan(a, ["new"], SLOTS)
    if bad or a.dry_run:
        return cardrun.verdict(not bad, "; ".join(bad) or "dry run: the set-up is good, nothing was started")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))    # (the with block stops the server)
    faults = one_run(a, None)
    return cardrun.verdict(not faults, "; ".join(faults) or "the long read went on, every answer is right")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
