#!/usr/bin/env python3
"""tools/card_tests/room_refusal.py - a long request on a PC short of RAM, beside idle conversations (the P40 box, 32 GB).

    SAGUARO_TEST_EXE=<new saguaro-qfn> ./tools/card_tests/room_refusal.py CONFIG --port 8093 --base-exe <old saguaro-qfn>
    --arms new|base|base,new (default base,new)    --gpu 1 (the config's only card)    --dry-run

A test copy of the config (cardrun.py: own port, log and sessions under --out).  Stop the box's own model first.  RAM is
locked to --leave-mib available right after the first answer, while its save is unwritten; the holder lets go of
everything under 2.5 GiB available, and that ends the arm.  An arm ends within 10 minutes (--work-s).

  1  a 100K conversation, left idle; the RAM is held
  2  a new 53K request: the idle one has to give way
  3  a new 96K request beside a running answer, which may not stand still for --max-gap seconds (in 2 the idle
     conversation and the request take both slots: no answer can run there)
  4  the first conversation comes back with 60K more (160K)
  5  the 96K one comes back beside a running answer, the 160K one's save still unwritten; then the 160K one is read back from disk alone

Each answer must name the code its own conversation holds, and a conversation that comes back must reuse its tokens.
new: no request is refused in 2 and 3.  In 4 and 5 a refusal passes only when it says how much RAM was missing, and the
request must then work with the RAM released.  base: must refuse, or the set-up does not show the fault."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cardrun                     # noqa: E402
import host_grow_edge as H         # noqa: E402

WORK_S = 900                       # then the server's stop: up to 60 s more
REFUSED = "refused this conversation's memory"
WAITS = re.compile(r"the slots waiting for each read: (.*)")   # the engine's start line: no answer runs beside a read
NUMBERS = re.compile(r"at least ([\d,]+) MiB more is needed, ([\d,]+) MiB are available and ([\d,]+) MiB")
WORDS = ("harbor valve ledger copper window signal orchard bridge paper engine river lantern market shelf cable "
         "garden printer station winter bottle meadow circuit anchor violin tunnel pepper ladder mirror").split()


def notes(seed: str, n: int) -> str:
    rnd = random.Random(seed)
    return "\n".join(f"{i}. {rnd.randint(1, 28)} March: the {rnd.choice(WORDS)} {rnd.choice(WORDS)} by the {rnd.choice(WORDS)} "
                     f"was checked by crew {rnd.randint(2, 97)}, reading {rnd.randint(100, 9999)}." for i in range(n))


def code(seed: str) -> str:
    return f"{random.Random('code ' + seed).randint(100000, 999999)}"


def text(seed: str, n: int) -> str:
    return (f"The code of file {seed} is {code(seed)}.\n{notes(seed, n)}\n\nWhat is the code of file {seed}? "
            "Answer with the number only.")


def user(port: int, seed: str, tokens: int) -> dict:
    """A user message of about `tokens` tokens by the server's own count."""
    n = max(1, tokens // 28)
    for _ in range(4):
        got = cardrun.tokenize_count(port, [{"role": "user", "content": text(seed, n)}])[0]
        if abs(got - tokens) <= tokens // 200:
            break
        n = max(1, n * tokens // got)
    return {"role": "user", "content": text(seed, n)}


class Refused(RuntimeError):
    pass


class Arm:
    def __init__(self, run: H.Run, a, base: bool):
        self.run, self.a, self.base, self.bad, self.refused = run, a, base, [], []

    def ask(self, name: str, messages: list, want: str, cached_min: int = 0) -> dict:
        mark, t0 = self.run.mark(), time.monotonic()
        try:
            r = cardrun.ask(self.a.port, {"model": "m", "messages": messages, "max_tokens": 1500, "temperature": 0,
                                          "reasoning_effort": "low"}, WORK_S)
        except cardrun.AnswerError as e:
            log = self.run.since(mark)
            if REFUSED not in log and REFUSED not in str(e):
                raise
            m = NUMBERS.search(log)
            print(f"  {name}: REFUSED after {time.monotonic() - t0:.0f} s; {m.group(0) if m else 'no numbers'}", flush=True)
            self.refused.append((name, bool(m)))
            raise Refused(name) from None
        msg = r["choices"][0]["message"]
        said = msg.get("content") or ""
        use = r.get("usage") or {}
        cached = (use.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        print(f"  {name}: {use.get('prompt_tokens')} tokens, {cached} cached, {time.monotonic() - t0:.0f} s, answer "
              f"{said.strip()[:40]!r}, {H.available_mib()} MiB available", flush=True)
        if want not in said:
            self.bad.append(f"{name}: the answer does not hold {want}")
        if cached < cached_min:
            self.bad.append(f"{name}: {cached} tokens reused, at least {cached_min} expected")
        return {"role": "assistant", "content": said}

    def beside(self, name: str, messages: list, want: str, cached_min: int = 0) -> dict:
        """A request while a short conversation answers in the other slot."""
        ans = H.Answer(self.a.port, [{"role": "user", "content": "Write a long story about a lighthouse keeper, several "
                                                                 "thousand words."}], 6000)
        ans.start()
        ans.wait_tokens(20, 120)
        t0 = time.monotonic()
        try:
            return self.ask(name, messages, want, cached_min)
        finally:
            end = time.monotonic() if ans.is_alive() else max(ans.at[-1], t0)
            gap, n = ans.longest_gap(t0, end), sum(x > t0 for x in ans.at)
            error = ans.error              # (before leave: the closed socket is an error too)
            ans.leave()
            print(f"  the running answer: {n} tokens meanwhile, longest pause {gap:.1f} s", flush=True)
            if error and REFUSED in error:
                self.refused.append(("the running answer", bool(NUMBERS.search(error))))
            elif error:
                self.bad.append(f"{name}: the running answer ended with {error[:200]}")
            elif gap > self.a.max_gap:
                why = WAITS.search(self.run.since((0, 0)))
                self.bad.append(f"{name}: the running answer stood still for {gap:.1f} s"
                                + (f" (this engine's answers wait for each read: {why.group(1)})" if why else ""))

    def last_resort(self, ram: H.RamHold, name: str, messages: list, want: str, cached_min: int,
                    how=None) -> dict:
        """A request that may truly not fit: refused with the numbers, it must work once the RAM is back."""
        try:
            return (how or self.ask)(name, messages, want, cached_min)
        except Refused:
            if self.base:
                raise
            ram.release()
            return self.ask(name + ", RAM released", messages, want, cached_min)

    def steps(self) -> None:
        p = self.a.port
        first, second, third = user(p, "A", 100000), user(p, "B", 53000), user(p, "C", 96000)
        more = user(p, "D", 60000)
        said_a = self.ask("100K", [first], code("A"))
        with H.RamHold(self.a.leave_mib) as ram:
            holder = ram.proc
            try:
                for step in (lambda: self.ask("53K, idle neighbour", [second], code("B")),
                             lambda: self.beside("96K beside a running answer", [third], code("C"))):
                    try:
                        step()
                    except Refused:
                        if not self.base:
                            self.bad.append("refused although an idle conversation could give way")
                long = [first, said_a, more]
                said_d = self.last_resort(ram, "160K, the first comes back", long, code("D"), 95000)
                back = [third, {"role": "assistant", "content": code("C")}, {"role": "user", "content": "Repeat it."}]
                self.last_resort(ram, "96K comes back", back, code("C"), 90000, self.beside)
                self.last_resort(ram, "160K from disk", long + [said_d, {"role": "user", "content":
                                 "And the code of file A? Answer with the number only."}], code("A"), 150000)
            finally:
                if holder.poll() is not None and ram.proc is not None:
                    self.bad.append("the RAM helper let go: under 2.5 GiB available")

    def verdict(self) -> list:
        log = self.run.since((0, 0))
        bad = [f"the log says '{w}'" for w in H.BAD if w in log]
        if self.base:
            for x in self.bad:
                print(f"  the old engine too (not counted): {x}", flush=True)
            return bad if self.refused else bad + ["the old engine refused nothing: this set-up does not show the fault"]
        bad += self.bad
        bad += [f"{n}: refused without the numbers" for n, numbers in self.refused if not numbers]
        return bad


def one_arm(a, name: str, exe: str) -> list:
    def out_of_time(*_):
        raise RuntimeError(f"not done after {WORK_S} s")
    signal.signal(signal.SIGALRM, out_of_time)
    signal.alarm(WORK_S)
    arm = None
    try:
        with H.Run(a, exe, {}, name) as run:
            arm = Arm(run, a, name == "base")
            stopped = []
            try:
                arm.steps()
            except Refused as e:
                stopped = [f"{e}: refused, and it had to work"]
            except (RuntimeError, OSError) as e:
                stopped = [str(e)]
            signal.alarm(0)
            # (the old engine's refusals are the finding; what it did not get to is not)
            return arm.verdict() + ([] if arm.base and arm.refused else stopped)
    except (RuntimeError, OSError) as e:
        return [str(e)]
    finally:
        signal.alarm(0)


def engines_up() -> list:
    out = []
    for f in Path("/proc").glob("[0-9]*/comm"):
        try:
            if f.read_text().startswith("saguaro-"):
                out.append(f.parent.name)
        except OSError:
            pass
    return out


def plan(a, arms: list, slots: int = 2) -> list:
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    args = [str(x) for x in cfg.get("args") or []]
    value = {k: args[args.index(k) + 1] for k in ("--max-context", "--parallel") if k in args[:-1]}
    bad = []
    if cardrun.family_of(cfg) != "qfn":
        bad.append("not a QFN config")
    if a.port < 8091 or a.port == int(cfg.get("port") or 0):
        bad.append(f"port {a.port}: use a free one from 8091")
    if cardrun.port_pids(a.port):
        bad.append(f"port {a.port} is in use")
    up = engines_up()
    if up:
        bad.append(f"a Saguaro server or engine is running (pid {', '.join(up)}): stop it first")
    if cfg.get("gpu") != [a.gpu]:
        bad.append(f"the config's cards are {cfg.get('gpu')}, not [{a.gpu}]")
    if int(cfg.get("parallel") or value.get("--parallel") or 1) != slots:
        bad.append(f"the config does not run {slots} slots")
    if int(value.get("--max-context") or cfg.get("ctx") or 0) < 170000:
        bad.append("--max-context is under 170000")
    if a.leave_mib is not None and a.leave_mib < 3200:
        bad.append("--leave-mib is under 3200: too near the 2.5 GiB floor")
    for arm, exe in (("new", os.environ.get("SAGUARO_TEST_EXE")), ("base", a.base_exe)):
        if arm in arms and not (exe and Path(exe).exists()):
            bad.append(f"no engine for {arm}: " + ("set SAGUARO_TEST_EXE" if arm == "new" else "--base-exe is missing"))
    try:
        tc = cardrun.test_config(cfg, Path(a.out), a.port)
        print(f"port {a.port}, folder {Path(a.out).resolve()}\nargs {' '.join(map(str, tc['args']))}")
    except ValueError as e:
        bad.append(str(e))
    held = f"RAM held to {a.leave_mib} MiB available" if a.leave_mib is not None else "no RAM held"
    print(f"arms {', '.join(arms)}; {held} (now {H.available_mib()} MiB)", flush=True)
    return bad


def main(argv: list) -> int:
    global WORK_S
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", default="scratch/room-refusal")
    ap.add_argument("--base-exe")
    ap.add_argument("--arms", default="base,new")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--leave-mib", type=int, default=3700)
    ap.add_argument("--max-gap", type=float, default=3.0)
    ap.add_argument("--work-s", type=int, default=WORK_S, help="the longest an arm may take")
    ap.add_argument("--dry-run", action="store_true", help="check the set-up and say the plan; start nothing")
    a = ap.parse_args(argv[1:])
    WORK_S = a.work_s
    arms = [x for x in a.arms.split(",") if x]
    if not arms or set(arms) - {"base", "new"}:
        ap.error("--arms takes base,new")
    bad = plan(a, arms)
    if bad or a.dry_run:
        return cardrun.verdict(not bad, "; ".join(bad) or "dry run: the set-up is good, nothing was started")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))    # (the with blocks stop the server and free the RAM)
    exes = {"new": os.environ.get("SAGUARO_TEST_EXE"), "base": a.base_exe}
    failed = []
    for name in arms:
        print(f"--- {name}", flush=True)
        t0 = time.monotonic()
        faults = one_arm(a, name, exes[name])
        failed += [name] if faults else []
        print(f"--- {name}: {'FAIL: ' + '; '.join(faults) if faults else 'PASS'} ({time.monotonic() - t0:.0f} s)", flush=True)
    return cardrun.verdict(not failed, f"{len(arms) - len(failed)} of {len(arms)} arms")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
