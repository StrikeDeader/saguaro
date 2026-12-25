#!/usr/bin/env python3
"""tools/card_tests/host_grow_edge.py - an answer that reaches a host K/V page edge while RAM is short (P40 box, 31 GB).

    ./tools/card_tests/host_grow_edge.py CONFIG --port 8093 [--parts A,B1,B2,C,D,E,G] [--dry-run]
    SAGUARO_TEST_EXE=<build>/qfn/saguaro-qfn    the engine under test (cardrun.py)
    --base-exe <rc2's saguaro-qfn>              needed by F and G, the two parts that run the old engine too

A test copy of the config (cardrun.py: own port, log, sessions and state folder under --out; the live install is only
read).  Once the answer decodes, a helper process locks RAM until MemAvailable is just under the engine's 4 GiB reserve,
so the grow at the edge is refused.  The helper dies with this script, and the kernel frees its memory with it.

  A   the answer goes on past the edge - the RAM came back: the idle conversation's is one right way out, and the
      held turn captures, the untaken pre-reads or the PLE row cache giving it counts as much (named in the output)
  B1  alone, RAM back after 90 s: held (past the 60 s watchdog), then goes on
  B2  alone, RAM never back: after 120 s this answer ends with the figures, the engine answers the next request
  C   two answers, one at the edge: the other keeps streaming
  D   the client leaves during the wait: the slot ends at once, the next request runs
  E   A at the next edge (98304), and at 65536 with SAGUARO_KV_HOST_PREFIX=1
  F   control on --base-exe: "host copy is not backed" ends the engine (the bug)
  G   no pressure: the same greedy prompt on both engines, text and tok/s

Every part checks: no engine end, no watchdog, one BWAIT line a wait, the refusal pair at most every 10 s, and the
expert cache not drained by the hold (B1, B2).  Stop the box's own model first; it needs the cards and the RAM."""
from __future__ import annotations

import argparse
import ctypes
import json
import mmap
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cardrun                     # noqa: E402

EDGE, NEXT_EDGE = 65536, 98304      # the host copy grows in steps of 32768 cells
BEFORE = 4104                      # an admission backs a whole step past its prompt, so the answer must write this many
ANSWER = 6000
RESERVE_MIB = 4096
HOLD_MIB = RESERVE_MIB - 400       # MemAvailable while the RAM is held
FLOOR_MIB = 2560                   # the helper lets go of everything under this
PARTS = ("A", "B1", "B2", "C", "D", "E", "F", "G")
BAD = ("host copy is not backed", "watchdog", "no progress for", "Aborted", "the engine had stopped")
PAIR_RE = re.compile(r"the host copy may not grow")
# The ways the engine gives the growing conversation's K/V its RAM back (the plan's part-E item: the idle
# conversation's RAM is only ONE right way out).  Each a (name the output carries, the engine's give-way log
# phrase(s)): the idle conversation parks / gives its pinned RAM, the held turn captures, the untaken pre-reads
# let go, the PLE row cache gives (generate.cpp's KV-streaming grow path and the serve loop's idle_host_ram).
RAM_GAVE_WAYS = (
    ("the idle conversation", ("gives its pinned RAM back", "parks its")),
    ("the held turn", ("held turn captures",)),
    ("the pre-reads", ("pre-reads",)),
    ("the PLE rows", ("PLE row cache gives",)),
)


# ---- the RAM helper: a child of its own, so every way this script ends frees the memory ------------------------------
def available_mib() -> int:
    for ln in Path("/proc/meminfo").read_text().splitlines():
        if ln.startswith("MemAvailable:"):
            return int(ln.split()[1]) // 1024
    raise RuntimeError("no MemAvailable in /proc/meminfo")


def _raise_oom_adj() -> None:
    """(rc2c-nits-141 B3) Make this process the OOM killer's first target.  The RAM helper is the sacrificial
    holder - it locks RAM to push the engine into host growth - so if the box runs out anyway, the helper is
    the one to lose, not the engine.  A process may always raise its own oom_score_adj (lowering it needs
    CAP_SYS_RESOURCE) and 1000 is the maximum; best effort, a missing or unwritable file leaves the default."""
    try:
        Path("/proc/self/oom_score_adj").write_text("1000")
    except OSError:
        pass


def hold_main(target_mib: int, parent: int, limit_mib: int) -> int:
    """Lock RAM in 64 MiB steps until MemAvailable is `target_mib` (or `limit_mib` is locked), say so, and wait."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl(1, signal.SIGKILL, 0, 0, 0)           # PR_SET_PDEATHSIG: gone with the script, however it ends
    if os.getppid() != parent:
        return 1
    _raise_oom_adj()                                 # (rc2c-nits-141 B3) be the one the OOM killer takes, not the engine
    step, held, locked = 64 << 20, [], True
    while available_mib() > target_mib and len(held) * 64 < limit_mib:
        m = mmap.mmap(-1, step, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        at = ctypes.addressof(ctypes.c_char.from_buffer(m))
        if libc.mlock(ctypes.c_void_p(at), ctypes.c_size_t(step)) != 0:
            locked = False                           # (ulimit -l: written pages hold it too, unless they are swapped)
            for i in range(0, step, 4096):
                m[i] = 1
        held.append(m)
    print(f"HELD {len(held) * 64} {available_mib()} {'locked' if locked else 'written, not locked (ulimit -l)'}", flush=True)
    while available_mib() > FLOOR_MIB:
        time.sleep(0.2)
    print("FLOOR", flush=True)                       # (something else needs it: the box comes first)
    return 1


class RamHold:
    def __init__(self, target_mib: int = HOLD_MIB, limit_mib: int = 1 << 20):
        self.target, self.limit, self.proc = target_mib, limit_mib, None

    def __enter__(self):
        self.proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--hold", str(self.target),
                                      str(os.getpid()), str(self.limit)], stdout=subprocess.PIPE, text=True)
        said = self.proc.stdout.readline().strip()
        if not said.startswith("HELD"):
            self.release()
            raise RuntimeError(f"the RAM helper did not hold: {said or 'it ended'}")
        _, held, left, how = said.split(" ", 3)
        print(f"  RAM held: {held} MiB {how}, {left} MiB available", flush=True)
        return self

    def release(self):
        if self.proc is not None:
            self.proc.kill()
            self.proc.wait()
            self.proc = None
            print(f"  RAM released: {available_mib()} MiB available", flush=True)

    def __exit__(self, *_exc):
        self.release()


# ---- one streamed answer --------------------------------------------------------------------------------------------
class Answer(threading.Thread):
    def __init__(self, port: int, messages: list, max_tokens: int):
        super().__init__(daemon=True)
        self.body = {"model": "m", "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True}
        self.port, self.at, self.text, self.finish, self.error = port, [], [], None, None
        self.reply = None

    def run(self):
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                                         data=json.dumps(self.body).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=3600) as r:
                self.reply = r
                for raw in r:
                    ln = raw.decode("utf-8", "replace").strip()
                    if not ln.startswith("data:") or ln == "data: [DONE]":
                        continue
                    d = json.loads(ln[5:])
                    if d.get("error"):
                        self.error = str(d["error"])
                    ch = (d.get("choices") or [{}])[0]
                    self.finish = ch.get("finish_reason") or self.finish
                    delta = ch.get("delta") or {}
                    t = delta.get("content") or delta.get("reasoning_content") or ""
                    if t:
                        self.at.append(time.monotonic())
                        self.text.append(t)
        except Exception as e:                       # noqa: BLE001 - the part's checks say it
            self.error = self.error or f"{type(e).__name__}: {e}"

    def leave(self):
        """The client goes away: its socket closes under the stream."""
        import socket
        try:
            self.reply.fp.raw._sock.shutdown(socket.SHUT_RDWR)
        except (AttributeError, OSError):
            pass

    def wait_tokens(self, n: int, timeout: float) -> None:
        end = time.monotonic() + timeout
        while len(self.at) < n:
            if not self.is_alive() or time.monotonic() > end:
                raise RuntimeError(f"no {n} tokens of the answer (it has {len(self.at)}; {self.error})")
            time.sleep(0.05)

    def longest_gap(self, since: float, until: float) -> float:
        t = [since] + [x for x in self.at if since < x < until] + [until]
        return max(b - a for a, b in zip(t, t[1:]))

    def rate(self) -> float:
        return (len(self.at) - 1) / (self.at[-1] - self.at[0]) if len(self.at) > 1 else 0.0


def conversation(port: int, tokens: int, seed: str) -> list:
    """Messages of `tokens` tokens to within 8, by the server's own count."""
    def msgs(words: int) -> list:
        body = " ".join(f"{seed}{i % 977}" for i in range(words))
        return [{"role": "user", "content": f"Notes {seed}: {body}\n\nWrite a very long, detailed story about a lighthouse "
                                            "keeper. Do not stop before several thousand words."}]
    words = tokens // 4
    for _ in range(12):
        n = cardrun.tokenize_count(port, msgs(words))[0]
        if abs(tokens - n) <= 8:
            break
        words = max(1, words + int((tokens - n) * words / n) or words + (1 if n < tokens else -1))
    return msgs(words)


# ---- what every part checks ------------------------------------------------------------------------------------------
def common_faults(log: str, hold_s: float) -> list:
    out = [f"the log says '{w}'" for w in BAD if w in log]
    pairs = len(PAIR_RE.findall(log))
    if pairs > 2 + hold_s / 10:
        out.append(f"the refusal line was said {pairs} times in {hold_s:.0f} s")
    return out


class Run:
    def __init__(self, a, exe: str | None, env: dict, name: str):
        # (rc2c-nits-141 B1) SAGUARO_TEST_EXE is process-wide: save the old value so __exit__ puts it back and
        # a base run (part F / g-base) never leaks its exe into the next part
        self._saved_exe = os.environ.get("SAGUARO_TEST_EXE")
        self.a, self.out = a, Path(a.out).resolve() / name
        if exe:
            os.environ["SAGUARO_TEST_EXE"] = exe
        cfg_path, cfg, self.exe = cardrun.write_test_config(Path(a.config), self.out, a.port)
        if env:
            cfg["env"] = {**(cfg.get("env") or {}), **env}
            cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        self.srv = cardrun.CardServer(cfg_path, a.port, self.out)
        self.samples = open(self.out / "samples.csv", "w", encoding="utf-8")
        self.stop_sampling = threading.Event()

    def __enter__(self):
        print(f"engine: {self.exe}\nfolder: {self.out}", flush=True)
        try:
            self.srv.start()
            self.srv.wait_ready()
        except BaseException:
            self.srv.stop()
            raise
        threading.Thread(target=self._sample, daemon=True).start()
        return self

    def _sample(self):
        self.samples.write("time,available_mib,engine_cpu_s\n")
        while not self.stop_sampling.wait(1.0):
            cpu = 0
            for pid in cardrun.port_pids(self.a.port):
                for p in [pid] + [int(x) for x in _children(pid)]:
                    try:
                        f = Path(f"/proc/{p}/stat").read_text().rsplit(")", 1)[1].split()
                        cpu += int(f[11]) + int(f[12])
                    except (OSError, IndexError, ValueError):
                        pass
            self.samples.write(f"{time.time():.1f},{available_mib()},{cpu / os.sysconf('SC_CLK_TCK'):.1f}\n")
            self.samples.flush()

    def __exit__(self, *_exc):
        self.stop_sampling.set()
        try:
            self.srv.stop()
        finally:
            # (rc2c-nits-141 B1) put the old SAGUARO_TEST_EXE back, even if the stop raised: the env is
            # process-wide, so the base run's exe must not be what the next part reads
            if self._saved_exe is None:
                os.environ.pop("SAGUARO_TEST_EXE", None)
            else:
                os.environ["SAGUARO_TEST_EXE"] = self._saved_exe

    def mark(self) -> tuple:
        return cardrun.log_mark(self.srv.engine_log), cardrun.log_mark(self.srv.serve_log)

    def since(self, mark: tuple) -> str:
        return cardrun.read_log(self.srv.engine_log, mark[0]) + "\n" + cardrun.read_log(self.srv.serve_log, mark[1])

    def expert_mib(self) -> int | None:
        """The expert caches' VRAM as /metrics says it (None: not said)."""
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.a.port}/metrics", timeout=30) as r:
                cards = json.loads(r.read()).get("gpu_map") or []
        except (OSError, ValueError):
            return None
        got = [int((c.get("parts") or {}).get("pool") or 0) for c in cards]
        return sum(got) >> 20 if any(got) else None

    def next_request_works(self) -> list:
        try:
            r = cardrun.ask(self.a.port, {"model": "m", "messages": [{"role": "user", "content": "Say hello."}],
                                          "max_tokens": 32, "temperature": 0}, timeout=600)
            return [] if r.get("choices") else ["the next request got no answer"]
        except Exception as e:                       # noqa: BLE001
            return [f"the next request failed: {e}"]

    def wait_log(self, pattern: str, mark: tuple, timeout: float) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if re.search(pattern, self.since(mark)):
                return True
            time.sleep(0.5)
        return False


def _children(pid: int) -> list:
    try:
        return Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
    except OSError:
        return []


WAITS = r"slot \d+ waits at \d+ tokens"


def at_the_edge(run: Run, edge: int, seed: str) -> Answer:
    ans = Answer(run.a.port, conversation(run.a.port, edge - BEFORE, seed), ANSWER)
    ans.start()
    ans.wait_tokens(1, 3600)
    return ans


def ram_gave(log: str) -> list:
    """The names of the ways the engine's log says gave the growing conversation's K/V its RAM back - the idle
    conversation's is only one right way out: the held turn captures, the untaken pre-reads and the PLE row cache
    give it too (the plan's part-E item).  Empty when the log names none: nothing gave."""
    return [name for name, phrases in RAM_GAVE_WAYS if any(p in log for p in phrases)]


def part_a(run: Run, edge: int = EDGE) -> list:
    idle = Answer(run.a.port, conversation(run.a.port, 100000, "idle"), 16)
    idle.start()
    idle.join(3600)
    mark = run.mark()
    ans = at_the_edge(run, edge, "edge")
    with RamHold():
        ans.join(900)
    log = run.since(mark)
    bad = common_faults(log, 900)
    # (the plan's part-E item: the idle conversation's RAM is only one right way out - name what gave, and only
    #  fail when nothing gave and the grow was refused with no way back)
    gave = ram_gave(log)
    if not gave:
        bad.append("no RAM was given back to the growing conversation (was the grow refused at all? see engine.log)")
    else:
        print(f"  RAM gave: {', '.join(gave)}", flush=True)
    backed = [int(x) for x in re.findall(r"the host copy backs (\d+) cells", log)]
    if ans.is_alive() or ans.error or max(backed, default=0) <= edge:
        bad.append(f"the answer did not go on past the edge: {len(ans.at)} pieces, finish {ans.finish}, {ans.error}")
    return bad


def part_b(run: Run, back_after: float | None) -> list:
    mark = run.mark()
    ans = at_the_edge(run, EDGE, "alone")
    with RamHold() as ram:
        if not run.wait_log(WAITS, mark, 600):
            return ["the slot never waited: the edge was not hit under pressure"]
        before, t0 = len(ans.at), time.monotonic()
        experts = run.expert_mib()
        time.sleep(back_after if back_after is not None else 90)
        after = run.expert_mib()
        if back_after is not None:
            ram.release()
        ans.join(900 if back_after is not None else 150)
    waited, log = time.monotonic() - t0, run.since(mark)
    bad = common_faults(log, waited)
    if len(re.findall(r"slot \d+ waits: memory\b", cardrun.read_log(run.srv.engine_log, mark[0]))) != 1:
        bad.append("the wait (BWAIT) was not said exactly once")
    if experts is None or after is None:
        print("  look: /metrics does not say the experts' VRAM; compare engine.log by hand", flush=True)
    elif after < experts:
        bad.append(f"the hold drained the expert cache: {experts} -> {after} MiB")
    if back_after is not None:
        if ans.is_alive() or ans.error or len(ans.at) < before + 200:
            bad.append(f"the answer did not resume: {len(ans.at)} tokens, {before} before the wait, {ans.error}")
    else:
        text = "".join(ans.text)
        if ans.is_alive() or ans.error or ans.finish != "length":
            bad.append(f"no clean end: finish {ans.finish}, error {ans.error}, still running {ans.is_alive()}")
        if "no memory for it to grow for" not in text or len(ans.at) < before:
            bad.append("the text so far and the note with the figures did not both arrive")
        if not 110 <= waited <= 200:
            bad.append(f"it ended after {waited:.0f} s, not ~120 s")
    return bad + run.next_request_works()


def part_c(run: Run) -> list:
    other = Answer(run.a.port, conversation(run.a.port, 4000, "other"), 16000)
    mark = run.mark()
    ans = at_the_edge(run, EDGE, "edge")
    other.start()
    other.wait_tokens(5, 600)
    with RamHold() as ram:
        if not run.wait_log(WAITS, mark, 600):
            return ["the slot never waited: the edge was not hit under pressure"]
        t0 = time.monotonic()
        time.sleep(45)
        gap, held = other.longest_gap(t0, time.monotonic()), other.is_alive()
        ram.release()
    ans.join(900)
    other.leave()
    bad = common_faults(run.since(mark), 45)
    if not held:
        bad.append("the other answer ended before the 45 s were over: nothing measured")
    elif gap > 5:
        bad.append(f"the other answer stood still for {gap:.1f} s while the first waited")
    if ans.is_alive() or ans.error:
        bad.append(f"the held answer did not finish: {ans.error}")
    return bad


def part_d(run: Run) -> list:
    mark = run.mark()
    ans = at_the_edge(run, EDGE, "stop")
    with RamHold():
        if not run.wait_log(WAITS, mark, 600):
            return ["the slot never waited: the edge was not hit under pressure"]
        time.sleep(5)
        t0 = time.monotonic()
        ans.leave()
        ended = run.wait_log(r"cancel", mark, 30)
        print(f"  the stop took {time.monotonic() - t0:.1f} s", flush=True)
        bad = common_faults(run.since(mark), 30) + run.next_request_works()
    return bad if ended else bad + ["the stopped slot did not end within 30 s"]


def part_f(run: Run) -> list:
    mark = run.mark()
    ans = at_the_edge(run, EDGE, "alone")
    with RamHold():
        ans.join(300)
    hit = "host copy is not backed" in run.since(mark)
    return [] if hit else ["the old engine did not end with 'host copy is not backed': this set-up does not hit the bug"]


def _g_verdict(got: list) -> list:
    """Part G's verdict on what the two engines answered: the candidate's texts must match the base's prompt
    for prompt, and it must not decode slower (within 3%).  Split out of part_g so the judgement is testable
    without a card.  (rc2c-nits-141 B2) a text difference is a FAIL, not just a printed note: part G exists to
    catch the candidate changing behaviour, so agreeing speed alone is not a pass."""
    n = len(got) // 2
    bad = []
    for (_, i, t0, r0), (_, _, t1, r1) in zip(got[:n], got[n:]):
        same = next((k for k, (x, y) in enumerate(zip(t0, t1)) if x != y), min(len(t0), len(t1)))
        print(f"  prompt {i}: {r0:.2f} -> {r1:.2f} tok/s; the texts agree for {same} of {len(t0)} characters", flush=True)
        if t0 != t1:
            bad.append(f"prompt {i}: the two engines' texts differ (agree for {same} of {len(t0)} characters)")
    old, new = sum(g[3] for g in got[:n]) / n, sum(g[3] for g in got[n:]) / n
    if new < 0.97 * old:
        bad.append(f"decode is slower: {old:.2f} -> {new:.2f} tok/s")
    return bad


def part_g(runs: list) -> list:
    got = []
    for exe, name in runs:
        with Run(ARGS, exe, {}, name) as run:
            for i in range(3):
                ans = Answer(ARGS.port, conversation(ARGS.port, 20000 + i, f"same{i}"), 600)
                ans.start()
                ans.join(1800)
                if ans.error:
                    return [f"{name}: {ans.error}"]
                got.append((name, i, "".join(ans.text), ans.rate()))
    return _g_verdict(got)


def plan(a, parts: list) -> list:
    """What would run; the same refusals a real run makes first."""
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    bad = []
    # (rc2c-nits-141 B1) without SAGUARO_TEST_EXE every part would run the install's engine, not the candidate
    # this test is for, so refuse rather than silently measure the wrong build
    if not os.environ.get("SAGUARO_TEST_EXE"):
        bad.append("SAGUARO_TEST_EXE is not set: the test would run the install's engine, not the candidate "
                   "(SAGUARO_TEST_EXE=<build>/qfn/saguaro-qfn)")
    if cardrun.family_of(cfg) != "qfn":
        bad.append("not a QFN config")
    if a.port == int(cfg.get("port") or 0):
        bad.append(f"port {a.port} is the config's own")
    args = [str(x) for x in cfg.get("args") or []]
    ctx = int(args[args.index("--max-context") + 1]) if "--max-context" in args else 0
    if ctx and ctx < NEXT_EDGE + 4096:
        bad.append(f"--max-context {ctx} is below the edges")
    if {"F", "G"} & set(parts) and not a.base_exe:
        bad.append("F and G need --base-exe")
    try:
        tc = cardrun.test_config(cfg, Path(a.out), a.port, exe=cardrun.test_exe(cfg))
        print(f"engine {tc['exe']}\nport {a.port}, folder {Path(a.out).resolve()}\nargs {' '.join(map(str, tc['args']))}")
    except ValueError as e:
        bad.append(str(e))
    print(f"parts {', '.join(parts)}; RAM held to {HOLD_MIB} MiB available (now {available_mib()} MiB)")
    return bad


ARGS = None


def main(argv: list) -> int:
    global ARGS
    if argv[1:2] == ["--hold"]:
        return hold_main(int(argv[2]), int(argv[3]), int(argv[4]))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", default="scratch/host-grow-edge")
    ap.add_argument("--parts", default="A,B1,B2,C,D,E")
    ap.add_argument("--base-exe")
    ap.add_argument("--dry-run", action="store_true", help="check the set-up and say the plan; start nothing")
    a = ARGS = ap.parse_args(argv[1:])
    parts = [p for p in a.parts.split(",") if p]
    if [p for p in parts if p not in PARTS]:
        ap.error(f"--parts takes {','.join(PARTS)}")
    bad = plan(a, parts)
    if bad or a.dry_run:
        return cardrun.verdict(not bad, "; ".join(bad) or "dry run: the set-up is good, nothing was started")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))    # (the with blocks stop the server and free the RAM)
    new = os.environ.get("SAGUARO_TEST_EXE")
    results = {}
    todo = [(p, n, e, f) for p, n, e, f in (
        ("A", "a", {}, part_a), ("B1", "b1", {}, lambda r: part_b(r, 90.0)), ("B2", "b2", {}, lambda r: part_b(r, None)),
        ("C", "c", {}, part_c), ("D", "d", {}, part_d), ("E", "e-next", {}, lambda r: part_a(r, NEXT_EDGE)),
        ("E", "e-prefix", {"SAGUARO_KV_HOST_PREFIX": "1"}, part_a), ("F", "f", {}, part_f)) if p in parts]
    for p, name, env, fn in todo:
        print(f"--- {p} ({name})", flush=True)
        try:
            with Run(a, a.base_exe if p == "F" else new, env, name) as run:
                faults = fn(run)
        except (RuntimeError, OSError) as e:
            faults = [str(e)]
        results[name] = faults
        print(f"--- {p} ({name}): {'PASS' if not faults else 'FAIL: ' + '; '.join(faults)}", flush=True)
    if "G" in parts:
        results["g"] = part_g([(a.base_exe, "g-base"), (new, "g-new")])
        print(f"--- G: {'PASS' if not results['g'] else 'FAIL: ' + '; '.join(results['g'])}", flush=True)
    failed = [n for n, f in results.items() if f]
    return cardrun.verdict(not failed, f"{len(results) - len(failed)} of {len(results)} parts"
                           + (f"; failed: {', '.join(failed)}" if failed else ""))


if __name__ == "__main__":
    sys.exit(main(sys.argv))
