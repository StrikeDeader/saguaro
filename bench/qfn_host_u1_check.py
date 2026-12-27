#!/usr/bin/env python3
"""bench/qfn_host_u1_check.py - unit 1 of QFN on the model host: is saguaro-qfn after the load's move the engine it was?
The old build (5b06db11f4) against the new one, on one card (--batch 1) and on a pair (a layer split, --batch 2).

    python3 bench/qfn_host_u1_check.py --old DIR/saguaro-qfn --new DIR/saguaro-qfn --config MODEL.json
            [--host DIR/saguaro-model] [--one 0] [--pair 0,1] [--only one|pair] [--minutes 10] [--work DIR]

Free the cards first; the script checks that they are and holds them (tools/card_hold.py) while it runs.  It never talks
to a server: each engine is its own child on a pipe, so no port is opened.  Session folders, logs and a copy of the
expert profile are in --work.  Each set of cards has --minutes; at the end of them it stops and says so.

Steps, each set (starts in the order old, new, new, old):
  cli       --version, --help, --plan: the same exit code and the same text (every set); --graph-only too,
            first set only (it loads, so the pair set's --layer-split auto config is not loaded twice for it)
  load      the load's log without times, rates, addresses and paths: the same lines in the same order, first and second
            start.  A number that differs fails, unless the old build's own two starts differ there too
  greedy    a short and a 32K prompt: the same token ids
  restart   save, QUIT, start, the 32K conversation's next turn: read back from disk, the same token ids
  quit      every QUIT: exit code 0, no crash trace in the log
  speed     decode of one chat (and of two on the pair), the median over both starts: new within 1 % of old.  LOOK when
            the old build's own two starts are further apart than that
  host      (--host) saguaro-model with SAGUARO_QFN_HOST=1: its log line, and the short prompt's token ids

Exit 0: all PASS.  1: a FAIL.  2: no FAIL, but a LOOK (the test could not decide).
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tools" / "qwen4")]

BAND = 0.01
CONTEXT, HOST_CONTEXT = 65536, 8192
LONG = 32768
CRASH = re.compile(r"crash trace|segmentation fault|SIG(SEGV|ABRT|BUS)|terminate called|AddressSanitizer|core dumped", re.I)

# ---------------------------------------------------------------------------------------------- comparing text
_NUM = r"\d+(?:\.\d+)?"
VOLATILE = [
    (re.compile(r"\x1b\[[0-9;]*m"), ""),
    (re.compile(r"\b0x[0-9a-fA-F]+\b"), "<addr>"),
    (re.compile(r"\b\d{4}-\d\d-\d\d[T ]\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:?\d\d)?"), "<when>"),
    (re.compile(r"\b\d\d:\d\d:\d\d(?:\.\d+)?\b"), "<when>"),
    (re.compile(r"\bpid[ =:]*\d+", re.I), "<pid>"),
    (re.compile(rf"{_NUM} ?(?:[KMGT]i?B|tok|tokens|GFLOPS)/s\b"), "<rate>"),
    (re.compile(rf"{_NUM} ?(?:ms|us|ns|µs|s|sec|seconds|min)\b"), "<time>"),
    (re.compile(rf"\b(\w*_(?:ms|us|s|mbs|gbs))=-?{_NUM}"), r"\1=<time>"),
]
NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")


def clean(text: str, paths: dict[str, str]) -> list[str]:
    """The lines without what two runs of one build may differ in."""
    for a in sorted(paths, key=len, reverse=True):
        text = text.replace(a, paths[a])
    out = []
    for line in text.splitlines():
        for pat, to in VOLATILE:
            line = pat.sub(to, line)
        if line.strip():
            out.append(line.rstrip())
    return out


def shape(line: str) -> str:
    return NUMBER.sub("#", line)


def compare_logs(old: list[str], new: list[str], old_again: list[str] | None = None) -> tuple[str, list[str]]:
    """PASS / LOOK / FAIL and the lines to read.  `old_again`: the old build's other start, for the numbers that are
    not the same twice (free memory)."""
    so, sn = [shape(x) for x in old], [shape(x) for x in new]
    if so != sn:
        co, cn = Counter(so), Counter(sn)
        if co == cn:
            d = [x for x in difflib.unified_diff(so, sn, "old", "new", lineterm="", n=0)][:20]
            return "LOOK", ["the same lines in another order (a parallel load writes them as they come):", *d]
        return "FAIL", [f"- {x}" for x in (co - cn).elements()][:20] + [f"+ {x}" for x in (cn - co).elements()][:20]
    loose: set[tuple[str, int]] = set()          # (shape, which number) the old build does not repeat
    if old_again is not None:
        seen: dict[str, list[list[str]]] = {}
        for x in [*old, *old_again]:
            seen.setdefault(shape(x), []).append(NUMBER.findall(x))
        for s, rows in seen.items():
            for i, col in enumerate(zip(*rows)):
                if len(set(col)) > 1:
                    loose.add((s, i))
    bad = []
    for a, b in zip(old, new):
        if a != b and any(x != y and (shape(a), i) not in loose
                          for i, (x, y) in enumerate(zip(NUMBER.findall(a), NUMBER.findall(b)))):
            bad += [f"- {a}", f"+ {b}"]
    return ("FAIL", bad[:40]) if bad else ("PASS", [])


def compare_ids(old: list[int], new: list[int]) -> tuple[str, str]:
    if not old:
        return "FAIL", "the old build answered nothing"
    if old == new:
        return "PASS", f"{len(old)} token ids equal"
    n = next((i for i, (a, b) in enumerate(zip(old, new)) if a != b), min(len(old), len(new)))
    return "FAIL", f"differ from token {n} on (old {len(old)}, new {len(new)})"


def compare_speed(old: list[list[float]], new: list[list[float]]) -> tuple[str, str]:
    """old / new: tok/s, one list a start."""
    if not all(old) or not all(new) or not old or not new:
        return "LOOK", "too few tokens to time"
    o, n = (statistics.median(x for run in a for x in run) for a in (old, new))
    own = [statistics.median(r) for r in old]
    spread = (max(own) - min(own)) / o
    text = f"old {o:.2f}, new {n:.2f} tok/s ({(n / o - 1) * 100:+.2f} %; the old build's two starts {spread * 100:.2f} % apart)"
    if n >= o * (1 - BAND):
        return ("PASS" if n <= o * (1 + BAND) else "LOOK"), text
    return ("LOOK" if spread > BAND else "FAIL"), text


# ---------------------------------------------------------------------------------------------- the engine's config
DROP = {"--session-dir", "--expert-profile", "--expert-profile-save", "--max-context", "--batch", "--slots", "--layer-split",
        "--settings-file", "--batch-mtp"}          # with a value
DROP_FLAGS = {"--vision", "--serve"}


def test_config(cfg: dict, cards: list[int], profile: Path, sessions: Path) -> dict:
    """The model's own config, on these cards, with this test's folders.  Only what the engine reads."""
    args, i = [], 0
    src = [str(a) for a in cfg["args"]]
    while i < len(src):
        if src[i] in DROP:
            i += 2
            continue
        if src[i] not in DROP_FLAGS:
            args.append(src[i])
        i += 1
    args += ["--expert-profile", str(profile), "--session-dir", str(sessions), "--max-context", str(CONTEXT),
             "--batch", "2" if len(cards) > 1 else "1"]
    if len(cards) > 1:
        args += ["--layer-split", "auto"]
    keep = {k: cfg[k] for k in ("arch", "cwd", "env", "lib_dirs", "tokenizer", "model_name") if k in cfg}
    return {**keep, "args": args, "gpu": cards, "parallel": 2 if len(cards) > 1 else 1}


def child_env(cfg: dict, extra: dict | None = None) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("SAGUARO_") or k == "SAGUARO_HOLD_TOKEN"}
    env.update({str(k): str(v) for k, v in (cfg.get("env") or {}).items()})
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, cfg["gpu"]))
    dirs = [d for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    if dirs:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(dirs + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
    env.update(extra or {})
    return env


def cards_busy(cards: list[int]) -> str:
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=30, check=True).stdout
    used = dict(tuple(map(int, x.split(","))) for x in out.strip().splitlines())
    return ", ".join(f"GPU {c}: {used.get(c, 'missing')} MiB" for c in cards if used.get(c, 1 << 30) > 600)


# ---------------------------------------------------------------------------------------------- one engine on its pipe
class OutOfTime(Exception):
    pass


CHILDREN: list[subprocess.Popen] = []


def stop_child(p: subprocess.Popen) -> None:
    # (every child is started in its own session, so the signal goes to the whole group - a helper the
    #  engine started dies with it, not orphaned on the card when this script is stopped)
    for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 30)):
        if p.poll() is not None:
            break
        try:
            if os.getpgid(p.pid) == p.pid:
                os.killpg(p.pid, sig)
            elif sig == signal.SIGTERM:
                p.terminate()
            else:
                p.kill()
        except (ProcessLookupError, PermissionError, OSError):
            pass
        try:
            p.wait(wait)
        except subprocess.TimeoutExpired:
            pass
    if p in CHILDREN:
        CHILDREN.remove(p)


def _proto_int(f: list[str], idx: int, line: str) -> int:
    """An engine line's field as an int, or a clean FAIL instead of a traceback."""
    try:
        return int(f[idx])
    except (IndexError, ValueError):
        raise RuntimeError(f"the engine spoke out of protocol: {line!r}") from None


def _proto_text(f: list[str], idx: int, line: str) -> str:
    try:
        return f[idx]
    except IndexError:
        raise RuntimeError(f"the engine spoke out of protocol: {line!r}") from None


class Engine:
    def __init__(self, exe: str, cfg: dict, cfg_path: Path, log: Path, end: float):
        import queue
        import threading
        self.end, self.log_path, self.info = end, log, []
        self.log = open(log, "wb")
        self.p = subprocess.Popen([exe, "--serve", *cfg["args"], "--settings-file", str(cfg_path)], cwd=cfg.get("cwd"),
                                  env=child_env(cfg), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                  text=True, bufsize=1, start_new_session=True)
        CHILDREN.append(self.p)
        self.q: queue.Queue = queue.Queue()

        def pump():
            for line in self.p.stdout:
                self.q.put((time.monotonic(), line.rstrip("\n")))
            self.q.put((time.monotonic(), None))
        threading.Thread(target=pump, daemon=True).start()
        while not self.line()[1].startswith("READY"):
            pass
        self.load_bytes = log.stat().st_size

    def line(self) -> tuple[float, str]:
        import queue
        while True:
            left = self.end - time.monotonic()
            if left <= 0:
                raise OutOfTime()
            try:
                t, line = self.q.get(timeout=left)
            except queue.Empty:
                raise OutOfTime() from None
            if line is None:
                raise RuntimeError(f"the engine ended (code {self.p.wait()}), see {self.log_path}")
            if line.startswith("ERR"):
                raise RuntimeError(f"the engine: {line}")
            if line.startswith("INFO "):
                self.info.append(line)
                continue
            return t, line

    def chats(self, prompts: list[list[int]], n: int) -> tuple[list[list[int]], list[float]]:
        """Each prompt in its slot; the ids, and tok/s of each over the time when all of them decode."""
        ids: list[list[int]] = [[] for _ in prompts]
        at: list[list[float]] = [[] for _ in prompts]
        done: set[int] = set()

        def take(want) -> None:
            while not want():
                t, line = self.line()
                f = line.split() or [""]
                if f[0] == "T":                          # an admission's first token, before its BADM
                    ids[self.reading].append(_proto_int(f, 1, line))
                elif f[0] == "BT":
                    ids[_proto_int(f, 1, line)].append(_proto_int(f, 2, line))
                    at[_proto_int(f, 1, line)].append(t)
                    self.admitted = max(self.admitted, _proto_int(f, 1, line))    # (a read into the slot itself says no BADM)
                elif f[0] == "BDONE":
                    done.add(_proto_int(f, 1, line))
                elif f[0] == "BADM":
                    self.admitted = _proto_int(f, 1, line)
                    if _proto_text(f, 2, line) != "1":
                        done.add(_proto_int(f, 1, line))
                elif f[0] == "BRE" or (f[0] in ("BQ", "BRA") and _proto_text(f, 2, line) == "0"):
                    raise RuntimeError(f"the engine refused a request: {line}")
        for b, p in enumerate(prompts):
            self.reading, self.admitted = b, -1
            self.p.stdin.write(f"BGEN {b} {n} {','.join(map(str, p))}\n")
            self.p.stdin.flush()
            take(lambda b=b: self.admitted == b or b in done)
        take(lambda: len(done) == len(prompts))
        rates = []
        if all(at):
            a, z = max(x[0] for x in at), min(x[-1] for x in at)
            for x in at:
                k = [t for t in x if a <= t <= z]
                if len(k) >= 48 and k[-1] > k[0]:
                    rates.append((len(k) - 1) / (k[-1] - k[0]))
        return ids, rates if len(rates) == len(prompts) else []

    def load_log(self) -> str:
        return self.log_path.read_bytes()[:self.load_bytes].decode(errors="replace")

    def quit(self) -> tuple[str, str]:
        self.p.stdin.write("QUIT\n")
        self.p.stdin.flush()
        try:
            rc = self.p.wait(max(1.0, self.end - time.monotonic()))
        except subprocess.TimeoutExpired:
            raise OutOfTime() from None
        CHILDREN.remove(self.p)
        self.log.close()
        m = CRASH.search(self.log_path.read_text(errors="replace")[self.load_bytes:])
        good = rc == 0 and m is None
        return "PASS" if good else "FAIL", f"exit code {rc}" + (f", the log says {m.group(0)!r}" if m else ", no crash trace")


def disk_reuse(info: list[str]) -> int:
    """The tokens the last request took from the session folder (0: none, or from elsewhere)."""
    for line in reversed(info):
        m = re.search(r"ctx_source=(\S+) ctx_reused=(\d+)", line)
        if m:
            return int(m.group(2)) if m.group(1) == "disk" else 0
    return 0


# ---------------------------------------------------------------------------------------------- the prompts
def prompts(model: Path) -> dict:
    import restore_check as rc
    chat = rc.Chat(model)
    doc, prose, code, head = rc.turn_prompts(chat)
    return {"short": prose + head, "code": code + head,
            "long": rc.long_prompt(chat, doc[:-2], doc[3:-2], LONG, head),
            "next": lambda first, answer: first[:-len(head)] + [chat.im_start, chat.assistant, chat.nl] +
            [t for t in answer if t not in chat.eos] + [chat.im_end, chat.nl] + code + head}


# ---------------------------------------------------------------------------------------------- the steps
class Report:
    def __init__(self):
        self.rows: list[tuple[str, str, str]] = []

    def add(self, name: str, verdict: str, text: str, lines=()):
        self.rows.append((verdict, name, text))
        print(f"{verdict:4} {name}: {text}", flush=True)
        for x in lines:
            print(f"       {x}", flush=True)

    def code(self) -> int:
        v = {r[0] for r in self.rows}
        return 1 if "FAIL" in v or not v else 2 if "LOOK" in v else 0


def paths_of(exe: str, *folders: Path) -> dict[str, str]:
    p = Path(exe)
    return {str(p): "<exe>", str(p.parent): "<build>", **{str(f): f"<folder{i}>" for i, f in enumerate(folders)}}


def step_cli(rep: Report, exes: dict, cfgs: dict, work: Path, end: float, graph_only: bool = True) -> None:
    for name in (("--version", "--help", "--plan", "--graph-only") if graph_only else ("--version", "--help", "--plan")):
        got = {}
        for arm, exe in exes.items():
            cfg, path = cfgs[arm]
            args = {"--plan": ["--plan", "--settings-file", str(path), "--json"],
                    "--graph-only": [*cfg["args"], "--tokens", "9707,11,1879", "--graph-only"]}.get(name, [name])
            left = end - time.monotonic()
            if left <= 0:
                raise OutOfTime()
            p = subprocess.Popen([exe, *args], cwd=cfg.get("cwd"), env=child_env(cfg), stdin=subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace",
                                 start_new_session=True)
            CHILDREN.append(p)
            try:
                out, err = p.communicate(timeout=left)
            except subprocess.TimeoutExpired:
                raise OutOfTime() from None
            CHILDREN.remove(p)
            (work / f"cli{name}-{arm}.txt").write_text(out + "\n---- stderr\n" + err)
            got[arm] = (p.returncode, clean(out + "\n" + err, paths_of(exe, path, work / arm)))
        (rc_o, o), (rc_n, n) = got["old"], got["new"]
        if name == "--version":                           # the commit and the build stamp differ by design
            o, n = ([re.sub(r"\b[0-9a-f]{7,64}\b", "<commit>", x) for x in v] for v in (o, n))
        verdict, lines = compare_logs(o, n)
        if rc_o != rc_n:
            verdict = "FAIL"
        rep.add(f"{work.name} cli {name}", verdict, f"exit code {rc_o} / {rc_n}, {len(o)} lines", lines)


def step_host(rep: Report, exe: str, cfg: dict, cfg_path: Path, model: Path, prompt: list[int], want: list[int], work: Path,
              end: float) -> None:
    from serve import wire
    from serve.engine_client import EngineClient, _read_frame
    env = child_env(cfg, {"SAGUARO_QFN_HOST": "1", "SAGUARO_QFN_HOST_CONFIG": str(cfg_path)})
    log = work / "host.log"
    with open(log, "wb") as err:
        p = subprocess.Popen([exe, "--serve", "--pack", str(model), "--devices", "0", "--parallel", "1", "--max-context",
                              str(HOST_CONTEXT), "--draft", "0"], env=env, cwd=cfg.get("cwd"), stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=err, start_new_session=True)
        CHILDREN.append(p)
        import threading
        watch = threading.Timer(max(1.0, end - time.monotonic()), p.kill)   # (the frame reader has no timeout)
        watch.start()
        ids: list[int] = []
        try:
            c = EngineClient(proc=p, mode="frame")
            c.handshake()
            c.send_message("bgen", {"max_new": len(want), "tokens": prompt})
            why = ""
            while not why:
                name, f = wire.decode_frame(_read_frame(p.stdout))
                if name in ("batch_token", "token"):
                    ids += f["tokens"]
                elif name in ("bdone", "err", "fatal", "bre"):
                    why = f"{name} {f.get('finish') or f.get('msg') or f.get('reason') or ''}"
            c.send_message("quit")
            rc = p.wait(max(1.0, end - time.monotonic()))
            CHILDREN.remove(p)
        except (EOFError, OSError, wire.WireError, subprocess.TimeoutExpired) as e:
            rep.add("host greedy", "FAIL", f"the host ended: {e or type(e).__name__}, see {log}")
            return
        finally:
            watch.cancel()
    text = log.read_text(errors="replace")
    on = next((x for x in text.splitlines() if "SAGUARO_QFN_HOST=1: QFN on the model host" in x), "")
    rep.add("host switch line", "PASS" if on else "FAIL", on or f"not in {log}")
    n = min(len(ids), len(want))                          # (the two paths may count the end token differently)
    verdict, words = compare_ids(want[:n] if n >= len(want) - 1 else want, ids[:n] if n >= len(want) - 1 else ids)
    rep.add("host greedy", verdict if rc == 0 else "FAIL", f"{words}; {why}; exit code {rc}")


def run_set(rep: Report, name: str, cards: list[int], a, cfg0: dict, model: Path, text: dict, first: bool) -> None:
    end = time.monotonic() + a.minutes * 60
    exes = {"old": a.old, "new": a.new}
    work = a.work / name
    cfgs = {}
    for arm in exes:
        d = work / arm
        (d / "sessions").mkdir(parents=True)
        src = [str(x) for x in cfg0["args"]]
        shutil.copy(src[src.index("--expert-profile") + 1], d / "expert-profile.bin")
        cfg = test_config(cfg0, cards, d / "expert-profile.bin", d / "sessions")
        (d / "model.json").write_text(json.dumps(cfg, indent=1))
        cfgs[arm] = (cfg, d / "model.json")
    step_cli(rep, exes, cfgs, work, end, graph_only=first)
    ids: dict = {arm: {} for arm in exes}
    logs: dict = {arm: [] for arm in exes}
    speed: dict = {arm: {1: [], 2: []} for arm in exes}
    for arm, start in (("old", 0), ("new", 0), ("new", 1), ("old", 1)):
        print(f"     ... {name}: {arm} build, start {start + 1}, {(end - time.monotonic()) / 60:.1f} min left", flush=True)
        e = Engine(exes[arm], *cfgs[arm], work / arm / f"engine-{start + 1}.log", end)
        logs[arm].append(clean(e.load_log(), paths_of(exes[arm], cfgs[arm][1], work / arm)))
        if start == 0:
            ids[arm]["short"] = e.chats([text["short"]], 128)[0][0]
            ids[arm]["long"] = e.chats([text["long"]], 64)[0][0]
        else:
            ids[arm]["next"] = e.chats([text["next"](text["long"], ids[arm]["long"])], 64)[0][0]
            ids[arm]["disk"] = disk_reuse(e.info)
        e.chats([text["code"]], 32)                       # (the first windows after a read are not timed)
        speed[arm][1].append([r for _ in range(3) for r in e.chats([text["short"]], 256)[1]])
        if len(cards) > 1:
            speed[arm][2].append([sum(r) for _ in range(2) if (r := e.chats([text["short"], text["code"]], 256)[1])])
        rep.add(f"{name} quit, {arm} build, start {start + 1}", *e.quit())
    for s in (0, 1):
        verdict, lines = compare_logs(logs["old"][s], logs["new"][s], logs["old"][1 - s])
        rep.add(f"{name} load log, start {s + 1}", verdict, f"{len(logs['old'][s])} / {len(logs['new'][s])} lines", lines)
    rep.add(f"{name} greedy, short", *compare_ids(ids["old"]["short"], ids["new"]["short"]))
    rep.add(f"{name} greedy, 32K", *compare_ids(ids["old"]["long"], ids["new"]["long"]))
    verdict, words = compare_ids(ids["old"]["next"], ids["new"]["next"])
    o, n = ids["old"]["disk"], ids["new"]["disk"]
    if n <= 0 or o != n:
        verdict = "FAIL"
    rep.add(f"{name} save, restart, go on", verdict, f"{words}; from disk {o} / {n} tokens")
    rep.add(f"{name} speed, one chat", *compare_speed(speed["old"][1], speed["new"][1]))
    if len(cards) > 1:
        rep.add(f"{name} speed, two chats", *compare_speed(speed["old"][2], speed["new"][2]))
    if first and a.host:
        step_host(rep, a.host, *cfgs["new"], model, text["short"], ids["old"]["short"], work, end)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", required=True, help="saguaro-qfn of 5b06db11f4")
    ap.add_argument("--new", required=True, help="saguaro-qfn of this branch, built with the same options")
    ap.add_argument("--host", default="", help="saguaro-model of this branch (cmake -DSAGUARO_QFN=ON -DSAGUARO_QFN_HOST=ON)")
    ap.add_argument("--config", type=Path, required=True, help="the model's config as it is served")
    ap.add_argument("--one", type=int, default=0)
    ap.add_argument("--pair", default="0,1")
    ap.add_argument("--only", choices=("one", "pair"))
    ap.add_argument("--minutes", type=float, default=10.0, help="the most one set of cards may take")
    ap.add_argument("--work", type=Path, default=None, help="a new folder on the NVMe (default: beside the new build)")
    a = ap.parse_args(argv)
    for k in ("old", "new", "host"):
        v = getattr(a, k)
        if v:
            if not os.access(v, os.X_OK):
                ap.error(f"--{k} {v}: not a program")
            setattr(a, k, str(Path(v).resolve()))
    a.work = (a.work or Path(a.new).parent / time.strftime("qfn-host-u1-%Y%m%d-%H%M%S")).resolve()
    if a.work.exists() and any(a.work.iterdir()):
        ap.error(f"--work {a.work}: not empty")
    cfg = json.loads(a.config.read_text())
    src = [str(x) for x in cfg["args"]]
    model = Path(src[src.index("--native") + 1])
    sets = [s for s in (("one", [a.one]), ("pair", [int(x) for x in a.pair.split(",")])) if a.only in (None, s[0])]
    cards = sorted({c for _, cs in sets for c in cs})

    import card_hold
    rep = Report()
    hold = card_hold.ProcessHold("qfn_host_u1_check", "QFN on the model host, unit 1: old build against new", cards=cards,
                                 timeout_s=a.minutes * 60 * len(sets))
    try:
        hold.take()
        if busy := cards_busy(cards):
            print(f"the cards are in use: {busy}; free them first", file=sys.stderr)
            return 1
        a.work.mkdir(parents=True, exist_ok=True)
        text = prompts(model)
        for i, (name, cs) in enumerate(sets):
            try:
                run_set(rep, name, cs, a, cfg, model, text, i == 0)
            except OutOfTime:
                rep.add(name, "FAIL", f"not finished in {a.minutes:g} minutes; the steps not listed did not run")
            except RuntimeError as e:
                rep.add(name, "FAIL", f"{e}; the steps not listed did not run")
            finally:
                for p in list(CHILDREN):
                    stop_child(p)
    finally:
        for p in list(CHILDREN):
            stop_child(p)
        hold.release()
    count = Counter(r[0] for r in rep.rows)
    print(f"\n{count['PASS']} PASS, {count['FAIL']} FAIL, {count['LOOK']} LOOK; logs in {a.work}")
    for verdict, name, words in rep.rows:
        if verdict != "PASS":
            print(f"  {verdict} {name}: {words}")
    return rep.code()


if __name__ == "__main__":
    sys.exit(main())
