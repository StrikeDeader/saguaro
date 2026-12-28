#!/usr/bin/env python3
"""tools/ram_growth.py - does the QFN engine's unexplained host RAM keep growing?  The release gate's ram-growth
step, and the judge its soak step uses (PLAN-ram-growth-gate).

1.4.0-rc2 passed every gate, then the engine's own RAM grew ~20 MB an answer overnight: every gate run was short and
nothing read the engine's ledger line, printed at each batch answer's end:

    saguaro batch: host RAM ledger: T GiB anonymous: the K/V copies A, ..., other N GiB; ... ; VmSwap S GiB (in the total)

T is RssAnon + VmSwap (an engine before 1.4.0's final prints RssAnon alone, which hides swapped pages: the report says
so), "other" is T minus every holder the engine names.  Two rules, over one engine start's lines:

  level   the median of any LEVEL_WINDOW lines in a row after warm-up is over LIMIT_GIB above the first such median
          after warm-up (a median: one capture in flight is not growth)
  slope   the Theil-Sen slope (the median of all pairwise slopes) over the run's last half is over LIMIT_MB an answer

Warm-up is told from growth by the KNOWN pools, never by "other" itself: it ends at the first line where the K/V copies,
the park pool, the conversation cache and the other named holders (the turn saves are left out: they come and go)
together reach WARM_FULL of the most they reach in the run.  It lasts at least WARM_MIN and at most WARM_MAX of the
lines, and never more than WARM_ANSWERS answers, so growth can not pass as a long warm-up.  The slope rule does not depend on it.

The slope rule on a short run fails on noise (PLAN-ram-gate-noise-142, step 1: block-resampling the level series of
tools/fixtures/ram_growth_series.txt, whose "other" swings by about +-0.5 GiB, 11.9% of 300-answer runs cross the 2 MB limit on a level
run, 0.5% of 600-answer and none of 1000-answer ones; a 4 MB an answer leak is seen 81% / 96% / 100% of the time):
  run   when only the slope rule failed and the level rule holds, and the slope is not over EXTEND_SLOPE_MB - a real
        leak fails at once - the step goes on to EXTEND_ANSWERS answers on the same server and judges again; that
        verdict counts.  A server that dies or a missing ledger stays a FAIL.
  judge refuses a slope verdict below SLOPE_MIN_ANSWERS answers: NOT-RUN with the reason, never PASS (a level FAIL
        still fails - the level rule does not read the slope).

The load (`run`) opens more long conversations than the server has slots and sends the largest single prompts first,
so the known pools fill in the first lines; after that short answers to prompts of mixed length, every third one a
turn of a long conversation, which starts over at its cap so the pools stop growing.

    python tools/ram_growth.py run --config CFG [--port P] [--answers 300]     # the gate's step: load, then judge
    python tools/ram_growth.py judge LOG [--offset N] [--every N]              # the last engine start in a log

--every N: the log holds one ledger line in N (a sample), so a step between lines is N answers.
Exit: 0 PASS or NOT-RUN (said, with the reason), 1 FAIL.  The last line printed is the verdict.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config_values as CV  # noqa: E402

LIMIT_GIB = 4.0        # "other" above its value after warm-up
LIMIT_MB = 2.0         # "other" an answer, over the last half (MB = 2^20 bytes)
LEVEL_WINDOW = 15      # lines a level is the median of
WARM_FULL = 0.9        # the known pools count as full at this part of their most
WARM_MIN, WARM_MAX = 0.1, 1 / 3   # warm-up's shortest and longest part of the lines ...
WARM_ANSWERS = 100     # ... and never more answers than this: a day's log would hide hours of growth in a third
MIN_LINES = 100        # answers a judgement needs (a 50-line half is the least a slope is read from)
MIN_ANSWERED = 0.8     # the step's answers that must have left a line
SLOPE_POINTS = 400     # a longer half is thinned to this many medians (the slope is over all pairs)
ANSWERS_DEFAULT = 300
EXTEND_ANSWERS = 1000    # a slope-only FAIL over fewer answers: the step goes on to this many, and that verdict
                         # counts (PLAN-ram-gate-noise-142: the slope rule over 300 answers fails on noise 11.9%)
EXTEND_SLOPE_MB = 10.0   # over this the slope fails at once, no carrying on (rc2's leak was ~20 MB an answer)
SLOPE_MIN_ANSWERS = 600  # below this a slope verdict is noise: 0.5% false fails and a 4 MB an answer leak seen
                         # 96% of the time (step 1); below it judge says NOT-RUN, never PASS

LEDGER_RE = re.compile(r"host RAM ledger: ([\d.]+) GiB anonymous: (.*?), other ([\d.]+) GiB")
SWAP_RE = re.compile(r"VmSwap ([\d.]+) GiB")
HOLDER_RE = re.compile(r"(?:^|, )(?:the )?([^,:]+?) (\d+\.\d+)(?: GiB)?(?=,|$)")
START_RE = re.compile(r"\] \d{4}-\d\d-\d\d \d\d:\d\d:\d\d engine started: ")
TRANSIENT = ("turn saves",)     # not a pool that fills: what is queued for the disk right now


def parse(lines) -> list:
    """The engine starts in the log, each the list of its ledger lines (the first list: before any start mark)."""
    starts = [[]]
    for ln in lines:
        if START_RE.search(ln):
            starts.append([])
            continue
        m = LEDGER_RE.search(ln)
        if m:
            swap = SWAP_RE.search(ln, m.end())
            starts[-1].append({"total": float(m[1]), "other": float(m[3]),
                               "swap": float(swap[1]) if swap else None,
                               "named": {k.strip(): float(v) for k, v in HOLDER_RE.findall(m[2])}})
    return starts


def sen_slope(ys: list) -> float:
    """The Theil-Sen slope a line; a long run is thinned to medians of equal groups first."""
    step = max(1, math.ceil(len(ys) / SLOPE_POINTS))
    pts = [statistics.median(ys[i:i + step]) for i in range(0, len(ys) - step + 1, step)]
    slopes = [(pts[j] - pts[i]) / (j - i) for i in range(len(pts)) for j in range(i + 1, len(pts))]
    return statistics.median(slopes) / step if slopes else 0.0


def warm_end(rows: list, every: int = 1) -> int:
    """The index of the first line after warm-up (the docstring's rule)."""
    pools = [sum(v for k, v in r["named"].items() if k not in TRANSIENT) for r in rows]
    full = WARM_FULL * max(pools)
    at = next(i for i, p in enumerate(pools) if p >= full)
    return min(max(at, int(len(rows) * WARM_MIN)), int(len(rows) * WARM_MAX), max(1, WARM_ANSWERS // every))


def measure(rows: list, every: int = 1) -> dict:
    """The numbers the two rules read, from one start's lines (at least two level windows)."""
    other = [r["other"] for r in rows]
    warm = warm_end(rows, every)
    levels = [statistics.median(other[i:i + LEVEL_WINDOW]) for i in range(warm, len(other) - LEVEL_WINDOW + 1)]
    return {"warm": warm, "base": levels[0], "peak": max(levels),
            "mid": statistics.median(other[len(other) // 2:][:LEVEL_WINDOW]), "end": levels[-1],
            "mb": sen_slope(other[len(other) // 2:]) * 1024 / every}


def evaluate(starts: list, *, every: int = 1, in_run: bool = False, want: int = 0,
             platform: str | None = None, min_slope: int | None = SLOPE_MIN_ANSWERS) -> tuple:
    """(verdict, report lines, the two rules' figures or None): judge, and the figures too.  min_slope: the answers
    a slope verdict needs (0: any number of answers will do); below it the slope rule is refused - NOT-RUN,
    never PASS - unless the level rule fails on its own."""
    seen = [s for s in starts if s]
    if not seen:
        if not (platform or sys.platform).startswith("linux"):
            return "NOT-RUN", ["the engine prints no host RAM ledger on this platform (it reads /proc)"], None
        return "FAIL", ["no \"host RAM ledger\" line in the log: nothing was judged (the QFN engine prints it at each "
                        "batch answer's end)"], None
    # (rc2c-nits-141 C6, finding 7) the old "the last start is not the first start with lines" missed a restart
    # whose earlier start printed no ledger line at all: seen[0] was then the later start's own list.  More than
    # one start is several start marks (len(starts) > 2), or ledger lines before the first mark (starts[0]) - a
    # previous engine's, which makes the mark after them a second start.
    restarted = len(starts) > 2 or (len(starts) == 2 and starts[0])
    if in_run and restarted:
        return "FAIL", ["the engine restarted during the run: its RAM started over, so growth can not be judged"], None
    rows = seen[-1]   # (C6, finding 8) the last start WITH lines: a trailing mark that settled on none (another
                      # process's start line, a crash at the log's end) no longer judges nothing on its own
    out = []
    if restarted:
        out.append(f"the log holds {len(starts) - 1} engine start(s): the last one's lines are judged")
    if want and len(rows) < want * MIN_ANSWERED:
        return "FAIL", out + [f"only {len(rows)} ledger lines for {want} answers: too few to judge"], None
    need = max(2 * LEVEL_WINDOW, MIN_LINES // every)
    if len(rows) < need:
        return "NOT-RUN", out + [f"{len(rows)} ledger lines, under the {need} a judgement needs"], None
    m = measure(rows, every)
    first, last = rows[0]["named"], rows[-1]["named"]
    out.append("named holders, first -> last line (GiB): "
               + ", ".join(f"{k} {first.get(k, 0.0):.2f} -> {v:.2f}" for k, v in last.items()))
    swaps = [r["swap"] for r in rows]
    if None in swaps:
        out.append(f"RssAnon {rows[0]['total']:.2f} -> {rows[-1]['total']:.2f} GiB; NOTE this engine's line has no "
                   "VmSwap: swapped pages are missing from its total and from \"other\"")
    else:
        out.append(f"RssAnon + VmSwap {rows[0]['total']:.2f} -> {rows[-1]['total']:.2f} GiB "
                   f"(swap {swaps[0]:.2f} -> {swaps[-1]:.2f})")
    n_answers = len(rows) * every
    out.append(f"\"other\" over {len(rows)} lines ({n_answers} answers): start {rows[0]['other']:.2f}, after warm-up "
               f"(line {m['warm'] + 1}) {m['base']:.2f}, mid {m['mid']:.2f}, end {m['end']:.2f}, highest "
               f"{m['peak']:.2f} GiB; {m['mb']:+.2f} MB an answer over the last half")
    ev = {"mb": m["mb"], "rise": m["peak"] - m["base"], "answers": n_answers,
          "level_fail": m["peak"] - m["base"] > LIMIT_GIB, "slope_fail": m["mb"] > LIMIT_MB}
    if ev["answers"] < (SLOPE_MIN_ANSWERS if min_slope is None else min_slope):
        # (PLAN-ram-gate-noise-142) over 300 answers this series' +-0.5 GiB swing fails the 2 MB rule 11.9% of the
        # time on a level run, and 300 answers see a 4 MB an answer leak only 81% of the time: a slope verdict
        # below SLOPE_MIN_ANSWERS answers is noise.  The level rule reads no slope: a level FAIL still fails.
        if ev["level_fail"]:
            return "FAIL", out + [f"it rose {ev['rise']:.2f} GiB above its value after warm-up (limit {LIMIT_GIB:g})"], ev
        return "NOT-RUN", out + [f"{n_answers} answers, under the {SLOPE_MIN_ANSWERS} a slope verdict needs: over 300 "
                                 "the level series' swing fails the slope rule 11.9% of the time on a level run and "
                                 "sees a 4 MB an answer leak only 81% of the time; the level rule holds, but no "
                                 "slope verdict is this judge's to give"], ev
    bad = []
    if ev["level_fail"]:
        bad.append(f"it rose {ev['rise']:.2f} GiB above its value after warm-up (limit {LIMIT_GIB:g})")
    if ev["slope_fail"]:
        bad.append(f"it grows {ev['mb']:.2f} MB an answer over the last half (limit {LIMIT_MB:g})")
    if bad:
        return "FAIL", out + ["the engine's unexplained RAM (\"other\"): " + "; ".join(bad)], ev
    return "PASS", out + [f"\"other\" stayed within {LIMIT_GIB:g} GiB of its value after warm-up and under "
                          f"{LIMIT_MB:g} MB an answer"], ev


def judge(starts: list, *, every: int = 1, in_run: bool = False, want: int = 0,
          platform: str | None = None) -> tuple:
    """(verdict, report lines): PASS, FAIL or NOT-RUN over the last engine start.  in_run: the log part of one gate
    step, where a restart between ledger lines is itself a FAIL; want: the answers that step sent."""
    verdict, lines, _ = evaluate(starts, every=every, in_run=in_run, want=want, platform=platform)
    return verdict, lines


def report(verdict: str, lines: list, label: str) -> int:
    """Every line carries the label, so the gate can show them; the verdict's line comes last."""
    for ln in lines[:-1]:
        print(f"{label}: {ln}")
    print(f"{label} {verdict}: {lines[-1]}", flush=True)
    return 1 if verdict == "FAIL" else 0


def read_from(path, offset: int) -> list:
    """The ledger and start lines from a byte offset on (the logs run to a GB: the rest is dropped as it is read)."""
    with open(path, "rb") as f:
        f.seek(offset)
        return [ln.decode("utf-8", "replace") for ln in f if b"host RAM ledger" in ln or b"engine started: " in ln]


# ---------------------------------------------------------------------------------------------------- the load
def plan(answers: int, slots: int, ctx: int, seed: int) -> list:
    """The step's requests in order: (long conversation or None, prompt tokens to add).  The pools' fill first:
    every long conversation opened, then the largest single prompts; then the mix."""
    rng = random.Random(seed)
    big = min(6000, ctx // 4)
    longs = long_convs(slots)
    out = [(c, long_tokens(slots, ctx)[0]) for c in range(longs)]
    out += [(None, big)] * max(slots, answers // 20)
    turn = 0
    while len(out) < answers:
        if len(out) % 3 == 0:
            out.append((turn % longs, 1000))
            turn += 1
        else:
            out.append((None, int(math.exp(rng.uniform(math.log(100), math.log(big))))))
    return out[:answers]


def long_convs(slots: int) -> int:
    """Two more than the slots, so conversations are parked and brought back; 18 at the most."""
    return min(slots, 16) + 2


def long_tokens(slots: int, ctx: int) -> tuple:
    """(a long conversation's first prompt, the size it starts over at): few slots get longer conversations, as the
    growth was seen at 100K+ tokens; many slots get shorter ones, so opening them all stays near 480K tokens."""
    start = min(max(480000 // long_convs(slots), 24000), 80000, ctx // 4)
    return start, start * 3 // 2


def run_load(url: str, key: str, slots: int, ctx: int, answers: int, seed: int, timeout: float,
             skip: int = 0) -> list:
    """The plan through the server, one worker a slot.  skip: leave out this many of the plan's requests (the step
    carrying on to EXTEND_ANSWERS answers sends the plan's tail).  Returns the request errors."""
    sys.path.insert(0, str(Path(__file__).resolve().parent / "qwen4"))
    import ckpt_reuse_bench as B
    model = B.model_id(url, key)
    todo = list(enumerate(plan(answers, slots, ctx, seed)))[skip:]
    start, cap = long_tokens(slots, ctx)
    convs = [{"lock": threading.Lock(), "hist": [], "tokens": 0} for _ in range(long_convs(slots))]
    pick, errors = threading.Lock(), []

    def ask(messages: list) -> str:
        r = B.stream_chat(url, {"model": model, "messages": messages, "max_tokens": 32, "temperature": 0,
                                "stream": True, "chat_template_kwargs": {"enable_thinking": False}},
                          key, timeout, lambda _s: None)
        if r["error"]:
            errors.append(r["error"])
        return r["text"]

    def worker() -> None:
        while not errors:
            with pick:
                if not todo:
                    return
                i, (conv, tokens) = todo.pop(0)
            if conv is None:
                ask([{"role": "user", "content": f"Job {i}, reply in one line.\n" + B.filler(i, 0, tokens, seed)}])
                continue
            c = convs[conv]
            with c["lock"]:
                if c["tokens"] + tokens > cap:              # at its cap: a new conversation takes its place
                    c["hist"], c["tokens"], tokens = [], 0, start
                c["hist"].append({"role": "user", "content": f"Item {i}, reply in one line.\n"
                                                             + B.filler(i, 1, tokens, seed)})
                c["hist"].append({"role": "assistant", "content": ask(c["hist"])})
                c["tokens"] += tokens

    workers = [threading.Thread(target=worker) for _ in range(slots)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    return errors


def wait_model(url: str, key: str, wait_s: float) -> bool:
    """The model loaded: /v1/models lists it (it stays empty while the model loads)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent / "qwen4"))
    import ckpt_reuse_bench as B
    end = time.monotonic() + wait_s
    while time.monotonic() < end:
        if B.model_id(url, key):
            return True
        time.sleep(5)
    return False


def run(a) -> int:
    """The gate's step on one host: the load against the install's own server, then the judge on what it logged."""
    label = "ram-growth"
    if not sys.platform.startswith("linux"):
        return report(*judge([[]]), label)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig"))
    log, slots = cfg.get("log"), CV.parallel_of(cfg)
    key = cfg.get("api_key") or ""
    key = key if isinstance(key, str) else key[0]
    ctx = CV.context_of(cfg, 32768)
    if not log:
        return report("FAIL", ["the config names no log file: no ledger line can be read"], label)
    log = Path(a.config).resolve().parent / log          # (an absolute path stays as it is)
    url = f"http://127.0.0.1:{a.port or cfg.get('port', 8080)}"
    if not wait_model(url, key, a.wait_s):
        return report("FAIL", [f"the model did not load within {a.wait_s:g} s"], label)
    offset = log.stat().st_size if log.exists() else 0
    t0 = time.monotonic()
    total = a.answers
    errors = run_load(url, key, slots, ctx, total, a.seed, a.timeout)
    print(f"{label}: {total} short answers on {slots} slot(s) in {time.monotonic() - t0:.0f} s")
    if errors:
        return report("FAIL", [f"{len(errors)} request error(s), the first: {errors[0]}"], label)
    time.sleep(3)                                        # the last answers' lines reach the log
    if not log.exists():
        return report("FAIL", [f"the log {log} is not there"], label)
    verdict, lines, ev = evaluate(parse(read_from(log, offset)), in_run=True, want=total, min_slope=0)
    # (PLAN-ram-gate-noise-142) over 300 answers the +-0.5 GiB swing of "other" fails the 2 MB slope rule 11.9%
    # of the time on a level run: when only the slope rule failed and the level holds - and the slope is not over
    # EXTEND_SLOPE_MB, a real leak fails at once - the step goes on to EXTEND_ANSWERS on the same server and
    # judges again; that verdict counts.  A server that dies or a missing ledger stays a FAIL.
    if verdict == "FAIL" and ev and ev["slope_fail"] and not ev["level_fail"] \
            and ev["mb"] <= EXTEND_SLOPE_MB and total < EXTEND_ANSWERS:
        print(f"{label}: slope {ev['mb']:+.2f} MB an answer, \"other\" rose {ev['rise']:.2f} GiB (limit "
              f"{LIMIT_GIB:g}): the slope rule alone failed over {total} answers, whose 2 MB rule this noise fails "
              f"11.9% of the time on a level run - carrying on to {EXTEND_ANSWERS} answers")
        t1 = time.monotonic()
        errors = run_load(url, key, slots, ctx, EXTEND_ANSWERS, a.seed, a.timeout, skip=total)
        print(f"{label}: {EXTEND_ANSWERS - total} more short answers in {time.monotonic() - t1:.0f} s")
        if errors:
            return report("FAIL", [f"{len(errors)} request error(s) while carrying on, the first: {errors[0]}"], label)
        time.sleep(3)
        if not log.exists():
            return report("FAIL", [f"the log {log} is not there"], label)
        total = EXTEND_ANSWERS
        verdict, lines, _ = evaluate(parse(read_from(log, offset)), in_run=True, want=total)
    return report(verdict, lines, label)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="send the load to the install's own server, then judge")
    r.add_argument("--config", required=True)
    r.add_argument("--port", type=int, default=0, help="default: the config's")
    r.add_argument("--answers", type=int, default=ANSWERS_DEFAULT)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--timeout", type=float, default=1800, help="one request's, seconds")
    r.add_argument("--wait-s", type=float, default=600, help="the model load's")
    j = sub.add_parser("judge", help="judge the ledger lines of a log")
    j.add_argument("log")
    j.add_argument("--offset", type=int, default=0, help="read the log from this byte on")
    j.add_argument("--every", type=int, default=1, help="the log is a sample: one ledger line in N")
    j.add_argument("--in-run", action="store_true", help="the log part of one test run: a restart in it is a FAIL")
    j.add_argument("--label", default="ram-growth")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return run(a)
    try:
        lines = read_from(a.log, a.offset)
    except OSError as e:
        return report("FAIL", [f"the log cannot be read ({e})"], a.label)
    return report(*judge(parse(lines), every=a.every, in_run=a.in_run), a.label)


if __name__ == "__main__":
    sys.exit(main())
