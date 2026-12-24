#!/usr/bin/env python3
"""tools/card_tests/dspark1214_arms.py - the 1214 DSpark drafter's card arms as a tool (PLAN-ds4-dspark-1214-cal's
item 4): on one DeepSeek-V4.1-Flash-1214 config, 1 / 2 / 4 concurrent chats with drafting OFF and ON, the acceptance
rate and the decode speed out of the engine's own log lines - the arm that answers whether the 1214 dflash drafter
pays on the box (1017's GSQ pack ran its own DSpark at SAGUARO_DS4_DRAFT_VRAM=32 / SAGUARO_DS4_DRAFT_COST=1, solo
+12..40 %; 1214 solo without its drafter is -28 % vs 1017's).

     ./tools/card_tests/dspark1214_arms.py CONFIG --port 8091 [--max-tokens 256] [--parallel-list 1,2,4]
                                                  [--drafting-list none,on] [--draft-env K=V ...]
                                                  [--out scratch/dspark1214-arms]

One arm = one server start (the engine's --parallel and --dspark are read at start): a test copy of the config
(cardrun: its own log and slot folder, no api_key, the TEST build's exe when SAGUARO_TEST_EXE names one) with
--parallel <N> and --dspark <off|none|on> set, asked N concurrent single-turn chats (greedy, the config's own
sampling aside), then stopped.  The figures come from the lines that really reach engine.log - the engine's
STDERR (its stdout, the DONE / DP lines and the VRAM panel, is consumed in-process by serve/server.py's _pump and
never written there) - and from the server's own state (src/ds4/ds4_main.cpp, ds4_model.cu):

  * the single path's serve line (:2571: prompt / generated / decode ms) and, when drafts were offered, its kept
    line (:2579: "drafts X of Y kept (DSpark A of B)" - DSpark's own split from the prompt lookup's);
  * the multi path's per-request line (:2925: the same figures plus "drafts X of Y kept, DSpark A of B");
  * the load's "DSpark block N: M of its 128 experts' slots in VRAM, at most ..." line (ds4_model.cu:9593) and,
    with SAGUARO_DS4_DRAFT_VRAM set, each request's "drafter experts: X picks, Y of them on the CPU lane" line
    (:2584, the single path);
  * the per-device "drafter=" VRAM bytes from GET /metrics' gpu_map - the engine's "VRAM dev=... drafter=" panel
    line is its stdout, consumed in-process, and the server's map is its own copy of it;
  * the refusal to watch for: "--dspark on, but this pack has no DSpark drafter blocks (mtp.* tensors)" (:5627);
  * and the natural-stop gate: the HTTP answers' finish_reason (this tool's own), not a DONE line's.

PASS (one line): every arm answered its chats to a natural stop; every ON arm loaded and actually drafted (DSpark
drafts offered above 0, no no-drafter warning); every other arm (off / none) offered no DSpark drafts (the prompt
lookup's own drafts, --suffix-draft, may ride along and are told apart).  The tok/s, the acceptance (DSpark
accepted / offered), the answers' agreement across each pair (a drafter only proposes - a near-tie can still take
another word, the DeepSeek drafter's own note) and the drafter's VRAM / CPU-lane figures ride along as the
evidence; whether the drafter WINS is the number the manager reads, not a gate here.

The default baseline is 'none', not 'off' (MEDIUM-1): the engine tells the two apart - '--dspark none' does not
load the drafter at all (src/ds4/ds4_main.cpp:5389, "none: not even loaded"), while 'off' loads the mtp blocks and
their VRAM with speculation off (ds4_model.cu:4959) - so 'none' is the plan's "without it" and the engine's own
speed calibration's baseline (tools/calibrate_ds4.py:111 compares none vs on).  'off' still runs when
--drafting-list carries it, for the loaded-but-idle footprint the arm's --draft-env figures show.

The drafter's keys (--draft-env) go to BOTH arms of the pair, so the pair differs by --dspark alone:
SAGUARO_DS4_DRAFT_VRAM (the most VRAM experts each block keeps - 1017's GSQ precedent: 32) and
SAGUARO_DS4_DRAFT_COST (1: the window by the measured cost of its rows).  The geometry (block 5, markov rank 256,
128 experts top 3, target layers 37-39) is the pack's own (ds4.txt), not an arm key - tools/ds4/drafter_vram.py
prints the drafter's VRAM budget from dspark.json before the arm runs.
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cardrun                     # noqa: E402

# the chats: short, distinct, greedy - the same asked of every arm (the acceptance is over all of them)
CHATS = ["In two sentences, what does a graphics card's VRAM do, and why does a large language model care?",
         "List three differences between RAM and VRAM, one sentence each.",
         "Write a haiku about a busy server rack, then name one thing an operator should check first."]

# the engine's stderr lines - what really reaches engine.log (its stdout's DONE / DP lines and the VRAM panel are
# consumed in-process by serve/server.py's _pump and never written there; burst_edit_ab.py's commit 15c1fa1148
# records the same): the single path's serve + kept lines (src/ds4/ds4_main.cpp:2571 / :2579), the multi path's
# per-request line (:2925), the load's cap line (ds4_model.cu:9593), each request's CPU-lane line (:2584, single
# path, SAGUARO_DS4_DRAFT_VRAM set)
SERVE_RE = re.compile(r"saguaro ds4 serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in [\d.]+ ms "
                      r"\([\d.]+ tok/s\), (\d+) generated in ([\d.]+) ms")
REQ_RE = re.compile(r"saguaro ds4 serve: request (\d+): prompt (\d+) tokens = (\d+) reused \+ (\d+) read in "
                    r"[\d.]+ ms \([\d.]+ tok/s\), (\d+) generated in ([\d.]+) ms \([\d.]+ tok/s, (\d+) "
                    r"conversations running; drafts (\d+) of (\d+) kept, DSpark (\d+) of (\d+)\)")
KEPT_RE = re.compile(r"drafts (\d+) of (\d+) kept \(DSpark (\d+) of (\d+)\)")
CAP_RE = re.compile(r"DSpark block (\d+): (\d+) of its (\d+) experts' slots in VRAM, at most (\d+)")
CPU_LANE_RE = re.compile(r"drafter experts: (\d+) picks, (\d+) of them on the CPU lane")
NO_DRAFTER = "no DSpark drafter blocks"


def set_arm_args(args: list, par: int, mode: str) -> list:
    """The arm's args from the config's: --parallel and --dspark replaced (appended when absent)."""
    out = list(args)
    for flag, value in (("--parallel", str(par)), ("--dspark", mode)):
        if flag in out[:-1]:
            out[out.index(flag) + 1] = value
        else:
            out += [flag, value]
    return out


def vram_from_metrics(metrics: dict | None) -> dict:
    """The per-device VRAM split out of a GET /metrics answer's gpu_map: {"dev": {"total", "free", "drafter"}}.
    The engine's "VRAM dev=... drafter=<bytes>" panel line is the engine's stdout - serve/server.py's _pump takes
    it in-process (_vram_line) and never writes it to engine.log - so the server's map, its own copy of the panel,
    is where the drafter's VRAM figure comes from."""
    out = {}
    for card in (metrics or {}).get("gpu_map") or []:
        dev = card.get("dev")
        if dev is None:
            continue
        out[int(dev)] = {"total": int(card.get("total") or 0), "free": int(card.get("free") or 0),
                         "drafter": int(card.get("drafter") or 0)}
    return out


def metrics_vram(port: int) -> dict:
    """metrics_vram of the server's own GET /metrics; {} when it does not answer (the VRAM figure is evidence,
    never a gate - the arm still grades on what the log holds)."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=30) as r:
            return vram_from_metrics(json.loads(r.read()))
    except Exception:
        return {}


def read_log_settled(srv, want: int, timeout_s: float = 10.0) -> str:
    """The engine log once `want` serve lines are in it: the engine writes its stderr serve line right after the
    stdout DONE the server routes to the HTTP answer, so the reply can in principle land first - a bounded wait,
    then the last read whatever the timeout (the verdict reads what is there)."""
    log = srv.read_engine_log()
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and len(SERVE_RE.findall(log)) + len(REQ_RE.findall(log)) < want:
        time.sleep(0.25)
        log = srv.read_engine_log()
    return log


def parse_facts(engine_log: str, answers: list, vram: dict | None = None) -> dict:
    """The engine's own numbers for one arm, out of the lines that really reach engine.log - its stderr (the
    engine's stdout, the DONE / DP lines and the VRAM panel, serve/server.py's _pump consumes in-process and never
    writes there): the single path's serve line (src/ds4/ds4_main.cpp:2571) and, when drafts were offered, its
    kept line (:2579, with the DSpark split from the prompt lookup's), the multi path's per-request line (:2925,
    carrying both), the load's cap line (ds4_model.cu:9593), each request's CPU-lane line (:2584, single path,
    SAGUARO_DS4_DRAFT_VRAM set) and the no-drafter refusal (:5627).  The natural-stop gate is the HTTP answers'
    finish_reason, not a DONE line's.  `vram`: the per-device figures from GET /metrics' gpu_map (the VRAM panel
    never reaches the log).  A recorded log, a list of (text, finish) and the metrics split are what the CPU test
    feeds this, so the verdict is pinned by the snippets, not a live engine."""
    gen = dec_ms = 0
    served = 0
    accepted = offered = ds_kept = ds_offered = 0
    caps, picks, cpu = [], 0, 0
    for line in engine_log.splitlines():
        m = SERVE_RE.search(line)
        if m:
            served += 1
            gen += int(m.group(4))
            try:
                dec_ms += float(m.group(5))
            except ValueError:
                pass
            continue
        m = REQ_RE.search(line)
        if m:
            served += 1
            gen += int(m.group(5))
            try:
                dec_ms += float(m.group(6))
            except ValueError:
                pass
            accepted += int(m.group(8))
            offered += int(m.group(9))
            ds_kept += int(m.group(10))
            ds_offered += int(m.group(11))
            continue
        m = KEPT_RE.search(line)
        if m:
            accepted += int(m.group(1))
            offered += int(m.group(2))
            ds_kept += int(m.group(3))
            ds_offered += int(m.group(4))
        m = CAP_RE.search(line)
        if m:
            caps.append((int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))))
        m = CPU_LANE_RE.search(line)
        if m:
            picks += int(m.group(1))
            cpu += int(m.group(2))
    finishes = [f for _, f in answers]
    return {"generated": gen, "decode_ms": dec_ms, "serve_lines": served,
            "accepted": accepted, "offered": offered, "ds_accepted": ds_kept, "ds_offered": ds_offered,
            "caps": caps, "draft_picks": picks, "cpu_lane": cpu, "vram": vram or {},
            "no_drafter": NO_DRAFTER in engine_log,
            "answers": [a for a, _ in answers], "finishes": finishes,
            "answered": bool(answers) and all(a.strip() for a, _ in answers)
                         and all(f == "stop" for f in finishes) and served >= len(answers)}


def tok_s(facts: dict) -> float | None:
    """Decode tokens/s from the arm's DONE totals; None when the engine reported no decode time."""
    if facts.get("decode_ms", 0) and facts.get("generated", 0):
        return facts["generated"] / (facts["decode_ms"] / 1000.0)
    return None


def acceptance(facts: dict) -> str:
    o, a = facts["ds_offered"], facts["ds_accepted"]
    return "%d/%d (%.0f%%)" % (a, o, 100.0 * a / o) if o else "none offered"


def arm_facts_line(tag: str, facts: dict) -> str:
    ts = tok_s(facts)
    vram = sum(v["drafter"] for v in facts["vram"].values())
    return (f"{tag}: drafts {acceptance(facts)} "
            f"{(f'{ts:.1f} tok/s' if ts is not None else 'no tok/s')}"
            + (f", drafter VRAM {vram / 1e6:.0f} MB" if vram else "")
            + (f", {facts['cpu_lane']} of {facts['draft_picks']} drafter picks on the CPU lane" if facts["draft_picks"] else ""))


def run_arm(name: str, cfg: dict, out: Path, port: int, exe: str, max_tokens: int, par: int, mode: str,
            draft_env: list) -> dict:
    """One arm: a test copy of `cfg` with --parallel / --dspark (and the drafter's keys on both arms) set, on
    `port`, asked `par` concurrent chats greedily; returns its parse_facts (raises on a dead load)."""
    arm_out = out / name
    tc = cardrun.test_config(cfg, arm_out, port, exe=exe)
    tc["args"] = set_arm_args(tc.get("args") or [], par, mode)
    if draft_env:
        env = dict(tc.get("env") or {})
        for kv in draft_env:
            k, _, v = kv.partition("=")
            if k:
                env[k] = v
        tc["env"] = env
    arm_out.mkdir(parents=True, exist_ok=True)
    cfg_path = arm_out / "config.json"
    cfg_path.write_text(json.dumps(tc, indent=1), encoding="utf-8")
    mc = 32768
    for flag in ("--max-context", "--ctx"):
        if flag in (tc.get("args") or [])[:-1]:
            try:
                mc = int(tc["args"][tc["args"].index(flag) + 1])
            except (ValueError, IndexError):
                pass                      # (the config's own bad shape: the engine's words, as cardrun's)
    srv = cardrun.CardServer(cfg_path, port, arm_out)
    try:
        srv.start()
        srv.wait_ready()
        model = cardrun.model_id(port)
        bodies = []
        for i in range(par):
            text = CHATS[i % len(CHATS)]
            pc, _ = cardrun.tokenize_count(port, [{"role": "user", "content": text}])
            why = cardrun.context_guard(mc, pc, max_tokens)
            if why:
                raise RuntimeError(f"{name}: {why}")
            bodies.append({"model": model, "temperature": 0, "max_tokens": max_tokens,
                           "messages": [{"role": "user", "content": text}]})
        with ThreadPoolExecutor(max_workers=par) as pool:      # (the N concurrent chats the engine's --parallel serves)
            replies = list(pool.map(lambda b: cardrun.ask(port, b), bodies))
        answers = [cardrun.answer_of(r)[:2] for r in replies]   # (the natural-stop gate is the HTTP finish_reason)
        return parse_facts(read_log_settled(srv, par), answers, vram=metrics_vram(port))
    finally:
        srv.stop()


def grade(results: dict, pars: list, modes: list) -> tuple:
    """(ok, the table's lines) over the arms: every arm answered, every 'on' arm loaded and drafted, every other
    arm (--drafting-list's own off / none values) offered no DSpark drafts.  The modes are the arms' own - the
    first is the baseline each of the rest is compared against (NIT-1: grade reads --drafting-list, so the
    'none' baseline MEDIUM-1 asks for grades, and a longer list grades every arm it ran).  The speeds, the
    acceptance and the pairs' answer agreement ride along."""
    bad, lines = [], []
    base = modes[0]
    for par in pars:
        for mode in modes:
            tag, f = f"p{par} {mode}", results.get((par, mode))
            if f is None:
                bad.append(f"{tag}: the arm did not run")
                continue
            if not f["answered"]:
                bad.append(f"{tag}: did not answer its chats to a natural stop")
            if mode == "on":
                if f["no_drafter"]:
                    bad.append(f"p{par} on: the engine refused the drafter (no mtp.* blocks in the pack) - check "
                               f"the pack was built with --drafter")
                if f["ds_offered"] <= 0:
                    bad.append(f"p{par} on: no DSpark drafts offered - the drafter loaded but never proposed")
            elif f["ds_offered"] > 0:
                bad.append(f"p{par} {mode}: DSpark drafts offered with --dspark {mode} - the two arms are the "
                           f"same run")
        base_f = results.get((par, base))
        for mode in (modes[1:] or [base]):
            f = results.get((par, mode))
            if mode == base:                     # (a single-mode run: each arm's line on its own)
                if f is not None:
                    lines.append(f"p{par} {base}: " + arm_facts_line(f"p{par} {base}", f))
                continue
            if base_f is not None and f is not None and base_f["answered"] and f["answered"]:
                same = base_f["answers"] == f["answers"]
                lines.append(f"p{par}: " + arm_facts_line(base, base_f) + "  |  " + arm_facts_line(mode, f) +
                             f"  |  answers {'match' if same else 'differ (a near-tie can: the model verifies)'}")
            else:
                for tag, f2 in ((f"p{par} {base}", base_f), (f"p{par} {mode}", f)):
                    if f2 is not None:
                        lines.append(f"{tag}: " + arm_facts_line(tag, f2))
    return (not bad, ("; ".join(bad) + " || " + " ;; ".join(lines)) if bad else " ;; ".join(lines))


def main(argv: list) -> int:
    a = cardrun.parse_common("dspark1214-arms", argv, desc=__doc__, extra=[
        (["--max-tokens"], {"type": int, "default": 256, "help": "each chat's answer cap"}),
        (["--parallel-list"], {"default": "1,2,4", "help": "the concurrent-chat counts (comma-separated)"}),
        (["--drafting-list"], {"default": "none,on",
                               "help": "the arms' --dspark values (comma-separated; the first is the baseline - "
                                       "'none': the drafter not even loaded, ds4_main.cpp:5389 - the engine's own "
                                       "speed calibration's and the plan's 'without it'; 'off' loads the drafter "
                                       "idle and carries its VRAM)"}),
        (["--draft-env"], {"nargs": "*", "default": [], "metavar": "K=V",
                           "help": "the drafter's env keys on BOTH arms of a pair (SAGUARO_DS4_DRAFT_VRAM=32 "
                                   "SAGUARO_DS4_DRAFT_COST=1 - 1017's GSQ precedent)"})
    ])
    out = Path(a.out)
    if str(out) in ("", ".", ".."):
        print("--out wants a dedicated folder, not '%s'" % a.out, file=sys.stderr)
        return 2
    try:
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
        if cardrun.family_of(cfg) != "deepseek":
            raise ValueError(f"this arm is for the DeepSeek (maya-ds4 / saguaro-ds4) engine; {a.config} is "
                             f"{cardrun.family_of(cfg)}")
        exe = cardrun.test_exe(cfg)
        pars = [int(x) for x in a.parallel_list.split(",") if x.strip()]
        modes = [x.strip() for x in a.drafting_list.split(",") if x.strip()]
        if not pars or not modes:
            raise ValueError("--parallel-list / --drafting-list name no arms")
        print(f"dspark1214-arms: config {a.config} on :{a.port}, exe {exe}, arms {pars} x {modes}, "
              f"draft-env {a.draft_env or 'none'}, out {out}", flush=True)
        results = {}
        for par in pars:
            for mode in modes:
                name = f"p{par}-{mode}"
                print(f"dspark1214-arms: starting the {name} arm ...", flush=True)
                results[(par, mode)] = run_arm(name, cfg, out, a.port, exe, a.max_tokens, par, mode, a.draft_env)
    except Exception as e:
        return cardrun.verdict(False, f"{type(e).__name__}: {e}")
    ok, line = grade(results, pars, modes)
    return cardrun.verdict(ok, line)


if __name__ == "__main__":
    sys.exit(main(sys.argv))