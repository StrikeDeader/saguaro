#!/usr/bin/env python3
"""tools/card_tests/draft_measure.py - the drafter acceptance and the verify cost per prompt and per draft
depth, read off the model host's own engine log (PLAN-nc-gl-draft-measure).

    ./tools/card_tests/draft_measure.py CONFIG --port 8099 [--out scratch/draft_measure]
        [--max-tokens 256] [--ctx-tokens 32768] [--depths auto] [--vendor auto] [--timeout 1800]

WHAT IS MEASURED.  For a family served by the model host (serve/model_host.py: "engine": "model-host" or an
exe named saguaro-model*) the drafter's worth depends on the draft depth and on what the prompt looks like,
and the engine only knows its own side of it: the per-request line the host loop prints when a request
finishes (runtime/sched/src/host_loop.cpp, finish()) carries the request's tokens and decode wall time, its
verify steps, the drafts offered and accepted, the acceptance by draft position, and the drafter's / verify
step's time per step over the steps the row ran alone on.  This tool drives one test copy of the config per
arm (cardrun: its own log, session folder and out folder, no api_key, the TEST build's exe when
SAGUARO_TEST_EXE names one), asks a fixed prompt set solo, and reads those lines out of the engine log -
the numbers are the engine's, never this tool's estimate.

THE ARMS.  "off" (--draft 0, the engine's own OFF), "shipped" (the config's own "draft" width, when it
ships one), then a depth sweep 1..max: max is the shipped arm's EFFECTIVE width, learned from the serve
log's `[saguaro] model host: ... drafts N` line (the host clamps --draft to the drafter's own max_drafts -
NemoChonk's MTP block 3, Glimmer's DFlash-2 block less one 15 - so the config's raw width may overstate
it), or from --depths ('3', '1-3', '1,3,5') when the config ships no width to learn from.  A sweep depth
equal to the shipped arm's effective width is skipped: that arm already ran at it.  Every arm is a fresh
server on the same port - the draft width is a load-time flag, so one server per arm is the only honest way
to compare widths (tools/card_tests/dflash_vs_mtp.py's run_variant does the same per drafter).

THE PROMPTS.  code, prose and a strict-JSON reply asked greedily of every arm (the same three dflash_vs_mtp
asks - acceptance differs by token distribution, and one prompt cannot tell the depths apart), plus a
32K-context body built once per run on the first arm's server through /tokenize (park_build, sized to
--ctx-tokens under the reply cap) and reused by every arm.  --ctx-tokens 0 skips the long body.

THE CARD BUSY %.  Sampled every second while each request runs (nc_parity's busy_sample: nvidia-smi's
utilization.gpu, rocm-smi's "use (%)"), per card, averaged over the request - recorded, never compared.
--vendor auto picks the box's tool (rocm-smi before nvidia-smi, neither -> "none": the run goes on without
busy figures and says so).

PASS (one line): every arm started, every prompt that fits the config's context answered, and the engine
answered with a done line whose tokens equal the API's completion_tokens; an ON arm offered drafts, the OFF
arm offered none.  The tok/s, the acceptance by depth and position, the verify/draft ms per step and the
busy figures ride along as the evidence - and each ON arm is set beside the OFF arm's same prompt (the
tokens/s speedup, its verify step time against the PLAIN step's, its draft step time): a depth that is
correct but SLOWER is still a PASS here: this check produces the numbers the manager reads, it does not pick
the winner.  results.json under --out holds every row (the done lines verbatim included) and the comparison
for the report.
"""
from __future__ import annotations

import json
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cardrun                     # noqa: E402
import park_build                  # noqa: E402

# the fixed prompt set (dflash_vs_mtp's two, plus a strict-JSON reply: acceptance differs by token
# distribution and one prompt cannot tell the draft depths apart)
CODE_PROMPT = "Write a Python function `fizzbuzz(n)` that returns a list of the strings for 1..n " \
              "(multiples of 3 -> 'Fizz', of 5 -> 'Buzz', of both -> 'FizzBuzz'). Code only."
PROSE_PROMPT = "In two sentences, what does a graphics card's VRAM do, and why does a large language model care?"
JSON_PROMPT = 'Reply with ONLY one JSON object, no prose and no code fences: {"city": "...", "country": ' \
              '"...", "population_millions": ...} for the largest city in France.'
PROMPTS = [("code", CODE_PROMPT), ("prose", PROSE_PROMPT), ("json", JSON_PROMPT)]
# the long body's question: about the filler itself, so the answer is short and the body stays the body
CTX_QUESTION = "In one sentence, what are the ten words repeated in the reference?"

# the host loop's per-request line (runtime/sched/src/host_loop.cpp, finish()):
#   [host] slot 0 done (length): 25 tokens in 3.1 ms, 9 steps; drafts 15 of 25 accepted (1.67 per step);
#   accepted by position 1:8/9 2:7/8 3:0/8; 7 solo steps: verify 0.01 ms/step, draft 0.00 ms/step
DONE_RE = re.compile(
    r"\[host\] slot (\d+) done \((\w+)\): (\d+) tokens in ([\d.]+) ms, (\d+) steps; "
    r"drafts (\d+) of (\d+) accepted \(([\d.]+) per step\); "
    r"accepted by position (none|(?:\d+:\d+/\d+)(?: \d+:\d+/\d+)*); "
    r"(\d+) solo steps: verify ([\d.]+) ms/step, draft ([\d.]+) ms/step")
# the serve log's startup line (serve/server.py, the model-host start): the drafter's EFFECTIVE width -
# the host clamps --draft to the drafter's own max_drafts, so this is the width the run really drafts at
DRAFTS_RE = re.compile(r"\[saguaro\] model host: .*?, drafts (\d+|None)")

BUSY_NVIDIA = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
BUSY_AMD = ["rocm-smi", "--showuse"]


def is_model_host(cfg: dict) -> bool:
    """serve/model_host.py's is_model_host, inlined (the tool must not import the server's package): a config
    with "engine": "model-host" or an exe named saguaro-model* is a family served by the model host."""
    exe = str(cfg.get("exe") or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return cfg.get("engine") == "model-host" or exe.startswith("saguaro-model")


def parse_done_line(line: str) -> dict | None:
    """The host loop's per-request line as a dict, None when `line` is not one.  The acceptance by position
    is a list of (position, accepted, tested) in the line's order - position 1 is the first draft - or None
    when the line says "none" (the OFF arm: no draft was ever offered)."""
    m = DONE_RE.search(line or "")
    if not m:
        return None
    pos = None
    if m.group(9) != "none":
        pos = []
        for pair in m.group(9).split(" "):
            d, rest = pair.split(":", 1)
            ok, tested = rest.split("/", 1)
            pos.append((int(d), int(ok), int(tested)))
    return {"slot": int(m.group(1)), "why": m.group(2), "tokens": int(m.group(3)),
            "decode_ms": float(m.group(4)), "steps": int(m.group(5)),
            "accepted": int(m.group(6)), "offered": int(m.group(7)), "acc_per_step": float(m.group(8)),
            "pos": pos, "solo_steps": int(m.group(10)),
            "verify_ms": float(m.group(11)), "draft_ms": float(m.group(12))}


def last_done_line(engine_log: str) -> str | None:
    """The LAST done line of an engine log fragment (requests are asked one at a time, so the fragment of
    one request holds exactly one - but a log read from a stale mark can hold more, and the last is the
    newest).  None when the fragment holds no done line."""
    found = None
    for line in (engine_log or "").splitlines():
        if DONE_RE.search(line):
            found = line
    return found


def effective_draft(serve_log: str) -> int | None:
    """The drafter's effective width from the serve log's startup line (the LAST one: a restarted server
    prints it again), None when the log holds no such line or the width is None (the host reports the raw
    key, which is absent when the config ships no draft)."""
    found = None
    for m in DRAFTS_RE.finditer(serve_log or ""):
        found = m.group(1)
    if found is None or found == "None":
        return None
    return int(found)


def shipped_draft(cfg: dict) -> int | None:
    """The config's own draft width when it ships a positive one, else None (the config then ships OFF -
    host_args passes --draft only when the key is present and positive)."""
    try:
        v = int(cfg.get("draft"))
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def parse_depths(spec) -> list[int] | None:
    """None for 'auto' (the sweep is 1..the learned effective width); else the sorted unique depths of
    'N' / 'N-M' / comma-separated mixes ('1-3,7').  ValueError on anything else - main turns it into a FAIL."""
    s = str(spec if spec is not None else "auto").strip().lower()
    if s in ("", "auto"):
        return None
    out = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, _, b = part.partition("-")
            a, b = int(a), int(b)
            if a < 1 or b < a:
                raise ValueError(f"bad depth range '{part}' (want N-M with 1 <= N <= M)")
            out.update(range(a, b + 1))
        else:
            d = int(part)
            if d < 1:
                raise ValueError(f"bad depth '{part}' (want >= 1)")
            out.add(d)
    if not out:
        raise ValueError(f"--depths '{spec}' names no depth")
    return sorted(out)


def sweep_runs(depths_spec, learned: int | None) -> tuple:
    """(the sweep's arms, error): [(label, draft)] for the depth sweep - --depths' list, or 1..learned when
    it is 'auto' and the shipped arm's effective width is known.  A depth equal to the learned width is
    dropped: the shipped arm already ran at it (the host clamps --draft to the drafter's max, so a depth
    over it drafts the same width).  error when 'auto' has nothing to size from, or the spec is bad."""
    try:
        sweep = parse_depths(depths_spec)
    except ValueError as e:
        return None, str(e)
    if sweep is None:
        if not learned:
            return None, ("--depths 'auto' needs the drafter's width: the config ships none to learn it "
                          "from - pass --depths (e.g. --depths 1-3)")
        sweep = list(range(1, learned + 1))
    return [(f"d{d}", d) for d in sweep if not (learned and d == learned)], ""


def busy_values(vendor: str, stdout: str) -> list[int] | None:
    """The busy % figures of one sample's tool output (nc_parity's rule): rocm-smi's 'use (%):' anchored -
    a generic number scan also caught the GPU index - nvidia-smi's one figure per line; figures above 100
    are not busy percentages.  None when the output holds none."""
    if vendor == "amd":
        nums = re.findall(r"use \(%\):\s*(\d{1,3})", stdout or "")
    else:
        nums = re.findall(r"\b(\d{1,3})\b", stdout or "")
    vals = [int(n) for n in nums if int(n) <= 100]
    return vals or None


def busy_sample(vendor: str) -> list[int] | None:
    """Every card's busy % now, or None when the box's tool did not answer (a run that cannot read the cards
    records no busy figure - the verdict says so through the row, never silently)."""
    cmd = BUSY_NVIDIA if vendor == "nvidia" else BUSY_AMD
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    return busy_values(vendor, p.stdout)


def detect_vendor() -> str:
    """The box's card tool: rocm-smi before nvidia-smi (a box has one or the other), 'none' when it has
    neither (the run goes on without busy figures)."""
    if shutil.which("rocm-smi"):
        return "amd"
    if shutil.which("nvidia-smi"):
        return "nvidia"
    return "none"


class BusySampler:
    """The per-card busy % during one request: a thread sampling every `interval` seconds until stopped."""

    def __init__(self, vendor: str, interval: float = 1.0):
        self.vendor, self.interval = vendor, interval
        self._stop = threading.Event()
        self._thread = None
        self.samples = []            # (monotonic t, [busy per card] | None)

    def _loop(self):
        while not self._stop.is_set():
            self.samples.append((time.monotonic(), busy_sample(self.vendor)))
            self._stop.wait(self.interval)

    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> list:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=20)
        return self.samples

    @staticmethod
    def averages(samples: list) -> list | None:
        """Per-card mean busy % over the samples that carry it (None when no sample answered; a card missing
        from some samples averages over the ones it is in, None when missing from all)."""
        per = {}
        for _t, vals in samples:
            if not vals:
                continue
            for i, v in enumerate(vals):
                per.setdefault(i, []).append(v)
        if not per:
            return None
        out = []
        for i in range(max(per) + 1):
            out.append(round(statistics.mean(per[i]), 1) if per.get(i) else None)
        return out


def ctx_messages(n_tokens: int, max_tokens: int, measure):
    """The long-context conversation of (as close to) n_tokens tokens as the server's /tokenize gets -
    park_build's builder, sized with THIS request's reply cap (its MAX_TOKENS is a module constant: set for
    the call, restored after, so the cap leaves room for max_tokens and not for park.sh's 16).  Returns
    (messages, measured count)."""
    old = park_build.MAX_TOKENS
    park_build.MAX_TOKENS = int(max_tokens)
    try:
        return park_build.build(int(n_tokens), "saguaro", CTX_QUESTION, "", measure)
    finally:
        park_build.MAX_TOKENS = old


def new_read(port: int, tokens: int, seed: str, reply_cap: int = 8):
    """A NEW prompt of (about) `tokens` tokens for one read (PLAN-speed-matrix-141's step 2: "reads at 2K
    and 8K with NEW prompts each time"): park_build's builder with `seed` - the seed rides in the reference
    line, so a different seed is a different prompt the server has never read (no cached-prefix read).
    Sized by the server's own /tokenize (park_build's secant solve), under the reply cap.  Returns
    (messages, measured token count)."""
    old = park_build.MAX_TOKENS
    park_build.MAX_TOKENS = int(reply_cap)
    try:
        return park_build.build(int(tokens), seed, CTX_QUESTION, "", park_build.measure_with_server(port))
    finally:
        park_build.MAX_TOKENS = old


def ms_per_step(facts: dict) -> float | None:
    """The step's milliseconds off a done line (the request's decode wall over its steps) - the plan's
    "ms a step"; None when the line reports no decode time or no steps."""
    if not facts or not facts.get("steps"):
        return None
    return round(facts["decode_ms"] / facts["steps"], 3)


def drafter_acc(facts: dict) -> dict | None:
    """The drafter's acceptance off a done line (the plan's "drafter acceptance"): offered, accepted, the
    accepted per step and the by-position figures, verbatim; None when the line reports none."""
    if not facts:
        return None
    return {"offered": facts["offered"], "accepted": facts["accepted"],
            "acc_per_step": facts["acc_per_step"], "pos": facts["pos"]}


def measure_prompt(srv, port: int, model: str, name: str, messages: list, max_tokens: int,
                   vendor: str, timeout: int) -> dict:
    """One solo request on a running arm: the wall time around it, the busy samples during it, and the
    engine's own done line for it out of the engine log (read from the mark taken before the ask).  Never
    raises: a failed ask lands in the row's "error", the caller's verdict reads it."""
    mark = cardrun.log_mark(srv.engine_log)
    sampler = BusySampler(vendor) if vendor != "none" else None
    if sampler is not None:
        sampler.start()
    t0 = time.monotonic()
    error, reply = None, None
    try:
        reply = cardrun.ask(port, {"model": model, "temperature": 0,
                                   "max_tokens": int(max_tokens), "messages": messages}, timeout=timeout)
    except Exception as e:                                   # the server's own answer included (AnswerError)
        error = f"{type(e).__name__}: {e}"
    wall = time.monotonic() - t0
    samples = sampler.stop() if sampler is not None else []
    row = {"prompt": name, "wall_s": round(wall, 2), "error": error,
           "samples": [[round(t - t0, 2), v] for t, v in samples],
           "busy_avg": BusySampler.averages(samples)}
    if reply is not None:
        got, finish, _ = cardrun.answer_of(reply)
        usage = reply.get("usage") or {}
        row["finish"] = finish
        row["completion_tokens"] = usage.get("completion_tokens")
        row["prompt_tokens"] = usage.get("prompt_tokens")
        row["answer_head"] = got[:80]
    line = last_done_line(cardrun.read_log(srv.engine_log, mark))
    row["done_line"] = line
    row["facts"] = parse_done_line(line) if line else None
    return row


def run_arm(label: str, draft: int, cfg: dict, out: Path, port: int, exe: str | None, prompts: list,
            ctx: dict, max_tokens: int, vendor: str, timeout: int) -> dict:
    """One arm: a test copy of `cfg` with its draft width and its own session folder, started on `port` with
    everything it writes under out/<label>, every prompt asked solo.  The long-context body is built on the
    FIRST arm's server (its /tokenize) and reused by the rest.  Raises on a dead load - main's verdict says
    which arm died."""
    arm_out = Path(out) / label
    arm_out.mkdir(parents=True, exist_ok=True)
    tc = cardrun.test_config(cfg, arm_out, port, exe=exe)
    tc["draft"] = int(draft)
    tc["session_dir"] = str(arm_out / "sessions")   # test_config rewrites QFN's --session-dir ARGUMENT; the
    sess = arm_out / "sessions"                     # host's session_dir is a config key it does not know
    if sess.is_dir():
        shutil.rmtree(sess)                         # (a re-run over the same --out must not read back the
    sess.mkdir(exist_ok=True)                       # previous arm's saved conversations)
    cfg_path = arm_out / "config.json"
    cfg_path.write_text(json.dumps(tc, indent=1), encoding="utf-8")
    srv = cardrun.CardServer(cfg_path, port, arm_out)
    arm = {"label": label, "draft": int(draft), "effective": None, "rows": []}
    try:
        srv.start()
        srv.wait_ready()
        arm["effective"] = effective_draft(srv.read_serve_log())
        if ctx.get("pending") and ctx["msgs"] is None:
            msgs, count = ctx_messages(ctx["tokens"], max_tokens, park_build.measure_with_server(port))
            ctx["msgs"], ctx["count"] = msgs, count
            prompts.append(("ctx", msgs))
            print(f"draft-measure: the {ctx['tokens']}-token body built ({count} tokens measured)", flush=True)
        model = cardrun.model_id(port)
        arm["model"] = model
        mc = None
        try:
            mc = int(cfg.get("max_context"))
        except (TypeError, ValueError):
            mc = None
        for name, msgs in prompts:
            if mc:
                pc, _mml = cardrun.tokenize_count(port, msgs)
                why = cardrun.context_guard(mc, pc, max_tokens)
                if why:
                    arm["rows"].append({"prompt": name, "wall_s": 0.0, "error": why, "samples": [],
                                        "busy_avg": None, "done_line": None, "facts": None})
                    continue
            arm["rows"].append(measure_prompt(srv, port, model, name, msgs, max_tokens, vendor, timeout))
            row = arm["rows"][-1]
            print(f"draft-measure:   {label} {name}: {row_line(row)}", flush=True)
    finally:
        srv.stop()
    return arm


def engine_tok_s(facts: dict) -> float | None:
    """Decode tokens/s from the done line's own totals (the request's tokens over its decode milliseconds);
    None when the line reports no decode time."""
    if facts.get("decode_ms", 0) and facts.get("tokens", 0):
        return facts["tokens"] / (facts["decode_ms"] / 1000.0)
    return None


def row_line(row: dict) -> str:
    """The one line a measured prompt prints: the engine's figures first, the wall time and the busy %
    beside them."""
    facts = row.get("facts")
    if not facts:
        return f"ERROR {row['error']}" if row.get("error") else "no engine done line"
    pos = " ".join(f"{d}:{ok}/{t}" for d, ok, t in (facts["pos"] or [])) or "none"
    ts = engine_tok_s(facts)
    wall = row.get("wall_s") or 0.0
    speed = f"{ts:.1f} tok/s engine" if ts is not None else "no engine tok/s"
    if wall > 0:
        speed += f", {facts['tokens'] / wall:.1f} tok/s wall"
    busy = row.get("busy_avg")
    busy_s = ("busy " + " ".join(f"{i}:{v}%" for i, v in enumerate(busy) if v is not None)) if busy else ""
    return (f"{facts['tokens']} tokens ({speed}), {facts['steps']} steps, "
            f"{facts['acc_per_step']:.2f} acc/verify, pos {pos}, "
            f"{facts['solo_steps']} solo steps: verify {facts['verify_ms']:.2f} ms/step, "
            f"draft {facts['draft_ms']:.2f} ms/step"
            + (f", {busy_s}" if busy_s else ""))


def arm_summary(arm: dict) -> str:
    """The arm's one-line evidence for the verdict: its width, the mean engine tok/s and the mean
    acceptance per verify over the prompts that produced a done line."""
    on = [r["facts"] for r in arm["rows"] if r.get("facts")]
    head = f"{arm['label']}: draft {arm['draft']}" + (f" eff {arm['effective']}" if arm["effective"] else "")
    if not on:
        return f"{head}: no engine lines"
    ts = [engine_tok_s(f) for f in on]
    ts = [t for t in ts if t is not None]
    acc = statistics.mean(f["acc_per_step"] for f in on)
    return (f"{head}: {statistics.mean(ts):.1f} tok/s, {acc:.2f} acc/verify" if ts
            else f"{head}: {acc:.2f} acc/verify")


def compare_over_off(arms: list) -> list:
    """Per ON arm and prompt: the tokens/s against the OFF arm's same prompt, the verify step time against
    the PLAIN step's (the OFF arm's verify ms/step - drafting widens the verify rows, so the comparison is
    the plan's "verify step time vs a plain step"), and the draft step time beside them.  Read off the same
    done lines; [] when no OFF arm ran (the tool always runs one, so only a failed arm leaves it empty)."""
    off = next((a for a in arms if a["draft"] == 0), None)
    if off is None:
        return []
    plain = {r["prompt"]: r["facts"] for r in off["rows"] if r.get("facts")}
    out = []
    for arm in arms:
        if arm["draft"] == 0:
            continue
        for row in arm["rows"]:
            f = row.get("facts")
            p = plain.get(row["prompt"])
            if not f or not p:
                continue
            ts, pts = engine_tok_s(f), engine_tok_s(p)
            out.append({"arm": arm["label"], "prompt": row["prompt"],
                        "tok_s": ts, "off_tok_s": pts,
                        "speedup": round(ts / pts, 3) if (ts and pts) else None,
                        "verify_ms": f["verify_ms"], "off_verify_ms": p["verify_ms"],
                        "draft_ms": f["draft_ms"]})
    return out


def verdict_of(arms: list) -> tuple:
    """(ok, the one-line evidence) from the arms' rows.  PASS: every prompt that fits the context answered
    with the engine's done line, the API's completion_tokens equal the line's tokens, an ON arm offered
    drafts and the OFF arm offered none.  The numbers ride along (arm_summary); a prompt that could not be
    measured fails with its reason - never silently passed."""
    bad, measured, total = [], 0, 0
    for arm in arms:
        for row in arm["rows"]:
            total += 1
            tag = f"{arm['label']} {row['prompt']}"
            if row.get("error"):
                bad.append(f"{tag}: {row['error']}")
                continue
            facts = row.get("facts")
            if facts is None:
                bad.append(f"{tag}: answered but the engine log holds no done line for it")
                continue
            ct = row.get("completion_tokens")
            if ct is not None and ct != facts["tokens"]:
                bad.append(f"{tag}: the API says {ct} tokens, the engine's line says {facts['tokens']}")
                continue
            if arm["draft"] > 0 and facts["offered"] <= 0:
                bad.append(f"{tag}: the arm drafts (width {arm['draft']}) but offered no drafts")
                continue
            if arm["draft"] == 0 and facts["offered"] != 0:
                bad.append(f"{tag}: the OFF arm offered {facts['offered']} drafts")
                continue
            measured += 1
    reasons, seen = [], set()                  # the same reason on every arm (a prompt that does not fit,
    for b in bad:                              # a dead load) is said once, under the first arm that hit it
        why = b.partition(": ")[2]
        if why not in seen:
            seen.add(why)
            reasons.append(b)
    line = "; ".join(arm_summary(a) for a in arms)
    line = f"{measured}/{total} measured; {line}"
    return (not bad, ("; ".join(reasons) + " | " + line) if bad else line)


def main(argv: list) -> int:
    a = cardrun.parse_common("draft_measure", argv, desc=__doc__, extra=[
        (["--max-tokens"], {"type": int, "default": 256, "help": "each prompt's answer cap"}),
        (["--ctx-tokens"], {"type": int, "default": 32768,
                            "help": "the long body's token size (0 skips it; built once per run via /tokenize)"}),
        (["--depths"], {"default": "auto",
                        "help": "'auto' = the sweep 1..the shipped arm's effective width; else '3' / '1-3' / '1,3,5'"}),
        (["--vendor"], {"default": "auto", "choices": ["auto", "nvidia", "amd", "none"],
                        "help": "the box's card tool for the busy %% (auto: rocm-smi, then nvidia-smi)"}),
        (["--timeout"], {"type": int, "default": 1800, "help": "each request's timeout, seconds"}),
    ])
    out = Path(a.out)
    if str(out) in ("", ".", ".."):
        print("--out wants a dedicated folder, not '%s'" % a.out, file=sys.stderr)
        return 2
    vendor = detect_vendor() if a.vendor == "auto" else a.vendor
    try:
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
        if not is_model_host(cfg):
            raise ValueError(f"this check is for the model host (a family served by saguaro-model); "
                             f"{a.config} is not one")
        exe = cardrun.test_exe(cfg)
        shipped = shipped_draft(cfg)
        if shipped is None:
            # no shipped arm to learn the drafter's width from: size the sweep up front, before any server
            # starts ('auto' has nothing to size from then - said here, not after an arm has run)
            _probe, _probe_err = sweep_runs(a.depths, None)
            if _probe_err:
                return cardrun.verdict(False, _probe_err)
        learned = None
        ctx = {"tokens": int(a.ctx_tokens), "msgs": None, "count": None, "pending": int(a.ctx_tokens) > 0}
        prompts = list(PROMPTS)
        arms = []
        print(f"draft-measure: config {a.config} on :{a.port}, exe {exe}, shipped draft {shipped}, "
              f"vendor {vendor}, out {out}", flush=True)

        def run(label: str, draft: int) -> dict:
            print(f"draft-measure: starting the '{label}' arm (draft {draft}) ...", flush=True)
            arm = run_arm(label, draft, cfg, out, a.port, exe, prompts, ctx, a.max_tokens, vendor, a.timeout)
            arms.append(arm)
            return arm

        # the base arms: off always (the baseline lands even when the sweep cannot be sized), the shipped
        # arm when the config ships one - its serve log's width is the drafter's effective max, which the
        # 'auto' sweep is sized from
        learned = None
        base = [("off", 0)] + ([("shipped", shipped)] if shipped else [])
        for label, draft in base:
            arm = run(label, draft)
            if label == "shipped":
                learned = arm["effective"]
                if learned is None:
                    learned = draft               # no serve-log line: the asked width is the best known
                    print("draft-measure: the serve log holds no 'drafts N' line; taking the asked width "
                          f"{draft} as the drafter's max", flush=True)
        # then the depth sweep - sized from --depths, or 1..learned, minus the width the shipped arm ran at
        sweep, err = sweep_runs(a.depths, learned)
        if err:
            return cardrun.verdict(False, err)
        for label, draft in sweep:
            run(label, draft)

        comparison = compare_over_off(arms)
        by_arm = {}
        for c in comparison:
            by_arm.setdefault(c["arm"], []).append(c)
        for label, cs in by_arm.items():
            parts = [f"{c['prompt']} "
                     + (f"{c['speedup']:.2f}x" if c["speedup"] is not None else "?")
                     + f" tok/s (verify {c['verify_ms']:.2f} vs {c['off_verify_ms']:.2f} plain ms/step, "
                     + f"draft {c['draft_ms']:.2f} ms/step)" for c in cs]
            print(f"draft-measure: {label} vs off: " + "; ".join(parts), flush=True)

        ok, line = verdict_of(arms)
        results = {"config": str(a.config), "port": a.port, "out": str(out), "exe": exe, "vendor": vendor,
                   "max_tokens": a.max_tokens, "ctx_tokens": a.ctx_tokens, "depths": a.depths,
                   "shipped": shipped, "learned_max": learned, "arms": arms,
                   "comparison": comparison, "verdict": {"ok": ok, "line": line}}
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
        print(f"draft-measure: results in {out / 'results.json'}", flush=True)
        return cardrun.verdict(ok, line)
    except Exception as e:
        return cardrun.verdict(False, f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    sys.exit(main(sys.argv))