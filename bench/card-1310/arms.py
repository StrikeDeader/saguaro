#!/usr/bin/env python3
"""bench/card-1310/arms.py - the 1.3.10 card batch's ARMS: what each load measures, how the prompts are built,
and what a measurement's figures are.  The request half needs a server (the manager's card box); the prompt
half and the figure arithmetic are CPU and are what --dry-run exercises.

    from arms import ARMS, build_prompts, run_arm, figures, agreement, kl_commands

The arms, exactly the plan's list (PLAN-card-prep-1310.md):

  read8k      an ~8K-token prompt read, 8 tokens written   -> the read's tok/s (prompt_per_second)
  read32k     a ~32K-token prompt read, 8 tokens written   -> the read's tok/s
  decode512   a solo 512-token greedy answer               -> the decode's tok/s (predicted_per_second)
  chats2      two chats at once (concurrent, different prompts) -> the total tok/s and each chat's own
  resumed     a resumed turn: turn 1, then the same conversation with a follow-up -> the TTFT
              (the turn record's first_token_ms) and the reused tokens the cache gave back
  (exactness) not a request of its own: the greedy answers' shas, compared across the arms of a port's
              off and on arms - byte equal for a port that claims exact, a first-difference report for one
              that does not (agreement), and the KL commands printed for the KL gate

The 12-15 runs' bugs (PLAN-card-runner-fixes2.md), on this side:
  * every rep sends a FRESH nonced prompt (rep_prompts): with --reps > 1 the read arm's rep 2+ used to
    re-send rep 1's saved conversation and measure the cache at 20-40K tok/s 'reads'; the nonce is a
    function of the rep (and the decode arm's run) alone, so the same rep of another load sends the SAME
    prompt and the exactness compare stays valid.  reused_counts / reused_check are the engine log's own
    '0 reused' assertion (the resumed arm's turn 2 - the request that MEASURES the reuse - the one
    allowed nonzero).
  * the decode arm answers --decode-reps times per run (default 3, run_batch's knob): fold_decode folds
    the n records into one - the MEDIAN decode_tps the row grades, every sample, min/max and the spread's
    percent riding with it (one 512-token answer is +-47 % on an unlocked card, the P40's two clock
    states).

Every request is greedy (temperature 0): the arms compare settings, and a sampled answer cannot be compared
byte for byte.

The prompts are deterministic and built from THIS tree's own text (docs/*.md then CHANGELOG.md, sorted -
the same source bench/hy4/make_prompts.py uses), so a re-run measures the same prompt and no model file,
no network and no GPU is needed to build them.  The token count is not assumed: the runner measures each
prompt through the server's own /tokenize (cardrun.tokenize_count - the server's template and tokenizer, the
same ones the request itself uses), rescales the slice once by the measured characters-per-token, and records
the count it actually sent.  A prompt that does not fit the config's context is refused BEFORE it is sent
(cardrun.context_guard: raise the context, never shrink it - a truncated prompt answers about something else).

The figures come from the answer's `timings` - serve/server.py's request_timings(), built from the engine's
own parsed DONE and carried on the answer in llama.cpp's names (prompt_per_second for the read,
predicted_per_second for the decode) - with the server's per-turn records (GET /metrics/turns?since=...) as
the source of the TTFT and the reused tokens, which the timings do not carry.  The engine log's DONE line is
the last fallback and wall time last of all; every figure's `src` says which source gave it, and the row
carries that, because the engine log's wording changes between releases (docs/BENCHMARKS.md).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import statistics
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# the corpus: this tree's own docs, then its CHANGELOG (docs/*.md then CHANGELOG.md, sorted - the same source
# bench/hy4/make_prompts.py uses); corpus_text() reads it
CHARS_PER_TOKEN = 4.0            # the first guess; the runner measures the real one and rescales once

# the arms, in the order the plan lists them.  `figure` is what the load's row reads out of the arm.
ARMS = (
    {"name": "read8k", "tokens": 8192, "max_new": 8, "figure": "read"},
    {"name": "read32k", "tokens": 32768, "max_new": 8, "figure": "read"},
    {"name": "decode512", "tokens": 0, "max_new": 512, "figure": "decode"},
    {"name": "chats2", "tokens": 0, "max_new": 256, "figure": "chats", "n": 2},
    {"name": "resumed", "tokens": 0, "max_new": 64, "figure": "ttft", "turns": 2},
)
ARM_NAMES = tuple(a["name"] for a in ARMS)

# the two chat prompts of the chats2 arm (different questions, so the two answers are not the same string)
CHAT_PROMPTS = (
    "Name the three parts of a transformer layer, in order, one line each.",
    "A user asks for a haiku about cold storage. Write it.",
)
# the resumed arm's two turns: a question, then a follow-up on the same conversation
RESUMED_TURN1 = "In one sentence, what does a KV cache do for a transformer's decode?"
RESUMED_TURN2 = "Now say in one sentence what it costs the decoder to keep it."
DECODE_PROMPT = ("Explain, in numbered steps, how a hash table works with collision handling and resizing. "
                 "Be thorough.")

# the words the filler draws on: a fixed list, so the filler is a function of its seed alone (the
# p40_repeatability.py lesson - the long prompts must be the same text on every run and every host)
WORDS = ("the read window rows expert cache prompt decode token batch slot layer expert router quant scale "
         "block matrix kernel warp shared memory pinned host device stream copy wait fence graph capture "
         "restore save session conversation turn record metrics latency throughput queue admit reclaim "
         "elastic resident spill lane cpu gpu vram ram context rope attention softmax norm weight bias "
         "activation gelu silu muladd dot product sum reduce scatter gather index key value query head "
         "draft verify accept reject speculate window bound policy adaptive tier warmup pin evict park").split()


# ------------------------------------------------------------------------------------------------ prompts
def corpus_text(root: Path = ROOT) -> str:
    """This tree's own docs then its CHANGELOG, sorted, as one text: the corpus the long prompts are cut
    from.  Deterministic, and it needs no model file."""
    parts = sorted((root / "docs").glob("*.md"))
    extra = root / "CHANGELOG.md"
    if extra.is_file():
        parts.append(extra)
    out = []
    for p in parts:
        try:
            out.append(p.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
    return "\n\n".join(out)


def filler(n_chars: int, seed: str) -> str:
    """About n_chars of fixed-seed words (the deterministic long body: the same text on every run)."""
    rng = random.Random(seed)
    out, got = [], 0
    while got < n_chars:
        w = rng.choice(WORDS)
        out.append(w)
        got += len(w) + 1
    return " ".join(out)


SUMMARIZE = "Summarize the passage above in one sentence."


def long_prompt(n_tokens: int, seed: str, question: str = SUMMARIZE, corpus: str | None = None) -> str:
    """A prompt of about n_tokens: this tree's own text then one instruction, so the answer is bounded and
    the read is the measurement.  The body is the corpus cut to n_tokens x CHARS_PER_TOKEN characters (the
    fixed-seed filler stands in for whatever the corpus does not carry), and the count is re-measured
    through /tokenize at run time (build_prompts)."""
    text = corpus if corpus is not None else corpus_text()
    chars = int(n_tokens * CHARS_PER_TOKEN)
    if len(text) >= chars:
        body = text[:chars]
    else:
        body = text + " " + filler(chars - len(text), seed)
    return f"Passage {seed}, about {n_tokens} tokens.\n{body}\n{question}"


# the two long prompts: their nominal token counts and their fixed seeds (the body is a function of the
# seed alone, so every run and every host cuts the same text)
LONG_PROMPTS = (("read8k", 8192, "card1310-read8k"), ("read32k", 32768, "card1310-read32k"))


def build_prompts(srv=None, port: int = 0) -> dict:
    """The batch's prompts: {name: messages}.  With a server the long prompts are measured and rescaled once
    so the count the row reports is the count sent; without one (the dry run) the nominal slice stands and
    the record says the count is unmeasured."""
    prompts = {
        "decode512": [{"role": "user", "content": DECODE_PROMPT}],
        "chat1": [{"role": "user", "content": CHAT_PROMPTS[0]}],
        "chat2": [{"role": "user", "content": CHAT_PROMPTS[1]}],
        "resumed1": [{"role": "user", "content": RESUMED_TURN1}],
    }
    corpus = corpus_text()
    for name, n, seed in LONG_PROMPTS:
        prompts[name] = [{"role": "user", "content": long_prompt(n, seed, corpus=corpus)}]
    if srv is not None:
        for name, n, seed in LONG_PROMPTS:
            prompts[name] = _rescale(port, prompts[name], n, seed, corpus)
    return prompts


def _rescale(port, messages, want_tokens, seed, corpus):
    """Measure the prompt through the server's /tokenize and rescale its body once by the measured
    characters-per-token, so the figure the row carries is the count actually sent.  A server that does not
    answer leaves the nominal slice (and the record says the count is unmeasured)."""
    import sys
    sys.path.insert(0, str(ROOT / "tools" / "card_tests"))
    import cardrun
    try:
        got, _max = cardrun.tokenize_count(port, messages)
    except Exception:
        return messages
    if got <= 0:
        return messages
    head = messages[0]["content"].split("\n", 1)[0]
    ratio = len(messages[0]["content"]) / float(got)
    chars = int(want_tokens * ratio)
    text = corpus if len(corpus) >= chars else corpus + " " + filler(chars - len(corpus), seed)
    return [{"role": "user", "content": f"{head}\n{text[:chars]}\n{SUMMARIZE}"}]


# the rep's nonce (the 12-15 lesson, bug 1): with --reps > 1 the read arm's rep 2+ re-sent rep 1's saved
# conversation and measured the cache at 20-40K tok/s 'reads'.  Every rep therefore sends a FRESH prompt:
# a unique nonce line at the VERY START of the prompt, so nothing the engine kept (the KV prefix, the
# conversation cache, the saved conversation) can match it.  The nonce is a function of the rep (and the
# decode arm's run) alone - NEVER of the load - so the same rep of another load sends the SAME prompt and
# the exactness compare across a port's off and on arms stays valid.
NONCE_PREFIX = "card1310-nonce"


def rep_prompts(prompts: dict, rep: int, run: int = 0) -> dict:
    """This rep's (and, for the decode arm's repeated answers, this run's) prompts: a deep copy with a
    unique nonce line at the very start of every prompt's first message.  The input is not touched."""
    tag = f"{NONCE_PREFIX} rep {rep} run {run}"
    out = {}
    for name, msgs in prompts.items():
        m = [dict(x) for x in msgs]
        m[0]["content"] = f"{tag}\n{m[0]['content']}"
        out[name] = m
    return out


# ------------------------------------------------------------------------------------------------ requests
def _post(port, body, timeout):
    import sys
    sys.path.insert(0, str(ROOT / "tools" / "card_tests"))
    import cardrun
    return cardrun.ask(port, body, timeout=timeout)


def _turns_after(srv, port, since):
    """The turn records the server answered since `since` (unix seconds) - the TTFT and the reused tokens."""
    import urllib.request
    url = f"http://127.0.0.1:{port}/metrics/turns?since={since:.3f}&limit=64"
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return json.loads(r.read()).get("turns") or []
    except Exception:
        return []


def figures(reply, turns=()):
    """One request's figures: the read's and decode's tok/s, the TTFT, the reused tokens, the answer's sha
    and each figure's source.  `timings` first (the server's parsed engine clock), the turn record for the
    TTFT and the reuse, wall time last."""
    tim = (reply or {}).get("timings") or {}
    text, finish, cached = _answer_of(reply)
    usage = (reply or {}).get("usage") or {}
    made = int(usage.get("completion_tokens") or 0)
    rec = {"sha": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], "tokens": made, "finish": finish,
           "cached_tokens": cached, "text": text}
    rps = tim.get("prompt_per_second") or (tim["prompt_n"] / (tim["prompt_ms"] / 1000.0)
                                          if tim.get("prompt_ms") and tim.get("prompt_n") else None)
    dtps = tim.get("predicted_per_second") or (tim["predicted_n"] / (tim["predicted_ms"] / 1000.0)
                                               if tim.get("predicted_ms") and tim.get("predicted_n") else None)
    if rps:
        rec["read_tps"], rec["read_src"] = round(float(rps), 1), "timings"
    if dtps:
        rec["decode_tps"], rec["decode_src"] = round(float(dtps), 2), "timings"
    if tim.get("prompt_n"):
        rec["prompt_tokens"] = int(tim["prompt_n"])
    if tim.get("cache_n") is not None:
        rec["cache_n"] = int(tim["cache_n"])
    for t in turns or ():
        if t.get("first_token_ms") is not None:
            rec["ttft_ms"] = t["first_token_ms"]
            rec["ttft_src"] = "turn-record"
        if t.get("reused_tokens") is not None:
            rec["reused_tokens"] = t["reused_tokens"]
        if t.get("read_tokens") is not None and "read_tps" not in rec:
            rt, rm = t.get("read_tokens"), t.get("read_ms")
            if rt and rm:
                rec["read_tps"], rec["read_src"] = round(rt / (rm / 1000.0), 1), "turn-record"
        if t.get("generated_tokens") and t.get("write_ms") and "decode_tps" not in rec:
            g, wm = t["generated_tokens"], t["write_ms"]
            if g > 1 and wm:
                rec["decode_tps"], rec["decode_src"] = round((g - 1) / (wm / 1000.0), 2), "turn-record"
    if "decode_tps" not in rec and made > 1 and rec.get("wall_s"):
        rec["decode_tps"], rec["decode_src"] = round((made - 1) / rec["wall_s"], 2), "wall"
    return rec


def _answer_of(reply):
    import sys
    sys.path.insert(0, str(ROOT / "tools" / "card_tests"))
    import cardrun
    return cardrun.answer_of(reply)


def run_arm(name, port, prompts, max_new, timeout=1800):
    """One arm against a running server.  Returns the arm's record: the figures per request, the wall time,
    and (chats2) the pair's total.  Raises on an HTTP error - a failed arm stops the load, its logs stay."""
    t0 = time.time()
    if name == "chats2":
        recs, walls = [], []
        threads = []

        def one(i):
            body = {"model": "m", "messages": prompts[f"chat{i + 1}"], "temperature": 0,
                    "max_tokens": max_new}
            s = time.time()
            r = _post(port, body, timeout)
            walls.append(time.time() - s)
            recs.append((i, figures(r, _turns_after(None, port, s))))

        for i in range(2):
            th = threading.Thread(target=one, args=(i,))
            th.start()
            threads.append(th)
        for th in threads:
            th.join()
        recs = [r for _i, r in sorted(recs)]
        wall = time.time() - t0
        total = sum(r["tokens"] for r in recs)
        return {"arm": name, "wall_s": round(wall, 1), "total_tokens": total,
                "total_tps": round(total / wall, 2) if wall > 0 else None,
                "requests": recs, "src": "timings"}
    if name == "resumed":
        body1 = {"model": "m", "messages": prompts["resumed1"], "temperature": 0, "max_tokens": max_new}
        s1 = time.time()
        r1 = _post(port, body1, timeout)
        first = figures(r1, _turns_after(None, port, s1))
        conv = list(prompts["resumed1"]) + [{"role": "assistant", "content": first["text"]},
                                            {"role": "user", "content": RESUMED_TURN2}]
        body2 = {"model": "m", "messages": conv, "temperature": 0, "max_tokens": max_new}
        s2 = time.time()
        r2 = _post(port, body2, timeout)
        second = figures(r2, _turns_after(None, port, s2))
        return {"arm": name, "wall_s": round(time.time() - t0, 1), "turn1": first, "turn2": second,
                "src": second.get("ttft_src") or "timings"}
    msgs = prompts.get(name) or prompts["decode512"]
    body = {"model": "m", "messages": msgs, "temperature": 0, "max_tokens": max_new}
    s = time.time()
    r = _post(port, body, timeout)
    rec = figures(r, _turns_after(None, port, s))
    rec["wall_s"] = round(time.time() - s, 1)
    return {"arm": name, "wall_s": round(time.time() - t0, 1), "request": rec,
            "src": rec.get("read_src") or rec.get("decode_src") or "wall"}


def fold_decode(recs: list) -> dict:
    """The decode arm's n records folded into ONE (bug 3: one 512-token answer is +-47 % on an unlocked
    card - the P40's two clock states): the MEDIAN decode_tps becomes the figure the row grades, and every
    sample rides with it - decode_samples, decode_median, decode_min, decode_max, decode_spread_pct (the
    spread's percent of the median) and decode_reps.  The first record's request keeps its sha and text:
    run 0's answer is the exactness compare's anchor (every load's run 0 sends the same prompt)."""
    samples = [(r.get("request") or {}).get("decode_tps") for r in recs]
    good = [s for s in samples if s is not None]
    folded = dict(recs[0])
    req = dict(folded.get("request") or {})
    folded["request"] = req
    folded["wall_s"] = round(sum(r.get("wall_s") or 0 for r in recs), 1)
    folded["decode_samples"] = samples
    req["decode_reps"] = len(recs)
    if good:
        med = statistics.median(good)
        req["decode_tps"] = round(med, 2)
        req["decode_samples"] = list(samples)
        req["decode_median"] = round(med, 2)
        req["decode_min"] = min(good)
        req["decode_max"] = max(good)
        req["decode_spread_pct"] = round((max(good) - min(good)) / med * 100.0, 2) if med else None
    return folded


def run_arms(names, port, prompts, max_new_of, rotate=0, timeout=1800, rep=0, decode_reps=1):
    """The load's arms, in the given order ROTATED by `rotate` (the interleave: docs/BENCHMARKING.md's
    rotate-the-order clause - a load's arms are not always run in the same order, so a drift over the load
    does not land on one arm every time).  Each arm's wall time is checked against the budget.  `rep` is
    the load's repetition this pass measures: every prompt it sends carries the rep's nonce
    (rep_prompts), so rep 2+ never re-reads rep 1's saved conversation (bug 1).  `decode_reps` (bug 3) is
    the decode arm's repeated answers: each a fresh nonced prompt (the run index is on the nonce, so run
    2+ is not a cache hit either), folded into ONE record - the median the row grades, every sample and
    the spread riding with it (fold_decode)."""
    order = list(names)
    if rotate:
        k = rotate % len(order)
        order = order[k:] + order[:k]
    out = []
    for name in order:
        if name == "decode512" and decode_reps > 1:
            recs = [run_arm("decode512", port, rep_prompts(prompts, rep, run), max_new_of(name),
                            timeout=timeout) for run in range(decode_reps)]
            out.append(fold_decode(recs))
        else:
            out.append(run_arm(name, port, rep_prompts(prompts, rep), max_new_of(name), timeout=timeout))
    return out


# the engine's own per-request line (engines/qfn/src/program/generate.cpp's "saguaro serve: prompt N
# tokens = R reused + ... read in ..."): the 20-40K tok/s 'reads' the nonce exists to prevent show up here
# as a large R.  Pure parsing - the load's engine log is read from the mark its rep started at.
REUSED_LINE = re.compile(r"saguaro serve: prompt \d+ tokens = (\d+) reused")


def reused_counts(log_text: str) -> list:
    """The reused count of every 'saguaro serve: prompt N tokens = R reused' line, in order."""
    return [int(m.group(1)) for m in REUSED_LINE.finditer(log_text or "")]


def reused_check(rep: int, counts: list, resumed: bool = False) -> str:
    """'' when the rep's engine-log lines carry no reuse the batch did not ask for, the words when they do
    (bug 1's assertion).  Every request of a rep sends a fresh nonced prompt, so every one must show
    0 reused - the ONE exception is the resumed arm's turn 2, the request that MEASURES the reuse, which
    may carry one nonzero.  A second nonzero is a rep re-reading a kept conversation: its figures are
    cache hits, not measurements, and the load must not report them."""
    allowed = 1 if resumed else 0
    bad = [c for c in counts if c > 0]
    if len(bad) > allowed:
        return (f"rep {rep}: the engine log shows {len(bad)} request(s) with reused > 0 {bad} and the "
                f"resumed arm's turn 2 accounts for at most {allowed} - a rep reused a kept conversation "
                f"(the 20-40K tok/s 'reads'); the figures are cache hits, not measurements")
    return ""


def reused_note(rep: int, counts: list, sent: bool) -> str:
    """'' except when a rep that SENT requests parsed ZERO lines from its engine-log slice: reused_check
    then passes vacuously and the '0 reused' assertion checked NOTHING - a release that rewords the line
    (this module's docstring warns the wording changes between releases), or an arm shape whose requests
    emit no per-request line.  The note says so in the record; the run still stands (the nonce - the real
    fix - is on the prompts either way, and reused_per_rep carries the empty list)."""
    if sent and not counts:
        return (f"rep {rep}: the engine log's '0 reused' line was not found - the assertion checked nothing "
                f"(the release may have reworded the line, or the arm shape emitted no per-request line)")
    return ""


# ------------------------------------------------------------------------------------------------ exactness
def agreement(off_text: str, on_text: str) -> dict:
    """Where two greedy answers first differ: the common prefix's length in characters and the two sides of
    the first difference.  Byte equal -> identical True (the port that claims exact is exact)."""
    n = min(len(off_text), len(on_text))
    i = 0
    while i < n and off_text[i] == on_text[i]:
        i += 1
    return {"identical": i == n and len(off_text) == len(on_text), "common_prefix": i,
            "off_at": off_text[i:i + 40], "on_at": on_text[i:i + 40]}


def exactness(off_recs, on_recs) -> dict:
    """A port's exactness over its arms: the greedy answers' shas must agree arm for arm.  `off_recs` /
    `on_recs` are {arm: record}.  Returns identical + the first arm that differs."""
    bad = []
    for arm in sorted(set(off_recs) & set(on_recs)):
        a, b = off_recs[arm], on_recs[arm]
        if a.get("sha") != b.get("sha"):
            bad.append({"arm": arm, **agreement(a.get("text", ""), b.get("text", ""))})
    return {"identical": not bad, "differs": bad, "arms": sorted(set(off_recs) & set(on_recs))}


def port_records(load_results, port_name, arm_of) -> dict:
    """{arm: record} for one port over the loads that carry it: the load's arms are folded into the arm's
    record (a load that carries the port twice - reps - keeps the last, and the row says the reps)."""
    out = {}
    for res in load_results:
        if port_name not in (res.get("load_ports") or []):
            continue
        for a in res.get("arms", []):
            if a["arm"] == "chats2":
                for i, r in enumerate(a.get("requests") or []):
                    out[f"chats2-{i + 1}"] = r
            elif a["arm"] == "resumed":
                out["resumed"] = a.get("turn2") or {}
                out["resumed-turn1"] = a.get("turn1") or {}
            else:
                out[a["arm"]] = a.get("request") or {}
    return out


# ------------------------------------------------------------------------------------------------ the KL gate
def kl_commands(cfg_base, cfg_on, set_path, out_dir, python=None) -> list:
    """The tools/qfn/kl.py lines for one port's KL gate (the ports that do NOT claim byte-equal answers):
    the prompt set built once, the engine run once per arm (the base config, and the copy with the port's
    switch on), then the comparison.  Printed with the row and run by --kl: the batch measures speed and
    agreement, the KL is the quality gate and needs the lead's own prompt set (tools/qfn/kl-set.json), so it
    is the manager's command, not a figure this batch invents."""
    py = python or os.environ.get("PYTHON") or "python3"
    kl = str(ROOT / "tools" / "qfn" / "kl.py")
    return [f"{py} {kl} build --out {set_path}",
            f"{py} {kl} run --config {cfg_base} --set {set_path} --out {out_dir}/base",
            f"{py} {kl} run --config {cfg_on} --set {set_path} --out {out_dir}/on",
            f"{py} {kl} compare {out_dir}/base {out_dir}/on --json {out_dir}/kl.json"]


def budget_check(wall_s, limit_s, label):
    """'' when a run stayed inside the plan's five minutes, the words when it did not (the row carries it:
    an over-budget figure is still a figure, but the manager must know the clocks drifted)."""
    if limit_s and wall_s and wall_s > limit_s:
        return (f"OVER BUDGET: {label} took {wall_s:.0f} s, over the plan's {limit_s / 60:.0f} min - the "
                f"clock lock or the box's load moved; re-run it or say so in the row")
    return ""