#!/usr/bin/env python3
"""bench/spec-pipe-ab/spec_pipe_ab.py - the spec_pipe A/B's helper (run.sh is the manager's entry point).

The A/B itself (PLAN-spec-pipe-default-check step 2, issue #17): should `spec_pipe` be ON by default for
two-card layer splits?  The tester's 2x P40 numbers (ref/issue-17-tester-results.md) say yes on that box;
this is the same set on ONE mangonel T4 pair (same socket), and the table it prints is the manager's
decision input.  Nothing here decides; it measures, gates the exactness, and prints.

What one arm-round is (run.sh drives the loop: fresh server per arm, arms rotated, 3 rounds):
  * a TEST COPY of the run config (tools/card_tests/cardrun.py: its own engine log and session folder
    under --out, no api_key, the TEST build's exe when SAGUARO_TEST_EXE names one) with the arm's ONE
    key over its "settings" block - off: spec_pipe false (written explicitly: after the default flip an
    unset key would mean ON); on: spec_pipe true - and SAGUARO_PIPED_MTP=1 over its env on BOTH arms,
    written explicitly so neither arm depends on the box's env (the pipe needs --batch-mtp, and on a
    grouped split that only survives with the piped-MTP env: generate.cpp's 7027 gate);
  * a fresh server on --port, one warm-up request (its engine summary line waited for, like
    tools/card_tests/p40_sweep.sh's - the first launches would otherwise land in the first measured
    request), then the loads, one at a time:
      code / file edit (1st send) / JSON / prose - one chat each, 512 tokens;
      writing at 30K and 60K context - one chat each over a filler prompt of that size, 256 tokens;
      4 chats - four at once (the pipe acts only while ONE conversation decodes alone, so this is the
      no-change control, as the issue's multi-chat totals were);
      8K and 32K prompt reads - filler prompts, 32 tokens (the read figure is the point);
    every request greedy (temperature 0) with thinking off ("reasoning_effort": "none", which the
    server turns into the template's enable_thinking false), and the tok/s figures are the ENGINE's own
    ("prompt N tokens = ... read in X ms (R tok/s), M generated in Y ms (D tok/s)", or the batch slot's
    two lines under --batch - the same parse p40_sweep.sh uses);
  * the short set: 100 questions one at a time (the tester's 620-question set - weekday, 4-digit
    products, lookups in a table, sums - has no script in bench/; 100 is the plan's fallback), built
    once by the `shortset` subcommand with their expected answers (fixed seed), asked greedily;
  * its answers' texts and the engine's facts (the on-arm MUST log "spec_pipe: ACTIVE" and a
    windows-ahead summary; a "not taken" line fails the arm with the engine's reason) into
    <out>/round-<r>/<arm>.json.

The `table` subcommand reads the rounds and prints ONE table like the tester's (medians, change %), the
exactness gate (every answer byte-identical off vs on, every round - a rejected guess rolls back, so the
tokens cannot move; the tester saw one 166K-context wording difference, so a difference here is SAID, not
buried), and a PASS/FAIL line: PASS rests on ACTIVE + windows started + identical text; the speed column
is the manager's decision input, not gated.

    ./bench/spec-pipe-ab/run.sh CFG.json                 # the manager runs this on the card box
    ./bench/spec-pipe-ab/spec_pipe_ab.py check --config CFG.json --port 8095
    ./bench/spec-pipe-ab/spec_pipe_ab.py shortset --out scratch/spec-pipe-ab/shortset.json
    ./bench/spec-pipe-ab/spec_pipe_ab.py run-arm --config CFG.json --arm on --round 1 --port 8095 --out DIR
    ./bench/spec-pipe-ab/spec_pipe_ab.py table --out scratch/spec-pipe-ab --rounds 3

Needs on the box: the model set up, the two cards free, the port free.  Everything it writes lands under
--out.  CPU-side this helper was written and checked without a GPU; the card run is the manager's.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "card_tests"))
import cardrun  # noqa: E402

# the start line the engine writes when the setting is on (generate.cpp's spec_pipe block) and the batch
# summary's window-ahead line - the same shapes tools/card_tests/spec_pipe_exact.py reads
START_RE = re.compile(r"saguaro generate: spec_pipe(?: is on but not taken - (.+)|: ACTIVE)")
SUMMARY_RE = re.compile(r"spec_pipe: (\d+) windows started ahead \((\d+) from copied text\), "
                        r"(\d+) kept \((\d+)%\)")
# the engine's own request summary (generate.cpp's serve loop) and the --batch slot's two lines, with the
# 8-group shape match_summary turns them into (tools/card_tests/p40_sweep.sh's parse, unchanged)
SUMMARY = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+)(?: of \d+)? read in ([\d.]+) ms \(([\d.]+) tok/s\), "
                     r"(\d+) generated in ([\d.]+) ms \(([\d.]+) tok/s\)")
BATCH_READ = re.compile(r"saguaro batch: slot (\d+) admitted beside the decoding slots: (\d+) prompt tokens "
                        r"\((\d+) reused\) read in ([\d.]+) ms")
BATCH_DONE = re.compile(r"saguaro batch: slot (\d+)'s answer done \([^)]*\): (\d+) generated in ([\d.]+) ms "
                        r"\(([\d.]+) tok/s\)")

DECODE_TOKENS = 512          # the four decode chats' answer cap
CTX_DECODE = 256             # the 30K/60K chats' answer cap
READ_DECODE = 32             # the prompt-read arm's answer cap (the read figure is the point)
CHATS4_DECODE = 256          # each of the four concurrent chats' answer cap
SHORT_ANSWER = 24            # the short set's answer cap (the answers are words and numbers)
SEED = 17                    # every generated prompt's seed: the same texts in every arm and round


def match_summary(text: str):
    """p40_sweep.sh's match_summary: the 8 groups (prompt, reused, read, read ms, read tok/s, generated,
    gen ms, decode tok/s) from the summary line, or from the batch slot's read + done lines."""
    m = SUMMARY.search(text)
    if m:
        return m.groups()
    d = BATCH_DONE.search(text)
    if not d:
        return None
    reads = [r for r in BATCH_READ.finditer(text, 0, d.start()) if r.group(1) == d.group(1)]
    if not reads:
        return None
    r = reads[-1]
    tok, reused, ms = int(r.group(2)), int(r.group(3)), float(r.group(4))
    rate = 1000.0 * (tok - reused) / ms if ms > 0 else 0.0
    return (str(tok), str(reused), str(tok - reused), r.group(4), "%.1f" % rate, d.group(2), d.group(3), d.group(4))


# ---------------------------------------------------------------- the prompts

# the filler pool: fixed sentences, the seeded shuffle picks the order and the number - the SAME generated
# text in every arm and round (the identity gate compares across arms, and a prompt that moved between
# arms would compare nothing)
_FILLER_POOL = [
    "The server keeps a warm cache of the model's weights so that a new request starts in milliseconds.",
    "A layer split sends the first layers to one card and the rest to another, passing the hidden state between them.",
    "Speculative drafting lets a small draft model propose several tokens which the large model then verifies.",
    "The window of rows that a verifier checks is bounded by the kernel's maximum verification width.",
    "Greedy decoding always takes the most likely next token, so the same prompt gives the same answer.",
    "A rolled-back guess window leaves the verifier's state exactly as it was before the guess ran.",
    "Prompt reads are bandwidth bound while decode steps are latency bound, and the two behave differently.",
    "The batch slot admits a conversation beside the decoding ones and hands its answer over when it ends.",
    "Clock locks hold the card at its maximum clocks so that one run is not measured in a resting state.",
    "The engine logs a summary line for every request with the read and decode rates it measured.",
    "Copied text is guessed from a long earlier match, which is why repeated files decode the fastest.",
    "The acceptance rate of the drafts is the driver of the gain: prose guesses wrong most often.",
    "A verdict gates every row and the bonus token, so a wrong guess can never change the answer.",
    "The session folder holds the saved conversations, and a test copy moves it under its own output folder.",
    "Two cards on the same socket pass the hand-off over PCIe without crossing the socket boundary.",
    "The expert cache holds the routed weights that do not fit on the cards, read from host memory or disk.",
    "A pipeline runs the next window on the first card while the second card finishes the current one.",
    "The quant's name says which parts of the model run at which precision, and the pack lists them.",
    "Health polling waits for the ready answer and stops at the failed page, never at a loading line.",
    "The test build's engine replaces the install's only through the environment's test-exe variable.",
]


def filler_sentences(target_tokens: int, port: int) -> list:
    """A deterministic list of filler sentences whose prompt tokenizes to at most target_tokens - 16
    (the binary search's bound: the server's own /tokenize, the same template the request uses)."""
    rng = random.Random(SEED)
    pool = _FILLER_POOL * 3
    rng.shuffle(pool)
    sentences = (pool * ((target_tokens // 40) + 2))[: 4 * (target_tokens // 40) + 40]

    def count(k: int) -> int:
        if k <= 0:
            return 0
        text = " ".join(sentences[:k])
        n, _ = cardrun.tokenize_count(port, [{"role": "user", "content": text}])
        return n

    lo, hi = 0, len(sentences)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count(mid) <= target_tokens - 16:
            lo = mid
        else:
            hi = mid - 1
    return sentences[:lo]


def chat_body(model: str, text: str, max_tokens: int) -> dict:
    """One greedy request, thinking off: temperature 0 and the server's effort word for no thinking
    (serve/server.py turns "reasoning_effort": "none" into the template's enable_thinking false, and a
    request's own effort overrides the run config's)."""
    return {"model": model, "temperature": 0, "reasoning_effort": "none", "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": text}]}


_EDIT_FILE = """\
def compute_totals(rows):
    totals = {}
    for row in rows:
        key = row["region"]
        value = row.get("value", 0)
        totals[key] = totals.get(key, 0) + value
    return totals


def format_totals(totals):
    lines = []
    for key in sorted(totals):
        lines.append("%s: %d" % (key, totals[key]))
    return "\\n".join(lines)


def process(data):
    totals = compute_totals(data)
    return format_totals(totals)
"""

LOAD_PROMPTS = {
    "code": "Write a Python function `lru_cache` that caches a function's results in a bounded dict "
            "(least-recently-used eviction, the cap given as an argument). Include a docstring and three "
            "example calls below it. Code only.",
    "file edit": "Here is a Python file:\n\n```python\n" + _EDIT_FILE + "```\n\nRename the function "
                 "`compute_totals` to `sum_by_region` everywhere in the file, including in its docstring "
                 "if it has one. Reply with the complete updated file only.",
    "json": 'Reply with ONLY a JSON object with the keys "name" (a string), "count" (an integer), '
            '"tags" (an array of five strings) and "items" (an array of ten objects, each with "id" (an '
            "integer) and \"label\" (a string)). No prose.",
    "prose": "In three paragraphs, explain how a serving box keeps many conversations fast at once: "
             "what the batch slots do, why a prompt read and a decode step behave differently, and what "
             "a layer split across two cards adds to the picture.",
}


def short_set(path: Path | None, n: int = 100) -> dict:
    """The tester's short-question set's shape at the plan's fallback size (bench/ carries no 620-question
    script): weekday, 4-digit products, lookups in a table in the prompt, sums - fixed seed, expected
    answers known, so `right` is counted, not eyeballed.  Built once (the `shortset` subcommand writes
    it), asked identically in every arm and round."""
    if path and Path(path).is_file():
        return json.loads(Path(path).read_text(encoding="utf-8"))
    rng = random.Random(SEED)
    questions = []
    per = n // 4
    names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    for i in range(per):                                   # weekday
        month, day = rng.randint(1, 12), rng.randint(1, 28)
        year = rng.randint(2026, 2027)
        want = names[datetime.date(year, month, day).weekday()]
        questions.append({"kind": "weekday",
                          "text": f"What day of the week is {year}-{month:02d}-{day:02d}? Answer with the "
                                  f"day's name only.",
                          "answer": want})
    for i in range(per):                                   # 4-digit products
        a, b = rng.randint(1000, 9999), rng.randint(1000, 9999)
        questions.append({"kind": "product", "text": f"What is {a} * {b}? Answer with the number only, "
                                                     f"no separators.", "answer": str(a * b),
                          "answer_alt": f"{a * b:,}"})
    table = [f"row_{k:04d}: {rng.choice('alpha bravo charlie delta echo foxtrot'.split())}-{rng.randint(100, 999)}"
             for k in range(400)]                          # lookups in a ~6K-token table
    for i in range(per):
        row = rng.randrange(400)
        value = table[row].split(": ", 1)[1]
        questions.append({"kind": "lookup",
                          "text": "Here is a table:\n" + "\n".join(table) +
                                  f"\n\nWhat is the value of row_{row:04d}? Answer with the value only.",
                          "answer": value})
    for i in range(per):                                   # sums
        nums = [rng.randint(100, 9999) for _ in range(20)]
        questions.append({"kind": "sum", "text": "Add these numbers: " + " + ".join(map(str, nums)) +
                          ". Answer with the number only, no separators.", "answer": str(sum(nums)),
                          "answer_alt": f"{sum(nums):,}"})
    rng.shuffle(questions)
    return {"n": len(questions), "table": table, "questions": questions}


def right_of(q: dict, answer: str) -> bool:
    a = answer.strip().lower()
    alt = q.get("answer_alt") or ""
    return q["answer"].lower() in a or (bool(alt) and alt.lower() in a)


# ---------------------------------------------------------------- check

def cmd_check(a) -> int:
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    bad = []
    if cardrun.family_of(cfg) != "qfn":
        bad.append(f"the config runs {cardrun.family_of(cfg)}, not the Qwen engine (spec_pipe is qfn's)")
    gpus = cfg.get("gpu") or [0]
    if len(gpus) != 2:
        bad.append(f"the config names {len(gpus)} GPU(s): the pipe needs a TWO-card layer split (gpu [0, 1] "
                   f"or the box's two cards of one pair)")
    args = cfg.get("args") or []
    if "--mtp" not in args:
        bad.append("the config's args carry no --mtp (the pipe's window is made of MTP drafts)")
    spec = 0
    if "--spec" in args and args.index("--spec") + 1 < len(args):
        try:
            spec = int(args[args.index("--spec") + 1])
        except ValueError:
            pass
    if spec < 2:
        bad.append(f"--spec is {spec or 'absent'}: the pipe needs --spec 2 or more")
    parallel = cfg.get("parallel")
    if not isinstance(parallel, int) or parallel < 2 or parallel % 2:
        bad.append(f'"parallel" is {parallel!r}: the two groups need an even parallel of 2 or more '
                   f"(the auto groups take the most divisor of --batch up to one per card)")
    env = cfg.get("env") or {}
    if str(env.get("SAGUARO_PIPED_MTP", "")) != "1":
        bad.append('the config\'s env has no SAGUARO_PIPED_MTP=1: on a grouped split that is what keeps '
                   "--batch-mtp alive (generate.cpp's groups gate), and the pipe needs --batch-mtp - the "
                   "run-arm writes it on both arms anyway, but the box's own config should carry it")
    if cardrun.port_pids(a.port):
        bad.append(f"port {a.port} is still held: {cardrun.port_pids(a.port)}")
    for line in bad:
        print(f"check: FAIL - {line}", file=sys.stderr)
    if not bad:
        print(f"check: ok - two-card layer split, parallel {parallel}, --spec {spec}, --mtp, "
              f"SAGUARO_PIPED_MTP=1, port {a.port} free")
    return 1 if bad else 0


# ---------------------------------------------------------------- one arm-round

def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _ask(port: int, model: str, text: str, max_tokens: int):
    """(the answer text, its finish reason).  The engine's summary line is waited for by the caller."""
    reply = cardrun.ask(port, chat_body(model, text, max_tokens))
    got, finish, _ = cardrun.answer_of(reply)
    return got, finish


def _wait_summary(elog: Path, off: int, what: str, limit: int = 1800):
    """p40_sweep.sh's wait_summary: the engine writes its summary AFTER the answer went out."""
    until = time.time() + limit
    while time.time() < until:
        if _size(elog) > off:
            g = match_summary(cardrun.read_log(elog, off))
            if g:
                time.sleep(0.5)
                return g
        time.sleep(0.5)
    raise RuntimeError(f"no engine summary line for the {what} request: its log line does not match the "
                       f"expected shape (the figures would be read from the wrong request, so the run stops)")


def run_arm(a) -> int:
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    exe = cardrun.test_exe(cfg)
    # the test copy: the arm's ONE key over the settings block (off written explicitly - after the default
    # flip an unset key means ON), SAGUARO_PIPED_MTP=1 over the env on BOTH arms (explicit: neither arm
    # depends on the box's env)
    run_cfg = json.loads(json.dumps(cfg))
    settings = dict(run_cfg.get("settings") or {})
    settings["spec_pipe"] = a.arm == "on"
    run_cfg["settings"] = settings
    run_env = dict(run_cfg.get("env") or {})
    run_env["SAGUARO_PIPED_MTP"] = "1"
    run_cfg["env"] = run_env
    tc = cardrun.test_config(run_cfg, out, a.port, exe=exe)
    tc_path = out / "config.json"
    tc_path.write_text(json.dumps(tc, indent=1), encoding="utf-8")
    sessions = out / "sessions"
    if sessions.is_dir():
        import shutil
        shutil.rmtree(sessions)
    sessions.mkdir(exist_ok=True)

    short = short_set(Path(a.shortset))
    srv = cardrun.CardServer(tc_path, a.port, out, python=a.python)
    loads, short_out, facts = {}, {}, {"exe": exe, "arm": a.arm, "round": a.round, "port": a.port}
    try:
        srv.start()
        srv.wait_ready()
        model = cardrun.model_id(a.port)
        elog = out / "engine.log"

        start = START_RE.search(srv.read_engine_log())
        facts["active"] = bool(start and start.group(1) is None)
        facts["not_taken"] = start.group(1) if start else None
        facts["no_start_line"] = start is None
        if a.arm == "on" and not facts["active"]:
            raise RuntimeError(f"the pipe did not run: spec_pipe is on but "
                               f"{'not taken - ' + facts['not_taken'] if start else 'the start line is absent'} "
                               f"(the pipe needs a two-card split: --batch 2 or more in two groups, one "
                               f"stage pair, --batch-mtp alive)")

        # the warm-up: the first launches and the routers' first reads, its own summary line waited for
        off = _size(elog)
        _ask(a.port, model, "A/B warm-up.", 16)
        _wait_summary(elog, off, "warm-up")

        def measured(name: str, text: str, max_tokens: int):
            off = _size(elog)
            got, finish = _ask(a.port, model, text, max_tokens)
            g = _wait_summary(elog, off, name)
            loads[name] = {"decode": float(g[7]), "read": float(g[4]), "generated": int(g[5]),
                           "prompt_tokens": int(g[0]), "finish": finish, "text": got}

        for name in ("code", "file edit", "json", "prose"):
            measured(name, LOAD_PROMPTS[name], DECODE_TOKENS)

        for ctx in (30000, 60000):
            sentences = filler_sentences(ctx, a.port)
            text = " ".join(sentences) + "\n\nIn one paragraph, summarize the passage above."
            pc, _ = cardrun.tokenize_count(a.port, [{"role": "user", "content": text}])
            why = cardrun.context_guard(max_context_of(tc), pc, CTX_DECODE)
            if why:
                raise RuntimeError(f"the {ctx // 1000}K arm: {why}")
            measured(f"{ctx // 1000}k ctx", text, CTX_DECODE)

        # the four chats at once: the no-change control (the pipe acts only while one conversation decodes
        # alone).  The figure is the engine's own per-slot decode tok/s summed over the four done lines;
        # the fallback (sum of the answers' tokens over the wall) is said when the lines are not all there.
        prompts4 = [f"In two sentences, explain what {thing} is." for thing in
                    ("a KV cache", "a draft model", "a layer split", "a batch slot")]
        t0 = time.monotonic()
        off = _size(elog)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            replies = list(ex.map(lambda p: cardrun.ask(a.port, chat_body(model, p, CHATS4_DECODE)), prompts4))
        wall = time.monotonic() - t0
        done = BATCH_DONE.findall(cardrun.read_log(elog, off))
        texts4 = []
        for reply in replies:
            got, finish, _ = cardrun.answer_of(reply)
            texts4.append(got)
            if not got:
                raise RuntimeError(f"the 4-chats arm answered empty (finish {finish})")
        if len(done) == 4:
            total = sum(float(d[3]) for d in done)
            how = "engine per-slot tok/s summed"
        else:
            total = sum(int((r.get("usage") or {}).get("completion_tokens") or 0) for r in replies) / wall
            how = f"wall fallback ({len(done)} of 4 done lines in the log)"
        loads["4 chats"] = {"decode": total, "read": None, "finish": "ok", "text": texts4, "how": how}

        for ctx in (8192, 32768):
            sentences = filler_sentences(ctx, a.port)
            text = " ".join(sentences) + "\n\nReply with the word DONE."
            pc, _ = cardrun.tokenize_count(a.port, [{"role": "user", "content": text}])
            why = cardrun.context_guard(max_context_of(tc), pc, READ_DECODE)
            if why:
                raise RuntimeError(f"the {ctx // 1024}K read arm: {why}")
            measured(f"{ctx // 1024}k read", text, READ_DECODE)

        # the short set: one at a time (the pipe acts only while one conversation decodes alone), greedy
        right, answers = 0, []
        for q in short["questions"]:
            got, _ = _ask(a.port, model, q["text"], SHORT_ANSWER)
            answers.append(got)
            right += 1 if right_of(q, got) else 0
        short_out = {"right": right, "total": len(short["questions"]), "texts": answers}

        log = srv.read_engine_log()
        summary = SUMMARY_RE.search(log)
        facts["summary"] = ({"launched": int(summary.group(1)), "copy": int(summary.group(2)),
                             "kept": int(summary.group(3)), "pct": int(summary.group(4))}
                            if summary else None)
        if a.arm == "on":
            s = facts["summary"]
            if not s:
                raise RuntimeError("the on-run logged ACTIVE but its log has no window-ahead summary line: "
                                   "nothing proves a window actually started ahead")
            if s["launched"] == 0:
                raise RuntimeError("the on-run started no window ahead: the conversations never decoded "
                                   "alone on the split while the run asked, so the answers prove nothing")
    finally:
        srv.stop()

    facts["short"] = short_out
    result = {"facts": facts, "loads": loads}
    (out / f"round-{a.round}-{a.arm}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    s = facts["summary"]
    print(f"run-arm {a.arm} round {a.round}: done - short set {short_out['right']}/{short_out['total']}"
          + (f", windows ahead {s['launched']} ({s['copy']} copy), kept {s['kept']} ({s['pct']}%)" if s else ""))
    return 0


def max_context_of(args: list) -> int:
    for flag in ("--max-context", "--ctx"):
        if flag in args and args.index(flag) + 1 < len(args) and str(args[args.index(flag) + 1]).isdigit():
            return int(args[args.index(flag) + 1])
    return 32768


# ---------------------------------------------------------------- the table

LOAD_ORDER = ["code", "file edit", "json", "prose", "30k ctx", "60k ctx", "4 chats", "8k read", "32k read"]
LOAD_LABEL = {"code": "code, 1 chat", "file edit": "file edit, 1st send", "json": "JSON", "prose": "prose",
              "30k ctx": "writing at 30K context", "60k ctx": "writing at 60K context",
              "4 chats": "4 chats, total", "8k read": "8K read", "32k read": "32K read"}


def cmd_table(a) -> int:
    out = Path(a.out)
    rounds = range(1, a.rounds + 1)
    per = {}                                        # (round, arm) -> the run's result
    for r in rounds:
        for arm in ("off", "on"):
            p = out / f"round-{r}" / arm / f"round-{r}-{arm}.json"
            if not p.is_file():
                print(f"table: FAIL - missing {p} (the run did not finish; rerun run.sh)", file=sys.stderr)
                return 1
            per[(r, arm)] = json.loads(p.read_text(encoding="utf-8"))

    bad, lines = [], []
    on_facts = [per[(r, "on")]["facts"] for r in rounds]
    if not all(f.get("active") for f in on_facts):
        bad.append("the on arm did not log ACTIVE in every round")
    else:
        lines.append("the on arm logged ACTIVE in every round")
    launched = [f.get("summary", {}).get("launched", 0) if f.get("summary") else 0 for f in on_facts]
    if all(l > 0 for l in launched):
        lines.append("windows started ahead every round: " + ", ".join(str(x) for x in launched))
    else:
        bad.append(f"the on arm started no window ahead in some round ({launched})")

    # the exactness gate: every answer byte-identical off vs on, every round
    differs = []
    for r in rounds:
        off_l, on_l = per[(r, "off")]["loads"], per[(r, "on")]["loads"]
        for name in LOAD_ORDER:
            t_off, t_on = off_l[name]["text"], on_l[name]["text"]
            if isinstance(t_off, list):
                same = t_off == t_on
            else:
                same = hashlib.sha256(t_off.encode()).hexdigest() == hashlib.sha256(t_on.encode()).hexdigest()
            if not same:
                differs.append(f"round {r} {name}")
        so, sn = per[(r, "off")]["facts"]["short"], per[(r, "on")]["facts"]["short"]
        if so["texts"] != sn["texts"]:
            n = sum(1 for x, y in zip(so["texts"], sn["texts"]) if x != y)
            differs.append(f"round {r} short set ({n} of {so['total']} answers differ)")
    if differs:
        bad.append("the text differs between the arms: " + "; ".join(differs) +
                   " - a rejected guess rolls back, so the tokens cannot move")
    else:
        lines.append("the text identical on vs off in every round, every load and every short answer")
    # the same arm across rounds: said, not gated (1.3.11 without the pipe has also given two texts on a
    # 30K prompt - ref/issue-17-tester-results.md)
    for arm in ("off", "on"):
        for name in ("30k ctx", "60k ctx"):
            texts = [per[(r, arm)]["loads"][name]["text"] for r in rounds]
            if len(set(texts)) > 1:
                lines.append(f"said: the {arm} arm's {name} answer was not the same text in all rounds "
                             f"(the pipe off/on both show it on some boxes)")

    def med(name: str, arm: str, key: str = "decode"):
        vals = [per[(r, arm)]["loads"][name][key] for r in rounds]
        vals = [v for v in vals if v is not None]
        return statistics.median(vals) if vals else None

    print(f"spec-pipe A/B: {a.config or ''} rounds {a.rounds}, medians, greedy, thinking off, "
          f"exe {on_facts[0].get('exe')}")
    print()
    print("| test | off | on | change |")
    print("|---|---|---|---|")
    for name in LOAD_ORDER:
        # the read arms' figure is the prompt-read tok/s (the tester's read rows), the rest the decode
        key = "read" if name.endswith("read") else "decode"
        o, n = med(name, "off", key), med(name, "on", key)
        if o is None or n is None:
            print(f"| {LOAD_LABEL[name]} | - | - | - |")
            continue
        pct = (n - o) / o * 100.0 if o else 0.0
        print(f"| {LOAD_LABEL[name]} | {o:.1f} | {n:.1f} | {pct:+.0f}% |")
    right_off = statistics.median([per[(r, "off")]["facts"]["short"]["right"] for r in rounds])
    right_on = statistics.median([per[(r, "on")]["facts"]["short"]["right"] for r in rounds])
    total = per[(1, "on")]["facts"]["short"]["total"]
    print(f"| short set ({total} questions, right) | {right_off:.0f} | {right_on:.0f} | - |")
    print()
    for line in lines:
        print("  " + line)
    for r in rounds:                                # the per-round spread, under the table like the tester's note
        row = []
        for arm in ("off", "on"):
            row.append(f"{arm}: " + ", ".join(
                f"{per[(r, arm)]['loads'][name]['decode']:.1f}" for name in ("code", "json", "prose")))
        print("  round %d decode (code, json, prose) - %s" % (r, " | ".join(row)))
    return cardrun.verdict(not bad, "; ".join(bad + lines) if bad else
                           "; ".join(lines) + "; the speed column is the manager's decision input")


def cmd_shortset(a) -> int:
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    s = short_set(None, a.n)
    path.write_text(json.dumps(s, indent=1), encoding="utf-8")
    print(f"shortset: {len(s['questions'])} questions with expected answers -> {path}")
    return 0


def main(argv: list) -> int:
    ap = argparse.ArgumentParser(prog="bench/spec-pipe-ab/spec_pipe_ab.py", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="the config's shape for the A/B")
    c.add_argument("--config", required=True)
    c.add_argument("--port", type=int, default=8095)
    c.set_defaults(fn=cmd_check)
    r = sub.add_parser("run-arm", help="one fresh server, one arm, one round of loads")
    r.add_argument("--config", required=True)
    r.add_argument("--arm", choices=("off", "on"), required=True)
    r.add_argument("--round", type=int, required=True)
    r.add_argument("--port", type=int, default=8095)
    r.add_argument("--out", required=True)
    r.add_argument("--shortset", default=None)
    r.add_argument("--python", default=None)
    r.set_defaults(fn=run_arm)
    t = sub.add_parser("table", help="the one table from the finished rounds")
    t.add_argument("--out", required=True)
    t.add_argument("--rounds", type=int, default=3)
    t.add_argument("--config", default=None)
    t.set_defaults(fn=cmd_table)
    s = sub.add_parser("shortset", help="build the short-question set once")
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=100)
    s.set_defaults(fn=cmd_shortset)
    a = ap.parse_args(argv[1:])
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main(sys.argv))