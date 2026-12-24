#!/usr/bin/env python3
"""tools/card_tests/burst_edit_ab.py - the burst-edit card A/B (PLAN-burst-edit step 3, the protocols in
docs/design/burst-edit.md 3-4): on one box, an agent-style edit set asked of four arms of the burst switches -
off / burst-a (SAGUARO_BURST_EDIT) / +wide (SAGUARO_BURST_WIDE) / +bet (SAGUARO_BURST_BET) - reading the
engine's own numbers out of its log.

    ./tools/card_tests/burst_edit_ab.py CONFIG --port 8091 --make-corpus scratch/burst-edit/corpus.jsonl
    ./tools/card_tests/burst_edit_ab.py CONFIG --port 8091 --corpus scratch/burst-edit/corpus.jsonl [--reps 2]

Every switch is set EXPLICITLY per arm (=1 on, =0 off, never unset - the p40_sweep lesson), one engine start per
arm per rep (the switches are read at start), and the arm order rotates per rep so a warming card cannot favour
an arm.  The metrics are the engine's own: the solo serve line's decode tok/s and "drafts accepted A of B"
(engines/qfn/src/program/generate.cpp:28634-28639, on the engine's stderr, which IS the log - serve/server.py:1773;
the stdout DONE lines are consumed in-process and never reach it).  Tokens-per-round is not in any log line (the
per-round SAGUARO_SPEC_TRACE is the bench loop's, generate.cpp:29723-29735); the acceptance rate is the proxy.

Gates (docs/design/burst-edit.md 4):
  EXACTNESS - every arm's answers byte-identical to the off arm's, per rep: the burst switches only choose which
              window verifies and verification is exact for any width, so any diff FAILs and names the entry;
  FIRED     - the widest arm accepted strictly more drafts than off did (a run where the burst never fired says
              so and FAILs - the burst-b2 script's "never traces T > 8" rule);
  ANSWERED  - every entry answered to a natural stop (finish "stop") in every arm.
SPEED is reported, never required: per arm the summed decode tok/s and the per-entry deltas against off (a burst
that is correct but slower still passes the gate; whether it wins is the number the manager grades - the
dflash_vs_mtp.py precedent).

Preflight refuses before any engine starts: a non-QFN config; --batch / --pipeline-windows in the args (the wide
cap and the bet are solo-only - wide_window_cap, generate.cpp:3119-3123, docs/design/burst-b2.md 2); --spec
below 2 or absent (no verify window, no burst); --suffix-draft 0 (the lookup cannot propose).  SAGUARO_TEST_EXE
names the test build as always (cardrun).

The corpus: --corpus FILE.jsonl (one request per line: {"name", "messages", "max_new"}), or --make-corpus FILE
writes the starter set the plan names - a doc edit, a YAML edit, a prose redline, a template fill, a small
edit_file-style hunk and a 32K-context edit - each entry's history carrying the file text verbatim (the
lookup's run) and then asking for the edit, so the re-emit is the burst.  The filler is deterministic (a
seeded shuffle of a fixed sentence pool), so every box gets the same corpus; replace it with a redaction of
real agent traffic when Ken has one (docs/design/burst-edit.md open question 2).

Exit: 0 the run passed its gates, 1 a gate failed, 2 a bad shape / config / corpus.
"""
from __future__ import annotations

import json
import random
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cardrun                     # noqa: E402

# the four arms, in the order the design names them; every switch explicit in every arm (the p40_sweep lesson)
ARMS = ("off", "a", "w", "aw")
ARM_ENV = {
    "off": {"SAGUARO_BURST_EDIT": "0", "SAGUARO_BURST_WIDE": "0", "SAGUARO_BURST_BET": "0"},
    "a":   {"SAGUARO_BURST_EDIT": "1", "SAGUARO_BURST_WIDE": "0", "SAGUARO_BURST_BET": "0"},
    "w":   {"SAGUARO_BURST_EDIT": "1", "SAGUARO_BURST_WIDE": "1", "SAGUARO_BURST_BET": "0"},
    "aw":  {"SAGUARO_BURST_EDIT": "1", "SAGUARO_BURST_WIDE": "1", "SAGUARO_BURST_BET": "1"},
}
ARM_DESC = {"off": "burst off (the three switches = 0)", "a": "burst-a (SAGUARO_BURST_EDIT)",
            "w": "burst-a + wide (SAGUARO_BURST_WIDE)", "aw": "burst-a + wide + bet (SAGUARO_BURST_BET)"}

# the engine's per-request serve line (generate.cpp:28634-28639, stderr -> the log): the decode tok/s and the
# drafts accepted/offered.  The read part's "X of Y" (a cancelled mid-read, #471) and the moved-to-a-slot note
# (a batch config - refused at preflight, but the line shape is pinned here) are tolerated.
SERVE_RE = re.compile(
    r"saguaro serve: prompt (?P<prompt>\d+) tokens = (?P<reused>\d+) reused \+ (?P<read>\d+)"
    r"(?: of (?P<readof>\d+))? read in (?P<pms>\d+) ms \((?P<pts>[\d.]+) tok/s\), "
    r"(?P<gen>\d+) generated in (?P<dms>\d+) ms \((?P<dts>[\d.]+) tok/s\)"
    r"(?: \(the first token only: batch slot (?P<moved>\d+) writes the rest\))?"
    r", drafts accepted (?P<acc>\d+) of (?P<off>\d+), (?P<ckpt>\d+) checkpoints"
    r"(?: \(cancelled\))?")
# the batch slot's counterpart (generate.cpp:15971-15974), for a config that moved turns into slots anyway
BATCH_RE = re.compile(
    r"saguaro batch: slot (?P<slot>\d+)'s answer done \((?P<fin>\w+)\): (?P<gen>\d+) generated in "
    r"(?P<dms>[\d.]+) ms \((?P<dts>[\d.]+) tok/s\), drafts accepted (?P<acc>\d+) of (?P<off>\d+)")


def arg_value(args: list, flag: str):
    """The value the args give `flag` (the next word when it is not another flag), or None.  The engine parses
    its args in a sequential if/else chain, so a flag listed twice takes its LAST value - this matches that."""
    for i in range(len(args) - 1, -1, -1):
        if str(args[i]) == flag:
            if i + 1 < len(args) and not str(args[i + 1]).startswith("-"):
                return str(args[i + 1])
            return None
    return None


def preflight(cfg: dict) -> list:
    """Why this config cannot run the A/B (empty = it can): the burst switches arm in the solo serial serve
    path only, and the lookup needs a verify window and a suffix drafter."""
    bad = []
    if cardrun.family_of(cfg) != "qfn":
        bad.append(f"this check is for the QFN engine; {cfg.get('exe', '?')} is family {cardrun.family_of(cfg)}")
    args = [str(a) for a in (cfg.get("args") or [])]
    for flag in ("--batch", "--pipeline-windows"):
        if flag in args:
            bad.append(f"{flag} is in the config's args: the wide cap and the bet are solo-only "
                       f"(wide_window_cap, generate.cpp:3119-3123) - the arms would measure off against off")
    spec = arg_value(args, "--spec")
    if spec is None:
        bad.append("the config has no --spec: without a verify window there is no burst to measure")
    elif not spec.isdigit() or int(spec) < 2:
        bad.append(f"--spec {spec} is below 2: the burst switches need a speculative window (wide_window_cap's rule)")
    sfx = arg_value(args, "--suffix-draft")
    if sfx is not None and sfx.isdigit() and int(sfx) == 0:
        bad.append("--suffix-draft 0: the lookup cannot propose, no burst can fire")
    return bad


def parse_serve_line(line: str):
    """One request's serve line as (generated, decode_ms, decode_tok_s, accepted, offered, cancelled), or None."""
    m = SERVE_RE.search(line)
    if not m:
        return None
    g = m.groupdict()
    return {"generated": int(g["gen"]), "decode_ms": int(g["dms"]), "decode_tok_s": float(g["dts"]),
            "accepted": int(g["acc"]), "offered": int(g["off"]),
            "cancelled": line.rstrip().endswith("(cancelled)"), "moved": g["moved"] is not None}


def parse_batch_line(line: str):
    """One slot's answer-done line as the same shape, or None (a config that moved turns into slots)."""
    m = BATCH_RE.search(line)
    if not m:
        return None
    g = m.groupdict()
    return {"generated": int(g["gen"]), "decode_ms": float(g["dms"]), "decode_tok_s": float(g["dts"]),
            "accepted": int(g["acc"]), "offered": int(g["off"]), "cancelled": g["fin"] != "stop",
            "moved": True}


def parse_run(engine_log: str) -> list:
    """Every request's numbers the engine reported in this run's log, in order (serve lines; a slot line where
    the serve line says a turn moved).  The verdict reads the engine's counters, never a guess."""
    out = []
    for line in engine_log.splitlines():
        r = parse_serve_line(line)
        if r is None:
            r = parse_batch_line(line)
        if r is not None:
            out.append(r)
    return out


def sum_facts(runs: list) -> dict:
    """The run's totals: generated, decode_ms, accepted, offered, answered (every request ran to a natural stop
    and was not cancelled)."""
    gen = ms = acc = off = 0
    answered = bool(runs)
    for r in runs:
        gen += r["generated"]
        ms += r["decode_ms"]
        acc += r["accepted"]
        off += r["offered"]
        answered = answered and not r["cancelled"] and r["generated"] > 0
    return {"generated": gen, "decode_ms": ms, "accepted": acc, "offered": off,
            "tok_s": (gen / (ms / 1000.0)) if ms else None, "answered": answered, "requests": len(runs)}


# ------------------------------------------------------------------------------------------- the corpus
# The filler: a deterministic shuffle of a fixed sentence pool, so every box builds the same 32K-context entry
# (seeded - the corpus is a file, and a re-run must reproduce it byte for byte).
_FILLER_POOL = [
    "The pipeline stages each chunk through the prompt path before the decode loop continues.",
    "Every routed expert is grouped by layer, and the resident ones are read from the card's cache.",
    "The conversation state carries the recurrence, the convolution history and the pooled keys.",
    "A parked session keeps its place in memory and comes back without a fresh read.",
    "The verify window checks the drafts against the live state before anything is committed.",
    "Lookup drafts come from the request's own history, where the text repeats an earlier stretch.",
    "The commit graph advances the sequence state by exactly the rows the window kept.",
    "Batch slots decode together, one token each per window, with their own sessions.",
    "The expert cache lends its top slots to the prompt path and refills them after the read.",
    "Throughput on these cards is power-capped, so a faster kernel can measure flat there.",
]


def filler_sentences(n_sentences: int, seed: int = 20261206) -> str:
    rng = random.Random(seed)
    out = []
    for i in range(n_sentences):
        out.append(f"{i + 1:05d}. {rng.choice(_FILLER_POOL)}")
    return "\n".join(out)


DOC = """# Deploy runbook

## Start
1. Load the model pack and verify the checksums.
2. Start the server on the configured port.
3. Wait for the ready line before sending traffic.

## Stop
1. Drain in-flight requests.
2. Send the stop signal and wait for the engine to exit.
3. Archive the session folder.

## Troubleshooting
- If the model does not load, check the expert cache size first.
- If reads are slow, check whether the experts are spilling to RAM.
"""

YAML = """server:
  host: 0.0.0.0
  port: 8080
engine:
  spec: 3
  suffix_draft: 3
  prefill_chunk: auto
  expert_cache_mib: 20480
logging:
  level: info
  file: var/engine.log
"""

PROSE = """The history of the cache is a history of trade-offs. Early systems kept everything they could and
paged the rest; the card era made the opposite choice possible, because a byte on the card is worth a thousand
bytes across the bus. What survived is the middle: keep the hot experts resident, stream the cold ones, and let
the scheduler lie about which is which until the first miss tells the truth. Every generation since has refined
the same three moves - pin, stream, evict - in different orders, and the arguments are never really about
memory. They are about what the next request will need.
"""

TEMPLATE = """{
  "service": "{{name}}",
  "replicas": {{replicas}},
  "port": {{port}},
  "healthcheck": "/health",
  "resources": {"cpu": "{{cpu}}", "mem": "{{mem}}"}
}
"""


def make_entries() -> list:
    """The starter edit set the plan names (docs/design/burst-edit.md 4): each entry's history carries the file
    text verbatim and then asks for the edit, so the re-emit is the lookup's long run.  (name, messages,
    max_new)."""
    return [
        ("doc_edit", [
            {"role": "user", "content": "Here is our deploy runbook, verbatim:\n\n" + DOC},
            {"role": "assistant", "content": "Got it - I have the runbook."},
            {"role": "user", "content": "Add a step 4 to Start: 'Run the smoke check.' Then rewrite the whole "
                                        "file with the change applied, nothing else touched."}], 768),
        ("yaml_edit", [
            {"role": "user", "content": "Here is our server config, verbatim:\n\n" + YAML},
            {"role": "assistant", "content": "Got it - I have the config."},
            {"role": "user", "content": "Change spec to 4 and port to 9090. Rewrite the whole file with the "
                                        "changes applied, nothing else touched."}], 512),
        ("prose_redline", [
            {"role": "user", "content": "Here is a paragraph, verbatim:\n\n" + PROSE},
            {"role": "assistant", "content": "Got it - I have the paragraph."},
            {"role": "user", "content": "Replace 'a thousand bytes across the bus' with 'orders of magnitude "
                                        "across the bus', and 'the next request will need' with 'the next "
                                        "reader will need'. Reproduce the whole paragraph with those two "
                                        "changes, nothing else touched."}], 640),
        ("template_fill", [
            {"role": "user", "content": "Here is a deploy template, verbatim:\n\n" + TEMPLATE},
            {"role": "assistant", "content": "Got it - I have the template."},
            {"role": "user", "content": "Fill it for service 'gateway', 3 replicas, port 8080, cpu '2', mem "
                                        "'4Gi'. Return the filled template only."}], 384),
        ("edit_file_hunk", [
            {"role": "user", "content": "Here is a function, verbatim:\n\n" +
             "def scale(values, factor):\n    out = []\n    for v in values:\n        out.append(v * factor)\n"
             "    return out\n"},
            {"role": "assistant", "content": "Got it - I have the function."},
            {"role": "user", "content": "Change factor to a keyword-only argument with default 1. Show the "
                                        "whole function."}], 256),
        ("context_edit_32k", [
            {"role": "user", "content": "Here is a long operations log, then a short file at the end.\n\n"
             + filler_sentences(2600) + "\n\nAnd here is the file to edit:\n\n" + DOC},
            {"role": "assistant", "content": "Got it - I have the log and the file."},
            {"role": "user", "content": "In the runbook at the end, add a step 4 to Start: 'Run the smoke "
                                        "check.' Then rewrite the whole runbook with the change applied; the "
                                        "log needs no answer."}], 768),
    ]


def write_corpus(path: Path) -> int:
    """The starter corpus as JSONL (deterministic); returns the entry count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for name, messages, max_new in make_entries():
            fh.write(json.dumps({"name": name, "messages": messages, "max_new": max_new}) + "\n")
    return len(make_entries())


def load_corpus(path: Path) -> list:
    """A corpus file as a list of {"name", "messages", "max_new"}; ValueError on a bad shape."""
    entries = []
    for ln, line in enumerate(open(path, encoding="utf-8"), 1):
        line = line.strip()
        if not line:
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError as ex:
            raise ValueError(f"{path}:{ln}: not JSON ({ex})") from None
        if not isinstance(e.get("name"), str) or not e["name"]:
            raise ValueError(f"{path}:{ln}: no name")
        msgs = e.get("messages")
        if not isinstance(msgs, list) or not msgs or not all(
                isinstance(m, dict) and m.get("role") in ("user", "assistant", "system")
                and isinstance(m.get("content"), str) for m in msgs):
            raise ValueError(f"{path}:{ln}: messages must be a non-empty list of role/content dicts")
        mx = e.get("max_new", 512)
        if not isinstance(mx, int) or mx <= 0:
            raise ValueError(f"{path}:{ln}: max_new must be a positive integer")
        entries.append({"name": e["name"], "messages": msgs, "max_new": mx})
    if not entries:
        raise ValueError(f"{path}: the corpus is empty")
    return entries


# ------------------------------------------------------------------------------------------- the card run
def run_arm(arm: str, rep: int, cfg: dict, corpus: list, out: Path, port: int, exe: str | None,
            no_think: bool) -> dict:
    """One arm's one rep: a test copy of `cfg` with the arm's switches set explicitly, asked the corpus greedily;
    returns the per-entry answers and the engine's own numbers.  The caller stops the server."""
    run_cfg = json.loads(json.dumps(cfg))
    env = dict(run_cfg.get("env") or {})
    env.update(ARM_ENV[arm])                      # explicit per arm, never unset
    run_cfg["env"] = env
    arm_out = out / arm / f"rep{rep}"
    arm_out.mkdir(parents=True, exist_ok=True)
    sess = arm_out / "sessions"
    if sess.is_dir():
        shutil.rmtree(sess)
    sess.mkdir(exist_ok=True)
    tc = cardrun.test_config(run_cfg, arm_out, port, exe=exe)
    cfg_path = arm_out / "config.json"
    cfg_path.write_text(json.dumps(tc, indent=1), encoding="utf-8")
    mc = _max_context(tc.get("args") or [])
    srv = cardrun.CardServer(cfg_path, port, arm_out)
    answers, runs = [], []
    try:
        srv.start()
        srv.wait_ready()
        model = cardrun.model_id(port)
        for e in corpus:
            body = {"model": model, "temperature": 0, "max_tokens": e["max_new"], "messages": e["messages"]}
            if no_think:
                body["chat_template_kwargs"] = {"enable_thinking": False}
            pc, _mcl = cardrun.tokenize_count(port, e["messages"])
            why = cardrun.context_guard(mc, pc, e["max_new"])
            if why:
                raise RuntimeError(f"{arm} rep{rep} '{e['name']}': {why}")
            reply = cardrun.ask(port, body)
            got, finish, _ = cardrun.answer_of(reply)
            answers.append({"name": e["name"], "text": got, "finish": finish})
        runs = parse_run(srv.read_engine_log())
    finally:
        srv.stop()
    return {"arm": arm, "rep": rep, "answers": answers, "runs": runs, "facts": sum_facts(runs)}


def _max_context(args: list, default: int = 32768) -> int:
    for flag in ("--max-context", "--ctx"):
        v = arg_value(args, flag)
        if v is not None and v.isdigit():
            return int(v)
    return default


def grade(results: dict, reps: int, arms: list) -> tuple:
    """(ok, the lines) from every arm's every rep: the EXACTNESS / FIRED / ANSWERED gates and the speed table.
    results maps arm -> list of run_arm's returns, one per rep; arms is the requested subset of ARMS (off first
    is enforced by the caller).  The widest arm present drives the FIRED gate."""
    bad, lines = [], []
    base = results["off"]
    for arm in arms:
        runs = results.get(arm) or []
        if len(runs) != reps:
            bad.append(f"arm {arm} has {len(runs)} reps, asked for {reps}")
    for rep in range(reps):
        off_ans = [a["text"] for a in base[rep]["answers"]]
        for arm in arms:
            r = results[arm][rep]
            ans = [a["text"] for a in r["answers"]]
            if ans != off_ans:
                diffs = [r["answers"][i]["name"] for i in range(min(len(ans), len(off_ans)))
                         if ans[i] != off_ans[i]]
                bad.append(f"rep{rep} arm {arm}: answers differ from off on {', '.join(diffs) or 'the lengths'} "
                           f"- the burst switches only choose which window verifies; any token diff is a FAIL")
            unfinished = [a["name"] for a in r["answers"] if a["finish"] != "stop"]
            if unfinished:
                bad.append(f"rep{rep} arm {arm}: did not answer to a natural stop: {', '.join(unfinished)}")
    tot = {arm: {"generated": 0, "decode_ms": 0.0, "accepted": 0, "offered": 0} for arm in arms}
    for arm in arms:
        for r in results[arm]:
            tot[arm]["generated"] += r["facts"]["generated"]
            tot[arm]["decode_ms"] += r["facts"]["decode_ms"]
            tot[arm]["accepted"] += r["facts"]["accepted"]
            tot[arm]["offered"] += r["facts"]["offered"]
    # the widest arm actually run drives the FIRED gate (aw if present, else the last non-off arm asked for)
    widest = next((x for x in reversed(ARMS) if x in arms and x != "off"), "off")
    if widest != "off" and tot[widest]["accepted"] <= tot["off"]["accepted"]:
        bad.append(f"the burst never fired: {widest} accepted {tot[widest]['accepted']} drafts, off accepted "
                   f"{tot['off']['accepted']} - the corpus did not produce a copy burst, or the switches did not "
                   f"arm (check the engine log's INFO/burst lines)")
    lines.append(f"{'arm':4s} {'tok/s':>8s} {'generated':>10s} {'accepted/offered':>18s} {'rate':>7s}")
    for arm in arms:
        t = tot[arm]
        ts = (t["generated"] / (t["decode_ms"] / 1000.0)) if t["decode_ms"] else None
        rate = (t["accepted"] / t["offered"]) if t["offered"] else None
        lines.append(f"{arm:4s} {(f'{ts:.1f}' if ts is not None else '?'):>8s} {t['generated']:>10d} "
                     f"{str(t['accepted']) + '/' + str(t['offered']):>18s} {(f'{rate:.2f}' if rate is not None else '?'):>7s}")
    t_off = tot["off"]["decode_ms"]
    base_ts = (tot["off"]["generated"] / (t_off / 1000.0)) if t_off else None
    if base_ts:
        for arm in arms:
            if arm == "off":
                continue
            t = tot[arm]
            ts = (t["generated"] / (t["decode_ms"] / 1000.0)) if t["decode_ms"] else None
            if ts is not None:
                lines.append(f"{arm} vs off: {(ts - base_ts) / base_ts * 100.0:+.1f}% decode tok/s")
    same = not any("answers differ" in b for b in bad)
    fired = (f"{widest} accepted {tot[widest]['accepted']} vs off {tot['off']['accepted']}"
             if widest != "off" else "no burst arm asked for")
    lines.append(f"exactness: {'all arms byte-identical to off' if same else 'DIFFERS'}; fired: {fired}")
    return (not bad, ("; ".join(bad) + " | " if bad else "") + " || ".join(lines))


def main(argv: list) -> int:
    a = cardrun.parse_common("burst_edit_ab", argv, desc=__doc__, extra=[
        (["--corpus"], {"default": None, "help": "the edit-set corpus JSONL (one request per line)"}),
        (["--make-corpus"], {"default": None, "metavar": "FILE",
                             "help": "write the starter edit set to FILE and exit"}),
        (["--arms"], {"default": ",".join(ARMS), "help": "comma-separated arms of " + "/".join(ARMS)}),
        (["--reps"], {"type": int, "default": 1, "help": "repetitions per arm (the arm order rotates per rep)"}),
        (["--no-think"], {"action": "store_true",
                          "help": "chat_template_kwargs enable_thinking=false on every request"}),
    ])
    out = Path(a.out)
    if str(out) in ("", ".", ".."):
        print("--out wants a dedicated folder, not '%s'" % a.out, file=sys.stderr)
        return 2
    if a.make_corpus:
        n = write_corpus(Path(a.make_corpus))
        print(f"burst_edit_ab: wrote {n} entries to {a.make_corpus}")
        return 0
    if not a.corpus:
        print("--corpus FILE (or --make-corpus FILE) is required", file=sys.stderr)
        return 2
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    if any(x not in ARMS for x in arms) or "off" not in arms:
        print(f"--arms must name 'off' and a subset of {','.join(ARMS)}", file=sys.stderr)
        return 2
    try:
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
        corpus = load_corpus(Path(a.corpus))
        bad = preflight(cfg)
        if bad:
            raise ValueError("; ".join(bad))
        exe = cardrun.test_exe(cfg)
        print(f"burst_edit_ab: config {a.config} on :{a.port}, exe {exe}, {len(corpus)} entries, "
              f"arms {','.join(arms)}, reps {a.reps}, out {out}", flush=True)
        results = {arm: [] for arm in arms}
        for rep in range(a.reps):
            order = arms[rep % len(arms):] + arms[:rep % len(arms)]   # rotate so a warming card cannot favour one
            for arm in order:
                print(f"burst_edit_ab: rep{rep} arm {arm} ({ARM_DESC[arm]}) ...", flush=True)
                results[arm].append(run_arm(arm, rep, cfg, corpus, out, a.port, exe, a.no_think))
    except Exception as e:
        return cardrun.verdict(False, f"{type(e).__name__}: {e}")
    ok, line = grade(results, a.reps, arms)
    return cardrun.verdict(ok, line)


if __name__ == "__main__":
    sys.exit(main(sys.argv))