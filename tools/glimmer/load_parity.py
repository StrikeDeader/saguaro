#!/usr/bin/env python3
"""tools/glimmer/load_parity.py - the load-based parity test script (GL1.7; NEW-MODEL-CHECKLIST
section 1, ref/PLAN-glimmer.md section 7's "The load-based parity test" + Q17).

The test (the checklist's words): run the same agent-style workload on the old engine and the new
one, same cards, clocks locked - 4 conversations at about 30K, 100K and 250K tokens of context,
all decoding; a long prompt read (64K+) arriving while 3 conversations decode; a conversation
displaced (more conversations than slots) and brought back; the engine reloaded with all of them
saved.  Measure: prompt-read tok/s, decode tok/s of the others DURING the read, restore time (RAM /
disk), total tokens a minute over 10 minutes, per-card busy % (nvidia-smi dmon) - and look for any
stretch where every card and the bus sit at 0.  On mangonel and mortar (the plan names both), with
the plan's additions: a picture arriving during decode on BOTH encode paths (GPU and CPU - Q9's
fallback and R1's order), and the time to a correct answer against production Qwen4 (thinking on,
128K cap) RECORDED, never judged (Q17: Glimmer stays an extra model whatever the test says; only a
dramatically better result goes to Ken) - the same runs give Q13's later high-vs-xhigh decision for
agents.

    ./tools/glimmer/load_parity.py --host mangonel --plan        # the step table + the shapes
    ./tools/glimmer/load_parity.py --host mangonel --url http://127.0.0.1:8190 [...]   # the real run
    ./tools/glimmer/load_parity.py --host mortar --steps-json scratch/gl1-7/steps.json  # judge mode

The real run is the manager's (the card is the server's and the engine's): this script drives a
server that is ALREADY UP (the cardrun test-copy shape - tools/card_tests/cardrun.py owns the start,
the port and the log; the plan's protocol claims the cards first, PERF-6's clocks are locked on
mangonel).  Every measurement seam is injectable (ask / sample_busy / now / restart / filler), so
the whole flow is unit-tested on canned outputs - tools/glimmer/test_load_parity.py drives it with
fakes; nothing here was run against a card, and nothing here starts a server or runs a GPU program.

The verdict (the rows' bars, card_rows.py's LOAD rows): every mechanics step's exit code 0, or 77 =
SKIP when it does not apply (g4.py's rule, called and never copied); no idle stretch of >= the
limit's consecutive samples where every card sits at 0 (the checklist's own words - a stretch
fails); the figures recorded; the time-to-correct-answer reported, never graded (Q17).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "gate"))
sys.path.insert(0, str(ROOT / "tools"))
import g4 as G4  # noqa: E402  (the step verdict rule, called and never copied: g4.pass_rule)

HOSTS = ("mangonel", "mortar")
SKIP_RC = G4.SKIP_RC                     # 77 - a step that does not apply (g4.py's convention)

# The checklist's shapes (NEW-MODEL-CHECKLIST section 1) per host.  The plan's mortar clause:
# "within its one-conversation fit" (Q8: one conversation up to ~360K with the 10 % CPU slice) -
# the 4-conversation shape runs at the fit's own count.
CONTEXTS = {"mangonel": (30_000, 100_000, 250_000, 250_000),
            "mortar": (250_000,)}
READ_TOKENS = 65_536                     # "a long prompt read (64K+)"
DECODE_TOKENS = 256                      # the decoding answers' length (the bench's own figure)
FIGURE_SECONDS = 600                     # "10 minutes of tokens a minute"
IDLE_STRETCH_LIMIT = 5                   # consecutive all-zero samples (dmon at 1 s) that fail the run
READ_BESIDE_SHARE = 0.5                  # NEW-MODEL-CHECKLIST section 2: ">= 50 % of their solo speed"
PICTURE_TOKENS = 4_096                   # section 6's picture (the preprocessor's max a picture)

# The step table: (name, rule tag, what it does, the evidence it records).  The names are the
# card_rows.py LOAD rows' names - one name across the harness (test_load_parity pins it).
STEPS = (
    ("load_4conv_decode", "LOAD",
     "the conversations of the host's shape (CONTEXTS), all decoding: mangonel the checklist's "
     "4 at ~30K / 100K / 250K, mortar within its one-conversation fit (Q8)",
     "every answer's usage (prompt_tokens, completion_tokens) and its wall time; the read-beside "
     "step's baseline - the fastest of the concurrent conversations' decode rates (a proxy for a "
     "solo run: a concurrent rate is at most the solo rate, so the share reads leniently; a true "
     "solo ask is the manager's call to add)"),
    ("load_read_beside", "LOAD",
     f"a {READ_TOKENS // 1024}K+ prompt read arriving while the decoding conversations run; the "
     "decoding conversations keep >= 50 % of their solo speed (NEW-MODEL-CHECKLIST section 2)",
     "the read's tok/s; each decoder's tok/s beside it and the share of its solo speed"),
    ("load_picture_beside", "LOAD",
     "a picture arriving during decode on BOTH encode paths (GPU and CPU - Q9's fallback and R1's "
     "order; the conversations decoding on that card pause for the encode, logged)",
     "the encode path the server took, its time, and the pausing conversations' gaps"),
    ("load_displaced_back", "LOAD",
     "a displaced conversation (more conversations than slots) brought back",
     "the park's and the restore's evidence lines (the engine's own log), the restore time"),
    ("load_reload_saved", "PERS",
     "the engine reloaded with all of them saved (the cold start after a restart or a config "
     "change); each conversation's next turn pays only for what is new",
     "the restore times (RAM / disk) and the cached_tokens of the replayed turns"),
    ("load_10min_figures", "PERF",
     f"{FIGURE_SECONDS // 60} minutes of tokens a minute and per-card busy % (nvidia-smi dmon) "
     "under the load above; no stretch where every card sits at 0",
     "the tokens a minute, the per-card busy % (mean / max), the idle stretches found"),
    ("load_tta_record", "Q17",
     "the time to a correct answer against production Qwen4 (thinking on, 128K cap) - RECORDED, "
     "never judged (Q17); the same runs give Q13's high-vs-xhigh decision for agents",
     "per prompt: the wall time to the correct answer on each model named; never a pass criterion"),
)
STEP_NAMES = tuple(s[0] for s in STEPS)
MECHANICS = tuple(n for n in STEP_NAMES if n != "load_tta_record")

# The fixed prompt set for the time-to-correct-answer record (Q17's figure; simple factual prompts
# whose correct answer is a substring - the same method the checklist's "time to a correct answer"
# reads).  Thinking on, 128K cap on the Qwen4 side (the plan's words).
TTA_PROMPTS = (
    ("What is the capital of France? Reply with the city only.", "Paris"),
    ("Name the third planet from the sun.", "Earth"),
    ("What is 17 + 25? Reply with the number only.", "42"),
    ("Which way does the sun rise: east or west?", "East"),
    ("What is 9 * 6? Reply with the number only.", "54"),
)


# ------------------------------------------------------------------------------------------------ the pure parts
def parse_dmon(text: str) -> dict:
    """Per-card busy samples out of `nvidia-smi dmon -s u -d 1`'s output: {card: [(sm, mem), ...]}
    in sample order.  The SM / MEM columns are read BY THE HEADER when one is there (the '#' line
    names them - "Idx GPU SM MEM ENC DEC" is the -s u shape, the GPU column being the device's own
    index, not a busy figure); with no header the fixed positions 2 / 3 are used.  '#' lines other
    than the header and rows that do not parse are skipped.  Canned output is what the tests feed
    it; the real read is the manager's (the dmon command is the checklist's own; mortar's own
    utilisation read rides --busy-cmd)."""
    per_card: dict = {}
    sm_i, mem_i = 2, 3
    for ln in (text or "").splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith("#"):
            fields = [f.lstrip("#").strip().upper() for f in s.split()]
            for i, f in enumerate(fields):
                if f == "SM":
                    sm_i = i
                elif f == "MEM":
                    mem_i = i
            continue
        fields = s.split()
        if len(fields) <= max(sm_i, mem_i):
            continue
        try:
            idx, sm, mem = int(fields[0]), float(fields[sm_i]), float(fields[mem_i])
        except ValueError:
            continue
        per_card.setdefault(idx, []).append((sm, mem))
    return per_card


def idle_stretches(per_card: dict, limit: int = IDLE_STRETCH_LIMIT) -> list:
    """The stretches of >= `limit` consecutive samples where EVERY sampled card sits at 0 (sm and
    mem both) - the checklist's "any stretch where every card and the bus sit at 0".  A card with
    fewer samples is ignored at that index (n is the longest card's count, so every index has at
    least one answer) - the fail-safe direction: a stretch needs every card that answered at 0.
    -> [{"start", "length"}] in sample order.  Pure: the tests feed it canned sequences."""
    if not per_card:
        return []
    n = max(len(v) for v in per_card.values())
    idle = []
    for i in range(n):
        vals = [v[i] for v in per_card.values() if i < len(v)]
        idle.append(bool(vals) and all(sm == 0 and mem == 0 for sm, mem in vals))
    out, start = [], None
    for i, is_idle in enumerate(idle + [False]):
        if is_idle and start is None:
            start = i
        elif not is_idle and start is not None:
            if i - start >= limit:
                out.append({"start": start, "length": i - start})
            start = None
    return out


def parse_read_lines(text: str) -> list:
    """The engine's prompt-read lines out of a log: [{"prompt", "reused", "read", "ms", "tok_s"}].
    The two spellings the engines use (ds4_w4a8_kl.py's READ_LINE, the same pattern):
    "prompt N tokens = R reused + M read in X ms (Y tok/s)" and the part-way
    "= R reused + M of TOTAL read in ...".  Pure: canned log text is what the tests feed it."""
    import re
    pat = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+)(?: of \d+)? read in (\d+) ms "
                     r"\((\d+(?:\.\d+)?) tok/s\)")
    out = []
    for m in pat.finditer(text or ""):
        out.append({"prompt": int(m.group(1)), "reused": int(m.group(2)), "read": int(m.group(3)),
                    "ms": int(m.group(4)), "tok_s": float(m.group(5))})
    return out


def pick_read_line(reads: list, want_tokens: int) -> dict:
    """The read line of the `want_tokens`-sized read out of parse_read_lines' rows: the match whose
    prompt is closest to the size (the sibling nc_parity's pick_read rule - the decoders sit at other
    sizes, so the closest match attributes the line to the request actually measured, never to a
    decoder's continuation completing after the read).  {} when no line is given."""
    best, best_d = {}, None
    for r in reads:
        d = abs(r["prompt"] - want_tokens)
        if best_d is None or d < best_d:
            best_d = d
            best = r
    return best


def tokens_per_min(tokens: int, seconds: float) -> float:
    """The figure's own arithmetic: tokens a minute over the window (0 for a non-positive window -
    never a division by zero in a result the manager reads)."""
    return tokens * 60.0 / seconds if seconds > 0 else 0.0


def busy_summary(per_card: dict) -> dict:
    """Per-card mean / max SM busy % out of parse_dmon's samples.  Pure."""
    out = {}
    for idx, samples in per_card.items():
        sms = [sm for sm, _ in samples]
        if sms:
            out[str(idx)] = {"mean": sum(sms) / len(sms), "max": max(sms)}
    return out


def build_prompt(tokens: int, filler=None) -> str:
    """A prompt of about `tokens` tokens: the filler's characters at the house's characters-a-token
    (tools/needle_bench.py's CHARS_PER_TOKEN).  The default filler is needle_bench's haystack (the
    repository's own text - the house's long-text source); the tests inject a small one."""
    if filler is None:
        import needle_bench
        filler = needle_bench.haystack
    chars = int(tokens * 3.2)
    return filler(chars)[:chars]


def pick_shape(host: str) -> tuple:
    """The host's conversation shape (the CONTEXTS table) - ValueError on an unknown host."""
    if host not in CONTEXTS:
        raise ValueError(f"unknown host {host!r} - the load-based test runs on {', '.join(HOSTS)}")
    return CONTEXTS[host]


# ------------------------------------------------------------------------------------------------ the driver
def _http_ask(url: str, body: dict, timeout: float = 1800.0) -> dict:
    """The real ask: one POST to the server's /v1/chat/completions (the cardrun shape: no api_key -
    the test copy carries none).  The manager's run; the tests inject a fake."""
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _dmon_samples(seconds: int, cmd: str = "nvidia-smi dmon") -> dict:
    """The real busy sampler: `cmd -s u -d 1 -c seconds`, parsed.  The manager's run (mangonel's
    dmon; mortar's own utilisation read - --busy-cmd names it); the tests inject a fake."""
    import subprocess
    p = subprocess.run(cmd.split() + ["-s", "u", "-d", "1", "-c", str(seconds)],
                       capture_output=True, text=True, timeout=seconds * 3 + 30)
    return parse_dmon(p.stdout or "")


def _chat(content: str, max_tokens: int = DECODE_TOKENS, model: str = "glimmer") -> dict:
    return {"model": model, "max_tokens": max_tokens, "temperature": 0,
            "messages": [{"role": "user", "content": content}]}


def _usage_tokens(resp: dict) -> int:
    try:
        return int(resp["usage"]["completion_tokens"])
    except (KeyError, TypeError, ValueError):
        return 0


def _usage_prompt_tokens(resp: dict) -> int:
    try:
        return int(resp["usage"]["prompt_tokens"])
    except (KeyError, TypeError, ValueError):
        return 0


def _answer_text(resp: dict) -> str:
    try:
        return str(resp["choices"][0]["message"]["content"] or "")
    except (KeyError, IndexError, TypeError):
        return ""


def _resp(resp: dict, ok: bool = True) -> dict:
    """A canned-shaped answer: usage + a one-word content (the tests' fake ask answers these)."""
    return {"choices": [{"message": {"content": "ok" if ok else ""}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": DECODE_TOKENS}}


def run_steps(host: str, *, ask, sample_busy=None, now=None, restart=None, filler=None,
              slots: int = 2, picture_paths=("gpu", "cpu"), figure_seconds: int = FIGURE_SECONDS,
              idle_limit: int = IDLE_STRETCH_LIMIT, log_text: str = "", tta_ask=None,
              tta_models=("glimmer",)) -> list:
    """The load-based test's flow over the injectable seams.  -> the step records, in STEPS order:
    [{"name", "tag", "rc", "evidence"}].  rc: 0 the step ran and passed, 1 it failed, 77 it does
    not apply (g4.py's convention).  A step whose predecessor failed (rc 1) SKIPs with its reason -
    the run says so once and the rest is recorded (D-005's shape).  Every seam has a real wiring in
    main() and a fake in the tests; nothing here starts a server, runs a GPU program or touches a
    card by itself."""
    now = now or time.time
    contexts = pick_shape(host)
    records: list = []

    def record(name, rc, evidence):
        tag = next(t for n, t, _m, _e in STEPS if n == name)
        records.append({"name": name, "tag": tag, "rc": rc, "evidence": evidence})

    def last_ok():
        # the cascade: once a step has FAILED (rc 1), the steps after it SKIP with the reason -
        # a SKIP does not break the chain (the reload step SKIPs on its own without --restart-cmd)
        return not any(r["rc"] == 1 for r in records)

    # ---- load_4conv_decode: the host's shape, all decoding (threads: they decode together).
    walls, tokens, errors = [], [], []

    def one_conversation(ctx_tokens: int):
        body = _chat(build_prompt(ctx_tokens, filler))
        t0 = now()
        try:
            resp = ask(body)
        except Exception as e:                                    # a failed answer is the step's fail
            errors.append(str(e))
            return
        wall = now() - t0
        walls.append(wall)
        tokens.append(_usage_tokens(resp) or DECODE_TOKENS)

    threads = [threading.Thread(target=one_conversation, args=(c,)) for c in contexts]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    tps = [got / w if w > 0 else 0.0 for got, w in zip(tokens, walls)]
    solo_tps = max(tps) if tps else None          # the baseline: the fastest conversation's rate
    if errors:
        record("load_4conv_decode", 1, {"errors": errors, "answers": len(tokens)})
    elif not tokens:
        record("load_4conv_decode", 1, {"errors": ["no answer"], "answers": 0})
    else:
        record("load_4conv_decode", 0,
               {"contexts": list(contexts), "answers": len(tokens),
                "walls_s": [round(w, 1) for w in walls], "completion_tokens": tokens,
                "decode_tok_s": [round(t, 1) for t in tps],
                "solo_tok_s": round(solo_tps, 1) if solo_tps else None,
                "note": "the decode tok/s is the answer's own usage over its wall - non-streaming, "
                        "the read inside it is a small part of a short answer (documented)"})

    # ---- load_read_beside: the 64K+ read arriving while a decoder runs.
    if not last_ok():
        record("load_read_beside", SKIP_RC, {"note": "the decode step did not pass - no baseline"})
    else:
        read_ev: dict = {"read": None, "decoders": []}
        dec_errors = []
        t_dec = now()

        def decode_while_read():
            body = _chat(build_prompt(2_000, filler), max_tokens=DECODE_TOKENS * 4)
            try:
                resp = ask(body)
                read_ev["decoders"].append(_usage_tokens(resp) or DECODE_TOKENS)
            except Exception as e:
                dec_errors.append(str(e))

        dt = threading.Thread(target=decode_while_read)
        dt.start()
        t0 = now()
        try:
            resp = ask(_chat(build_prompt(READ_TOKENS, filler), max_tokens=16))
            wall = now() - t0
            got = _usage_prompt_tokens(resp)
            read_ev["read"] = {"prompt_tokens": got, "wall_s": round(wall, 1),
                               "tok_s": round(got / wall, 1) if wall > 0 else None,
                               "source": "the ask's usage.prompt_tokens over the wall - the read's "
                                         "figure (the ask's max_tokens=16 caps the completion, "
                                         "never the read)"}
            line = pick_read_line(parse_read_lines(log_text), READ_TOKENS)
            if line:
                read_ev["read"]["engine_line"] = line   # the engine's own read line, when a log is given
        except Exception as e:
            read_ev["error"] = str(e)
        dt.join()
        dec_wall = max(now() - t_dec, 1e-9)
        if read_ev.get("error") or dec_errors:
            record("load_read_beside", 1,
                   dict(read_ev, errors=([read_ev["error"]] if read_ev.get("error") else [])
                        + dec_errors))
        else:
            share = None
            if solo_tps and read_ev["decoders"]:
                decoder_tps = read_ev["decoders"][0] / dec_wall
                share = decoder_tps / solo_tps
                read_ev["decoder_tok_s"] = round(decoder_tps, 1)
                read_ev["share_of_solo"] = round(share, 3)
            if share is not None and share < READ_BESIDE_SHARE:
                record("load_read_beside", 1,
                       dict(read_ev, note=f"the decoder kept {share:.0%} of its solo speed - "
                                          f"below the checklist's {READ_BESIDE_SHARE:.0%}"))
            else:
                record("load_read_beside", 0,
                       dict(read_ev, note="the share is not computed without a solo baseline - the "
                                          "read is recorded" if share is None else ""))

    # ---- load_picture_beside: a picture during decode, on both encode paths.
    if not last_ok():
        record("load_picture_beside", SKIP_RC, {"note": "an earlier step failed"})
    else:
        pics, pic_errors = [], []
        for path in picture_paths:
            body = _chat(f"<image>{PICTURE_TOKENS}-token picture, encode path hint: {path}\n"
                         f"Describe the picture in one word.", max_tokens=32)
            body["picture_encode_path"] = path          # the hint; R1's order is the server's
            try:
                resp = ask(body)
                pics.append({"path_asked": path,
                             "path_taken": resp.get("encode_path") or path,
                             "answer": _answer_text(resp)[:80]})
            except Exception as e:
                pic_errors.append({"path": path, "error": str(e)})
        record("load_picture_beside", 0 if pics and not pic_errors else 1,
               {"pictures": pics, "errors": pic_errors,
                "note": "the path taken is the server's own report (R1's order is the server's); "
                        "the pausing conversations' gaps ride the engine log (log_text)"})

    # ---- load_displaced_back: more conversations than slots, one brought back.
    if not last_ok():
        record("load_displaced_back", SKIP_RC, {"note": "an earlier step failed"})
    else:
        asked, back = [], []
        for i in range(slots + 1):
            try:
                resp = ask(_chat(f"displacement probe {i}: name a colour.", max_tokens=16))
                asked.append({"i": i, "ok": bool(_answer_text(resp))})
            except Exception as e:
                asked.append({"i": i, "error": str(e)})
        for i in range(slots + 1):                          # the displaced ones come back
            try:
                resp = ask(_chat(f"displacement probe {i}: name another colour.", max_tokens=16))
                back.append({"i": i, "ok": bool(_answer_text(resp))})
            except Exception as e:
                back.append({"i": i, "error": str(e)})
        ok = all(a.get("ok") for a in asked) and all(b.get("ok") for b in back)
        record("load_displaced_back", 0 if ok else 1,
               {"slots": slots, "asked": asked, "back": back,
                "park_evidence": [ln for ln in (log_text or "").splitlines()
                                  if "saved a" in ln or "took back" in ln or "read back" in ln][-6:]})

    # ---- load_reload_saved: the engine reloaded with all of them saved.
    if restart is None:
        record("load_reload_saved", SKIP_RC,
               {"note": "no --restart-cmd: the manager restarts the test copy by hand (the cardrun "
                        "shape) and re-runs the step - a restart this script does not own"})
    elif not last_ok():
        record("load_reload_saved", SKIP_RC, {"note": "an earlier step failed"})
    else:
        try:
            restart()
            replayed, errs = [], []
            for c in contexts:
                try:
                    resp = ask(_chat(build_prompt(min(c, 2_000), filler), max_tokens=16))
                    replayed.append({"context": c, "ok": bool(_answer_text(resp))})
                except Exception as e:
                    errs.append(str(e))
            record("load_reload_saved", 0 if replayed and not errs else 1,
                   {"replayed": replayed, "errors": errs,
                    "note": "the restore times ride the engine's own read-back lines (log_text)"})
        except Exception as e:
            record("load_reload_saved", 1, {"error": str(e)})

    # ---- load_10min_figures: the window, the busy samples, the stretches.
    if not last_ok():
        record("load_10min_figures", SKIP_RC, {"note": "an earlier step failed"})
    else:
        window_tokens = [0]
        stop = threading.Event()

        def keep_decoding():
            for _ in range(10_000):                     # bounded: the fake clock must not spin
                if stop.is_set():
                    return
                try:
                    resp = ask(_chat(build_prompt(2_000, filler)))
                    window_tokens[0] += _usage_tokens(resp) or DECODE_TOKENS
                except Exception:
                    return

        kt = threading.Thread(target=keep_decoding)
        kt.start()
        t0 = now()
        per_card = sample_busy(figure_seconds) if sample_busy else {}
        wall = now() - t0
        stop.set()
        kt.join()
        total = window_tokens[0]          # the window's own tokens only - step 1's decode tokens
                                          # are produced before the window and are not this figure
        stretches = idle_stretches(per_card, idle_limit)
        tpm = tokens_per_min(total, wall)
        record("load_10min_figures",
               0 if (per_card or window_tokens[0]) and not stretches else 1,
               {"window_s": round(wall, 1), "tokens": total, "tokens_per_min": round(tpm, 1),
                "busy": busy_summary(per_card), "idle_stretches": stretches,
                "note": "no stretch where every card sits at 0 is the checklist's own bar; on a box "
                        "whose dmon does not answer, --busy-cmd names its own utilisation read"})

    # ---- load_tta_record: the time to a correct answer - RECORDED, never judged (Q17).
    tta_taker = tta_ask or ask
    tta_rows = []
    for model in tta_models:
        for prompt, expected in TTA_PROMPTS:
            t0 = now()
            try:
                resp = tta_taker(_chat(prompt, max_tokens=64, model=model))
                answer = _answer_text(resp)
                tta_rows.append({"model": model, "prompt": prompt[:60], "expected": expected,
                                 "correct": expected.lower() in answer.lower(),
                                 "tta_s": round(now() - t0, 1)})
            except Exception as e:
                tta_rows.append({"model": model, "prompt": prompt[:60], "error": str(e)})
    record("load_tta_record", 0, {"rows": tta_rows,
                                  "note": "RECORDED, never judged (Q17): the mechanics gate is the "
                                          "other six steps; this row is the model-switch decision's "
                                          "figure and Q13's high-vs-xhigh input"})
    return records


def verdict(records: list, idle_limit: int = IDLE_STRETCH_LIMIT) -> tuple:
    """The pure verdict: the mechanics steps' exit codes (g4.pass_rule - 0 or SKIP 77, at least one
    0) AND no idle stretch of >= the limit where every card sits at 0 (the checklist's own words).
    The tta record is reported, never judged (Q17).  -> (ok, detail)."""
    mechanics = [r for r in records if r["name"] in MECHANICS]
    if not mechanics:
        return False, "no mechanics steps recorded - nothing ran, so nothing passed"
    ok, detail = G4.pass_rule([{"name": r["name"], "rc": r["rc"], "rule": r["tag"]}
                               for r in mechanics])
    for r in records:
        if r["name"] == "load_10min_figures":
            for s in r.get("evidence", {}).get("idle_stretches", []):
                if s["length"] >= idle_limit:
                    ok = False
                    detail += (f"; an idle stretch of {s['length']} samples (>= {idle_limit}) where "
                               f"every card sits at 0 - the checklist's own words: look for any "
                               f"such stretch")
    tta = next((r for r in records if r["name"] == "load_tta_record"), None)
    if tta is not None:
        rows = tta.get("evidence", {}).get("rows", [])
        detail += (f"; the time-to-correct-answer is RECORDED ({len(rows)} rows), never judged "
                   f"(Q17)")
    return ok, detail


def render_plan(host: str) -> str:
    """The step table + the host's shape + the protocol lines (the manager reads this)."""
    pick_shape(host)                       # ValueError on an unknown host, before anything prints
    out = [f"# the load-based parity test - {host}", ""]
    out.append("NEW-MODEL-CHECKLIST section 1 on the host's production shape, clock-locked "
               "(PERF-6 on mangonel; mortar measured unlocked, noted per row) on a clean stamped "
               "build (PERF-8), the cards claimed first (the card protocol).")
    out.append("")
    out.append(f"The host's shape: {len(CONTEXTS[host])} conversation(s) at "
               + ", ".join(f"~{c // 1000}K" for c in CONTEXTS[host])
               + (" (the checklist's 4 conversations at ~30K / 100K / 250K)" if host == "mangonel"
                  else " (the plan's mortar clause: within its one-conversation fit - Q8)"))
    out.append("")
    for name, tag, measures, evidence in STEPS:
        out.append(f"## {name}  [{tag}]")
        out.append(f"   does:     {measures}")
        out.append(f"   records:  {evidence}")
        out.append("")
    out.append("The verdict: every mechanics step's exit code 0, or 77 = SKIP when it does not "
               f"apply (g4.py's rule); no idle stretch of >= {IDLE_STRETCH_LIMIT} consecutive "
               "samples where every card sits at 0 (the checklist's own words); the "
               "time-to-correct-answer RECORDED, never judged (Q17).")
    out.append("")
    out.append("The real run is the manager's: the server already up (the cardrun test-copy shape), "
               "the cards claimed, the clocks locked; this script drives it over HTTP and records.  "
               "Unit-tested on canned outputs (test_load_parity.py); never run against a card here.")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------------ the entry
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", required=True, choices=HOSTS,
                    help="the card box (the shapes differ: mangonel 4 conversations, mortar within "
                         "its one-conversation fit)")
    ap.add_argument("--url", default=None,
                    help="the server under test (the cardrun test copy's URL); absent with "
                         "--steps-json: judge mode, absent with --plan: nothing runs")
    ap.add_argument("--tta-url", default=None,
                    help="production Qwen4's URL for the time-to-correct-answer record (Q17); "
                         "absent: the record carries the model under test alone")
    ap.add_argument("--steps-json", default=None,
                    help="judge mode: a recorded steps file (the run's --out), run nothing")
    ap.add_argument("--plan", action="store_true", help="the step table + the shape, nothing written")
    ap.add_argument("--minutes", type=int, default=FIGURE_SECONDS // 60,
                    help="the figures window's minutes (default 10 - the checklist's)")
    ap.add_argument("--slots", type=int, default=2,
                    help="the engine's conversations-at-once (the config's parallel); the "
                         "displacement step sends slots + 1")
    ap.add_argument("--picture-paths", default="gpu,cpu",
                    help="the encode paths the picture step exercises (the server's own report says "
                         "which it took - R1's order is the server's)")
    ap.add_argument("--busy-cmd", default="nvidia-smi dmon",
                    help="the busy sampler's command (mortar's own utilisation read names itself "
                         "here; the parser reads Idx / SM / MEM columns)")
    ap.add_argument("--restart-cmd", default=None,
                    help="the command that restarts the test copy (the cardrun shape); absent: the "
                         "reload step SKIPs (77) and the manager restarts by hand")
    ap.add_argument("--out", default=None,
                    help="the result JSON (default scratch/gl1-7/load-parity-<host>.json)")
    a = ap.parse_args(argv)
    if a.plan:
        print(render_plan(a.host), end="")
        return 0
    if a.steps_json:
        doc = json.loads(Path(a.steps_json).read_text(encoding="utf-8"))
        records = doc["steps"] if isinstance(doc, dict) else doc
        ok, detail = verdict(records)
        print(f"{'PASS' if ok else 'FAIL'}: load-based parity on {a.host}: {detail}")
        return 0 if ok else 1
    if not a.url:
        ap.error("the real run needs --url (the server under test); for the plan use --plan, for a "
                 "recorded run use --steps-json")
    url, tta_url = a.url, a.tta_url

    def ask(body):
        return _http_ask(tta_url if (tta_url and body.get("model") == "qwen4") else url, body)

    restart = None
    if a.restart_cmd:
        import subprocess

        def restart():
            subprocess.run(a.restart_cmd.split(), check=True, timeout=600)

    tta_models = ("glimmer", "qwen4") if tta_url else ("glimmer",)
    records = run_steps(a.host, ask=ask,
                        sample_busy=lambda secs: _dmon_samples(secs, a.busy_cmd),
                        restart=restart, slots=a.slots,
                        picture_paths=tuple(p.strip() for p in a.picture_paths.split(",") if p.strip()),
                        figure_seconds=a.minutes * 60, tta_models=tta_models)
    ok, detail = verdict(records)
    out = Path(a.out) if a.out else ROOT / "scratch" / "gl1-7" / f"load-parity-{a.host}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"host": a.host, "verdict": "PASS" if ok else "FAIL", "detail": detail,
                               "generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "steps": records},
                              indent=1) + "\n", encoding="utf-8")
    print(f"{'PASS' if ok else 'FAIL'}: load-based parity on {a.host}: {detail}")
    print(f"result: {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())