#!/usr/bin/env python3
"""tools/card_tests/ds4_w4a8_kl.py - the measuring half of ds4_w4a8_kl.sh (no GPU, no card needed for the parsing).

Upstream #1243 puts the DeepSeek MXFP4 prompt experts on RDNA4's FP8 matrix cores, and its BF16 / E8M0 rounding
moved 2.81% of the gate / up FP8 codes and 1.73% of the SwiGLU ones, so it is not answer-neutral; we ship it behind
SAGUARO_DS4_MXFP4_WMMA_FP8, off (docs/SETTINGS.md).  What decides whether an AMD config sets `2` is a KL run of the
quant we actually run on that card, and this is the tool that run reads its numbers off.

Subcommands (the shell script drives them in this order; each is also useful by hand):

  body    build one chat request body at a MEASURED token size (/tokenize through tools/card_tests/park_build.py's
          builder when a port answers, the same characters-a-token fallback it uses otherwise), with
          "logprobs": true and "top_logprobs": K, temperature 0 and a reply cap;
  ask     POST one body to /v1/chat/completions and keep the whole answer (its logprobs included); an HTTP error
          prints the server's own body, which is where a 400 names its reason (park_build.py's lesson);
  readms  the arm's prompt-read figures from the engine's own line
          "saguaro ds4 serve: prompt N tokens = R reused + M read in X ms (Y tok/s)" after a byte offset;
  kl      two arms' answers to the same bodies: KL of the top-k rows over the buckets both can see - every token
          the two rows share, plus one bucket for everything else (a lower bound on the true KL, and never
          negative, which summing a hidden token's mass would be) -, the top-1 agreement,
          the first position where the sampled tokens part, and the mean |dlogprob| over the tokens both rows show;
  verdict the lines the manager copies into the AMD notes: both arms' read ms / tok/s and their ratio, the KL and
          top-1 agreement, and PASS only when an off-vs-floor arm was run too and the on-vs-off KL stays within
          BAR_RATIO times that floor (docs/DIVERGENCE.md's "bar 1.5x"); without a floor arm it says CHECK.

The comparison runs over the positions whose CONTEXT is the same in both arms: up to and including the first token
the two arms sample differently (at that position the context still agrees; past it the two models answer different
prompts, exactly why docs/DIVERGENCE.md reads a top-1 percentage next to the KL).

Run: /opt/llm/saguaro/.venv/bin/python tools/card_tests/ds4_w4a8_kl.py --help    (or a subcommand's --help)
The pure functions (rows, kl_rows, compare, parse_read) are unit-tested by tools/card_tests/test_ds4_w4a8_kl.py.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import park_build  # noqa: E402  (the measured-size body builder, the same one park.sh uses)

DEFAULT_TOP = 20            # TOP_LOGPROBS_MAX in serve/server.py
# the engine's own line, its two spellings: "= 0 reused + 20112 read in 5340 ms (3766.3 tok/s)" and the
# part-way read's "= 0 reused + 12288 of 98179 read in ..." (the READ is the number before the "of")
READ_LINE = re.compile(
    r"prompt (\d+) tokens = (\d+) reused \+ (\d+)(?: of \d+)? read in (\d+) ms \((\d+(?:\.\d+)?) tok/s\)")


def rows(resp: dict) -> list[dict]:
    """The answer's tokens, one entry each: {token, logprob, top: [(key, logprob), ...]} - `key` the entry's own
    bytes (two token ids can decode to the same text, and the KL compares rows position by position, so it must not
    merge them); [] for an answer that carries no logprobs."""
    try:
        content = resp["choices"][0]["logprobs"]["content"]
    except (KeyError, IndexError, TypeError):
        return []
    out = []
    for e in content or []:
        top = [(key(p), p.get("logprob")) for p in (e.get("top_logprobs") or [])]
        out.append({"token": e.get("token"), "logprob": e.get("logprob"), "key": key(e), "top": top})
    return out


def key(entry: dict):
    """A logprobs entry's identity: its bytes when it has them, its text otherwise."""
    b = entry.get("bytes")
    return tuple(b) if isinstance(b, list) and b else entry.get("token")


def kl_rows(a_top: list, b_top: list) -> float | None:
    """KL(p || q) of the two rows, over the buckets BOTH sides agree to: every token the two rows both show keeps
    its own bucket, and everything else (a row's hidden tail, and a token only ONE row ranks in its top-k) goes
    into one shared "the rest" bucket.  That is a coarsening of the true distribution, so it never inverts (a
    KL summed over buckets one side cannot see can go negative) and it is a LOWER bound on the true KL: the tail's
    own differences are lumped away.  None when either row is empty or carries no mass."""
    if not a_top or not b_top:
        return None
    pa, pb = {}, {}
    for rows_, into in ((a_top, pa), (b_top, pb)):
        for k, lp in rows_:
            if lp is None:
                continue
            into[k] = into.get(k, 0.0) + math.exp(max(float(lp), -100.0))
    if not pa or not pb:
        return None
    shared = set(pa) & set(pb)
    rest_a = max(0.0, 1.0 - sum(pa[k] for k in shared))
    rest_b = max(0.0, 1.0 - sum(pb[k] for k in shared))
    if rest_a + rest_b <= 0.0 and not shared:
        return None
    kl = 0.0
    for k in shared:
        p, r = pa[k], pb[k]
        if p > 0.0 and r > 0.0:
            kl += p * math.log(p / r)
    if rest_a > 0.0 and rest_b > 0.0:
        kl += rest_a * math.log(rest_a / rest_b)
    return kl


def shared_dlogprob(a_top: list, b_top: list) -> float | None:
    """The mean |logprob difference| over the tokens BOTH rows show (None when they share none): the answer-neutral
    reading of a small KL - the same rows, the same ordering, the numbers moved by so much."""
    pb = {k: lp for k, lp in b_top if lp is not None}
    shared = [abs(float(lp) - pb[k]) for k, lp in a_top if lp is not None and k in pb]
    return sum(shared) / len(shared) if shared else None


def compare(a_rows: list[dict], b_rows: list[dict]) -> dict:
    """The two arms' answers compared position by position while their contexts agree: the KLs (mean and max), the
    top-1 agreement, the first position whose sampled token differs (-1 when none), the mean |dlogprob|, and how
    many positions were compared.  Positions after the first difference are left out on purpose: there the arms
    continue different prompts."""
    n = min(len(a_rows), len(b_rows))
    cls = {"kl": [], "dlogprob": [], "compared": 0, "same_top1": 0, "first_diverge": -1,
           "a_tokens": len(a_rows), "b_tokens": len(b_rows)}
    for i in range(n):
        a, b = a_rows[i], b_rows[i]
        k = kl_rows(a["top"], b["top"])
        if k is not None:
            cls["kl"].append(k)
        d = shared_dlogprob(a["top"], b["top"])
        if d is not None:
            cls["dlogprob"].append(d)
        cls["compared"] += 1
        if a["token"] == b["token"]:
            cls["same_top1"] += 1
        else:
            cls["first_diverge"] = i
            break
    return cls


def merge(cls: list[dict]) -> dict:
    """One summary over several prompts' compare() results (what the shell writes to the arm-pair file)."""
    kl = [x for c in cls for x in c["kl"]]
    dl = [x for c in cls for x in c["dlogprob"]]
    compared = sum(c["compared"] for c in cls)
    same = sum(c["same_top1"] for c in cls)
    diverged = sum(1 for c in cls if c["first_diverge"] >= 0)
    first = next((c["first_diverge"] for c in cls if c["first_diverge"] >= 0), -1)
    return {"prompts": len(cls), "compared": compared, "same_top1": same,
            "top1_pct": (100.0 * same / compared) if compared else None,
            "mean_kl": (sum(kl) / len(kl)) if kl else None,
            "max_kl": max(kl) if kl else None,
            "mean_dlogprob": (sum(dl) / len(dl)) if dl else None,
            "prompts_diverged": diverged, "first_diverge": first}


def parse_read(log_text: str) -> dict:
    """The engine's own prompt-read figures from the LAST line of the shape
    "prompt N tokens = R reused + M read in X ms (Y tok/s)" (its second line of the shape is the same request's
    re-state; the reads this test does are one per request, so the last one is the one it waited for);
    {} when the text holds none."""
    got = {}
    for m in READ_LINE.finditer(log_text or ""):
        got = {"tokens": int(m.group(1)), "reused": int(m.group(2)), "read": int(m.group(3)),
               "read_ms": int(m.group(4)), "read_tok_s": float(m.group(5))}
    return got


def read_kv(path: str) -> dict:
    """A key=value file this tool writes (the way park_beside_stream.py reads its .stats)."""
    out = {}
    try:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.startswith("#"):
                k, _, v = line.partition("=")
                out[k.strip()] = v.strip()
    except OSError:
        pass
    return out


def write_kv(path: str, values: dict, comment: str = "") -> None:
    with open(path, "w", encoding="utf-8") as fh:
        if comment:
            fh.write(f"# {comment}\n")
        for k, v in values.items():
            fh.write(f"{k}={v}\n")


def number(kv: dict, key: str) -> float | None:
    try:
        return float(kv[key])
    except (KeyError, TypeError, ValueError):
        return None


# ---- the two commands that talk to a server -------------------------------------------------------------------

def cmd_body(a) -> int:
    model = a.model or fetch_model(a.port)
    measure = park_build.measure_with_server(a.port) if a.port else (lambda msgs: (0, 0))
    try:
        msgs, count = park_build.build(a.size, a.seed, a.question, "", measure)
    except (OSError, ValueError, urllib.error.URLError) as e:
        reason = (e.read().decode("utf-8", "replace")[:200] if isinstance(e, urllib.error.HTTPError) else str(e))
        print(f"ds4_w4a8_kl: /tokenize on port {a.port} failed ({reason}): the size falls back to "
              f"{park_build.FALLBACK_CHARS_PER_TOKEN} characters a token", file=sys.stderr)
        msgs, count = park_build.messages(park_build.filler(int(a.size * park_build.FALLBACK_CHARS_PER_TOKEN)),
                                         a.seed, a.question, ""), -1
    body = park_build.make_body(msgs)
    body["model"] = model
    body["max_tokens"] = a.max_tokens
    if a.logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = a.top
    Path(a.out).write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
    print(f"ds4_w4a8_kl: {a.out}: asked {a.size} tokens, built {count if count >= 0 else '~' + str(a.size)} "
          f"(model {model}, max_tokens {a.max_tokens}, top_logprobs {a.top})")
    return 0


def fetch_model(port: int) -> str:
    """The served model id ("m" when no server answers: the bodies can still be written and read back offline,
    which is what tools/card_tests/test_ds4_w4a8_kl.py does; `ask` overwrites it when --model is given)."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=60) as r:
            return json.loads(r.read())["data"][0]["id"]
    except (OSError, ValueError, urllib.error.URLError) as e:
        print(f"ds4_w4a8_kl: no /v1/models on port {port} ({e}): the body keeps the placeholder model id",
              file=sys.stderr)
        return "m"


def cmd_ask(a) -> int:
    body = json.loads(Path(a.body).read_text(encoding="utf-8"))
    if a.model:
        body["model"] = a.model
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions",
                                 data=json.dumps(body, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=a.timeout) as r:
            out = json.loads(r.read())
    except urllib.error.HTTPError as e:      # the server's body names the reason (a 400 on the size or on logprobs)
        print(f"ds4_w4a8_kl: HTTP {e.code} {e.reason}: {e.read().decode('utf-8', 'replace')[:400]}", file=sys.stderr)
        return 1
    Path(a.out).write_text(json.dumps(out), encoding="utf-8")
    rws = rows(out)
    text = "".join(x["token"] or "" for x in rws) if rws else \
        (out.get("choices", [{}])[0].get("message", {}).get("content") or "")
    print(f"ds4_w4a8_kl: {a.out}: {len(rws)} tokens with logprobs, "
          f"finish {out.get('choices', [{}])[0].get('finish_reason')}: {text[:70]!r}")
    if a.expect_logprobs and not rws:
        return 2                             # a KL prompt whose answer carries no logprobs measures nothing
    return 0


def cmd_readms(a) -> int:
    try:
        with open(a.log, "r", encoding="utf-8", errors="replace") as fh:
            fh.seek(a.start)
            text = fh.read()
    except OSError as e:
        print(f"ds4_w4a8_kl: cannot read {a.log}: {e}", file=sys.stderr)
        return 1
    got = parse_read(text)
    if not got:
        print(f"ds4_w4a8_kl: no 'prompt N tokens = R reused + M read in X ms (Y tok/s)' line in {a.log} "
              f"after byte {a.start} - the request did not read a prompt, or the engine words it differently",
              file=sys.stderr)
        return 1
    write_kv(a.out, got, f"the arm's read, from {a.log} after byte {a.start}")
    print(f"ds4_w4a8_kl: {a.out}: read {got['read']} of {got['tokens']} tokens "
          f"({got['reused']} reused) in {got['read_ms']} ms, {got['read_tok_s']} tok/s")
    return 0


def cmd_kl(a) -> int:
    if len(a.a) != len(a.b) or not a.a:
        print("ds4_w4a8_kl: kl wants the same number of --a and --b answers (one pair per prompt)", file=sys.stderr)
        return 2
    cls, empty = [], 0
    for pa, pb in zip(a.a, a.b):
        ra, rb = rows(json.loads(Path(pa).read_text(encoding="utf-8"))), \
                 rows(json.loads(Path(pb).read_text(encoding="utf-8")))
        if not ra or not rb:
            print(f"ds4_w4a8_kl: {pa} / {pb}: "
                  f"{len(ra)} and {len(rb)} tokens with logprobs - an answer without them carries nothing to compare",
                  file=sys.stderr)
            empty += 1
            continue
        cls.append(compare(ra, rb))
    if not cls:
        return 1
    s = merge(cls)
    s["empty_answers"] = empty
    write_kv(a.out, s, f"{', '.join(Path(p).name for p in a.a)} against "
                       f"{', '.join(Path(p).name for p in a.b)}")
    print(f"ds4_w4a8_kl: {a.out}: {s['compared']} positions compared, top-1 {fmt_pct(s['top1_pct'])}, "
          f"mean KL {fmt(s['mean_kl'], 6)}, max KL {fmt(s['max_kl'], 6)}, "
          f"{s['prompts_diverged']} of {s['prompts']} prompts diverged (first at position {s['first_diverge']})")
    return 0


def fmt(v, places=6) -> str:
    return "none" if v is None else f"{v:.{places}f}"


def fmt_pct(v) -> str:
    return "none" if v is None else f"{v:.2f}%"


def verdict_text(on: dict, floor: dict, read_off: dict, read_on: dict, bar: float) -> tuple[list, str]:
    """The report's lines and the verdict word (PASS / CHECK / FAIL): PASS needs a floor arm, because a KL of its
    own says nothing - only a KL against the same-engine-off-vs-itself floor does (docs/DIVERGENCE.md's 1.5x)."""
    ratio, fl = number(on, "mean_kl"), number(floor, "mean_kl")
    ro, rn = number(read_off, "read_ms"), number(read_on, "read_ms")
    lines = ["  read:   off %s ms (%s tok/s, %s tokens read, %s reused)   on %s ms (%s tok/s, %s tokens read, "
             "%s reused)" % (read_off.get("read_ms", "?"), read_off.get("read_tok_s", "?"), read_off.get("read", "?"),
                             read_off.get("reused", "?"), read_on.get("read_ms", "?"), read_on.get("read_tok_s", "?"),
                             read_on.get("read", "?"), read_on.get("reused", "?"))]
    if ro and rn:
        sp = ro / rn
        lines.append(f"  read speed on/off: {sp:.3f}x - the FP8 path reads the prompt {(sp - 1) * 100.0:+.1f}% "
                     f"faster (a negative figure is slower); {rn:.0f} ms against {ro:.0f} ms for the same prompt")
    lines.append(f"  top-1:  off-vs-on {pct(on)} agreement"
                 + (f"   off-vs-floor {pct(floor)}" if number(floor, "top1_pct") is not None else ""))
    lines.append(f"  KL:     off-vs-on mean {fmt(ratio)} (max {fmt(number(on, 'max_kl'))}); "
                 f"off-vs-floor mean {fmt(fl)} (max {fmt(number(floor, 'max_kl'))})")
    first = number(on, "first_diverge")
    if first is not None and first >= 0:
        lines.append(f"  the arms' first different token sits at position {first:.0f} of "
                     f"{number(on, 'compared') or 0:.0f} compared, in {number(on, 'prompts_diverged') or 0:.0f} "
                     f"of {number(on, 'prompts') or 0:.0f} prompts")
    if ratio is None:
        return lines, ("FAIL", "no KL was measured (an answer carried no logprobs - does this engine write LP "
                               "lines? the serve log says so when it answers without them)")
    if fl is None:
        return lines, ("CHECK", f"no off-vs-floor arm, so the {ratio:.6f} mean KL has nothing to be against: re-run "
                                f"with ARMS=\"off floor on\" (a third load answering the same bodies with the switch "
                                f"off again) and read it against {bar}x that floor")
    ok = ratio <= bar * fl
    return lines, (("PASS" if ok else "FAIL"),
                   f"the on arm's mean KL {ratio:.6f} against a floor of {fl:.6f} (bar {bar}x = {bar * fl:.6f}), "
                   f"top-1 agreement {pct(on)}"
                   + (" - the two off loads agreed bit for bit, so every nats here is a real answer change"
                      if fl == 0.0 and ratio > 0.0 else "")
                   + ("" if ro and rn else " (no read figures for one arm)")
                   + ("; a FAIL or a CHECK leaves the switch off, which is what ships anyway" if not ok else ""))


def pct(kv: dict) -> str:
    v = number(kv, "top1_pct")
    return "none" if v is None else f"{v:.2f}%"


def cmd_verdict(a) -> int:
    on, floor = read_kv(a.kl), read_kv(a.floor or "")
    ro, rn = read_kv(a.read_off), read_kv(a.read_on)
    lines, (word, why) = verdict_text(on, floor, ro, rn, a.bar_ratio)
    for ln in lines:
        print(ln)
    print(f"{word}: {why}")
    return {"PASS": 0, "CHECK": 2, "FAIL": 1}[word]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("body", help="build one logprobs request body at a measured token size")
    b.add_argument("--out", required=True)
    b.add_argument("--size", type=int, default=512)
    b.add_argument("--seed", default="w4a8")
    b.add_argument("--question", default="Summarise the reference in one short sentence.")
    b.add_argument("--max-tokens", type=int, default=48)
    b.add_argument("--top", type=int, default=DEFAULT_TOP)
    b.add_argument("--logprobs", type=int, default=1, help="0: an ordinary request (the prompt-read arm)")
    b.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8091")))
    b.add_argument("--model", default="")
    b.set_defaults(fn=cmd_body)
    q = sub.add_parser("ask", help="send one body and keep the answer with its logprobs")
    q.add_argument("--body", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8091")))
    q.add_argument("--model", default="")
    q.add_argument("--timeout", type=float, default=3600.0)
    q.add_argument("--expect-logprobs", type=int, default=1,
                   help="0: an ordinary answer is enough (the prompt-read request); 1: no logprobs, no measurement")
    q.set_defaults(fn=cmd_ask)
    r = sub.add_parser("readms", help="the engine's own prompt-read figures after a byte offset")
    r.add_argument("--log", required=True)
    r.add_argument("--start", type=int, default=0)
    r.add_argument("--out", required=True)
    r.set_defaults(fn=cmd_readms)
    k = sub.add_parser("kl", help="two arms' answers: KL, top-1 agreement, first divergence")
    k.add_argument("--a", nargs="+", required=True)
    k.add_argument("--b", nargs="+", required=True)
    k.add_argument("--out", required=True)
    k.set_defaults(fn=cmd_kl)
    v = sub.add_parser("verdict", help="the numbers and the PASS / CHECK / FAIL line")
    v.add_argument("--kl", required=True, help="the off-vs-on kl file")
    v.add_argument("--floor", default="", help="the off-vs-floor kl file (the noise floor), if it was run")
    v.add_argument("--read-off", required=True)
    v.add_argument("--read-on", required=True)
    v.add_argument("--bar-ratio", type=float, default=float(os.environ.get("BAR_RATIO", "1.5")))
    v.set_defaults(fn=cmd_verdict)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
