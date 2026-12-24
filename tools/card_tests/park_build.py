#!/usr/bin/env python3
"""tools/card_tests/park_build.py - build one park.sh request body at an ASKED token size (park.sh's builder).

WHY THE OLD BUILDER MISSED (the 150000 case answering 400 at once).  It took the asked size for a char count:
the filler string was cut at N*5 characters, five characters to a token.  These words run through the model's
real tokenizer at well over a token a word (the pack's BPE splits "charlie", "foxtrot", "juliet" and their
like), so a "150000 token" conversation came to more than the model's 262144-token context on its own: the
server's prepare() found room = max_context - 8 - prompt < max_tokens and raised ContextOverflow (serve/
server.py), answered as a 400 "maximum context length is ... tokens" before the engine read anything - and
park.sh's api() printed only the traceback, never the 400's body with the reason.

THE FIX MEASURES INSTEAD OF GUESSING.  The server counts a chat prompt without running it: POST /tokenize with
"messages" answers {"count", "max_model_len"} - the same template, thinking level and tokenizer as the request
itself, and the same max_model_len prepare() checks the prompt against (the probe is safe: /tokenize never
rejects, only prepare() does).  So the builder sends the body once per try, reads the real count back, and re-
scales the filler length - a secant solve on the last two tries - until the count lands within TOL (5 %) of
the asked size, never above cap = max_model_len - MAX_TOKENS - MARGIN.  No tokenizer import, no guessing at
the words-per-token ratio: whatever the model's real ratio is, the count comes from the server.

If /tokenize is missing or fails (a server too old to have it), it falls back to the old arithmetic with a
warning - a rough 2 characters a token for this word list - and park.sh's api() will then print the server's
400 body, the reason, if the size still misses.

Run as the script park.sh calls it (see build() for the same thing as a library, measure injectable - the unit
test tools/card_tests/test_park_build.py drives it with no server):

    PORT=8092 park_build.py FILE N SEED-WORD "user text" [assistant-reply]

writes FILE: the {"model", "messages", "max_tokens", "temperature"} body, sized to N tokens and under the cap.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

WORDS = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "16"))   # the reply cap park.sh sends (MAX_TOKENS= for a longer
#                                                      answer - amd_ds4mm3_rerun.sh asks 128); prepare():
#                                                      prompt + max_tokens + CTX_SLACK (8) must fit
MARGIN = 40            # CTX_SLACK (8) with room over it: the a2 turn's few extra tokens never tip the cap
TOL = 0.05             # the asked size, plus or minus five per cent
FALLBACK_CHARS_PER_TOKEN = 2.0   # only when /tokenize cannot answer: measured for this word list's BPE


def filler(n_chars: int) -> str:
    """The filler text: the ten words, space-joined, cut to exactly n_chars characters (0 -> ""); the words keep
    their separating spaces at the repeats' joints, only the cut itself can end mid-word."""
    if n_chars <= 0:
        return ""
    line = " ".join(WORDS) + " "
    return (line * (n_chars // len(line) + 2))[:n_chars]


def messages(filler_text: str, seed: str, text: str, reply: str = "") -> list[dict]:
    """The conversation around the filler - system reference, user question, and for the a2 body the assistant's
    previous answer replayed before a second question (exactly what park.sh sends)."""
    msgs = [{"role": "system", "content": f"Reference {seed}: {filler_text}"}, {"role": "user", "content": text}]
    if reply:
        msgs = msgs[:-1] + [{"role": "assistant", "content": reply}, {"role": "user", "content": text}]
    return msgs


def make_body(msgs: list[dict]) -> dict:
    return {"model": "m", "messages": msgs, "max_tokens": MAX_TOKENS, "temperature": 0}


def solve_length(points: list[tuple[int, int]], target: int) -> int:
    """The next filler char count for `target` tokens, from (chars, count) measurements so far: the secant
    through the last two (count is near-linear in the filler's chars); the last point scaled to the target if
    there is no second point to solve through."""
    x1, c1 = points[-1]
    if len(points) >= 2:
        x0, c0 = points[-2]
        if x1 != x0 and c1 != c0:
            b = (c1 - c0) / (x1 - x0)
            if b > 0:
                return max(0, int(round(x1 + (target - c1) / b)))
    if c1 > 0:
        return max(0, int(round(x1 * target / c1)))
    return max(0, int(target * FALLBACK_CHARS_PER_TOKEN))


def build(n: int, seed: str, text: str, reply: str, measure) -> tuple[list[dict], int]:
    """The conversation of (as close to) n tokens as the measurements get, and its measured count.

    measure(msgs) -> (count, max_model_len | 0): the prompt's token count for these very messages (the a2 body
    measures the a2 messages, the a body the a messages).  It stops at TOL of n under the cap, and when n
    itself would not fit, it aims for the cap instead - a size the server will take.
    """
    target = max(0, int(n))
    points: list[tuple[int, int]] = []
    cap: int | None = None
    best: tuple[tuple[bool, int], list[dict], int] | None = None   # ((fits, score), msgs, count)
    x = int(target * 5)                                       # the old builder's guess: only the first probe
    for _ in range(6):
        msgs = messages(filler(x), seed, text, reply)
        count, mml = measure(msgs)
        if mml:
            cap = max(0, int(mml) - MAX_TOKENS - MARGIN)
        points.append((x, count))
        fits = cap is None or count <= cap
        # one that fits the cap always beats one that does not; among those that fit, closest to the asked n;
        # among those that cannot fit, closest to the cap from above (the smallest body the server will take)
        score = -abs(count - target) if fits else (cap - count)
        if best is None or (fits, score) > best[0]:
            best = ((fits, score), msgs, count)
        if fits and abs(count - target) <= TOL * target:
            return msgs, count
        want = target if cap is None or target <= cap else cap
        x_next = solve_length(points, want)
        if x_next == x:
            break
        x = x_next
    if best is None:                                          # measure() raised: the caller decides
        return messages(filler(0), seed, text, reply), 0
    if not best[0][0]:
        print(f"park_build: {best[2]} tokens will not fit the cap even with no filler "
              f"(asked {target}): the overhead alone is over it", file=sys.stderr)
    return best[1], best[2]


def measure_with_server(port: int):
    """measure() over HTTP: POST /tokenize with the body's messages, answer {"count", "max_model_len"}.
    Raises on a transport error or an answer without a count (main() turns that into the fallback)."""
    def measure(msgs: list[dict]) -> tuple[int, int]:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/tokenize",
                                     data=json.dumps(make_body(msgs)).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            out = json.loads(r.read())
        if not isinstance(out, dict) or not isinstance(out.get("count"), int):
            raise ValueError(f"/tokenize answered {out!r}")
        mml = out.get("max_model_len")
        return out["count"], int(mml) if isinstance(mml, int) else 0
    return measure


def main(argv: list[str]) -> int:
    if len(argv) < 5:
        print("usage: park_build.py FILE N SEED-WORD \"user text\" [assistant-reply]   (PORT= env)", file=sys.stderr)
        return 2
    f, n, seed, text = argv[1], int(argv[2]), argv[3], argv[4]
    reply = argv[5] if len(argv) > 5 else ""
    port = int(os.environ.get("PORT", "8092"))
    try:
        msgs, count = build(n, seed, text, reply, measure_with_server(port))
    except (OSError, ValueError, urllib.error.URLError) as e:
        reason = e.read().decode("utf-8", "replace")[:300] if isinstance(e, urllib.error.HTTPError) else str(e)
        print(f"park_build: /tokenize on port {port} failed ({reason}); falling back to "
              f"{FALLBACK_CHARS_PER_TOKEN} characters a token - the server's own 400 body will say if that misses",
              file=sys.stderr)
        x = max(0, int(n * FALLBACK_CHARS_PER_TOKEN))
        msgs, count = messages(filler(x), seed, text, reply), -1
    with open(f, "w", encoding="utf-8") as fh:
        json.dump(make_body(msgs), fh, ensure_ascii=False)
    got = f"{count} tokens" if count >= 0 else f"~{n} tokens (uncounted)"
    print(f"park_build: {f}: asked {n}, built {got} ({len(msgs)} messages)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
