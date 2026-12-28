"""serve/logprobs.py - the logprobs every engine's wire carries to the server (OpenAI's `logprobs` /
`top_logprobs`): what a request asks for, the token shape an engine that reports them yields, and the LP line's
fields as they are read.  Split out of serve/server.py (host-logprobs-142) so the engines' drivers
(serve/model_host.py's blp frames, serve/qfn_engine.py's LP lines) and the server share one definition;
serve/server.py re-exports every name here, as its tests have always imported them.

The engine reports, for each token it writes, the token's logprob and its row's n most likely, from the model's
softmax after the request's penalties, at temperature 1 and before top_k / top_p / min_p (OpenAI's convention:
the same numbers whatever the request's temperature).  Only a request that asks gets them; an engine that does
not say INFO logprobs=<n> answers without them (Service.check_request drops the keys, as in 1.4.0 - a 400 would
break clients that always ask), and /health's capabilities say what it reports.
"""
from __future__ import annotations

import re

__all__ = ["TOP_LOGPROBS_MAX", "LOGPROB_FLOOR", "logprobs_of", "logprobs_asked", "LpToken", "parse_lp", "lp_attach"]

TOP_LOGPROBS_MAX = 20
LOGPROB_FLOOR = -9999.0           # OpenAI's logprob for a token the model gives no chance (-inf is no JSON number)


def logprobs_of(req: dict | None) -> int | None:
    """The engine's logprobs=<n> for a request (n alternatives a token, 0..20), None when it does not ask.
    OpenAI's chat completions: "logprobs": true asks, "top_logprobs" (0..20, 0 when absent) says how many alternatives;
    top_logprobs without logprobs true, or a value of the wrong type, is a 400 (ValueError) naming the field.  (The
    Responses API's include / top_logprobs arrive here in this form: serve/responses.py's normalize_request.)"""
    lp, top = (req or {}).get("logprobs"), (req or {}).get("top_logprobs")
    if lp is not None and not isinstance(lp, bool):
        raise ValueError("logprobs: true or false")
    if isinstance(top, str) and re.fullmatch(r"\s*\d+\s*", top):
        top = int(top)
    if top is not None:
        if isinstance(top, bool) or not isinstance(top, int) or not 0 <= top <= TOP_LOGPROBS_MAX:
            raise ValueError(f"top_logprobs: an integer from 0 to {TOP_LOGPROBS_MAX}")
        if lp is not True:
            raise ValueError("top_logprobs: it needs \"logprobs\": true")
    return (top or 0) if lp is True else None


def logprobs_asked(req: dict | None) -> int | None:
    """logprobs_of() for a request already checked (Service.check_request): None for one it would refuse."""
    try:
        return logprobs_of(req)
    except ValueError:
        return None


class LpToken(int):
    """A token id from an engine asked for logprobs: the id itself, as every token goes through the server (the stop
    ids, the loop guard, fair slices), with its LP line's figures in `lp` - (its logprob, [(id, logprob), ...] its
    row's most likely, most likely first) - or None when the engine wrote none for it."""
    lp = None


def parse_lp(fields: list[str]):
    """An LP line's fields after its tag (`LP [<rid>]`): `<id> <logprob> <id>:<logprob> ...` -> (id, logprob,
    [(id, logprob), ...]); None for a line that does not read (cut short)."""
    try:
        top = []
        for f in fields[2:]:
            i, _, v = f.partition(":")
            top.append((int(i), float(v)))
        return int(fields[0]), float(fields[1]), top
    except (IndexError, ValueError):
        return None


def lp_attach(tok: LpToken, fields: list[str]) -> LpToken:
    """The token's LP line (its fields after the tag) into tok.lp, when the line is that token's."""
    got = parse_lp(fields)
    if got is not None and got[0] == int(tok):
        tok.lp = (got[1], got[2])
    return tok