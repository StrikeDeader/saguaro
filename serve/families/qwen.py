"""serve/families/qwen.py - the Qwen family's piece of serve/families/, out of serve/server.py
(PLAN-p11-server-split-c; ref/ARCH-16-server-split.md's serve/families/ line: templates, tokens, tool parsing).

The Qwen family's own way of closing a thinking block the SERVER closed (upstream 92b457276): the tokens the
engine goes on from, written the way the template renders that turn in the next request's history - Qwen3.x's
with its newlines, Qwen4's compact (its qwen4 flag inside this one method).  serve/server.py's
Service._closed_as_rendered is the thin delegator.  Move-only, no behaviour changed.

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations


def closed_as_rendered(svc, ids, produced, think_end):
    """Upstream 92b457276: when the SERVER closes the thinking, the tokens the engine goes on from are written the way
    a Qwen3.x template renders that turn in the next request's history - `<think>\\n` + reasoning.strip() +
    `\\n</think>\\n\\n` - in the tokenizer's own ids, not a bare close after the last token (which read back
    differently and cost the whole answer again).  What the client got is unchanged.  None: as before."""
    if not getattr(svc.template, "qwen", False) or not produced:
        return None
    tok = svc.tok
    nl, open_ = tok.encode("\n"), tok.encode("<think>", parse_special=True)
    compact = getattr(svc.template, "qwen4", False)   # (Qwen4: <think> + reasoning.strip() + </think>, no newlines)
    if compact:
        if len(open_) != 1 or not ids or ids[-1] != open_[0]:
            return None
    elif len(nl) != 1 or len(open_) != 1 or len(ids) < 2 or list(ids[-2:]) != [open_[0], nl[0]]:
        return None
    if any(t in set(svc.stop_ids) | {think_end, open_[0]} for t in produced):
        return None
    try:
        text = b"".join(tok.token_bytes(t) for t in produced).decode("utf-8")
    except (UnicodeDecodeError, AttributeError, KeyError, IndexError):
        return None
    body = text.strip()
    if not body:
        return None
    if compact:
        return tok.encode(body) + [think_end]
    canon = tok.encode("\n" + body + "\n")   # (the chunk between <think> and </think> in the next render)
    if not canon or canon[0] != nl[0]:
        return None
    return canon[1:] + [think_end] + tok.encode("\n\n")
