"""serve/families/qwen4.py - Qwen4's piece of serve/families/, out of serve/server.py
(PLAN-p11-server-split-c; ref/ARCH-16-server-split.md's serve/families/ line: templates, tokens, tool parsing).

Qwen4-35B-A3B's prompt tokenized segment by segment as Qwen's own encoder defines the training format
(serve/qwen4_encoding.py): the one method that is Qwen4's alone.  serve/server.py's Service._qwen4_ids is
the thin delegator; render_ids (serve/families/__init__.py) reaches it through the Service, so a test's
patch of Service._qwen4_ids still holds.  Move-only, no behaviour changed.

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations


def qwen4_ids(svc, messages, tools, kwargs, suffix):
    """Qwen4-35B-A3B's prompt tokenized segment by segment, as Qwen's encoder defines the training format: a
    data segment never parses a control token and BPE never merges across it.  None: the encoder refused (the
    jinja path serves the request)."""
    try:
        segs = svc.template.qwen4_segments(messages, tools, **kwargs)
    except Exception as e:
        print(f"[qwen4] segment encoder refused ({type(e).__name__}: {e}); jinja render for this request", flush=True)
        return None
    ids = []
    for s in segs:
        ids += svc.tok.encode(s.text, parse_special=True, plain=() if s.allow_special else [(0, len(s.text))])
    return ids + (svc.tok.encode(suffix, parse_special=True) if suffix else [])
