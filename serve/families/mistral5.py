"""serve/families/mistral5.py - NemoChonk's piece of serve/families/, beside serve/mistral5_encoding.py.

The chat format itself lives in serve/mistral5_encoding.py: the pack's own Mistral-style template (the pin at
tools/mistral5/chat_template.jinja - the published GGUF's own tokenizer.chat_template key, the manager's read
off the pack; ported to Python and checked against the jinja case for case by
serve/test_mistral5_encoding.py), the streaming answer parser
(Mistral5Rewriter, with Basalt #3201's in-string marker rule), and the family's own numbers - the stops (the
EOS), the model card's sampling (temperature 1.0, top_p 1.0, min_p 0.005), the reasoning efforts (low / high /
max, the default high, "thinking off" low) and answer_reserve 32K.  What is NemoChonk's alone on the server's
side is gathered here, as serve/families/glimmer.py is Glimmer's: the required call's opening, the parser's
flag, the stops and the sampling the server's branches reach through.  The prompt goes the ordinary way
(render_ids -> ChatTemplate.render's mistral5 branch); the engine is N1.1's, not this job's.

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

from serve import mistral5_encoding as M

FAMILY = "mistral5"
NAME = "NemoChonk-Nano-95B-A7B-Preview"     # the model's own name (mistralai/NemoChonk-Nano-95B-A7B-Preview)
TEMPLATE = "tools/mistral5/chat_template.jinja"   # the pack's own template (the GGUF's chat_template key; the README says so)
# The fixture's ids (tools/test_mistral5_tokenizer.py's vocabulary, the real template's marks after the byte
# alphabet and the merge chain - MARKS, in the order they sit there): the release's GGUF replaces them (its own
# vocabulary names [THINK] / [/THINK] tokens 34 / 35); the server resolves the marks through the loaded
# tokenizer either way (its stop_ids and specials), so nothing here is load-bearing until the real vocabulary
# lands.
SPECIALS = {"bos": 265, "eos": 266, "tool_calls": 273, "image": 274, "args": 275, "think": 276, "think_end": 277}


def force_prefill(name: str = "") -> str:
    """A required tool call's opening: [TOOL_CALLS], the tool's name and [ARGS] when there is one (the model
    writes the JSON object after it).  With no name (any tool) the marker alone and the model names the tool
    itself."""
    return M.force_prefill(name)


def parser_kwargs() -> dict:
    """OutputParser's kwargs for a NemoChonk answer (its [TOOL_CALLS] lines go through Mistral5Rewriter)."""
    return {"mistral5": True}


def stops() -> tuple:
    """The marker texts that end a turn server-side: the EOS (</s>) - the mark the template writes after every
    assistant turn.  [/INST] closes the user turn inside the prompt (never the model's answer), and the
    vocabulary has no single-token <|im_end|>-style turn end, so the EOS is the turn's end."""
    return M.STOP_TOKENS


def sampling() -> dict:
    """The model card's sampling (PLAN-nemochonk's N1.5 row: temperature 1.0 / top_p 1.0 / min_p 0.005)."""
    return dict(M.SAMPLING)


def effort_for(level) -> str:
    """A client's reasoning level -> the template's reasoning_effort; see serve.mistral5_encoding.effort_for."""
    return M.effort_for(level)
