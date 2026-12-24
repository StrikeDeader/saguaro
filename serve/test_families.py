"""serve/test_families.py - the families' template, token and tool-parsing surface (serve/families/, out of
serve/server.py; PLAN-p11-server-split-c, ref/ARCH-16-server-split.md's families line) pinned against the output
the code gave BEFORE the move: every family's chat template in the tree renders a fixed set of conversations
(tools, an image, thinking on and off, a looping conversation) through the moved methods - render_ids,
chat_prompt, tokenize, detokenize, count_tokens, _qwen4_ids, _collapse, _opens_thinking, _closed_as_rendered -
and every result is compared, byte for byte, with serve/fixtures/families_golden.json.

    python -m unittest serve.test_families

The golden file is the pin: the move may relocate these methods, it may not change what they return (the
exceptions too - type and message - are part of today's output).  Regenerating it is a code change, not a
test fix: a diff in here means the move changed behaviour.

Offline, no GPU, no engine, no card: the templates are the tree's own jinja files, the tokenizer the tests'
byte tokenizer with every family's tags as single tokens, the engine a stub with a max_context.
"""
from __future__ import annotations

import contextlib
import io
import json
import threading
import types
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate, literal_tags
from serve.server import ByteTokenizer, Service

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "serve" / "fixtures" / "families_golden.json"

FAMILIES = {
    "qwen3": "serve/chat_template.jinja",
    "glm5": "serve/glm5_chat_template.jinja",
    "qwen4": "tools/qwen4/chat_template.jinja",
    "deepseek": "tools/ds4/chat_template.jinja",
    "ernie55": "tools/ds4/ernie55_chat_template.jinja",
    "minimax": "tools/mm3/chat_template.jinja",
    "inkling2": "tools/ik2/chat_template.jinja",
    "ling": "tools/ling/chat_template.jinja",
    "hy4": "serve/fixtures/hy4_flash/chat_template.jinja",
}


class FamTok(ByteTokenizer):
    """The byte tokenizer with every family's tags as single tokens (the specials a real pack's tokenizer would
    name), so mark_literals and the parse_special paths run as they do with a pack."""
    SPECIALS = ByteTokenizer.SPECIALS + [
        "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_calls>", "</tool_calls>",
        "<|user|>", "<|assistant|>", "<|observation|>", "<think:opensource>", "</think:opensource>"]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"eos": 256 + 1}

    def token_bytes(self, i):
        return self.SPECIALS[i - 256].encode() if i >= 256 else bytes([i])


TOOLS = [{"type": "function", "function": {"name": "bash", "description": "run a command",
                                           "parameters": {"type": "object",
                                                          "properties": {"cmd": {"type": "string"}}}}}]
CALL = {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": {"cmd": "ls -la"}}}

# The fixed conversations: plain, system, thinking off / on / low / xhigh, a past turn's reasoning, a tool
# round, a picture, and a conversation that loops across turns (the collapse path).
CONVS = {
    "plain": ([{"role": "user", "content": "Hello"}], None, {}),
    "system": ([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}], None, {}),
    "thinking off": ([{"role": "user", "content": "Hi"}], None, {"enable_thinking": False}),
    "thinking on": ([{"role": "user", "content": "Hi"}], None, {"enable_thinking": True}),
    "low effort": ([{"role": "user", "content": "Hi"}], None, {"reasoning_effort": "low"}),
    "xhigh effort": ([{"role": "user", "content": "Hi"}], None, {"reasoning_effort": "xhigh"}),
    "multi turn": ([{"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello! ", "reasoning_content": " thinking about it \n"},
                    {"role": "user", "content": "And now?"}], None, {}),
    "tools": ([{"role": "user", "content": "list files"},
               {"role": "assistant", "content": "", "reasoning_content": "use bash", "tool_calls": [CALL]},
               {"role": "tool", "tool_call_id": "c1", "content": "a.txt\nb.txt"}], TOOLS, {}),
    "image": ([{"role": "user", "content": [{"type": "text", "text": "what is this?"},
                                              {"type": "image", "source": "https://example.test/pic0.png"}]}],
               None, {}),
    "loop": ([{"role": "user", "content": "a"},
              {"role": "assistant", "content": "the same paragraph the model wrote before"},
              {"role": "user", "content": "a"},
              {"role": "assistant", "content": "the same paragraph the model wrote before"}], None, {}),
}

# The picture conversation's messages in OpenAI form (what a client sends; openai_to_messages normalizes them to
# the template's list form above): the request-based ops (chat_prompt, tokenize, count_tokens) take the request.
REQ_CONVS = {
    "image": [{"role": "user", "content": [{"type": "text", "text": "what is this?"},
                                             {"type": "image_url", "image_url": {"url": "https://example.test/pic0.png"}}]}],
}

OPENS = ["x<think>", "x</think>", "x<think:opensource>", "plain text", ""]


def _service(template: ChatTemplate) -> Service:
    """A Service with only what the moved methods read (the rest of __init__ is queues, keys and engine state)."""
    tok = FamTok()
    svc = Service.__new__(Service)
    svc.template, svc.tok = template, tok
    svc.literals = literal_tags(tok.special_tokens)
    svc.mcp, svc.default_effort, svc.vision = None, None, None
    svc.engine = types.SimpleNamespace(max_context=32768)
    svc.status_lock = threading.Lock()
    svc.loop_guard_counts = {"detected": 0, "penalised": 0, "thinking_closed": 0, "stopped": 0,
                             "tool_repeats": 0, "tool_blocked": 0, "collapsed": 0, "kept_going": 0}
    svc.stop_ids = set(tok.special_tokens.values())
    return svc


def call(fn):
    """Today's output of one call: its result (JSON form, tuples as lists), or the exception's type and message -
    the exceptions are part of what the move must not change either."""
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return {"ok": json.loads(json.dumps(fn()))}
    except Exception as e:                                    # noqa: BLE001 - the pin records whatever comes out
        return {"error": f"{type(e).__name__}: {e}"}


def compute() -> dict:
    """Every family's every pinned call, as the fixture holds it."""
    out = {}
    for fam, rel in FAMILIES.items():
        svc = _service(ChatTemplate(ROOT / rel))
        tok = svc.tok
        open_id = tok.encode("<think>", parse_special=True)[0]
        nl_id = tok.encode("\n")[0]
        think_end = tok.special_tokens["</think>"]
        res = {"convs": {}}
        for name, (msgs, tools, kw) in CONVS.items():
            req_msgs = REQ_CONVS.get(name, msgs)
            req = {"messages": req_msgs} if tools is None else {"messages": req_msgs, "tools": tools}
            res["convs"][name] = {
                "render": call(lambda: svc.render_ids(msgs, tools, {**kw, "add_generation_prompt": True})),
                "render_noprefix": call(lambda: svc.render_ids(msgs, tools, {**kw, "add_generation_prompt": False}, "")),
                "chat_prompt": call(lambda: svc.chat_prompt(req)),
                "tokenize": call(lambda: svc.tokenize(req)),
                "count_tokens": call(lambda: svc.count_tokens(req)),
                "qwen4_ids": call(lambda: svc._qwen4_ids(msgs, tools, {**kw, "add_generation_prompt": True}, "")),
                "collapse": call(lambda: svc._collapse(msgs)),
            }
        res["tokenize_content"] = {
            "plain": call(lambda: svc.tokenize({"content": "Hello"})),
            "special": call(lambda: svc.tokenize({"content": "Hi <|im_end|>"})),
            "no_parse": call(lambda: svc.tokenize({"content": "Hi <|im_end|>", "parse_special": False})),
            "add_special": call(lambda: svc.tokenize({"content": "Hi", "add_special": True})),
            "bad": call(lambda: svc.tokenize({"content": 3})),
        }
        res["detokenize"] = {
            "ok": call(lambda: svc.detokenize({"tokens": [72, 101, tok.special_tokens["<|im_start|>"]]})),
            "not_a_list": call(lambda: svc.detokenize({"tokens": "1,2"})),
            "negative": call(lambda: svc.detokenize({"tokens": [1, -1]})),
        }
        res["opens_thinking"] = {s: call(lambda s=s: svc._opens_thinking(s)) for s in OPENS}
        res["closed_as_rendered"] = {
            "open_then_nl": call(lambda: svc._closed_as_rendered([65, open_id, nl_id],
                                                                  tok.encode("Still thinking."), think_end)),
            "open_only": call(lambda: svc._closed_as_rendered([65, open_id], tok.encode("Done."), think_end)),
            "stop_in_produced": call(lambda: svc._closed_as_rendered([65, open_id, nl_id],
                                                                      tok.encode("Still ") + [think_end], think_end)),
            "empty_body": call(lambda: svc._closed_as_rendered([65, open_id, nl_id], tok.encode("   "), think_end)),
        }
        out[fam] = res
    return out


class FamiliesGolden(unittest.TestCase):
    def test_every_family_matches_today_s_output(self):
        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        self.assertEqual(set(golden["families"]), set(FAMILIES))
        computed = compute()
        for fam in FAMILIES:
            with self.subTest(family=fam):
                self.assertEqual(golden["results"][fam], computed[fam])


if __name__ == "__main__":
    unittest.main()