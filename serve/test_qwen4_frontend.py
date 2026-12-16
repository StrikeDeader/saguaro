"""serve/test_qwen4_frontend.py - Qwen4 in the frontend and the server: llama.cpp PR 33626's Qwen4-35B-A3B.jinja
(tools/qwen4/chat_template.jinja) detected by its compact thinking ("<think></think>" with thinking off), rendered at its
levels (xhigh / high / low / off) whatever a client calls them, its {% generation %} blocks, its tool turns
("<|im_start|>tool"), and the recorded answers of serve/fixtures/qwen4/transcripts.json parsed into reasoning, answer and
tool calls; the reasoning budget's close written the way the template renders it (no newlines).

    python -m unittest serve.test_qwen4_frontend

Offline, no GPU: a byte tokenizer with the template's tags as single tokens, a scripted engine.
"""
from __future__ import annotations

import json
import threading
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate, OutputParser, openai_to_messages
from serve.server import ByteTokenizer, Service

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "tools" / "qwen4" / "chat_template.jinja"
QWEN3 = ROOT / "serve" / "chat_template.jinja"
FIX = json.loads((ROOT / "serve" / "fixtures" / "qwen4" / "transcripts.json").read_text(encoding="utf-8"))
TOOLS = FIX["tools"]
USER = [{"role": "user", "content": "x"}]


def template() -> ChatTemplate:
    return ChatTemplate(TEMPLATE)


class Q4Tok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>", "<tool_call>", "</tool_call>"]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"eos": 256 + 1}

    def token_bytes(self, i):
        return self.SPECIALS[i - 256].encode() if i >= 256 else bytes([i])


class Scripted:
    """Request k's answer is scripts[k] (the last one after that), then <|im_end|>; records the prompts."""

    def __init__(self, tok, *scripts):
        self.tok, self.max_context, self.scripts = tok, 32768, scripts
        self.prompts = []
        self.info = {"engine": "qfn", "engine_kind": "qfn"}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        text = self.scripts[min(len(self.prompts), len(self.scripts)) - 1]
        for t in (self.tok.encode(text, parse_special=True) + [self.tok.special_tokens["<|im_end|>"]])[:max_new]:
            yield t


def service(*scripts):
    tok = Q4Tok()
    eng = Scripted(tok, *scripts)
    return Service(eng, tok, template()), eng, tok


def answer(svc, req):
    msgs, tools, kw = openai_to_messages(req)
    ids, thinking, max_new = svc.prepare(msgs, tools, kw, 2000)
    sampling = {k: kw.get(k) for k in ("_prefill", "_blocked", "_think_resume")}
    events = []
    for kind, x in svc.run(ids, thinking, tools, max_new, sampling, threading.Event()):
        if kind == "event":
            events.append(x)
    return {"content": "".join(e.text for e in events if e.kind == "content"),
            "reasoning": "".join(e.text for e in events if e.kind == "reasoning"),
            "calls": [[e.call.name, e.call.arguments] for e in events if e.kind == "tool_call"]}


def request(case):
    req = json.loads(json.dumps(case["request"]))
    if req.get("tools") == "all":
        req["tools"] = TOOLS
    return req


class Template(unittest.TestCase):
    def test_is_qwens(self):
        """Qwen/Qwen4-35B-A3B's tokenizer-compat/chat_template.jinja (revision c06f0c19, line endings LF)."""
        src = TEMPLATE.read_text(encoding="utf-8")
        self.assertIn("Supported efforts are xhigh, high, low and off", src)
        self.assertIn("set think_completion = reasoning + '</think>'", src)
        ref = ROOT / "ref-qwen4-35b" / "tokenizer-compat-chat_template.jinja"
        if ref.is_file():
            self.assertEqual(src, ref.read_text(encoding="utf-8").replace("\r\n", "\n"))

    def test_detected(self):
        t = template()
        self.assertTrue(t.qwen and t.qwen4 and t.keeps_thinking)
        self.assertFalse(ChatTemplate(QWEN3).qwen4)

    def test_generation_prompt(self):
        t = template()
        self.assertTrue(t.render(USER).endswith("<|im_end|>\n<|im_start|>assistant\n<think>"))
        self.assertTrue(t.render(USER, enable_thinking=False).endswith("<|im_start|>assistant\n<think></think>"))
        self.assertTrue(t.opens_thinking(t.render(USER)))
        self.assertFalse(t.opens_thinking(t.render(USER, enable_thinking=False)))

    def test_levels(self):
        """Every client spelling reaches the template as one of its own levels; none named is its default, high."""
        t = template()
        cases = {None: "high", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh",
                 "auto": "high", "none": "off", "off": "off", "minimal": "off"}
        from serve.frontend import effort_kwargs
        for word, want in cases.items():
            out = t.render(USER, **effort_kwargs(word))
            self.assertTrue(out.startswith(f"<|im_start|>system\nReasoning effort is set to {want}."), (word, out[:60]))
            self.assertEqual(out.endswith("<think></think>"), want == "off", word)

    def test_its_own_words_in_template_kwargs(self):
        t = template()
        self.assertTrue(t.render(USER, reasoning_effort="off").endswith("<think></think>"))
        self.assertIn("set to xhigh.", t.render(USER, reasoning_effort="xhigh"))

    def test_no_generation_prompt_off_with_level(self):
        """Thinking off and a level never both reach it (it raises on the pair)."""
        out = template().render(USER, add_generation_prompt=False, enable_thinking=False, reasoning_effort="high")
        self.assertIn("Reasoning effort is set to off.", out)

    def test_history_and_generation_blocks(self):
        msgs = USER + [{"role": "assistant", "content": " Hello, ", "reasoning_content": "\nI'm thinking\n"},
                       {"role": "user", "content": "y"}]
        out = template().render(msgs)
        self.assertIn("<|im_start|>assistant\n<think>I'm thinking</think>Hello,<|im_end|>\n", out)

    def test_tools_and_tool_turns(self):
        msgs = USER + [{"role": "assistant", "content": "", "tool_calls": [
            {"id": "b", "type": "function", "function": {"name": "special_function", "arguments": {"arg1": 2}}},
            {"id": "a", "type": "function", "function": {"name": "special_function", "arguments": {"arg1": 1}}}]},
            {"role": "tool", "tool_call_id": "a", "content": "one"},
            {"role": "tool", "tool_call_id": "b", "content": "two"}]
        out = template().render(msgs, tools=TOOLS)
        self.assertIn("# Tools\n\nYou may call one or more functions", out)
        self.assertIn('"name": "special_function"', out)
        self.assertIn("<think></think><tool_call>\n<function=special_function>\n<parameter=arg1>\n2\n</parameter>\n"
                      "</function>\n</tool_call><tool_call>", out)
        # (tool results in their calls' order: b's first)
        self.assertLess(out.index("<|im_start|>tool\ntwo\n<|im_end|>"), out.index("<|im_start|>tool\none\n<|im_end|>"))


class Parser(unittest.TestCase):
    def test_transcripts(self):
        tools = [t["function"] for t in TOOLS]
        for case in FIX["cases"]:
            req = request(case)
            ctk = req.get("chat_template_kwargs") or {}
            thinking = ctk.get("enable_thinking") is not False and req.get("reasoning_effort") != "off"
            for step in (1, 4, 10000):
                p, ev = OutputParser(thinking=thinking, tools=tools if req.get("tools") else None), []
                text = case["output"]
                for i in range(0, len(text), step):
                    ev += p.feed(text[i:i + step])
                ev += p.finish()
                got = {"reasoning": "".join(e.text for e in ev if e.kind == "reasoning"),
                       "content": "".join(e.text for e in ev if e.kind == "content").strip(),
                       "calls": [[e.call.name, e.call.arguments] for e in ev if e.kind == "tool_call"]}
                self.assertEqual(got, case["expect"], (case["name"], step))


class Serving(unittest.TestCase):
    def test_transcripts(self):
        for case in FIX["cases"]:
            svc, eng, tok = service(case["output"])
            got = answer(svc, request(case))
            got["content"] = got["content"].strip()
            self.assertEqual(got, case["expect"], case["name"])
            prompt = tok.decode(eng.prompts[0])
            self.assertTrue(prompt.endswith("<|im_start|>assistant\n<think>" if case["expect"]["reasoning"]
                                            else "<|im_start|>assistant\n<think></think>"), (case["name"], prompt[-60:]))

    def test_medium_end_to_end(self):
        """A client's "medium" - OpenAI's word, the one upstream Strata answered HTTP 400 for - never reaches
        Qwen4's template, which knows xhigh / high / low / off only: the server maps it to the template's "high"
        (QWEN4_EFFORT, via _qwen4_kwargs) on the request's own reasoning_effort and on chat_template_kwargs
        alike, and the rendered prompt says the level (the template raises on a level beside its own)."""
        svc, eng, tok = service("x")
        for req in ({"messages": USER, "reasoning_effort": "medium"},
                    {"messages": USER, "chat_template_kwargs": {"reasoning_effort": "medium"}}):
            msgs, tools, kw = openai_to_messages(req)
            ids, _thinking, _max_new = svc.prepare(msgs, tools, kw, 2000)
            prompt = tok.decode(ids)
            self.assertIn("Reasoning effort is set to high.", prompt, req)

    def test_hermes_history_renders_the_tool_turn(self):
        case = next(c for c in FIX["cases"] if c["name"].startswith("hermes"))
        svc, eng, tok = service(case["output"])
        answer(svc, request(case))
        prompt = tok.decode(eng.prompts[0])
        self.assertIn("Reasoning effort is set to low.", prompt)
        self.assertIn("<|im_start|>assistant\n<think>Call it.</think><tool_call>\n<function=special_function>\n"
                      "<parameter=arg1>\n1\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
                      "<|im_start|>tool\n42\n<|im_end|>\n<|im_start|>assistant\n<think>", prompt)

    def test_required_call(self):
        rest = "<parameter=arg1>\n7\n</parameter>\n</function>\n</tool_call>"
        svc, eng, tok = service(rest)
        got = answer(svc, {"messages": USER, "tools": TOOLS,
                           "tool_choice": {"type": "function", "function": {"name": "special_function"}}})
        self.assertTrue(tok.decode(eng.prompts[0]).endswith(
            "<think></think><tool_call>\n<function=special_function>\n"))
        self.assertEqual(got["calls"], [["special_function", {"arg1": 7}]])

    def test_think_end_token(self):
        svc, _, tok = service("x")
        self.assertEqual(svc.think_end_id, tok.special_tokens["</think>"])

    def test_budget_close_as_rendered(self):
        """The budget's close: the reasoning as the next turn's history renders it - stripped, then </think>, with no
        newline around it (Qwen3.x's is "\\n</think>\\n\\n")."""
        svc, _, tok = service("x")
        ids = tok.encode("<|im_start|>assistant\n<think>", parse_special=True)
        produced = tok.encode("\nStill thinking. ")
        end = svc.think_end_id
        self.assertEqual(svc._closed_as_rendered(ids, produced, end), tok.encode("Still thinking.") + [end])
        msgs = USER + [{"role": "assistant", "content": "", "reasoning_content": "\nStill thinking. "},
                       {"role": "user", "content": "y"}]
        self.assertIn("<think>Still thinking.</think>", template().render(msgs))
        self.assertIsNone(svc._closed_as_rendered(ids + tok.encode("\n"), produced, end))


if __name__ == "__main__":
    unittest.main()
