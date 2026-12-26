"""serve/test_mistral5_encoding.py - NemoChonk (Mistral 5 Nano) in the frontend and the server: the pack's own
Mistral-style chat template (the pin at tools/mistral5/chat_template.jinja) detected and rendered at every level
a client names (low / high / max by the template's own names, the default high, "thinking off" low - there is no
"off"), the port at serve/mistral5_encoding.py rendering exactly what the jinja renders - the [SYSTEM_PROMPT]
blocks, the tools and [MODEL_SETTINGS], every effort, multi-message turns, media, the tool round matched by call
id, and its own refusals in its own words - the answers ([THINK] reasoning, [TOOL_CALLS]name[ARGS]{json} calls)
read into reasoning, answer and tool calls however the stream is cut, with Basalt #3201's in-string markers read
as the argument's text, a required call's prefill opened in the prompt with the body read from the stream,
tool_choice none leaving the prompt tool-free, the end of turn (the EOS) a stop, and the family's own numbers
(the stops, the model card's sampling, the efforts) where the server's branches reach through.

    python -m unittest serve.test_mistral5_encoding

Offline, no GPU: the template is the pack's own (tools/mistral5/README.md says so), the tokenizer a small
stand-in with the template's marks as single tokens, the engine a scripted one.
"""
from __future__ import annotations

import hashlib
import json
import threading
import unittest
import urllib.request
from pathlib import Path

from serve import server
from serve import mistral5_encoding as M
from serve.families import mistral5 as family
from serve.frontend import ChatTemplate, OutputParser, anthropic_to_messages, effort_kwargs, openai_to_messages
from serve.server import ByteTokenizer, Service

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "tools" / "mistral5" / "chat_template.jinja"
PUBLIC_SHA256 = "4cd6d842cba2a13e460a2049cc8ced4a0dfcae4daf37648e20240170dc368986"   # (the published GGUF's key; the README says so)
MARKS = ["<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]",
         "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[IMG]", "[ARGS]", "[THINK]", "[/THINK]", "[MODEL_SETTINGS]",
         "[/MODEL_SETTINGS]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"]
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "The weather of a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                   "required": ["city"]}}}]
ASK = [{"role": "user", "content": "Weather in Paris?"}]
TOOL_ROUND_ARGS = {"city": "Paris & \"x\" <y>", "days": 2, "opts": {"a": [1, {"b": None}]},
                     "flag": True}


def public() -> ChatTemplate:
    return ChatTemplate(PUBLIC)


def call_line(name="get_weather", args=None) -> str:
    """A tool call as the model writes it."""
    return "[TOOL_CALLS]" + name + "[ARGS]" + json.dumps(args if args is not None else {"city": "Paris"},
                                                         ensure_ascii=False)


class Mistral5Tok(ByteTokenizer):
    """ByteTokenizer with the template's marks as one token each; its eos the end of text."""
    SPECIALS = ByteTokenizer.SPECIALS + MARKS
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"eos": special_tokens["</s>"]}


class Scripted:
    """Request k's answer is scripts[k] (the last one again after that), then the end of text.  Records every
    prompt.  Like maya-ik2: no logprobs, no logit bias, one conversation."""

    def __init__(self, tok, *scripts):
        self.tok, self.max_context, self.scripts = tok, 32768, scripts
        self.prompts, self.sampling = [], []
        self.info = {"engine": "nc", "engine_kind": "nc"}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        self.sampling.append(dict(sampling or {}))
        text = self.scripts[min(len(self.prompts), len(self.scripts)) - 1]
        for t in (self.tok.encode(text, parse_special=True) + [self.tok.special_tokens["</s>"]])[:max_new]:
            yield t


def service(*scripts):
    tok = Mistral5Tok()
    eng = Scripted(tok, *scripts)
    return Service(eng, tok, public()), eng, tok


def answer(svc, req):
    msgs, tools, kw = openai_to_messages(req, mistral5=True)
    ids, thinking, max_new = svc.prepare(msgs, tools, kw, req.get("max_tokens", 500))
    sampling = {k: kw.get(k) for k in ("_prefill", "_blocked", "_think_resume")}
    events, done = [], None
    for kind, x in svc.run(ids, thinking, tools, max_new, sampling, threading.Event()):
        if kind == "event":
            events.append(x)
        elif kind == "done":
            done = x
    return {"content": "".join(e.text for e in events if e.kind == "content"),
            "reasoning": "".join(e.text for e in events if e.kind == "reasoning"),
            "calls": [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"], "done": done}


# ---------------------------------------------------------------- the template: the port at the pinned jinja
# (the cases below are this tree's own, over the ground the plan names: the template's own marks and its
# refusals, tools, multi-message, every effort level, the tool round matched by call id)
PARITY = {
    "plain": ([{"role": "user", "content": "Hello"}], None, {}),
    "system": ([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}], None, {}),
    "tools": ([{"role": "user", "content": "Weather?"}], TOOLS, {}),
    "empty params": ([{"role": "user", "content": "x"}],
                     [{"type": "function", "function": {"name": "noop"}}], {}),
    "tool round": ([{"role": "user", "content": "Weather?"},
                    {"role": "assistant", "content": "", "reasoning_content": "look it up",
                     "tool_calls": [{"id": "c1", "function": {"name": "get_weather",
                                                              "arguments": TOOL_ROUND_ARGS}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": "21C"}], TOOLS, {}),
    "tool round by call_id": ([{"role": "user", "content": "x"},
                               {"role": "assistant", "content": None, "tool_calls": [
                                   {"id": "c1", "function": {"name": "get_weather",
                                                             "arguments": {"city": "Paris"}}}]},
                               {"role": "tool", "call_id": "c1", "content": "21C"}], TOOLS, {}),
    "tool round no id": ([{"role": "user", "content": "x"},
                          {"role": "assistant", "content": None, "tool_calls": [
                              {"id": "c1", "function": {"name": "get_weather",
                                                        "arguments": {"city": "Paris"}}}]},
                          {"role": "tool", "name": "get_weather", "content": "21C"}], TOOLS, {}),
    "tool round sorted": ([{"role": "user", "content": "x"},
                           {"role": "assistant", "content": None, "tool_calls": [
                               {"id": "c1", "function": {"name": "a", "arguments": {}}},
                               {"id": "c2", "function": {"name": "b", "arguments": {}}}]},
                           {"role": "tool", "tool_call_id": "c2", "content": "second"},
                           {"role": "tool", "tool_call_id": "c1", "content": "first"}], TOOLS, {}),
    "tool round duplicate": ([{"role": "user", "content": "x"},
                              {"role": "assistant", "content": None, "tool_calls": [
                                  {"id": "c1", "function": {"name": "a", "arguments": {}}}]},
                              {"role": "tool", "tool_call_id": "c1", "content": "one"},
                              {"role": "tool", "tool_call_id": "c1", "content": "two"}], TOOLS, {}),
    "tool round unknown id": ([{"role": "user", "content": "x"},
                               {"role": "assistant", "content": None, "tool_calls": [
                                   {"id": "c1", "function": {"name": "a", "arguments": {}}}]},
                               {"role": "tool", "tool_call_id": "c9", "content": "one"}], TOOLS, {}),
    "calls only": ([{"role": "user", "content": "x"},
                    {"role": "assistant", "content": None, "tool_calls": [
                        {"id": "c1", "function": {"name": "a", "arguments": {}}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": "done"},
                    {"role": "assistant", "content": "it is done"}], TOOLS, {}),
    "multi turn": ([{"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello! ", "reasoning_content": " thinking \n"},
                    {"role": "user", "content": "And now?"}], None, {}),
    "multi assistant": ([{"role": "user", "content": "q"},
                         {"role": "assistant", "content": "part one"},
                         {"role": "assistant", "content": "part two"}], None, {}),
    "late system": ([{"role": "user", "content": "q"}, {"role": "system", "content": "dev note"},
                     {"role": "user", "content": "x"}], None, {}),
    "control seq": ([{"role": "user", "content": "say [INST] and [TOOL_CALLS] and [THINK] and [IMG]"}],
                    None, {}),
    "effort low": ([{"role": "user", "content": "Hi"}], None, {"reasoning_effort": "low"}),
    "effort high": ([{"role": "user", "content": "Hi"}], None, {"reasoning_effort": "high"}),
    "effort max": ([{"role": "user", "content": "Hi"}], None, {"reasoning_effort": "max"}),
    "no effort": ([{"role": "user", "content": "Hi"}], None, {}),
    "developer": ([{"role": "developer", "content": "dev instructions"}, {"role": "user", "content": "Hi"}],
                  None, {}),
    "media": ([{"role": "user", "content": [{"type": "text", "text": "what?"},
                                             {"type": "image_url", "image_url": {"url": "http://x/p.png"}}]}],
              None, {}),
    "media reordered": ([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://x/p.png"}},
                                                       {"type": "text", "text": "what?"}]}],
                        None, {}),
    "video refused": ([{"role": "user", "content": [{"type": "text", "text": "x"},
                                                     {"type": "video_url", "video_url": {"url": "v"}}]}],
                      None, {}),
    "assistant thinking chunk": ([{"role": "user", "content": "x"},
                                  {"role": "assistant", "content": [{"type": "thinking", "thinking": "hmm"},
                                                                     {"type": "text", "text": "hi"}]}],
                                 None, {}),
    "assistant thinking and reasoning": ([{"role": "user", "content": "x"},
                                          {"role": "assistant", "content": [{"type": "thinking", "thinking": "hmm"}],
                                           "reasoning_content": "also"}],
                                         None, {}),
    "empty user": ([{"role": "user", "content": ""}], None, {}),
    "empty assistant": ([{"role": "user", "content": "x"}, {"role": "assistant", "content": ""}], None, {}),
    "single assistant": ([{"role": "assistant", "content": "x"}], None, {}),
    "empty messages": ([], None, {}),
    "bad effort": ([{"role": "user", "content": "Hi"}], None, {"reasoning_effort": "ultra"}),
    "tool no call": ([{"role": "user", "content": "x"}, {"role": "tool", "content": "result"}], TOOLS, {}),
    "args string": ([{"role": "user", "content": "x"},
                     {"role": "assistant", "content": "", "tool_calls": [
                         {"id": "c1", "function": {"name": "get_weather",
                                                   "arguments": "{\"city\": \"Paris\"}"}}]}], TOOLS, {}),
    "args empty": ([{"role": "user", "content": "x"},
                    {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "c1", "function": {"name": "get_weather", "arguments": ""}}]}], TOOLS, {}),
    "args unicode": ([{"role": "user", "content": "x"},
                      {"role": "assistant", "content": "", "tool_calls": [
                          {"id": "c1", "function": {"name": "get_weather",
                                                    "arguments": {"city": "café ✓"}}}]}], TOOLS, {}),
    # (the published template takes the schema itself - the client's response_format reaches it as json_schema
    #  through the server's conversion, tested end to end in Serving.test_response_format)
    "json schema": ([{"role": "user", "content": "Hi"}], None,
                    {"json_schema": {"type": "object", "properties": {"a": {"type": "integer"}}}}),
    "json schema none": ([{"role": "user", "content": "Hi"}], None, {"json_schema": None}),
    "effort empty": ([{"role": "user", "content": "Hi"}], None, {"reasoning_effort": ""}),
    "empty tools list": ([{"role": "user", "content": "Hi"}], [], {}),
    # (the template's own state: consecutive same-role messages share one [INST] pair, their texts joined with
    #  the blank line the content macro's state carries)
    "consecutive users": ([{"role": "user", "content": "one"}, {"role": "user", "content": "two"}], None, {}),
    "consecutive users then assistant": ([{"role": "user", "content": "one"},
                                          {"role": "user", "content": "two"},
                                          {"role": "assistant", "content": "x"}], None, {}),
    # (the template's prefix: a prefill continuation's turn ends without the EOS)
    "prefix": ([{"role": "user", "content": "x"},
                {"role": "assistant", "content": "partial", "prefix": True}], None, {}),
    # (a tool run's results: the matched ones in call order, the unmatched and the idless after - the template
    #  refuses nothing here, unlike the old blob)
    "tool round image": ([{"role": "user", "content": "x"},
                          {"role": "assistant", "content": None, "tool_calls": [
                              {"id": "c1", "function": {"name": "a", "arguments": {}}}]},
                          {"role": "tool", "tool_call_id": "c1",
                           "content": [{"type": "text", "text": "see"}, {"type": "image", "image": "x"}]}],
                         TOOLS, {}),
    "two tool runs": ([{"role": "user", "content": "x"},
                       {"role": "assistant", "content": None, "tool_calls": [
                           {"id": "c1", "function": {"name": "a", "arguments": {}}}]},
                       {"role": "tool", "tool_call_id": "c1", "content": "r"},
                       {"role": "assistant", "content": None, "tool_calls": [
                           {"id": "c2", "function": {"name": "b", "arguments": {}}}]},
                       {"role": "tool", "tool_call_id": "c2", "content": "r2"}], TOOLS, {}),
    # (the template's own refusals, in its own words)
    "assistant image refused": ([{"role": "assistant",
                                  "content": [{"type": "image_url", "image_url": {"url": "x"}}]}], None, {}),
    "user thinking refused": ([{"role": "user", "content": [{"type": "thinking", "thinking": "x"}]}], None, {}),
    "tool thinking refused": ([{"role": "user", "content": "x"},
                               {"role": "assistant", "content": None, "tool_calls": [
                                   {"id": "c1", "function": {"name": "a", "arguments": {}}}]},
                               {"role": "tool", "tool_call_id": "c1",
                                "content": [{"type": "thinking", "thinking": "x"}]}], TOOLS, {}),
}


class Template(unittest.TestCase):
    def test_public_copy(self):   # (line endings aside: a checkout may rewrite them)
        raw = PUBLIC.read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), PUBLIC_SHA256)

    def test_detected(self):
        t = public()
        self.assertTrue(t.mistral5)
        self.assertTrue(t.keeps_thinking)      # (its template keeps a past turn's reasoning)
        self.assertFalse(t.glimmer or t.inkling or t.minimax or t.deepseek or t.glm_effort or t.forced_thinking)

    def test_other_templates_are_not(self):
        for path in ("serve/chat_template.jinja", "serve/glm5_chat_template.jinja", "tools/mm3/chat_template.jinja",
                     "tools/ds4/chat_template.jinja", "tools/ik2/chat_template.jinja",
                     "tools/glimmer/chat_template.jinja"):
            self.assertFalse(ChatTemplate(ROOT / path).mistral5, path)

    def test_levels(self):
        # low / high / max by the template's own names; the default high; "thinking off" is low (there is no
        # "off"); medium and xhigh reach the template by the server's map; auto is the model's own default
        t = public()
        self.assertIn('"reasoning_effort": "high"', t.render(ASK))     # (nothing named: the template's default)
        for word, said in ((None, "high"), ("auto", "high"), ("none", "low"), (False, "low"), ("low", "low"),
                           ("medium", "high"), ("high", "high"), ("xhigh", "max"), ("max", "max")):
            with self.subTest(word=word):
                out = t.render(ASK, **effort_kwargs(word))
                self.assertIn('"reasoning_effort": "' + said + '"', out)

    def test_port_parity(self):
        # the Python port renders what the jinja renders, case for case - its refusals in its own words
        # (the jinja raises through raise_exception, the port through Mistral5TemplateError: same message)
        t = public()
        for name, (messages, tools, kw) in PARITY.items():
            with self.subTest(case=name):
                try:
                    j = t.template.render(messages=messages, tools=tools, add_generation_prompt=True,
                                          bos_token="<s>", eos_token="</s>", **kw)
                    jexc = None
                except Exception as e:      # noqa: BLE001 - the point is the message, not the class
                    j, jexc = None, str(e)
                try:
                    p = M.render(messages, tools=tools, add_generation_prompt=True, **kw)
                    pexc = None
                except M.Mistral5TemplateError as e:
                    p, pexc = None, str(e)
                if jexc is not None:
                    self.assertEqual(pexc, jexc, name)
                else:
                    self.assertIsNone(pexc, name)
                    self.assertEqual(p, j, name)

    def test_port_refusal_is_its_own(self):
        with self.assertRaises(M.Mistral5TemplateError):
            M.render([{"role": "user", "content": "Hi"}], reasoning_effort="ultra")

    def test_tool_call_without_function(self):
        # (review nit N4: a call without `function` is the caller's error - the jinja fails with an UndefinedError,
        #  the port with its own clear error instead of rendering an empty name)
        msgs = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "a"}]},
                {"role": "tool", "tool_call_id": "a", "content": "ok"}]
        with self.assertRaises(M.Mistral5TemplateError) as ctx:
            M.render(msgs)
        self.assertIn("function", str(ctx.exception))

    def test_response_format_refusals(self):
        # (review nit N3: json_schema_of is the only place a bad response_format is refused - the template takes none)
        with self.assertRaises(M.Mistral5TemplateError) as ctx:
            M.json_schema_of({"type": "xml"})
        self.assertIn("must be one of text, json_object or json_schema", str(ctx.exception))
        for bad in ({"type": "json_schema"}, {"type": "json_schema", "json_schema": {"name": "x"}},
                    {"type": "json_schema", "json_schema": "s"}):
            with self.assertRaises(M.Mistral5TemplateError) as ctx:
                M.json_schema_of(bad)
            self.assertIn("must define the schema", str(ctx.exception))
        self.assertIsNone(M.json_schema_of({"type": "text"}))
        self.assertIsNone(M.json_schema_of(None))

    def test_tool_without_function(self):
        # (review nit N2: the template reads tool.function - a tool without one is the caller's error, and the
        #  two sides fail differently: the jinja through an UndefinedError when it tojsons the undefined name,
        #  the port through its own clear error.  The template's own refusals match word for word
        #  (test_port_parity); this caller-error path is the port's to word, and it says what is missing.)
        with self.assertRaises(M.Mistral5TemplateError) as ctx:
            M.render([{"role": "user", "content": "Hi"}], tools=[{"type": "function"}])
        self.assertIn("function", str(ctx.exception))
        t = public()
        try:
            t.template.render(messages=[{"role": "user", "content": "Hi"}], tools=[{"type": "function"}],
                              add_generation_prompt=True, bos_token="<s>", eos_token="</s>")
            self.fail("the jinja must fail on a tool without its function")
        except M.Mistral5TemplateError:
            self.fail("the jinja fails through its own UndefinedError, not the port's error")
        except Exception:   # noqa: BLE001 - the point is that it fails; the class is jinja's, not the template's
            pass


# ---------------------------------------------------------------- the answer: however the stream is cut
PARSER = {
    "reasoning+answer": ("[THINK]Let me think.[/THINK]Hi there!", "Let me think.", "Hi there!", []),
    "reasoning+call": ("[THINK]Need weather.[/THINK]" + call_line(), "Need weather.", "",
                       [("get_weather", {"city": "Paris"})]),
    "call alone": (call_line(), "", "", [("get_weather", {"city": "Paris"})]),
    "two calls": (call_line("a", {}) + "\n" + call_line("get_weather", {"city": "Rome", "days": 3}), "", "",
                  [("a", {}), ("get_weather", {"city": "Rome", "days": 3})]),
    "two calls together": (call_line("a", {}) + call_line("get_weather", {"city": "Rome"}), "", "",
                           [("a", {}), ("get_weather", {"city": "Rome"})]),
    "call then think then answer": (call_line() + "[THINK]more[/THINK]after", "more", "after",
                                    [("get_weather", {"city": "Paris"})]),
    # Basalt #3201's bug: the marks written inside the arguments' JSON strings are the argument's text
    "marker in string": (call_line("get_weather", {"city": "[TOOL_CALLS] Paris [ARGS]"}), "", "",
                         [("get_weather", {"city": "[TOOL_CALLS] Paris [ARGS]"})]),
    "marker in a nested string": (call_line("get_weather", {"opts": {"q": "[ARGS][TOOL_CALLS]"}}), "", "",
                                  [("get_weather", {"opts": {"q": "[ARGS][TOOL_CALLS]"}})]),
    "think mark in string": (call_line("get_weather", {"city": "[THINK]x[/THINK]"}), "", "",
                             [("get_weather", {"city": "[THINK]x[/THINK]"})]),
    # a string value's quotes, newlines and marks escape as they stream, so the call's arguments are the value
    "escaped string": (call_line("get_weather", {"city": 'line1\nline2 "quoted" <not|a|mark>'}), "", "",
                       [("get_weather", {"city": 'line1\nline2 "quoted" <not|a|mark>'})]),
    "integer value": (call_line("get_weather", {"days": 3}), "", "", [("get_weather", {"days": 3})]),
    "json values": (call_line("get_weather", {"days": 3, "flag": True, "none": None, "opts": {"a": [1, 2]}}),
                    "", "", [("get_weather", {"days": 3, "flag": True, "none": None, "opts": {"a": [1, 2]}})]),
    # a think block after an answer part reopens the reasoning in the same answer
    "think reopen": ("[THINK]one[/THINK]answer[THINK]two[/THINK]done", "onetwo", "answerdone", []),
    # off shape: the text that is not a call goes out as the answer's, and the stream resyncs
    "off shape": ("[TOOL_CALLS]not a call at all\nreal answer", "",
                  "[TOOL_CALLS]not a call at all\nreal answer", []),
    "off shape mid-stream": ("[TOOL_CALLS]weather[THINK]plan[/THINK]answer", "plan",
                             "[TOOL_CALLS]weatheranswer", []),
    "prose": ("[THINK]thinking[/THINK]Just words.", "thinking", "Just words.", []),
}


class Parser(unittest.TestCase):
    def feed(self, text, step):
        p, events = OutputParser(thinking=True, tools=[t["function"] for t in TOOLS], stream_tools=True,
                                 mistral5=True), []
        for i in range(0, len(text), step):
            events += p.feed(text[i:i + step])
        events += p.finish()
        return ("".join(e.text for e in events if e.kind == "reasoning"),
                "".join(e.text for e in events if e.kind == "content"),
                [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"])

    def test_however_cut(self):
        for name, (text, reasoning, content, calls) in PARSER.items():
            for step in (1, 2, 3, 5, 7, 13, 1000):
                with self.subTest(name=name, step=step):
                    self.assertEqual(self.feed(text, step), (reasoning, content, calls))

    def test_split_at_every_byte(self):
        # (the plan's "the streaming parser on split chunks": every two-piece cut of every case, on top of the
        # cuts above)
        for name, (text, reasoning, content, calls) in PARSER.items():
            for cut in range(len(text) + 1):
                with self.subTest(name=name, cut=cut):
                    p = OutputParser(thinking=True, tools=[t["function"] for t in TOOLS], stream_tools=True,
                                     mistral5=True)
                    events = p.feed(text[:cut]) + p.feed(text[cut:]) + p.finish()
                    self.assertEqual(("".join(e.text for e in events if e.kind == "reasoning"),
                                      "".join(e.text for e in events if e.kind == "content"),
                                      [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]),
                                     (reasoning, content, calls))

    def test_a_call_cut_off_by_max_tokens(self):
        # (the answer cut inside a streamed call: the pieces a client has are the call's, closed by OutputParser's
        # finish the way it ends any model's - the final event carries no parsed arguments: OutputParser's own way)
        text = "[THINK]x[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Pa"
        for step in (1, 5, 1000):
            with self.subTest(step=step):
                p = OutputParser(thinking=True, tools=[t["function"] for t in TOOLS], stream_tools=True,
                                 mistral5=True)
                events = []
                for i in range(0, len(text), step):
                    events += p.feed(text[i:i + step])
                events += p.finish()
                self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")),
                                 {"city": "Pa"})
                self.assertEqual([e.call.name for e in events if e.kind == "tool_call"], ["get_weather"])

    def test_a_doubled_name(self):
        # (the same rule as Glimmer's: a name that is not offered resolves only when the part after the last
        #  dot is exactly one offered tool's leaf; an unknown or shared leaf goes through unchanged)
        for said, want in (("get_weather.get_weather", "get_weather"), ("functions.get_weather", "get_weather"),
                           ("get_weather", "get_weather"), ("a.b", "a.b"), ("city", "city")):
            for step in (1, 7, 1000):
                with self.subTest(said=said, step=step):
                    self.assertEqual(self.feed(call_line(said), step)[2], [(want, {"city": "Paris"})])
        # two calls in one answer, the second doubled; non-streamed: one feed, no streamed tool events
        text = call_line() + call_line("get_weather.get_weather")
        for step in (1, 7, 1000):
            with self.subTest(step=step):
                self.assertEqual(self.feed(text, step)[2],
                                 [("get_weather", {"city": "Paris"}), ("get_weather", {"city": "Paris"})])
        # a bare tool beside a namespaced one with the same leaf: a dotted name is never guessed between them
        two = [t["function"] for t in TOOLS] + [{"name": "ns.get_weather", "parameters": {}}]
        p = OutputParser(thinking=True, tools=two, stream_tools=True, mistral5=True)
        events = p.feed(call_line("x.get_weather")) + p.finish()
        self.assertEqual([(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"],
                         [("x.get_weather", {"city": "Paris"})])
        p = OutputParser(thinking=True, tools=[t["function"] for t in TOOLS], stream_tools=False, mistral5=True)
        events = p.feed(call_line("functions.get_weather")) + p.finish()
        self.assertEqual([(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"],
                         [("get_weather", {"city": "Paris"})])

    def test_reasoning_never_reaches_the_answer(self):
        # (the plan's rule: [THINK] ... [/THINK] is the reasoning whatever the cut; a think block between
        # answer parts is still the reasoning, and the answer is the text outside the blocks alone)
        text = "[THINK]secret plan[/THINK]working[THINK]more planning[/THINK]done"
        for step in (1, 3, 7, 1000):
            with self.subTest(step=step):
                reasoning, content, _ = self.feed(text, step)
                self.assertEqual((reasoning, content), ("secret planmore planning", "workingdone"))
                self.assertNotIn("secret", content)
                self.assertNotIn("planning", content)


# ---------------------------------------------------------------- the server
class Serving(unittest.TestCase):
    def test_stop(self):
        svc, _, tok = service("x")
        eos = tok.special_tokens["</s>"]
        self.assertIn(eos, svc.stop_ids)
        self.assertEqual(svc.eos_ids, {eos})
        self.assertNotIn(tok.special_tokens["[/INST]"], svc.stop_ids)   # ([/INST] closes the prompt's turn only)

    def test_think_end(self):
        svc, _, tok = service("x")
        self.assertEqual(svc.think_end_id, tok.special_tokens["[/THINK]"])

    def test_thinking_and_answer(self):
        svc, eng, tok = service("[THINK]Thinking.[/THINK]Hello.")
        got = answer(svc, {"messages": ASK})
        self.assertEqual((got["reasoning"], got["content"], got["calls"]), ("Thinking.", "Hello.", []))
        self.assertTrue(tok.decode(eng.prompts[0]).endswith("[/INST]"))

    def test_effort(self):
        svc, eng, tok = service("[THINK]ok[/THINK]Hi.")
        answer(svc, {"messages": ASK})                                    # (nothing named: the default high)
        for word in ("low", "medium", "high", "xhigh", "max"):
            answer(svc, {"messages": ASK, "reasoning_effort": word})
        answer(svc, {"messages": ASK, "chat_template_kwargs": {"enable_thinking": False}})   # (thinking off: low)
        said = [tok.decode(p) for p in eng.prompts]
        for text, level in zip(said, ("high", "low", "high", "high", "max", "max", "low")):
            self.assertIn('"reasoning_effort": "' + level + '"', text)

    def test_default_effort(self):
        svc, eng, _ = service("[THINK]ok[/THINK]Hi.")
        svc.default_effort = "high"                    # (the run config's level: maya_quants' mistral5 row)
        answer(svc, {"messages": ASK})
        self.assertIn('"reasoning_effort": "high"', eng.tok.decode(eng.prompts[0]))

    def test_tool_call(self):
        svc, _, _ = service("[THINK]Look it up.[/THINK]" + call_line())
        got = answer(svc, {"messages": ASK, "tools": TOOLS})
        self.assertEqual(got["calls"], [("get_weather", {"city": "Paris"})])
        self.assertEqual(got["reasoning"], "Look it up.")
        self.assertEqual(got["content"], "")

    def test_tool_call_marker_in_string(self):
        # (Basalt #3201's bug end to end: the marks written inside the arguments are the argument's text)
        svc, _, _ = service(call_line("get_weather", {"city": "[TOOL_CALLS] Paris [ARGS]"}))
        got = answer(svc, {"messages": ASK, "tools": TOOLS})
        self.assertEqual(got["calls"], [("get_weather", {"city": "[TOOL_CALLS] Paris [ARGS]"})])

    def test_required_call_named(self):
        # (the prefill opens the call in the prompt; the model writes the JSON object)
        svc, eng, tok = service(json.dumps({"city": "Rome"}))
        got = answer(svc, {"messages": ASK, "tools": TOOLS,
                           "tool_choice": {"type": "function", "function": {"name": "get_weather"}}})
        self.assertTrue(tok.decode(eng.prompts[0]).endswith("[TOOL_CALLS]get_weather[ARGS]"))
        self.assertEqual(got["calls"], [("get_weather", {"city": "Rome"})])
        self.assertEqual(got["content"], "")

    def test_required_call_any_tool(self):
        # (no name: the prefill is the marker alone and the model names the tool itself)
        svc, eng, tok = service("get_weather[ARGS]" + json.dumps({"city": "Paris"}))
        got = answer(svc, {"messages": ASK, "tools": TOOLS, "tool_choice": "required"})
        self.assertTrue(tok.decode(eng.prompts[0]).endswith("[TOOL_CALLS]"))
        self.assertEqual(got["calls"], [("get_weather", {"city": "Paris"})])
        self.assertEqual(got["content"], "")

    def test_required_call_nothing_written(self):
        # (the degenerate answer: the prefill is the prompt's, never the answer's - nothing goes out)
        svc, _, _ = service("")
        got = answer(svc, {"messages": ASK, "tools": TOOLS, "tool_choice": "required"})
        self.assertEqual((got["content"], got["calls"], got["reasoning"]), ("", [], ""))

    def test_tool_choice_none(self):
        # (none leaves the prompt tool-free - the model cannot call, and nothing is forced)
        svc, eng, tok = service("[THINK]none[/THINK]I cannot call tools.")
        got = answer(svc, {"messages": ASK, "tools": TOOLS, "tool_choice": "none"})
        self.assertEqual(got["content"], "I cannot call tools.")
        self.assertEqual(got["calls"], [])
        self.assertNotIn("get_weather", tok.decode(eng.prompts[0]))

    def test_response_format(self):
        # (a client's response_format reaches the template as its own [MODEL_SETTINGS], not a note in the prompt:
        # json_object with a schema goes in the template's json_schema form)
        svc, eng, tok = service("[THINK]ok[/THINK]{\"a\": 1}")
        answer(svc, {"messages": ASK, "response_format": {"type": "json_object", "schema": {"type": "object"}}})
        text = tok.decode(eng.prompts[0])
        self.assertIn('"json_schema": {"type": "object"}', text)
        self.assertIn('"reasoning_effort": "high"', text)

    def test_tool_round_trip(self):
        # (the adapter keeps a call's id and a result's id: the template matches the result to the call by it)
        call = {"id": "c1", "type": "function", "function": {"name": "get_weather",
                                                             "arguments": '{"city": "Paris"}'}}
        req = {"messages": ASK + [{"role": "assistant", "content": None, "tool_calls": [call]},
                                  {"role": "tool", "tool_call_id": "c1", "content": "21C"}],
               "tools": TOOLS}
        msgs, tools, kw = openai_to_messages(req, mistral5=True)
        self.assertEqual(msgs[1]["tool_calls"][0]["id"], "c1")
        self.assertEqual(msgs[2]["tool_call_id"], "c1")
        prompt = public().render(msgs, tools=tools, **kw)
        self.assertIn("[TOOL_CALLS]get_weather[ARGS]", prompt)
        self.assertIn("[TOOL_RESULTS]21C[/TOOL_RESULTS]", prompt)

    def test_tool_round_trip_call_id(self):
        # (a client that spells the result's id call_id - Anthropic's name for it - reaches the template too)
        req = {"messages": ASK + [{"role": "assistant", "content": None, "tool_calls": [
                                      {"id": "c1", "type": "function",
                                       "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
                                  {"role": "tool", "call_id": "c1", "content": "21C"}],
               "tools": TOOLS}
        msgs, tools, kw = openai_to_messages(req, mistral5=True)
        self.assertEqual(msgs[2]["tool_call_id"], "c1")
        prompt = public().render(msgs, tools=tools, **kw)
        self.assertIn("[TOOL_RESULTS]21C[/TOOL_RESULTS]", prompt)

    def test_anthropic_round_trip(self):
        req = {"max_tokens": 100, "tools": [{"name": "get_weather", "description": "Weather.",
                                             "input_schema": TOOLS[0]["function"]["parameters"]}],
               "messages": [{"role": "user", "content": "Weather in Paris?"},
                            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1",
                                                               "name": "get_weather", "input": {"city": "Paris"}}]},
                            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1",
                                                          "content": "21C"}]}]}
        msgs, tools, kw = anthropic_to_messages(req, mistral5=True)
        self.assertEqual(msgs[1]["tool_calls"][0]["id"], "toolu_1")
        self.assertEqual(msgs[2]["tool_call_id"], "toolu_1")
        prompt = public().render(msgs, tools=tools, **kw)
        self.assertIn("[TOOL_RESULTS]21C[/TOOL_RESULTS]", prompt)


class ServingHttp(unittest.TestCase):
    """The fake engine end to end through the server's APIs: a tool call comes back on /v1/chat/completions."""

    def setUp(self):
        self.svc, self.eng, self.tok = service(call_line())
        self.httpd = server.serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}{path}",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())

    def test_chat_completions_tool_call(self):
        out = self.post("/v1/chat/completions", {"messages": ASK, "tools": TOOLS})
        msg = out["choices"][0]["message"]
        self.assertEqual(msg.get("content") or "", "")
        calls = msg["tool_calls"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Paris"})


# ---------------------------------------------------------------- the family's own numbers
class Family(unittest.TestCase):
    def test_the_pins(self):
        self.assertEqual((ROOT / family.TEMPLATE).resolve(), PUBLIC)
        self.assertEqual(hashlib.sha256(PUBLIC.read_bytes().replace(b"\r\n", b"\n")).hexdigest(), PUBLIC_SHA256)
        # (the fixture's ids - tools/test_mistral5_tokenizer.py's vocabulary, MARKS in its order; the release's
        # GGUF replaces them - its own vocabulary names [THINK] / [/THINK] tokens 34 / 35)
        self.assertEqual(family.SPECIALS["bos"], 265)
        self.assertEqual(family.SPECIALS["eos"], 266)
        self.assertEqual(family.SPECIALS["tool_calls"], 273)
        self.assertEqual(family.SPECIALS["image"], 274)
        self.assertEqual(family.SPECIALS["args"], 275)
        self.assertEqual(family.SPECIALS["think"], 276)
        self.assertEqual(family.SPECIALS["think_end"], 277)

    def test_the_numbers(self):
        self.assertEqual(family.stops(), ("</s>",))
        self.assertEqual(family.sampling(), {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})
        self.assertEqual(family.effort_for(None), "low")         # ("thinking off" is low; there is no "off")
        self.assertEqual(family.effort_for("low"), "low")
        self.assertEqual(family.effort_for("medium"), "high")
        self.assertEqual(family.effort_for("high"), "high")
        self.assertEqual(family.effort_for("xhigh"), "max")
        self.assertEqual(family.effort_for("max"), "max")
        self.assertEqual(family.effort_for("ultra"), "high")     # (the default)
        self.assertEqual(family.parser_kwargs(), {"mistral5": True})
        self.assertEqual(M.ANSWER_RESERVE, 32768)
        self.assertEqual(M.PRE_TOKENIZER, "tekken")

    def test_force_prefill(self):
        self.assertEqual(family.force_prefill("get_weather"), "[TOOL_CALLS]get_weather[ARGS]")
        self.assertEqual(family.force_prefill(""), "[TOOL_CALLS]")

    def test_maya_quants(self):
        Q = server.maya_quants
        cfg = {"exe": "/saguaro/bin/saguaro-mistral5", "args": ["--model", "/models/NemoChonk-Nano.gguf"],
               "model_name": "NemoChonk-Nano-95B-A7B-Preview"}
        self.assertEqual(Q.family_of(cfg), "mistral5")
        self.assertEqual(Q.family_of({"installer": {"family": "mistral5"}}), "mistral5")
        self.assertEqual(Q.model_defaults(cfg), ({"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}, "high"))


if __name__ == "__main__":
    unittest.main()