"""serve/test_glimmer_encoding.py - Muse Glimmer 1.5 30B in the frontend and the server: Meta's ATEM chat template
detected and rendered at every level a client names (Q13: the default xhigh, "thinking off" low per llama.cpp
#35191, medium as given, max and anything unknown the default), the port at serve/glimmer_encoding.py rendering
exactly what the pinned jinja renders - tools, namespaces, deferred tools, every effort, multi-message turns, media,
timestamps, and its own refusals in its own words - the answers (to=self reasoning, to=commentary / to=user text,
<atem:function_calls> blocks) read into reasoning, answer and tool calls however the stream is cut, a required
call's prefill opened in the prompt with the body read from the stream, tool_choice none leaving the prompt
tool-free, the end of turn a stop and <|eom|> not one, and the family's own numbers (the stops, the generation
config's sampling, the efforts) where the server's branches reach through.

    python -m unittest serve.test_glimmer_encoding

Offline, no GPU: the template is tools/glimmer/chat_template.jinja (Meta's, pinned), the tokenizer a small
stand-in with the template's marks as single tokens, the engine a scripted one.
"""
from __future__ import annotations

import hashlib
import json
import threading
import unittest
from unittest import mock
import urllib.request
from pathlib import Path

from serve import server
from serve import glimmer_encoding as G
from serve.families import glimmer as family
from serve.frontend import ChatTemplate, OutputParser, anthropic_to_messages, effort_kwargs, openai_to_messages
from serve.server import ByteTokenizer, Service

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "tools" / "glimmer" / "chat_template.jinja"
PUBLIC_SHA256 = "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3"
MARKS = ["<|begin_of_text|>", "<|end_of_text|>", "<|eom|>", "<|eot|>", "<|start|>", "<|message|>",
         "<|patch|>", "<|video|>"]
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "The weather of a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                   "required": ["city"]}}}]
NS = {"type": "namespace", "name": "home", "description": "The home tools.",
      "tools": [{"function": {"name": "light", "description": "Turn a light on.",
                              "parameters": {"type": "object", "properties": {"room": {"type": "string"}}}}},
                {"function": {"name": "thermostat", "description": "Set the temperature.",
                              "parameters": {"type": "object", "properties": {"deg": {"type": "number"}},
                                             "defer_loading": False}}}]}
NS_DEFERRED = {"type": "namespace", "name": "shop", "description": "Shop tools.", "defer_loading": True,
               "tools": [{"function": {"name": "buy", "description": "Buy a thing.",
                                       "parameters": {"type": "object", "properties": {"sku": {"type": "string"}}}}},
                          {"function": {"name": "ship", "description": "Ship it.",
                                        "parameters": {"type": "object", "properties": {"to": {"type": "string"}}},
                                        "defer_loading": False}}]}
NS_EAGER = {"type": "namespace", "name": "depot", "description": "Depot tools.", "defer_loading": True,
            "tools": [{"function": {"name": "haul", "description": "Haul a load.",
                                    "parameters": {"type": "object", "properties": {"kg": {"type": "integer"}}}}},
                      {"function": {"name": "track", "description": "Track a parcel.",
                                    "parameters": {"type": "object", "properties": {"id": {"type": "string"}}},
                                    "defer_loading": False}},
                      {"name": "scan", "description": "Scan a badge.",
                       "parameters": {"type": "object", "properties": {"slot": {"type": "string"}}},
                       "defer_loading": False}]}
DEFERRED = [{"type": "function", "function": {"name": "tool_search", "description": "Search deferred tools.",
    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}, "defer_loading": True}}]
ASK = [{"role": "user", "content": "Weather in Paris?"}]


def public() -> ChatTemplate:
    return ChatTemplate(PUBLIC)


def atem_call(name="get_weather", params=(("city", "Paris"),)) -> str:
    """A tool call block as the model writes it."""
    body = "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in params)
    return f'<atem:function_calls>\n<atem:invoke name="{name}">\n{body}</atem:invoke>\n</atem:function_calls>'


class GlimmerTok(ByteTokenizer):
    """ByteTokenizer with the template's marks as one token each; its eos the end of text (the GGUF's 200001)."""
    SPECIALS = ByteTokenizer.SPECIALS + MARKS
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"eos": special_tokens["<|end_of_text|>"]}


class Scripted:
    """Request k's answer is scripts[k] (the last one again after that), then the end of text.  Records every
    prompt.  Like maya-ik2: no logprobs, no logit bias, one conversation."""

    def __init__(self, tok, *scripts):
        self.tok, self.max_context, self.scripts = tok, 32768, scripts
        self.prompts, self.sampling = [], []
        self.info = {"engine": "gl1", "engine_kind": "gl1"}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        self.sampling.append(dict(sampling or {}))
        text = self.scripts[min(len(self.prompts), len(self.scripts)) - 1]
        for t in (self.tok.encode(text, parse_special=True) + [self.tok.special_tokens["<|end_of_text|>"]])[:max_new]:
            yield t


def service(*scripts):
    tok = GlimmerTok()
    eng = Scripted(tok, *scripts)
    return Service(eng, tok, public()), eng, tok


def answer(svc, req):
    msgs, tools, kw = openai_to_messages(req, glimmer=True)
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


# ---------------------------------------------------------------- the template: the port at Meta's jinja
# (llama.cpp's test-chat cases are not in this tree - PR #35191's - so the cases below are this tree's own, over
# the same ground: tools, multi-message, deferred tools, every effort level)
PARITY = {
    "plain": ([{"role": "user", "content": "Hello"}], None, {}),
    "system": ([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}], None, {}),
    "tools": ([{"role": "user", "content": "Weather?"}], TOOLS, {}),
    "namespace": ([{"role": "user", "content": "Home?"}], [NS], {}),
    "deferred namespace": ([{"role": "user", "content": "Home?"}], [NS_DEFERRED], {}),
    "deferred namespace, name only": ([{"role": "user", "content": "Home?"}], [NS_DEFERRED],
                                      {"deferred_render_mode": "tool_name_only"}),
    "deferred flat": ([{"role": "user", "content": "x"}], DEFERRED, {}),
    "deferred namespace eager member": ([{"role": "user", "content": "Depot?"}], [NS_EAGER], {}),
    "deferred namespace eager member, name only": ([{"role": "user", "content": "Depot?"}], [NS_EAGER],
                                                   {"deferred_render_mode": "tool_name_only"}),
    "tool round": ([{"role": "user", "content": "Weather?"},
                    {"role": "assistant", "content": "", "reasoning_content": "look it up", "tool_calls": [
                        {"id": "c1", "type": "function", "function": {
                            "name": "get_weather", "arguments": {"city": "Paris & \"x\" <y>", "days": 2,
                                                                 "opts": {"a": [1, {"b": None}]}, "flag": True}}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": "21C"}], TOOLS, {}),
    "tool round named": ([{"role": "user", "content": "Weather?"},
                          {"role": "assistant", "content": None, "tool_calls": [
                              {"id": "c1", "type": "function", "function": {
                                  "name": "get_weather", "arguments": {"city": "Paris"}}}]},
                          {"role": "tool", "name": "get_weather", "content": "21C"}], TOOLS, {}),
    "multi turn": ([{"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello! ", "reasoning_content": " thinking \n"},
                    {"role": "user", "content": "And now?"}], None, {}),
    "multi assistant": ([{"role": "user", "content": "q"},
                         {"role": "assistant", "content": "part one"},
                         {"role": "assistant", "content": "part two"}], None, {}),
    "control seq": ([{"role": "user", "content": "say <|start|> and <image> and <video>"}], None, {}),
    "effort low": ([{"role": "user", "content": "Hi"}], None, {"reasoning_effort": "low"}),
    "effort medium": ([{"role": "user", "content": "Hi"}], None, {"reasoning_effort": "medium"}),
    "effort high": ([{"role": "user", "content": "Hi"}], None, {"reasoning_effort": "high"}),
    "effort xhigh": ([{"role": "user", "content": "Hi"}], None, {"reasoning_effort": "xhigh"}),
    "no effort": ([{"role": "user", "content": "Hi"}], None, {}),
    "rs in system": ([{"role": "system", "content": "Reasoning effort: keep it short."},
                      {"role": "user", "content": "Hi"}], None, {"reasoning_effort": "high"}),
    "response_format": ([{"role": "user", "content": "Hi"}], None,
                        {"response_format": {"type": "json_schema",
                                             "json_schema": {"schema": {"type": "object",
                                                                        "properties": {"a": {"type": "string"}}}}}}),
    "timestamp": ([{"role": "user", "content": "now?", "render_timestamp": True,
                    "timestamp": "Tue 2026-12-19 10:00 MST"}], None, {}),
    "current_date": ([{"role": "user", "content": "Hi"}], None, {"current_date": "2026-12-19"}),
    "cutoff": ([{"role": "user", "content": "Hi"}], None, {"cutoff_date": "2026-06-01"}),
    "developer": ([{"role": "developer", "content": "dev instructions"}, {"role": "user", "content": "Hi"}],
                  None, {}),
    "empty params": ([{"role": "user", "content": "x"}],
                     [{"type": "function", "function": {"name": "noop", "parameters": {}}}], {}),
    "media": ([{"role": "user", "content": [{"type": "text", "text": "what?"},
                                            {"type": "image_url", "image_url": {"url": "http://x/p.png"}},
                                            {"type": "video_url", "video_url": {"url": "http://x/v.mp4"}}]}],
              None, {}),
    "bad effort": ([{"role": "user", "content": "Hi"}], None, {"reasoning_effort": "ultra"}),
    "tool no name": ([{"role": "user", "content": "x"}, {"role": "tool", "content": "result"}], TOOLS, {}),
    "args string": ([{"role": "user", "content": "x"},
                     {"role": "assistant", "content": "", "tool_calls": [
                         {"id": "c1", "type": "function", "function": {
                             "name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]}], TOOLS, {}),
}


class Template(unittest.TestCase):
    def test_public_copy(self):   # (line endings aside: a checkout may rewrite them)
        raw = PUBLIC.read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), PUBLIC_SHA256)

    def test_detected(self):
        t = public()
        self.assertTrue(t.glimmer)
        self.assertFalse(t.inkling or t.minimax or t.deepseek or t.glm_effort or t.forced_thinking)

    def test_other_templates_are_not(self):
        for path in ("serve/chat_template.jinja", "serve/glm5_chat_template.jinja", "tools/mm3/chat_template.jinja",
                     "tools/ds4/chat_template.jinja", "tools/ik2/chat_template.jinja"):
            self.assertFalse(ChatTemplate(ROOT / path).glimmer, path)

    def test_levels(self):
        # Q13: the default xhigh; "thinking off" is low (#35191 - there is no off); medium as given; max and
        # anything unknown the default xhigh; auto is the model's own default
        t = public()
        self.assertIn("Reasoning strength: 512.", t.render(ASK))          # (nothing named: the template's default)
        for word, num in ((None, "512"), ("auto", "512"), ("none", "8"), (False, "8"), ("low", "8"),
                          ("medium", "32"), ("high", "256"), ("xhigh", "512"), ("max", "512")):
            with self.subTest(word=word):
                out = t.render(ASK, **effort_kwargs(word))
                self.assertIn("Reasoning strength: " + num + ".", out)

    def test_port_parity(self):
        # the Python port renders what the pinned jinja renders, case for case - its refusals in its own words
        # (the jinja raises through raise_exception, the port through GlimmerTemplateError: same message)
        t = public()
        for name, (messages, tools, kw) in PARITY.items():
            with self.subTest(case=name):
                try:
                    j = t.template.render(messages=messages, tools=tools, add_generation_prompt=True, **kw)
                    jexc = None
                except Exception as e:      # noqa: BLE001 - the point is the message, not the class
                    j, jexc = None, str(e)
                try:
                    p = G.render(messages, tools=tools, add_generation_prompt=True, **kw)
                    pexc = None
                except G.GlimmerTemplateError as e:
                    p, pexc = None, str(e)
                if jexc is not None:
                    self.assertEqual(pexc, jexc, name)
                else:
                    self.assertIsNone(pexc, name)
                    self.assertEqual(p, j, name)

    def test_port_refusal_is_its_own(self):
        with self.assertRaises(G.GlimmerTemplateError):
            G.render([{"role": "user", "content": "Hi"}], reasoning_effort="ultra")


# ---------------------------------------------------------------- the answer: however the stream is cut
PARSER = {
    "reasoning+answer": ("<|start|>assistant to=self<|message|>Let me think.<|eom|>"
                         "<|start|>assistant to=user<|message|>Hi there!<|eot|>",
                         "Let me think.", "Hi there!", []),
    "reasoning+call": ("<|start|>assistant to=self<|message|>Need weather.<|eom|>"
                       "<|start|>assistant to=get_weather<|message|>" + atem_call() + "<|eot|>",
                       "Need weather.", "", [("get_weather", {"city": "Paris"})]),
    "commentary+call+answer": ("<|start|>assistant to=self<|message|>plan<|eom|>"
                               "<|start|>assistant to=commentary<|message|>Looking it up.<|eom|>"
                               "<|start|>assistant to=get_weather<|message|>"
                               + atem_call(params=(("city", "Rome"),)) + "<|eom|>"
                               "<|start|>assistant to=user<|message|>It is 18C.<|eot|>",
                               "plan", "Looking it up.It is 18C.", [("get_weather", {"city": "Rome"})]),
    "two calls": ("<|start|>assistant to=self<|message|>two<|eom|>"
                  "<|start|>assistant to=get_weather<|message|>" + atem_call() + "<|eom|>"
                  "<|start|>assistant to=get_weather<|message|>"
                  + atem_call(params=(("city", "Rome"), ("days", 3))) + "<|eot|>",
                  "two", "", [("get_weather", {"city": "Paris"}), ("get_weather", {"city": "Rome", "days": 3})]),
    # a string value's quotes, newlines and marks escape as they stream, so the call's arguments are the value
    "escaped string": ("<|start|>assistant to=get_weather<|message|>"
                       + atem_call(params=(("city", 'line1\nline2 "quoted" <not|a|mark>'),)) + "<|eot|>",
                       "", "", [("get_weather", {"city": 'line1\nline2 "quoted" <not|a|mark>'})]),
    "integer value": ("<|start|>assistant to=get_weather<|message|>"
                      + atem_call(params=(("days", 3),)) + "<|eot|>",
                      "", "", [("get_weather", {"days": 3})]),
    # (the model completes the prompt's own "<|start|>assistant": the header's tail is all it writes)
    "completed header": (" to=commentary<|message|>Hello!<|eot|>", "", "Hello!", []),
    # a self message after a commentary one reopens the reasoning in the same answer
    "self after commentary": ("<|start|>assistant to=commentary<|message|>first<|eom|>"
                              "<|start|>assistant to=self<|message|>more thinking<|eom|>"
                              "<|start|>assistant to=user<|message|>done<|eot|>",
                              "more thinking", "firstdone", []),
    # off shape: the body that is not a call goes out as the answer's text, and the next message is read
    "off shape": ("<|start|>assistant to=get_weather<|message|>not a call at all<|eot|>"
                  "<|start|>assistant to=user<|message|>real answer<|eot|>",
                  "", "not a call at allreal answer", []),
    "prose": ("Just words.", "", "Just words.", []),
}


class Parser(unittest.TestCase):
    def feed(self, text, step):
        p, events = OutputParser(thinking=True, tools=[t["function"] for t in TOOLS], stream_tools=True,
                                 glimmer=True), []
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
        # (the plan's "split-at-every-byte inputs": every two-piece cut of every case, on top of the cuts above)
        for name, (text, reasoning, content, calls) in PARSER.items():
            for cut in range(len(text) + 1):
                with self.subTest(name=name, cut=cut):
                    p = OutputParser(thinking=True, tools=[t["function"] for t in TOOLS], stream_tools=True,
                                     glimmer=True)
                    events = p.feed(text[:cut]) + p.feed(text[cut:]) + p.finish()
                    self.assertEqual(("".join(e.text for e in events if e.kind == "reasoning"),
                                      "".join(e.text for e in events if e.kind == "content"),
                                      [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]),
                                     (reasoning, content, calls))

    def test_a_namespace_the_tool_has_not(self):
        # (agents, 12-25: "read.read" for the plain tool "read", about once a session; an unknown name stays as it is)
        for said, want in (("get_weather.get_weather", "get_weather"), ("functions.get_weather", "get_weather"),
                           ("get_weather", "get_weather"), ("a.b", "a.b")):
            text = f"<|start|>assistant to={said}<|message|><atem:function_calls>\n" \
                   f'<atem:invoke name="{said}">\n<atem:parameter name="city">Paris</atem:parameter>\n' \
                   "</atem:invoke>\n</atem:function_calls><|eot|>"
            for step in (1, 7, 1000):
                with self.subTest(said=said, step=step):
                    self.assertEqual([c[0] for c in self.feed(text, step)[2]], [want])

    def feed_tools(self, text, step, tools, stream_tools=True):
        p, events = OutputParser(thinking=True, tools=tools, stream_tools=stream_tools, glimmer=True), []
        for i in range(0, len(text), step):
            events += p.feed(text[i:i + step])
        events += p.finish()
        return ("".join(e.text for e in events if e.kind == "reasoning"),
                "".join(e.text for e in events if e.kind == "content"),
                [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"])

    def test_a_doubled_namespace_name(self):
        # (a namespaced tool called by namespace + name is offered as written; a doubled or stray prefix
        #  resolves only when the part after the last dot is one offered tool's leaf - never between two)
        PC, IC, CC = "<" + "/atem:parameter>", "<" + "/atem:invoke>", "<" + "/atem:function_calls>"
        READ = [{"type": "function", "function": {
            "name": "read", "description": "Read a file.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
        SHOP = {"type": "namespace", "name": "shop", "description": "Shop tools.",
                "tools": [{"function": {"name": "light", "description": "Shop light.",
                                        "parameters": {"type": "object",
                                                       "properties": {"room": {"type": "string"}}}}}]}
        FILES = {"type": "namespace", "name": "files", "description": "File tools.",
                 "tools": [{"function": {"name": "read", "description": "Read a file in files.",
                                         "parameters": {"type": "object",
                                                        "properties": {"path": {"type": "string"}}}}}]}
        param = {"light": ("room", "kitchen"), "read": ("path", "x"), "extra": ("room", "kitchen")}

        def text_for(said):
            k, v = param[said.rpartition(".")[2]]
            return ("<|start|>assistant to=" + said + "<|message|><atem:function_calls>\n"
                    "<atem:invoke name=\"" + said + "\">\n<atem:parameter name=\"" + k + "\">" + v + PC + "\n"
                    + IC + "\n" + CC + "<|eot|>")

        for tools, said, want in (
                ([NS] + READ, "home.light", "home.light"),
                ([NS] + READ, "home.home.light", "home.light"),
                ([NS] + READ, "x.light", "home.light"),
                ([NS] + READ, "read", "read"),
                ([NS] + READ, "read.read", "read"),
                ([NS] + READ, "other.read", "read"),
                ([NS] + READ, "light", "light"),
                ([NS] + READ, "home.light.extra", "home.light.extra"),
                ([NS, SHOP] + READ, "x.light", "x.light"),
                ([NS, SHOP] + READ, "home.light", "home.light"),
                (READ + [FILES], "x.read", "x.read"),
                (READ + [FILES], "read.read", "read.read"),
                (READ + [FILES], "files.read", "files.read")):
            for step in (1, 7, 1000):
                with self.subTest(said=said, step=step):
                    k, v = param[said.rpartition(".")[2]]
                    self.assertEqual(self.feed_tools(text_for(said), step, tools)[2], [(want, {k: v})])
        # non-streamed: one feed, no streamed tool events
        self.assertEqual(self.feed_tools(text_for("home.home.light"), 1000, [NS] + READ,
                                         stream_tools=False)[2], [("home.light", {"room": "kitchen"})])
        # split at every two-piece cut of a doubled namespaced name
        text = text_for("home.home.light")
        for cut in range(len(text) + 1):
            with self.subTest(cut=cut):
                p = OutputParser(thinking=True, tools=[NS] + READ, stream_tools=True, glimmer=True)
                events = p.feed(text[:cut]) + p.feed(text[cut:]) + p.finish()
                self.assertEqual([(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"],
                                 [("home.light", {"room": "kitchen"})])

    def test_two_doubled_calls_in_one_answer(self):
        PC, IC, CC = "<" + "/atem:parameter>", "<" + "/atem:invoke>", "<" + "/atem:function_calls>"
        READ = [{"type": "function", "function": {
            "name": "read", "description": "Read a file.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
        text = ("<|start|>assistant to=read.read<|message|><atem:function_calls>\n"
                "<atem:invoke name=\"read.read\">\n<atem:parameter name=\"path\">a" + PC + "\n" + IC + "\n" + CC + "<|eom|>"
                "<|start|>assistant to=home.home.light<|message|><atem:function_calls>\n"
                "<atem:invoke name=\"home.home.light\">\n<atem:parameter name=\"room\">k" + PC + "\n" + IC + "\n" + CC + "<|eot|>")
        for step in (1, 7, 1000):
            with self.subTest(step=step):
                self.assertEqual(self.feed_tools(text, step, [NS] + READ)[2],
                                 [("read", {"path": "a"}), ("home.light", {"room": "k"})])

    def test_a_call_cut_off_by_max_tokens(self):
        # (the answer cut inside a streamed call: the pieces a client has are the call's, closed by OutputParser's
        # finish the way it ends any model's - the final event carries no parsed arguments: OutputParser's own way)
        text = "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n" \
               '<atem:invoke name="get_weather">\n<atem:parameter name="city">Pa'
        for step in (1, 5, 1000):
            with self.subTest(step=step):
                p = OutputParser(thinking=True, tools=[t["function"] for t in TOOLS], stream_tools=True,
                                 glimmer=True)
                events = []
                for i in range(0, len(text), step):
                    events += p.feed(text[i:i + step])
                events += p.finish()
                self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")),
                                 {"city": "Pa"})
                self.assertEqual([e.call.name for e in events if e.kind == "tool_call"], ["get_weather"])

    def test_reasoning_never_reaches_the_answer(self):
        # (the plan's rule: to=self is the reasoning whatever the cut; a self message between commentary ones is
        # still the reasoning, and the answer is the commentary and user text alone)
        text = ("<|start|>assistant to=self<|message|>secret plan<|eom|>"
                "<|start|>assistant to=commentary<|message|>working<|eom|>"
                "<|start|>assistant to=self<|message|>more planning<|eom|>"
                "<|start|>assistant to=user<|message|>done<|eot|>")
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
        eos, eot, eom = (tok.special_tokens[m] for m in ("<|end_of_text|>", "<|eot|>", "<|eom|>"))
        self.assertIn(eos, svc.stop_ids)
        self.assertIn(eot, svc.stop_ids)
        self.assertNotIn(eom, svc.stop_ids)      # (|eom| ends a message inside a turn, never the turn)
        self.assertEqual(svc.eos_ids, {eos})

    def test_thinking_and_answer(self):
        svc, eng, tok = service(" to=self<|message|>Thinking.<|eom|> to=user<|message|>Hello.<|eot|>")
        got = answer(svc, {"messages": ASK})
        self.assertEqual((got["reasoning"], got["content"], got["calls"]), ("Thinking.", "Hello.", []))
        self.assertTrue(tok.decode(eng.prompts[0]).endswith("<|start|>assistant"))

    def test_effort(self):
        svc, eng, tok = service(" to=user<|message|>Hi.<|eot|>")
        answer(svc, {"messages": ASK})                                    # (nothing named: the default xhigh)
        for word, _ in (("low", None), ("medium", None), ("high", None), ("xhigh", None)):
            answer(svc, {"messages": ASK, "reasoning_effort": word})
        answer(svc, {"messages": ASK, "chat_template_kwargs": {"enable_thinking": False}})   # (thinking off: low)
        said = [tok.decode(p) for p in eng.prompts]
        for text, num in zip(said, ("512", "8", "32", "256", "512", "8")):
            self.assertIn("Reasoning strength: " + num + ".", text)

    def test_default_effort(self):
        svc, eng, _ = service(" to=user<|message|>Hi.<|eot|>")
        svc.default_effort = "xhigh"                    # (the run config's level: maya_quants' glimmer row)
        answer(svc, {"messages": ASK})
        self.assertIn("Reasoning strength: 512.", eng.tok.decode(eng.prompts[0]))

    def test_tool_call(self):
        svc, _, _ = service(" to=self<|message|>Look it up.<|eom|> to=get_weather<|message|>" + atem_call()
                            + "<|eot|>")
        got = answer(svc, {"messages": ASK, "tools": TOOLS})
        self.assertEqual(got["calls"], [("get_weather", {"city": "Paris"})])
        self.assertEqual(got["reasoning"], "Look it up.")
        self.assertEqual(got["content"], "")

    def test_required_call_named(self):
        # (the prefill opens the message's header in the prompt; the model writes the body)
        svc, eng, tok = service(atem_call(params=(("city", "Rome"),)) + "<|eot|>")
        got = answer(svc, {"messages": ASK, "tools": TOOLS,
                           "tool_choice": {"type": "function", "function": {"name": "get_weather"}}})
        self.assertTrue(tok.decode(eng.prompts[0]).endswith("<|start|>assistant to=get_weather<|message|>"))
        self.assertEqual(got["calls"], [("get_weather", {"city": "Rome"})])
        self.assertEqual(got["content"], "")

    def test_required_call_any_tool(self):
        # (no name: the prefill ends at "to=" and the model names the tool itself)
        svc, eng, tok = service("get_weather<|message|>" + atem_call() + "<|eot|>")
        got = answer(svc, {"messages": ASK, "tools": TOOLS, "tool_choice": "required"})
        self.assertTrue(tok.decode(eng.prompts[0]).endswith("<|start|>assistant to="))
        self.assertEqual(got["calls"], [("get_weather", {"city": "Paris"})])
        self.assertEqual(got["content"], "")

    def test_required_call_nothing_written(self):
        # (the degenerate answer: the prefill is the prompt's, never the answer's - nothing goes out)
        svc, _, _ = service("")
        got = answer(svc, {"messages": ASK, "tools": TOOLS, "tool_choice": "required"})
        self.assertEqual((got["content"], got["calls"], got["reasoning"]), ("", [], ""))

    def test_tool_choice_none(self):
        # (#35191: none leaves the prompt tool-free - the model cannot call, and nothing is forced)
        svc, eng, tok = service(" to=commentary<|message|>I cannot call tools.<|eot|>")
        got = answer(svc, {"messages": ASK, "tools": TOOLS, "tool_choice": "none"})
        self.assertEqual(got["content"], "I cannot call tools.")
        self.assertEqual(got["calls"], [])
        self.assertNotIn("get_weather", tok.decode(eng.prompts[0]))

    def test_multi_message_turn(self):
        svc, _, _ = service(" to=self<|message|>plan<|eom|> to=commentary<|message|>look<|eom|>"
                            " to=get_weather<|message|>" + atem_call() + "<|eom|>"
                            " to=user<|message|>It is 18C.<|eot|>")
        got = answer(svc, {"messages": ASK, "tools": TOOLS})
        self.assertEqual((got["reasoning"], got["content"]), ("plan", "lookIt is 18C."))
        self.assertEqual(got["calls"], [("get_weather", {"city": "Paris"})])

    def test_tool_round_trip(self):
        # (the adapters keep a call's id and a result's name: the template names the result by them)
        call = {"id": "c1", "type": "function", "function": {"name": "get_weather",
                                                             "arguments": '{"city": "Paris"}'}}
        req = {"messages": ASK + [{"role": "assistant", "content": None, "tool_calls": [call]},
                                  {"role": "tool", "tool_call_id": "c1", "content": "21C"}],
               "tools": TOOLS}
        msgs, tools, kw = openai_to_messages(req, glimmer=True)
        self.assertEqual(msgs[1]["tool_calls"][0]["id"], "c1")
        self.assertEqual(msgs[2]["tool_call_id"], "c1")
        prompt = public().render(msgs, tools=tools, **kw)
        self.assertIn('<|start|>tool get_weather<|message|><tool_output name="get_weather">', prompt)
        self.assertIn("21C", prompt)

    def test_anthropic_round_trip(self):
        req = {"max_tokens": 100, "tools": [{"name": "get_weather", "description": "Weather.",
                                             "input_schema": TOOLS[0]["function"]["parameters"]}],
               "messages": [{"role": "user", "content": "Weather in Paris?"},
                            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1",
                                                               "name": "get_weather", "input": {"city": "Paris"}}]},
                            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1",
                                                          "content": "21C"}]}]}
        msgs, tools, kw = anthropic_to_messages(req, glimmer=True)
        self.assertEqual(msgs[1]["tool_calls"][0]["id"], "toolu_1")
        self.assertEqual(msgs[2]["tool_call_id"], "toolu_1")
        prompt = public().render(msgs, tools=tools, **kw)
        self.assertIn('<|start|>tool get_weather<|message|><tool_output name="get_weather">', prompt)


THOUGHTS = "\n".join(f"Point {i} is {i * i * 7919 % 9973}, not {i * 31337 % 7793}." for i in range(40))


class ThinkingBudget(unittest.TestCase):
    """The model host closes no thinking itself: the server does, with the message's end and the next header's
    opening, so the model picks the recipient (a tool or the user) itself."""
    def run_(self, *scripts, budget=20, closes=False, **req):
        svc, eng, tok = service(*scripts)
        eng.closes_thinking = closes
        svc.think_budget = budget
        return answer(svc, {"messages": ASK, "tools": TOOLS, "max_tokens": 4000, **req}), eng, tok, svc

    def test_long_thinking_is_closed_and_the_call_follows(self):
        out, eng, tok, svc = self.run_(" to=self<|message|>" + THOUGHTS + "<|eot|>",
                                       " to=get_weather<|message|>" + atem_call() + "<|eot|>")
        self.assertTrue(svc.think_budget_info()["supported"])
        self.assertEqual([c[0] for c in out["calls"]], ["get_weather"])
        self.assertEqual(len(eng.prompts), 2)
        first, second = eng.prompts
        self.assertEqual(second[:len(first)], first)
        close = tok.encode("<|eom|><|start|>assistant", parse_special=True)
        self.assertEqual(second[-len(close):], close)
        self.assertLess(len(second) - len(first), 20 + 40)
        self.assertTrue(out["reasoning"].startswith(THOUGHTS[:20]))
        self.assertEqual(out["content"].strip(), "")

    def test_an_answer_or_short_thinking_is_never_closed(self):
        for first in (" to=user<|message|>" + THOUGHTS + "<|eot|>",
                      " to=self<|message|>Hm.<|eom|><|start|>assistant to=user<|message|>" + THOUGHTS + "<|eot|>"):
            out, eng, _, _ = self.run_(first)
            self.assertEqual(len(eng.prompts), 1)
            self.assertGreater(len(out["content"]), 300)

    def test_a_loop_in_the_reasoning_is_closed_not_the_answer_ended(self):
        # (the loop guard had no end-of-thinking token for Glimmer: it could only stop the whole answer)
        svc, eng, tok = service()
        eom, gen = tok.special_tokens["<|eom|>"], Scripted.generate

        def generate(ids, *a, **kw):
            closed = ids[-1] == eom
            eng.scripts = ["<|start|>assistant to=user<|message|>Done.<|eot|>" if closed else
                           (" to=self<|message|>" if not eng.prompts else "") + "Let me think. " * 200]
            return gen(eng, ids, *a, **kw)
        eng.generate, eng.closes_thinking = generate, False
        out = answer(svc, {"messages": ASK, "tools": TOOLS, "max_tokens": 9000})
        self.assertEqual(out["content"], "Done.")
        self.assertEqual(eng.prompts[-1][-1], eom)
        self.assertTrue(out["reasoning"].startswith("Let me think."))

    def test_no_budget_and_an_engine_that_closes_itself(self):
        text = " to=self<|message|>" + THOUGHTS + "<|eom|><|start|>assistant to=user<|message|>Ok.<|eot|>"
        for kw in ({"budget": 0}, {"closes": True}):
            out, eng, _, _ = self.run_(text, **kw)
            self.assertEqual((len(eng.prompts), out["content"]), (1, "Ok."))


class ServingHttp(unittest.TestCase):
    """The fake engine end to end through the server's APIs (the plan's last test): a tool call comes back on
    /v1/chat/completions."""

    def setUp(self):
        self.svc, self.eng, self.tok = service(" to=get_weather<|message|>" + atem_call() + "<|eot|>")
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


class MessagesHttp(unittest.TestCase):
    """/v1/messages end to end: an answer's text blocks (the anthropic adapter's glimmer flag keeps a result's
    ids - checked in Serving.test_anthropic_round_trip)."""

    def setUp(self):
        self.svc, self.eng, self.tok = service(" to=user<|message|>It is 18C.<|eot|>")
        self.httpd = server.serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def test_messages_answer(self):
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}/v1/messages",
                                     data=json.dumps({"max_tokens": 100, "messages": [
                                         {"role": "user", "content": "Weather in Paris?"}]}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            out = json.loads(r.read().decode())
        self.assertEqual([b["text"] for b in out["content"] if b["type"] == "text"], ["It is 18C."])


# ---------------------------------------------------------------- the family's own numbers
class Family(unittest.TestCase):
    def test_the_pins(self):
        self.assertEqual((ROOT / family.TEMPLATE).resolve(), PUBLIC)
        self.assertEqual(hashlib.sha256(PUBLIC.read_bytes().replace(b"\r\n", b"\n")).hexdigest(), PUBLIC_SHA256)
        self.assertEqual(family.SPECIALS["bos"], 200000)
        self.assertEqual(family.SPECIALS["eos"], 200001)
        self.assertEqual(family.SPECIALS["eom"], 200007)
        self.assertEqual(family.SPECIALS["eot"], 200008)
        self.assertEqual(family.SPECIALS["start"], 200022)
        self.assertEqual(family.SPECIALS["message"], 200023)

    def test_the_numbers(self):
        self.assertEqual(family.stops(), ("<|end_of_text|>", "<|eot|>"))
        self.assertEqual(family.sampling(), {"temperature": 1.0, "top_p": 0.95, "top_k": 64})
        self.assertEqual(family.effort_for(None), "low")        # ("thinking off" is low, #35191)
        self.assertEqual(family.effort_for("medium"), "medium")  # (medium as given)
        self.assertEqual(family.effort_for("high"), "high")
        self.assertEqual(family.effort_for("xhigh"), "xhigh")
        self.assertEqual(family.effort_for("max"), "xhigh")
        self.assertEqual(family.parser_kwargs(), {"glimmer": True})

    def test_force_prefill(self):
        self.assertEqual(family.force_prefill("get_weather"), "<|start|>assistant to=get_weather<|message|>")
        self.assertEqual(family.force_prefill(""), "<|start|>assistant to=")

    def test_maya_quants(self):
        Q = server.maya_quants
        cfg = {"exe": "/saguaro/bin/saguaro-glimmer", "args": ["--model", "/models/Muse-Glimmer-1.5-30B.gguf"],
               "model_name": "Muse-Glimmer-1.5-30B"}
        self.assertEqual(Q.family_of(cfg), "glimmer")
        self.assertEqual(Q.family_of({"installer": {"family": "glimmer"}}), "glimmer")
        self.assertEqual(Q.model_defaults(cfg), ({"temperature": 1.0, "top_p": 0.95, "top_k": 64}, "xhigh"))

    def test_maya_quants_on_the_model_host(self):
        # Glimmer served by saguaro-model: the config's "family" names it (the host reads the pack's architecture
        # when it is absent); the family's defaults come with it, other host families keep none of Glimmer's
        Q = server.maya_quants
        host = {"engine": "model-host", "exe": "/saguaro/bin/saguaro-model", "family": "glimmer",
                "pack": "/models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"}
        self.assertEqual(Q.host_family(host), "glimmer")
        self.assertEqual(Q.family_of(host), "glimmer")
        self.assertEqual(Q.model_defaults(host)[0], {"temperature": 1.0, "top_p": 0.95, "top_k": 64})
        self.assertEqual(Q.host_family({"exe": "/x/saguaro-model-fake", "family": "glimmer"}), "glimmer")
        self.assertEqual(Q.host_family({"exe": "/x/saguaro-qfn", "family": "glimmer"}), "")
        self.assertNotEqual(Q.family_of({**host, "family": "nemochonk"}), "glimmer")
        self.assertNotIn("nemochonk", Q.MODEL_DEFAULTS)   # (the server's host start keeps NemoChonk's defaults empty)

    def test_host_family_to_defaults_row(self):
        # (review F5) one explicit map: glimmer -> its row, nemochonk -> "mistral5" (none without that row), any other
        # family -> none - never another family's row by fallback (family_of's "glm")
        host = {"engine": "model-host", "exe": "/saguaro/bin/saguaro-model", "pack": "/models/x.gguf"}
        self.assertEqual(server.host_sampling_defaults({**host, "family": "glimmer"}),
                         {"temperature": 1.0, "top_p": 0.95, "top_k": 64})
        rows = dict(server.maya_quants.MODEL_DEFAULTS)
        rows.pop("mistral5", None)
        with mock.patch.dict(server.maya_quants.MODEL_DEFAULTS, rows, clear=True):
            self.assertEqual(server.host_sampling_defaults({**host, "family": "nemochonk"}), {})
            self.assertEqual(server.host_sampling_defaults({**host, "family": "mistral5"}), {})
            self.assertEqual(server.host_sampling_defaults({**host, "family": "glm"}), {})
            self.assertEqual(server.host_sampling_defaults(host), {})
        with mock.patch.dict(server.maya_quants.MODEL_DEFAULTS, {"mistral5": ({"temperature": 0.15}, "high")}):
            self.assertEqual(server.host_sampling_defaults({**host, "family": "nemochonk"}), {"temperature": 0.15})
        self.assertEqual(server.host_sampling_defaults({"exe": "/x/saguaro-qfn", "family": "glimmer"}), {})

    def test_nemochonk_host_gets_the_mistral5_row(self):
        # int-nc-14's MODEL_DEFAULTS row "mistral5" is what a NemoChonk model-host config starts with (the real row)
        host = {"engine": "model-host", "exe": "/saguaro/bin/saguaro-model", "pack": "/models/x.gguf",
                "family": "nemochonk"}
        self.assertIn("mistral5", server.maya_quants.MODEL_DEFAULTS)
        self.assertEqual(server.host_sampling_defaults(host),
                         {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})
        self.assertEqual(server.host_sampling_defaults(host), dict(server.maya_quants.MODEL_DEFAULTS["mistral5"][0]))


if __name__ == "__main__":
    unittest.main()