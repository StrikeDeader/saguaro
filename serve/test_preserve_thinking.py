"""serve/test_preserve_thinking.py - chat_template_kwargs {"preserve_thinking": ...} (PLAN-nc-preserve-thinking):
the mode reading (keep - the default, the prompt's prefix and the engine's cache hold; drop / false - the past
reasoning left out exactly as tools/qwen4/chat_template.jinja does it, QFN is the reference: "with
preserve_thinking=false, reasoning survives only on and after the last user turn"; "none" - every past turn's
reasoning out, the plan's step 2 for very long agent runs; anything else the 400), the drop itself on a plain chat,
an agent run with several tool turns and a conversation with pictures (pictures, tool calls and results untouched),
the templates that read the switch told the false (Qwen4's - parity with the reference - Qwen3.x's, Ling's) and the
ones that do not (GLM-5's, rendering byte-identically), the prompt-cache prefix up to the last user turn staying the
same between two turns with KEEP, and the server's wiring: prepare() honouring, an ignored mode one log line per
server run per mode and out of the kwargs (never silence), /health naming the modes this run honours, and the bad
value a 400 over the wire.

    python -m unittest serve.test_preserve_thinking

Offline, no GPU: the templates are the tree's own (NemoChonk's the pack's, at the pin
serve/test_mistral5_encoding.py pins), the tokenizer the byte stand-in with the template's marks as single tokens,
the engine the mock one.
"""
from __future__ import annotations

import io
import json
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from serve.frontend import (ChatTemplate, anthropic_to_messages, drop_past_thinking, openai_to_messages,
                            preserve_thinking_mode)
from serve.server import MockEngine, Service, serve
from serve.test_mistral5_encoding import Mistral5Tok   # noqa: F401  (the template's marks as single tokens)

ROOT = Path(__file__).resolve().parents[1]
M5 = ROOT / "tools" / "mistral5" / "chat_template.jinja"          # NemoChonk: no switch of its own
QWEN3 = ROOT / "serve" / "chat_template.jinja"                    # reads the switch (Qwen3.x)
QWEN4 = ROOT / "tools" / "qwen4" / "chat_template.jinja"          # reads the switch - QFN, the reference
LING = ROOT / "tools" / "ling" / "chat_template.jinja"            # reads the switch
GLM5 = ROOT / "serve" / "glm5_chat_template.jinja"                # no switch: the option is ignored, and said so

TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "The weather of a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]

# The plan's step 4 scenarios - a plain chat, an agent run with several tool turns, pictures - each with a past
# turn's reasoning before the last user message and (agent, plain) one after it, the turn the false keeps.
PLAIN = [{"role": "user", "content": "Weather in Paris?"},
         {"role": "assistant", "content": "21C and sunny.", "reasoning_content": "weighing Paris"},
         {"role": "user", "content": "And Berlin?"},
         {"role": "assistant", "content": "Also 21C.", "reasoning_content": "comparing Berlin"}]
AGENT = [{"role": "user", "content": "Weather in Paris and Berlin?"},
         {"role": "assistant", "content": "", "reasoning_content": "looking it up",
          "tool_calls": [{"id": "c1", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
         {"role": "tool", "tool_call_id": "c1", "content": "21C"},
         {"role": "assistant", "content": "", "reasoning_content": "now Berlin",
          "tool_calls": [{"id": "c2", "function": {"name": "get_weather", "arguments": {"city": "Berlin"}}}]},
         {"role": "tool", "tool_call_id": "c2", "content": "20C"},
         {"role": "user", "content": "Thanks - and Madrid?"},
         {"role": "assistant", "content": "", "reasoning_content": "Madrid too",
          "tool_calls": [{"id": "c3", "function": {"name": "get_weather", "arguments": {"city": "Madrid"}}}]},
         {"role": "tool", "tool_call_id": "c3", "content": "25C"}]
PICTURES = [{"role": "user", "content": [{"type": "text", "text": "What is this?"},
                                          {"type": "image_url", "image_url": {"url": "http://x/cat.png"}}]},
            {"role": "assistant", "content": "A cat.", "reasoning_content": "whiskers and tail"},
            {"role": "user", "content": "What colour?"}]

# Each scenario's reasonings and which of them the false leaves in (the turns after the last user message) and
# "none" leaves in (none of them): (history, tools, [reasoning before the boundary], [reasoning after it]).
SCENARIOS = {"plain chat": (PLAIN, None, ["weighing Paris"], ["comparing Berlin"]),
             "agent run": (AGENT, TOOLS, ["looking it up", "now Berlin"], ["Madrid too"]),
             "pictures": (PICTURES, None, ["whiskers and tail"], [])}


def template(path) -> ChatTemplate:
    return ChatTemplate(path)


def render(t: ChatTemplate, scenario, mode) -> str:
    """The scenario rendered with the client's preserve_thinking as a client sends it (keep: nothing sent)."""
    hist, tools, _, _ = SCENARIOS[scenario]
    kw = {} if mode == "keep" else {"preserve_thinking": {"drop": False, "none": "none"}[mode]}
    return t.render(hist, tools, **kw)


class ModeReading(unittest.TestCase):
    """preserve_thinking_mode and where openai_to_messages reads the option (the 400 for a bad value)."""

    def test_the_words(self):
        for value in (None, True, "keep", "true", "True", " keep "):
            self.assertEqual(preserve_thinking_mode(value), "keep", value)
        for value in (False, "drop", "false", "DROP", " false "):
            self.assertEqual(preserve_thinking_mode(value), "drop", value)
        for value in ("none", "NONE", " none "):
            self.assertEqual(preserve_thinking_mode(value), "none", value)

    def test_a_bad_value_is_the_400(self):
        for value in (0, 1, "banana", "", "no", [], {}, object()):
            with self.assertRaises(ValueError, msg=repr(value)):
                preserve_thinking_mode(value)

    def test_openai_reads_it_in_both_branches(self):
        for deepseek in (False, True):
            req = {"messages": [{"role": "user", "content": "hi"}],
                   "chat_template_kwargs": {"preserve_thinking": False}}
            self.assertEqual(openai_to_messages(req, deepseek=deepseek)[2]["preserve_thinking"], "drop")
            req["chat_template_kwargs"]["preserve_thinking"] = "none"
            self.assertEqual(openai_to_messages(req, deepseek=deepseek)[2]["preserve_thinking"], "none")
            req["chat_template_kwargs"]["preserve_thinking"] = "banana"
            with self.assertRaises(ValueError):
                openai_to_messages(req, deepseek=deepseek)

    def test_it_survives_an_enable_thinking_false_and_is_absent_when_unsent(self):
        # (an enable_thinking false replaces the kwargs whole - the parse sits after the loop for that)
        req = {"messages": [{"role": "user", "content": "hi"}],
               "chat_template_kwargs": {"enable_thinking": False, "preserve_thinking": False}}
        kw = openai_to_messages(req)[2]
        self.assertEqual((kw["enable_thinking"], kw["preserve_thinking"]), (False, "drop"))
        self.assertNotIn("preserve_thinking", openai_to_messages({"messages": []})[2])
        # (Anthropic's dialect has no chat_template_kwargs: the option is the OpenAI / vLLM form's)
        self.assertNotIn("preserve_thinking", anthropic_to_messages({"messages": []})[2])


class DropRule(unittest.TestCase):
    """drop_past_thinking: QFN's rule (the reference quoted at the function), only the reasoning goes."""

    def test_the_boundary_is_the_last_user_message(self):
        hist = [{"role": "user", "content": "u1"},
                {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
                {"role": "user", "content": "u2"},
                {"role": "assistant", "content": "a2", "reasoning_content": "r2"}]
        out = drop_past_thinking(hist, "drop")
        self.assertNotIn("reasoning_content", out[1])          # (before the last user: out)
        self.assertEqual(out[3]["reasoning_content"], "r2")    # (after it: stays - QFN's own turn)
        self.assertEqual(out[3]["content"], "a2")

    def test_no_user_turn_keeps_all(self):
        # (serve/qwen4_encoding.py's words: "With no user turn, retain all reasoning rather than guessing a
        #  history boundary" - QFN's template counts the same: last_user stays -1)
        hist = [{"role": "assistant", "content": "a1", "reasoning_content": "r1"},
                {"role": "tool", "tool_call_id": "c1", "content": "ok"}]
        out = drop_past_thinking(hist, "drop")
        self.assertEqual(out[0]["reasoning_content"], "r1")

    def test_none_leaves_out_every_past_turn(self):
        out = drop_past_thinking(PLAIN, "none")
        self.assertTrue(all("reasoning_content" not in m for m in out if m["role"] == "assistant"))
        self.assertEqual([m["content"] for m in out if m["role"] == "assistant"], ["21C and sunny.", "Also 21C."])

    def test_the_reasoning_key_goes_too(self):
        # (QFN's template reads 'reasoning_content' then 'reasoning'; the encoder normalises one into the other)
        hist = [{"role": "user", "content": "u1"},
                {"role": "assistant", "content": "a", "reasoning": "r"},
                {"role": "user", "content": "u2"}]
        out = drop_past_thinking(hist, "drop")
        self.assertNotIn("reasoning", out[1])
        self.assertNotIn("reasoning_content", out[1])

    def test_only_the_reasoning_goes_and_the_callers_messages_are_not_modified(self):
        hist = [{"role": "system", "content": "s"},
                {"role": "user", "content": [{"type": "text", "text": "what?"},
                                              {"type": "image_url", "image_url": {"url": "http://x/p.png"}}]},
                {"role": "assistant", "content": "", "reasoning_content": "r",
                 "tool_calls": [{"id": "c1", "function": {"name": "w", "arguments": {}}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "21C"},
                {"role": "user", "content": "u2"}]
        before = json.dumps(hist, sort_keys=True, default=str)
        out = drop_past_thinking(hist, "drop")
        self.assertEqual(json.dumps(hist, sort_keys=True, default=str), before)   # (the caller's list is untouched)
        self.assertEqual(out[0], hist[0])                                          # (system: as it was)
        self.assertEqual(out[1], hist[1])                                          # (pictures: untouched)
        self.assertEqual(out[3], hist[3])                                          # (tool results: untouched)
        self.assertEqual(out[4], hist[4])
        self.assertEqual(out[2]["tool_calls"], hist[2]["tool_calls"])              # (tool calls: untouched)
        self.assertNotIn("reasoning_content", out[2])

    def test_a_mode_that_is_not_one_to_drop_by_is_a_value_error(self):
        for mode in ("keep", "banana"):
            with self.assertRaises(ValueError, msg=mode):
                drop_past_thinking(PLAIN, mode)


class NemoChonkModes(unittest.TestCase):
    """The plan's step 4 matrix on the family it names: a case per mode - plain chat, agent run with several tool
    turns, pictures - over NemoChonk's own template (no switch of its own: serve/frontend.py's mistral5 branch
    leaves the reasoning out), and the prompt the engine reads through prepare()."""

    def test_a_case_per_mode(self):
        t = template(M5)
        self.assertEqual(t.preserve_thinking_modes, ("keep", "drop", "none"))
        for scenario, (_, _, past, after) in SCENARIOS.items():
            with self.subTest(scenario=scenario):
                keep, drop, none = (render(t, scenario, m) for m in ("keep", "drop", "none"))
                for text in past + after:                      # (the reasonings are the template's own [THINK] text)
                    self.assertIn(text, keep)
                for text in past:
                    self.assertNotIn(text, drop)               # (the false: the turns before the last user go)
                    self.assertNotIn(text, none)               # ("none": every past turn's goes)
                for text in after:
                    self.assertIn(text, drop)                  # (QFN's rule: the turns after it keep theirs)
                    self.assertNotIn(text, none)
                # (pictures, tool calls and results untouched in every mode)
                if scenario == "pictures":
                    for out in (keep, drop, none):
                        self.assertIn("[IMG]", out)
                        self.assertIn("A cat.", out)
                if scenario == "agent run":
                    for out in (keep, drop, none):
                        self.assertIn("get_weather", out)
                        for result in ("21C", "20C", "25C"):
                            self.assertIn(result, out)
                if scenario == "plain chat":
                    for out in (keep, drop, none):
                        self.assertIn("21C and sunny.", out)
                        self.assertIn("Also 21C.", out)

    def test_the_default_is_keep(self):
        # (the plan's step 1: "Default stays KEEP (it also keeps the prompt cache)" - only on request, never a
        #  default: nothing sent, null, true or the word "keep" render byte-identically)
        t = template(M5)
        for scenario in SCENARIOS:
            hist, tools, _, _ = SCENARIOS[scenario]
            self.assertEqual(t.render(hist, tools), t.render(hist, tools, preserve_thinking=True))
            self.assertEqual(t.render(hist, tools), t.render(hist, tools, preserve_thinking=None))
            self.assertEqual(t.render(hist, tools), t.render(hist, tools, preserve_thinking="keep"))

    def test_the_prompt_the_engine_reads(self):
        # (through prepare(), as a request gets it: the false's prompt carries the turn after the last user
        # message's reasoning and none before it; "none" carries no past reasoning; KEEP carries all of it)
        tok = Mistral5Tok()
        for mode, want, gone in (("keep", ["looking it up", "now Berlin", "Madrid too"], []),
                                 ("drop", ["Madrid too"], ["looking it up", "now Berlin"]),
                                 ("none", [], ["looking it up", "now Berlin", "Madrid too"])):
            with self.subTest(mode=mode):
                svc = Service(MockEngine(tok, "21C and sunny.", max_context=32768), tok, template(M5))
                req = {"messages": AGENT, "tools": TOOLS}
                if mode != "keep":
                    req["chat_template_kwargs"] = {"preserve_thinking": False if mode == "drop" else "none"}
                msgs, tools, kw = openai_to_messages(req, mistral5=True)
                ids, _, _ = svc.prepare(msgs, tools, kw, 100)
                prompt = tok.decode(ids)
                for text in want:
                    self.assertIn(text, prompt)
                for text in gone:
                    self.assertNotIn(text, prompt)
                self.assertIn("25C", prompt)                   # (the last tool result: untouched)


class PrefixStability(unittest.TestCase):
    """The plan's step 4: "the prompt-cache prefix up to the last user turn stays the same between two turns with
    KEEP" - and the honest other side: dropping reasoning is what breaks that prefix, the trade the option makes."""

    U1 = {"role": "user", "content": "Weather?"}
    A1 = {"role": "assistant", "content": "21C.", "reasoning_content": "weighing"}
    U2 = {"role": "user", "content": "Berlin?"}
    A2 = {"role": "assistant", "content": "20C.", "reasoning_content": "comparing"}
    U3 = {"role": "user", "content": "Thanks"}

    def test_keep_holds_the_prefix_between_two_turns(self):
        t = template(M5)
        first, second = [self.U1, self.A1, self.U2], [self.U1, self.A1, self.U2, self.A2, self.U3]
        for gen in (True, False):
            a = t.render(first, add_generation_prompt=gen)
            b = t.render(second, add_generation_prompt=gen)
            self.assertTrue(b.startswith(a), f"add_generation_prompt={gen}")
        tok = Mistral5Tok()
        ia = tok.encode(t.render(first), parse_special=True)
        ib = tok.encode(t.render(second), parse_special=True)
        self.assertEqual(ib[:len(ia)], ia)                     # (the engine's cache works on tokens: same hold)

    def test_dropping_is_what_breaks_it(self):
        t = template(M5)
        whole = [self.U1, self.A1, self.U2, self.A2, self.U3]
        keep = t.render(whole)
        dropped = t.render(drop_past_thinking(whole, "drop"))
        self.assertNotIn("weighing", dropped)
        self.assertFalse(dropped.startswith(keep[:len(t.render([self.U1, self.A1, self.U2]))]))


class PassThroughFamilies(unittest.TestCase):
    """The templates that read the switch are told the false (their own rule, Qwen4's the reference); the ones
    that do not render byte-identically whatever the client sends."""

    def test_qwen4_parity_with_the_reference(self):
        # (the plan's step 1: false leaves the past reasoning out "exactly as tools/qwen4/chat_template.jinja does
        #  it" - the template told the false and the messages the server dropped render the same)
        t = template(QWEN4)
        for scenario in SCENARIOS:
            hist, tools, _, _ = SCENARIOS[scenario]
            self.assertEqual(t.render(hist, tools, preserve_thinking=False),
                             t.render(drop_past_thinking(hist, "drop"), tools))
            self.assertEqual(t.render(hist, tools, preserve_thinking="none"),
                             t.render(drop_past_thinking(hist, "none"), tools))

    def test_qwen4_encoder_path(self):
        # (serve/families/qwen4.py tokenizes through Qwen4ChatEncoder, not the jinja: same rule there - the
        #  encoder's own False and the server's drop agree, and "none" (no word in QFN's: its None keeps) drops
        #  every past turn's before the encoder sees the messages)
        t = template(QWEN4)
        text = lambda segs: "".join(s.text for s in segs)   # noqa: E731
        for mode, value in (("drop", "drop"), ("none", "none")):
            with self.subTest(mode=mode):
                a = text(t.qwen4_segments(AGENT, None, preserve_thinking=value))
                b = text(t.qwen4_segments(drop_past_thinking(AGENT, mode), None))
                self.assertEqual(a, b)
                self.assertNotIn("looking it up", a)
                self.assertEqual("Madrid too" in a, mode == "drop")   # (the false keeps the turn after the last user)

    def test_qwen3_and_ling_read_the_switch(self):
        for path in (QWEN3, LING):
            t = template(path)
            self.assertEqual(t.preserve_thinking_modes, ("keep", "drop", "none"))
            drop, none, keep = (render(t, "plain chat", m) for m in ("drop", "none", "keep"))
            self.assertNotIn("weighing Paris", drop)
            self.assertIn("comparing Berlin", drop)
            self.assertNotIn("weighing Paris", none)
            self.assertNotIn("comparing Berlin", none)
            self.assertIn("weighing Paris", keep)

    def test_glm5_renders_byte_identically_whatever_the_client_sends(self):
        t = template(GLM5)
        self.assertEqual(t.preserve_thinking_modes, ("keep",))
        for mode in ("drop", "none"):
            self.assertEqual(render(t, "plain chat", mode), render(t, "plain chat", "keep"))


class ServerWiring(unittest.TestCase):
    """The plan's step 3: an ignored option is never silence - one log line per server run per mode, the mode out
    of the kwargs, /health naming what this run honours; the bad value a 400 over the wire."""

    def service(self, path):
        tok = Mistral5Tok()
        return Service(MockEngine(tok, "hello", max_context=32768), tok, template(path))

    def prepare_with(self, svc, mode):
        req = {"messages": PLAIN}
        if mode is not None:
            req["chat_template_kwargs"] = {"preserve_thinking": mode}
        msgs, tools, kw = openai_to_messages(req, mistral5=bool(getattr(svc.template, "mistral5", False)))
        buf = io.StringIO()
        with redirect_stdout(buf):
            ids, _, _ = svc.prepare(msgs, tools, kw, 50)
        return ids, buf.getvalue()

    def test_an_ignored_mode_is_one_log_line_per_run_per_mode(self):
        svc = self.service(GLM5)
        ids, out = self.prepare_with(svc, False)
        self.assertEqual(out.count("[saguaro]"), 1, out)
        self.assertIn("preserve_thinking 'drop' is ignored by", out)
        self.assertIn("honours keep only", out)
        _, out = self.prepare_with(svc, False)                # (the same mode again: no second line)
        self.assertEqual(out.count("[saguaro]"), 0, out)
        _, out = self.prepare_with(svc, "none")               # (the other mode: its own one line)
        self.assertEqual(out.count("[saguaro]"), 1, out)
        self.assertIn("preserve_thinking 'none' is ignored by", out)
        plain, _ = self.prepare_with(svc, None)
        self.assertEqual(ids, plain)                          # (and the render is the default's: nothing applied)

    def test_an_honoured_mode_is_no_log_and_changes_the_prompt(self):
        svc = self.service(M5)
        ids, out = self.prepare_with(svc, False)
        self.assertNotIn("preserve_thinking", out)
        plain, _ = self.prepare_with(svc, None)
        self.assertNotEqual(ids, plain)                       # (the past reasoning is out of the prompt)

    def test_health_names_the_modes(self):
        for path, want in ((M5, ["keep", "drop", "none"]), (GLM5, ["keep"])):
            with self.subTest(path=path.name):
                svc = self.service(path)
                httpd = serve(svc, port=0)
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{httpd.server_address[1]}/health",
                                                timeout=30) as r:
                        health = json.loads(r.read())
                    self.assertEqual(health["preserve_thinking"], want)
                finally:
                    httpd.shutdown()
                    httpd.server_close()

    def test_the_bad_value_is_a_400_over_the_wire(self):
        svc = self.service(M5)
        httpd = serve(svc, port=0)
        try:
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            def post(body):
                r = urllib.request.Request(base + "/v1/chat/completions", method="POST",
                                           headers={"Content-Type": "application/json"},
                                           data=json.dumps(body).encode())
                try:
                    with urllib.request.urlopen(r, timeout=30) as resp:
                        return resp.status, json.loads(resp.read())
                except urllib.error.HTTPError as e:
                    with e:
                        return e.code, json.loads(e.read())
            s, b = post({"model": svc.model, "messages": [{"role": "user", "content": "hi"}],
                         "chat_template_kwargs": {"preserve_thinking": "banana"}})
            self.assertEqual(s, 400)
            self.assertIn("unsupported preserve_thinking value", b["error"]["message"])
            s, b = post({"model": svc.model, "messages": [{"role": "user", "content": "hi"}],
                         "chat_template_kwargs": {"preserve_thinking": False}})
            self.assertEqual(s, 200)                          # (the false: served, the mock's answer back)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()