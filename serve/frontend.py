"""serve/frontend.py - plan v0.3 P8: the request/response layer between API clients and the engine.

Everything here is text: no model, no GPU. The engine consumes token ids and produces text deltas; this module

  * normalizes OpenAI Chat Completions and Anthropic Messages requests into the chat template's message form,
  * renders the model's own Jinja chat template (pack `tokenizer/chat_template.jinja`) exactly as Hugging Face
    does (checked against the pack's `chat_golden.json`, 10 cases incl. thinking and tools),
  * parses the streamed output incrementally into reasoning (`<think>...</think>`), content and tool calls in
    either template's XML form - GLM's (`<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>`)
    or Qwen's (`<tool_call><function=NAME><parameter=P>VALUE</parameter>...</function></tool_call>`) - never
    emitting a partial tag to the client.

Design note: plan v0.3 describes a single C++ process. The frontend is Python first because the template is Jinja
and the formats change often; the engine boundary is token ids in, text deltas out, which keeps a later C++ port
(or a pybind wrapper) a local change.
"""
from __future__ import annotations

import json
import copy
import functools
import os
import re
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

from serve import glimmer_encoding, mistral5_encoding
from serve.response_schema import json_instruction, with_system_note


# ------------------------------------------------------------------------------------------------ template
class GenerationTag(jinja2.ext.Extension):
    """transformers' {% generation %} ... {% endgeneration %} (Qwen4's template marks the assistant body with it for
    return_assistant_tokens_mask): rendered as its body."""
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


# Qwen4's levels (its template: xhigh, high, low; off = thinking off) for the server's and a client's words
QWEN4_EFFORT = {"low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh"}


# PLAN-nc-preserve-thinking: a client's preserve_thinking (chat_template_kwargs {"preserve_thinking": false}) - which
# past turns' reasoning a request leaves in.  QFN is the reference (tools/qwen4/chat_template.jinja:175): "with
# preserve_thinking=false, reasoning survives only on and after the last user turn".
def preserve_thinking_mode(value) -> str:
    """A client's preserve_thinking -> "keep" / "drop" / "none": absent, None, true or the word "keep" keep every
    past turn's reasoning (the default - the prompt's prefix, and with it the engine's cache, holds); false or the
    word "drop" leaves out every past turn's reasoning but the last user message's on and after, as QFN's template
    does it; "none" leaves out every past turn's reasoning (the plan's step 2, for very long agent runs - only on
    request, never a default).  Anything else is a ValueError with plain words - the server answers 400 with them."""
    if value is None or value is True:
        return "keep"
    if value is False:
        return "drop"
    if isinstance(value, str):
        word = value.strip().lower()
        if word in ("keep", "true"):
            return "keep"
        if word in ("drop", "false"):
            return "drop"
        if word == "none":
            return "none"
    raise ValueError(f"unsupported preserve_thinking value: {value!r}, expected true, false or none")


def drop_past_thinking(messages: list[dict], mode: str) -> list[dict]:
    """The messages with their past turns' reasoning left out: mode "drop" does it as tools/qwen4/chat_template.jinja
    does it with preserve_thinking=false (QFN is the reference, quoted at preserve_thinking_mode) - the reasoning of
    the turns after the last user message stays, no user message, all of it (serve/qwen4_encoding.py's own words: "A
    tool or system message does not begin a new user task.  With no user turn, retain all reasoning rather than
    guessing a history boundary"); mode "none" leaves out every past turn's reasoning (the plan's step 2).  Pictures,
    tool calls and tool results are untouched; the messages the caller sent are not modified."""
    if mode not in ("drop", "none"):
        raise ValueError(f"preserve_thinking mode {mode!r} is not one to drop by")
    last_user = -1
    if mode == "drop":
        for i, m in enumerate(messages):
            if m.get("role") == "user":
                last_user = i
    out = list(messages)
    for i, m in enumerate(out):
        if m.get("role") == "assistant" and (mode == "none" or i < last_user) \
                and ("reasoning_content" in m or "reasoning" in m):
            m = dict(m)
            m.pop("reasoning_content", None)
            m.pop("reasoning", None)
            out[i] = m
    return out


class ChatTemplate:
    """The model's chat template, rendered with the same Jinja settings as transformers' apply_chat_template."""

    def __init__(self, path: str | Path):
        def raise_exception(message):
            raise jinja2.exceptions.TemplateError(message)

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols", GenerationTag])
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        self.source = Path(path).read_text(encoding="utf-8")
        self.template = env.from_string(self.source)
        # GLM-5.x: the template knows reasoning_effort "low" and "high" only - anything else, an absent one included,
        # is "Max", its most verbose - and it always opens <think> (no enable_thinking).  The server's levels are
        # GLM's own (low / high / max, or thinking off: the think block closed the way the template writes a turn
        # without reasoning).  Another model's template gets them in its own words (Qwen: low / medium / xhigh).
        self.glm_effort = "reasoning_effort in ['low', 'high']" in self.source
        # DeepSeek-V4.1 (tools/ds4/chat_template.jinja): the levels by their own names (its budgets 50 / 75 / 100), tool
        # calls in DSML (OutputParser(dsml=True) reads them)
        self.deepseek = "｜DSML｜" in self.source
        # MiniMax-M3.1 (tools/mm3/chat_template.jinja: MiniMax's own plus thinking_mode "disabled"): reasoning_effort
        # low .. max; <mm:think> reasoning and ]<]minimax[>[-tagged tool calls (OutputParser(minimax=True) reads them)
        self.minimax = MINIMAX_NS in self.source
        # Inkling 2 (tools/ik2/chat_template.jinja): typed segments in place of tags, which InklingRewriter turns into
        # what OutputParser reads; reasoning_effort by its effort_map's names; tool call arguments must be objects
        self.inkling = "<|content_invoke_tool_json|>" in self.source and "effort_map" in self.source
        # Muse Glimmer (tools/glimmer/chat_template.jinja, Meta's ATEM template): turns `<|start|>role[ to=..]
        # <|message|>..<|eom|>|<|eot|>`, the assistant writing to self / commentary / user / a tool; tool calls in
        # `<atem:function_calls>` blocks (AtemRewriter - serve/glimmer_encoding.py - turns them into what
        # OutputParser reads); reasoning_effort low / medium / high / xhigh, the default xhigh and "thinking off"
        # low (Q13, llama.cpp #35191)
        self.glimmer = "<atem:function_calls>" in self.source and "reasoning_effort_map" in self.source
        # NemoChonk (tools/mistral5/chat_template.jinja, the published GGUF's own Mistral-style template): the
        # [SYSTEM_PROMPT] blocks, [INST] turns, the assistant's reasoning inside [THINK] ... [/THINK], tool calls
        # as [TOOL_CALLS]name[ARGS]{json} (Mistral5Rewriter - serve/mistral5_encoding.py - turns them into what
        # OutputParser reads, markers inside the arguments' JSON strings included); reasoning_effort low / high /
        # max, the default high and "thinking off" low
        self.mistral5 = "MODEL_SETTINGS" in self.source and "[INST]" in self.source
        # CYBER-FROST-3.8-PS (a Qwen3.8 template that sets enable_thinking = true itself): it opens <think> whatever it
        # is told.  Thinking off (a client's, or a forced tool call's) closes the block the way its Qwen base's template
        # writes thinking off - <think>\n\n</think>\n\n - so the prompt and the server's parser agree
        self.forced_thinking = bool(re.search(r"set\s+enable_thinking\s*=\s*true", self.source))
        # Hy4-flash (Tencent's own template, the GGUF's): every tag carries the template's suffix (HYTK, ':6124c78e' -
        # <think:6124c78e>, <tool_call:6124c78e>, <｜hy_end:6124c78e｜>), reasoning_effort no_think / low / high / max
        # beside a reasoning_mode token, tool calls in GLM's form (NAME<arg_key>K</arg_key><arg_value>V...) inside a
        # <tool_calls> wrapper.  The pack's tokenizer names each suffixed tag token by GLM's spelling (its aliases), so
        # the parser reads Hy4's answers as GLM's.
        hytk = re.search(r"set\s+HYTK\s*=\s*'([^']*)'", self.source)
        self.hy4 = bool(hytk) and "reasoning_mode" in self.source and "hy_start" in self.source
        self.hy4_tag = hytk.group(1) if hytk else ""
        # Qwen3.x (upstream 92b457276): its template keeps a past turn's thinking (reasoning_content) unless told
        # preserve_thinking=false - a client that sends it back gets the history as the model wrote it, so the next
        # turn goes on from the engine's cache instead of reading the whole last answer again
        self.qwen = (not self.glm_effort and not self.deepseek and not self.minimax and "<|im_start|>" in self.source
                     and "<function=" in self.source and "tool | tojson" in self.source)
        # Qwen4 (llama.cpp PR 33626): "<think>" + reasoning + "</think>" + content with no separators - found the way
        # llama.cpp finds it, by thinking off rendering an empty "<think></think>"; levels xhigh / high / low / off
        self.qwen4 = self.qwen and self._compact_think()
        self.keeps_thinking = self.qwen and ("preserve_thinking is undefined or preserve_thinking is true" in self.source
                                             or self.qwen4)
        if self.mistral5 and "[THINK]" in self.source:
            # (its template keeps a past turn's reasoning: it renders a past turn's reasoning_content as
            # [THINK] ... [/THINK] ahead of the turn, the history goes back as the model wrote it)
            self.keeps_thinking = True
        # PLAN-nc-preserve-thinking: which preserve_thinking modes this model's renderer honours - /health's entry,
        # and Service.prepare's report for the modes it does not (an ignored option is never silence).  keep is the
        # default for every template; a template that reads preserve_thinking honours the false itself (Qwen4's is
        # the reference) and "none" is served by drop_past_thinking (every past turn's reasoning out, then the false
        # for the shape); NemoChonk's template has no switch of its own, so render() leaves the reasoning out for it
        # in both modes; the others honour none but keeping.
        self.preserve_thinking_modes = ("keep", "drop", "none") if (self.mistral5 or "preserve_thinking" in self.source) \
            else ("keep",)
        # ERNIE-5.5-Flash (tools/ds4/ernie55_chat_template.jinja): rendered by baidu's own renderer
        # (serve/ernie55_encoding.py); <ernie:think> reasoning, tool calls in <ernie:tool_call> invoke blocks
        # (OutputParser(ernie=True)); reasoning_effort low / medium / high, thinking off its closed think block
        self.ernie = "<|ernie:im_start|>" in self.source and "<ernie:global_setting>" in self.source

    def set_special_tokens(self, tokenizer) -> None:
        """The template's bos_token / eos_token from a GGUF-built tokenizer's own ids (tokenizer.ggml.bos_token_id /
        eos_token_id), as llama.cpp's chat path passes them (NemoChonk's template opens with {{- bos_token -}} and
        ends each assistant turn with {{ eos_token }}; unset they render empty and the prompt loses <s> / </s>).
        A template that names neither is unchanged; one that is told either explicitly keeps the caller's."""
        sid = getattr(tokenizer, "special_ids", None) or {}
        tokens = getattr(tokenizer, "tokens", None) or []
        for key, name in (("tokenizer.ggml.bos_token_id", "bos_token"), ("tokenizer.ggml.eos_token_id", "eos_token")):
            i = sid.get(key)
            if isinstance(i, int) and 0 <= i < len(tokens):
                self.template.globals[name] = tokens[i]

    def _compact_think(self) -> bool:
        try:
            out = self.template.render(messages=[{"role": "user", "content": "x"}], tools=None,
                                       add_generation_prompt=True, enable_thinking=False)
        except Exception:  # noqa: BLE001 - a template that cannot render thinking off keeps Qwen3.x's layout
            return False
        return out.endswith("<think></think>")

    def effort_shown(self, value) -> str | None:
        """Hy4-flash: a thinking level as given -> the level this model really runs it at ("none", or "high" for
        every other level).  None for another model's template, or a value that is no level."""
        level = effort_level(value) if self.hy4 else None
        if level is None:
            return None
        return "none" if level == "none" else "high"

    def thinking_levels(self) -> list | None:
        """Hy4-flash: the two levels it is made for (none / high) - /health's "thinking_levels".  None otherwise."""
        return ["none", "high"] if self.hy4 else None

    def opens_thinking(self, prompt: str) -> bool:
        """Whether a rendered prompt ends in an open thinking block (Hy4-flash: its suffixed <think:..>)."""
        end = prompt.rstrip()
        return end.endswith("<think>") or (self.hy4 and end.endswith("<think%s>" % self.hy4_tag)) or \
            (getattr(self, "ernie", False) and end.endswith(ERNIE_THINK))

    def hy4_call_open(self, name: str = "") -> str:
        """Hy4-flash: a tool call's opening as its template writes one - what a required call's prompt ends with."""
        return "<tool_calls%s><tool_call%s>%s" % (self.hy4_tag, self.hy4_tag, name or "")

    @staticmethod
    def _qwen4_kwargs(kwargs: dict, name, add_generation_prompt: bool) -> dict:
        """Qwen4-35B-A3B's thinking kwargs: its template refuses a level beside thinking off, and knows xhigh / high /
        low by name.  The one mapping the jinja render and qwen4_segments both use."""
        kwargs = dict(kwargs)
        level = kwargs.pop("reasoning_effort", None)
        if level in ("off", "none"):               # (its own word for off, sent straight in chat_template_kwargs)
            kwargs["enable_thinking"] = False
        if kwargs.get("enable_thinking") is not False and (name or level):
            effort = QWEN4_EFFORT.get(name) or QWEN4_EFFORT.get(level)
            if effort:
                kwargs["reasoning_effort"] = effort
        if add_generation_prompt:
            kwargs["enable_thinking"] = kwargs.get("enable_thinking") is not False
        return kwargs

    def qwen4_segments(self, messages: list[dict], tools: list[dict] | None = None, add_generation_prompt: bool = True,
                       **kwargs):
        """Qwen4-35B-A3B's prompt as Qwen's own encoder segments (serve/qwen4_encoding.py): scaffold segments carry
        control tokens, message and tool data never does.  Same arguments as render(); "".join(s.text) is its text."""
        name = kwargs.pop("effort_name", None)
        if kwargs.get("reasoning_effort") == AUTO:
            kwargs.pop("reasoning_effort")
            name = None
        # PLAN-nc-preserve-thinking: as render() does - the encoder reads the switch (Qwen4's own rule for the
        # false; "none", which has no word in QFN's, leaves out every past turn's reasoning first); a mode this
        # model does not honour is the default (Service.prepare said so and stripped it)
        mode = preserve_thinking_mode(kwargs.pop("preserve_thinking", None))
        if mode != "keep" and mode not in self.preserve_thinking_modes:
            mode = "keep"
        if mode in ("drop", "none"):
            kwargs["preserve_thinking"] = False
            if mode == "none":
                messages = drop_past_thinking(messages, "none")
        kwargs = self._qwen4_kwargs(kwargs, name, add_generation_prompt)
        from serve.qwen4_encoding import Qwen4ChatEncoder
        extra = {"preserve_thinking": kwargs["preserve_thinking"]} if "preserve_thinking" in kwargs else {}
        return Qwen4ChatEncoder(None).encode(
            messages, tools, add_generation_prompt=add_generation_prompt, enable_thinking=kwargs.get("enable_thinking"),
            reasoning_effort=kwargs.get("reasoning_effort"), **extra)

    def render(self, messages: list[dict], tools: list[dict] | None = None, add_generation_prompt: bool = True,
               **kwargs) -> str:
        name = kwargs.pop("effort_name", None)   # (effort_kwargs: the client's level where it is not GLM's - MiniMax's)
        if kwargs.get("reasoning_effort") == AUTO:   # "auto": the model's own default - the template is told nothing
            kwargs.pop("reasoning_effort")
            name = None
        # PLAN-nc-preserve-thinking: a client's preserve_thinking (chat_template_kwargs).  "keep" (the default)
        # changes nothing; "drop" leaves out every past turn's reasoning but the last user message's on and after
        # and "none" (the plan's step 2) every past turn's - NemoChonk's template has no switch of its own, so its
        # branch below drops them there; a template that reads the switch is told the false (its own rule, Qwen4's
        # the reference), "none" dropped here first.  A mode this model does not honour was already logged and
        # stripped (Service.prepare); a direct caller gets the default.
        mode = preserve_thinking_mode(kwargs.pop("preserve_thinking", None))
        if mode != "keep" and mode not in self.preserve_thinking_modes:
            mode = "keep"
        if self.deepseek:
            # Pinned, reviewed upstream encoder: keep its roles, tool ordering,
            # namespace semantics, tasks and thinking policy in one implementation.
            from serve.ds41_encoding import encode_messages
            history = copy.deepcopy(messages)
            schemas = [t if "function" in t else {"type": "function", "function": t}
                       for t in tools or []]
            if schemas:
                if not history or history[0].get("role") != "system":
                    history.insert(0, {"role": "system", "content": ""})
                history[0]["tools"] = schemas
            options = deepseek_effort_kwargs(kwargs.get("reasoning_effort"))
            thinking = kwargs.get("enable_thinking") is not False and options.get("enable_thinking") is not False
            prompt = encode_messages(history, thinking_mode="thinking" if thinking else "chat",
                                     reasoning_effort=options.get("reasoning_effort"),
                                     drop_thinking=not deepseek_keep_thinking())
            # The reference encoder always opens a generation turn after a user,
            # tool result or late system message. Expose Jinja's opt-out without
            # changing the pinned encoder or removing explicit task tokens.
            if not add_generation_prompt and history:
                last = history[-1]
                opens_turn = last.get("role") in ("user", "tool") or (
                    last.get("role") == "system" and len(history) > 1)
                header = "<｜Assistant｜>" + ("<think>" if thinking else "</think>")
                if opens_turn and last.get("task") is None and prompt.endswith(header):
                    prompt = prompt[:-len(header)]
            return prompt
        if self.ernie:
            from serve.ernie55_encoding import render_chat
            off = kwargs.pop("enable_thinking", None) is False
            level = name or kwargs.pop("reasoning_effort", None)
            kwargs.pop("thinking_mode", None)
            if level in ("none", "no_think", "off", "minimal"):
                off = True
            effort = level if level in ("low", "medium", "high") else "high" if level else None
            extra = {} if effort is None or off else {"reasoning_effort": effort}
            schemas = [t if "function" in t else {"type": "function", "function": t} for t in tools or []] or None
            return render_chat(messages, schemas, add_generation_prompt=add_generation_prompt,
                               enable_thinking=not off, **extra).text
        if self.minimax:
            # MiniMax's card: "set reasoning_effort in the chat template: low, medium, high, xhigh or max" - its
            # template has one thinking mode, adaptive (the model decides whether to think), and writes the effort
            # beside it; none named (Auto) is the template's default.  Off is thinking_mode "disabled" (MiniMax-M3's
            # words, the turn opened with </mm:think>) - the one place Saguaro's prompt differs from MiniMax's template.
            off = kwargs.pop("enable_thinking", None) is False
            level = kwargs.pop("reasoning_effort", None)
            level = name or level
            kwargs.pop("thinking_mode", None)
            if off:
                kwargs["thinking_mode"] = "disabled"
            elif level in EFFORT_NAMES:
                kwargs["reasoning_effort"] = level
            # (its template reads tool.function: the server's flat tools go back into OpenAI's form)
            tools = [t if "function" in t else {"type": "function", "function": t} for t in tools or []] or None
            return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                        **kwargs)
        if self.hy4:
            # Hy4-flash thinks at one level, high, or not at all (no_think): thinking off is no_think, every other
            # level and none named are high.  Its template reads tool['function'] where a tool has one.
            off = kwargs.pop("enable_thinking", None) is False
            level = kwargs.pop("reasoning_effort", None)
            kwargs.pop("thinking_mode", None)
            kwargs["reasoning_effort"] = "no_think" if off or level in ("none", "no_think") else "high"
            tools = [t if "function" in t else {"type": "function", "function": t} for t in tools or []] or None
            return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                        **kwargs)
        if self.inkling:
            # thinking off is effort "none"; a level the template knows by name goes as it is; none named: its default
            off = kwargs.pop("enable_thinking", None) is False
            level = kwargs.pop("reasoning_effort", None)
            level = name or level
            kwargs.pop("thinking_mode", None)
            if level == "minimal":   # (its template's own 0.1, not off: effort_kwargs reads it off for the others)
                kwargs["reasoning_effort"] = level
            elif off:
                kwargs["reasoning_effort"] = "none"
            elif level in INKLING_EFFORT:
                kwargs["reasoning_effort"] = level
            return self.template.render(messages=inkling_messages(messages), tools=tools,
                                        add_generation_prompt=add_generation_prompt, **kwargs)
        if self.glimmer:
            # Q13: the default xhigh, agents may ask high, "thinking off" is low (#35191), medium as given - the
            # level reaches the template by its own name (serve/glimmer_encoding.effort_for); nothing named sets
            # nothing, and the template's own default (xhigh) applies, as it does in the port
            off = kwargs.pop("enable_thinking", True) is False
            level = kwargs.pop("reasoning_effort", None)
            level = name or level
            kwargs.pop("thinking_mode", None)
            if off:
                kwargs["reasoning_effort"] = glimmer_encoding.OFF_EFFORT
            elif level is not None:
                kwargs["reasoning_effort"] = glimmer_encoding.effort_for(level)
            return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                        **kwargs)
        if self.mistral5:
            # low / high / max by the template's own names; "thinking off" is low (there is no "off"), medium and
            # xhigh reach it by the server's map (serve/mistral5_encoding.effort_for); nothing named sets
            # nothing, and the template's own default (high) applies, as it does in the port
            if mode != "keep":
                # (PLAN-nc-preserve-thinking: its template keeps a past turn's reasoning as [THINK] ... [/THINK]
                #  and has no switch of its own - the server leaves the past reasoning out here: false by QFN's
                #  rule, "none" (the plan's step 2) every past turn's)
                messages = drop_past_thinking(messages, mode)
            off = kwargs.pop("enable_thinking", True) is False
            level = kwargs.pop("reasoning_effort", None)
            level = name or level
            kwargs.pop("thinking_mode", None)
            if off:
                kwargs["reasoning_effort"] = mistral5_encoding.OFF_EFFORT
            elif level is not None:
                kwargs["reasoning_effort"] = mistral5_encoding.effort_for(level)
            rf = kwargs.pop("response_format", None)   # (its template takes the schema itself, not a
            if rf is not None:                         #  response_format: the conversion is the server's)
                kwargs["json_schema"] = mistral5_encoding.json_schema_of(rf)
            kwargs.setdefault("bos_token", mistral5_encoding.BOS)   # (its template writes them itself)
            kwargs.setdefault("eos_token", mistral5_encoding.EOS)
            # (its template reads tool.function: the server's flat tools go back into OpenAI's form)
            tools = [t if "function" in t else {"type": "function", "function": t} for t in tools or []] or None
            return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                        **kwargs)
        if self.qwen4:
            if mode in ("drop", "none"):
                # (PLAN-nc-preserve-thinking: its template and encoder read the switch - Qwen4's own rule for the
                #  false, the reference the plan names: the turns after the last user message keep theirs; "none"
                #  (the plan's step 2) has no word in QFN's - there None keeps - so every past turn's reasoning
                #  goes here first, and the false shapes what is left)
                kwargs["preserve_thinking"] = False
                if mode == "none":
                    messages = drop_past_thinking(messages, "none")
            kwargs = self._qwen4_kwargs(kwargs, name, add_generation_prompt)
            return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                        **kwargs)
        if mode in ("drop", "none") and "preserve_thinking" in self.source:
            # (PLAN-nc-preserve-thinking: a template that reads the switch (Qwen3.x's, Ling's) is told the false -
            #  its own rule for it: the turns after the last query keep their reasoning; "none" (the plan's step 2)
            #  leaves out every past turn's reasoning here first, as in the qwen4 branch)
            kwargs["preserve_thinking"] = False
            if mode == "none":
                messages = drop_past_thinking(messages, "none")
        off = False
        if self.glm_effort:
            off = kwargs.pop("enable_thinking", True) is False
            level = kwargs.pop("reasoning_effort", None)
            kwargs["reasoning_effort"] = "low" if off else level if level in ("low", "high") else "max"
        elif kwargs.get("reasoning_effort") in QWEN_EFFORT and not self.deepseek:
            kwargs["reasoning_effort"] = QWEN_EFFORT[kwargs["reasoning_effort"]]
        if add_generation_prompt and not self.glm_effort:
            # The parser treats a generated turn as reasoning unless explicitly disabled. Pass
            # that same default to templates which use enable_thinking; templates which ignore it
            # remain unchanged.
            kwargs["enable_thinking"] = kwargs.get("enable_thinking") is not False
        out = self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                   **kwargs)
        if off and add_generation_prompt and out.endswith("<think>"):
            out += "</think>"
        if self.forced_thinking and add_generation_prompt and kwargs.get("enable_thinking") is False and \
                out.endswith("<think>\n"):
            out += "\n</think>\n\n"
        return out


# ------------------------------------------------------------------------------------------------ requests
def _text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") in
                   ("text", "input_text", None))


IMAGE_PARTS = ("image_url", "input_image", "image")
VIDEO_PARTS = ("video_url", "input_video", "video")

# Thinking levels: GLM-5.x's own - Off, Low, High and Max (its template's default, the most thorough).  Clients spell
# them many ways and everything maps onto those four: OpenAI's "medium" (GLM has none) is High, "xhigh" is Max.
# "auto" (or "default") is the model's own default: the template is told no level at all (MiniMax-M3.1's adaptive
# thinking with no effort named, GLM's Max, DeepSeek's encoder default).
AUTO = "auto"
# ("no_think" is Hy4-flash's own word for off, the one its card sets in chat_template_kwargs.)
EFFORT = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None, "no_think": None,
          "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max", "maximum": "max",
          "auto": AUTO, "default": AUTO}
QWEN_EFFORT = {"low": "low", "high": "medium", "max": "xhigh"}   # the same levels in a Qwen3.x template's words
# MiniMax-M3.1's template has five (low, medium, high, xhigh, max): the client's own word among them reaches it
# (effort_kwargs' "effort_name"), the other templates get the four above
EFFORT_NAMES = ("low", "medium", "high", "xhigh", "max")
EFFORT_WORDS = "none, auto, low, medium, high, xhigh or max"


def effort_level(value) -> str | None:
    """A client's spelling -> the level's name (none / low / high / max, or auto: the model's own default); None when
    none is given or it is unknown."""
    if value is None or value == "":
        return None
    if value is False:
        return "none"
    key = str(value).strip().lower()
    return (EFFORT[key] or "none") if key in EFFORT else None


def effort_name(value) -> str | None:
    """A client's spelling -> MiniMax's level name (none / auto / low / medium / high / xhigh / max); None when none is
    given or it is unknown."""
    level = effort_level(value)
    if level is None or level == "none":
        return level
    key = str(value).strip().lower()
    return key if key in EFFORT_NAMES else level


def effort_kwargs(value) -> dict:
    """A reasoning effort as given by a client -> the template's kwargs.  Unknown values are a 400, not a crash."""
    if value is None or value == "":
        return {}
    if value is False:
        return {"enable_thinking": False}
    key = str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use {EFFORT_WORDS}")
    level = EFFORT[key]
    if level is None:
        # (Inkling 2's template has a "minimal" of its own, 0.1: the name rides along for it, the rest read off)
        return {"enable_thinking": False, "effort_name": "minimal"} if key == "minimal" else {"enable_thinking": False}
    name = effort_name(value)
    return {"reasoning_effort": level} if name == level else {"reasoning_effort": level, "effort_name": name}


def deepseek_effort_kwargs(value) -> dict:
    """DeepSeek's 1..100 budget, retaining the existing named effort aliases."""
    if type(value) is int:
        if not 1 <= value <= 100:
            raise ValueError("DeepSeek reasoning_effort must be in [1, 100]")
        return {"reasoning_effort": value}
    if value is not None and value is not False and not isinstance(value, str):
        raise ValueError("DeepSeek reasoning_effort must be an integer in [1, 100] or a named effort")
    return effort_kwargs(value)


def deepseek_keep_thinking() -> bool:
    """SAGUARO_DS4_KEEP_THINKING=1: an earlier turn's reasoning stays in the prompt for the turns after it, where
    DeepSeek's own serving drops it at the next user turn - so a tool-less chat's next turn starts with the prompt the
    model already holds (with SAGUARO_DS4_SLOT_KEEP, with its state), instead of one that differs at every assistant turn."""
    return os.environ.get("SAGUARO_DS4_KEEP_THINKING", "0") not in ("", "0")


def budget_effort(tokens) -> dict:
    """Anthropic's thinking budget (budget_tokens) -> a level: under 2K Low, under 8K High, else Max."""
    try:
        n = int(tokens)
    except (TypeError, ValueError):
        return {}
    return {"reasoning_effort": "low" if n < 2048 else "high" if n < 8192 else "max"}


def _has_media(content) -> bool:
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") in IMAGE_PARTS + VIDEO_PARTS
                                             for p in content)


def _image_source(part: dict) -> str:
    """An image part's source as one string: a data: URL, an http(s) URL or a local file path.
    OpenAI: {"type": "image_url", "image_url": {"url": ...}} (or "image_url": "..."), Responses-style
    {"type": "input_image", "image_url": ...}; Anthropic: {"type": "image", "source": {"type": "base64",
    "media_type": ..., "data": ...}} or {"source": {"type": "url", "url": ...}}."""
    if part.get("type") == "image":
        src = part.get("source") or {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    return url or ""


def _video_source(part: dict) -> str:
    """A video part's source as one string, the same forms as an image's: OpenAI
    {"type": "video_url", "video_url": {"url": ...}} (or "video_url": "..."), Responses-style
    {"type": "input_video", "video_url": ...}; Anthropic: {"type": "video", "source": {...}}."""
    if part.get("type") == "video":
        src = part.get("source") or {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'video/mp4')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("video_url")
    if isinstance(url, dict):
        url = url.get("url")
    return url or ""


def _parts_of(content):
    """Message content for the template: a string when there is no media (unchanged behaviour), otherwise the
    template's list form - text items and image / video items, in order - whose media items carry their source."""
    if not _has_media(content):
        return _text_of(content)
    items = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") in IMAGE_PARTS:
            items.append({"type": "image", "source": _image_source(part)})
        elif part.get("type") in VIDEO_PARTS:
            items.append({"type": "video", "source": _video_source(part)})
        elif part.get("type") in ("text", "input_text", None) and "text" in part:
            items.append({"type": "text", "text": part.get("text", "")})
    return items


def images_of(messages: list[dict]) -> list[str]:
    """The image sources of the rendered conversation, in prompt order (the template renders one
    <|vision_start|><|image_pad|><|vision_end|> per image item, message by message)."""
    return [item["source"] for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") == "image"]


def media_of(messages: list[dict]) -> list[tuple[str, str]]:
    """The (kind, source) of the conversation's media, "image" or "video", in prompt order - the order the
    template renders their markers in, so the order their embeddings are read in."""
    return [(item["type"], item["source"]) for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") in ("image", "video")]


def deepseek_images(messages: list[dict]) -> list[str]:
    """Image sources in the reference encoder's final tool-result/prompt order."""
    from serve.ds41_encoding import (_extract_image, _is_image_block, merge_tool_messages,
                                     sort_tool_results_by_call_order)
    ordered = sort_tool_results_by_call_order(merge_tool_messages(messages))
    images = []

    def collect(blocks):
        for block in blocks or []:
            if not isinstance(block, dict):
                continue
            if _is_image_block(block):
                images.append(_extract_image(block))
            elif block.get("type") == "tool_result" and isinstance(block.get("content"), list):
                collect(block["content"])

    for message in ordered:
        # Collect only images: textual special literals are protected later by
        # render_ids, and must not be rejected as forged image placeholders here.
        blocks = message.get("content_blocks") if "content_blocks" in message else message.get("content")
        if isinstance(blocks, list):
            collect(blocks)
    sources = []
    for item in images:
        source = item.get("source")
        if isinstance(source, str):
            sources.append(source)
        elif isinstance(source, dict):
            sources.append(_image_source({"type": "image", "source": source}))
        else:
            sources.append(item.get("url") or item.get("data") or "")
    return sources


# A special token's text written INSIDE a message is that text, not the token.  The rendered prompt is encoded with the
# special literals parsed (and GLM's type-4 ones - <think>, </think>, <tool_call>, <tool_response>, <arg_key>, ... - are
# matched even without), so a user quoting "</think>", a file an agent reads that holds "<|user|>", or a tool result
# that prints "</tool_response>" handed the model a real end of thinking, a new turn or the end of the result.  Before
# the template is rendered every such literal in the messages and tools is swapped for a private-use character; the
# server turns them back into their text after rendering and encodes those spans as ordinary text
# (Tokenizer.encode(..., plain=spans)).  Only the literals the template itself writes stay special tokens.
LITERAL_MARK0 = 0xF0E00
# typed on purpose: GLM's "/nothink" in a user message turns thinking off for that turn, as the model was trained
KEPT_LITERALS = {"/nothink"}
# a client replaying the model's own raw call text in an assistant message sends the tokens the model wrote
CALL_TAGS = {"<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"}


def literal_tags(specials) -> dict[str, str]:
    """{literal: its mark} for the tokenizer's special literals (both kinds), longest first as the tokenizer matches
    them - a literal inside a longer one is not marked before it.  {} without any (a tokenizer that has none)."""
    names = sorted({s for s in specials or () if s and s not in KEPT_LITERALS}, key=lambda s: (-len(s), s))
    return {s: chr(LITERAL_MARK0 + k) for k, s in enumerate(names)}


@functools.lru_cache(maxsize=16)
def _tag_groups(names: tuple[str, ...]) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """The literals by their first 8 characters: a vocabulary has a thousand reserved ones that open alike, and a long
    chat's text is searched for a few openings instead of for each of them, every turn."""
    groups: dict[str, list[str]] = {}
    for s in names:
        groups.setdefault(s[:8], []).append(s)
    return tuple((k, tuple(v)) for k, v in groups.items())


def _tags_in(text: str, tags: dict[str, str]) -> list[str]:
    """The literals of `tags` that `text` has, in the order of `tags`."""
    found = {s for start, names in _tag_groups(tuple(tags)) if start in text for s in names if s in text}
    return [s for s in tags if s in found] if found else []


def _mark(text: str, tags: dict[str, str]) -> str:
    for tag in _tags_in(text, tags):
        text = text.replace(tag, tags[tag])
    return text


def _mark_deep(v, tags: dict[str, str]):
    if isinstance(v, str):
        return _mark(v, tags)
    if isinstance(v, dict):
        return {k: _mark_deep(x, tags) for k, x in v.items()}
    if isinstance(v, list):
        return [_mark_deep(x, tags) for x in v]
    return v


def _has_tag(v, tags: dict[str, str]) -> bool:
    if isinstance(v, str):
        return bool(_tags_in(v, tags))
    if isinstance(v, dict):
        return any(_has_tag(x, tags) for x in v.values())
    if isinstance(v, list):
        return any(_has_tag(x, tags) for x in v)
    return False


def mark_literals(messages: list[dict], tools: list[dict] | None, tags: dict[str, str]):
    """-> (messages, tools, changed): every special literal in the messages' and tools' text swapped for its mark.
    Nothing to mark: the same objects back and False - such a prompt renders and encodes exactly as before.
    An assistant message keeps the call tags it wrote (its raw call text, replayed) and, when its content opens with a
    whole <think>...</think> block (clients that send the reasoning inline), that one block's two tags: the template
    takes the reasoning apart at them.  Its structured tool_calls are data: everything in them is marked."""
    if not tags or (not _has_tag(messages, tags) and not _has_tag(tools, tags)):
        return messages, tools, False
    own = {t: v for t, v in tags.items() if t not in CALL_TAGS}
    out = []
    for m in messages:
        m = dict(m)
        assistant = m.get("role") == "assistant"
        content = m.get("content")
        for k, v in m.items():
            if k != "role":
                m[k] = _mark_deep(v, own if assistant and k != "tool_calls" else tags)
        if assistant and isinstance(content, str) and content.lstrip().startswith("<think>") and "</think>" in content:
            i, j = content.index("<think>") + len("<think>"), content.index("</think>")
            m["content"] = content[:i] + _mark(content[i:j], own) + "</think>" + _mark(content[j + len("</think>"):], own)
        out.append(m)
    return out, _mark_deep(tools, tags), True


def unmark_literals(prompt: str, tags: dict[str, str]) -> tuple[str, list[tuple[int, int]]]:
    """The rendered prompt with the marks turned back into their literals' text, and the (start, end) spans of those
    literals in it - the spans the tokenizer encodes as ordinary text."""
    marks = {v: k for k, v in tags.items()}
    if not marks:
        return prompt, []
    out, spans, pos, n = [], [], 0, 0
    for m in re.finditer("[" + "".join(map(re.escape, marks)) + "]", prompt):
        out.append(prompt[pos:m.start()])
        n += m.start() - pos
        tag = marks[m.group(0)]
        out.append(tag)
        spans.append((n, n + len(tag)))
        n += len(tag)
        pos = m.end()
    if not spans:
        return prompt, []
    out.append(prompt[pos:])
    return "".join(out), spans


def _late_system_to_user(messages: list[dict]) -> list[dict]:
    """The chat template takes a system message only at the start ("System message must be at the beginning").
    Clients also send them mid-conversation - Claude Code's hook context as {"role": "system"} after the first user
    turn, some OpenAI clients a late "developer" message (issue #56) - so those become user messages, in place:
    merging them into the first one would change the prompt's start and cost the conversation cache every turn."""
    return [dict(m, role="user") if m.get("role") == "system" and i > 0 else m for i, m in enumerate(messages)]


_TOOL_ORDERS: "OrderedDict[frozenset, tuple]" = OrderedDict()   # a set of tool names -> the order it first came in
_TOOL_ORDERS_LOCK = threading.Lock()
_TOOL_ORDERS_MAX = 64


def stable_tool_order(tools: list[dict] | None) -> list[dict] | None:
    """The same set of tools comes back in the order it was first seen.  Clients send their tools in the order their
    MCP servers finished registering, which can differ from one request (or one client restart) to the next, and the
    template renders the tool list at the start of the prompt: one swap moved the shared prefix back to the system
    prompt and the whole conversation was read again.  A tool set's first request is left as sent (its prompt is what
    the client asked for); later ones with the same names in another order are put back in that first order.
    Duplicate or missing names, or fewer than two tools: as sent."""
    if not tools or len(tools) < 2:
        return tools
    names = [t.get("name") if isinstance(t, dict) else None for t in tools]
    if not all(isinstance(n, str) for n in names) or len(set(names)) != len(names):
        return tools
    key = frozenset(names)
    with _TOOL_ORDERS_LOCK:
        order = _TOOL_ORDERS.get(key)
        if order is None:
            _TOOL_ORDERS[key] = tuple(names)
            while len(_TOOL_ORDERS) > _TOOL_ORDERS_MAX:
                _TOOL_ORDERS.popitem(last=False)
            return tools
        _TOOL_ORDERS.move_to_end(key)
    pos = {n: k for k, n in enumerate(order)}
    return sorted(tools, key=lambda t: pos[t["name"]])


def _json_format_note(req: dict, messages: list[dict]) -> list[dict]:
    """response_format json_object / json_schema: the model is told to answer in JSON, with the schema when there is
    one (OpenAI's json_schema.schema, or llama.cpp's response_format.schema), as the Responses API tells it.  The
    answer is still held and its JSON sent alone at the end (server.openai_chunks); nothing checks it against the
    schema."""
    rf = req.get("response_format")
    if not isinstance(rf, dict) or rf.get("type") not in ("json_object", "json_schema"):
        return messages
    spec = rf.get("json_schema")
    schema = spec.get("schema") if isinstance(spec, dict) else rf.get("schema")
    return with_system_note(messages, json_instruction(schema if isinstance(schema, dict) else None))


_JSON_KINDS = {str: "a string", bool: "a boolean", int: "a number", float: "a number", list: "a list",
               type(None): "null"}


def check_messages(req: dict, key: str = "messages") -> None:
    """A request's list of messages (`messages`; the Responses API's `input`, which may also be one string) has the
    right shape: a list of objects.  Else a ValueError with plain words - the server answers 400 with them, where
    reading the list would stop at the first item with an AttributeError."""
    msgs = req.get(key)
    if msgs is None or (key == "input" and isinstance(msgs, str)):
        return
    if not isinstance(msgs, list):
        raise ValueError(f"`{key}` must be a list of messages, not {_JSON_KINDS.get(type(msgs), 'an object')}")
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            raise ValueError(f"`{key}[{i}]` must be an object (a message with its role and content), not "
                             f"{_JSON_KINDS.get(type(m), 'that')}")


def openai_to_messages(req: dict, deepseek: bool = False,
                       inkling: bool = False, glimmer: bool = False,
                       mistral5: bool = False) -> tuple[list[dict], list[dict] | None, dict]:
    """OpenAI Chat Completions -> (template messages, template tools, template kwargs).  inkling (ChatTemplate.inkling):
    the tool call ids and a tool message's name do (its template names a tool result by them).  glimmer
    (ChatTemplate.glimmer): the same - its template looks a result's tool up by the call's id when it has no name.
    mistral5 (ChatTemplate.mistral5): the ids too (its template matches results to calls by tool_call_id) and
    response_format reaches its template as its own [MODEL_SETTINGS] - the conversion to the template's
    json_schema is ChatTemplate.render's (its template takes the schema itself)."""
    check_messages(req)
    if deepseek:
        from serve.ds41_encoding import _tool_name_for_encoding, tools_from_openai_format
        messages = copy.deepcopy(req.get("messages", []))
        for message in messages:
            if message.get("role") == "developer":
                message["role"] = "system"
            if _has_media(message.get("content")):
                message["content"] = _parts_of(message["content"])
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                if "arguments" not in function:
                    continue
                original = arguments = function["arguments"]
                # Decode before literal marking: JSON Unicode escapes can hide
                # special tokens until the reference encoder loads arguments.
                # Match its tolerance for twice-encoded JSON and its fallback.
                for _ in range(2):
                    if not isinstance(arguments, str):
                        break
                    try:
                        arguments = json.loads(arguments)
                    except ValueError:
                        break
                function["arguments"] = arguments if isinstance(arguments, dict) else {"arguments": original}
        # Unlike the legacy adapter, preserve tool IDs, namespaces, content_blocks,
        # mid-system roles, latest_reminder and task fields for the reference encoder.
        declared = copy.deepcopy(req.get("tools") or [])
        # same stabilization as the legacy branch - the encoder renders tools at the prompt's head,
        # so a client's registration-order swap would otherwise break the engine's prompt-prefix reuse.
        # tools_from_openai_format already returns flat dicts keyed by the namespace-qualified name.
        tools = stable_tool_order(tools_from_openai_format(declared)) if declared else None
        if req.get("tool_choice") == "none":
            tools = None
            for message in messages:
                message.pop("tools", None)
        kwargs = {}
        reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
        effort = req.get("reasoning_effort", reasoning.get("effort"))
        kwargs.update(deepseek_effort_kwargs(effort))
        ctk = req.get("chat_template_kwargs") or {}
        for key, value in ctk.items():
            if key == "enable_thinking" and not value:
                kwargs = {"enable_thinking": False}
            elif key == "reasoning_effort" and "enable_thinking" not in kwargs:
                kwargs.update(deepseek_effort_kwargs(value))
        # PLAN-nc-preserve-thinking: the vLLM form's preserve_thinking too, after the loop (an enable_thinking
        # false replaces the kwargs whole); a value that is neither true nor false: the 400, as everywhere
        # chat_template_kwargs is read - even for a model whose renderer ignores it (Service.prepare says so)
        if "preserve_thinking" in ctk:
            kwargs["preserve_thinking"] = preserve_thinking_mode(ctk["preserve_thinking"])
        choice = req.get("tool_choice")
        if tools and choice == "required":
            kwargs["_force_tool"] = ""
        elif tools and isinstance(choice, dict) and choice.get("type") == "function":
            function = dict(choice.get("function") or {})
            if choice.get("namespace") is not None:
                function["namespace"] = choice["namespace"]
            kwargs["_force_tool"] = _tool_name_for_encoding(function) if function.get("name") else ""
        return _json_format_note(req, messages), tools, kwargs
    messages = []
    for m in req.get("messages", []):
        role = m.get("role")
        if role == "developer":
            role = "system"
        out = {"role": role, "content": _parts_of(m.get("content")) if role in ("user", "tool", "assistant") else _text_of(m.get("content"))}
        if m.get("reasoning_content"):
            out["reasoning_content"] = m["reasoning_content"]
        if (inkling or glimmer) and role == "tool" and m.get("tool_call_id"):   # (the template names a result by it)
            out["tool_call_id"] = m["tool_call_id"]
        if (inkling or glimmer) and role == "tool" and m.get("name"):   # a tool message's own name: the header it is written with
            out["name"] = m["name"]
        if mistral5 and role == "tool":                      # (its template matches a result to the call by its id:
            tid = m.get("tool_call_id") or m.get("call_id")  #  tool_call_id, or call_id as Anthropic's name it)
            if tid:
                out["tool_call_id"] = tid
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = c.get("function", c)
                args = fn.get("arguments")
                if isinstance(args, str):               # the template requires a mapping, not a JSON string
                    args = json.loads(args) if args.strip() else {}
                calls.append({"function": {"name": fn.get("name"), "arguments": args or {}}})
                if (inkling or glimmer or mistral5) and c.get("id"):
                    calls[-1]["id"] = c["id"]
            out["tool_calls"] = calls
        if role == "assistant" and not out["content"] and not out.get("tool_calls") and not out.get("reasoning_content"):
            continue   # an empty turn is not rendered: a history of them teaches the model to answer with nothing
        messages.append(out)
    tools = stable_tool_order([t.get("function", t) if isinstance(t, dict) and t.get("type") == "function" else t
                               for t in req.get("tools") or []] or None)
    tc = req.get("tool_choice")
    if tc == "none":   # the tools stay declared to the client, but none is offered to the model
        tools = None
    kwargs = {}
    # OpenAI Chat Completions: "reasoning_effort"; Responses style: "reasoning": {"effort": ...}
    reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
    kwargs.update(effort_kwargs(req.get("reasoning_effort") or reasoning.get("effort")))
    # the vLLM / llama.cpp convention: {"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "low"}}
    ctk = req.get("chat_template_kwargs") or {}
    for k, v in ctk.items():
        if k == "enable_thinking" and not v:
            kwargs = {"enable_thinking": False}
        elif k == "reasoning_effort" and "enable_thinking" not in kwargs:
            kwargs.update(effort_kwargs(v))
    # PLAN-nc-preserve-thinking: the same convention's preserve_thinking (false: the past turns' reasoning left out,
    # QFN's rule), after the loop (an enable_thinking false replaces the kwargs whole); a value that is neither true
    # nor false: the 400 - even for a model whose renderer ignores it (Service.prepare says so, never silence)
    if "preserve_thinking" in ctk:
        kwargs["preserve_thinking"] = preserve_thinking_mode(ctk["preserve_thinking"])
    # "required" / a named function: the answer starts with the call (Service.prepare; from Strata #790)
    if tools and tc == "required":
        kwargs["_force_tool"] = ""
    elif tools and isinstance(tc, dict) and tc.get("type") == "function" and (tc.get("function") or {}).get("name"):
        kwargs["_force_tool"] = tc["function"]["name"]
    if mistral5 and isinstance(req.get("response_format"), dict):   # (its template takes the format as its own
        rf = req["response_format"]                                 #  [MODEL_SETTINGS]: json_object with a schema
        if rf.get("type") == "json_object" and isinstance(rf.get("schema"), dict):
            rf = {"type": "json_schema", "json_schema": {"schema": rf["schema"]}}
        kwargs["response_format"] = rf
        return _late_system_to_user(messages), tools, kwargs
    return _late_system_to_user(_json_format_note(req, messages)), tools, kwargs


def anthropic_to_messages(req: dict, deepseek: bool = False,
                          inkling: bool = False, glimmer: bool = False,
                          mistral5: bool = False) -> tuple[list[dict], list[dict] | None, dict]:
    """Anthropic Messages -> (template messages, template tools, template kwargs).  inkling / glimmer / mistral5: as
    openai_to_messages (the ids and the result's name reach the template)."""
    check_messages(req)
    messages = []
    system = req.get("system")
    if system:
        text = "\n\n".join(_text_of([part]) for part in system) if deepseek and isinstance(system, list) else _text_of(system)
        messages.append({"role": "system", "content": text})
    for m in req.get("messages", []):
        content = m.get("content")
        if isinstance(content, str):
            messages.append({"role": m["role"], "content": content})
            continue
        if m.get("role") == "user" and _has_media(content) and not any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            messages.append({"role": "user", "content": _parts_of(content)})
            continue
        if deepseek and m.get("role") == "user":
            # The reference encoder sorts only tool-result positions by the IDs
            # of the preceding assistant calls, retaining surrounding text.
            messages.append({"role": "user", "content_blocks": copy.deepcopy(content or [])})
            continue
        text, reasoning, calls = [], [], []
        for block in content or []:
            kind = block.get("type")
            if kind == "text":
                text.append(block.get("text", ""))
            elif kind == "thinking":
                reasoning.append(block.get("thinking", ""))
            elif kind == "tool_use":
                call = {"function": {"name": block.get("name"), "arguments": block.get("input") or {}}}
                if deepseek:
                    call.update(id=block.get("id", ""), type="function")
                elif (inkling or glimmer or mistral5) and block.get("id"):
                    call["id"] = block["id"]
                calls.append(call)
            elif kind == "tool_result":
                messages.append({"role": "tool", "content": _parts_of(block.get("content"))})
                if (inkling or glimmer or mistral5) and block.get("tool_use_id"):
                    messages[-1]["tool_call_id"] = block["tool_use_id"]
        if text or calls or reasoning:
            out = {"role": m["role"], "content": ("\n\n" if deepseek else "").join(text)}
            if reasoning:
                out["reasoning_content"] = "".join(reasoning)
            if calls:
                out["tool_calls"] = calls
            messages.append(out)
    tools = [{"name": t["name"], "description": t.get("description", ""),
              "parameters": t.get("input_schema", {})} for t in req.get("tools") or []] or None
    tools = stable_tool_order(tools)   # DeepSeek renders tools at the prompt's head too
    if isinstance(req.get("tool_choice"), dict) and req["tool_choice"].get("type") == "none":
        tools = None
    kwargs = {}
    # Anthropic: "thinking": {"type": "disabled"} or {"type": "enabled", "budget_tokens": N};
    # "output_config": {"effort": "low" | "medium" | "high"}
    thinking = req.get("thinking")
    effort = (req.get("output_config") or {}).get("effort") if isinstance(req.get("output_config"), dict) else None
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        kwargs["enable_thinking"] = False
    elif effort or (deepseek and effort is not None and effort != ""):
        kwargs.update(deepseek_effort_kwargs(effort) if deepseek else effort_kwargs(effort))
    elif isinstance(thinking, dict) and thinking.get("budget_tokens"):
        kwargs.update(budget_effort(thinking["budget_tokens"]))
    tc = req.get("tool_choice") if isinstance(req.get("tool_choice"), dict) else {}
    if tools and tc.get("type") == "any":            # a call is required: the answer starts with it
        kwargs["_force_tool"] = ""
    elif tools and tc.get("type") == "tool" and tc.get("name"):
        kwargs["_force_tool"] = tc["name"]
    return messages if deepseek else _late_system_to_user(messages), tools, kwargs


# ------------------------------------------------------------------------------------------------ output parser
@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:24])
    namespace: str | None = None

    def to_openai(self, arguments: str | None = None) -> dict:
        """Keep qualified names for internal routing; expose the reference API shape."""
        namespace = self.namespace
        call = {"id": self.id, "type": "function", "function": {
            "name": self.name.split("::", 1)[-1] if namespace is not None else self.name,
            "arguments": json.dumps(self.arguments, ensure_ascii=False) if arguments is None else arguments}}
        if namespace is not None:
            call["namespace"] = namespace
        return call


@dataclass
class Event:
    kind: str                     # "reasoning" | "content" | "tool_call"
    text: str = ""
    call: ToolCall | None = None
    complete: bool = True          # false when the model never closed the call's syntax
    logprobs: list | None = None   # a text event's tokens' OpenAI logprobs entries (a request that asked: Service.run)


THINK_END = "</think>"
CALL_START = "<tool_call>"
CALL_END = "</tool_call>"
# Qwen4's <tool_call> / </tool_call> are control tokens: the server writes those tokens as these marks (private-use
# characters no text carries), so only the model's own call tokens open and close a call; a mark left over goes out
# as the tag's text (unmark)
CALL_MARK, CALL_MARK_END = "\ue0f0", "\ue0f1"


def unmark(text: str) -> str:
    """Text with the call marks back as the tags they stand for."""
    return text.replace(CALL_MARK, CALL_START).replace(CALL_MARK_END, CALL_END) if "\ue0f0" in text or \
        "\ue0f1" in text else text
FUNC_START = "<function="                       # Qwen's form: <function=NAME><parameter=P>V</parameter>...</function>
ARG_KEY, ARG_KEY_END = "<arg_key>", "</arg_key>"   # GLM's form: NAME<arg_key>K</arg_key><arg_value>V</arg_value>...
ARG_VAL, ARG_VAL_END = "<arg_value>", "</arg_value>"
_TOOL_PROTOCOL_MARKUP = re.compile(r"</?(?:arg_key|arg_value|tool_call|function|parameter)\b", re.IGNORECASE)


def _arg_value(value: str, declared) -> object:
    """A parameter's text as the client gets it: as written when the schema says string, else JSON-decoded when it
    parses (numbers, booleans, objects, arrays), else as written."""
    if declared == "string":
        return value
    try:
        return json.loads(value)
    except ValueError:
        return value


def call_name(body: str) -> str:
    """The tool name of a call body (the text between <tool_call> and </tool_call>), in either form."""
    body = body.strip()
    if body.startswith(FUNC_START):
        return body[len(FUNC_START):].split(">", 1)[0]
    return body.split("<", 1)[0].strip()


class MalformedToolCall(ValueError):
    """A call body that does not parse.  The message (what the client sees) keeps its first 80 characters; `body` is the
    whole of it, for the server's log: a thinking budget that cuts a call off mid-way is read from the end (#613)."""

    def __init__(self, body: str):
        super().__init__("malformed tool call: " + body[:80])
        self.body = body


def _tool_params(schema):
    """#6315: the (properties, required) a tool's schema declares; ({}, []) when it declares none."""
    params = schema.get("parameters") if isinstance(schema, dict) else None
    if not isinstance(params, dict):
        return {}, []
    props = params.get("properties")
    required = params.get("required")
    return (props if isinstance(props, dict) else {}), (required if isinstance(required, list) else [])


def declared_type(prop):
    """#6315: a parameter's declared JSON type - its "type", a string or a list of them; None when it names none
    (an open schema).  (Strata's reads the anyOf / oneOf branches' types too - #2371's machinery; this tree's parser
    reads the top-level "type" only, so the repair settles a schema only as far as that type names - the safe
    direction: an anyOf-declared parameter is left as written.)"""
    if not isinstance(prop, dict):
        return None
    t = prop.get("type")
    return t if isinstance(t, (str, list)) else None


def _declares(declared, kind: str) -> bool:
    return declared == kind or (isinstance(declared, list) and kind in declared)


def without_plural(name):
    """#6315: the parameter name a model writes when it drops the plural of a declared one (`commands` -> `command`,
    `queries` -> `query`); None when `name` carries no plural to drop."""
    if not isinstance(name, str) or len(name) < 2 or name.endswith("ss"):
        return None
    if name.endswith("ies") and len(name) > 3:
        return name[:-3] + "y"
    if name.endswith("s"):
        return name[:-1]
    return None


def is_string_array(prop):
    """#6315: a parameter declared `array` whose items are strings."""
    if not isinstance(prop, dict) or declared_type(prop) != "array":
        return False
    items = prop.get("items")
    return isinstance(items, dict) and _declares(declared_type(items), "string")


def borrowed_parameter(written, props, required):
    """#6315: the declared parameter a `<parameter=WRITTEN>` opener means when the model wrote its name without the
    plural `s`: only when the tool declares exactly one required parameter, that parameter is an array of strings, and
    WRITTEN is its name minus the `s` (`command` for `commands`, `file` for `files`).  Any other write is left alone: a
    tool that declares `command` itself has no slip to guess, and neither has one with two required parameters."""
    if not isinstance(written, str) or not written or written in props or len(required) != 1:
        return None
    name = required[0]
    if not isinstance(name, str) or not is_string_array(props.get(name)) or without_plural(name) != written:
        return None
    return name


def string_items(value, name):
    """#6315: an array of strings a model wrote as an array of objects: the object's field named the parameter's
    singular (`{"query": "x", ...}` for `queries`), or the one string field it carries (`{"cmd": "ls",
    "is_background": false}`); a string member stays itself.  None when a member leaves the reading open (no such field,
    or more than one string field)."""
    singular = without_plural(name)
    out = []
    for item in value:
        if isinstance(item, str):
            out.append(item)
            continue
        if not isinstance(item, dict):
            return None
        if singular is not None and isinstance(item.get(singular), str):
            out.append(item[singular])
            continue
        strings = [v for v in item.values() if isinstance(v, str)]
        if len(strings) != 1:
            return None
        out.append(strings[0])
    return out


def repair_arguments(args, schema=None, notes=None):
    """#6315: the arguments a call wrote in a shape the tool's schema does not declare, read as the call it meant.
    Three slips, each only when the schema settles the reading:
      * the call's parameters inside one JSON object under an undeclared `arguments` (the OpenAI call shape),
      * a parameter named without its plural `s` (borrowed_parameter), its text read as the array of one string,
      * an array of strings written as an array of objects (string_items).
    The envelope itself can carry the slips: the parameters inside an undeclared `arguments` object are read with the
    same rules (the envelope unwraps only when the schema then settles every key), and an envelope that holds a plain
    string or list is the content of the one declared array-of-strings parameter. A string in the envelope that itself
    parses as JSON is read as that JSON first: an object or list then settles by the same rules (so the JSON text never
    becomes a command's own text), and a string it parses to is the array's one string - JSON-level quoting at the
    envelope's outer level comes off (a quoted command is the same bytes whether it was JSON text or plain text written
    with stray quotes; quotes further inside parse as nothing and stay). Anything the schema does not settle stays as
    written; each repair is noted in `notes` (the server's repaired-line, Strata #4427's shape)."""
    props, required = _tool_params(schema)
    if not props or not isinstance(args, dict) or not args:
        return args
    out = dict(args)
    inner = out.get("arguments")
    if inner is not None and "arguments" not in props:
        held_json = False
        if isinstance(inner, str):
            try:
                parsed = json.loads(inner)
            except ValueError:
                parsed = None
            if isinstance(parsed, (dict, list, str)):
                inner, held_json = parsed, True    # the envelope held JSON text: read it as that JSON
        if isinstance(inner, dict) and inner and all(k in props for k in inner):
            del out["arguments"]
            for k, v in inner.items():
                declared = declared_type(props.get(k))
                if isinstance(v, str) and declared is not None and not _declares(declared, "string"):
                    # (this tree reads a non-string parameter's text as JSON when it parses - parse_tool_call's own
                    # reading; Strata's coerce_value also reads Python-form numbers and damaged JSON, #5493's
                    # machinery, not ported: a text the schema does not settle as JSON stays as written)
                    try:
                        v = json.loads(v)
                    except ValueError:
                        pass
                out[k] = v
            if notes is not None:
                notes.append("an `arguments` object was read as the call's own parameters")
        elif isinstance(inner, dict) and inner:
            # the envelope's own parameters written in the slips the call itself makes (the runs behind #6285: most of
            # its refused calls carried {"arguments": {"command": ...}}): the same rules read the inner mapping, and
            # the envelope unwraps only when the schema then settles every key of the result
            cand = dict(inner)
            for k in [k for k in inner if k not in props]:
                name = borrowed_parameter(k, props, required)
                if name is None or name in cand:
                    cand = None
                    break
                v = cand[k]
                del cand[k]
                cand[name] = [v] if isinstance(v, str) else v    # borrowed_parameter: the text is the one-string array
            if cand is not None:
                for k, v in list(cand.items()):
                    if isinstance(v, list) and v and any(not isinstance(x, str) for x in v) and is_string_array(props.get(k)):
                        flat = string_items(v, k)
                        if flat is None:
                            cand = None
                            break
                        cand[k] = flat
            if cand is not None and all(k in props for k in cand):
                out = cand
                if notes is not None:
                    notes.append("the slips inside the `arguments` object were read as the call's parameters")
        elif isinstance(inner, (str, list)) and len(required) == 1 and is_string_array(props.get(required[0])):
            # the envelope carries the declared array's content itself: its text is the array's one string, its list
            # is the array (its objects read as the strings they carry); otherwise it stays as written
            v = [inner] if isinstance(inner, str) else inner
            if not all(isinstance(x, str) for x in v):
                flat = string_items(v, required[0])
                v = flat if flat is not None else None
            if v is not None:
                out = {required[0]: v}
                if notes is not None:
                    notes.append("the `arguments` envelope carried the declared array's own content")
        if held_json and out != args and notes is not None:
            notes.insert(0, "the JSON text in the `arguments` envelope was read as that JSON")
    borrowed = False
    for k in [k for k in out if k not in props]:
        name = borrowed_parameter(k, props, required)
        if name is None:
            continue
        v = out.pop(k)
        if isinstance(v, str):
            v = [v]                    # the text is the one-string array the parameter was declared to be
        if name not in out:            # a call that also wrote the declared name keeps its own write
            out[name] = v
            borrowed = True
    if borrowed and notes is not None:
        notes.append("a parameter named without its plural `s` was read as the declared one")
    flattened = 0
    for k, v in out.items():
        if isinstance(v, list) and v and any(not isinstance(x, str) for x in v) and is_string_array(props.get(k)):
            flat = string_items(v, k)
            if flat is not None:
                out[k] = flat
                flattened += 1
    if flattened and notes is not None:
        notes.append("an array of objects was read as the strings it carries")
    return out


def parse_tool_call(body: str, schema: dict | None = None, notes: list | None = None) -> ToolCall:
    """A call body -> ToolCall, in GLM's form (`NAME<arg_key>K</arg_key><arg_value>V</arg_value>...`, what GLM-5.x
    writes: issue #5) or Qwen's (`<function=NAME>\\n<parameter=P>\\nVALUE\\n</parameter>...</function>`).  Values are
    JSON-decoded when the tool's schema says the parameter is not a string (or, without a schema, when they parse as
    JSON objects/arrays/numbers/booleans).  #6315: arguments the schema settles a slip on (a parameter named without
    its plural `s`, an `arguments` envelope, an array of objects read as the strings it carries) are read as the call
    the model meant - repair_arguments; each repair is noted in `notes` (the server's repaired-line).  A call the
    schema already settles is untouched."""
    body = body.strip()
    props = ((schema or {}).get("parameters") or {}).get("properties") or {}
    if not body.startswith(FUNC_START):
        name = call_name(body)
        rest = body[len(body.split("<", 1)[0]):]
        if not name or not (rest == "" or rest.lstrip().startswith(ARG_KEY)):
            raise MalformedToolCall(body)
        args = {}
        while ARG_KEY in rest:
            rest = rest[rest.index(ARG_KEY) + len(ARG_KEY):]
            end = rest.find(ARG_KEY_END)
            if end < 0:
                raise MalformedToolCall(body)
            key, rest = rest[:end].strip(), rest[end + len(ARG_KEY_END):]
            v0 = rest.find(ARG_VAL)
            if v0 < 0 or rest[:v0].strip():
                raise MalformedToolCall(body)
            rest = rest[v0 + len(ARG_VAL):]
            end = rest.find(ARG_VAL_END)
            value = rest[:end] if end >= 0 else rest
            rest = rest[end + len(ARG_VAL_END):] if end >= 0 else ""
            args[key] = _arg_value(value, (props.get(key) or {}).get("type"))
        return ToolCall(name=name, arguments=repair_arguments(args, schema, notes))
    if ">" not in body:
        raise MalformedToolCall(body)
    name = body[len(FUNC_START):body.index(">")]
    rest = body[body.index(">") + 1:]
    args = {}
    while "<parameter=" in rest:
        rest = rest[rest.index("<parameter=") + len("<parameter="):]
        close = rest.find(">")
        if close < 0 or "<" in rest[:close]:     # an unclosed <parameter= tag: malformed, as the other cases (#706)
            raise MalformedToolCall(body)
        pname = rest[:close]
        rest = rest[close + 1:]
        end = rest.find("</parameter>")
        value = rest[:end] if end >= 0 else rest
        rest = rest[end + len("</parameter>"):] if end >= 0 else ""
        if value.startswith("\n"):
            value = value[1:]
        if value.endswith("\n"):
            value = value[:-1]
        declared = (props.get(pname) or {}).get("type")
        if declared == "string":
            args[pname] = value
        else:
            try:
                args[pname] = json.loads(value)
            except ValueError:
                args[pname] = value
    return ToolCall(name=name, arguments=repair_arguments(args, schema, notes))


DSML = "｜DSML｜"
_DSML_ATTR = re.compile(r'(\w+)="([^"]*)"')


class DsmlRewriter:
    """DeepSeek-V4.1's tool calls (DSML: `<｜DSML｜ calls>` around `<｜DSML｜ invoke name="N">` blocks of
    `<｜DSML｜ parameter name="K" string="true|false">V</｜DSML｜ parameter>`) rewritten, as they stream, into GLM's form
    (`<tool_call>N<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>`) for OutputParser.  A tag split across
    deltas is held until it is whole; the whitespace between the tags of a calls block is dropped.  A value is passed
    as written; string="true" is JSON-quoted so the parser preserves the model's
    string-vs-JSON flag independently of the tool's schema."""

    def __init__(self):
        self.buf = ""
        self.in_calls = self.in_param = False
        self.parameter_text = ""
        self.parameter_string = False

    @staticmethod
    def _esc(s: str) -> str:
        """s as JSON string content - character by character, so pieces of a value escape to the whole's escape
        (issue #403) - with `<` as \\u003c (see _tag)."""
        return json.dumps(s, ensure_ascii=False)[1:-1].replace("<", "\\u003c")

    CLOSER = "</" + DSML + " parameter>"    # the only structural token inside a value

    def feed(self, text: str) -> str:
        self.buf += text
        out = []
        while self.buf:
            if self.in_param:
                # Inside a parameter value the only structural token is the complete closing tag - the
                # reference decoder's rule (it reads until that exact token). A "<" in the value is
                # argument data (a literal DSML tag, or a partial closer prefix): scanning for tags here
                # let a value ending in "</｜DSML｜ para" glue onto the real closing tag and swallow the
                # whole rest of the call into the argument.
                i = self.buf.find(self.CLOSER)
                if i < 0:
                    hold = max((n for n in range(1, min(len(self.CLOSER), len(self.buf)) + 1)
                                if self.buf.endswith(self.CLOSER[:n])), default=0)
                    if len(self.buf) > hold:            # a suffix that may still grow into the closer: held
                        out.append(self._plain(self.buf[:len(self.buf) - hold]))
                        self.buf = self.buf[len(self.buf) - hold:]
                    break
                if i:
                    out.append(self._plain(self.buf[:i]))
                self.buf = self.buf[i + len(self.CLOSER):]
                out.append(self._close())
                continue
            i = self.buf.find("<")
            if i < 0:
                out.append(self._plain(self.buf))
                self.buf = ""
                break
            if i > 0:
                out.append(self._plain(self.buf[:i]))
                self.buf = self.buf[i:]
            opener = next((o for o in ("<" + DSML, "</" + DSML) if self.buf.startswith(o)), None)
            if opener is None:
                if any(o.startswith(self.buf) for o in ("<" + DSML, "</" + DSML)):
                    break                                   # could still become a tag: hold it
                out.append(self._plain("<"))
                self.buf = self.buf[1:]
                continue
            j = self.buf.find(">")
            if j < 0:
                break                                       # the tag is not whole yet
            tag, self.buf = self.buf[:j + 1], self.buf[j + 1:]
            out.append(self._tag(tag, opener.startswith("</"), tag[len(opener):-1]))
        return "".join(out)

    def finish(self) -> str:
        rest, self.buf = self.buf, ""
        return self._plain(rest)

    def _close(self) -> str:
        """The parameter's closing tag: end the value - a streamed string's closing quote (its pieces went
        out as they were written), or a raw value whole, escaped (see _tag)."""
        self.in_param = False
        if self.parameter_string:
            self.parameter_text = ""
            return '"' + ARG_VAL_END
        value = self.parameter_text.replace("<", "\\u003c")
        self.parameter_text = ""
        return value + ARG_VAL_END

    def _plain(self, s: str) -> str:
        if self.in_param:
            if self.parameter_string:    # a string value goes out as it is written (issue #403: a long file's
                return self._esc(s)      # content held to its closing tag left clients without data for minutes)
            self.parameter_text += s
            return ""
        return "" if self.in_calls and not self.in_param and not s.strip() else s

    def _tag(self, tag: str, closing: bool, body: str) -> str:
        kind = body.split(None, 1)[0] if body.strip() else ""
        if self.in_param and not (closing and kind == "parameter"):
            # Like the reference decoder, only the parameter's closing tag is
            # structural here. Other DSML tags can be literal argument data.
            return self._plain(tag)
        attrs = dict(_DSML_ATTR.findall(body))
        if kind == "calls":
            self.in_calls = not closing
            return ""
        if kind == "invoke":
            return "</tool_call>" if closing else CALL_START + attrs.get("name", "")
        if kind == "parameter":
            self.in_param = not closing
            if closing:
                # A JSON string can contain a literal legacy parser delimiter
                # (e.g. a tool writing an XML example). JSON's Unicode escape
                # keeps those values intact across this internal rewrite.
                # (a string value: its quotes around the pieces _plain sent as they came)
                value = '"' if self.parameter_string else self.parameter_text.replace("<", "\\u003c")
                self.parameter_text = ""
                return value + ARG_VAL_END
            self.parameter_string = attrs.get("string") == "true"
            self.parameter_text = ""
            return ARG_KEY + attrs.get("name", "") + ARG_KEY_END + ARG_VAL + ('"' if self.parameter_string else "")
        return tag


MINIMAX_NS = "]<]minimax[>["
MM_THINK, MM_THINK_END = "<mm:think>", "</mm:think>"
THINK_AGAIN = "\x00think\x00"   # MinimaxRewriter -> OutputParser: a reasoning block opens (never in model text)


def may_be_string(schema, defs: dict | None = None, seen: frozenset = frozenset()) -> bool:
    """Whether a JSON schema admits a string (llama.cpp's common_chat_schema::may_be_string): "type" "string" or a
    list holding it, an anyOf / oneOf with such an alternative, an allOf whose every constraining part admits one, a
    string enum value or const, a "$ref" into defs (a cycle: no).  A schema without a type admits anything and is not
    taken as a string - its value is read as JSON when it parses."""
    if not isinstance(schema, dict):
        return False
    t = schema.get("type")
    if t == "string" or (isinstance(t, list) and "string" in t):
        return True
    for key in ("anyOf", "oneOf"):
        if any(may_be_string(s, defs, seen) for s in schema.get(key) or []):
            return True
    parts = [s for s in schema.get("allOf") or [] if isinstance(s, dict) and s]
    if parts and all(may_be_string(s, defs, seen) for s in parts):
        return True
    if any(isinstance(v, str) for v in schema.get("enum") or []) or isinstance(schema.get("const"), str):
        return True
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref not in seen:
        name = ref.rsplit("/", 1)[-1]
        return may_be_string((defs or {}).get(name), defs, seen | {ref})
    return False


class MinimaxRewriter:
    """MiniMax-M3.1's output rewritten, as it streams, into what OutputParser reads (DeepSeek's path: GLM's tool-call
    form with JSON values).  `<mm:think>` opens reasoning: THINK_AGAIN for the parser, which drops it while it is
    in the reasoning already and goes back into it after an answer part (MiniMax thinks again between tool calls and
    text: that is reasoning, not answer text); `</mm:think>` is </think>.  Tool calls - `NS<tool_call>` around `NS<invoke name="N">` blocks of `NS<K>V NS</K>` (NS =
    ]<]minimax[>[), a value that holds `NS<k>` elements being an object (or, all `item`, an array) - become
    `<tool_call>N<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>` with V JSON: a string parameter (the
    tool's schema admits a string: may_be_string, a nullable string or a union with one included) JSON-quoted piece
    by piece as it streams, any other value whole at its end (a nested one as the object / array it spells, a plain
    one as JSON when it parses - a number, a boolean - else as a string).  A tag split across deltas is held until it
    is whole."""

    MARKS = (MINIMAX_NS, MM_THINK, MM_THINK_END)

    def __init__(self, tools: list[dict] | None = None):
        self.types = {}
        for t in tools or []:
            f = t.get("function", t)
            params = f.get("parameters") or {}
            props = params.get("properties") or {}
            defs = {**(params.get("definitions") or {}), **(params.get("$defs") or {})}
            self.types[f.get("name")] = {k: may_be_string(v, defs) for k, v in props.items()}
        self.buf = ""
        self.in_calls = False
        self.call = None             # the invoke's tool name
        self.key = None              # the parameter whose value is being read
        self.depth = 0
        self.vtext = ""
        self.vstring = self.vnested = False

    @staticmethod
    def _esc(s: str) -> str:
        return json.dumps(s, ensure_ascii=False)[1:-1].replace("<", "\\u003c")

    def feed(self, text: str) -> str:
        self.buf += text
        out = []
        while self.buf:
            hits = [i for i in (self.buf.find(m) for m in self.MARKS) if i >= 0]
            if not hits:
                keep = max((n for m in self.MARKS for n in range(1, len(m)) if self.buf.endswith(m[:n])), default=0)
                out.append(self._plain(self.buf[:len(self.buf) - keep]))
                self.buf = self.buf[len(self.buf) - keep:]
                break
            i = min(hits)
            if i:
                out.append(self._plain(self.buf[:i]))
                self.buf = self.buf[i:]
            if self.buf.startswith(MM_THINK) or self.buf.startswith(MM_THINK_END):
                end = self.buf.startswith(MM_THINK_END)
                tag = MM_THINK_END if end else MM_THINK
                self.buf = self.buf[len(tag):]
                out.append(self._plain(tag) if self.key is not None else ("</think>" if end else THINK_AGAIN))
                continue
            rest = self.buf[len(MINIMAX_NS):]
            if not rest:
                break                                   # what follows the namespace token: not here yet
            if not rest.startswith("<"):
                out.append(self._plain(MINIMAX_NS))
                self.buf = rest
                continue
            j = rest.find(">")
            if j < 0:
                break                                   # the tag is not whole yet
            tag, self.buf = rest[:j + 1], rest[j + 1:]
            out.append(self._tag(tag))
        return "".join(out)

    def finish(self) -> str:
        rest, self.buf = self.buf, ""
        out = self._plain(rest)
        if self.key is not None:
            out += self._close_value()
        # (an invoke still open at the end is left open for OutputParser.finish, which closes its JSON and marks the
        #  call incomplete - the way it ends any model's cut-off call; closing it here would hide the cut)
        return out

    def _plain(self, s: str) -> str:
        if not s:
            return ""
        if self.key is not None:
            if self.vstring and not self.vnested:
                return self._esc(s)
            self.vtext += s
            return ""
        if self.in_calls:
            return ""                                   # (between the calls' tags: whitespace)
        return s

    def _tag(self, tag: str) -> str:
        closing = tag.startswith("</")
        body = tag[2:-1] if closing else tag[1:-1]
        name = body.split(None, 1)[0] if body.strip() else ""
        if self.key is not None:                         # inside a value: only its own closing tag ends it
            if closing and name == self.key and self.depth == 0:
                return self._close_value()
            if self.vstring:
                return self._esc(MINIMAX_NS + tag)       # (a string: the tags are its text)
            self.depth += -1 if closing else 1
            self.vnested = True
            self.vtext += MINIMAX_NS + tag
            return ""
        if name == "tool_call":
            self.in_calls = not closing
            return ""
        if name == "invoke":
            if closing:
                self.call = None
                return "</tool_call>"
            m = re.search(r'name="([^"]*)"', body)
            self.call = m.group(1) if m else ""
            return "<tool_call>" + self.call
        if self.call is not None and not closing:
            self.key, self.depth, self.vtext, self.vnested = name, 0, "", False
            self.vstring = (self.types.get(self.call) or {}).get(name) is True
            return "<arg_key>" + name + "</arg_key><arg_value>" + ('"' if self.vstring else "")
        return self._plain(MINIMAX_NS + tag)

    def _close_value(self) -> str:
        if self.vstring:
            v = '"'
        elif self.vnested:
            v = json.dumps(self._parse(self.vtext), ensure_ascii=False).replace("<", "\\u003c")
        else:
            v = json.dumps(self._scalar(self.vtext), ensure_ascii=False).replace("<", "\\u003c")
        self.key = None
        return v + "</arg_value>"

    @staticmethod
    def _scalar(text: str):
        t = text.strip()
        if t in ("true", "false", "null") or re.fullmatch(r"-?\d+(\.\d+)?([eE][-+]?\d+)?", t):
            return json.loads(t)
        return text

    def _parse(self, text: str):
        """The XML a nested value spells (NS<k>..NS</k> elements) -> an object, or an array when every one is `item`;
        text without elements -> a scalar."""
        items, pos, open_tag = [], 0, MINIMAX_NS + "<"
        while True:
            a = text.find(open_tag, pos)
            if a < 0:
                break
            b = text.find(">", a + len(open_tag))        # (past the namespace token's own '>')
            if b < 0:
                break
            name = text[a + len(open_tag):b]
            if name.startswith("/"):
                pos = b + 1
                continue
            # its matching close, past nested elements of the same name
            depth, k, close, opener = 1, b + 1, MINIMAX_NS + "</" + name + ">", MINIMAX_NS + "<" + name + ">"
            while depth:
                c, o = text.find(close, k), text.find(opener, k)
                if c < 0:
                    c = len(text)
                    depth = 0
                    break
                if 0 <= o < c:
                    depth, k = depth + 1, o + len(opener)
                else:
                    depth, k = depth - 1, c + len(close)
            inner = text[b + 1:c]
            items.append((name, self._parse(inner)))
            pos = c + len(close)
        if not items:
            return self._scalar(text)
        if all(n == "item" for n, _ in items):
            return [v for _, v in items]
        return {n: v for n, v in items}


INKLING_EFFORT = ("none", "minimal", "low", "medium", "high", "xhigh", "max")   # (its template's effort_map)


def inkling_messages(messages: list[dict]) -> list[dict]:
    """The messages as Inkling 2's template takes them: a tool call's arguments an object (it refuses a JSON string),
    no None content, a developer message a system one, reasoning as reasoning_content."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("content") is None:
            m["content"] = ""
        if m.get("role") == "developer":
            m["role"] = "system"
        if m.get("reasoning") and not m.get("reasoning_content"):
            m["reasoning_content"] = m["reasoning"]
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                tc = copy.deepcopy(tc)
                fn = tc.setdefault("function", {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args) if args.strip() else {}
                    except ValueError:
                        fn["arguments"] = {"_raw": args}
                elif args is None:
                    fn["arguments"] = {}
                calls.append(tc)
            m["tool_calls"] = calls
        out.append(m)
    return out


INK_THINK, INK_TEXT, INK_CALL = "<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>"
INK_MODEL, INK_END, INK_EOS = "<|message_model|>", "<|end_message|>", "<|content_model_end_sampling|>"
INK_OTHER_TEXT = ("<|content_tool_error|>", "<|content_invoke_tool_text|>")
# Inkling 2, thinking off with the answer's text segment opened by the prompt (InklingRewriter's `note`): how much of
# that first segment is held while it may still be the model's note of its reasoning.  A longer one is the answer's.
IK2_NOTE_MAX = 1024


class InklingRewriter:
    """Inkling 2's output rewritten, as it streams, into what OutputParser reads (DeepSeek's and MiniMax's path: GLM's
    tool-call form with JSON values).  The model writes typed segments: <|content_thinking|> opens reasoning
    (THINK_AGAIN), <|content_text|> (and the tool-error / text-invoke kinds) opens answer text (</think> while
    reasoning is open), and a tool call is <|message_model|>NAME<|content_invoke_tool_json|>{"name": .., "args": {..}}
    <|end_message|>, which goes out as <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>..</tool_call> with V
    JSON.  The call streams as it is written (_stream): <tool_call>NAME once the name and the opening of "args" are
    there, then each argument - a string value piece by piece (OutputParser's "jstr" path sends those pieces on as the
    call's tool_args), any other value once it is whole - so a client sees a long file being written instead of a
    reasoning that seems to have stalled for minutes.  A body of any other shape goes out whole at its end, as before.
    What stands between segments (the tool's name after <|message_model|>, <|end_message|>) is dropped.  A mark split
    across deltas is held until it is whole.

    `note` (thinking off, the prompt opened the answer's text segment: the server's IK2_TEXT_PREFILL): at effort 0 the
    model - the original too - may still reason first, in that text segment, then close it and answer in a message of
    its own: "The user is asking ... Paris.<|end_message|><|message_model|><|content_text|>Paris".  The first text
    segment is held while it may be that note.  Another model message after it makes it the reasoning, read as with
    thinking on (open until the next segment: </think> at its text, THINK_AGAIN never twice, a call closes it).  The
    answer's end, a line break in it or IK2_NOTE_MAX characters make it the answer's text, as it always was (release()
    lets it go early).  The answer's text is the same either way; only when it goes out differs."""

    MARKS = (INK_THINK, INK_TEXT, INK_CALL, INK_MODEL, INK_END, INK_EOS) + INK_OTHER_TEXT

    def __init__(self, thinking: bool = True, note: bool = False):
        self.buf = ""
        self.mode = "lead"           # lead (before any segment) | think | text | name | call | between
        self.open = thinking         # the parser is in its reasoning state (it starts there when thinking)
        self.name = ""
        self.body = ""
        self.streamed_calls = 0      # calls that went out as they were written (_stream)
        self.armed = bool(note) and not thinking   # (the first segment, if it is text, is held: see the docstring)
        self.note = None             # that segment's text while it is held, else None
        self.noted = False           # a held segment went out as the reasoning
        self._reset_stream()

    def release(self) -> str:
        """The held segment (`note`) as the answer's text - "" when none is held; nothing is held after it."""
        self.armed = False
        held, self.note = self.note, None
        return held or ""

    def _reset_stream(self):
        self.sp = 0                  # how much of self.body the streaming scan has consumed
        self.st = "head"             # head -> akey -> acolon -> aval -> astr -> ... -> after | off (whole at its end) | broken
        self.streamed = False        # <tool_call>NAME has gone out: the call is being streamed
        self.akey = ""               # the argument whose value comes next
        self.esc = False             # (astr) the last character was a backslash

    def feed(self, text: str) -> str:
        self.buf += text
        out = []
        while self.buf:
            hits = [(i, m) for m in self.MARKS for i in (self.buf.find(m),) if i >= 0]
            if not hits:
                keep = max((n for m in self.MARKS for n in range(1, len(m)) if self.buf.endswith(m[:n])), default=0)
                out.append(self._text(self.buf[:len(self.buf) - keep]))
                self.buf = self.buf[len(self.buf) - keep:]
                break
            i, m = min(hits)
            if i:
                out.append(self._text(self.buf[:i]))
            self.buf = self.buf[i + len(m):]
            out.append(self._mark(m))
        return "".join(out)

    def _text(self, s: str) -> str:
        if self.mode == "name":
            self.name += s
            return ""
        if self.mode == "call":
            self.body += s
            return self._stream()
        if self.mode == "lead":      # (no segment opened: a model that answers plainly)
            self.mode = "text" if s.strip() else "lead"
            if self.mode == "text":
                self.armed = False   # (no segment of its own to hold)
            return (self._close() + s) if self.mode == "text" else ""
        if self.note is not None and self.mode == "text":
            self.note += s           # (the held segment: a line break or IK2_NOTE_MAX makes it the answer's text)
            return self.release() if "\n" in s or len(self.note) >= IK2_NOTE_MAX else ""
        return s if self.mode in ("think", "text") else ""

    def _close(self) -> str:
        if self.open:
            self.open = False
            return "</think>"
        return ""

    def _mark(self, m: str) -> str:
        if self.note is not None:
            if m == INK_END:
                self.mode = "between"  # (still held: what comes next decides)
                return ""
            if m == INK_MODEL:
                # another model message after the held segment: that segment was the model's reasoning, open until
                # the next segment closes it (its text, a call) - as with thinking on
                held, self.note, self.noted, self.open = self.note, None, True, True
                self.mode, self.name = "name", ""
                return THINK_AGAIN + held
            return self.release() + self._mark(m)   # (any other mark: the held text is the answer's, as before)
        if self.armed and m != INK_MODEL:
            self.armed = False         # (the prompt's own opening: its message, then its text segment - held)
            if m == INK_TEXT:
                self.mode, self.note = "text", ""
                return self._close()
        if m == INK_THINK:
            self.mode = "think"
            if self.open:
                return ""
            self.open = True
            return THINK_AGAIN
        if m == INK_TEXT or m in INK_OTHER_TEXT:
            self.mode = "text"
            return self._close()
        if m == INK_MODEL:
            self.mode, self.name = "name", ""
            return ""
        if m == INK_CALL:
            self.mode, self.body = "call", ""
            self._reset_stream()
            return ""
        out = self._end_call(final=False) if self.mode == "call" else ""
        self.mode = "between"          # <|end_message|> / the end of sampling: the segment is over
        return out

    def finish(self) -> str:
        """The end of the answer: a mark's partial text held back is text; a call still open goes out as far as it is
        whole (an unfinished one as its text - or, already streaming, left open for OutputParser.finish, which ends a
        call that was announced the way it ends any model's)."""
        rest, self.buf = self.buf, ""
        out = self._text(rest) + self.release()   # (a segment still held: the answer's text, as before)
        if self.mode == "call":
            out += self._end_call(final=True)
            self.mode = "between"
        return out

    # The streaming scan of a call body (see the class docstring).  It starts on the usual shape only - the name first,
    # then , "args": and its opening brace; on anything else the body waits for its end and _call reads it whole.
    _HEAD = re.compile(r'\s*\{\s*"name"\s*:\s*"((?:[^"\\]|\\.)*)"')
    _ARGS_OPEN = re.compile(r'\s*,\s*"args"\s*:\s*\{')
    _STR = re.compile(r'"(?:[^"\\]|\\.)*"')
    _WS = " \t\r\n"

    def _stream(self) -> str:
        b, out = self.body, []
        dec = json.JSONDecoder()
        while True:
            if self.st == "head":
                m = self._HEAD.match(b)
                if m is None:
                    if len(b) > 256 or (b.lstrip() and not b.lstrip().startswith("{")):
                        self.st = "off"          # not the usual head: the whole body at its end
                    return ""
                a = self._ARGS_OPEN.match(b, m.end())
                if a is None:
                    if len(b) - m.end() > 32:    # (', "args": {' is far shorter: another shape)
                        self.st = "off"
                    return ""
                name = json.loads('"' + m.group(1) + '"') or self.name.strip()
                if not name:
                    self.st = "off"
                    return ""
                out.append(self._close() + CALL_START + name)
                self.streamed, self.sp, self.st = True, a.end(), "akey"
                self.streamed_calls += 1
            elif self.st == "akey":
                while self.sp < len(b) and (b[self.sp] in self._WS or b[self.sp] == ","):
                    self.sp += 1
                if self.sp >= len(b):
                    break
                if b[self.sp] == "}":
                    self.sp += 1
                    self.st = "after"
                    break
                k = self._STR.match(b, self.sp)
                if k is None:
                    if b[self.sp] != '"':
                        self.st = "broken"
                    break                        # (a key still arriving)
                try:
                    self.akey = json.loads(k.group())
                except ValueError:
                    self.st = "broken"
                    break
                self.sp, self.st = k.end(), "acolon"
            elif self.st == "acolon":
                while self.sp < len(b) and b[self.sp] in self._WS:
                    self.sp += 1
                if self.sp >= len(b):
                    break
                if b[self.sp] != ":":
                    self.st = "broken"
                    break
                self.sp, self.st = self.sp + 1, "aval"
            elif self.st == "aval":
                while self.sp < len(b) and b[self.sp] in self._WS:
                    self.sp += 1
                if self.sp >= len(b):
                    break
                head = ARG_KEY + self.akey + ARG_KEY_END + ARG_VAL
                if b[self.sp] == '"':            # a string: its JSON goes out as it is written
                    out.append(head + '"')
                    self.sp, self.st, self.esc = self.sp + 1, "astr", False
                    continue
                try:                             # anything else whole, once what ends a member follows it: "1500" may
                    v, e = dec.raw_decode(b, self.sp)   # still become 1500.5, "tr" true (a prefix decodes, or fails)
                except ValueError:
                    break
                j = e
                while j < len(b) and b[j] in self._WS:
                    j += 1
                if j >= len(b) or b[j] not in ",}":
                    break
                out.append(head + json.dumps(v, ensure_ascii=False).replace("<", "\\u003c") + ARG_VAL_END)
                self.sp, self.st = e, "akey"
            elif self.st == "astr":
                j, esc = self.sp, self.esc
                while j < len(b):
                    c = b[j]
                    if esc:
                        esc = False
                    elif c == "\\":
                        esc = True
                    elif c == '"':
                        break
                    j += 1
                # "<" only ever stands in a string: as \u003c it can never be read as the start of a tag
                out.append(b[self.sp:j].replace("<", "\\u003c"))
                self.esc = esc
                if j >= len(b):
                    self.sp = j
                    break
                out.append('"' + ARG_VAL_END)
                self.sp, self.st = j + 1, "akey"
            else:                                # after / off / broken: nothing more streams
                break
        return "".join(out)

    def _end_call(self, final: bool) -> str:
        """The call's segment is over (<|end_message|>, or the end of the answer when `final`)."""
        if not self.streamed:
            return self._call()                  # the whole body, as before: a call, or its text
        out = self._stream()
        if final:
            return out                           # (cut off inside: OutputParser.finish closes the announced call)
        if self.st == "astr":
            out += '"' + ARG_VAL_END             # (the message ended inside a string: it ends there)
        return out + CALL_END

    def _call(self) -> str:
        try:
            j = json.loads(self.body)
            name = (j.get("name") if isinstance(j, dict) else None) or self.name.strip()
            args = (j.get("args") if isinstance(j, dict) else None) or {}
            if not name or not isinstance(args, dict):
                raise ValueError(self.body)
        except ValueError:
            return self._close() + self.body   # (not a call the parser can read: its text, as the answer's)
        val = lambda v: json.dumps(v, ensure_ascii=False).replace("<", "\\u003c")   # ("<" occurs in strings only)
        return (self._close() + CALL_START + name +
                "".join(ARG_KEY + k + ARG_KEY_END + ARG_VAL + val(v) + ARG_VAL_END for k, v in args.items()) + CALL_END)


ERNIE_THINK, ERNIE_THINK_END = "<ernie:think>", "</ernie:think>"
ERNIE_CALL, ERNIE_CALL_END = "<ernie:tool_call>", "</ernie:tool_call>"


class ErnieRewriter:
    """ERNIE-5.5-Flash's output (baidu's encoding_ernie / decoding_ernie protocol) rewritten, as it streams, into what
    OutputParser reads (DeepSeek's path: GLM's tool-call form with JSON values).  `<ernie:think>` opens reasoning
    (THINK_AGAIN, as MinimaxRewriter's), `</ernie:think>` is </think>.  A tool block - `<ernie:tool_call>` around
    `<invoke name="N">` elements of `<parameter name="K">V</parameter>` - is held until it is whole, then each invoke
    becomes `<tool_call>N<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>`: the protocol writes a string
    parameter raw and any other value as JSON, so V is JSON-quoted where the tool's schema admits a string
    (may_be_string), else taken as the JSON it spells (a number, a boolean, an object) or quoted when it is none.  A tag
    split across deltas is held until it is whole."""

    MARKS = (ERNIE_THINK, ERNIE_THINK_END, ERNIE_CALL)
    INVOKE = re.compile(r'<invoke\s+name="([^"]+)">(.*?)</invoke>', re.S)
    PARAM = re.compile(r'<parameter\s+name="([^"]+)">(.*?)</parameter>', re.S)

    def __init__(self, tools: list[dict] | None = None):
        self.types = {}
        for t in tools or []:
            f = t.get("function", t)
            params = f.get("parameters") or {}
            props = params.get("properties") or {}
            defs = {**(params.get("definitions") or {}), **(params.get("$defs") or {})}
            self.types[f.get("name")] = {k: may_be_string(v, defs) for k, v in props.items()}
        self.buf = ""
        self.block = None   # a tool block's text while it is not whole

    def _value(self, name: str, key: str, raw: str) -> str:
        if self.types.get(name, {}).get(key, name not in self.types):
            return json.dumps(raw, ensure_ascii=False)
        try:
            return json.dumps(json.loads(raw), ensure_ascii=False)
        except ValueError:
            return json.dumps(raw, ensure_ascii=False)

    def _calls(self, body: str) -> str:
        out = []
        for m in self.INVOKE.finditer(body):
            name = m.group(1)
            args = "".join("<arg_key>%s</arg_key><arg_value>%s</arg_value>" % (k, self._value(name, k, v))
                           for k, v in self.PARAM.findall(m.group(2)))
            out.append("<tool_call>%s%s</tool_call>" % (name, args))
        return "".join(out)

    def feed(self, text: str) -> str:
        self.buf += text
        out = []
        while self.buf:
            if self.block is not None:   # inside a tool block: until its end
                j = self.buf.find(ERNIE_CALL_END)
                if j < 0:
                    self.block += self.buf
                    self.buf = ""
                    break
                self.block += self.buf[:j]
                self.buf = self.buf[j + len(ERNIE_CALL_END):]
                out.append(self._calls(self.block))
                self.block = None
                continue
            hits = [(i, m) for m in self.MARKS for i in [self.buf.find(m)] if i >= 0]
            if not hits:
                keep = max((n for m in self.MARKS for n in range(1, len(m)) if self.buf.endswith(m[:n])), default=0)
                out.append(self.buf[:len(self.buf) - keep])
                self.buf = self.buf[len(self.buf) - keep:]
                break
            i, m = min(hits)
            out.append(self.buf[:i])
            self.buf = self.buf[i + len(m):]
            if m == ERNIE_THINK:
                out.append(THINK_AGAIN)
            elif m == ERNIE_THINK_END:
                out.append(THINK_END)
            else:
                self.block = ""
        return "".join(out)

    def finish(self) -> str:
        out = self.buf
        self.buf = ""
        if self.block is not None:   # (a block the answer cut short: its whole invokes)
            out += self._calls(self.block)
            self.block = None
        return out


class OutputParser:
    """Incremental parser of the model's text. Feed deltas; get events. A tag split across deltas is held back
    until it is complete, so clients never see `<tool_` or `</thi`."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 dsml: bool = False, strict_tools: bool = False, single_tool: bool = False, minimax: bool = False,
                 token_only_end: bool = False, inkling: bool = False, ernie: bool = False,
                 inkling_note: bool = False, quoted_think_end: bool = False, reject_tool_protocol: bool = False,
                 call_marks: bool = False, glimmer: bool = False, mistral5: bool = False):
        self.state = "reasoning" if thinking else "content"
        # call_marks (Qwen4): a call opens and closes only at the marks the server writes for the model's call tokens
        # (CALL_MARK) - a <tool_call> written as text, prose about tool calling, stays text
        self.call_marks = call_marks
        self.call_start, self.call_end = (CALL_MARK, CALL_MARK_END) if call_marks else (CALL_START, CALL_END)
        # token_only_end: the vocabulary has the end of thinking as a token (DeepSeek's), so only that token closes the
        # reasoning - the text "</think>" in it does not (a model that quotes the tag while it talks about it, as in
        # the server's own code, would have its reasoning cut there and spill into the answer).  The server closes it
        # through close_reasoning(), at the token.  Every engine whose model has such a token gets it (P124q: GLM's,
        # MiniMax's </mm:think>, Hy4's suffixed tag and QFN's are single tokens too); a vocabulary with none - Inkling
        # 2, whose reasoning ends at segment marks - keeps the text search.
        self.token_only_end = token_only_end
        self.reject_tool_protocol = reject_tool_protocol
        self.quoted_think_end = quoted_think_end   # (#1407: a template whose thinking ends as text keeps a quoted tag)
        self._think_tail = ""
        self.late_close = False   # (#1286) armed by the server when it closed the thinking at its budget
        # DeepSeek-V4.1's tool calls, read as GLM's (DsmlRewriter); MiniMax-M3.1's the same way (MinimaxRewriter):
        # both send JSON values, so the parser takes them without the tools' schemas
        self.dsml = DsmlRewriter() if dsml else MinimaxRewriter(tools) if minimax else \
            InklingRewriter(thinking, note=inkling_note) if inkling else ErnieRewriter(tools) if ernie else \
            glimmer_encoding.AtemRewriter(tools) if glimmer else mistral5_encoding.Mistral5Rewriter(tools) if mistral5 \
                else None
        # (Inkling 2: its typed segments, InklingRewriter - with its note segment when the template has one;
        #  ERNIE-5.5: its think tags and invoke blocks, ErnieRewriter;
        #  Muse Glimmer: its ATEM turns and <atem:function_calls> blocks, AtemRewriter;
        #  NemoChonk: its [THINK] reasoning and [TOOL_CALLS]name[ARGS]{json} calls, Mistral5Rewriter)
        self.buf = ""
        self._call_resume = 0        # where the CALL_END search in call state resumes (see _feed)
        self.lead = False
        self.schemas = {} if dsml or minimax or inkling or ernie or glimmer or mistral5 \
            else {t.get("name"): t for t in tools or []}
        # stream_tools: a tool call is also reported while it is being written - "tool_start" (its name and id) as
        # soon as the name is known, then "tool_args" pieces of its JSON arguments (string parameters character by
        # character; other types whole, once complete) - before the final "tool_call".  Without it, a client sees
        # nothing until the call is complete, which for a large file write can be many minutes.
        self.stream_tools = stream_tools
        self.strict_tools, self.single_tool, self.finished = strict_tools, single_tool, False
        # the answer text that has gone out, followed to tell a call from a quoted one (Strata #1058): the open code
        # fence, the current line, and the backticks of the current paragraph
        self.fence, self.line, self.ticks = "", "", 0
        self.malformed: list[str] = []   # the bodies of calls that did not parse (#613), for the server's log
        self.notes: list[str] = []       # #6315 (Strata #4427's line): what the argument repair read of the calls
        #                               that parsed, for the server's log
        # a call written as markup the parser cannot read (Qwen4's <function> without the '=', PolyStrata PR 598):
        # held here instead of going out as content, so a real call that follows in the same reply drops it rather
        # than the client rendering the dead XML beside a call it already made.  Released as content when the reply
        # goes on past it or ends without a call.
        self._held_markup = ""
        self._reset_scan()

    def _track(self, text: str) -> str:
        """Follow answer text that goes out (see fence above).  Returns the text."""
        parts = text.split("\n")
        for k, part in enumerate(parts):
            if k < len(parts) - 1:
                line, self.line = self.line + part, ""
                s = line.lstrip()
                if self.fence:
                    if s.startswith(self.fence * 3):
                        self.fence = ""
                elif s[:3] in ("```", "~~~") and (s[0] * 3) not in s[3:]:
                    self.fence = s[0]
                elif not s:
                    self.ticks = 0
                else:
                    self.ticks += line.count("`")
            else:
                self.line += part
        return text

    def _in_code(self) -> bool:
        """The answer so far leaves the next character inside a code fence or inline code."""
        return bool(self.fence) or (self.ticks + self.line.count("`")) % 2 == 1

    def in_code_after(self, text: str) -> bool:
        """Would `text` - the text held back from the stop-marker scan, which has not been fed yet - leave the next
        character inside code?  The scan runs before feed(), so _in_code() alone is the state before this piece.  Tracks
        it on a copy of the state and restores (the answer's own tracking sees the text only in feed)."""
        snap = (self.fence, self.line, self.ticks)
        try:
            self._track(text)
            return self._in_code()
        finally:
            self.fence, self.line, self.ticks = snap

    @property
    def holding(self) -> bool:
        """Inkling 2, thinking off: the answer's first text segment is held while it may be the model's note of its
        reasoning (InklingRewriter's `note`)."""
        return isinstance(self.dsml, InklingRewriter) and self.dsml.note is not None

    @property
    def noted(self) -> bool:
        """... and a held segment went out as the reasoning (another model message followed it)."""
        return isinstance(self.dsml, InklingRewriter) and self.dsml.noted

    def _flush_held_markup(self, out: list) -> None:
        """A held dead-markup block (PolyStrata PR 598) goes out as the answer's text when the reply goes on past it
        or ends without a real call replacing it; a real call drops it instead - when it is announced (_start_call)
        or parses (see _feed)."""
        if self._held_markup:
            out.append(Event("content", self._track(self._held_markup)))
            self._held_markup = ""

    def _release_raw(self) -> list[Event]:
        """A held segment (holding) goes out now, as the answer's text - where the server ends or judges the answer
        before finish() (the loop guard's stop, an engine error).  [] when nothing is held."""
        if self.finished:
            return []
        out: list[Event] = []
        self._flush_held_markup(out)          # (PolyStrata PR 598: a held dead-markup block goes out too)
        if self.holding:
            out += self._feed(self.dsml.release())
        return out

    @property
    def call_opened(self) -> bool:
        """A tool call is being read (its body): inside one, even quoted markers are the call's text."""
        return self.state == "call"

    def _reset_scan(self):
        self.sp = 0                  # how much of self.buf (the call body) the scanner has consumed
        self.ss = "name"             # name -> between -> str|raw -> ... -> done
        self.scall = None            # the ToolCall being streamed (its id is reused by the final event)
        self.sfirst = True
        self.sval_started = False
        self.sdeclared = {}
        self.sunknown = None
        self.sjval = None            # pieces of an undeclared jstr value, held with its prefix (see _jval)
        self.glm = False             # the call is in GLM's form (NAME<arg_key>..), not Qwen's (<function=NAME>..)
        self.sschema = None          # #6315: the tool dict of the call being streamed (the repair reads its schema)
        self.sprops, self.srequired = {}, []
        self.sset = set()            # #6315: the parameter names this call has written (the borrowed repair's keep)
        self.sheld_name = None       # #6315: a parameter whose streamed name waits for its value: (kind, written, declared)
        self.sraw_pname = None       # #6315: the parameter name of the value being streamed raw (the flattening reads it)
        self.vend = "</parameter>"   # what ends the value being streamed

    def _start_call(self, name: str, out: list, args) -> None:
        # PolyStrata PR 598: a call has come out - a held dead-markup block is the same call written as markup the
        # parser could not read, so it is dropped rather than released into content beside this call
        self._held_markup = ""
        self.scall = ToolCall(name=name, arguments={})
        if self.dsml is not None and "::" in name:
            self.scall.namespace = name.split("::", 1)[0]
        parameters = (self.schemas.get(name) or {}).get("parameters") or {}
        props = parameters.get("properties") or {}
        self.sdeclared = {k: (v or {}).get("type") for k, v in props.items()}
        self.sschema = self.schemas.get(name)   # #6315: the repair's schema - the tool dict as the request declared it
        self.sprops, self.srequired = _tool_params(self.sschema)
        self.sset, self.sheld_name, self.sraw_pname = set(), None, None
        self.scheck_unknown = (self.reject_tool_protocol and bool(props)
                               and parameters.get("additionalProperties", False) is False
                               and not parameters.get("patternProperties"))
        out.append(Event("tool_start", call=self.scall))
        args("{")

    def _raw_prefix(self, value) -> str:
        if self.sunknown is None:
            return ""
        name, prefix = self.sunknown
        self.sunknown = None
        if isinstance(value, str) and _TOOL_PROTOCOL_MARKUP.search(value):
            raise ValueError("Generated tool call does not match the expected arguments: "
                             f"undeclared field {name[:80]!r} contains serialized tool markup")
        return prefix

    def _jval(self, tail: str) -> str:
        """The held pieces of an undeclared field whose value streams as a quoted string (the jstr arm):
        nothing of it may go out before _raw_prefix has checked the whole value and released the "name":
        it held - `tail` completes the JSON text for the decode when the call ended inside the string."""
        pieces = self.sjval or ""
        self.sjval = None
        whole = pieces + tail
        try:
            v = json.loads(whole)
        except ValueError:
            v = whole
        return self._raw_prefix(v) + pieces

    def _repair_hold(self, pname):
        """#6315: whether a streamed parameter's name waits for its value - one the schema reads differently (a
        borrowed name, written without the declared plural's `s`, emitted as the declared parameter when its value
        arrives; an undeclared `arguments`, the envelope a repair can unwrap) - or None when the name streams as
        written.  A tool whose schema the request did not declare never holds: the repair is a no-op without one."""
        if not self.sprops or pname in self.sprops:
            return None
        borrowed = borrowed_parameter(pname, self.sprops, self.srequired)
        if borrowed is not None:
            self.sheld_name = ("borrowed", pname, borrowed)
        elif pname == "arguments":
            self.sheld_name = ("envelope", pname, None)
        else:
            return None
        return self.sheld_name

    def _repaired_args(self, v):
        """#6315: the streamed JSON of a held parameter now that its value has arrived (`v` as the scanner parsed it,
        or as written when the call ended inside the value): repair_arguments over the one parameter - the borrowed
        name's declared one, the envelope's unwrapped - emitted as the call's parameters, so the streamed call is the
        call the final event carries.  The name(s) written join the call's set; a name the schema does not settle
        streams as written."""
        kind, pname, declared = self.sheld_name
        self.sheld_name = None
        if kind == "borrowed" and declared in self.sset:
            # the call wrote the declared parameter too: the repair keeps that write (repair_arguments' own rule),
            # so the borrowed one goes out as nothing here
            self.sset.add(pname)
            return ""
        if kind == "envelope" and self.scheck_unknown and pname not in self.sdeclared \
                and isinstance(v, str) and _TOOL_PROTOCOL_MARKUP.search(v):
            raise ValueError("Generated tool call does not match the expected arguments: "
                             f"undeclared field {pname[:80]!r} contains serialized tool markup")
        written = {pname: v}
        fixed = repair_arguments(written, self.sschema)
        pieces = []
        for k, val in fixed.items():
            lead = ("" if self.sfirst else ",") if not pieces else ","
            pieces.append(lead + json.dumps(k) + ":" + json.dumps(val, ensure_ascii=False))
            self.sset.add(k)
        self.sfirst = False
        return "".join(pieces)

    def _scan(self) -> list[Event]:
        """Advance the streaming view of the call body in self.buf (see stream_tools)."""
        out = []

        def args(s):
            if s:
                out.append(Event("tool_args", s, call=self.scall))
        while True:
            rest = self.buf[self.sp:]
            if self.ss == "name":
                lead = rest.lstrip()
                if not lead or FUNC_START.startswith(lead):
                    return out          # which form it is: not known yet
                if lead.startswith(FUNC_START):
                    a = rest.find(FUNC_START)
                    b = rest.find(">", a + len(FUNC_START))
                    if b < 0:
                        return out
                    self._start_call(rest[a + len(FUNC_START):b], out, args)
                    self.sp += b + 1
                    self.ss = "between"
                else:
                    # GLM: the name runs to the first tag (or the line's end); until one has arrived it may go on
                    b = min((i for i in (rest.find("<"), rest.find("\n", len(rest) - len(lead))) if i >= 0),
                            default=-1)
                    if b < 0 or not rest[:b].strip():
                        return out      # (no name before a tag: malformed - the whole call's parse says so)
                    self._start_call(rest[:b].strip(), out, args)
                    self.sp += b
                    self.glm, self.vend, self.ss = True, ARG_VAL_END, "between"
            elif self.ss == "between" and self.glm:
                stripped = rest.lstrip()
                if not stripped.startswith(ARG_KEY):
                    return out          # the next pair still arriving (or the call's end: the caller closes it)
                k1 = stripped.find(ARG_KEY_END)
                if k1 < 0:
                    return out
                after = stripped[k1 + len(ARG_KEY_END):]
                v0 = len(after) - len(after.lstrip())
                if not after[v0:].startswith(ARG_VAL):
                    return out
                pname = stripped[len(ARG_KEY):k1].strip()
                self.sp += (len(rest) - len(stripped)) + k1 + len(ARG_KEY_END) + v0 + len(ARG_VAL)
                if self._repair_hold(pname) is None:   # #6315: a name the repair rewrites waits for its value
                    prefix = ("" if self.sfirst else ",") + json.dumps(pname) + ":"
                    if self.scheck_unknown and pname not in self.sdeclared:
                        # Wait for the value before sending an undeclared field to the client.
                        self.sunknown = (pname, prefix)
                    else:
                        args(prefix)
                    self.sfirst = False
                self.sset.add(pname)
                if self.sdeclared.get(pname) == "string":
                    args('"')
                    self.ss, self.sval_started = "str", True     # GLM's values are written as they are
                elif self.dsml is not None:   # DeepSeek's: a string="true" value arrives JSON-quoted, piece by piece
                    self.ss, self.sval_started = "jstr", False
                else:
                    self.sraw_pname = pname            # (#6315: the flattening reads the value's parameter)
                    self.ss = "raw"
            elif self.ss == "between":
                stripped = rest.lstrip()
                self.sp += len(rest) - len(stripped)
                if stripped.startswith("<parameter="):
                    b = stripped.find(">")
                    if b < 0:
                        return out
                    pname = stripped[11:b]
                    self.sp += b + 1
                    if self._repair_hold(pname) is None:   # #6315: a name the repair rewrites waits for its value
                        args(("" if self.sfirst else ",") + json.dumps(pname) + ":")
                        self.sfirst = False
                    self.sset.add(pname)
                    if self.sdeclared.get(pname) == "string":
                        args('"')
                        self.ss, self.sval_started = "str", False
                    else:
                        self.sraw_pname = pname            # (#6315: the flattening reads the value's parameter)
                        self.ss = "raw"
                elif stripped.startswith("</function>"):
                    args("}")
                    self.sp += len("</function>")
                    self.ss = "done"
                else:
                    return out          # a tag still arriving (or trailing text): wait
            elif self.ss == "str":
                if not self.sval_started:
                    if not rest:
                        return out
                    if rest[0] == "\n":          # the value's leading newline is not part of it
                        self.sp += 1
                        rest = rest[1:]
                    self.sval_started = True
                end = rest.find(self.vend)
                if end >= 0:
                    value = rest[:end]
                    if value.endswith("\n") and not self.glm:
                        value = value[:-1]
                    args(json.dumps(value)[1:-1] + '"')
                    self.sp += end + len(self.vend)
                    self.ss = "between"
                    continue
                safe = len(rest) - self._hold(rest, (self.vend,))
                if safe > 0 and rest[safe - 1] == "\n" and not self.glm:   # may be the newline before </parameter>
                    safe -= 1
                if safe > 0:
                    args(json.dumps(rest[:safe])[1:-1])
                    self.sp += safe
                return out
            elif self.ss == "jstr":
                # DsmlRewriter's value: JSON string content between quotes as it is written (its closing quote comes
                # with the end tag), or a string="false" value whole.  A value that is not complete yet is a string's:
                # its pieces go out as they are (issue #403); one that arrives complete takes the raw path.
                # An undeclared field holds its pieces with its prefix (see _jval): #403 streams values the client
                # is entitled to, not the markup a held field must be checked for first.
                end = rest.find(self.vend)
                if end >= 0 and self.sval_started:
                    if self.sunknown is not None:
                        self.sjval = (self.sjval or "") + rest[:end]
                        args(self._jval(""))         # (check + prefix + the pieces, in order)
                    else:
                        args(rest[:end])             # (its last piece and the closing quote)
                    self.sp += end + len(self.vend)
                    self.ss = "between"
                    continue
                if end >= 0:
                    self.ss = "raw"
                    continue
                if not rest or (not self.sval_started and rest[0] != '"'):
                    return out                       # (a string="false" value: complete at its end tag)
                if self.sunknown is not None:
                    self.sjval = (self.sjval or "") + rest
                else:
                    args(rest)
                self.sp += len(rest)
                self.sval_started = True
                return out
            elif self.ss == "raw":
                end = rest.find(self.vend)
                if end < 0:
                    return out
                value = rest[:end]
                if not self.glm:
                    if value.startswith("\n"):
                        value = value[1:]
                    if value.endswith("\n"):
                        value = value[:-1]
                try:
                    v = json.loads(value)
                except ValueError:
                    v = value
                if self.sheld_name is not None:
                    args(self._repaired_args(v))       # #6315: the name(s) and value the schema settles
                elif isinstance(v, list) and v and any(not isinstance(x, str) for x in v) \
                        and is_string_array(self.sprops.get(self.sraw_pname)):
                    flat = string_items(v, self.sraw_pname)   # #6315: an array of objects read as its strings
                    args(self._raw_prefix(v) + json.dumps(flat if flat is not None else v, ensure_ascii=False))
                else:
                    args(self._raw_prefix(v) + json.dumps(v, ensure_ascii=False))
                self.sp += end + len(self.vend)
                self.ss = "between"
            else:
                return out

    def _close_scan(self) -> list[Event]:
        """A streamed call that ended without a clean </function>: close its JSON so clients can still parse it."""
        out = []
        if self.scall is None or self.ss == "done":
            return out
        tail = ""
        if self.ss == "str":
            tail += '"'
        elif self.ss == "jstr" and self.sval_started:
            tail += (self._jval('"') if self.sunknown is not None else "") + '"'
        elif self.ss in ("raw", "jstr"):
            value = self.buf[self.sp:].strip("\n")
            if self.sheld_name is not None:
                tail += self._repaired_args(value)   # #6315: the held name + the value's text, as the repair reads it
            else:
                tail += self._raw_prefix(value) + json.dumps(value)
        tail += "}"
        out.append(Event("tool_args", tail, call=self.scall))
        self.ss = "done"
        return out

    def _hold(self, text: str, tags: tuple[str, ...]) -> int:
        """Length of the longest suffix of `text` that is a proper prefix of one of `tags`."""
        best = 0
        for tag in tags:
            for n in range(1, len(tag)):
                if text.endswith(tag[:n]):
                    best = max(best, n)
        return best

    def _close_reasoning_raw(self) -> list[Event]:
        """The model's end-of-thinking token arrived: the reasoning ends there (token_only_end parsers; a text template
        closes its own through the text).  Returns the events this close makes, if any."""
        if self.state != "reasoning" or self.finished:
            return []
        out = [Event("reasoning", self.buf)] if self.buf else []
        self.buf = ""
        self.state, self.lead = "content", True
        self.fence, self.line, self.ticks = "", "", 0
        return out

    def _feed_raw(self, delta: str) -> list[Event]:
        if self.finished:
            return []
        if self.dsml is not None:
            delta = self.dsml.feed(delta)
        return self._feed(delta)

    def _reasoning(self, text: str) -> Event:
        self._think_tail = (self._think_tail + text[-2:])[-2:]
        return Event("reasoning", text)

    def _feed(self, delta: str, *, final: bool = False) -> list[Event]:
        if self.finished:
            return []
        self.buf += delta
        out: list[Event] = []
        while True:
            if self.state != "content" and THINK_AGAIN in self.buf:
                self.buf = self.buf.replace(THINK_AGAIN, "")    # (already reasoning; in a call: not an opening)
            if self.state == "reasoning":
                if self.token_only_end:
                    # (#8073: Qwen4 sometimes ends its thinking by writing the end marker as ordinary text and
                    #  putting the call on the same line, inside the thinking.  The token rule alone would keep
                    #  that call as reasoning - the turn ends with no call and the agent's edit is silently lost.
                    #  A written marker keys a hold-back (only where calls are read by marks - call_marks: the
                    #  mark is the model's own token, never text it can quote): the marker and what follows it
                    #  are held until the next piece decides.  A call mark directly after the marker (only
                    #  whitespace between) closes the reasoning and reads the call; any other text releases the
                    #  held piece as reasoning - the marker was a quote or a draft, and a call after prose
                    #  between it and the call stays text.)
                    if not self.call_marks:
                        if self.buf:
                            out.append(Event("reasoning", self.buf))
                            self.buf = ""
                        return out
                    i = self.buf.find(THINK_END)
                    if i < 0:
                        keep = self._hold(self.buf, (THINK_END,))
                        if len(self.buf) > keep:
                            out.append(Event("reasoning", self.buf[:len(self.buf) - keep]))
                            self.buf = self.buf[len(self.buf) - keep:]
                        return out
                    if i:
                        out.append(Event("reasoning", self.buf[:i]))
                        self.buf = self.buf[i:]
                    after = self.buf[len(THINK_END):]
                    tail = after.lstrip()
                    if tail.startswith(self.call_start):
                        # (the marker sits directly before a call mark: the reasoning ends here, the call is read)
                        self.buf = after
                        self.state, self.lead = "content", True
                        self.fence, self.line, self.ticks = "", "", 0
                        continue
                    if not tail and not final:
                        return out          # (nothing but whitespace after the marker so far: hold it back)
                    out.append(Event("reasoning", THINK_END))
                    self.buf = after
                    continue
                i = self.buf.find(THINK_END)
                if i < 0:
                    keep = self._hold(self.buf, (THINK_END,))
                    if len(self.buf) > keep:
                        out.append(self._reasoning(self.buf[:len(self.buf) - keep]))
                        self.buf = self.buf[len(self.buf) - keep:]
                    return out
                if i:
                    out.append(self._reasoning(self.buf[:i]))
                    self.buf = self.buf[i:]
                after = self.buf[len(THINK_END):]
                if self.quoted_think_end:
                    # GLM can use the same token for a literal and for the protocol boundary.
                    before, quote = self._think_tail[-2:-1], self._think_tail[-1:]
                    if quote in ("`", '"', "'") and (not before or before.isspace() or before in "([{<=:,;"):
                        if not after and not final:
                            return out
                        if after.startswith(quote):
                            out.append(self._reasoning(THINK_END))
                            self.buf = after
                            continue
                self.buf = after
                self.state, self.lead = "content", True
                self.fence, self.line, self.ticks = "", "", 0
            elif self.state == "content":
                if self.lead and self.dsml is None:              # legacy GLM/Qwen newline policy
                    stripped = self.buf.lstrip("\n")
                    if not stripped:
                        self.buf = ""
                        return out
                    self.buf, self.lead = stripped, False
                # PolyStrata PR 598: a held dead-markup block goes out as the answer's text when the reply goes on
                # past it; a call opening here keeps it held - the mark itself, a call mark still arriving (the buf
                # a prefix of it, leading whitespace dropped as the call-opening check below drops it), or the mark
                # with the call's body already after it.  A real call drops the block (_start_call, the parse);
                # a malformed one joins it (see the MalformedToolCall arm).
                if self._held_markup:
                    probe = self.buf.lstrip()
                    if not (probe.startswith(self.call_start) or self.call_start.startswith(probe)):
                        self._flush_held_markup(out)
                m = self.buf.find(THINK_AGAIN)
                if m >= 0 and self.call_start not in self.buf[:m]:
                    # MiniMax thinks again after an answer part: what follows is reasoning until its next </think>
                    text = self.buf[:m].rstrip("\n")
                    if text:
                        out.append(Event("content", self._track(text)))
                    self.buf, self.state = self.buf[m + len(THINK_AGAIN):], "reasoning"
                    continue
                if self.late_close:
                    # #1286: the thinking was closed at its budget mid-work; GLM goes on with the working in the
                    # answer and closes it with a </think> of its own.  That tag (outside a code span, before any
                    # call) ends the late thinking: it is dropped, and a "late_close" event tells the server that the
                    # answer's text so far was thinking (a whole reply moves it there; a stream already sent it)
                    k = self.buf.find(THINK_END)
                    c = self.buf.find(self.call_start)
                    if k >= 0 and (c < 0 or k < c):
                        snap = (self.fence, self.line, self.ticks)
                        self._track(self.buf[:k])
                        in_code = self._in_code()
                        self.fence, self.line, self.ticks = snap
                        if not in_code:
                            if self.buf[:k]:
                                out.append(Event("content", self._track(self.buf[:k])))
                            out.append(Event("late_close"))
                            self.buf, self.late_close = self.buf[k + len(THINK_END):], False
                            self.fence, self.line, self.ticks, self.lead = "", "", 0, True
                            continue
                        out.append(Event("content", self._track(self.buf[:k + len(THINK_END)])))
                        self.buf = self.buf[k + len(THINK_END):]
                        continue
                i = self.buf.find(self.call_start)
                if i < 0:
                    # Hold a partial tag AND the newlines before it: if a tool call follows, they are dropped,
                    # so emitting them early would make streamed and whole outputs differ.
                    j = len(self.buf) - self._hold(self.buf, (self.call_start, THINK_END) if self.late_close
                                                   else (self.call_start,))
                    while j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    if self._held_markup:
                        # PolyStrata PR 598: a dead-markup block is held; what the buf holds now is its whitespace
                        # or a call mark still arriving (the flush above keeps those held) - it waits with the
                        # block: the next piece decides, a call resolving the block, text releasing it first
                        j = 0
                    if j > 0:
                        out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                    return out
                # Strata #1058: a <tool_call> inside a code fence or inline code of the answer is a quoted example -
                # text, never a call (an example `rm -rf` must not run).  The text before it decides, so streamed and
                # whole outputs agree; one at the top level, mid-sentence too, is a call as before.
                snap = (self.fence, self.line, self.ticks)
                self._track(self.buf[:i])
                in_code = self._in_code() and not self.call_marks   # (a mark is always the model's own token)
                self.fence, self.line, self.ticks = snap
                if in_code:
                    out.append(Event("content", self._track(self.buf[:i + len(self.call_start)])))
                    self.buf = self.buf[i + len(self.call_start):]
                    continue
                if self.dsml is not None:
                    prefix = self.buf[:i]
                    if prefix.endswith("\n\n"):
                        prefix = prefix[:-2]
                    if prefix:
                        out.append(Event("content", self._track(prefix)))
                elif i and self.buf[:i].strip():
                    out.append(Event("content", self._track(self.buf[:i].rstrip("\n"))))
                self.buf = self.buf[i + len(self.call_start):]
                self.state = "call"
                self._call_resume = 0
                self.late_close = False   # (#1286: a call came first - a later </think> is not the thinking's)
            else:
                # the body accumulates in buf until the call closes, so searching from 0 every
                # delta is O(body) per token.  In call state buf only grows, and a failed search over
                # L chars rules out every start position up to L - len(self.call_end): resume there.
                i = self.buf.find(self.call_end, self._call_resume)
                if i < 0:
                    self._call_resume = max(0, len(self.buf) - len(self.call_end) + 1)
                complete = True
                if self.stream_tools:
                    if i >= 0:
                        whole, self.buf = self.buf, self.buf[:i]     # scan only the body
                        out += self._scan()
                        if self.strict_tools and self.scall is not None:
                            if self.glm:
                                complete = self.ss == "between" and not self.buf[self.sp:].strip()
                            else:
                                complete = self.ss == "done" and not self.buf[self.sp:].strip()
                        if complete or not self.strict_tools:
                            out += self._close_scan()
                        self.buf = whole
                    else:
                        out += self._scan()
                if i < 0:
                    return out
                body = self.buf[:i]
                self.buf = self.buf[i + len(self.call_end):]
                try:
                    call = parse_tool_call(body, self.schemas.get(call_name(body)), self.notes)
                except MalformedToolCall as e:
                    # a call that does not parse never fails the whole answer (#613: 24K tokens lost to one): one
                    # already announced goes out as written so far, marked incomplete (as one the output ended
                    # inside); one that never got that far is held, not sent as content (PolyStrata PR 598): Qwen4
                    # writes the same call twice on some turns - once as markup the parser cannot read (<function>
                    # without the '='), once as the real call - and releasing the dead block into content would make
                    # the client render the XML beside a call it already made.  A real call drops it (announced:
                    # _start_call; parsed: below); blocks that follow one another join the held one, and the reply
                    # going on past them or ending without a call releases them (see _flush_held_markup).
                    # `malformed` keeps the body for the server's log
                    self.malformed.append(e.body)
                    if self.scall is not None:
                        rest, self.buf = self.buf, body          # (_close_scan reads the body's unscanned rest)
                        out += self._close_scan()
                        self.buf = rest
                        out.append(Event("tool_call", call=self.scall, complete=False))
                    else:
                        self._held_markup += self.call_start + body + self.call_end
                    self._reset_scan()
                    self.state, self.lead = "content", True
                    continue
                if self.dsml is not None and "::" in call.name:
                    call.namespace = call.name.split("::", 1)[0]
                if self.scall is not None:
                    call.id = self.scall.id
                # PolyStrata PR 598: a real call has come out - a held dead-markup block is the same call written
                # as markup the parser could not read, so it is dropped rather than released into content (the
                # client would render the XML beside a call it already made).
                self._held_markup = ""
                out.append(Event("tool_call", call=call, complete=complete))
                self._reset_scan()
                self.state, self.lead = "content", True
                if self.single_tool and complete:
                    self.buf, self.finished = "", True
                    return out

    def _finish_raw(self) -> list[Event]:
        """End of generation: flush whatever is held (an unterminated tool call is returned as content)."""
        if self.finished:
            return []
        out: list[Event] = []
        self._flush_held_markup(out)          # PolyStrata PR 598: a held dead-markup block ends as the answer's text
        out += self._feed(self.dsml.finish()) if self.dsml is not None else []
        if self.state == "reasoning" and self.quoted_think_end and self.buf:
            out += self._feed("", final=True)
        if self.finished:
            return out
        if self.state == "call" and self.stream_tools and self.scall is not None:
            out += self._scan()                 # the output ended inside a call that was already announced
            if not self.strict_tools:
                out += self._close_scan()
            # (the model never closed this call's syntax - the output ended inside it: not a complete call, in any
            #  mode.  The MCP tool loop reads this to refuse a call the output limit cut off.)
            out.append(Event("tool_call", call=self.scall, complete=False))
            self.buf = ""
            self._reset_scan()
            return out
        if self.buf:
            if self.strict_tools and self.state == "call":
                out.append(Event("tool_incomplete", complete=False))
                self.buf = ""
                return out
            kind = {"reasoning": "reasoning", "content": "content"}.get(self.state, "content")
            text = self.buf if self.state != "call" else self.call_start + self.buf
            out.append(Event(kind, text))
            self.buf = ""
        return out

    def _shown(self, events: list[Event]) -> list[Event]:
        """call_marks: a mark left in the reasoning or the answer (a call token while thinking, a call that did not
        parse) goes out as the tag's text."""
        if self.call_marks:
            for ev in events:
                if ev.kind in ("content", "reasoning") and ev.text:
                    ev.text = unmark(ev.text)
        return events

    def feed(self, delta: str) -> list[Event]:
        return self._shown(self._feed_raw(delta))

    def finish(self) -> list[Event]:
        """End of generation: flush whatever is held (an unterminated tool call is returned as content)."""
        return self._shown(self._finish_raw())

    def release(self) -> list[Event]:
        """A held segment goes out now, as the answer's text ([] when nothing is held)."""
        return self._shown(self._release_raw())

    def close_reasoning(self) -> list[Event]:
        """The model's end-of-thinking token arrived: the reasoning ends there."""
        return self._shown(self._close_reasoning_raw())

