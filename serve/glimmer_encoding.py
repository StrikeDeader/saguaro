"""serve/glimmer_encoding.py - Muse Glimmer 1.5 30B's ATEM chat format: the prompt renderer, the streaming
answer parser, and the family's own numbers (PLAN-gl1-4-server-family, GL1.4).

The prompt: Meta's chat_template.jinja (meta-models/Muse-Glimmer-1.5-30B rev 4bc2b4050e6e, pinned byte for byte
at tools/glimmer/chat_template.jinja; Apache-2.0, the model's own file) rendered in Python, so the server can
check it against the jinja and the engine can read it without Jinja.  A turn is
`<|start|>role[ to=recipient]<|message|>...<|eom|>|<|eot|>`; the assistant writes to `self` (reasoning),
`commentary`, `user` or a tool name; tool calls are `<atem:function_calls><atem:invoke name=..><atem:parameter
..>` blocks; tools may be deferred (name only + `tool_search`) in namespaces.  `render` below reproduces the
pinned jinja exactly - serve/test_glimmer_encoding.py checks that at every effort level.  The jinja's
`bos_token` is undefined in the server's Jinja environment (it renders as nothing), and the port agrees: no
BOS in the text - the engine adds the vocabulary's BOS (200000) itself.

The answer: `AtemRewriter` reads the model's ATEM stream as it arrives - the `to=self` channel is the
reasoning, `to=commentary` / `to=user` the answer's text, a tool recipient's `<atem:function_calls>` block a
GLM-form call for OutputParser - however the stream is cut, and the reasoning never reaches the content.

The numbers: the GGUF's stops (EOS 200001, `<|eot|>` 200008 - `<|eom|>` 200007 ends a message inside a turn,
never the turn), the generation_config.json sampling (temperature 1.0, top_p 0.95, top_k 64), the reasoning
efforts (Q13: the default xhigh, "thinking off" is low - llama.cpp #35191 - medium as given, answer_reserve
32K) and the tokenizer's pre-tokenizer name (`inkling2`, through tools/strata_tokenizer.py's GGUF path).

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

import html
import json
import re

# ---------------------------------------------------------------- the vocabulary's marks (the GGUF's ids)
BOS_ID, EOS_ID = 200000, 200001          # <|begin_of_text|>, <|end_of_text|>
EOM_ID, EOT_ID = 200007, 200008          # <|eom|>, <|eot|>
START_ID, MESSAGE_ID = 200022, 200023    # <|start|>, <|message|>
IMAGE_ID, VIDEO_ID, MASK_ID = 200092, 200091, 201818

START, MESSAGE, EOM, EOT = "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"
IMAGE_MARK, VIDEO_MARK = "<|patch|>", "<|video|>"   # the template's media placeholders (the vision path swaps them)

# The ids that end generation: the EOS and the end of turn (PLAN-gl1-4: "stops 200001 / 200008").  Their texts
# for the server's stop_ids; <|eom|> is not among them - it ends a message inside a turn, not the turn.
STOP_IDS = (EOS_ID, EOT_ID)
STOP_TOKENS = ("<|end_of_text|>", "<|eot|>")

# ---------------------------------------------------------------- the reasoning efforts (Q13)
EFFORT = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}   # the template's reasoning_effort_map
DEFAULT_EFFORT = "xhigh"
OFF_EFFORT = "low"            # "thinking off" = low (llama.cpp #35191); there is no "off" (Q13)
ANSWER_RESERVE = 32768        # Q13's answer_reserve: the tokens a reasoning run leaves for the answer

# generation_config.json (meta-models/Muse-Glimmer-1.5-30B rev 4bc2b4050e6e)
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}

CUTOFF_DATE = "2026-02-28"
DEFAULT_RENDER_MODE = "tool_name_and_description"
TOOL_SEARCH = "tool_search"   # the tool that loads a deferred tool's full schema
PRE_TOKENIZER = "inkling2"    # the GGUF's tokenizer.ggml.pre (tools/strata_tokenizer.py knows it)

CHANNEL_SELF, CHANNEL_COMMENTARY, CHANNEL_USER = "self", "commentary", "user"

# ---------------------------------------------------------------- the answer's markup (what OutputParser reads)
THINK_END = "</think>"
THINK_AGAIN = "\x00think\x00"
CALL_START, CALL_END = "<tool_call>", "</tool_call>"
ARG_KEY, ARG_KEY_END = "<arg_key>", "</arg_key>"
ARG_VAL, ARG_VAL_END = "<arg_value>", "</arg_value>"

CALLS_OPEN, CALLS_CLOSE = "<atem:function_calls>", "</atem:function_calls>"
INVOKE_OPEN, INVOKE_CLOSE = "<atem:invoke", "</atem:invoke>"
PARAM_OPEN, PARAM_CLOSE = "<atem:parameter", "</atem:parameter>"

# The marks the scanner holds while they may still be arriving whole
_MARKS = (START, MESSAGE, EOM, EOT, CALLS_OPEN, CALLS_CLOSE, INVOKE_OPEN, INVOKE_CLOSE, PARAM_OPEN, PARAM_CLOSE)
_CLOSER = PARAM_CLOSE
_INVOKE_NAME = re.compile(r'name="([^"]*)"')


class GlimmerTemplateError(ValueError):
    """The template's own refusals, in its own words (Meta's jinja raises through raise_exception)."""


def _tojson(value) -> str:
    """The server Jinja environment's tojson (serve/frontend.py's override), so the port and the jinja agree."""
    return json.dumps(value, ensure_ascii=False)


def _esc(value) -> str:
    return (str(value).replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>"))


def _esc_header(value) -> str:
    return _esc(value).replace("\r", " ").replace("\n", " ")


def _esc_attr(value) -> str:
    out = _esc_header(value)
    for a, b in (("&", "&amp;"), ('"', "&quot;"), ("'", "&#39;"), ("<", "&lt;"), (">", "&gt;")):
        out = out.replace(a, b)
    return out


def _unescape_attr(value: str) -> str:
    """esc_attr's inverse for its five entities (&amp; last, so "&amp;lt;" comes back as "&lt;")."""
    return html.unescape(value)


def _esc_json(s: str) -> str:
    """s as JSON string content, character by character, so pieces of a streamed value escape to the whole's
    escape (DsmlRewriter's rule, issue #403), with `<` as \\u003c."""
    return json.dumps(s, ensure_ascii=False)[1:-1].replace("<", "\\u003c")


def _render_content(content) -> str:
    if isinstance(content, str):
        return _esc(content)
    if content is None:
        return ""
    out = []
    for part in content:
        if not isinstance(part, dict):
            continue
        kind = part.get("type", "")
        if kind in ("image", "input_image", "image_url"):
            out.append(IMAGE_MARK)
        elif kind in ("video", "input_video", "video_url"):
            out.append(VIDEO_MARK)
        elif kind in ("text", "input_text", "output_text"):
            out.append(_esc(part.get("text", "")))
    return "".join(out)


def _render_atem(tc) -> str:
    fn = tc.get("function") or {}
    args = fn.get("arguments")
    if not isinstance(args, dict):
        raise GlimmerTemplateError(
            "This chat template requires tool_call.function.arguments to be a dict (mapping). The jinja sandbox has "
            "no JSON parser, so deserialize the arguments string before calling apply_chat_template.")
    out = [CALLS_OPEN + "\n" + INVOKE_OPEN + ' name="' + _esc_attr(fn.get("name", "")) + '">\n']
    for k, v in args.items():
        out.append('<atem:parameter name="' + _esc_attr(k) + '">')
        if isinstance(v, bool):
            out.append("true" if v else "false")
        elif v is None:
            out.append("null")
        elif isinstance(v, dict) or (hasattr(v, "__iter__") and not isinstance(v, str)):
            out.append(_esc(_tojson(v)))
        else:
            out.append(_esc(v))
        out.append(PARAM_CLOSE + "\n")
    out.append(INVOKE_CLOSE + "\n" + CALLS_CLOSE)
    return "".join(out)


def _fn_line(name: str, fn: dict, deferred: bool, mode: str) -> str:
    desc = fn.get("description") or ""
    p = fn.get("parameters") or {}
    if deferred:
        desc = ("" if mode == "tool_name_only" else desc + " ") + "[deferred: use tool_search to load full schema]"
        return ('\n{"name": ' + _esc(_tojson(name)) + ', "description": ' + _esc(_tojson(desc))
                + ', "defer_loading": true}')
    if isinstance(p, dict) and len(p) == 0:
        p = '{"type": "object", "properties": {}, "additionalProperties": false}'
    elif isinstance(p, dict) and "additionalProperties" not in p:
        p = _tojson(p)[:-1] + ', "additionalProperties": false}'
    else:
        p = _tojson(p)
    return ('\n{"name": ' + _esc(_tojson(name)) + ', "description": ' + _esc(_tojson(desc))
            + ', "parameters": ' + _esc(p) + '}')


_TOOLS_HEAD = (
    "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
    'You can invoke a function by writing a "<atem:function_calls>" block like the following:\n'
    '<atem:function_calls>\n<atem:invoke name="$FUNCTION_NAME">\n'
    '<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>\n'
    "...\n</atem:invoke>\n</atem:function_calls>\n\n"
    "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note "
    "that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with "
    "regular expressions.\n"
    "Here are the functions available in JSONSchema format:\n")
_TOOLS_TAIL = (
    "\n\n"
    "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its "
    "own message (one tool call per message) in consecutive messages, as shown below:\n"
    "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than "
    "`example_tool_name_1.example_function_name_1`)\n\n"
    "to=example_tool_name_1.example_function_name_1\n\n"
    '<atem:function_calls>\n<atem:invoke name="example_tool_name_1.example_function_name_1">\n'
    '<atem:parameter name="example_parameter_1">value_1</atem:parameter>\n'
    "</atem:invoke>\n</atem:function_calls>\n\n"
    "to=example_tool_name_2.example_function_name_2\n\n"
    '<atem:function_calls>\n<atem:invoke name="example_tool_name_2.example_function_name_2">\n'
    '<atem:parameter name="example_parameter_2">This is the value for the second parameter\nthat can span\n'
    '"multiple" lines\n</atem:parameter>\n'
    '<atem:parameter name="example_parameter_3">value_3</atem:parameter>\n'
    "</atem:invoke>\n</atem:function_calls>\n\n"
    "Tool Use Constraints:\n"
    "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across "
    "separate messages in the same assistant turn, one per message.")


def _render_tool_defs(tools, mode: str) -> str:
    meta, fns = [], []
    loose = False
    for tool in tools:
        if isinstance(tool, dict) and tool.get("type") == "namespace":
            ns_deferred = bool(tool.get("defer_loading"))
            ns_desc = tool.get("description") or ""
            members = tool.get("tools") or []
            any_maybe, any_eager = False, False
            for m in members:
                mfn = (m.get("function") or m) if isinstance(m, dict) else m
                d = mfn.get("defer_loading") if isinstance(mfn, dict) else None
                any_maybe = any_maybe or d is not False
                any_eager = any_eager or d is False
            if ns_deferred:
                ns_desc = ("[deferred: use tool_search to load descriptions and schemas]"
                           if mode == "tool_name_only"
                           else (ns_desc + " " if ns_desc else "") + "[deferred: use tool_search to discover functions]")
            meta.append('\n{"name": ' + _esc(_tojson(tool.get("name", ""))) + ', "description": '
                        + _esc(_tojson(ns_desc)) + (', "has_deferred_functions": true}' if ns_deferred else '}'))
            for m in members:
                mfn = (m.get("function") or m) if isinstance(m, dict) else m
                if not isinstance(mfn, dict):
                    continue
                d = mfn.get("defer_loading")
                eager = any_maybe and any_eager and d is False
                if (not ns_deferred) or eager or mode == "tool_name_only":
                    fns.append(_fn_line(str(tool.get("name", "")) + "." + str(mfn.get("name", "")), mfn,
                                        (not eager) if ns_deferred else bool(d), mode))
        else:
            fn = (tool.get("function") or tool) if isinstance(tool, dict) else tool
            if not isinstance(fn, dict):
                continue
            if not loose:
                meta.append('\n{"name": "", "description": ""}')
                loose = True
            fns.append(_fn_line(str(fn.get("name", "")), fn, bool(fn.get("defer_loading")), mode))
    return _TOOLS_HEAD + "// Tool metadata" + "".join(meta) + "\n// Function schemas" + "".join(fns) + _TOOLS_TAIL


def _render_valid_recipients(tools) -> str:
    recipients = ['"self"', '"commentary"']
    out = ['Use the appropriate recipient for each message:\n\n',
           '- "self": private reasoning and tool planning.\n',
           '- "commentary": user-visible intermediate updates while the assistant will continue working, including '
           'messages sent to the user before or between tool calls.\n']
    if tools:
        names, first = [], None
        for tool in tools:
            if isinstance(tool, dict) and tool.get("type") == "namespace":
                names.append(str(tool.get("name", "")) + ".*")
            elif first is None:
                fn = (tool.get("function") or tool) if isinstance(tool, dict) else tool
                first = fn.get("name") if isinstance(fn, dict) else None
                names.append("[func_name] (e.g., " + str(first) + ")")
        for name in sorted(dict.fromkeys(names)):
            recipients.append('"' + _esc_header(name) + '"')
        out.append('- "tool" or "[tool name]": the name of the tool to call.\n')
    recipients.append('"user"')
    out.append("- \"user\": messages that end the assistant turn, such as a completed response or clarification "
               "question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n")
    out.append("\n# Valid recipients: " + ", ".join(recipients) + ".")
    return "".join(out)


def effort_for(level) -> str:
    """A client's reasoning level -> the template's reasoning_effort (Q13): thinking off is low (#35191), medium
    reaches the template as given, the rest by name, "max" and anything unknown the default xhigh."""
    if level is None or level is False or level in ("", "none", "off", "no_think", "disabled", "minimal"):
        return OFF_EFFORT
    if isinstance(level, str):
        low = level.strip().lower()
        if low in EFFORT:
            return low
        if low in ("max", "maximum", "xhigh", "high", "medium", "low"):
            return "xhigh" if low in ("max", "maximum") else low
    return DEFAULT_EFFORT


def force_prefill(name: str = "") -> str:
    """A required tool call's opening, as the template writes one: the message header, thinking off the way the
    server turns any forced call off.  With no name the model names the tool itself (the header ends at "to=")."""
    return START + "assistant to=" + (name or "") + (MESSAGE if name else "")


def render(messages, tools=None, add_generation_prompt: bool = False, reasoning_effort=DEFAULT_EFFORT,
           cutoff_date=CUTOFF_DATE, current_date=None, deferred_render_mode=DEFAULT_RENDER_MODE,
           response_format=None) -> str:
    """Meta's ATEM chat template, rendered as the pinned jinja (tools/glimmer/chat_template.jinja) renders it.
    `tools`: OpenAI function tools (wrapped or flat) and namespace tools {"type": "namespace", ...}; a tool call's
    `function.arguments` must be a dict (the jinja refuses a JSON string, and so does this)."""
    mode = deferred_render_mode or DEFAULT_RENDER_MODE
    if not reasoning_effort:
        reasoning_effort = DEFAULT_EFFORT
    if not (isinstance(reasoning_effort, str) and reasoning_effort in EFFORT):
        raise GlimmerTemplateError("Unsupported reasoning_effort: " + str(reasoning_effort)
                                   + ". Expected one of: low, medium, high, xhigh.")
    cutoff_date = CUTOFF_DATE if cutoff_date is None else cutoff_date
    out = []
    instructions, rest = None, messages
    if messages and messages[0].get("role") in ("system", "developer"):
        instructions = _render_content(messages[0].get("content"))
        for a, b in (("Reasoning effort", "Reasoning strength"), ("Reasoning Effort", "Reasoning Strength"),
                     ("reasoning effort", "reasoning strength"), ("REASONING EFFORT", "REASONING STRENGTH")):
            instructions = instructions.replace(a, b)
        rest = messages[1:]
    sys_parts = ["You are an open source large language model trained by Meta Superintelligence Labs",
                 "Knowledge cutoff: " + str(cutoff_date) + "."]
    if current_date:
        sys_parts.append("Current date: " + str(current_date) + ".")
    if instructions:
        sys_parts.append(instructions)
    if tools:
        sys_parts.append(_render_tool_defs(tools, mode).strip())
    rf = response_format
    if isinstance(rf, dict) and rf.get("type") == "json_schema" and isinstance(rf.get("json_schema"), dict) \
            and isinstance(rf["json_schema"].get("schema"), dict):
        sys_parts.append("In your final response to the user's latest message the output must adhere to the "
                         "following json schema: " + _esc(_tojson(rf["json_schema"]["schema"])))
    if "reasoning strength:" not in (instructions or "").lower():
        sys_parts.append("Reasoning strength: " + str(EFFORT[reasoning_effort]) + ".")
    sys_parts.append(_render_valid_recipients(tools).strip())
    out.append(START + "system" + MESSAGE + "\n\n".join(sys_parts) + EOT)
    for i, message in enumerate(rest):
        role = message["role"]
        end_token = EOM if (i + 1 < len(rest) and rest[i + 1].get("role") == role) else EOT
        if role in ("system", "developer"):
            out.append(START + role + MESSAGE + _render_content(message.get("content")) + EOT)
        elif role == "user":
            s = START + "user" + MESSAGE
            if message.get("render_timestamp") and message.get("timestamp"):
                ts = message["timestamp"]
                if isinstance(ts, str):
                    s += "[" + _esc_header(ts) + "] "
                elif hasattr(ts, "strftime"):
                    s += "[" + ts.strftime("%a %Y-%m-%d %H:%M %Z").strip() + "] "
            out.append(s + _render_content(message.get("content")) + EOT)
        elif role == "tool":
            tname = message.get("name")
            if not tname:
                tcid = message.get("tool_call_id")
                tname = tcid if tcid else ""
                for m in messages:
                    for tc in (m.get("tool_calls") or []):
                        if tcid is not None and tc.get("id") == tcid:
                            tname = (tc.get("function") or {}).get("name")
            if not tname:
                raise GlimmerTemplateError("tool message has no name and no matching tool_call_id")
            out.append(START + "tool " + _esc_header(tname) + MESSAGE + '<tool_output name="'
                       + _esc_attr(tname) + '">\n' + _render_content(message.get("content"))
                       + "\n</tool_output>" + EOT)
        elif role == "assistant":
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            if reasoning:
                out.append(START + "assistant to=" + CHANNEL_SELF + MESSAGE + _esc(reasoning) + EOM)
            body = _render_content(message.get("content"))
            tcs = message.get("tool_calls")
            if tcs:
                if body:
                    out.append(START + "assistant to=" + CHANNEL_COMMENTARY + MESSAGE + body + EOM)
                for j, tc in enumerate(tcs):
                    out.append(START + "assistant to=" + _esc_header((tc.get("function") or {}).get("name", ""))
                               + MESSAGE + _render_atem(tc) + (end_token if j == len(tcs) - 1 else EOM))
            elif body or not reasoning:
                recipient = message.get("recipient") or CHANNEL_USER
                if recipient == CHANNEL_USER:
                    end_turn = True
                elif recipient in (CHANNEL_SELF, CHANNEL_COMMENTARY):
                    end_turn = False
                elif message.get("end_turn") is not None:
                    end_turn = message.get("end_turn")
                else:
                    end_turn = False
                out.append(START + "assistant to=" + _esc_header(recipient) + MESSAGE + body
                           + (EOT if end_turn else EOM))
    if add_generation_prompt:
        out.append(START + "assistant")
    return "".join(out)


# ---------------------------------------------------------------- the streaming answer parser
def _resolve_name(name: str, offered: dict) -> str:
    """A called name that is not offered as written: use the offered tool whose leaf (the part after the last
    dot) is that name's leaf, when exactly one offered tool has that leaf.  A name with no dot, a leaf no
    offered tool has, or a leaf two offered tools share (a bare "read" beside "files.read") goes through
    unchanged - never guess between two tools.  ("read.read" for a tool "read" of no namespace, and
    "home.home.light" for "home.light": the model's habit, copied from the template's examples.)"""
    if name in offered or "." not in name:
        return name
    leaf = name.rpartition(".")[2]
    matches = [k for k in offered if k.rpartition(".")[2] == leaf]
    return matches[0] if len(matches) == 1 else name


class AtemRewriter:
    """Muse Glimmer's ATEM output rewritten, as it streams, into what OutputParser reads (the DeepSeek / MiniMax /
    Inkling path: GLM's tool-call form with JSON values).  The model writes turns: `<|start|>assistant
    to=X<|message|>body<|eom|>|<|eot|>`.  `to=self` is the reasoning (the parser is in its reasoning state: the
    text goes on as it is, and THINK_AGAIN opens it again after an answer part); `to=commentary` / `to=user` (and
    a header with no recipient) is the answer's text - `</think>` closes the reasoning before any of it; a tool
    recipient's body is an `<atem:function_calls>` block, which becomes `<tool_call>NAME<arg_key>K</arg_key>
    <arg_value>V</arg_value>...</tool_call>`: a parameter the tool's schema declares a string is JSON-quoted and
    streams piece by piece (OutputParser's jstr path), any other value goes whole and is read as JSON (its raw
    path), and an undeclared one is read as JSON when it parses and as text when it does not.  Attribute values
    (the tool's and the parameter's names) come entity-escaped from the template and are unescaped here.  A mark
    split across deltas is held until it is whole; a header that cannot be one goes out as text (the reasoning
    closed first), never mixed into the answer.  A call that is open at the end is left open for
    OutputParser.finish, which ends it the way it ends any model's."""

    def __init__(self, tools: list | None = None):
        self.buf = ""
        self.state = "header"        # header | self | text | plain | tool
        self.hdr = ""
        self.open = True             # the parser starts in its reasoning state (Glimmer always thinks, Q13)
        self.schemas = _schema_map(tools)
        self.tname = ""
        self.tstage = ""
        self.is_str = False
        self.val = ""
        self.call_open = False
        self._defer = ""             # output held to the next feed (see _safe)
        self._closed = False         # a </think> went out in the feed being scanned
        self._reset_call()

    def _reset_call(self):
        self.tname, self.tstage, self.is_str, self.val, self.call_open = "", "", False, "", False

    def feed(self, text: str) -> str:
        self._closed = False
        self.buf += text
        return self._safe(self._scan())

    def _safe(self, out: str) -> str:
        """OutputParser drops a THINK_AGAIN that arrives while it is not in its content state - and it drops it
        before it reads a </think> earlier in the same piece, so a piece carrying both (a self -> commentary ->
        self turn inside one delta) would lose the reopening and write the reasoning into the answer.  From the
        THINK_AGAIN on, such a piece is held to the next feed (finish's included), by which time the parser is
        in its content state and the mark opens the reasoning again."""
        if self._defer:
            out = self._defer + out
            self._defer = ""
        if self._closed and THINK_AGAIN in out:
            self._defer, out = out[out.index(THINK_AGAIN):], out[:out.index(THINK_AGAIN)]
        return out

    def finish(self) -> str:
        self._closed = False
        out = []
        if self.state == "header" and self.hdr:
            # an unfinished header at the end: text that cannot be a header (no "<" at all - prose the model wrote
            # instead of one) goes out as the answer; a header prefix, or a required call's prefill fed to the
            # parser before it generates, is protocol, not the answer, and stays in
            if "<" not in self.hdr:
                out += self._to_content(self.hdr)
            self.hdr = ""
        elif self.state == "plain":
            held = self._hold(self.buf, (START,))
            out.append(self.buf[:len(self.buf) - held])
            self.buf = self.buf[len(self.buf) - held:]
        elif self.state in ("self", "text"):
            held = self._hold(self.buf, _MARKS)
            out.append(self.buf[:len(self.buf) - held])
            self.buf = self.buf[len(self.buf) - held:]
        # the tool state: an announced call is left open for OutputParser.finish, which ends it the way it ends
        # any model's; a held value piece is the call's and goes with it
        self.buf = ""
        return self._safe("".join(out))

    # -------------------------------------------------------------- the scan
    def _scan(self) -> str:
        out = []
        while True:
            if self.state == "header":
                # the header text accumulates whole (its terminator may be split across deltas): only the
                # complete <|message|> ends it
                self.hdr += self.buf
                self.buf = ""
                i = self.hdr.find(MESSAGE)
                if i >= 0:
                    piece, rest = self.hdr[:i], self.hdr[i + len(MESSAGE):]
                    self.hdr = ""
                    out += self._resolve_header(piece)
                    self.buf = rest + self.buf
                    continue
                if self._header_bad(self.hdr):
                    out += self._to_content(self.hdr)
                    self.hdr, self.state = "", "plain"
                break
            if self.state == "plain":
                marks = (START, MESSAGE, EOM, EOT)
                i, m = self._first_mark(marks)
                if i < 0:
                    held = self._hold(self.buf, marks)
                    out.append(self._text(self.buf[:len(self.buf) - held]))
                    self.buf = self.buf[len(self.buf) - held:]
                    break
                out.append(self._text(self.buf[:i]))
                self.buf = self.buf[i + len(m):]
                self.state, self.hdr = "header", ""
                continue
            if self.state in ("self", "text"):
                marks = (START, MESSAGE, EOM, EOT)
                i, m = self._first_mark(marks)
                if i < 0:
                    held = self._hold(self.buf, marks)
                    out.append(self._text(self.buf[:len(self.buf) - held]))
                    self.buf = self.buf[len(self.buf) - held:]
                    break
                if i:
                    out.append(self._text(self.buf[:i]))
                self.buf = self.buf[i + len(m):]
                self.state, self.hdr = "header", ""
                continue
            # the tool body
            if self.tstage == "value":
                i = self.buf.find(_CLOSER)
                if i < 0:
                    held = self._hold(self.buf, (_CLOSER,))
                    piece = self.buf[:len(self.buf) - held]
                    self.buf = self.buf[len(self.buf) - held:]
                    if self.is_str:
                        out.append(_esc_json(piece))
                    else:
                        self.val += piece
                    break
                piece = self.buf[:i]
                self.buf = self.buf[i + len(_CLOSER):]
                if self.is_str:
                    out.append(_esc_json(piece) + '"' + ARG_VAL_END)
                else:
                    out.append(self.val + piece + ARG_VAL_END)
                    self.val = ""
                self.tstage = "params"
                continue
            if self.tstage in ("invoke_attr", "param_attr"):
                i = self.buf.find(">")
                if i < 0:
                    if len(self.buf) > 4096:
                        out += self._break_call()
                    break
                tag, self.buf = self.buf[:i + 1], self.buf[i + 1:]
                m = _INVOKE_NAME.search(tag)
                if m is None:
                    out += self._break_call()
                    continue
                name = _unescape_attr(m.group(1))
                if self.tstage == "invoke_attr":
                    name = _resolve_name(name, self.schemas)
                    self.tname = name
                    out.append(CALL_START + name)
                    self.call_open = True
                    self.tstage = "params"
                else:
                    props = ((self.schemas.get(self.tname) or {}).get("properties") or {})
                    decl = (props.get(name) or {}).get("type")
                    self.is_str = decl == "string" or (isinstance(decl, list) and "string" in decl)
                    out.append(ARG_KEY + name + ARG_KEY_END + ARG_VAL + ('"' if self.is_str else ""))
                    self.val, self.tstage = "", "value"
                continue
            # the structural stages: whitespace before the next mark is dropped, anything else is off shape
            i, m = self._first_mark(_MARKS)
            if i < 0:
                held = self._hold(self.buf, _MARKS)
                head = self.buf[:len(self.buf) - held]
                if head.strip():
                    self.buf = self.buf[len(head):]   # (the junk is out; the held tail is re-read in the plain state)
                    out += self._break_call(head)
                break
            if self.buf[:i].strip():
                junk = self.buf[:i]
                self.buf = self.buf[i:]        # (the junk is out; what follows is re-read in the plain state)
                out += self._break_call(junk)
                continue
            self.buf = self.buf[i + len(m):]
            turn_marks = (EOM, EOT, START, MESSAGE)
            if self.tstage in ("calls", "invoke_nl", "params", "calls_end", "after") and m in turn_marks:
                if self.call_open:
                    out.append(CALL_END)
                    self.call_open = False
                self._reset_call()
                self.state, self.hdr = "header", ""
            elif self.tstage == "calls" and m == CALLS_OPEN:
                self.tstage = "invoke_nl"
            elif self.tstage == "invoke_nl" and m == INVOKE_OPEN:
                self.tstage = "invoke_attr"
            elif self.tstage == "params" and m == PARAM_OPEN:
                self.tstage = "param_attr"
            elif self.tstage == "params" and m == INVOKE_CLOSE:
                self.tstage = "calls_end"
            elif self.tstage == "calls_end" and m == CALLS_CLOSE:
                out.append(CALL_END)
                self.call_open = False
                self.tstage = "after"
            else:
                out += self._break_call()
        return "".join(out)

    def _first_mark(self, marks):
        hits = [(i, m) for m in marks for i in (self.buf.find(m),) if i >= 0]
        if not hits:
            return -1, None
        return min(hits)

    @staticmethod
    def _hold(text: str, marks) -> int:
        """The longest suffix of `text` that is a proper prefix of one of `marks`."""
        best = 0
        for tag in marks:
            for n in range(1, len(tag)):
                if text.endswith(tag[:n]):
                    best = max(best, n)
        return best

    def _text(self, s: str) -> str:
        return s

    def _to_content(self, s: str) -> list:
        out = []
        if self.open:
            out.append(THINK_END)
            self.open = False
        if s:
            out.append(s)
        return out

    def _break_call(self, junk: str = "") -> list:
        """The tool body went off shape: the announced call is closed, the text (what is there of it) goes out as
        the answer's, and the stream resyncs at the next turn."""
        out = []
        if self.call_open:
            out.append(CALL_END)
            self.call_open = False
        self._reset_call()
        self.state = "plain"
        if junk:
            out.append(junk)
        return out

    def _header_bad(self, h: str) -> bool:
        if "\n" in h or len(h) > 512:
            return True
        for i, c in enumerate(h):
            if c != "<":
                continue
            rest = h[i:]
            if rest.startswith(START) or rest.startswith(MESSAGE):
                continue
            if START.startswith(rest) or MESSAGE.startswith(rest):
                continue
            return True
        return False

    def _resolve_header(self, hdr: str) -> list:
        h = hdr.lstrip()
        if h.startswith(START):
            h = h[len(START):].lstrip()
        parts = h.split()
        recipient = ""
        if parts and parts[0].startswith("to="):
            recipient = parts[0][3:]
        elif len(parts) > 2:
            return self._bad_header(h)
        elif len(parts) == 2:
            if parts[1].startswith("to="):
                recipient = parts[1][3:]
            else:
                return self._bad_header(h)
        if recipient == CHANNEL_SELF:
            self.state = "self"
            if not self.open:
                self.open = True
                return [THINK_AGAIN]
            return []
        if recipient == CHANNEL_COMMENTARY or recipient == CHANNEL_USER or not recipient:
            self.state = "text"
            return self._close_reasoning()
        self.state = "tool"
        self._reset_call()
        self.tstage = "calls"
        return self._close_reasoning()

    def _bad_header(self, h: str) -> list:
        self.state = "plain"
        return self._to_content(h)

    def _close_reasoning(self) -> list:
        if self.open:
            self.open = False
            self._closed = True
            return [THINK_END]
        return []


def _schema_map(tools) -> dict:
    """{tool name: its parameters schema} - a namespace member's name is its namespace's dot its own."""
    out = {}
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "namespace":
            ns = str(t.get("name", ""))
            for m in t.get("tools") or []:
                mfn = (m.get("function") or m) if isinstance(m, dict) else m
                if isinstance(mfn, dict):
                    out[ns + "." + str(mfn.get("name", ""))] = mfn.get("parameters") or {}
        else:
            fn = t.get("function") or t
            if isinstance(fn, dict):
                out[str(fn.get("name", ""))] = fn.get("parameters") or {}
    return out