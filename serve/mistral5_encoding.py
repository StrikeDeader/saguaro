"""serve/mistral5_encoding.py - NemoChonk (Mistral 5 Nano)'s chat format: the prompt renderer, the streaming
answer parser, and the family's own numbers (PLAN-nc-chat-format: the pack's own Mistral-style template).

The prompt: the pack's own chat template - the published GGUF's tokenizer.chat_template key, pinned byte for
byte at tools/mistral5/chat_template.jinja (the manager read it off the pack, PLAN.md's MANAGER note;
serve/test_mistral5_encoding.py checks the port against the jinja case for case) - rendered in Python, so the
server can check it against the jinja and the engine can read it without Jinja.  A prompt begins with the bos
mark (<s>); before the first [INST] turn come [AVAILABLE_TOOLS] with the tools' JSON and [MODEL_SETTINGS] with
the effort (and the json_schema, when one is set - the template takes the schema itself, not a response_format);
then the turns - [SYSTEM_PROMPT] ... [/SYSTEM_PROMPT], [INST] ... [/INST] (one pair over consecutive user
messages, their texts joined with a blank line), the assistant's reasoning_content inside [THINK] ...
[/THINK], its tool calls as [TOOL_CALLS]name[ARGS]{json} (a run's calls written whole, one after another, at
the run's end) and [TOOL_RESULTS] ... [/TOOL_RESULTS] (a tool run's results matched to the preceding
assistant's calls by tool_call_id and written in call order, the unmatched - or the idless - ones after) -
with the EOS (</s>) after every assistant turn but one carrying `prefix` (the server's prefill
continuation).  The template's own refusals (an unsupported content part for the role, an unknown effort, an
unknown role) raise through Mistral5TemplateError in the template's own words.

The answer: `Mistral5Rewriter` reads the model's stream as it arrives - [THINK] ... [/THINK] is the reasoning
(the parser is in its reasoning state to start: NemoChonk always thinks, "thinking off" is effort low), a
"[TOOL_CALLS]" mark closes the reasoning and opens a call, which becomes GLM-form tool-call markup for
OutputParser - however the stream is cut.  The arguments are one JSON object the scanner reads character by
character with its string state tracked, so a [TOOL_CALLS] or [ARGS] written inside one of the arguments'
strings is the argument's text and never a mark - Basalt #3201's bug, the in-string marker.

The numbers: the stops (the EOS, </s> - the mark the template writes after every assistant turn; [/INST]
closes the user turn inside the prompt and is never the model's turn end, and the vocabulary has no
single-token <|im_end|>-style turn end), the model card's sampling (temperature 1.0, top_p 1.0, min_p 0.005
- the plan's N1.5 row), the reasoning efforts (low / high / max, the default high, "thinking off" low - there
is no "off"), answer_reserve 32K (the plan's ModelSpec: the tokens a reasoning run leaves for the answer) and
the tokenizer's pre-tokenizer name (`tekken`, through tools/strata_tokenizer.py).

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

import json
import re

# ---------------------------------------------------------------- the template's marks
THINK_OPEN, THINK_CLOSE = "[THINK]", "[/THINK]"
CALLS, ARGS = "[TOOL_CALLS]", "[ARGS]"
SYSTEM_OPEN, SYSTEM_CLOSE = "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"
TOOLS_OPEN, TOOLS_CLOSE = "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]"
SETTINGS_OPEN, SETTINGS_CLOSE = "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"
INST_OPEN, INST_CLOSE = "[INST]", "[/INST]"
RESULTS_OPEN, RESULTS_CLOSE = "[TOOL_RESULTS]", "[/TOOL_RESULTS]"
IMAGE_MARK = "[IMG]"                       # the template's media placeholder (N1.6's vision path swaps it)
BOS, EOS = "<s>", "</s>"                   # the bos / eos the template writes (the pack's vocabulary names them)

# The marks the scanner holds while they may still be arriving whole
_TEXT_MARKS = (THINK_OPEN, THINK_CLOSE, CALLS)
_NAME_MARKS = (ARGS, THINK_OPEN, THINK_CLOSE, CALLS)
_WS = " \t\r\n"
_NAME_MAX = 256                 # a function's name is one word and never this long: past it, off shape
_STR = re.compile(r'"(?:[^"\\]|\\.)*"')   # a complete JSON string (a key, or a value's start)

# The ids that end generation: the EOS - the mark the template writes after every assistant turn (the one
# exception: a turn carrying `prefix`, the server's prefill continuation, ends without it).  [/INST] closes
# the user turn inside the prompt (never the model's answer), and the vocabulary has no single-token
# <|im_end|>-style turn end, so the EOS is the turn's end (the family's precedent, v1.2.29: it stopped there).
STOP_TOKENS = ("</s>",)

# The template's reasoning_effort names (it writes the name into [MODEL_SETTINGS]; there is no budget map)
EFFORTS = ("low", "high", "max")
DEFAULT_EFFORT = "high"
OFF_EFFORT = "low"             # "thinking off" = low; there is no "off" (the model always thinks a little)
ANSWER_RESERVE = 32768         # the plan's ModelSpec: the tokens a reasoning run leaves for the answer

# the model card's sampling (PLAN-nemochonk's N1.5 row: temperature 1.0 / top_p 1.0 / min_p 0.005)
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}

PRE_TOKENIZER = "tekken"       # the GGUF's tokenizer.ggml.pre (tools/strata_tokenizer.py knows it)

# ---------------------------------------------------------------- the answer's markup (what OutputParser reads)
THINK_END = "</think>"
THINK_AGAIN = "\x00think\x00"
CALL_START, CALL_END = "<tool_call>", "</tool_call>"
ARG_KEY, ARG_KEY_END = "<arg_key>", "</arg_key>"
ARG_VAL, ARG_VAL_END = "<arg_value>", "</arg_value>"


class Mistral5TemplateError(ValueError):
    """The template's own refusals, in its own words (the jinja raises through raise_exception)."""


def _tojson(value) -> str:
    """The server Jinja environment's tojson (serve/frontend.py's override), so the port and the jinja agree."""
    return json.dumps(value, ensure_ascii=False)


def _content(message, state) -> str:
    """The template's content macro: a non-empty string's content as it is, a list's parts one by one (a
    text part's, an image's [IMG] - the user and tool roles only, a thinking part's [THINK] marks - the
    assistant role only, closed unless told open), an empty or absent content's nothing, and the template's
    own refusal for a part the role does not carry.  `state` is the template's namespace: its `text` says
    whether text has gone out since the last reset (the next text opens with a blank line when it has), and
    the macro sets it as it writes."""
    out = []
    role = message.get("role")
    sep = "\n\n" if state.get("text") else ""
    content = message.get("content")
    if isinstance(content, str):
        if content:
            out.append(sep + content)
            state["text"] = True
        return "".join(out)
    if content:
        for part in content:
            kind = part.get("type")
            if kind == "text":
                if part.get("text"):
                    out.append(sep + part.get("text"))
                    sep = ""
                    state["text"] = True
            elif kind in ("image", "image_url") and role in ("user", "tool"):
                out.append(IMAGE_MARK)
                sep = ""
                state["text"] = False
            elif kind == "thinking" and role == "assistant":
                out.append(THINK_OPEN + str(part.get("thinking") or ""))
                sep = ""
                state["text"] = False
                if part.get("closed", True):
                    out.append(THINK_CLOSE)
            else:
                raise Mistral5TemplateError("Unsupported content for " + str(role))
    return "".join(out)


def _available_tools(tools) -> str:
    """The template's [AVAILABLE_TOOLS] block: each tool as {'type': 'function', 'function': {name,
    description, parameters}} - the type the template writes itself, an absent or empty description the empty
    string, an absent or empty schema the empty object - each entry through the server's tojson, the entries
    comma-space joined between the brackets.  (The template reads tool.function: a tool without one is the
    caller's error.)"""
    if not tools:
        return ""
    entries = []
    for tool in tools:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(fn, dict):
            raise Mistral5TemplateError("A tool must carry its function (the template reads tool['function'])")
        entries.append(_tojson({"type": "function",
                                "function": {"name": fn.get("name"),
                                             "description": fn.get("description") or "",
                                             "parameters": fn.get("parameters") or {}}}))
    return TOOLS_OPEN + "[" + ", ".join(entries) + "]" + TOOLS_CLOSE


def json_schema_of(response_format):
    """A client's response_format -> the template's json_schema (the published template takes the schema
    itself, not a response_format): json_object's anyOf, a json_schema's own schema; an unknown type or a
    schemaless json_schema is the server's refusal (the template would take whatever it is given)."""
    if not isinstance(response_format, dict):
        return None
    kind = response_format.get("type", "text")
    if kind not in ("text", "json_object", "json_schema"):
        raise Mistral5TemplateError("Response format type must be one of text, json_object or json_schema, got "
                                    + str(kind) + ".")
    if kind == "json_schema":
        spec = response_format.get("json_schema")
        if not isinstance(spec, dict) or spec.get("schema") is None:
            raise Mistral5TemplateError("Response format `json_schema` must define the schema")
        return spec["schema"]
    if kind == "json_object":
        return {"anyOf": [{"type": "object"}, {"type": "array"}]}
    return None


def effort_for(level) -> str:
    """A client's reasoning level -> the template's reasoning_effort: thinking off is low (there is no "off"),
    low / high / max by their names, the server's other words by the map (medium is high's, xhigh and maximum
    max's), anything unknown the default high."""
    if level is None or level is False or level in ("", "none", "off", "no_think", "disabled", "minimal"):
        return OFF_EFFORT
    if isinstance(level, str):
        low = level.strip().lower()
        if low in EFFORTS:
            return low
        if low in ("maximum", "xhigh"):
            return "max"
        if low == "medium":
            return "high"
    return DEFAULT_EFFORT


def force_prefill(name: str = "") -> str:
    """A required tool call's opening, as the template writes one: [TOOL_CALLS], the tool's name and [ARGS]
    (the model writes the JSON object after it); with no name (any tool) the marker alone and the model names
    the tool itself."""
    return CALLS + name + (ARGS if name else "")


def render(messages, tools=None, add_generation_prompt: bool = False,
           reasoning_effort=DEFAULT_EFFORT, json_schema=None,
           bos_token=BOS, eos_token=EOS) -> str:
    """NemoChonk's chat template, rendered as the pinned jinja (tools/mistral5/chat_template.jinja - the
    published GGUF's own tokenizer.chat_template key) renders it.  `tools`: OpenAI function tools, each
    carrying its `function` (the server's flat tools are wrapped back before they get here); a tool call's
    `function.arguments` is a mapping or a JSON string (the template writes a string as it is, an empty one
    as {}).  `json_schema`: the template's own - written into [MODEL_SETTINGS] ahead of the effort (the
    server converts a client's response_format into it, serve/mistral5_encoding.json_schema_of).
    `add_generation_prompt` is the template's to ignore: its prompt ends where the last turn ends - the
    generation point is the [/INST] that follows.  An assistant turn carrying `prefix` (the server's prefill
    continuation) ends without the EOS."""
    out = [bos_token or ""]
    ns = {"first_user": True, "calls": [], "results": [], "text": False}
    messages = list(messages)
    for i, message in enumerate(messages):
        role = message.get("role")
        first = i == 0 or messages[i - 1].get("role") != role
        last = i + 1 >= len(messages) or messages[i + 1].get("role") != role
        if first or role == "system":
            ns["text"] = False
        if role == "system":
            out.append(SYSTEM_OPEN + _content(message, ns) + SYSTEM_CLOSE)
        elif role == "user":
            if ns["first_user"]:
                ns["first_user"] = False
                if tools:
                    out.append(_available_tools(tools))
                effort = reasoning_effort or DEFAULT_EFFORT   # (the template's default: undefined or falsey)
                if not (isinstance(effort, str) and effort in EFFORTS):
                    raise Mistral5TemplateError("reasoning_effort must be low, high or max")
                settings = {"reasoning_effort": effort}
                if json_schema is not None:
                    settings = {"json_schema": json_schema, "reasoning_effort": effort}
                out.append(SETTINGS_OPEN + _tojson(settings) + SETTINGS_CLOSE)
            if first:
                out.append(INST_OPEN)
            out.append(_content(message, ns))
            if last:
                out.append(INST_CLOSE)
        elif role == "assistant":
            reasoning = message.get("reasoning_content")
            if reasoning:
                out.append(THINK_OPEN + str(reasoning) + THINK_CLOSE)
                ns["text"] = False
            out.append(_content(message, ns))
            if first:
                ns["calls"] = []
            ns["calls"] += message.get("tool_calls") or []
            if last:
                for call in ns["calls"]:
                    fn = call.get("function")
                    if not isinstance(fn, dict):   # (the jinja fails on it too - an UndefinedError; say what is missing)
                        raise Mistral5TemplateError("a tool call needs its `function` (name and arguments)")
                    args = fn.get("arguments") or {}      # (the template's `or {}`: an empty one is {})
                    if not isinstance(args, str):
                        args = _tojson(args)
                    out.append(CALLS + str(fn.get("name") or "") + ARGS + args)
                if not message.get("prefix"):
                    out.append(eos_token or "")
        elif role == "tool":
            ns["results"].append(message)
            if last:
                ids = [call.get("id") for call in ns["calls"]]
                for cid in [x for x in ids if x]:          # (a call's results, in call order)
                    for result in ns["results"]:
                        if result.get("tool_call_id") == cid:
                            out.append(RESULTS_OPEN + _content(result, {"text": False}) + RESULTS_CLOSE)
                for result in ns["results"]:               # (the unmatched and the idless, after)
                    rid = result.get("tool_call_id")
                    if not rid or rid not in ids:
                        out.append(RESULTS_OPEN + _content(result, {"text": False}) + RESULTS_CLOSE)
                ns["results"], ns["calls"] = [], []
        else:
            raise Mistral5TemplateError("Unsupported role: " + str(role))
    return "".join(out)


# ---------------------------------------------------------------- the streaming answer parser
def _offered_names(tools) -> list:
    """The offered tool names: a namespace member's name is its namespace's dot its own, as the Glimmer
    port's _schema_map reads them; a flat function is its own name."""
    out = []
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "namespace":
            ns = str(t.get("name", ""))
            for m in t.get("tools") or []:
                mfn = (m.get("function") or m) if isinstance(m, dict) else m
                if isinstance(mfn, dict) and mfn.get("name") is not None:
                    out.append(ns + "." + str(mfn.get("name")))
        else:
            fn = t.get("function") or t
            if isinstance(fn, dict) and fn.get("name") is not None:
                out.append(str(fn.get("name")))
    return out


def _resolve_name(name: str, offered: list) -> str:
    """As serve/glimmer_encoding.py's: a name that is not offered as written resolves only when the part
    after its last dot is exactly one offered tool's leaf; a dotless name, an unknown leaf, or a leaf two
    offered tools share goes through unchanged - never guess between two tools."""
    if name in offered or "." not in name:
        return name
    leaf = name.rpartition(".")[2]
    matches = [k for k in offered if k.rpartition(".")[2] == leaf]
    return matches[0] if len(matches) == 1 else name


class Mistral5Rewriter:
    """NemoChonk's output rewritten, as it streams, into what OutputParser reads (the DeepSeek / MiniMax /
    Inkling / Glimmer path: GLM's tool-call form with JSON values).  The model reasons inside [THINK] ...
    [/THINK] (the parser starts in its reasoning state - NemoChonk always thinks, "thinking off" is effort
    low), and writes a tool call as [TOOL_CALLS], the function's name, [ARGS], one JSON object of its
    arguments - which becomes `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>`:
    the call is announced (`<tool_call>NAME`) when the object's opening brace is there, a string parameter
    streams piece by piece as it is written (OutputParser's jstr path, DsmlRewriter's rule), any other value
    goes whole once it is complete, and the object is read character by character with its string state
    tracked - so a [TOOL_CALLS] or [ARGS] written inside one of the arguments' strings is the argument's text
    and never a mark (Basalt #3201's bug).  Several calls are written whole, one after another: the
    whitespace between a finished call and the next marker is structure (dropped before another call, the
    answer's before prose).  A mark split across deltas is held until it is whole; off-shape call text goes
    out as the answer's as it is consumed (the announced call closed with what streamed); a call that is open
    at the end is left open for OutputParser.finish, which ends it the way it ends any model's."""

    def __init__(self, tools: list | None = None):
        self.buf = ""
        self.mode = "text"          # text | name | args | ws
        self.open = True            # the parser starts in its reasoning state (NemoChonk always thinks)
        self.offered = _offered_names(tools)
        self.name = ""
        self.announced = False      # <tool_call>NAME has gone out: the call is being streamed
        self.ast = "none"           # the arguments' scan: brace -> akey -> acolon -> aval -> astr -> ...
        self.akey = ""
        self.esc = False
        self.ws_hold = ""           # the whitespace after a finished call (see the class docstring)
        self._defer = ""            # output held to the next feed (see _safe)
        self._closed = False        # a </think> went out in the feed being scanned

    def feed(self, text: str) -> str:
        self._closed = False
        self.buf += text
        return self._safe(self._scan())

    def _safe(self, out: str) -> str:
        """OutputParser drops a THINK_AGAIN that arrives while it is not in its content state - and it drops it
        before it reads a </think> earlier in the same piece, so a piece carrying both (a close and a reopening
        inside one delta) would lose the reopening and write the reasoning into the answer.  From the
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
        if self.mode == "text":
            # a partial mark held at the end was never a whole one: it stays in (the protocol's, not the answer's)
            held = self._hold(self.buf, _TEXT_MARKS)
            out.append(self.buf[:len(self.buf) - held])
        elif self.mode == "name":
            # (a call that never reached its [ARGS]: what the model wrote after the marker is the answer's -
            # the marker goes out with it; with nothing written there, the marker was the server's own prefill
            # and the answer stays empty)
            if self.buf:
                out.append(CALLS + self.name + self.buf)
        # (args: the announced call is OutputParser.finish's to end; the held pieces are the call's.
        #  ws: the held break is trailing.)
        self.buf = ""
        return self._safe("".join(out))

    # -------------------------------------------------------------- the scan
    def _scan(self) -> str:
        out = []
        while True:
            if self.mode == "text":
                i, m = self._first_mark(_TEXT_MARKS)
                if i < 0:
                    held = self._hold(self.buf, _TEXT_MARKS)
                    out.append(self.buf[:len(self.buf) - held])
                    self.buf = self.buf[len(self.buf) - held:]
                    break
                if i:
                    out.append(self.buf[:i])
                self.buf = self.buf[i + len(m):]
                out += self._mark(m)
                continue
            if self.mode == "name":
                # (the template writes the call whole - name then [ARGS], no line between - so a mark, not a
                # newline, is what ends the name; anything else there is off shape)
                i, m = self._first_mark(_NAME_MARKS)
                if i >= 0:
                    if m == ARGS:
                        name, self.buf = self.buf[:i].strip(), self.buf[i + len(ARGS):]
                        if not name:
                            out += self._break_call(CALLS)      # ([TOOL_CALLS][ARGS]: no name - the marker is text's)
                        else:
                            self.name, self.mode, self.ast = _resolve_name(name, self.offered), "args", "brace"
                        continue
                    out += self._break_call(CALLS + self.buf[:i])
                    self.buf = self.buf[i:]                     # (the mark: re-read in the text state)
                    continue
                if len(self.buf) > _NAME_MAX:
                    out += self._break_call(CALLS + self.buf)
                    self.buf = ""
                break                                           # (the name may still be arriving)
            if self.mode == "ws":
                i, m = self._first_mark((CALLS, THINK_OPEN, THINK_CLOSE))
                pre = self.buf[:i] if i >= 0 else self.buf
                held = 0 if i >= 0 else self._hold(self.buf, (CALLS, THINK_OPEN, THINK_CLOSE))
                lead = pre[:len(pre) - held]
                if lead and not lead.isspace():
                    out.append(self.ws_hold + lead)             # (prose after a call: the break goes out with it)
                    self.ws_hold, self.mode = "", "text"
                    self.buf = self.buf[i:] if i >= 0 else self.buf[len(lead):]
                    continue
                self.ws_hold += lead
                if i < 0:
                    self.buf = self.buf[len(lead):]
                    break
                if m == CALLS:
                    self.buf, self.ws_hold = self.buf[i + len(m):], ""   # (structure between two calls)
                    self.mode, self.name = "name", ""
                else:
                    self.buf = self.buf[i:]                         # (the mark: the text state re-reads it)
                    out.append(self.ws_hold)                        # (a think mark: the break is the answer's)
                    self.ws_hold = ""
                    self.mode = "text"
                continue
            # the arguments' JSON object
            if self.ast == "brace":
                j = 0
                while j < len(self.buf) and self.buf[j] in _WS:
                    j += 1
                if j >= len(self.buf):
                    break                                       # (still arriving)
                if self.buf[j] != "{":
                    out += self._break_call(CALLS + self.name + ARGS + self.buf[:j + 1])
                    self.buf = self.buf[j + 1:]
                    continue
                self.buf = self.buf[j + 1:]
                out.append(CALL_START + self.name)
                self.announced = True
                self.ast = "akey"
                continue
            if self.ast == "akey":
                while self.buf and (self.buf[0] in _WS or self.buf[0] == ","):
                    self.buf = self.buf[1:]
                if not self.buf:
                    break
                if self.buf[0] == "}":
                    self.buf = self.buf[1:]
                    out.append(CALL_END)
                    self.announced, self.ast, self.mode, self.ws_hold = False, "none", "ws", ""
                    continue
                m = _STR.match(self.buf)
                if m is None:
                    if self.buf[0] == '"':
                        break                                   # (the key is still arriving)
                    out += self._break_call()
                    continue
                try:
                    key = json.loads(m.group())
                except ValueError:
                    out += self._break_call()
                    continue
                self.akey, self.buf, self.ast = key, self.buf[m.end():], "acolon"
                continue
            if self.ast == "acolon":
                while self.buf and self.buf[0] in _WS:
                    self.buf = self.buf[1:]
                if not self.buf:
                    break
                if self.buf[0] != ":":
                    out += self._break_call()
                    continue
                self.buf, self.ast = self.buf[1:], "aval"
                continue
            if self.ast == "aval":
                while self.buf and self.buf[0] in _WS:
                    self.buf = self.buf[1:]
                if not self.buf:
                    break
                head = ARG_KEY + self.akey + ARG_KEY_END + ARG_VAL
                if self.buf[0] == '"':
                    out.append(head + '"')
                    self.buf, self.ast, self.esc = self.buf[1:], "astr", False
                    continue
                try:
                    v, e = json.JSONDecoder().raw_decode(self.buf)
                except ValueError:
                    break                                       # (a number or a literal may still grow: 1500 -> 1500.5)
                j = e
                while j < len(self.buf) and self.buf[j] in _WS:
                    j += 1
                if j >= len(self.buf) or self.buf[j] not in ",}":
                    break                                       # (the member's end has not arrived)
                out.append(head + json.dumps(v, ensure_ascii=False).replace("<", "\\u003c") + ARG_VAL_END)
                self.buf, self.ast = self.buf[e:], "akey"
                continue
            if self.ast == "astr":
                j, esc = 0, self.esc
                while j < len(self.buf):
                    c = self.buf[j]
                    if esc:
                        esc = False
                    elif c == "\\":
                        esc = True
                    elif c == '"':
                        break
                    j += 1
                # "<" only ever stands in a string: as \u003c it can never be read as the start of a tag
                out.append(self.buf[:j].replace("<", "\\u003c"))
                self.esc = esc
                if j >= len(self.buf):
                    self.buf = ""
                    break
                out.append('"' + ARG_VAL_END)
                self.buf, self.ast = self.buf[j + 1:], "akey"
                continue
            break
        return "".join(out)

    def _mark(self, m: str) -> list:
        if m == THINK_OPEN:
            if self.open:
                return []
            self.open = True
            return [THINK_AGAIN]
        if m == THINK_CLOSE:
            if self.open:
                self.open = False
                self._closed = True
                return [THINK_END]
            return []
        # [TOOL_CALLS]: the reasoning closes, the call's line opens
        self.mode, self.name, self.ast, self.announced = "name", "", "none", False
        if self.open:
            self.open = False
            self._closed = True
            return [THINK_END]
        return []

    def _break_call(self, junk: str = "") -> list:
        """The call went off shape: an announced call is closed (its streamed pieces are the call's), the text
        (what is there of it) goes out as the answer's, and the stream resyncs - the caller leaves any mark in
        the buffer for the text state to re-read."""
        out = []
        if self.announced:
            out.append(CALL_END)
            self.announced = False
        self.mode, self.name, self.ast = "text", "", "none"
        if junk:
            out.append(junk)
        return out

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