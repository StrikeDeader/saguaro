"""serve/test_qwen4_tool_markup.py - Qwen4 on some turns writes the same tool call twice: once as markup the parser
cannot read (the function tag without its '=', so the block stays text), once as the real call.  The dead block
used to go out as the answer's content when the call arrived, so the client rendered the XML beside a call it had
already made (PolyStrata PR 598, up-poly-1209 #6: 1 leaking turn in 8 fresh chats upstream).  The block is held
now: a real call in the same reply drops it, the reply going on past it or ending without one releases it as the
answer's text, and the body still goes to the server's log as a malformed call (#613).

    python -m unittest serve.test_qwen4_tool_markup

Offline, no GPU, no model: the parser's own events (the repro needs none) and the server's scripted engine.
"""
from __future__ import annotations

import threading
import unittest

from serve.frontend import CALL_MARK, CALL_MARK_END, OutputParser, openai_to_messages
from serve.test_qwen4_frontend import Q4Tok, Scripted, TOOLS, template
from serve.server import Service

PROSE = "Let me search for that."
# The closing tags are built by concatenation so the literal sequences stay out of this source (the same reason
# the repro script does it: a tooling round-trip mangles them).
C = "</"
T_CLOSE, F_CLOSE, P_CLOSE = C + "tool_call>", C + "function>", C + "parameter>"
# The call as markup the parser cannot read: the function tag without the '=' (the degenerate turn writes the tags
# as text inside the call's own marks).  Upstream PR 598's test block, word for word.
BLOCK = ("<tool_call> <function> <web_search> <parameter=query> q "
         + P_CLOSE + " " + F_CLOSE + " " + T_CLOSE)
BLOCK_BODY = BLOCK[len("<tool_call>"):-len(T_CLOSE)]          # the dead block's body, as the parser reads it
DEAD_BODY = BLOCK_BODY.strip()
# The same call written for the parser: the function tag with its '=', the real call that follows the dead one.
REAL_BODY = "<function=web_search><parameter=query>q" + P_CLOSE + F_CLOSE
REAL = "<tool_call>" + REAL_BODY + T_CLOSE
# A call announced as it streams, then malformed (#613's body): the held block must already be dropped by then.
BAD = "write<arg_key>path" + C + "arg_key>oops<arg_value>PLAN.md" + C + "arg_value>"
WEB_SEARCH = {"name": "web_search", "parameters": {"type": "object",
               "properties": {"query": {"type": "string"}}}}
SCHEMAS = [t["function"] for t in TOOLS] + [WEB_SEARCH]


def summary(evs) -> dict:
    return {"content": "".join(e.text for e in evs if e.kind == "content"),
            "calls": [[e.call.name, e.call.arguments] for e in evs if e.kind == "tool_call"],
            "complete": [e.complete for e in evs if e.kind == "tool_call"]}


class MarkupHold(unittest.TestCase):
    """The parser's own events - the repro needs no model (upstream PR 598: two pushes into their hold class)."""

    def parse(self, text: str, step: int = 0, call_marks: bool = False, stream: bool = True):
        p = OutputParser(thinking=False, tools=SCHEMAS, stream_tools=stream, call_marks=call_marks)
        pieces = [text[i:i + step] for i in range(0, len(text), step)] if step else [text]
        evs = [e for s in pieces for e in p.feed(s)] + p.finish()
        return p, summary(evs)

    def test_the_dead_block_beside_a_real_call_is_not_content(self):
        """Upstream's first test: prose, then the block as markup, then the structured call - the block is the
        same call written twice; the client must not render the XML beside the call it already made."""
        p, whole = self.parse(PROSE + BLOCK + REAL)
        self.assertEqual((whole["content"], whole["calls"]), (PROSE, [["web_search", {"query": "q"}]]))
        self.assertEqual(p.malformed, [DEAD_BODY])            # (the body still goes to the server's log)
        for step in (1, 3, 7):                                # (streamed one piece at a time: the same answer)
            self.assertEqual(self.parse(PROSE + BLOCK + REAL, step)[1], whole, step)

    def test_prose_after_the_block_is_released(self):
        """Upstream's second test: the reply goes on past the block - unchanged behaviour, the text still goes out
        (the block is not the reply's end, so it is the answer's text as before)."""
        text = PROSE + BLOCK + " Here is the card." + REAL
        for step in (0, 1, 5):
            _, got = self.parse(text, step)
            self.assertEqual(got["content"], PROSE + BLOCK + " Here is the card.", step)
            self.assertEqual(got["calls"], [["web_search", {"query": "q"}]], step)

    def test_the_block_alone_goes_out_as_content(self):
        """No real call follows: the block is the answer's text, as the model wrote it (the retry path)."""
        p, got = self.parse(PROSE + BLOCK)
        self.assertEqual(got["content"], PROSE + BLOCK)
        self.assertEqual(got["calls"], [])
        self.assertEqual(p.malformed, [DEAD_BODY])

    def test_the_block_ending_the_reply_goes_out_as_content(self):
        _, got = self.parse(BLOCK)
        self.assertEqual(got["content"], BLOCK)
        self.assertEqual(got["calls"], [])

    def test_two_dead_blocks_then_a_real_call_drop_both(self):
        """The degenerate turn writes the dead markup twice; a real call after it drops both - the client sees no
        XML beside the call, and the log keeps both bodies."""
        text = PROSE + BLOCK + BLOCK + REAL
        for step in (0, 1, 5):
            p, got = self.parse(text, step)
            self.assertEqual(got["content"], PROSE, step)
            self.assertEqual(got["calls"], [["web_search", {"query": "q"}]], step)
            self.assertEqual(p.malformed, [DEAD_BODY, DEAD_BODY], step)

    def test_an_announced_malformed_call_after_a_dead_block(self):
        """A call that IS announced (its name streams) and then does not parse: the held block is dropped when the
        call comes out, and the incomplete call goes out as written so far (#613's rule stands)."""
        text = PROSE + BLOCK + "<tool_call>" + BAD + T_CLOSE
        for step in (0, 1, 5):
            p, got = self.parse(text, step)
            self.assertEqual(got["content"], PROSE, step)     # (no XML beside the incomplete call)
            self.assertEqual(got["calls"], [["write", {}]], step)
            self.assertEqual(got["complete"], [False], step)
            self.assertEqual(p.malformed, [DEAD_BODY, BAD], step)

    def test_the_marks_shape_of_the_same_turn(self):
        """The Qwen4 server's shape: the call tokens arrive as the parser's marks (CALL_MARK), the block's body as
        text - the same drop, and the marks never reach the client either way."""
        text = PROSE + CALL_MARK + BLOCK_BODY + CALL_MARK_END + CALL_MARK + REAL_BODY + CALL_MARK_END
        for step in (0, 1, 3, 7):
            p, got = self.parse(text, step, call_marks=True)
            self.assertEqual(got["content"], PROSE, step)
            self.assertEqual(got["calls"], [["web_search", {"query": "q"}]], step)
            self.assertEqual(p.malformed, [DEAD_BODY], step)


class Serving(unittest.TestCase):
    """Through the server: the scripted engine's answer is the leak's shape, the call tokens as the Qwen4 pack
    writes them (special tokens the server hands to the parser as marks)."""

    def test_the_dead_block_beside_a_real_call_is_not_content(self):
        tok = Q4Tok()
        svc = Service(Scripted(tok, PROSE + "<tool_call>" + BLOCK_BODY + T_CLOSE
                               + "<tool_call>" + REAL_BODY + T_CLOSE), tok, template())
        req = {"messages": [{"role": "user", "content": "search for q"}],
               "tools": TOOLS + [{"type": "function", "function": WEB_SEARCH}],
               "reasoning_effort": "none"}
        msgs, tools, kw = openai_to_messages(req)
        ids, thinking, max_new = svc.prepare(msgs, tools, kw, 2000)
        sampling = {k: kw.get(k) for k in ("_prefill", "_blocked", "_think_resume")}
        evs = [x for kind, x in svc.run(ids, thinking, tools, max_new, sampling, threading.Event())
               if kind == "event"]
        got = summary(evs)
        self.assertEqual(got["content"], PROSE)
        self.assertEqual(got["calls"], [["web_search", {"query": "q"}]])


if __name__ == "__main__":
    unittest.main()
