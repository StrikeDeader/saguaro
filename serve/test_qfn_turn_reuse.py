"""serve/test_qfn_turn_reuse.py - PLAN-port-conv-reuse: an agent's re-rendered reply must not re-read the whole prompt.

An agent client (opencode, Hermes) sends the conversation back with our last reply in it, spelled its own way: the
reasoning_content left out, a tool call's arguments in another order, the whole thing inside a wrapper of its own.
Those tokens are not the ones this server's prompt carried, so the prompt's token prefix breaks where the reply
starts and the engine reads the whole conversation again - 48 s to the first token at 262K against 0.27 s when the
prefix holds (upstream Strata #9262 and the stacked #9363).

serve/qfn_engine.py's TurnReuse remembers one answered turn by its tokens - the prompt as sent, how many of its
last tokens were the generation prompt's, every token the engine made for the reply, and the request's messages -
and serve/server.py's prepare() puts the engine's own tokens back where the client's spelling was, when the request
carries that reply back and nothing before it moved.

The turns below are recorded shapes, not hand-made tokens: opencode's (an assistant message with no
reasoning_content, its tool-call arguments re-ordered) and Hermes' (the answer wrapped in its own tags, the
whitespace folded).  CPU only: no GPU, no real engine - the batch protocol is spoken by a fake engine behind the
real StrataEngine, as in test_qfn_finish_slot.py.
"""
import contextlib
import io
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import serve.qfn_engine as qe  # noqa: E402
from serve.frontend import ChatTemplate, openai_to_messages  # noqa: E402
from serve.qfn_engine import TurnReuse, reply_carried, reply_words  # noqa: E402
from serve.server import ByteTokenizer, Service, openai_chunks, openai_collect  # noqa: E402

# A batch slot that answers, then stops: the placement (BPLACE, BQ 1, the read's BRA), the window's tokens (BT),
# then the BDONE that ends the turn.  As in test_qfn_finish_slot.py: CPU only.
FAKE = r'''import queue, sys, threading, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1]) if "--batch" in args else 0
lines, quit_ = queue.Queue(), threading.Event()
def reader():
    for l in sys.stdin:
        l = l.strip()
        if l == "QUIT":
            quit_.set()
        elif l:
            lines.put(l)
    lines.put(None)
threading.Thread(target=reader, daemon=True).start()
print(f"INFO engine=0.1.50 batch_slots={slots}", flush=True)
print("READY 262144 stop", flush=True)
active = {}
def window():
    for b in sorted(active):
        left, produced = active[b]
        if not left:
            continue
        t = left.pop(0)
        produced += 1
        print(f"BT {b} {t}", flush=True)
        if not left:
            print(f"BDONE {b} {produced} stop 1.0", flush=True)
            del active[b]
        else:
            active[b] = [left, produced]
        time.sleep(0.01)
while not quit_.is_set():
    try:
        line = lines.get(timeout=0.02)
    except queue.Empty:
        line = ""
    if line and line.startswith("BGEN "):
        f = line.split()
        ids = [int(x) for x in f[-1].split(",")]
        free = [b for b in range(slots) if b not in active]      # the engine places (PLAN-p5-conv-identity item 5)
        slot = free[0] if free else 0
        print(f"BPLACE {slot} new none", flush=True)
        print(f"BQ {slot} 1", flush=True)
        print(f"BRA {slot} 1 prompt={len(ids)} reused=0 read_ms=5.0 wait_ms=0.0", flush=True)
        active[slot] = [[65, 66, 67, 68, 69], 0]                 # the slot writes 'A'..'E', never a stop
        continue
    if not line:
        window()
print("bye", flush=True)
'''

SYS = "You are a coding agent. Answer with the tools you have."


class ReplyWords(unittest.TestCase):
    """The comparison a re-rendered reply is measured by: two spellings of one answer agree."""

    def test_the_reasoning_is_out_and_the_whitespace_folded(self):
        shown = {"role": "assistant", "reasoning_content": "Let me think ...\n",
                 "content": "  Here  are\n the   files:  app.py \n "}
        sent = {"role": "assistant", "content": "Here are the files: app.py"}
        self.assertEqual(reply_words(shown), reply_words(sent))
        self.assertEqual(reply_words(sent), "Here are the files: app.py")

    def test_a_tool_call_s_answer_is_the_same_whatever_order_its_arguments_came_in(self):
        opencode = {"role": "assistant", "content": "",
                    "tool_calls": [{"type": "function", "id": "c1",
                                    "function": {"name": "bash", "arguments": '{"command": "ls", "workdir": "."}'}}]}
        hermes = {"role": "assistant",
                  "tool_calls": [{"function": {"name": "bash", "input": {"workdir": ".", "command": "ls"}}}]}
        self.assertEqual(reply_words(opencode), reply_words(hermes))
        self.assertEqual(reply_words(opencode), 'bash({"command": "ls", "workdir": "."})')

    def test_another_answer_does_not_agree(self):
        self.assertNotEqual(reply_words({"role": "assistant", "content": "ls"}),
                            reply_words({"role": "assistant", "content": "ls -la"}))

    def test_the_content_parts_form_reads_as_its_text(self):
        parts = {"role": "assistant", "content": [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]}
        self.assertEqual(reply_words(parts), reply_words({"role": "assistant", "content": "one two"}))

    def test_a_reply_is_carried_without_its_reasoning_and_its_calls_in_any_order(self):
        wrote = ("I need the list.</think>\n\nLet me  look.\n\n<tool_call>\n<function=bash>\n<parameter=command>\nls\n"
                 "</parameter>\n</function>\n</tool_call><|im_end|>")
        call = [{"function": {"name": "bash", "arguments": '{"command": "ls"}'}}]
        self.assertTrue(reply_carried({"content": "Let me look.", "tool_calls": call}, wrote))
        self.assertTrue(reply_carried({"content": [{"type": "text", "text": "<a:x>Let me look.</a:x>"}], "tool_calls": call}, wrote))
        self.assertFalse(reply_carried({"content": "Let me look."}, wrote))
        self.assertFalse(reply_carried({"content": "Let me see.", "tool_calls": call}, wrote))
        self.assertTrue(reply_carried({"content": None, "tool_calls": call}, "x</think><tool_call>..."))

    def test_an_edited_tool_call_is_not_carried(self):
        # (review of pr-50: only whether there were calls was compared, so an edited argument, name, count or
        # trailing word had the engine's original put back in place of the edit)
        wrote = ('<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>')
        call = [{"function": {"name": "bash", "arguments": '{"command": "ls"}'}}]
        self.assertTrue(reply_carried({"content": "", "tool_calls": call}, wrote))
        self.assertFalse(reply_carried({"content": "", "tool_calls":
                                        [{"function": {"name": "bash", "arguments": '{"command": "rm -rf /"}'}}]}, wrote))
        self.assertFalse(reply_carried({"content": "", "tool_calls":
                                        [{"function": {"name": "other", "arguments": '{"command": "ls"}'}}]}, wrote))
        self.assertFalse(reply_carried({"content": "", "tool_calls": call + call}, wrote))
        self.assertFalse(reply_carried({"content": ""}, wrote))
        self.assertFalse(reply_carried({"content": "now hurry", "tool_calls": call}, wrote + " now wait"))
        # the arg_key spelling, arguments re-ordered, and two calls sent back in the other order
        wrote2 = ('<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>'
                  '<arg_key>days</arg_key><arg_value>2</arg_value></tool_call>')
        self.assertTrue(reply_carried({"content": "", "tool_calls":
                                       [{"function": {"name": "get_weather", "arguments": '{"days": 2, "city": "Paris"}'}}]},
                                      wrote2))
        self.assertFalse(reply_carried({"content": "", "tool_calls":
                                        [{"function": {"name": "get_weather", "arguments": '{"days": "Paris", "city": "2"}'}}]},
                                       wrote2))

    def test_whitespace_folding_keeps_word_boundaries_and_the_stop_tag_is_no_word(self):
        self.assertFalse(reply_carried({"content": "one two"}, "onetwo"))
        self.assertFalse(reply_carried({"content": "onetwo"}, "one two"))
        self.assertTrue(reply_carried({"content": "answer"}, "answer< |im_end|>"))
        self.assertTrue(reply_carried({"content": "answer"}, "< |think|>reason< |/think|>answer"))

    def test_a_think_block_quoted_inside_the_answer_is_the_reasoning(self):
        self.assertEqual(reply_words({"role": "assistant", "content": "<think>work</think>done"}),
                         reply_words({"role": "assistant", "content": "done"}))


class TurnReuseRule(unittest.TestCase):
    """The splice rule on its own: what goes back in, and what falls back to the client's own prompt."""

    def setUp(self):
        self.turns = TurnReuse()
        # one answered turn: a prompt of 12 tokens whose last 2 are the generation prompt's, and 4 the engine wrote
        self.messages1 = [{"role": "system", "content": SYS}, {"role": "user", "content": "list the files"}]
        self.ids1 = list(range(100, 112))
        self.gen1 = list(range(200, 204))
        self.turns.remember(self.ids1, self.gen1, 2, self.messages1)
        # the next request: the same history, the reply carried back (spelled its own way), and a new turn
        self.messages2 = self.messages1 + [{"role": "assistant", "content": "app.py\nREADME.md"},
                                           {"role": "user", "content": "thanks"}]
        self.head = list(range(100, 112)) + list(range(300, 320))     # the history and the reply's own spelling
        self.prompt = self.head + list(range(400, 410))               # ... and the new turn after it

    def test_the_engine_s_own_tokens_go_back_in(self):
        out, written = self.turns.splice(self.messages2, self.prompt, self.head, 2)
        self.assertEqual(out, self.ids1 + self.gen1 + self.prompt[len(self.head):])
        self.assertEqual(written, len(self.gen1))            # (the figure the splice line prints: the reply's own)
        self.assertEqual(self.turns.figures()["hits"], 1)

    def test_the_injected_tokens_are_exactly_what_the_engine_generated(self):
        out = self.turns.splice(self.messages2, self.prompt, self.head, 2)[0]
        self.assertEqual(out[len(self.ids1):len(self.ids1) + len(self.gen1)], self.gen1)

    def test_an_edited_reply_is_not_spliced_when_the_text_is_checked(self):
        # (review of pr-50: with text() the guard compares the reply; without it, as before, the list alone decides)
        text = lambda ids: "app.py\nREADME.md"          # noqa: E731
        out, written = self.turns.splice(self.messages2, self.prompt, self.head, 2, text=text)
        self.assertEqual(out, self.ids1 + self.gen1 + self.prompt[len(self.head):])
        edited = self.messages1 + [{"role": "assistant", "content": "app.py\nREADME.txt"},
                                   {"role": "user", "content": "thanks"}]
        self.assertIsNone(self.turns.splice(edited, self.prompt, self.head, 2, text=text))
        self.assertEqual(self.turns.figures()["missed"].get("the reply was edited"), 1)

    def test_a_history_that_moved_before_the_reply_falls_back(self):
        moved = [{"role": "system", "content": "You are a different agent."}] + self.messages1[1:]
        moved = moved + self.messages2[2:]
        self.assertIsNone(self.turns.splice(moved, self.prompt, self.head, 2))
        self.assertEqual(self.turns.figures()["missed"].get("the history moved"), 1)

    def test_a_message_that_is_no_reply_falls_back(self):
        other = self.messages1 + [{"role": "tool", "content": "app.py"}, {"role": "user", "content": "thanks"}]
        self.assertIsNone(self.turns.splice(other, self.prompt, self.head, 2))
        self.assertEqual(self.turns.figures()["missed"].get("no reply carried back"), 1)

    def test_a_prompt_that_does_not_split_where_the_messages_do_falls_back(self):
        self.assertIsNone(self.turns.splice(self.messages2, self.prompt, self.head + [777], 2))   # not a start of it
        self.assertIsNone(self.turns.splice(self.messages2, self.head, self.head, 2))   # nothing left after the reply
        self.assertEqual(self.turns.figures()["missed"].get("the prompt does not split"), 2)

    def test_a_side_request_s_turn_does_not_hide_the_chat_s(self):
        self.turns.remember([900, 901], [902], 1, [{"role": "user", "content": "a title, please"}])
        out = self.turns.splice(self.messages2, self.prompt, self.head, 2)[0]
        self.assertEqual(out, self.ids1 + self.gen1 + self.prompt[len(self.head):])

    def test_a_record_from_earlier_in_the_chat_is_passed_over(self):
        # the chat moved on two turns since: the reply carried back is not the one right after the remembered
        # history, so splicing at it would drop what came between
        later = self.messages1 + [{"role": "assistant", "content": "app.py"},
                                  {"role": "user", "content": "and the tests?"},
                                  {"role": "assistant", "content": "all green"},
                                  {"role": "user", "content": "thanks"}]
        self.assertIsNone(self.turns.splice(later, self.prompt, self.head, 4))
        self.assertEqual(self.turns.figures()["missed"].get("not the last turn"), 1)

    def test_a_multi_segment_answer_splices_from_the_original_prompt_s_length(self):
        # (REVIEW-RESULT M2: an answer cut into segments - a fair slice, a thinking budget's close - is remembered by
        # the LAST segment's call, whose prompt is the original plus what the earlier segments wrote.  The boundary
        # is the original prompt's length less the generation tail - remember is told it (hist) - not one the
        # extended ids name: the generation prompt is no longer at their end.  A fresh ring: the cut segments
        # remember nothing, so the resumed call's record is the turn's only one.)
        turns = TurnReuse()
        produced = list(range(500, 505))                      # what the earlier segment wrote
        turns.remember(self.ids1 + produced, self.gen1, 2, self.messages1, hist=len(self.ids1))
        out, written = turns.splice(self.messages2, self.prompt, self.head, 2)
        self.assertEqual(out, self.ids1 + produced + self.gen1 + self.prompt[len(self.head):])
        self.assertEqual(written, len(self.gen1))
        self.assertEqual(turns.figures()["hits"], 1)

    def test_a_resumed_call_remembered_without_its_boundary_falls_back(self):
        # the stale boundary M2 describes: the generation tail measured at the END of the extended prompt puts the
        # history check past where the client's spelling starts - the record is refused and the turn re-reads
        turns = TurnReuse()
        produced = list(range(500, 505))
        turns.remember(self.ids1 + produced, self.gen1, 2, self.messages1)   # (no hist: the stale way)
        self.assertIsNone(turns.splice(self.messages2, self.prompt, self.head, 2))
        self.assertEqual(turns.figures()["missed"].get("the history moved"), 1)

    def test_a_verbatim_client_is_not_counted_as_a_hit(self):
        # (REVIEW-RESULT L3: a client that sends the engine's own tokens back unchanged - head is exactly the
        # record's prompt plus its reply - gets the prompt it already had.  The splice changes nothing, prepare
        # keeps the prompt as it is, and the turn is not a hit.)
        turns = TurnReuse()
        turns.remember(self.ids1, self.gen1, 2, self.messages1)
        head = self.ids1 + self.gen1                       # the client kept the engine's own tokens
        prompt = head + list(range(400, 410))              # ... and a new turn after them
        out, written = turns.splice(self.messages2, prompt, head, 2)
        self.assertEqual(out, prompt)                      # the prompt as it was - nothing spliced in
        self.assertEqual(written, len(self.gen1))
        self.assertEqual(turns.figures()["hits"], 0)

    def test_nothing_remembered_falls_back(self):
        turns = TurnReuse()
        self.assertFalse(turns.ready())
        self.assertIsNone(turns.splice(self.messages2, self.prompt, self.head, 2))
        self.assertEqual(turns.figures()["missed"].get("nothing remembered"), 1)

    def test_a_turn_is_not_remembered_without_all_of_it(self):
        turns = TurnReuse()
        for args in (([], self.gen1, 2, self.messages1), (self.ids1, [], 2, self.messages1),
                     (self.ids1, self.gen1, 2, [])):
            turns.remember(*args)
        self.assertFalse(turns.ready())

    def test_forget_empties_it(self):
        self.turns.forget()
        self.assertFalse(self.turns.ready())
        self.assertIsNone(self.turns.splice(self.messages2, self.prompt, self.head, 2))

    def test_the_ring_keeps_only_its_last(self):
        turns = TurnReuse(keep=2)
        for i in range(5):
            turns.remember([i], [i + 10], 0, [{"role": "user", "content": str(i)}])
        self.assertEqual(turns.figures()["kept"], 2)


class StubEngine:
    """An engine with a TurnReuse and nothing else prepare() needs."""

    def __init__(self):
        self.turn_reuse = TurnReuse()
        self.max_context = 262144


class NoTurnsEngine:
    """An engine without a turn log - every engine but the qfn one (REVIEW-RESULT N1)."""

    max_context = 262144


class PrepareSplices(unittest.TestCase):
    """The real Service.prepare(), over the real Qwen template and the byte tokenizer: the turn an agent client
    sends back is answered with the engine's own tokens, and the prompt's prefix holds to its last one."""

    def setUp(self):
        self.tok = ByteTokenizer()
        self.svc = Service(StubEngine(), self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.engine_kind = "qfn"

    def _turn1(self, reply, tools=None):
        """One answered turn, remembered as the engine would remember it. -> the request's messages."""
        body = {"messages": [{"role": "system", "content": SYS},
                             {"role": "user", "content": "list the files in this folder"}], "max_tokens": 32000}
        msgs, schemas, kw = openai_to_messages(body)
        ids, thinking, max_new = self.svc.prepare(msgs, schemas, kw, 32000)
        tail = len(ids) - len(self.svc.render_ids(msgs, schemas, {**kw, "add_generation_prompt": False}, ""))
        gen = self.tok.encode(reply)
        self.svc.engine.turn_reuse.remember(ids, gen, tail, msgs)
        return msgs, ids, gen

    def _turn2(self, msgs1, back, question="thanks"):
        msgs = msgs1 + [back, {"role": "user", "content": question}]
        ids, thinking, max_new = self.svc.prepare(msgs, None, {}, 32000)
        return msgs, ids

    def test_opencode_s_turn_comes_back_with_the_engine_s_own_tokens(self):
        # opencode: no reasoning_content, the tool call's arguments in another order
        msgs1, ids1, gen1 = self._turn1("app.py\nREADME.md")
        back = {"role": "assistant", "content": "app.py\nREADME.md"}
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            msgs2, ids2 = self._turn2(msgs1, back)
        # the line the card test watches: its second figure is the reply's own token count, not the prompt's
        self.assertIn(f"for the {len(gen1)} the engine wrote", said.getvalue())
        self.assertEqual(self.svc.engine.turn_reuse.figures()["hits"], 1)
        self.assertEqual(ids2[:len(ids1) + len(gen1)], ids1 + gen1)          # the engine's own tokens, in order
        self.assertNotEqual(ids2, self.svc.render_ids(msgs2, None, {}))      # ... and not the client's spelling

    def test_hermes_wraps_the_answer_and_folds_its_whitespace(self):
        msgs1, ids1, gen1 = self._turn1("Here are the files:  app.py  and  README.md")
        back = {"role": "assistant", "content": "<hermes:answer>Here are the files: app.py and README.md"
                                              "</hermes:answer>"}
        msgs2, ids2 = self._turn2(msgs1, back)
        self.assertEqual(self.svc.engine.turn_reuse.figures()["hits"], 1)
        self.assertEqual(ids2[:len(ids1) + len(gen1)], ids1 + gen1)

    def test_a_client_that_respells_every_reply_is_recognised_every_turn(self):
        # turn 3's prompt spells the first reply the client's way again: compared with turn 2's prompt as sent (the
        # engine's own tokens in it), its history looked moved, and every other turn was read again
        msgs, ids, gen = self._turn1("one  two")
        for n, (said, back) in enumerate((("three   four", "three four"), ("five    six", "five six")), 1):
            prev = "one two" if n == 1 else "three four"
            msgs = msgs + [{"role": "assistant", "content": prev}, {"role": "user", "content": f"go on {n}"}]
            kw = {}
            ids2, _, _ = self.svc.prepare(msgs, None, kw, 32000)
            self.assertEqual(self.svc.engine.turn_reuse.figures()["hits"], n)
            self.assertEqual(ids2[:len(ids) + len(gen)], ids + gen)
            ids, gen = ids2, self.tok.encode(said)
            self.svc.engine.turn_reuse.remember(ids, gen, kw["_gen_tail"], kw["_turn"])
        # the last reply edited: it stays as the client wrote it, and the earlier ones keep the engine's tokens
        edited = msgs + [{"role": "assistant", "content": "five seven"}, {"role": "user", "content": "go on 3"}]
        ids3, _, _ = self.svc.prepare(edited, None, {}, 32000)
        keep = len(ids) - kw["_gen_tail"]
        self.assertEqual(ids3[:keep], ids[:keep])
        self.assertIn("five seven", self.tok.decode(ids3))
        self.assertNotIn("five    six", self.tok.decode(ids3))
        self.assertEqual(self.svc.engine.turn_reuse.figures()["hits"], 2)
        # that turn was not remembered (a call cut in pieces): the one after it still keeps the turns before
        later = edited + [{"role": "assistant", "content": "eight"}, {"role": "user", "content": "go on 4"}]
        ids4, _, _ = self.svc.prepare(later, None, {}, 32000)
        self.assertEqual(ids4[:keep], ids[:keep])
        self.assertIn("eight", self.tok.decode(ids4))
        # a resumed call that does not say where it went on from is not remembered: its earlier part would be lost
        kept = self.svc.engine.turn_reuse.figures()["kept"]
        self.svc.engine.turn_reuse.remember(ids + [1, 2, 3], gen, kw["_gen_tail"], kw["_turn"])
        self.assertEqual(self.svc.engine.turn_reuse.figures()["kept"], kept)
        self.svc.engine.turn_reuse.remember(ids + [1, 2, 3], gen, kw["_gen_tail"], kw["_turn"], len(ids))
        self.assertEqual(self.svc.engine.turn_reuse.ring[-1]["ids"], ids + [1, 2, 3])

    def test_a_reply_the_client_edited_stays_edited(self):
        msgs1, ids1, gen1 = self._turn1("The port is 8080. Restart the service.")
        for back in ("The port is 9090. Restart the service.", "The port is 8080. Restart the service. Then wait.", ""):
            msgs2, ids2 = self._turn2(msgs1, {"role": "assistant", "content": back})
            self.assertEqual(ids2, self.svc.render_ids(msgs2, None, {}), back)
        self.assertEqual(self.svc.engine.turn_reuse.figures()["hits"], 0)
        self.assertEqual(self.svc.engine.turn_reuse.figures()["missed"].get("the reply was edited"), 3)

    def test_a_chat_that_ends_on_the_user_s_own_question_pays_nothing(self):
        ids, _, _ = self.svc.prepare([{"role": "user", "content": "hi"}], None, {}, 64)
        self.assertFalse(self.svc.engine.turn_reuse.ready())
        self.svc.engine.turn_reuse.remember(ids, [7, 8], 1, [{"role": "user", "content": "hi"}])
        msgs = [{"role": "user", "content": "hi"}, {"role": "user", "content": "again"}]
        again, _, _ = self.svc.prepare(msgs, None, {}, 64)
        self.assertEqual(self.svc.engine.turn_reuse.figures()["hits"], 0)
        self.assertEqual(again, self.svc.render_ids(msgs, None, {}))

    def test_a_history_the_client_edited_falls_back_to_its_own_prompt(self):
        msgs1, ids1, gen1 = self._turn1("app.py")
        msgs2, ids2 = self._turn2(msgs1, {"role": "assistant", "content": "app.py"})
        self.assertEqual(self.svc.engine.turn_reuse.figures()["hits"], 1)
        edited = [{"role": "system", "content": "You are a different agent."}] + msgs1[1:]
        edited = edited + [{"role": "assistant", "content": "app.py"}, {"role": "user", "content": "thanks"}]
        ids3, _, _ = self.svc.prepare(edited, None, {}, 32000)
        self.assertEqual(self.svc.engine.turn_reuse.figures()["hits"], 1)         # ... no second hit
        self.assertEqual(ids3, self.svc.render_ids(edited, None, {}))

    def test_the_messages_ride_on_to_the_engine(self):
        msgs1, _, _ = self._turn1("app.py")
        msgs2, _ = self._turn2(msgs1, {"role": "assistant", "content": "app.py"})
        self.assertEqual(self.svc.engine.turn_reuse.ring[-1]["messages"], msgs1)   # what prepare() rendered, and when

    def test_an_engine_without_a_turn_log_carries_no_turn_key(self):
        # (REVIEW-RESULT N1: the feature-OFF path is unchanged - a non-qfn engine's request carries no "_turn"
        #  key at all, so nothing about it differs from before the feature was ported)
        svc = Service(NoTurnsEngine(), self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        msgs, schemas, kw = openai_to_messages({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 32000})
        svc.prepare(msgs, schemas, kw, 32000)
        self.assertNotIn("_turn", kw)


class QfnTok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {}


class EngineRemembers(unittest.TestCase):
    """The real StrataEngine, behind a fake engine that speaks the batch protocol: a turn answered by a slot is
    remembered by its tokens, and the next request of that conversation splices."""

    def _engine(self):
        tmp = tempfile.TemporaryDirectory()
        script = Path(tmp.name) / "fake_strata.py"
        script.write_text(FAKE, encoding="utf-8")
        real = qe.subprocess.Popen
        with mock.patch.object(qe.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            engine = qe.StrataEngine("strata", ["--batch", "2"])
        return engine, tmp

    def test_a_turn_a_slot_answered_is_remembered_and_the_next_one_splices(self):
        engine, tmp = self._engine()
        tok = QfnTok()
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.engine_kind = "qfn"
        svc.fifo.set_capacity(2)
        try:
            with engine.slot_cv:
                engine.slot_busy[0] = True          # not alone: the request goes to a batch slot, not the main context
            body = {"messages": [{"role": "system", "content": SYS},
                                 {"role": "user", "content": "list the files"}], "max_tokens": 32000}
            msgs, schemas, kw = openai_to_messages(body)
            ids, thinking, max_new = svc.prepare(msgs, schemas, kw, 32000)
            self.assertFalse(engine.turn_reuse.ready())               # nothing remembered before the first turn
            self.assertEqual(kw.get("_turn"), msgs)               # (the handler rides it on to the engine as it does)
            body = {**body, "_turn": kw.get("_turn"), "_gen_tail": kw.get("_gen_tail")}
            out = openai_collect(openai_chunks(svc, body, ids, thinking, schemas, max_new, threading.Event()))
            said = out["choices"][0]["message"]
            self.assertEqual(said.get("content") or said.get("reasoning_content"), "ABCDE")   # the slot's BT 65..69
            self.assertTrue(engine.turn_reuse.ready())                # ... and the turn is remembered
            self.assertEqual(engine.turn_reuse.figures()["kept"], 1)
            rec = engine.turn_reuse.ring[-1]
            self.assertEqual(rec["ids"], ids)                    # the prompt as it was sent
            self.assertEqual(rec["gen"], [65, 66, 67, 68, 69])   # every token the slot wrote
            # the client sends it back re-rendered: no reasoning, the whitespace folded
            back = {"role": "assistant", "content": "ABCDE"}
            msgs2 = msgs + [back, {"role": "user", "content": "thanks"}]
            ids2, thinking2, max_new2 = svc.prepare(msgs2, schemas, {}, 32000)
            self.assertEqual(engine.turn_reuse.figures()["hits"], 1)
            rec = list(engine.turn_reuse.ring[-1]["ids"])
            self.assertEqual(ids2[:len(rec)], rec)               # the remembered prompt, token for token
        finally:
            try:
                engine.unload()
            except Exception:
                pass
            tmp.cleanup()

    def test_a_resumed_call_is_remembered_from_the_original_prompt_s_length(self):
        # (REVIEW-RESULT M2: a call that goes on after an earlier segment - a fair slice, a thinking budget's close -
        # is remembered by the prompt it ran on, the original plus what the segment before wrote.  The server names
        # the original's length (_resumed_sampling's hist -> _turn_hist), and the record's boundary is that less the
        # generation tail: measured at the extended prompt's end it would overestimate by the earlier segment.)
        engine, tmp = self._engine()
        tok = QfnTok()
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.engine_kind = "qfn"
        try:
            with engine.slot_cv:
                engine.slot_busy[0] = True          # not alone: the request goes to a batch slot, not the main context
            body = {"messages": [{"role": "system", "content": SYS},
                                 {"role": "user", "content": "list the files"}], "max_tokens": 32000}
            msgs, schemas, kw = openai_to_messages(body)
            ids, thinking, max_new = svc.prepare(msgs, schemas, kw, 32000)
            produced = [10, 11, 12]                 # what an earlier segment of the answer wrote
            smp = {"_turn": msgs, "_gen_tail": kw.get("_gen_tail"), "_turn_hist": len(ids)}
            list(engine.generate(ids + produced, 32000, smp, threading.Event()))
            rec = engine.turn_reuse.ring[-1]
            self.assertEqual(rec["ids"], ids + produced)               # the prompt the call ran on
            self.assertEqual(len(rec["asked"]), len(ids) - (kw.get("_gen_tail") or 0))   # the original's length less the tail
            self.assertEqual(rec["gen"], [65, 66, 67, 68, 69])         # this call's own tokens
        finally:
            try:
                engine.unload()
            except Exception:
                pass
            tmp.cleanup()

    def test_a_restart_empties_the_records(self):
        engine, tmp = self._engine()
        try:
            engine.turn_reuse.remember([1, 2], [3], 0, [{"role": "user", "content": "hi"}])
            self.assertTrue(engine.turn_reuse.ready())
            # (REVIEW-RESULT N2: restart the engine for real - restart() ends the process and runs __init__ again,
            #  which empties the records: a new engine process holds nothing, so there is nothing to reuse.  The
            #  fake engine's Popen is re-applied for the restart's respawn, as it was for the first start.)
            script = Path(tmp.name) / "fake_strata.py"
            real = qe.subprocess.Popen
            with mock.patch.object(qe.subprocess, "Popen",
                                   lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
                engine.restart()
            self.assertFalse(engine.turn_reuse.ready())
            self.assertEqual(engine.turn_reuse.figures()["kept"], 0)
        finally:
            try:
                engine.unload()
            except Exception:
                pass
            tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
