"""serve/test_loop_guard.py - the loop guard (serve/loop_guard.py): what it calls a loop and what not, and what the
server does with one - against engines that continue an answer from wherever the prompt says it got to.

    python -m unittest serve.test_loop_guard -v
"""
from __future__ import annotations

import itertools
import json
import os
import random
import re
import sys
import threading
import unittest
from unittest import mock
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import loop_guard as LG  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (IM_END, LOOP_STOP_NOTE, THINK_NOTE, THINK_RESTARTS, THINK_STOP_NOTE, ByteTokenizer, Service, apply_server_env, check_request_sampling,  # noqa: E402
                          loop_guard_setting, serve)

ROOT = Path(__file__).resolve().parents[1]


class Words:
    """A stand-in for a BPE vocabulary: a word with its leading space, a run of punctuation or of white space."""
    PIECE = re.compile(r" ?\w+| ?[^\w\s]+|\s+")

    def __init__(self):
        self.ids: dict[str, int] = {}

    def __call__(self, text: str) -> list[int]:
        return [self.ids.setdefault(p, len(self.ids)) for p in self.PIECE.findall(text)]


def first_loop(ids):
    """(index of the token at which the detector fires, Loop) or None."""
    det = LG.LoopDetector()
    for i, t in enumerate(ids):
        loop = det.push(t)
        if loop is not None:
            return i, loop
    return None


def numbers_table(rows):
    return "| id | name | score | city |\n|---|---|---|---|\n" + "".join(
        f"| {i} | user{i * 7 % 13} | {(i * 37) % 100} | city{i % 5} |\n" for i in range(rows))


LONG_BLOCK = " ".join(random.Random(11).choices(   # a plan of several hundred tokens (Maya-S thought one 4 times)
    "check the metric logs then the deploy diff and the gc pauses before the p99 of each host".split(), k=600)) + "\n"

LEGIT = {
    "markdown table": numbers_table(60),
    "a long block twice": "Draft:\n" + LONG_BLOCK + "Final:\n" + LONG_BLOCK + "Done.",
    "JSON array": json.dumps(list(range(300))),
    "JSON objects": json.dumps([{"id": i, "name": f"item {i}", "tags": ["a", "b"], "price": i * 3}
                                for i in range(40)], indent=2),
    "one function name": "".join(f"result = process_item(items[{i}], options)\n" for i in range(80)),
    "similar code lines": "".join(f"    x[{i}] = a[{i}] * w[{i % 4}] + b[{i}];\n" for i in range(64)),
    "a block twice": ("def area(r):\n    \"\"\"The area of a circle of radius r.\"\"\"\n    return 3.14159 * r * r\n\n"
                      * 2) + "print(area(2))\n",
    "a short line three times": "Hello there, world!\n" * 3 + "Done.",
    "a short row of zeros": "board = [" + ", ".join(["0"] * 30) + "]\n",
    "prose": " ".join(random.Random(7).choices(
        "the a model token answer loop guard server engine test of to and in on with for is are was".split(), k=3000)),
}

ACTION_STUBS = "\n\n".join([          # PolyStrata #674's stuck-on-stubs thinking: short prose lines again and again
    "Let me run.", "Let me write it.", "Executing now.", "Let me do it.",
    "I'll run the debug command.", "Let me write it.", "OK.", "Let me execute.",
    "Let me do it.", "I'll run.", "Writing the command.", "Let me execute.",
    "OK.", "Let me do it.", "I'll run the debug.", "Let me write it.",
    "Executing.", "Let me do it.", "OK.", "Let me run the command.",
])


class Detection(unittest.TestCase):
    def test_real_loops_fire(self):
        w = Words()
        cases = {   # text before the loop, the block, at least how many copies there are
            "number sequence": ("The values are: ", "1017, 245, 26, 100, 47, 187, ", 40),
            "sentence in thinking": ("Let me think. ", "Wait, I should double-check the second step again. ", 20),
            "paragraph": ("Summary:\n", "- Also: logging added to a path that previously short-circuited (e.g., "
                                        "cached response now logs and populates cache differently)\n", 10),
            "code block": ("```python\n", "def step(state):\n    state.count += 1\n    if state.count > 10:\n"
                                          "        state.reset()\n    return state\n\n", 10),
            "one token": ("Result: ", "0 ", 300),
            "a long plan in thinking": ("Let me plan. ", LONG_BLOCK, 3),
        }
        for name, (head, block, n) in cases.items():
            with self.subTest(name):
                h, b = w(head), w(block)
                ids = h + b * n
                got = first_loop(ids)
                self.assertIsNotNone(got, name)
                at, loop = got
                p = len(b)
                period = p if p >= LG.P_MIN else p * -(-LG.P_MIN // p)    # (a short one as its multiple)
                self.assertEqual(loop.period, period)
                reps = LG.REPS_SHORT if period < LG.SHORT_BELOW else LG.REPS_LONG
                copies = max(reps, -(-LG.MIN_SPAN // period))
                # it fires on the last token of the copies it needs, and not before
                self.assertLessEqual(at + 1 - len(h), copies * period + period)
                self.assertGreaterEqual(loop.copies, reps)
                self.assertGreaterEqual(loop.repeats + loop.period, LG.MIN_SPAN)

    def test_legit_repetition_does_not_fire(self):
        for name, text in LEGIT.items():
            with self.subTest(name):
                self.assertIsNone(first_loop(Words()(text)), name)
        # byte by byte too (the tests' tokenizer below), the harder case: a byte block is longer in tokens
        for name, text in LEGIT.items():
            if name != "prose":
                with self.subTest(name + " (bytes)"):
                    self.assertIsNone(first_loop(list(text.encode())), name)

    def test_hold_covers_the_repeats(self):
        w = Words()
        head, block = w("Here we go:\n"), w("alpha beta gamma delta epsilon zeta eta theta iota kappa ")
        det, held = LG.LoopDetector(), []
        for t in head + block * 12:
            loop = det.push(t)
            if loop is not None:
                # everything that is dropped was still held back a token earlier
                self.assertGreaterEqual(det.hold, loop.repeats)
                break
            held.append(det.hold)
        self.assertIsNotNone(loop)
        self.assertEqual(held[:len(head) + len(block)], [0] * (len(head) + len(block)))   # nothing repeats yet
        prose = Words()(LEGIT["prose"])
        det = LG.LoopDetector()
        holds = [det.push(t) or det.hold for t in prose]
        # ordinary text: hardly held at all (this prose draws on 22 words, so a 2048-token window finds a few more
        # chance runs of a token or two than 400 did: 2.01 against 1.9; recorded answers hold back the same)
        self.assertLess(sum(holds) / len(holds), 2.5)

    def test_reset_keeps_checking(self):
        w = Words()
        block = w("one two three four five six seven eight nine ten eleven twelve ")
        det = LG.LoopDetector()
        ids = w("start\n") + block * 9
        loops = [det.push(t) for t in ids]
        self.assertIsNotNone(loops[-1])
        kept = ids[:len(ids) - loops[-1].repeats]
        det.reset(kept)
        self.assertEqual(det.hold, 0)
        self.assertTrue(any(det.push(t) for t in block * 9))       # the same loop again is seen again
        # what is kept may end in copies that were already sent: a new loop still needs copies of its own
        det.reset(ids[:-1])
        firsts = [i for i, t in enumerate(block * 9) if det.push(t)]
        self.assertTrue(firsts)
        self.assertGreaterEqual(firsts[0] + 1, 3 * len(block))


class Policy(unittest.TestCase):
    def loop_ids(self, n=12):
        return list(range(100, 100 + 20)) * n

    def fire(self, g, ids):
        for t in ids:
            act = g.push(t)
            if act is not None:
                return act
        return None

    def test_answer_penalty_then_stop(self):
        g = LG.LoopGuard()
        a1 = self.fire(g, self.loop_ids())
        self.assertEqual((a1.kind, a1.where, a1.period), (LG.PENALTY, "answer", 20))
        g.resume(list(range(100, 120)), a1)
        a2 = self.fire(g, self.loop_ids())
        self.assertEqual(a2.kind, LG.STOP)

    def test_thinking_penalties_then_close_then_stop(self):
        g = LG.LoopGuard(think_end=7, in_think=True)
        for _ in range(LG.THINK_PENALTIES):                         # the penalty first, twice
            a = self.fire(g, self.loop_ids())
            self.assertEqual((a.kind, a.where), (LG.PENALTY, "thinking"))
            g.resume([], a)
        a2 = self.fire(g, self.loop_ids())
        self.assertEqual((a2.kind, a2.where), (LG.CLOSE_THINKING, "thinking"))
        g.resume([7], a2)
        self.assertFalse(g.in_think)
        a3 = self.fire(g, self.loop_ids())
        self.assertEqual((a3.kind, a3.where), (LG.STOP, "answer"))  # the fourth in all

    def test_never_a_stop_while_thinking(self):
        g = LG.LoopGuard(think_end=7, in_think=True)
        kinds = []
        for _ in range(6):
            a = self.fire(g, self.loop_ids(20))
            kinds.append(a.kind)
            if a.kind == LG.CLOSE_THINKING:
                break
            g.resume([], a)
        self.assertEqual(kinds, [LG.PENALTY] * LG.THINK_PENALTIES + [LG.CLOSE_THINKING])

    def test_thinking_needs_more_copies(self):
        ids = list(range(100, 140)) * 3 + [5] * 50                  # a 40-token block 3 times: a loop in the answer
        self.assertIsNotNone(self.fire(LG.LoopGuard(), ids))
        self.assertIsNone(self.fire(LG.LoopGuard(think_end=7, in_think=True), ids))   # not yet in the thinking
        self.assertIsNotNone(self.fire(LG.LoopGuard(think_end=7, in_think=True), list(range(100, 140)) * 6))

    def test_the_hold_is_bounded(self):
        g = LG.LoopGuard()
        block = list(range(200, 200 + 500))                         # a 500-token block written again
        for t in block + block[:400]:
            self.assertIsNone(g.push(t))
            self.assertLessEqual(g.hold, LG.HOLD_MAX)
        self.assertEqual(g.hold, LG.HOLD_MAX)                       # (the detector's own run: 400)
        self.assertEqual(g.det.hold, 400)

    def test_a_loop_in_the_answer_after_one_in_the_thinking(self):
        g = LG.LoopGuard(think_end=7, in_think=True)
        g.resume([], self.fire(g, self.loop_ids()))
        self.assertIsNone(g.push(7))                                # the model closes its thinking itself
        a2 = self.fire(g, self.loop_ids())
        self.assertEqual((a2.kind, a2.where), (LG.PENALTY, "answer"))   # the answer's first: a penalty
        g.resume([], a2)
        self.assertEqual(self.fire(g, self.loop_ids()).kind, LG.STOP)   # the answer's second

    def test_no_thinking_token_no_thinking_close(self):
        g = LG.LoopGuard(think_end=None, in_think=True)            # (a model without one: the answer's rules)
        g.resume([], self.fire(g, self.loop_ids()))
        self.assertEqual(self.fire(g, self.loop_ids()).kind, LG.STOP)

    def test_sampling(self):
        g = LG.LoopGuard()
        base = {"temperature": 0, "top_k": 20}
        self.assertIs(g.sampling(base, 0, 500)[0], base)            # before a loop: the request's own, as it is
        self.assertEqual(g.sampling(base, 0, 500)[1], 500)
        act = self.fire(g, self.loop_ids())
        kept = list(range(1000))
        g.resume(kept, act)
        smp, n = g.sampling(base, len(kept), 5000)
        self.assertEqual(smp, {"temperature": 0, "top_k": 20, "repetition_penalty": LG.LOOP_PENALTY,
                               "penalty_last_n": LG.PENALTY_MIN_N})
        self.assertEqual(n, 2 * 20 + LG.PENALTY_EXTRA)
        self.assertEqual(base, {"temperature": 0, "top_k": 20})    # (not changed in place)
        self.assertEqual(g.sampling(base, len(kept), 10)[1], 10)   # never past what is left
        self.assertIs(g.sampling(base, len(kept) + n, 500)[0], base)   # the window over: the request's own
        # a request's own stronger penalty or longer window stays
        smp, _ = g.sampling({"repetition_penalty": 1.3, "penalty_last_n": -1}, len(kept), 5000)
        self.assertEqual((smp["repetition_penalty"], smp["penalty_last_n"]), (1.3, -1))
        smp, _ = g.sampling({"penalty_last_n": 0}, len(kept), 5000)   # "no penalties": the guard's own window
        self.assertEqual(smp["penalty_last_n"], LG.PENALTY_MIN_N)
        self.assertEqual(LG.penalty_window(300), 600)


class Hesitation(unittest.TestCase):
    """The short-prose-line hesitation score (PolyStrata #674's idea, MIT): stubs written again and again in the
    thinking close it through the guard's own close-thinking path, with nothing dropped and no penalty.  The score
    side is PolyStrata's heuristic as ported; the false-fire side is what normal thinking, code, JSON and lists do
    to it - the score is off by default (the integration's flip), and when on, this class pins that they never
    fire it."""

    NORMAL = {   # thinking that is normal: varied lines, a plan as a list, code, JSON, a table, short but new lines
        "reasoning that varies its lines": (
            "The module is offline, so the first thing to check is whether the service is running at all.\n"
            "I recall the deploy yesterday touched the health check endpoint, and the metrics panel went quiet\n"
            "right after it - that ordering is worth following before I conclude anything else.\n"
            "Hmm.\n"
            "Let me look at the service logs first; if the unit failed to start, the journal will say so in\n"
            "one line and I can stop guessing.\n"
            "The last change was a config edit, so I should diff it against the backup the installer keeps.\n"
            "If the diff is clean, the next suspect is the port: something else may hold 8080 now.\n"),
        "a plan as a numbered list": "".join(f"{i}. Read the report section {i} and note what it says\n"
                                             for i in range(1, 20)),
        "a plan as bullets": "".join(f"- check the {w} then record the result\n"
                                     for w in ("logs", "config", "ports", "units") * 5),
        "code in a fence": "```python\n" + "".join(f"result = process_item(items[{i}], options)\n"
                                                   for i in range(16)) + "```\n",
        "a JSON draft": json.dumps([{"id": i, "name": f"item {i}", "tags": ["a", "b"], "price": i * 3}
                                    for i in range(20)], indent=2),
        "a markdown table": numbers_table(20),
        "short lines that all differ": "\n".join(f"Step {i}: the term at {i} is {i * i % 97}." for i in range(20)),
        "an answer to the user": "Here are the numbers you asked for:\n1017, 245, 26, 100, 47, 187.\n",
    }

    def test_stub_loops_score_past_the_threshold(self):
        for text in (ACTION_STUBS, "Wait.\n" * 16, "OK.\nWait.\nHmm.\n" * 8):
            with self.subTest(text=text[:24]):
                self.assertGreaterEqual(LG.hesitation_score(text), LG.HES_THRESHOLD)

    def test_structured_text_scores_nothing(self):
        cases = {
            "a numbered plan": "\n".join(f"{i}. Check the build" for i in range(1, 25)),
            "plus bullets": "+ Repeat the baseline test\n+ Record the baseline results\n" * 9,
            "JSON strings": '[\n' + '"Wait.",\n' * 24 + '"OK."\n]',
            "JSON literals": "[\n" + "true,\nfalse,\nnull,\n" * 9 + "true\n]",
            "source code": "x = compute(val[0])\n" * 24,
            "a closed fence": "```sh\n" + "git status\ngit diff\n" * 9 + "```",
            "an open fence": "~~~sh\n" + "git status\ngit diff\n" * 9,
            "indented code": "    git status\n    git diff\n" * 9,
            "fourteen short prose lines": "Let me run.\n" * 14 + "+ Check the build\n1. Record the result",
        }
        for name, text in cases.items():
            with self.subTest(name=name):
                self.assertEqual(LG.hesitation_score(text), 0.0)
        self.assertEqual(LG.hesitation_score("Let me run.\n" * 15 + "+ Check the build"), 1.0)

    def test_varied_short_lines_score_nothing(self):
        topics = ("logs", "build", "tests", "output")
        prose = "\n".join(f"Check {first} and then review {second}." for first in topics for second in topics)
        self.assertEqual(LG.hesitation_score(prose), 0.0)
        self.assertEqual(LG.hesitation_score(prose + "\n\n" + prose), 0.0)

    def test_normal_thinking_code_and_lists_never_fire(self):
        for name, text in self.NORMAL.items():
            with self.subTest(name=name):
                self.assertEqual(LG.hesitation_score(text), 0.0)

    def test_the_cadence_and_the_reset(self):
        h = LG.Hesitation()
        for _ in range(LG.HES_EVERY - 1):
            self.assertIsNone(h.push("x"))
        self.assertIsNotNone(h.push("y"))                    # (every HES_EVERY tokens a score, between them None)
        self.assertIsNone(h.push("z"))
        h.reset()
        self.assertIsNone(h.push("w"))

    def test_the_off_switch(self):
        self.assertFalse(LG.hesitation_on({}))                   # (1.3.8's integration default: off until the card
        self.assertFalse(LG.hesitation_on({"SAGUARO_LOOP_GUARD_HESITATION": ""}))   # A/B proves it)
        for v in ("0", "off", "false", "no", "none", "OFF", " False "):
            self.assertFalse(LG.hesitation_on({"SAGUARO_LOOP_GUARD_HESITATION": v}), v)
        for v in ("1", "on", "true"):
            self.assertTrue(LG.hesitation_on({"SAGUARO_LOOP_GUARD_HESITATION": v}), v)

    def test_the_guard_closes_the_thinking_and_keeps_the_sampling(self):
        g = LG.ToolSafeGuard(think_end=7, in_think=True, piece=chr, hesitation=LG.Hesitation())
        act = None
        for i, c in enumerate(ACTION_STUBS * 2):
            act = g.push(ord(c), i + 1)
            if act is not None:
                break
        self.assertIsNotNone(act)
        self.assertEqual((act.kind, act.where, act.hesitation, act.drop, act.at),
                         (LG.CLOSE_THINKING, "thinking", True, 0, i + 1))
        self.assertIn("hesitation", act.describe())
        self.assertEqual(g.hits["thinking"], 1)
        g.resume(list(range(50)), act)
        self.assertFalse(g.in_think)
        base = {"temperature": 0}
        smp, n = g.sampling(base, 60, 500)                   # (no penalty: the request's own sampling at once)
        self.assertIs(smp, base)
        self.assertEqual(n, 500)

    def test_a_tool_call_is_never_hesitation(self):
        g = LG.ToolSafeGuard(think_end=7, in_think=True, piece=chr, hesitation=LG.Hesitation())
        for i, c in enumerate("<tool_call>" + ACTION_STUBS * 2 + "</tool_call>"):
            self.assertIsNone(g.push(ord(c), i + 1))


def chars(text):
    """A text as ids (its code points); the guard's `piece` is chr."""
    return [ord(c) for c in text]


class ToolCalls(unittest.TestCase):
    """The guard never cuts inside a tool call: calls written alike, three in a row, stay whole."""
    CALL = "<tool_call>read_file<arg_key>path</arg_key><arg_value>/src/main.py</arg_value></tool_call>"
    PROSE = "xyz" + "1017, 245, 26, 100, 47, 187, " * 12
    SHORT = "xyz" + "1017, 245, 26, 100, 47, 187, " * 4     # (one loop, no more)

    def guard(self, **kw):
        return LG.ToolSafeGuard(piece=chr, **kw)

    def feed(self, g, text):
        """Every action the guard returns for `text`, and what a server keeps (the ids minus what an action drops)."""
        acts, kept = [], []
        for t in chars(text):
            kept.append(t)
            act = g.push(t, len(kept))
            if act is not None:
                acts.append(act)
                del kept[len(kept) - act.drop:]
                g.resume(kept, act)
                if act.kind == LG.STOP:
                    break
        return acts, "".join(map(chr, kept))

    def test_three_identical_calls_stay_whole(self):
        text = "Reading the files.\n" + (self.CALL + "\n") * 3 + "Done."
        self.assertIsNotNone(first_loop(chars(text)))       # (the plain detector does see it as a loop)
        plain, _ = self.feed(LG.LoopGuard(), text)
        self.assertTrue(plain and plain[0].drop > 0)
        g = self.guard()
        acts, kept = self.feed(g, text)
        self.assertEqual((acts, kept), ([], text))
        self.assertEqual(kept.count(self.CALL), 3)
        self.assertEqual((g.events, g.hits), ([], {"thinking": 0, "answer": 0}))

    def test_three_identical_calls_with_json_arguments_stay_valid_json(self):
        args = json.dumps({"path": "/src/main.py", "lines": [1, 2, 3]})
        call = "<tool_call>read_file<arg_key>args</arg_key><arg_value>" + args + "</arg_value></tool_call>"
        acts, kept = self.feed(self.guard(), "\n".join(["ok"] + [call] * 4))
        self.assertEqual(acts, [])
        bodies = re.findall(r"<arg_value>(.*?)</arg_value>", kept)
        self.assertEqual([json.loads(b) for b in bodies], [json.loads(args)] * 4)

    def test_calls_of_the_other_families(self):
        ns = "]<]minimax[>["
        mm = (f'{ns}<tool_call>{ns}<invoke name="read_file">{ns}<path>/src/main.py{ns}</path>{ns}</invoke>'
              f"{ns}</tool_call>")
        one = ('<｜DSML｜ invoke name="read_file"><｜DSML｜ parameter name="path" string="true">/src/main.py'
               "</｜DSML｜ parameter></｜DSML｜ invoke>")
        dsml = "<｜DSML｜ calls>" + one * 3 + "</｜DSML｜ calls>"
        for text in ("Reading.\n" + (mm + "\n") * 3 + "Done.", "Reading.\n" + dsml + "\nDone.",
                     "Reading.\n" + (dsml + "\n") * 3 + "Done."):
            g = self.guard()
            acts, kept = self.feed(g, text)
            self.assertEqual(kept, text)
            self.assertTrue(all(a.kind == LG.PENALTY and a.drop == 0 for a in acts), acts)
            self.assertEqual(g.hits, {"thinking": 0, "answer": 0})

    def test_a_loop_in_prose_is_still_cut(self):
        text = "Reading the files.\n" + self.PROSE
        acts, kept = self.feed(self.guard(), text)
        plain, plain_kept = self.feed(LG.LoopGuard(), text)
        self.assertEqual([(a.kind, a.drop) for a in acts], [(a.kind, a.drop) for a in plain])
        self.assertEqual(kept, plain_kept)
        self.assertEqual(acts[0].kind, LG.PENALTY)
        self.assertGreater(acts[0].drop, 0)
        self.assertLess(len(kept), len(text))

    def test_a_loop_in_prose_after_a_call_is_cut_and_the_call_stays(self):
        text = "Reading.\n" + self.CALL + "\nThe numbers:\n" + self.PROSE
        acts, kept = self.feed(self.guard(), text)
        self.assertEqual(acts[0].kind, LG.PENALTY)
        self.assertGreater(acts[0].drop, 0)
        self.assertIn(self.CALL, kept)
        self.assertLess(len(kept), len(text))

    def test_a_cut_in_prose_then_three_calls(self):
        g = self.guard()
        acts, kept = self.feed(g, self.SHORT)
        self.assertEqual([a.kind for a in acts], [LG.PENALTY])
        acts, kept2 = self.feed(g, "\n" + self.CALL * 3)
        self.assertEqual(kept2.count(self.CALL), 3)
        self.assertTrue(all(a.drop == 0 for a in acts))

    def test_a_loop_inside_one_call_only_gets_the_penalty_and_keeps_every_token(self):
        body = "".join(f"line {i % 3}: alpha beta gamma delta\n" for i in range(40))
        text = "<tool_call>write_file<arg_key>content</arg_key><arg_value>" + body + "</arg_value></tool_call>"
        g = self.guard(think_end=1, in_think=True)
        acts, kept = self.feed(g, text)
        self.assertEqual(kept, text)
        self.assertEqual([(a.kind, a.drop, a.where) for a in acts], [(LG.PENALTY, 0, "tool call")])
        self.assertEqual(g.hits, {"thinking": 0, "answer": 0})
        self.assertTrue(g.in_think)                         # (the thinking is not closed)
        smp, _ = g.sampling({"temperature": 0}, acts[0].at, 100)
        self.assertEqual(smp["repetition_penalty"], LG.LOOP_PENALTY)

    def test_without_a_piece_it_is_the_plain_guard(self):
        acts, _ = self.feed(LG.ToolSafeGuard(), "x" + self.CALL * 3)
        self.assertTrue(acts and acts[0].drop > 0)

    def test_a_marker_split_across_tokens(self):
        g = self.guard()
        for t in chars("<tool_"):
            g.push(t)
        self.assertFalse(g.in_tool)
        for t in chars("call>abc"):
            g.push(t)
        self.assertTrue(g.in_tool)
        for t in chars("</tool_call>"):
            g.push(t)
        self.assertFalse(g.in_tool)


class Settings(unittest.TestCase):
    def test_on_by_default_and_the_ways_to_turn_it_off(self):
        self.assertTrue(loop_guard_setting({}, {}))
        self.assertFalse(loop_guard_setting({}, {"SAGUARO_LOOP_GUARD": "0"}))
        self.assertFalse(loop_guard_setting({}, {"SAGUARO_LOOP_GUARD": "off"}))
        self.assertFalse(loop_guard_setting({"loop_guard": False}, {}))
        self.assertFalse(loop_guard_setting({"loop_guard": "false"}, {}))
        self.assertTrue(loop_guard_setting({"loop_guard": True}, {}))
        self.assertTrue(loop_guard_setting({"loop_guard": False}, {"SAGUARO_LOOP_GUARD": "1"}))   # the environment wins

    def test_the_request_field(self):
        for value, want in ((True, True), (False, False), ("false", False), ("on", True), (0, False), (None, None)):
            req = {"loop_guard": value}
            check_request_sampling(req)
            self.assertEqual(req.get("loop_guard"), want)
        with self.assertRaises(ValueError):
            check_request_sampling({"loop_guard": "maybe"})


class Tok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]


class LoopingEngine:
    """One answer, continued from wherever the prompt says it got to (the first prompt + what was written, as the
    server's restarts send it): `head`, then `block` again and again - unless a call samples with a repetition penalty
    and there is an `escape`: then that (and the end), and later calls go on with the rest of it; once the prompt holds
    the end of thinking, `answer` and the end.  Records every call: (prompt, max_new, sampling)."""

    def __init__(self, tok, head, block, escape=None, answer=None, think_end=None, script=None):
        self.tok, self.max_context = tok, 1 << 20
        self.end = tok.encode(IM_END, parse_special=True)
        enc = lambda s: tok.encode(s, parse_special=True) if s is not None else None   # noqa: E731
        self.head, self.block, self.escape, self.answer = enc(head), enc(block), enc(escape), enc(answer)
        self.script = enc(script)                   # (a plain answer, no loop: head/block unused)
        self.think_end, self.base, self.escaped_at = think_end, None, None
        self.calls: list[tuple[list[int], int, dict]] = []
        self.made = 0                               # tokens written in all (the streaming test reads it)

    def _at(self, k):
        return self.head[k] if k < len(self.head) else self.block[(k - len(self.head)) % len(self.block)]

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls.append((list(ids), max_new, dict(sampling or {})))
        if self.base is None:
            self.base = list(ids)
        written = ids[len(self.base):]
        rp = (sampling or {}).get("repetition_penalty") or 1.0
        if self.script is not None:
            out = self.script[len(written):] + self.end
        elif self.think_end is not None and self.think_end in written:
            out = self.answer + self.end
        elif self.escaped_at is not None and len(written) >= self.escaped_at:
            out = self.escape[len(written) - self.escaped_at:] + self.end
        elif self.escape is not None and rp > 1.0:
            self.escaped_at = len(written)
            out = self.escape + self.end
        else:
            out = (self._at(len(written) + i) for i in itertools.count())
        for i, t in enumerate(out):
            if i >= max_new or cancel.is_set():
                return
            self.made += 1
            yield t


HEAD = "Here are the numbers you asked for:\n"    # (its end is not the block's: the first copy stays as it is)
BLOCK = "1017, 245, 26, 100, 47, 187, "
ESCAPE = "and so on.\n\nIn short, the sequence repeats with period six."


def kept_block(test, content, head=HEAD, after=""):
    """The block text that stays between `head` and `after`: the first copy, and what streamed before the loop was
    clear (the stream holds back at most HOLD_MAX tokens; the tests' tokens are bytes).  Returns it."""
    test.assertTrue(content.startswith(head) and content.endswith(after), content)
    body = content[len(head):len(content) - len(after)]
    test.assertTrue((BLOCK * 100).startswith(body), body)
    test.assertGreaterEqual(len(body), len(BLOCK))                  # the first copy stays
    return body


def run(svc, max_new=3000, sampling=None, thinking=False, prompt="go"):
    """svc.run's stream: (reasoning text, content text, done, [(content chars so far, engine tokens then)])."""
    ids = svc.tok.encode(prompt)
    reasoning, content, seen, done = "", "", [], None
    for kind, val in svc.run(ids, thinking, None, max_new, dict(sampling or {}), threading.Event()):
        if kind == "event" and val.kind == "reasoning":
            reasoning += val.text
        elif kind == "event" and val.kind == "content":
            content += val.text
            seen.append((len(content), svc.engine.made))
        elif kind == "done":
            done = val
    return reasoning, content, done, seen


class Server(unittest.TestCase):
    def service(self, engine, tok=None):
        tok = tok or engine.tok
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        return svc

    def test_a_loop_is_dropped_and_penalised_then_escapes(self):
        eng = LoopingEngine(Tok(), HEAD, BLOCK, escape=ESCAPE)
        svc = self.service(eng)
        _, content, done, _ = run(svc, sampling={"temperature": 0})
        body = kept_block(self, content, after=ESCAPE)
        # the copies it needs are 4 x 30 tokens: all but the last HOLD_MAX of them went out as they came
        self.assertLessEqual(len(body), 4 * len(BLOCK) - LG.HOLD_MAX)
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(len(eng.calls), 2)
        (p1, n1, s1), (p2, n2, s2) = eng.calls
        # (W3: the conversation's id rides in every call's sampling from the moment it opens - the server's own
        #  underscore field, which the engines ignore; the loop guard's own fields are what this test reads)
        self.assertEqual((n1, s1), (3000, {"temperature": 0, "_conv_id": 1}))   # the request's own until the loop
        period = len(BLOCK)
        self.assertEqual(p2, p1 + svc.tok.encode(HEAD + body))     # on from what was sent
        # (_turn_hist: the server's other underscore field on a call that goes on after one started - the ORIGINAL
        #  prompt's length (the "go" above encodes to 2 tokens), PLAN-port-conv-reuse's boundary record; the same
        #  class as _conv_id, and the loop guard's own fields are what this test reads)
        self.assertEqual(s2, {"temperature": 0, "_conv_id": 1, "_turn_hist": 2,
                              "repetition_penalty": LG.LOOP_PENALTY,
                              "penalty_last_n": max(LG.PENALTY_MIN_N, 2 * period)})
        self.assertEqual(n2, 2 * period + LG.PENALTY_EXTRA)
        m = svc.metrics()
        self.assertEqual({k: m["loop_guard"][k] for k in ("detected", "penalised", "stopped")},
                         {"detected": 1, "penalised": 1, "stopped": 0})
        self.assertTrue(m["loop_guard"]["on"])
        self.assertEqual(len(m["requests"][0]["loop_guard"]), 1)
        self.assertIn(f"a {period}-token block", m["requests"][0]["loop_guard"][0])
        self.assertIn("maya:loop_guard_detected_total 1", svc.prometheus())

    def test_three_identical_tool_calls_in_one_reply_are_not_cut(self):
        call = "<tool_call>read_file<arg_key>path</arg_key><arg_value>/src/main.py</arg_value></tool_call>"
        script = "Reading the file three times.\n" + (call + "\n") * 3
        eng = LoopingEngine(Tok(), None, None, script=script)
        svc = self.service(eng)
        calls, text = [], ""
        for kind, val in svc.run(svc.tok.encode("go"), False, [{"name": "read_file", "parameters": {
                "type": "object", "properties": {"path": {"type": "string"}}}}], 3000, {}, threading.Event()):
            if kind == "event" and val.kind == "tool_call" and val.complete:
                calls.append(json.dumps(val.call.arguments))
            elif kind == "event" and val.kind == "content":
                text += val.text
        self.assertEqual(calls, [json.dumps({"path": "/src/main.py"})] * 3)
        self.assertEqual(len(eng.calls), 1)                 # (no restart: the guard did nothing)
        m = svc.metrics()
        self.assertEqual({k: m["loop_guard"][k] for k in ("detected", "penalised", "thinking_closed", "stopped")},
                         dict.fromkeys(("detected", "penalised", "thinking_closed", "stopped"), 0))

    def test_the_request_sampling_comes_back_after_the_window(self):
        long_escape = " ".join(f"Step {i}: the term at {i} is {i * i % 97}." for i in range(30))
        eng = LoopingEngine(Tok(), HEAD, BLOCK, escape=long_escape)
        svc = self.service(eng)
        _, content, done, _ = run(svc, sampling={"temperature": 0.7, "seed": 5})
        body = kept_block(self, content, after=long_escape)
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(len(eng.calls), 3)
        window = 2 * len(BLOCK) + LG.PENALTY_EXTRA
        self.assertEqual(eng.calls[1][1], window)
        # (the request's own again - plus _turn_hist, the server's boundary field on the call that goes on)
        self.assertEqual(eng.calls[2][2], {"temperature": 0.7, "seed": 5, "_conv_id": 1, "_turn_hist": 2})
        written = len(svc.tok.encode(HEAD + body)) + window
        self.assertEqual(eng.calls[2][1], 3000 - written)

    def test_a_loop_that_persists_in_the_answer_ends_it(self):
        eng = LoopingEngine(Tok(), HEAD, BLOCK)                     # loops whatever the penalty
        svc = self.service(eng)
        _, content, done, _ = run(svc)
        body = kept_block(self, content)
        self.assertLessEqual(len(body), 2 * 4 * len(BLOCK))         # two loops' copies at most, then the end
        self.assertEqual(done["finish"], "stop")
        self.assertLess(done["completion_tokens"], 300)
        self.assertEqual(len(eng.calls), 2)
        self.assertEqual(svc.loop_guard_counts, {"detected": 2, "penalised": 1, "thinking_closed": 0, "stopped": 1,
                                                 "tool_repeats": 0, "tool_blocked": 0, "collapsed": 0, "kept_going": 0})

    def test_a_third_loop_in_the_thinking_closes_it(self):
        tok = Tok()
        think_end = tok.encode("</think>", parse_special=True)[0]
        eng = LoopingEngine(tok, "I need to list them:\n", BLOCK, answer="\n\nThe numbers: 1017, 245, 26.",
                            think_end=think_end)
        svc = self.service(eng)
        self.assertEqual(svc.think_end_id, think_end)
        reasoning, content, done, _ = run(svc, thinking=True)
        kept_block(self, reasoning, head="I need to list them:\n")
        self.assertEqual(content.strip(), "The numbers: 1017, 245, 26.")
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(len(eng.calls), 4)                         # two penalties first, then the close
        self.assertEqual(eng.calls[3][0][-1], think_end)           # the thinking closed by its own token
        self.assertEqual(eng.calls[3][0].count(think_end), 1)
        self.assertEqual(svc.loop_guard_counts, {"detected": 3, "penalised": 2, "thinking_closed": 1, "stopped": 0,
                                                 "tool_repeats": 0, "tool_blocked": 0, "collapsed": 0, "kept_going": 0})

    def test_a_stop_before_any_answer_text_says_so(self):
        # a model with no end-of-thinking token that loops in its reasoning: the guard can only end it - never with
        # finish "stop" and no answer at all (a chat client shows the thinking and nothing else)
        eng = LoopingEngine(Tok(), "I need to list them:\n", BLOCK)
        svc = self.service(eng)
        svc.think_end_id = None
        reasoning, content, done, _ = run(svc, thinking=True)
        self.assertTrue(reasoning.startswith("I need to list them:\n" + BLOCK))
        self.assertEqual(content, LOOP_STOP_NOTE)
        self.assertEqual(done["finish"], "stop")

    def test_a_copied_block_streams_on(self):
        # a long block the model writes again (a draft in the thinking, then the answer): not a loop, and never held
        # back whole - the stream is at most HOLD_MAX tokens behind the engine
        draft = "".join(f"step {i}: check item {i * 7 % 23} and log it\n" for i in range(12))
        eng = LoopingEngine(Tok(), "", "", script="Draft:\n" + draft + "Final:\n" + draft + "Done.")
        svc = self.service(eng)
        _, content, done, seen = run(svc)
        self.assertEqual(content, "Draft:\n" + draft + "Final:\n" + draft + "Done.")
        self.assertGreater(len(draft), 4 * LG.HOLD_MAX)
        self.assertLessEqual(max(made - chars for chars, made in seen), LG.HOLD_MAX + 8)
        self.assertEqual(svc.loop_guard_counts["detected"], 0)

    def test_streaming_holds_back_only_the_repeats(self):
        eng = LoopingEngine(Tok(), HEAD, BLOCK, escape=ESCAPE)
        svc = self.service(eng)
        _, content, _, seen = run(svc)
        self.assertEqual(content.count(BLOCK), 1)                  # a dropped copy never reached the client
        # what is not a repeat goes out as it comes: the head while the engine is still writing it
        n_head = len(svc.tok.encode(HEAD))
        early = [made for chars, made in seen if chars <= len(HEAD) - 4]
        self.assertTrue(early)
        self.assertLessEqual(max(made - chars for chars, made in seen if chars <= len(HEAD) - 4), 8)
        self.assertLessEqual(max(early), n_head + 4)

    def test_no_loop_same_calls_and_same_answer_on_and_off(self):
        # (shorter than LEGIT's: the tests' byte tokenizer decodes the whole answer again for every token)
        text = (numbers_table(12) + json.dumps(list(range(60))) + "\n" +
                "".join(f"result = process_item(items[{i}], options)\n" for i in range(12)) +
                "".join(f"    x[{i}] = a[{i}] * w[{i % 4}] + b[{i}];\n" for i in range(12)) +
                LEGIT["a block twice"] + LEGIT["a short line three times"])
        out = {}
        for mode in ("server on", "server off", "request off", "request on"):
            eng = LoopingEngine(Tok(), "", "", script=text)
            svc = self.service(eng)
            svc.loop_guard = mode != "server off"
            sampling = {"temperature": 0.6, "top_p": 0.95, "seed": 3}
            if mode.startswith("request"):
                svc.loop_guard = mode == "request off"              # (the request's field wins both ways)
                sampling["loop_guard"] = mode == "request on"
            r, c, done, _ = run(svc, max_new=20000, sampling=sampling)
            calls = [(p, n, {k: v for k, v in s.items() if k != "loop_guard"}) for p, n, s in eng.calls]
            out[mode] = (r, c, done["finish"], done["completion_tokens"], calls, svc.loop_guard_counts["detected"])
        self.assertEqual(out["server on"][1], text)
        for mode in ("server off", "request off", "request on"):
            self.assertEqual(out[mode], out["server on"], mode)
        self.assertEqual(len(out["server on"][4]), 1)              # one engine call, its sampling the request's

    def test_off_lets_the_loop_run(self):
        eng = LoopingEngine(Tok(), HEAD, BLOCK, escape=ESCAPE)
        svc = self.service(eng)
        svc.loop_guard = False
        _, content, done, _ = run(svc, max_new=600)
        self.assertEqual(done["finish"], "length")
        self.assertGreater(content.count(BLOCK), 15)
        self.assertEqual(len(eng.calls), 1)

    def test_a_hesitating_thinking_is_closed(self):
        # PolyStrata #674's stuck thinking: the stubs again and again, no exact block the detector could see - the
        # hesitation score closes the thinking with the model's own token, and the answer follows
        tok = Tok()
        think_end = tok.encode("</think>", parse_special=True)[0]
        eng = LoopingEngine(tok, ACTION_STUBS + "\n\n", "\n\n", answer="\n\nThe numbers: 1017, 245.",
                            think_end=think_end)
        svc = self.service(eng)
        with mock.patch.dict(os.environ, {"SAGUARO_LOOP_GUARD_HESITATION": "1"}):   # (off by default: on for the test)
            reasoning, content, done, _ = run(svc, thinking=True, max_new=600)
        self.assertGreater(len(reasoning), 200)                  # (cut at the close - token 256 - mid-stub)
        self.assertTrue((ACTION_STUBS + "\n\n").startswith(reasoning))
        self.assertEqual(content.strip(), "The numbers: 1017, 245.")
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(len(eng.calls), 2)
        self.assertEqual(eng.calls[1][0][-1], think_end)           # (closed by the model's own end-of-thinking token)
        # (_turn_hist: the server's boundary field on a call that goes on after one started - the ORIGINAL prompt's
        #  length, PLAN-port-conv-reuse; the same class as _conv_id.  The loop guard's own fields are what this
        #  test reads: no penalty key - the request's own sampling came back)
        self.assertEqual(eng.calls[1][2], {"_conv_id": 1, "_turn_hist": 2})
        self.assertEqual(svc.loop_guard_counts["detected"], 1)
        self.assertEqual(svc.loop_guard_counts["thinking_closed"], 1)
        self.assertIn("hesitation", svc.metrics()["requests"][0]["loop_guard"][0])

    def test_the_hesitation_off_switch_lets_it_run(self):
        tok = Tok()
        think_end = tok.encode("</think>", parse_special=True)[0]
        eng = LoopingEngine(tok, ACTION_STUBS + "\n\n", "\n\n", think_end=think_end)
        svc = self.service(eng)
        with mock.patch.dict(os.environ, {"SAGUARO_LOOP_GUARD_HESITATION": "0"}):
            reasoning, content, done, _ = run(svc, thinking=True, max_new=450)
        self.assertEqual(done["finish"], "length")               # (no close: it runs to the cap - and the cap is
        self.assertEqual(len(eng.calls), 1)                      # below the newline tail's own exact loop at ~502)
        self.assertEqual(svc.loop_guard_counts["detected"], 0)
        self.assertTrue(reasoning.startswith(ACTION_STUBS))

    def test_the_hesitation_default_off_lets_it_run(self):
        # (1.3.8's integration default: no switch set, the score is off - the same stub thinking the on-test
        # closes runs to the cap here; the default is the card A/B's to move, not a serve-side one)
        tok = Tok()
        think_end = tok.encode("</think>", parse_special=True)[0]
        eng = LoopingEngine(tok, ACTION_STUBS + "\n\n", "\n\n", think_end=think_end)
        svc = self.service(eng)
        with mock.patch.dict(os.environ):
            os.environ.pop("SAGUARO_LOOP_GUARD_HESITATION", None)
            reasoning, content, done, _ = run(svc, thinking=True, max_new=450)
        self.assertEqual(done["finish"], "length")
        self.assertEqual(len(eng.calls), 1)
        self.assertEqual(svc.loop_guard_counts["detected"], 0)
        self.assertTrue(reasoning.startswith(ACTION_STUBS))

    def test_the_hesitation_off_switch_reaches_through_the_config_env(self):
        # (the review's MEDIUM-1 route: the config's "env" block - the way docs/SETTINGS.md's table says to pass
        # settings, and how SAGUARO_LOOP_GUARD itself works - reaches the score's own read, the name being in
        # SERVER_ENV; the same stub thinking the process-environment test runs keeps running to the cap)
        tok = Tok()
        think_end = tok.encode("</think>", parse_special=True)[0]
        eng = LoopingEngine(tok, ACTION_STUBS + "\n\n", "\n\n", think_end=think_end)
        svc = self.service(eng)
        with mock.patch.dict(os.environ):
            apply_server_env({"env": {"SAGUARO_LOOP_GUARD_HESITATION": "0"}})
            self.assertEqual(os.environ["SAGUARO_LOOP_GUARD_HESITATION"], "0")
            reasoning, content, done, _ = run(svc, thinking=True, max_new=450)
        self.assertEqual(done["finish"], "length")
        self.assertEqual(len(eng.calls), 1)
        self.assertEqual(svc.loop_guard_counts["detected"], 0)
        self.assertTrue(reasoning.startswith(ACTION_STUBS))

    def test_the_answer_never_closes_on_hesitation(self):
        # the score is the thinking's: short stubs written in the answer are the answer's own (a client's list,
        # a confirmation) and close nothing
        eng = LoopingEngine(Tok(), "", "", script=ACTION_STUBS + "\n\n" + ACTION_STUBS)
        svc = self.service(eng)
        with mock.patch.dict(os.environ, {"SAGUARO_LOOP_GUARD_HESITATION": "1"}):   # (the score on: the answer's
            reasoning, content, done, _ = run(svc, max_new=2000)                    # stubs are what is tested, not
        self.assertEqual(done["finish"], "stop")                                     # the switch's default)
        self.assertEqual(reasoning, "")
        self.assertIn("Let me run.", content)
        self.assertEqual(len(eng.calls), 1)
        self.assertEqual(svc.loop_guard_counts["detected"], 0)


class Http(unittest.TestCase):
    """The same through /v1/chat/completions: streamed deltas and the whole answer agree, one copy of the block."""

    @classmethod
    def setUpClass(cls):
        cls.eng = LoopingEngine(Tok(), HEAD, BLOCK, escape=ESCAPE)
        cls.svc = Service(cls.eng, cls.eng.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, body):
        self.eng.base, self.eng.escaped_at = None, None             # (a new conversation each time)
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read().decode()

    def test_whole_and_streamed(self):
        msg = {"messages": [{"role": "user", "content": "numbers"}], "max_tokens": 2000,
               "chat_template_kwargs": {"enable_thinking": False}}
        whole = json.loads(self.post(msg))
        body = kept_block(self, whole["choices"][0]["message"]["content"], after=ESCAPE)
        self.assertEqual(whole["choices"][0]["finish_reason"], "stop")
        text = ""
        for line in self.post(dict(msg, stream=True)).splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                for ch in json.loads(line[6:]).get("choices") or []:
                    text += (ch.get("delta") or {}).get("content") or ""
        self.assertEqual(text, HEAD + body + ESCAPE)                # streamed and whole alike
        off = json.loads(self.post(dict(msg, loop_guard=False, max_tokens=400)))
        self.assertEqual(off["choices"][0]["finish_reason"], "length")
        self.assertGreater(off["choices"][0]["message"]["content"].count(BLOCK), 8)


def agent(*rounds, user="find out why the module is offline"):
    """A Chat Completions request: the user's message, then (command, result) rounds of one bash call each."""
    msgs = [{"role": "user", "content": user}]
    for i, (cmd, out) in enumerate(rounds):
        msgs += [{"role": "assistant", "content": "", "tool_calls": [
                     {"id": f"c{i}", "type": "function",
                      "function": {"name": "bash", "arguments": json.dumps({"command": cmd})}}]},
                 {"role": "tool", "tool_call_id": f"c{i}", "content": out}]
    return {"messages": msgs, "tools": [{"type": "function", "function": {"name": "bash", "parameters": {}}}]}


NMCLI = ("nmcli -s connection show Smulnet | grep pmf", "802-11-wireless-security.pmf: 0 (default)")
GREP = ("grep -n UL_RETRY src/uplink.cpp", "13:#define UL_RETRY_MIN 2000")


class ToolRepeat(unittest.TestCase):
    """Across turns: the same tool call with the same result again and again (GLM-5.3 over opencode ran two
    commands in turn 25 times) gets a note after its result; the model reads it before it answers."""

    def messages(self, req):
        from serve.frontend import openai_to_messages
        return openai_to_messages(req)[0]

    def test_what_counts(self):
        rep = LG.tool_repeat(self.messages(agent(NMCLI, GREP, NMCLI, GREP, NMCLI)))
        self.assertEqual(rep, LG.ToolRepeat("bash", 3))
        self.assertIn("`bash` has now run 3 times", LG.tool_note(rep))
        self.assertIsNone(LG.tool_repeat(self.messages(agent(NMCLI, NMCLI, NMCLI)) +       # (the note itself)
                                         [{"role": "user", "content": LG.tool_note(rep)}]))
        self.assertIsNone(LG.tool_repeat(self.messages(agent(NMCLI, GREP, NMCLI, GREP))))       # twice: not yet
        # the same command after an edit: another result each time - not a loop
        edits = [r for n in (5, 4, 3, 2) for r in (("make test", f"{n} failed"), (f"sed -i {n}s/x/y/ a.c", ""))]
        self.assertIsNone(LG.tool_repeat(self.messages(agent(*edits[:-1]))))
        # in a row with nothing in between, a result that differs only in numbers or garbled bytes is the same one
        # (GLM-5.3's telnet test: "bytes received: 12 \ufffd\ufffd" then "15 \ufffd\ufffd\ufffd" ...) - not a wait
        probe = [("python3 probe.py", f"bytes received: {n} REPLY: " + "\ufffd" * n) for n in (12, 15, 12, 15)]
        self.assertEqual(LG.tool_repeat(self.messages(agent(*probe))), LG.ToolRepeat("bash", 4))
        self.assertIsNone(LG.tool_repeat(self.messages(agent(*[("sleep 30; tail -1 train.log", f"step {n}00/900")
                                                               for n in range(1, 6)]))))
        # the user's "continue" says nothing new: the count goes on
        req = agent(NMCLI, NMCLI)
        req["messages"] += [{"role": "user", "content": "Continue."}] + agent(NMCLI)["messages"][1:]
        self.assertEqual(LG.tool_repeat(self.messages(req)), LG.ToolRepeat("bash", 3))
        # the user spoke since: only the calls after their message count
        req = agent(NMCLI, NMCLI, NMCLI)
        req["messages"] += [{"role": "user", "content": "stop repeating and try a different approach"}]
        req["messages"] += agent(NMCLI)["messages"][1:]
        self.assertIsNone(LG.tool_repeat(self.messages(req)))
        # the request does not end with a tool result: the model is answering the user
        self.assertIsNone(LG.tool_repeat(self.messages(agent(NMCLI, NMCLI, NMCLI, user="x")) +
                                         [{"role": "user", "content": "thanks"}]))

    def test_the_prompt_gets_the_note_and_the_counts(self):
        svc = Server().service(LoopingEngine(Tok(), HEAD, BLOCK))
        seen = []
        render = svc.render_ids
        svc.render_ids = lambda messages, *a, **k: seen.append(messages) or render(messages, *a, **k)
        req = agent(NMCLI, GREP, NMCLI, GREP, NMCLI)
        msgs, tools, kw = __import__("serve.frontend", fromlist=["x"]).openai_to_messages(req)
        svc.prepare(msgs, tools, dict(kw), 100)
        self.assertEqual(seen[-1][-1], {"role": "user", "content": LG.tool_note(LG.ToolRepeat("bash", 3))})
        self.assertEqual(seen[-1][:-1], LG.collapse(msgs).messages)     # (the repeated rounds: left out, below)
        self.assertEqual(msgs[-1]["content"], NMCLI[1])                 # the request's own messages stay as sent
        self.assertEqual(svc.metrics()["loop_guard"]["tool_repeats"], 1)
        self.assertIn("maya:loop_guard_tool_repeats_total 1", svc.prometheus())
        svc.prepare(msgs, tools, dict(kw), 100, guard=False)          # the request's "loop_guard": false
        self.assertEqual(seen[-1], msgs)
        svc.prepare(self.messages(agent(NMCLI, GREP)), tools, dict(kw), 100)
        self.assertEqual(seen[-1][-1], {"role": "tool", "content": GREP[1]})
        self.assertEqual(svc.metrics()["loop_guard"]["tool_repeats"], 1)


def call_text(cmd):
    return f"<tool_call>\n<function=bash>\n<parameter=command>\n{cmd}\n</parameter>\n</function>\n</tool_call>"


class ScriptEngine:
    """Answer k of a request (its k-th engine call) is an empty thinking and scripts[k] (the last one again after
    that), then the end.  Records every call's prompt."""

    def __init__(self, tok, *scripts):
        self.tok, self.max_context, self.made = tok, 1 << 20, 0
        self.end = tok.encode(IM_END, parse_special=True)
        self.think_end = tok.encode("</think>", parse_special=True)
        self.scripts = [tok.encode("</think>\n\n" + s, parse_special=True) for s in scripts]   # (thinking: on)
        self.prompts: list[list[int]] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        from serve.server import CTX_SLACK
        if len(ids) + max_new + CTX_SLACK > self.max_context:     # (as the engine rejects it)
            raise ValueError(f"the prompt ({len(ids)} tokens) and max_new {max_new} are more than the context "
                             f"{self.max_context}")
        self.prompts.append(list(ids))
        script = self.scripts[min(len(self.prompts), len(self.scripts)) - 1]
        if any(i == self.think_end[0] for i in ids[-2:]):   # (the prompt already closed the thinking)
            script = script[len(self.think_end):]
        for t in (script + self.end)[:max_new]:
            self.made += 1
            yield t


class ToolBlock(unittest.TestCase):
    """After TOOL_NUDGES notes the model wrote the same call again (GLM-5.3: "the loop guard is right, act
    differently" - and the same grep, ten more times): that call is blocked - it never reaches the client, the server
    answers it in the prompt and the model goes on in the same answer."""

    def answer(self, *scripts, rounds=(NMCLI,) * 5, engine=None, max_tokens=2000):
        from serve.frontend import openai_to_messages
        eng = engine or ScriptEngine(Tok(), *scripts)
        svc = Server().service(eng)
        msgs, tools, kw = openai_to_messages(agent(*rounds))
        ids, thinking, max_new = svc.prepare(msgs, tools, kw, max_tokens)
        events, done = [], None
        for kind, x in svc.run(ids, thinking, tools, max_new, {"_blocked": kw.get("_blocked")}, threading.Event()):
            if kind == "event":
                events.append(x)
            elif kind == "done":
                done = x
        calls = [e.call.arguments["command"] for e in events if e.kind == "tool_call"]
        text = "".join(e.text for e in events if e.kind == "content")
        return svc, eng, kw, calls, text, done

    def test_notes_differ_and_when_it_blocks(self):
        notes = [LG.tool_note(LG.ToolRepeat("bash", t)) for t in range(LG.TOOL_REPS, LG.TOOL_BLOCK + 1)]
        self.assertEqual(len(notes), LG.TOOL_NUDGES)
        self.assertEqual(len(set(notes)), LG.TOOL_NUDGES)               # worded differently each time
        self.assertIn("blocked", notes[-1])                             # the last one says what comes next
        msgs = ToolRepeat().messages
        self.assertEqual(LG.tool_blocked(msgs(agent(NMCLI, GREP, NMCLI, GREP, NMCLI, GREP, NMCLI))), {})   # 4: notes
        got = LG.tool_blocked(msgs(agent(NMCLI, GREP, NMCLI, GREP, NMCLI, GREP, NMCLI, GREP, NMCLI)))
        self.assertEqual(list(got.values()), [LG.ToolRepeat("bash", 5)])   # NMCLI 5 times; GREP 4: not yet
        self.assertEqual(list(got), [("bash", LG.args_key({"command": NMCLI[0]}))])
        req = agent(*(NMCLI,) * 5)
        req["messages"].append({"role": "user", "content": "try the band"})
        self.assertEqual(LG.tool_blocked(msgs(req)), {})                 # the user spoke: free again

    def test_blocked_then_moves_on(self):
        other = "nmcli -f 802-11-wireless-security.key-mgmt connection show Smulnet"
        svc, eng, kw, calls, text, done = self.answer(call_text(NMCLI[0]), "Checking the key management.\n" +
                                                      call_text(other))
        self.assertEqual(calls, [other])                                # the blocked one never went out
        self.assertEqual(len(eng.prompts), 2)
        first, second = eng.prompts
        said = svc.tok.decode(second[len(first):])
        self.assertTrue(said.startswith("</think>\n\n" + call_text(NMCLI[0])))   # what the model wrote, kept ...
        self.assertIn(LG.block_result(LG.ToolRepeat("bash", 5)), said)  # ... the server's answer to it ...
        self.assertIn(LG.block_note(LG.ToolRepeat("bash", 5)), said)    # ... and the note
        self.assertTrue(second[:len(first)] == first)                   # (the conversation's cache goes on)
        self.assertEqual((done["finish"], svc.metrics()["loop_guard"]["tool_blocked"]), ("stop", 1))
        self.assertIn("maya:loop_guard_tool_blocked_total 1", svc.prometheus())

    def test_again_and_again_it_is_steered_never_stopped(self):
        other = "cat host/bellhost/bridge.py"
        eng = ScriptEngine(Tok(), *[call_text(NMCLI[0])] * 3, call_text(other))
        eng.temps = []
        gen = eng.generate
        eng.generate = lambda ids, n, smp, *a, **k: eng.temps.append((smp or {}).get("temperature")) or gen(ids, n, smp,
                                                                                                         *a, **k)
        svc, eng2, kw, calls, text, done = self.answer(engine=eng)
        self.assertEqual(calls, [other])                                # it went on until it did something else
        self.assertNotIn("stopped", text)
        self.assertEqual(len(eng.prompts), 4)
        rep, args = LG.ToolRepeat("bash", 5), LG.args_key({"command": NMCLI[0]})
        for k in (1, 2, 3):                                             # each time its thinking starts elsewhere
            said = svc.tok.decode(eng.prompts[k][len(eng.prompts[k - 1]):])
            self.assertTrue(said.endswith(LG.block_steer(rep, args, k)), said[-200:])
        self.assertEqual(len({LG.block_steer(rep, args, k) for k in (1, 2, 3)}), 3)
        self.assertEqual(eng.temps[:2], [None, None])                  # the request's own, then hotter from the 2nd
        self.assertGreater(eng.temps[3], eng.temps[2])
        self.assertLessEqual(max(t for t in eng.temps if t), LG.BLOCK_HEAT_MAX)
        self.assertEqual(svc.metrics()["loop_guard"]["tool_blocked"], 3)

    def test_an_unlimited_answer_kept_going_fits_the_context(self):
        # v1.1.41: no max_tokens (max_new = the context's room), kept going - the next engine call's prompt holds
        # KEEP_NOTE and a steer too, and max_new - n ran past the context: "the prompt (188077 tokens) and max_new
        # 860569 are more than the context 1048576", the answer an error
        other = "grep -n on_bytes host/bellhost/bridge.py"
        talk = "OK \u2014 the loop guard is right. Stop repeating identical greps. Break out: use what I have."
        svc, eng, kw, calls, text, done = self.answer(talk, call_text(other), rounds=(NMCLI,) * 4, max_tokens=None)
        self.assertEqual(calls, [other])
        self.assertEqual(len(eng.prompts), 2)
        self.assertEqual(svc.metrics()["loop_guard"]["kept_going"], 1)
        # and a blocked call's result in the prompt
        other = "cat host/bellhost/bridge.py"
        svc, eng, kw, calls, text, done = self.answer(call_text(NMCLI[0]), call_text(other), max_tokens=None)
        self.assertEqual((calls, len(eng.prompts)), ([other], 2))

    def test_a_continue_hears_what_is_blocked(self):
        from serve.frontend import openai_to_messages
        svc = Server().service(ScriptEngine(Tok(), "x"))
        seen, render = [], svc.render_ids
        svc.render_ids = lambda messages, *a, **k: seen.append(messages) or render(messages, *a, **k)
        req = agent(*(NMCLI,) * 5)
        req["messages"].append({"role": "user", "content": "continue"})
        msgs, tools, kw = openai_to_messages(req)
        svc.prepare(msgs, tools, kw, 100)
        self.assertTrue(kw["_blocked"])                                 # still blocked after "continue" ...
        self.assertEqual(seen[-1][-2:], [msgs[-1], {"role": "user", "content": LG.blocked_note(
            LG.tool_blocked(msgs))}])                                   # ... and the model is told so first
        self.assertIn(NMCLI[0], seen[-1][-1]["content"])

    def test_it_does_not_end_its_turn_with_nothing(self):
        # GLM-5.3 ended its turn with "OK - the loop guard is right. ... Break out: use what I have or answer the
        # user." and the agent stopped: in a conversation that repeats itself, that answer goes on
        other = "grep -n on_bytes host/bellhost/bridge.py"
        talk = "OK \u2014 the loop guard is right. Stop repeating identical greps. Break out: use what I have."
        svc, eng, kw, calls, text, done = self.answer(talk, call_text(other), rounds=(NMCLI,) * 4)
        self.assertEqual(calls, [other])
        said = svc.tok.decode(eng.prompts[1][len(eng.prompts[0]):])
        self.assertIn(LG.KEEP_NOTE, said)
        self.assertEqual(eng.prompts[1][-1], eng.think_end[0])   # (the answer went out: it goes on as the answer,
        #                                                        its thinking closed - not re-opened after it)
        self.assertEqual(svc.metrics()["loop_guard"]["kept_going"], 1)
        # an answer with something new in it may end the turn, however short it is: the model asked for the date
        svc, eng, kw, calls, text, done = self.answer("30.10.2026", call_text(other), rounds=(NMCLI,) * 4)
        self.assertEqual((calls, len(eng.prompts), text), ([], 1, "30.10.2026"))
        # a report of what it found may end the turn
        report = "What I found:\n\n" + "\n".join(f"- Finding {i}: the operator claim at step {i} is read-only, so "
                                                  "the bytes are dropped in on_bytes." for i in range(5))
        svc, eng, kw, calls, text, done = self.answer(report, report.replace("Finding", "Result"),
                                                      report.replace("Finding", "Fact"), rounds=(NMCLI,) * 4)
        self.assertEqual((calls, len(eng.prompts)), ([], 1))            # (it says something new: it ends)
        # the same report once more, what it already said: not something new - it goes on
        from serve.frontend import openai_to_messages
        req = agent(*(NMCLI,) * 4)
        req["messages"].insert(1, {"role": "assistant", "content": report})
        req["messages"].insert(2, {"role": "user", "content": "continue"})
        eng = ScriptEngine(Tok(), report, call_text(other))
        svc = Server().service(eng)
        msgs, tools, kw = openai_to_messages(req)
        ids, thinking, max_new = svc.prepare(msgs, tools, kw, 2000)
        got = [x.call.arguments["command"] for k, x in svc.run(ids, thinking, tools, max_new,
                                                              {"_blocked": kw.get("_blocked")}, threading.Event())
               if k == "event" and x.kind == "tool_call"]
        self.assertEqual(got, [other])
        # and only so often: talk again and again ends the turn after KEEP_MAX pushes (never the token cap)
        svc, eng, kw, calls, text, done = self.answer(talk, talk, talk, talk, call_text(other), rounds=(NMCLI,) * 4)
        self.assertEqual((len(eng.prompts), calls, done["finish"]), (1 + LG.KEEP_MAX, [], "stop"))
        self.assertEqual(svc.metrics()["loop_guard"]["kept_going"], LG.KEEP_MAX)
        # a conversation that does not repeat itself: a short answer ends the turn as always
        svc, eng, kw, calls, text, done = self.answer("Done.", call_text(other), rounds=(NMCLI, GREP))
        self.assertEqual((calls, len(eng.prompts), text), ([], 1, "Done."))

    def test_an_answer_to_the_user_ends_the_turn(self):
        # #921: a chat of short acknowledgements, tools offered and none called - "Affirmative. Loud and clear." to
        # "can you hear me" was kept going (every sentence of it said before), 3 times at most, and the continuation
        # was joined to it without a space ("clear.I am still here")
        from serve.frontend import openai_to_messages
        other = "grep -n on_bytes host/bellhost/bridge.py"
        ack = "Acknowledged. Standing by for the next command."
        req = agent(user="all tests pass")
        for _ in range(3):
            req["messages"] += [{"role": "assistant", "content": ack}, {"role": "user", "content": "do you mean standing by"}]
        msgs, tools, kw = openai_to_messages(req)
        self.assertTrue(LG.echoes(msgs))                                # the conversation repeats itself ...
        self.assertTrue(LG.answers_user(msgs))                          # ... and the model answers the user
        self.assertFalse(LG.answers_user(openai_to_messages(agent(NMCLI))[0]))   # (a tool result: it works on)
        eng = ScriptEngine(Tok(), ack, call_text(other))
        svc = Server().service(eng)
        ids, thinking, max_new = svc.prepare(msgs, tools, kw, 2000)
        events = [x for k, x in svc.run(ids, thinking, tools, max_new, {"_blocked": kw.get("_blocked")},
                                        threading.Event()) if k == "event"]
        self.assertEqual("".join(e.text for e in events if e.kind == "content"), ack)   # the model's own stop ends it
        self.assertEqual((len(eng.prompts), svc.metrics()["loop_guard"]["kept_going"]), (1, 0))
        # after a tool result the rule stands, and the continuation starts a new paragraph in the client's text
        talk = "OK \u2014 the loop guard is right. Stop repeating identical greps. Break out: use what I have."
        svc, eng, kw, calls, text, done = self.answer(talk, "Next I read bridge.py itself.", rounds=(NMCLI,) * 4)
        self.assertEqual((calls, len(eng.prompts), done["finish"]), ([], 2, "stop"))
        self.assertEqual(text, talk + "\n\nNext I read bridge.py itself.")

    def test_what_is_not_blocked(self):
        # four runs: notes only, the call goes out
        self.assertEqual(self.answer(call_text(NMCLI[0]), rounds=(NMCLI,) * 4)[3], [NMCLI[0]])
        # other arguments, and a blocked call next to another one in the same answer
        self.assertEqual(self.answer(call_text("nmcli dev wifi"))[3], ["nmcli dev wifi"])
        self.assertEqual(self.answer(call_text("ls") + "\n" + call_text(NMCLI[0]))[3], ["ls", NMCLI[0]])
        # the request's "loop_guard": false: nothing blocked
        from serve.frontend import openai_to_messages
        svc = Server().service(ScriptEngine(Tok(), "x"))
        msgs, tools, kw = openai_to_messages(agent(*(NMCLI,) * 5))
        svc.prepare(msgs, tools, kw, 100, guard=False)
        self.assertIsNone(kw["_blocked"])


class Collapse(unittest.TestCase):
    """A conversation that repeats itself: the prompt leaves out what the model already wrote (GLM-5.3 had "Hmm -
    hold on: I realize something important." 543 times in an 88K prompt and went on writing it)."""

    STUCK = ("Hmm \u2014 hold on: I realize something important. Hmm \u2014 hmm.\n\n"
             "OK let me stop theorizing and go empirical: check the slot log.")

    def turns(self, n, new=lambda i: ""):
        """The user's question, then n rounds of the same thinking and the same grep (round i's own thinking new(i))."""
        msgs = [{"role": "user", "content": "why do nc bytes never reach the device?"}]
        for i in range(n):
            msgs += [{"role": "assistant", "content": "", "reasoning_content": self.STUCK + new(i),
                      "tool_calls": [{"id": f"c{i}", "type": "function", "function": {
                          "name": "bash", "arguments": {"command": NMCLI[0]}}}]},
                     {"role": "tool", "tool_call_id": f"c{i}", "content": NMCLI[1]}]
        return msgs

    def test_what_is_left_out(self):
        self.assertIsNone(LG.collapse(self.turns(2)))                  # twice: no loop yet, the prompt as it is
        msgs = self.turns(4, new=lambda i: f" Found: claim {i} is read-only." if i == 2 else "")
        c = LG.collapse(msgs)
        self.assertEqual(len(c.messages), 1 + 2)                       # the 1st round, whole; the rest repeats it -
        self.assertEqual(c.messages[1]["reasoning_content"],          # its thinking with it, less the talk about
                         "Hmm \u2014 hold on: I realize something important. Hmm \u2014 hmm.")   # the loop
        self.assertEqual(c.rounds, 3)
        msgs[5]["content"] = "The claim is read-only, so nc's bytes are dropped."   # text for the user stays
        self.assertEqual(LG.collapse(msgs).messages[3], {"role": "assistant", "content": msgs[5]["content"]})
        self.assertEqual(msgs[3]["reasoning_content"], self.STUCK)      # the request's own messages stay as sent

    def test_content_as_parts(self):
        # #717: an assistant message's content may be a list of OpenAI parts; it must not break the collapse
        self.assertEqual(LG._text([{"type": "text", "text": "a"}, {"type": "image_url"}, "x", {"text": "b"}]), "a b")
        self.assertEqual(LG._text(None), "")
        msgs = self.turns(4, new=lambda i: f" Found: claim {i}." if i == 2 else "")
        for m in msgs:
            if m["role"] == "assistant":
                m["content"] = [{"type": "text", "text": m["content"]}]
        c = LG.collapse(msgs)
        self.assertEqual(c.rounds, 3)
        self.assertTrue(LG.go_on({"content": [{"type": "text", "text": "continue"}]}))

    def test_a_check_run_again_in_a_row(self):
        msgs = [{"role": "user", "content": "x"}]
        for i, n in enumerate((12, 15, 12, 15)):
            msgs += [{"role": "assistant", "content": "", "reasoning_content": f"Try {i}.", "tool_calls": [
                         {"id": f"c{i}", "type": "function", "function": {"name": "bash",
                                                                          "arguments": {"command": "probe"}}}]},
                     {"role": "tool", "tool_call_id": f"c{i}", "content": f"bytes received: {n}"}]
        c = LG.collapse(msgs)
        self.assertEqual(len(c.messages), 3)                           # the first; the rest differ only in numbers

    def test_the_next_request_starts_the_same(self):
        msgs = self.turns(8, new=lambda i: f" Step {i}." if i % 3 == 0 else "")
        whole = LG.collapse(msgs).messages
        for cut in range(3, len(msgs) + 1, 2):                         # (every request ends with a tool result)
            part = LG.collapse(msgs[:cut])
            if part is not None:
                self.assertEqual(part.messages, whole[:len(part.messages)])

    def test_the_answer_text_by_paragraph_and_short_ones_stay(self):
        code = "```\n}\n```"
        msgs = [{"role": "user", "content": "x"}] + [{"role": "assistant", "content": f"Done.\n\n{code}\n\nThe fix "
                                                      "is in uplink.cpp, line 13."} for _ in range(3)]
        c = LG.collapse(msgs)
        self.assertEqual([m["content"] for m in c.messages[2:]], [f"Done.\n\n{code}"] * 2)

    def test_a_long_conversation_keeps_its_prompt_whole(self):
        """#702: above COLLAPSE_MAX_CHARS the collapse is skipped, so the prompt's prefix stays the same and the
        engine's conversation cache is still valid (a 126K-token prompt was read again, ~2 minutes)."""
        msgs = self.turns(200)
        self.assertGreater(LG.conv_chars(msgs), LG.COLLAPSE_MAX_CHARS)
        self.assertIsNone(LG.collapse(msgs))
        os.environ["SAGUARO_LOOP_GUARD_COLLAPSE_MAX"] = "1000000"          # (the behaviour before #702)
        try:
            self.assertIsNotNone(LG.collapse(msgs))
            os.environ["SAGUARO_LOOP_GUARD_COLLAPSE_MAX"] = "lots"              # (not a number: the default, no error)
            self.assertIsNone(LG.collapse(msgs))
        finally:
            os.environ.pop("SAGUARO_LOOP_GUARD_COLLAPSE_MAX", None)

    def test_a_conversation_without_a_loop_is_untouched(self):
        msgs = [{"role": "user", "content": "x"}]
        for i in range(6):
            msgs += [{"role": "assistant", "content": f"Step {i}: reading part {i}.", "reasoning_content": f"Part {i}."},
                     {"role": "user", "content": f"ok {i}"}]
        self.assertIsNone(LG.collapse(msgs))


class RepeatedQuestions(unittest.TestCase):
    """wrong-1796997655 / wrong-1796988770 (rebuilt: the case files live under /data/llm/bench, outside the
    worktree, and are not in the git history): a chat that asks the same thing three times had its answers left out
    of the prompt - a paragraph the model wrote in three of its answers is what a loop looks like, so the collapse
    cut them and the questions went out with no answers between them, and the model answered the wrong one.  A
    repeated question with a repeated answer is not a loop, and a cut never leaves a question (a user turn that asked
    something) without its answer.  Real loops are still cut: a paragraph repeated inside one answer, and repeated
    answers to different or empty user turns."""

    Q = "What is the capital of Australia?"
    A = ("The capital of Australia is Canberra. It was chosen in 1913 as a compromise between Sydney and Melbourne, "
         "and it has been the seat of the Australian Parliament ever since.")
    P = "The daemon restarts nightly because the unit file carries a watchdog timer that fires after a drop."

    def chat(self, *pairs):
        """The (question, answer) pairs of a chat; the caller adds the question now being answered."""
        msgs = []
        for q, a in pairs:
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        return msgs

    def effective(self, msgs):
        """collapse()'s prompt for a conversation that carries a loop (asserted), or the messages unchanged."""
        self.assertTrue(LG.echoes(msgs), "the conversation must carry a loop for the collapse to run")
        c = LG.collapse(msgs)
        return (c.messages if c is not None else msgs), c

    def every_question_answered(self, msgs):
        """Every user turn that asked something - except the last, the question being answered now - has answer text
        after it, before the next user turn."""
        users = [i for i, m in enumerate(msgs) if m.get("role") == "user" and (m.get("content") or "").strip()]
        for i in users[:-1]:
            self.assertTrue(any(x.get("role") == "assistant" and (x.get("content") or "").strip()
                                for x in msgs[i + 1:] if x.get("role") != "user"),
                            f"question turn {i} left with no answer: {(msgs[i].get('content') or '')[:40]!r}")

    def answers_of(self, msgs):
        return [m for m in msgs if m.get("role") == "assistant" and (m.get("content") or "").strip()]

    # ---- item 1: a repeated question keeps its answer ----
    def test_the_same_question_asked_again_keeps_its_answer(self):
        msgs = self.chat((self.Q, self.A), (self.Q, self.A), (self.Q, self.A)) \
            + [{"role": "user", "content": self.Q}]
        out, _ = self.effective(msgs)
        self.every_question_answered(out)                       # no question left hanging ...
        self.assertEqual(len(self.answers_of(out)), 3)          # ... and every answer stays
        self.assertEqual([m["content"] for m in self.answers_of(out)], [self.A] * 3)

    def test_a_repeated_question_keeps_its_reasoning_too(self):
        msgs = []
        for _ in range(3):
            msgs += [{"role": "user", "content": self.Q},
                     {"role": "assistant", "content": "Canberra.", "reasoning_content": self.A}]
        msgs += [{"role": "user", "content": self.Q}]
        out, _ = self.effective(msgs)
        self.every_question_answered(out)
        self.assertEqual([m.get("reasoning_content") for m in out if m.get("role") == "assistant"], [self.A] * 3)

    def test_a_cut_never_orphans_a_question(self):
        # three different questions, each answered with the same single paragraph: cutting the repeats would leave
        # two questions with no answer, so the floor keeps each turn's answer (and nothing is left out)
        msgs = self.chat(("why does the daemon restart?", self.P),
                         ("what about the staging host?", self.P),
                         ("and the fix?", self.P)) \
            + [{"role": "user", "content": "thanks"}]
        out, _ = self.effective(msgs)
        self.every_question_answered(out)
        self.assertEqual(len(self.answers_of(out)), 3)

    # ---- item 2: real loops are still cut ----
    def test_a_paragraph_repeated_inside_one_answer_is_cut(self):
        msgs = self.chat(("why does the daemon restart?", self.P + "\n\n" + self.P + "\n\nMask it until the patch."),
                         ("and the staging host?", self.P + "\n\nStaging reboots confirmed it."),
                         ("why does the daemon restart?", self.P + "\n\nMask it until the patch.")) \
            + [{"role": "user", "content": "thanks"}]
        out, c = self.effective(msgs)
        self.assertIsNotNone(c)                                 # ... the collapse did cut
        first = self.answers_of(out)[0]["content"]
        self.assertEqual(first.count(self.P), 1)                # the inside repeat is gone, one copy stays
        self.assertIn("Mask it until the patch.", first)

    def test_a_repeated_answer_to_a_different_question_is_cut(self):
        msgs = self.chat(("why does the daemon restart?", self.P + "\n\nMask it until the patch."),
                         ("what about the staging host?", self.P + "\n\nStaging reboots confirmed it."),
                         ("and the fix?", self.P + "\n\nSo mask it and ship.")) \
            + [{"role": "user", "content": "thanks"}]
        out, c = self.effective(msgs)
        self.assertIsNotNone(c)
        answers = self.answers_of(out)
        self.assertEqual(answers[0]["content"].count(self.P), 1)        # the first keeps it ...
        self.assertEqual(answers[1]["content"].count(self.P), 0)        # ... the repeats to the different questions are cut
        self.assertEqual(answers[2]["content"].count(self.P), 0)
        self.assertIn("Staging reboots confirmed it.", answers[1]["content"])   # the new text stays
        self.assertIn("So mask it and ship.", answers[2]["content"])
        self.every_question_answered(out)

    def test_a_repeated_answer_to_an_empty_user_turn_is_cut(self):
        # an empty user turn asked nothing, so its repeated answer is cut like any other loop's (the floor does not
        # fire for a turn that asked nothing)
        msgs = [{"role": "user", "content": "why does the daemon restart?"},
                {"role": "assistant", "content": self.P},
                {"role": "user", "content": ""},
                {"role": "assistant", "content": self.P},
                {"role": "user", "content": ""},
                {"role": "assistant", "content": self.P},
                {"role": "user", "content": "thanks"}]
        out, c = self.effective(msgs)
        self.assertIsNotNone(c)
        self.assertEqual(len(self.answers_of(out)), 1)          # only the first turn's answer survives


class GuardedUsage(unittest.TestCase):
    """After the guard, the engine goes on from prompt + the kept tokens: the request reports its own prompt's
    figures, not that call's (a guarded MiniMax answer said 5,919 cached tokens of a 246-token prompt)."""

    def test_the_request_prompt_not_the_resumed_call(self):
        from serve.server import own_prompt_figures
        got = own_prompt_figures({"prompt_tokens": 246 + 5546, "reused": 5546 + 127, "prompt_ms": 9.5}, 246)
        self.assertEqual((got["prompt_tokens"], got["reused"], got["prompt_ms"]), (246, 127, 9.5))
        self.assertEqual(own_prompt_figures({"prompt_tokens": 1300, "reused": 300}, 1000)["reused"], 0)
        self.assertEqual(own_prompt_figures({"prompt_tokens": 1300, "reused": 5000}, 1000)["reused"], 1000)


# DeepSeek-V4.1's turn markers, as its vocabulary has them (one CONTROL token each): built from code points, so this
# file never spells them out (an agent's own stream through the server must not read as the marker)
DS_USER = chr(0x3c) + chr(0xff5c) + "User" + chr(0xff5c) + chr(0x3e)
DS_EOS = chr(0x3c) + chr(0xff5c) + "end" + chr(0x2581) + "of" + chr(0x2581) + "sentence" + chr(0xff5c) + chr(0x3e)


class DeepTok(Tok):
    """Tok, with DeepSeek's two full-width turn markers as one token each (the only ones its vocabulary has as one;
    the ASCII ones are spelled out of ordinary pieces there)."""

    SPECIALS = Tok.SPECIALS + [DS_USER, DS_EOS]
    special_ids = {"eos": 256 + len(SPECIALS) - 1}     # (DS_EOS: the engine's --eos, default the tokenizer's)


class MiniTok(DeepTok):
    """DeepTok, with MiniMax-M3.1's end-of-thinking tag as one token too (what the server looks up as its
    think_end_id, serve/server.py; the plain "</think>" held too, as that vocabulary may have it)."""

    SPECIALS = DeepTok.SPECIALS + ["</mm:think>"]


class SeqEngine:
    """Answer k of a request (its k-th engine call) is seqs[k] (the last one again after that), then the turn's end.
    Records every call's prompt."""

    def __init__(self, tok, *seqs):
        self.tok, self.max_context, self.prompts = tok, 1 << 20, []
        self.samplings = []
        self.seqs = seqs

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        self.samplings.append(dict(sampling or {}))
        seq = self.seqs[min(len(self.prompts), len(self.seqs)) - 1]
        for t in (seq + self.tok.encode(IM_END, parse_special=True))[:max_new]:
            yield t


class ThinkingMarkers(unittest.TestCase):
    """A model that quotes one of the server's end-of-turn markers inside its thinking ended the turn there (the
    engine stops at its own EOS token, the server at its markers) - the agent died mid-thinking.  Inside the thinking
    such a marker is the model's text: its token is skipped, and at the engine's EOS the server goes on with a note
    (THINK_RESTARTS times).  In the answer it is text too when quoted in code or inside a tool call's body; spelled
    out in ordinary pieces or in plain prose it ends the turn as always."""

    def answer(self, *seqs, tok=None, stop=None, budget=None, token_only_end=False, kind=None, template=None):
        from serve.frontend import openai_to_messages
        tok = tok or DeepTok()
        eng = SeqEngine(tok, *seqs)
        svc = Service(eng, tok, template) if template is not None else Server().service(eng)
        if budget is not None:
            svc.think_budget = budget
        if token_only_end:
            svc.template.deepseek = True
        if kind:
            svc.engine_kind = kind
        msgs, tools, kw = openai_to_messages(agent())
        ids, thinking, max_new = svc.prepare(msgs, tools, kw, 2000)
        events, done = [], None
        sampling = {"_blocked": kw.get("_blocked"), "_think_resume": kw.get("_think_resume")}
        if stop is not None:
            sampling["stop"] = stop
        for kind, x in svc.run(ids, thinking, tools, max_new, sampling, threading.Event()):
            if kind == "event":
                events.append(x)
            elif kind == "done":
                done = x
        text = "".join(e.text for e in events if e.kind == "content")
        reason = "".join(e.text for e in events if e.kind == "reasoning")
        calls = [e.call.name for e in events if e.kind == "tool_call"]
        return svc, eng, text, reason, calls, done

    def test_a_user_marker_in_the_thinking_is_text(self):
        # its token is skipped, not fed: the thinking goes on and the answer follows
        tok = DeepTok()
        mark = tok.encode(DS_USER, parse_special=True)[0]
        seq = tok.encode("thinking `", parse_special=True) + [mark] + \
            tok.encode("` still thinking.\n</think>\n\nANSWER OK", parse_special=True)
        svc, eng, text, reason, calls, done = self.answer(seq, tok=tok)
        self.assertEqual((len(eng.prompts), done["finish"]), (1, "stop"))
        self.assertIn("ANSWER OK", text)
        self.assertNotIn(DS_USER, reason)                  # (the marker is the turn's token, not the thinking's text)

    def test_no_budget_still_closes_the_thinking_at_its_end_token(self):
        # #786: thinking_budget 0 and DeepSeek's token-only end: the end token is tracked all the same, the reasoning
        # closes there and the answer is the content - no "</think>" in the reasoning, no restart
        tok = DeepTok()
        seq = tok.encode("thinking.</think>" + chr(10) * 2 + "ANSWER OK", parse_special=True)
        for budget in (0, 32768):
            svc, eng, text, reason, calls, done = self.answer(seq, tok=tok, budget=budget, token_only_end=True)
            self.assertEqual((len(eng.prompts), done["finish"], svc.think_end_id is not None), (1, "stop", True))
            self.assertIn("ANSWER OK", text)
            self.assertNotIn("</think>", reason)
            self.assertIn("thinking.", reason)

    def test_qfn_a_quoted_end_tag_in_the_thinking_is_text(self):
        # an agent working on this server's code quotes MockEngine(tok, "</think>\n\nhello") and an open ```python fence in
        # its thinking: the tag came as ordinary pieces, so the thinking went on into the answer, and the tool call after
        # the real end stood in the fence's shadow and was never run (2026-11-25).  QFN closes on its token alone.
        tok = DeepTok()
        quote = tok.encode('the edit: MockEngine(tok, "</think>\n\nhello")\n```python\nx = 1\n', parse_special=False)
        end = tok.encode("</think>", parse_special=True)
        seq = quote + end + tok.encode("\n\nANSWER OK", parse_special=True)
        for kind in ("qfn", None):
            svc, eng, text, reason, calls, done = self.answer(seq, tok=tok, kind=kind, budget=0)
            if kind:
                self.assertEqual(text.strip(), "ANSWER OK")
                self.assertIn('"</think>', reason)
                self.assertIn("```python", reason)
            else:                                       # (today's text search, the other engines': the quote ends it)
                self.assertNotEqual(text.strip(), "ANSWER OK")

    def test_a_quoted_end_tag_stays_text_for_the_other_token_rule_engines(self):
        # P124q: the QFN case above, for the three engines the token rule just reached - the GLM, MiniMax and Hy4
        # models hold a single end-of-thinking token too (GLM's </think>, the one the budget's forced close sends;
        # MiniMax's </mm:think>; Hy4's suffixed tag, named plain </think> in what the server reads), so a quote of
        # the tag spelled out of ordinary pieces is text: the thinking goes on to the REAL token, and the tool call
        # written after it is kept.  (The engine_kind-less branch of the QFN case pins the text rule that is left.)
        mm3 = ChatTemplate(ROOT / "tools" / "mm3" / "chat_template.jinja")
        hy4 = ChatTemplate(ROOT / "serve" / "fixtures" / "hy4_flash" / "chat_template.jinja")
        for kind, template, tag in (("glm", None, "</think>"), ("minimax", mm3, "</mm:think>"),
                                    ("hy4", hy4, "</think>")):     # (Hy4's vocab check falls back to the plain name)
            with self.subTest(kind):
                t = MiniTok() if kind == "minimax" else DeepTok()
                quote = t.encode('the edit: MockEngine(tok, "</think>\n\nhello")\n```python\nx = 1\n',
                                 parse_special=False)
                end = t.encode(tag, parse_special=True)
                seq = quote + end + t.encode("\n\nHere it is.\n", parse_special=True) + \
                    t.encode(call_text("ls -la"), parse_special=True)
                svc, eng, text, reason, calls, done = self.answer(seq, tok=t, kind=kind, template=template)
                self.assertEqual((len(eng.prompts), done["finish"]), (1, "stop"))
                self.assertIsNotNone(svc.think_end_id)          # (the vocabulary has the single token to close on)
                self.assertIn("Here it is.", text)              # (the answer followed the real token)
                self.assertNotIn("```python", text)             # (the quote stayed in the thinking, not the answer)
                self.assertIn('"</think>', reason)
                self.assertIn("```python", reason)
                self.assertEqual(calls, ["bash"])               # (the call written after it: kept)

    def test_minimax_closes_on_a_plain_end_tag_token_too(self):
        # a MiniMax vocabulary may hold a plain "</think>" beside its </mm:think> (serve/server.py): a model that
        # samples THAT token closed nothing once the text rule went - the whole answer ran on as reasoning, the call
        # after it was never read out and the turn ended with the stop note (REVIEW-RESULT finding 2).  The plain
        # token ends the reasoning just the same (think_end_id_alt); the engine's forced close keeps the canonical.
        tok = MiniTok()
        seq = tok.encode("thinking.", parse_special=True) + tok.encode("</think>", parse_special=True) + \
            tok.encode("\n\nHere it is.\n", parse_special=True) + tok.encode(call_text("ls -la"), parse_special=True)
        svc, eng, text, reason, calls, done = self.answer(
            seq, tok=tok, kind="minimax", template=ChatTemplate(ROOT / "tools" / "mm3" / "chat_template.jinja"))
        self.assertEqual((len(eng.prompts), done["finish"]), (1, "stop"))
        self.assertEqual(svc.think_end_id_alt, tok.encode("</think>", parse_special=True)[0])
        self.assertIn("Here it is.", text)
        self.assertNotIn("thinking.", text)                     # (the answer is the answer, not the reasoning)
        self.assertIn("thinking.", reason)
        self.assertEqual(calls, ["bash"])                       # (the call after it: read out, as the answer's)
        self.assertNotIn(THINK_STOP_NOTE, text)

    def test_the_engine_eos_in_the_thinking_resumes_it(self):
        tok = DeepTok()
        eos = tok.encode(DS_EOS, parse_special=True)[0]
        self.assertEqual(tok.special_ids["eos"], eos)
        first = tok.encode("thinking about ", parse_special=True) + [eos]
        second = tok.encode("</think>\n\nANSWER OK", parse_special=True)
        svc, eng, text, reason, calls, done = self.answer(first, second, tok=tok)
        self.assertEqual((len(eng.prompts), done["finish"]), (2, "stop"))
        self.assertIn("ANSWER OK", text)
        said = svc.tok.decode(eng.prompts[1][len(eng.prompts[0]):])
        self.assertIn(THINK_NOTE, said)                 # (the server's note: go on with the thinking)
        self.assertIn(LG.keep_steer(1), said)
        # the continuation is marked: the QFN engine keeps no checkpoint inside the reply (cont=1)
        self.assertEqual([bool(x.get("_cont")) for x in eng.samplings], [False, True])
        from serve.qfn_engine import StrataEngine
        self.assertIn(" cont=1", StrataEngine.sampling_keys(eng.samplings[1]))
        self.assertNotIn("cont=", StrataEngine.sampling_keys(eng.samplings[0]))

    def test_the_resume_is_capped(self):
        tok = DeepTok()
        eos = tok.encode(DS_EOS, parse_special=True)[0]
        seq = tok.encode("thinking ", parse_special=True) + [eos]
        svc, eng, text, reason, calls, done = self.answer(seq, tok=tok)
        # the last restart is the answer's: the reasoning is closed, </think> is in the prompt, and the continuation
        # (a third engine call) is the model writing its answer - the fixture replays its one script, so that replay
        # is the answer here, not the note
        self.assertEqual((len(eng.prompts), done["finish"]), (1 + THINK_RESTARTS, "stop"))
        self.assertTrue(text.strip())                       # (never an empty answer: the client would retry it)

    def test_a_whole_thinking_turn_is_never_empty(self):
        # the shape an agent gets from DeepSeek-V4.1 when the history carries its reasoning as plain text: the answer
        # (and the tool calls) written inside the thinking, then the engine's EOS - every time the server resumes.
        # The last restart closes the thinking and the continuation is the answer: the fixture's replay of its
        # script, so the turn ends with something to read, never with a reasoning block and no content at all.
        tok = DeepTok()
        eos = tok.encode(DS_EOS, parse_special=True)[0]
        seq = tok.encode("Let me check these.\n\nLet me do it.", parse_special=True) + [eos]
        svc, eng, text, reason, calls, done = self.answer(seq, tok=tok)
        self.assertEqual((done["finish"], len(eng.prompts)), ("stop", 1 + THINK_RESTARTS))
        self.assertIn("Let me do it.", reason)              # (what it wrote stayed the reasoning: not the answer)
        self.assertTrue(text.strip())                       # (the answer is the continuation's: never empty)

    def test_no_resume_a_call_at_the_thinking_s_end_is_read_out_of_it(self):
        # no resume the template can render: the restarts never run, the turn ends at the first EOS - and a call
        # the reasoning ENDS with is read out of it by the salvage (the note only when there is no such call)
        from serve.frontend import openai_to_messages
        tok = DeepTok()
        eos = tok.encode(DS_EOS, parse_special=True)[0]
        seq = tok.encode("Let me look.\n\n", parse_special=True) + \
            tok.encode(call_text("ls -la"), parse_special=True) + [eos]
        eng = SeqEngine(tok, seq)
        svc = Server().service(eng)
        msgs, tools, kw = openai_to_messages(agent())
        ids, thinking, max_new = svc.prepare(msgs, tools, kw, 2000)
        events, done = [], None
        for kind, x in svc.run(ids, thinking, tools, max_new, {"_blocked": None, "_think_resume": None},
                               threading.Event()):
            if kind == "event":
                events.append(x)
            elif kind == "done":
                done = x
        text = "".join(e.text for e in events if e.kind == "content")
        calls = [e.call.name for e in events if e.kind == "tool_call"]
        self.assertEqual((len(eng.prompts), done["finish"]), (1, "stop"))
        self.assertEqual(calls, ["bash"])                   # (the call its reasoning ended with)
        self.assertNotIn(THINK_STOP_NOTE, text)

    def test_a_call_written_in_the_thinking_is_read_out_of_it(self):
        # the turn a DeepSeek agent really dies in: the model writes the call it means to make INSIDE its thinking and
        # ends the turn there.  The answer channel never sees it, so nothing went out at all - the call is read out of
        # what the model wrote (see the salvage in the restarts' last branch), not the note
        tok = DeepTok()
        eos = tok.encode(DS_EOS, parse_special=True)[0]
        seq = tok.encode("Let me look.\n\n", parse_special=True) + \
            tok.encode(call_text("ls -la"), parse_special=True) + [eos]
        svc, eng, text, reason, calls, done = self.answer(seq, tok=tok)
        self.assertEqual(calls, ["bash"])                   # (the call it wrote in the thinking, as the answer's)
        self.assertNotIn(THINK_STOP_NOTE, text)
        self.assertIn("<tool_call>", reason)                # (still the reasoning's text too: nothing was moved)

    def test_a_marker_in_code_or_a_call_in_the_answer_is_text(self):
        tok = DeepTok()
        user = tok.encode(DS_USER, parse_special=True)[0]
        code = tok.encode("</think>\n\nThe marker is `", parse_special=True) + [user] + \
            tok.encode("` in the docs.\n\nANSWER OK", parse_special=True)
        svc, eng, text, reason, calls, done = self.answer(code, tok=tok)
        self.assertEqual((len(eng.prompts), done["finish"]), (1, "stop"))
        self.assertIn("ANSWER OK", text)
        self.assertIn(DS_USER, text)                       # (kept as the answer's text)
        fence = tok.encode("</think>\n\n```\n", parse_special=True) + [user] + \
            tok.encode("\n```\n\nANSWER OK", parse_special=True)
        svc, eng, text, reason, calls, done = self.answer(fence, tok=tok)
        self.assertIn("ANSWER OK", text)
        call = tok.encode("</think>\n\n" + call_text("cat `" + DS_USER + "`") +
                          "\n\nANSWER OK", parse_special=True)
        svc, eng, text, reason, calls, done = self.answer(call, tok=tok)
        self.assertEqual((len(eng.prompts), calls, done["finish"]), (1, ["bash"], "stop"))
        self.assertIn("ANSWER OK", text)

    def test_a_marker_in_the_answer_prose_ends_the_turn(self):
        tok = DeepTok()
        eos = tok.encode(DS_EOS, parse_special=True)[0]
        seq = tok.encode("</think>\n\nIt said ", parse_special=True) + [eos] + \
            tok.encode(" here.\n\nANSWER OK", parse_special=True)
        svc, eng, text, reason, calls, done = self.answer(seq, tok=tok)
        self.assertEqual(done["finish"], "stop")
        self.assertNotIn("ANSWER OK", text)
        # spelled out in ordinary pieces, in the answer's prose: the text scan ends it too
        seq = tok.encode("</think>\n\nIt said ", parse_special=True) + tok.encode(DS_EOS, parse_special=False) + \
            tok.encode(" here.\n\nANSWER OK", parse_special=True)
        svc, eng, text, reason, calls, done = self.answer(seq, tok=tok)
        self.assertNotIn("ANSWER OK", text)
        # ... but in inline code the pieces are text
        seq = tok.encode("</think>\n\n`", parse_special=True) + tok.encode(DS_EOS, parse_special=False) + \
            tok.encode("`\n\nANSWER OK", parse_special=True)
        svc, eng, text, reason, calls, done = self.answer(seq, tok=tok)
        self.assertEqual((len(eng.prompts), done["finish"]), (1, "stop"))
        self.assertIn("ANSWER OK", text)

    def test_a_second_think_end_in_the_answer_is_dropped(self):
        # the answer's continuation runs after the reasoning was closed (the last restart's shape): a model that
        # closes once more - or closes first and reasons on in the content, as its context's examples show it -
        # would otherwise put the tag verbatim into the answer's text (46 turns of 11-23).  The tag is no one's text
        tok = DeepTok()
        tag = chr(0x3c) + "/think" + chr(0x3e)             # the end-of-thinking tag, spelled out codepoint-wise
        end = tok.encode(tag, parse_special=True)[0]
        seq = tok.encode("thinking about it", parse_special=True) + [end] + \
            tok.encode("ANSWER OK", parse_special=True) + [end] + \
            tok.encode(" the model wrote this on in the content", parse_special=True)
        svc, eng, text, reason, calls, done = self.answer(seq, tok=tok, token_only_end=True)
        self.assertNotIn(tag, text)                         # (the second one: dropped, not the answer's text)
        self.assertIn("the model wrote this on in the content", text)   # (what follows it: still the answer)
        self.assertNotIn(tag, reason)                       # (the first one closed the reasoning: not its text either)
        # #1392: what came between the two closes was thinking - the reasoning's, not the answer's
        self.assertIn("ANSWER OK", reason)
        self.assertNotIn("ANSWER OK", text)
        with mock.patch("serve.server.THINK_RECLOSE_HOLD", 0):    # (no hold: as before #1392)
            svc, eng, text, reason, calls, done = self.answer(seq, tok=tok, token_only_end=True)
        self.assertIn("ANSWER OK", text)
        self.assertNotIn(tag, text)

    def test_a_gguf_named_tokenizer_resumes_at_every_turn_end_the_engine_stops_at(self):
        # GLM's pack tokenizer names its ids by their GGUF keys (no "eos"), and the GLM engine ends at every turn-end
        # token (<|endoftext|>, <|user|>, <|observation|>): a turn end in the thinking ended the engine there, and the
        # server, waiting for an "eos" it never knew, closed the answer as "length" mid-thinking
        class GgufTok(Tok):
            special_ids = {"tokenizer.ggml.eos_token_id": 256 + 2}
        tok = GgufTok()
        first = tok.encode("thinking about ", parse_special=True)      # (SeqEngine ends it with <|im_end|>)
        second = tok.encode("</think>\n\nANSWER OK", parse_special=True)
        svc, eng, text, reason, calls, done = self.answer(first, second, tok=tok)
        self.assertEqual(svc.eos_ids, svc.stop_ids)
        self.assertEqual((len(eng.prompts), done["finish"]), (2, "stop"))
        self.assertIn("ANSWER OK", text)

    def test_a_client_stop_string_stops_inside_code(self):
        # the quoted-marker rule is for the server's own markers: a client's stop string stops wherever it is
        tok = DeepTok()
        seq = tok.encode("</think>\n\n```\nx = 1\nEND\ny = 2\n```\n\nANSWER OK", parse_special=True)
        svc, eng, text, reason, calls, done = self.answer(seq, tok=tok, stop=["END"])
        self.assertEqual(done["finish"], "stop")
        self.assertIn("x = 1", text)
        self.assertNotIn("y = 2", text)


class Memo(unittest.TestCase):
    """SAGUARO_LOOP_GUARD_MEMO: the scans of a whole conversation give what they give without it - for random
    conversations that repeat themselves in every way the guard looks for, as a client sends them (new objects every
    request), grown, edited, cut, rolled back and taken up again, with other conversations in between; with a memo
    so small that it turns over all the time, too.  (The rest of this file passes with SAGUARO_LOOP_GUARD_MEMO=1
    set.)"""

    WORDS = ("alpha beta gamma delta build test link error line file make run check value result path node "
             "kernel token stream").split()

    def setUp(self):
        self.was = LG.MEMO
        self.caps = [(m, m.cap) for m in (LG._ARGS, LG._RESULT, LG._SAID)]
        self.addCleanup(self.restore)

    def restore(self):
        LG.MEMO = self.was
        for m, cap in self.caps:
            m.cap = cap
            m.clear()

    def text(self, rng, big=False):
        """Prose from a few stock sentences (so pieces come back), now and then a code block, numbers, the model's
        talk about its loop, odd spacing, non-ASCII."""
        stock = ["Hmm - hold on: I realize something important.", "Now let me check the build.", "OK.", "Done.",
                 "I keep repeating myself, I am in a loop.", "The loop guard is right.", "Result: 12 bytes received.",
                 "Result: 15 bytes received.", "```\nmake -j8\nexit 0\n```", "Größe: 3 – fertig.", "}", ""]
        out = []
        for _ in range(rng.randrange(0, 6 if not big else 60)):
            if rng.random() < 0.6:
                out.append(rng.choice(stock))
            else:
                out.append(" ".join(rng.choice(self.WORDS) for _ in range(rng.randrange(1, 12))) +
                           rng.choice([".", "!", "?", "", " %d" % rng.randrange(100)]))
            out.append(rng.choice([" ", "\n", "\n\n", "", "  \n "]))
        return "".join(out)

    def call(self, rng):
        name = rng.choice(["bash", "read", "grep"])
        args = rng.choice([{"cmd": "make"}, {"cmd": "sleep 5; make"}, {"path": "a.c", "n": rng.randrange(3)},
                           {"pattern": rng.choice(self.WORDS)}, "not json", "", None])
        if isinstance(args, dict) and rng.random() < 0.7:
            args = json.dumps(args) if rng.random() < 0.8 else json.dumps(args, indent=1)   # (a client's string)
        fn = {"name": name, "arguments": args}
        return {"id": "c%d" % rng.randrange(10 ** 6), "type": "function", "function": fn} if rng.random() < 0.9 else fn

    def result(self, rng, big=False):
        r = rng.random()
        if r < 0.5:
            return rng.choice(["ok", "error: 1 failed", "bytes received: 12", "bytes received: 15", "", "\x00\ufffd x"])
        if r < 0.6:
            return [{"type": "text", "text": "ok"}, {"type": "image_url"}]           # (content parts: not a string)
        if r < 0.65:
            return None
        return self.text(rng, big)

    def turn(self, rng, big=False):
        """The messages a step of a conversation adds."""
        r = rng.random()
        if r < 0.15:
            return [{"role": "user", "content": rng.choice(["continue", "ok", "Please go on.", "what now?", "fix it",
                                                            [{"type": "text", "text": "continue"}]])}]
        if r < 0.2:
            return [{"role": "system", "content": "note"}]
        m = {"role": "assistant"}
        if rng.random() < 0.8:
            m["content"] = rng.choice([self.text(rng, big), "", None, [{"type": "text", "text": "Done."}]])
        if rng.random() < 0.6:
            m["reasoning_content"] = rng.choice([self.text(rng, big), self.text(rng, big), "", None])
        out = [m]
        if rng.random() < 0.75:
            calls = [self.call(rng) for _ in range(rng.choice([1, 1, 1, 2, 3]))]
            m["tool_calls"] = calls
            n = len(calls) if rng.random() < 0.85 else rng.randrange(0, len(calls) + 2)   # (results missing, one more)
            out += [{"role": "tool", "tool_call_id": "x", "content": self.result(rng, big)} for _ in range(n)]
        return out

    def scans(self, messages):
        fresh = json.loads(json.dumps(messages))            # a request's own objects, as the server parses them
        before = json.dumps(fresh)
        c = LG.collapse(fresh)
        out = (LG.tool_blocked(fresh), LG.echoes(fresh), LG.tool_repeat(fresh), c, LG.said_before(fresh),
               LG.conv_chars(fresh), LG._tool_calls(fresh))
        self.assertEqual(json.dumps(fresh), before)         # (the request's messages are left as they came)
        return out

    def both(self, messages):
        LG.MEMO = False
        plain = self.scans(messages)
        LG.MEMO = True
        memo = self.scans(messages)
        self.assertEqual(plain, memo)
        self.assertIs(type(plain[4]), set)                  # (said_before: a set, used for `in` only - no order)
        self.assertIs(type(memo[4]), set)
        self.assertEqual(repr(plain[:4] + plain[5:]), repr(memo[:4] + memo[5:]))   # (the same types and order too)
        return plain

    def run_conversations(self, seed, rounds, big=False):
        rng = random.Random(seed)
        seen = {"blocked": 0, "echoes": 0, "repeat": 0, "collapse": 0}
        for _ in range(rounds):
            convs = [[{"role": "user", "content": "start %d" % k}] for k in range(3)]
            kept = []                                       # earlier states, to roll back to
            for _ in range(rng.randrange(8, 30)):
                k = rng.randrange(3)
                conv, op = convs[k], rng.random()
                if op < 0.62:
                    step = self.turn(rng, big)
                    if rng.random() < 0.45 and len(conv) > 2:      # the same step again: what a loop is made of
                        step = json.loads(json.dumps(rng.choice(kept)[1][-3:] if kept and rng.random() < 0.3
                                                     else self.last_round(conv) or step))
                        step = step * rng.choice([1, 1, 2, 6])     # (... and again: until a call is blocked)
                    conv = conv + step
                elif op < 0.72 and len(conv) > 1:                  # cut
                    conv = conv[:rng.randrange(1, len(conv))]
                elif op < 0.84 and len(conv) > 1:                  # an edit somewhere: a text, a result, a role, a call
                    conv = json.loads(json.dumps(conv))
                    m = conv[rng.randrange(len(conv))]
                    what = rng.random()
                    if what < 0.5:
                        m["content"] = self.text(rng) if rng.random() < 0.7 else LG._text(m.get("content")) + " 7"
                    elif what < 0.7 and m.get("tool_calls"):
                        m["tool_calls"] = m["tool_calls"][:-1] + [self.call(rng)]
                    elif what < 0.85:
                        m["reasoning_content"] = self.text(rng)
                    else:
                        m["role"] = rng.choice(["user", "assistant", "tool"])
                elif op < 0.9 and kept:                            # back to an earlier state of any of them
                    conv = rng.choice(kept)[1]
                elif op < 0.95 and len(conv) > 3:                  # a message taken out of the middle
                    at = rng.randrange(1, len(conv) - 1)
                    conv = conv[:at] + conv[at + 1:]
                else:                                              # the other conversation's tail on this one
                    conv = conv + json.loads(json.dumps(convs[(k + 1) % 3][-4:]))
                convs[k] = conv
                kept.append((k, conv))
                r = self.both(conv)
                seen["blocked"] += bool(r[0])
                seen["echoes"] += bool(r[1])
                seen["repeat"] += r[2] is not None
                seen["collapse"] += r[3] is not None
        return seen

    @staticmethod
    def last_round(conv):
        """The last assistant message with its results (to say and do again)."""
        for i in range(len(conv) - 1, -1, -1):
            if conv[i].get("role") == "assistant":
                return conv[i:i + 4]
        return None

    def test_random_conversations(self):
        seen = self.run_conversations(1121, 150)
        for k, n in seen.items():                           # (the conversations do reach what the guard looks for)
            self.assertGreater(n, 20, k)

    def test_a_memo_that_turns_over(self):
        for m in (LG._ARGS, LG._RESULT, LG._SAID):
            m.clear()
            m.cap = 2000                                    # (a few entries a generation; some texts never kept)
        self.run_conversations(7, 60)
        for m in (LG._ARGS, LG._RESULT, LG._SAID):
            self.assertLessEqual(m.size, m.cap // 2 + m.cap // 8)
            self.assertLessEqual(sum(m.cost(k, v) for k, v in m.new.items()), m.cap // 2 + m.cap // 8)

    def test_long_conversations(self):
        os.environ["SAGUARO_LOOP_GUARD_COLLAPSE_MAX"] = "4000"         # (both sides of the limit come up)
        self.addCleanup(os.environ.pop, "SAGUARO_LOOP_GUARD_COLLAPSE_MAX", None)
        self.run_conversations(3, 25, big=True)

    def test_over_the_limit(self):
        """_conv_over is conv_chars(..) > limit, at the limit itself and around it."""
        rng = random.Random(11)
        for _ in range(200):
            conv = [{"role": "user", "content": "start"}]
            for _ in range(rng.randrange(0, 12)):
                conv += self.turn(rng)
            n = LG.conv_chars(conv)
            for limit in (n - 1, n, n + 1, 1, rng.randrange(1, n + 2), -3):
                self.assertEqual(LG._conv_over(conv, limit), n > limit, (n, limit))
        self.assertEqual(LG._conv_over([], -1), LG.conv_chars([]) > -1)

    def test_strings_only(self):
        """A key that is not a str itself goes the plain way; equal strings give one entry."""
        LG.MEMO = True
        for m in (LG._ARGS, LG._RESULT, LG._SAID):
            m.clear()

        class S(str):
            pass
        self.assertEqual(LG._akey(S('{"a": 1}')), LG.args_key('{"a": 1}'))
        self.assertEqual(LG._akey({"a": 1}), LG.args_key({"a": 1}))
        self.assertEqual(LG._res(["x"]), LG._same(["x"]))
        self.assertEqual(LG._res(1), LG._same(1))
        self.assertEqual((len(LG._ARGS.new), len(LG._RESULT.new)), (0, 0))
        self.assertEqual(LG._akey('{"b": 1, "a": 2}'), LG._akey("".join(['{"b": 1,', ' "a": 2}'])))
        self.assertEqual(LG._res("1"), '"1"')
        self.assertEqual((len(LG._ARGS.new), len(LG._RESULT.new)), (1, 1))
        self.assertIsNone(LG._said({"role": "assistant", "content": [{"type": "text", "text": "x"}]}))
        self.assertIsNone(LG._said({"role": "assistant", "content": "x", "reasoning_content": 5}))

    def test_threads(self):
        """Requests prepared at once (the handler threads): the same results, the memo within its size."""
        LG.MEMO = False
        rng = random.Random(5)
        convs = []
        for k in range(8):
            conv = [{"role": "user", "content": "start"}]
            for _ in range(40):
                conv += self.turn(rng)
            convs.append(conv)
        want = [self.scans(c) for c in convs]
        LG.MEMO = True
        for m in (LG._ARGS, LG._RESULT, LG._SAID):
            m.clear()
            m.cap = 20000
        bad = []

        def work(k):
            for _ in range(30):
                fresh = json.loads(json.dumps(convs[k]))
                got = (LG.tool_blocked(fresh), LG.echoes(fresh), LG.tool_repeat(fresh), LG.collapse(fresh),
                       LG.said_before(fresh), LG.conv_chars(fresh), LG._tool_calls(fresh))
                if got != want[k]:
                    bad.append(k)
        ts = [threading.Thread(target=work, args=(k,)) for k in range(8)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
