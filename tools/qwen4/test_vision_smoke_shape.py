#!/usr/bin/env python3
"""tools/qwen4/test_vision_smoke_shape.py - vision-smoke-shape-tie: the release gate's vision "shape" check flipped
on a near-tie.  Its one two-fact ask ("What shape is in this picture, and what colour is it? Answer in a few
words.") passed only if the single greedy answer carried BOTH "red" and "circle"; on mortar (HIP, 1.4 beta) a fresh
load answered 'circle' - the colour dropped - in 2 of 3 loads, while 10 of 10 answers inside one load and every
earlier gate said 'circle red' (the picture's tokens unchanged at 1510 every run, and the "describe" check on the
same picture says "a solid red circle" every time).  The engine is not bit-repeatable across loads (expert
placement), so the two-word answer sits on a near-tie between stopping after 'circle' and adding ' red'.  The fix is
the check, not the model: the colour and the shape are now asked in separate one-fact asks - a one-fact answer has
no second fact to drop - and each answer is parsed strictly on its own fact (a wrong colour or shape still fails).
This module unit-tests that parsing and the two-ask wiring.  CPU only.

    cd <repo root> && /opt/llm/saguaro/.venv/bin/python -m unittest tools.qwen4.test_vision_smoke_shape -v
"""
import unittest
from unittest import mock

from tools.qwen4 import vision_smoke as VS


class ShapeAnswerParsing(unittest.TestCase):
    def test_both_facts_pass(self):
        self.assertTrue(VS.shape_answer_ok("red", "circle"))
        self.assertTrue(VS.shape_answer_ok("Red", "CIRCLE"))
        self.assertTrue(VS.shape_answer_ok("red.", "The shape is a circle."))
        self.assertTrue(VS.shape_answer_ok("The colour is red", "It is a circle"))

    def test_a_dropped_fact_fails(self):
        self.assertFalse(VS.shape_answer_ok("circle", "circle"))   # (the near-tie's dropped colour)
        self.assertFalse(VS.shape_answer_ok("", "circle"))
        self.assertFalse(VS.shape_answer_ok("red", ""))

    def test_a_wrong_fact_fails(self):
        self.assertFalse(VS.shape_answer_ok("blue", "circle"))
        self.assertFalse(VS.shape_answer_ok("red", "square"))
        self.assertFalse(VS.shape_answer_ok("green", "blue"))


class CheckShapeWiring(unittest.TestCase):
    """check_shape against a canned server: the two asks are separate one-fact asks on the picture, and their
    answers are parsed strictly."""

    def _run(self, colour, shape):
        calls = []

        def fake_chat(port, messages, **kw):
            calls.append(messages)
            return {"choices": [{"message": {"content": colour if len(calls) == 1 else shape}}]}

        with mock.patch.object(VS, "chat", fake_chat):
            ok, why = VS.check_shape(1, {})
        return ok, why, calls

    def test_two_separate_one_fact_asks_on_the_picture(self):
        ok, why, calls = self._run("red", "circle")
        self.assertTrue(ok, why)
        self.assertEqual(len(calls), 2)   # (one fact per ask: the near-tie's fix)
        for msgs in calls:
            self.assertEqual([c["type"] for c in msgs[0]["content"]], ["image_url", "text"])
        self.assertIn("colour", calls[0][0]["content"][1]["text"].lower())
        self.assertIn("shape", calls[1][0]["content"][1]["text"].lower())

    def test_a_dropped_colour_still_fails(self):
        ok, why, _ = self._run("circle", "circle")
        self.assertFalse(ok, why)
        self.assertIn("colour", why)

    def test_a_wrong_shape_still_fails(self):
        ok, why, _ = self._run("red", "square")
        self.assertFalse(ok, why)


if __name__ == "__main__":
    unittest.main()