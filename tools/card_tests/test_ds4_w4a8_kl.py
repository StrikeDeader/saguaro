#!/usr/bin/env python3
"""tools/card_tests/test_ds4_w4a8_kl.py - the KL card test's parsing on fake answers, no card and no GPU.

ds4_w4a8_kl.sh needs a loaded DeepSeek card; its measuring half (tools/card_tests/ds4_w4a8_kl.py) does not.
This feeds it fake logprobs answers, fake engine logs and fake arm files, and pins what the manager reads off
the card before deciding whether an AMD config may set SAGUARO_DS4_MXFP4_WMMA_FP8=2:

  rows          - what counts as an answer's tokens (choices[0].logprobs.content), the bytes key that keeps two
                  ids decoding to the same text apart, and an answer with no logprobs;
  kl_rows       - identical rows give 0 even when both are truncated (renormalized over their own visible mass),
                  a moved row gives a positive KL, an empty row gives nothing to compare;
  compare       - the positions run while the CONTEXT agrees: up to AND including the first token the arms sample
                  differently, never past it;
  merge         - two prompts summarized as one arm pair;
  parse_read    - the engine's "prompt N tokens = R reused + M read in X ms (Y tok/s)" line, its "N of M" and
                  "request R:" spellings, the last line winning, and no line at all;
  verdict       - PASS / CHECK / FAIL and their exit codes, incl. the bit-exact floor (floor 0 makes every nats a
                  real answer change) and the read-speed line;
  body / kl / readms / verdict as commands - end to end over files under scratch/, with the /tokenize fallback.

Run: /opt/llm/saguaro/.venv/bin/python tools/card_tests/test_ds4_w4a8_kl.py
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ds4_w4a8_kl as KL  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = ROOT / "scratch" / "test_ds4_w4a8_kl"


def entry(text: str, lp: float, top: list[tuple[str, float]]):
    """One OpenAI logprobs entry the way serve/server.py's logprob_entry builds it (token, logprob, bytes,
    top_logprobs of the same shape)."""
    return {"token": text, "logprob": lp, "bytes": list(text.encode()),
            "top_logprobs": [{"token": t, "logprob": v, "bytes": list(t.encode())} for t, v in top]}


def answer(entries: list[dict]) -> dict:
    return {"choices": [{"finish_reason": "stop" if entries else "length", "logprobs": {"content": entries}}]}


A1 = [entry("The", -0.20, [("The", -0.20), ("A", -1.80), ("This", -3.10)]),
      entry(" summary", -0.31, [(" summary", -0.31), (" brief", -1.50), (" word", -3.00)]),
      entry(" is", -0.44, [(" is", -0.44), (" was", -1.20)])]
B1 = [entry("The", -0.24, [("The", -0.24), ("A", -1.70), ("This", -3.30)]),
      entry(" summary", -0.29, [(" summary", -0.29), (" brief", -1.60), (" word", -2.90)]),
      entry(" was", -0.60, [(" was", -0.60), (" is", -0.90)])]


class Rows(unittest.TestCase):
    def test_logprobs_entries_become_rows(self):
        rws = KL.rows(answer(A1))
        self.assertEqual([r["token"] for r in rws], ["The", " summary", " is"])
        self.assertEqual(rws[0]["top"][0], (tuple("The".encode()), -0.20))

    def test_two_ids_of_the_same_text_stay_two_keys(self):
        # a top row can carry two ids that decode alike; the bytes key keeps them apart, so their masses are not
        # merged into one (which would hide a tail difference between the arms)
        e = {"token": "x", "logprob": -0.5, "bytes": [120],
             "top_logprobs": [{"token": " a", "logprob": -0.5, "bytes": [97]},
                              {"token": " a", "logprob": -1.5, "bytes": [32, 97]}]}
        rws = KL.rows(answer([e]))
        self.assertEqual(len(rws[0]["top"]), 2)
        self.assertNotEqual(rws[0]["top"][0][0], rws[0]["top"][1][0])

    def test_an_answer_without_logprobs_is_nothing(self):
        self.assertEqual(KL.rows({"choices": [{"message": {"content": "hi"}}]}), [])
        self.assertEqual(KL.rows({}), [])
        self.assertEqual(KL.rows({"choices": []}), [])


class KlRows(unittest.TestCase):
    def test_identical_rows_give_zero_even_truncated(self):
        top = [("a", -0.5), ("b", -2.0)]        # the visible mass is well under 1.0 (a top-20 row is truncated)
        self.assertAlmostEqual(KL.kl_rows(top, top), 0.0)

    def test_a_moved_row_gives_positive_kl(self):
        self.assertGreater(KL.kl_rows([("a", -0.5), ("b", -2.0)], [("a", -1.2), ("b", -0.9)]), 0.0)

    def test_the_estimate_never_goes_negative(self):
        # the case that used to invert: one row shows x, the other does not, so the shorter row's renormalized
        # "a" sat above the other's and the sum went under 0.  A token only one row shows now sits in the shared
        # "rest" bucket, which both sides hold: the KL is 0 here (what the rows show does not disagree, and what
        # they hide is lumped - a lower bound), and it is never below 0
        self.assertEqual(KL.kl_rows([("a", -0.2), ("x", -2.0)], [("a", -0.2)]), 0.0)
        for a, b in (((("a", -0.2), ("x", -2.0)), (("z", -0.3),)),
                     ((("a", -0.1),), (("a", -0.1), ("b", -0.2), ("c", -0.4))),
                     ((("a", -3.0),), (("a", -0.1),))):
            self.assertGreaterEqual(KL.kl_rows(list(a), list(b)), 0.0)

    def test_a_hidden_shift_still_shows_in_the_rest_bucket(self):
        # both rows show "a", one at 0.819 and the other at 0.407: the rest buckets (0.181 vs 0.593) carry the
        # rest of the story, so a mass shift the top-k rows only hint at is still measured
        self.assertGreater(KL.kl_rows([("a", -0.2)], [("a", -0.9)]), 0.0)

    def test_empty_rows(self):
        self.assertIsNone(KL.kl_rows([], [("a", -0.2)]))
        self.assertIsNone(KL.kl_rows([("a", -0.2)], []))
        self.assertIsNone(KL.kl_rows([(None, None)], [("a", -0.2)]))

    def test_shared_dlogprob(self):
        self.assertAlmostEqual(KL.shared_dlogprob([("a", -0.5), ("b", -1.0)], [("a", -0.7), ("b", -1.2)]), 0.2)
        self.assertIsNone(KL.shared_dlogprob([("a", -0.5)], [("z", -0.5)]))


class Compare(unittest.TestCase):
    def test_positions_run_to_the_first_difference_and_include_it(self):
        c = KL.compare(KL.rows(answer(A1)), KL.rows(answer(B1)))
        self.assertEqual(c["compared"], 3)          # position 2 differs but its CONTEXT still agrees: it counts
        self.assertEqual(c["same_top1"], 2)
        self.assertEqual(c["first_diverge"], 2)
        self.assertTrue(all(k >= 0.0 for k in c["kl"]))

    def test_a_difference_early_stops_the_measure(self):
        first_parts = A1[:1] + [entry("Z", -0.10, [("Z", -0.10), ("y", -2.0)]), A1[2]]
        c = KL.compare(KL.rows(answer(A1)), KL.rows(answer(first_parts)))
        self.assertEqual(c["first_diverge"], 1)
        self.assertEqual(c["compared"], 2)          # position 2 is a different context already: not measured

    def test_identical_answers(self):
        c = KL.compare(KL.rows(answer(A1)), KL.rows(answer(A1)))
        self.assertEqual(c["compared"], 3)
        self.assertEqual(c["first_diverge"], -1)
        self.assertEqual(c["same_top1"], 3)
        self.assertTrue(all(abs(k) < 1e-12 for k in c["kl"]))

    def test_shorter_answer_ends_the_positions(self):
        c = KL.compare(KL.rows(answer(A1)), KL.rows(answer(A1[:1])))
        self.assertEqual(c["compared"], 1)
        self.assertEqual(c["first_diverge"], -1)

    def test_merge_over_two_prompts(self):
        m = KL.merge([KL.compare(KL.rows(answer(A1)), KL.rows(answer(B1))),
                      KL.compare(KL.rows(answer(A1)), KL.rows(answer(A1)))])
        self.assertEqual(m["prompts"], 2)
        self.assertEqual(m["compared"], 6)
        self.assertEqual(m["same_top1"], 5)
        self.assertEqual(m["prompts_diverged"], 1)
        self.assertAlmostEqual(m["top1_pct"], 100.0 * 5 / 6)
        self.assertGreater(m["mean_kl"], 0.0)
        self.assertEqual(m["first_diverge"], 2)


class ParseRead(unittest.TestCase):
    LINE = "saguaro ds4 serve: prompt 20112 tokens = 0 reused + 20112 read in 5340 ms (3766.3 tok/s), " \
           "8 generated in 120 ms (66.67 tok/s); CPU lane 0.0% of the experts"
    OTHER = "saguaro ds4 serve: request 7: prompt 300 tokens = 100 reused + 200 read in 60 ms (3333.3 tok/s), " \
            "5 generated in 90 ms"
    OF_FORM = "saguaro serve: prompt 98179 tokens = 0 reused + 12288 of 98179 read in 17565 ms (700.1 tok/s), x"

    def test_the_ds4_shape(self):
        got = KL.parse_read("noise\n" + self.LINE + "\nmore\n")
        self.assertEqual(got, {"tokens": 20112, "reused": 0, "read": 20112, "read_ms": 5340,
                               "read_tok_s": 3766.3})

    def test_the_request_and_of_spellings(self):
        self.assertEqual(KL.parse_read(self.OTHER)["read"], 200)
        self.assertEqual(KL.parse_read(self.OTHER)["reused"], 100)
        self.assertEqual(KL.parse_read(self.OF_FORM)["read"], 12288)

    def test_the_last_line_wins(self):
        got = KL.parse_read(self.LINE + "\n" + self.OTHER + "\n")
        self.assertEqual(got["tokens"], 300)

    def test_no_line(self):
        self.assertEqual(KL.parse_read(""), {})
        self.assertEqual(KL.parse_read("prompt tokens reused read"), {})


class Verdict(unittest.TestCase):
    READ_OFF = {"read_ms": "5340", "read_tok_s": "3766.3", "read": "20112", "reused": "0"}
    READ_ON = {"read_ms": "4700", "read_tok_s": "4279.1", "read": "20112", "reused": "0"}

    def test_pass_needs_a_floor_and_a_small_kl(self):
        on = {"mean_kl": "0.0090", "max_kl": "0.02", "top1_pct": "99.0", "compared": "300", "prompts": "2",
              "prompts_diverged": "1", "first_diverge": "140"}
        floor = {"mean_kl": "0.0070", "max_kl": "0.01", "top1_pct": "99.5"}
        lines, (word, why) = KL.verdict_text(on, floor, self.READ_OFF, self.READ_ON, 1.5)
        self.assertEqual(word, "PASS")
        self.assertIn("0.0105", why)                       # the bar: 1.5 x the floor
        self.assertTrue(any("read speed on/off" in ln for ln in lines))
        self.assertTrue(any("+13.6%" in ln for ln in lines))    # 5340 / 4700 - 1, the arm's prompt read

    def test_a_kl_over_the_bar_fails(self):
        on = {"mean_kl": "0.0110", "max_kl": "0.02", "top1_pct": "98.0"}
        floor = {"mean_kl": "0.0070", "max_kl": "0.01", "top1_pct": "99.5"}
        self.assertEqual(KL.verdict_text(on, floor, self.READ_OFF, self.READ_ON, 1.5)[1][0], "FAIL")

    def test_no_floor_is_a_check_not_a_verdict(self):
        on = {"mean_kl": "0.0090", "max_kl": "0.02", "top1_pct": "99.0"}
        lines, (word, why) = KL.verdict_text(on, {}, self.READ_OFF, self.READ_ON, 1.5)
        self.assertEqual(word, "CHECK")
        self.assertIn("off floor on", why)
        self.assertIn("mean none", "\n".join(lines))        # the floor's KL line says none, it was not run

    def test_a_bit_exact_floor_says_every_nats_is_real(self):
        on = {"mean_kl": "0.0090", "max_kl": "0.02", "top1_pct": "99.0"}
        floor = {"mean_kl": "0.0", "max_kl": "0.0", "top1_pct": "100.0"}
        lines, (word, why) = KL.verdict_text(on, floor, self.READ_OFF, self.READ_ON, 1.5)
        self.assertEqual(word, "FAIL")
        self.assertIn("bit for bit", why)

    def test_no_kl_at_all_fails_loudly(self):
        lines, (word, why) = KL.verdict_text({}, {}, {}, {}, 1.5)
        self.assertEqual(word, "FAIL")
        self.assertIn("logprobs", why)

    def test_exit_codes_match_the_words(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        on = SCRATCH / "v-kl-on"; floor = SCRATCH / "v-kl-floor"
        ro = SCRATCH / "v-off.read"; rn = SCRATCH / "v-on.read"
        KL.write_kv(str(on), {"mean_kl": "0.0090", "max_kl": "0.02", "top1_pct": "99.0"})
        KL.write_kv(str(floor), {"mean_kl": "0.0070", "max_kl": "0.01"})
        KL.write_kv(str(ro), self.READ_OFF)
        KL.write_kv(str(rn), self.READ_ON)
        self.assertEqual(KL.main(["verdict", "--kl", str(on), "--floor", str(floor),
                                  "--read-off", str(ro), "--read-on", str(rn), "--bar-ratio", "1.5"]), 0)
        self.assertEqual(KL.main(["verdict", "--kl", str(on),
                                  "--read-off", str(ro), "--read-on", str(rn), "--bar-ratio", "1.5"]), 2)
        KL.write_kv(str(floor), {"mean_kl": "0.0010", "max_kl": "0.01"})
        self.assertEqual(KL.main(["verdict", "--kl", str(on), "--floor", str(floor),
                                  "--read-off", str(ro), "--read-on", str(rn), "--bar-ratio", "1.5"]), 1)


class Commands(unittest.TestCase):
    def test_body_ask_files_kl_and_readms_end_to_end(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        closed = 1                      # port 1 answers nothing: the model id and the size both fall back
        b1, b2 = SCRATCH / "ask1.body", SCRATCH / "read.body"
        self.assertEqual(KL.main(["body", "--port", str(closed), "--out", str(b1), "--size", "64",
                                  "--seed", "t", "--question", "Q", "--max-tokens", "32", "--top", "5"]), 0)
        body = json.loads(b1.read_text(encoding="utf-8"))
        self.assertIs(body["logprobs"], True)
        self.assertEqual(body["top_logprobs"], 5)
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(body["max_tokens"], 32)
        self.assertTrue(body["messages"][0]["content"].startswith("Reference t:"))
        self.assertEqual(KL.main(["body", "--port", str(closed), "--out", str(b2), "--size", "32",
                                  "--seed", "r", "--question", "Q", "--max-tokens", "8", "--logprobs", "0"]), 0)
        self.assertNotIn("logprobs", json.loads(b2.read_text(encoding="utf-8")))

        a1, a2 = SCRATCH / "a1.answer", SCRATCH / "a2.answer"
        a1.write_text(json.dumps(answer(A1)), encoding="utf-8")
        a2.write_text(json.dumps(answer(B1)), encoding="utf-8")
        kl = SCRATCH / "kl-on"
        self.assertEqual(KL.main(["kl", "--a", str(a1), "--b", str(a2), "--out", str(kl)]), 0)
        kv = KL.read_kv(str(kl))
        self.assertEqual(kv["compared"], "3")
        self.assertEqual(kv["first_diverge"], "2")
        self.assertAlmostEqual(float(kv["top1_pct"]), 200 / 3, places=3)
        self.assertGreater(float(kv["mean_kl"]), 0.0)
        self.assertAlmostEqual(float(kv["mean_kl"]),
                               sum(KL.compare(KL.rows(answer(A1)), KL.rows(answer(B1)))["kl"]) / 3, places=9)

        eng = SCRATCH / "engine.log"
        eng.write_text("loading ...\n" + ParseRead.LINE + "\n", encoding="utf-8")
        out = SCRATCH / "arm.read"
        self.assertEqual(KL.main(["readms", "--log", str(eng), "--start", "0", "--out", str(out)]), 0)
        self.assertEqual(KL.read_kv(str(out))["read_tok_s"], "3766.3")
        # the byte offset is how the script keeps one arm's line out of the next arm's figures
        self.assertEqual(KL.main(["readms", "--log", str(eng), "--start", "20", "--out", str(out)]), 0)
        self.assertEqual(KL.main(["readms", "--log", str(eng), "--start", "100000", "--out", str(out)]), 1)

    def test_kl_refuses_unbalanced_pairs_and_answers_without_logprobs(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        a1 = SCRATCH / "b-a1.answer"
        a1.write_text(json.dumps(answer(A1)), encoding="utf-8")
        plain = SCRATCH / "b-plain.answer"
        plain.write_text(json.dumps({"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]}),
                         encoding="utf-8")
        self.assertEqual(KL.main(["kl", "--a", str(a1), "--b", str(a1), str(a1), "--out",
                                  str(SCRATCH / "b-kl")]), 2)
        self.assertEqual(KL.main(["kl", "--a", str(a1), "--b", str(plain), "--out", str(SCRATCH / "b-kl")]), 1)


if __name__ == "__main__":
    unittest.main()
