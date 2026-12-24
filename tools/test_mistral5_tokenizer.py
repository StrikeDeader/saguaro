"""tools/test_mistral5_tokenizer.py - NemoChonk's Tekken tokenizer, checked without the model.

    python -m unittest tools.test_mistral5_tokenizer

The Tekken tokenizer is byte-level BPE, tiktoken-style: one Split regex (the `tekken` pre-tokenizer) before
the byte-level map, merges by rank, no ignore_merges and no normalizer.  The model's own files were not in
this worktree when the family was written (PLAN-nc-n1-5, N1.5 runs beside N0), so the fixture goes through
the whole path serve uses with a small synthetic vocabulary written from the published vocab header's shape
- the GGUF's tokenizer.ggml.tokens / .merges / .token_type and its bos / eos ids - and through both of the
tokenizer's sources: the model folder's tekken.json (from_tekken, the Split regex traveling with the vocab
as tiktoken carries it) and the GGUF (from_gguf, tokenizer.ggml.pre = "tekken"), plus extract()'s
tokenizer/ pack (from_dir).  The template's marks are CONTROL tokens (type 3): single tokens with
parse_special, text without.  And the plan's corpus round trips, with the 30K one-class runs (#27783).
"""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from gguf_writer import GGUFWriter  # noqa: E402
from strata_tokenizer import BYTE_TO_UNICODE, TEKKEN_PATTERN, Tokenizer, extract  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "tools" / "mistral5" / "chat_template.jinja"
MARKS = ["<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]",
         "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[IMG]", "[ARGS]", "[THINK]", "[/THINK]", "[MODEL_SETTINGS]",
         "[/MODEL_SETTINGS]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"]
WORDS = ["hello", "Ġworld", "Ġ123", "nemochonk"]
CHAIN = ["Ġh", "Ġhe", "Ġhel", "Ġhell", "Ġhello"]     # (a merge chain: every step in the vocabulary, as a trained
MERGES = ["Ġ h", "Ġh e", "Ġhe l", "Ġhel l", "Ġhell o"]  #  BPE vocabulary has its intermediates)


def vocab() -> tuple[list[str], list[int]]:
    tokens = list(BYTE_TO_UNICODE.values()) + WORDS + CHAIN + MARKS
    types = [1] * (256 + len(WORDS) + len(CHAIN)) + [3] * len(MARKS)   # (the marks: type 3, CONTROL)
    return tokens, types


def tekken_json(path) -> pathlib.Path:
    """The fixture's tekken.json, written from the published vocab header's shape: the GGUF's
    tokenizer.ggml.tokens / .merges / .token_type tables, the header's bos / eos as special_ids, and the
    Split regex the file carries (tiktoken-style: the pattern travels with the vocab)."""
    tokens, types = vocab()
    doc = {"model": "gpt2", "pre": "tekken", "pattern": TEKKEN_PATTERN, "tokens": tokens, "merges": MERGES,
           "token_type": types,
           "special_ids": {"bos": tokens.index("<s>"), "eos": tokens.index("</s>")}}
    pathlib.Path(path).write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return pathlib.Path(path)


def gguf(path) -> pathlib.Path:
    tokens, types = vocab()
    w = GGUFWriter()
    w.add("general.architecture", "mistral5")
    w.add("tokenizer.ggml.model", "gpt2")
    w.add("tokenizer.ggml.pre", "tekken")
    w.add("tokenizer.ggml.tokens", tokens)
    w.add("tokenizer.ggml.merges", MERGES)
    w.add("tokenizer.ggml.token_type", types, "array:u32")
    for name, mark in (("bos", "<s>"), ("eos", "</s>")):
        w.add(f"tokenizer.ggml.{name}_token_id", tokens.index(mark), "u32")
    return w.write(path)


class FromTekkenJson(unittest.TestCase):
    def test_the_file(self):
        with tempfile.TemporaryDirectory() as d:
            tk = Tokenizer.from_tekken(tekken_json(pathlib.Path(d) / "tekken.json"))
            self.assertEqual(tk.pre, "tekken")
            self.assertEqual(tk._re.pattern, TEKKEN_PATTERN)
            self.assertFalse(tk.ignore_merges)          # (Tekken merges by rank: no ignore_merges)
            self.assertFalse(tk._nfc)
            self.assertEqual(tk.special_ids["eos"], tk.ids["</s>"])
            self.assertEqual(tk.encode(" hello", parse_special=True), [tk.ids["Ġhello"]])
            self.assertEqual([tk.tokens[i] for i in tk.encode(" hellp", parse_special=True)], ["Ġhell", "p"])

    def test_the_file_carries_its_own_split(self):
        # (tiktoken-style: the pattern travels with the vocab - a tekken.json naming one is read as written)
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "tekken.json"
            tk = Tokenizer.from_tekken(tekken_json(p))
            doc = json.loads(p.read_text(encoding="utf-8"))
            doc["pattern"] = r"[\s\S]"                       # (every character its own piece)
            p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
            tk2 = Tokenizer.from_tekken(p)
            self.assertEqual(tk2._re.pattern, r"[\s\S]")
            self.assertEqual(tk2.encode("a b"), [tk2.ids["a"], tk2.ids["Ġ"], tk2.ids["b"]])
            self.assertEqual(tk2.decode(tk2.encode("a b")), "a b")
        self.assertEqual(tk._re.pattern, TEKKEN_PATTERN)

    def test_a_file_without_tables_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "tekken.json"
            p.write_text(json.dumps({"model": "gpt2"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                Tokenizer.from_tekken(p)


class FromGGUF(unittest.TestCase):
    def test_the_gguf_path(self):
        with tempfile.TemporaryDirectory() as d:
            tk = Tokenizer.from_gguf(gguf(pathlib.Path(d) / "nemochonk.gguf"))
            self.assertEqual(tk.pre, "tekken")
            self.assertEqual(tk._re.pattern, TEKKEN_PATTERN)
            self.assertFalse(tk.ignore_merges)
            self.assertEqual(tk.special_ids["tokenizer.ggml.eos_token_id"], tk.ids["</s>"])
            self.assertEqual(tk.encode(" hello", parse_special=True), [tk.ids["Ġhello"]])


class PackPath(unittest.TestCase):
    """extract()'s tokenizer/ pack - what serve's from_dir reads (server.py's load)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = pathlib.Path(self.tmp.name)
        self.cfg = extract(gguf(self.dir / "nemochonk.gguf"), self.dir, chat_template=PUBLIC)
        self.tk = Tokenizer.from_dir(self.dir / "tokenizer")

    def test_the_pack(self):
        self.assertEqual((self.cfg["pre"], self.cfg["ignore_merges"], self.cfg["pre_pattern"]),
                         ("tekken", False, TEKKEN_PATTERN))
        self.assertEqual(self.tk.pre, "tekken")
        self.assertFalse(self.tk.ignore_merges)
        self.assertEqual((self.dir / "tokenizer" / "chat_template.jinja").read_text(encoding="utf-8"),
                         PUBLIC.read_text(encoding="utf-8"))

    def test_the_marks(self):
        text = "[INST]\nWeather?\n[/INST][THINK]\nlook it up\n[/THINK][TOOL_CALLS]get_weather"
        ids = self.tk.encode(text, parse_special=True)
        self.assertEqual(ids[0], self.tk.ids["[INST]"])             # (the marks are single tokens ...)
        self.assertIn(self.tk.ids["[TOOL_CALLS]"], ids)
        self.assertEqual(self.tk.decode(ids), text)
        plain = self.tk.encode(text)                               # (... with parse_special: CONTROL, type 3)
        self.assertNotIn(self.tk.ids["[INST]"], plain)
        self.assertEqual(self.tk.decode(plain), text)

    def test_corpus(self):
        for s in ["hello world", "hello world 123456 and 9876", "I'M you're THEY'LL",
                  "UTF-8: héllo, combining é", "tabs\tand\nnewlines\r\n  spaces   ",
                  "emoji 👍🏽 and CJK 你好世界", "x = f(a)->b; // done",
                  "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}",
                  "[THINK]reasoning[/THINK]answer"]:
            with self.subTest(s=s):
                self.assertEqual(self.tk.decode(self.tk.encode(s)), s)

    def test_the_call_line_round_trips(self):
        # (the wire format the template writes and the parser reads: the marks whole, the JSON as it is)
        line = '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "days": 2}'
        ids = self.tk.encode(line, parse_special=True)
        self.assertIn(self.tk.ids["[TOOL_CALLS]"], ids)
        self.assertIn(self.tk.ids["[ARGS]"], ids)
        self.assertEqual(self.tk.decode(ids), line)


class ThirtyKOneClass(unittest.TestCase):
    """#27783: the pre-tokenizer regex's stack overflow on long one-class runs - a 30K run tokenizes, however it
    is one class of character."""

    def setUp(self):
        tokens, types = vocab()
        self.tk = Tokenizer(tokens, MERGES, types, pre="tekken")

    def test_the_runs(self):
        for label, text in (("letters", "a" * 30000), ("digits", "1" * 30000), ("CJK", "你" * 30000),
                            ("words", "word " * 7500), ("100K", "a" * 100000)):
            with self.subTest(run=label):
                ids = self.tk.encode(text)
                self.assertEqual(self.tk.decode(ids), text)
                self.assertGreater(len(ids), 0)


if __name__ == "__main__":
    unittest.main()