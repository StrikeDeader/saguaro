"""tools/test_glimmer_tokenizer.py - Muse Glimmer's GGUF tokenizer, checked without the model.

    python -m unittest tools.test_glimmer_tokenizer

The model's GGUF carries a byte-level BPE vocabulary with the `inkling2` pre-tokenizer (its
tokenizer.ggml.pre - the name strata_tokenizer knows as GPT-4o's o200k Split: MINIMAX_PATTERN, no normalizer, BPE
with ignore_merges; the same name Inkling 2's GGUFs carry).  No model ships here: a small synthetic GGUF with the
same pre-tokenizer name, the ATEM marks as CONTROL tokens and a merge chain goes through the whole path serve
uses - from_gguf, extract()'s tokenizer/ pack, from_dir - and the plan's 30K one-class run (#27783: the
pre-tokenizer regex's stack overflow on long runs) through it.
"""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from gguf_writer import GGUFWriter  # noqa: E402
from strata_tokenizer import BYTE_TO_UNICODE, MINIMAX_PATTERN, O200K, Tokenizer, extract  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "tools" / "glimmer" / "chat_template.jinja"
MARKS = ["<|begin_of_text|>", "<|end_of_text|>", "<|eom|>", "<|eot|>", "<|start|>", "<|message|>",
         "<|patch|>", "<|video|>"]
WORDS = ["hello", "Ġworld", "Ġ123", "glimmer"]
CHAIN = ["Ġh", "Ġhe", "Ġhel", "Ġhell", "Ġhello"]     # (a merge chain: every step in the vocabulary, as a trained
MERGES = ["Ġ h", "Ġh e", "Ġhe l", "Ġhel l", "Ġhell o"]  #  BPE vocabulary has its intermediates)


def vocab() -> tuple[list[str], list[int]]:
    tokens = list(BYTE_TO_UNICODE.values()) + WORDS + CHAIN + MARKS
    types = [1] * (256 + len(WORDS) + len(CHAIN)) + [3] * len(MARKS)   # (the marks: type 3, CONTROL)
    return tokens, types


def gguf(path) -> pathlib.Path:
    tokens, types = vocab()
    w = GGUFWriter()
    w.add("general.architecture", "muse-glimmer")
    w.add("tokenizer.ggml.model", "gpt2")
    w.add("tokenizer.ggml.pre", "inkling2")
    w.add("tokenizer.ggml.tokens", tokens)
    w.add("tokenizer.ggml.merges", MERGES)
    w.add("tokenizer.ggml.token_type", types, "array:u32")
    for name, mark in (("bos", "<|begin_of_text|>"), ("eos", "<|end_of_text|>"), ("eot", "<|eot|>")):
        w.add(f"tokenizer.ggml.{name}_token_id", tokens.index(mark), "u32")
    return w.write(path)


class FromGGUF(unittest.TestCase):
    def test_the_gguf_path(self):
        with tempfile.TemporaryDirectory() as d:
            tk = Tokenizer.from_gguf(gguf(pathlib.Path(d) / "glimmer.gguf"))
            self.assertEqual(tk.pre, "inkling2")
            self.assertIn("inkling2", O200K)
            self.assertTrue(tk.ignore_merges)
            self.assertEqual(tk._re.pattern, MINIMAX_PATTERN)
            self.assertFalse(tk._nfc)                       # (MiniMax's NFC is MiniMax's alone)
            self.assertEqual(tk.special_ids["tokenizer.ggml.eos_token_id"], tk.ids["<|end_of_text|>"])
            self.assertEqual(tk.special_ids["tokenizer.ggml.eot_token_id"], tk.ids["<|eot|>"])
            self.assertEqual(tk.encode(" hello", parse_special=True), [tk.ids["Ġhello"]])
            self.assertEqual([tk.tokens[i] for i in tk.encode(" hellp", parse_special=True)], ["Ġhell", "p"])


class PackPath(unittest.TestCase):
    """extract()'s tokenizer/ pack - what serve's from_dir reads (server.py's load)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = pathlib.Path(self.tmp.name)
        self.cfg = extract(gguf(self.dir / "glimmer.gguf"), self.dir, chat_template=PUBLIC)
        self.tk = Tokenizer.from_dir(self.dir / "tokenizer")

    def test_the_pack(self):
        self.assertEqual((self.cfg["pre"], self.cfg["ignore_merges"], self.cfg["pre_pattern"]),
                         ("inkling2", True, MINIMAX_PATTERN))
        self.assertEqual(self.tk.pre, "inkling2")
        self.assertTrue(self.tk.ignore_merges)
        self.assertEqual((self.dir / "tokenizer" / "chat_template.jinja").read_text(encoding="utf-8"),
                         PUBLIC.read_text(encoding="utf-8"))

    def test_the_marks(self):
        text = "<|start|>assistant<|message|>hello<|eot|>"
        ids = self.tk.encode(text, parse_special=True)
        self.assertEqual(ids[0], self.tk.ids["<|start|>"])       # (the marks are single tokens ...)
        self.assertEqual(ids[-1], self.tk.ids["<|eot|>"])
        self.assertEqual(self.tk.decode(ids), text)
        plain = self.tk.encode(text)                               # (... with parse_special: CONTROL, type 3)
        self.assertNotIn(self.tk.ids["<|start|>"], plain)
        self.assertEqual(self.tk.decode(plain), text)

    def test_corpus(self):
        for s in ["hello world", "hello world 123456 and 9876", "I'M you're THEY'LL",
                  "UTF-8: héllo, combining é", "tabs\tand\nnewlines\r\n  spaces   ",
                  "emoji 👍🏽 and CJK 你好世界", "x = f(a)->b; // done"]:
            with self.subTest(s=s):
                self.assertEqual(self.tk.decode(self.tk.encode(s)), s)


class ThirtyKOneClass(unittest.TestCase):
    """#27783: the pre-tokenizer regex's stack overflow on long one-class runs - a 30K run tokenizes, however it
    is one class of character."""

    def setUp(self):
        tokens, types = vocab()
        self.tk = Tokenizer(tokens, MERGES, types, pre="inkling2")

    def test_the_runs(self):
        for label, text in (("letters", "a" * 30000), ("digits", "1" * 30000), ("CJK", "你" * 30000),
                            ("words", "word " * 7500), ("100K", "a" * 100000)):
            with self.subTest(run=label):
                ids = self.tk.encode(text)
                self.assertEqual(self.tk.decode(ids), text)
                self.assertGreater(len(ids), 0)


if __name__ == "__main__":
    unittest.main()