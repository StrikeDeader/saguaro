"""tools/test_tokenizer_qwen4.py - the `qwen4` pre-tokenizer (llama.cpp PR 33626): Qwen3.5's split with ignore_merges,
read from a tokenizer.json at a repo's top or in its tokenizer-compat/ folder.  A synthetic tokenizer whose merges and
whole-vocabulary hits disagree tells the two apart.

    python -m unittest tools.test_tokenizer_qwen4 -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]

import strata_tokenizer as ST  # noqa: E402

G = ST.BYTE_TO_UNICODE[ord(" ")]   # "Ġ"


def synthetic(ignore_merges: bool) -> dict:
    """A byte-level BPE tokenizer.json: every byte a token, "bc" and "abc" in the vocabulary, but only the merge
    "b c" - so plain BPE splits "abc" as a + bc while ignore_merges emits the whole "abc"."""
    vocab = {ST.BYTE_TO_UNICODE[b]: i for i, b in enumerate(range(256))}
    for extra in ("bc", "abc", G + "abc", G + "a"):
        vocab[extra] = len(vocab)
    merges = ["b c", G + " a"]
    added = [{"id": len(vocab), "content": "<|im_start|>", "special": True},
             {"id": len(vocab) + 1, "content": "<|im_end|>", "special": True},
             {"id": len(vocab) + 2, "content": "<think>", "special": False},
             {"id": len(vocab) + 3, "content": "</think>", "special": False}]
    model = {"type": "BPE", "vocab": vocab, "merges": merges}
    if ignore_merges:
        model["ignore_merges"] = True
    return {"model": model, "added_tokens": added}


def write(folder: Path, ignore_merges: bool, sub: str = "") -> Path:
    d = folder / sub
    d.mkdir(parents=True, exist_ok=True)
    tj = d / "tokenizer.json"
    tj.write_text(json.dumps(synthetic(ignore_merges)), encoding="utf-8")
    return tj


class Qwen4Pre(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_ignore_merges_names_qwen4(self):
        self.assertEqual(ST.qwen_pre_of(write(self.dir / "a", True)), "qwen4")
        self.assertEqual(ST.qwen_pre_of(write(self.dir / "b", False)), "qwen35")

    def test_whole_vocab_hit_beats_the_merges(self):
        q4 = ST.Tokenizer.from_hf_json(write(self.dir / "a", True), "qwen4")
        q35 = ST.Tokenizer.from_hf_json(write(self.dir / "b", False), "qwen35")
        self.assertTrue(q4.ignore_merges)
        self.assertFalse(q35.ignore_merges)
        self.assertEqual(q4.encode("abc"), [q4.ids["abc"]])
        self.assertEqual(q35.encode("abc"), [q35.ids["a"], q35.ids["bc"]])
        self.assertEqual(q4.encode(" abc"), [q4.ids[G + "abc"]])
        self.assertEqual(q35.encode(" abc"), [q35.ids[G + "a"], q35.ids["bc"]])
        # (a piece not in the vocabulary still goes through the merges)
        self.assertEqual(q4.encode("bcb"), [q4.ids["bc"], q4.ids["b"]])

    def test_split_is_qwen35s(self):
        """Same pieces as qwen35 (the \\p{M} rule included): only the merge semantics differ."""
        q4 = ST.Tokenizer.from_hf_json(write(self.dir / "a", True), "qwen4")
        self.assertEqual(q4._re.pattern, ST.QWEN35_PATTERN)
        for s in ("Hello, world!", "é_j x=Δy²", "1234 你好\n\n  x"):
            self.assertEqual(q4.decode(q4.encode(s)), s)

    def test_specials(self):
        q4 = ST.Tokenizer.from_hf_json(write(self.dir / "a", True), "qwen4")
        ids = q4.encode("<|im_start|>abc<think>", parse_special=True)
        self.assertEqual(ids, [q4.ids["<|im_start|>"], q4.ids["abc"], q4.ids["<think>"]])
        self.assertEqual(len(q4.encode("<|im_start|>")), 12)   # (a control token is text without parse_special)

    def test_tokenizer_compat_folder(self):
        repo = self.dir / "repo"
        write(repo, True, "tokenizer-compat")
        self.assertEqual(ST.hf_tokenizer_json(repo), repo / "tokenizer-compat" / "tokenizer.json")
        tk = ST.Tokenizer.from_hf_dir(repo)
        self.assertEqual(tk.pre, "qwen4")
        self.assertEqual(tk.encode("abc"), [tk.ids["abc"]])

    def test_root_wins_over_compat(self):
        """The converter's set_vocab: a tokenizer.json at the top is the one; tokenizer-compat/ only without it."""
        repo = self.dir / "repo"
        write(repo, False)
        write(repo, True, "tokenizer-compat")
        self.assertEqual(ST.hf_tokenizer_json(repo), repo / "tokenizer.json")
        self.assertEqual(ST.Tokenizer.from_hf_dir(repo).pre, "qwen35")

    def test_no_tokenizer(self):
        self.assertIsNone(ST.hf_tokenizer_json(self.dir))
        with self.assertRaises(ValueError):
            ST.Tokenizer.from_hf_dir(self.dir)

    def test_pack_dir_round_trip(self):
        """A pack's tokenizer/ (what the server loads, Tokenizer.from_dir) with "pre": "qwen4" keeps ignore_merges."""
        src = ST.Tokenizer.from_hf_json(write(self.dir / "a", True), "qwen4")
        t = self.dir / "pack" / "tokenizer"
        t.mkdir(parents=True)
        (t / "vocab.json").write_text(json.dumps(src.ids), encoding="utf-8")
        (t / "merges.txt").write_text("\n".join("%s %s" % k for k, _ in sorted(src.ranks.items(),
                                                                                key=lambda kv: kv[1])),
                                      encoding="utf-8")
        (t / "token_type.json").write_text(json.dumps(src.token_types), encoding="utf-8")
        (t / "tokenizer.json").write_text(json.dumps({"pre": "qwen4"}), encoding="utf-8")
        tk = ST.Tokenizer.from_dir(t)
        self.assertTrue(tk.ignore_merges)
        self.assertEqual(tk.encode("abc"), [tk.ids["abc"]])

    def test_pattern_names(self):
        self.assertEqual(ST.pre_pattern("qwen4"), ST.QWEN35_PATTERN)
        self.assertEqual(ST.pre_pattern("glm5"), ST.GLM_PATTERN)
        self.assertEqual(ST.pre_pattern("qwen35"), ST.QWEN35_PATTERN)


if __name__ == "__main__":
    unittest.main()
