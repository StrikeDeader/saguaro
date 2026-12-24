"""tools/test_nemochonk_tokenizer.py - NemoChonk's GGUF tokenizer (tokenizer.ggml.pre = "tekken-num3"), checked without
the model, and the server's "tokenizer": "gguf" path (serve/model_host.py gguf_tokenizer_dir).

    python -m unittest tools.test_nemochonk_tokenizer

The release's GGUF carries a byte-level BPE vocabulary with llama.cpp's `tekken-num3` pre-tokenizer (Tekken's Split,
numbers in right-aligned groups of three; ignore_merges).  A small synthetic GGUF with that name, the Mistral marks as
CONTROL tokens and a chat template goes through from_gguf, extract()'s tokenizer/ pack, from_dir and
gguf_tokenizer_dir's one-time extraction.  (The real pack was checked against llama.cpp's own llama-tokenize, 59b7165,
CPU-only: 17 strings, ids identical.)
"""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from gguf_writer import GGUFWriter  # noqa: E402
from strata_tokenizer import BYTE_TO_UNICODE, TEKKEN_PRE, Tokenizer  # noqa: E402

MARKS = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"]
WORDS = ["Hello", "12", "123"]
MERGES = ["H e", "He l", "Hel l", "Hell o", "1 2", "12 3"]
CHAIN = ["He", "Hel", "Hell"]
TEMPLATE = ("{{- bos_token -}}{%- for m in messages -%}{%- if m.role == 'user' -%}[INST]{{ m.content }}[/INST]"
            "{%- else -%}{{ m.content }}{{ eos_token }}{%- endif -%}{%- endfor -%}")


def gguf(path) -> pathlib.Path:
    tokens = MARKS + list(BYTE_TO_UNICODE.values()) + CHAIN + WORDS
    types = [3] * len(MARKS) + [1] * (256 + len(CHAIN) + len(WORDS))
    w = GGUFWriter()
    w.add("general.architecture", "nemochonk")
    w.add("tokenizer.ggml.model", "gpt2")
    w.add("tokenizer.ggml.pre", "tekken-num3")
    w.add("tokenizer.ggml.tokens", tokens)
    w.add("tokenizer.ggml.merges", MERGES)
    w.add("tokenizer.ggml.token_type", types, "array:u32")
    w.add("tokenizer.ggml.bos_token_id", 1, "u32")
    w.add("tokenizer.ggml.eos_token_id", 2, "u32")
    w.add("tokenizer.chat_template", TEMPLATE)
    return w.write(path)


class TekkenNum3(unittest.TestCase):
    def test_the_gguf_path(self):
        with tempfile.TemporaryDirectory() as d:
            tk = Tokenizer.from_gguf(gguf(pathlib.Path(d) / "nc.gguf"))
            self.assertEqual(tk.pre, "tekken-num3")
            self.assertIn("tekken-num3", TEKKEN_PRE)
            self.assertTrue(tk.ignore_merges)
            ids = {t: i for i, t in enumerate(tk.tokens)}
            self.assertEqual(tk.encode("Hello"), [ids["Hello"]])
            # digit runs in right-aligned groups of three: 12345 -> 12 | 345, 123 one piece
            pieces = [tk.tokens[i] for i in tk.encode("12345")]
            self.assertEqual("".join(pieces), "12345")
            self.assertEqual(pieces[0], "12")
            self.assertEqual(tk.encode("123"), [ids["123"]])
            self.assertEqual(tk.encode("[INST]Hello[/INST]", parse_special=True),
                             [ids["[INST]"], ids["Hello"], ids["[/INST]"]])
            for s in ["Hello 12345 and 1234567", "CamelCase iPhone", "a\n\nb", "x" * 3000]:
                self.assertEqual(tk.decode(tk.encode(s)), s)

    def test_the_server_path(self):
        from serve import model_host
        with tempfile.TemporaryDirectory() as d:
            pack = gguf(pathlib.Path(d) / "NemoChonk-tiny.gguf")
            var = pathlib.Path(d) / "var"
            tdir = model_host.gguf_tokenizer_dir(pack, var)
            for f in ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json", "chat_template.jinja"):
                self.assertTrue((tdir / f).is_file(), f)
            self.assertEqual((tdir / "chat_template.jinja").read_text(), TEMPLATE)
            tk = Tokenizer.from_dir(tdir)
            self.assertEqual(tk.pre, "tekken-num3")
            self.assertEqual(tk.encode("Hello 12345"), Tokenizer.from_gguf(pack).encode("Hello 12345"))
            stamp = (tdir / "vocab.json").stat().st_mtime_ns
            self.assertEqual(model_host.gguf_tokenizer_dir(pack, var), tdir, "the second start reuses it")
            self.assertEqual((tdir / "vocab.json").stat().st_mtime_ns, stamp)
            self.assertEqual(len(list((var / "tokenizers").iterdir())), 1, "no temporary folder left")


class CacheKeyAndRace(unittest.TestCase):
    def test_the_key_covers_the_whole_metadata(self):
        # F10: the content key hashes the GGUF's whole metadata block - a change past its first MiB (a re-export's
        # vocabulary, same file size) is a different key, so the stale tokenizer is not reused
        from serve import model_host
        with tempfile.TemporaryDirectory() as d:
            def pad(name, c):
                w = GGUFWriter()
                w.add("general.architecture", "nemochonk")
                w.add("general.pad", "a" * (3 << 19) + c + "a" * (3 << 19))
                return w.write(pathlib.Path(d) / name)
            a, b = pad("a.gguf", "x"), pad("b.gguf", "y")
            self.assertEqual(a.stat().st_size, b.stat().st_size)
            self.assertNotEqual(model_host._pack_sample(a), model_host._pack_sample(b))

    def test_two_starts_at_once(self):
        # F9: a start whose extraction fails leaves no temporary folder; one that finds the folder already put in
        # place by another start (between its check and its rename) uses that one, and deletes nothing of it
        from serve import model_host
        import strata_tokenizer as ST
        with tempfile.TemporaryDirectory() as d:
            pack = gguf(pathlib.Path(d) / "NemoChonk-tiny.gguf")
            var = pathlib.Path(d) / "var"
            real = ST.extract

            def broken(gguf_path, out_dir, chat_template=None):
                (pathlib.Path(out_dir) / "tokenizer").mkdir(parents=True)
                raise RuntimeError("extraction failed")
            ST.extract = broken
            try:
                with self.assertRaises(RuntimeError):
                    model_host.gguf_tokenizer_dir(pack, var)
            finally:
                ST.extract = real
            self.assertEqual([p.name for p in (var / "tokenizers").iterdir()] if (var / "tokenizers").exists() else [],
                             [], "the failed start's temporary folder is gone")
            other = {}

            def racing(gguf_path, out_dir, chat_template=None):
                cfg = real(gguf_path, out_dir, chat_template)
                final = pathlib.Path(out_dir).with_name(pathlib.Path(out_dir).name.split(".")[0])
                if not final.exists():   # (the other start finishes first)
                    real(gguf_path, str(final), chat_template)
                    other["stamp"] = (final / "tokenizer" / "vocab.json").stat().st_ino
                return cfg
            ST.extract = racing
            try:
                tdir = model_host.gguf_tokenizer_dir(pack, var)
            finally:
                ST.extract = real
            self.assertEqual((tdir / "vocab.json").stat().st_ino, other["stamp"], "the other start's folder kept")
            self.assertEqual(len(list((var / "tokenizers").iterdir())), 1, "no temporary folder left")


class ChatPath(unittest.TestCase):
    def test_bos_and_eos_render(self):
        # F3: the server renders a GGUF tokenizer's chat template with the pack's own bos_token / eos_token (the
        # real NemoChonk template opens with {{- bos_token -}} and closes assistant turns with {{ eos_token }}); a
        # rendered two-turn chat encodes to <s> first and </s> after the assistant's turn, as llama.cpp's does
        from serve import model_host
        from serve.frontend import ChatTemplate
        with tempfile.TemporaryDirectory() as d:
            pack = gguf(pathlib.Path(d) / "NemoChonk-tiny.gguf")
            tdir = model_host.gguf_tokenizer_dir(pack, pathlib.Path(d) / "var")
            tk = Tokenizer.from_dir(tdir)
            chat = ChatTemplate(tdir / "chat_template.jinja")
            msgs = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "123"},
                    {"role": "user", "content": "Hello"}]
            bare = chat.render(msgs, add_generation_prompt=True)
            self.assertFalse(bare.startswith("<s>"))   # (unset: empty, as before the fix)
            chat.set_special_tokens(tk)
            text = chat.render(msgs, add_generation_prompt=True)
            self.assertEqual(text, "<s>[INST]Hello[/INST]123</s>[INST]Hello[/INST]")
            ids = tk.encode(text, parse_special=True)
            self.assertEqual(ids[0], 1)
            self.assertEqual(ids[ids.index(tk.ids["123"]) + 1], 2)
            self.assertEqual(ids.count(1), 1)


if __name__ == "__main__":
    unittest.main()
