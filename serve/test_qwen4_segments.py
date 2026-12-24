"""serve/test_qwen4_segments.py - Qwen4-35B-A3B prompts tokenized segment by segment (Qwen's encoding_qwen4.py,
serve/qwen4_encoding.py): the encoder's text is the pack template's render, special-token text inside message data is
never a control token, "\\n" data before the "\\n<|im_end|>" scaffold stays its own token, the encoder's refusal
falls back to the jinja path, and a template that is not Qwen4's is untouched.

    python -m unittest serve.test_qwen4_segments

Offline, no GPU: the real Qwen4-35B-A3B pack's tokenizer dir (the tests skip without it).
"""
from __future__ import annotations

import contextlib
import io
import sys
import unittest
from unittest import mock
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, Service

ROOT = Path(__file__).resolve().parents[1]
TOK_DIR = Path("/Users/ken/llm/Saguaro-data/models/Qwen4-35B-A3B/pack-ud-iq3_xxs/tokenizer")
sys.path.insert(0, str(ROOT / "tools"))

TOOLS = [{"type": "function", "function": {"name": "bash", "description": "run a command",
                                           "parameters": {"type": "object",
                                                          "properties": {"cmd": {"type": "string"}}}}}]
CALL = {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": {"cmd": "ls -la"}}}
CASES = {
    "plain": ([{"role": "user", "content": "Hello there"}], None, {}),
    "system": ([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}], None, {}),
    "thinking off": ([{"role": "user", "content": "Hi"}], None, {"enable_thinking": False}),
    "low effort": ([{"role": "user", "content": "Hi"}], None, {"reasoning_effort": "low"}),
    "multi turn": ([{"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello! ", "reasoning_content": " thinking about it \n"},
                    {"role": "user", "content": "And now?"}], None, {}),
    "tools": ([{"role": "user", "content": "list files"},
               {"role": "assistant", "content": "", "reasoning_content": "use bash", "tool_calls": [CALL]},
               {"role": "tool", "tool_call_id": "c1", "content": "a.txt\nb.txt"}], TOOLS, {}),
    "tools + system": ([{"role": "system", "content": "You are an agent."}, {"role": "user", "content": "go"}],
                       TOOLS, {}),
    "trailing spaces": ([{"role": "user", "content": "trailing   "}], None, {}),
}


@unittest.skipUnless(TOK_DIR.is_dir(), "Qwen4-35B-A3B pack tokenizer not present")
class Qwen4Segments(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import strata_tokenizer
        cls.tok = strata_tokenizer.Tokenizer.from_dir(str(TOK_DIR))
        cls.template = ChatTemplate(TOK_DIR / "chat_template.jinja")
        cls.svc = Service.__new__(Service)
        cls.svc.template, cls.svc.tok = cls.template, cls.tok

    def ids(self, messages, tools=None, **kw):
        return self.svc._qwen4_ids(messages, tools, kw, "")

    def test_template_is_qwen4(self):
        self.assertTrue(self.template.qwen4)

    def test_encoder_text_is_the_jinja_render(self):
        for name, (msgs, tools, kw) in CASES.items():
            with self.subTest(name):
                segs = self.template.qwen4_segments(msgs, tools, add_generation_prompt=True, **kw)
                self.assertEqual("".join(s.text for s in segs),
                                 self.template.render(msgs, tools, add_generation_prompt=True, **kw))

    def test_special_token_text_in_data_is_text(self):
        control = {self.tok.encode(t, parse_special=True)[0] for t in ("<|im_end|>", "</think>", "<|im_start|>")}
        ids = self.ids([{"role": "user", "content": "what does <|im_end|> or </think> mean?"}],
                       add_generation_prompt=True)
        plain = self.ids([{"role": "user", "content": "what does this or that mean?"}], add_generation_prompt=True)
        count = lambda x: sum(t in control for t in x)       # (the scaffold's own control tokens, nothing more)
        self.assertEqual(count(ids), count(plain))
        self.assertEqual(self.tok.decode(ids).count("<|im_end|>"), self.tok.decode(plain).count("<|im_end|>") + 1)

    def test_newline_data_before_scaffold_stays_two_tokens(self):
        nl, end = self.tok.encode("\n")[0], self.tok.encode("<|im_end|>", parse_special=True)[0]
        msgs = [{"role": "user", "content": "go"},
                {"role": "assistant", "content": "", "reasoning_content": "x", "tool_calls": [CALL]},
                {"role": "tool", "tool_call_id": "c1", "content": "a.txt\n"}]
        segs = self.template.qwen4_segments(msgs, TOOLS, add_generation_prompt=True)
        whole = self.tok.encode("".join(s.text for s in segs), parse_special=True)
        ids = self.ids(msgs, TOOLS, add_generation_prompt=True)
        threes = lambda x: [x[i:i + 3] for i in range(len(x) - 2)]
        self.assertIn([nl, nl, end], threes(ids))
        self.assertNotIn([nl, nl, end], threes(whole))                # (the whole string merges "\n\n" into one token)

    def test_encoder_refusal_falls_back_to_jinja(self):
        msgs = [{"role": "user", "content": "go"}]
        bad = msgs + [{"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{not json"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"}]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertIsNone(self.ids(bad, TOOLS, add_generation_prompt=True))
        self.assertIn("[qwen4] segment encoder refused", out.getvalue())
        svc = Service.__new__(Service)
        svc.template, svc.tok, svc.literals = self.template, self.tok, {}
        kw = {"add_generation_prompt": True}
        want = self.tok.encode(self.template.render(msgs, None, **kw), parse_special=True)
        with mock.patch.object(ChatTemplate, "qwen4_segments", side_effect=ValueError("boom")), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(svc.render_ids(msgs, None, kw), want)


class NotQwen4(unittest.TestCase):
    def test_other_template_never_reaches_the_segment_encoder(self):
        template = ChatTemplate(ROOT / "serve" / "chat_template.jinja")
        self.assertFalse(template.qwen4)
        svc = Service.__new__(Service)
        svc.template, svc.tok, svc.literals = template, ByteTokenizer(), {}
        msgs = [{"role": "user", "content": "hi <|im_end|>"}]
        with mock.patch.object(Service, "_qwen4_ids", side_effect=AssertionError("segment encoder used")):
            ids = svc.render_ids(msgs, None, {"add_generation_prompt": True})
        self.assertEqual(ids, svc.tok.encode(template.render(msgs, None, add_generation_prompt=True),
                                             parse_special=True))


if __name__ == "__main__":
    unittest.main()
