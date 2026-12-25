"""serve/test_turn3_reasoning_prefix.py - PLAN-turn3-reasoning-prefix step 1: the rendered-prompt reproduction.

A conversation's 3rd turn re-reads from 0 (Mac 12-13, rc9; same in 1.3.6, not a regression).  The server renders
turn 1's reasoning into turn 2's prompt (the splice puts the engine's own tokens back: t2 = t1's prompt + its
generated reasoning+answer + follow-up), but not into turn 3's: the chat template keeps reasoning only on and
after the last user turn (tools/qwen4/chat_template.jinja, preserve_thinking; an agent client carries the replies
back with the reasoning left out anyway), so t3's prompt diverges from the conversation the engine saved right
where t1's reply opens - the end of t1's prompt, plus the generation prompt's opening - which is below the t2
turn checkpoint the turn save keeps (deepest_checkpoint_only), and the GDN state cannot be rewound, only
restored.  Only the system-prompt checkpoint matches: the full re-read.

The fix (step 2) is engine-side: with both grid knobs off, slot_grid_settle keeps the previous turn's
end-of-prompt restore point beside the new checkpoints (slot_grid.hpp's slot_grid_settle_off, pinned in
engines/qfn/src/program/slot_grid_test.cpp) - the t1 turn checkpoint below IS still a prefix of t3's prompt, so
the read resumes at its end instead of from 0.  Same tokens out: what the model sees is unchanged.

This test pins the mechanism the fix relies on, through the real Service.prepare() and the real Qwen4
template/encoder: which turns keep reasoning_content, where the saved conversation's tokens and the turn
checkpoints sit, and that the t1 checkpoint survives the re-render while the t2 one does not.  CPU only, no GPU:
the byte tokenizer and a stub engine with a TurnReuse, as in test_qfn_turn_reuse.py.
"""
from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate, openai_to_messages  # noqa: E402
from serve.qfn_engine import TurnReuse  # noqa: E402
from serve.server import ByteTokenizer, Service  # noqa: E402

TEMPLATE = ROOT / "tools" / "qwen4" / "chat_template.jinja"

SYS = "You are a coding agent. Answer with the tools you have."
U1 = "list the files in this folder"
R1 = "Let me think about which files are here and what each one is for."
A1 = "app.py\nREADME.md"
U2 = "thanks"
R2 = "You are welcome."
A2 = "Anything else?"
U3 = "no thanks"


class Q4Tok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>", "<tool_call>", "</tool_call>"]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"eos": 256 + 1}

    def token_bytes(self, i):
        return self.SPECIALS[i - 256].encode() if i >= 256 else bytes([i])


class StubEngine:
    def __init__(self):
        self.turn_reuse = TurnReuse()
        self.max_context = 262144


def last_im_start(ids, tok):
    """The engine's turn cut: the position of the LAST <|im_start|> - the generation prompt's (admit_turn_cut,
    batch_read.hpp: the prompt's last turn token; the turn checkpoint sits before it - at the end of the turn's
    prompt, before the reply/reasoning opens)."""
    im_start = tok.special_tokens["<|im_start|>"]
    for i in range(len(ids) - 1, -1, -1):
        if ids[i] == im_start:
            return i
    return -1


class Turn3ReasoningPrefix(unittest.TestCase):
    def setUp(self):
        self.tok = Q4Tok()
        self.svc = Service(StubEngine(), self.tok, ChatTemplate(TEMPLATE))
        self.svc.engine_kind = "qfn"
        self.turns = self.svc.engine.turn_reuse

    def _prepare(self, messages):
        """One request through the real prepare(): -> the ids the engine sees, and its splice line if any."""
        msgs, tools, kw = openai_to_messages({"messages": messages, "max_tokens": 32000})
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            ids, thinking, max_new = self.svc.prepare(msgs, tools, kw, 32000)
        return ids, said.getvalue()

    def _remember(self, ids, reply, messages):
        """remember() as the driver does at BDONE: the prompt as sent, the reply's tokens, the gen tail."""
        msgs, tools, kw = openai_to_messages({"messages": messages, "max_tokens": 32000})
        tail = len(ids) - len(self.svc.render_ids(msgs, tools, {**kw, "add_generation_prompt": False}, ""))
        gen = self.tok.encode(reply, parse_special=True) + [self.tok.special_tokens["<|im_end|>"]]
        self.turns.remember(ids, gen, tail, msgs)
        return gen

    def test_the_three_turns(self):
        # ---- turn 1: the client's own question; the engine answers R1 + A1.
        m1 = [{"role": "system", "content": SYS}, {"role": "user", "content": U1}]
        ids1, _ = self._prepare(m1)
        gen1 = self._remember(ids1, f"{R1}</think>{A1}", m1)
        ck1 = ids1[:last_im_start(ids1, self.tok)]          # the t1 turn checkpoint: end of t1's prompt

        # ---- turn 2: the client carries the reply back, the reasoning left out (opencode's shape).
        m2 = m1 + [{"role": "assistant", "content": A1}, {"role": "user", "content": U2}]
        ids2, said2 = self._prepare(m2)
        self.assertEqual(self.turns.figures()["hits"], 1, "t2's splice must hit")   # t1's reasoning goes back in
        self.assertIn("the engine wrote", said2)
        self.assertEqual(ids2[:len(ids1) + len(gen1)], ids1 + gen1)   # t2 = t1's prompt + its reasoning+answer + ...
        gen2 = self._remember(ids2, f"{R2}</think>{A2}", m2)
        ck2 = ids2[:last_im_start(ids2, self.tok)]          # the t2 turn checkpoint: end of t2's prompt

        # ---- turn 3: the client carries BOTH replies back, both without reasoning.
        m3 = m2 + [{"role": "assistant", "content": A2}, {"role": "user", "content": U3}]
        ids3, _ = self._prepare(m3)
        self.assertEqual(self.turns.figures()["hits"], 1, "t3 must not splice (t2's hit is the only one)")
        self.assertEqual(sum(self.turns.figures()["missed"].values()), 1, "t3's splice falls back exactly once")
        # the fallback: the engine's own t2 tokens are NOT in t3's prompt (the splice would have put them there)
        self.assertNotEqual(ids3[:len(ids2)], ids2)

        # the saved conversation (what the engine holds after t2) vs t3's prompt: the divergence.
        saved = ids2 + gen2
        common = 0
        while common < min(len(saved), len(ids3)) and saved[common] == ids3[common]:
            common += 1
        # it sits where t1's reply opens - at the end of t1's prompt plus the generation prompt's opening (the
        # template's <think> the reply continues in), and nowhere near the end of t2's prompt.
        self.assertGreater(common, len(ck1), "the divergence is past the end of t1's prompt")
        self.assertLess(common, len(ck2), "and far below the t2 checkpoint the turn save keeps")

        # the checkpoints against t3's prompt: the t1 one (end of t1's prompt) still matches; the t2 one
        # (end of t2's prompt, t1's reasoning inside it) does not - it sits below the divergence.
        self.assertEqual(ids3[:len(ck1)], ck1, "the t1 turn checkpoint is still a prefix of t3's prompt")
        self.assertNotEqual(ids3[:len(ck2)], ck2, "the t2 turn checkpoint is not")

        # before the fix, the slot holds only the t2 checkpoint (both grid knobs off dropped the t1 one at t2's
        # admission): nothing of it is a prefix of t3's prompt -> the read starts at 0, the full re-read.
        slot_before = [ck2]
        self.assertFalse(any(ids3[:len(c)] == c for c in slot_before),
                         "before: no checkpoint the slot holds is a prefix of t3's prompt - the full re-read")
        # after the fix (slot_grid_settle_off) the t1 checkpoint is kept beside the t2 one: the read resumes at
        # the end of the t1 checkpoint instead.
        slot_after = [ck1, ck2]
        held = [c for c in slot_after if ids3[:len(c)] == c]
        self.assertEqual([len(c) for c in held], [len(ck1)], "after: the deepest held prefix ends at t1's prompt")

        print(f"\nrepro: t3 prompt {len(ids3)} tokens; common prefix with the saved conversation: {common} "
              f"(t1 checkpoint end: {len(ck1)}, t2 checkpoint end: {len(ck2)})")
        print(f"repro: t3 splice missed: {dict(self.turns.figures()['missed'])}")

    def test_a_reply_cut_at_max_tokens_keeps_its_turn_end(self):
        # the client sends the cut reply back word for word: the prompt is the template's own, its <|im_end|> included,
        # so the turn after it still starts with what the engine holds
        m = [{"role": "system", "content": SYS}, {"role": "user", "content": U1}]
        held = None
        for reply, ask in ((A1, U2), (A2, U3), (A1, U2)):
            ids, said = self._prepare(m)
            self.assertEqual(said, "", "nothing to put back: the client's spelling is the engine's")
            msgs, tools, kw = openai_to_messages({"messages": m, "max_tokens": 32000})
            self.assertEqual(ids, self.svc.render_ids(msgs, tools, kw, ""))
            if held is not None:
                self.assertEqual(ids[:len(held)], held, "the slot's state is continued, not read again")
            gen = self.tok.encode("</think>" + reply, parse_special=True)      # (cut: no <|im_end|>)
            ids = ids + gen[:1]                                                # (the closed think block is the prompt's)
            gen = gen[1:]
            self.turns.remember(ids, gen, 0, msgs)
            held = ids + gen[:-1]
            m = m + [{"role": "assistant", "content": reply}, {"role": "user", "content": ask}]


if __name__ == "__main__":
    unittest.main()