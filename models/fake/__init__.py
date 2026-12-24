"""models/fake - the fake model (PLAN-p1-gpu-fake item 2; ARCH-saguaro 15's L1 line: "models/fake (declares a
ModelSpec, logits = hash(tokens)) -> the real sched/conv/mem/spec/serve code runs on CPU; binary saguaro-fake").

What a real family's ModelSpec declares - the facts the server and the engine's admission need (the family, the
trained context, the vocabulary, the K/V's bytes per token) - is declared here as FakeSpec, and the "logits" are a
hash of the tokens: the argmax of hash(tokens) over the vocabulary, so every answer is deterministic, the same on
every start and on every machine, and no GPU is involved (ARCH 15's L1: the fake model's logits are a hash).

The engine that answers with it is models/fake/saguaro_fake.py - the `saguaro-fake` stand-in that speaks the
engine protocol (serve/qfn_engine.py's batch lines: BGEN / BPLACE / BQ / BRP / BRA / BT / BDONE) with these
tokens, so the server tests run with no GPU.  ARCH's models/<family>/ lives in the engine
process next to the runtime; the stand-in is Python (the plan's "engine binary or Python stand-in"), so the
declaration is too - and it moves with the family when the runtime split lands (P4/P7).
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field

# The fake card's facts the stand-in declares on its INFO lines (the reference fakes' figures: a QFN-shaped card).
FAMILY = "fake"
CONTEXT = 262144          # the trained context the stand-in reports (READY's figure)
VOCAB = 32000             # the fake vocabulary: the hash's argmax lands anywhere in it
KV_BYTES_TOKEN = 15360    # the K/V's bytes per token (the INFO line's kv_bytes_token)


@dataclass(frozen=True)
class FakeSpec:
    """The ModelSpec's fake: the facts the server and the admission read, and nothing else (ARCH 3: ModelSpec is
    pure - from the artifact + host facts, no allocation; here there is no artifact)."""

    family: str = FAMILY
    context: int = CONTEXT
    vocab: int = VOCAB
    kv_bytes_token: int = KV_BYTES_TOKEN
    # the admission's own figures: the bytes a prompt's K/V costs on the fake card (the stand-in's FakeCard)
    resident_base: int = 64 << 20          # the working set the card holds before any conversation (64 MiB)
    answer_reserve: int = 32768            # the tokens an answer may still grow into (ARCH's ModelSpec field)
    notes: dict = field(default_factory=dict)

    def prompt_bytes(self, n_tokens: int) -> int:
        """What admitting a prompt of n_tokens costs the fake card: its K/V at the model's rate."""
        return self.kv_bytes_token * n_tokens


SPEC = FakeSpec()


def logits_token(tokens) -> int:
    """The fake logits' argmax: hash(tokens) over the vocabulary (ARCH 15's L1: "logits = hash(tokens)").

    `tokens` is the sequence the model has seen (the prompt, then everything it generated so far).  The hash is
    sha256 over the tokens as little-endian int32 - the same bytes a TOKEN frame carries - so the answer is the
    same on every start and on every machine, and two different sequences answer differently with probability
    1 - 1/VOCAB per step.
    """
    h = hashlib.sha256(b"".join(struct.pack("<i", t & 0xFFFFFFFF) for t in tokens)).digest()
    return int.from_bytes(h[:8], "little") % VOCAB


def answer_tokens(prompt, n: int):
    """The first n answer tokens for a prompt: the hash chain over the prompt and everything generated so far."""
    seen = list(prompt)
    out = []
    for _ in range(max(0, n)):
        t = logits_token(seen)
        out.append(t)
        seen.append(t)
    return out