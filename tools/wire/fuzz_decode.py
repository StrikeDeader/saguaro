#!/usr/bin/env python3
"""tools/wire/fuzz_decode.py - the wire decoder's fuzz entry point (PLAN-p5-wire-schema item 1;
PLAN-p5-handshake extends it to the handshake library; ref/ARCH-saguaro.md "Wire 3"'s test list:
"a decoder fuzz target", D-006).  CPU only, stdlib only - no libFuzzer needed, no Hypothesis
needed, no card touched.

    python3 tools/wire/fuzz_decode.py                       (seed 1, 20000 iterations)
    python3 tools/wire/fuzz_decode.py --seed 7 --iterations 100000
    python3 tools/wire/fuzz_decode.py --seconds 60          (a bounded run: until the clock says so)

The bounded run (PLAN-p5-fuzz-replay item 1: "a short bounded run (e.g. 60 s) is a unit test; the
long run is a tool") is --seconds: the harness fuzzes until the deadline, whatever the pace; the
unit test serve/test_wire_fuzz.py drives it (the budget overridable with SAGUARO_WIRE_FUZZ_SECONDS),
and the long run is this tool with --iterations or a large --seconds.

The decoder (serve/wire/wire_gen.py, generated from wire/schema.toml) must fail LOUDLY or succeed -
never anything else (ARCH 1: "A bad length or kind fails loudly ... There is no resynchronisation").
Each iteration hands decode_frame one of:
  * a valid frame of a random schema message (the corpus), mutated: bytes flipped, cut, extended,
    spliced, or replaced by junk;
  * pure junk of a random length.
and asserts:
  * decode_frame either returns (name, dict) or raises WireError - any other exception is a bug;
  * a frame that decodes re-encodes to a frame that decodes to the same thing (idempotence: the
    decoder's answer is stable and encodable);
  * (PLAN-p5-handshake) a frame that decodes to hello or hello_ack ALSO goes through the handshake
    library's check entry (serve/wire/handshake.py: check_engine_hello / check_hello_ack), which
    must return or raise WireError (HandshakeError is one) - never a wrong answer, never anything
    else; a returned value that is not the frame's own decoded object fails the run.  The corpus
    carries the handshake library's own frames too, so the check's accept path is exercised beside
    its refusal path.
Exit 0 clean, 1 on the first violation (the offending input is printed under scratch/ too, for the
reproducer).  Deterministic per --seed.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import wire  # noqa: E402
from serve.wire import handshake  # noqa: E402
from tools.wire import record_replay  # noqa: E402

VALUE = {"i32": 5, "i64": -7, "u16": 65535, "u32": 4294967295, "f64": 1.5, "bool": True,
         "str": "fuzz \u00e9 \"\\", "tokens": [1, -2, 3], "ints": [4, 5],
         "kv": {"a": 1, "b": 2.5, "c": True, "d": "s"}}

# The handshake library's check entries (PLAN-p5-handshake), keyed by the message they accept:
# each must return or raise WireError (HandshakeError is one) - never anything else.
HANDSHAKE_CHECKS = {"hello": handshake.check_engine_hello,
                    "hello_ack": handshake.check_hello_ack}


def random_message(rng: random.Random, m) -> dict:
    obj = {}
    for f in m.fields:
        if f.optional and rng.random() < 0.4:
            continue
        obj[f.name] = VALUE[f.type]
    return obj


def mutate(rng: random.Random, data: bytes) -> bytes:
    b = bytearray(data)
    for _ in range(rng.randint(1, 4)):
        if not b:
            b += bytes(rng.randrange(256))
            continue
        what = rng.randrange(5)
        i = rng.randrange(len(b))
        if what == 0:                                   # flip bytes
            for _ in range(rng.randint(1, 3)):
                j = rng.randrange(len(b))
                b[j] ^= 1 << rng.randrange(8)
        elif what == 1:                                 # cut
            del b[i:]
        elif what == 2:                                 # extend with junk
            b += bytes(rng.randrange(256) for _ in range(rng.randint(1, 8)))
        elif what == 3:                                 # overwrite a run
            for j in range(i, min(len(b), i + rng.randint(1, 6))):
                b[j] = rng.randrange(256)
        else:                                           # splice another frame's bytes in
            b[i:i] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 5)))
    return bytes(b)


def check(rng: random.Random, it: int, data: bytes) -> bool:
    """One input: True when it decoded (and re-encoded to the same answer), False when it failed
    loudly.  Any other exception, or an answer that is not stable, ends the run."""
    try:
        name, obj = wire.decode_frame(data)
    except wire.WireError:
        return False                                    # loud failure: the answer
    except Exception as e:                              # noqa: BLE001 - that is the point
        raise SystemExit(f"iteration {it}: decode_frame raised {type(e).__name__}: {e}\n"
                         f"input: {data!r}")
    try:
        again = wire.encode(name, obj)
        name2, obj2 = wire.decode_frame(again)
    except wire.WireError as e:
        raise SystemExit(f"iteration {it}: a decoded {name} re-encodes to a frame that does not "
                         f"decode: {e}\ninput: {data!r}")
    if name2 != name or obj2 != obj:
        raise SystemExit(f"iteration {it}: {name} is not idempotent: {obj!r} -> {obj2!r}\n"
                         f"input: {data!r}")
    checker = HANDSHAKE_CHECKS.get(name)
    if checker is not None:
        # PLAN-p5-handshake: the handshake library's check entries share the wire's contract -
        # return, or raise WireError (HandshakeError is one); never a wrong answer, never anything
        # else.  A mismatched proto/schema_hash refuses loudly; a matching one returns.  The return
        # is pinned against the frame's own decoded object (NITS-141 p5-handshake N2: "returned or
        # raised" alone would pass a checker answering with a wrong dict - the library returns the
        # decoded object unchanged today, and this pins that pass-through).
        try:
            got = checker(data)
        except wire.WireError:
            pass                                        # a loud refusal: the answer
        except Exception as e:                          # noqa: BLE001 - that is the point
            raise SystemExit(f"iteration {it}: the {name} handshake check raised "
                             f"{type(e).__name__}: {e}\ninput: {data!r}")
        else:
            if got != obj:
                raise SystemExit(f"iteration {it}: the {name} handshake check returned {got!r}, "
                                 f"not the frame's own decoded object {obj!r}\ninput: {data!r}")
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--iterations", type=int, default=None,
                    help="stop after this many iterations (the default bound: 20000, unless --seconds is given)")
    ap.add_argument("--seconds", type=float, default=None,
                    help="bounded run: fuzz until this many seconds have passed, whatever the pace "
                         "(the plan's short bounded run; --iterations then caps it as well, if given)")
    a = ap.parse_args(argv)
    deadline = time.monotonic() + a.seconds if a.seconds is not None else None
    if a.iterations is None and deadline is None:
        a.iterations = 20000
    rng = random.Random(a.seed)
    corpus = [(m.name, wire.encode(m.name, random_message(rng, m))) for m in wire.MESSAGES]
    # The handshake library's own frames (the real proto + schema hash): the check's accept path
    # must be exercised beside its refusal path, not just frames a mutation has mangled.
    corpus.append(("hello", handshake.engine_hello("qfn", "1.4.2-rc1", "fuzz", {"images": True})))
    corpus.append(("hello_ack", handshake.hello_ack({"max_context": 32768})))
    # The recorded real exchange (PLAN-p5-fuzz-replay item 2's fixture, wire/fixtures/
    # replay-exchange.frames): the handshake's two stages, a TOKEN frame and an error frame - the
    # corpus is seeded from the real frames the replay tests pin, not only from schema samples a
    # mutation has to mangle.  exchange_frames() is the fixture's own source (the sync test in
    # serve/test_wire_replay.py holds the two together), so the corpus never drifts from it.
    for (name, frame) in record_replay.exchange_frames():
        corpus.append((name, frame))
    decoded = 0
    it = 0
    while a.iterations is None or it < a.iterations:
        if deadline is not None and time.monotonic() >= deadline:
            break
        if rng.random() < 0.25:                         # pure junk
            data = bytes(rng.randrange(256) for _ in range(rng.randint(0, 40)))
        else:
            name, frame = rng.choice(corpus)
            data = mutate(rng, frame) if rng.random() < 0.9 else frame
        try:
            if check(rng, it, data):
                decoded += 1
        except SystemExit:
            (ROOT / "scratch").mkdir(exist_ok=True)
            (ROOT / "scratch" / f"fuzz_decode_seed{a.seed}_iter{it}.bin").write_bytes(data)
            raise
        it += 1
    bound = f"bounded run: {a.seconds:g} s" if deadline is not None else f"{a.iterations} iterations"
    print(f"fuzz_decode: {it} iterations clean ({bound}; seed {a.seed}, {decoded} inputs decoded; "
          f"the rest failed loudly, as the wire demands)")
    return 0


if __name__ == "__main__":
    sys.exit(main())