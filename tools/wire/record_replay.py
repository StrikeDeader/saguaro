#!/usr/bin/env python3
"""tools/wire/record_replay.py - the replay fixture's recorder (PLAN-p5-fuzz-replay item 2;
ref/SPEC-saguaro.md round 1 Q6: "Wire replay both sides; decoder fuzz").

    python3 tools/wire/record_replay.py           # (re-)records wire/fixtures/replay-exchange.frames
    python3 tools/wire/record_replay.py --check   # the committed fixture vs what the codec records now

A short real exchange, recorded ONCE from the real libraries and kept in-tree, small: the two-stage
handshake (hello + hello_ack, D-006), one TOKEN frame, one session-error frame (serr).  The
replay tests - serve/test_wire_replay.py (through the generated Python codec and the server's
session logic, serve/wire/handshake.py) and runtime/wire/tests/wire_replay_test.cpp (through the
C++ codec and handshake library, driven by tools/test_wire_cpp_replay.py) - replay the same bytes
and pin byte-identical re-encode plus the same state transitions; tools/wire/fuzz_decode.py seeds
its corpus from the same frames.

The hello frames carry the codec's own PROTO and SCHEMA_HASH (engine_hello()/hello_ack() announce
what the codec was generated from), so a schema change moves the fixture: --check fails loudly and
the fix is a re-record - the fixture is a golden, and re-recording is the deliberate update.
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import wire  # noqa: E402
from serve.wire import handshake  # noqa: E402

FIXTURE = ROOT / "wire" / "fixtures" / "replay-exchange.frames"

# The recorded exchange's values - pinned here, the single source the replay tests read.  The
# handshake's family/version/build_stamp/caps/settings are the house values serve/test_wire_handshake.py
# drives; the token's req is the codec test's; the serr is a session error an engine really sends.
FAMILY = "qfn"
VERSION = "1.4.2-rc1"
BUILD_STAMP = "stamp-42"
CAPS = {"images": True, "layer_pause": True, "kv_host_tier": False, "drafters": 2}
SETTINGS = {"max_context": 32768, "memory_mode": "shared", "turbo": False, "sample_temp": 0.7}
TOKEN_REQ = 305419896
TOKENS = [10653, 450, 923]
SERR_KIND = "io"
SERR_PUBLISHED = True
SERR_MSG = "the slot file is gone"


def exchange_frames() -> list:
    """The recorded exchange: [(message name, frame bytes)], in wire order - stage 1, stage 2, a
    TOKEN frame, an error frame."""
    return [
        ("hello", handshake.engine_hello(FAMILY, VERSION, BUILD_STAMP, CAPS)),
        ("hello_ack", handshake.hello_ack(SETTINGS)),
        ("token", wire.encode("token", {"req": TOKEN_REQ, "tokens": TOKENS, "flags": 0})),
        ("serr", wire.encode("serr", {"kind": SERR_KIND, "published": SERR_PUBLISHED,
                                      "msg": SERR_MSG})),
    ]


def recorded() -> bytes:
    """The fixture's bytes as the codec records them now: the frames concatenated (the wire's own
    u32 length framing makes the split unambiguous)."""
    return b"".join(frame for _, frame in exchange_frames())


def split_frames(data: bytes) -> list:
    """The fixture's bytes back into frames, each its whole bytes with the length field first."""
    out = []
    off = 0
    while off < len(data):
        if off + 4 > len(data):
            raise ValueError("the fixture ends inside a length prefix")
        (length,) = struct.unpack_from("<I", data, off)
        if off + 4 + length > len(data):
            raise ValueError("the fixture ends inside a frame")
        out.append(data[off:off + 4 + length])
        off += 4 + length
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true",
                    help="compare the committed fixture against what the codec records now; do not write")
    a = ap.parse_args(argv)
    names = ", ".join(name for name, _ in exchange_frames())
    now = recorded()
    if a.check:
        have = FIXTURE.read_bytes() if FIXTURE.exists() else None
        if have == now:
            print(f"record_replay: {FIXTURE.relative_to(ROOT)} is in sync "
                  f"({len(now)} bytes, {len(exchange_frames())} frames: {names})")
            return 0
        print(f"record_replay: OUT OF SYNC - the committed fixture is "
              f"{'absent' if have is None else str(len(have)) + ' bytes'} and the codec records "
              f"{len(now)} bytes; the schema moved under the fixture - re-record with: "
              f"python3 tools/wire/record_replay.py", file=sys.stderr)
        return 1
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_bytes(now)
    print(f"record_replay: wrote {FIXTURE.relative_to(ROOT)} ({len(now)} bytes, "
          f"{len(exchange_frames())} frames: {names})")
    return 0


if __name__ == "__main__":
    sys.exit(main())