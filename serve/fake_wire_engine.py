#!/usr/bin/env python3
"""serve/fake_wire_engine.py - a stand-in for a wire-3 engine (PLAN-p5-engine-client's unit tests):
speaks the framed protocol (serve/wire's generated codecs, wire 3 / D-006) on its stdin/stdout -
the hello first, then whatever the server sends.  CPU only: no GPU, no model, no card.  It is the
fake engine serve/test_engine_client.py drives EngineClient's frame mode over; the real engines
still speak the interim line protocol (serve/fake_multi_engine.py and the like), and nothing here
changes that.

The scenario is the environment's:
  FE_PROTO / FE_SCHEMA_HASH   the hello announces another proto / schema hash (the mismatch tests:
                              the server must refuse the load with ONE line carrying BOTH values)
  FE_TOKENS=<n>               a `gen`'s answer: n token frames then a done frame (default 3)
  FE_SLOTS=<n>                a `bgen`'s answer: n batch slots, each with its batch_token frames
                              (flags = the slot) and a bdone (default 1)
  FE_ERR=1                    the first `gen` answers an err frame instead of tokens
  FE_FATAL=1                  ... a fatal frame (the engine cannot go on)
  FE_DIE_AFTER_HELLO=1        the engine ends right after the handshake (the reconnect tests' death)
  FE_BAD_FRAME=1              writes a broken frame after the handshake (the WireError test)
  FE_BIDLE=1                  a `bidle` frame (a parked slot holds nothing) right after the handshake
  FE_PAUSE=1                  the paused/resumed lifecycle (P5 item 10, ARCH 1.2's BPAUSE/BRESUME/
                              BWAIT as wire-3 frames): a `paused`, a `bwait` and a `resumed` for
                              slot 0 right after the handshake

    serve/fake_wire_engine.py            (EngineClient spawns it; the env drives the scenario)
"""
from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import wire                                     # noqa: E402
from serve.wire import handshake as handshake_lib          # noqa: E402

_in = sys.stdin.buffer
_out = sys.stdout.buffer


def _read_exact(n: int) -> bytes:
    out = b""
    while len(out) < n:
        chunk = _in.read(n - len(out))
        if not chunk:
            raise EOFError("the pipe closed mid-frame")
        out += chunk
    return out


def read_frame() -> bytes:
    head = _read_exact(4)
    (length,) = struct.unpack("<I", head)
    return head + (_read_exact(length) if length else b"")


def write(data: bytes) -> None:
    _out.write(data)
    _out.flush()


def say(name: str, **fields) -> None:
    write(wire.encode(name, fields))


def main() -> int:
    # stage 1: the hello - the codec's own proto and hash unless the scenario says otherwise
    proto = int(os.environ.get("FE_PROTO", "") or wire.PROTO)
    schema_hash = os.environ.get("FE_SCHEMA_HASH", "") or wire.SCHEMA_HASH
    write(wire.encode("hello", {"proto": proto, "schema_hash": schema_hash,
                                "family": "fake", "version": "0.0.0-fake",
                                "build_stamp": "stamp", "caps": {}}))
    # stage 2: the server's hello_ack (a mismatched engine would refuse here; the fake goes on)
    try:
        name, _ = wire.decode_frame(read_frame())
    except (EOFError, wire.WireError):
        return 0
    if name != "hello_ack":
        return 0
    if os.environ.get("FE_DIE_AFTER_HELLO"):
        return 0
    if os.environ.get("FE_BAD_FRAME"):
        write(struct.pack("<I", wire.MAX_FRAME + 1))   # a length over the cap: WireError, no body read
        return 0
    if os.environ.get("FE_BIDLE"):
        say("bidle", slot=0)                    # a parked slot holds nothing
    if os.environ.get("FE_PAUSE"):
        # the lifecycle (P5 item 10): the slot's conversation pauses, its admission waits, it resumes
        say("paused", slot=0, cause="memory", bytes=4096)
        say("bwait", slot=0, reason="game")
        say("resumed", slot=0, paused_ms=250)

    tokens = int(os.environ.get("FE_TOKENS", "3"))
    slots = int(os.environ.get("FE_SLOTS", "1"))
    err = bool(os.environ.get("FE_ERR"))
    fatal = bool(os.environ.get("FE_FATAL"))
    refused = False
    while True:
        try:
            name, fields = wire.decode_frame(read_frame())
        except (EOFError, wire.WireError):
            return 0
        if name == "quit":
            return 0
        if name == "gen":
            if fatal:
                say("fatal", msg="the fake engine cannot go on")
                return 0
            if err and not refused:
                refused = True
                say("err", msg="the fake engine refused it")
                continue
            n = int(fields.get("max_new", tokens) or tokens)
            for i in range(n):
                say("token", req=0, tokens=[i + 1], flags=0)
            say("done", produced=n, prompt=len(fields.get("tokens", []) or []), prompt_ms=1.0,
                decode_ms=1.0, finish="stop", draft_accepted=0, draft_offered=0, resume=0,
                hits=0, lookups=0, ram_reads=0, file_reads=0, file_mb=0.0, read_tokens=0,
                offload=0, chain="")
        elif name == "bgen":
            slot = int(fields.get("slot", 0))
            if slot >= slots:
                say("badm", slot=slot, ok=False, reason="solo")
                continue
            n = int(fields.get("max_new", tokens) or tokens)
            for i in range(n):
                say("batch_token", req=0, tokens=[i + 1], flags=slot)
            say("bdone", slot=slot, produced=n, finish="stop", ms=1.0)
        elif name == "stop":
            say("done", produced=0, prompt=0, prompt_ms=0.0, decode_ms=0.0, finish="cancel",
                draft_accepted=0, draft_offered=0, resume=0, hits=0, lookups=0, ram_reads=0,
                file_reads=0, file_mb=0.0, read_tokens=0, offload=0, chain="")
        elif name == "bstop":
            say("bdone", slot=int(fields.get("slot", 0)), produced=0, finish="cancel", ms=0.0)
        # anything else: the fake stays quiet (the server's hello_ack and quit are handled above)


if __name__ == "__main__":
    sys.exit(main())