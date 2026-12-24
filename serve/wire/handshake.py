"""serve/wire/handshake.py - the two-stage engine<->server startup handshake (PLAN-p5-handshake;
ref/ARCH-saguaro.md section 1's "Handshake", ref/DECISIONS.md D-006, built on
docs/design/arch14/D-handshake.md).

Stage 1 - the engine announces itself: engine_hello() builds the `hello` frame (kind 3) carrying
the wire proto and schema hash the codec was generated from, the family, the version, the build
stamp and the engine's capabilities.
Stage 2 - the server answers: hello_ack() builds the `hello_ack` frame (kind 4) carrying the
server's proto and schema hash (so the engine can refuse a mismatch too) and the settings it
resolved for this engine.

check_engine_hello() is the server's half of stage 1, check_hello_ack() the engine's half of stage
2.  Either side refuses a proto or schema_hash mismatch with ONE clear line carrying BOTH values
(ERR-12: the load stops, the log names the numbers) - HandshakeError, a WireError, so a refused
handshake fails as loudly as a bad frame: the protocol fd pair is rebuilt, never resynchronised
(ARCH 1, "Protocol fd").

Nothing in the live engine calls this yet (P5 item 3 wires the wire in);
serve/test_wire_handshake.py drives both stages over a real pipe pair, and
tools/wire/fuzz_decode.py drives the check entries.
"""
from __future__ import annotations

from .wire_gen import PROTO, SCHEMA_HASH, WireError, decode_frame, encode

__all__ = ["HandshakeError", "engine_hello", "hello_ack",
           "check_engine_hello", "check_hello_ack"]


class HandshakeError(WireError):
    """A refused handshake: a bad or foreign first frame, or a proto/schema_hash mismatch.  The
    message is one line; a mismatch's line carries both values (ERR-12)."""


def engine_hello(family: str, version: str, build_stamp: str,
                 caps: dict | None = None) -> bytes:
    """Stage 1's frame - what the engine writes to the protocol pipe first.  The announcement is
    the codec's own proto and schema hash: an engine only ever announces its own wire."""
    return encode("hello", {
        "proto": PROTO,
        "schema_hash": SCHEMA_HASH,
        "family": family,
        "version": version,
        "build_stamp": build_stamp,
        "caps": dict(caps or {}),
    })


def hello_ack(settings: dict) -> bytes:
    """Stage 2's frame - what the server writes back once it has accepted stage 1: its own proto
    and schema hash (so the engine refuses a mismatch too) and the settings it resolved."""
    return encode("hello_ack", {
        "proto": PROTO,
        "schema_hash": SCHEMA_HASH,
        "settings": dict(settings),
    })


def check_engine_hello(frame: bytes) -> dict:
    """The server's stage 1: the first frame it reads must be the engine's hello.  Returns the
    frame's fields (family, version, build_stamp, caps); raises HandshakeError - one line - on a
    proto or schema_hash mismatch (both values in the line, ERR-12), or on any frame that is not a
    decodable hello."""
    obj = _decode_wanting(frame, "hello")
    if obj["proto"] != PROTO:
        raise HandshakeError(f"handshake refused: proto mismatch "
                             f"(engine {obj['proto']}, server {PROTO})")
    if obj["schema_hash"] != SCHEMA_HASH:
        raise HandshakeError(f"handshake refused: schema_hash mismatch "
                             f"(engine {obj['schema_hash']}, server {SCHEMA_HASH})")
    return obj


def check_hello_ack(frame: bytes) -> dict:
    """The engine's stage 2: the frame it reads after its hello must be the server's hello_ack.
    Returns its fields (settings); the same refusal rule, one line with both values (ERR-12)."""
    obj = _decode_wanting(frame, "hello_ack")
    if obj["proto"] != PROTO:
        raise HandshakeError(f"handshake refused: proto mismatch "
                             f"(engine {PROTO}, server {obj['proto']})")
    if obj["schema_hash"] != SCHEMA_HASH:
        raise HandshakeError(f"handshake refused: schema_hash mismatch "
                             f"(engine {SCHEMA_HASH}, server {obj['schema_hash']})")
    return obj


def _decode_wanting(frame: bytes, want: str) -> dict:
    """decode_frame with the handshake's one rule on top: the frame must be `want`'s, or the
    refusal says what arrived instead - one line, never another exception type."""
    try:
        name, obj = decode_frame(frame)
    except WireError as e:
        raise HandshakeError(f"handshake refused: the first frame is not decodable: {e}") from e
    if name != want:
        raise HandshakeError(f"handshake refused: the first frame is {name!r} (kind {frame[4]}), "
                             f"not {want!r}")
    return obj