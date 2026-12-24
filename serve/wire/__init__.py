"""serve/wire - the generated engine<->server wire codecs (wire/schema.toml is the source).

GENERATED - do not edit by hand:  python3 tools/wire/gen.py   (--check verifies it against wire/schema.toml)

Nothing switches to the wire yet (PLAN-p5-handshake): the interim text
protocol stays in charge until P5's item 3 (EngineClient) wires these codecs in; the
two-stage startup handshake (D-006) lives in serve/wire/handshake.py.
"""
from .wire_gen import (MAX_FRAME, BY_KIND, BY_NAME, MESSAGES, Field, Message, PROTO,
                       SCHEMA_HASH, SCHEMA_NAME, WireError, decode, decode_frame, encode)

__all__ = ["MAX_FRAME", "BY_KIND", "BY_NAME", "MESSAGES", "Field", "Message",
           "PROTO", "SCHEMA_HASH", "SCHEMA_NAME", "WireError", "decode",
           "decode_frame", "encode"]
