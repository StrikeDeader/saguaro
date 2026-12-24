"""wire codecs (PLAN-p5-wire-schema, ref/ARCH-saguaro.md "Wire 3", D-006): the Python half of the
round-trip tests - every message of wire/schema.toml through serve.wire's generated codec, the frame
layouts byte for byte, and the decoder's loud failures.  The C++ half is tools/test_wire_cpp_codec.py
(it compiles runtime/wire/tests/wire_gen_test.cpp with the host compiler - CPU only).

The properties pinned below, CPU only against the generated codec (no engine, no pipe, no card):
  * every schema message round-trips: encode -> decode_frame -> encode is byte-identical, and the
    decoded fields equal the encoded ones (optionals absent stay out of the dict);
  * the TOKEN frame's layout is the schema's: u32 length | u8 kind | u32 req | u16 n | u16 flags |
    n x i32, little-endian, length = 9 + 4n;
  * a JSON frame's header is NUL-terminated UTF-8 JSON whose "bin" is the payload's byte count;
  * a bad frame fails loudly - WireError, never a wrong answer and never any other exception:
    truncated, unknown kind, missing required field, wrong type, bin mismatch, token length mismatch,
    length over the cap;
  * tools/wire/gen.py --check passes (the generated files are what wire/schema.toml gives), and the
    generator rejects a schema that breaks its rules (duplicate kind, bad token-frame shape).

    python -m unittest serve.test_wire_codec -v
"""
import struct
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tools.wire.gen as gen  # noqa: E402
from serve import wire  # noqa: E402

SAMPLE = {"i32": 5, "i64": -(2 ** 40), "u16": 65535, "u32": 2 ** 32 - 1, "f64": 1.25,
          "bool": True, "str": "héllo \"wörld\"\n", "tokens": [0, 1, -2, 2 ** 31 - 1],
          "ints": [-(2 ** 40), 0, 2 ** 40], "kv": {"n": -7, "f": 0.5, "b": False, "s": "txt"}}


def sample_message(m, with_optionals=True):
    obj = {}
    for f in m.fields:
        if not with_optionals and f.optional:
            continue
        obj[f.name] = SAMPLE[f.type]
    return obj


class RoundTrip(unittest.TestCase):
    def test_every_message_round_trips(self):
        for m in wire.MESSAGES:
            for optionals in (True, False):
                obj = sample_message(m, optionals)
                with self.subTest(message=m.name, optionals=optionals):
                    frame = wire.encode(m.name, obj)
                    name, got = wire.decode_frame(frame)
                    self.assertEqual(name, m.name)
                    self.assertEqual(wire.encode(name, got), frame)
                    for f in m.fields:
                        if f.name in obj:
                            self.assertEqual(got[f.name], obj[f.name], f"{m.name}.{f.name}")
                        else:
                            self.assertNotIn(f.name, got)

    def test_kinds_are_unique_and_names_resolve(self):
        kinds = [m.kind for m in wire.MESSAGES]
        self.assertEqual(len(kinds), len(set(kinds)))
        for m in wire.MESSAGES:
            self.assertIs(wire.BY_KIND[m.kind], m)
            self.assertIs(wire.BY_NAME[m.name], m)

    def test_handshake_values(self):
        self.assertEqual(wire.PROTO, 3)
        self.assertTrue(wire.SCHEMA_HASH.startswith("sha256:"))
        self.assertEqual(wire.SCHEMA_NAME, "saguaro-wire")


class TokenFrameLayout(unittest.TestCase):
    def test_layout(self):
        frame = wire.encode("token", {"req": 305419896, "tokens": [1, -2], "flags": 40961})
        length, kind, req, n, flags = struct.unpack_from("<IBIHH", frame, 0)
        self.assertEqual(length, 9 + 4 * 2)
        self.assertEqual(length, len(frame) - 4)          # length counts the bytes after it
        self.assertEqual(kind, 1)
        self.assertEqual(req, 305419896)
        self.assertEqual(n, 2)
        self.assertEqual(flags, 40961)
        self.assertEqual(struct.unpack_from("<2i", frame, 13), (1, -2))

    def test_batch_token_carries_its_slot_in_flags(self):
        frame = wire.encode("batch_token", {"req": 7, "tokens": [42], "flags": 3})
        name, obj = wire.decode_frame(frame)
        self.assertEqual(name, "batch_token")
        self.assertEqual((obj["req"], obj["tokens"], obj["flags"]), (7, [42], 3))


class JsonFrameLayout(unittest.TestCase):
    def test_header_is_nul_terminated_json_with_bin(self):
        frame = wire.encode("bgen", {"slot": 1, "max_new": 2, "tokens": [9, 8]})
        (length,) = struct.unpack_from("<I", frame, 0)
        self.assertEqual(length, len(frame) - 4)
        self.assertEqual(frame[4], wire.BY_NAME["bgen"].kind)
        nul = frame.index(b"\0", 5)
        import json
        header = json.loads(frame[5:nul].decode("utf-8"))
        self.assertEqual(header["bin"], 8)                # 2 x i32
        self.assertEqual(header["slot"], 1)
        self.assertEqual(frame[nul + 1:], struct.pack("<2i", 9, 8))

    def test_no_bin_without_a_payload(self):
        frame = wire.encode("stop", {})
        nul = frame.index(b"\0", 5)
        import json
        self.assertNotIn("bin", json.loads(frame[5:nul].decode("utf-8")))


class LoudFailures(unittest.TestCase):
    def bad(self, data, what):
        with self.subTest(what=what):
            with self.assertRaises(wire.WireError):
                wire.decode_frame(data)

    def test_bad_frames(self):
        import json

        def json_frame(kind, header, payload=b""):
            text = json.dumps(header).encode("utf-8")
            return struct.pack("<I", 1 + len(text) + 1 + len(payload)) + bytes((kind,)) + text + b"\0" + payload

        good = wire.encode("bgen", {"slot": 1, "max_new": 2, "tokens": [9, 8]})
        self.bad(b"", "empty")
        self.bad(b"\x01\x00", "shorter than length + kind")
        self.bad(good[:-1], "truncated")
        self.bad(struct.pack("<I", 1 << 28) + b"\x14{}", "length over the cap")
        self.bad(struct.pack("<I", 5) + bytes((99,)) + b'{"a":1}\0', "unknown kind")
        tok = wire.encode("token", {"req": 1, "tokens": [5], "flags": 0})
        self.bad(tok[:8], "token header truncated")
        # a token frame whose length claims more bytes than its header's n accounts for
        self.bad(struct.pack("<I", 9 + 8) + bytes((1,)) + struct.pack("<IHH", 1, 1, 0) + b"\0" * 8,
                 "token length is not 9 + 4*n")
        # a JSON frame whose header says a different payload length than it carries
        self.bad(json_frame(wire.BY_NAME["bgen"].kind, {"slot": 1, "max_new": 2, "bin": 99},
                            struct.pack("<i", 9)), "bin mismatch")
        # missing required field / wrong type (slot is optional since the engine places: max_new is the
        # required figure a frame without it must fail on)
        self.bad(json_frame(wire.BY_NAME["bgen"].kind, {"slot": 1, "tokens": [1]}), "missing max_new")
        self.bad(json_frame(wire.BY_NAME["bgen"].kind, {"slot": "one", "max_new": 2}), "slot not an int")
        self.bad(json_frame(wire.BY_NAME["done"].kind,
                            {"produced": 1, "prompt": 2, "prompt_ms": 1.0, "decode_ms": 1.0,
                             "finish": 7, "draft_accepted": 0, "draft_offered": 0, "resume": 0,
                             "hits": 0, "lookups": 0, "ram_reads": 0, "file_reads": 0,
                             "file_mb": 0.0, "read_tokens": 0, "offload": 0, "chain": ""}),
                   "finish not a string")

    def test_encode_rejects_bad_objects(self):
        with self.assertRaises(wire.WireError):
            wire.encode("no_such_message", {})
        with self.assertRaises(wire.WireError):
            wire.encode("bgen", {"slot": 1, "tokens": [1]})                 # max_new missing
        with self.assertRaises(wire.WireError):
            wire.encode("token", {"req": 1, "tokens": [2 ** 31], "flags": 0})   # i32 over
        with self.assertRaises(wire.WireError):
            wire.encode("info", {"entries": {"k": [1]}})                # kv value not a scalar
        with self.assertRaises(wire.WireError):
            wire.encode("info", "not a dict")


class Generator(unittest.TestCase):
    def test_check_mode_passes(self):
        p = subprocess.run([sys.executable, str(ROOT / "tools" / "wire" / "gen.py"), "--check"],
                           capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

    def test_schema_rules_are_enforced(self):
        import tomllib
        raw = (ROOT / "wire" / "schema.toml").read_bytes()
        good = tomllib.loads(raw.decode("utf-8"))
        gen.Schema(good, raw)                       # the tree's schema is valid
        dup = {"meta": good["meta"], "message": [dict(good["message"][0]), dict(good["message"][0])]}
        with self.assertRaises(gen.SchemaError):
            gen.Schema(dup, raw)                    # the same message twice
        bad_kind = {"meta": good["meta"],
                    "message": [dict(good["message"][0], kind=999)]}
        with self.assertRaises(gen.SchemaError):
            gen.Schema(bad_kind, raw)               # a kind over the u8
        bad_token = {"meta": good["meta"],
                     "message": [dict(good["message"][0],
                                      field=[dict(good["message"][0]["field"][0])])]}
        with self.assertRaises(gen.SchemaError):
            gen.Schema(bad_token, raw)              # a token frame without req/tokens/flags
        toks_msg = next(m for m in good["message"]
                        if m.get("frame") != "token"
                        and any(f["type"] == "tokens" for f in m.get("field", [])))
        bad_bin = {"meta": good["meta"],
                   "message": [dict(toks_msg,
                                    field=list(toks_msg.get("field", []))
                                    + [{"name": "bin", "type": "i64"}])]}
        with self.assertRaises(gen.SchemaError):
            gen.Schema(bad_bin, raw)                # a field named bin collides with the framing's key


if __name__ == "__main__":
    unittest.main()