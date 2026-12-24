"""wire handshake (PLAN-p5-handshake; ref/ARCH-saguaro.md section 1's "Handshake", D-006): the
two-stage engine<->server handshake library (serve/wire/handshake.py) driven over a REAL pipe pair
- the transport the wire runs on (ARCH 1: one engine process per model, a private pipe pair) -
CPU only: no engine, no card, no GPU.  The C++ half is tools/test_wire_cpp_handshake.py (it
compiles runtime/wire/tests/wire_handshake_test.cpp with the host compiler).

What is pinned:
  * both stages cross a pipe pair byte for byte, and the checks give back what the other side sent
    (stage 1's caps, stage 2's settings, the announcing side's proto and schema hash);
  * the announcement is the codec's own: engine_hello()/hello_ack() carry PROTO and SCHEMA_HASH;
  * either side refuses a proto mismatch and a schema_hash mismatch with ONE line carrying BOTH
    values (ERR-12), as a HandshakeError - a WireError, so the refusal is the loud family the wire
    demands (no resynchronisation: the fd pair is rebuilt);
  * the stages do not cross: a hello where an hello_ack is expected (or the reverse) is refused,
    and a foreign or broken first frame is refused loudly too - never accepted, never any other
    exception.

    python -m unittest serve.test_wire_handshake -v
"""
import os
import struct
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import wire  # noqa: E402
from serve.wire import handshake  # noqa: E402

CAPS = {"images": True, "layer_pause": True, "kv_host_tier": False, "drafters": 2}
SETTINGS = {"max_context": 32768, "memory_mode": "shared", "turbo": False, "sample_temp": 0.7}
FAKE_HASH = "sha256:" + "0" * 64


@contextmanager
def pipe_pair():
    rd, wr = os.pipe()
    try:
        yield rd, wr
    finally:
        os.close(rd)
        os.close(wr)


def read_exact(fd, n):
    out = b""
    while len(out) < n:
        chunk = os.read(fd, n - len(out))
        if not chunk:
            raise EOFError("the pipe closed mid-frame")
        out += chunk
    return out


def write_frame(fd, data):
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


def read_frame(fd):
    head = read_exact(fd, 4)
    (length,) = struct.unpack("<I", head)
    return head + read_exact(fd, length)


def foreign_hello(proto=None, schema_hash=None):
    """A stage-1 frame from a peer that is not us - the mismatch tests' old engine."""
    return wire.encode("hello", {
        "proto": wire.PROTO if proto is None else proto,
        "schema_hash": wire.SCHEMA_HASH if schema_hash is None else schema_hash,
        "family": "qfn", "version": "0.0.0-old", "build_stamp": "old", "caps": {}})


def foreign_ack(proto=None, schema_hash=None):
    """A stage-2 frame from a server that is not us."""
    return wire.encode("hello_ack", {
        "proto": wire.PROTO if proto is None else proto,
        "schema_hash": wire.SCHEMA_HASH if schema_hash is None else schema_hash,
        "settings": {}})


class TwoStagesOverAPipePair(unittest.TestCase):
    def test_the_exchange(self):
        with pipe_pair() as (es_rd, es_wr), pipe_pair() as (se_rd, se_wr):
            # es_* carries engine -> server, se_* server -> engine: the protocol fd pair's two ways
            frame = handshake.engine_hello("qfn", "1.4.2-rc1", "stamp-42", CAPS)
            write_frame(es_wr, frame)
            got = read_frame(es_rd)
            self.assertEqual(got, frame)                    # the pipe carries the frame byte for byte
            hello = handshake.check_engine_hello(got)
            self.assertEqual(hello["family"], "qfn")
            self.assertEqual(hello["version"], "1.4.2-rc1")
            self.assertEqual(hello["build_stamp"], "stamp-42")
            self.assertEqual(hello["caps"], CAPS)
            self.assertEqual(hello["proto"], wire.PROTO)    # the announcement is the codec's own
            self.assertEqual(hello["schema_hash"], wire.SCHEMA_HASH)

            ack = handshake.hello_ack(SETTINGS)
            write_frame(se_wr, ack)
            got_ack = read_frame(se_rd)
            self.assertEqual(got_ack, ack)
            result = handshake.check_hello_ack(got_ack)
            self.assertEqual(result["settings"], SETTINGS)
            self.assertEqual(result["proto"], wire.PROTO)
            self.assertEqual(result["schema_hash"], wire.SCHEMA_HASH)

    def test_empty_caps_and_settings_cross_too(self):
        with pipe_pair() as (rd, wr):
            write_frame(wr, handshake.engine_hello("glm", "1.4.2-rc1", "s"))
            self.assertEqual(handshake.check_engine_hello(read_frame(rd))["caps"], {})
        with pipe_pair() as (rd, wr):
            write_frame(wr, handshake.hello_ack({}))
            self.assertEqual(handshake.check_hello_ack(read_frame(rd))["settings"], {})

    def test_the_ack_header_carries_the_settings_as_json(self):
        ack = handshake.hello_ack(SETTINGS)
        import json
        nul = ack.index(b"\0", 5)                 # the length prefix carries NUL bytes of its own
        self.assertEqual(ack[4], wire.BY_NAME["hello_ack"].kind)
        self.assertEqual(json.loads(ack[5:nul].decode("utf-8"))["settings"], SETTINGS)


class RefusalsAreOneLineWithBothValues(unittest.TestCase):
    def assert_one_line_with(self, exc, *needles):
        msg = str(exc)
        self.assertNotIn("\n", msg)
        for n in needles:
            self.assertIn(n, msg)

    def test_handshake_error_is_the_loud_family(self):
        self.assertTrue(issubclass(handshake.HandshakeError, wire.WireError))

    def test_server_refuses_a_proto_mismatch(self):
        with pipe_pair() as (rd, wr):
            write_frame(wr, foreign_hello(proto=wire.PROTO + 1))
            with self.assertRaises(handshake.HandshakeError) as cm:
                handshake.check_engine_hello(read_frame(rd))
        self.assert_one_line_with(cm.exception, f"engine {wire.PROTO + 1}", f"server {wire.PROTO}")
        self.assertIsInstance(cm.exception, wire.WireError)

    def test_engine_refuses_a_proto_mismatch(self):
        with pipe_pair() as (rd, wr):
            write_frame(wr, foreign_ack(proto=wire.PROTO + 1))
            with self.assertRaises(handshake.HandshakeError) as cm:
                handshake.check_hello_ack(read_frame(rd))
        self.assert_one_line_with(cm.exception, f"engine {wire.PROTO}", f"server {wire.PROTO + 1}")

    def test_server_refuses_a_schema_hash_mismatch(self):
        with pipe_pair() as (rd, wr):
            write_frame(wr, foreign_hello(schema_hash=FAKE_HASH))
            with self.assertRaises(handshake.HandshakeError) as cm:
                handshake.check_engine_hello(read_frame(rd))
        self.assert_one_line_with(cm.exception, FAKE_HASH, wire.SCHEMA_HASH)

    def test_engine_refuses_a_schema_hash_mismatch(self):
        with pipe_pair() as (rd, wr):
            write_frame(wr, foreign_ack(schema_hash=FAKE_HASH))
            with self.assertRaises(handshake.HandshakeError) as cm:
                handshake.check_hello_ack(read_frame(rd))
        self.assert_one_line_with(cm.exception, wire.SCHEMA_HASH, FAKE_HASH)

    def test_the_stages_do_not_cross(self):
        with self.assertRaises(handshake.HandshakeError) as cm:
            handshake.check_engine_hello(handshake.hello_ack({}))
        self.assert_one_line_with(cm.exception, "hello_ack", "not 'hello'")
        with self.assertRaises(handshake.HandshakeError) as cm:
            handshake.check_hello_ack(handshake.engine_hello("qfn", "1.4.2", "s", {}))
        self.assert_one_line_with(cm.exception, "hello", "not 'hello_ack'")

    def test_a_foreign_first_frame_is_refused(self):
        gen = wire.encode("gen", {"max_new": 8, "tokens": [1, 2, 3]})
        with pipe_pair() as (rd, wr):
            write_frame(wr, gen)
            with self.assertRaises(handshake.HandshakeError) as cm:
                handshake.check_engine_hello(read_frame(rd))
        self.assert_one_line_with(cm.exception, "gen")
        tok = wire.encode("token", {"req": 1, "tokens": [7], "flags": 0})
        with pipe_pair() as (rd, wr):
            write_frame(wr, tok)
            with self.assertRaises(handshake.HandshakeError) as cm:
                handshake.check_hello_ack(read_frame(rd))
        self.assert_one_line_with(cm.exception, "token")

    def test_a_truncated_or_broken_frame_is_refused_loudly(self):
        good = handshake.engine_hello("qfn", "1.4.2", "s", {})
        for bad in (b"", b"\x01\x02", good[:-1]):
            with self.subTest(bad=bad):
                for check in (handshake.check_engine_hello, handshake.check_hello_ack):
                    with self.assertRaises(handshake.HandshakeError) as cm:
                        check(bad)
                    self.assertNotIn("\n", str(cm.exception))


if __name__ == "__main__":
    unittest.main()