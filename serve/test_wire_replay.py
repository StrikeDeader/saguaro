"""serve/test_wire_replay.py - the replay tests (PLAN-p5-fuzz-replay item 2; ref/SPEC-saguaro.md
round 1 Q6: "Wire replay both sides; decoder fuzz").  The frames of a short real exchange, recorded
once from the real libraries (tools/wire/record_replay.py -> wire/fixtures/replay-exchange.frames:
the two-stage handshake's hello + hello_ack, one TOKEN frame, one session-error frame), replayed
here through the generated codec (serve.wire) and the server's session logic
(serve.wire.handshake).  CPU only: no engine, no pipe, no card.  The C++ half is
tools/test_wire_cpp_replay.py - it replays the SAME bytes through the C++ codec and handshake
library ("Wire replay both sides").

What is pinned:
  * the fixture is in sync with what the codec records now - the hello frames carry the codec's own
    PROTO and SCHEMA_HASH, so a schema change moves the fixture and the fix is a deliberate
    re-record (the golden's rule);
  * every recorded frame replays: decode_frame gives back its message, and re-encoding the answer
    is BYTE-IDENTICAL to the recorded bytes (the decoder's answer is stable and encodable);
  * the recorded fields survive: the hello's announcement (proto, schema hash, family, version,
    build stamp, caps), the ack's settings, the token's ids, the serr's words;
  * the same state transitions: the session logic accepts stage 1 then stage 2 in order and the
    data frames flow after; the stages do not cross (a hello where an ack is expected, or the
    reverse, is refused); a data frame where a hello is expected is refused loudly - HandshakeError,
    one line, never accepted.

    python -m unittest serve.test_wire_replay -v
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tools.wire.record_replay as record  # noqa: E402
from serve import wire  # noqa: E402
from serve.wire import handshake  # noqa: E402


def fixture_frames():
    return record.split_frames(record.FIXTURE.read_bytes())


class FixtureSync(unittest.TestCase):
    def test_the_fixture_is_in_sync_with_the_codec(self):
        have = record.FIXTURE.read_bytes() if record.FIXTURE.exists() else None
        self.assertEqual(have, record.recorded(),
                         "the wire schema moved under the replay fixture - re-record: "
                         "python3 tools/wire/record_replay.py")


class Replay(unittest.TestCase):
    def test_every_frame_replays_byte_identically(self):
        frames = fixture_frames()
        self.assertEqual(len(frames), 4)
        for (want_name, want_frame), got in zip(record.exchange_frames(), frames):
            with self.subTest(message=want_name):
                self.assertEqual(got, want_frame)                # the split is the recording
                name, obj = wire.decode_frame(got)
                self.assertEqual(name, want_name)
                self.assertEqual(wire.encode(name, obj), got)    # byte-identical re-encode

    def test_the_recorded_fields_survive(self):
        frames = fixture_frames()
        hello = wire.decode_frame(frames[0])[1]
        self.assertEqual(hello["proto"], wire.PROTO)             # the announcement is the codec's own
        self.assertEqual(hello["schema_hash"], wire.SCHEMA_HASH)
        self.assertEqual(hello["family"], record.FAMILY)
        self.assertEqual(hello["version"], record.VERSION)
        self.assertEqual(hello["build_stamp"], record.BUILD_STAMP)
        self.assertEqual(hello["caps"], record.CAPS)
        ack = wire.decode_frame(frames[1])[1]
        self.assertEqual(ack["proto"], wire.PROTO)
        self.assertEqual(ack["schema_hash"], wire.SCHEMA_HASH)
        self.assertEqual(ack["settings"], record.SETTINGS)
        token = wire.decode_frame(frames[2])[1]
        self.assertEqual(token, {"req": record.TOKEN_REQ, "tokens": record.TOKENS, "flags": 0})
        serr = wire.decode_frame(frames[3])[1]
        self.assertEqual(serr, {"kind": record.SERR_KIND, "published": record.SERR_PUBLISHED,
                                "msg": record.SERR_MSG})


class SessionTransitions(unittest.TestCase):
    def setUp(self):
        self.frames = fixture_frames()

    def test_the_recorded_session_runs_in_order(self):
        # stage 1: the server accepts the engine's hello ...
        hello = handshake.check_engine_hello(self.frames[0])
        self.assertEqual(hello["family"], record.FAMILY)
        self.assertEqual(hello["caps"], record.CAPS)
        # ... and answers with the ack; stage 2: the engine accepts it ...
        ack = handshake.check_hello_ack(self.frames[1])
        self.assertEqual(ack["settings"], record.SETTINGS)
        # ... and the session's data flows: a token, then a session error, both decodable.
        self.assertEqual(wire.decode_frame(self.frames[2])[0], "token")
        self.assertEqual(wire.decode_frame(self.frames[3])[0], "serr")

    def test_the_stages_do_not_cross(self):
        with self.assertRaises(handshake.HandshakeError):
            handshake.check_hello_ack(self.frames[0])            # a hello where an ack is expected
        with self.assertRaises(handshake.HandshakeError):
            handshake.check_engine_hello(self.frames[1])         # an ack where a hello is expected

    def test_a_data_frame_where_a_hello_is_expected_is_refused(self):
        with self.assertRaises(handshake.HandshakeError):
            handshake.check_engine_hello(self.frames[2])         # the token first: stage 1 refuses
        with self.assertRaises(handshake.HandshakeError):
            handshake.check_engine_hello(self.frames[3])         # the serr too


if __name__ == "__main__":
    unittest.main()