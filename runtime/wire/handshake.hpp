// runtime/wire/handshake.hpp - the two-stage engine<->server startup handshake (PLAN-p5-handshake,
// P5 item 2; ref/ARCH-saguaro.md section 1's "Handshake", ref/DECISIONS.md D-006, built on
// docs/design/arch14/D-handshake.md).  Hand-written library over the generated codec
// (wire_gen.hpp); the Python half is serve/wire/handshake.py.
//
// Stage 1 - the engine announces itself: engine_hello() builds the `hello` frame (kind 3) carrying
// the wire proto and schema hash the codec was generated from, the family, the version, the build
// stamp and the engine's capabilities.
// Stage 2 - the server answers: hello_ack() builds the `hello_ack` frame (kind 4) carrying the
// server's proto and schema hash (so the engine can refuse a mismatch too) and the settings it
// resolved for this engine.
//
// check_engine_hello() is the server's half of stage 1, check_hello_ack() the engine's half of
// stage 2.  Either side refuses a proto or schema_hash mismatch with ONE clear line carrying BOTH
// values (ERR-12: the load stops, the log names the numbers) - handshake_error, a wire_error, so a
// refused handshake fails as loudly as a bad frame: the protocol fd pair is rebuilt, never
// resynchronised (ARCH 1, "Protocol fd").
//
// Nothing in the live engine calls this yet (P5 item 3 wires the wire in);
// runtime/wire/tests/wire_handshake_test.cpp drives both stages over a real pipe pair.
#pragma once

#include <string>
#include <vector>

#include "wire_gen.hpp"

namespace saguaro::wire {

/// A refused handshake: a bad or foreign first frame, or a proto/schema_hash mismatch.  The message
/// is one line; a mismatch's line carries both values (ERR-12).
class handshake_error : public wire_error {
public:
    explicit handshake_error(const std::string& what) : wire_error(what) {}
};

/// Stage 1's frame - what the engine writes to the protocol pipe first.  The announcement is the
/// codec's own proto and schema hash: an engine only ever announces its own wire.
std::vector<uint8_t> engine_hello(const std::string& family, const std::string& version,
                                  const std::string& build_stamp, const Kv& caps = {});

/// Stage 2's frame - what the server writes back once it has accepted stage 1: its own proto and
/// schema hash (so the engine refuses a mismatch too) and the settings it resolved.
std::vector<uint8_t> hello_ack(const Kv& settings);

/// The server's stage 1: the first frame it reads must be the engine's hello.  Returns the frame's
/// fields; throws handshake_error - one line - on a proto or schema_hash mismatch (both values in
/// the line, ERR-12), or on any frame that is not a decodable hello.
Hello check_engine_hello(const std::vector<uint8_t>& frame);

/// The engine's stage 2: the frame it reads after its hello must be the server's hello_ack.
/// Returns its fields; the same refusal rule, one line with both values (ERR-12).
HelloAck check_hello_ack(const std::vector<uint8_t>& frame);

}   // namespace saguaro::wire