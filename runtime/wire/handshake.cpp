// runtime/wire/handshake.cpp - the two-stage startup handshake's implementation (PLAN-p5-handshake,
// P5 item 2; D-006).  See handshake.hpp.  Hand-written over the generated codec; the Python half is
// serve/wire/handshake.py.
#include "handshake.hpp"

namespace saguaro::wire {

std::vector<uint8_t> engine_hello(const std::string& family, const std::string& version,
                                  const std::string& build_stamp, const Kv& caps) {
    Hello m;
    m.proto = (uint32_t) proto;
    m.schema_hash = schema_hash;
    m.family = family;
    m.version = version;
    m.build_stamp = build_stamp;
    m.caps = caps;
    return encode_hello(m);
}

std::vector<uint8_t> hello_ack(const Kv& settings) {
    HelloAck m;
    m.proto = (uint32_t) proto;
    m.schema_hash = schema_hash;
    m.settings = settings;
    return encode_hello_ack(m);
}

Hello check_engine_hello(const std::vector<uint8_t>& frame) {
    Hello m;
    try {
        m = decode_hello(frame);
    } catch (const wire_error& e) {
        throw handshake_error(std::string("handshake refused: the first frame is not a hello: ") + e.what());
    }
    if (m.proto != (uint32_t) proto) {
        throw handshake_error("handshake refused: proto mismatch (engine " + std::to_string(m.proto)
                              + ", server " + std::to_string((uint32_t) proto) + ")");
    }
    if (m.schema_hash != schema_hash) {
        throw handshake_error(std::string("handshake refused: schema_hash mismatch (engine ")
                              + m.schema_hash + ", server " + schema_hash + ")");
    }
    return m;
}

HelloAck check_hello_ack(const std::vector<uint8_t>& frame) {
    HelloAck m;
    try {
        m = decode_hello_ack(frame);
    } catch (const wire_error& e) {
        // (p5-handshake N1: the ack is the second frame - what the engine reads after its hello - and the
        //  refusal names it as such; it used to say "first frame" for the second one)
        throw handshake_error(std::string("handshake refused: the second frame is not a hello_ack: ") + e.what());
    }
    if (m.proto != (uint32_t) proto) {
        throw handshake_error("handshake refused: proto mismatch (engine " + std::to_string((uint32_t) proto)
                              + ", server " + std::to_string(m.proto) + ")");
    }
    if (m.schema_hash != schema_hash) {
        throw handshake_error(std::string("handshake refused: schema_hash mismatch (engine ")
                              + schema_hash + ", server " + m.schema_hash + ")");
    }
    return m;
}

}   // namespace saguaro::wire