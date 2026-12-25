// runtime/wire/tests/wire_replay_test.cpp - the C++ half of the wire replay tests
// (PLAN-p5-fuzz-replay item 2; ref/SPEC-saguaro.md round 1 Q6: "Wire replay both sides").  The
// frames of a short real exchange, recorded once from the real libraries
// (tools/wire/record_replay.py -> wire/fixtures/replay-exchange.frames: the two-stage handshake's
// hello + hello_ack, one TOKEN frame, one session-error frame), replayed here through the
// generated C++ codec (wire_gen.hpp, via the test-only wire_dispatch.hpp) and the C++ handshake
// library (handshake.hpp).  Built and run by tools/test_wire_cpp_replay.py with the host C++
// compiler - CPU only: no CUDA/HIP, no engine build, no card touched.
//
//     wire_replay_test PATH-TO-wire/fixtures/replay-exchange.frames
//
// The properties pinned below:
//   * the fixture splits into exactly the four recorded frames (the wire's own u32 length framing);
//   * every frame decodes to its message; the BINARY frames (token, serr) re-encode BYTE-
//     IDENTICALLY - their layout is canonical in both languages;
//   * the JSON frames (hello, hello_ack) re-encode to a frame that decodes to the SAME VALUES, and
//     the C++ codec's own re-encode is byte-stable (re-encoding the re-encode changes nothing).
//     Cross-language byte identity does NOT hold for a JSON frame with k=v entries or a real: the
//     C++ codec writes kv entries in std::map order and reals with %.17g, the Python codec in dict
//     order and repr()'s floats (the wire-schema review's N2 family - the codecs' canonical forms
//     to align before the wire is wired in; REPORT-p5-fuzz-replay.md records it).  Within a
//     language every frame's round trip is byte-identical (serve/test_wire_replay.py and
//     runtime/wire/tests/wire_gen_test.cpp pin that);
//   * the recorded fields survive: the hello's announcement (proto, schema hash, family, version,
//     build stamp), the ack's proto and its recorded settings, the token's req and ids;
//   * the same state transitions: the session logic accepts stage 1 then stage 2 in order; the
//     stages do not cross; a data frame where a hello is expected is refused loudly
//     (handshake_error) - never accepted.
#include "wire_dispatch.hpp"
#include "handshake.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace saguaro::wire;
using namespace saguaro::wire::test;

static int g_checks = 0;

#define CHECK(cond) do { ++g_checks; if (!(cond)) { \
    std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); return 1; } } while (0)

static bool eq_kv(const Kv& a, const Kv& b) {
    if (a.size() != b.size()) return false;
    for (const auto& [k, x] : a) {
        const auto it = b.find(k);
        if (it == b.end()) return false;
        const Value& y = it->second;
        if (x.t != y.t) return false;
        switch (x.t) {
            case Value::T::Int: if (x.i != y.i) return false; break;
            case Value::T::Real: if (x.d != y.d) return false; break;
            case Value::T::Bool: if (x.b != y.b) return false; break;
            case Value::T::Str: if (x.s != y.s) return false; break;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: wire_replay_test PATH-TO-replay-exchange.frames\n");
        return 2;
    }
    std::ifstream in(argv[1], std::ios::binary);
    if (!in) {
        std::printf("FAIL: cannot open %s\n", argv[1]);
        return 1;
    }
    const std::vector<uint8_t> data{std::istreambuf_iterator<char>(in),
                                    std::istreambuf_iterator<char>()};

    // ---- the fixture splits into the four recorded frames (the wire's own framing) ----
    std::vector<std::vector<uint8_t>> frames;
    size_t off = 0;
    while (off < data.size()) {
        if (off + 4 > data.size()) {
            std::printf("FAIL: the fixture ends inside a length prefix\n");
            return 1;
        }
        uint32_t len;
        std::memcpy(&len, data.data() + off, 4);
        if (off + 4 + (size_t) len > data.size()) {
            std::printf("FAIL: the fixture ends inside a frame\n");
            return 1;
        }
        frames.emplace_back(data.begin() + off, data.begin() + off + 4 + (size_t) len);
        off += 4 + (size_t) len;
    }
    CHECK(frames.size() == 4);

    // ---- every frame decodes to its message ----
    static const char* const want_names[4] = {"hello", "hello_ack", "token", "serr"};
    for (size_t i = 0; i < frames.size(); ++i) {
        const char* name = decode_any(frames[i]);
        CHECK(name != nullptr && std::strcmp(name, want_names[i]) == 0);
    }

    // ---- the binary frames (token, serr) re-encode BYTE-identically: the layout is canonical
    // in both languages ----
    CHECK(decode_and_reencode(frames[2]) == frames[2]);
    CHECK(decode_and_reencode(frames[3]) == frames[3]);

    // ---- the JSON frames re-encode to the same values, and the C++ re-encode is byte-stable
    // (cross-language byte identity does not hold for kv order / real format - the N2 family,
    // recorded in REPORT-p5-fuzz-replay.md) ----
    {
        const std::vector<uint8_t> again = decode_and_reencode(frames[0]);
        CHECK(decode_and_reencode(again) == again);                 // byte-stable within C++
        const Hello h1 = decode_hello(frames[0]);
        const Hello h2 = decode_hello(again);
        CHECK(h2.proto == h1.proto && h2.schema_hash == h1.schema_hash);
        CHECK(h2.family == h1.family && h2.version == h1.version);
        CHECK(h2.build_stamp == h1.build_stamp);
        CHECK(eq_kv(h2.caps, h1.caps));
    }
    {
        const std::vector<uint8_t> again = decode_and_reencode(frames[1]);
        CHECK(decode_and_reencode(again) == again);
        const HelloAck a1 = decode_hello_ack(frames[1]);
        const HelloAck a2 = decode_hello_ack(again);
        CHECK(a2.proto == a1.proto && a2.schema_hash == a1.schema_hash);
        CHECK(eq_kv(a2.settings, a1.settings));
    }

    // ---- the recorded fields survive ----
    {
        const Hello h = decode_hello(frames[0]);
        CHECK(h.proto == (uint32_t) proto);
        CHECK(h.schema_hash == schema_hash);
        CHECK(h.family == "qfn");
        CHECK(h.version == "1.4.2-rc1");
        CHECK(h.build_stamp == "stamp-42");
        const HelloAck a = decode_hello_ack(frames[1]);
        CHECK(a.proto == (uint32_t) proto);
        CHECK(a.schema_hash == schema_hash);
        // p5-fuzz-replay N2: the ack's recorded SETTINGS survive too - the four values
        // record_replay.py wrote (max_context, memory_mode, turbo, sample_temp), not just the
        // proto and the hash.  sample_temp is a real: the codec parses with strtod, so the
        // decoded double is the one the literal 0.7 names.
        CHECK(a.settings.size() == 4);
        {
            const auto mi = a.settings.find("max_context");
            CHECK(mi != a.settings.end() && mi->second.t == Value::T::Int && mi->second.i == 32768);
            const auto mm = a.settings.find("memory_mode");
            CHECK(mm != a.settings.end() && mm->second.t == Value::T::Str && mm->second.s == "shared");
            const auto tb = a.settings.find("turbo");
            CHECK(tb != a.settings.end() && tb->second.t == Value::T::Bool && tb->second.b == false);
            const auto st = a.settings.find("sample_temp");
            CHECK(st != a.settings.end() && st->second.t == Value::T::Real && st->second.d == 0.7);
        }
        const Token t = decode_token(frames[2]);
        CHECK(t.req == 305419896u);
        CHECK(t.flags == 0);
        CHECK(t.tokens.size() == 3 && t.tokens[0] == 10653 && t.tokens[1] == 450 && t.tokens[2] == 923);
        const Serr s = decode_serr(frames[3]);
        CHECK(s.kind == "io");
        CHECK(s.published);
        CHECK(s.msg == "the slot file is gone");
    }

    // ---- the same state transitions: stage 1, then stage 2; the data flows after ----
    {
        const Hello h = check_engine_hello(frames[0]);          // the server accepts stage 1 ...
        CHECK(h.family == "qfn");
        const HelloAck a = check_hello_ack(frames[1]);          // ... answers; the engine accepts stage 2
        CHECK(a.proto == (uint32_t) proto);
        CHECK(decode_any(frames[2]) != nullptr);                // the session's data flows
        CHECK(decode_any(frames[3]) != nullptr);
    }

    // ---- the stages do not cross, and a data frame is refused where a hello is expected ----
    {
        bool threw = false;
        try { check_hello_ack(frames[0]); } catch (const handshake_error&) { threw = true; }
        CHECK(threw);                                           // a hello where an ack is expected
        threw = false;
        try { check_engine_hello(frames[1]); } catch (const handshake_error&) { threw = true; }
        CHECK(threw);                                           // an ack where a hello is expected
        threw = false;
        try { check_engine_hello(frames[2]); } catch (const handshake_error&) { threw = true; }
        CHECK(threw);                                           // the token first: stage 1 refuses
        threw = false;
        try { check_engine_hello(frames[3]); } catch (const handshake_error&) { threw = true; }
        CHECK(threw);                                           // the serr too
    }

    std::printf("PASS wire_replay: %d checks\n", g_checks);
    return 0;
}