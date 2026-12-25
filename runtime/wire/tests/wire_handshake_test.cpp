// runtime/wire/tests/wire_handshake_test.cpp - the C++ half of the two-stage handshake's tests
// (PLAN-p5-handshake, P5 item 2; ref/ARCH-saguaro.md section 1's "Handshake", D-006).  Built and
// run by tools/test_wire_cpp_handshake.py with the host C++ compiler - CPU only: no CUDA/HIP, no
// engine build, no card touched.  The Python half is serve/test_wire_handshake.py.
//
// Both stages cross a REAL pipe pair (the transport the wire runs on, ARCH 1: one engine process
// per model, a private pipe pair):
//   * the exchange: stage 1's caps and stage 2's settings come back what the other side sent, byte
//     for byte across the pipe;
//   * either side refuses a proto mismatch and a schema_hash mismatch with ONE line carrying BOTH
//     values (ERR-12), as handshake_error - a wire_error, the loud family;
//   * the stages do not cross, and a foreign or broken first frame is refused loudly too.
#include "handshake.hpp"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#else
#include <unistd.h>
#endif

using namespace saguaro::wire;

static int g_checks = 0;

#define CHECK(cond) do { ++g_checks; if (!(cond)) { \
    std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); return 1; } } while (0)

// ---- a real pipe pair: the transport the wire runs on ----
struct PipePair {
    int rd = -1;
    int wr = -1;
    bool open() {
        int fds[2];
#ifdef _WIN32
        if (_pipe(fds, 65536, _O_BINARY) != 0) return false;
#else
        if (::pipe(fds) != 0) return false;
#endif
        rd = fds[0];
        wr = fds[1];
        return true;
    }
    void close() {
#ifdef _WIN32
        if (rd >= 0) _close(rd);
        if (wr >= 0) _close(wr);
#else
        if (rd >= 0) ::close(rd);
        if (wr >= 0) ::close(wr);
#endif
        rd = wr = -1;
    }
    ~PipePair() { close(); }
    bool write_all(const std::vector<uint8_t>& data) {
        size_t done = 0;
        while (done < data.size()) {
#ifdef _WIN32
            const int n = _write(wr, data.data() + done, (unsigned) (data.size() - done));
#else
            const ssize_t n = ::write(wr, data.data() + done, data.size() - done);
#endif
            if (n <= 0) return false;
            done += (size_t) n;
        }
        return true;
    }
    // one frame: the u32 length, then that many bytes (a pipe may split the reads)
    bool read_frame(std::vector<uint8_t>& out) {
        uint8_t head[4];
        if (!read_exact(head, 4)) return false;
        const uint32_t len = (uint32_t) head[0] | ((uint32_t) head[1] << 8)
                                         | ((uint32_t) head[2] << 16) | ((uint32_t) head[3] << 24);
        out.assign(head, head + 4);
        std::vector<uint8_t> rest(len);
        if (!read_exact(rest.data(), len)) return false;
        out.insert(out.end(), rest.begin(), rest.end());
        return true;
    }
    bool read_exact(uint8_t* p, size_t n) {
        size_t done = 0;
        while (done < n) {
#ifdef _WIN32
            const int k = _read(rd, p + done, (unsigned) (n - done));
#else
            const ssize_t k = ::read(rd, p + done, n - done);
#endif
            if (k <= 0) return false;
            done += (size_t) k;
        }
        return true;
    }
};

static Value vi(int64_t v) { Value x; x.t = Value::T::Int; x.i = v; return x; }
static Value vb(bool v) { Value x; x.t = Value::T::Bool; x.b = v; return x; }
static Value vs(const std::string& v) { Value x; x.t = Value::T::Str; x.s = v; return x; }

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

static bool contains(const std::string& s, const std::string& needle) {
    return s.find(needle) != std::string::npos;
}

// One expected refusal: the call must throw handshake_error (the handshake's own type, not a bare
// wire_error) with a ONE-line message; the message comes back for the caller to grep.  A wrong
// outcome prints FAIL and returns "" - the caller's CHECK(!msg.empty()) fails the run.
static std::string expect_refusal(const std::function<void()>& fn) {
    ++g_checks;
    try {
        fn();
    } catch (const handshake_error& e) {
        const std::string m = e.what();
        if (m.find('\n') != std::string::npos) {
            std::printf("FAIL: the handshake refusal is not one line: %s\n", m.c_str());
            return std::string();
        }
        return m;
    } catch (const wire_error&) {
        std::printf("FAIL: the handshake threw a bare wire_error, not a handshake_error\n");
        return std::string();
    }
    std::printf("FAIL: the handshake accepted a frame it must refuse\n");
    return std::string();
}

int main() {
    const std::string fake_hash = "sha256:0000000000000000000000000000000000000000000000000000000000000000";

    // ---- both stages over a real pipe pair, and a refusal across the same pipe ----
    {
        PipePair es, se;                        // es: engine -> server, se: server -> engine
        CHECK(es.open());
        CHECK(se.open());
        Kv caps{{"images", vb(true)}, {"layer_pause", vb(true)}, {"drafters", vi(2)}};
        const auto frame = engine_hello("qfn", "1.4.2-rc1", "stamp-42", caps);
        CHECK(es.write_all(frame));
        std::vector<uint8_t> got;
        CHECK(es.read_frame(got));
        CHECK(got == frame);                    // the pipe carries the frame byte for byte
        const Hello h = check_engine_hello(got);
        CHECK(h.family == "qfn");
        CHECK(h.version == "1.4.2-rc1");
        CHECK(h.build_stamp == "stamp-42");
        CHECK(eq_kv(h.caps, caps));
        CHECK(h.proto == (uint32_t) proto);     // the announcement is the codec's own
        CHECK(h.schema_hash == schema_hash);

        const Kv settings{{"max_context", vi(32768)}, {"memory_mode", vs("shared")},
                          {"turbo", vb(false)}};
        const auto ack = hello_ack(settings);
        CHECK(se.write_all(ack));
        std::vector<uint8_t> got_ack;
        CHECK(se.read_frame(got_ack));
        CHECK(got_ack == ack);
        const HelloAck a = check_hello_ack(got_ack);
        CHECK(eq_kv(a.settings, settings));
        CHECK(a.proto == (uint32_t) proto);
        CHECK(a.schema_hash == schema_hash);

        // empty caps and settings cross too
        const auto bare = engine_hello("glm", "1.4.2-rc1", "s");
        CHECK(es.write_all(bare));
        CHECK(es.read_frame(got));
        CHECK(check_engine_hello(got).caps.empty());
        const auto bare_ack = hello_ack({});
        CHECK(se.write_all(bare_ack));
        CHECK(se.read_frame(got_ack));
        CHECK(check_hello_ack(got_ack).settings.empty());

        // a mismatched engine across the pipe: refused, one line, both values
        Hello old;
        old.proto = (uint32_t) proto + 1;
        old.schema_hash = schema_hash;
        old.family = "qfn";
        old.version = "0.0.0-old";
        old.build_stamp = "old";
        CHECK(es.write_all(encode_hello(old)));
        CHECK(es.read_frame(got));
        const std::string msg = expect_refusal([&] { check_engine_hello(got); });
        CHECK(!msg.empty());
        CHECK(contains(msg, "engine " + std::to_string((uint32_t) proto + 1)));
        CHECK(contains(msg, "server " + std::to_string((uint32_t) proto)));
    }

    // ---- the server's stage-1 refusals (direct): proto and schema_hash ----
    {
        Hello bad;
        bad.proto = (uint32_t) proto + 1;
        bad.schema_hash = schema_hash;
        bad.family = "qfn";
        bad.version = "0.0.0-old";
        bad.build_stamp = "old";
        const auto frame = encode_hello(bad);
        const std::string msg = expect_refusal([&] { check_engine_hello(frame); });
        CHECK(!msg.empty());
        CHECK(contains(msg, "engine " + std::to_string((uint32_t) proto + 1)));
        CHECK(contains(msg, "server " + std::to_string((uint32_t) proto)));

        bad.proto = (uint32_t) proto;
        bad.schema_hash = fake_hash;
        const auto frame2 = encode_hello(bad);
        const std::string msg2 = expect_refusal([&] { check_engine_hello(frame2); });
        CHECK(!msg2.empty());
        CHECK(contains(msg2, fake_hash));
        CHECK(contains(msg2, schema_hash));
    }

    // ---- the engine's stage-2 refusals (direct): proto and schema_hash ----
    {
        HelloAck bad;
        bad.proto = (uint32_t) proto + 1;
        bad.schema_hash = schema_hash;
        const auto frame = encode_hello_ack(bad);
        const std::string msg = expect_refusal([&] { check_hello_ack(frame); });
        CHECK(!msg.empty());
        CHECK(contains(msg, "engine " + std::to_string((uint32_t) proto)));
        CHECK(contains(msg, "server " + std::to_string((uint32_t) proto + 1)));

        bad.proto = (uint32_t) proto;
        bad.schema_hash = fake_hash;
        const auto frame2 = encode_hello_ack(bad);
        const std::string msg2 = expect_refusal([&] { check_hello_ack(frame2); });
        CHECK(!msg2.empty());
        CHECK(contains(msg2, schema_hash));
        CHECK(contains(msg2, fake_hash));
    }

    // ---- the stages do not cross, and each refusal names its own frame ----
    {
        const auto ack = hello_ack({});
        const std::string msg1 = expect_refusal([&] { check_engine_hello(ack); });
        CHECK(!msg1.empty());
        CHECK(contains(msg1, "the first frame is not a hello"));
        const auto hello = engine_hello("qfn", "1.4.2", "s", {});
        // (p5-handshake N1: the ack is the SECOND frame - the one the engine reads after its hello - and
        //  the stage-2 refusal names it as such, where it used to say "first frame" for the second one)
        const std::string msg2 = expect_refusal([&] { check_hello_ack(hello); });
        CHECK(!msg2.empty());
        CHECK(contains(msg2, "the second frame is not a hello_ack"));
        CHECK(!contains(msg2, "the first frame"));
    }

    // ---- a foreign first frame is refused ----
    {
        Gen g;
        g.max_new = 8;
        g.tokens = {1, 2, 3};
        const auto frame = encode_gen(g);
        CHECK(!expect_refusal([&] { check_engine_hello(frame); }).empty());
        Token t;
        t.req = 1;
        t.tokens = {7};
        t.flags = 0;
        const auto tok = encode_token(t);
        CHECK(!expect_refusal([&] { check_hello_ack(tok); }).empty());
    }

    // ---- a broken frame is refused loudly, never accepted ----
    {
        const auto good = engine_hello("qfn", "1.4.2", "s", {});
        std::vector<uint8_t> cut(good.begin(), good.end() - 1);
        CHECK(!expect_refusal([&] { check_engine_hello(cut); }).empty());
        CHECK(!expect_refusal([&] { check_hello_ack(cut); }).empty());
        const std::vector<uint8_t> empty;
        CHECK(!expect_refusal([&] { check_engine_hello(empty); }).empty());
        CHECK(!expect_refusal([&] { check_hello_ack(empty); }).empty());
    }

    std::printf("wire_handshake_test: %d checks PASS\n", g_checks);
    return 0;
}