// runtime/wire/tests/wire_fuzz.cpp - the C++ wire decoder's fuzz target (PLAN-p5-fuzz-replay item 1;
// ref/ARCH-saguaro.md "Wire 3"'s test list: "a decoder fuzz target", D-006; ref/SPEC-saguaro.md
// round 1 Q6: "Wire replay both sides; decoder fuzz").  The generated codec (wire_gen.hpp) gives one
// decode_<name> per message and no generic entry, so the target dispatches on the frame's kind
// (wire_dispatch.hpp, test-only).
//
// Two builds, one contract:
//   * libFuzzer (clang only - the real fuzzing engine): compile this file with
//     `clang++ -std=c++17 -O1 -fsanitize=fuzzer -I runtime/wire` together with wire_gen.cpp and
//     handshake.cpp; LLVMFuzzerTestOneInput is the entry, a crash or a timeout is the finding.
//   * standalone (any host C++ compiler - no libFuzzer, no clang needed): compile with
//     `c++ -std=c++17 -Wall -Wextra -Werror -DSAGUARO_WIRE_FUZZ_MAIN -I runtime/wire` together
//     with wire_gen.cpp and handshake.cpp; then `./wire_fuzz [SEED] [ITERATIONS]`
//     (defaults: seed 1, 20000 iterations).
//     A deterministic PRNG drives the same contract over a corpus of real frames (the handshake
//     library's two stages, TOKEN frames, an error frame) mutated and spliced, plus pure junk.
//     tools/test_wire_cpp_fuzz.py builds and runs the standalone build, bounded.
//
// The contract (the plan's bar): every input either decodes - and then re-encodes (its answer is
// stable and encodable) - or fails LOUDLY with wire_error; a malformed frame is refused with the
// loud family, never silently resynchronised (ARCH 1).  A frame that decodes to hello / hello_ack
// also goes through the handshake library's check entries, which must return or throw
// handshake_error (a wire_error) - never a wrong answer, never anything else.  Any OTHER exception
// escaping is the bug this target exists to catch: libFuzzer reports it as a crash, the standalone
// driver prints the input and fails.  No hang: every parse is bounded by the frame's own length,
// and the run is bounded by the iteration count.
#include "wire_dispatch.hpp"
#include "handshake.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace saguaro::wire;
using namespace saguaro::wire::test;

static long long g_decoded = 0;
static long long g_refused = 0;

// One input through the contract.  Returns 0 always: the contract's refusals are wire_error /
// handshake_error, caught here; anything else propagates (the bug).
static int fuzz_one(const uint8_t* data, size_t size) {
    std::vector<uint8_t> frame(data, data + size);
    const char* name;
    try {
        name = decode_any(frame);
    } catch (const wire_error&) {
        ++g_refused;
        return 0;                                       // a loud refusal: the answer
    }
    ++g_decoded;
    // A frame that decodes must re-encode to a frame that decodes (the decoder's answer is stable
    // and encodable); a wire_error out of here is a codec inconsistency - it propagates.
    const std::vector<uint8_t> again = decode_and_reencode(frame);
    (void) decode_any(again);
    if (std::strcmp(name, Hello::msg_name) == 0) {
        try {
            check_engine_hello(frame);
        } catch (const handshake_error&) {
            // a loud refusal: the answer (a mangled proto / schema_hash, or a foreign stage)
        }
    } else if (std::strcmp(name, HelloAck::msg_name) == 0) {
        try {
            check_hello_ack(frame);
        } catch (const handshake_error&) {
        }
    }
    return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    return fuzz_one(data, size);
}

#ifdef SAGUARO_WIRE_FUZZ_MAIN

namespace {

// splitmix64: the standalone driver's PRNG - deterministic per seed, no libc dependency.
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1) {}
    uint64_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) { return (uint32_t) (next() % n); }
};

// The same mutations the Python harness (tools/wire/fuzz_decode.py) makes: flip bytes, cut, extend
// with junk, overwrite a run, splice junk in.
std::vector<uint8_t> mutate(Rng& rng, const std::vector<uint8_t>& in) {
    std::vector<uint8_t> b = in;
    const int rounds = 1 + (int) rng.below(4);
    for (int r = 0; r < rounds; ++r) {
        if (b.empty()) {
            b.push_back((uint8_t) rng.below(256));
            continue;
        }
        const int what = (int) rng.below(5);
        const size_t i = rng.below((uint32_t) b.size());
        if (what == 0) {                                // flip bytes
            const int flips = 1 + (int) rng.below(3);
            for (int f = 0; f < flips; ++f) {
                b[rng.below((uint32_t) b.size())] ^= (uint8_t) (1u << rng.below(8));
            }
        } else if (what == 1) {                         // cut
            b.resize(i);
        } else if (what == 2) {                         // extend with junk
            const int n = 1 + (int) rng.below(8);
            for (int j = 0; j < n; ++j) b.push_back((uint8_t) rng.below(256));
        } else if (what == 3) {                         // overwrite a run
            const int n = 1 + (int) rng.below(6);
            for (size_t j = i; j < b.size() && j < i + (size_t) n; ++j) {
                b[j] = (uint8_t) rng.below(256);
            }
        } else {                                        // splice junk in
            const int n = 1 + (int) rng.below(5);
            b.insert(b.begin() + i, n, (uint8_t) 0);
            for (size_t j = i; j < (size_t) (i + n) && j < b.size(); ++j) {
                b[j] = (uint8_t) rng.below(256);
            }
        }
    }
    return b;
}

Value vi(int64_t v) { Value x; x.t = Value::T::Int; x.i = v; return x; }
Value vd(double v) { Value x; x.t = Value::T::Real; x.d = v; return x; }
Value vs(const std::string& v) { Value x; x.t = Value::T::Str; x.s = v; return x; }
Value vb(bool v) { Value x; x.t = Value::T::Bool; x.b = v; return x; }

void hex_dump(const std::vector<uint8_t>& data) {
    std::string out;
    char buf[4];
    for (size_t i = 0; i < data.size() && i < 4096; ++i) {
        std::snprintf(buf, sizeof buf, "%02x", data[i]);
        out += buf;
    }
    std::printf("input (%zu bytes): %s\n", data.size(), out.c_str());
}

}   // namespace

int main(int argc, char** argv) {
    const uint64_t seed = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1;
    const long long iters = argc > 2 ? std::strtoll(argv[2], nullptr, 10) : 20000;
    Rng rng(seed);

    // The corpus: real frames - the recorded exchange tools/wire/record_replay.py pins (the
    // handshake library's two stages with the real proto + schema hash, a TOKEN frame, an error
    // frame) plus a batch TOKEN - so the accept path is exercised beside the refusal path, not just
    // frames a mutation has mangled.
    std::vector<std::vector<uint8_t>> corpus;
    corpus.push_back(engine_hello("qfn", "1.4.2-rc1", "stamp-42",
                                  {{"images", vb(true)}, {"layer_pause", vb(true)},
                                   {"kv_host_tier", vb(false)}, {"drafters", vi(2)}}));
    corpus.push_back(hello_ack({{"max_context", vi(32768)}, {"memory_mode", vs("shared")},
                                {"turbo", vb(false)}, {"sample_temp", vd(0.7)}}));
    Token t;
    t.req = 305419896u;
    t.tokens = {10653, 450, 923};
    t.flags = 0;
    corpus.push_back(encode_token(t));
    BatchToken b;
    b.req = 7;
    b.tokens = {42, 43};
    b.flags = 3;
    corpus.push_back(encode_batch_token(b));
    Serr s;
    s.kind = "io";
    s.published = true;
    s.msg = "the slot file is gone";
    corpus.push_back(encode_serr(s));

    for (long long it = 0; it < iters; ++it) {
        std::vector<uint8_t> data;
        if (rng.below(4) == 0) {                        // pure junk
            const size_t n = rng.below(41);
            data.resize(n);
            for (size_t j = 0; j < n; ++j) data[j] = (uint8_t) rng.below(256);
        } else {
            const std::vector<uint8_t>& frame = corpus[rng.below((uint32_t) corpus.size())];
            data = (rng.below(10) == 0) ? frame : mutate(rng, frame);
        }
        try {
            fuzz_one(data.data(), data.size());
        } catch (...) {
            std::printf("FAIL iteration %lld: an exception other than the loud family escaped\n", it);
            hex_dump(data);
            return 1;
        }
    }
    std::printf("PASS fuzz_wire: %lld iterations clean (seed %llu; %lld decoded, %lld refused loudly)\n",
                iters, (unsigned long long) seed, g_decoded, g_refused);
    return 0;
}

#endif   // SAGUARO_WIRE_FUZZ_MAIN