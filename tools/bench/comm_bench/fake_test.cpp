// @rule PLAT-3
// tools/bench/comm_bench/fake_test.cpp - the comm bench's --fake flow (PLAN-p9-comm-bench: "A --fake mode
// runs the whole flow on the CPU fake device for tests"; PLAT-3: multi-GPU designs are N-way and
// topology-aware).  Pins, on the CPU fake device alone (no GPU, no CUDA, no NCCL): the size table's figures
// against the engine code they cite (both a 7168 and a 4096 DS4 dim, the QFN figure dim-independent), the
// fake box's pair rule (pairs of cards are the P2P pairs - mangonel's 2+2 shape generalised), the row set
// per pair (PeerComm / HostBounceComm carry send / recv only - the collectives answer false and draw no
// row; the engine's own paths draw theirs where they can be called standalone), the two verification rows
// landing (the pattern copy, 1.0 + 1.0 = 2.0 through the engine's own ar_host_sum), the one-card no-op
// (ARCH 6: "Metal: single device, no Comm"; mortar's shape), --size's extra rows, the JSON's keys, and the
// CPU build's refusal to run without a device layer.  The card runs are the manager's - this test is the
// flow's shape, not its figures.
#include "bench_core.hpp"

#include <cstdio>
#include <string>
#include <vector>

static int fails = 0;
static long checks = 0;
#define CHECK(x)                                                                             \
    do {                                                                                     \
        ++checks;                                                                            \
        if (!(x)) std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #x), ++fails;  \
    } while (0)

namespace {

using namespace bench;

const bench::Row* find_row(const std::vector<bench::Row>& rows, int a, int b, const std::string& size,
                           const std::string& impl, const std::string& op) {
    for (const bench::Row& w : rows)
        if (w.a == a && w.b == b && w.size == size && w.impl == impl && w.op == op) return &w;
    return nullptr;
}

size_t count_rows(const std::vector<bench::Row>& rows, int a, int b, const std::string& impl) {
    size_t n = 0;
    for (const bench::Row& w : rows)
        if (w.a == a && w.b == b && w.impl == impl) ++n;
    return n;
}

/// The fast flow: the fake device, tiny sizes (a 4 KB memcpy keeps the run's wall time small), 3 timed
/// iterations with 1 warm-up.
Options fast_opts() {
    Options o;
    o.fake = true;
    o.fake_cards = 4;
    o.iters = 3;
    o.warmup = 1;
    o.replace_sizes = true;
    o.extra = {
        {"t4k", 4096, "test", "a small size so the fake run is fast"},
        {"t64k", 65536, "test", "a second small size"},
    };
    return o;
}

void test_size_table() {
    // The default table's figures, re-derived from the constants the sources cite (sizes.hpp): the QFN
    // hand-off is 2048-token chunks of D = kN * kHC = 2048 * 4 F32 floats (dim-independent); the DS4 rows
    // scale with the pack's dim (kWin = 16; the TP wire is FP16, 2 bytes).
    const std::vector<SizeEntry> s7 = default_sizes(7168);
    CHECK(s7.size() == 5);
    if (s7.size() != 5) return;
    CHECK(s7[0].id == "qfn-handoff");
    CHECK(s7[0].bytes == 2048ull * 2048 * 4 * 4);          // 67,108,864: chunk * D * 4
    CHECK(s7[1].id == "ds4-ep-x");
    CHECK(s7[1].bytes == 16ull * 7168 * 4);                 // 458,752
    CHECK(s7[2].id == "ds4-ep-res");
    CHECK(s7[2].bytes == s7[1].bytes);                      // the partner's answer, the same window
    CHECK(s7[3].id == "ds4-tp-ar-window");
    CHECK(s7[3].bytes == 16ull * 7168 * 2);                 // 229,376
    CHECK(s7[4].id == "ds4-tp-ar-token");
    CHECK(s7[4].bytes == 7168ull * 2);                      // 14,336
    for (const SizeEntry& s : s7) {
        CHECK(!s.id.empty());
        CHECK(!s.source.empty());
        // every figure is cited to the engine code it is read from
        CHECK(s.source.find(".cu:") != std::string::npos || s.source.find(".cpp:") != std::string::npos ||
              s.source.find(".hpp:") != std::string::npos);
    }
    // dim-independence and the linear DS4 scaling
    const std::vector<SizeEntry> s4 = default_sizes(4096);
    CHECK(s4.size() == 5);
    if (s4.size() != 5) return;
    CHECK(s4[0].bytes == s7[0].bytes);                      // the QFN figure does not move with the DS4 dim
    CHECK(s4[1].bytes == 16ull * 4096 * 4);
    CHECK(s4[3].bytes == 16ull * 4096 * 2);
    CHECK(s4[4].bytes == 4096ull * 2);
    CHECK(kDs4DimDefault == 7168);
    CHECK(kQfnRowBytes == 2048 * 4 * 4);
}

void test_pair_rule() {
    // The fake box's P2P rule: pairs of cards (2k, 2k+1) - mangonel's 2+2 shape generalised.
    CHECK(fake_p2p(0, 1));
    CHECK(fake_p2p(1, 0));
    CHECK(fake_p2p(2, 3));
    CHECK(fake_p2p(4, 5));
    CHECK(!fake_p2p(0, 2));
    CHECK(!fake_p2p(0, 3));
    CHECK(!fake_p2p(1, 2));
    CHECK(!fake_p2p(1, 3));
    CHECK(!fake_p2p(0, 0));
    CHECK(!fake_p2p(4, 6));
}

void test_defaults() {
    // The plan's figures: median of 200, warm-up 20; the fake box defaults to mangonel's card count.
    const Options o;
    CHECK(o.iters == 200);
    CHECK(o.warmup == 20);
    CHECK(o.fake_cards == 4);
    CHECK(o.ds4_dim == kDs4DimDefault);
    CHECK(!o.fake);
    CHECK(o.json_out.empty());
    CHECK(!o.replace_sizes);
}

void test_four_card_run() {
    const Options o = fast_opts();
    std::string err;
    const BenchResult r = run_bench(o, err);
    CHECK(err.empty());
    CHECK(r.mode == "fake");
    CHECK(!r.noop);
    CHECK(r.devices.size() == 4);
    // 6 pairs x 2 sizes: a peer pair draws 6 rows (send peer + bounce, recv peer + bounce, the engine's
    // peer copy, the engine's host all-reduce), a bounce pair 3 (no peer copy without P2P) - and no
    // NCCL rows in a CPU build.
    CHECK(r.rows.size() == (2 * 6 + 4 * 3) * 2);
    for (const Row& w : r.rows) {
        CHECK(w.ok);
        CHECK(w.iters == 3);
        CHECK(w.min_ms <= w.median_ms);
        CHECK(w.median_ms <= w.max_ms);
        CHECK(w.bytes > 0);
        CHECK(w.bytes == (w.size == "t4k" ? 4096u : 65536u));
    }
    // the pair's pick column (the fake facts: P2P pairs measure 10 GB/s, the rest 0)
    for (const Row& w : r.rows) {
        const bool peer = fake_p2p(w.a, w.b);
        CHECK(w.pick == (peer ? "peer" : "host-bounce"));
    }
    // the row set, pair by pair
    for (int a = 0; a < 4; ++a) {
        for (int b = a + 1; b < 4; ++b) {
            const bool peer = fake_p2p(a, b);
            for (const char* size : {"t4k", "t64k"}) {
                const Row* ps = find_row(r.rows, a, b, size, "peer", "send");
                const Row* pr = find_row(r.rows, a, b, size, "peer", "recv");
                const Row* bs = find_row(r.rows, a, b, size, "host-bounce", "send");
                const Row* br = find_row(r.rows, a, b, size, "host-bounce", "recv");
                const Row* ep = find_row(r.rows, a, b, size, "engine/peer-copy", "send");
                const Row* ea = find_row(r.rows, a, b, size, "engine/ds4-host-ar", "all_reduce");
                if (peer) {
                    CHECK(ps != nullptr && pr != nullptr && bs != nullptr && br != nullptr);
                    CHECK(ep != nullptr && ep->ok && ep->note == "verify: pattern landed");
                } else {
                    CHECK(ps == nullptr && pr == nullptr);   // no peer copy without P2P
                    CHECK(ep == nullptr);
                }
                CHECK(bs != nullptr && br != nullptr);
                CHECK(ea != nullptr && ea->ok && ea->note == "verify: 1.0 + 1.0 = 2.0");
                // the collectives are not the point-to-point links' verbs: no all-reduce / all-gather row
                // from any Comm implementation (the engine's host all-reduce above is the engine's own)
                CHECK(count_rows(r.rows, a, b, "nccl") == 0);
                size_t ar = 0, ag = 0;
                for (const Row& w : r.rows)
                    if (w.a == a && w.b == b && w.size == size) {
                        if (w.op == "all_reduce" && w.impl != "engine/ds4-host-ar") ++ar;
                        if (w.op == "all_gather") ++ag;
                    }
                CHECK(ar == 0);
                CHECK(ag == 0);
            }
        }
    }
}

void test_one_card_noop() {
    // ARCH 6: "Metal: single device, no Comm" - mortar's shape: the run is a no-op, nothing is measured.
    Options o = fast_opts();
    o.fake_cards = 1;
    std::string err;
    const BenchResult r = run_bench(o, err);
    CHECK(err.empty());
    CHECK(r.noop);
    CHECK(r.rows.empty());
    CHECK(r.devices.size() == 1);
    CHECK(r.mode == "fake");
    // two cards: the one pair is a P2P pair - 6 rows per size
    o.fake_cards = 2;
    const BenchResult r2 = run_bench(o, err);
    CHECK(err.empty());
    CHECK(!r2.noop);
    CHECK(r2.rows.size() == 6 * 2);
    for (const Row& w : r2.rows)
        CHECK(w.a == 0 && w.b == 1 && w.pick == "peer" && w.ok);
}

void test_extra_sizes() {
    // --size adds rows to the default table (replace_sizes false): the custom size draws its rows beside
    // the five defaults.
    Options o;
    o.fake = true;
    o.fake_cards = 4;
    o.iters = 1;
    o.warmup = 0;
    o.extra = {
        {"cust", 1024, "test", "the manager's pack-derived size"},
    };
    std::string err;
    const BenchResult r = run_bench(o, err);
    CHECK(err.empty());
    CHECK(r.sizes.size() == 6);          // the five defaults + the custom one
    CHECK(r.sizes[5].id == "cust" && r.sizes[5].bytes == 1024);
    // 6 pairs x 6 sizes: peer pairs 6 rows, bounce pairs 3 - and the 64 MiB default draws one row set too
    CHECK(r.rows.size() == (2 * 6 + 4 * 3) * 6);
    for (int a = 0; a < 4; ++a)
        for (int b = a + 1; b < 4; ++b) {
            const Row* cu = find_row(r.rows, a, b, "cust", fake_p2p(a, b) ? "peer" : "host-bounce", "send");
            CHECK(cu != nullptr && cu->bytes == 1024 && cu->ok);
        }
    // replace_sizes: the custom size alone
    Options o2 = fast_opts();
    o2.replace_sizes = true;
    o2.extra = {
        {"only", 8192, "test", "the only size"},
    };
    const BenchResult r2 = run_bench(o2, err);
    CHECK(err.empty());
    CHECK(r2.sizes.size() == 1);
    CHECK(r2.rows.size() == (2 * 6 + 4 * 3));
    for (const Row& w : r2.rows)
        CHECK(w.size == "only" && w.bytes == 8192);
}

void test_json() {
    const Options o = fast_opts();
    std::string err;
    const BenchResult r = run_bench(o, err);
    CHECK(err.empty());
    const std::string j = to_json(r, o);
    CHECK(j.find("\"mode\": \"fake\"") != std::string::npos);
    CHECK(j.find("\"noop\": false") != std::string::npos);
    CHECK(j.find("\"iters\": 3") != std::string::npos);
    CHECK(j.find("\"warmup\": 1") != std::string::npos);
    CHECK(j.find("\"ds4_dim\": 7168") != std::string::npos);
    CHECK(j.find("\"devices\": [") != std::string::npos);
    CHECK(j.find("\"sizes\": [") != std::string::npos);
    CHECK(j.find("\"results\": [") != std::string::npos);
    CHECK(j.find("\"pair\": [0, 1]") != std::string::npos);
    CHECK(j.find("\"impl\": \"engine/peer-copy\"") != std::string::npos);
    CHECK(j.find("\"impl\": \"host-bounce\"") != std::string::npos);
    CHECK(j.find("\"ok\": true") != std::string::npos);
    // the escape: a quote in a note / name survives the round trip
    CHECK(json_escape("a\"b\\c\nd") == "a\\\"b\\\\c\\nd");
    CHECK(json_escape("") == "");
    // every control character < 0x20 is escaped, not just \n (O12): the named five plus \u00XX for the
    // rest, so a --size ID carrying a raw control character still writes JSON python accepts
    CHECK(json_escape("a\rb\t\bd\fc") == "a\\rb\\t\\bd\\fc");
    CHECK(json_escape(std::string("a\0b", 3)) == "a\\u0000b");
    CHECK(json_escape("\x01\x1f\x7f") == "\\u0001\\u001f\x7f");   // 0x7f is not a JSON control char: left raw
    // the row serializer escapes every string field, not just the note (a --size ID with a quote or a
    // backslash is command-line-controlled: REVIEW-RESULT F3) and a long ID is not truncated
    BenchResult tr;
    tr.mode = "fake";
    Row w;
    w.a = 0;
    w.b = 1;
    w.pick = "pe\"er";
    w.size = "a\"b\\c";
    w.impl = "hos\"t-bounce";
    w.op = "sen\"d";
    w.bytes = 1024;
    w.iters = 1;
    w.note = "no\"te";
    tr.rows.push_back(w);
    const std::string tj = to_json(tr, Options());
    CHECK(tj.find("\"pick\": \"pe\\\"er\"") != std::string::npos);
    CHECK(tj.find("\"size\": \"a\\\"b\\\\c\"") != std::string::npos);
    CHECK(tj.find("\"impl\": \"hos\\\"t-bounce\"") != std::string::npos);
    CHECK(tj.find("\"op\": \"sen\\\"d\"") != std::string::npos);
    CHECK(tj.find("\"note\": \"no\\\"te\"") != std::string::npos);
    CHECK(tj.find("\"bytes\": 1024") != std::string::npos);
    Row long_w = w;
    long_w.size = std::string(2000, 'x');
    tr.rows.clear();
    tr.rows.push_back(long_w);
    const std::string lj = to_json(tr, Options());
    CHECK(lj.find("\"size\": \"" + std::string(2000, 'x') + "\"") != std::string::npos);
    // the row path escapes control characters too (O12): a \r in the ID writes \r, not a raw byte
    Row ctrl_w = w;
    ctrl_w.size = std::string("a\rb", 3);
    tr.rows.clear();
    tr.rows.push_back(ctrl_w);
    const std::string cj = to_json(tr, Options());
    CHECK(cj.find("\"size\": \"a\\rb\"") != std::string::npos);
}

void test_cpu_build_refusal() {
    // A CPU-only build (no toolkit flags) runs --fake and nothing else: without it the bench says so.
    Options o;   // fake = false
    std::string err;
    const BenchResult r = run_bench(o, err);
    CHECK(!err.empty());
    CHECK(err.find("--fake") != std::string::npos);
    CHECK(r.rows.empty());
}

}  // namespace

int main() {
    test_size_table();
    test_pair_rule();
    test_defaults();
    test_four_card_run();
    test_one_card_noop();
    test_extra_sizes();
    test_json();
    test_cpu_build_refusal();
    if (fails == 0) {
        std::printf("comm_bench_fake_test: %ld checks OK\n", checks);
        return 0;
    }
    std::fprintf(stderr, "comm_bench_fake_test: %ld checks, %d FAILURES\n", checks, fails);
    return 1;
}