// PF1, equal prompt chunks (include/saguaro/program/prompt_chunks.hpp), once per engine's read loop, on the CPU.
// Every case runs for each engine: its own chunk sizes and the loop it reads a prompt with (a reused start `from`
// already in the cache, then chunks of min(W, rest)).  Checked: the rule is QFN's own (engines/qfn's
// prefill_plan.hpp even_chunk, value for value), the chunk count is unchanged, the chunk never above the cap, on the
// 256 tile, a light last chunk kept as it was, and the loop reads every token once, in order.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "saguaro/program/prompt_chunks.hpp"
#include "saguaro_qfn/program/prefill_plan.hpp"

using maya::program::even_chunk;
using maya::program::kStreamAllMin;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

namespace {

// An engine's prompt read: its chunk sizes (defaults, VRAM clamps, configured ones) and where its read starts
struct Engine {
    const char* name;
    std::vector<int64_t> caps;
    int64_t from;   // rows already in the cache (a reused start), the read is [from, from + tokens)
    int64_t stream_all_min = kStreamAllMin;   // (DeepSeek: 0, every tail evened out as it always was)
};

// The chunks the engine's loop reads: for (a = from; a < end; a += T) T = min(W, end - a)
std::vector<int64_t> read_loop(int64_t from, int64_t tokens, int64_t cap, int64_t sm) {
    const int64_t W = std::max<int64_t>(1, even_chunk(tokens, cap, sm));
    std::vector<int64_t> lens;
    for (int64_t a = from, end = from + tokens; a < end;) {
        const int64_t T = std::min(W, end - a);
        lens.push_back(T);
        a += T;
    }
    return lens;
}

void check_engine(const Engine& e) {
    const int before = failed;
    for (const int64_t cap : e.caps) {
        for (int64_t t = 1; t <= 300000; t += t < 4 * cap ? 7 : 61) {
            const int64_t sm = e.stream_all_min;
            const int64_t c = even_chunk(t, cap, sm);
            CHECK(c == strata::program::prefill_plan::even_chunk(t, cap, sm));   // QFN's rule
            const int64_t n = (t + cap - 1) / cap;
            CHECK(c > 0 && c <= cap);
            CHECK((t + c - 1) / c == n);                                     // the same number of passes
            CHECK(cap % 256 != 0 || c % 256 == 0);                           // on the tile
            const int64_t tail = t - (n - 1) * cap;
            if (n > 1 && tail < sm) CHECK(c == cap);                         // a light tail stays as it was
            if (c < std::min(cap, (t + 255) / 256 * 256)) CHECK(t - (n - 1) * c >= sm);
            // evened out: the last chunk within a tile (and the cap's rounding) of the others
            if (n > 1 && tail >= sm && cap % 256 == 0) CHECK(c - (t - (n - 1) * c) < 256 * n);
            const std::vector<int64_t> lens = read_loop(e.from, t, cap, sm);
            CHECK((int64_t) lens.size() == n);
            int64_t sum = 0;
            for (size_t k = 0; k < lens.size(); ++k) {
                CHECK(lens[k] >= 1 && lens[k] <= c);
                if (k + 1 < lens.size()) CHECK(lens[k] == c);                // equal but the last
                sum += lens[k];
            }
            CHECK(sum == t);                                                 // every token once, in order
        }
    }
    std::printf("  %-6s %s\n", e.name, failed == before ? "ok" : "FAILED");
}

}  // namespace

int main() {
    // fixed values (QFN's prefill_plan_test cases and the probe's read)
    CHECK(even_chunk(0, 14336) == 0 && even_chunk(-5, 14336) == 0 && even_chunk(100, 0) == 0);
    CHECK(even_chunk(2000, 14336) == 2048 && even_chunk(14336, 14336) == 14336);
    CHECK(even_chunk(60006, 14336) == 12032);   // 4 x 12,032 + 11,878, not 4 x 14,336 + 2,662
    CHECK(even_chunk(60006, 8192) == 7680);     // 7 x 7,680 + 6,246, not 7 x 8,192 + 2,662
    CHECK(even_chunk(60006, 4096) == 4096);     // rounds back up to the cap
    CHECK(even_chunk(60006, 2048) == 2048);     // a 614-token tail: light, kept
    CHECK(even_chunk(14337, 14336) == 14336);   // one token past: kept
    CHECK(even_chunk(15361, 14336) == 7936);    // 7,936 + 7,425, not 14,336 + 1,025
    CHECK(even_chunk(60006, 14336, 4096) == 14336 && even_chunk(60006, 14336, 2048) == 12032);

    const std::vector<Engine> engines = {
        {"GLM", {8192, 4096, 2048, 1024, 14080}, 0},       // Tc = the parts' T_bound
        {"DS4", {16384, 8192, 4096, 2048, 1000, 256}, 0, 0},   // --prefill-chunk, its halved fallbacks
        {"MM3", {4096, 2048, 512}, 1500},                  // after a reused start
        {"IK2", {2048, 4096, 1536}, 777},                  // the serve segment [s0, s1)
        {"Ling", {8192, 2048, 1024, 512, 256, 128}, 0},    // B_max and its VRAM clamps
        {"Hy4", {4096, 2048, 300}, 2049},                  // the body after `from`
    };
    for (const Engine& e : engines) check_engine(e);

    std::printf("%s\n", failed ? "prompt_chunks_test: FAILED" : "prompt_chunks_test: ok");
    return failed ? 1 : 0;
}
