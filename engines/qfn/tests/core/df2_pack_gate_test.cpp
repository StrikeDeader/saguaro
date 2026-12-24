// tests/core/df2_pack_gate_test.cpp - the DFlash2 drafter's pack gate and the block's geometry arithmetic
// (include/saguaro_qfn/core/df2_pack_gate.hpp): the loader's constraint predicate, conv_stride and the attention's group
// mapping, as pure functions with no GPU.  The Flash-Next (32:8 heads, hidden 2560, inter 7680) and the Qwen4-35B-A3B
// (16:2, 2048, 6144) packs pass; every malformed shape refuses with its own reason; the mapping decodes every group to
// its (KV head, query head) for both.  The tap_split.hpp / df2_head_q4.hpp pattern: a CPU test pins the logic the card
// runs, so the loader's gate and the attention's launch are checked without a model or a GPU.
#include "saguaro_qfn/core/df2_pack_gate.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace pc = strata::core;

static int g_fail = 0;
static void expect(bool ok, const char* what) {
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}
// the gate refuses `g`, and the reason it names contains `substring`
static void expect_refuse(const pc::Df2PackGeometry& g, int ring, const char* substring, const char* what) {
    std::string why;
    const bool ok = pc::df2_pack_gate_ok(g, ring, why);
    if (ok || why.find(substring) == std::string::npos) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s (got ok=%d why=\"%s\", wanted a refusal naming \"%s\")\n", what, (int) ok, why.c_str(), substring);
    }
}

// the two packs' geometry (DESIGN-qwen4-dflash2.md §1).  The vocabulary is representative - the gate checks it is
// positive, not its exact size - and the mask token is the pack's 0.
static pc::Df2PackGeometry flash_next() {
    pc::Df2PackGeometry g;
    g.n = 2560; g.layers = 5; g.q_heads = 32; g.kv_heads = 8; g.head_dim = 128; g.inter = 7680;
    g.group = 16; g.window = 2048; g.rank = 256; g.conv_kernel = 2; g.block = 8; g.top_k = 16;
    g.vocab = 151936; g.mask_token = 0; g.taps = {5, 15, 25, 35, 45};
    return g;
}
static pc::Df2PackGeometry qwen4() {
    pc::Df2PackGeometry g;
    g.n = 2048; g.layers = 5; g.q_heads = 16; g.kv_heads = 2; g.head_dim = 128; g.inter = 6144;
    g.group = 16; g.window = 2048; g.rank = 256; g.conv_kernel = 2; g.block = 8; g.top_k = 16;
    g.vocab = 151936; g.mask_token = 0; g.taps = {19, 23, 27, 31, 35};
    return g;
}

int main() {
    const int kRing = 2064;   // Dflash2Drafter::kRing: the window must leave its 16-slot slack
    std::string why;

    // both packs pass the gate
    expect(pc::df2_pack_gate_ok(flash_next(), kRing, why), "the Flash-Next pack passes the gate");
    expect(pc::df2_pack_gate_ok(qwen4(), kRing, why), "the Qwen4-35B-A3B pack passes the gate");

    // conv_stride: 2 taps x 2 convolutions x (N / group) groups
    expect(pc::df2_conv_stride(2560, 16) == 640, "Flash-Next's conv projection is 640 wide");
    expect(pc::df2_conv_stride(2048, 16) == 512, "Qwen4's conv projection is 512 wide");
    expect(pc::df2_conv_stride(2048, 0) == 0, "a zero group never divides by zero");

    // every gate condition refuses a single-field violation, naming its reason
    {   // the tap list
        auto g = qwen4(); g.taps.clear();
        expect_refuse(g, kRing, "no target tap", "empty taps refuse");
        g = qwen4(); g.taps = {19, 23, 23, 31, 35};
        expect_refuse(g, kRing, "distinct and nonnegative", "duplicate taps refuse");
        g = qwen4(); g.taps = {-1, 23, 27, 31, 35};
        expect_refuse(g, kRing, "distinct and nonnegative", "a negative tap refuses");
    }
    {   // the head dim and the layer count
        auto g = qwen4(); g.head_dim = 64;
        expect_refuse(g, kRing, "head dim", "a 64 head dim refuses");
        g = qwen4(); g.layers = 0;
        expect_refuse(g, kRing, "1..8 layers", "zero layers refuse");
        g = qwen4(); g.layers = 9;
        expect_refuse(g, kRing, "1..8 layers", "nine layers refuse");
    }
    {   // the GQA contract: whole groups of four query heads per KV head
        auto g = qwen4(); g.q_heads = 17;
        expect_refuse(g, kRing, "multiple of four", "query heads that are not a multiple of four refuse");
        g = qwen4(); g.q_heads = 0;
        expect_refuse(g, kRing, "multiple of four", "zero query heads refuse");
        g = qwen4(); g.kv_heads = 0;
        expect_refuse(g, kRing, "multiple of four", "zero KV heads refuse");
        g = qwen4(); g.kv_heads = 3;   // 4 groups over 3 KV heads: not whole
        expect_refuse(g, kRing, "multiple of four", "groups that do not divide whole refuse");
    }
    {   // the head-count guard
        auto g = qwen4(); g.q_heads = 65536; g.kv_heads = 1;   // whole groups, but more than 65535 heads
        expect_refuse(g, kRing, "too many attention heads", "too many heads refuse");
    }
    {   // the GEMM's tiles: hidden and intermediate
        auto g = qwen4(); g.n = 2500;
        expect_refuse(g, kRing, "multiple of 512", "a hidden that is not a multiple of 512 refuses");
        g = qwen4(); g.n = 4096;
        expect_refuse(g, kRing, "512..3072", "a hidden above 3072 refuses");
        g = qwen4(); g.inter = 6000;
        expect_refuse(g, kRing, "multiple of 512", "an intermediate that is not a multiple of 512 refuses");
        g = qwen4(); g.inter = 0;
        expect_refuse(g, kRing, "positive multiple of 512", "a zero intermediate refuses");
    }
    {   // the grouped convolution
        auto g = qwen4(); g.group = 0;
        expect_refuse(g, kRing, "convolution group", "a zero conv group refuses");
        g = qwen4(); g.group = 7;   // does not divide 2048
        expect_refuse(g, kRing, "convolution group", "a conv group that does not divide hidden refuses");
        g = qwen4(); g.group = 1024;   // 2048 / 1024 = 2, so the projection is 8 wide, not a multiple of 16
        expect_refuse(g, kRing, "convolution group", "a conv projection narrower than 16 refuses");
    }
    {   // the window against the ring
        auto g = qwen4(); g.window = 0;
        expect_refuse(g, kRing, "window", "a zero window refuses");
        g = qwen4(); g.window = 2049;   // past kRing - 16
        expect_refuse(g, kRing, "window", "a window past the ring's slack refuses");
    }
    {   // the block, the convolution's taps, the selector
        auto g = qwen4(); g.block = 4;
        expect_refuse(g, kRing, "block must be 8", "a block that is not 8 rows refuses");
        g = qwen4(); g.conv_kernel = 3;
        expect_refuse(g, kRing, "2 taps", "a 3-tap convolution refuses");
        g = qwen4(); g.top_k = 8;
        expect_refuse(g, kRing, "top-k must be 16", "a top-k that is not 16 refuses");
        g = qwen4(); g.rank = 128;
        expect_refuse(g, kRing, "rank must be 256", "a rank that is not 256 refuses");
    }
    {   // the vocabulary and the mask token
        auto g = qwen4(); g.vocab = 0;
        expect_refuse(g, kRing, "vocabulary", "a zero vocabulary refuses");
        g = qwen4(); g.mask_token = 151936;   // == the vocabulary, outside [0, vocab)
        expect_refuse(g, kRing, "mask token", "a mask token at the vocabulary's end refuses");
        g = qwen4(); g.mask_token = -1;
        expect_refuse(g, kRing, "mask token", "a negative mask token refuses");
    }

    // the attention's group mapping decodes every block to its (KV head, query head), for both shapes
    {
        const pc::Df2PackGeometry shapes[2] = {flash_next(), qwen4()};
        for (const pc::Df2PackGeometry& g : shapes) {
            const int groups = pc::df2_groups(g.q_heads);
            const int gpk = pc::df2_groups_per_kv(g.q_heads, g.kv_heads);
            expect(groups * 4 == g.q_heads, "a group is four query heads");
            expect(gpk >= 1 && gpk * g.kv_heads == groups, "the groups divide whole across the KV heads");
            std::vector<int> seen((size_t) g.q_heads, 0), served((size_t) g.kv_heads, 0);
            for (int qgroup = 0; qgroup < groups; ++qgroup) {
                const int kvh = pc::df2_kv_head(qgroup, g.q_heads, g.kv_heads);
                expect(kvh >= 0 && kvh < g.kv_heads, "the KV head is in range");
                expect(kvh == qgroup / gpk, "the KV head is qgroup / groups_per_kv");
                ++served[(size_t) kvh];
                for (int q = 0; q < 4; ++q) {
                    const int head = pc::df2_query_head(qgroup, q);
                    expect(head >= 0 && head < g.q_heads, "the query head is in range");
                    expect(head == qgroup * 4 + q, "the query head is qgroup * 4 + g");
                    ++seen[(size_t) head];
                }
            }
            for (int h = 0; h < g.q_heads; ++h) expect(seen[(size_t) h] == 1, "every query head is read exactly once");
            for (int k = 0; k < g.kv_heads; ++k) expect(served[(size_t) k] == gpk, "every KV head serves exactly groups_per_kv groups");
        }
    }

    // the GQA predicate is the gate's head contract, and the mapping's precondition
    expect(pc::df2_gqa_ok(32, 8) && pc::df2_gqa_ok(16, 2), "both packs satisfy the GQA contract");
    expect(!pc::df2_gqa_ok(33, 8) && !pc::df2_gqa_ok(16, 3) && !pc::df2_gqa_ok(0, 8) && !pc::df2_gqa_ok(16, 0),
           "the GQA contract refuses the malformed");

    if (g_fail == 0) {
        std::printf("df2_pack_gate_test OK\n");
        return 0;
    }
    std::fprintf(stderr, "df2_pack_gate_test: %d failure(s)\n", g_fail);
    return 1;
}