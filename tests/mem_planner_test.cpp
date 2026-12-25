// @rule CTX-3
// @rule CTX-7
// @rule CTX-8
// tests/mem_planner_test.cpp - the pure mem::Planner's tests (PLAN-migration P2 item 8; CTX-3, CTX-3a, MEM-4;
// the fixtures carry the live configs as they are NOW, PLAN-p2-planner-report):
// the arithmetic's unit checks and the plan's table test - the four production configs (mangonel 4xT4 16x1M,
// mortar 9070 XT 2x1M, Paul P40 2x512K, the Mac 2x512K) as fixtures in tests/fixtures/mem_planner/, their
// verdicts and numbers pinned.  No GPU: the planner is pure arithmetic over machine facts, and every figure here is a
// byte count.  The unit cases include ARCH 5.2's own three: the 8 x 1M config on a fake 8 GB GPU + 16 GB RAM
// host rejected with its numbers, the asymmetric two-node host rejected for the full node, and the fake ROCm
// host with TTM 49 GB rejecting 60 GB of pinned K/V.
#include "saguaro/mem/planner.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace mp = saguaro::mem;

static int fails = 0;
static long checks = 0;
#define CHECK(x)                                                                             \
    do {                                                                                     \
        ++checks;                                                                            \
        if (!(x)) std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #x), ++fails;  \
    } while (0)

namespace {

using namespace mp;

const uint64_t KiB = 1024ull;
const uint64_t MiB = 1024ull * 1024ull;
const uint64_t GiB = 1024ull * 1024ull * 1024ull;

/// A demand with the shape the production fixtures carry (Qwen4-35B-A3B UD-Q4_K_XL's figures), overridable.
ModelDemand demand(uint64_t weights_must, uint64_t experts, uint64_t kv_per_token,
                   uint64_t resident = 32768, uint64_t overhead_device = 0, uint64_t vision = 0) {
    ModelDemand d;
    d.weights_must_bytes = weights_must;
    d.expert_bytes = experts;
    d.kv_bytes_per_token = kv_per_token;
    d.kv_resident_cells = resident;
    d.overhead_device_bytes = overhead_device;
    d.vision_loan_bytes = vision;
    return d;
}

PlanConfig config(uint64_t max_context, uint64_t parallel, uint64_t g = 0) {
    PlanConfig c;
    c.max_context = max_context;
    c.parallel = parallel;
    c.full_context_conversations = g;
    return c;
}

MachineFacts discrete(std::vector<uint64_t> vrams, std::vector<long> nodes, uint64_t ram,
                      std::vector<uint64_t> node_bytes = {}, uint64_t ttm = 0, uint64_t cgroup = 0) {
    MachineFacts f;
    for (size_t i = 0; i < vrams.size(); ++i)
        f.devices.push_back({vrams[i], nodes.empty() ? -1 : nodes[i]});
    f.ram_bytes = ram;
    f.node_bytes = std::move(node_bytes);
    f.ttm_pinned_limit_bytes = ttm;
    f.cgroup_limit_bytes = cgroup;
    return f;
}

bool load_fixture(const char* name, MachineFacts& f, ModelDemand& d, PlanConfig& c, std::string& err) {
    const std::string path = std::string("tests/fixtures/mem_planner/") + name + ".txt";
    std::ifstream in(path);
    if (!in) {
        err = "cannot open " + path + " (the test runs from the source root; ctest sets it)";
        return false;
    }
    return mp::parse(in, f, d, c, err);
}

}  // namespace

int main() {
    // ---- the helpers' arithmetic --------------------------------------------------------
    {
        CHECK(mp::sub_sat(5, 3) == 2);
        CHECK(mp::sub_sat(3, 5) == 0);
        CHECK(mp::sub_sat(4, 4) == 0);
        // mul_div: exact where the product fits, the limb path where it does not, saturation past it
        CHECK(planner_detail::mul_div(6, 7, 5) == 8);
        CHECK(planner_detail::mul_div(42, 1, 42) == 1);
        CHECK(planner_detail::mul_div(GiB, GiB, GiB) == GiB);
        CHECK(planner_detail::mul_div(1ull << 40, 1ull << 40, 1ull << 30) == (1ull << 50));
        CHECK(planner_detail::mul_div(1ull << 63, 1ull << 63, 1) == ~0ull);   // the quotient would not fit
        CHECK(planner_detail::mul_div(5, 5, 0) == ~0ull);                     // m == 0
        CHECK(planner_detail::mul_div(1, 1, (1ull << 62) + 1) == ~0ull);      // m past 2^62
        // cross-check against exact small arithmetic: every a*b < 2^53 is exact in the reference too
        bool small_ok = true;
        for (uint64_t a = 1; a <= 50 && small_ok; ++a)
            for (uint64_t b = 1; b <= 50; ++b)
                for (uint64_t m = 1; m <= 97; ++m)
                    if (planner_detail::mul_div(a, b, m) != (a * b) / m) small_ok = false;
        CHECK(small_ok);
        // the node-share split: the shares sum to the whole (the last node takes what is left)
        const uint64_t hc = 242558278042ull;  // mangonel's host capacity
        const uint64_t s0 = planner_detail::mul_div(hc, 134754598912ull, 269509197824ull);
        CHECK(s0 == 121279139021ull);
        CHECK(hc - s0 == 121279139021ull);
    }
    {
        const auto s = planner_detail::even_split(10, 3);
        CHECK(s.size() == 3 && s[0] == 4 && s[1] == 3 && s[2] == 3);
        const auto z = planner_detail::even_split(0, 4);
        CHECK(z.size() == 4 && z[0] == 0 && z[3] == 0);
        const auto o = planner_detail::even_split(7, 1);
        CHECK(o.size() == 1 && o[0] == 7);
        uint64_t sum = 0;
        for (uint64_t v : s) sum += v;
        CHECK(sum == 10);
    }

    // ---- CTX-3's own example (ARCH 5.2's first test): 8 x 1M on a fake 8 GB GPU + 16 GB RAM host ----
    {
        // the K/V alone is ~84 GiB of pinned RAM against the 12 GiB the host reserve leaves - invalid, and the
        // card alone would have fit it (the refusal is the host's, with its numbers)
        const auto f = discrete({8 * GiB}, {0}, 16 * GiB);
        const auto d = demand(1 * GiB, 0, 10560);
        const auto c = config(1048576, 8, 8);
        const auto r = plan(f, d, c);
        CHECK(!r.valid);
        CHECK(r.g == 8);
        CHECK(r.kv_total == 88583700480ull);            // 8 x 1048576 x 10560
        CHECK(r.kv_window == 2768240640ull);            // 8 x 32768 x 10560
        CHECK(r.host_capacity == 12884901888ull);       // 16 GiB - max(4 GiB, 10 %) = 16 - 4
        CHECK(r.pinned_need == r.kv_total);
        CHECK(r.shortfall == 75698798592ull);           // 88583700480 - 12884901888
        CHECK(r.largest_term == "node 0");              // the one node is the host here
        CHECK(r.devices.size() == 1 && r.devices[0].ok);  // the card alone fits its must + window
        CHECK(r.devices[0].need == 3841982464ull);     // 1 GiB weights + the window
        // the suggestions (CTX-3: lower G, lower context, or both), and they are maximal.  The pair: the
        // products 2 x 610080, 3 x 406720, ... 8 x 152520 are all 1220160 - the tie goes to the larger G.
        CHECK(r.suggestions.max_g == 1);
        CHECK(r.suggestions.max_context == 152520);
        CHECK(r.suggestions.pair_g == 8 && r.suggestions.pair_context == 152520);
        CHECK(plan(f, d, config(152520, 8, 8)).valid);
        CHECK(!plan(f, d, config(152521, 8, 8)).valid);
        CHECK(plan(f, d, config(1048576, 1, 1)).valid);
        CHECK(!plan(f, d, config(1048576, 2, 2)).valid);
        CHECK(plan(f, d, config(152520, 8, 8)).valid);
        CHECK(8ull * 152520ull <= 8ull * 1048576ull);  // the pair's product stays under the request's
    }

    // ---- CTX-3a's asymmetric two-node host (ARCH 5.2's second test): only node 1 is full ----
    {
        // 2 cards of 8 GiB, one per node; 9 GiB of RAM over nodes {8 GiB, 1 GiB}: node 1 keeps 596523236 B
        // after the reserve.  2 x 128K of K/V splits over the two cards, so node 1 is asked for 1384120320 B -
        // rejected for node 1, while node 0, the pinned total and both cards are fine.
        const auto f = discrete({8 * GiB, 8 * GiB}, {0, 1}, 9 * GiB, {8 * GiB, 1 * GiB});
        const auto d = demand(0, 0, 10560);
        const auto c = config(131072, 2, 2);
        const auto r = plan(f, d, c);
        CHECK(!r.valid);
        CHECK(r.nodes.size() == 2);
        CHECK(r.nodes[0].capacity == 4772185884ull);   // (9 GiB - 4 GiB) x 8/9
        CHECK(r.nodes[1].capacity == 596523236ull);    // the rest
        CHECK(r.nodes[0].ok && !r.nodes[1].ok);
        CHECK(r.nodes[1].guarantee == 1384120320ull);  // half the pinned K/V
        CHECK(r.shortfall == 787597084ull);            // 1384120320 - 596523236
        CHECK(r.largest_term == "node 1");
        CHECK(r.pinned_need == 2768240640ull && r.pinned_need <= r.host_pinned_capacity);
        // the suggestions: even ONE conversation's split K/V overflows node 1, so no G helps at this context;
        // the context that fits node 1 at G=2 is 56488
        CHECK(r.suggestions.max_g == 0);
        CHECK(r.suggestions.max_context == 56488);
        CHECK(plan(f, d, config(56488, 2, 2)).valid);
        CHECK(!plan(f, d, config(56489, 2, 2)).valid);
        CHECK(!plan(f, d, config(131072, 1, 1)).valid);
    }

    // ---- p2-planner L1: ram 0 leaves no proportional node split - a node gets 0, not mul_div's ~0ull ----
    {
        // 2 cards, one per node, ram 0 and every node share 0: node_total is 0, so the share of the room
        // has nothing to divide - each node's capacity is 0 and the node is not ok.  The unguarded mul_div
        // used to return its ~0ull overflow sentinel here, reporting a node of UINT64_MAX and calling it healthy.
        const auto f = discrete({8 * GiB, 8 * GiB}, {0, 1}, 0, {0, 0});
        const auto d = demand(0, 0, 10560);
        const auto c = config(131072, 2, 2);
        const auto r = plan(f, d, c);
        CHECK(!r.valid);
        CHECK(r.nodes.size() == 2);
        CHECK(r.nodes[0].capacity == 0 && r.nodes[1].capacity == 0);
        CHECK(!r.nodes[0].ok && !r.nodes[1].ok);
    }

    // ---- CTX-3a's ROCm TTM (ARCH 5.2's third test): TTM 49 GB rejects 60 GB of pinned K/V ----
    {
        // 4 x 1M at 15360 B/token is exactly 60 GiB of pinned K/V; the host has 128 GiB (115.2 after the
        // reserve) but ROCm's pages_limit caps the pinned kind at 49 GiB - the TTM line is what rejects it.
        const auto f = discrete({16 * GiB}, {0}, 128 * GiB, {}, 49 * GiB);
        const auto d = demand(0, 0, 15360);
        const auto c = config(1048576, 4, 4);
        const auto r = plan(f, d, c);
        CHECK(!r.valid);
        CHECK(r.kv_total == 64424509440ull);           // 60 GiB exactly
        CHECK(r.host_capacity == 123695058125ull);     // 128 GiB - floor(10 %)
        CHECK(r.host_pinned_capacity == 52613349376ull);  // min(host, TTM 49 GiB)
        CHECK(r.devices[0].ok);                        // the card fits its window
        CHECK(r.nodes[0].ok);                          // the node fits the pinned total
        CHECK(r.largest_term == "pinned total");
        CHECK(r.shortfall == 11811160064ull);          // 64424509440 - 52613349376
        // without the TTM line the same plan is valid - the limit is the refusal's cause
        const auto f2 = discrete({16 * GiB}, {0}, 128 * GiB);
        CHECK(plan(f2, d, c).valid);
    }

    // ---- rocm-pressure-swap: the TTM line keeps its margin for the other programs' GTT ----
    {
        // 3 x 1M at 15360 B/token = 45 GiB of pinned K/V under TTM 49 GiB: valid on the plain limit, but the
        // 3 GiB margin (49/16) shared mode keeps free under the limit leaves 45.9 GiB - and 4 GiB of margin
        // makes it SHORT: the plan reports it (nothing is refused for it at load, the report is the rule)
        auto f = discrete({16 * GiB}, {0}, 128 * GiB, {}, 49 * GiB);
        const auto d = demand(0, 0, 15360);
        const auto c = config(1048576, 3, 3);
        CHECK(plan(f, d, c).valid);
        CHECK(plan(f, d, c).host_pinned_capacity == 49 * GiB);   // no margin set: the plain limit, as before
        f.ttm_margin_bytes = 49 * GiB / 16;
        const auto r = plan(f, d, c);
        CHECK(r.host_pinned_capacity == 49 * GiB - 49 * GiB / 16);
        CHECK(r.valid);
        f.ttm_margin_bytes = 4 * GiB;
        const auto r2 = plan(f, d, c);
        CHECK(r2.host_pinned_capacity == 45 * GiB);
        f.ttm_margin_bytes = 4 * GiB + 1;
        CHECK(!plan(f, d, c).valid);
        CHECK(plan(f, d, c).largest_term == "pinned total");
    }

    // ---- CTX-3a's Metal capacity: the min of the three terms, the wired limit binding when raised ----
    {
        MachineFacts f;
        f.ram_bytes = 64 * GiB;
        MetalFacts m;
        m.pool_bytes = 64 * GiB;
        m.os_allowance_bytes = 4 * GiB;
        m.recommended_max_working_set_bytes = 48 * GiB;
        m.wired_limit_bytes = 20 * GiB;   // raised: it binds
        f.metal = m;
        const auto d = demand(8 * GiB, 0, 13600);
        const auto c = config(1048576, 1, 1);
        const auto r = plan(f, d, c);
        CHECK(r.unified);
        CHECK(r.unified_capacity == 20 * GiB);         // min(60, 48, 20)
        CHECK(r.kv_total == 14260633600ull);
        CHECK(!r.valid);
        CHECK(r.devices.size() == 1 && r.devices[0].need == 22850568192ull);  // 8 GiB + the K/V, counted once
        CHECK(r.shortfall == 1375731712ull);
        CHECK(r.largest_term == "unified K/V");
        // not raised: the term does not bind, the working-set size does - and the plan is valid
        f.metal->wired_limit_bytes = 0;
        const auto r2 = plan(f, d, c);
        CHECK(r2.unified_capacity == 48 * GiB);
        CHECK(r2.valid);
        // the OS allowance comes off the pool first
        f.metal->recommended_max_working_set_bytes = 0;
        const auto r3 = plan(f, d, c);
        CHECK(r3.unified_capacity == 60 * GiB);        // pool - OS allowance
        CHECK(r3.valid);
    }

    // ---- planner-metal-lines (D-046): the engine's footprint cap is the unified pool's fourth term -------
    {
        MachineFacts f;
        f.ram_bytes = 128 * GiB;
        MetalFacts m;
        m.pool_bytes = 128 * GiB;
        m.os_allowance_bytes = 19 * GiB;
        m.recommended_max_working_set_bytes = 96 * GiB;
        m.wired_limit_bytes = 0;
        m.footprint_cap_bytes = 77 * GiB;   // the big-Mac cap: the RAM less the 40% leave (mac_facts.hpp)
        f.metal = m;
        const auto d = demand(8 * GiB, 0, 13600);
        const auto c = config(1048576, 1, 1);
        const auto r = plan(f, d, c);
        CHECK(r.unified);
        CHECK(r.unified_capacity == 77 * GiB);         // min(128-19, 96, 77): the cap binds
        // not read: the term does not bind (the pre-planner-metal-lines facts, unchanged)
        f.metal->footprint_cap_bytes = 0;
        CHECK(plan(f, d, c).unified_capacity == 96 * GiB);
        // the fixture parser: the optional fifth figure, and its absence (the fixtures as they are)
        {
            std::istringstream s5("metal 34359738368 7516192768 26843545600 0 26000000000\nmax_context 524288\n");
            MachineFacts f5;
            ModelDemand d5;
            PlanConfig c5;
            std::string err5;
            CHECK(parse(s5, f5, d5, c5, err5));
            CHECK(f5.metal && f5.metal->footprint_cap_bytes == 26000000000ull);
        }
        {
            std::istringstream s4("metal 34359738368 7516192768 26843545600 0\nmax_context 524288\n");
            MachineFacts f4;
            ModelDemand d4;
            PlanConfig c4;
            std::string err4;
            CHECK(parse(s4, f4, d4, c4, err4));
            CHECK(f4.metal && f4.metal->footprint_cap_bytes == 0);
        }
    }

    // ---- MEM-10: the user caps lower the planner's capacity --------------------------------
    {
        const auto f = discrete({8 * GiB}, {0}, 16 * GiB);
        const auto d = demand(1 * GiB, 0, 10560);
        auto c = config(65536, 1, 1);
        c.vram_cap_mib = {2048};
        c.ram_cap_mib = 1024;
        const auto r = plan(f, d, c);
        CHECK(r.devices[0].capacity == 6 * GiB);       // 8 - the 2 GiB cap
        CHECK(r.host_capacity == 11 * GiB);            // 16 - 4 (reserve) - 1 (cap)
        CHECK(r.valid);
        c.vram_cap_mib = {7};                          // a cap that barely cuts: the card's room less 7 MiB
        const auto r2 = plan(f, d, c);
        CHECK(r2.devices[0].capacity == 8 * GiB - 7 * MiB);
        CHECK(r2.valid);
    }

    // ---- D-031: the vision tower's peak loan is counted inside the guarantee, on the card that lends ----
    {
        const auto f = discrete({8 * GiB}, {0}, 16 * GiB);
        const auto d = demand(1 * GiB, 0, 10560, 32768, 0, 1 * GiB);
        const auto r = plan(f, d, config(32768, 1, 1));
        CHECK(r.vision_loan == 1 * GiB);
        CHECK(r.devices[0].must == 2 * GiB);           // the weights + the loan
        CHECK(r.valid);
    }

    // ---- the G default and the window's cap ------------------------------------------------
    {
        const auto f = discrete({8 * GiB}, {0}, 16 * GiB);
        const auto d = demand(0, 0, 10560);
        const auto r = plan(f, d, config(32768, 3, 0));  // full_context_conversations unset: G = parallel
        CHECK(r.g == 3);
        CHECK(r.kv_total == 3ull * 32768ull * 10560ull);
        // a resident window past the context is capped at the context
        const auto d2 = demand(0, 0, 10560, 65536);
        const auto r2 = plan(f, d2, config(32768, 1, 1));
        CHECK(r2.kv_window == r2.kv_total);
        CHECK(r2.kv_window == 32768ull * 10560ull);
    }

    // ---- the K/V reservation the engine makes at load (PLAN-p2-planner-report's fix) -------------------
    // The engine carves one session slot per batch conversation beside the main one and rounds each slot's
    // context up to its cell count; the pool counts that reservation, so the verdict matches the engine's
    // load line.  The slack-0 default is the plain G x context count every check above uses.
    {
        const auto f = discrete({8 * GiB}, {0}, 16 * GiB);
        auto d = demand(0, 0, 10560);
        d.kv_slot_slack = 1;   // the main session beside the --batch slots (generate.cpp)
        d.kv_cell_slack = 128;  // the Metal window's MAXC_ = (ctx+64)/4*4+64: +128 cells at 512K
        const auto r = plan(f, d, config(524288, 2, 2));
        CHECK(r.kv_slots == 3 && r.kv_cells == 524416);
        CHECK(r.kv_total == 16613498880ull);   // 3 x 524416 x 10560
        CHECK(r.kv_window == 1038090240ull);   // 3 x 32768 x 10560
        // Paul's shape, the plan's witness: the planner's 17.02 GiB = 3 x 524288 x 11616, the engine's
        // reservation (G + 1) slots x context x (10 QSA layers + the MTP drafter) x 1056 bytes
        auto d2 = demand(0, 0, 11616);
        d2.kv_slot_slack = 1;
        const auto r2 = plan(f, d2, config(524288, 2, 2));
        CHECK(r2.kv_total == 18270388224ull);   // 3 x 524288 x 11616
        CHECK(planner_detail::gib(r2.kv_total) == "17.02 GiB");
        // the resident window is capped at the slot's cell count, which the slack can round past the context
        auto d3 = demand(0, 0, 10560, 524400);
        d3.kv_slot_slack = 1;
        d3.kv_cell_slack = 128;
        const auto r3 = plan(f, d3, config(524288, 2, 2));
        CHECK(r3.kv_window == 3ull * 524400ull * 10560ull);
        // slack 0: the plain count, unchanged (the guarantee CTX-3 names)
        const auto r4 = plan(f, demand(0, 0, 10560), config(524288, 2, 2));
        CHECK(r4.kv_slots == 2 && r4.kv_cells == 524288);
        CHECK(r4.kv_total == 2ull * 524288ull * 10560ull);
    }

    // ---- D-019: the cgroup limit is the room when it is the smaller -------------------------
    {
        const auto f = discrete({8 * GiB}, {0}, 64 * GiB, {}, 0, 8 * GiB);
        const auto d = demand(0, 0, 10560);
        const auto r = plan(f, d, config(32768, 1, 1));
        CHECK(r.host_capacity == 4 * GiB);            // 8 GiB cgroup - max(4 GiB, 10 %)
        CHECK(r.valid);
    }

    // ---- the fixture parser ----------------------------------------------------------------
    {
        std::istringstream ok(
            "# a comment\n"
            "\n"
            "device 8589934592 0\n"
            "ram 17179869184\n"
            "max_context 32768\n"
            "parallel 2\n"
            "conversations 1\n"
            "weights_must 1073741824\n"
            "experts 5368709120\n"
            "kv_bytes_per_token 10560\n"
            "kv_resident_cells 32768\n"
            "kv_slot_slack 1\n"
            "kv_cell_slack 128\n"
            "overhead_device 0\n");
        MachineFacts f;
        ModelDemand d;
        PlanConfig c;
        std::string err;
        CHECK(parse(ok, f, d, c, err));
        CHECK(err.empty());
        CHECK(f.devices.size() == 1 && f.devices[0].vram_bytes == 8 * GiB && f.devices[0].node == 0);
        CHECK(f.ram_bytes == 16 * GiB);
        CHECK(c.max_context == 32768 && c.parallel == 2 && c.full_context_conversations == 1);
        CHECK(d.weights_must_bytes == 1 * GiB && d.expert_bytes == 5 * GiB);
        CHECK(d.kv_bytes_per_token == 10560 && d.kv_resident_cells == 32768);
        CHECK(d.kv_slot_slack == 1 && d.kv_cell_slack == 128);
        auto bad = [&](const std::string& text, const char* want) {
            std::istringstream s(text);
            MachineFacts bf;
            ModelDemand bd;
            PlanConfig bc;
            std::string be;
            if (parse(s, bf, bd, bc, be)) return false;
            return be.find(want) != std::string::npos;
        };
        CHECK(bad("device 1\nram 2\nmax_context 3\nbogus 4\n", "unknown key"));
        CHECK(bad("device 1\nram 2\n", "max_context"));
        CHECK(bad("ram 17179869184\nmax_context 32768\n", "no device lines"));
        CHECK(bad("device 1\nram 2\nnode 3\nmax_context 4\n", "exceed ram"));
        CHECK(bad("device 1 2\nram 2\nnode 2\nmax_context 4\n", "past the node list"));
        CHECK(bad("device 1\nmax_context 4\nweights_must\n", "needs a value"));
    }

    // ---- the table test: the four production configs as fixtures (PLAN-p2-planner-report) ----
    // Each fixture gets its own facts/demand/config: parse() fills the structs, and a reused one would
    // accumulate the previous fixture's devices.  The fixtures carry the live configs' own figures
    // (mangonel's: the manager's read-only copy beside them) and the reservation the engine makes at load:
    // (G + 1) slots x context x 11616 B/token on the CUDA hosts, 3 x 524416 x 15636 on the Mac (its note).
    {
        // mangonel: 4x T4 15 GiB, 251 GiB RAM, 2+2 sockets, 16 x 1M (the live config: parallel 16,
        // --vram-reserve-mib 512, --mtp) - VALID, every expert in VRAM
        MachineFacts f;
        ModelDemand d;
        PlanConfig c;
        std::string err;
        CHECK(load_fixture("mangonel", f, d, c, err));
        CHECK(err.empty());
        {
            const auto r = plan(f, d, c);
            CHECK(r.valid);
            CHECK(r.g == 16 && r.max_context == 1048576);
            CHECK(r.kv_slots == 17 && r.kv_cells == 1048576);   // (G + 1) slots, the context's own cells
            CHECK(r.kv_total == 207064399872ull);        // 17 x 1048576 x 11616 = 192.84 GiB
            CHECK(r.kv_window == 6470762496ull);         // 17 x 32768 x 11616
            CHECK(r.weights_must == 1407835755ull);
            CHECK(r.expert_bytes == 23311270389ull);
            CHECK(r.host_capacity == 242558278042ull);   // 251 GiB - floor(10 %) = 225.90 GiB
            CHECK(r.host_pinned_capacity == r.host_capacity);   // NVIDIA: no TTM
            CHECK(r.devices.size() == 4);
            for (const auto& dl : r.devices) {
                CHECK(dl.ok);
                CHECK(dl.capacity == 14066017894ull);    // 15 GiB - the 1.90 GiB named overheads
            }
            CHECK(r.devices[0].must == 351958939ull);    // the even split of the weights (the first three +1)
            CHECK(r.devices[3].must == 351958938ull);
            CHECK(r.nodes.size() == 2);
            for (const auto& nl : r.nodes) {
                CHECK(nl.ok);
                CHECK(nl.capacity == 121279139021ull);   // the node's half of the host capacity
                CHECK(nl.guarantee == 103532199936ull);  // the two cards on it: half the pinned K/V each pair
            }
            CHECK(r.expert_vram == 23311270389ull);      // every expert in VRAM - the fit table's 4x T4 "VRAM"
            CHECK(r.expert_ram == 0 && r.expert_ssd == 0);
            CHECK(r.shortfall == 0);
        }

        // mortar: RX 9070 XT 16 GiB, 96 GiB RAM, TTM 49 GB, 2 x 1M (--vram-reserve-mib 512 since 12-16) -
        // VALID, experts VRAM + RAM tier
        {
            MachineFacts f2;
            ModelDemand d2;
            PlanConfig c2;
            std::string err2;
            CHECK(load_fixture("mortar", f2, d2, c2, err2));
            CHECK(err2.empty());
            const auto rm = plan(f2, d2, c2);
            CHECK(rm.valid);
            CHECK(rm.g == 2 && rm.max_context == 1048576);
            CHECK(rm.kv_slots == 3 && rm.kv_cells == 1048576);
            CHECK(rm.kv_total == 36540776448ull);        // 3 x 1048576 x 11616 = 34.03 GiB
            CHECK(rm.host_capacity == 92771293594ull);   // 96 GiB - max(4 GiB, 9.6 GiB) = 86.40 GiB
            CHECK(rm.host_pinned_capacity == 49000000000ull);   // the TTM line binds below the host
            CHECK(rm.devices.size() == 1 && rm.devices[0].ok);
            CHECK(rm.devices[0].capacity == 15139759718ull);    // 16 GiB - the overheads
            CHECK(rm.devices[0].need == 2549735019ull);         // the weights + the window
            CHECK(rm.nodes.size() == 1 && rm.nodes[0].ok);
            CHECK(rm.nodes[0].guarantee == 36540776448ull);
            CHECK(rm.expert_vram == 12590024699ull);      // what the card leaves after the guarantee
            CHECK(rm.expert_ram == 10721245690ull);       // the pinned tier up to the TTM-bound room
            CHECK(rm.expert_ssd == 0);
            CHECK(rm.expert_vram + rm.expert_ram + rm.expert_ssd == rm.expert_bytes);
        }

        // Paul: Tesla P40 24 GiB, 31 GiB RAM, 2 x 512K - VALID; the plan's witness: the planner's 17.02 GiB
        {
            MachineFacts f3;
            ModelDemand d3;
            PlanConfig c3;
            std::string err3;
            CHECK(load_fixture("paul", f3, d3, c3, err3));
            CHECK(err3.empty());
            const auto rp = plan(f3, d3, c3);
            CHECK(rp.valid);
            CHECK(rp.g == 2 && rp.max_context == 524288);
            CHECK(rp.kv_slots == 3 && rp.kv_cells == 524288);
            CHECK(rp.kv_total == 18270388224ull);         // 3 x 524288 x 11616 - the plan's 17.02 GiB
            CHECK(planner_detail::gib(rp.kv_total) == "17.02 GiB");
            CHECK(rp.host_capacity == 28991029248ull);    // 31 GiB - the 4 GiB floor = 27.00 GiB
            CHECK(rp.host_pinned_capacity == rp.host_capacity);
            CHECK(rp.devices.size() == 1 && rp.devices[0].ok);
            CHECK(rp.devices[0].capacity == 23532562022ull);    // 24 GiB - the overheads
            CHECK(rp.nodes.size() == 1 && rp.nodes[0].ok);
            CHECK(rp.expert_vram == 20982827003ull);
            CHECK(rp.expert_ram == 2328443386ull);
            CHECK(rp.expert_ssd == 0);
            CHECK(rp.expert_vram + rp.expert_ram + rp.expert_ssd == rp.expert_bytes);
        }

        // the Mac: M2 Max 32 GB unified, 25.00 GiB working set, 2 x 512K - OVER-ALLOCATED: the engine's own
        // load line (3 slots x 524416 cells = 24.6 GB) exceeds the footprint cap, so the verdict is invalid -
        // flagged, not refused (ref/DECISIONS-ken-p3.md's CHANGE: the weights + minimum working set fit)
        {
            MachineFacts f4;
            ModelDemand d4;
            PlanConfig c4;
            std::string err4;
            CHECK(load_fixture("mac", f4, d4, c4, err4));
            CHECK(err4.empty());
            const auto ra = plan(f4, d4, c4);
            CHECK(!ra.valid);
            CHECK(ra.unified);
            CHECK(ra.g == 2 && ra.max_context == 524288);
            CHECK(ra.kv_slots == 3 && ra.kv_cells == 524416);   // the note's shape: (G + 1) x MAXC_
            CHECK(ra.kv_total == 24599305728ull);        // 3 x 524416 x 15636 = 22.91 GiB = 24.60 GB - the note
            CHECK(ra.unified_capacity == 26843545600ull); // min(32 - 7, 25.0) GiB = the note's 26.8 GB cap
            CHECK(ra.devices.size() == 1);
            CHECK(ra.devices[0].must == 4629061227ull);  // the weights + the 3.00 GiB --reserve-gib
            CHECK(ra.devices[0].need == 29228366955ull);
            CHECK(ra.shortfall == 2384821355ull);        // 2.22 GiB over
            CHECK(ra.largest_term == "unified K/V");
            CHECK(ra.expert_vram == 0 && ra.expert_ram == 0);
            CHECK(ra.expert_ssd == 23311270389ull);      // every expert streams from the SSD
            // the suggestions, and they are maximal: 473447 fits 2 conversations, 473448 does not
            CHECK(ra.suggestions.max_g == 1);
            CHECK(ra.suggestions.max_context == 473447);
            CHECK(ra.suggestions.pair_g == 2 && ra.suggestions.pair_context == 473447);
            PlanConfig c5 = c4;
            c5.max_context = 473447;
            CHECK(plan(f4, d4, c5).valid);
            c5.max_context = 473448;
            CHECK(!plan(f4, d4, c5).valid);
            c5.max_context = 524288;
            c5.full_context_conversations = 1;
            CHECK(plan(f4, d4, c5).valid);
        }
    }

    // ---- the machine-readable form carries the verdict (P3's --update reads it, CTX-8/D-033) ----
    {
        const auto f = discrete({8 * GiB}, {0}, 16 * GiB);
        const auto d = demand(1 * GiB, 0, 10560);
        const auto r = plan(f, d, config(1048576, 8, 8));
        const std::string j = to_json(r);
        CHECK(j.find("\"valid\":false") != std::string::npos);
        CHECK(j.find("\"shortfall_bytes\":75698798592") != std::string::npos);
        CHECK(j.find("\"max_context\":152520") != std::string::npos);
        CHECK(j.find("\"largest_term\":\"node 0\"") != std::string::npos);
        CHECK(to_string(r).find("VERDICT: invalid") != std::string::npos);
        // p3-force UPDATE 1 (CTX-7, D-041): an over-allocated plan carries the report - the verdict's companion,
        // never a refusal
        CHECK(j.find("\"overallocated\":true") != std::string::npos);
        CHECK(j.find("\"pin_failed\"") == std::string::npos);   // the pin check arrives with p3-memory-modes
        CHECK(j.find("\"configured\":{\"g\":8,\"context\":1048576}") != std::string::npos);
        CHECK(r.configured.g == 8 && r.configured.context == 1048576);
    }

    // ---- devices[].must_bytes: the card's MUST-STAY part, the figure the server's card-room wait reads ----
    // (PLAN-wait-for-card-real step 2, MEM-9 / D-038).  need_bytes is must + the resident K/V window and
    // expert_vram_bytes is what the room left for the experts, so neither is a figure a healthy machine can be
    // waited on: the wait compares must_bytes with the card's free memory.  Additive - every other field stands.
    {
        const auto f = discrete({24 * GiB}, {0}, 64 * GiB);
        const auto d = demand(6 * GiB, 20 * GiB, 10560, /*resident=*/ 32768, /*overhead_device=*/ 512 * MiB,
                              /*vision=*/ 1 * GiB);
        const auto r = plan(f, d, config(65536, 4, 0));
        CHECK(r.devices.size() == 1);
        const DeviceLine& dl = r.devices[0];
        CHECK(dl.must == 6 * GiB + 1 * GiB);                 // the weights' share + the vision loan on card 0
        CHECK(dl.need == dl.must + dl.guarantee);            // and the window rides on top of it
        const std::string j = to_json(r);
        CHECK(j.find("\"must_bytes\":" + std::to_string(dl.must)) != std::string::npos);
        CHECK(j.find("\"need_bytes\":" + std::to_string(dl.need)) != std::string::npos);
        CHECK(j.find("\"have_bytes\":" + std::to_string(dl.have)) != std::string::npos);
        CHECK(j.find("\"expert_vram_bytes\":" + std::to_string(dl.expert_vram)) != std::string::npos);
        CHECK(j.find("\"must_bytes\":") != std::string::npos && j.find("\"must_bytes\":0,") == std::string::npos);
        // the experts are never in the must: they are sized into what the need leaves (r.expert_vram), so a card
        // whose must and window fill it waits for nothing the experts would take back
        CHECK(r.expert_vram > 0 && r.expert_vram <= dl.capacity - dl.need);
        CHECK(dl.must < dl.need && dl.must + dl.guarantee == dl.need);
    }

    // ---- p3-force UPDATE 1 (CTX-7, ARCH 5.2a, D-041): over-allocation reporting - no setting, no forcing ----
    {
        // The over-allocated Mac 2 x 512K (the live fixture since p2-planner-report; was 2 x 1M): the machine
        // guarantees 2 x 473447 (the suggestions' pair), the config asked 2 x 524288, and the shortfall is the one line that
        // fails.  No force_config anywhere: the plan is over-allocated, that is all.
        {
            MachineFacts f;
            ModelDemand d;
            PlanConfig c;
            std::string err;
            CHECK(load_fixture("mac", f, d, c, err));
            CHECK(err.empty());
            const auto r = plan(f, d, c);
            CHECK(!r.valid);
            CHECK(!r.pin_failed);
            CHECK(r.configured.g == 2 && r.configured.context == 524288);
            CHECK(r.guaranteed.g == 2 && r.guaranteed.context == 473447);
            CHECK(r.short_by.size() == 1);
            CHECK(r.short_by[0].where == "unified pool");
            CHECK(r.short_by[0].bytes == 2384821355ull);   // the same figure the shortfall carries
            const std::string line =
                "OVER-ALLOCATED: guaranteed 2 x 473447, configured 2 x 524288, short 2.22 GiB unified pool";
            CHECK(over_allocated_line(r) == line);
            CHECK(to_string(r).find(line) != std::string::npos);   // the table carries the line too
            // planner-metal-lines item 2: the unified table says "unified memory" - the Mac's report never
            // carries the word VRAM (the K/V pool line and the experts line take the word from r.unified)
            CHECK(to_string(r).find("unified memory window") != std::string::npos);
            CHECK(to_string(r).find("->  unified memory ") != std::string::npos);
            CHECK(to_string(r).find("VRAM") == std::string::npos);
            const std::string j = to_json(r);
            CHECK(j.find("\"overallocated\":true") != std::string::npos);
            CHECK(j.find("\"pin_failed\"") == std::string::npos);
            CHECK(j.find("\"configured\":{\"g\":2,\"context\":524288}") != std::string::npos);
            CHECK(j.find("\"guaranteed\":{\"g\":2,\"context\":473447}") != std::string::npos);
            CHECK(j.find("\"short_by\":[{\"where\":\"unified pool\",\"bytes\":2384821355}]") != std::string::npos);
        }
        // The discrete over-allocated case (ARCH 5.2's rejection config): the card fits its weights + window,
        // the node and the pinned total carry the shortfall - one short_by entry per failing line.
        {
            const auto f = discrete({8 * GiB}, {0}, 16 * GiB);
            const auto d = demand(1 * GiB, 0, 10560);
            PlanConfig c = config(1048576, 8, 8);
            const auto r = plan(f, d, c);
            CHECK(!r.valid);
            CHECK(r.short_by.size() == 2);
            CHECK(r.short_by[0].where == "node 0");
            CHECK(r.short_by[0].bytes == 75698798592ull);
            CHECK(r.short_by[1].where == "host");
            CHECK(r.short_by[1].bytes == 75698798592ull);
            CHECK(r.guaranteed.g == 8 && r.guaranteed.context == 152520);   // the pair: 8 x 152520 fits, 8 x 152521 does not
            CHECK(plan(f, d, [&] { PlanConfig c2 = c; c2.max_context = 152520; return c2; }()).valid);
            CHECK(!plan(f, d, [&] { PlanConfig c2 = c; c2.max_context = 152521; return c2; }()).valid);
        }
        // A valid plan: nothing to report - the fields stay at their defaults AND the JSON carries NONE of
        // them: a valid plan's --plan --json bytes are the pre-p3-force's, byte for byte (the N3/REVIEW-RESULT
        // feature-off rule - UPDATE 1 has no setting, so "off" is a valid plan).
        {
            const auto f = discrete({8 * GiB}, {0}, 16 * GiB);
            const auto d = demand(1 * GiB, 0, 10560);
            const auto r = plan(f, d, config(32768, 1, 1));
            CHECK(r.valid);
            CHECK(!r.pin_failed);
            CHECK(r.short_by.empty());
            CHECK(r.guaranteed.g == 0 && r.guaranteed.context == 0);
            CHECK(r.configured.g == 1 && r.configured.context == 32768);   // core() records what the config asked
            const std::string j = to_json(r);
            CHECK(j.find("\"overallocated\"") == std::string::npos);
            CHECK(j.find("\"pin_failed\"") == std::string::npos);
            CHECK(j.find("\"configured\"") == std::string::npos);
            CHECK(j.find("\"guaranteed\"") == std::string::npos);
            CHECK(j.find("\"short_by\"") == std::string::npos);
            CHECK(to_string(r).find("OVER-ALLOCATED") == std::string::npos);
            CHECK(to_string(r).find("PIN FAILED") == std::string::npos);
            // planner-metal-lines item 2: the card table keeps "VRAM", byte for byte (the JSON's keys with it)
            CHECK(to_string(r).find("VRAM window") != std::string::npos);
            CHECK(to_string(r).find("->  VRAM ") != std::string::npos);
            CHECK(j.find("\"vram_bytes\"") != std::string::npos);
        }
        // A failed dedicated pin (the half p3-memory-modes sets; the report shape is ready for it): the plan
        // stays valid, the line says the load runs shared, and the JSON carries pin_failed and not
        // overallocated.
        {
            PlanResult r;
            r.valid = true;
            r.pin_failed = true;
            r.g = 2;
            r.max_context = 816708;
            r.configured = {2, 816708};
            r.guaranteed = {2, 816708};
            const std::string line = "PIN FAILED: guaranteed 2 x 816708, configured 2 x 816708 - running shared";
            CHECK(pin_failed_line(r) == line);
            CHECK(to_string(r).find(line) != std::string::npos);
            const std::string j = to_json(r);
            CHECK(j.find("\"pin_failed\":true") != std::string::npos);
            CHECK(j.find("\"overallocated\"") == std::string::npos);
        }
        // The fixture parser no longer knows force_config: an old fixture naming it is an unknown key (the
        // config-file warning path is the settings code's - settings_file.hpp / tools/settings_schema.py).
        {
            std::istringstream s("device 8589934592\nram 17179869184\nmax_context 32768\nforce_config 1\n");
            MachineFacts f;
            ModelDemand d;
            PlanConfig c;
            std::string err;
            CHECK(!parse(s, f, d, c, err));
            CHECK(err.find("unknown key 'force_config'") != std::string::npos);
        }
        // D-020 / D-041: a failed dedicated pin always continues shared - the dedicated promise is what the
        // failed pin did not lock.
        CHECK(runs_shared(true, "dedicated"));
        CHECK(runs_shared(true, "shared"));
        CHECK(!runs_shared(false, "dedicated"));
        CHECK(runs_shared(false, "shared"));
    }

    if (fails) {
        std::fprintf(stderr, "mem_planner_test: %d of %ld checks FAILED\n", fails, checks);
        return 1;
    }
    std::printf("mem_planner_test: %ld checks OK\n", checks);
    return 0;
}