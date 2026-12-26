// models/nemochonk/tests/place_test.cpp - N1.2: the family's placement, pure (nc_place.hpp): the pack's prices
// (the tiny file's tensor bytes add up, the experts per block), exec::choose's answer on the plan's topologies
// mapped to the family's stages (mangonel's 4 x T4 2+2: four stages, P2P within a pair, the host bounce across
// the sockets; mortar's one card; Paul's P40 + GTX 1080: the P40 alone), the cut by priced bytes on Nano's
// shape (every card a block, monotone, the bytes within one block of the room-weighted share, the head on the
// last), explicit cuts and their refusals, the CPU lane's groups per NUMA node, the per-stage memory.
#include "nemochonk/model/nc_place.hpp"
#include "nemochonk/ref/fixture.hpp"

#include <cmath>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>

using namespace nemochonk::model;
namespace ex = saguaro::exec;
namespace loader = nemochonk::loader;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                   \
    do {                                                                \
        ++g_checks;                                                     \
        if (!(c)) {                                                     \
            ++g_fail;                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);   \
            std::fprintf(stderr, __VA_ARGS__);                          \
            std::fprintf(stderr, "\n");                                 \
        }                                                               \
    } while (0)

static ex::DeviceFact card(int id, const char* name, uint64_t gib, int node, int ma, int mi) {
    ex::DeviceFact d;
    d.id = id;
    d.name = name;
    d.vram_bytes = gib << 30;
    d.numa_node = node;
    d.cc_major = ma;
    d.cc_minor = mi;
    return d;
}

static ex::TopologyFacts mangonel() {
    ex::TopologyFacts t;
    for (int i = 0; i < 4; ++i) t.devices.push_back(card(i, "Tesla T4", 15, i / 2, 7, 5));
    t.links.p2p_gbs = {{0, 10.0, 0, 0}, {10.0, 0, 0, 0}, {0, 0, 0, 10.0}, {0, 0, 10.0, 0}};
    return t;
}
static ex::TopologyFacts mortar() {
    ex::TopologyFacts t;
    t.devices.push_back(card(0, "AMD Radeon RX 9070 XT", 16, 0, 12, 1));
    return t;
}
static ex::TopologyFacts paul() {
    ex::TopologyFacts t;
    t.devices.push_back(card(0, "Tesla P40", 24, 0, 6, 1));
    t.devices.push_back(card(1, "NVIDIA GeForce GTX 1080", 8, 0, 6, 1));
    return t;
}

// Nano's shape in prices (section 3): 40 blocks, 8 DSA, 28 shortcut-MoE + 4 dense FFNs, the MTP block; BF16 dense
static NcCosts nano() {
    NcCosts c;
    c.n_trunk = 40;
    const uint64_t expert = 3342336;
    for (int b = 0; b < 40; ++b) {
        NcBlockCost bc;
        bc.block = b;
        bc.mixer = b % 5 == 4 ? 'd' : 'g';
        bc.ffn = b % 5 == 4 ? 'n' : (b % 10 == 0 ? 'd' : 'm');
        bc.dense = bc.mixer == 'g' ? 123000000ull : 57000000ull;
        if (bc.ffn == 'd') bc.dense += 150000000ull;
        if (bc.ffn == 'm') {
            bc.dense += 50000000ull + 12500000ull;
            bc.n_experts = 512;
            bc.expert_bytes = expert;
            bc.experts = expert * 512;
        }
        c.blocks.push_back(bc);
    }
    NcBlockCost m;
    m.block = 40;
    m.mtp = true;
    m.mixer = 'd';
    m.ffn = 'm';
    m.dense = 160000000ull;
    m.n_experts = 512;
    m.expert_bytes = expert;
    m.experts = expert * 512;
    c.blocks.push_back(m);
    c.head = 1610000000ull;
    c.embedding = 1610000000ull;
    return c;
}

static void prices() {
    const loader::Loaded L = loader::load(nemochonk::ref::fixture("tiny-mx.blk.gguf"), "", "", "");
    const NcCosts c = price(L);
    CHECK(c.n_trunk == 7 && c.blocks.size() == 8 && c.blocks.back().mtp, "tiny: %d trunk, %zu blocks", c.n_trunk,
          c.blocks.size());
    uint64_t sum = c.head + c.embedding, all = 0;
    for (const NcBlockCost& b : c.blocks) sum += b.dense + b.experts;
    for (const auto& [n, t] : L.tensors) all += tensor_bytes(*t);
    CHECK(sum == all, "the prices add up: %llu vs the file's %llu", (unsigned long long) sum, (unsigned long long) all);
    int moe = 0;
    for (const NcBlockCost& b : c.blocks)
        if (b.ffn == 'm') {
            ++moe;
            CHECK(b.n_experts == 16 && b.expert_bytes == 6528 && b.experts == 16 * 6528ull,
                  "block %d: %d experts of %llu B", b.block, b.n_experts, (unsigned long long) b.expert_bytes);
        } else {
            CHECK(b.experts == 0 && b.n_experts == 0, "block %d has no routed experts", b.block);
        }
    CHECK(moe == 4, "tiny: %d MoE blocks (3 trunk + the MTP)", moe);
}

static void check_cut(const NcPlacement& p, const NcCosts& c, const std::vector<uint64_t>& rooms, const char* tag) {
    CHECK(p.stages.front().b0 == 0 && p.stages.back().b1 == c.n_trunk, "%s: covers the trunk", tag);
    uint64_t total = c.trunk_bytes() + c.head;
    for (const NcBlockCost& b : c.blocks)
        if (b.mtp) total += b.dense + b.experts;
    double rs = 0;
    for (uint64_t r : rooms) rs += (double) r;
    uint64_t biggest = 0;
    for (const NcBlockCost& b : c.blocks) biggest = std::max<uint64_t>(biggest, b.dense + b.experts);
    for (int s = 0; s < p.n(); ++s) {
        const NcStage& st = p.stages[(size_t) s];
        CHECK(st.b1 > st.b0, "%s: stage %d has blocks", tag, s);
        if (s) CHECK(st.b0 == p.stages[(size_t) s - 1].b1, "%s: stage %d continues", tag, s);
        const NcStageNeed n = stage_need(p, c, s);
        const double share = (double) total * (double) rooms[(size_t) s] / rs;
        const double got = (double) (n.dense + n.experts);
        CHECK(std::abs(got - share) <= 2.0 * (double) biggest, "%s: stage %d holds %.2f GB, its share %.2f GB", tag, s,
              got / 1e9, share / 1e9);
    }
}

static void exec_rows() {
    const NcCosts c = nano();
    loader::Geometry g;
    g.dim = 3072;
    g.n_stream = 3;
    g.n_experts = 512;
    NcPlaceOpts o;
    o.cpus_per_node = {20, 20};
    // ---- mangonel: exec's socket pairs (TP and EP off) cut one card a stage, links P2P / bounce / P2P
    {
        const ex::TopologyFacts t = mangonel();
        const ex::Plan plan = choose_plan(c, g, t);
        CHECK(std::string(plan.rule) == "socket-pairs", "mangonel's rule %s", plan.rule);
        NcPlacement p;
        const std::string why = place(c, plan, t, o, &p);
        CHECK(why.empty(), "mangonel: %s", why.c_str());
        CHECK(p.n() == 4 && p.layout == NcLayout::layer_split, "mangonel: %d stages", p.n());
        if (p.n() == 4) {
            for (int s = 0; s < 4; ++s) CHECK(p.stages[(size_t) s].dev == s, "stage %d on card %d", s, p.stages[(size_t) s].dev);
            CHECK(p.stages[0].handoff == ex::CommKind::Peer && p.stages[1].handoff == ex::CommKind::HostBounce &&
                      p.stages[2].handoff == ex::CommKind::Peer && p.stages[3].handoff == ex::CommKind::None,
                  "mangonel's hand-offs %s %s %s", ex::comm_name(p.stages[0].handoff), ex::comm_name(p.stages[1].handoff),
                  ex::comm_name(p.stages[2].handoff));
            check_cut(p, c, {15ull << 30, 15ull << 30, 15ull << 30, 15ull << 30}, "mangonel");
            CHECK(p.lane.size() == 2 && p.lane[0].node == 0 && p.lane[1].node == 1 && p.lane[0].threads == 19 &&
                      p.lane[0].stages == std::vector<int>({0, 1}) && p.lane[1].stages == std::vector<int>({2, 3}),
                  "mangonel's lane: %zu groups", p.lane.size());
            CHECK(p.stage_of_block(40) == 3 && p.dev_of_block(40) == 3 && p.head_dev() == 3, "the MTP block and the head last");
            CHECK(p.lane_node_of_stage(3) == 1, "stage 3's lane on node 1");
            std::printf("%s\n", to_string(p).c_str());
        }
    }
    // ---- mortar: one card
    {
        const ex::TopologyFacts t = mortar();
        NcPlacement p;
        const std::string why = place(c, choose_plan(c, g, t), t, NcPlaceOpts{{}, {16}, {}, {}, {}}, &p);
        CHECK(why.empty() && p.n() == 1 && p.layout == NcLayout::single && p.stages[0].b1 == 40, "mortar: %s", why.c_str());
        CHECK(p.lane.size() == 1 && p.lane[0].threads == 15, "mortar's lane");
        const NcStageNeed n = stage_need(p, c, 0);
        CHECK(n.moe_layers == 29 && n.expert_bytes == 3342336, "mortar's stage: %d MoE layers", n.moe_layers);
    }
    // ---- Paul: exec's peer tier; the family runs on the P40 alone and says so
    {
        const ex::TopologyFacts t = paul();
        const ex::Plan plan = choose_plan(c, g, t);
        CHECK(std::string(plan.rule) == "peer-tier", "Paul's rule %s", plan.rule);
        NcPlacement p;
        const std::string why = place(c, plan, t, o, &p);
        CHECK(why.empty() && p.n() == 1 && p.stages[0].dev == 0, "Paul: %s, %d stages", why.c_str(), p.n());
        bool noted = false;
        for (const std::string& s : p.notes) noted |= s.find("not used") != std::string::npos;
        CHECK(noted, "Paul's note names the unused 1080");
    }
    // ---- uneven rooms: the larger card takes more
    {
        ex::TopologyFacts t;
        t.devices = {card(0, "A", 8, -1, 7, 5), card(1, "B", 24, -1, 7, 5)};
        NcPlacement p;
        const std::string why = place(c, row_plan(NcLayout::layer_split, {0, 1}), t, NcPlaceOpts{}, &p);
        CHECK(why.empty() && p.n() == 2, "8 + 24: %s", why.c_str());
        if (p.n() == 2) {
            check_cut(p, c, {8ull << 30, 24ull << 30}, "8+24");
            CHECK(p.stages[0].handoff == ex::CommKind::HostBounce, "no P2P in the facts: the host bounce");
            CHECK(p.lane.size() == 1 && p.lane[0].node == 0, "unplaced cards: node 0's lane");
        }
    }
    // ---- explicit cuts, and the refusals
    {
        const ex::TopologyFacts t = mangonel();
        NcPlacement p;
        NcPlaceOpts eo;
        eo.cuts = {5, 20, 30};
        CHECK(place(c, row_plan(NcLayout::layer_split, {0, 1, 2, 3}), t, eo, &p).empty() && p.stages[1].b0 == 5 &&
                  p.stages[2].b0 == 20 && p.stages[3].b0 == 30,
              "explicit cuts");
        eo.cuts = {5, 5, 30};
        CHECK(!place(c, row_plan(NcLayout::layer_split, {0, 1, 2, 3}), t, eo, &p).empty(), "an empty stage refused");
        eo.cuts = {5};
        CHECK(!place(c, row_plan(NcLayout::layer_split, {0, 1, 2, 3}), t, eo, &p).empty(), "a short cut refused");
        CHECK(!place(c, ex::Plan{}, t, NcPlaceOpts{}, &p).empty(), "an empty plan refused");
        NcCosts tiny = c;
        tiny.n_trunk = 3;
        CHECK(!place(tiny, row_plan(NcLayout::layer_split, {0, 1, 2, 3}), t, NcPlaceOpts{}, &p).empty(),
              "more cards than blocks refused");
    }
    // ---- the cut on the tiny file: 4 cards over 7 blocks, every card a block
    {
        const loader::Loaded L = loader::load(nemochonk::ref::fixture("tiny-mx.blk.gguf"), "", "", "");
        const NcCosts tc = price(L);
        NcPlacement p;
        CHECK(place(tc, row_plan(NcLayout::layer_split, {0, 1, 2, 3}), mangonel(), NcPlaceOpts{}, &p).empty() && p.n() == 4,
              "tiny over 4");
        if (p.n() == 4) check_cut(p, tc, {1, 1, 1, 1}, "tiny");
    }
}

// the host's cut by whole need (cut_by_need): the attention blocks' state at the serving shape (every fifth
// block's K/V) moves the cut where the bytes-only cut ignores it, and the cut found is the exact minimax one (a
// brute force over every monotone 4-way cut agrees on the worst card's need)
static void need_cut() {
    const NcCosts c = nano();
    std::vector<uint64_t> bal(41, 0);
    for (int b = 0; b < 40; ++b)
        if (b % 5 == 4) bal[(size_t) b] = b < 20 ? 3000000000ull : 0;   // (heavy state on the first half's attention)
    const std::vector<uint64_t> rooms(4, 0);
    const std::vector<int> by_bytes = cut_by_bytes(c, rooms), by_need = cut_by_need(c, rooms, bal);
    CHECK(by_need.size() == 3, "the need cut has 3 points");
    std::vector<double> w(40, 0);
    for (const NcBlockCost& b : c.blocks)
        if (!b.mtp) w[(size_t) b.block] = (double) (b.dense + b.experts + bal[(size_t) b.block]);
    double tail = (double) c.head;
    for (const NcBlockCost& b : c.blocks)
        if (b.mtp) tail += (double) (b.dense + b.experts);
    auto worst = [&](const std::vector<int>& cut) {
        double m = 0;
        int prev = 0;
        for (int i = 0; i < 4; ++i) {
            const int end = i < 3 ? cut[(size_t) i] : 40;
            double need = i == 3 ? tail : 0.0;
            for (int b = prev; b < end; ++b) need += w[(size_t) b];
            m = std::max(m, need);
            prev = end;
        }
        return m;
    };
    double best = 1e300;
    for (int a = 1; a < 38; ++a)
        for (int b = a + 1; b < 39; ++b)
            for (int d = b + 1; d < 40; ++d) best = std::min(best, worst({a, b, d}));
    CHECK(std::abs(worst(by_need) - best) < 2.0, "the need cut is the minimax one: %.0f vs %.0f", worst(by_need), best);
    CHECK(worst(by_need) < worst(by_bytes) - 1e9, "the state moves the cut: worst %.2f GB vs the bytes cut's %.2f GB",
          worst(by_need) / 1e9, worst(by_bytes) / 1e9);
    CHECK(by_need != by_bytes, "the cut moved");
    // through place(): the option takes the need cut, the cards and links unchanged
    const ex::TopologyFacts t = mangonel();
    NcPlaceOpts o;
    o.balance = bal;
    o.cpus_per_node = {20, 20};
    NcPlacement p;
    loader::Geometry g;
    g.dim = 3072;
    g.n_stream = 3;
    g.n_experts = 512;
    const std::string why = place(c, choose_plan(c, g, t), t, o, &p);
    CHECK(why.empty() && p.n() == 4, "place with the balance: %s", why.c_str());
    if (p.n() == 4)
        for (int i = 0; i < 3; ++i)
            CHECK(p.stages[(size_t) i].b1 == by_need[(size_t) i] && p.stages[(size_t) i].dev == i, "stage %d", i);
}

// the need cut with the pair split (int-nc-14 re-review R2): the cut prices the pair split the way stage_need
// books it - a paired card holds its blocks' own rows less their far rows plus its partner's far rows, each part's
// upload rounding - so on mangonel's 4 stages a cut the split-aware search finds fits the rooms where the cut that
// priced the blocks unsplit refuses; where the split moves no rows the two cuts agree
static void need_cut_split() {
    NcCosts c = nano();
    c.pair_split = true;
    for (NcBlockCost& b : c.blocks)
        if (!b.mtp && b.block >= 18 && b.block <= 21) {
            b.split_far = 80000000ull;       // (the far rows of blocks 18-21, as bind cuts them)
            b.split_own_slack = -1000000;    // (the owner's half's rounding against the whole's)
            b.split_far_slack = 1000000ull;  // (the partner's far upload's rounding)
        }
    const uint64_t room = (uint64_t) (15.3 * 1e9);
    const std::vector<uint64_t> rooms(4, room);
    const std::vector<uint64_t> bal(41, 0);
    const ex::TopologyFacts t = mangonel();
    std::vector<uint8_t> paired(4, 0);
    paired[0] = paired[1] = paired[2] = paired[3] = 1;   // (mangonel: both pairs over P2P - pair_partner's pairs)
    const std::vector<int> by_unsplit = cut_by_need(c, rooms, bal);
    const std::vector<int> by_split = cut_by_need(c, rooms, bal, {}, &paired);
    CHECK(by_split.size() == 3, "the split cut has 3 points");
    CHECK(by_split != by_unsplit, "the split moves the cut");
    // the cut that priced the blocks unsplit refuses: its worst stage's split-aware need is past the room
    NcPlacement p_old;
    NcPlaceOpts oo;
    oo.cuts = by_unsplit;
    oo.rooms = rooms;
    CHECK(place(c, row_plan(NcLayout::layer_split, {0, 1, 2, 3}), t, oo, &p_old).empty() && p_old.n() == 4,
          "place the unsplit cut");
    double worst_old = 0;
    for (int s = 0; s < p_old.n(); ++s) {
        const NcStageNeed n = stage_need(p_old, c, s);
        worst_old = std::max(worst_old, (double) (n.dense + n.experts));
    }
    CHECK(worst_old > (double) room, "the unsplit cut's worst stage is past the room: %.3f GB vs %.3f GB",
          worst_old / 1e9, (double) room / 1e9);
    // the split-aware cut fits: place()'s own route (the balance option, the pairing read from the hand-offs)
    // finds it, and every stage books within its room
    loader::Geometry g;
    g.dim = 3072;
    g.n_stream = 3;
    g.n_experts = 512;
    NcPlaceOpts o;
    o.balance = bal;
    o.rooms = rooms;
    o.cpus_per_node = {20, 20};
    NcPlacement p;
    const std::string why = place(c, choose_plan(c, g, t), t, o, &p);
    CHECK(why.empty() && p.n() == 4, "place with the balance: %s", why.c_str());
    if (p.n() == 4) {
        for (int i = 0; i < 3; ++i)
            CHECK(p.stages[(size_t) i].b1 == by_split[(size_t) i] && p.stages[(size_t) i].dev == i, "stage %d", i);
        for (int s = 0; s < 4; ++s) {
            const NcStageNeed n = stage_need(p, c, s);
            CHECK(n.dense + n.experts <= room, "stage %d books %.3f GB within its %.3f GB room", s,
                  (double) (n.dense + n.experts) / 1e9, (double) room / 1e9);
        }
    }
    // where the split moves no rows the two cuts agree (the split's bytes move between the pair, they add none)
    NcCosts whole = nano();
    whole.pair_split = true;
    CHECK(cut_by_need(whole, rooms, bal, {}, &paired) == cut_by_need(whole, rooms, bal),
          "no split rows: the two cuts agree");
}

// the card build's split head (NcCosts::head_split): output.weight's vocab rows on every stage, the rest of the head
// and the logits tiles back on the last; the stages' sum is the head; the need cut sees each card's part
static void head_split() {
    NcCosts c = nano();
    c.head_w = 131072ull * 3264;   // (Q8_0 rows of 3072; the norm + hc_head_read stay on the last)
    c.head = c.head_w + 6000000ull;
    c.head_in = 3072;
    c.head_rows = 131072;
    c.head_type = 8;
    const ex::TopologyFacts t = mangonel();
    loader::Geometry g;
    g.dim = 3072;
    g.n_stream = 3;
    g.n_experts = 512;
    NcPlaceOpts o;
    o.cpus_per_node = {20, 20};
    NcPlacement p;
    CHECK(place(c, choose_plan(c, g, t), t, o, &p).empty() && p.n() == 4, "place unsplit");
    uint64_t sum = 0, last_one = 0;
    for (int s = 0; s < 4; ++s) sum += head_on(c, s, 4);
    last_one = stage_need(p, c, 3).dense;
    CHECK(sum == c.head && head_on(c, 0, 4) == 0, "unsplit: the head on the last card");
    CHECK(head_tiles(c, 0, 4, 32) == 0, "unsplit: no tiles");
    c.head_split = true;
    sum = 0;
    for (int s = 0; s < 4; ++s) sum += head_on(c, s, 4);
    CHECK(sum <= c.head && c.head - sum < 4096, "split: the stages hold the head (%llu of %llu)",
          (unsigned long long) sum, (unsigned long long) c.head);
    CHECK(head_on(c, 0, 4) == 0 && head_on(c, 2, 4) == c.head_w / 2 && head_on(c, 3, 4) == c.head_w / 2 + 6000000ull,
          "split: a half on each card of the last pair");
    CHECK(stage_need(p, c, 3).dense == last_one - c.head_w / 2, "split: the last card's need drops by half the head");
    CHECK(head_tiles(c, 0, 4, 32) == 0 && head_tiles(c, 2, 4, 32) == 32ull * 4 * (3072 + 65536) &&
              head_tiles(c, 3, 4, 32) == 32ull * 4 * (3072 + 2 * 65536), "split: the tiles, the last card's backs");
    CHECK(head_on(c, 0, 1) == c.head, "split over one stage: the whole head");
}

// expert parallel over the pairs: the cut and the cards' slots share a pair's experts by what else its cards hold
static void ep_pairs() {
    NcCosts c = nano();
    c.pair_split = c.ep = true;
    const ex::TopologyFacts t = mangonel();
    loader::Geometry g;
    g.dim = 3072;
    g.n_stream = 3;
    g.n_experts = 512;
    saguaro::model::ModelConfig cfg;
    cfg.topology = t;
    for (const ex::DeviceFact& d : t.devices) cfg.devices.push_back(d.id);
    cfg.layout = "layer-split";
    std::vector<uint64_t> bal((size_t) c.n_trunk + 1, 50ull << 20);
    NcPlacement p, q;
    CHECK(place_config(cfg, c, g, &p, bal).empty() && p.n() == 4, "place under EP");
    if (p.n() != 4) return;
    NcCosts off = c;
    off.ep = false;
    CHECK(place_config(cfg, off, g, &q, bal).empty(), "place without EP");
    int64_t slots = 0, all = 0;
    for (const NcBlockCost& b : c.blocks)
        if (!b.mtp) all += b.n_experts;
    auto need = [&](const NcPlacement& pl, const NcCosts& k, int s) {
        const NcStageNeed n = stage_need(pl, k, s);
        const NcStageCache kc = stage_cache(pl, k, s);
        double o = (double) (n.dense + n.experts - kc.experts) + (double) kc.slots * (double) kc.slot_bytes;
        for (int b = pl.stages[(size_t) s].b0; b < pl.stages[(size_t) s].b1; ++b) o += (double) bal[(size_t) b];
        return o;
    };
    double w_ep = 0, w_off = 0;
    for (int s = 0; s < 4; ++s) {
        slots += stage_cache(p, c, s).slots;
        w_ep = std::max(w_ep, need(p, c, s)), w_off = std::max(w_off, need(q, off, s));
        CHECK(p.stages[(size_t) s].ep_frac >= 0.35 && p.stages[(size_t) s].ep_frac <= 0.65, "card %d's part %.3f", s,
              p.stages[(size_t) s].ep_frac);
    }
    const int b0 = p.stages[0].b1 - p.stages[0].b0, b1 = p.stages[1].b1 - p.stages[1].b0;
    CHECK(std::abs(b0 - b1) <= 3, "the first pair's blocks even: %d / %d", b0, b1);
    CHECK(slots == all, "every expert has one slot: %lld of %lld", (long long) slots, (long long) all);
    CHECK(w_ep <= w_off + 16e6, "the fullest card no fuller than without EP: %.0f / %.0f MB", w_ep / 1e6, w_off / 1e6);
    CHECK(std::abs(need(p, c, 2) - need(p, c, 3)) < 128e6 || p.stages[3].ep_frac == 0.35, "the head's pair even: %.0f / %.0f MB", need(p, c, 2) / 1e6,
          need(p, c, 3) / 1e6);
}

// price()'s split groups as bind cuts them: the tiny pack's block 0 projections retyped Q8_0 split, the other
// blocks' (BF16: bind keeps them whole) not; the far rows' bytes are each weight's rows past out / 2
static void split_prices() {
    loader::Loaded L = loader::load(nemochonk::ref::fixture("tiny-mx.blk.gguf"), "", "", "");
    std::vector<std::unique_ptr<maya::TensorInfo>> keep;
    for (auto& [n, t] : L.tensors)
        if (n.rfind("blk.0.", 0) == 0 && n.find("_exps") == std::string::npos) {
            keep.push_back(std::make_unique<maya::TensorInfo>(*t));
            keep.back()->type = nemochonk::moe::kTypeQ8_0;
            t = keep.back().get();
        }
    const NcCosts c = price(L);
    const NcBlockCost& b0 = c.blocks[0];
    // the native route's scratch is booked only for a file with a dense matrix it takes: not for these types, nor for experts
    CHECK(!c.native_rows, "no dense K-quant, no native scratch");
    for (const char* n : {"blk.0.attn_output.weight", "token_embd.weight"}) {
        const maya::TensorInfo* was = L.tensors.at(n);
        maya::TensorInfo kq(*was);
        kq.type = 13;   // Q5_K
        L.tensors.at(n) = &kq;
        CHECK(price(L).native_rows == (std::string(n) == "blk.0.attn_output.weight"), "%s as Q5_K", n);
        L.tensors.at(n) = was;
    }
    std::vector<std::vector<const char*>> groups;
    if (b0.mixer == 'g')
        groups = {{"attn_q.weight", "attn_k.weight", "attn_v.weight", "ssm_beta.weight", "ssm_alpha.weight", "attn_gate.weight"},
                  {"attn_output.weight"}};
    else
        groups = {{"attn_q.weight", "attn_k.weight", "attn_v.weight", "indexer.attn_k.weight", "indexer.proj.weight"},
                  {"attn_output.weight"}};
    if (b0.ffn == 'd') groups.push_back({"ffn_up.weight"}), groups.push_back({"ffn_down.weight"});
    uint64_t want = 0, want_far_sl = 0;
    int64_t want_own_sl = 0;
    for (const auto& gr : groups)
        for (const char* n : gr) {
            const maya::TensorInfo& t = *L.tensors.at(std::string("blk.0.") + n);
            const uint64_t in = t.shape[0], out = t.elements() / in;
            const uint64_t rb = nemochonk::moe::row_bytes(nemochonk::moe::kTypeQ8_0, (size_t) in);
            want += rb * (out - out / 2);
            want_own_sl += (int64_t) upload_slack(rb * (out / 2)) - (int64_t) upload_slack(rb * out);
            want_far_sl += upload_slack(rb * (out - out / 2));
        }
    CHECK(want > 0 && b0.split_far == want, "block 0's far rows: %llu B, want %llu", (unsigned long long) b0.split_far,
          (unsigned long long) want);
    // (R1) two uploads, two roundings: the own part's against the whole's on the block's card, the far part's on the partner
    CHECK(want_far_sl > 0 && b0.split_far_slack == want_far_sl && b0.split_own_slack == want_own_sl,
          "block 0's split rounding: own %lld far %llu, want %lld / %llu", (long long) b0.split_own_slack,
          (unsigned long long) b0.split_far_slack, (long long) want_own_sl, (unsigned long long) want_far_sl);
    {   // a >= 1 MiB weight cut in two: up to one more 2 MiB page
        const uint64_t rb = 4400, out = 1000;   // (4.2 MiB whole: 3 pages; two 2.1 MiB halves: 2 pages each)
        CHECK(upload_slack(rb * (out / 2)) + upload_slack(rb * (out - out / 2)) > upload_slack(rb * out),
              "two halves round past the whole");
    }
    CHECK(b0.sp_in > 0 && b0.sp_far_rows > 0 && b0.sp_own_rows > 0, "block 0's widest group");
    for (size_t i = 1; i < c.blocks.size(); ++i)
        CHECK(c.blocks[i].split_far == 0, "block %d (BF16 / MTP): whole on its card", c.blocks[i].block);
}

// the pair split (NcCosts::pair_split): each stage books its own blocks less their far rows and its partner's far
// rows - an uneven pair (the two stages' splits differ) books each card what bind puts on it; the sum is the same
static void pair_split() {
    NcCosts c = nano();
    for (NcBlockCost& b : c.blocks)
        if (!b.mtp) b.split_far = (b.block % 3 + 1) * 10000000ull, b.sp_in = 3072, b.sp_far_rows = 4096 + b.block,
                    b.sp_own_rows = 4096, b.split_own_slack = -(int64_t) (b.block % 2) * 1000000,
                    b.split_far_slack = (b.block % 3 + 1) * 1000000ull;
    const ex::TopologyFacts t = mangonel();
    loader::Geometry g;
    g.dim = 3072;
    g.n_stream = 3;
    g.n_experts = 512;
    g.topk = 10;
    g.latent = 768;
    g.expert_hidden = 4096;
    NcPlaceOpts o;
    o.cpus_per_node = {20, 20};
    NcPlacement p;
    CHECK(place(c, choose_plan(c, g, t), t, o, &p).empty() && p.n() == 4, "place");
    CHECK(pair_partner(p, 0) == 1 && pair_partner(p, 1) == 0 && pair_partner(p, 2) == 3 && pair_partner(p, 3) == 2,
          "the pairs: stages 0-1 and 2-3 over P2P");
    std::vector<uint64_t> plain(4), own(4, 0), plain_sl(4), far_sl(4, 0);
    std::vector<int64_t> own_sl(4, 0);
    for (int s = 0; s < 4; ++s) plain[(size_t) s] = stage_need(p, c, s).dense, plain_sl[(size_t) s] = stage_need(p, c, s).slack;
    for (const NcBlockCost& b : c.blocks)
        if (!b.mtp) {
            const size_t sb = (size_t) p.stage_of_block(b.block);
            own[sb] += b.split_far;
            own_sl[sb] += b.split_own_slack;
            far_sl[sb] += b.split_far_slack;
        }
    CHECK(own[0] != own[1] && own[2] != own[3], "an uneven split: %llu vs %llu", (unsigned long long) own[0],
          (unsigned long long) own[1]);
    CHECK(stage_split_pool_bytes(p, c, 0, 512) == 0 && stage_ep_bytes(p, c, g, 0, 512) == 0, "off: no staging booked");
    c.pair_split = c.ep = true;
    uint64_t sum = 0, sum_plain = 0;
    for (int s = 0; s < 4; ++s) {
        const uint64_t d = stage_need(p, c, s).dense, want = plain[(size_t) s] - own[(size_t) s] + own[(size_t) pair_partner(p, s)];
        CHECK(d == want, "stage %d books %llu, bind holds %llu", s, (unsigned long long) d, (unsigned long long) want);
        const uint64_t sl = stage_need(p, c, s).slack,
                       want_sl = (uint64_t) ((int64_t) plain_sl[(size_t) s] + own_sl[(size_t) s]) +
                                 far_sl[(size_t) pair_partner(p, s)];
        CHECK(sl == want_sl, "stage %d books %llu B rounding, its two uploads a weight round %llu", s,
              (unsigned long long) sl, (unsigned long long) want_sl);
        CHECK(stage_split_pool_bytes(p, c, s, 512) > 0 && stage_ep_bytes(p, c, g, s, 512) > 0, "stage %d: the staging booked", s);
        sum += d;
        sum_plain += plain[(size_t) s];
    }
    CHECK(sum == sum_plain, "the split moves bytes, adds none");
    // the EP buffers at a 512 chunk: the far side's work list + latent + hidden rows + slots, the owner's slots
    const nemochonk::moe::ActSizes A = nemochonk::moe::act_sizes(3072, 512, 10, 768, 4096, 512);
    CHECK(stage_ep_bytes(p, c, g, 0, 512) >= 3 * A.ids + 2 * A.offsets + A.latent + A.a + 2 * A.slots, "EP: both roles");
}

// PLAN-nc-speed-ep's TP rows: tp-stages on mangonel's 2+2 (TP2 per pair x 2 pipeline stages, the socket
// crossed once a token), tp (the N-way row) on an all-peer box, the refusals (a pair without P2P, a stage
// that is not a pair, tp over cards that do not all peer), and the member booking's arithmetic on the tiny
// file's own prices.
static void tp_rows() {
    const NcCosts c = nano();
    loader::Geometry g;
    g.dim = 3072;
    g.n_stream = 3;
    g.n_experts = 512;
    NcPlaceOpts o;
    o.cpus_per_node = {20, 20};
    // ---- tp-stages on mangonel's 2+2: two pair stages, within a pair P2P, across the sockets the bounce
    {
        const ex::TopologyFacts t = mangonel();
        NcPlacement p;
        const std::string why = place(c, row_plan(NcLayout::tp_stages, {0, 1, 2, 3}), t, o, &p);
        CHECK(why.empty(), "tp-stages on mangonel: %s", why.c_str());
        CHECK(p.layout == NcLayout::tp_stages && p.n() == 2, "tp-stages: %d stages, layout %s", p.n(),
              layout_name(p.layout));
        if (p.n() == 2) {
            CHECK(p.stages[0].members == std::vector<int>({0, 1}) && p.stages[1].members == std::vector<int>({2, 3}),
                  "the pairs {0,1} and {2,3}");
            CHECK(p.stages[0].tp == 2 && p.stages[1].tp == 2 && p.stages[0].within == ex::CommKind::Peer,
                  "TP2 within each pair over the P2P");
            CHECK(p.stages[0].handoff == ex::CommKind::HostBounce, "the stage hand-off crosses the socket");
            CHECK(p.stages[0].b0 == 0 && p.stages[1].b1 == c.n_trunk && p.stages[1].b0 == p.stages[0].b1,
                  "the pair stages cover the trunk");
            CHECK(p.dev_of_block(0) == 0 && p.member_devs_of_block(0) == std::vector<int>({0, 1}),
                  "block 0's stage: both cards of the pair");
            CHECK(p.head_dev() == 2, "the head on the last stage's rank 0");
            CHECK(p.lane.size() == 2 && p.lane[0].node == 0 && p.lane[1].node == 1, "the lane per node");
            std::printf("%s\n", to_string(p).c_str());
        }
    }
    // ---- tp (the N-way row) on an all-peer box: one group over every card
    {
        ex::TopologyFacts t = mangonel();
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                if (i != j) t.links.p2p_gbs[i][j] = 10.0;   // every pair peers (the future NVLink V100s' shape)
        NcPlacement p;
        const std::string why = place(c, row_plan(NcLayout::tp, {0, 1, 2, 3}), t, o, &p);
        CHECK(why.empty(), "tp on an all-peer box: %s", why.c_str());
        CHECK(p.layout == NcLayout::tp && p.n() == 1 && p.stages[0].tp == 4, "tp: one stage of TP4");
        if (p.n() == 1) {
            CHECK(p.stages[0].members == std::vector<int>({0, 1, 2, 3}), "the group is every card");
            CHECK(p.stages[0].b0 == 0 && p.stages[0].b1 == c.n_trunk, "the group runs every block");
            CHECK(p.stages[0].within == ex::CommKind::Peer, "the group's link is the P2P");
        }
        // tp over mangonel's 2+2: cards 1 and 2 have no P2P - refused by name
        NcPlacement p2;
        const std::string why2 = place(c, row_plan(NcLayout::tp, {0, 1, 2, 3}), mangonel(), o, &p2);
        CHECK(!why2.empty() && why2.find("not a P2P pair") != std::string::npos, "tp without all-peer refused: %s",
              why2.c_str());
    }
    // ---- PLAN-nc-tp-col-cut: the planner refuses a pair whose member's column range is not a whole
    // number of the type's blocks.  Nano's shapes: the GDP attn_output's 1536 columns (24 heads x 64)
    // cut whole over TP2 (the member's 768 are three 256-blocks) and not over TP4 (384 are one and a
    // half); the DSA attn_output (16 x 256 = 4096) and the dense FFN's down (12288) cut whole over both.
    // The refusal names the tensor; the pair is not chosen (allow_tp's answer, off).
    {
        NcCosts cc = c;
        for (NcBlockCost& b : cc.blocks) {
            if (b.mtp) continue;
            b.tp_o_type = nemochonk::moe::kTypeQ6_K;
            b.tp_o_in = b.mixer == 'g' ? 1536 : 4096;
            if (b.ffn == 'd') {
                b.tp_d_type = nemochonk::moe::kTypeQ6_K;
                b.tp_d_in = 12288;
            }
        }
        ex::TopologyFacts t = mangonel();
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                if (i != j) t.links.p2p_gbs[i][j] = 10.0;   // every pair peers
        NcPlacement p;
        const std::string why = place(cc, row_plan(NcLayout::tp, {0, 1}), t, o, &p);
        CHECK(why.empty() && p.n() == 1 && p.stages[0].tp == 2, "Nano's shapes cut whole over TP2: %s",
              why.c_str());
        NcPlacement p4;
        const std::string why4 = place(cc, row_plan(NcLayout::tp, {0, 1, 2, 3}), t, o, &p4);
        CHECK(!why4.empty() && why4.find("blk.0.attn_output.weight") != std::string::npos &&
                  why4.find("TP4") != std::string::npos,
              "TP4 refuses the GDP attn_output, naming it: %s", why4.c_str());
    }
    // ---- the refusals: a pair without P2P, a stage that is not a pair, more stages than blocks
    {
        ex::TopologyFacts t = mangonel();
        t.links.p2p_gbs.clear();   // no P2P at all
        NcPlacement p;
        const std::string why = place(c, row_plan(NcLayout::tp_stages, {0, 1, 2, 3}), t, o, &p);
        CHECK(!why.empty() && why.find("not a P2P pair") != std::string::npos, "tp-stages without P2P refused: %s",
              why.c_str());
        const std::string why3 = place(c, row_plan(NcLayout::tp_stages, {0, 1, 2}), mangonel(), o, &p);
        CHECK(!why3.empty() && why3.find("P2P pair") != std::string::npos, "an odd card count refused: %s",
              why3.c_str());
        NcCosts tiny = c;
        tiny.n_trunk = 1;
        const std::string why4 = place(tiny, row_plan(NcLayout::tp_stages, {0, 1, 2, 3}), mangonel(), o, &p);
        CHECK(!why4.empty(), "more stages than blocks refused: %s", why4.c_str());
        ex::Plan bad;
        bad.rule = "tp-stages";
        ex::StagePlan st;
        st.devs = {0};
        bad.stages.push_back(st);
        const std::string why5 = place(c, bad, mangonel(), o, &p);
        CHECK(!why5.empty() && why5.find("every stage is a P2P pair") != std::string::npos,
              "a stage of one refused: %s", why5.c_str());
        // a card named in two stages (the review's nit: the group's all-reduce would have a member copy
        // to itself) refused by name
        ex::Plan dup;
        dup.rule = "tp-stages";
        ex::StagePlan d1;
        d1.devs = {0, 1};
        ex::StagePlan d2;
        d2.devs = {1, 2};
        dup.stages.push_back(d1);
        dup.stages.push_back(d2);
        const std::string why6 = place(c, dup, mangonel(), o, &p);
        CHECK(!why6.empty() && why6.find("named twice") != std::string::npos,
              "a repeated card refused: %s", why6.c_str());
    }
    // ---- the member booking on the tiny file's own prices: each member its split share plus the whole
    // dense, the experts over the group under EP, the head whole on the last stage's rank 0
    {
        const loader::Loaded L = loader::load(nemochonk::ref::fixture("tiny-mx.blk.gguf"), "", "", "");
        const NcCosts tc = price(L);
        int split_blocks = 0;
        for (const NcBlockCost& b : tc.blocks) {
            CHECK(b.tp_split <= b.dense, "block %d: the split share %llu within the dense %llu", b.block,
                  (unsigned long long) b.tp_split, (unsigned long long) b.dense);
            split_blocks += b.tp_split > 0 ? 1 : 0;
        }
        CHECK(split_blocks > 0, "the pack's blocks carry a split share (%d of %zu)", split_blocks, tc.blocks.size());
        NcPlacement p;
        CHECK(place(tc, row_plan(NcLayout::tp_stages, {0, 1, 2, 3}), mangonel(), NcPlaceOpts{}, &p).empty() &&
                  p.n() == 2,
              "tiny over mangonel's two pairs");
        if (p.n() == 2) {
            for (int s = 0; s < 2; ++s) {
                const NcStageNeed m0 = stage_need(p, tc, s, 0), m1 = stage_need(p, tc, s, 1);
                uint64_t split = 0, whole = 0, experts = 0;
                for (const NcBlockCost& b : tc.blocks) {
                    if (p.stage_of_block(b.mtp ? tc.n_trunk : b.block) != s) continue;
                    split += b.tp_split;
                    whole += b.dense - b.tp_split;
                    experts += b.experts;
                }
                uint64_t hs = 0;
                const uint64_t h = head_on(tc, s, p.n(), &hs);
                // the member's shares round up (stage_need's booking: a round-down would under-book an
                // indivisible split); the tiny file's shapes are divisible, so ceil == the exact share here
                CHECK(m0.dense == (split + 1) / 2 + whole + (s == 1 ? h : 0),
                      "stage %d member 0 books %llu = ceil(split/2) + whole + head", s, (unsigned long long) m0.dense);
                CHECK(m1.dense == (split + 1) / 2 + whole, "stage %d member 1 books %llu = ceil(split/2) + whole", s,
                      (unsigned long long) m1.dense);
                CHECK(m0.experts == (tc.ep ? (experts + 1) / 2 : experts) && m1.experts == m0.experts,
                      "stage %d: the experts over the group", s);
                CHECK(m0.moe_layers == m1.moe_layers, "stage %d: both members see the MoE layers", s);
            }
            // EP on: the experts split across the pair's members
            NcCosts epc = tc;
            epc.ep = true;
            const NcStageNeed m0 = stage_need(p, epc, 0, 0);
            uint64_t experts = 0;
            for (const NcBlockCost& b : epc.blocks)
                if (p.stage_of_block(b.mtp ? epc.n_trunk : b.block) == 0) experts += b.experts;
            CHECK(m0.experts == (experts + 1) / 2, "EP: member 0 books half the stage's experts (%llu of %llu)",
                  (unsigned long long) m0.experts, (unsigned long long) experts);
        }
    }
    // ---- place_config's layout names: "tp-stages" and "tp" reach the same placements
    {
        saguaro::model::ModelConfig cfg;
        cfg.devices = {0, 1, 2, 3};
        cfg.topology = mangonel();
        cfg.layout = "tp-stages";
        NcPlacement p;
        CHECK(place_config(cfg, c, g, &p).empty() && p.layout == NcLayout::tp_stages && p.n() == 2,
              "place_config tp-stages");
        cfg.layout = "tp";
        CHECK(!place_config(cfg, c, g, &p).empty(), "place_config tp on mangonel refuses (not all-peer)");
        cfg.layout = "nope";
        CHECK(!place_config(cfg, c, g, &p).empty(), "an unknown layout refuses by name");
    }
}

int main() {
    try {
        prices();
        exec_rows();
        need_cut();
        need_cut_split();
        head_split();
        pair_split();
        split_prices();
        ep_pairs();
        tp_rows();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: exception %s\n", e.what());
        ++g_fail;
    }
    std::printf("nemochonk_place_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
