// app/model_host/tests/expert_ram_test.cpp - every family's experts' RAM through the host's one booking: what the family
// asks (Placement::expert_ram_bytes), what the plan grants once the cards' slots are known, what the parked chats get. The
// figures are the real models' (--describe of the pack each row names); the families' own tests check that they ask this.
#include "../host_plan.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace app = saguaro::app;
namespace mem = saguaro::mem;
namespace sm = saguaro::model;

static int g_checks = 0, g_failed = 0;
#define CHECK(ok, ...) \
    do { \
        ++g_checks; \
        if (!(ok)) ++g_failed, std::fprintf(stderr, "FAIL %d: ", __LINE__), std::fprintf(stderr, __VA_ARGS__), std::fprintf(stderr, "\n"); \
    } while (0)

constexpr uint64_t G = 1ull << 30;

struct Row {
    const char* family;
    int cards;
    int64_t slots;            // over all cards
    uint64_t slot_bytes, dense, asked, file;   // dense: a card's weights and buffers
    bool whole, pinned;
    bool must = false;
};

static const Row kRows[] = {
    // family, cards, slots, slot bytes, dense a card, asked, read cache, whole, pinned, must
    {"nemochonk", 2, 14336, 2396744, 2490493736, 34359738368, 0, false, false},     // Preview-UD-Q2_K_XL (a slot: the average)
    {"nemo-tier", 2, 14336, 2396744, 2490493736, 34359738368, 1 * G, false, false}, // SAGUARO_NC_EXPERT_TIER=1 (a round read cache)
    {"ik2", 1, 3072, 4478976, 2670007296, 12306874368, 0, true, false, true},        // T4-NVFP4-IQ3_XXS (asked in whole pages)
    {"ling", 1, 20480, 1520640, 4552567296, 31142707200, 0, true, false},           // air-Maya-S-IQ2_XXS
    {"ds4", 1, 15360, 11335680, 6675329984, 151040917504, 0, false, false},         // 1017-GSQ-RCO-IQ2_XS
    {"mm3", 4, 7296, 15074142, 4905370624, 109980942336, 0, false, true},           // Flash-Maya-S-IQ2_XXS (a slot: the average)
    {"glm", 4, 12096, 12976480, 2881977088, 125467397888, 0, false, true},          // Flash-Maya-L-IQ3_S (the tier: part of them)
    {"hy4", 1, 20992, 1825536, 8101478708, 67498311680, 0, false, false},           // every expert IQ2_XXS: 4-bit copies, a quarter of 251 GiB
    {"hy4-S", 1, 20992, 2213957, 8101478708, 0, 0, false, false},                   // Maya-S-IQ2_S (IQ3_XXS layers): none
};

struct Out {
    mem::PlanResult plan;
    app::CacheFit cache;
};

static Out plan(const Row& r, uint64_t vram, uint64_t ram, uint64_t ttm = 0) {
    sm::ModelSpec s;
    s.info.vocab = 1;
    s.placement.emplace();
    std::vector<int> devs;
    mem::MachineFacts f;
    for (int i = 0; i < r.cards; ++i) {
        sm::DevicePlace d;
        d.dev = i;
        d.weight_bytes = r.dense;
        d.cache_slots = r.slots / r.cards + (i < r.slots % r.cards ? 1 : 0);
        d.cache_slot_bytes = r.slot_bytes;
        s.placement->devices.push_back(d);
        devs.push_back(i);
        mem::DeviceFact df;
        df.vram_bytes = vram;
        f.devices.push_back(df);
        sm::StatePart kv;
        kv.name = "kv." + std::to_string(i);
        kv.tiers = sm::Tier::vram;
        kv.bytes_per_cell = 4096;
        kv.dev = i;
        s.state.push_back(kv);
    }
    s.placement->expert_ram_bytes = r.asked;
    s.placement->expert_file_bytes = r.file;
    s.placement->expert_ram_whole = r.whole;
    s.placement->expert_ram_pinned = r.pinned;
    s.placement->expert_ram_must = r.must;
    f.ram_bytes = ram;
    app::ttm_facts(f, ttm);
    mem::PlanConfig pc;
    pc.max_context = 32768;
    pc.parallel = 2;
    mem::ModelDemand d;
    Out o;
    const std::string why = app::card_demand(s, devs, 2, 1, &d, 32768);
    CHECK(why.empty(), "%s: %s", r.family, why.c_str());
    o.plan = mem::plan(f, d, pc);
    o.cache = app::cache_fit(s, devs, o.plan);
    mem::grant_expert_ram(o.plan, d, app::cards_experts(o.cache));
    mem::settle_expert_ram(o.plan);
    return o;
}

int main() {
    for (const Row& r : kRows) {
        const uint64_t all = (uint64_t) r.slots * r.slot_bytes;
        // cards that hold every expert: no RAM taken, whatever was asked
        const Out big = plan(r, all + 64 * G, 256 * G);
        CHECK(big.plan.valid && big.plan.expert_ram == 0 && app::chats_room(big.plan) == big.plan.host_capacity,
              "%s: every expert on the cards takes no RAM", r.family);
        // cards that hold a part, RAM enough for the rest: all that is off them is granted, once
        const uint64_t vram = r.dense + 4 * G + all / (uint64_t) r.cards / 3;
        const Out part = plan(r, vram, 1024 * G);
        const uint64_t on = app::cards_experts(part.cache), out = all - on;
        if (r.asked == 0) {   // (nothing asked: nothing booked, all of the room is the chats')
            CHECK(app::chats_room(part.plan) == part.plan.host_capacity, "%s: nothing asked", r.family);
            continue;
        }
        const uint64_t over = r.asked > all ? r.asked - all : 0;
        const uint64_t want = r.whole ? r.asked : std::min(r.asked, out + over);
        CHECK(part.plan.valid && on > 0 && out > 0, "%s: a part on the cards", r.family);
        CHECK(part.plan.expert_ram == want, "%s: granted %llu of %llu", r.family, (unsigned long long) part.plan.expert_ram,
              (unsigned long long) want);
        CHECK(app::chats_room(part.plan) + part.plan.expert_ram == part.plan.host_capacity, "%s: the chats get the rest", r.family);
        CHECK(part.plan.host_capacity + r.file == plan({r.family, r.cards, r.slots, r.slot_bytes, r.dense, r.asked, 0, r.whole, r.pinned},
                                                       vram, 1024 * G).plan.host_capacity, "%s: the read cache is taken once", r.family);
        // what a family says it holds after the load replaces the grant
        CHECK(app::chats_room(part.plan, (int64_t) want / 2) == part.plan.host_capacity - want / 2 &&
                  app::chats_room(part.plan, 0) == part.plan.host_capacity, "%s: the figure held", r.family);
        // a small machine: what the chats' own state leaves, never more, and the two never overlap
        const Out tiny = plan(r, vram, 32 * G);
        uint64_t kv = tiny.plan.kv_pinned;
        for (const mem::DeviceLine& l : tiny.plan.devices) kv += l.guarantee;
        CHECK(tiny.plan.expert_ram == std::min(want, tiny.plan.host_capacity - kv), "%s: a small machine", r.family);
        CHECK(app::chats_room(tiny.plan) >= kv && app::chats_room(tiny.plan) + tiny.plan.expert_ram == tiny.plan.host_capacity,
              "%s: room to park the guaranteed chats stays", r.family);
        // a machine that has a part of it: no plan for a family that cannot read the rest from the drive
        const Out few = plan(r, vram, 12 * G);
        CHECK(few.plan.expert_ram < want && few.plan.valid == !r.must, "%s: a grant that is short", r.family);
        CHECK((few.plan.expert_ram_short == want - few.plan.expert_ram) == r.must, "%s: by how much", r.family);
        CHECK((app::refusal(few.plan, {0, 1, 2, 3}).find("off the cards need") != std::string::npos) == r.must, "%s: said", r.family);
        CHECK(!r.must || plan(r, all + 64 * G, 12 * G).plan.valid, "%s: every expert on the card needs no RAM", r.family);
        // ROCm's limit of pinned memory binds the pinned stores alone
        const Out ttm = plan(r, vram, 1024 * G, 8 * G);
        CHECK(r.pinned ? ttm.plan.expert_ram <= ttm.plan.host_pinned_capacity : ttm.plan.expert_ram == want, "%s: the pinned limit", r.family);
        std::fprintf(stderr, "%-9s asks %7.2f GiB%s%s; %6.2f of %6.2f GiB off the cards: %7.2f granted, 32 GB machine %5.2f\n", r.family,
                     (double) r.asked / G, r.whole ? " (whole)" : "", r.pinned ? " (pinned)" : "", (double) out / G, (double) all / G,
                     (double) part.plan.expert_ram / G, (double) tiny.plan.expert_ram / G);
    }
    std::fprintf(stderr, "expert_ram_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
