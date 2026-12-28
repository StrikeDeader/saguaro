// app/model_host/tests/host_place_test.cpp - the model host's device set on CPU over gpu::fake's cards: the families'
// placement reports (NemoChonk and Glimmer on their tiny packs, one card and several), the per-card plan the host
// checks (runtime/mem's planner over the report), a refusal by the card that does not fit, the conversation store's
// parts allocated on their own cards (the fake's per-card free figure), and a family that places nothing kept to one
// card.
#include "../host_plan.hpp"
#include "../host_ram.hpp"
#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"
#include "toy_family.hpp"

#include "glimmer/glm_model.hpp"
#include "glimmer/glm_spec.hpp"
#include "glimmer/ref/fixture.hpp"
#include "nemochonk/model/nc_spec.hpp"
#include "nemochonk/ref/fixture.hpp"

#include "gpu_fake.hpp"

#include <map>
#if defined(_WIN32)
#include <process.h>   // _getpid: the unique temp paths (the CRT's own)
#define TEST_GETPID() _getpid()
#else
#include <unistd.h>   // the unique temp paths' getpid
#define TEST_GETPID() ::getpid()
#endif
#include <filesystem>
#include <fstream>
#include <cstdio>
#include <functional>
#include <set>
#include <string>
#include <vector>

namespace sm = saguaro::model;
namespace fake = maya::gpu::fake;
namespace exec = saguaro::exec;
using namespace saguaro;

namespace {

int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                 \
    do {                                                              \
        ++g_checks;                                                   \
        if (!(c)) {                                                   \
            ++g_fail;                                                 \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                               \
        }                                                             \
    } while (0)

uint64_t used(int dev) {
    size_t f = 0, t = 0;
    fake::mem_get_info(&f, &t, dev);
    return (uint64_t) (t - f);
}

void shape(int cards, size_t vram) {
    fake::Config fc;
    fc.device_count = cards;
    fc.vram_bytes = vram;
    fc.numa_nodes = 2;
    fake::configure(fc);
}

// the config the host builds: the cards, the facts (mangonel's pairs: two a node, P2P inside a pair)
sm::ModelConfig config(const std::string& pack, std::vector<int> devs, mem::PartMemory& m, const std::string& layout = "") {
    sm::ModelConfig cfg;
    cfg.pack = pack;
    cfg.devices = devs;
    cfg.parallel = 2;
    std::vector<int> numa;
    for (int d : devs) numa.push_back(d / 2);
    cfg.topology = app::topology_of(devs, numa, {{0, 1}, {2, 3}}, true, m);
    cfg.layout = layout;
    return cfg;
}

mem::PlanResult card_plan(const sm::ModelSpec& s, const std::vector<int>& devs, mem::PartMemory& m, int64_t ctx,
                          std::string* why = nullptr) {
    mem::ModelDemand d;
    const std::string w = app::card_demand(s, devs, 2, 4, &d);
    if (why) *why = w;
    mem::PlanConfig pc;
    pc.max_context = (uint64_t) ctx;
    pc.parallel = 2;
    return mem::plan(app::card_facts(devs, m, 64ull << 30), d, pc);
}

// the cards' compute capability reaches the family (a P40, a T4)
void capability_cases() {
    for (auto [major, minor] : {std::pair{6, 1}, std::pair{7, 5}}) {
        fake::Config fc;
        fc.device_count = 2;
        fc.major = major, fc.minor = minor;
        fake::configure(fc);
        const exec::TopologyFacts t = app::topology_of({0, 1}, {}, {}, false, *mem::make_device_part_memory());
        CHECK(t.devices.size() == 2 && t.devices[1].cc_major == major && t.devices[1].cc_minor == minor, "a %d.%d card", major, minor);
    }
    const exec::TopologyFacts h = app::topology_of({0}, {}, {}, false, *mem::make_host_part_memory());
    CHECK(h.devices[0].cc_major == 0, "the host seat knows none");
}

void nemochonk_cases() {
    const std::string pack = nemochonk::ref::fixture("tiny-mx.blk.gguf");
    shape(4, 1ull << 30);
    auto m = mem::make_device_part_memory();

    // one card: the placement is the single layout on it, every device part on it (no behaviour change)
    const sm::ModelSpec one = nemochonk::model::describe(config(pack, {0}, *m));
    CHECK(one.placement && one.placement->devices.size() == 1 && one.placement->devices[0].dev == 0,
          "nemochonk one card: one device in the report");
    CHECK(one.placement && one.placement->logits_dev == 0, "nemochonk one card: logits on card 0");
    {
        sm::ModelConfig plain;
        plain.pack = pack;
        const sm::ModelSpec old = nemochonk::model::describe(plain);
        CHECK(old.state.size() == one.state.size(), "nemochonk one card: the same parts as without facts");
        for (size_t i = 0; i < one.state.size() && i < old.state.size(); ++i)
            CHECK(one.state[i].name == old.state[i].name && one.state[i].bytes_per_cell == old.state[i].bytes_per_cell &&
                      one.state[i].fixed_bytes == old.state[i].fixed_bytes,
                  "nemochonk one card: part %zu unchanged", i);
        for (const sm::StatePart& p : one.state)
            CHECK(p.dev == (p.tiers == sm::Tier::host ? -1 : 0), "nemochonk one card: %s on card %d", p.name.c_str(), p.dev);
    }

    // the experts' RAM is in the report always (its own copies or the shared store); the read cache with the switch
    if (one.placement) {
        CHECK(one.placement->expert_ram_bytes >= (uint64_t) one.placement->devices[0].cache_slots * 4096 &&
                  !one.placement->expert_file_bytes, "nemochonk: its own copies reported, no read cache");
#if defined(_WIN32)
        auto tier = [](const char* v) { _putenv_s("SAGUARO_NC_EXPERT_TIER", v); };
#else
        auto tier = [](const char* v) { ::setenv("SAGUARO_NC_EXPERT_TIER", v, 1); };
#endif
        tier("1");
        const sm::ModelSpec on = nemochonk::model::describe(config(pack, {0}, *m));
        tier("");
        const sm::DevicePlace& c0 = one.placement->devices[0];
        CHECK(on.placement && on.placement->expert_ram_bytes == one.placement->expert_ram_bytes &&
                  on.placement->expert_file_bytes >= 4 * 4096 && on.placement->devices[0].work_bytes == c0.work_bytes,
              "nemochonk: the shared store and read cache reported");
    }

    // four cards, exec::choose: four stages, the head (and MTP) on the last, each block's parts on its stage's card
    const std::vector<int> devs{0, 1, 2, 3};
    const sm::ModelSpec four = nemochonk::model::describe(config(pack, devs, *m));
    CHECK(four.placement && four.placement->devices.size() == 4, "nemochonk four cards: four stages (%zu)",
          four.placement ? four.placement->devices.size() : 0);
    if (four.placement && four.placement->devices.size() == 4) {
        const sm::Placement& pl = *four.placement;
        std::set<int> seen;
        int prev_end = 0;
        for (const sm::DevicePlace& d : pl.devices) {
            seen.insert(d.dev);
            CHECK(d.layers.begin == prev_end && d.layers.end > d.layers.begin, "nemochonk four: stages continue");
            prev_end = d.layers.end;
            CHECK(d.weight_bytes > 0 && d.work_bytes > 0, "nemochonk four: card %d has bytes", d.dev);
            CHECK(d.numa == d.dev / 2, "nemochonk four: card %d on node %d", d.dev, d.numa);
        }
        CHECK(seen.size() == 4, "nemochonk four: four distinct cards");
        CHECK(pl.logits_dev == pl.devices.back().dev, "nemochonk four: logits on the head's card");
        std::set<int> part_cards;
        for (const sm::StatePart& p : four.state) {
            if (p.tiers == sm::Tier::host) {
                CHECK(p.dev == -1, "nemochonk four: host part %s on the host", p.name.c_str());
                continue;
            }
            part_cards.insert(p.dev);
            if (p.layers.end > p.layers.begin) {   // a block's part: on the card that runs the block
                int want = -1;
                for (const sm::DevicePlace& d : pl.devices)
                    if (p.layers.begin >= d.layers.begin && p.layers.begin < d.layers.end) want = d.dev;
                if (want < 0) want = pl.devices.back().dev;   // the MTP block's: the last stage
                CHECK(p.dev == want, "nemochonk four: %s on card %d, its block's card is %d", p.name.c_str(), p.dev, want);
            }
        }
        CHECK(part_cards.size() > 1, "nemochonk four: the parts spread over the cards");

        // the per-card plan: every line its own card's report
        std::string why;
        const mem::PlanResult ok = card_plan(four, devs, *m, 4096, &why);
        CHECK(why.empty(), "nemochonk four: the demand builds (%s)", why.c_str());
        CHECK(ok.valid && ok.devices.size() == 4, "nemochonk four: the plan fits 1 GiB cards at 4096");
        for (size_t i = 0; i < ok.devices.size() && i < 4; ++i)
            CHECK(ok.devices[i].must >= pl.devices[i].weight_bytes + pl.devices[i].work_bytes,
                  "nemochonk four: card %zu's must holds its report", i);
        CHECK(ok.devices.size() == 4 && ok.devices[3].must > ok.devices[0].must,
              "nemochonk four: the head's card carries the logits window and the head");

        // G1: a card's kernel scratch (DevicePlace::scratch_bytes) is booked in its must, that card's alone - and a
        // card that holds its stage without it but not with it refuses by name
        {
            size_t k = 0;
            for (size_t i = 0; i < ok.devices.size(); ++i)
                if (ok.devices[i].need > ok.devices[k].need) k = i;
            const size_t o = (k + 1) % 4;
            sm::ModelSpec sc = four;
            // on top of what the model books itself (a CUDA build's fused mixer books its own; a CPU build none)
            sc.placement->devices[k].scratch_bytes += 64ull << 20;
            const mem::PlanResult with = card_plan(sc, devs, *m, 4096);
            CHECK(with.devices.size() == 4 && with.devices[k].must == ok.devices[k].must + (64ull << 20) &&
                      with.devices[o].must == ok.devices[o].must,
                  "nemochonk four: the kernel scratch booked on its card");
            const uint64_t margin = (1ull << 30) - ok.devices[k].have;
            shape(4, (size_t) (ok.devices[k].need + (32ull << 20) + margin));
            auto fit = mem::make_device_part_memory();
            const mem::PlanResult a = card_plan(four, devs, *fit, 4096), b = card_plan(sc, devs, *fit, 4096);
            CHECK(a.valid && !b.valid && b.devices.size() == 4 && !b.devices[k].ok && b.devices[o].ok,
                  "nemochonk four: the scratch refuses card %zu alone (%d %d)", k, (int) a.valid, (int) b.valid);
            const std::string r = app::refusal(b, devs);
            CHECK(r.find("card " + std::to_string(k) + " needs") != std::string::npos, "the scratch's refusal: %s", r.c_str());
            shape(4, 1ull << 30);
        }

        // a refusal: the same report on 48 MiB cards - a card that does not hold its stage names itself
        shape(4, 48ull << 20);
        auto small = mem::make_device_part_memory();
        const mem::PlanResult bad = card_plan(four, devs, *small, 4096);
        CHECK(!bad.valid, "nemochonk four on 48 MiB cards: refused");
        const std::string r = app::refusal(bad, devs);
        CHECK(r.find("card ") != std::string::npos && r.find("needs") != std::string::npos, "the refusal names the card: %s",
              r.c_str());
        std::fprintf(stderr, "[nemochonk] the refusal: %s\n", r.c_str());

        // a placement outside the set is the host's refusal, not a plan
        std::string w2;
        mem::ModelDemand d2;
        w2 = app::card_demand(four, {0, 1}, 2, 4, &d2);
        CHECK(!w2.empty(), "a placement on cards outside --devices is refused");
    }

    // the store: every part's region on its own card (the fake's per-card bytes)
    shape(4, 1ull << 30);
    {
        auto dm = mem::make_device_part_memory();
        conv::StoreConfig sc;
        sc.initial_cells = 64;
        sc.max_cells = 4096;
        sc.part_dev = app::part_devices(four, devs);
        conv::Store store(four, *dm, sc);
        std::vector<uint64_t> before;
        for (int d = 0; d < 4; ++d) before.push_back(used(d));
        std::string err;
        conv::Record* rec = store.create(1, err);
        CHECK(rec != nullptr, "nemochonk four: a conversation's parts allocate (%s)", err.c_str());
        if (rec) {
            std::vector<uint64_t> want(4, 0);
            for (size_t i = 0; i < four.state.size(); ++i) {
                const sm::StatePart& p = four.state[i];
                const sm::PartRegion& reg = p.tiers == sm::Tier::host ? rec->views[i].host : rec->views[i].vram;
                CHECK(reg.dev == sc.part_dev[i], "part %s's region on card %d (placed %d)", p.name.c_str(), reg.dev,
                      sc.part_dev[i]);
                if (reg.dev >= 0) want[(size_t) reg.dev] += reg.bytes;
            }
            for (int d = 0; d < 4; ++d)
                CHECK(used(d) - before[(size_t) d] >= want[(size_t) d] && want[(size_t) d] > 0,
                      "card %d holds its parts (%llu of %llu)", d, (unsigned long long) (used(d) - before[(size_t) d]),
                      (unsigned long long) want[(size_t) d]);
            CHECK(store.ensure_cells(*rec, 1000, err), "the parts grow on their cards");
            for (size_t i = 0; i < four.state.size(); ++i)
                if (four.state[i].tiers != sm::Tier::host) CHECK(rec->views[i].vram.dev == sc.part_dev[i], "grown on its card");
        }
    }

    // a layout the family does not know: the report carries no card and the reason
    const sm::ModelSpec odd = nemochonk::model::describe(config(pack, devs, *m, "tp-sideways"));
    CHECK(odd.placement && odd.placement->devices.empty() && !odd.placement->notes.empty(),
          "nemochonk: an unknown layout reports no card");
    std::string w3;
    mem::ModelDemand d3;
    w3 = app::card_demand(odd, devs, 2, 4, &d3);
    CHECK(w3.find("tp-sideways") != std::string::npos, "the host's refusal carries the family's reason: %s", w3.c_str());
}

void glimmer_cases() {
    const std::string pack = glimmer::ref::fixture("tiny-glimmer.gguf");
    shape(4, 1ull << 30);
    auto m = mem::make_device_part_memory();
    {
        // the drafter as the config's second file (the host's --mtp, the config's "mtp_pack"), as NemoChonk's MTP
        // GGUF is: a pack alone in its folder declares no drafter; with the drafter named it does; a named file that
        // is not there is the empty spec (bind names the error)
        const std::filesystem::path d = std::filesystem::temp_directory_path() /
                                        ("glm-mtp-" + std::to_string((long) TEST_GETPID()));
        std::filesystem::create_directories(d);
        std::filesystem::copy_file(pack, d / "tiny-glimmer.gguf", std::filesystem::copy_options::overwrite_existing);
        sm::ModelConfig c = config((d / "tiny-glimmer.gguf").string(), {0}, *m);
        const sm::ModelSpec alone = sm::glimmer::describe_config(c);
        CHECK(alone.info.layers > 0 && alone.caps.drafts.empty(), "glimmer: the pack alone declares no drafter");
        c.mtp_pack = glimmer::ref::fixture("tiny-dflash.gguf");
        const sm::ModelSpec named = sm::glimmer::describe_config(c);
        CHECK(named.caps.drafts.size() == 1 && named.caps.drafts[0] == sm::DraftKind::dflash &&
                  named.state.size() > alone.state.size(),
              "glimmer: the drafter named by the config's second file");
        c.mtp_pack = (d / "missing-dflash.gguf").string();
        CHECK(sm::glimmer::describe_config(c).info.layers == 0, "glimmer: a named drafter that is not there");
        std::filesystem::remove_all(d);
    }
    const sm::ModelSpec one = sm::glimmer::describe_config(config(pack, {0}, *m));
    CHECK(one.placement && one.placement->devices.size() == 1, "glimmer one card: one device");
    CHECK(one.state.size() >= 2 && one.state[0].name == "kv_global" && one.state[0].dev == 0, "glimmer one card: the kPart* order on card 0");
    for (const std::string lay : {"layer-split", "exec"}) {
        const std::vector<int> devs{0, 1, 2, 3};
        const sm::ModelSpec s = sm::glimmer::describe_config(config(pack, devs, *m, lay));
        CHECK(s.placement && !s.placement->devices.empty(), "glimmer %s: placed (%s)", lay.c_str(),
              s.placement && !s.placement->notes.empty() ? s.placement->notes[0].c_str() : "");
        if (!s.placement || s.placement->devices.empty()) continue;
        const sm::Placement& pl = *s.placement;
        CHECK(s.state.size() >= 2 * pl.devices.size(), "glimmer %s: two parts a member", lay.c_str());
        for (size_t mi = 0; mi < pl.devices.size() && 2 * mi + 1 < s.state.size(); ++mi) {
            CHECK(s.state[2 * mi].dev == pl.devices[mi].dev && s.state[2 * mi + 1].dev == pl.devices[mi].dev,
                  "glimmer %s: member %zu's parts on card %d", lay.c_str(), mi, pl.devices[mi].dev);
            CHECK(pl.devices[mi].weight_bytes > 0, "glimmer %s: member %zu has weights", lay.c_str(), mi);
        }
        std::string why;
        const mem::PlanResult r = card_plan(s, devs, *m, 1024, &why);
        CHECK(why.empty() && r.valid, "glimmer %s: the per-card plan fits (%s)", lay.c_str(), why.c_str());
        std::fprintf(stderr, "[glimmer %s] %s: %s", lay.c_str(), pl.layout.c_str(), app::card_lines(r, devs).c_str());
    }
}

// the host's book of RAM: what is free now, not what the machine has, less the reserve and what the chats were promised
void host_ram_cases() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("host-ram-" + std::to_string(TEST_GETPID()));
    fs::create_directories(dir / "cg/a");
    auto put = [&](const char* name, const std::string& text) { std::ofstream(dir / name) << text; };
    auto meminfo = [&](uint64_t total_gib, uint64_t free_gib) {
        put("meminfo", "MemTotal: " + std::to_string(total_gib << 20) + " kB\nMemAvailable: " + std::to_string(free_gib << 20) + " kB\n");
    };
    maya::platform::RamProbePaths p;
    p.meminfo = (dir / "meminfo").string();
    p.self_cgroup = (dir / "cgroup").string();
    p.cgroup_root = (dir / "cg").string();
    mem::PlanResult plan;
    plan.devices.resize(2);
    plan.devices[0].guarantee = 6ull << 30;
    plan.devices[1].guarantee = 4ull << 30;
    app::HostRam r(plan, p);
    CHECK(r.free_now() == ~0ull && r.book.expert_room() == ~0ull, "no reading: no limit");
    meminfo(100, 50);
    CHECK(r.free_now() == 40ull << 30 && r.book.expert_room() == 30ull << 30, "free less a tenth, less the chats' 10 GiB");
    r.chats(7ull << 30);
    CHECK(r.book.expert_room() == 37ull << 30, "what the chats hold is no longer kept for them");
    meminfo(100, 11);
    CHECK(r.book.expert_room() == 0, "the chats come first");
    put("arc", "9 1 0x01 1 1 1 1\nname type data\nc_min 4 " + std::to_string(8ull << 30) + "\nsize 4 " + std::to_string(38ull << 30) + "\n");
    r.arcstats = (dir / "arc").string();
    CHECK(r.free_now() == 1ull << 30 && r.free_now(true) == 31ull << 30, "ZFS's cache above its least is free for the chats");
#if defined(__linux__)
    meminfo(100, 50);
    put("cgroup", "0::/a\n");
    put("cg/a/memory.max", std::to_string(32ull << 30) + "\n");
    put("cg/a/memory.current", std::to_string(8ull << 30) + "\n");
    CHECK(r.free_now() == 14ull << 30, "the cgroup's room (%llu)", (unsigned long long) r.free_now());
#endif
    mem::Tag t;
    t.owner = mem::Owner::experts;
    (void) r.book.ledger->note_alloc(mem::Where::host_pageable, mem::kNoDevice, 1, 123, t);
    (void) r.book.ledger->note_alloc(mem::Where::host_pinned, mem::kNoDevice, 0, 7, t);
    CHECK(r.experts() == 130, "the experts on every node, pinned or not");
    r.family_holds(50, true);
    r.family_holds(20, true);
    CHECK(r.experts() == 150, "a family's own store beside it, at its last figure");
    r.family_holds(-1, true);
    CHECK(r.experts() == 130, "and gone when it says nothing");
#if defined(__linux__)
    const std::string l = r.line(1ull << 30, 2ull << 30);
    CHECK(l.find("GiB anonymous: the conversations 1.00") != std::string::npos && l.find("cache 2.00") != std::string::npos, "the ledger's line: %s", l.c_str());
#endif
    fs::remove_all(dir);
}

// the experts' RAM store and the drive's read cache (Placement::expert_ram_bytes / expert_file_bytes): booked, granted
// after the conversations, shown; a family that names neither plans as before
void expert_store_cases() {
    const uint64_t G = 1ull << 30;
    sm::ModelSpec s;
    s.placement.emplace();
    sm::DevicePlace dp;
    dp.weight_bytes = 2 * G;
    dp.cache_slot_bytes = G;
    dp.cache_slots = 40;
    s.placement->devices.push_back(dp);
    sm::StatePart kv;
    kv.name = "kv";
    kv.tiers = sm::Tier::vram;
    kv.bytes_per_cell = 1 << 20;
    s.state.push_back(kv);
    mem::MachineFacts f;
    f.devices.push_back(mem::DeviceFact{});
    f.devices[0].vram_bytes = 16 * G;
    f.ram_bytes = 64 * G;
    mem::PlanConfig pc;
    pc.max_context = 1024;   // one conversation: 1 GiB
    pc.parallel = 1;
    auto plan = [&] {
        mem::ModelDemand d;
        CHECK(app::card_demand(s, {0}, 1, 1, &d, 1024).empty(), "store: a demand");
        return mem::plan(f, d, pc);
    };
    const mem::PlanResult none = plan();
    CHECK(none.expert_ram_asked == 0 && none.expert_file == 0, "store: none named");
    CHECK(mem::to_string(none).find("RAM store") == std::string::npos && mem::to_json(none).find("file_cache") == std::string::npos,
          "store: none named, none shown");
    s.placement->expert_ram_bytes = 10 * G;
    s.placement->expert_file_bytes = 2 * G;
    const mem::PlanResult r = plan();
    CHECK(r.expert_ram == 10 * G && r.expert_vram == none.expert_vram, "store: granted whole (%llu)", (unsigned long long) r.expert_ram);
    CHECK(r.expert_ssd == r.expert_bytes - r.expert_vram - r.expert_ram, "store: the rest on the drive");
    CHECK(r.host_capacity == none.host_capacity - 2 * G, "store: the read cache is taken from the host");
    CHECK(mem::to_string(r).find("experts' RAM store") != std::string::npos &&
              mem::to_json(r).find("\"ram_asked_bytes\":10737418240,\"file_cache_bytes\":2147483648") != std::string::npos,
          "store: shown");
    CHECK(app::chats_room(r) == r.host_capacity - 10 * G && app::chats_room(none) == none.host_capacity,
          "store: the parked chats get the rest");
    // the grant against the cards' real slots: none off the cards, none taken; a whole store: all or what there is
    mem::ModelDemand d;
    CHECK(app::card_demand(s, {0}, 1, 1, &d, 1024).empty(), "store: a demand");
    mem::PlanResult g = r;
    mem::grant_expert_ram(g, d, 40 * G);
    CHECK(g.expert_ram == 0 && g.expert_ssd == 0 && app::chats_room(g) == g.host_capacity, "store: every expert on the cards, no RAM");
    CHECK(mem::to_string(g).find("read cache") != std::string::npos, "store: the read cache is still shown");
    mem::grant_expert_ram(g, d, 38 * G);
    CHECK(g.expert_ram == 2 * G && g.expert_ssd == 0, "store: two off the cards, two in RAM");
    d.expert_ram_whole = true, d.expert_ram_bytes = 41 * G;
    mem::grant_expert_ram(g, d, 38 * G);
    CHECK(g.expert_ram == 41 * G && g.expert_ssd == 0 && app::chats_room(g) == g.host_capacity - 41 * G, "whole store: all of them, once");
    d.expert_ram_pinned = true;
    g.host_pinned_capacity = g.kv_pinned + 5 * G;
    mem::grant_expert_ram(g, d, 38 * G);
    CHECK(g.expert_ram == 5 * G && g.expert_ssd == 2 * G, "pinned store: within the driver's limit");
    g.host_capacity = 3 * G;
    mem::grant_expert_ram(g, d, 38 * G);
    CHECK(app::chats_room(g) >= 1, "no room left is not no limit");
    f.ram_bytes = 16 * G;   // 4 of reserve, 2 of read cache, 1 to park the conversation: 9 are left
    const mem::PlanResult t = plan();
    CHECK(t.valid && t.expert_ram >= 9 * G - (2 << 20) && t.expert_ram <= 9 * G, "store: what the conversations leave (%llu)",
          (unsigned long long) t.expert_ram);
}

void toy_cases() {
    // a family that places nothing: its parts on the set's first card, no per-card demand (the host keeps it to one)
    sm::ModelConfig cfg;
    const sm::ModelSpec s = toy::describe(cfg);
    CHECK(!s.placement, "the toy reports no placement");
    const std::vector<int> pd = app::part_devices(s, {3});
    for (size_t i = 0; i < pd.size(); ++i)
        CHECK(pd[i] == (s.state[i].tiers == sm::Tier::host ? -1 : 3), "toy part %zu on the first card", i);
    mem::ModelDemand d;
    CHECK(!app::card_demand(s, {0, 1}, 2, 1, &d).empty(), "no placement: no per-card demand");
}


// ---- the store's runs and the K/V window (StoreConfig::window_cells), on the host seat: a block-major part (2 runs)
// grows, slides and parks run by run; a windowed part keeps the newest cells in its VRAM region and the rest in its
// host region; a VRAM-only part grows to the context; every position's bytes survive growth, slides and a park
uint8_t pat(size_t part, int64_t p, int64_t run, size_t i) { return (uint8_t) (part * 131 + p * 7 + run * 59 + i * 3); }

uint8_t* cell_at(const sm::StatePart& sp, const sm::PartView& v, int64_t p, int64_t run) {
    const size_t rb = (size_t) (sp.bytes_per_cell / (uint64_t) std::max(1, sp.blocks));
    if (p < v.split) return static_cast<uint8_t*>(v.host.base) + (size_t) (run * v.host.cells + p) * rb;
    return static_cast<uint8_t*>(v.vram.base) + (size_t) (run * v.vram.cells + p - v.split) * rb;
}

void write_cells(const sm::ModelSpec& s, const conv::Record& r, int64_t p0, int64_t p1) {
    for (size_t k = 0; k < s.state.size(); ++k) {
        const sm::StatePart& sp = s.state[k];
        if (!sp.bytes_per_cell) continue;
        const size_t rb = (size_t) (sp.bytes_per_cell / (uint64_t) std::max(1, sp.blocks));
        for (int64_t p = p0; p < p1; ++p)
            for (int64_t b = 0; b < std::max(1, sp.blocks); ++b)
                for (size_t i = 0; i < rb; ++i) cell_at(sp, r.views[k], p, b)[i] = pat(k, p, b, i);
    }
}

int bad_cells(const sm::ModelSpec& s, const conv::Record& r, int64_t p1) {
    int bad = 0;
    for (size_t k = 0; k < s.state.size(); ++k) {
        const sm::StatePart& sp = s.state[k];
        if (!sp.bytes_per_cell) continue;
        const size_t rb = (size_t) (sp.bytes_per_cell / (uint64_t) std::max(1, sp.blocks));
        for (int64_t p = 0; p < p1; ++p)
            for (int64_t b = 0; b < std::max(1, sp.blocks); ++b)
                for (size_t i = 0; i < rb; ++i) bad += cell_at(sp, r.views[k], p, b)[i] != pat(k, p, b, i);
    }
    return bad;
}

void window_cases() {
    sm::ModelSpec s;
    s.info.family = "window-test";
    sm::StatePart kv{"kv", sm::Tier::both, 8, 0, {}, {}, 0, 2};   // block-major: 2 runs of 4 B a cell
    sm::StatePart keys{"keys", sm::Tier::vram, 4, 0, {}, {}, 0, 1};
    sm::StatePart fixed{"fixed", sm::Tier::vram, 0, 64, {}, {}, 0, 1};
    s.state = {kv, keys, fixed};
    auto hm = mem::make_host_part_memory();
    for (int64_t window : {int64_t(0), int64_t(64)}) {
        conv::StoreConfig sc;
        sc.initial_cells = 16;
        sc.max_cells = 1024;
        sc.window_cells = window;
        sc.host_step_cells = 32;
        sc.part_dev = {0, 0, 0};
        conv::Store store(s, *hm, sc);
        std::string err;
        conv::Record* r = store.create(1, err);
        CHECK(r != nullptr, "window %lld: create (%s)", (long long) window, err.c_str());
        if (!r) continue;
        int64_t pos = 0;
        bool ok = true;
        for (int64_t need : {int64_t(10), int64_t(40), int64_t(70), int64_t(130), int64_t(300), int64_t(1000)}) {
            ok &= store.ensure_cells(*r, need + 4, err);
            write_cells(s, *r, pos, need);
            pos = need;
            ok &= bad_cells(s, *r, pos) == 0;
            if (window > 0) {
                ok &= r->views[0].vram.cells <= window && r->views[0].split + r->views[0].vram.cells >= need + 4;
                ok &= r->views[0].split == 0 || r->views[0].host.cells >= r->views[0].split;
            }
        }
        CHECK(ok, "window %lld: every position's bytes kept through growth and slides (%s)", (long long) window,
              err.c_str());
        if (window > 0) {
            CHECK(r->views[0].split > 0 && r->views[0].vram.cells == window,
                  "window: the K/V slid (split %lld, VRAM cells %lld)", (long long) r->views[0].split,
                  (long long) r->views[0].vram.cells);
            CHECK(r->views[1].split == 0 && r->views[1].vram.cells >= 1000, "window: the VRAM-only part grew to %lld",
                  (long long) r->views[1].vram.cells);
        }
        r->fed.assign((size_t) pos, 7);
        CHECK(store.park(*r, err) && r->tier == conv::Tier::host, "window %lld: parks", (long long) window);
        CHECK(store.make_resident(*r, err), "window %lld: comes back (%s)", (long long) window, err.c_str());
        CHECK(bad_cells(s, *r, pos) == 0, "window %lld: every position's bytes after park + restore", (long long) window);
        if (window > 0)
            CHECK(r->views[0].split > 0 && r->views[0].vram.cells <= window, "window: restored slid (split %lld)",
                  (long long) r->views[0].split);
        ok = store.ensure_cells(*r, pos + 24, err);
        write_cells(s, *r, pos, pos + 20);
        CHECK(ok && bad_cells(s, *r, pos + 20) == 0, "window %lld: decodes on after the restore", (long long) window);
        // G4: a read anew on the slid record (the loop's reuse 0 after a failed restore): the window back over
        // cell 0, and a read from 0 lands in it
        store.restart(*r);
        CHECK(r->fed.empty() && r->views[0].split == 0 && r->views[1].split == 0, "window %lld: restart at 0",
              (long long) window);
        ok = store.ensure_cells(*r, 44, err);
        write_cells(s, *r, 0, 40);
        CHECK(ok && bad_cells(s, *r, 40) == 0, "window %lld: a read from 0 after the restart", (long long) window);
    }

    // the plan: a windowed part's VRAM is the window, its K/V the host tier's; the VRAM-only part at the context
    // (a 16M context on 512 MiB cards: every cell in VRAM does not fit, the window does)
    shape(4, 512ull << 20);
    auto dm = mem::make_device_part_memory();
    sm::ModelSpec ps = s;
    ps.info.vocab = 16;
    ps.placement = sm::Placement{};
    ps.placement->layout = "single";
    ps.placement->devices.push_back(sm::DevicePlace{0, 0, "stage 0", {}, 1 << 20, 1 << 20, 0, 0});
    ps.placement->logits_dev = 0;
    for (sm::StatePart& p : ps.state) p.dev = 0;
    const int64_t ctx = 1 << 24;
    mem::ModelDemand full, win;
    CHECK(app::card_demand(ps, {0}, 2, 1, &full, ctx, 0).empty() &&
              app::card_demand(ps, {0}, 2, 1, &win, ctx, 4096).empty(),
          "window plan: demands");
    mem::PlanConfig pc;
    pc.max_context = (uint64_t) ctx;
    pc.parallel = 2;
    const mem::PlanResult a = mem::plan(app::card_facts({0}, *dm, 64ull << 30), full, pc);
    const mem::PlanResult b = mem::plan(app::card_facts({0}, *dm, 64ull << 30), win, pc);
    CHECK(a.devices.size() == 1 && a.devices[0].guarantee == 2ull * ctx * 12,
          "window plan: all in VRAM books 2 x 16M x 12 B (%llu)",
          (unsigned long long) (a.devices.empty() ? 0 : a.devices[0].guarantee));
    CHECK(b.devices.size() == 1 && b.devices[0].guarantee == 2ull * ctx * 4 + 2ull * 4096 * 8,
          "window plan: the VRAM-only part at 16M + the K/V's window (%llu)",
          (unsigned long long) (b.devices.empty() ? 0 : b.devices[0].guarantee));
    CHECK(b.kv_pinned == 2ull * ctx * 8 && b.pinned_need == b.kv_pinned,
          "window plan: the K/V's whole context against host RAM (%llu)", (unsigned long long) b.kv_pinned);
    CHECK(!a.valid && b.valid, "window plan: 16M fits a 512 MiB card only with the window (%d, %d)", (int) a.valid,
          (int) b.valid);
    // one pool: the seat says so, and the host then takes no window (host_main.cpp resolve_window)
    CHECK(!dm->unified() && !mem::make_host_part_memory()->unified(), "a card with its own memory is not unified");
    fake::Config one = fake::config();
    one.integrated = true;
    fake::configure(one);
    CHECK(mem::make_device_part_memory()->unified(), "an integrated GPU's memory is unified");
}
// SAGUARO_HOST_WINDOW_GROWS (the PLAN's four items, on the fake's cards): QFN's numbers (host_plan.hpp's
// WindowGrow - trigger 512 MiB, band 512 MiB, step 256 MiB, cell step 8192); the window grows into free card
// memory at a quiet point, gives under a need - the first to give, before the cache gives way again - does not
// swing (a give since the last quiet point takes nothing back), and the switch off changes nothing.
void window_grows_cases() {
    const app::WindowGrow g;
    CHECK(g.trigger_bytes == (512ull << 20) && g.band_bytes == (512ull << 20) && g.step_bytes == (256ull << 20) &&
              g.step_cells == 8192,
          "grows: QFN's numbers - trigger 512 MiB, band 512 MiB, step 256 MiB, cell step 8192");
    CHECK(g.band_top() == (1ull << 30), "grows: the band top is the trigger + the band (1 GiB)");
    // the band IS the hysteresis: a give-way that left the card AT the band top is never grown back by the sample
    // that sees it there (vram_giveway.hpp:60-67) - no swinging around one line
    CHECK(g.grow_ask(g.band_top(), 1ull << 30) == 0 && g.grow_ask(g.band_top() - 1, 1ull << 30) == 0,
          "grows: at or under the band top the window takes nothing");
    CHECK(g.grow_ask(g.band_top() + 1, 1ull << 30) == 1, "grows: one byte above the band top it takes one");
    CHECK(g.grow_ask(4ull << 30, 1ull << 30) == g.step_bytes, "grows: at most one step a round");
    CHECK(g.grow_ask(4ull << 30, 4096) == 4096 && g.grow_ask(4ull << 30, 0) == 0 && g.grow_ask(0, 1ull << 30) == 0,
          "grows: at most the room the records can use");
    CHECK(g.shrink_ask(g.trigger_bytes, 1ull << 30) == 0 && g.shrink_ask(g.trigger_bytes + 1, 1ull << 30) == 0,
          "gives: at or above the trigger the card is not being taken");
    CHECK(g.shrink_ask(0, 1ull << 30) == g.step_bytes && g.shrink_ask(0, 4096) == 4096 && g.shrink_ask(0, 0) == 0,
          "gives: at most one step and at most what is shrinkable");
    {
        app::WindowElastic el;
        el.init({2, 0});
        CHECK(el.index(0) == 1 && el.index(2) == 0 && el.index(3) == -1, "grows: the per-card give flag's seat");
    }

    // grows at a quiet point: the window takes the free card memory, every position's bytes kept
    {
        shape(1, 4ull << 30);
        auto mem = mem::make_device_part_memory();
        sm::ModelSpec s;
        s.info.family = "window-grows-test";
        s.state = {sm::StatePart{"kv", sm::Tier::both, 8, 0, {}, {}, 0, 2}};
        conv::StoreConfig sc;
        sc.initial_cells = 16;
        sc.max_cells = 1 << 20;
        sc.window_cells = 64;
        sc.host_step_cells = 64;
        sc.part_dev = {0};
        sc.window_floor = 8;
        conv::Store store(s, *mem, sc);
        std::string err;
        conv::Record* r = store.create(1, err);
        CHECK(r != nullptr && store.ensure_cells(*r, 1004, err), "grows: the conversation reads (%s)", err.c_str());
        if (r) {
            write_cells(s, *r, 0, 1004);
            CHECK(r->views[0].split > 0 && r->views[0].vram.cells == 64, "grows: slid at the load's window");
            app::WindowElastic el;
            el.on = true;
            el.init({0});
            el.quiet(store, *mem);
            CHECK(store.config().window_cells == 1036, "grows: the quiet point took the free card memory (%lld)",
                  (long long) store.config().window_cells);
            CHECK(r->views[0].vram.cells == 1036 && r->views[0].split == 0,
                  "grows: the window's cells came back onto the card (split %lld)", (long long) r->views[0].split);
            CHECK(bad_cells(s, *r, 1004) == 0, "grows: every position's bytes kept through the grow");
            CHECK(store.stats().window_grows == 1 && store.stats().window_grow_bytes == 7776, "grows: counted once, %llu bytes",
                  (unsigned long long) store.stats().window_grow_bytes);
        }
    }

    // gives under a need: the card refuses, the window gives first (before the cache gives way again), the need is
    // served and no conversation parks
    {
        shape(1, 2ull << 20);
        auto mem = mem::make_device_part_memory();
        sm::ModelSpec s;
        s.info.family = "window-gives-test";
        s.state = {sm::StatePart{"kv", sm::Tier::both, 8, 0, {}, {}, 0, 2},
                   sm::StatePart{"keys", sm::Tier::vram, 4, 0, {}, {}, 0, 1}};
        conv::StoreConfig sc;
        sc.initial_cells = 16;
        sc.max_cells = 1 << 20;
        sc.window_cells = 16384;
        sc.host_step_cells = 64;
        sc.part_dev = {0, 0};
        sc.window_floor = 1024;
        conv::Store* st = nullptr;
        std::vector<std::string> order;
        sc.window_give = [&st, &order](int dev, size_t bytes, uint64_t conv) -> uint64_t {
            order.push_back("give");
            return st->give_window(dev, bytes, conv);
        };
        sc.make_room = [&order](int, size_t, bool failed, uint64_t) {
            order.push_back(failed ? "cache-give-forced" : "cache-give");
        };
        conv::Store store(s, *mem, sc);
        st = &store;
        std::string err;
        conv::Record* a = store.create(1, err);
        if (a && store.ensure_cells(*a, 20000, err)) {
            write_cells(s, *a, 0, 20000);
            CHECK(a->views[0].vram.cells == 16384 && a->views[1].vram.cells == 32768, "gives: the first read at the window");
            const void* hog = mem->alloc(0, 1810240);   // somebody else's bytes: 24 KiB left free
            CHECK(hog != nullptr, "gives: the card is squeezed");
            conv::Record* b = store.create(2, err);
            CHECK(b != nullptr, "gives: the second conversation is admitted (%s)", err.c_str());
            if (b && store.ensure_cells(*b, 4000, err)) {
                write_cells(s, *b, 0, 4000);
                CHECK(store.stats().window_gives == 1 && store.stats().window_give_bytes == 106624,
                      "gives: the window gave (%llu gives, %llu bytes)",
                      (unsigned long long) store.stats().window_gives, (unsigned long long) store.stats().window_give_bytes);
                CHECK(store.config().window_cells == 3056, "gives: the window shrank to free the need (%lld)",
                      (long long) store.config().window_cells);
                bool gave = false, forced = false;
                for (const std::string& o : order) {
                    if (o == "give") gave = true;
                    if (o == "cache-give-forced") forced = true;
                }
                CHECK(gave && !forced, "gives: the window gave first - the cache never gave way again");
                const bool a_home = a->tier == conv::Tier::device;
                CHECK(a_home, "gives: nothing parked - the window's give was enough");
                if (a_home) {
                    CHECK(bad_cells(s, *a, 20000) == 0, "gives: the first conversation's bytes kept");
                    CHECK(a->views[0].split == 25136 && a->views[0].vram.cells == 3056,
                          "gives: the positions conserved (split %lld)", (long long) a->views[0].split);
                }
                CHECK(bad_cells(s, *b, 4000) == 0 && b->views[0].vram.cells == 4096, "gives: the second reads whole");
            } else {
                CHECK(false, "gives: the need was served (%s)", err.c_str());
            }
        } else {
            CHECK(false, "gives: the first conversation reads (%s)", err.c_str());
        }
    }

    // gives under a need the window cannot alone serve: the window gives first (down to its floor), then the cache
    // gives way again and the idle park serves the rest - the old order, the window ahead of it
    {
        shape(1, 2ull << 20);
        auto mem = mem::make_device_part_memory();
        sm::ModelSpec s;
        s.info.family = "window-gives-test";
        s.state = {sm::StatePart{"kv", sm::Tier::both, 8, 0, {}, {}, 0, 2},
                   sm::StatePart{"keys", sm::Tier::vram, 4, 0, {}, {}, 0, 1}};
        conv::StoreConfig sc;
        sc.initial_cells = 16;
        sc.max_cells = 1 << 20;
        sc.window_cells = 16384;
        sc.host_step_cells = 64;
        sc.part_dev = {0, 0};
        sc.window_floor = 1024;
        conv::Store* st = nullptr;
        std::vector<std::string> order;
        sc.window_give = [&st, &order](int dev, size_t bytes, uint64_t conv) -> uint64_t {
            order.push_back("give");
            return st->give_window(dev, bytes, conv);
        };
        sc.make_room = [&order](int, size_t, bool failed, uint64_t) {
            order.push_back(failed ? "cache-give-forced" : "cache-give");
        };
        conv::Store store(s, *mem, sc);
        st = &store;
        std::string err;
        conv::Record* a = store.create(1, err);
        if (a && store.ensure_cells(*a, 20000, err)) {
            write_cells(s, *a, 0, 20000);
            const void* hog = mem->alloc(0, 1810240);
            conv::Record* b = store.create(2, err);
            if (b && store.ensure_cells(*b, 20000, err)) {
                write_cells(s, *b, 0, 20000);
                int first_give = -1, first_forced = -1;
                for (size_t i = 0; i < order.size(); ++i) {
                    if (first_give < 0 && order[i] == "give") first_give = (int) i;
                    if (first_forced < 0 && order[i] == "cache-give-forced") first_forced = (int) i;
                }
                CHECK(first_give >= 0 && first_forced > first_give,
                      "gives: the window gave before the cache gave way again (%d, %d)", first_give, first_forced);
                CHECK(store.stats().window_gives == 1 && store.config().window_cells == 1024,
                      "gives: the window gave what it could, down to its floor (%llu, %lld)",
                      (unsigned long long) store.stats().window_gives, (long long) store.config().window_cells);
                CHECK(a->tier == conv::Tier::host && store.stats().short_parks == 1,
                      "gives: the idle park served the rest, as today");
                CHECK(bad_cells(s, *b, 20000) == 0, "gives: the served conversation reads whole");
            } else {
                CHECK(false, "gives: the need was served (%s)", err.c_str());
            }
        } else {
            CHECK(false, "gives: the first conversation reads (%s)", err.c_str());
        }
    }

    // does not swing: a need's give arms the rule - the next quiet point takes nothing back; the one after (no give
    // between) takes (QFN's round rule: a round that gives does not also grow)
    {
        shape(1, 4ull << 30);
        auto mem = mem::make_device_part_memory();
        sm::ModelSpec s;
        s.info.family = "window-swing-test";
        s.state = {sm::StatePart{"kv", sm::Tier::both, 8, 0, {}, {}, 0, 2}};
        conv::StoreConfig sc;
        sc.initial_cells = 16;
        sc.max_cells = 1 << 20;
        sc.window_cells = 16384;
        sc.host_step_cells = 64;
        sc.part_dev = {0};
        sc.window_floor = 1024;
        app::WindowElastic el;
        el.on = true;
        el.init({0});
        conv::Store* st = nullptr;
        sc.window_give = [&st, &el](int dev, size_t bytes, uint64_t conv) -> uint64_t {
            return el.give(*st, dev, bytes, conv);
        };
        conv::Store store(s, *mem, sc);
        st = &store;
        std::string err;
        conv::Record* r = store.create(1, err);
        CHECK(r != nullptr && store.ensure_cells(*r, 20000, err), "no-swing: the conversation reads (%s)", err.c_str());
        if (r) {
            write_cells(s, *r, 0, 20000);
            const uint64_t got = el.give(store, 0, 65536, r->id);
            CHECK(got == 65536 && store.config().window_cells == 8192,
                  "no-swing: the need's give freed 64 KiB (%llu, cap %lld)", (unsigned long long) got,
                  (long long) store.config().window_cells);
            el.quiet(store, *mem);   // the give since the last quiet point takes nothing back
            CHECK(store.config().window_cells == 8192 && store.stats().window_grows == 0,
                  "no-swing: the quiet point after a give takes nothing back (%lld)",
                  (long long) store.config().window_cells);
            CHECK(bad_cells(s, *r, 20000) == 0, "no-swing: every byte kept through the give");
            el.quiet(store, *mem);   // no give between: the window takes the free card memory
            CHECK(store.config().window_cells == 16384 && store.stats().window_grows == 1,
                  "no-swing: the next quiet point takes (%lld)", (long long) store.config().window_cells);
            CHECK(r->views[0].vram.cells == 16384 && r->views[0].split == 11808 && bad_cells(s, *r, 20000) == 0,
                  "no-swing: the window grew back, every byte kept (split %lld)", (long long) r->views[0].split);
        }
    }

    // the switch off changes nothing: the window stays exactly the load's resolve_window decision
    {
        shape(1, 4ull << 30);
        auto mem = mem::make_device_part_memory();
        sm::ModelSpec s;
        s.info.family = "window-off-test";
        s.state = {sm::StatePart{"kv", sm::Tier::both, 8, 0, {}, {}, 0, 2}};
        conv::StoreConfig sc;
        sc.initial_cells = 16;
        sc.max_cells = 1 << 20;
        sc.window_cells = 16384;
        sc.host_step_cells = 64;
        sc.part_dev = {0};
        sc.window_floor = 1024;
        app::WindowElastic el;
        el.on = false;   // SAGUARO_HOST_WINDOW_GROWS off: nothing runs
        el.init({0});
        conv::Store* st = nullptr;
        sc.window_give = [&st, &el](int dev, size_t bytes, uint64_t conv) -> uint64_t {
            return el.give(*st, dev, bytes, conv);
        };
        conv::Store store(s, *mem, sc);
        st = &store;
        std::string err;
        conv::Record* r = store.create(1, err);
        CHECK(r != nullptr && store.ensure_cells(*r, 20000, err), "off: the conversation reads (%s)", err.c_str());
        if (r) {
            write_cells(s, *r, 0, 20000);
            el.quiet(store, *mem);
            CHECK(store.config().window_cells == 16384 && store.stats().window_grows == 0,
                  "off: the quiet point changed nothing (%lld)", (long long) store.config().window_cells);
            CHECK(el.give(store, 0, 1ull << 30, r->id) == 0 && store.config().window_cells == 16384,
                  "off: the give returns nothing");
            CHECK(store.stats().window_gives == 0 && bad_cells(s, *r, 20000) == 0, "off: nothing moved, nothing counted");
        }
    }
}
// hunt-models-143 probes: WindowFacts::cell_bytes is one record's per-cell bytes (host_plan.hpp's
// WindowElastic::quiet divides the grow ask by cell_bytes * records), and resize_window moves regions
// even when the starting cap is 0 (all VRAM) - the windowed() check in move_record_window must use
// the target cap, not the old one.
void window_hunt_cases() {
    shape(1, 4ull << 30);
    auto mem = mem::make_device_part_memory();
    sm::ModelSpec s;
    s.info.family = "window-hunt-test";
    s.state = {sm::StatePart{"kv", sm::Tier::both, 8, 0, {}, {}, 0, 2}};
    conv::StoreConfig sc;
    sc.initial_cells = 16;
    sc.max_cells = 1 << 20;
    sc.window_cells = 64;
    sc.host_step_cells = 64;
    sc.part_dev = {0};
    sc.window_floor = 8;
    conv::Store store(s, *mem, sc);
    std::string err;
    conv::Record* a = store.create(1, err);
    conv::Record* b = store.create(2, err);
    CHECK(a && b, "hunt: two records (%s)", err.c_str());
    if (a && b) {
        CHECK(store.ensure_cells(*a, 1004, err) && store.ensure_cells(*b, 1004, err), "hunt: reads (%s)", err.c_str());
        write_cells(s, *a, 0, 1004);
        write_cells(s, *b, 0, 1004);
        const conv::Store::WindowFacts f = store.window_facts(0);
        CHECK(f.records == 2 && f.cell_bytes == 8,
              "hunt: cell_bytes is one record's (records %lld, cell_bytes %llu)", (long long) f.records,
              (unsigned long long) f.cell_bytes);
        app::WindowElastic el;
        el.on = true;
        el.init({0});
        el.quiet(store, *mem);
        CHECK(store.config().window_cells == 1036, "hunt: quiet grows by ask/(cell_bytes*records) (%lld)",
              (long long) store.config().window_cells);
        CHECK(bad_cells(s, *a, 1004) == 0 && bad_cells(s, *b, 1004) == 0, "hunt: bytes kept through quiet grow");
    }
}
void window_hunt_resize_cases() {
    shape(1, 4ull << 30);
    auto mem = mem::make_device_part_memory();
    sm::ModelSpec s;
    s.info.family = "window-hunt-test";
    s.state = {sm::StatePart{"kv", sm::Tier::both, 8, 0, {}, {}, 0, 2}};
    std::string err;
    for (const int64_t from : {0, 1 << 20}) {   // resize from no cap or a cap of the whole context (all VRAM): the regions shrink
        conv::StoreConfig sc0;
        sc0.initial_cells = 16;
        sc0.max_cells = 1 << 20;
        sc0.window_cells = from;
        sc0.host_step_cells = 64;
        sc0.part_dev = {0};
        sc0.window_floor = 8;
        conv::Store store0(s, *mem, sc0);
        conv::Record* r = store0.create(1, err);
        CHECK(r != nullptr, "hunt: create at window 0 (%s)", err.c_str());
        if (r) {
            CHECK(store0.ensure_cells(*r, 1004, err), "hunt: read at window 0 (%s)", err.c_str());
            write_cells(s, *r, 0, 1004);
            CHECK(r->views[0].vram.cells > 64, "hunt: at window 0 the whole region is VRAM (%lld)",
                  (long long) r->views[0].vram.cells);
            CHECK(store0.resize_window(64, err), "hunt: resize 0 -> 64 (%s)", err.c_str());
            CHECK(r->views[0].vram.cells == 64, "hunt: resize from 0 shrinks the VRAM region (%lld)",
                  (long long) r->views[0].vram.cells);
            CHECK(bad_cells(s, *r, 1004) == 0, "hunt: bytes kept through resize from 0");
        }
    }
}
// F6: a slide moves the window's kept half down in place - the card never holds a second window (the plan's
// transient is half the largest part). A counting seat over the host one: the device bytes' peak through slides.
struct CountingMemory final : mem::PartMemory {
    std::unique_ptr<mem::PartMemory> m = mem::make_host_part_memory();
    std::map<void*, size_t> live;
    uint64_t now = 0, peak = 0;
    void* alloc(int dev, size_t bytes) override {
        void* p = m->alloc(dev, bytes);
        if (p && dev >= 0) live[p] = bytes, now += bytes, peak = std::max(peak, now);
        return p;
    }
    void release(void* p, int dev) override {
        auto it = live.find(p);
        if (it != live.end()) now -= it->second, live.erase(it);
        m->release(p, dev);
    }
    uint64_t pinned_now = 0, pinned_peak = 0;
    std::map<void*, size_t> pinned;
    void* alloc_pinned(size_t bytes) override {
        void* p = m->alloc_pinned(bytes);
        if (p) pinned[p] = bytes, pinned_now += bytes, pinned_peak = std::max(pinned_peak, pinned_now);
        return p;
    }
    void release_pinned(void* p) override {
        auto it = pinned.find(p);
        if (it != pinned.end()) pinned_now -= it->second, pinned.erase(it);
        m->release_pinned(p);
    }
    bool copy(void* d, int dd, const void* s, int sd, size_t n) override { return m->copy(d, dd, s, sd, n); }
    bool device_backed() const override { return false; }
    void mem_info(int dev, size_t* f, size_t* t) override { m->mem_info(dev, f, t); }
    const char* name() const override { return "counting"; }
};

void slide_in_place() {
    sm::ModelSpec s;
    s.info.family = "window-test";
    s.state = {sm::StatePart{"kv", sm::Tier::both, 8, 0, {}, {}, 0, 2}};
    CountingMemory cm;
    conv::StoreConfig sc;
    sc.initial_cells = 16;
    sc.max_cells = 4096;
    sc.window_cells = 64;
    sc.host_step_cells = 64;
    sc.part_dev = {0};
    conv::Store store(s, cm, sc);
    std::string err;
    conv::Record* r = store.create(1, err);
    CHECK(r != nullptr, "slide: create");
    if (!r) return;
    bool ok = store.ensure_cells(*r, 60, err);
    write_cells(s, *r, 0, 56);
    const uint64_t full = cm.now, before = cm.peak;
    int64_t pos = 56;
    for (int64_t need : {int64_t(80), int64_t(120), int64_t(200), int64_t(400)}) {
        ok &= store.ensure_cells(*r, need + 4, err);
        write_cells(s, *r, pos, need);
        pos = need;
        ok &= bad_cells(s, *r, pos) == 0;
    }
    CHECK(ok && r->views[0].split > 0, "slide: the window slid, every byte kept (%s)", err.c_str());
    CHECK(cm.peak == before && cm.now == full, "slide: in place - the device peak stays %llu (got %llu, now %llu)",
          (unsigned long long) before, (unsigned long long) cm.peak, (unsigned long long) cm.now);
}
// F8: a windowed conversation parks without copying its host tier (it stays in RAM, kept with the record: only the
// VRAM window's cells come over), comes back with every byte, and saves to a file streamed from the regions that
// a second store reads back whole
void park_keeps_the_host_tier() {
    sm::ModelSpec s;
    s.info.family = "window-test";
    s.state = {sm::StatePart{"kv", sm::Tier::both, 8, 0, {}, {}, 0, 2}, sm::StatePart{"keys", sm::Tier::vram, 4, 0, {}, {}, 0, 1},
               sm::StatePart{"fixed", sm::Tier::vram, 0, 64, {}, {}, 0, 1}};
    const std::string dir =
        (std::filesystem::temp_directory_path() / ("host_place_test_park_" + std::to_string(TEST_GETPID()))).string();
    CountingMemory cm;
    conv::StoreConfig sc;
    sc.initial_cells = 16;
    sc.max_cells = 4096;
    sc.window_cells = 64;
    sc.host_step_cells = 64;
    sc.part_dev = {0, 0, 0};
    sc.dir = dir;
    sc.identity = "park-test";
    std::string err;
    int64_t pos = 0;
    {
        conv::Store store(s, cm, sc);
        conv::Record* r = store.create(1, err);
        CHECK(r != nullptr, "park: create");
        if (!r) return;
        bool ok = true;
        for (int64_t need : {int64_t(40), int64_t(120), int64_t(400), int64_t(1000)}) {
            ok &= store.ensure_cells(*r, need + 4, err);
            write_cells(s, *r, pos, need);
            pos = need;
        }
        r->fed.assign((size_t) pos, 7);
        CHECK(ok && r->views[0].split > 0, "park: the window slid (%s)", err.c_str());
        void* host = r->views[0].host.base;
        const uint64_t pinned = cm.pinned_now, peak = cm.pinned_peak;
        CHECK(store.park(*r, err) && r->tier == conv::Tier::host, "park: parks (%s)", err.c_str());
        CHECK(r->kept.size() == 3 && r->kept[0].base == host && cm.pinned_now == pinned && cm.pinned_peak == peak,
              "park: the host tier kept in place, nothing copied (%llu -> %llu pinned)", (unsigned long long) pinned,
              (unsigned long long) cm.pinned_now);
        CHECK(r->parked[0].size() == (size_t) (pos - r->kept_split[0]) * 8, "park: only the window's cells came over");
        CHECK(store.save(*r, err), "park: saves the parked record (%s)", err.c_str());
        CHECK(store.make_resident(*r, err) && bad_cells(s, *r, pos) == 0 && r->views[0].host.base == host,
              "park: back with every byte, the same host tier (%s)", err.c_str());
        r->dirty = true;
        CHECK(store.save(*r, err), "park: saves the device record, streamed (%s)", err.c_str());
    }
    {
        conv::Store store(s, cm, sc);
        CHECK(store.load_dir() == 1, "park: the file reads back");
        conv::Match m = store.match(std::vector<int32_t>((size_t) pos + 1, 7), 1);
        const bool res = m.rec && store.make_resident(*m.rec, err);
        CHECK(res && bad_cells(s, *m.rec, pos) == 0, "park: the file's conversation has every byte (%d %d %d: %s)",
              (int) !!m.rec, (int) res, res ? bad_cells(s, *m.rec, pos) : -1, err.c_str());
    }
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}
// G3: the cache gives way at most down to its floor - a refusal past it gives what is left (whole slots), is
// counted and said once, and a quiet point's take-back opens the floor again
void budget_floor() {
    app::CacheFit f;
    f.slots = {10};
    f.floor = {4};
    f.slot_bytes = {100};
    app::CardBudget b;
    b.init({3}, {1000}, f);
    uint64_t cache = 10 * 100, asked = 0;
    b.give_way = [&](int, uint64_t want) {
        asked += want;
        const uint64_t n = std::min<uint64_t>(cache, (want + 99) / 100 * 100);
        cache -= n;
        return n;
    };
    b.take_back = [&](int, uint64_t want) {
        const uint64_t n = std::min<uint64_t>(want / 100 * 100, 1000 - cache);
        cache += n;
        return n;
    };
    CHECK(b.make_room(3, 1000, 250, false) == 300 && cache == 700, "floor: a growth gives way whole slots");
    CHECK(b.make_room(3, 1250, 900, true) == 300 && cache == 400 && b.floor_hits == 1,
          "floor: a refusal past the floor gives only down to it (cache %llu)", (unsigned long long) cache);
    CHECK(b.make_room(3, 1250, 100, true) == 0 && cache == 400 && b.floor_hits == 2, "floor: at the floor nothing more");
    {
        auto c = b;
        CHECK(c.quiet(3, 0, true, ~0ull) == 0 && c.given == b.given && b.gave[0], "floor: less than asked for is left");
    }
    CHECK(b.quiet(3, 0) == 0 && b.quiet(3, 0) > 0 && cache > 400 && b.make_room(3, 0, 100, true) == 100, "floor: the take-back opens it again");

    // Model::short_of: the family's word gives within the budget too, down to the floor and never as a refusal
    app::CardBudget s;
    s.init({3}, {1000}, f);
    cache = 1000;
    s.give_way = b.give_way;
    CHECK(s.make_room(3, 0, 50, false, 0, 150) == 200 && cache == 800, "short_of: a growth inside the budget still gives what the card is short of");
    CHECK(s.make_room(3, 0, 50, false, 0, 0) == 0 && cache == 800, "short_of: nothing with room on the card");
    CHECK(s.make_room(3, 0, 50, false, 0, 5000) == 400 && cache == 400 && s.floor_hits == 0, "short_of: at most down to the floor");

    // G5: a quiet point right after a growth keeps that growth's worth (no give-way / take-back round per step)
    app::CardBudget h;
    h.init({3}, {1000}, f);
    cache = 1000;
    h.give_way = b.give_way;
    h.take_back = b.take_back;
    CHECK(h.make_room(3, 1000, 250, false) == 300, "hysteresis: a growth gives way");
    CHECK(h.quiet(3, 1100) == 0 && cache == 700, "hysteresis: the quiet point right after a give-way takes nothing");
    CHECK(h.make_room(3, 1300, 100, false) == 100 && h.quiet(3, 1100) == 0, "hysteresis: nor after the next growth");
    CHECK(h.quiet(3, 1100) == 300 && cache == 900, "hysteresis: the next quiet point with no growth takes it back");

    // a cache that takes more than it held at load (idle conversations' room) gives all of it back again
    app::CardBudget u;
    f.floor = {0};
    cache = 500;
    u.give_way = b.give_way;
    u.take_back = b.take_back;
    f.slots = {5};
    u.init({3}, {1000}, f);
    CHECK(u.quiet(3, 600) == 400 && cache == 900, "past the load: idle room goes to the cache");
    CHECK(u.make_room(3, 600, 900, false) == 900 && cache == 0 && !u.floor_hits, "past the load: and all of it comes back");
}

#if !defined(_WIN32)   // (stderr capture is pipe / dup2 - POSIX-only; the Windows build does not compile the tests)
std::string capture_stderr(const std::function<void()>& run) {
    std::string text;
    std::fflush(stderr);
    int fds[2] = {-1, -1};
    const int saved = dup(STDERR_FILENO);
    if (pipe(fds) == 0 && saved >= 0) {
        dup2(fds[1], STDERR_FILENO);
        close(fds[1]);
        run();
        std::fflush(stderr);
        dup2(saved, STDERR_FILENO);
        char buf[4096];
        ssize_t got;
        while ((got = read(fds[0], buf, sizeof buf)) > 0) text.append(buf, (size_t) got);
    }
    if (saved >= 0) close(saved);
    if (fds[0] >= 0) close(fds[0]);
    return text;
}
#endif

// host-wait-shortfall-142 step 9: one log line per give and per take-back, with the owner, the bytes and
// the chat it was for (a take-back serves no single chat: for_conv=none).  Both family caches go through
// CardBudget - NemoChonk's expert cache and Glimmer's host-held weights (load_units' name) - no behaviour
// change: the same give / take-back amounts budget_floor pins.
void budget_log_cases() {
    app::CacheFit f;
    f.slots = {10};
    f.floor = {4};
    f.slot_bytes = {100};
    for (const auto [name, conv] : {std::pair<const char*, uint64_t>{"expert cache", 42},
                                    std::pair<const char*, uint64_t>{"host-held weights:", 7}}) {
        // b and cache live in this frame, not in a factory's: give_way / take_back hold references to
        // cache and outlive any factory call (a rig lambda that returned them read a dead stack slot -
        // dangle_repro in the plan's scratch shows the give log then fails wherever that slot is reused)
        app::CardBudget b;
        uint64_t cache = 10 * 100;
        f.name = name;
        b.init({3}, {1000}, f);
        b.give_way = [&](int, uint64_t want) {
            const uint64_t n = std::min<uint64_t>(cache, (want + 99) / 100 * 100);
            cache -= n;
            return n;
        };
        b.take_back = [&](int, uint64_t want) {
            const uint64_t n = std::min<uint64_t>(want / 100 * 100, 1000 - cache);
            cache += n;
            return n;
        };
        uint64_t gave = 0;
        std::string give_text;
#if !defined(_WIN32)
        give_text = capture_stderr([&] { gave = b.make_room(3, 1000, 250, false, conv); });
#else
        gave = b.make_room(3, 1000, 250, false, conv);
#endif
        CHECK(gave == 300, "give log: a growth gives way whole slots (%s)", name);
        CHECK(b.quiet(3, 0) == 0, "give log: the quiet point right after a give takes nothing (%s)", name);
        uint64_t took = 0;
        std::string take_text;
#if !defined(_WIN32)
        take_text = capture_stderr([&] { took = b.quiet(3, 0); });
#else
        took = b.quiet(3, 0);
#endif
        CHECK(took > 0, "give log: the next quiet point takes back (%s)", name);
#if !defined(_WIN32)
        CHECK(give_text.find("mem.give") != std::string::npos &&
                  give_text.find(std::string("owner=") + name) != std::string::npos &&
                  give_text.find("bytes=300") != std::string::npos &&
                  give_text.find("for_conv=" + std::to_string(conv)) != std::string::npos,
              "give log: one mem.give line with owner, bytes and for_conv (%s)", name);
        CHECK(take_text.find("mem.take_back") != std::string::npos &&
                  take_text.find(std::string("owner=") + name) != std::string::npos &&
                  take_text.find("bytes=" + std::to_string(took)) != std::string::npos &&
                  take_text.find("for_conv=none") != std::string::npos,
              "give log: one mem.take_back line with owner and bytes (%s)", name);
#endif
    }
}

// host-pictures-141 step 3: the vision loan is booked in the per-card demand too - a spec whose family
// declares a tower carries its peak into the plan (D-031: the planner counts it into the first card's must
// and the K/V guarantee yields to it); a spec without one books none
void vision_loan_cases() {
    sm::ModelSpec vis;
    vis.info.family = "pic-test";
    vis.info.vocab = 64;
    sm::Placement pl;
    pl.layout = "single";
    sm::DevicePlace dp;
    dp.dev = 0;
    dp.weight_bytes = 1024;
    pl.devices.push_back(dp);
    vis.placement = pl;
    sm::VisionSpec v;
    v.peak_bytes = 4096;
    v.tokens_per_picture = 4;
    vis.vision = v;
    mem::ModelDemand d;
    const std::string w = app::card_demand(vis, {0}, 2, 4, &d, 64);
    CHECK(w.empty(), "the minimal spec places: %s", w.c_str());
    CHECK(d.vision_loan_bytes == 4096, "the loan is booked in the card demand (%llu)",
          (unsigned long long) d.vision_loan_bytes);
    {   // what the host makes of the declaration: the file in the pack's folder alone books and serves nothing
        sm::ModelSpec s = vis;
        app::picture_facts(s, true);
        CHECK(!s.vision, "a tower the family does not serve (Glimmer's mmproj) is none");
        s = vis;
        s.vision->served = s.vision->on_card = true;
        app::picture_facts(s, false);
        CHECK(!s.vision, "no mmproj in the config: no pictures, no loan");
        s = vis;
        s.vision->served = s.vision->on_card = true;
        app::picture_facts(s, true);
        CHECK(s.vision && s.vision->peak_bytes == 4096, "a tower on a card: its peak is a loan");
        s.vision->on_card = false;
        app::picture_facts(s, true);
        CHECK(s.vision && s.vision->peak_bytes == 0, "a tower on the CPU: pictures without a loan");
        // the plan itself, through picture_facts: on a card the peak is booked, on the CPU nothing is reserved
        // (mmproj-reserve-142 step 1: fewer experts must not be priced out for a CPU encoder)
        auto loan_of = [&](const sm::ModelSpec& filtered) {
            mem::ModelDemand dd;
            CHECK(app::card_demand(filtered, {0}, 2, 4, &dd, 64).empty(), "the filtered spec places");
            return dd.vision_loan_bytes;
        };
        s = vis;   // (a fresh declaration: picture_facts zeroes the peak, so a re-check needs it restored)
        s.vision->served = s.vision->on_card = true;
        app::picture_facts(s, true);
        CHECK(loan_of(s) == 4096, "the plan with an encoder on the card books its peak (%llu)",
              (unsigned long long) loan_of(s));
        s = vis;
        s.vision->served = true;   // on_card stays false: the CPU encoder
        app::picture_facts(s, true);
        CHECK(loan_of(s) == 0, "the plan with an encoder on the CPU reserves nothing (%llu)",
              (unsigned long long) loan_of(s));
    }
    vis.vision.reset();
    mem::ModelDemand d2;
    app::card_demand(vis, {0}, 2, 4, &d2, 64);
    CHECK(d2.vision_loan_bytes == 0, "a family without a tower books no loan");
    CHECK(d.overhead_host_bytes == d2.overhead_host_bytes + saguaro::sched::kPicCacheBytes,
          "the kept picture encodings' host RAM is booked with a tower (%llu, without one %llu)",
          (unsigned long long) d.overhead_host_bytes, (unsigned long long) d2.overhead_host_bytes);
}

// the automatic window is the widest the cards hold (host_main.cpp resolve_window), for a family with an expert cache
// and one without
void widest_window_cases() {
    CHECK(app::widest_window(32768, 262144, [](int64_t) { return false; }) == 32768, "widest: nothing wider fits");
    CHECK(app::widest_window(32768, 262144, [](int64_t) { return true; }) == 258048, "widest: stays under the context");
    CHECK(app::widest_window(32768, 32769, [](int64_t) { return true; }) == 32768, "widest: no step under the context");
    CHECK(app::widest_window(32768, 262144, [](int64_t c) { return c <= 100000; }) == 98304, "widest: whole steps");
    const std::vector<int> devs{0, 1, 2, 3};
    const int64_t ctx = 1 << 24;
    shape(4, 1ull << 30);
    auto m = mem::make_device_part_memory();
    const std::pair<const char*, sm::ModelSpec> fams[] = {
        {"nemochonk", nemochonk::model::describe(config(nemochonk::ref::fixture("tiny-mx.blk.gguf"), devs, *m))},
        {"glimmer", sm::glimmer::describe_config(config(glimmer::ref::fixture("tiny-glimmer.gguf"), devs, *m, "layer-split"))}};
    for (const auto& [name, s] : fams) {
        const auto plan = [&, &s = s](int64_t window) {
            mem::ModelDemand d;
            (void) app::card_demand(s, devs, 2, 4, &d, ctx, window);
            mem::PlanConfig pc;
            pc.max_context = (uint64_t) ctx;
            pc.parallel = 2;
            return mem::plan(app::card_facts(devs, *m, 1ull << 45), d, pc);
        };
        CHECK(s.caps.kv_host_tier, "%s has a host tier", name);
        shape(4, 1ull << 40);
        uint64_t need = 0;   // cards that just hold a window of 100000 cells
        for (const mem::DeviceLine& l : plan(100000).devices) need = std::max<uint64_t>(need, l.need + (1ull << 40) - l.have);
        shape(4, need);
        CHECK(!plan(0).valid && plan(32768).valid, "%s: the whole context does not fit, the least window does", name);
        const int64_t w = app::widest_window(32768, ctx, [&](int64_t c) { return plan(c).valid; });
        CHECK(w >= 98304 && plan(w).valid && !plan(w + 4096).valid, "%s: the widest window that fits (%lld)", name,
              (long long) w);
    }
}
}  // namespace

// --plan judges the card, not what is free on it now: an update asks while the model itself still runs
void plan_while_serving() {
    shape(2, 8ull << 30);
    auto dm = mem::make_device_part_memory();
    void* held = dm->alloc(1, 6ull << 30);   // the running model's memory
    CHECK(held != nullptr, "plan while serving: 6 of card 1's 8 GiB taken");
    const mem::MachineFacts load = app::card_facts({0, 1}, *dm, 64ull << 30);
    const mem::MachineFacts plan = app::card_facts({0, 1}, *dm, 64ull << 30, 0, true);
    CHECK(load.devices.size() == 2 && load.devices[1].vram_bytes <= 2ull << 30,
          "a load counts the free room (%llu)", (unsigned long long) load.devices[1].vram_bytes);
    CHECK(plan.devices.size() == 2 && plan.devices[1].vram_bytes == (8ull << 30) - app::kPlanCardKeep,
          "--plan counts the card (%llu)", (unsigned long long) plan.devices[1].vram_bytes);
    CHECK(plan.devices[0].vram_bytes >= load.devices[0].vram_bytes, "--plan never counts less than is free");
    dm->release(held, 1);
}

void kv_format_cases() {
    sm::ModelSpec s;
    s.info.family = "x", s.info.vocab = 1;
    CHECK(app::kv_refusal(s, "").empty() && !app::kv_refusal(s, "q8").empty(), "kv: a family without a choice refuses a name");
    s.caps.kv_formats = {"f16", "q8"};
    CHECK(app::kv_refusal(s, "q8").empty() && !app::kv_refusal(s, "q4").empty(), "kv: the declared ones only");
}

int main() {
    try {
        kv_format_cases();
        slide_in_place();
        budget_floor();
        budget_log_cases();
        park_keeps_the_host_tier();
        nemochonk_cases();
        capability_cases();
        glimmer_cases();
        toy_cases();
        expert_store_cases();
        host_ram_cases();
        window_cases();
        window_grows_cases();
        window_hunt_cases();
        window_hunt_resize_cases();
        vision_loan_cases();
        widest_window_cases();
        plan_while_serving();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        ++g_fail;
    }
    std::fprintf(stderr, "host_place_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
