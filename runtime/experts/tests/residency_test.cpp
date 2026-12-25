// runtime/experts/tests/residency_test.cpp - the five rules PLAN-rt-experts-residency step 3 names, each
// pinned: (1) never an expert skipped (no Turbo here), (2) a step's experts never dropped while it runs,
// (3) the same input gives the same placement, (4) a give-up of N bytes frees >= N or says how much it
// could, (5) the profile file format of today's engines is read as it is.  CPU only, no GPU, no engine:
// a fake Mover stands in for the engine's / the arena's byte movement, and the profile fixtures are
// written under the build tree (RESIDENCY_TEST_DIR, inside the worktree - never /tmp).  Build: see
// CMakeLists.txt's residency_test.
#include "saguaro/experts/residency.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace saguaro::experts;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}

// The fake Mover: counts the three moves the policy drives, and can refuse them (a failed move changes
// nothing, the policy moves on - the header's contract).
struct FakeMover : Mover {
    int uploads = 0, drops = 0, computes = 0;
    bool fail_upload = false, fail_drop = false;
    bool upload(int64_t, int64_t, int) override {
        if (fail_upload) return false;
        ++uploads;
        return true;
    }
    bool drop(int64_t, int64_t) override {
        if (fail_drop) return false;
        ++drops;
        return true;
    }
    void compute_on_cpu(int64_t, int64_t) override { ++computes; }
};

// A small, fully known geometry: 2 layers x 4 experts = 8 pairs; layer 0's blobs are 10 bytes, layer 1's
// 20.  Two cards, a layer split (layer 0 -> card 0, layer 1 -> card 1), each with enough slots to hold
// its layer's experts plus a spare.  No pair sharing (EP) in the base facts; the EP tests add one.
Facts base_facts() {
    Facts f;
    f.geo.n_layers = 2;
    f.geo.n_expert = 4;
    f.geo.layer_bytes = {10, 20};
    f.cards.push_back({0, {10, 10, 10, 10, 20, 20}});   // card 0: room 90
    f.cards.push_back({1, {10, 10, 20, 20}});           // card 1: room 60
    f.layer_card = {0, 1};
    f.ram_budget = 100;
    return f;
}

// Usage with a clear heat order so hottest/coldest are known: heat(l,e) = a fixed table.
Usage base_usage() {
    Usage u;
    u.n_layers = 2;
    u.n_expert = 4;
    // layer 0: e0 hottest ... e3 coldest; layer 1: e2 hottest ... e0 coldest
    u.live = {
        /* L0 */ 40, 30, 20, 10,
        /* L1 */ 5, 15, 50, 25,
    };
    return u;
}

const char* test_dir() {
#ifdef RESIDENCY_TEST_DIR
    return RESIDENCY_TEST_DIR;
#else
    return ".";
#endif
}

void write_bytes(const fs::path& p, const std::string& bytes) {
    std::ofstream f(p, std::ios::binary);
    f.write(bytes.data(), (std::streamsize) bytes.size());
}

void put_u32(std::string& s, uint32_t v) {
    s.push_back((char) (v & 0xff));
    s.push_back((char) ((v >> 8) & 0xff));
    s.push_back((char) ((v >> 16) & 0xff));
    s.push_back((char) ((v >> 24) & 0xff));
}
void put_u16(std::string& s, uint16_t v) {
    s.push_back((char) (v & 0xff));
    s.push_back((char) ((v >> 8) & 0xff));
}
void put_i32(std::string& s, int32_t v) { put_u32(s, (uint32_t) v); }
void put_f32(std::string& s, float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    put_u32(s, u);
}

// ---- rule 1: never an expert skipped --------------------------------------------------------------
void rule_never_skipped() {
    Facts f = base_facts();
    Usage u = base_usage();
    Residency r(f, u);
    FakeMover m;
    r.place_at_load(m);

    // Every in-range pair, served: a VRAM pair is a hit (the mover is not touched); a Ram/File pair runs
    // the mover's compute_on_cpu.  Nothing is ever skipped.
    for (int64_t l = 0; l < f.geo.n_layers; ++l)
        for (int64_t e = 0; e < f.geo.n_expert; ++e) {
            const int before = m.computes;
            const uint64_t hits_before = r.stats().vram_hits;
            const Tier t = r.serve(l, e, m);
            if (t == Tier::Vram) {
                check(m.computes == before, "rule1: a VRAM pair must not run compute_on_cpu");
                check(r.stats().vram_hits == hits_before + 1, "rule1: a VRAM pair counts a hit");
            } else {
                check(m.computes == before + 1, "rule1: a non-VRAM pair runs compute_on_cpu exactly once");
                check(t == Tier::Ram || t == Tier::File, "rule1: a non-VRAM pair is Ram or File");
            }
        }

    // The routable set never shrinks: after a step, a give-up and a take-back, every pair still serves.
    std::pair<int32_t, int32_t> step[] = {{0, 0}, {1, 2}};
    r.pin_step(step, 2);
    r.step_plan(m, 1000);
    r.unpin_step();
    r.give_up(0, 100000, m);
    r.take_back(0, 100000, m);
    int served = 0;
    for (int64_t l = 0; l < f.geo.n_layers; ++l)
        for (int64_t e = 0; e < f.geo.n_expert; ++e) {
            const int before = m.computes;
            const Tier t = r.serve(l, e, m);
            check(t == Tier::Vram || t == Tier::Ram || t == Tier::File, "rule1: every pair has a tier");
            if (t != Tier::Vram) check(m.computes == before + 1, "rule1: every non-VRAM pair still computes");
            ++served;
        }
    check(served == 8, "rule1: all 8 pairs are still routable");

    // An out-of-range pair is a caller bug: nothing runs, File comes back (no crash, no skip of a real pair).
    const int before = m.computes;
    check(r.serve(-1, 0, m) == Tier::File, "rule1: out-of-range layer -> File");
    check(r.serve(0, 99, m) == Tier::File, "rule1: out-of-range expert -> File");
    check(m.computes == before, "rule1: an out-of-range pair runs nothing");
}

// ---- rule 2: a step's experts never dropped while it runs -----------------------------------------
void rule_no_mid_step_drop() {
    Facts f = base_facts();
    Usage u = base_usage();
    Residency r(f, u);
    FakeMover m;
    r.place_at_load(m);

    // The coldest VRAM resident on card 0 is (0,3) (heat 10).  Pin a step that holds it plus a miss.
    check(r.tier(0, 3) == Tier::Vram, "rule2: (0,3) starts resident on card 0");
    std::pair<int32_t, int32_t> step[] = {{0, 3}, {1, 0}};   // (0,3) resident-coldest, (1,0) a cold miss
    r.pin_step(step, 2);
    check(r.pinned(0, 3) && r.pinned(1, 0), "rule2: pin_step pins the step's pairs");
    check(!r.pinned(0, 0), "rule2: pin_step pins only its pairs");

    // A give-up that wants everything: the pinned coldest survives, the rest goes.
    const GiveResult g = r.give_up(0, 100000, m);
    check(r.tier(0, 3) == Tier::Vram, "rule2: a pinned expert is never given up");
    bool given_pinned = false;
    for (const auto& [l, e] : g.given)
        if (l == 0 && e == 3) given_pinned = true;
    check(!given_pinned, "rule2: a pinned pair is not in the given list");

    // A step plan never brings in or drops a pinned pair.
    r.unpin_step();
    r.pin_step(step, 2);
    const Plan p = r.step_plan(m, 100000);
    for (const auto& [l, e] : p.bring_in)
        check(!r.pinned(l, e) || r.tier(l, e) == Tier::Vram, "rule2: a pinned miss is not brought in");
    for (const auto& [l, e] : p.drop)
        check(!(l == 0 && e == 3), "rule2: a pinned resident is never in the drop list");
    check(r.tier(0, 3) == Tier::Vram, "rule2: (0,3) survived the step plan");

    // Once unpinned, the same give-up can take it.
    r.unpin_step();
    check(!r.pinned(0, 3), "rule2: unpin_step clears the pins");
    const GiveResult g2 = r.give_up(0, 100000, m);
    bool found = false;
    for (const auto& [l, e] : g2.given)
        if (l == 0 && e == 3) found = true;
    check(found, "rule2: once unpinned, the expert can be given up");
}

// ---- rule 3: the same input gives the same placement ----------------------------------------------
void rule_deterministic() {
    const Facts f = base_facts();
    const Usage u = base_usage();

    std::vector<Tier> tiers_a, tiers_b;
    std::vector<int> cards_a, cards_b;
    Plan plan_a, plan_b;
    for (int run = 0; run < 2; ++run) {
        Residency r(f, u);
        FakeMover m;
        r.place_at_load(m);
        const Plan p = r.step_plan(m, 1000);
        if (run == 0) {
            tiers_a = r.tiers();
            cards_a = r.cards();
            plan_a = p;
        } else {
            tiers_b = r.tiers();
            cards_b = r.cards();
            plan_b = p;
        }
    }
    check(tiers_a == tiers_b, "rule3: identical input gives identical tiers");
    check(cards_a == cards_b, "rule3: identical input gives identical cards");
    check(plan_a.bring_in == plan_b.bring_in && plan_a.drop == plan_b.drop &&
              plan_a.bring_bytes == plan_b.bring_bytes,
          "rule3: identical input gives identical step plans");

    // The placement honours the saved rank as the tie-break among equal heats: two experts of equal heat
    // place in ranked order.  A reordered `ranked` is a different input, so this checks the rank is read.
    Facts f2 = base_facts();
    f2.cards[0].slot_bytes = {10};   // card 0 holds ONE layer-0 expert: the rank decides which
    Usage u2;
    u2.n_layers = 2;
    u2.n_expert = 4;
    u2.live.assign(8, 0.0);   // no counts: the ranked order alone fills
    u2.ranked = {{0, 2}, {0, 0}, {0, 1}, {0, 3}};   // (0,2) hottest by rank
    Residency r(f2, u2);
    FakeMover m;
    r.place_at_load(m);
    check(r.tier(0, 2) == Tier::Vram && r.card_of(0, 2) == 0, "rule3: the rank's first pair takes the only slot");
    check(r.tier(0, 0) != Tier::Vram || r.card_of(0, 0) != 0, "rule3: the rank's later pairs do not crowd it out");
}

// ---- rule 4: a give-up of N bytes frees >= N or says how much it could ----------------------------
void rule_give_accounting() {
    // Card 0's VRAM after place_at_load holds layer 0's four experts (4 x 10 = 40 bytes) - the layer
    // split puts layer 0 on card 0.  (Layer 1's 4 x 20 = 80 go to card 1.)
    {
        Facts f = base_facts();
        Usage u = base_usage();
        Residency r(f, u);
        FakeMover m;
        r.place_at_load(m);
        check(r.vram_bytes(0) == 40, "rule4: card 0 holds layer 0's 40 bytes");

        // Enough to give: want 25 -> frees >= 25, complete, and freed == the given pairs' bytes.
        const GiveResult g = r.give_up(0, 25, m);
        check(g.complete(), "rule4: a give-up it can satisfy is complete");
        check(g.freed >= 25, "rule4: a complete give-up frees at least what was asked");
        uint64_t sum = 0;
        for (const auto& [l, e] : g.given) sum += f.geo.bytes(l);
        check(sum == g.freed, "rule4: freed == the sum of the given pairs' bytes");
        check(g.freed == 25 || g.freed == 30 || g.freed == 40, "rule4: freed lands on a whole pair's bytes");
    }
    // More than it can give: want 1000 -> frees all it can (40), says so (not complete).
    {
        Facts f = base_facts();
        Usage u = base_usage();
        Residency r(f, u);
        FakeMover m;
        r.place_at_load(m);
        const GiveResult g = r.give_up(0, 1000, m);
        check(!g.complete(), "rule4: an unsatisfiable give-up is not complete");
        check(g.freed == 40, "rule4: it freed everything card 0 could (40)");
        check(g.given.size() == 4, "rule4: all four of card 0's experts went");
        check(r.vram_bytes(0) == 0, "rule4: card 0's VRAM is empty after");
    }
    // The invariant (freed >= want) == complete() holds across a sweep of wants.
    {
        for (uint64_t want = 0; want <= 60; want += 5) {
            Facts f = base_facts();
            Usage u = base_usage();
            Residency r(f, u);
            FakeMover m;
            r.place_at_load(m);
            const GiveResult g = r.give_up(0, want, m);
            check((g.freed >= want) == g.complete(), "rule4: complete() <=> freed >= want");
            uint64_t sum = 0;
            for (const auto& [l, e] : g.given) sum += f.geo.bytes(l);
            check(sum == g.freed, "rule4: freed == given bytes (sweep)");
        }
    }
    // A pinned expert is excluded from what can be given: pin all of card 0's, want 10 -> frees 0.
    {
        Facts f = base_facts();
        Usage u = base_usage();
        Residency r(f, u);
        FakeMover m;
        r.place_at_load(m);
        std::pair<int32_t, int32_t> step[] = {{0, 0}, {0, 1}, {0, 2}, {0, 3}};
        r.pin_step(step, 4);
        const GiveResult g = r.give_up(0, 10, m);
        check(g.freed == 0 && !g.complete(), "rule4: a fully pinned card gives nothing and says so");
    }
}

// ---- rule 5: the profile file format of today's engines is read as it is --------------------------
void rule_profile_formats() {
    const fs::path dir = test_dir();
    fs::create_directories(dir);
    const int64_t NL = 2, NE = 4;

    // STRP v1 (QFN's read_expert_profile / tools/make_profile.py's write_profile, byte for byte).
    {
        const fs::path p = dir / "residency_test.strp";
        std::string s;
        s += "STRP";
        put_u32(s, 1);          // version
        put_u32(s, (uint32_t) NL);
        put_u32(s, (uint32_t) NE);
        put_u32(s, 5);          // slots
        put_u32(s, 3);          // n_ranked
        put_u16(s, 0); put_u16(s, 2);   // (0,2)
        put_u16(s, 1); put_u16(s, 1);   // (1,1)
        put_u16(s, 0); put_u16(s, 0);   // (0,0)
        // the rank table (read and ignored, as in the engine): NL x NE int32
        for (int64_t i = 0; i < NL * NE; ++i) put_i32(s, -1);
        write_bytes(p, s);

        std::vector<std::pair<int32_t, int32_t>> ranked;
        int64_t slots = 0;
        std::string err;
        check(read_strp_profile(p.string(), NL, NE, ranked, slots, err), "rule5: STRP reads");
        check(err.empty(), "rule5: STRP sets no error");
        check(slots == 5, "rule5: STRP's slot count comes back");
        check(ranked.size() == 3, "rule5: STRP's ranked list length");
        check(ranked[0].first == 0 && ranked[0].second == 2, "rule5: STRP pair 0");
        check(ranked[1].first == 1 && ranked[1].second == 1, "rule5: STRP pair 1");
        check(ranked[2].first == 0 && ranked[2].second == 0, "rule5: STRP pair 2");

        // Refusals: wrong magic, wrong version, wrong geometry, truncated list.
        std::string bad = s;
        bad[0] = 'X';
        write_bytes(dir / "bad_magic", bad);
        check(!read_strp_profile((dir / "bad_magic").string(), NL, NE, ranked, slots, err), "rule5: bad magic refused");
        std::string badv = s;
        badv[4] = 2;   // version byte 0 of the u32 at offset 4
        write_bytes(dir / "bad_ver", badv);
        check(!read_strp_profile((dir / "bad_ver").string(), NL, NE, ranked, slots, err), "rule5: wrong version refused");
        check(!read_strp_profile((dir / "bad_ver").string(), NL, NE, ranked, slots, err) &&
                  !err.empty(),
              "rule5: wrong version says why");
        check(!read_strp_profile(p.string(), NL, NE + 1, ranked, slots, err), "rule5: wrong geometry refused");
        // truncated: claim 3 ranked pairs but write only 2
        std::string trunc = "STRP";
        put_u32(trunc, 1); put_u32(trunc, (uint32_t) NL); put_u32(trunc, (uint32_t) NE);
        put_u32(trunc, 5); put_u32(trunc, 3);
        put_u16(trunc, 0); put_u16(trunc, 2);
        put_u16(trunc, 1); put_u16(trunc, 1);
        write_bytes(dir / "trunc", trunc);
        check(!read_strp_profile((dir / "trunc").string(), NL, NE, ranked, slots, err), "rule5: truncated list refused");
        std::remove(p.c_str());
        std::remove((dir / "bad_magic").c_str());
        std::remove((dir / "bad_ver").c_str());
        std::remove((dir / "trunc").c_str());
    }

    // DS4's raw uint32 counts (ds4_model.cu:5741-5767).
    {
        const fs::path p = dir / "residency_test.raw";
        std::string s;
        const uint32_t counts[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        for (uint32_t c : counts) put_u32(s, c);
        write_bytes(p, s);
        std::vector<double> got;
        std::string err;
        check(read_raw_counts(p.string(), NL, NE, got, err), "rule5: raw counts read");
        check(got.size() == 8, "rule5: raw counts length");
        bool same = true;
        for (int i = 0; i < 8; ++i) same = same && got[i] == (double) counts[i];
        check(same, "rule5: raw counts values");
        // a short file is refused (the engine ignores a mismatch; so does this)
        write_bytes(dir / "short_raw", std::string(s.begin(), s.begin() + 8));
        check(!read_raw_counts((dir / "short_raw").string(), NL, NE, got, err), "rule5: short raw refused");
        std::remove(p.c_str());
        std::remove((dir / "short_raw").c_str());
    }

    // nemochonk's text profile (nc_experts.cpp:675-697).
    {
        const fs::path p = dir / "residency_test.nc";
        {
            std::ofstream f(p);
            f << "nemochonk-expert-profile 1\n";
            f << "0 2 7.5\n";
            f << "1 0 3\n";
            f << "0 2 2.5\n";   // same pair twice: accumulates
        }
        std::vector<double> got;
        std::string err;
        check(read_nc_profile(p.string(), NL, NE, got, err), "rule5: nc profile reads");
        check(got[(size_t) (0 * NE + 2)] == 10.0, "rule5: nc accumulates a repeated pair");
        check(got[(size_t) (1 * NE + 0)] == 3.0, "rule5: nc value");
        check(got[(size_t) (0 * NE + 0)] == 0.0, "rule5: nc untouched pair is 0");
        // a wrong header is refused
        {
            std::ofstream f(dir / "bad_nc");
            f << "not-a-profile 1\n0 0 1\n";
        }
        check(!read_nc_profile((dir / "bad_nc").string(), NL, NE, got, err), "rule5: nc wrong header refused");
        std::remove(p.c_str());
        std::remove((dir / "bad_nc").c_str());
    }

    // GLM's text records (tools/make_profile.py:74-95's read_text): "layer e:count", "layer c0 c1 ...".
    {
        const fs::path p = dir / "residency_test.glm";
        {
            std::ofstream f(p);
            f << "# a comment\n";
            f << "0 1:4.0 3:2.0\n";   // usage file shape: layer 0, e1:4, e3:2
            f << "1 5 6 7 8\n";       // counts shape: layer 1, e0..e3 = 5,6,7,8
        }
        std::vector<double> got;
        std::string err;
        check(read_glm_counts(p.string(), NL, NE, got, err), "rule5: glm counts read");
        check(got[(size_t) (0 * NE + 1)] == 4.0, "rule5: glm e:count value");
        check(got[(size_t) (0 * NE + 3)] == 2.0, "rule5: glm e:count value 2");
        check(got[(size_t) (1 * NE + 0)] == 5.0 && got[(size_t) (1 * NE + 3)] == 8.0, "rule5: glm counts row");
        check(got[(size_t) (0 * NE + 0)] == 0.0, "rule5: glm untouched is 0");
        std::remove(p.c_str());
    }

    // A --dump-routing trace, byte for byte as both engines write it (generate.cpp:1615-1618,
    // glm_fast_path.cu:5252-5258; make_profile.py:63-71's read_trace reads it): (i32 layer, i32 k,
    // k consecutive i32 ids, then k float weights).
    {
        const fs::path p = dir / "residency_test.trace";
        std::string s;
        put_i32(s, 0); put_i32(s, 2);   // layer 0, k=2
        put_i32(s, 1); put_i32(s, 3);   // the ids, consecutive: e1, e3
        put_f32(s, 100.0f); put_f32(s, 200.0f);   // then the weights, consecutive (passed over)
        put_i32(s, 1); put_i32(s, 1);   // layer 1, k=1
        put_i32(s, 2);                  // e2
        put_f32(s, 50.0f);
        // a cut-short record: layer 0, k=99 but no bytes follow -> the read stops here
        put_i32(s, 0); put_i32(s, 99);
        write_bytes(p, s);
        std::vector<double> got;
        std::string err;
        check(read_routing_trace(p.string(), NL, NE, got, err), "rule5: trace reads");
        check(got[(size_t) (0 * NE + 1)] == 1.0, "rule5: trace counts each id once");
        check(got[(size_t) (0 * NE + 3)] == 1.0, "rule5: trace id 2");
        check(got[(size_t) (1 * NE + 2)] == 1.0, "rule5: trace id 3");
        check(got[(size_t) (0 * NE + 0)] == 0.0, "rule5: trace untouched is 0");
        std::remove(p.c_str());
    }
}

// ---- pair sharing (the DS4_EP scheme the facts carry): a partner's reserved room -------------------
void rule_pair_sharing() {
    Facts f = base_facts();
    // card 1 (partner) keeps a 0.5 share of its room (60 -> 30 bytes) for card 0 (owner)'s experts.
    f.pairs.push_back({0, 1, 0.5});
    // starve card 0 so the owner's experts must spill onto the partner's reservation.
    f.cards[0].slot_bytes = {10};   // card 0: one 10-byte slot
    Usage u = base_usage();
    Residency r(f, u);
    FakeMover m;
    r.place_at_load(m);
    // card 0 holds ONE 10-byte slot: the owner's hottest (0,0) takes it, the rest of layer 0 spills onto
    // card 1's reservation (<= 30 bytes) and then the RAM tier.
    check(r.tier(0, 0) == Tier::Vram && r.card_of(0, 0) == 0, "ep: the owner's hottest takes the owner's slot");
    uint64_t on_partner = 0;
    for (int64_t e = 0; e < f.geo.n_expert; ++e)
        if (r.tier(0, e) == Tier::Vram && r.card_of(0, e) == 1) on_partner += f.geo.bytes(0);
    check(on_partner <= 30, "ep: the partner holds the owner's experts within its reserved share");
    // The reservation is never over its cap: card 1's owner-reserved bytes <= 30.
    check(on_partner <= (uint64_t) (0.5 * f.cards[1].room()), "ep: the reservation respects its cap");
}

// ---- malformed input is refused, not run on: the constructor checks Facts::valid / Usage::valid and
// the usage's dimensions against the geometry's (home_of / heat index unchecked otherwise) -------------
void rule_malformed_refused() {
    bool threw = false;
    try {
        Facts f = base_facts();
        f.layer_card = {0};   // one entry for a 2-layer geometry
        Usage u = base_usage();
        Residency r(f, u);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "malformed: a wrong-sized layer_card is refused");
    threw = false;
    try {
        Facts f = base_facts();
        Usage u = base_usage();
        u.saved = {1.0, 2.0, 3.0};   // three counts for a 2 x 4 model
        Residency r(f, u);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "malformed: a wrong-length saved vector is refused");
    threw = false;
    try {
        Facts f = base_facts();
        Usage u = base_usage();
        u.n_expert = 8;
        u.live.assign(16, 1.0);   // consistent with 2 x 8, but not with the geometry's 2 x 4
        Residency r(f, u);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "malformed: usage dimensions unlike the geometry are refused");
    // A well-formed pair constructs and places as before.
    Facts f = base_facts();
    Usage u = base_usage();
    Residency r(f, u);
    FakeMover m;
    r.place_at_load(m);
    check(r.tier(0, 0) == Tier::Vram, "malformed: a well-formed construction places as before");
}

}  // namespace

int main() {
    rule_never_skipped();
    rule_no_mid_step_drop();
    rule_deterministic();
    rule_give_accounting();
    rule_profile_formats();
    rule_pair_sharing();
    rule_malformed_refused();
    std::printf("residency_test: %d checks ok\n", checks);
    return 0;
}