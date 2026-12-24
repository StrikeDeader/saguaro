// @rule CTX-3
// @rule ERR-12
// gate-plan-precheck (Ken 12-19): the recorded facts - include/saguaro_qfn/core/recorded_facts.hpp's JSON,
// the shape the engine's --dump-facts writes from the real probe and --facts feeds to --plan in the
// probe's place.  The plan's test, on a CPU: "the planner with a facts file equals the probed answer"
// - the probe itself needs the driver (a CUDA context; the manager's card host), so this pins the half
// that is pure: the file round-trips every figure, and the planner over the facts the file carries
// answers byte-for-byte what it answers over the same facts built by hand (the production fixtures'
// numbers: mangonel's 4x T4 16 x 1M - the beta.8 gate's over-allocated case - Paul's 2 x 512K valid,
// and the Mac's unified pool).
#include "saguaro_qfn/core/recorded_facts.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace strata::core;
using saguaro::mem::MachineFacts;
using saguaro::mem::ModelDemand;
using saguaro::mem::PlanConfig;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
bool has(const std::string& s, const char* needle) { return s.find(needle) != std::string::npos; }

// tests/fixtures/mem_planner/mangonel.txt's machine: 4x Tesla T4 (15.0 GiB as the driver reports),
// 251 GiB RAM, two sockets 2+2.  The probe would have filled the same figures (cudaMemGetInfo's total,
// the NUMA placement, MemTotal and the node meminfo's shares).
RecordedFacts mangonel_recorded() {
    RecordedFacts rf;
    for (long node : {0, 0, 1, 1}) {
        RecordedCard c;
        c.vram_bytes = 16106127360ull;
        c.usable_bytes = 15000000000ull;
        c.arch = "sm_75";
        c.numa_node = node;
        rf.cards.push_back(c);
    }
    rf.ram_bytes = 269509197824ull;
    rf.mem_available_bytes = 240000000000ull;
    rf.node_bytes = {134754598912ull, 134754598912ull};
    return rf;
}

MachineFacts mangonel_hand() {
    MachineFacts f;
    for (long node : {0, 0, 1, 1}) f.devices.push_back({16106127360ull, node});
    f.ram_bytes = 269509197824ull;
    f.node_bytes = {134754598912ull, 134754598912ull};
    return f;
}

// tests/fixtures/mem_planner/mangonel.txt's config and demand: 16 x 1M - the live config's own figures,
// the beta.8 gate's over-allocated case (every card ok, the context's full depth short of host RAM).
ModelDemand mangonel_demand() {
    ModelDemand d;
    d.weights_must_bytes = 1407835755;
    d.expert_bytes = 23311270389;
    d.kv_bytes_per_token = 11616;
    d.kv_resident_cells = 32768;
    d.kv_slot_slack = 1;
    d.overhead_device_bytes = 2040109466;
    return d;
}

PlanConfig mangonel_config() {
    PlanConfig c;
    c.max_context = 1048576;
    c.parallel = 16;
    c.full_context_conversations = 16;
    return c;
}
}  // namespace

int main() {
    {   // the round trip: every figure the probe records survives the file (the cards' totals, usable
        // bytes, arch and nodes; the host's MemTotal, MemAvailable, the node shares)
        const RecordedFacts rf = mangonel_recorded();
        const std::string json = recorded_facts_to_json(rf);
        check(has(json, "\"schema\":1"), "the file names its schema");
        check(has(json, "\"arch\":\"sm_75\""), "the card's arch is in the record");
        RecordedFacts back;
        std::string err;
        check(recorded_facts_from_json(json, back, err), "the written file reads back");
        check(back.cards.size() == rf.cards.size(), "the card count survives");
        for (size_t i = 0; i < rf.cards.size(); ++i) {
            check(back.cards[i].vram_bytes == rf.cards[i].vram_bytes, "the card's total survives");
            check(back.cards[i].usable_bytes == rf.cards[i].usable_bytes, "the card's usable bytes survive");
            check(back.cards[i].arch == rf.cards[i].arch, "the card's arch survives");
            check(back.cards[i].numa_node == rf.cards[i].numa_node, "the card's NUMA node survives");
        }
        check(back.ram_bytes == rf.ram_bytes, "MemTotal survives");
        check(back.mem_available_bytes == rf.mem_available_bytes, "MemAvailable survives");
        check(back.node_bytes == rf.node_bytes, "the node shares survive");
        check(!back.unified, "a CUDA host is not unified");
    }
    {   // THE PLAN'S TEST, on a CPU: the planner over the facts the file carries answers byte-for-byte
        // what it answers over the same facts built by hand - the probed answer, through the file.  Both
        // verdicts: mangonel's production 16 x 1M (the fixtures' figures - valid on the current planner)
        // and the same box at 4M (the context's full depth short of host RAM: over-allocated, every card
        // ok - the shape the beta.8 gate stopped on and D-041 turned into a warning)
        MachineFacts hand = mangonel_hand();
        RecordedFacts rf = mangonel_recorded();
        MachineFacts from_file;
        std::string err;
        check(recorded_facts_from_json(recorded_facts_to_json(rf), rf, err), "the file round-trips");
        check(machine_from_recorded(rf, from_file, err), "the record converts to the planner's input");
        check(from_file.devices.size() == hand.devices.size() && from_file.ram_bytes == hand.ram_bytes &&
                  from_file.node_bytes == hand.node_bytes,
              "the converted facts carry the hand-built figures");
        const ModelDemand d = mangonel_demand();
        for (uint64_t ctx : {1048576ull, 4194304ull}) {
            PlanConfig c = mangonel_config();
            c.max_context = ctx;
            const saguaro::mem::PlanResult a = saguaro::mem::plan(hand, d, c);
            const saguaro::mem::PlanResult b = saguaro::mem::plan(from_file, d, c);
            check(a.valid == (ctx == 1048576), "the fixture's verdict: 16 x 1M valid, the same box at 4M not");
            check(saguaro::mem::to_json(a) == saguaro::mem::to_json(b),
                  "the planner with a facts file equals the probed answer (the verdict's JSON is identical)");
            check(saguaro::mem::to_string(a) == saguaro::mem::to_string(b), "and the table too");
            if (ctx != 1048576) {
                bool all_devices_ok = !a.devices.empty();
                for (const saguaro::mem::DeviceLine& dl : a.devices) all_devices_ok &= dl.ok;
                check(all_devices_ok, "at 4M every card holds its share - only the host is short (D-041's shape)");
                check(a.largest_term == "pinned total", "and the shortfall is the pinned total");
            }
        }
    }
    {   // a valid plan through the file: Paul's box (tests/fixtures/mem_planner/paul.txt) - one P40,
        // 2 x 512K valid; the file changes nothing about the answer
        RecordedFacts rf;
        RecordedCard c;
        c.vram_bytes = 25769803776ull;
        c.arch = "sm_61";
        c.numa_node = 0;
        rf.cards.push_back(c);
        rf.ram_bytes = 34359738368ull;
        RecordedFacts back;
        std::string err;
        check(recorded_facts_from_json(recorded_facts_to_json(rf), back, err), "Paul's record round-trips");
        MachineFacts f;
        check(machine_from_recorded(back, f, err), "Paul's record converts");
        ModelDemand d;
        d.weights_must_bytes = 1407835755;
        d.expert_bytes = 23311270389;
        d.kv_bytes_per_token = 10560;
        d.kv_resident_cells = 32768;
        d.overhead_device_bytes = 2237241754;
        PlanConfig pc;
        pc.max_context = 524288;
        pc.parallel = 2;
        pc.full_context_conversations = 2;
        check(saguaro::mem::plan(f, d, pc).valid, "Paul's 2 x 512K is valid over the recorded facts");
    }
    {   // the unified host (tests/fixtures/mem_planner/mac.txt): the metal block round-trips and the
        // planner counts the one pool from it
        RecordedFacts rf;
        rf.unified = true;
        rf.metal.pool_bytes = 34359738368ull;
        rf.metal.os_allowance_bytes = 7516192768ull;
        rf.metal.recommended_max_working_set_bytes = 26843545600ull;
        rf.metal.wired_limit_bytes = 0;
        rf.ram_bytes = 34359738368ull;
        RecordedFacts back;
        std::string err;
        check(recorded_facts_from_json(recorded_facts_to_json(rf), back, err), "the metal record round-trips");
        check(back.unified && back.metal.pool_bytes == rf.metal.pool_bytes &&
                  back.metal.os_allowance_bytes == rf.metal.os_allowance_bytes &&
                  back.metal.recommended_max_working_set_bytes == rf.metal.recommended_max_working_set_bytes &&
                  back.metal.wired_limit_bytes == rf.metal.wired_limit_bytes,
              "the metal block's figures survive");
        MachineFacts f;
        check(machine_from_recorded(back, f, err) && f.metal.has_value(), "the unified record converts");
        check(f.devices.empty(), "the unified host has no device lines");
    }
    {   // the reader's refusals (the fixture parser's rules, planner.hpp's parse): nothing to plan
        // against, no MemTotal, node shares past the total, a card past the node list, malformed JSON
        std::string err;
        RecordedFacts rf;
        check(!recorded_facts_from_json("{\"ram_bytes\":1099511627776}", rf, err), "no devices and no metal: refused");
        check(has(err, "nothing to plan against"), "and it says why");
        check(!recorded_facts_from_json("{\"devices\":[{\"vram_bytes\":1}],\"ram_bytes\":0}", rf, err),
              "a zero MemTotal: refused");
        check(!recorded_facts_from_json("{\"devices\":[{\"vram_bytes\":1}],\"ram_bytes\":1000,"
                                        "\"node_bytes\":[2000]}", rf, err),
              "node shares past the total: refused");
        check(!recorded_facts_from_json("{\"devices\":[{\"vram_bytes\":1,\"numa_node\":3}],"
                                        "\"ram_bytes\":1000,\"node_bytes\":[1000]}", rf, err),
              "a card on a node past the list: refused");
        check(!recorded_facts_from_json("{\"devices\":[{\"usable_bytes\":1}],\"ram_bytes\":1000}", rf, err),
              "a card without vram_bytes: refused");
        check(!recorded_facts_from_json("not json", rf, err), "malformed JSON: refused");
        check(!recorded_facts_from_json("{\"unified\":true,\"ram_bytes\":1000}", rf, err),
              "unified without the metal block: refused");
    }
    {   // the file crosses engine versions: a newer engine's extra keys do not break this reader, and
        // the record's own extra figures (usable bytes, arch, MemAvailable) never reach the planner
        const std::string json = "{\"schema\":1,\"future_key\":{\"a\":1},"
                                 "\"devices\":[{\"vram_bytes\":16106127360,\"usable_bytes\":15000000000,"
                                 "\"arch\":\"sm_75\",\"numa_node\":0,\"future\":true}],"
                                 "\"ram_bytes\":269509197824,\"mem_available_bytes\":240000000000,"
                                 "\"future\":\"text\"}";
        RecordedFacts rf;
        std::string err;
        check(recorded_facts_from_json(json, rf, err), "unknown keys are ignored (the file crosses versions)");
        MachineFacts f;
        check(machine_from_recorded(rf, f, err), "and the record still converts");
        check(f.devices.size() == 1 && f.devices[0].vram_bytes == 16106127360ull && f.devices[0].node == 0,
              "the planner's input carries the cards only");
        check(!f.metal.has_value(), "no metal block: not unified");
    }
    std::printf("recorded_facts_test: %d checks ok\n", checks);
    return 0;
}