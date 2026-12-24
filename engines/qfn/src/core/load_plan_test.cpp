// @rule CTX-3
// @rule ERR-12
// @rule PLAT-5
// p3-plan-at-load (1.4 P3 item 1; CTX-3, CTX-3a, MEM-4, ERR-12): the load-time plan's glue - the pure
// half of include/saguaro_qfn/core/load_plan.hpp: the verdict (valid / over-allocated / physically infeasible,
// Ken 12-16: over-allocation is NEVER refused), the ERR-12 and warning lines, the named-overhead
// constants and the fact parsers.  Pure arithmetic - no GPU, no allocation (the kv_ctx_guarantee_test
// pattern); the probes and the demand extraction live in generate.cpp and need a card or a pack.
#include "saguaro_qfn/core/load_plan.hpp"

#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>

using namespace strata::core;
using saguaro::mem::MachineFacts;
using saguaro::mem::ModelDemand;
using saguaro::mem::PlanConfig;
using saguaro::mem::PlanResult;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
const uint64_t GI = 1073741824ull;

// The production fixtures' Qwen4-35B-A3B UD-Q4_K_XL demand (tests/fixtures/mem_planner/*.txt: the model
// GGUF's real dense/expert split, the int8 K/V's 10560 B/token over the 10 QSA layers, the 32768-cell
// resident window, the named overhead constants).  Embedded so the test stands alone; the fixtures pin
// the same figures for mem-plan's table test.
ModelDemand qwen4_demand() {
    ModelDemand d;
    d.weights_must_bytes = 1407835755;
    d.expert_bytes = 23311270389;
    d.kv_bytes_per_token = 10560;
    d.kv_resident_cells = 32768;
    d.overhead_device_bytes = named_overhead_device_bytes(700);   // the fixtures' 2237241754
    return d;
}

// Paul's box (tests/fixtures/mem_planner/paul.txt): one Tesla P40 24 GiB on node 0, 32 GiB RAM, one node.
MachineFacts paul_facts() {
    MachineFacts f;
    f.devices.push_back({25769803776, 0});
    f.ram_bytes = 34359738368;
    f.node_bytes = {34359738368};
    return f;
}

PlanConfig paul_config(uint64_t ctx = 524288, uint64_t g = 2) {
    PlanConfig c;
    c.max_context = ctx;
    c.parallel = 2;
    c.full_context_conversations = g;
    return c;
}

PlanResult run(MachineFacts f, ModelDemand d, PlanConfig c) { return saguaro::mem::plan(f, d, c); }

bool has(const std::string& s, const char* needle) { return s.find(needle) != std::string::npos; }
}  // namespace

int main() {
    {   // the named overhead constants: the fixtures' figure exactly (activations 1.4 GiB + the 700 MiB
        // reserve, per card - paul/mortar/mangonel's overhead_device)
        check(named_overhead_device_bytes(700) == 2237241754ull, "the named overhead at the 700 MiB reserve is the fixtures' figure");
        check(named_overhead_device_bytes(0) == kActivationOverheadBytes, "without the reserve: the activations only");
    }
    {   // the fact parsers: a meminfo's MemTotal (kB -> bytes), the node meminfo's same key, the TTM
        // pages_limit (pages, the caller scales) and the wired limit (MiB -> bytes); malformed reads 0
        check(parse_meminfo_total("MemTotal:       32768000 kB\nMemFree:        1024 kB\n") == 32768000ull * 1024,
              "MemTotal kB becomes bytes");
        check(parse_meminfo_total("Node 0 MemTotal: 16384000 kB\nNode 0 MemFree: 100 kB\n") == 16384000ull * 1024,
              "the node meminfo's MemTotal parses the same");
        check(parse_meminfo_total("MemFree: 1 kB\n") == 0, "no MemTotal: 0");
        check(parse_meminfo_total("MemTotal: xyz kB\n") == 0, "malformed MemTotal: 0");
        check(parse_ttm_pages_limit("12345678\n") == 12345678, "the TTM pages_limit reads its pages");
        check(parse_ttm_pages_limit("") == 0 && parse_ttm_pages_limit("garbage\n") == 0, "an unreadable pages_limit: 0");
    }
    {   // Paul's production config (2 x 512K) loads valid - the manager's CB1: each production config
        // loads valid (the fixture's verdict, through the glue)
        const PlanResult r = run(paul_facts(), qwen4_demand(), paul_config());
        check(r.valid, "Paul's 2 x 512K is valid on the fixture's figures");
        check(load_verdict(r) == LoadVerdict::kValid, "a valid plan is kValid");
        check(has(guaranteed_line(r), "guaranteed 2 x 524288"), "the guaranteed line names G x context");
    }
    {   // an over-allocated context: the guarantee does not fit, the weights do - the load WARNS and
        // FLAGS it and goes on (Ken 12-16: never refused at load), it is not a physical refusal
        const PlanResult r = run(paul_facts(), qwen4_demand(), paul_config(4194304, 2));
        check(!r.valid, "4M x 2 does not fit Paul's RAM");
        check(load_verdict(r) == LoadVerdict::kOverAllocated, "over-allocation is kOverAllocated, never a refusal");
        // (qualified: p3-force UPDATE 1 added saguaro::mem::over_allocated_line - the planner's OVER-ALLOCATED
        // load line; this file pins strata::core's, the header's own numbers line)
        const std::string line = strata::core::over_allocated_line(r);
        check(has(line, "does not fit the machine"), "the warning line says what it priced");
        check(has(line, "over_allocated"), "the warning line names the flag the server carries");
        check(has(line, "largest term"), "the warning line carries the largest term");
        check(has(line, "GiB"), "the warning line carries GiB figures");
    }
    {   // the model that physically cannot run: the weights that must stay past a card's capacity - the
        // one refusal at load (PLAT-5), the ERR-12 config_invalid line with the numbers
        ModelDemand d = qwen4_demand();
        d.weights_must_bytes = 30 * GI;   // a pack far bigger than the P40
        const PlanResult r = run(paul_facts(), d, paul_config());
        check(load_verdict(r) == LoadVerdict::kPhysicallyInfeasible, "weights past the capacity are physically infeasible");
        const std::string line = config_invalid_line(r);
        check(has(line, "config_invalid"), "the ERR-12 line is config_invalid");
        check(has(line, "device 0"), "the line carries the per-device need/have");
        check(has(line, "need") && has(line, "have"), "the line says need vs have");
        check(has(line, "largest term"), "the line carries the largest term");
        check(has(line, "no G or context saves it"), "when no suggestion exists the line says the weights are the shortfall");
        check(!r.suggestions.max_g && !r.suggestions.max_context, "no G or context saves weights that do not fit");
    }
    {   // the user's caps bind the physical test too (MEM-10): vram_cap_mib under the weights makes the
        // same pack physically infeasible - the "impossible config" the manager's card check stops with
        PlanConfig c = paul_config();
        c.vram_cap_mib = {22000};   // 24 GiB card, ~21.5 GiB cut: the capacity falls under the weights
        const PlanResult r = run(paul_facts(), qwen4_demand(), c);
        check(load_verdict(r) == LoadVerdict::kPhysicallyInfeasible, "a vram_cap_mib under the weights refuses");
    }
    {   // the Mac's production config (2 x 1M, Q15): invalid - the K/V does not fit the unified pool -
        // but the weights do: over-allocated (the setup offers a fitting value, accepts the user's)
        MachineFacts f;
        f.metal = saguaro::mem::MetalFacts{34359738368, 7516192768, 26843545600, 0};
        f.ram_bytes = 34359738368;
        ModelDemand d = qwen4_demand();
        d.kv_bytes_per_token = 13600;   // Metal's q8_0 + the indexer's key
        d.overhead_device_bytes = 3 * GI;   // the Metal engine's --reserve-gib default
        PlanConfig c;
        c.max_context = 1048576;
        c.parallel = 2;
        c.full_context_conversations = 2;
        const PlanResult r = run(f, d, c);
        check(!r.valid && r.unified, "the Mac's 2 x 1M is invalid (Q15)");
        check(load_verdict(r) == LoadVerdict::kOverAllocated, "the Mac's shortfall is the K/V, not the weights");
    }
    {   // facts the probe could not read (no device, no pool): never a refusal - the warn-and-go side
        MachineFacts f;
        f.ram_bytes = 34359738368;
        const PlanResult r = run(f, qwen4_demand(), paul_config());
        check(!r.valid && r.devices.empty(), "no device lines: the plan does not close");
        check(load_verdict(r) == LoadVerdict::kOverAllocated, "wrong facts read as over-allocated, never refused");
    }
    {   // the ERR-12 line's suggestions when they exist: a box whose K/V is the shortfall offers the
        // largest G / context / pair (the physical test above had none)
        const PlanResult r = run(paul_facts(), qwen4_demand(), paul_config(4194304, 2));
        const std::string line = config_invalid_line(r);
        check(has(line, "config_invalid"), "the over-allocated plan also renders as an ERR-12 line");
        check(has(line, "suggestions"), "the line carries the suggestions when any G or context saves it");
    }
    std::printf("load_plan_test: %d checks OK\n", checks);
    return 0;
}