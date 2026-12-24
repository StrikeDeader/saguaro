// runtime/mem/src/plan_main.cpp - the `mem-plan` CLI: the pure mem::Planner on its own (PLAN-migration P2 item 8's
// `--plan`, CTX-3, CTX-3a, MEM-4).
//
// ARCH 3's `saguaro-<family> --plan <config>` runs the planner without loading weights; the engine binaries
// need a GPU toolkit to build, so the CLI lands here first - the same pure library P3's load will run, on its
// own, CPU-only (the strata-plan precedent: engines/qfn/src/plan/plan_main.cpp, "testable without a GPU").
// It reads a machine-facts + config fixture (the format runtime/mem's saguaro/mem/planner.hpp parse() takes; the four
// production fixtures live in tests/fixtures/mem_planner/), prints the plan table - the verdict, the numbers
// per pool, need vs have per device/node/kind, and when invalid the shortfall and the suggestions - and exits
// 0 valid / 1 invalid / 2 usage or parse error.
//
// Nothing is refused: the exit code is the printed verdict, not a refusal of anything (P2 is observe-only;
// P3's load stops on invalid, and --update's check reads the --json form, CTX-8 / D-033).
#include "saguaro/mem/planner.hpp"

#include <cstdio>
#include <fstream>
#include <string>

namespace {

void usage() {
    std::printf(
        "usage: mem-plan --plan FILE [--json]\n"
        "  prints the pure mem::Planner's verdict for a machine-facts + config fixture:\n"
        "  valid/invalid, the numbers per pool (weights, experts, K/V at full context x\n"
        "  conversations, the named overheads), need vs have per device/node/kind, and -\n"
        "  when invalid - the shortfall and the suggestions (CTX-3).\n"
        "  --json  the machine-readable form (P3's --update check reads it, CTX-8).\n"
        "  exit 0 valid, 1 invalid, 2 usage/parse error.  Nothing is refused: the code is\n"
        "  the printed verdict (P2 is observe-only).\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::string path;
    bool json = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--plan" && i + 1 < argc) {
            path = argv[++i];
        } else if (a == "--json") {
            json = true;
        } else if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else {
            std::fprintf(stderr, "mem-plan: unknown argument '%s'\n", a.c_str());
            usage();
            return 2;
        }
    }
    if (path.empty()) {
        std::fprintf(stderr, "mem-plan: --plan needs a fixture file\n");
        usage();
        return 2;
    }
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "mem-plan: cannot open '%s'\n", path.c_str());
        return 2;
    }
    saguaro::mem::MachineFacts facts;
    saguaro::mem::ModelDemand demand;
    saguaro::mem::PlanConfig config;
    std::string err;
    if (!saguaro::mem::parse(in, facts, demand, config, err)) {
        std::fprintf(stderr, "mem-plan: %s\n", err.c_str());
        return 2;
    }
    const saguaro::mem::PlanResult r = saguaro::mem::plan(facts, demand, config);
    const std::string out = json ? saguaro::mem::to_json(r) + "\n" : saguaro::mem::to_string(r);
    std::fputs(out.c_str(), stdout);
    return r.valid ? 0 : 1;
}