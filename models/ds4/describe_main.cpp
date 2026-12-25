// models/ds4/describe_main.cpp - the `ds4-describe` CLI: the DS4 ModelSpec's pure describe()/to_json()
// (PLAN-p7-ds4-port-2 unit 2; MANAGER RULING 12-21 Q2: "land --describe now as the small CPU-only CLI
// over the tested describe()/to_json()").
//
// ARCH 3's `saguaro-<family> --describe <pack>` prints the ModelSpec as JSON without loading weights. The
// engine binary (maya-ds4 -> saguaro-ds4) needs a GPU toolkit to build, so the CLI lands here first - the
// same pure declaration P3's bind will run, on its own, CPU-only (the mem-plan precedent:
// runtime/mem/src/plan_main.cpp, "testable without a GPU"). It reads a pack's <PACK_DIR>/ds4.txt (the
// `key value` lines tools/ds4/pack.py writes - the same parse the engine's Pack does, ds4_model.cu's
// Pack::load), fills the Geometry, runs describe() and prints the ModelSpec as JSON. The pack's sizing
// (the experts'/weights' bytes, the rings') is NOT in ds4.txt - the tensors size them - so those fields
// stay 0 until unit 2's pack reader fills them, and describe() declares the shape with them.
//
// Exit 0 on success, 2 on usage / parse error (the mem-plan pattern's 0/2; there is no valid/invalid
// verdict here - this is a declaration, not a plan, so the planner CLI's exit 1 has no counterpart).
// Nothing is refused: the CLI prints what the pack declares and no more.
#include "ds4/ds4_spec.hpp"

#include <cstdio>
#include <string>

namespace {

void usage() {
    std::printf(
        "usage: ds4-describe --describe PACK_DIR\n"
        "  prints the DS4 ModelSpec as JSON for a pack's <PACK_DIR>/ds4.txt: the family's\n"
        "  declaration (ARCH 3) - the caps, the must / experts / state rows, the KV arithmetic,\n"
        "  the compiled answer_reserve - without loading weights (describe() is pure).\n"
        "  The pack's sizing (the experts'/weights' bytes, the rings') is not in ds4.txt - the\n"
        "  tensors size them - so those fields stay 0 until the pack reader fills them.\n"
        "  exit 0 on success, 2 on usage / parse error.\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::string path;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--describe") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "ds4-describe: --describe needs a pack directory\n");
                usage();
                return 2;
            }
            path = argv[++i];
        } else if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "ds4-describe: unknown argument '%s'\n", a.c_str());
            usage();
            return 2;
        } else if (path.empty()) {
            path = a;   // a bare positional pack directory (the --describe flag is the canonical form)
        } else {
            std::fprintf(stderr, "ds4-describe: unexpected argument '%s'\n", a.c_str());
            usage();
            return 2;
        }
    }
    if (path.empty()) {
        std::fprintf(stderr, "ds4-describe: --describe needs a pack directory\n");
        usage();
        return 2;
    }
    std::string err;
    const saguaro::model::ds4::Geometry g = saguaro::model::ds4::geometry_from_ds4_txt(path, err);
    if (!err.empty()) {
        std::fprintf(stderr, "ds4-describe: %s\n", err.c_str());
        return 2;
    }
    const saguaro::model::ModelSpec s = saguaro::model::ds4::describe(g);
    const std::string out = saguaro::model::ds4::to_json(s);
    std::fputs(out.c_str(), stdout);
    return 0;
}