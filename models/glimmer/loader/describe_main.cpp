// models/glimmer/loader/describe_main.cpp - GL0.2's --describe CLI: the 3-file pack (model + dflash drafter +
// mmproj) as one ModelSpec JSON (ARCH 3's "saguaro-<family> --describe <pack>"; the family binary lands with
// GL1, this is the GL0 stand-in, the nemochonk_describe pattern). CPU only.
#include "glimmer/loader/gguf_loader.hpp"

#include <cstdio>
#include <string>

namespace {

void usage() {
    std::fprintf(stderr,
                 "usage: glimmer_describe <model.gguf> [--drafter D.gguf] [--mmproj M.gguf] [--describe]\n"
                 "--describe prints the ModelSpec as JSON; without it, a one-line summary. The drafter and the\n"
                 "mmproj are located beside the model by name when not given; the mmproj is size-checked, not\n"
                 "loaded (GL1.5 streams it per encode).\n");
}

} // namespace

int main(int argc, char** argv) {
    std::string model, drafter, mmproj;
    bool describe = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--describe") describe = true;
        else if (a == "--drafter") drafter = next("--drafter");
        else if (a == "--mmproj") mmproj = next("--mmproj");
        else if (a == "-h" || a == "--help") {
            usage();
            return 0;
        } else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            usage();
            return 2;
        } else if (model.empty()) model = a;
        else {
            std::fprintf(stderr, "unexpected argument %s\n", a.c_str());
            return 2;
        }
    }
    if (model.empty()) {
        usage();
        return 2;
    }
    try {
        const glimmer::loader::Pack p = glimmer::loader::load_pack(model, drafter, mmproj);
        const glimmer::loader::ModelSpec s =
            glimmer::loader::describe(p.geo, glimmer::loader::quant_for(p.model.dominant), &p.model.tensor_types,
                                      p.has_drafter ? &p.dgeo : nullptr,
                                      p.has_drafter ? glimmer::loader::quant_for(p.drafter.dominant)
                                                    : glimmer::loader::Quant{},
                                      p.has_drafter ? &p.drafter.tensor_types : nullptr);
        if (describe) {
            std::fputs(glimmer::loader::to_json(s, p).c_str(), stdout);
        } else {
            std::printf(
                "%s: %ld layers (%ld local / %ld global), %s, on-card %ld B (%.2f GiB), drafter %s, mmproj %s\n",
                model.c_str(), (long)s.layers, (long)s.local_layers, (long)s.global_layers_n,
                p.model.dominant.c_str(), (long)s.on_card, s.on_card_gib,
                p.has_drafter ? p.drafter.dominant.c_str() : "none",
                p.mmproj.present ? std::to_string(p.mmproj.bytes).c_str() : "none");
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "glimmer_describe: %s\n", e.what());
        return 1;
    }
}