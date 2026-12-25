// models/nemochonk/loader/describe_main.cpp - N0.2's --describe CLI (ARCH 3: "saguaro-<family> --describe
// <pack> prints ModelSpec as JSON"; the family binary lands with N1, this is the N0 stand-in). CPU only.
#include "nemochonk/loader/gguf_loader.hpp"

#include <cstdio>
#include <iostream>
#include <string>

namespace {

void usage() {
    std::fprintf(stderr,
                 "usage: nemochonk_describe <file.gguf> [--describe] [--params params.json]\n"
                 "                           [--expert TYPE] [--dense TYPE]\n"
                 "                           [--build-expert-index OUT] [--expert-index IN]\n"
                 "--describe prints the ModelSpec as JSON; a real file's quantizations are detected from its\n"
                 "tensor directory, a metadata-only file needs --expert and --dense; --params overlays the\n"
                 "two constants the GGUF does not carry (squared_relu_tanh_clamp_scale, num_householder).\n");
}

} // namespace

int main(int argc, char** argv) {
    std::string file, params, expert_override, dense_override, build_ix, verify_ix;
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
        else if (a == "--params") params = next("--params");
        else if (a == "--expert") expert_override = next("--expert");
        else if (a == "--dense") dense_override = next("--dense");
        else if (a == "--build-expert-index") build_ix = next("--build-expert-index");
        else if (a == "--expert-index") verify_ix = next("--expert-index");
        else if (a == "-h" || a == "--help") {
            usage();
            return 0;
        } else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            usage();
            return 2;
        } else if (file.empty()) file = a;
        else {
            std::fprintf(stderr, "unexpected argument %s\n", a.c_str());
            return 2;
        }
    }
    if (file.empty()) {
        usage();
        return 2;
    }
    try {
        const nemochonk::loader::Loaded L =
            nemochonk::loader::load(file, params, expert_override, dense_override);
        if (!verify_ix.empty()) {
            nemochonk::loader::expert_index_verify(nemochonk::loader::expert_index_from_text(
                                                       [&]() {
                                                           std::ifstream fh(verify_ix);
                                                           std::stringstream ss;
                                                           ss << fh.rdbuf();
                                                           return ss.str();
                                                       }()),
                                                   L);
            std::printf("expert index %s verified against %s\n", verify_ix.c_str(), file.c_str());
        }
        nemochonk::loader::ModelSpec s =
            nemochonk::loader::describe(L.geo, L.expert, L.dense,
                                        L.metadata_only ? nullptr : &L.tensor_types,
                                        L.unresolved_blk.empty() ? nullptr : &L.unresolved_blk,
                                        L.expert_blocks.empty() ? nullptr : &L.expert_blocks);
        if (!L.metadata_only) {
            // F2: what only the file itself knows - the topology, the licence keys, the unresolved
            // tensors and the tally that identifies every one of them (NR12)
            s.mtp_topology = L.mtp_topology;
            s.license_checked = true;
            for (const auto& kv : L.license) s.license.push_back(kv);
            s.unresolved = L.unresolved;
            s.tensors_mapped = (int)L.tensors.size();
            s.tensors_unresolved = (int)L.unresolved.size();
        }
        if (describe) {
            std::fputs(nemochonk::loader::to_json(s, file, L.metadata_only, L.names_map).c_str(), stdout);
        } else {
            std::printf("%s: %d blocks (%d trunk%s), %ld params trunk / %ld routed, experts %s %ld B, layout %s",
                        file.c_str(), s.blocks_total, s.trunk_blocks, s.mtp ? ", MTP" : "",
                        (long)s.params_trunk, (long)s.params_routed, s.expert_quant.c_str(), (long)s.expert_bytes,
                        s.layout.c_str());
            if (s.expert_mixed)
                std::printf(", experts mixed over %zu blocks", s.expert_block_infos.size());
            if (!s.mtp_topology.empty())
                std::printf(", mtp %s", s.mtp_topology.c_str());
            if (s.tensors_unresolved)
                std::printf(", %d unresolved tensors (warning)", s.tensors_unresolved);
            std::printf("\n");
        }
        if (!build_ix.empty()) {
            const nemochonk::loader::ExpertIndex ix = nemochonk::loader::build_expert_index(L);
            std::ofstream out(build_ix);
            if (!out) {
                std::fprintf(stderr, "cannot write %s\n", build_ix.c_str());
                return 1;
            }
            out << nemochonk::loader::expert_index_to_text(ix);
            std::printf("wrote %zu expert records to %s\n", ix.records.size(), build_ix.c_str());
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nemochonk_describe: %s\n", e.what());
        return 1;
    }
}