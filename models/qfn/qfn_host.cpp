// models/qfn/qfn_host.cpp - the engine's registration, the switch and the arguments (qfn_host.hpp).
#include "qfn_host.hpp"

#include "strata_fmt/sf_json.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>

namespace saguaro::model::qfn {

namespace {
HostEngineFactory g_make = nullptr;
}

void set_host_engine(HostEngineFactory make) { g_make = make; }
HostEngineFactory host_engine() { return g_make; }

bool host_switch_on() {
    const char* e = std::getenv("SAGUARO_QFN_HOST");
    return e != nullptr && std::strcmp(e, "1") == 0;
}

bool host_experts_on() {
    const char* e = std::getenv("SAGUARO_QFN_HOST_EXPERTS");
    return e != nullptr && std::strcmp(e, "1") == 0;
}

bool host_args(const std::string& config_text, const std::string& pack, int64_t max_context, uint64_t state_bytes,
               const std::vector<int64_t>& cuts, std::vector<std::string>& out, std::string& err, int chats, int64_t kv_window) {
    // the options that say where the model is and how it is computed; every other one is the serve loop's
    std::map<std::string, std::string> take = {{"--pack", ""}, {"--native", ""}, {"--expert-profile", ""}, {"--kv", ""},
                                               {"--pool-workers", ""}, {"--vram-reserve-mib", ""}, {"--ple-io", ""}, {"--vram-reserve-later-mib", ""},
                                               {"--prefill", "auto"}, {"--prefill-pipe", ""}, {"--short-read", ""}, {"--memory-limit-mib", ""}};
    if (host_experts_on())
        for (const char* k : {"--expert-profile-save", "--expert-profile-save-every", "--adapt-every", "--adapt-swaps", "--adapt-decay",
                              "--adapt-min-gain", "--pcie-frac", "--pcie-mode", "--resident-budget-gib", "--ssd-expert-cache-mib",
                              "--ssd-expert-cache-headroom-mib"})
            take.emplace(k, "");
    try {
        const strata_fmt::JVal root = strata_fmt::json_parse(config_text);
        const strata_fmt::JVal& args = root.at("args");
        for (size_t i = 0; i + 1 < args.a.size(); ++i)
            if (const auto it = take.find(args[i].str()); it != take.end()) it->second = args[++i].str();
    } catch (const std::exception& e) {
        err = std::string("the config of SAGUARO_QFN_HOST_CONFIG: ") + e.what();
        return false;
    }
    for (const char* need : {"--pack", "--native", "--expert-profile"})
        if (take[need].empty()) {
            err = std::string("the config of SAGUARO_QFN_HOST_CONFIG has no ") + need + " in its args";
            return false;
        }
    if (std::filesystem::path(take["--native"]).filename() != std::filesystem::path(pack).filename()) {
        err = "the config of SAGUARO_QFN_HOST_CONFIG is for " + take["--native"] + ", the host was given " + pack;
        return false;
    }
    take["--native"] = pack;
    const int reserve = take["--vram-reserve-mib"].empty() ? 700 : std::atoi(take["--vram-reserve-mib"].c_str());
    take["--vram-reserve-mib"] = std::to_string((uint64_t) (reserve > 0 ? reserve : 0) + ((state_bytes + 0xfffff) >> 20));
    if (const std::string& later = take["--vram-reserve-later-mib"]; !later.empty())
        take["--vram-reserve-later-mib"] = std::to_string((uint64_t) std::max(0, std::atoi(later.c_str())) + ((state_bytes + 0xfffff) >> 20));
    out = {"saguaro-model"};
    for (const auto& [k, v] : take)
        if (!v.empty()) {
            out.push_back(k);
            out.push_back(v);
        }
    for (const std::string& a : {std::string("--expert-cache"), std::string("auto"), std::string("--model-host"), std::to_string(chats)}) out.push_back(a);
    if (kv_window > 0 && kv_window < max_context) {
        out.push_back("--kv-resident");
        out.push_back(std::to_string(kv_window));
    }
    out.push_back("--spec");
    out.push_back(std::to_string(kHostWindow));
    if (!cuts.empty()) {
        std::string at, dev;
        for (size_t i = 0; i < cuts.size(); ++i) {
            at += (i ? "," : "") + std::to_string(cuts[i]);
            dev += (i ? "," : "") + std::to_string(i + 1);
        }
        for (const std::string& a : {std::string("--layer-split"), at, std::string("--split-device"), dev, std::string("--trim-stage-weights")})
            out.push_back(a);
    }
    out.push_back("--max-context");
    out.push_back(std::to_string(max_context));
    return true;
}

}  // namespace saguaro::model::qfn
