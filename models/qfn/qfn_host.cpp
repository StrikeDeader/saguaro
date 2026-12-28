// models/qfn/qfn_host.cpp - the engine's registration, the switch and the arguments (qfn_host.hpp).
#include "qfn_host.hpp"

#include "strata_fmt/sf_json.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iterator>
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

namespace {

// The config's options that say where the model is and how it is computed; every other one is the serve loop's, whose
// slots, caches and sessions are the host's own here (serve/qfn_host.py keeps the same list).
const char* const kValued[] = {
    "--pack", "--native", "--native-dense-gguf", "--native-head-gguf", "--expert-profile", "--kv", "--pool-workers", "--pool-cores",
    "--pool-affinity", "--vram-reserve-mib", "--vram-reserve-later-mib", "--vram-segment-mib", "--ple-io", "--ple-row-cache",
    "--ple-gguf", "--expert-cache", "--prefill", "--prefill-pipe", "--short-read", "--memory-limit-mib",
    "--resident-experts", "--resident-budget-gib", "--ssd-expert-cache-mib", "--ssd-expert-cache-headroom-mib", "--pcie-frac", "--pcie-mode",
    "--settings-file", "--spec-min-p", "--yarn-orig-ctx", "--rope-scaling", "--rope-scale", "--yarn-ext-factor", "--yarn-attn-factor", "--yarn-beta-fast",
    "--yarn-beta-slow"};
const char* const kFlags[] = {"--resident-cpu-experts", "--mmap-experts", "--spec-split", "--no-spec-split", "--vram-elastic"};
const char* const kTierValued[] = {"--expert-profile-save", "--expert-profile-save-every", "--adapt-every", "--adapt-swaps", "--adapt-decay",
                                   "--adapt-min-gain", "--adapt-async"};
const char* const kDraftValued[] = {"--spec", "--mtp", "--mtp-max-t", "--mtp-window", "--mtp-q4", "--mtp-draft-vocab", "--suffix-draft"};

template <size_t N> bool in(const std::string& k, const char* const (&list)[N]) {
    return std::find_if(std::begin(list), std::end(list), [&](const char* x) { return k == x; }) != std::end(list);
}

}  // namespace

bool host_args(const std::string& config_text, const std::string& pack, int64_t max_context, uint64_t state_bytes,
               const std::vector<int64_t>& cuts, std::vector<std::string>& out, std::string& err, int chats, int64_t kv_window,
               bool drafter, bool pictures, bool search, int64_t least_reserve) {
    std::map<std::string, std::string> take = {{"--prefill", "auto"}, {"--expert-cache", "auto"}};
    std::vector<std::string> flags;
    try {
        const strata_fmt::JVal root = strata_fmt::json_parse(config_text);
        const strata_fmt::JVal& args = root.at("args");
        for (size_t i = 0; i < args.a.size(); ++i) {
            const std::string k = args[i].str();
            if (in(k, kFlags)) flags.push_back(k);
            else if (i + 1 < args.a.size() &&
                     (in(k, kValued) || (host_experts_on() && in(k, kTierValued)) || (drafter && in(k, kDraftValued))))
                take[k] = args[++i].str();
        }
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
    take["--vram-reserve-mib"] = std::to_string((uint64_t) std::max<int64_t>({0, reserve, least_reserve}) + ((state_bytes + 0xfffff) >> 20));
    if (const std::string& later = take["--vram-reserve-later-mib"]; !later.empty())
        take["--vram-reserve-later-mib"] = std::to_string((uint64_t) std::max<int64_t>({0, std::atoi(later.c_str()), least_reserve}) + ((state_bytes + 0xfffff) >> 20));
    // the drafts a chat alone gets, and one (as main() caps it)
    const int spec = take.count("--spec") ? std::atoi(take["--spec"].c_str()) : 0;
    take.erase("--spec");
    out = {"saguaro-model"};
    for (const auto& [k, v] : take)
        if (!v.empty()) {
            out.push_back(k);
            out.push_back(v);
        }
    for (const std::string& k : flags) out.push_back(k);
    if (pictures) out.push_back("--vision");
    out.push_back("--model-host");
    out.push_back(std::to_string(chats));
    if (kv_window > 0 && kv_window < max_context) {
        out.push_back("--kv-resident");
        out.push_back(std::to_string(kv_window));
    }
    out.push_back("--spec");
    out.push_back(std::to_string(spec >= 2 ? std::min(spec, kWindowRows) : kHostWindow));
    if (!cuts.empty()) {
        std::string at, dev;
        for (size_t i = 0; i < cuts.size(); ++i) {
            at += (i ? "," : "") + std::to_string(cuts[i]);
            dev += (i ? "," : "") + std::to_string(i + 1);
        }
        for (const std::string& a : {std::string("--layer-split"), search ? std::string("auto") : at, std::string("--split-device"), dev, std::string("--trim-stage-weights")})
            out.push_back(a);
    }
    out.push_back("--max-context");
    out.push_back(std::to_string(max_context));
    return true;
}

bool host_vision(const std::string& config_text, HostVision& out, std::string& err) {
    try {
        const strata_fmt::JVal root = strata_fmt::json_parse(config_text);
        if (!root.has("vision")) return true;
        const strata_fmt::JVal& v = root.at("vision");
        auto num = [&](const char* k, int& to) {
            if (v.has(k)) to = (int) v.at(k).i();
        };
        int gpu = out.gpu ? 1 : 0, no_pad = out.no_pad ? 1 : 0;
        num("gpu", gpu);
        num("no_pad", no_pad);
        num("max_tokens", out.max_tokens);
        num("min_tokens", out.min_tokens);
        num("threads", out.threads);
        num("loan_mib", out.loan_mib);
        num("idle_s", out.idle_s);
        out.gpu = gpu != 0;
        out.no_pad = no_pad != 0;
    } catch (const std::exception& e) {
        err = std::string("the \"vision\" entry of SAGUARO_QFN_HOST_CONFIG: ") + e.what();
        return false;
    }
    return true;
}

}  // namespace saguaro::model::qfn
