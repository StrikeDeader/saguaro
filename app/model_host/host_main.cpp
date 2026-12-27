// app/model_host/host_main.cpp - `saguaro-model` (host_main.hpp has the usage).
#include "host_main.hpp"
#include "host_plan.hpp"
#include "host_ram.hpp"

#include "saguaro/artifact/gguf_reader.hpp"
#include "saguaro/platform/protocol_out.hpp"
#include "saguaro/conv/store.hpp"
#include "saguaro/mem/planner.hpp"
#include "saguaro/model/model.hpp"
#include "saguaro/sched/host_loop.hpp"
#include "saguaro/serve/engine_server.hpp"
#include "stop_signals.hpp"
#include "strata_fmt/sf_json.h"   // the tree's JSON reader (src/strata_fmt/sf_json.h) - the one engines/qfn's
                                  // --plan reads its config with (PLAN-model-host-plan-141: the same reader)

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#ifndef MAYA_VERSION
#define MAYA_VERSION "0"
#endif

namespace saguaro::app {

namespace sm = saguaro::model;

// The test packs' allowance (toy: no weights; the tiny fixtures: a few MiB): a --devices start on a CPU-only
// build serves them as before; a real model's declared weights are GiB, past this, and are refused.
constexpr uint64_t kCpuTestPackBytes = 256ull << 20;

std::string cpu_only_devices_refusal(const std::vector<int>& devices, bool devices_given, uint64_t weights_bytes,
                                     bool device_backed) {
    if (!devices_given || device_backed || weights_bytes <= kCpuTestPackBytes) return {};
    std::string named;
    for (size_t i = 0; i < devices.size(); ++i) {
        if (i) named += ",";
        named += std::to_string(devices[i]);
    }
    return "--devices " + named + " names a card, but this build has no CUDA, HIP or Metal support (a CPU-only "
           "build): it would serve the model on the CPU. Rebuild with a card backend: "
           "cmake -S . -B build -DMAYA_ENABLE_CUDA=ON (NVIDIA) or -DMAYA_ENABLE_HIP=ON (AMD) or "
           "-DMAYA_KERNELS_METAL=ON (Mac), then build again";
}

namespace {

// A pack's general.architecture -> the family that serves it (the families' own spec headers name both).
// QFN (engines/qfn's two shapes, qwen4exp; PLAN-p4-qfn-model-1 part 1): the family declares and plans
// on every build; its Model's bind() refuses by name until MU-6's routing unit extracts the engine's
// host API - the LegacyDriver path (serve/qfn_engine.py) serves QFN until then and until the card
// gates pass (a build without the qfn_model library answers "no family 'qfn' is registered", as before).
struct ArchFamily {
    const char* arch;
    const char* family;
};
constexpr ArchFamily kArchFamily[] = {{"nemochonk", "nemochonk"}, {"muse-glimmer", "glimmer"},
                                      {"qwen4exp", "qfn"}};

// The host's RAM, bytes (the machine's facts): sysconf's product on POSIX, GlobalMemoryStatusEx on Windows -
// the same figure engines/qfn's total_physical_memory reads.
uint64_t total_ram_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    return ::GlobalMemoryStatusEx(&ms) ? (uint64_t) ms.ullTotalPhys : 0;
#else
    return (uint64_t) ::sysconf(_SC_PHYS_PAGES) * (uint64_t) ::sysconf(_SC_PAGE_SIZE);
#endif
}

struct Args {
    std::string kv;   // the K/V format (model.hpp's Caps::kv_formats; empty: the family's default)
    std::string family, pack, session_dir, mode = "serve", layout, mtp, mmproj, vision_exe;
    std::string settings_file;   // --settings-file <config>: the config's keys are the defaults (PLAN-model-host-plan-141)
    std::vector<int> devices{0}, numa;
    bool devices_given = false;   // (--devices was named, on the command line or in --settings-file: the default
                                  //  {0} is not a card the caller asked for)
    std::vector<std::pair<int, int>> p2p;
    bool p2p_given = false;
    uint64_t ttm_limit = 0;   // (not a flag: the seat's TTM limit, F11; 0 = none)
    int parallel = 2, chunk = 0, draft = 0, resident = 4, keep = 64;
    int64_t max_context = 0, cells = 0, kv_window = -1;   // -1: auto (resolve_window)
    std::string window_why = "--kv-window";
    int turn_token = -1, root_token = -1;
    int64_t root_min = 2048;
    double decode_share = -1;   // -1: 1 where the model reads beside its steps, else 0
    double keep_free_gb = 16;
    double dir_gib = 0, old_days = 7;
    std::string old_dir;
    int64_t save_min = 0;
    double write_budget = 0;
    bool append = true;
    bool save_quiet = false, exit_save = true;
    double save_delay = 120;
    double idle_give = 0;
    int copies = 1;                 // the processes that serve this model on this machine: each plans its part of the RAM and its exit save
    bool draft_fixed = false;       // every step verifies all drafts
    bool root_doc = false;          // a request's named shared-document cut is a root (off until measured)
    std::string pick = "card";      // where tokens are picked: card, host, or check (both, the differences logged)
};

std::vector<int> ints(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string x;
    while (std::getline(ss, x, ','))
        if (!x.empty()) v.push_back(std::atoi(x.c_str()));
    return v;
}

int usage() {
    std::fprintf(stderr,
                 "usage: saguaro-model --pack <gguf> [--mtp <gguf>] [--mmproj <gguf>] [--vision-exe <path>] "
                 "[--family <name>] "
                 "[--devices 0] [--parallel N] "
                 "[--max-context N] [--chunk N] [--draft D] [--cells N] [--session-dir D] [--resident N] "
                 "[--prompt-cache-root N] [--decode-share X] [--save-delay S] [--idle-give S] [--session-keep-free-gb N] "
                 "[--session-gib N] [--session-old DIR] [--session-old-days N] [--save-min-tokens N] [--write-budget-gib N] [--session-append 0|1] [--save-quiet] [--no-exit-save] "
                 "[--keep N] [--kv-window N] [--numa 0,0,1,1] [--p2p 0-1,2-3|none] [--layout <row>] [--kv <format>] "
                  "[--settings-file <config>] [--json] [--draft-fixed] [--root-doc] [--pick card|host|check] "
                 "[--turn-token N] [--root-token N] [--copies N] "
                 "[--describe | --plan | --serve]\n");
    return 2;
}

bool parse(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "saguaro-model: %s needs a value\n", k.c_str());
                std::exit(usage());
            }
            return argv[++i];
        };
        if (k == "--family") a.family = next();
        else if (k == "--pack") a.pack = next();
        else if (k == "--mtp") a.mtp = next();
        else if (k == "--mmproj") a.mmproj = next();
        else if (k == "--vision-exe") a.vision_exe = next();
        else if (k == "--devices") { a.devices = ints(next()); a.devices_given = true; }
        else if (k == "--numa") a.numa = ints(next());
        else if (k == "--layout") a.layout = next();
        else if (k == "--kv") a.kv = next();
        else if (k == "--p2p") {
            a.p2p_given = true;
            std::stringstream ss(next());
            std::string x;
            while (std::getline(ss, x, ',')) {
                const size_t dash = x.find('-');
                if (x == "none" || x.empty()) continue;
                if (dash == std::string::npos) {
                    std::fprintf(stderr, "saguaro-model: --p2p takes pairs a-b (or none), not %s\n", x.c_str());
                    return false;
                }
                a.p2p.push_back({std::atoi(x.substr(0, dash).c_str()), std::atoi(x.substr(dash + 1).c_str())});
            }
        }
        else if (k == "--parallel") a.parallel = std::atoi(next().c_str());
        else if (k == "--max-context") a.max_context = std::atoll(next().c_str());
        else if (k == "--chunk") a.chunk = std::atoi(next().c_str());
        else if (k == "--draft") a.draft = std::atoi(next().c_str());
        else if (k == "--draft-fixed") a.draft_fixed = true;
        else if (k == "--root-doc") a.root_doc = true;
        else if (k == "--copies") a.copies = std::max(1, std::atoi(next().c_str()));
        else if (k == "--pick") {
            a.pick = next();
            if (a.pick != "card" && a.pick != "host" && a.pick != "check") {
                std::fprintf(stderr, "saguaro-model: --pick takes card, host or check, not %s\n", a.pick.c_str());
                return false;
            }
        }
        else if (k == "--turn-token") a.turn_token = std::atoi(next().c_str());
        else if (k == "--root-token") a.root_token = std::atoi(next().c_str());
        else if (k == "--prompt-cache-root") a.root_min = std::atoll(next().c_str());
        else if (k == "--decode-share") a.decode_share = std::atof(next().c_str());
        else if (k == "--session-keep-free-gb") a.keep_free_gb = std::atof(next().c_str());
        else if (k == "--save-delay") a.save_delay = std::atof(next().c_str());
        else if (k == "--idle-give") a.idle_give = std::atof(next().c_str());
        else if (k == "--session-gib") a.dir_gib = std::atof(next().c_str());
        else if (k == "--session-old") a.old_dir = next();
        else if (k == "--session-old-days") a.old_days = std::atof(next().c_str());
        else if (k == "--save-min-tokens") a.save_min = std::atoll(next().c_str());
        else if (k == "--write-budget-gib") a.write_budget = std::atof(next().c_str());
        else if (k == "--session-append") a.append = std::atoi(next().c_str()) != 0;
        else if (k == "--save-quiet") a.save_quiet = true;
        else if (k == "--no-exit-save") a.exit_save = false;
        else if (k == "--cells") a.cells = std::atoll(next().c_str());
        else if (k == "--kv-window") {
            a.kv_window = std::atoll(next().c_str());
            if (a.kv_window < 0) {
                std::fprintf(stderr, "saguaro-model: --kv-window takes the VRAM window's cells (0: all in VRAM)\n");
                return false;
            }
        }
        else if (k == "--session-dir") a.session_dir = next();
        else if (k == "--resident") a.resident = std::atoi(next().c_str());
        else if (k == "--keep") a.keep = std::atoi(next().c_str());
        else if (k == "--settings-file") a.settings_file = next();
        else if (k == "--json") {}   // accepted and ignored: --plan's verdict is JSON either way (saguaro.py always passes it)
        else if (k == "--describe") a.mode = "describe";
        else if (k == "--plan") a.mode = "plan";
        else if (k == "--serve") a.mode = "serve";
        else if (k == "-h" || k == "--help") return false;
        else {
            std::fprintf(stderr, "saguaro-model: unknown argument %s\n", k.c_str());
            return false;
        }
    }
    if (a.devices.empty()) {
        std::fprintf(stderr, "saguaro-model: --devices names no card\n");
        return false;
    }
    if (!a.numa.empty() && a.numa.size() != a.devices.size()) {
        std::fprintf(stderr, "saguaro-model: --numa names %zu nodes for %zu devices\n", a.numa.size(), a.devices.size());
        return false;
    }
    return !a.pack.empty();
}

// --settings-file <config> (PLAN-model-host-plan-141; CTX-3 / CTX-8's check invokes the engine with it): the
// model host's config as serve/model_host.py's host_args() reads it - the host's flags are the config's
// top-level keys, not an args list (saguaro.py's config_context_parallel's note: "a model-host config's -
// saguaro-model takes its flags as config keys, not args").  The reader is the tree's own
// (src/strata_fmt/sf_json.h), the one engines/qfn's --plan reads its config with.  The config's keys are the
// defaults; the argv parse applies over them (QFN's rule: an explicit flag wins).  The server's and the setup's
// keys (engine, exe, model_name, tokenizer, installer, ...) are not the host's: recognised, left to their
// consumers.  A key the host reads with the wrong type stops the run (the plain line, rc 2 - QFN's CFG-1
// spirit); an unopenable or unparseable config likewise.
std::string settings_seed(Args& a, const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return "cannot open the settings file " + path;
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    strata_fmt::JVal root;
    try {
        root = strata_fmt::json_parse(text);
    } catch (const std::exception& e) {
        return path + ": not valid JSON: " + e.what();
    }
    if (root.t != strata_fmt::JVal::OBJ) return path + ": the config is not a JSON object";
    const strata_fmt::JVal& j = root;
    // (a JSON null is absent, as host_args' cfg.get() reads it: the key's default stands)
    auto str = [&j](const char* key, std::string& out) -> std::string {
        const strata_fmt::JVal* v = j.get(key);
        if (v == nullptr || v->t == strata_fmt::JVal::NUL) return {};
        if (v->t != strata_fmt::JVal::STR) return std::string("the config's \"") + key + "\" is not a string";
        out = v->s;
        return {};
    };
    // a number key: absent (or null), the default stands; present, it must be a number
    auto num = [&j](const char* key, int64_t& out) -> std::string {
        const strata_fmt::JVal* v = j.get(key);
        if (v == nullptr || v->t == strata_fmt::JVal::NUL) return {};
        if (v->t != strata_fmt::JVal::NUM) return std::string("the config's \"") + key + "\" is not a number";
        out = v->i();
        return {};
    };
    auto seed = [&j, &num](const char* key, const std::function<void(int64_t)>& set) -> std::string {
        const strata_fmt::JVal* v = j.get(key);
        if (v == nullptr || v->t == strata_fmt::JVal::NUL) return {};
        int64_t val = 0;
        std::string e = num(key, val);
        if (e.empty()) set(val);
        return e;
    };
    // a fractional number key (save_delay): read as the double it is - i() would truncate 90.5 to 90
    auto seedf = [&j](const char* key, const std::function<void(double)>& set) -> std::string {
        const strata_fmt::JVal* v = j.get(key);
        if (v == nullptr || v->t == strata_fmt::JVal::NUL) return {};
        if (v->t != strata_fmt::JVal::NUM) return std::string("the config's \"") + key + "\" is not a number";
        set(v->f());
        return {};
    };
    std::string err;
    err = str("family", a.family);
    if (err.empty()) err = str("pack", a.pack);
    if (err.empty()) err = str("mtp_pack", a.mtp);
    if (err.empty()) err = str("mmproj", a.mmproj);
    if (err.empty()) err = str("layout", a.layout);
    if (err.empty()) err = str("kv", a.kv);
    if (err.empty()) err = str("session_dir", a.session_dir);
    if (!err.empty()) return err;
    err = seed("parallel", [&](int64_t v) { a.parallel = (int) std::max<int64_t>(v, 0); });
    if (err.empty()) err = seed("max_context", [&](int64_t v) { a.max_context = v; });
    if (err.empty()) err = seed("draft", [&](int64_t v) { a.draft = (int) v; });
    if (err.empty()) err = seed("chunk", [&](int64_t v) { a.chunk = (int) v; });
    if (err.empty()) err = seed("cells", [&](int64_t v) { a.cells = v; });
    if (err.empty()) err = seed("resident", [&](int64_t v) { a.resident = (int) v; });
    if (err.empty()) err = seed("keep", [&](int64_t v) { a.keep = (int) v; });
    if (err.empty()) err = seedf("save_delay", [&](double v) { a.save_delay = v; });
    if (err.empty()) err = seedf("idle_give_s", [&](double v) { a.idle_give = v; });
    if (err.empty()) err = seedf("session_gib", [&](double v) { a.dir_gib = v; });
    if (err.empty()) err = str("session_old", a.old_dir);
    if (err.empty()) err = seedf("session_old_days", [&](double v) { a.old_days = v; });
    if (err.empty()) err = seed("save_min_tokens", [&](int64_t v) { a.save_min = v; });
    if (err.empty()) err = seedf("write_budget_gib", [&](double v) { a.write_budget = v; });
    if (err.empty()) err = seed("session_append", [&](int64_t v) { a.append = v != 0; });
    if (err.empty()) err = seed("save_quiet", [&](int64_t v) { a.save_quiet = v != 0; });
    if (err.empty()) err = seed("exit_save", [&](int64_t v) { a.exit_save = v != 0; });
    if (err.empty()) err = seed("kv_window", [&](int64_t v) { a.kv_window = v; });
    if (err.empty()) err = seed("prompt_cache_root", [&](int64_t v) { a.root_min = v; });
    if (err.empty()) err = seedf("decode_share", [&](double v) { a.decode_share = v; });
    if (err.empty()) err = seedf("session_keep_free_gb", [&](double v) { a.keep_free_gb = v; });
    if (err.empty()) err = str("pick", a.pick);
    if (err.empty() && a.pick != "card" && a.pick != "host" && a.pick != "check")
        err = "the config's \"pick\" is card, host or check, not " + a.pick;
    if (const strata_fmt::JVal* v = j.get("draft_fixed"))   // (host_args: any true value)
        a.draft_fixed = v->t == strata_fmt::JVal::BOOL ? v->bv() : (v->t == strata_fmt::JVal::NUM && v->f() != 0);
    if (const strata_fmt::JVal* v = j.get("root_doc"))   // (host_args: any true value; off by default)
        a.root_doc = v->t == strata_fmt::JVal::BOOL ? v->bv() : (v->t == strata_fmt::JVal::NUM && v->f() != 0);
    if (!err.empty()) return err;
    // devices / numa: one number or a list of them (host_args writes a list).  The config's list
    // REPLACES the defaults (Args' devices starts at {0}; appending to it would name card 0 twice).
    // (null is absent: the defaults stand, the list is not cleared)
    auto ints = [&j](const char* key, std::vector<int>& out) -> std::string {
        const strata_fmt::JVal* v = j.get(key);
        if (v == nullptr || v->t == strata_fmt::JVal::NUL) return {};
        out.clear();
        if (v->t == strata_fmt::JVal::NUM) {
            out.push_back((int) v->i());
            return {};
        }
        if (v->t != strata_fmt::JVal::ARR)
            return std::string("the config's \"") + key + "\" is not a number or a list";
        for (const strata_fmt::JVal& e : v->a) {
            if (e.t != strata_fmt::JVal::NUM)
                return std::string("the config's \"") + key + "\" carries a non-number";
            out.push_back((int) e.i());
        }
        return {};
    };
    err = ints("devices", a.devices);
    if (const strata_fmt::JVal* dv = j.get("devices"))
        if (dv->t != strata_fmt::JVal::NUL) a.devices_given = true;   // (a config's devices is --devices, host_args')
    if (err.empty()) err = ints("numa", a.numa);
    if (!err.empty()) return err;
    // p2p: a list of [a, b] pairs ([] = none, host_args' own mapping; absent or null: the host's probe)
    const strata_fmt::JVal* p2p = j.get("p2p");
    if (p2p != nullptr && p2p->t != strata_fmt::JVal::NUL) {
        if (p2p->t != strata_fmt::JVal::ARR) {
            return "the config's \"p2p\" is not a list of pairs";
        } else if (p2p->a.empty()) {
            a.p2p_given = true;   // (host_args: [] -> --p2p none)
        } else {
            for (const strata_fmt::JVal& pair : p2p->a) {
                if (pair.t != strata_fmt::JVal::ARR || pair.a.size() < 2 ||
                    pair.a[0].t != strata_fmt::JVal::NUM || pair.a[1].t != strata_fmt::JVal::NUM)
                    return "the config's \"p2p\" carries an entry that is not an [a, b] pair";
                a.p2p.push_back({(int) pair.a[0].i(), (int) pair.a[1].i()});
            }
            a.p2p_given = true;
        }
    }
    return err;
}

std::string family_of(const Args& a, std::string& err) {
    if (!a.family.empty()) return a.family;
    try {
        maya::GgufFile g(a.pack);
        const maya::MetaValue* v = g.get("general.architecture");
        if (!v) {
            err = a.pack + " carries no general.architecture - name the family with --family";
            return "";
        }
        for (const ArchFamily& af : kArchFamily)
            if (v->s == af.arch) return af.family;
        if (const auto it = sm::arch_table().find(v->s); it != sm::arch_table().end()) return it->second;
        err = "no registered family serves architecture '" + v->s + "' - name one with --family";
    } catch (const std::exception& e) {
        err = std::string("reading ") + a.pack + ": " + e.what();
    }
    return "";
}

const char* tier_name(sm::Tier t) { return t == sm::Tier::vram ? "vram" : t == sm::Tier::host ? "host" : "both"; }

std::string jstr(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\', o += c;
        else if ((unsigned char) c < 0x20) {
            char b[8];
            std::snprintf(b, sizeof b, "\\u%04x", (unsigned) c);
            o += b;
        } else o += c;
    }
    return o + "\"";
}

std::string spec_json(const sm::ModelSpec& s) {
    std::ostringstream o;
    o << "{\"family\": " << jstr(s.info.family) << ", \"architecture\": " << jstr(s.info.architecture)
      << ", \"name\": " << jstr(s.info.name) << ", \"trained_context\": " << s.info.trained_context
      << ", \"vocab\": " << s.info.vocab << ", \"layers\": " << s.info.layers
      << ", \"answer_reserve\": " << s.answer_reserve << ", \"det\": \""
      << (s.det == sm::DeterminismClass::E0 ? "E0" : "E1") << "\", \"caps\": {\"read_beside\": "
      << (s.caps.read_beside ? "true" : "false") << ", \"kv_host_tier\": " << (s.caps.kv_host_tier ? "true" : "false")
      << ", \"images\": " << (s.caps.images ? "true" : "false") << ", \"drafts\": " << s.caps.drafts.size()
      << "}, \"must\": [";
    for (size_t i = 0; i < s.must.size(); ++i)
        o << (i ? ", " : "") << "{\"name\": " << jstr(s.must[i].name) << ", \"bytes\": " << s.must[i].bytes
          << ", \"quant\": " << jstr(s.must[i].quant) << ", \"layers\": [" << s.must[i].layers.begin << ", "
          << s.must[i].layers.end << "]}";
    o << "], \"experts\": [";
    for (size_t i = 0; i < s.experts.size(); ++i)
        o << (i ? ", " : "") << "{\"layers\": [" << s.experts[i].layers.begin << ", " << s.experts[i].layers.end
          << "], \"n\": " << s.experts[i].n << ", \"bytes_per_expert\": " << s.experts[i].bytes_per_expert
          << ", \"quant\": " << jstr(s.experts[i].quant) << "}";
    o << "], \"state\": [";
    for (size_t i = 0; i < s.state.size(); ++i)
        o << (i ? ", " : "") << "{\"name\": " << jstr(s.state[i].name) << ", \"tiers\": \""
          << tier_name(s.state[i].tiers) << "\", \"bytes_per_cell\": " << s.state[i].bytes_per_cell
          << ", \"fixed_bytes\": " << s.state[i].fixed_bytes << ", \"layers\": [" << s.state[i].layers.begin
          << ", " << s.state[i].layers.end << "], \"dev\": " << s.state[i].dev << "}";
    o << "]";
    if (s.placement) {
        const sm::Placement& p = *s.placement;
        o << ", \"placement\": {\"layout\": " << jstr(p.layout) << ", \"logits_dev\": " << p.logits_dev
          << ", \"devices\": [";
        for (size_t i = 0; i < p.devices.size(); ++i)
            o << (i ? ", " : "") << "{\"dev\": " << p.devices[i].dev << ", \"numa\": " << p.devices[i].numa
              << ", \"role\": " << jstr(p.devices[i].role) << ", \"layers\": [" << p.devices[i].layers.begin << ", "
              << p.devices[i].layers.end << "], \"weight_bytes\": " << p.devices[i].weight_bytes
              << ", \"work_bytes\": " << p.devices[i].work_bytes << ", \"slack_bytes\": " << p.devices[i].slack_bytes
              << ", \"scratch_bytes\": " << p.devices[i].scratch_bytes
              << ", \"host_bytes\": " << p.devices[i].host_bytes << ", \"cache_slot_bytes\": "
              << p.devices[i].cache_slot_bytes << ", \"cache_slots\": " << p.devices[i].cache_slots
              << ", \"cache_min_slots\": " << p.devices[i].cache_min_slots << ", \"cache_stream_bytes\": "
              << p.devices[i].cache_stream_bytes << ", \"cache_stream_fixed_bytes\": " << p.devices[i].cache_stream_fixed_bytes
              << ", \"cache_stream_expert_bytes\": " << p.devices[i].cache_stream_expert_bytes
              << ", \"cache_stream_width\": " << p.devices[i].cache_stream_width << ", \"cache_stream_turns\": "
              << p.devices[i].cache_stream_turns << "}";
        o << "]";
        if (p.expert_ram_bytes || p.expert_file_bytes)
            o << ", \"expert_ram_bytes\": " << p.expert_ram_bytes << ", \"expert_file_bytes\": " << p.expert_file_bytes
              << ", \"expert_ram_whole\": " << (p.expert_ram_whole ? "true" : "false") << ", \"expert_ram_pinned\": "
              << (p.expert_ram_pinned ? "true" : "false") << ", \"expert_ram_must\": " << (p.expert_ram_must ? "true" : "false");
        o << ", \"notes\": [";
        for (size_t i = 0; i < p.notes.size(); ++i) o << (i ? ", " : "") << jstr(p.notes[i]);
        o << "]}";
    }
    o << "}";
    return o.str();
}

// The family's spec with the pictures this host serves (host_plan.hpp's picture_facts).
sm::ModelSpec described(const sm::Family& fam, const sm::ModelConfig& cfg) {
    sm::ModelSpec s = fam.describe(cfg);
    picture_facts(s, !cfg.mmproj.empty());
    return s;
}

// The spec as the planner's demand: the must weights, the experts, the per-cell parts as K/V bytes per token,
// the fixed parts and the step's scratch as the per-device overhead.
mem::ModelDemand demand_of(const sm::ModelSpec& s, int rows, int width) {
    mem::ModelDemand d;
    for (const sm::WeightGroup& w : s.must) d.weights_must_bytes += w.bytes;
    for (const sm::ExpertGroup& e : s.experts) d.expert_bytes += (uint64_t) e.n * e.bytes_per_expert;
    uint64_t fixed = 0;
    for (const sm::StatePart& p : s.state) {
        d.kv_bytes_per_token += p.bytes_per_cell;
        fixed += p.fixed_bytes;
    }
    d.overhead_device_bytes = fixed * (uint64_t) rows +
                              (uint64_t) rows * (uint64_t) width * (uint64_t) std::max<int64_t>(1, s.info.vocab) * 4;
    if (s.scratch) d.overhead_device_bytes += s.scratch(sm::StepShape{rows, width});
    // host-pictures-141 step 3: the tower's loan is booked in the plan (D-031) - the planner counts it into
    // must (the first card's line) and the K/V guarantee yields to it.  Q9: the weights stay in the tower's
    // own RAM and go to the card per encode; only the activations are a loan, and between encodes none
    // exists (the room is the expert cache's)
    if (s.vision) d.vision_loan_bytes = s.vision->peak_bytes, d.overhead_host_bytes += sched::kPicCacheBytes;
    return d;
}

mem::MachineFacts facts_of(const std::vector<int>& devs, mem::PartMemory& memory, uint64_t ttm_limit) {
    mem::MachineFacts f;
    for (int d : devs) {
        size_t fr = 0, tot = 0;
        memory.mem_info(d, &fr, &tot);
        mem::DeviceFact df;
        df.vram_bytes = tot;
        f.devices.push_back(df);
    }
    f.ram_bytes = total_ram_bytes();
    ttm_facts(f, ttm_limit);
    return f;
}

// The memory plan for the spec: per card from the family's placement (host_plan.hpp), or - a family that places
// nothing, one card - the pooled demand above.  `why`: the set cannot carry the family at all (no placement for
// several cards, a placement outside the set); the plan's verdict is the caller's.
struct HostPlan {
    mem::PlanResult plan;
    bool per_card = false;
    std::string why;
    CacheFit cache;   // the expert cache per card (a family that reports one)
    bool ok() const { return plan.valid && cache.why.empty(); }
    // (the window rule compares the caches at the full context: what is left once the conversations have grown)
    int64_t slots() const {
        int64_t n = 0;
        for (int64_t v : cache.full) n += v;
        return n;
    }
    uint64_t stream_bytes() const {
        uint64_t n = 0;
        for (uint64_t v : cache.stream) n += v;
        return n;
    }
    bool all_cached() const {
        for (size_t i = 0; i < cache.full.size(); ++i)
            if (cache.full[i] < cache.all[i]) return false;
        return true;
    }
    bool gives_way() const {   // some card's cache shrinks before the full context
        for (size_t i = 0; i < cache.full.size(); ++i)
            if (cache.full[i] < cache.slots[i]) return true;
        return false;
    }
};

HostPlan host_plan(const Args& a, const sm::ModelSpec& spec, int64_t ctx, mem::PartMemory& memory) {
    HostPlan h;
    mem::PlanConfig pc;
    pc.max_context = (uint64_t) ctx;
    pc.parallel = (uint64_t) a.parallel;
    if (spec.placement) {
        mem::ModelDemand d;
        h.why = card_demand(spec, a.devices, a.parallel, 1 + a.draft, &d, ctx, a.kv_window);
        if (!h.why.empty()) return h;
        h.per_card = true;
        const uint64_t ram = total_ram_bytes() / (uint64_t) a.copies;
        const mem::MachineFacts facts = card_facts(a.devices, memory, ram, a.ttm_limit, a.mode == "plan");
        // book as used: the conversations start at the Store's first size (initial_cells) and grow; the cache at
        // load is sized past that, the floor checked at the full context
        const int64_t cells0 = a.cells > 0 ? a.cells : std::min<int64_t>(ctx, 4096);
        auto at = [&](uint64_t full_chats) {
            HostPlan q;
            q.per_card = true;
            mem::PlanConfig c = pc;
            c.full_context_conversations = full_chats;
            q.plan = mem::plan(facts, d, c);
            q.cache = cache_fit(spec, a.devices, q.plan, load_state_bytes(spec, a.devices, a.parallel, cells0));
            if (q.cache.any) mem::grant_expert_ram(q.plan, d, cards_experts(q.cache));
            mem::settle_expert_ram(q.plan);
            return q;
        };
        h = at(0);
        if (spec.caps.shares_context && !(h.ok() && h.plan.expert_ram_cut == 0)) {
            // as many full contexts as fit beside every expert in RAM; none: as many as fit at all
            bool found = h.ok();
            for (int g = a.parallel - 1; g >= 1; --g) {
                HostPlan q = at((uint64_t) g);
                if (!q.ok() || (found && q.plan.expert_ram_cut != 0)) continue;
                const bool best = q.plan.expert_ram_cut == 0;
                h = std::move(q);
                found = true;
                if (best) break;
            }
        }
        return h;
    }
    if (a.devices.size() != 1) {
        h.why = "family '" + spec.info.family + "' reports no placement, so it serves one card (--devices names " +
                std::to_string(a.devices.size()) + ")";
        return h;
    }
    h.plan = mem::plan(facts_of(a.devices, memory, a.ttm_limit), demand_of(spec, a.parallel, 1 + a.draft), pc);
    return h;
}

// The K/V window when --kv-window is not given: none (every cell in VRAM) when that plan holds; else, for a family
// with a host tier (caps.kv_host_tier), kAutoWindow cells when that plan holds - the long context costs VRAM only
// for the window, the rest is host RAM.  QFN has no automatic rule (its setup writes --kv-resident into the config);
// this one is the host's own, and it never changes a config that fits.
constexpr int64_t kAutoWindow = 32768;

// With an expert cache (DevicePlace::cache_slots) the window is also taken when every card's experts do not fit
// beside the whole context's K/V and the window leaves more expert slots (the context's VRAM goes to experts; the
// old K/V is read from the host tier) - also the host's own rule.
void resolve_window(Args& a, const sm::ModelSpec& spec, int64_t ctx, mem::PartMemory& memory) {
    if (memory.unified()) {   // one pool: a host tier frees nothing and is slower to read
        if (a.kv_window > 0) std::fprintf(stderr, "[host] --kv-window is not used on unified memory: the whole context's K/V stays in the one pool\n");
        a.kv_window = 0;
        a.window_why = "unified memory";
        return;
    }
    if (a.kv_window >= 0) return;
    a.kv_window = 0;
    a.window_why = spec.caps.kv_host_tier ? "no window needed" : "this family has no host tier";
    if (!spec.caps.kv_host_tier || !spec.placement || kAutoWindow >= ctx || !memory.device_backed()) return;
    const HostPlan full = host_plan(a, spec, ctx, memory);
    if (!full.why.empty() || !full.per_card) return;
    if (full.ok() && full.all_cached()) {
        a.window_why = full.cache.any ? "it fits beside every expert" : "it fits";
        return;
    }
    a.kv_window = kAutoWindow;
    const HostPlan win = host_plan(a, spec, ctx, memory);
    const bool better = win.why.empty() && win.ok() && (!full.ok() || win.slots() > full.slots());
    if (!better) {   // (the window does not help: the whole context in VRAM, or refuse as before)
        a.kv_window = 0;
        a.window_why = full.ok() ? "a window would leave no more experts on the cards" : "a window would not make it fit";
        return;
    }
    // the widest window that costs no expert more: K/V stays in VRAM as far as the cards have room for it
    a.kv_window = widest_window(kAutoWindow, ctx, [&](int64_t cells) {
        Args w = a;
        w.kv_window = cells;
        const HostPlan p = host_plan(w, spec, ctx, memory);
        return p.why.empty() && p.ok() && p.slots() >= win.slots() && p.stream_bytes() <= win.stream_bytes();
    });
    if (full.ok()) {
        int64_t out = 0;
        for (size_t i = 0; i < full.cache.full.size(); ++i) out += full.cache.all[i] - full.cache.full[i];
        a.window_why = "all of it on the cards would push " + std::to_string(out) + " experts off them; the widest that pushes " +
                       (win.all_cached() ? "none" : "no more than the least window");
    } else {
        a.window_why = "all of it does not fit the cards; the widest that does";
    }
}

// The plan with as many of the family's host units (Placement::host_unit_bytes, read over the link) as cover the cards'
// shortfall (cfg and spec follow); false when they do not cover it.
bool hold_units(const Args& a, const sm::Family& fam, sm::ModelConfig& cfg, sm::ModelSpec& spec, int64_t ctx,
                mem::PartMemory& memory, HostPlan* hp) {
    if (memory.unified()) return false;
    while (spec.placement && spec.placement->host_unit_bytes && spec.placement->host_units < spec.placement->host_units_max) {
        uint64_t miss = 0;
        for (const mem::DeviceLine& l : hp->plan.devices)
            if (!l.ok) miss += l.need - l.have;
        if (!miss) return false;   // something else is short: the refusal names it
        const uint64_t unit = spec.placement->host_unit_bytes;
        const int64_t had = spec.placement->host_units;
        cfg.host_units = std::min(spec.placement->host_units_max, had + (int64_t) ((miss + unit - 1) / unit));
        spec = described(fam, cfg);
        if (!spec.placement || spec.placement->host_units <= had) return false;
        *hp = host_plan(a, spec, ctx, memory);
        if (!hp->why.empty()) return false;
        if (!hp->ok()) continue;
        // (a family may need less beside held units: back to the fewest that do)
        for (;;) {
            uint64_t spare = UINT64_MAX;
            for (const mem::DeviceLine& l : hp->plan.devices) spare = std::min(spare, l.have - l.need);
            const int64_t fewer = spec.placement->host_units - (int64_t) (spare / unit);
            if (fewer >= spec.placement->host_units || fewer < 1) return true;
            sm::ModelConfig c = cfg;
            c.host_units = fewer;
            sm::ModelSpec s = described(fam, c);
            const HostPlan less = host_plan(a, s, ctx, memory);
            if (!less.why.empty() || !less.ok()) return true;
            cfg = c, spec = std::move(s), *hp = less;
        }
    }
    return false;
}

// The held units that stand on the card at load, book as used: what the conversations' first state leaves of the room
// they need at the full context.  A cache of units to the budget (CardBudget): floor 0, it gives way as they grow.
void load_units(const Args& a, sm::ModelConfig& cfg, const sm::ModelSpec& spec, int64_t ctx, HostPlan* hp) {
    const uint64_t slot = spec.placement->host_unit_slot;
    if (a.devices.size() != 1 || slot == 0 || hp->cache.any) return;
    const int64_t cells0 = a.cells > 0 ? a.cells : std::min<int64_t>(ctx, 4096);
    const mem::DeviceLine& l = hp->plan.devices[0];
    const uint64_t taken = l.must + load_state_bytes(spec, a.devices, a.parallel, cells0)[0];
    const int64_t n = l.capacity > taken ? std::min(spec.placement->host_units, (int64_t) ((l.capacity - taken) / slot)) : 0;
    if (n <= 0) return;
    cfg.host_units_loaded = n;
    CacheFit& f = hp->cache;
    f.name = "host-held weights:", f.one = "one";
    f.any = true;
    f.slots = {n};
    f.all = {spec.placement->host_units};
    f.full = f.floor = f.width = {0};
    f.slot_bytes = {slot};
    f.stream = {0};
}

// The plan with the K/V window resolved, a window still open in cfg.  Cards that are short keep some dense weights in host memory; if that is not
// enough or not offered, the wide read's buffers go (cfg and spec follow): slower prompts, not a refusal.
HostPlan fit_plan_open(Args& a, const sm::Family& fam, sm::ModelConfig& cfg, sm::ModelSpec& spec, int64_t ctx,
                  mem::PartMemory& memory) {
    const int64_t window = a.kv_window;
    resolve_window(a, spec, ctx, memory);
    HostPlan hp = host_plan(a, spec, ctx, memory);
    if (hp.why.empty() && hp.per_card && !hp.ok() && memory.device_backed()) {
        sm::ModelConfig held = cfg;
        sm::ModelSpec s = spec;
        HostPlan with = hp;
        if (hold_units(a, fam, held, s, ctx, memory, &with)) {
            load_units(a, held, s, ctx, &with);
            cfg = held;
            spec = std::move(s);
            return with;
        }
    }
    uint64_t read = 0;
    if (spec.placement)
        for (const sm::DevicePlace& d : spec.placement->devices) read += d.read_bytes;
    if (!hp.why.empty() || !hp.per_card || hp.ok() || read == 0 || !memory.device_backed()) return hp;
    sm::ModelConfig narrow = cfg;
    narrow.wide_read = false;
    sm::ModelSpec s = described(fam, narrow);
    Args b = a;
    b.kv_window = window;
    resolve_window(b, s, ctx, memory);
    HostPlan without = host_plan(b, s, ctx, memory);
    if (!without.why.empty() || !without.ok()) return hp;   // (the refusal names the full need)
    std::fprintf(stderr, "[host] the wide prompt read's buffers (%s over the cards) do not fit: prompts read in short passes\n",
                 gib(read).c_str());
    a.kv_window = b.kv_window;
    a.window_why = b.window_why;
    cfg = narrow;
    spec = std::move(s);
    return without;
}

// ... and settled: the family is described again with the window known (ModelConfig::kv_window), since one that books
// buffers for reading through a window needs none without it.  Nothing changes for a family that books the same.
HostPlan fit_plan(Args& a, const sm::Family& fam, sm::ModelConfig& cfg, sm::ModelSpec& spec, int64_t ctx,
                  mem::PartMemory& memory) {
    HostPlan hp = fit_plan_open(a, fam, cfg, spec, ctx, memory);
    cfg.kv_window = a.kv_window > 0 && a.kv_window < ctx ? a.kv_window : 0;
    if (!hp.why.empty() || !hp.per_card || !spec.caps.kv_host_tier || cfg.host_units) return hp;
    sm::ModelSpec s = described(fam, cfg);
    if (!s.placement || s.placement->devices.size() != spec.placement->devices.size()) return hp;
    bool same = true;
    for (size_t i = 0; i < s.placement->devices.size(); ++i)
        same &= s.placement->devices[i].read_bytes == spec.placement->devices[i].read_bytes;
    for (size_t i = 0; i < s.state.size() && i < spec.state.size(); ++i)   // (QFN's K/V lives in host RAM with a window)
        same &= s.state[i].tiers == spec.state[i].tiers;
    if (same) return hp;
    spec = std::move(s);
    return host_plan(a, spec, ctx, memory);
}

wire::Value vint(int64_t i) {
    wire::Value v;
    v.t = wire::Value::T::Int;
    v.i = i;
    return v;
}
wire::Value vstr(const std::string& s) {
    wire::Value v;
    v.t = wire::Value::T::Str;
    v.s = s;
    return v;
}

// The tokens every conversation together may hold on the cards: the card with the least room past its must.
int64_t room_tokens(const sm::ModelSpec& spec, const Args& a, const mem::PlanResult& p) {
    std::vector<uint64_t> cell(a.devices.size(), 0);
    const std::vector<int> dev = part_devices(spec, a.devices);
    for (size_t k = 0; k < spec.state.size(); ++k)
        if (const int i = dev[k] < 0 ? -1 : index_of(a.devices, dev[k]); i >= 0) cell[(size_t) i] += spec.state[k].bytes_per_cell;
    uint64_t least = UINT64_MAX;
    for (size_t i = 0; i < cell.size() && i < p.devices.size(); ++i)
        if (cell[i]) least = std::min(least, (p.devices[i].capacity - std::min(p.devices[i].capacity, p.devices[i].must)) / cell[i]);
    return least == UINT64_MAX ? 0 : (int64_t) least;
}

}  // namespace

int host_main(int argc, char** argv, MemoryFactory memory_factory, const HostSeat& seat) {
    Args a;
    // --settings-file first, before the argv parse (PLAN-model-host-plan-141): the config's keys are the
    // defaults and the explicit argv flags apply over them (QFN's rule for the config's args).  An unopenable
    // or unparseable config stops the run here, before any device work: one plain line, rc 2 - never the
    // usage text (the check's engine that cannot answer gets the same courtesy from the setup's side).
    // (twice given, the last wins - as parse() keeps it, so the seeded config is the parsed one)
    std::string settings_path;
    bool settings_given = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--settings-file" && i + 1 < argc) {
            settings_path = argv[++i];
            settings_given = true;
        }
    }
    if (settings_given) {
        const std::string serr = settings_seed(a, settings_path);
        if (!serr.empty()) {
            std::fprintf(stderr, "saguaro-model: %s\n", serr.c_str());
            return 2;
        }
    }
    if (!parse(argc, argv, a)) return usage();
    if (seat.rocm) a.ttm_limit = seat.ttm_limit_bytes ? seat.ttm_limit_bytes : probe_ttm_pinned_limit();
    if (a.mode == "serve") maya::platform::protocol_init();   // fd 1 for the frames only, before any thread
    if (a.mode == "serve") block_stop_signals();   // (before any thread: the watcher alone takes them)
    if (a.mode == "serve" && seat.open_queues)
        for (const int d : a.devices)
            if (d >= 0) seat.open_queues(d);
    std::string err;
    const std::string fam_name = family_of(a, err);
    const sm::Family* fam = fam_name.empty() ? nullptr : sm::find_family(fam_name);
    if (!fam && err.empty()) {
        err = "no family '" + fam_name + "' is registered (registered:";
        for (const std::string& n : sm::family_names()) err += " " + n;
        err += ")";
    }
    std::unique_ptr<mem::PartMemory> memory = memory_factory();
    // a card this process cannot see: said before anything touches it (a family's describe() may bind its cards)
    const std::string invis = invisible_cards(a.devices, *memory);
    if (a.mode == "plan" && !invis.empty()) {
        std::fprintf(stderr, "saguaro-model: %s\n", invis.c_str());
        return 1;
    }
    sm::ModelConfig cfg;
    cfg.pack = a.pack;
    // the release's separate MTP file (ModelConfig::mtp_pack): --mtp, else mtp-<the pack's file name> beside it
    // when present (a family whose pack carries its MTP block ignores it).  Glimmer's drafter has its own name
    // rule (dflash-<pack> beside it, the family's load_pack): no mtp-<name> probe for it
    cfg.mtp_pack = a.mtp;
    if (cfg.mtp_pack.empty() && fam_name != "glimmer") {
        const std::filesystem::path pp(a.pack);
        const std::filesystem::path side = pp.parent_path() / ("mtp-" + pp.filename().string());
        std::error_code ec;
        if (std::filesystem::is_regular_file(side, ec)) cfg.mtp_pack = side.string();
    }
    // the vision tower's mmproj (host-pictures-141 step 2): by name only - the catalog's pin, written into the
    // host's config by setup; empty: the family has no tower to load and its vision fact is off
    cfg.mmproj = a.mmproj;
    // the vision program's path (gl-pictures-141 step 1): Glimmer's tower drives an external program
    // (vision-glimmer, QFN's reader's shape); by name only, as the mmproj is - written by setup, empty for a
    // family whose tower is in the host
    cfg.vision_exe = a.vision_exe;
    cfg.max_context = a.max_context;
    cfg.devices = a.devices;
    cfg.parallel = a.parallel;
    cfg.draft = a.draft;
    cfg.step_shapes = [rows = a.parallel](int lanes, int width) {
        sched::HostConfig h;
        h.rows = rows;
        return sched::HostLoop::step_shapes(h, std::clamp(lanes, 1, std::max(1, rows)), width);
    };
    cfg.drafter = true;   // the drafter's parts are in the layout either way (DRAFT-3); --draft 0 offers none
    cfg.vision = false;
    cfg.topology = topology_of(a.devices, a.numa, a.p2p, a.p2p_given, *memory);
    cfg.layout = a.layout;
    cfg.kv = a.kv;

    if (a.mode != "serve") {
        if (!fam) {
            std::fprintf(stderr, "saguaro-model: %s\n", err.c_str());
            return 1;
        }
        sm::ModelSpec spec = described(*fam, cfg);
        if (const std::string why = kv_refusal(spec, a.kv); !why.empty()) {
            std::fprintf(stderr, "saguaro-model: %s\n", why.c_str());
            return 1;
        }
        std::string out;
        if (a.mode == "describe") {
            out = spec_json(spec) + "\n";
        } else {
            const int64_t pctx = a.max_context > 0 ? a.max_context : spec.info.trained_context;
            const HostPlan hp = fit_plan(a, *fam, cfg, spec, pctx, *memory);
            if (a.kv_window > 0 && a.kv_window < pctx)
                std::fprintf(stderr, "saguaro-model: K/V window %lld cells on the cards, the rest in the host tier\n",
                             (long long) a.kv_window);
            if (!hp.why.empty()) {
                std::fprintf(stderr, "saguaro-model: %s\n", hp.why.c_str());
                return 1;
            }
            out = mem::to_json(hp.plan) + "\n";
            if (hp.per_card && !memory->device_backed()) {
                std::fprintf(stderr, "saguaro-model: the %s seat knows no card's memory - the per-card lines need the "
                                     "device build\n", memory->name());
            } else if (hp.per_card) {
                std::fprintf(stderr, "%s", card_lines(hp.plan, a.devices).c_str());
                if (hp.plan.valid) std::fprintf(stderr, "%s", cache_lines(hp.cache, a.devices).c_str());
                if (!hp.plan.valid) std::fprintf(stderr, "saguaro-model: %s\n", refusal(hp.plan, a.devices).c_str());
                else if (!hp.cache.why.empty()) std::fprintf(stderr, "saguaro-model: %s\n", hp.cache.why.c_str());
            }
        }
        std::fwrite(out.data(), 1, out.size(), stdout);
        return 0;
    }

    // ---- the wire 3 session
    serve::FrameIO io(0, maya::platform::protocol_fd());
    serve::EngineServer es(io);
    // (host-pictures-141 step 1: the family is described before the handshake so the announcement
    //  carries the pictures' fact - caps images=1 when the config names the tower's mmproj and the family serves it;
    //  serve/model_host.py reads it, and the server sends picture requests only to a host that
    //  said it serves them.  describe() is total - it lands an empty spec on a pack that will not
    //  declare, and bind() names the error below, as before)
    sm::ModelSpec spec = fam && invis.empty() ? described(*fam, cfg) : sm::ModelSpec{};
    wire::Kv caps;
    caps["batch"] = vint(1);
    caps["host"] = vstr("saguaro-model");
    caps["images"] = vint(spec.vision ? 1 : 0);
    wire::Kv settings;
    if (!es.handshake(fam ? fam_name : std::string("none"), MAYA_VERSION, "saguaro-model", caps, settings, err)) {
        std::fprintf(stderr, "[host] %s\n", err.c_str());
        return 1;
    }
    if (!fam) {
        es.fatal(err);
        return 1;
    }
    if (const std::string why = kv_refusal(spec, a.kv); !why.empty()) {
        es.fatal(why);
        return 1;
    }
    // a card this process cannot see (a number past the machine's cards, or hidden by CUDA_VISIBLE_DEVICES /
    // HIP_VISIBLE_DEVICES - the server's child_env writes them from the config's "gpu"): its room would read
    // 0.00 GiB and the plan say SHORT by the whole need.  The load stops here, before any plan, naming the
    // number and the setting that hides it (host_plan.hpp invisible_cards).
    if (!invis.empty()) {
        es.fatal(invis);
        return 1;
    }
    // a CPU-only build with --devices named: stop at start, before any load - a 30B model would otherwise
    // say "ready" and read its prompt for ever on one CPU core (toy / test packs stay exempt)
    {
        const mem::ModelDemand d = demand_of(spec, a.parallel, 1 + a.draft);
        const std::string refusal = cpu_only_devices_refusal(a.devices, a.devices_given, d.weights_must_bytes + d.expert_bytes,
                                                             memory->device_backed());
        if (!refusal.empty()) {
            es.fatal(refusal);
            return 1;
        }
    }
    const int64_t ctx = a.max_context > 0 ? a.max_context : spec.info.trained_context;
    std::fprintf(stderr, "[host] %s (%s): vocab %lld, context %lld, %zu state parts, %d rows, draft %d\n",
                 fam_name.c_str(), spec.info.name.c_str(), (long long) spec.info.vocab, (long long) ctx,
                 spec.state.size(), a.parallel, a.draft);
    // the K/V window (QFN's --kv-resident): the per-cell Tier::both parts keep --kv-window cells on the card, the
    // older ones in the host tier; a call's span (the read chunk + the draft width) stays within window / 2
    const HostPlan hp = fit_plan(a, *fam, cfg, spec, ctx, *memory);
    // SAGUARO_HOST_WINDOW_GROWS (ref/ELASTIC-HOST-PLAN.md step 7; OFF until measured): the window's load-time
    // decision becomes a quiet-settle grow - the window takes free card memory at a quiet point, the first to
    // give and the last to take (host_plan.hpp's WindowGrow / WindowElastic: QFN's numbers, named).
    bool window_grows = false;
    if (const char* v = std::getenv("SAGUARO_HOST_WINDOW_GROWS")) window_grows = v[0] == '1';
    int64_t chunk_max = INT32_MAX;
    if (a.kv_window > 0 && a.kv_window < ctx) {
        if (!spec.caps.kv_host_tier) {
            es.fatal("family '" + fam_name + "' has no host tier for its state (--kv-window needs caps.kv_host_tier)");
            return 1;
        }
        const int64_t span = a.kv_window / 2 - (1 + a.draft) - 1;
        if (span < 1) {
            es.fatal("--kv-window " + std::to_string(a.kv_window) + " is too small for draft " + std::to_string(a.draft) +
                     " (at least " + std::to_string(2 * (a.draft + 3)) + ")");
            return 1;
        }
        // (a family that streams its K/V itself has no window of the store's to stay in)
        if (std::any_of(spec.state.begin(), spec.state.end(), [](const sm::StatePart& p) { return p.tiers == sm::Tier::both; })) chunk_max = span;
        std::fprintf(stderr, "[host] K/V window: %lld of %lld cells a chat on the cards, older ones in host RAM (%s)\n",
                     (long long) a.kv_window, (long long) ctx, a.window_why.c_str());
    } else {
        std::fprintf(stderr, "[host] K/V window: none, all %lld cells a chat on the cards (%s)\n", (long long) ctx,
                     a.window_why.c_str());
    }
    if (window_grows && a.kv_window > 0 && a.kv_window < ctx)
        std::fprintf(stderr, "[host] SAGUARO_HOST_WINDOW_GROWS is on: the K/V window grows into free card memory at "
                             "a quiet point, the first to give and the last to take\n");
    // the placement (the family's, over --devices and the facts) and the per-card plan, checked before any load:
    // a card that does not hold its share refuses the load by name (QFN: the split is priced before load)
    if (!hp.why.empty()) {
        es.fatal(hp.why);
        return 1;
    }
    const mem::PlanResult& mp = hp.plan;
    if (spec.placement) {
        const sm::Placement& pl = *spec.placement;
        std::fprintf(stderr, "[host] placement %s, logits on %s\n", pl.layout.c_str(),
                     pl.logits_dev < 0 ? "the host" : ("card " + std::to_string(pl.logits_dev)).c_str());
        for (const sm::DevicePlace& d : pl.devices)
            std::fprintf(stderr, "[host]   card %d (node %d): %s - weights %s, buffers %s, kernel scratch %s, slack %s, "
                         "pinned host %s\n", d.dev, d.numa, d.role.c_str(), gib(d.weight_bytes).c_str(),
                         gib(d.work_bytes).c_str(), gib(d.scratch_bytes).c_str(), gib(d.slack_bytes).c_str(),
                         gib(d.host_bytes).c_str());
        if (mp.expert_file || (mp.expert_ram_asked && mp.expert_ram + mp.expert_ssd > 0))
            std::fprintf(stderr, "[host]   experts not on a card: RAM store up to %s of %s asked for, read cache of the drive %s; "
                         "%s of RAM stays for the conversations\n", gib(mp.expert_ram).c_str(), gib(mp.expert_ram_asked).c_str(),
                         gib(mp.expert_file).c_str(), gib(chats_room(mp)).c_str());
        for (const std::string& n : pl.notes) std::fprintf(stderr, "[host]   note: %s\n", n.c_str());
    }
    if (hp.per_card && memory->device_backed()) {
        std::fprintf(stderr, "%s", card_lines(mp, a.devices).c_str());
        if (!mp.valid) {
            es.fatal((mp.expert_ram_short ? "the RAM does not hold the experts: " : "the cards do not hold the model: ") + refusal(mp, a.devices));
            return 1;
        }
        if (hp.cache.any) std::fprintf(stderr, "%s", cache_lines(hp.cache, a.devices).c_str());
        if (mp.g < (uint64_t) a.parallel)
            std::fprintf(stderr, "[host] %llu of the %d conversations fit at the full context together; past that the ones at rest park\n",
                         (unsigned long long) mp.g, a.parallel);
        if (!hp.cache.why.empty()) {
            es.fatal("the cards do not hold the expert cache's floor: " + hp.cache.why);
            return 1;
        }
    } else if (hp.per_card) {
        std::fprintf(stderr, "[host] the %s seat: the per-card lines are not checked\n", memory->name());
    } else if (!mp.valid) {
        std::fprintf(stderr, "[host] the memory plan is short (%s) - loading anyway, the family binds its own weights\n",
                     mp.largest_term.c_str());
    }
    // the cache the plan sized (a card that holds every expert: -1, the family's all-on-card default)
    if (hp.cache.any && memory->device_backed()) {
        // (a cache that gives way later is a residency from the load on: every card with experts gets its count)
        cfg.cache_slots.assign(a.devices.size(), -1);
        for (size_t i = 0; i < a.devices.size(); ++i)
            if (hp.cache.slot_bytes[i] && (hp.cache.slots[i] < hp.cache.all[i] || hp.gives_way()))
                // (a card that holds all its experts: whole chunks past them, the family caps at its experts)
                cfg.cache_slots[i] = hp.cache.slots[i] < hp.cache.all[i] ? hp.cache.slots[i]
                                                                         : (hp.cache.all[i] + 31) / 32 * 32;
        cfg.stream_width.assign(a.devices.size(), -1);
        for (size_t i = 0; i < a.devices.size(); ++i)
            if (hp.cache.width[i] > 0) cfg.stream_width[i] = hp.cache.width[i];
    }
    if (mp.expert_ram_asked) cfg.expert_ram_bytes = (int64_t) mp.expert_ram;
    HostRam ram(mp);   // (before the model: it goes after it)
    std::unique_ptr<sm::Model> model = fam->factory(cfg);
    if (!model) {
        es.fatal("the family's factory built no model");
        return 1;
    }
    const bool check_use = hp.per_card && memory->device_backed();
    const std::vector<uint64_t> use0 = check_use ? cards_in_use(a.devices, *memory) : std::vector<uint64_t>{};
    const sm::Status bs = model->bind(sm::Model::BindInput{&mp, nullptr, &ram.book});
    if (!bs.ok) {
        es.fatal("bind: " + bs.message);
        return 1;
    }
    if (const std::string cut = model->bound_layout(); !cut.empty() && cut != cfg.layout) {
        cfg.layout = cut;
        spec = described(*fam, cfg);
    }
    if (check_use) std::fprintf(stderr, "%s", card_use_lines(mp, a.devices, *memory, use0, true, cache_bytes(hp.cache), nullptr,
                                                              spec.placement ? &*spec.placement : nullptr).c_str());
    const bool ex_pinned = spec.placement && spec.placement->expert_ram_pinned;
    ram.family_holds(model->expert_ram_held(), ex_pinned);
    if (const uint64_t held = ram.experts())
        std::fprintf(stderr, "[host]   experts' RAM store: %s held of %s granted\n", gib(held).c_str(), gib(mp.expert_ram).c_str());
    const int best = model->read_chunk();   // known once the weights are bound
    const int chunk = a.chunk > 0 ? a.chunk : best > 0 ? best : 512;
    conv::StoreConfig sc;
    sc.initial_cells = a.cells > 0 ? a.cells : std::min<int64_t>(ctx, 4096);
    sc.max_cells = ctx;
    sc.window_cells = a.kv_window;
    sc.point_every = spec.point_every;
    // SAGUARO_HOST_WINDOW_GROWS: the window's floor keeps a read's span within the window's half (the load's
    // rule above: chunk_max = window / 2 - (1 + draft) - 1): 2 x (read chunk + draft + 2) cells. Past it the
    // window does not shrink - a read that spans the host tier is slow, and the chunk stays valid.
    if (window_grows && a.kv_window > 0 && a.kv_window < ctx)
        sc.window_floor = 2 * (std::min<int64_t>(chunk, chunk_max) + a.draft + 2);
    sc.resident = a.resident;
    sc.keep = a.keep;
    sc.savers = a.copies;
    sc.write_budget = (uint64_t) (std::max(0.0, a.write_budget) * (double) (1ull << 30));
    sc.append = a.append;
    if (const char* v = std::getenv("SAGUARO_TURN_SAVE_VERIFY")) sc.append_verify = std::atoi(v) != 0;
    sc.dir = a.session_dir;
    sc.dir_keep_free = (uint64_t) (std::max(0.0, a.keep_free_gb) * 1e9);
    sc.dir_cap = (uint64_t) (std::max(0.0, a.dir_gib) * (double) (1ull << 30));
    sc.old_dir = a.old_dir;
    sc.old_days = a.old_days;
    sc.readers = std::min(4, std::max(1, a.parallel));
    sc.io_start = [m = model.get()] { m->side_thread(); };
    sc.identity = conv::spec_identity(spec, a.pack);
    sc.part_dev = part_devices(spec, a.devices);
    if (memory->device_backed() && !memory->unified()) sc.card_floor = 128u << 20;
    // the conversations held in host RAM (parked + host tiers) within the plan's host room (F8)
    if (hp.per_card && memory->device_backed() && mp.host_capacity > 0) {
        const int64_t held = model->expert_ram_held();
        if (held >= 0 && mp.expert_ram_asked && (uint64_t) held > mp.expert_ram)
            std::fprintf(stderr, "[host] the experts' copies hold %s of RAM, %s was planned\n", gib((uint64_t) held).c_str(),
                         gib(mp.expert_ram).c_str());
        sc.keep_bytes = chats_room(mp, held);
        // (the plan's room is of the machine's RAM: other programs may hold some of it)
        sc.host_free = [&ram] { return ram.free_now(true); };
        sc.host_give = [m = model.get()](uint64_t bytes) { return m->give_ram(bytes); };
    }
    if (const char* v = std::getenv("SAGUARO_HOST_TAKE_OVER"); !(v && v[0] == '0') &&
        std::any_of(spec.state.begin(), spec.state.end(), [](const model::StatePart& p) { return p.in_place; })) {
        sc.take_over = true;
        std::fprintf(stderr, "[host] SAGUARO_HOST_TAKE_OVER: with %d chats on the cards a new one takes a short idle one's place\n", sc.resident);
    }
    if (const char* v = std::getenv("SAGUARO_HOST_RECENT_S"); v && v[0] == '1') {
        sc.recent_split = true;
        std::fprintf(stderr, "[host] SAGUARO_HOST_RECENT_S is on: a chat idle longer than %.0f s parks before "
                             "one used within it (least recently used first in each group)\n", sc.recent_s);
    }
    // book as used (QFN's give-way against its resident budget): each card's state budget is what the plan left past
    // its must and the cache at load; a growth past it makes the family's cache give way (the budget grows by what
    // it gave), and at a quiet point a budget the conversations no longer fill is taken back (HostConfig::on_quiet).
    // A card allocation that fails anyway gives way its size (the card's own word over the plan's).
    struct Budget {
        conv::Store* store = nullptr;
        CardBudget cards;
        WindowElastic elastic;   // SAGUARO_HOST_WINDOW_GROWS (host_plan.hpp): the window's quiet step and give
    };
    auto budget = std::make_shared<Budget>();
    // (F5: the budget stands on every per-card plan - conversations past it park first, the idle ones --resident
    // kept beyond the plan's rows; the cache gives way only where it was sized to)
    const bool budgeted = hp.per_card && memory->device_backed() && mp.valid;
    // (a family whose chats share the context gives way on a refused allocation too, where the plan had room for all)
    const bool book_as_used = budgeted && hp.cache.any && (hp.gives_way() || spec.caps.shares_context);
    if (budgeted) {
        const std::vector<uint64_t> cb = cache_bytes(hp.cache);
        std::vector<uint64_t> st;
        for (size_t i = 0; i < a.devices.size() && i < mp.devices.size(); ++i) {
            const uint64_t taken = mp.devices[i].must + (i < cb.size() ? cb[i] : 0);
            st.push_back(mp.devices[i].capacity > taken ? mp.devices[i].capacity - taken : 0);
        }
        budget->cards.init(a.devices, st, hp.cache);
        sc.booked_rows = a.parallel;
        sc.shortfall = [budget](int dev, size_t bytes) -> uint64_t {
            return budget->store ? budget->cards.shortfall(dev, budget->store->card_bytes(dev), bytes) : 0;
        };
    }
    if (book_as_used) {
        sm::Model* mdl = model.get();
        budget->cards.give_way = [mdl](int dev, uint64_t b) { return mdl->give_way(dev, b); };
        budget->cards.take_back = [mdl](int dev, uint64_t b) { return mdl->take_back(dev, b); };
        sc.make_room = [budget, mdl](int dev, size_t bytes, bool failed, uint64_t conv) {
            if (budget->store) budget->cards.make_room(dev, budget->store->card_bytes(dev), bytes, failed, conv, mdl->short_of(dev, bytes));
        };
        // SAGUARO_HOST_GIVEWAY_TABLE (ref/ELASTIC-HOST-PLAN.md 5.1): the card budget gives way in the compiled
        // give-way table's order (config::kGiveWayOrder, read there and never retyped - D-002) instead of the
        // family's single give_way at the cache's floor: rank 1 (the Store's saved RAM copies) and rank 5 (the
        // family's expert RAM tier) before rank 7 (the cache).  Ranks 3/6 (the idle-VRAM split at kRecentS) are
        // the Store's idle pass's job (step 2), 2/4 (page cache, PLE rows) have no host source; 8/9 pause.  The
        // RAM ranks free host RAM, not card bytes - logged with their rank, not booked into the card budget.
        // OFF until measured (ref/RULES.md): one line at load says it is on.
        if (const char* v = std::getenv("SAGUARO_HOST_GIVEWAY_TABLE"); v && v[0] == '1') {
            budget->cards.table = true;
            budget->cards.sources.push_back({give_way_rank("saved_ram_copies"), "saved copies", false,
                [budget](int, uint64_t want) -> uint64_t {
                    return budget->store ? budget->store->give_saved_copies(want) : 0;
                }});
            budget->cards.sources.push_back({give_way_rank("expert_ram_tier"), "expert RAM tier", false,
                [mdl](int, uint64_t want) -> uint64_t { return mdl->give_ram(want); }});
            budget->cards.sources.push_back({give_way_rank("expert_vram_cache"), budget->cards.name, true,
                [budget](int dev, uint64_t want) -> uint64_t {
                    return budget->cards.give_way ? budget->cards.give_way(dev, want) : 0;
                }});
            std::fprintf(stderr, "[host] SAGUARO_HOST_GIVEWAY_TABLE is on: the card budget gives way in the compiled "
                                 "table's order (saved copies, expert RAM tier, then the %s), not the cache's floor "
                                 "alone\n", budget->cards.name.c_str());
        }
    }
    // SAGUARO_HOST_WINDOW_GROWS: the window's give (the Store's dev_alloc asks it under a need - before the idle
    // parking and before the cache gives way again) and its quiet step (below: after the cache's take-back - the
    // window is the last to take)
    if (window_grows && a.kv_window > 0 && a.kv_window < ctx) {
        budget->elastic.on = true;
        budget->elastic.init(a.devices);
        sc.window_give = [budget](int dev, size_t bytes, uint64_t conv) -> uint64_t {
            return budget->store ? budget->elastic.give(*budget->store, dev, bytes, conv) : 0;
        };
    }
    conv::Store store(spec, *memory, sc);
    budget->store = &store;
    const int found = store.load_dir();
    if (found) std::fprintf(stderr, "[host] %d saved conversations in %s\n", found, a.session_dir.c_str());
    sched::HostConfig hc;
    hc.rows = a.parallel;
    hc.turn_token = a.turn_token;
    hc.root_token = a.root_token;
    hc.root_min = a.root_min;
    hc.root_doc = a.root_doc;
    if (a.root_doc)
        std::fprintf(stderr, "[host] --root-doc is on: a request's named shared-document cut (bgen k=v "
                             "root_doc) is kept as a shared opening; off by default until measured on a card\n");
    hc.decode_share = a.decode_share >= 0 ? a.decode_share : model->reads_beside() ? 1 : 0;
    if (const double turn = model->read_turn_ms(); turn > 0 && !model->reads_beside()) hc.beside_ms = turn, hc.decode_share = 1, hc.beside_least = 1024;
    hc.save_delay_s = a.save_delay;
    hc.save_min_tokens = a.save_min;
    hc.save_quiet = a.save_quiet;
    hc.idle_give_s = a.idle_give;
    if (a.idle_give > 0)
        std::fprintf(stderr, "[host] a chat idle for %.0f s gives its card memory back and stays in RAM\n", a.idle_give);
    hc.vision_file = a.mmproj;   // (the picture cache's key part: another mmproj never reuses these rows)
    hc.max_draft = a.draft;
    hc.fixed_draft = a.draft_fixed || !(model->drafter() && model->drafter()->width_by_cost());
    if (const char* v = std::getenv("SAGUARO_STEP_LANES")) hc.lanes = std::atoi(v);   // 1: one step at a time (tests)
    hc.keep_lanes = model->lanes_keep_chats();
    // issue #29: no progress for this long during a request ends the engine, and the server starts it again (0: off);
    // ... _IO_S: up to this long while the drive is still read (saguaro-qfn's names and values)
    const char* const dog = std::getenv("SAGUARO_WATCHDOG_S");
    const char* const dog_io = std::getenv("SAGUARO_WATCHDOG_IO_S");
    hc.watchdog_ms = 1000 * (int64_t) std::max(0, dog ? std::atoi(dog) : 60);
    hc.watchdog_io_ms = dog_io ? 1000 * (int64_t) std::max(0, std::atoi(dog_io)) : 10 * hc.watchdog_ms;
    // a burst of requests is placed as one (SAGUARO_HOST_GATHER_MS; 0: a turn of the loop for each)
    hc.gather_ms = hc.keep_lanes ? 3 : 0;
    if (const char* v = std::getenv("SAGUARO_HOST_GATHER_MS")) hc.gather_ms = std::clamp(std::atof(v), 0.0, 50.0);
    if (hc.gather_ms > 0) std::fprintf(stderr, "[host] requests that arrive within %.0f ms of each other start together\n", hc.gather_ms);
    // the chats a step takes at least before a second one starts beside it (1: one chat a step while lanes are free)
    if (const char* v = std::getenv("SAGUARO_STEP_GROUP_MIN")) hc.group_min = std::max(1, std::atoi(v));
    if (const char* v = std::getenv("SAGUARO_HOST_WAIT_ON_SHORTFALL"); v && v[0] == '1') {
        hc.wait_on_shortfall = true;
        std::fprintf(stderr, "[host] SAGUARO_HOST_WAIT_ON_SHORTFALL is on: a chat short of memory holds its row and "
                             "retries instead of ending for memory\n");
    }
    hc.chunk = (int) std::min<int64_t>(chunk, chunk_max);
    if (hc.chunk < chunk)
        std::fprintf(stderr, "[host] read chunk %d -> %d: a read chunk stays within the K/V window's half\n", chunk, hc.chunk);
    if (a.chunk <= 0) hc.lone_chunk = std::min(model->lone_read(), chunk_max);
    hc.head_dev = !memory->device_backed() ? -1 : spec.placement ? spec.placement->logits_dev : a.devices[0];
    hc.vision_dev = memory->device_backed() ? a.devices[0] : -1;   // (the planner books the loan on the set's first card)
    hc.on_quiet = [&ram, &store, &m = *model, ex_pinned] {
        ram.chats(store.host_bytes());
        ram.family_holds(m.expert_ram_held(), ex_pinned);
    };
    hc.on_done = [&ram, &store, &m = *model, ex_pinned](int slot, int64_t tokens) {
        ram.family_holds(m.expert_ram_held(), ex_pinned);
        ram.trim_heap();
        if (const std::string l = ram.line(store.host_bytes(), m.expert_cache_held(), store.memory().freed(-1)); !l.empty())
            std::fprintf(stderr, "[host] host RAM ledger: %s; slot %d at %lld tokens\n", l.c_str(), slot, (long long) tokens);
    };
    if (book_as_used || budget->elastic.on)
        hc.on_quiet = [budget, mem = memory.get(), chats = hc.on_quiet, settled = spec.caps.shares_context] {
            chats();
            for (int d : budget->cards.devs) budget->cards.quiet(d, budget->store->card_bytes(d), settled);   // the cache takes back first
            // SAGUARO_HOST_WINDOW_GROWS: the window takes last - into what is still free above the band top
            // (host_plan.hpp's WindowElastic; it runs before the family's Model::quiet, host_loop.cpp's run())
            budget->elastic.quiet(*budget->store, *mem);
        };
    if (book_as_used && spec.caps.shares_context)
        hc.cache_short = [budget] { return std::any_of(budget->cards.given.begin(), budget->cards.given.end(), [](uint64_t g) { return g > 0; }); };
    if (book_as_used && spec.caps.shares_context)   // beside the answers that go on (generate.cpp's elastic_idle: over 64 MiB to spare)
        hc.on_ended = [budget] {
            for (int d : budget->cards.devs) budget->cards.quiet(d, budget->store->card_bytes(d), true, 64u << 20);
        };
    if (book_as_used) {
        hc.card_lend = [budget](int dev, uint64_t bytes) { return budget->cards.lend(dev, bytes); };
        hc.card_back = [budget](int dev) { budget->cards.lend_back(dev); };
    }
    std::unique_ptr<sample::WindowPicker> picker;
    if (seat.make_picker && hc.head_dev >= 0 && a.pick != "host") picker = seat.make_picker(*memory, hc.head_dev);
    hc.picker = picker.get();
    hc.check_picks = a.pick == "check";
    sched::HostLoop loop(*model, spec, store, *memory, hc, es);
    if (!loop.ready()) {
        es.fatal("no memory for the logits window (" + std::to_string(a.parallel) + " rows x " +
                 std::to_string(1 + a.draft) + " cells x " + std::to_string(spec.info.vocab) + " floats) after the load");
        return 1;
    }
    // a service stop: the rows end, the exit save runs (the gate: no quit() once the loop is gone)
    auto gate = std::make_shared<std::pair<std::mutex, sched::HostLoop*>>();
    gate->second = &loop;
    on_stop_signal([gate] {
        std::lock_guard lk(gate->first);
        if (gate->second) gate->second->quit();
    });
    wire::Kv info;
    info["family"] = vstr(fam_name);
    info["model"] = vstr(spec.info.name);
    info["vocab"] = vint(spec.info.vocab);
    info["multi"] = vint(a.parallel);
    info["max_context"] = vint(ctx);
    info["draft"] = vint(model->drafter() ? std::min(a.draft, model->drafter()->max_drafts()) : 0);
    info["logit_bias"] = vint(1);
    if (std::find(spec.caps.turbo.begin(), spec.caps.turbo.end(), "skip") != spec.caps.turbo.end()) info["turbo_skip"] = vint(1);
    info["logprobs"] = vint(sample::kTopLogprobs);   // (host-logprobs-142: the server's check_request passes a
                                                      // request's logprobs through to an engine that reports them)
    info["memory"] = vstr(memory->name());
    // what a server with several copies routes by: which files fit this engine, and its room in tokens
    info["conv_identity"] = vstr(conv::identity_key(sc.identity));
    {
        int64_t cell = 0, fixed = 0;
        for (const sm::StatePart& p : spec.state) cell += (int64_t) p.bytes_per_cell, fixed += (int64_t) p.fixed_bytes;
        info["conv_cell_bytes"] = vint(cell);
        info["conv_fixed_bytes"] = vint(fixed);
        if (budgeted) info["conv_room_tokens"] = vint(room_tokens(spec, a, mp));
        if (a.kv_window > 0) info["conv_window_tokens"] = vint(a.kv_window);
    }
    es.info(info);
    es.ready(ctx);
    const std::string why = es.serve(loop);
    {
        std::lock_guard lk(gate->first);
        gate->second = nullptr;
    }
    if (const double s = a.exit_save ? store.exit_save_s() : 0; s > 0) {   // the server waits that long (QFN's INFO exit_save_s)
        wire::Kv x;
        x["exit_save_s"] = vint((int64_t) std::ceil(s));
        es.info(x);
    }
    store.save_all(/*under_way_only=*/!a.exit_save);
    if (check_use) std::fprintf(stderr, "%s", card_use_lines(mp, a.devices, *memory, use0, false, cache_bytes(hp.cache)).c_str());
    const sched::LoopStats& ls = loop.stats();
    const conv::StoreStats& ss = store.stats();
    // the acceptance per draft position, engine-wide (llama.cpp's n_acc_tokens_per_pos's shape - the same
    // figures HostLoop's per-request done line carries): position i's rate over the draft rounds
    std::string acc_pos;
    if (ls.draft_rounds > 0) {
        acc_pos = ", acc/pos (";
        for (size_t i = 0; i < ls.drafts_acc_per_pos.size(); ++i) {
            if (i) acc_pos += ", ";
            char one[32];
            std::snprintf(one, sizeof one, "%.3f",
                          (double) ls.drafts_acc_per_pos[i] / (double) ls.draft_rounds);
            acc_pos += one;
        }
        acc_pos += ")";
    }
    std::fprintf(stderr,
                 "[host] ended (%s): %llu steps (%llu row-steps, at most %d rows), %llu tokens, drafts %llu / %llu%s, "
                 "reads %llu tokens; conversations: %llu parked, %llu restored, %llu saved, %llu loaded, %llu dropped, "
                 "%llu parked on a full card, %llu shared openings kept, %llu used; short of memory: %llu answers waited, "
                 "%llu paused, %llu ended\n",
                 why.c_str(), (unsigned long long) ls.steps, (unsigned long long) ls.step_rows, ls.max_rows_seen,
                 (unsigned long long) ls.tokens, (unsigned long long) ls.drafts_accepted,
                 (unsigned long long) ls.drafts_offered, acc_pos.c_str(),
                 (unsigned long long) ls.prefill_tokens,
                 (unsigned long long) ss.parks, (unsigned long long) ss.restores, (unsigned long long) ss.saves,
                 (unsigned long long) ss.loads, (unsigned long long) ss.drops,
                 (unsigned long long) ss.short_parks, (unsigned long long) ss.roots, (unsigned long long) ss.root_uses,
                 (unsigned long long) ls.held, (unsigned long long) ls.paused, (unsigned long long) ls.memory_ends);
    std::fprintf(stderr, "[host] picks: %llu on the card, %llu on the host%s\n", (unsigned long long) ls.picks_card,
                 (unsigned long long) ls.picks_host,
                 hc.check_picks ? (", " + std::to_string(ls.picks_differ) + " tokens differ").c_str() : "");
    for (size_t r = 0; r < ls.by_rows.size(); ++r) {
        const sched::LoopStats::StepTime& t = ls.by_rows[r];
        if (!t.steps) continue;
        const double n = (double) t.steps;
        std::fprintf(stderr, "[host] steps of %zu chats: %llu, width %.1f; ms a step: draft %.1f, verify %.1f, "
                     "picks %.1f, one every %.1f; by width: %s\n", r + 1, (unsigned long long) t.steps, (double) t.width / n,
                     t.draft_ms / n, t.verify_ms / n, t.pick_ms / n, t.every_ms / n,
                     loop.draft_widths().table((int) r + 1).c_str());
    }
    return 0;
}

}  // namespace saguaro::app
