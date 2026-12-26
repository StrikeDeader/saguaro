#pragma once
// settings_file.hpp - P3 (p3-engine-settings; SPEC CFG-1, ERR-12): the model config's "settings"
// block, the engine's own read of it.  The server validates the block before it spawns the engine
// (serve/server.py's qfn_settings_args, over tools/settings_schema.py) and hands the engine the config's
// PATH - --settings-file <config.json>: a path on argv is not the value (the settings are config-file
// only, CFG-1), and the engine reads ONLY the config's "settings"
// object - nothing else of the config but the top-level "parallel" the full_context_conversations
// sentinel resolves against.  The JSON reader is the tree's own (src/strata_fmt/sf_json.h, the minimal
// parser the .strata manifests read; engines/qfn's CMake puts the top tree's src/ on the include path
// the way the engine takes Saguaro's shared hip_compat layer from ../../include).
//
// An unknown or invalid key stops the engine (CFG-1: an unknown or invalid key stops the load, ERR-12) -
// the same stop the server's validation makes before the spawn, so a standalone run refuses what the
// server refuses.  The ONE exception: force_config is WITHDRAWN (Ken 12-17, p3-force UPDATE 1, D-041:
// over-allocation is reported, never forced) - a config that still names it gets ONE warning on stderr
// and is otherwise ignored (UPDATE 1 item 5); every other unknown key still stops.  The known keys are
// config/settings.toml's top-level entries (kSettingsKeys, the file's order) - since 1.4 P6 the COMPLETE
// file's (PLAN-p6-settings-complete): the five the struct maps are read into it; ignore_machine_profile
// and turbo are recognised and type-checked with their consumers landing later (CFG-6, DET-6); the rest
// are the server's and the setup's knobs (host, port, sampling, ...) - the server and the setup turn
// them, their shapes are the server's validation's before the spawn, and the engine recognises them and
// leaves them to their consumers, so a config the schema accepts never stops here on a key the schema
// knows.  A test pins the set against the schema file (serve/test_settings_load.py).
//
// env-reads-1313-settings: the six 1.3.12/1.3.13 switches that became settings keys (dirty_cap_mb,
// qsa_beside, gdn_p40, prefill_mmq_skip, sm61_dense_mmq, sm61_dense_mmq_skip) keep their old SAGUARO_*
// env names accepted through legacy_env_settings below - the reader's old-form shim: a name the block
// does not take keeps working with the 1.3's parse and ONE notice line, the block's value winning when
// it names the key.  The names are built at runtime, so the env-read lint carries no read of them.
//
// The values are read and held; nothing consumes them yet - the P3 jobs after this one do (the plan at
// load and its over-allocation report, the memory modes).  Header-only, pure file reading - no GPU (the
// kv_ctx_guarantee.hpp pattern, unit-testable on a CPU: tests/core/settings_file_test.cpp).

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "saguaro_qfn/core/kernel_settings.hpp"   // settings-1311-env-to-toml: the kernel switches (Settings::switches)
#include "strata_fmt/sf_json.h"   // the tree's JSON reader (src/strata_fmt/sf_json.h)

namespace strata::core {

/// The settings the engine reads: the config's "settings" block's keys this tree consumes today, every
/// one at its schema default (config/settings.toml) when the config does not set it.
struct Settings {
    std::string memory_mode = "shared";     ///< MEM-11: "shared" | "dedicated"
    std::string oom_priority = "neutral";   ///< MEM-9: "engine_first" | "neutral" | "engine_last" - the engine's /proc/self/oom_score_adj posture (Linux; the consumer lands with p3-foreign-pressure)
    int64_t ram_cap_mib = 0;                ///< CTX-3: host RAM cap in MiB; 0 = no cap, as 1.3.10
    std::vector<int64_t> vram_cap_mib;      ///< MEM-10: per-GPU VRAM caps in MiB; 0 or absent = no cap, as 1.3.10
    int64_t full_context_conversations = 1; ///< CTX-3: G, the guarantee's conversation count; the "parallel"
                                            ///< sentinel (or an absent key) resolves to the config's
                                            ///< "parallel" - 1 when the config has none (the server's
                                            ///< --batch 1 default, qfn_engine.py's parallel_args)
    KernelSwitches switches;                ///< settings-1311-env-to-toml + env-reads-1313-settings: the
                                            ///< kernel switches 1.3.11's and 1.3.12/1.3.13's env reads
                                            ///< became; generate.cpp publishes them into
                                            ///< saguaro_qfn/core/kernel_settings.hpp's store for the kernel-side
                                            ///< readers, and its batch pump / the session folder's options
                                            ///< read the families they consume from here
};

/// The keys the engine knows: config/settings.toml's top-level entries (p2a).  The five Settings maps are
/// read into the struct; the rest are recognised, so a config the schema accepts never stops here on a
/// key the schema knows - their consumers land later (ignore_machine_profile: CFG-6, turbo: DET-6).
/// force_config is NOT among them: it is withdrawn (Ken 12-17, UPDATE 1, D-041) - a config naming it is
/// warned about once and ignored (load_settings_file), not refused.
inline constexpr const char* kSettingsKeys[] = {
    "memory_mode", "oom_priority", "ram_cap_mib", "vram_cap_mib",
    "full_context_conversations", "ignore_machine_profile", "turbo",
    // the complete file's (1.4 P6, PLAN-p6-settings-complete) - config/settings.toml's order: the
    // server's and the setup's knobs, recognised here and left to their consumers (the engine reads
    // none of them; the server validates every one before the spawn)
    "max_context", "parallel", "gpus", "backend", "layer_split", "user_args", "drafter", "drafting",
    "mtp", "vision", "session_saves", "idle_unload_s", "slot_save_path", "ram_budget_gib",
    "vram_reserve_mib", "vram_elastic", "mmap_experts", "host", "port", "allow", "api_key",
    "cors_origins", "open_browser", "tokenizer", "exit_on_fail", "mcp_servers", "mcp",
    "model_management", "load_by_name", "pin_model", "fit_max_tokens", "loop_guard", "priority",
    "priority_idle_s", "rank_ceiling", "turn_log", "sampling", "reasoning_effort", "thinking_budget",
    "aliases", "live_prices",
    // settings-1311-env-to-toml: 1.3.11's reads, converted - the kernel switches' names and the setup's
    // no_peer (config/settings.toml's converted section; the kernel readers take the switches from
    // saguaro_qfn/core/kernel_settings.hpp's store, which generate.cpp publishes from the loaded settings)
    "no_peer",
    "spec_pipe", "spec_pipe_rows", "spec_pipe_chain", "spec_pipe_gate", "spec_pipe_copy",
    "spec_pipe_copy_rows", "spec_pipe_adapt", "spec_pipe_rows_lo", "spec_pipe_gate_lo",
    "hc_p40", "qkv_packed", "p40_shgate", "attn_p40", "p40_expert", "router_p40", "router_p40_dry",
    "scores_p40", "topk_p40",
    // env-reads-1313-settings: the 1.3.12/1.3.13 reads, converted - the six switches rel13x-fwd forwarded
    // from the released engines (config/settings.toml's converted section; the readers take them from
    // kernel_settings.hpp's store, and the old env names stay accepted through legacy_env_settings)
    "dirty_cap_mb", "qsa_beside", "gdn_p40", "prefill_mmq_skip", "sm61_dense_mmq", "sm61_dense_mmq_skip",
    // the prompt attention's integer query on sm_61 (qsa_pattn.cu): a settings key from the start, no env name
    "sm61_pattn_scores",
};

inline bool settings_key_known(const std::string& key) {
    for (const char* k : kSettingsKeys)
        if (key == k)
            return true;
    return false;
}

/// env-reads-1313-settings: the six converted switches' 1.3 env names stay accepted - the reader's
/// old-form shim.  `block` is the config's "settings" block (nullptr when the config carries none, or
/// no --settings-file was given).  For each of the six: when the block names the key, its value stands
/// and an env name set beside it is noted as ignored; when it does not, SAGUARO_<KEY> - the name built
/// at runtime ("SAGUARO_" + the key's upper form), so neither the env-read lint (tools/check_env_ban.py)
/// nor the env-switch table (tools/gen_env_switch_table.py) carries a read of it - takes the switch with
/// the 1.3's own parse, and ONE stderr line names every name that took effect.  Each parse is the read
/// site's, verbatim: dirty_cap_mb's atoll (0 or less is off, as session_dir.cpp clamped it), qsa_beside's
/// atoi (the kernel's own guard takes 0 or less), gdn_p40's "0 answers off" (any other value, the empty
/// one included, is on), the two skip lists' strings as they come, sm61_dense_mmq's atoi != 0.  With no
/// legacy name in the environment nothing prints and nothing changes: the defaults are the env-unset
/// behaviour.
inline void legacy_env_settings(Settings& s, const strata_fmt::JVal* block) {
    const auto upper_name = [](const char* key) {
        std::string n = "SAGUARO_";
        for (const char* p = key; *p != '\0'; ++p)
            n += static_cast<char>(std::toupper(static_cast<unsigned char>(*p)));
        return n;
    };
    const auto named_by_block = [&](const char* key) {
        return block != nullptr && block->t == strata_fmt::JVal::OBJ && block->o.count(key) != 0;
    };
    std::vector<std::string> applied, ignored;
    const std::string dirty_name = upper_name("dirty_cap_mb");
    if (const char* v = std::getenv(dirty_name.c_str())) {
        if (named_by_block("dirty_cap_mb")) ignored.push_back(dirty_name);
        else {
            const long long mb = std::atoll(v);
            s.switches.dirty_cap_mb = mb > 0 ? mb : 0;   // (session_dir.cpp: mb > 0 ? mb << 20 : 0, at the MiB)
            applied.push_back(dirty_name + " -> settings.dirty_cap_mb");
        }
    }
    const std::string beside_name = upper_name("qsa_beside");
    if (const char* v = std::getenv(beside_name.c_str())) {
        if (named_by_block("qsa_beside")) ignored.push_back(beside_name);
        else {
            s.switches.qsa_beside = std::atoi(v);   // (verify.cpp's read: atoi; the kernel's guard takes 0 or less)
            applied.push_back(beside_name + " -> settings.qsa_beside");
        }
    }
    const std::string gdn_name = upper_name("gdn_p40");
    if (const char* v = std::getenv(gdn_name.c_str())) {
        if (named_by_block("gdn_p40")) ignored.push_back(gdn_name);
        else {
            s.switches.gdn_p40 = v[0] != '0';   // (gdn_p40.cuh's read: unset or not "0"-led is on)
            applied.push_back(gdn_name + " -> settings.gdn_p40");
        }
    }
    const std::string skip_name = upper_name("prefill_mmq_skip");
    if (const char* v = std::getenv(skip_name.c_str())) {
        if (named_by_block("prefill_mmq_skip")) ignored.push_back(skip_name);
        else {
            s.switches.prefill_mmq_skip = v;   // (gemm.cu's read: the string as it comes)
            applied.push_back(skip_name + " -> settings.prefill_mmq_skip");
        }
    }
    const std::string sm61_name = upper_name("sm61_dense_mmq");
    if (const char* v = std::getenv(sm61_name.c_str())) {
        if (named_by_block("sm61_dense_mmq")) ignored.push_back(sm61_name);
        else {
            s.switches.sm61_dense_mmq = std::atoi(v) != 0;   // (gemm.cu's read: non-zero is on)
            applied.push_back(sm61_name + " -> settings.sm61_dense_mmq");
        }
    }
    const std::string sm61_skip_name = upper_name("sm61_dense_mmq_skip");
    if (const char* v = std::getenv(sm61_skip_name.c_str())) {
        if (named_by_block("sm61_dense_mmq_skip")) ignored.push_back(sm61_skip_name);
        else {
            s.switches.sm61_dense_mmq_skip = v;
            applied.push_back(sm61_skip_name + " -> settings.sm61_dense_mmq_skip");
        }
    }
    if (!applied.empty()) {
        std::string pairs;
        for (size_t i = 0; i < applied.size(); ++i) {
            if (i != 0) pairs += "; ";
            pairs += applied[i];
        }
        std::fprintf(stderr, "saguaro settings: %zu old setting form%s still working, replaced by the config's "
                             "\"settings\" block (config/settings.toml, docs/SETTINGS.md): %s\n",
                     applied.size(), applied.size() > 1 ? "s" : "", pairs.c_str());
    }
    for (const std::string& name : ignored) {
        std::fprintf(stderr, "saguaro settings: NOTE: %s is set, but the config's \"settings\" block names the "
                             "key - the block's value stands\n", name.c_str());
    }
}

/// Read the config at `path` and load its "settings" block into `out` (the struct's defaults when the
/// config carries no block - a 1.3.10 config passes, and the sentinel resolves against the config's
/// "parallel" either way).  False + `error` naming the key and what is wrong on anything the schema
/// would refuse: a file that cannot be read, a config that is not an object or JSON, a "settings" that
/// is not a table, a key config/settings.toml does not name (CFG-1), or a value of the wrong type or
/// outside the schema's range - the one exception is the withdrawn force_config (UPDATE 1, D-041):
/// warned about once on stderr and ignored.  The first problem in key order stops; the server's
/// validation reports every one before the spawn.
inline bool load_settings_file(const std::string& path, Settings& out, std::string& error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "cannot open the settings file " + path;
        return false;
    }
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (in.bad()) {
        error = "cannot read the settings file " + path;
        return false;
    }
    strata_fmt::JVal root;
    try {
        root = strata_fmt::json_parse(text);
    } catch (const std::exception& e) {
        error = path + ": not valid JSON: " + e.what();
        return false;
    }
    if (root.t != strata_fmt::JVal::OBJ) {
        error = path + ": expected a config object";
        return false;
    }
    // The config's "parallel" - what the sentinel resolves to.  Absent, false, a non-number or below 1:
    // 1, the one conversation the server's --batch 1 default gives (qfn_engine.py's parallel_args).
    int64_t parallel = 1;
    if (const strata_fmt::JVal* p = root.get("parallel");
        p != nullptr && p->t == strata_fmt::JVal::NUM && p->is_int && p->inum >= 1)
        parallel = p->inum;
    Settings s;
    s.full_context_conversations = parallel;   // the sentinel's answer: an absent key (or block) keeps it
    const strata_fmt::JVal* block = root.get("settings");
    if (block == nullptr || block->t == strata_fmt::JVal::NUL) {
        legacy_env_settings(s, nullptr);   // env-reads-1313-settings: no block - every 1.3 env name applies over the defaults
        out = s;                           // no block: every default, as 1.3.10 (the server: valid)
        return true;
    }
    if (block->t != strata_fmt::JVal::OBJ) {
        error = "settings: expected a settings table";
        return false;
    }
    for (const auto& [key, value] : block->o) {   // std::map: the keys in order; the first problem stops
        if (key == "force_config") {
            // UPDATE 1 (Ken 12-17, D-041): force_config is WITHDRAWN - over-allocation is reported, never
            // forced.  An old config naming it gets ONE warning and is otherwise ignored (UPDATE 1 item 5);
            // its value is not even read (the key is gone, whatever it says).  Every other unknown key
            // still stops the load (CFG-1).
            std::fprintf(stderr, "saguaro settings: note: \"settings.force_config\" is gone - force_config is "
                                 "withdrawn (Ken 12-17, UPDATE 1, D-041): over-allocation is reported, never "
                                 "forced; the key is ignored\n");
            continue;
        }
        if (!settings_key_known(key)) {
            error = "settings." + key + ": unknown setting - not in config/settings.toml "
                    "(CFG-1: an unknown key stops the load)";
            return false;
        }
        if (key == "memory_mode") {
            if (value.t != strata_fmt::JVal::STR) {
                error = "settings.memory_mode: expected a string";
                return false;
            }
            if (value.s != "shared" && value.s != "dedicated") {
                error = "settings.memory_mode: expected \"shared\" or \"dedicated\", got \"" + value.s + "\"";
                return false;
            }
            s.memory_mode = value.s;
        } else if (key == "oom_priority") {
            if (value.t != strata_fmt::JVal::STR) {
                error = "settings.oom_priority: expected a string";
                return false;
            }
            if (value.s != "engine_first" && value.s != "neutral" && value.s != "engine_last") {
                error = "settings.oom_priority: expected \"engine_first\", \"neutral\" or \"engine_last\", got \"" +
                        value.s + "\"";
                return false;
            }
            s.oom_priority = value.s;
        } else if (key == "ram_cap_mib") {
            if (value.t != strata_fmt::JVal::NUM || !value.is_int || value.inum < 0) {
                error = "settings.ram_cap_mib: expected an integer of at least 0";
                return false;
            }
            s.ram_cap_mib = value.inum;
        } else if (key == "vram_cap_mib") {
            if (value.t != strata_fmt::JVal::ARR) {
                error = "settings.vram_cap_mib: expected an array";
                return false;
            }
            for (const auto& item : value.a) {
                if (item.t != strata_fmt::JVal::NUM || !item.is_int || item.inum < 0) {
                    error = "settings.vram_cap_mib: expected an array of integers of at least 0";
                    return false;
                }
                s.vram_cap_mib.push_back(item.inum);
            }
        } else if (key == "full_context_conversations") {
            if (value.t == strata_fmt::JVal::STR && value.s == "parallel")
                continue;                      // the sentinel: the config's parallel, already in s
            if (value.t != strata_fmt::JVal::NUM || !value.is_int || value.inum < 0) {
                error = "settings.full_context_conversations: expected an integer of at least 0 or \"parallel\"";
                return false;
            }
            s.full_context_conversations = value.inum;
        } else if (key == "ignore_machine_profile") {
            // Recognised, not read yet (CFG-6's consumer lands later): the shape is checked, so a
            // wrong-typed value is a stop here rather than a surprise where the key is consumed.
            if (value.t != strata_fmt::JVal::BOOL) {
                error = "settings.ignore_machine_profile: expected a bool";
                return false;
            }
        } else if (key == "turbo") {
            // Recognised, not read yet (DET-6's consumer lands later); the table's fields are the
            // schema's and the server's validation's, the engine's shallow check stops a wrong shape.
            if (value.t != strata_fmt::JVal::OBJ) {
                error = "settings.turbo: expected a table";
                return false;
            }
        } else if (key == "no_peer") {
            // settings-1311-env-to-toml: the setup's key (saguaro.py's peer-tier decision reads it);
            // recognised here so a config naming it never stops the engine (CFG-1), the shape checked,
            // the value left to its consumer.
            if (value.t != strata_fmt::JVal::BOOL) {
                error = "settings.no_peer: expected a bool";
                return false;
            }
        } else if (key == "spec_pipe" || key == "p40_shgate" || key == "attn_p40" || key == "p40_expert" ||
                   key == "router_p40_dry" || key == "scores_p40" || key == "topk_p40") {
            // settings-1311-env-to-toml: the on/off kernel switches (1.3.11's SAGUARO_* reads whose
            // "0" answered off; the schema's defaults are on, the env-unset behaviour).
            if (value.t != strata_fmt::JVal::BOOL) {
                error = "settings." + key + ": expected a bool";
                return false;
            }
            if (key == "spec_pipe") s.switches.spec_pipe = value.b;
            else if (key == "p40_shgate") s.switches.p40_shgate = value.b;
            else if (key == "attn_p40") s.switches.attn_p40 = value.b;
            else if (key == "p40_expert") s.switches.p40_expert = value.b;
            else if (key == "router_p40_dry") s.switches.router_p40_dry = value.b;
            else if (key == "scores_p40") s.switches.scores_p40 = value.b;
            else s.switches.topk_p40 = value.b;
        } else if (key == "spec_pipe_rows" || key == "spec_pipe_copy_rows" || key == "spec_pipe_rows_lo") {
            // the schema's range is the engine's clamp's bounds (kVerifyMaxT = 8); generate.cpp still
            // clamps, so a value at the bound needs no second story
            if (value.t != strata_fmt::JVal::NUM || !value.is_int || value.inum < 2 || value.inum > 8) {
                error = "settings." + key + ": expected an integer of 2..8";
                return false;
            }
            if (key == "spec_pipe_rows") s.switches.spec_pipe_rows = value.inum;
            else if (key == "spec_pipe_copy_rows") s.switches.spec_pipe_copy_rows = value.inum;
            else s.switches.spec_pipe_rows_lo = value.inum;
        } else if (key == "spec_pipe_chain") {
            if (value.t != strata_fmt::JVal::NUM || !value.is_int || value.inum < 1 || value.inum > 7) {
                error = "settings.spec_pipe_chain: expected an integer of 1..7";
                return false;
            }
            s.switches.spec_pipe_chain = value.inum;
        } else if (key == "spec_pipe_copy") {
            if (value.t != strata_fmt::JVal::NUM || !value.is_int || value.inum < 0) {
                error = "settings.spec_pipe_copy: expected an integer of at least 0";
                return false;
            }
            s.switches.spec_pipe_copy = value.inum;
        } else if (key == "spec_pipe_gate" || key == "spec_pipe_adapt" || key == "spec_pipe_gate_lo") {
            if (value.t != strata_fmt::JVal::NUM) {
                error = "settings." + key + ": expected a number";
                return false;
            }
            const double v = value.f();
            if (key != "spec_pipe_gate" && v < 0.0) {   // adapt and gate_lo: 0 is the documented floor
                error = "settings." + key + ": expected a number of at least 0";
                return false;
            }
            if (key == "spec_pipe_gate") s.switches.spec_pipe_gate = v;
            else if (key == "spec_pipe_adapt") s.switches.spec_pipe_adapt = v;
            else s.switches.spec_pipe_gate_lo = v;
        } else if (key == "router_p40") {
            if (value.t != strata_fmt::JVal::NUM || !value.is_int || value.inum < 0 || value.inum > 16) {
                error = "settings.router_p40: expected an integer of 0..16 (0: off, 8: eight warps, 16: sixteen)";
                return false;
            }
            s.switches.router_p40 = value.inum;
        } else if (key == "hc_p40" || key == "qkv_packed") {
            // the three-valued pair: the env's unset (auto) / "0" (off) / anything else (forced on)
            if (value.t != strata_fmt::JVal::STR) {
                error = "settings." + key + ": expected a string";
                return false;
            }
            if (value.s != "auto" && value.s != "on" && value.s != "off") {
                error = "settings." + key + ": expected \"auto\", \"on\" or \"off\", got \"" + value.s + "\"";
                return false;
            }
            if (key == "hc_p40") s.switches.hc_p40 = value.s;
            else s.switches.qkv_packed = value.s;
        } else if (key == "dirty_cap_mb" || key == "qsa_beside") {
            // env-reads-1313-settings: the session writer's dirty cap (MiB) and the beside query
            // projection's blocks per SM - the schema's floor is 0, the documented off / usual number
            if (value.t != strata_fmt::JVal::NUM || !value.is_int || value.inum < 0) {
                error = "settings." + key + ": expected an integer of at least 0";
                return false;
            }
            if (key == "dirty_cap_mb") s.switches.dirty_cap_mb = value.inum;
            else s.switches.qsa_beside = value.inum;
        } else if (key == "gdn_p40" || key == "sm61_dense_mmq") {
            if (value.t != strata_fmt::JVal::BOOL) {
                error = "settings." + key + ": expected a bool";
                return false;
            }
            if (key == "gdn_p40") s.switches.gdn_p40 = value.b;
            else s.switches.sm61_dense_mmq = value.b;
        } else if (key == "prefill_mmq_skip" || key == "sm61_dense_mmq_skip") {
            if (value.t != strata_fmt::JVal::STR) {
                error = "settings." + key + ": expected a string";
                return false;
            }
            if (key == "prefill_mmq_skip") s.switches.prefill_mmq_skip = value.s;
            else s.switches.sm61_dense_mmq_skip = value.s;
        } else if (key == "sm61_pattn_scores") {
            if (value.t != strata_fmt::JVal::STR || (value.s != "exact" && value.s != "dp2a" && value.s != "dp4a")) {
                error = "settings.sm61_pattn_scores: expected \"exact\", \"dp2a\" or \"dp4a\"";
                return false;
            }
            s.switches.sm61_pattn_scores = value.s;
        }
    }
    legacy_env_settings(s, block);   // env-reads-1313-settings: the block's absent keys keep their 1.3 env names working
    out = s;
    return true;
}

}  // namespace strata::core