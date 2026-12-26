// settings_file_test.cpp - the settings-file reader (saguaro_qfn/core/settings_file.hpp; P3, p3-engine-settings;
// CFG-1, ERR-12): the config's "settings" block - a valid block read into the struct, an unknown
// key stopping (CFG-1), a wrong type or range stopping with the key named, the "parallel" sentinel
// resolving against the config's "parallel" (absent, false, a non-number or below 1: 1, the server's
// --batch 1 default), the recognised-not-read pair (ignore_machine_profile CFG-6, turbo DET-6) neither
// stopping a valid config nor accepting a wrong shape, the refusals (a file that cannot be read, a
// config that is not an object or JSON, a "settings" that is not a table), p3-force UPDATE 1's
// (Ken 12-17, D-041) withdrawn-key rule: a config still naming force_config is accepted - the key is
// warned about once on stderr and otherwise ignored, whatever its value, and env-reads-1313-settings'
// old-form shim: the six converted switches' 1.3 env names apply over the defaults (and over a block
// that does not name the key) with the 1.3's own parses, the block's value winning when it names it.
// Synthetic configs only -
// no model, no GPU (the route_window_test pattern, header-only CPU).
//
//     ctest -R settings_file_test
//     (or standalone: g++ -std=c++17 -Wall -Wextra -I include -I ../../src tests/core/settings_file_test.cpp -o settings_file_test)

#include "saguaro_qfn/core/settings_file.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

using strata::core::load_settings_file;
using strata::core::settings_key_known;
using strata::core::Settings;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {

std::filesystem::path dir;
int serial = 0;

// One synthetic config under the test's temp folder (TMPDIR honoured; the folder is removed at the end).
std::string write_config(const std::string& json) {
    const std::string path = (dir / ("config" + std::to_string(++serial) + ".json")).string();
    std::ofstream out(path, std::ios::binary);
    out << json;
    return path;
}

// A config the reader must refuse, the error naming `want` (the key, or what is wrong with the file).
void refuses(const std::string& json, const std::string& want) {
    const std::string path = write_config(json);
    Settings s;
    std::string error;
    if (load_settings_file(path, s, error)) {
        std::printf("FAIL: accepted, wanted a refusal naming %s: %s\n", want.c_str(), json.c_str());
        ++fails;
        return;
    }
    if (error.find(want) == std::string::npos) {
        std::printf("FAIL: the error lacks %s: %s\n", want.c_str(), error.c_str());
        ++fails;
    }
}

// A config the reader must accept, loaded into `s` (the error stays empty).
void accepts(const std::string& json, Settings& s) {
    const std::string path = write_config(json);
    std::string error;
    if (!load_settings_file(path, s, error)) {
        std::printf("FAIL: refused, wanted it accepted: %s (%s)\n", json.c_str(), error.c_str());
        ++fails;
    }
}

}  // namespace

int main() {
    dir = std::filesystem::temp_directory_path() / "strata_settings_file_test";
    std::filesystem::create_directories(dir);

    // env-reads-1313-settings: the reader's legacy_env_settings shim takes the six converted switches'
    // 1.3 env names when the block does not - no ambient value may leak into the defaults below (the
    // write_pacer_test pattern; the compat cases set and unset the names themselves)
#ifdef _WIN32
    _putenv_s("SAGUARO_DIRTY_CAP_MB", "");
    _putenv_s("SAGUARO_QSA_BESIDE", "");
    _putenv_s("SAGUARO_GDN_P40", "");
    _putenv_s("SAGUARO_PREFILL_MMQ_SKIP", "");
    _putenv_s("SAGUARO_SM61_DENSE_MMQ", "");
    _putenv_s("SAGUARO_SM61_DENSE_MMQ_SKIP", "");
#else
    unsetenv("SAGUARO_DIRTY_CAP_MB");
    unsetenv("SAGUARO_QSA_BESIDE");
    unsetenv("SAGUARO_GDN_P40");
    unsetenv("SAGUARO_PREFILL_MMQ_SKIP");
    unsetenv("SAGUARO_SM61_DENSE_MMQ");
    unsetenv("SAGUARO_SM61_DENSE_MMQ_SKIP");
#endif

    // the known set: config/settings.toml's top-level entries and nothing else - since 1.4 P6 the
    // COMPLETE file's (a test in serve/test_settings_load.py pins the set against the schema file
    // itself): the engine's mapped and recognised keys, and the server's and the setup's knobs among
    // them (host, port, sampling, ... - the engine recognises them and leaves them to their consumers);
    // force_config is NOT in it - the key is withdrawn (UPDATE 1, D-041), warned about and ignored,
    // never known
    for (const char* k : {"memory_mode", "oom_priority", "ram_cap_mib", "vram_cap_mib",
                          "full_context_conversations", "ignore_machine_profile", "turbo",
                          "host", "port", "sampling", "vision", "max_context",
                          "no_peer", "spec_pipe", "spec_pipe_rows", "spec_pipe_chain", "spec_pipe_gate",
                          "spec_pipe_copy", "spec_pipe_copy_rows", "spec_pipe_adapt", "spec_pipe_rows_lo",
                          "spec_pipe_gate_lo", "hc_p40", "qkv_packed", "p40_shgate", "attn_p40", "p40_expert",
                          "router_p40", "router_p40_dry", "scores_p40", "topk_p40",
                          "dirty_cap_mb", "qsa_beside", "gdn_p40", "prefill_mmq_skip", "sm61_dense_mmq",
                          "sm61_dense_mmq_skip", "sm61_pattn_scores"})
        CHECK(settings_key_known(k));
    CHECK(!settings_key_known("force_config"));
    CHECK(!settings_key_known("force"));
    CHECK(!settings_key_known("FORCE_CONFIG"));
    CHECK(!settings_key_known(""));

    // a valid block: every mapped key read, the recognised pair neither stopping it nor read into the struct
    {
        Settings s;
        accepts(R"({
            "parallel": 4,
            "settings": {
                "memory_mode": "dedicated",
                "oom_priority": "engine_last",
                "ram_cap_mib": 16384,
                "vram_cap_mib": [8192, 0, 4096],
                "full_context_conversations": 2,
                "ignore_machine_profile": true,
                "turbo": {"available": true, "level": {"drop": 3, "skip": "ssd"}},
                "no_peer": true,
                "spec_pipe": true,
                "spec_pipe_rows": 6,
                "spec_pipe_chain": 5,
                "spec_pipe_gate": 0.8,
                "spec_pipe_copy": 4,
                "spec_pipe_copy_rows": 7,
                "spec_pipe_adapt": 0.5,
                "spec_pipe_rows_lo": 3,
                "spec_pipe_gate_lo": 0.3,
                "hc_p40": "on",
                "qkv_packed": "off",
                "p40_shgate": false,
                "attn_p40": false,
                "p40_expert": false,
                "router_p40": 8,
                "router_p40_dry": false,
                "scores_p40": false,
                "topk_p40": false,
                "dirty_cap_mb": 256,
                "qsa_beside": 4,
                "gdn_p40": false,
                "prefill_mmq_skip": "attn_q,ffn_gate",
                "sm61_dense_mmq": true,
                "sm61_dense_mmq_skip": "attn_v",
                "sm61_pattn_scores": "dp2a"
            }
        })", s);
        CHECK(s.memory_mode == "dedicated");
        CHECK(s.oom_priority == "engine_last");
        CHECK(s.ram_cap_mib == 16384);
        CHECK(s.vram_cap_mib.size() == 3 && s.vram_cap_mib[0] == 8192 && s.vram_cap_mib[1] == 0 &&
              s.vram_cap_mib[2] == 4096);
        CHECK(s.full_context_conversations == 2);
        // settings-1311-env-to-toml: the converted kernel switches read into Settings::switches (the
        // engine publishes them into kernel_settings.hpp's store; no_peer is the setup's - checked, not held)
        CHECK(s.switches.spec_pipe && s.switches.spec_pipe_rows == 6 && s.switches.spec_pipe_chain == 5);
        CHECK(s.switches.spec_pipe_gate == 0.8 && s.switches.spec_pipe_copy == 4 && s.switches.spec_pipe_copy_rows == 7);
        CHECK(s.switches.spec_pipe_adapt == 0.5 && s.switches.spec_pipe_rows_lo == 3 && s.switches.spec_pipe_gate_lo == 0.3);
        CHECK(s.switches.hc_p40 == "on" && s.switches.qkv_packed == "off");
        CHECK(!s.switches.p40_shgate && !s.switches.attn_p40 && !s.switches.p40_expert);
        CHECK(s.switches.router_p40 == 8 && !s.switches.router_p40_dry);
        CHECK(!s.switches.scores_p40 && !s.switches.topk_p40);
        // env-reads-1313-settings: the six 1.3.12/1.3.13 reads, converted - same ride into Settings::switches
        CHECK(s.switches.dirty_cap_mb == 256 && s.switches.qsa_beside == 4);
        CHECK(!s.switches.gdn_p40 && s.switches.sm61_dense_mmq);
        CHECK(s.switches.prefill_mmq_skip == "attn_q,ffn_gate" && s.switches.sm61_dense_mmq_skip == "attn_v");
        CHECK(s.switches.sm61_pattn_scores == "dp2a");
    }

    // the defaults: no block at all (a 1.3.10 config), an empty block, a null block - and the sentinel's
    // answer the config's "parallel" either way
    {
        Settings s;
        accepts(R"({"parallel": 4})", s);
        CHECK(s.memory_mode == "shared" && s.ram_cap_mib == 0 && s.vram_cap_mib.empty());
        CHECK(s.oom_priority == "neutral");   // MEM-9: today's posture is the default
        CHECK(s.full_context_conversations == 4);
        accepts(R"({"settings": {}})", s = Settings{});
        CHECK(s.full_context_conversations == 1);          // no "parallel" in the config: the one conversation
        accepts(R"({"settings": null, "parallel": 2})", s = Settings{});
        CHECK(s.full_context_conversations == 2 && s.memory_mode == "shared");
        accepts(R"({"settings": {"memory_mode": "shared"}})", s = Settings{});
        CHECK(s.memory_mode == "shared" && s.ram_cap_mib == 0);
        // env-reads-1313-settings: the six defaults are the env-unset behaviour (the schema's defaults;
        // the legacy names were unset at the top of main, so the shim had nothing to apply)
        CHECK(s.switches.dirty_cap_mb == 512 && s.switches.qsa_beside == 2);
        CHECK(s.switches.gdn_p40 && !s.switches.sm61_dense_mmq);
        CHECK(s.switches.prefill_mmq_skip.empty() && s.switches.sm61_dense_mmq_skip.empty());
        CHECK(s.switches.sm61_pattn_scores == "exact");
    }

    // the sentinel: "parallel" (explicit, or the key absent) resolves to the config's "parallel"; an
    // explicit count wins over it; 0 is in the schema's range and stays 0
    {
        Settings s;
        accepts(R"({"parallel": 4, "settings": {"full_context_conversations": "parallel"}})", s);
        CHECK(s.full_context_conversations == 4);
        accepts(R"({"settings": {"full_context_conversations": "parallel"}})", s = Settings{});
        CHECK(s.full_context_conversations == 1);
        accepts(R"({"parallel": 4, "settings": {"full_context_conversations": 0}})", s = Settings{});
        CHECK(s.full_context_conversations == 0);
    }

    // "parallel" the config cannot use reads as the one conversation: absent, false, a non-number, below 1
    for (const char* p : {R"({"parallel": false})", R"({"parallel": "4"})", R"({"parallel": 0})",
                          R"({"parallel": -2})", R"({"parallel": 1.5})", R"({"parallel": null})"}) {
        Settings s;
        accepts(p, s = Settings{});
        CHECK(s.full_context_conversations == 1);
    }

    // an unknown key stops (CFG-1), the error naming the key and the rule
    refuses(R"({"settings": {"force_confug": true}})", "settings.force_confug");
    refuses(R"({"settings": {"force_confug": true}})", "CFG-1");
    refuses(R"({"settings": {"memory_mode": "shared", "bogus": 1}})", "settings.bogus");

    // a wrong type or range stops, the error naming the key (the schema's types and ranges, per key)
    refuses(R"({"settings": {"memory_mode": 5}})", "settings.memory_mode");
    refuses(R"({"settings": {"memory_mode": "other"}})", "settings.memory_mode");
    refuses(R"({"settings": {"oom_priority": 5}})", "settings.oom_priority");
    refuses(R"({"settings": {"oom_priority": "engine-middle"}})", "settings.oom_priority");
    refuses(R"({"settings": {"ram_cap_mib": -1}})", "settings.ram_cap_mib");
    refuses(R"({"settings": {"ram_cap_mib": 1.5}})", "settings.ram_cap_mib");
    refuses(R"({"settings": {"ram_cap_mib": "4"}})", "settings.ram_cap_mib");
    refuses(R"({"settings": {"vram_cap_mib": 5}})", "settings.vram_cap_mib");
    refuses(R"({"settings": {"vram_cap_mib": [1, "x"]}})", "settings.vram_cap_mib");
    refuses(R"({"settings": {"vram_cap_mib": [-1]}})", "settings.vram_cap_mib");
    refuses(R"({"settings": {"full_context_conversations": "x"}})", "settings.full_context_conversations");
    refuses(R"({"settings": {"full_context_conversations": -1}})", "settings.full_context_conversations");
    refuses(R"({"settings": {"full_context_conversations": 1.5}})", "settings.full_context_conversations");
    refuses(R"({"settings": {"ignore_machine_profile": "true"}})", "settings.ignore_machine_profile");
    refuses(R"({"settings": {"turbo": 5}})", "settings.turbo");
    // settings-1311-env-to-toml: the converted keys carry the schema's types and ranges (the engine's
    // clamps' bounds for the spec-pipe rows, the three-valued pair's choices, no_peer the setup's bool)
    refuses(R"({"settings": {"no_peer": "yes"}})", "settings.no_peer");
    refuses(R"({"settings": {"spec_pipe": 1}})", "settings.spec_pipe");
    refuses(R"({"settings": {"spec_pipe_rows": 1}})", "settings.spec_pipe_rows");
    refuses(R"({"settings": {"spec_pipe_rows": 9}})", "settings.spec_pipe_rows");
    refuses(R"({"settings": {"spec_pipe_rows": 4.5}})", "settings.spec_pipe_rows");
    refuses(R"({"settings": {"spec_pipe_chain": 0}})", "settings.spec_pipe_chain");
    refuses(R"({"settings": {"spec_pipe_chain": 8}})", "settings.spec_pipe_chain");
    refuses(R"({"settings": {"spec_pipe_copy": -1}})", "settings.spec_pipe_copy");
    refuses(R"({"settings": {"spec_pipe_copy_rows": 9}})", "settings.spec_pipe_copy_rows");
    refuses(R"({"settings": {"spec_pipe_rows_lo": 1}})", "settings.spec_pipe_rows_lo");
    refuses(R"({"settings": {"spec_pipe_gate": "0.69"}})", "settings.spec_pipe_gate");
    refuses(R"({"settings": {"spec_pipe_adapt": -0.5}})", "settings.spec_pipe_adapt");
    refuses(R"({"settings": {"spec_pipe_gate_lo": -0.1}})", "settings.spec_pipe_gate_lo");
    refuses(R"({"settings": {"hc_p40": "maybe"}})", "settings.hc_p40");
    refuses(R"({"settings": {"hc_p40": 1}})", "settings.hc_p40");
    refuses(R"({"settings": {"qkv_packed": "yes"}})", "settings.qkv_packed");
    refuses(R"({"settings": {"p40_shgate": "true"}})", "settings.p40_shgate");
    refuses(R"({"settings": {"attn_p40": 0}})", "settings.attn_p40");
    refuses(R"({"settings": {"p40_expert": 0}})", "settings.p40_expert");
    refuses(R"({"settings": {"router_p40": -1}})", "settings.router_p40");
    refuses(R"({"settings": {"router_p40": 17}})", "settings.router_p40");
    refuses(R"({"settings": {"router_p40_dry": 1}})", "settings.router_p40_dry");
    refuses(R"({"settings": {"scores_p40": "off"}})", "settings.scores_p40");
    refuses(R"({"settings": {"topk_p40": "off"}})", "settings.topk_p40");
    // env-reads-1313-settings: the six converted keys carry the schema's types and ranges (the two ints'
    // floor is 0 - the documented off / usual number - the two bools are bools, the two skip lists strings)
    refuses(R"({"settings": {"dirty_cap_mb": -1}})", "settings.dirty_cap_mb");
    refuses(R"({"settings": {"dirty_cap_mb": 1.5}})", "settings.dirty_cap_mb");
    refuses(R"({"settings": {"dirty_cap_mb": "512"}})", "settings.dirty_cap_mb");
    refuses(R"({"settings": {"qsa_beside": -1}})", "settings.qsa_beside");
    refuses(R"({"settings": {"qsa_beside": 2.5}})", "settings.qsa_beside");
    refuses(R"({"settings": {"gdn_p40": 1}})", "settings.gdn_p40");
    refuses(R"({"settings": {"sm61_dense_mmq": "off"}})", "settings.sm61_dense_mmq");
    refuses(R"({"settings": {"prefill_mmq_skip": 5}})", "settings.prefill_mmq_skip");
    refuses(R"({"settings": {"sm61_dense_mmq_skip": true}})", "settings.sm61_dense_mmq_skip");
    // sm61_pattn_scores (PR #53): the three choices and nothing else - a wrong choice or a wrong type stops
    // the load naming the key (CFG-1); the kernel's reader maps an unknown value to "exact" silently
    refuses(R"({"settings": {"sm61_pattn_scores": "dp8a"}})", "settings.sm61_pattn_scores");
    refuses(R"({"settings": {"sm61_pattn_scores": 1}})", "settings.sm61_pattn_scores");
    refuses(R"({"settings": {"sm61_pattn_scores": true}})", "settings.sm61_pattn_scores");

    // p3-force UPDATE 1 (Ken 12-17, D-041): force_config is WITHDRAWN - an old config naming it is
    // accepted: the reader warns about the key once on stderr and otherwise ignores it, whatever its value
    // (UPDATE 1 item 5: one warning, otherwise ignored).  The warning itself goes to stderr; what this
    // pins is the acceptance and the defaults standing - the key sets nothing.
    {
        Settings s;
        accepts(R"({"settings": {"force_config": true, "memory_mode": "dedicated"}})", s = Settings{});
        CHECK(s.memory_mode == "dedicated");               // the block's other keys still read
        accepts(R"({"settings": {"force_config": false}})", s = Settings{});
        CHECK(s.memory_mode == "shared" && s.ram_cap_mib == 0);   // ignored, defaults stand
        accepts(R"({"settings": {"force_config": "yes"}})", s = Settings{});   // not even type-checked
        CHECK(s.memory_mode == "shared");
        accepts(R"({"settings": {"force_config": 1}})", s = Settings{});
        CHECK(s.memory_mode == "shared");
    }

    // env-reads-1313-settings: the old-form shim - the six converted switches' 1.3 env names stay
    // accepted.  A name the config's "settings" block does not take applies with the 1.3's own parse (the
    // read site's, verbatim - the notices themselves go to stderr; what is pinned is the value); a name
    // the block takes is noted and ignored, the block's value standing.  The names are set by the case
    // and unset after it (the ambient environment was cleared at the top of main).
    {
        auto set_legacy = [](const char* name, const char* value) {
#ifdef _WIN32
            _putenv_s(name, value);
#else
            setenv(name, value, 1);
#endif
        };
        auto unset_legacy = [](const char* name) {
#ifdef _WIN32
            _putenv_s(name, "");
#else
            unsetenv(name);
#endif
        };
        // the block names none of them: every name applies, each with its 1.3 parse - dirty_cap_mb's atoll
        // (a positive value is the cap), qsa_beside's atoi (the kernel's guard takes 0 or less), gdn_p40's
        // "0 answers off" (any other value, the empty one included, is on), the skip lists' strings as
        // they come, sm61_dense_mmq's atoi != 0
        set_legacy("SAGUARO_DIRTY_CAP_MB", "1024");
        set_legacy("SAGUARO_QSA_BESIDE", "8");
        set_legacy("SAGUARO_GDN_P40", "0");
        set_legacy("SAGUARO_PREFILL_MMQ_SKIP", "attn_q");
        set_legacy("SAGUARO_SM61_DENSE_MMQ", "2");
        set_legacy("SAGUARO_SM61_DENSE_MMQ_SKIP", "attn_v,ssm_out");
        {
            Settings s;
            accepts(R"({"parallel": 2})", s);
            CHECK(s.switches.dirty_cap_mb == 1024 && s.switches.qsa_beside == 8);
            CHECK(!s.switches.gdn_p40 && s.switches.sm61_dense_mmq);
            CHECK(s.switches.prefill_mmq_skip == "attn_q" && s.switches.sm61_dense_mmq_skip == "attn_v,ssm_out");
        }
        // the parses' edges, each the old read's own: a garbage or 0 dirty cap is off, an empty gdn_p40 is
        // on, a garbage sm61_dense_mmq is off, a negative qsa_beside passes through (the kernel's guard
        // takes it as the usual number)
        set_legacy("SAGUARO_DIRTY_CAP_MB", "abc");
        set_legacy("SAGUARO_QSA_BESIDE", "-3");
        set_legacy("SAGUARO_GDN_P40", "");
        set_legacy("SAGUARO_SM61_DENSE_MMQ", "abc");
        {
            Settings s;
            accepts(R"({"settings": {}})", s);
            CHECK(s.switches.dirty_cap_mb == 0 && s.switches.qsa_beside == -3);
            CHECK(s.switches.gdn_p40 && !s.switches.sm61_dense_mmq);
        }
        unset_legacy("SAGUARO_DIRTY_CAP_MB");
        unset_legacy("SAGUARO_GDN_P40");
        unset_legacy("SAGUARO_SM61_DENSE_MMQ");
        // the block names the key: its value stands, the env name set beside it is ignored
        set_legacy("SAGUARO_DIRTY_CAP_MB", "1024");
        set_legacy("SAGUARO_GDN_P40", "0");
        {
            Settings s;
            accepts(R"({"settings": {"dirty_cap_mb": 64, "gdn_p40": true}})", s);
            CHECK(s.switches.dirty_cap_mb == 64 && s.switches.gdn_p40);
        }
        unset_legacy("SAGUARO_DIRTY_CAP_MB");
        unset_legacy("SAGUARO_GDN_P40");
        unset_legacy("SAGUARO_QSA_BESIDE");
        unset_legacy("SAGUARO_PREFILL_MMQ_SKIP");
        unset_legacy("SAGUARO_SM61_DENSE_MMQ_SKIP");
    }

    // the file itself: not a config object, not JSON, a "settings" that is not a table, no such file
    refuses("[1, 2]", "expected a config object");
    refuses(R"({"settings":)", "not valid JSON");
    refuses(R"({"settings": 5})", "expected a settings table");
    refuses(R"({"settings": ["shared"]})", "expected a settings table");
    {
        Settings s;
        std::string error;
        const std::string missing = (dir / "no_such_config.json").string();
        CHECK(!load_settings_file(missing, s, error));
        CHECK(error.find("cannot open") != std::string::npos);
    }

    std::filesystem::remove_all(dir);
    if (fails == 0) std::printf("settings_file_test: ok\n");
    return fails == 0 ? 0 : 1;
}