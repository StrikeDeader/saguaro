// gemm_autotune_test - the first-start GEMM autotune's table on synthetic files: no model, no GPU.  The
// fingerprint gate (a table measured on another card / driver / build is refused, and the caller re-measures),
// the atomic save, QEngine's write-once merge rule (add_if_absent: the saved winner stands), the lookup rule
// (exact shape, nearest token bucket - the shipped hipBLASLt table's rule), the variant token parser, the
// table's home (beside the expert profile, and in the config's var dir under --session-dir), and the sweep's
// shape list.
#include "saguaro_qfn/prefill/gemm_autotune.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;

using strata::prefill::gemm_autotune::Fingerprint;
using strata::prefill::gemm_autotune::Row;
using strata::prefill::gemm_autotune::Table;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) ++failures;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
}

// A scratch directory under the working directory (the build's): the test never writes outside the tree.
struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::current_path() /
               ("gemm-autotune-test-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

const Fingerprint kFp{"Tesla-P40_sm_61", "driver570", "1.3.2+cublas12040"};

Row row(const char* phase, const char* dtype, int64_t n, int64_t k, int64_t ldy, int64_t t, const char* variant,
        double ms) {
    Row r;
    r.phase = phase;
    r.dtype = dtype;
    r.n = n;
    r.k = k;
    r.ldy = ldy;
    r.t = t;
    r.variant = variant;
    r.ms = ms;
    return r;
}

void write(const fs::path& p, const std::string& text) {
    std::ofstream out(p);
    out << text;
}

}  // namespace

int main() {
    TempDir dir;
    const fs::path path = dir.path / "gemm-autotune.txt";

    // ---- the save / load round trip carries every field and the fingerprint
    {
        Table t;
        check(t.add_if_absent(row("prompt", "bf16", 10240, 2560, 10240, 512, "fp32", 12.5)), "add_if_absent takes a new key");
        check(t.add_if_absent(row("decode", "f16", 2560, 6144, 2560, 1, "fp16", 0.25)), "add_if_absent takes a second key");
        std::string err;
        check(t.save(path.string(), kFp, err), "save writes the file");
        if (!err.empty()) std::printf("     err: %s\n", err.c_str());
        Table t2;
        check(t2.load(path.string(), kFp, err), "load reads it back");
        check(t2.size() == 2, "both rows came back");
        const Row* r = t2.winner("bf16", 10240, 2560, 10240, 512);
        check(r && r->variant == "fp32" && r->ms == 12.5 && r->phase == "prompt", "the row's fields survived");
        check(t2.fingerprint().gpu == kFp.gpu && t2.fingerprint().driver == kFp.driver &&
                  t2.fingerprint().build == kFp.build,
              "the fingerprint came back");
        check(!fs::exists(dir.path / "gemm-autotune.txt.tmp"), "the temp file was renamed away");
    }

    // ---- the fingerprint gate: another card, driver or build re-measures instead of reading
    {
        std::string err;
        Table t;
        const Fingerprint other_gpu{"Tesla-P100_sm_60", "driver570", "1.3.2+cublas12040"};
        check(!t.load(path.string(), other_gpu, err), "another card's table is refused");
        std::printf("     err: %s\n", err.c_str());
        const Fingerprint other_driver{"Tesla-P40_sm_61", "driver571", "1.3.2+cublas12040"};
        check(!t.load(path.string(), other_driver, err), "another driver's table is refused");
        const Fingerprint other_build{"Tesla-P40_sm_61", "driver570", "1.3.3+cublas12040"};
        check(!t.load(path.string(), other_build, err), "another build's table is refused");
        check(t.load(path.string(), kFp, err), "the same fingerprint still loads");
    }

    // ---- malformed files are refused, naming the line (the header carries this PC's fingerprint, so each
    // case is refused by the row check it means to test)
    {
        std::string err;
        Table t;
        const std::string head = std::string(Table::kMagic) + " " + kFp.gpu + " " + kFp.driver + " " + kFp.build + "\n";
        write(path, "STRATA_GEMM_AUTOTUNE_V1 a b\n");
        check(!t.load(path.string(), kFp, err), "a short header is refused");
        write(path, "# no header at all\nprompt bf16 1 1 1 1 fp32 1\n");
        check(!t.load(path.string(), kFp, err), "a file without the magic is refused");
        write(path, head + "prompt bf16 1 1 1 fp32 1\n");
        check(!t.load(path.string(), kFp, err), "a row missing a field is refused");
        write(path, head + "prompt bf16 0 1 1 1 fp32 1 extra\n");
        check(!t.load(path.string(), kFp, err), "a non-positive n is refused");
        write(path, head + "zzz bf16 1 1 1 1 fp32 1\n");
        check(!t.load(path.string(), kFp, err), "an unknown phase is refused");
        write(path, head + "prompt bf16 2 1 1 1 fp32 1\n");
        check(!t.load(path.string(), kFp, err), "ldy < n is refused");
        write(path, head + "prompt bf16 1 1 1 1 fp32 -1\n");
        check(!t.load(path.string(), kFp, err), "a negative ms is refused");
        write(path, head + "prompt bf16 1 1 1 1 fp32 1\nprompt bf16 1 1 1 1 fp16 2\n");
        check(!t.load(path.string(), kFp, err), "a duplicate key is refused");
        write(path, head);
        check(t.load(path.string(), kFp, err), "an empty table (header only) loads");
        check(t.size() == 0, "with no rows");
    }

    // ---- QEngine's write-once rule: a key the file lacks is tuned, a key it has stands
    {
        Table t;
        t.add_if_absent(row("prompt", "bf16", 10240, 2560, 10240, 512, "fp32", 12.5));
        check(!t.add_if_absent(row("prompt", "bf16", 10240, 2560, 10240, 512, "fp16", 99.0)),
              "the saved winner is not re-measured over");
        check(t.size() == 1, "and not added twice");
        check(!t.add_if_absent(row("prompt", "bf16", 10240, 2560, 10240, 0, "fp16", 1.0)), "a non-positive t is refused");
        check(!t.add_if_absent(row("prompt", "bf16", 10240, 2560, 10240, 512, "", 1.0)), "an empty variant is refused");
    }

    // ---- the lookup: the shape exact, the token bucket nearest (a tie the smaller), nothing else
    {
        Table t;
        t.add_if_absent(row("prompt", "bf16", 10240, 2560, 10240, 512, "fp32", 12.5));
        t.add_if_absent(row("prompt", "bf16", 10240, 2560, 10240, 2048, "fp16", 40.0));
        t.add_if_absent(row("prompt", "f16", 10240, 2560, 10240, 512, "fp16", 11.0));
        t.add_if_absent(row("decode", "bf16", 2560, 6144, 2560, 1, "fp16", 0.25));
        const Row* r = t.winner("bf16", 10240, 2560, 10240, 512);
        check(r && r->variant == "fp32", "the exact bucket");
        r = t.winner("bf16", 10240, 2560, 10240, 700);
        check(r && r->variant == "fp32", "700 tokens: the nearer of 512 and 2048");
        r = t.winner("bf16", 10240, 2560, 10240, 1300);
        check(r && r->variant == "fp16", "1300 tokens: 2048 (748 away) beats 512 (788 away)");
        r = t.winner("bf16", 10240, 2560, 10240, 1280);
        check(r && r->variant == "fp32", "1280 is the tie: the smaller bucket (512) wins");
        r = t.winner("f16", 10240, 2560, 10240, 512);
        check(r && r->variant == "fp16", "the dtype is part of the key");
        r = t.winner("bf16", 10240, 2560, 10240, 513);
        check(r && r->variant == "fp32", "a near bucket still answers");
        r = t.winner("bf16", 12288, 2560, 12288, 512);
        check(r == nullptr, "another N has no row");
        r = t.winner("bf16", 2560, 6144, 2560, 1);
        check(r && r->variant == "fp16", "the decode row answers its own shape");
        r = t.winner("bf16", 10240, 2560, 10240 + 64, 512);
        check(r == nullptr, "a wider ldy has no row (the shape is exact)");
        check(!t.has("bf16", 10240, 2560, 10240, 700), "has() is the exact bucket");
        check(t.has("bf16", 10240, 2560, 10240, 2048), "has() finds the row");
    }

    // ---- the variant token parser
    {
        int64_t id = 0;
        check(strata::prefill::gemm_autotune::parse_lt_variant("lt1176", id) && id == 1176, "lt1176 parses");
        check(!strata::prefill::gemm_autotune::parse_lt_variant("lt0", id), "lt0 is not a solution");
        check(!strata::prefill::gemm_autotune::parse_lt_variant("lt", id), "a bare lt is not");
        check(!strata::prefill::gemm_autotune::parse_lt_variant("lt1a6", id), "non-digits are not");
        check(!strata::prefill::gemm_autotune::parse_lt_variant("fp32", id), "the other tokens are not");
        check(!strata::prefill::gemm_autotune::parse_lt_variant("Lt1176", id), "the case is part of the token");
    }

    // ---- the table's home beside the expert profile
    {
        using strata::prefill::gemm_autotune::beside_profile;
        check(beside_profile("/models/qwen4/expert-profile.bin", "gemm-autotune.txt") ==
                  "/models/qwen4/gemm-autotune.txt",
              "the profile's folder");
        check(beside_profile("C:\\models\\qwen4\\profile.bin", "gemm-autotune.txt") ==
                  "C:\\models\\qwen4\\gemm-autotune.txt",
              "a Windows path");
        check(beside_profile("profile.bin", "gemm-autotune.txt").empty(), "a bare file name has no folder");
        check(beside_profile("", "gemm-autotune.txt").empty(), "no profile, no home");
    }

    // ---- the table's home in the config's var dir (bl38fix step 2: --session-dir's parent, not the profile's folder)
    {
        using strata::prefill::gemm_autotune::table_home;
        // the fix: a test config that reuses a production expert profile still homes the table in its own var
        // dir - the one --session-dir (<var>/sessions) sits under - not in the production one
        check(table_home("/opt/llm/var/Qwen4-35B-A3B/sessions",
                         "/opt/llm/saguaro/var/models/Qwen4-35B-A3B/expert-profile.bin", "gemm-autotune.txt") ==
                  "/opt/llm/var/Qwen4-35B-A3B/gemm-autotune.txt",
              "the table follows --session-dir's var dir, not the expert profile's production folder");
        // no --session-dir: the expert profile's folder, exactly as beside_profile homed it
        check(table_home("", "/models/qwen4/expert-profile.bin", "gemm-autotune.txt") ==
                  "/models/qwen4/gemm-autotune.txt",
              "no --session-dir: the profile's folder stands");
        check(table_home("sessions", "/models/qwen4/expert-profile.bin", "gemm-autotune.txt") ==
                  "/models/qwen4/gemm-autotune.txt",
              "a --session-dir naming no folder falls back to the profile's");
        check(table_home("", "", "gemm-autotune.txt").empty(), "no session dir and no profile: no home");
        check(table_home("sessions", "", "gemm-autotune.txt").empty(), "a folderless session dir and no profile: no home");
    }

    // ---- the sweep's shape list: both geometries, both dtypes, both phases, the buckets documented
    {
        const auto fn = strata::prefill::gemm_autotune::sweep_shapes(false);
        const auto q4 = strata::prefill::gemm_autotune::sweep_shapes(true);
        check(fn.size() == 6 * 2 * 4 && q4.size() == 4 * 2 * 4, "every shape x dtype x bucket is listed");
        bool prompt_seen = false, decode_seen = false, bf16_seen = false, f16_seen = false;
        bool t_ok = true;
        for (const auto& s : fn) {
            if (std::string(s.phase) == "prompt") {
                prompt_seen = true;
                t_ok = t_ok && (s.t == 512 || s.t == 2048);
            } else if (std::string(s.phase) == "decode") {
                decode_seen = true;
                t_ok = t_ok && (s.t == 1 || s.t == 8);
            } else {
                t_ok = false;
            }
            bf16_seen = bf16_seen || std::string(s.dtype) == "bf16";
            f16_seen = f16_seen || std::string(s.dtype) == "f16";
            Row r;
            r.phase = s.phase;
            r.dtype = s.dtype;
            r.n = s.n;
            r.k = s.k;
            r.ldy = s.n;
            r.t = s.t;
            r.variant = "fp16";
            r.ms = 1;
            t_ok = t_ok && strata::prefill::gemm_autotune::row_valid(r);
        }
        check(prompt_seen && decode_seen && bf16_seen && f16_seen && t_ok,
              "the list is valid rows, prompt and decode, bf16 and f16");
        bool hc = false;
        for (const auto& s : fn) hc = hc || (s.n == 320 && s.k == 10240);
        check(hc, "Flash-Next's hyper-connection down is in the list");
    }

    std::printf("gemm_autotune_test: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}