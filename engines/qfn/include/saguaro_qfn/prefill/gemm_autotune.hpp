// include/saguaro_qfn/prefill/gemm_autotune.hpp - SAGUARO_GEMM_AUTOTUNE: the first-start GEMM autotune's table.
//
// QEngine's discipline (k5 survey idea 4: scratch/qengine/src/kernels/gemm.cu:4131-4142 and comm_cache.h): the
// winners are measured on the user's own card at first start and written ONCE - a later start tunes only the keys
// the file lacks - so the table is stable across restarts on a machine, and the whole file is keyed to a
// fingerprint (GPU, driver, GEMM library build): a different card, driver or library re-measures instead of
// reading a table that was not measured for it.  The file sits beside the expert profile (the home
// prefill-pipe.txt already uses).
//
// The file is text, like the engine's other tables:
//
//   # comment lines are skipped
//   STRATA_GEMM_AUTOTUNE_V1 <gpu> <driver> <build>
//   <phase> <dtype> <n> <k> <ldy> <t> <variant> <ms>
//
// phase is provenance only (which bucket family the row was measured under, "prompt" or "decode"); the KEY is
// (dtype, n, k, ldy, t) - the same GEMM at the same shape is the same GEMM whatever called it.  variant is the
// backend's own token ("fp16", "fp32", "fp16tc", "cublas", "default", "lt<id>" for a hipBLASLt solution); ms is
// the measured mean.  Lookup is the shipped hipBLASLt table's rule (hipblaslt_tuning.hpp's closest): the shape
// must match exactly, the token bucket is the nearest one measured.
//
// Pure (no GPU): the format, the fingerprint gate, the merge and lookup rules are unit tested on synthetic
// tables (tests/prefill/gemm_autotune_test.cpp).  The sweep that fills the table is src/prefill/gemm.cu.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace strata::prefill::gemm_autotune {

/// What the table was measured on: the card (name + architecture), the driver, and the build (the engine version
/// plus the GEMM library its winners belong to).  Each field is one whitespace-free token.
struct Fingerprint {
    std::string gpu, driver, build;
    bool valid() const { return !gpu.empty() && !driver.empty() && !build.empty(); }
};

/// One measured winner.  The key is (dtype, n, k, ldy, t); phase says which bucket family the row was measured
/// under and variant is the backend's token for the winning GEMM.
struct Row {
    std::string phase;   ///< "prompt" | "decode"
    std::string dtype;   ///< "bf16" | "f16"
    int64_t n = 0;
    int64_t k = 0;
    int64_t ldy = 0;
    int64_t t = 0;       ///< the token bucket measured at
    std::string variant;
    double ms = 0;
};

inline bool is_token(const std::string& s) {
    if (s.empty()) return false;
    for (const char c : s)
        if ((unsigned) c <= 0x20) return false;
    return true;
}

inline bool row_valid(const Row& r) {
    return (r.phase == "prompt" || r.phase == "decode") && (r.dtype == "bf16" || r.dtype == "f16") && r.n > 0 &&
           r.k > 0 && r.ldy >= r.n && r.t > 0 && is_token(r.variant) && std::isfinite(r.ms) && r.ms >= 0;
}

inline bool key_eq(const Row& a, const Row& b) {
    return a.dtype == b.dtype && a.n == b.n && a.k == b.k && a.ldy == b.ldy && a.t == b.t;
}

/// The table: load (fingerprint-gated), save (atomic), merge (first write wins), lookup (exact shape, nearest
/// bucket).  Not thread-safe; the engine's use is one process at start-up (two concurrent first starts each
// write the whole file through a temp name, so the file is never half-written and the last writer wins).
class Table {
public:
    static constexpr const char* kMagic = "STRATA_GEMM_AUTOTUNE_V1";

    /// true when the file loaded and its fingerprint equals `fp`; on any mismatch or malformed line, false and
    /// `err` says why (the caller then re-measures: a table for another card / driver / build is not this
    /// machine's answer).
    bool load(const std::string& path, const Fingerprint& fp, std::string& err) {
        rows_.clear();   // a failed load leaves no half-table behind
        std::ifstream input(path);
        if (!input) {
            err = "cannot open " + path;
            return false;
        }
        bool saw_header = false;
        std::string line;
        size_t line_number = 0;
        while (std::getline(input, line)) {
            ++line_number;
            const auto first = line.find_first_not_of(" \t\r\n");
            if (first == std::string::npos || line[first] == '#') continue;
            std::istringstream row(line.substr(first));
            if (!saw_header) {
                std::string magic, gpu, driver, build, extra;
                if (!(row >> magic >> gpu >> driver >> build) || (row >> extra) || magic != kMagic ||
                    !is_token(gpu) || !is_token(driver) || !is_token(build)) {
                    err = "invalid header at line " + std::to_string(line_number);
                    return false;
                }
                if (gpu != fp.gpu || driver != fp.driver || build != fp.build) {
                    std::ostringstream o;
                    o << path << " was measured on " << gpu << " / driver " << driver << " / build " << build
                      << "; this PC is " << fp.gpu << " / driver " << fp.driver << " / build " << fp.build;
                    err = o.str();
                    return false;
                }
                saw_header = true;
                continue;
            }
            Row r;
            std::string phase, dtype, variant, extra2;
            long long n = 0, k = 0, ldy = 0, t = 0;
            double ms = 0;
            if (!(row >> phase >> dtype >> n >> k >> ldy >> t >> variant >> ms) || (row >> extra2)) {
                err = "invalid row at line " + std::to_string(line_number);
                return false;
            }
            r.phase = phase;
            r.dtype = dtype;
            r.n = n;
            r.k = k;
            r.ldy = ldy;
            r.t = t;
            r.variant = variant;
            r.ms = ms;
            if (!row_valid(r)) {
                err = "invalid row at line " + std::to_string(line_number);
                return false;
            }
            for (const Row& existing : rows_)
                if (key_eq(existing, r)) {
                    err = "duplicate key at line " + std::to_string(line_number);
                    return false;
                }
            rows_.push_back(r);
        }
        if (!saw_header) {
            err = "the table has no header";
            return false;
        }
        fp_ = fp;
        return true;
    }

    /// The whole file through a temp name and a rename: a reader never sees half a table.  false + `err` when
    /// the file could not be written (the run keeps its winners in memory).
    bool save(const std::string& path, const Fingerprint& fp, std::string& err) const {
        if (!fp.valid()) {
            err = "the fingerprint is incomplete";
            return false;
        }
        const std::string tmp = path + ".tmp";
        {   // a fresh install has no var/<model> folder yet
            std::error_code ec;
            const auto parent = std::filesystem::path(path).parent_path();
            if (!parent.empty()) std::filesystem::create_directories(parent, ec);
        }
        std::FILE* f = std::fopen(tmp.c_str(), "w");
        if (f == nullptr) {
            err = "cannot write " + tmp;
            return false;
        }
        std::fputs("# SAGUARO_GEMM_AUTOTUNE: this card's measured GEMM winners, written once at first start and\n"
                   "# reused at later starts; only keys the file lacks are re-measured.  Key: (dtype n k ldy t);\n"
                   "# phase is provenance, variant the backend's token, ms the measured mean.\n",
                   f);
        std::fprintf(f, "%s %s %s %s\n", kMagic, fp.gpu.c_str(), fp.driver.c_str(), fp.build.c_str());
        for (const Row& r : rows_)
            std::fprintf(f, "%s %s %lld %lld %lld %lld %s %.9g\n", r.phase.c_str(), r.dtype.c_str(),
                         (long long) r.n, (long long) r.k, (long long) r.ldy, (long long) r.t, r.variant.c_str(),
                         r.ms);
        const bool ok = std::fclose(f) == 0;
        if (!ok) {
            err = "writing " + tmp + " failed";
            std::remove(tmp.c_str());
            return false;
        }
        if (std::rename(tmp.c_str(), path.c_str()) != 0) {
            err = "renaming " + tmp + " to " + path + " failed";
            std::remove(tmp.c_str());
            return false;
        }
        return true;
    }

    /// QEngine's rule: the first process to tune a key writes it and a later start never re-tunes it.  false
    /// when the key is already in the table (the saved winner stands).
    bool add_if_absent(const Row& r) {
        if (!row_valid(r)) return false;
        for (const Row& existing : rows_)
            if (key_eq(existing, r)) return false;
        rows_.push_back(r);
        return true;
    }

    /// The winner for a call's shape: (dtype, n, k, ldy) must match a row exactly, then the nearest measured
    /// token bucket (a tie takes the smaller bucket - the same rule as the shipped hipBLASLt table).  nullptr
    /// when no row carries the shape at all (the caller runs its default).
    const Row* winner(const std::string& dtype, int64_t n, int64_t k, int64_t ldy, int64_t t) const {
        const Row* best = nullptr;
        int64_t best_distance = 0;
        for (const Row& r : rows_) {
            if (r.dtype != dtype || r.n != n || r.k != k || r.ldy != ldy) continue;
            const int64_t distance = r.t >= t ? r.t - t : t - r.t;
            if (best == nullptr || distance < best_distance ||
                (distance == best_distance && r.t < best->t)) {
                best = &r;
                best_distance = distance;
            }
        }
        return best;
    }

    bool has(const std::string& dtype, int64_t n, int64_t k, int64_t ldy, int64_t t) const {
        for (const Row& r : rows_)
            if (r.dtype == dtype && r.n == n && r.k == k && r.ldy == ldy && r.t == t) return true;
        return false;
    }

    size_t size() const { return rows_.size(); }
    const std::vector<Row>& rows() const { return rows_; }
    const Fingerprint& fingerprint() const { return fp_; }

private:
    std::vector<Row> rows_;
    Fingerprint fp_;
};

/// A row's variant token as a hipBLASLt solution id: "lt1176" -> 1176.  false for every other token (the
/// backend's own routes and the plain default), and for an id that is not positive.
inline bool parse_lt_variant(const std::string& tok, int64_t& solution) {
    if (tok.size() < 3 || tok.compare(0, 2, "lt") != 0) return false;
    int64_t v = 0;
    for (size_t i = 2; i < tok.size(); ++i) {
        if (tok[i] < '0' || tok[i] > '9') return false;
        v = v * 10 + (tok[i] - '0');
        if (v > (int64_t) 1 << 40) return false;
    }
    if (v <= 0) return false;
    solution = v;
    return true;
}

/// The table's home beside the expert profile: that file's folder plus `name`.  "" when the profile path is
/// empty or names no folder (the caller then has no persistent home and says so).
inline std::string beside_profile(const std::string& profile_path, const std::string& name) {
    if (profile_path.empty()) return std::string();
    const size_t slash = profile_path.find_last_of("/\\");
    if (slash == std::string::npos) return std::string();
    return profile_path.substr(0, slash + 1) + name;
}

/// The table's home in the config's var dir - the one its sessions use.  --session-dir names the folder the run
/// writes its session files to, and the setup keeps them in <var>/sessions, so the var dir - where the table
/// belongs, beside expert-profile.bin and clear of the session folder's size cap and max-age eviction - is
/// session_dir's parent (bl38fix step 2: a test config reusing a production expert profile used to write the
/// table into the production var dir).  A run with no --session-dir has no var dir of its own and keeps the
/// expert profile's folder, exactly as beside_profile did.  "" when neither names a folder: no persistent home,
/// and the caller leaves the switch off as it did with no profile.
inline std::string table_home(const std::string& session_dir, const std::string& profile_path,
                              const std::string& name) {
    std::string home;
    if (!session_dir.empty()) {
        const std::filesystem::path parent = std::filesystem::path(session_dir).parent_path();
        if (!parent.empty()) home = parent.string();
    }
    if (home.empty() && !profile_path.empty()) {
        const std::filesystem::path parent = std::filesystem::path(profile_path).parent_path();
        if (!parent.empty()) home = parent.string();
    }
    if (home.empty()) return std::string();
    return (std::filesystem::path(home) / name).string();
}

/// One shape the first-start sweep measures: `phase` says which bucket family `t` belongs to (provenance), the
/// key is (dtype, n, k, ldy = n, t).  The engine's dense projections - the prompt path's chunk GEMMs and the
/// decode path's few-token ones - for both model shapes (the widths dense_f32_min_t and the prompt path's own
/// shape lists carry), at the prompt's chunk sizes and the decode's batch-window sizes.
struct SweepShape {
    const char* phase;
    const char* dtype;
    int64_t n, k, t;
};

inline std::vector<SweepShape> sweep_shapes(bool qwen4) {
    // (N, K): Flash-Next's qkv / query / gate projections, its two output projections and the hyper-connection
    // down (N = kLR, K = kHCD); Qwen4's like shapes (dense_f32_min_t's lists, plus the HC down).
    static const int64_t flash_next[][2] = {{10240, 2560}, {12288, 2560}, {6144, 2560},
                                            {2560, 6144}, {2560, 4096}, {320, 10240}};
    static const int64_t qwen4_shapes[][2] = {{8192, 2048}, {4096, 2048}, {2048, 4096}, {256, 8192}};
    static const int64_t prompt_t[] = {512, 2048};    // the prompt path's chunk sizes
    static const int64_t decode_t[] = {1, 8};         // the decode path's window sizes (--batch 8's top)
    std::vector<SweepShape> out;
    const int64_t (*shapes)[2] = qwen4 ? qwen4_shapes : flash_next;
    const size_t count = qwen4 ? std::size(qwen4_shapes) : std::size(flash_next);
    for (size_t s = 0; s < count; ++s) {
        for (const char* dtype : {"bf16", "f16"}) {
            for (size_t i = 0; i < 2; ++i)
                out.push_back(SweepShape{"prompt", dtype, shapes[s][0], shapes[s][1], prompt_t[i]});
            for (size_t i = 0; i < 2; ++i)
                out.push_back(SweepShape{"decode", dtype, shapes[s][0], shapes[s][1], decode_t[i]});
        }
    }
    return out;
}

}  // namespace strata::prefill::gemm_autotune