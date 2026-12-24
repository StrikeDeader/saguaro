// runtime/artifact/src/source.cpp - artifact::open()'s sniff and files_identity(), the identity every
// adapter's identity() folds its files into (PLAN-migration P8 item 3; ref/ARCH-saguaro.md section 11).
//
// files_identity follows the shape of the engine's own pack hash (engines/qfn's expert_source.cpp's
// hash_sampled_file: size + a 64 KiB sample of the head, the middle and the tail, folded with FNV-1a) so a
// 34 GB shard costs the same as a 4 KB index.  It is NOT the engine's fingerprint and does not have to be:
// the artifact layer's identity is content-only (no file names, no paths - the same bytes under another
// path keep the identity, which is what a session key needs), while the engine's hashes bind file names and
// roles for its own caches.  The domain tag below keeps an artifact identity from colliding with any other
// FNV fold in the tree.
#include "saguaro/artifact/source.hpp"

#include "saguaro/artifact/gguf_source.hpp"
#include "saguaro/artifact/qfn_source.hpp"

#include <algorithm>
#include <fstream>
#include <system_error>
#include <vector>

namespace saguaro::artifact {
namespace {

// The standard FNV-1a 64 bit fold (the engine's fnv1a64 is the same algorithm under its own seed; this
// library is a leaf and carries its own).
uint64_t fnv1a64(const uint8_t* p, uint64_t n, uint64_t h = 1469598103934665603ull) {
    for (uint64_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

void fold_u64(uint64_t& h, uint64_t v) {
    h = fnv1a64((const uint8_t*) &v, sizeof v, h);
}

constexpr uint64_t kSample = 64u << 10;

bool sample_file(const std::string& path, uint64_t& h, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "artifact identity: cannot open " + path;
        return false;
    }
    const std::streamoff end = f.tellg();
    if (end < 0) {
        err = "artifact identity: cannot size " + path;
        return false;
    }
    const uint64_t bytes = (uint64_t) end;
    fold_u64(h, bytes);
    const uint64_t starts[3] = {0, bytes / 2, bytes > kSample ? bytes - kSample : 0};
    std::vector<uint8_t> buf((size_t) std::min<uint64_t>(kSample, bytes));
    for (uint64_t off : starts) {
        if (buf.empty()) break;
        const uint64_t at = std::min<uint64_t>(off, bytes - (uint64_t) buf.size());
        f.clear();
        f.seekg((std::streamoff) at);
        f.read((char*) buf.data(), (std::streamsize) buf.size());
        if ((size_t) f.gcount() != buf.size()) {
            err = "artifact identity: short read of " + path;
            return false;
        }
        fold_u64(h, at);
        h = fnv1a64(buf.data(), (uint64_t) buf.size(), h);
    }
    return true;
}

}  // namespace

bool files_identity(const std::vector<std::string>& paths, uint64_t& out, std::string& err) {
    uint64_t h = fnv1a64((const uint8_t*) "saguaro-artifact-identity-v1", 28);
    fold_u64(h, paths.size());
    for (size_t i = 0; i < paths.size(); ++i) {
        fold_u64(h, i);
        if (!sample_file(paths[i], h, err)) return false;
    }
    out = h == 0 ? 1 : h;
    return true;
}

std::unique_ptr<Source> open(const std::filesystem::path& path, std::string& err) {
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
        // A QFN pack folder is a directory whose index.txt the engine's loader reads; anything else that is
        // a directory (an SGPK / .strata container, a DSE1 / HYE1 folder) is not an artifact this library
        // reads yet - those adapters are P8 item 3's follow-ups.
        if (!std::filesystem::exists(path / "index.txt", ec)) {
            err = "artifact: " + path.string() + " is a directory with no index.txt, not a QFN pack folder";
            return nullptr;
        }
        return QfnSource::create(path, err);
    }
    if (ec) {
        err = "artifact: cannot stat " + path.string();
        return nullptr;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "artifact: cannot open " + path.string();
        return nullptr;
    }
    uint32_t magic = 0;
    f.read(reinterpret_cast<char*>(&magic), 4);
    if (f.gcount() != 4) {
        err = "artifact: " + path.string() + " is too short to be a GGUF";
        return nullptr;
    }
    if (magic != 0x46554747u) {
        err = "artifact: " + path.string() + " is not a GGUF (bad magic)";
        return nullptr;
    }
    return GgufSource::create(path, err);
}

}  // namespace saguaro::artifact