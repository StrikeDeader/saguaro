// include/saguaro/program/session_cap.hpp - the saved-conversation folder's size cap, one policy for every engine
// (GLM src/program/generate.cpp, DeepSeek/ERNIE src/ds4/ds4_main.cpp, MiniMax src/mm3/mm3_main.cpp, Hy4
// src/hy4/hy4_main.cpp, Inkling src/ik2/ik2_main.cu, Ling src/ling/ling_restore.hpp).
//
// QFN's policy, ported (engines/qfn/src/core/session_dir.cpp: session_dir_cap, usage_locked, make_room_locked):
//  - the cap is the set size (0: the disk alone decides) held under what the disk can give - the folder's own bytes
//    plus the disk's free space, less a floor kept free (kKeepFree, 16 GB);
//  - it counts the folder's REAL use: every regular file in it, by its allocated blocks (st_blocks) and never less
//    than its size (ZFS reports blocks late), re-read at each write - not the bytes an engine believes it wrote;
//  - room is made BEFORE a write, least recently used first, never a conversation in use; a write that would not
//    fit even with every evictable file gone evicts nothing and is refused.
// Each engine hands in only what is its own: its files per conversation, their recency, which are in use, and how
// one is dropped (its list entry and its files).
//
// Settings (the engines' own <ENGINE>_SLOT_GB knobs, read through cap_setting): a number of GiB, "auto" (the disk
// decides), 0 (no room: nothing is written).  SAGUARO_SESSION_KEEP_FREE_GB: the floor (16; 0: none).
//
// Host-only (no GPU): tests/session_cap_test.cpp, through the stat and disk seams.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <system_error>
#include <vector>

#ifndef _WIN32
#include <sys/stat.h>
#endif

namespace maya::session_cap {

constexpr uint64_t kKeepFree = 16000000000ull;   // what the disk keeps free by default (16 GB, QFN's kDirKeepFree)
constexpr uint64_t kNoDiskCap = 64ull << 30;     // "auto" with the disk's figures unknown (QFN's fallback)

/// The cap as it stands now (QFN's SessionDirCap).
struct Cap {
    uint64_t bytes = 0, fixed = 0, free = 0, total = 0, folder = 0, keep = 0;
    bool disk = false;
    std::string why(const std::string& setting) const {
        char b[400];
        const double G = 1e9;
        if (!disk)
            std::snprintf(b, sizeof b, "%.1f GB (%s; the disk's free space unknown)", (double) bytes / G,
                          fixed ? setting.c_str() : "auto");
        else
            std::snprintf(b, sizeof b, "%.1f GB = %s%.1f GB free on disk + %.1f GB in the folder - %.1f GB kept free "
                          "(%s; %.1f GB disk)%s", (double) bytes / G, fixed && bytes == fixed ? (setting + "; disk: ").c_str() : "",
                          (double) free / G, (double) folder / G, (double) keep / G,
                          keep ? "SAGUARO_SESSION_KEEP_FREE_GB" : "no floor", (double) total / G,
                          fixed && bytes < fixed ? (" (under " + setting + ")").c_str() : "");
        return b;
    }
};

/// QFN's session_dir_cap: min(fixed, folder + free - keep); fixed 0 = the disk alone.
inline Cap cap_of(uint64_t fixed, bool have_disk, uint64_t free, uint64_t total, uint64_t folder,
                  uint64_t keep = kKeepFree) {
    Cap c;
    c.fixed = fixed;
    c.disk = have_disk;
    c.free = free;
    c.total = total;
    c.folder = folder;
    if (!have_disk) {
        c.bytes = fixed ? fixed : kNoDiskCap;
        return c;
    }
    c.keep = keep;
    const uint64_t room = free + folder;
    const uint64_t disk = room > keep ? room - keep : 0;
    c.bytes = fixed ? std::min(fixed, disk) : disk;
    return c;
}

/// One conversation as the folder sees it: its bytes on disk (every file of it), its recency (higher is newer) and
/// whether it may go now.
struct Item {
    uint64_t bytes = 0, recency = 0;
    bool evictable = true;
};

/// What make_room decided: the items to drop (indices into the caller's list, least recently used first) and
/// whether `need` then fits.  `why` says what refused it.
struct Plan {
    bool fits = false;
    std::vector<size_t> drop;
    uint64_t cap = 0, used = 0, kept = 0, need = 0;
    std::string why;
};

/// QFN's make_room_locked, pure: `used` is the folder's real total (every file, ours or not), `items` the
/// conversations in it.  A need that cannot fit even with every evictable item gone drops nothing.
inline Plan plan_room(uint64_t need, uint64_t cap, uint64_t used, const std::vector<Item>& items) {
    Plan p;
    p.cap = cap;
    p.used = used;
    p.need = need;
    uint64_t kept = used;
    for (const Item& it : items)
        if (it.evictable) kept -= std::min(kept, it.bytes);
    p.kept = kept;
    const auto over = [&](uint64_t u) { return need > cap || u > cap - need; };
    p.fits = need <= cap && kept <= cap - need;
    if (!p.fits) {
        p.why = "the session folder's size cap (" + std::to_string(cap >> 20) + " MiB) would be crossed: " +
                std::to_string(need >> 20) + " MiB to write, " + std::to_string(kept >> 20) +
                " MiB in the folder that cannot go now (in use, or not conversation files)";
        return p;
    }
    std::vector<size_t> order;
    for (size_t i = 0; i < items.size(); ++i)
        if (items[i].evictable) order.push_back(i);
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return items[a].recency < items[b].recency; });
    uint64_t u = used;
    for (size_t i : order) {
        if (!over(u)) break;
        u -= std::min(u, items[i].bytes);
        p.drop.push_back(i);
    }
    return p;
}

/// The one line a caller logs when it drops `dropped` conversations for `p`: it names the limit that was hit
/// (the folder's SIZE cap - this policy has no file-count or age limit), with the cap's value and the folder's
/// present figure, so a count or age drop elsewhere is never read as a size one.
inline std::string size_limit_line(const Plan& p, size_t dropped) {
    char b[256];
    if (p.need)
        std::snprintf(b, sizeof b, "%zu least recently used conversation(s) removed: the folder's size cap "
                    "(%.1f GB at most, %.1f GB in the folder, %.1f GB to write): the %zu oldest go",
                    dropped, (double) p.cap / 1e9, (double) p.used / 1e9, (double) p.need / 1e9, dropped);
    else
        std::snprintf(b, sizeof b, "%zu least recently used conversation(s) removed: the folder's size cap "
                    "(%.1f GB at most, %.1f GB in the folder): the %zu oldest go",
                    dropped, (double) p.cap / 1e9, (double) p.used / 1e9, dropped);
    return b;
}

/// The count-limit counterpart of size_limit_line, for the places that cap the folder by number (QFN's
/// max_files, runtime/conv's keep): the limit's value, the present figure, and how many go.
inline std::string count_limit_line(size_t limit, size_t found, size_t dropped, const char* noun = "files") {
    char b[256];
    std::snprintf(b, sizeof b, "%zu removed: %zu %s at most, %zu found: the %zu oldest go", dropped, limit, noun,
                  found, dropped);
    return b;
}

/// A file's bytes on the disk: its allocated blocks, and never less than its size (int-134 card: on ZFS st_blocks
/// lags a fresh write by seconds, so a folder just written to measured far under its real use and the cap was
/// crossed; a compressing file system is then counted at its files' sizes - the cap holds, a little early).
inline uint64_t on_disk_bytes(const std::string& path) {
#ifndef _WIN32
    struct stat st {};
    if (::stat(path.c_str(), &st) == 0)
        return std::max<uint64_t>((uint64_t) st.st_blocks * 512u, (uint64_t) st.st_size);
#endif
    std::error_code ec;
    const uint64_t n = (uint64_t) std::filesystem::file_size(path, ec);
    return ec ? 0 : n;
}

/// A <ENGINE>_SLOT_GB-style knob in bytes: unset -> `def_gib`; "auto" -> 0 (the disk decides); else GiB (0 or less:
/// no room, nothing is written - kNone).
constexpr uint64_t kNone = ~0ull;
inline uint64_t cap_setting(const char* value, double def_gib) {
    if (value == nullptr || *value == '\0') return def_gib > 0 ? (uint64_t) (def_gib * 1073741824.0) : 0;
    if (std::strcmp(value, "auto") == 0) return 0;
    const double g = std::atof(value);
    return g > 0 ? (uint64_t) (g * 1073741824.0) : kNone;
}

/// SAGUARO_SESSION_KEEP_FREE_GB (GB, decimal as the log says; 0: no floor), else kKeepFree.
inline uint64_t keep_free_setting() {
    const char* v = std::getenv("SAGUARO_SESSION_KEEP_FREE_GB");
    if (v == nullptr || *v == '\0') return kKeepFree;
    const double g = std::atof(v);
    return g > 0 ? (uint64_t) (g * 1e9) : 0;
}

/// A save's size before it is written, learned from the saves an engine wrote (GLM, Hy4 write the state straight to
/// the file): a save is a fixed part (the conversation's recurrent state, the same at 28 tokens as at 31K) plus a part
/// a token (its K/V rows).  int-134 card smoke: one rate a token from the last save priced a 31K GLM conversation after
/// a 28-token one at 158 GB (it was 0.58 GB) - so the two parts are learned apart:
///  - two saves of different lengths: the line through the shortest and the longest seen (slope >= 0, fixed >= 0);
///  - one save (or all one length) and the engine's own bytes a token (`per_token`, its K/V row; 0: none): that
///    save's bytes less its rows are the fixed part;
///  - one save and no hint: that save's bytes when the next is no longer, else tokens x its rate (the old guess);
///  - none seen: per_token x tokens (0 without a hint: the trim after the write holds the cap).
struct Rate {
    uint64_t t_lo = 0, b_lo = 0, t_hi = 0, b_hi = 0;   // the shortest and the longest save seen (tokens, bytes)
    void learn(uint64_t bytes, size_t tokens) {
        if (bytes == 0 || tokens == 0) return;
        if (t_lo == 0 || tokens <= t_lo) t_lo = tokens, b_lo = bytes;
        if (t_hi == 0 || tokens >= t_hi) t_hi = tokens, b_hi = bytes;
    }
    uint64_t guess(size_t tokens, double per_token = 0.0) const {
        const double t = (double) tokens;
        if (t_hi == 0) return (uint64_t) (per_token * t);
        if (t_hi > t_lo) {
            const double slope = std::max(0.0, ((double) b_hi - (double) b_lo) / ((double) t_hi - (double) t_lo));
            const double fixed = std::max(0.0, (double) b_lo - slope * (double) t_lo);
            return (uint64_t) (fixed + std::max(slope, per_token) * t);
        }
        if (per_token > 0.0) {
            const double fixed = std::max(0.0, (double) b_hi - per_token * (double) t_hi);
            return (uint64_t) (fixed + per_token * t);
        }
        if (tokens <= t_hi) return b_hi;
        return (uint64_t) ((double) b_hi / (double) t_hi * t);
    }
};

/// One engine's folder: where, the cap set, the floor, and the seams.
class Folder {
public:
    struct Options {
        std::string dir;
        uint64_t max_bytes = 0;            // the set cap (0: the disk alone decides; kNone: no room at all)
        uint64_t keep_free = kKeepFree;
        std::string setting = "the cap";   // the knob's name, for the log
        // the disk's free and total bytes (tests); unset: the folder's file system
        std::function<bool(uint64_t& free, uint64_t& total)> disk_space;
        // one file's on-disk bytes (tests: a file system whose block report lags or compresses, ZFS); unset:
        // on_disk_bytes - max(st_blocks x 512, its size)
        std::function<uint64_t(const std::string&)> stat_bytes;
        std::function<void(const std::string&)> log;
    };
    Folder() = default;
    explicit Folder(Options o) : o_(std::move(o)) {}
    const Options& options() const { return o_; }
    bool off() const { return o_.max_bytes == kNone; }

    uint64_t bytes_of(const std::string& path) const { return o_.stat_bytes ? o_.stat_bytes(path) : on_disk_bytes(path); }
    uint64_t bytes_of(const std::vector<std::string>& paths) const {
        uint64_t n = 0;
        for (const std::string& p : paths) n += bytes_of(p);
        return n;
    }
    /// every regular file in the folder (ours or not, a .tmp being written too)
    uint64_t folder_bytes() const {
        uint64_t n = 0;
        std::error_code ec;
        for (const auto& de : std::filesystem::directory_iterator(o_.dir, ec)) {
            std::error_code fc;
            if (de.is_regular_file(fc)) n += bytes_of(de.path().string());
        }
        return n;
    }
    /// the cap now, said at the first look and when it moves by more than 1 GB
    Cap cap(uint64_t folder) {
        uint64_t free = 0, total = 0;
        bool have = false;
        if (o_.disk_space) {
            have = o_.disk_space(free, total);
        } else {
            std::error_code ec;
            const auto si = std::filesystem::space(o_.dir, ec);
            have = !ec && si.capacity != (std::uintmax_t) -1 && si.available != (std::uintmax_t) -1;
            free = (uint64_t) si.available;
            total = (uint64_t) si.capacity;
        }
        Cap c = cap_of(off() ? 0 : o_.max_bytes, have, free, total, folder, o_.keep_free);
        if (off()) c.bytes = 0;
        if (!said_ || (said_bytes_ > c.bytes ? said_bytes_ - c.bytes : c.bytes - said_bytes_) > 1000000000ull) {
            if (o_.log) o_.log("cap " + (off() ? "0 (" + o_.setting + " = 0: nothing is written)" : c.why(o_.setting)));
            said_ = true;
            said_bytes_ = c.bytes;
        }
        return c;
    }
    /// Room for `need` bytes: the plan over the folder as it is on disk now.  `files[i]` are conversation i's files,
    /// `recency[i]` its recency, `in_use[i]` true when it may not go now.  The caller drops plan.drop (drop_all).
    Plan plan(uint64_t need, const std::vector<std::vector<std::string>>& files, const std::vector<uint64_t>& recency,
              const std::vector<bool>& in_use) {
        std::vector<Item> items(files.size());
        for (size_t i = 0; i < files.size(); ++i) {
            items[i].bytes = bytes_of(files[i]);
            items[i].recency = i < recency.size() ? recency[i] : 0;
            items[i].evictable = !(i < in_use.size() && in_use[i]);
        }
        const uint64_t used = folder_bytes();
        return plan_room(need, cap(used).bytes, used, items);
    }

private:
    Options o_;
    bool said_ = false;
    uint64_t said_bytes_ = 0;
};

/// The plan's drops, highest index first (so the caller's erase-by-index stays valid).
template <class Drop>
inline size_t drop_all(const Plan& p, Drop&& drop) {
    std::vector<size_t> d = p.drop;
    std::sort(d.begin(), d.end(), [](size_t a, size_t b) { return a > b; });
    for (size_t i : d) drop(i);
    return d.size();
}

/// Temporary files an interrupted write left (`*.tmp`, or the extension given) older than `before` (the running
/// engine's start), deleted: counted toward the cap otherwise, and never cleaned.  The count deleted.
inline size_t purge_stale_tmp(const std::string& dir, std::filesystem::file_time_type before,
                              const std::string& ext = ".tmp") {
    size_t n = 0;
    std::error_code ec;
    for (const auto& de : std::filesystem::directory_iterator(dir, ec)) {
        std::error_code fc;
        if (!de.is_regular_file(fc) || de.path().extension() != ext) continue;
        const auto t = de.last_write_time(fc);
        if (!fc && t < before && std::filesystem::remove(de.path(), fc) && !fc) ++n;
    }
    return n;
}

}  // namespace maya::session_cap
