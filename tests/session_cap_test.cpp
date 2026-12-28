// @rule PERS-3
// @rule LIFE-12
// tests/session_cap_test.cpp - the saved-conversation folder's cap, one policy for every engine
// (include/saguaro/program/session_cap.hpp).  The pure rules (cap_of, plan_room, cap_setting), then one folder per
// engine's file naming run through the same cases on real files in $TMPDIR, measured through the stat seam (file
// sizes as written: on ZFS st_blocks lags the write and lz4 compresses it away) and the disk seam (a disk of a set
// size).  Run it with TMPDIR on tmpfs and on ZFS.
#include "saguaro/program/session_cap.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
namespace sc = maya::session_cap;

static int fails = 0, checks = 0;
#define CHECK(c, ...)                                                   \
    do {                                                                \
        ++checks;                                                       \
        if (!(c)) {                                                     \
            ++fails;                                                    \
            std::fprintf(stderr, "FAIL line %d: %s - ", __LINE__, #c); \
            std::fprintf(stderr, __VA_ARGS__);                          \
            std::fprintf(stderr, "\n");                                 \
        }                                                               \
    } while (0)

constexpr uint64_t G = 1000000000ull, MiB = 1ull << 20;

static void write_file(const fs::path& p, uint64_t n) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    std::vector<char> b(1 << 16, 'x');
    for (uint64_t w = 0; w < n; w += b.size()) f.write(b.data(), (std::streamsize) std::min<uint64_t>(b.size(), n - w));
}

// one engine's naming: the files a conversation k has
struct Naming {
    const char* engine;
    std::vector<std::string> (*files)(int k);
};
static std::vector<std::string> glm_files(int k) {   // GLM / DS4: slot-<stamp>-<seq>.bin + .meta
    return {"slot-1-" + std::to_string(k) + ".bin", "slot-1-" + std::to_string(k) + ".meta"};
}
static std::vector<std::string> conv_files(int k) {  // MM3 / Hy4: conv-<hash>.bin + .meta
    return {"conv-" + std::to_string(k) + ".bin", "conv-" + std::to_string(k) + ".meta"};
}
static std::vector<std::string> ik2_files(int k) { return {"conv-" + std::to_string(k) + ".ik2c"}; }
static std::vector<std::string> ling_files(int k) { return {"rp-" + std::to_string(k) + ".lingrp"}; }

static void pure_rules() {
    // cap_of: QFN's session_dir_cap figures
    const sc::Cap a = sc::cap_of(64 * G, true, 500 * G, 1000 * G, 10 * G);
    CHECK(a.bytes == 64 * G, "set cap under a roomy disk: %llu", (unsigned long long) a.bytes);
    const sc::Cap b = sc::cap_of(64 * G, true, 40 * G, 1000 * G, 4 * G);
    CHECK(b.bytes == 4 * G + 40 * G - 16 * G, "floor: %llu", (unsigned long long) b.bytes);
    CHECK(b.why("SAGUARO_GLM_SLOT_GB").find("under SAGUARO_GLM_SLOT_GB") != std::string::npos, "why: %s",
          b.why("X").c_str());
    const sc::Cap c = sc::cap_of(0, true, 100 * G, 1000 * G, 20 * G);
    CHECK(c.bytes == 104 * G, "auto: the disk decides: %llu", (unsigned long long) c.bytes);
    const sc::Cap d = sc::cap_of(0, true, 5 * G, 1000 * G, 2 * G);
    CHECK(d.bytes == 0, "a disk under the floor keeps nothing");
    const sc::Cap e = sc::cap_of(0, true, 5 * G, 1000 * G, 2 * G, 0);
    CHECK(e.bytes == 7 * G, "no floor");
    CHECK(sc::cap_of(0, false, 0, 0, 0).bytes == sc::kNoDiskCap, "disk unknown, auto");
    CHECK(sc::cap_of(8 * G, false, 0, 0, 0).bytes == 8 * G, "disk unknown, set");

    // plan_room: LRU first, never an item in use, refuse without evicting when it cannot fit
    std::vector<sc::Item> it = {{3 * G, 5, true}, {3 * G, 1, true}, {3 * G, 9, false}, {3 * G, 3, true}};
    sc::Plan p = sc::plan_room(4 * G, 12 * G, 12 * G, it);
    CHECK(p.fits && p.drop.size() == 2 && p.drop[0] == 1 && p.drop[1] == 3, "LRU twice: %zu", p.drop.size());
    p = sc::plan_room(0, 12 * G, 12 * G, it);
    CHECK(p.fits && p.drop.empty(), "at the cap, nothing to write: nothing goes");
    p = sc::plan_room(10 * G, 12 * G, 12 * G, it);
    CHECK(!p.fits && p.drop.empty() && !p.why.empty(), "in-use item + need over the cap: refused, nothing evicted");
    p = sc::plan_room(13 * G, 12 * G, 0, {});
    CHECK(!p.fits, "bigger than the cap");
    p = sc::plan_room(2 * G, 12 * G, 13 * G, {{1 * G, 1, true}});   // 12 GB of foreign files
    CHECK(!p.fits && p.drop.empty(), "foreign files count and are kept");
    p = sc::plan_room(1 * G, 0, 0, {});
    CHECK(!p.fits, "cap 0: nothing written");

    // the wording: a size drop names the size cap, its value and the present figure - never "the folder's cap",
    // which read as the file-count limit when the 64-file one was hit
    sc::Plan sp;
    sp.cap = 68700000000ull, sp.used = 71200000000ull, sp.need = 500000000ull;
    const std::string sline = sc::size_limit_line(sp, 7);
    CHECK(sline.find("size cap") != std::string::npos && sline.find("68.7 GB at most") != std::string::npos &&
          sline.find("71.2 GB in the folder") != std::string::npos && sline.find("the 7 oldest go") != std::string::npos,
          "size_limit_line: %s", sline.c_str());
    sp.need = 0;
    CHECK(sc::size_limit_line(sp, 2).find("GB to write") == std::string::npos, "size_limit_line, no write: %s",
          sc::size_limit_line(sp, 2).c_str());
    const std::string cline = sc::count_limit_line(64, 71, 7);
    CHECK(cline.find("64 files at most") != std::string::npos && cline.find("71 found") != std::string::npos &&
          cline.find("the 7 oldest go") != std::string::npos, "count_limit_line: %s", cline.c_str());

    // cap_setting
    CHECK(sc::cap_setting(nullptr, 16) == 16ull << 30, "default");
    CHECK(sc::cap_setting("auto", 16) == 0, "auto");
    CHECK(sc::cap_setting("2.5", 16) == (uint64_t) (2.5 * 1073741824.0), "number");
    CHECK(sc::cap_setting("0", 16) == sc::kNone, "0: nothing written");
}

static void folder_cases(const fs::path& root, const Naming& nm) {
    const fs::path dir = root / nm.engine;
    fs::create_directories(dir);
    uint64_t disk_free = 0;   // the disk's free bytes: the seam's
    std::vector<std::string> said;
    sc::Folder::Options o;
    o.dir = dir.string();
    o.max_bytes = 10 * MiB;
    o.keep_free = 2 * MiB;
    o.setting = std::string(nm.engine) + "_SLOT_GB";
    o.disk_space = [&](uint64_t& f, uint64_t& t) { f = disk_free, t = 1000 * MiB; return true; };
    o.stat_bytes = [](const std::string& p) {
        std::error_code ec;
        const uint64_t n = (uint64_t) fs::file_size(p, ec);
        return ec ? 0 : n;
    };
    o.log = [&](const std::string& m) { said.push_back(m); };
    sc::Folder f(o);

    // a list the engine keeps: conversation k's files, its recency, in use
    struct Conv { int k; uint64_t used; bool busy; };
    std::vector<Conv> convs;
    auto add = [&](int k, uint64_t bytes, uint64_t used) {
        const auto names = nm.files(k);
        write_file(dir / names[0], bytes);
        for (size_t i = 1; i < names.size(); ++i) write_file(dir / names[i], 1000);   // (a .meta: small, counted)
        convs.push_back({k, used, false});
    };
    auto plan = [&](uint64_t need) {
        std::vector<std::vector<std::string>> files;
        std::vector<uint64_t> rec;
        std::vector<bool> busy;
        for (const Conv& c : convs) {
            std::vector<std::string> fl;
            for (const auto& n : nm.files(c.k)) fl.push_back((dir / n).string());
            files.push_back(fl);
            rec.push_back(c.used);
            busy.push_back(c.busy);
        }
        return f.plan(need, files, rec, busy);
    };
    auto drop = [&](size_t i) {
        for (const auto& n : nm.files(convs[i].k)) fs::remove(dir / n);
        convs.erase(convs.begin() + (long) i);
    };

    disk_free = 500 * MiB;
    add(1, 3 * MiB, 10);
    add(2, 3 * MiB, 30);
    add(3, 3 * MiB, 20);
    // 9 MiB + 3 metas in a 10 MiB cap: a 3 MiB write makes room first, the least recently used (1) goes
    sc::Plan p = plan(3 * MiB);
    CHECK(p.fits && p.drop.size() == 1 && convs[p.drop[0]].k == 1, "%s: room before the write", nm.engine);
    sc::drop_all(p, drop);
    CHECK(!fs::exists(dir / nm.files(1)[0]), "%s: its files gone", nm.engine);
    add(4, 3 * MiB, 40);
    CHECK(f.folder_bytes() <= 10 * MiB, "%s: under the cap after the write", nm.engine);
    CHECK(!said.empty() && said[0].find("cap 0.0 GB") == 0, "%s: the cap said: %s", nm.engine,
          said.empty() ? "" : said[0].c_str());

    // a stray file of someone else counts (real use) and is never dropped
    write_file(dir / "other.dat", 2 * MiB);
    p = plan(3 * MiB);
    CHECK(p.fits && p.drop.size() == 2, "%s: foreign bytes count: %zu dropped", nm.engine, p.drop.size());
    // the conversation in use stays even as the least recently used
    for (Conv& c : convs) c.busy = c.k == 3;   // (3 is the oldest left)
    p = plan(3 * MiB);
    bool took_busy = false;
    for (size_t i : p.drop) took_busy |= convs[i].busy;
    CHECK(p.fits && !took_busy, "%s: never the one in use", nm.engine);
    // a write that cannot fit even with every evictable one gone: refused, nothing dropped
    p = plan(9 * MiB);
    CHECK(!p.fits && p.drop.empty(), "%s: refused, nothing evicted", nm.engine);
    for (Conv& c : convs) c.busy = false;

    // the floor: the disk fills up, the cap follows it down (folder + free - keep)
    fs::remove(dir / "other.dat");
    disk_free = 1 * MiB;
    const uint64_t folder = f.folder_bytes();
    p = plan(0);
    CHECK(p.cap == folder + 1 * MiB - 2 * MiB, "%s: floor cap %llu", nm.engine, (unsigned long long) p.cap);
    CHECK(p.fits && p.drop.size() == 1, "%s: the floor evicts the least recently used: %zu", nm.engine, p.drop.size());
    disk_free = 0;
    p = plan(folder);   // nothing free: a write as big as the folder cannot fit under the floor
    CHECK(!p.fits && p.drop.empty(), "%s: a full disk refuses", nm.engine);

    // cap 0 (the knob at 0): nothing fits
    sc::Folder::Options o0 = o;
    o0.max_bytes = sc::kNone;
    sc::Folder f0(o0);
    CHECK(f0.off(), "off");
    disk_free = 500 * MiB;
    {
        std::vector<std::vector<std::string>> none;
        CHECK(!f0.plan(1, none, {}, {}).fits, "%s: 0 = nothing written", nm.engine);
    }

    // a .tmp older than the engine's start goes; one written since stays (a write in flight)
    write_file(dir / "old.bin.tmp", MiB);
    const auto start = fs::file_time_type::clock::now() + std::chrono::seconds(1);
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    write_file(dir / "new.bin.tmp", MiB);
    // (the old one's mtime is before `start`, the new one's after)
    const size_t gone = sc::purge_stale_tmp(dir.string(), start);
    CHECK(gone == 1 && !fs::exists(dir / "old.bin.tmp") && fs::exists(dir / "new.bin.tmp"), "%s: stale .tmp: %zu",
          nm.engine, gone);
    fs::remove_all(dir);
}

// the real measure (no seam): st_blocks of a written file is at least its size on a file system that does not
// compress, and the folder's sum moves with the files - checked loosely so it holds on ZFS too (blocks arrive late)
static void real_stat(const fs::path& root) {
    const fs::path dir = root / "real";
    fs::create_directories(dir);
    std::mt19937_64 r(7);
    {
        std::ofstream f(dir / "a.bin", std::ios::binary);
        for (int i = 0; i < (1 << 18); ++i) {
            const uint64_t v = r();
            f.write((const char*) &v, 8);
        }
    }
    sc::Folder::Options o;
    o.dir = dir.string();
    sc::Folder f(o);
    // (int-134 card: never under the file's size - ZFS's late blocks once made a just-written folder look empty)
    CHECK(f.folder_bytes() >= (uint64_t) (1 << 21), "real disk: the folder counts its file's size at least");
    sc::Plan p = f.plan(0, {{(dir / "a.bin").string()}}, {1}, {false});
    CHECK(p.fits && p.cap > 0, "real disk: a cap");
    fs::remove_all(dir);
}

// int-134 card smoke: a 28-token GLM slot of 0.15 GB (its fixed state), then a 31,016-token one - priced at 158 GB by
// one rate a token; the real file was 0.58 GB.  The fixed part and the rows are learned apart now.
static void rate_rules() {
    sc::Rate r;
    CHECK(r.guess(1000) == 0, "nothing seen, no hint: 0");
    CHECK(r.guess(1000, 14000.0) == 14000000ull, "nothing seen: the rows at the hint");
    r.learn(150000000ull, 28);   // (0.15 GB at 28 tokens: the state)
    const uint64_t g1 = r.guess(31016, 14000.0);
    CHECK(g1 > 400000000ull && g1 < 800000000ull, "one tiny save + the K/V hint: the 31K one near 0.58 GB, got %llu",
          (unsigned long long) g1);
    CHECK(r.guess(20) == 150000000ull, "one save, no hint, a shorter one: that save's bytes");
    r.learn(580000000ull, 31016);   // (the real 31K file)
    const uint64_t g2 = r.guess(60000);
    CHECK(g2 > 900000000ull && g2 < 1100000000ull, "the line through both: 60K about 0.99 GB, got %llu",
          (unsigned long long) g2);
    CHECK(r.guess(28) >= 149000000ull && r.guess(28) <= 151000000ull, "the short one stays its size");
    sc::Rate d;   // a long save first, then a short one: the same line
    d.learn(580000000ull, 31016);
    d.learn(150000000ull, 28);
    CHECK(d.guess(60000) == g2, "the order of the saves does not matter");
}

int main() {
    pure_rules();
    rate_rules();
    const char* t = std::getenv("TMPDIR");
    const fs::path root = fs::path(t && *t ? t : "/tmp") /
                          ("session_cap_test-" + std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    const Naming names[] = {{"GLM", glm_files}, {"DS4", glm_files}, {"MM3", conv_files}, {"HY4", conv_files},
                            {"IK2", ik2_files}, {"LING", ling_files}};
    for (const Naming& nm : names) folder_cases(root, nm);
    real_stat(root);
    fs::remove_all(root);
    std::printf("session_cap_test: %d/%d checks passed (%s)\n", checks - fails, checks, root.parent_path().c_str());
    return fails ? 1 : 0;
}
