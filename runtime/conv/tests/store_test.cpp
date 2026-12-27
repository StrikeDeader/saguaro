// runtime/conv/tests/store_test.cpp - Store::settle's three limits (runtime/conv/src/store.cpp): the
// resident (device) count, the keep count / keep_bytes, and the saved-files count (four times keep).
// Each names the limit it hit, with its value and the present figure; what goes and when is unchanged.
// CPU only: a malloc-backed PartMemory and a fixed part, no GPU, no engine.
#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace saguaro;

static int fails = 0;
#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            ++fails;                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #c);  \
            std::fprintf(stderr, __VA_ARGS__);                                 \
            std::fprintf(stderr, "\n");                                        \
        }                                                                      \
    } while (0)

namespace {

struct FakeMemory : mem::PartMemory {
    void* alloc(int /*dev*/, size_t bytes) override { return std::calloc(bytes ? bytes : 1, 1); }
    void release(void* p, int /*dev*/) override { std::free(p); }
    bool copy(void* dst, int /*dst_dev*/, const void* src, int /*src_dev*/, size_t bytes) override {
        std::memcpy(dst, src, bytes);
        return true;
    }
    bool device_backed() const override { return false; }
    void mem_info(int /*dev*/, size_t* free_bytes, size_t* total_bytes) override { *free_bytes = 0; *total_bytes = 0; }
    const char* name() const override { return "fake"; }
};

model::ModelSpec spec() {
    model::ModelSpec s;
    s.info.family = "test";
    s.info.name = "store_test";
    model::StatePart p;
    p.name = "fixed";
    p.tiers = model::Tier::vram;
    p.fixed_bytes = 64;
    s.state.push_back(p);
    return s;
}

conv::StoreConfig cfg(const fs::path& dir, int resident, int keep) {
    conv::StoreConfig c;
    c.initial_cells = 16;
    c.max_cells = 64;
    c.resident = resident;
    c.keep = keep;
    c.identity = "store_test";
    if (!dir.empty()) c.dir = dir.string();
    return c;
}

std::vector<conv::Record*> make_records(conv::Store& st, int n) {
    std::vector<conv::Record*> out;
    for (int i = 0; i < n; ++i) {
        std::string err;
        conv::Record* r = st.create(i + 1, err);
        CHECK(r != nullptr, "create");
        if (!r) break;
        r->fed = {i + 1, 100 + i};   // (a distinct history: save() names the file by it)
        out.push_back(r);
    }
    return out;
}

std::string read_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// Run `f` with stderr redirected to a file under `dir`, then hand back what was said.
template <class F>
std::string capture_stderr(const fs::path& dir, F f) {
#ifndef _WIN32
    const fs::path log = dir / "stderr.log";
    const int saved = ::dup(STDERR_FILENO);
    std::FILE* cap = std::fopen(log.string().c_str(), "w");
    if (saved < 0 || !cap) return "";
    ::dup2(::fileno(cap), STDERR_FILENO);
    f();
    std::fflush(stderr);
    ::dup2(saved, STDERR_FILENO);
    ::close(saved);
    std::fclose(cap);
    return read_file(log);
#else
    f();
    return "";
#endif
}

// The files are written beside the chats: a pass, its files, and the pass that sees them.
void settled(conv::Store& st) {
    st.settle();
    st.wait_io();
    st.settle();
}

bool has(const std::string& s, const char* w) { return s.find(w) != std::string::npos; }

// The recent split's stamped turn-ends: a fixed "now" (StoreConfig::clock), ages in seconds from it, and the
// compiled recent_s (120 s) named, so the exact bar is testable without a real clock moving.
using Clock = std::chrono::steady_clock;
const Clock::time_point kNow = Clock::time_point{} + std::chrono::seconds(10000);

conv::StoreConfig recent_cfg(const fs::path& dir, int resident, int keep, bool on) {
    conv::StoreConfig c = cfg(dir, resident, keep);
    c.recent_split = on;
    c.recent_s = saguaro::config::kRecentS;
    c.clock = [] { return kNow; };
    return c;
}

void stamp_age(conv::Record* r, int64_t age_s) { r->idle_at = kNow - std::chrono::seconds(age_s); }

}  // namespace

int main() {
    const fs::path root = fs::temp_directory_path() /
                          ("store_test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::remove_all(root);
    fs::create_directories(root);
    FakeMemory mem;
    auto s = spec();

    // resident + keep: 3 device records, resident 1, keep 2 - the oldest parks, the next saves to the file
    {
        const fs::path d = root / "resident_keep";
        fs::create_directories(d);
        conv::Store st(s, mem, cfg(d, 1, 2));
        make_records(st, 3);
        const std::string said = capture_stderr(d, [&] { settled(st); });
        int device = 0, host = 0, file = 0;
        for (conv::Record* r : st.records())
            if (r->tier == conv::Tier::device) ++device;
            else if (r->tier == conv::Tier::host) ++host;
            else ++file;
        CHECK(device == 1 && host == 1 && file == 1, "resident/keep tiers: %d/%d/%d", device, host, file);
        CHECK(has(said, "3 conversations on the card, 1 at most"), "resident line: %s", said.c_str());
        CHECK(has(said, "3 conversations in memory, 2 at most"), "keep line: %s", said.c_str());
    }

    // keep_bytes: parked (host) bytes past the byte limit - the byte limit, not the count, is named
    {
        const fs::path d = root / "keep_bytes";
        fs::create_directories(d);
        conv::StoreConfig c = cfg(d, 10, 10);
        c.keep_bytes = 1;
        conv::Store st(s, mem, c);
        auto rs = make_records(st, 2);
        for (conv::Record* r : rs) {
            std::string err;
            CHECK(st.park(*r, err), "park: %s", err.c_str());
        }
        const std::string said = capture_stderr(d, [&] { settled(st); });
        int file = 0;
        for (conv::Record* r : st.records())
            if (r->tier == conv::Tier::file) ++file;
        CHECK(st.records().size() == 2 && file == 2, "keep_bytes saves both to the file: %zu records, %d files",
              st.records().size(), file);
        CHECK(has(said, "GB of conversations in RAM") && !has(said, "conversations in memory"), "keep_bytes line: %s", said.c_str());
    }

    // files: six saved, keep 1 - held settles to one device record, five files stand past four times keep
    {
        const fs::path d = root / "files";
        fs::create_directories(d);
        conv::Store st(s, mem, cfg(d, 10, 1));
        make_records(st, 6);
        const std::string said = capture_stderr(d, [&] { settled(st); });
        CHECK(st.records().size() == 5, "file limit drops one file: %zu", st.records().size());
        CHECK(has(said, "5 saved conversations, 4 at most"), "file line: %s", said.c_str());
    }

    // every conversation busy: nothing goes, and nothing is said
    {
        const fs::path d = root / "busy";
        fs::create_directories(d);
        conv::Store st(s, mem, cfg(d, 1, 1));
        for (conv::Record* r : make_records(st, 3)) r->busy = true;
        CHECK(!has(capture_stderr(d, [&] { st.settle(); }), "at most"), "a busy conversation does not go");
    }

    // the recent split off by default, and at the compiled recent_s
    {
        conv::StoreConfig c;
        CHECK(!c.recent_split && c.recent_s == saguaro::config::kRecentS,
              "recent split off, recent_s = kRecentS: %d, %.1f", (int) c.recent_split, c.recent_s);
    }

    // split on: an old chat parks before a recent one that is least recently used, and inside the old
    // group the stamp order decides (age 300 stays while age 200, used before it, goes)
    {
        const fs::path d = root / "recent_order";
        fs::create_directories(d);
        conv::Store st(s, mem, recent_cfg(d, 2, 10, true));
        auto rs = make_records(st, 3);
        stamp_age(rs[0], 10);    // recent, stamp LRU
        stamp_age(rs[1], 200);   // old
        stamp_age(rs[2], 300);   // old, longest idle, newest stamp
        st.settle();
        CHECK(rs[0]->tier == conv::Tier::device && rs[1]->tier == conv::Tier::host && rs[2]->tier == conv::Tier::device,
              "old before recent, stamp inside the group: %d %d %d", (int) rs[0]->tier, (int) rs[1]->tier,
              (int) rs[2]->tier);
    }

    // all old: the stamp order alone (age 400, longest idle, stays while age 200, used before it, goes)
    {
        const fs::path d = root / "recent_all_old";
        fs::create_directories(d);
        conv::Store st(s, mem, recent_cfg(d, 2, 10, true));
        auto rs = make_records(st, 3);
        stamp_age(rs[0], 200);
        stamp_age(rs[1], 300);
        stamp_age(rs[2], 400);
        st.settle();
        CHECK(rs[0]->tier == conv::Tier::host && rs[1]->tier == conv::Tier::device && rs[2]->tier == conv::Tier::device,
              "all old: stamp order: %d %d %d", (int) rs[0]->tier, (int) rs[1]->tier, (int) rs[2]->tier);
    }

    // all recent: the stamp order alone (age 60, longest idle, goes while age 5 stays)
    {
        const fs::path d = root / "recent_all_recent";
        fs::create_directories(d);
        conv::Store st(s, mem, recent_cfg(d, 2, 10, true));
        auto rs = make_records(st, 3);
        stamp_age(rs[0], 60);
        stamp_age(rs[1], 10);
        stamp_age(rs[2], 5);
        st.settle();
        CHECK(rs[0]->tier == conv::Tier::host && rs[1]->tier == conv::Tier::device && rs[2]->tier == conv::Tier::device,
              "all recent: stamp order: %d %d %d", (int) rs[0]->tier, (int) rs[1]->tier, (int) rs[2]->tier);
    }

    // the exact bar: a turn ended exactly recent_s ago is still recent, so the 121 s chat parks, not the
    // 120 s one that is least recently used
    {
        const fs::path d = root / "recent_exact";
        fs::create_directories(d);
        conv::Store st(s, mem, recent_cfg(d, 1, 10, true));
        auto rs = make_records(st, 2);
        stamp_age(rs[0], 120);   // exactly recent_s: recent
        stamp_age(rs[1], 121);   // more than recent_s: old
        st.settle();
        CHECK(rs[0]->tier == conv::Tier::device && rs[1]->tier == conv::Tier::host,
              "exactly recent_s is recent: %d %d", (int) rs[0]->tier, (int) rs[1]->tier);
    }

    // the switch off changes nothing: the same stamps as recent_order park the stamp LRU, recent or not
    {
        const fs::path d = root / "recent_off";
        fs::create_directories(d);
        conv::Store st(s, mem, recent_cfg(d, 2, 10, false));
        auto rs = make_records(st, 3);
        stamp_age(rs[0], 10);
        stamp_age(rs[1], 200);
        stamp_age(rs[2], 300);
        st.settle();
        CHECK(rs[0]->tier == conv::Tier::host && rs[1]->tier == conv::Tier::device && rs[2]->tier == conv::Tier::device,
              "split off: plain LRU: %d %d %d", (int) rs[0]->tier, (int) rs[1]->tier, (int) rs[2]->tier);
    }

    // a chat being answered (busy) never parks, old and stamp LRU though it is
    {
        const fs::path d = root / "recent_busy";
        fs::create_directories(d);
        conv::Store st(s, mem, recent_cfg(d, 2, 10, true));
        auto rs = make_records(st, 3);
        stamp_age(rs[0], 200);
        rs[0]->busy = true;
        stamp_age(rs[1], 10);
        stamp_age(rs[2], 300);
        st.settle();
        CHECK(rs[0]->tier == conv::Tier::device && rs[1]->tier == conv::Tier::device && rs[2]->tier == conv::Tier::host,
              "busy never parks: %d %d %d", (int) rs[0]->tier, (int) rs[1]->tier, (int) rs[2]->tier);
    }

    // a chat being saved never parks either: the next old chat goes instead
    {
        const fs::path d = root / "recent_saving";
        fs::create_directories(d);
        conv::Store st(s, mem, recent_cfg(d, 2, 10, true));
        auto rs = make_records(st, 3);
        stamp_age(rs[0], 200);
        stamp_age(rs[1], 10);
        stamp_age(rs[2], 300);
        rs[0]->dirty = true;
        std::string err;
        CHECK(st.begin_save(*rs[0], err) && rs[0]->save, "begin_save: %s", err.c_str());
        st.settle();
        st.wait_io();
        CHECK(rs[0]->tier == conv::Tier::device && rs[1]->tier == conv::Tier::device && rs[2]->tier == conv::Tier::host,
              "saving never parks: %d %d %d", (int) rs[0]->tier, (int) rs[1]->tier, (int) rs[2]->tier);
    }

    // the switch off changes nothing, save included: the saving stamp LRU parks, as the pre-split picker
    // (busy only) picked it - the save exclusion is part of the split, not of the off path
    {
        const fs::path d = root / "recent_off_saving";
        fs::create_directories(d);
        conv::Store st(s, mem, recent_cfg(d, 2, 10, false));
        auto rs = make_records(st, 3);
        stamp_age(rs[0], 200);
        stamp_age(rs[1], 10);
        stamp_age(rs[2], 300);
        rs[0]->dirty = true;
        std::string err;
        CHECK(st.begin_save(*rs[0], err) && rs[0]->save, "begin_save (off): %s", err.c_str());
        st.settle();
        st.wait_io();
        CHECK(rs[0]->tier == conv::Tier::host && rs[1]->tier == conv::Tier::device && rs[2]->tier == conv::Tier::device,
              "split off: saving LRU parks as before: %d %d %d", (int) rs[0]->tier, (int) rs[1]->tier, (int) rs[2]->tier);
    }

    // no turn-end stamp yet: recent, so an old chat parks first
    {
        const fs::path d = root / "recent_unstamped";
        fs::create_directories(d);
        conv::Store st(s, mem, recent_cfg(d, 1, 10, true));
        auto rs = make_records(st, 2);
        // rs[0] keeps the epoch idle_at create() leaves it; rs[1] is old
        stamp_age(rs[1], 200);
        st.settle();
        CHECK(rs[0]->tier == conv::Tier::device && rs[1]->tier == conv::Tier::host,
              "unstamped is recent: %d %d", (int) rs[0]->tier, (int) rs[1]->tier);
    }

    // the shortfall path parks in the same order: one shortfall parks the old chat, not the stamp LRU
    {
        const fs::path d = root / "recent_shortfall";
        fs::create_directories(d);
        bool armed = false;
        int calls = 0;
        conv::StoreConfig c = recent_cfg(d, 10, 10, true);
        c.shortfall = [&](int /*dev*/, size_t /*bytes*/) -> uint64_t {
            return armed && calls++ == 0 ? 1 : 0;
        };
        conv::Store st(s, mem, c);
        auto rs = make_records(st, 2);
        stamp_age(rs[0], 10);    // recent, stamp LRU
        stamp_age(rs[1], 200);   // old
        armed = true;
        std::string err;
        conv::Record* n = st.create(99, err);
        CHECK(n != nullptr, "create past a shortfall: %s", err.c_str());
        CHECK(rs[0]->tier == conv::Tier::device && rs[1]->tier == conv::Tier::host && n && n->tier == conv::Tier::device,
              "shortfall parks old first: %d %d", (int) rs[0]->tier, (int) rs[1]->tier);
    }

    // a windowed conversation parked at one window comes back after the window has shrunk below the parked
    // bytes' span: the oldest of them slide into the kept host tier, every position's bytes kept
    {
        model::ModelSpec ws;
        ws.info.family = "window-shrink-restore";
        ws.state = {model::StatePart{"kv", model::Tier::both, 8, 0, {}, {}, 0, 2},
                    model::StatePart{"keys", model::Tier::vram, 4, 0, {}, {}, 0, 1}};
        conv::StoreConfig c;
        c.initial_cells = 16;
        c.max_cells = 1024;
        c.window_cells = 64;
        c.host_step_cells = 32;
        c.part_dev = {0, 0};
        conv::Store st(ws, mem, c);
        std::string err;
        conv::Record* r = st.create(1, err);
        CHECK(r != nullptr && st.ensure_cells(*r, 1004, err), "window shrink: create and grow (%s)", err.c_str());
        if (r) {
            auto pat = [](size_t part, int64_t p, int64_t run, size_t i) {
                return (uint8_t) (part * 131 + p * 7 + run * 59 + i * 3);
            };
            auto cell_at = [&](const model::StatePart& sp, const model::PartView& v, int64_t p, int64_t run) {
                const size_t rb = (size_t) (sp.bytes_per_cell / (uint64_t) std::max(1, sp.blocks));
                if (p < v.split) return static_cast<uint8_t*>(v.host.base) + (size_t) (run * v.host.cells + p) * rb;
                return static_cast<uint8_t*>(v.vram.base) + (size_t) (run * v.vram.cells + p - v.split) * rb;
            };
            auto write_cells = [&](const conv::Record& rec, int64_t p0, int64_t p1) {
                for (size_t k = 0; k < ws.state.size(); ++k) {
                    const model::StatePart& sp = ws.state[k];
                    if (!sp.bytes_per_cell) continue;
                    const size_t rb = (size_t) (sp.bytes_per_cell / (uint64_t) std::max(1, sp.blocks));
                    for (int64_t p = p0; p < p1; ++p)
                        for (int64_t b = 0; b < std::max(1, sp.blocks); ++b)
                            for (size_t i = 0; i < rb; ++i) cell_at(sp, rec.views[k], p, b)[i] = pat(k, p, b, i);
                }
            };
            auto bad_cells = [&](const conv::Record& rec, int64_t p1) {
                int bad = 0;
                for (size_t k = 0; k < ws.state.size(); ++k) {
                    const model::StatePart& sp = ws.state[k];
                    if (!sp.bytes_per_cell) continue;
                    const size_t rb = (size_t) (sp.bytes_per_cell / (uint64_t) std::max(1, sp.blocks));
                    for (int64_t p = 0; p < p1; ++p)
                        for (int64_t b = 0; b < std::max(1, sp.blocks); ++b)
                            for (size_t i = 0; i < rb; ++i)
                                bad += cell_at(sp, rec.views[k], p, b)[i] != pat(k, p, b, i);
                }
                return bad;
            };
            write_cells(*r, 0, 1000);
            CHECK(bad_cells(*r, 1000) == 0, "window shrink: bytes written");
            r->fed.assign(1000, 7);
            CHECK(st.park(*r, err), "window shrink: parks (%s)", err.c_str());
            CHECK(st.resize_window(16, err), "window shrink: window shrinks while parked (%s)", err.c_str());
            CHECK(st.make_resident(*r, err), "window shrink: restore after the shrink (%s)", err.c_str());
            CHECK(bad_cells(*r, 1000) == 0, "window shrink: every position's bytes kept through the restore");
            CHECK(r->views[0].split + r->views[0].vram.cells >= 1000 && r->views[0].vram.cells <= 16,
                  "window shrink: restored at the new window (split %lld, VRAM %lld)",
                  (long long) r->views[0].split, (long long) r->views[0].vram.cells);
        }
    }

    // durability (hunt-restart-143): a saved file is whole or refused - a flipped payload byte, a cut
    // tail, and (compat) a pre-trailer file, plus the picture keys a cut drops
    {
        const fs::path d = root / "durability";
        fs::create_directories(d);
        conv::Store st(s, mem, cfg(d, 10, 10));
        std::string err;
        conv::Record* r = st.create(7, err);
        CHECK(r != nullptr, "durability create: %s", err.c_str());
        r->fed = {1, 2, 3};
        r->img_keys = {0x1111, 0x2222};
        std::memset(r->views[0].vram.base, 0x5a, 64);
        CHECK(st.save(*r, err), "durability save: %s", err.c_str());
        const fs::path file = fs::path(r->file);
        CHECK(fs::exists(file), "durability file exists");
        const std::string clean = read_file(file);
        auto count_in = [&](const std::string& bytes) {
            std::ofstream o(file, std::ios::binary | std::ios::trunc);
            o.write(bytes.data(), (std::streamsize) bytes.size());
            o.close();
            conv::Store fresh(s, mem, cfg(d, 10, 10));
            return fresh.load_dir();
        };
        CHECK(count_in(clean) == 1, "durability: clean file loads");
        std::string flipped = clean;
        flipped[flipped.size() / 2] ^= 0x40;   // same size, one payload byte wrong
        CHECK(count_in(flipped) == 0, "durability: flipped payload byte refused");
        CHECK(count_in(clean.substr(0, clean.size() - 4)) == 0, "durability: cut tail refused");
        CHECK(count_in(clean.substr(0, clean.size() - 8)) == 1,
              "durability: pre-trailer file still loads");
        std::string cut_keys = clean.substr(0, clean.size() - 8 - 4);   // trailer + half a picture key
        CHECK(count_in(cut_keys) == 0, "durability: cut picture keys refused");
    }

    fs::remove_all(root);
    std::printf("store_test: %s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
