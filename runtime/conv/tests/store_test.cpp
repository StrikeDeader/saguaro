// runtime/conv/tests/store_test.cpp - Store::settle's three limits (runtime/conv/src/store.cpp): the
// resident (device) count, the keep count / keep_bytes, and the saved-files count (four times keep).
// Each names the limit it hit, with its value and the present figure; what goes and when is unchanged.
// CPU only: a malloc-backed PartMemory and a fixed part, no GPU, no engine.
#include "saguaro/conv/file_hash.hpp"
#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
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

    // a chat that left for its file holds no checkpoint in RAM either; it still matches there and comes back whole
    {
        const fs::path d = root / "file_checkpoint";
        fs::create_directories(d);
        conv::StoreConfig c = cfg(d, 10, 10);
        c.keep_bytes = 1;
        conv::Store st(s, mem, c);
        conv::Record* r = make_records(st, 1).front();
        std::string err;
        r->fed = {1, 2, 3};
        CHECK(st.checkpoint(*r, r->fed, err), "checkpoint: %s", err.c_str());
        r->points.push_back({2, r->ckpt_fixed});
        r->fed = {1, 2, 3, 4};
        CHECK(st.park(*r, err), "park: %s", err.c_str());
        (void) capture_stderr(d, [&] { settled(st); });
        CHECK(r->tier == conv::Tier::file && r->ckpt_fixed.empty() && r->points.size() == 1 && r->points[0].fixed.empty(),
              "the file tier keeps no state in RAM: %zu parts", r->ckpt_fixed.size());
        const conv::Match m = st.match(std::vector<int32_t>{1, 2, 3, 9}, 1);
        CHECK(m.rec == r && m.from_ckpt && m.reuse == 3, "it matches at its checkpoint: %lld", (long long) m.reuse);
        CHECK(st.make_resident(*r, err) && r->ckpt_fixed.size() == 1 && r->ckpt_fixed[0].size() == 64 && r->points.size() == 1 &&
                  r->points[0].fixed.size() == 1,
              "its checkpoints come back with it: %s", err.c_str());
    }

    // the RAM really free bounds the conversations below keep_bytes: what else gives goes first, then the chats
    {
        const fs::path d = root / "host_free";
        fs::create_directories(d);
        conv::StoreConfig c = cfg(d, 10, 10);
        uint64_t free = 1ull << 40, asked = 0, gives = 0;
        c.keep_bytes = 1ull << 30;
        c.host_free = [&] { return free; };
        c.host_give = [&](uint64_t n) { asked += n; return free += gives, gives; };
        conv::Store st(s, mem, c);
        for (conv::Record* r : make_records(st, 2)) {
            std::string err;
            CHECK(st.park(*r, err), "park: %s", err.c_str());
        }
        const uint64_t held = st.host_bytes();
        const auto files = [&] { const auto rs = st.records(); return std::count_if(rs.begin(), rs.end(), [](const conv::Record* r) { return r->tier == conv::Tier::file; }); };
        settled(st);
        CHECK(held > 0 && files() == 0 && asked == 0 && st.keep_limit() == 1ull << 30, "enough RAM: keep_bytes alone, nothing is asked for");
        free = 0;
        CHECK(st.keep_limit() == held, "none free: what they hold (%llu)", (unsigned long long) st.keep_limit());
        gives = 1ull << 40;
        settled(st);
        CHECK(asked > 0 && files() == 0, "the experts' copies give first, the chats stay (%llu asked)", (unsigned long long) asked);
        free = 0, gives = 0;
        settled(st);
        CHECK(files() > 0 && st.records().size() == 2, "nothing else gives: the chats go to their files, none is lost");
    }

    // short of RAM beside a step: what a chat let go is still kept, and goes back before anything else is asked
    {
        const fs::path d = root / "let_go";
        fs::create_directories(d);
        conv::StoreConfig c = cfg(d, 10, 10);
        uint64_t asked = 0;
        conv::Store* at = nullptr;
        c.keep_bytes = 1ull << 30;
        c.host_free = [&]() -> uint64_t { return at->memory().freed(-1) ? 0 : 1ull << 40; };
        c.host_give = [&](uint64_t n) { return asked += n, 0; };
        conv::Store st(s, mem, c);
        at = &st;
        bool busy = false;
        st.memory().under_way = [&] { return busy; };
        st.memory().land = [&] { return busy = false, true; };
        for (conv::Record* r : make_records(st, 2)) {
            std::string err;
            CHECK(st.park(*r, err), "park: %s", err.c_str());
        }
        void* p = st.memory().alloc_pinned(4096);
        busy = true;
        st.memory().release_pinned(p);
        CHECK(st.memory().freed(-1) == 4096 && st.keep_limit() == st.host_bytes(), "kept beside the step: not free yet");
        settled(st);
        const auto rs = st.records();
        CHECK(st.memory().freed(-1) == 0 && asked == 0 && std::none_of(rs.begin(), rs.end(), [](const conv::Record* r) { return r->tier == conv::Tier::file; }),
              "it goes back first: no expert and no chat gives (%llu asked)", (unsigned long long) asked);
    }

    // no RAM past the reserve, no expert left to give: a new chat's first small step passes while an idle chat can follow
    {
        const fs::path d = root / "first_step";
        fs::create_directories(d);
        auto sp = spec();
        model::StatePart kv;
        kv.name = "kv_host";
        kv.tiers = model::Tier::host;
        kv.pinned = true;
        kv.bytes_per_cell = 1 << 20;   // (16 MiB a chat of 16 cells)
        sp.state.push_back(kv);
        conv::StoreConfig c = cfg(d, 30, 30);
        uint64_t free = 0;
        c.keep_bytes = 1ull << 40;
        c.host_free = [&] { return free; };
        c.host_give = [](uint64_t) -> uint64_t { return 0; };
        conv::Store st(sp, mem, c);
        std::string err;
        CHECK(st.create(1, err) == nullptr && st.short_of_memory(), "no idle chat: refused");
        free = 1ull << 40;
        make_records(st, 1);
        free = 0;
        int n = 0;
        while (n < 40 && st.create(100 + n, err) != nullptr) ++n;
        CHECK(n == 16, "256 MiB of the reserve at most: %d chats", n);
        settled(st);
        const auto rs = st.records();
        CHECK(std::any_of(rs.begin(), rs.end(), [](const conv::Record* r) { return r->tier == conv::Tier::file; }), "and the idle ones leave");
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
            if (r->tier == conv::Tier::device) CHECK(bad_cells(*r, 1000) == 0, "window shrink: every position's bytes kept through the restore");
            if (r->tier == conv::Tier::device) CHECK(r->views[0].split + r->views[0].vram.cells >= 1000 && r->views[0].vram.cells <= 16,
                  "window shrink: restored at the new window (split %lld, VRAM %lld)",
                  (long long) r->views[0].split, (long long) r->views[0].vram.cells);
        }
    }

    // all of it together: chats of two windowed parts, the window from full (no cap, or a cap of the whole context) to
    // small and back, parked chats, saves and restores in between; every position's bytes at every step
    for (const int64_t full : {(int64_t) 0, (int64_t) 1024, (int64_t) 4096}) {
        const fs::path d = root / ("window-cycle-" + std::to_string(full));
        fs::create_directories(d);
        model::ModelSpec ws;
        ws.info.family = "window-cycle";
        ws.state = {model::StatePart{"kv", model::Tier::both, 8, 0, {}, {}, 0, 2},
                    model::StatePart{"kv2", model::Tier::both, 4, 0, {}, {}, 0, 1}};
        constexpr int64_t kUsed = 1004;
        const auto config = [&](int64_t window) {
            conv::StoreConfig c = cfg(d, 10, 10);
            c.initial_cells = 16, c.max_cells = 1024, c.window_cells = window, c.window_floor = 8, c.host_step_cells = 32;
            c.part_dev = {0, 0};
            return c;
        };
        // the records' bytes, told apart by their first token
        const auto each = [&](const conv::Record& r, int64_t who, bool write) {
            int bad = 0;
            for (size_t k = 0; k < ws.state.size(); ++k) {
                const model::PartView& v = r.views[k];
                const int64_t runs = ws.state[k].blocks;
                const size_t rb = (size_t) ws.state[k].bytes_per_cell / (size_t) runs;
                if (v.split + v.vram.cells < kUsed) return -1;
                for (int64_t p = 0; p < kUsed; ++p)
                    for (int64_t b = 0; b < runs; ++b) {
                        uint8_t* at = p < v.split ? static_cast<uint8_t*>(v.host.base) + (size_t) (b * v.host.cells + p) * rb
                                                  : static_cast<uint8_t*>(v.vram.base) + (size_t) (b * v.vram.cells + p - v.split) * rb;
                        for (size_t i = 0; i < rb; ++i) {
                            const uint8_t want = (uint8_t) ((p * 2654435761u + (uint64_t) (who * 977 + (int64_t) k * 131 + b * 59) + i * 3) >> (i % 3));
                            if (write) at[i] = want;
                            else bad += at[i] != want;
                        }
                    }
            }
            return bad;
        };
        const auto same = [&](conv::Store& st, const char* when, int64_t cap) {
            for (conv::Record* r : st.records()) {
                if (r->tier != conv::Tier::device) continue;
                const int bad = each(*r, r->fed[0], false);
                CHECK(bad == 0, "window cycle from %lld, %s: chat %d has %d wrong bytes", (long long) full, when, r->fed[0], bad);
                if (cap) CHECK(r->views[0].vram.cells <= cap && r->views[1].vram.cells <= cap,
                               "window cycle from %lld, %s: chat %d keeps %lld / %lld cells", (long long) full, when, r->fed[0],
                               (long long) r->views[0].vram.cells, (long long) r->views[1].vram.cells);
            }
        };
        std::string err;
        conv::Store st(ws, mem, config(full));
        conv::Record* r[3] = {};
        for (int i = 0; i < 3; ++i) {
            r[i] = st.create(i + 1, err);
            CHECK(r[i] && st.ensure_cells(*r[i], kUsed, err), "window cycle: chat %d (%s)", i + 1, err.c_str());
            if (!r[i]) return 1;
            r[i]->fed.assign((size_t) kUsed, i + 1);
            CHECK(each(*r[i], i + 1, true) == 0, "window cycle: chat %d written", i + 1);
        }
        CHECK(st.park(*r[2], err), "window cycle: park (%s)", err.c_str());
        CHECK(st.resize_window(64, err), "window cycle: to 64 (%s)", err.c_str());
        same(st, "at 64", 64);
        const conv::Store::WindowFacts f = st.window_facts(0);
        CHECK(f.records == 2 && f.cell_bytes == 12, "window cycle: %lld chats, %llu bytes a position (both parts, one chat)",
              (long long) f.records, (unsigned long long) f.cell_bytes);
        for (conv::Record* x : r) CHECK(st.save(*x, err), "window cycle: save (%s)", err.c_str());
        CHECK(st.park(*r[1], err) && st.make_resident(*r[2], err), "window cycle: one goes, one comes (%s)", err.c_str());
        same(st, "the parked chat back at 64", 64);
        CHECK(st.resize_window(8, err), "window cycle: to 8 (%s)", err.c_str());
        CHECK(st.make_resident(*r[1], err), "window cycle: back at 8 (%s)", err.c_str());
        same(st, "at 8", 8);
        for (const int64_t window : {(int64_t) 8, (int64_t) 64, full}) {   // the files, in an engine started anew
            conv::Store anew(ws, mem, config(window));
            CHECK(anew.load_dir() == 3, "window cycle: three files at the start");
            for (conv::Record* x : anew.records()) CHECK(anew.make_resident(*x, err), "window cycle: from the file (%s)", err.c_str());
            CHECK(anew.records().size() == 3, "window cycle: three chats from the files");
            same(anew, "from the file", window);
            CHECK(anew.resize_window(1023, err), "window cycle: the restored grow (%s)", err.c_str());
            same(anew, "from the file, grown", 0);
            CHECK(anew.resize_window(16, err), "window cycle: the restored shrink (%s)", err.c_str());
            same(anew, "from the file, shrunk", 16);
        }
        CHECK(st.park(*r[0], err), "window cycle: park at 8 (%s)", err.c_str());
        CHECK(st.resize_window(1023, err), "window cycle: back to full (%s)", err.c_str());
        CHECK(st.make_resident(*r[0], err), "window cycle: the last one back (%s)", err.c_str());
        same(st, "full again", 0);
        for (conv::Record* x : r)
            for (const model::PartView& v : x->views)
                CHECK(x->tier == conv::Tier::device && (v.split == 0 || v.vram.cells == 1023),
                      "window cycle: chat %d is on the card as far as the widest window goes (%lld, split %lld)", x->fed[0],
                      (long long) v.vram.cells, (long long) v.split);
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
        // {the start takes it into the index, the chat then comes back}
        auto back = [&](const std::string& bytes) {
            std::ofstream o(file, std::ios::binary | std::ios::trunc);
            o.write(bytes.data(), (std::streamsize) bytes.size());
            o.close();
            conv::Store fresh(s, mem, cfg(d, 10, 10));
            const int n = fresh.load_dir();
            if (n != 1) return std::pair<int, bool>(n, false);
            conv::Record* x = fresh.records()[0];
            std::string why;
            const bool ok = fresh.make_resident(*x, why);
            if (ok) CHECK(x->img_keys == r->img_keys && x->fed == r->fed, "durability: the chat's own keys and tokens");
            else CHECK(why.find("checksum") != std::string::npos && fresh.records().empty() && !fs::exists(file),
                       "durability: a damaged file is named and gone (%s)", why.c_str());
            return std::pair<int, bool>(n, ok);
        };
        using P = std::pair<int, bool>;
        CHECK(back(clean) == P(1, true), "durability: clean file loads and comes back");
        // (the start reads no part: a flipped byte is found when the chat comes back, before its state is used)
        std::string flipped = clean;
        flipped[flipped.size() / 2] ^= 0x40;
        CHECK(back(flipped) == P(1, false), "durability: flipped payload byte found at the restore");
        std::string badsum = clean;
        badsum.back() ^= 1;
        CHECK(back(badsum) == P(1, false), "durability: a wrong checksum found at the restore");
        CHECK(back(clean.substr(0, clean.size() - 4)).first == 0, "durability: cut tail refused at the start");
        std::string blank = clean;   // (a power loss: the length is there, the last bytes are not)
        std::fill(blank.end() - (std::ptrdiff_t) conv::kTrailer, blank.end(), '\0');
        CHECK(back(blank).first == 0, "durability: a blank trailer refused at the start");
        const std::string before = clean.substr(0, clean.size() - conv::kTrailer);
        CHECK(back(before) == P(1, true), "durability: a file from before the trailer comes back");
        CHECK(back(before.substr(0, before.size() - 4)).first == 0, "durability: cut picture keys refused");
        CHECK(back(before.substr(0, before.size() / 2)).first == 0, "durability: half a file refused at the start");
    }

    // the checksum: in one piece or in many, the same; every byte counts
    {
        std::vector<uint8_t> v(100003);
        for (size_t i = 0; i < v.size(); ++i) v[i] = (uint8_t) (i * 131 + (i >> 8));
        conv::FileHash one;
        one.update(v.data(), v.size());
        for (size_t step : {1, 7, 31, 32, 33, 4096, 65537}) {
            conv::FileHash h;
            for (size_t at = 0; at < v.size(); at += step) h.update(v.data() + at, std::min(step, v.size() - at));
            CHECK(h.digest() == one.digest() && h.total() == v.size(), "file hash in pieces of %zu", step);
        }
        for (size_t at : {(size_t) 0, (size_t) 5000, v.size() - 1}) {
            v[at] ^= 1;
            conv::FileHash h;
            h.update(v.data(), v.size());
            CHECK(h.digest() != one.digest(), "file hash: byte %zu counts", at);
            v[at] ^= 1;
        }
    }

    // the flush to the disk itself: nobody waits for it, and the file a save replaces goes only after it
    {
        const fs::path d = root / "flush";
        fs::create_directories(d);
        std::mutex mu;
        std::condition_variable cv;
        bool open = false;
        int at = 0;
        fs::path first, second;
        {
            conv::Store st(s, mem, cfg(d, 10, 10));
            st.io()->flush_tap_ = [&] {
                std::unique_lock lk(mu);
                ++at;
                cv.notify_all();
                cv.wait(lk, [&] { return open; });
            };
            std::string err;
            conv::Record* r = st.create(7, err);
            r->fed = {1, 2, 3};
            CHECK(st.save(*r, err), "flush: the first save (%s)", err.c_str());
            first = r->file;
            {
                std::unique_lock lk(mu);
                CHECK(cv.wait_for(lk, std::chrono::seconds(20), [&] { return at == 1; }), "flush: under way");
            }
            // (the disk hangs from here on; a wait for it would hang this test)
            r->fed.push_back(4);
            r->dirty = true;
            CHECK(st.save(*r, err), "flush: the next save does not wait (%s)", err.c_str());
            second = r->file;
            CHECK(first != second && fs::exists(second), "flush: the next save is published");
            st.claim(*r);
            conv::Record* r2 = st.create(8, err);
            r2->fed = {9, 9};
            CHECK(st.save(*r2, err), "flush: another chat's save does not wait");
            st.settle();
            CHECK(fs::exists(first), "flush: the replaced file stays until the new one is on the disk");
            st.drop(*r2);   // (its flush finds no file)
            {
                std::lock_guard lk(mu);
                open = true;
            }
            cv.notify_all();
        }   // (the end does the flushes that are left)
        CHECK(!fs::exists(first) && fs::exists(second), "flush: then the replaced file goes");
    }

    // the folder's size limit: saguaro-qfn's files count to it and leave first, the oldest of them first; by age at a start
    {
        const fs::path d = root / "limit";
        fs::create_directories(d / "host");
        auto old = [&](const char* name, size_t bytes, int days) {
            std::ofstream(d / name, std::ios::binary) << std::string(bytes, 'x');
            fs::last_write_time(d / name, fs::file_time_type::clock::now() - std::chrono::hours(24 * days));
        };
        old("a.session", 30000, 9);
        old("b.sessionlog", 30000, 6);
        old("c.session", 30000, 2);
        old("notes.txt", 10, 90);   // (not a chat: never touched)
        conv::StoreConfig c = cfg(d / "host", 4, 10);
        c.old_dir = d.string();
        c.old_days = 7;
        c.dir_keep_free = 0;
        const std::string said = capture_stderr(root, [&] {
            conv::Store st(s, mem, c);
            st.load_dir();
        });
        CHECK(has(said, "2 chats saved by saguaro-qfn") && has(said, "1 saguaro-qfn chat files"), "%s", said.c_str());
        CHECK(!fs::exists(d / "a.session") && fs::exists(d / "b.sessionlog") && fs::exists(d / "c.session"), "by age");
        uint64_t one = 0;
        {
            conv::Store st(s, mem, c);
            auto rs = make_records(st, 1);
            std::string err;
            CHECK(st.save(*rs[0], err), "save: %s", err.c_str());
            one = fs::file_size(rs[0]->file);
            CHECK(fs::exists(d / "b.sessionlog"), "no limit, nothing leaves");
        }
        fs::remove_all(d / "host");
        c.dir_cap = 30000 + 2 * one;
        conv::Store st(s, mem, c);
        auto rs = make_records(st, 3);
        std::string err;
        CHECK(st.save(*rs[0], err), "save under the limit: %s", err.c_str());
        CHECK(!fs::exists(d / "b.sessionlog") && fs::exists(d / "c.session"), "the oldest old file alone");
        CHECK(st.save(*rs[1], err) && st.save(*rs[2], err), "save: %s", err.c_str());
        CHECK(!fs::exists(d / "c.session") && fs::exists(d / "notes.txt"), "the next old file");
        rs[0]->fed.push_back(7), rs[0]->dirty = true;
        CHECK(st.save(*rs[0], err), "a file written again: %s", err.c_str());
        c.dir_cap = one / 2;
        conv::Store tight(s, mem, c);
        auto ts = make_records(tight, 1);
        CHECK(!tight.save(*ts[0], err) && has(err, "size limit"), "larger than the limit: %s", err.c_str());
    }

    fs::remove_all(root);
    std::printf("store_test: %s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
