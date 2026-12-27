// runtime/conv/tests/store_test.cpp - Store::settle's three limits (runtime/conv/src/store.cpp): the
// resident (device) count, the keep count / keep_bytes, and the saved-files count (four times keep).
// Each names the limit it hit, with its value and the present figure; what goes and when is unchanged.
// CPU only: a malloc-backed PartMemory and a fixed part, no GPU, no engine.
#include "saguaro/conv/file_hash.hpp"
#include "saguaro/conv/slot_grid.hpp"
#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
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

// ---- restore points copied card by card while the first card is a chunk ahead: as with nothing under way; a half one never

void points_by_card(const fs::path& root) {
    model::ModelSpec s = spec();
    s.state.clear();
    for (int i = 0; i < 4; ++i) {
        model::StatePart p;
        p.name = "part" + std::to_string(i), p.fixed_bytes = (size_t) 200000 + (size_t) i * 64;
        p.tiers = i == 3 ? model::Tier::host : model::Tier::vram;
        s.state.push_back(p);
    }
    FakeMemory mem;
    conv::StoreConfig c = cfg(root / "cards", 4, 8);
    c.point_every = 100, c.part_dev = {0, 1, 0, -1}, c.keep_bytes = 1u << 30;
    uint64_t room = c.keep_bytes;
    c.host_free = [&] { return room; };
    conv::Store st(s, mem, c);
    std::string err;
    conv::Record *a = st.create(1, err), *b = st.create(2, err);
    CHECK(a && b && st.ensure_cells(*a, 1, err) && st.ensure_cells(*b, 1, err), "%s", err.c_str());
    const auto base = [&](conv::Record& r, size_t i) { return (uint8_t*) (i == 3 ? r.views[i].host.base : r.views[i].vram.base); };
    const auto put = [&](uint8_t* at, size_t i, int k) {
        for (size_t x = 0; x < s.state[i].fixed_bytes; ++x) at[x] = (uint8_t) ((x * 2654435761u + i * 977 + (size_t) k * 7919) >> 9);
    };
    for (int k = 1; k <= 5; ++k) {   // the pipe empty at every point
        b->fed.resize((size_t) k * 100, 1);
        for (size_t i = 0; i < 4; ++i) put(base(*b, i), i, k);
        CHECK(st.keep_point(*b, err), "%s", err.c_str());
    }
    std::list<conv::Point> ahead;
    for (int k = 1; k <= 5; ++k) ahead.push_back({k * 100, std::vector<std::vector<uint8_t>>(4)});
    std::atomic<int> first{0};
    std::thread other([&] {   // card 1, one chunk behind; it never gets to the last one
        auto q = ahead.begin();
        for (int k = 1; k <= 4; ++k, ++q) {
            while (first.load() <= k) std::this_thread::yield();
            put(base(*a, 1), 1, k);
            st.point_part(*a, 1, {}, *q);
            std::vector<uint8_t> h(s.state[3].fixed_bytes);
            put(h.data(), 3, k);
            st.point_part(*a, -1, h, *q);
        }
    });
    auto q = ahead.begin();
    for (int k = 1; k <= 5; ++k, ++q) {
        for (const size_t i : {0, 2}) put(base(*a, i), i, k);
        st.point_part(*a, 0, {}, *q);
        first.store(k);
    }
    first.store(6);
    other.join();
    a->fed.resize(600, 1);
    st.add_points(*a, ahead);
    CHECK(ahead.empty() && !a->points.empty() && a->points.back().pos == 400, "%zu points", a->points.size());
    for (const conv::Point& x : a->points) {
        const auto y = std::find_if(b->points.begin(), b->points.end(), [&](const conv::Point& p) { return p.pos == x.pos; });
        CHECK(y != b->points.end() && x.fixed == y->fixed, "the point at %d", (int) x.pos);
    }
    uint64_t one = 1;
    for (const model::StatePart& p : s.state) one += p.fixed_bytes;
    room = one * 5 / 2;
    CHECK(st.points_fit(*a) == 2, "%d", (int) st.points_fit(*a));
}

// ---- the growing file: K/V in runs over two tiers, a host-only part, a recurrent state, restore points

model::ModelSpec kv_spec() {
    model::ModelSpec s = spec();
    s.state[0].fixed_bytes = 300000;
    model::StatePart kv;
    kv.name = "kv", kv.tiers = model::Tier::both, kv.bytes_per_cell = 8192, kv.blocks = 2, kv.unit = 16;
    model::StatePart idx;
    idx.name = "idx", idx.tiers = model::Tier::host, idx.bytes_per_cell = 1024;
    s.state.push_back(kv), s.state.push_back(idx);
    return s;
}

conv::StoreConfig kv_cfg(const fs::path& dir) {
    conv::StoreConfig c = cfg(dir, 4, 8);
    c.initial_cells = 64, c.max_cells = 2048, c.window_cells = 256, c.host_step_cells = 64, c.point_every = 1, c.append_spare = 0;
    return c;
}

uint8_t mixed(uint64_t a, uint64_t b, uint64_t c) {
    uint64_t h = (a * 0x9E3779B97F4A7C15ull ^ b) * 0xC2B2AE3D27D4EB4Full ^ c;
    return (uint8_t) ((h * 0x165667B19E3779F9ull) >> 40);
}

// Every byte of the state the tokens make; `put` writes it, else it is compared.
bool state_of(const model::ModelSpec& s, conv::Record& r, int64_t from, bool put) {
    bool same = true;
    auto cell = [&](void* at, size_t n, uint64_t a, uint64_t b) {
        auto* p = static_cast<uint8_t*>(at);
        for (size_t x = 0; x < n; ++x)
            if (const uint8_t v = mixed(a, b, x); put) p[x] = v;
            else if (p[x] != v) return void(same = false);
    };
    uint64_t all = 7;
    for (const int32_t t : r.fed) all = all * 31 + (uint64_t) t;
    cell(r.views[0].vram.base, s.state[0].fixed_bytes, all, 0);
    for (size_t i = 1; i < s.state.size(); ++i) {
        const model::StatePart& p = s.state[i];
        const size_t rb = p.bytes_per_cell / (size_t) p.blocks;
        for (int k = 0; k < p.blocks; ++k)
            for (int64_t c = from; c < (int64_t) r.fed.size(); ++c) {
                const bool host = p.tiers == model::Tier::host || c < r.views[i].split;
                const model::PartRegion& reg = host ? r.views[i].host : r.views[i].vram;
                const int64_t at = host ? c : c - r.views[i].split;
                cell(static_cast<uint8_t*>(reg.base) + (size_t) (k * reg.stride() + at) * rb, rb, (uint64_t) r.fed[(size_t) c] * 4096 + (uint64_t) c, i * 16 + (size_t) k);
            }
    }
    return same;
}

void feed(const model::ModelSpec& s, conv::Store& st, conv::Record& r, int n, int32_t salt) {
    std::string err;
    for (int done = 0; done < n;) {   // (a piece at a time: no more than half the window)
        const int k = std::min(100, n - done);
        const auto from = (int64_t) r.fed.size();
        CHECK(st.ensure_cells(r, from + k, err), "%s", err.c_str());
        for (int i = 0; i < k; ++i) r.fed.push_back((int32_t) ((r.fed.size() * 7 + (size_t) salt) % 30000));
        state_of(s, r, from, true);
        done += k;
    }
    r.dirty = true;
}

// A replaced file goes only when the new one is on the disk itself, and nobody waits for that: here it is waited for.
void replaced_gone(const fs::path& dir) {
    for (int i = 0; i < 1000; ++i) {
        std::error_code ec;
        if (std::distance(fs::directory_iterator(dir, ec), fs::directory_iterator()) <= 1) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

// The one chat of a folder, read by a new store: its length, or -1 when it is not what its tokens make.
int64_t back(const model::ModelSpec& s, mem::PartMemory& m, const conv::StoreConfig& c, std::vector<size_t>* points = nullptr) {
    replaced_gone(c.dir);
    conv::Store st(s, m, c);
    if (st.load_dir() != 1) return -2;
    conv::Record* r = st.records()[0];
    std::string err;
    while (r->tier == conv::Tier::file) {
        if (st.fetch(*r) == conv::IoState::failed) return -3;
        st.wait_io();
    }
    if (!st.make_resident(*r, err)) return -4;
    if (points)
        for (const conv::Point& q : r->points) points->push_back((size_t) q.pos);
    return state_of(s, *r, 0, false) ? (int64_t) r->fed.size() : -1;
}

void write_file(const fs::path& p, const std::string& b) { std::ofstream(p, std::ios::binary | std::ios::trunc) << b; }

void growing_files(const fs::path& root) {
    FakeMemory mem;
    const auto s = kv_spec();
    std::string err;
    const fs::path d = root / "grow", cut = root / "cut";
    const conv::StoreConfig c = kv_cfg(d);
    auto one_file = [&](const fs::path& dir) {
        replaced_gone(dir);
        fs::path f;
        int n = 0;
        for (const auto& e : fs::directory_iterator(dir)) f = e.path(), ++n;
        CHECK(n == 1, "%d files", n);
        return f;
    };
    conv::Store st(s, mem, c);
    conv::Record* r = st.create(1, err);
    feed(s, st, *r, 900, 1);
    CHECK(st.checkpoint(*r, r->fed, err), "%s", err.c_str());
    CHECK(st.save(*r, err), "%s", err.c_str());
    const uint64_t first = st.stats().save_bytes;
    CHECK(first > 900 * 9216 && back(s, mem, c) == 900, "the first save");
    CHECK(st.save(*r, err) && st.stats().save_bytes == first, "nothing new, nothing written");

    // a turn: what is new, and the state
    feed(s, st, *r, 30, 2);
    CHECK(st.checkpoint(*r, r->fed, err), "%s", err.c_str());
    feed(s, st, *r, 3, 3);
    const std::string one = read_file(one_file(d));
    CHECK(st.save(*r, err), "%s", err.c_str());
    const std::string two = read_file(one_file(d));
    const uint64_t turn = st.stats().save_bytes - first;
    std::vector<size_t> pts;
    CHECK(turn < first / 3, "a turn wrote %llu of %llu", (unsigned long long) turn, (unsigned long long) first);
    CHECK(back(s, mem, c, &pts) == 933 && pts == std::vector<size_t>{900}, "a turn's save");
    CHECK(two.size() > one.size() && two.compare(192, one.size() - 192, one, 192) == 0, "the first save's bytes are still there");

    // cut off at any byte: the save before it, or this one, and the chat goes on from it
    fs::create_directories(cut);
    const conv::StoreConfig cc = kv_cfg(cut);
    size_t slot = 64;
    while (slot < 192 && one[slot] == two[slot] && one.compare(slot, 64, two, slot, 64) == 0) slot += 64;
    int older = 0, newer = 0;
    auto torn = [&](const std::string& b, const char* what, size_t at) {
        write_file(cut / "conv-1.sgcv", b);
        const int64_t n = back(s, mem, cc);
        older += n == 900, newer += n == 933;
        CHECK(n == 900 || n == 933, "%s at %zu: %lld", what, at, (long long) n);
    };
    for (size_t k = 0; k <= 64; ++k) {   // the data, before its commit's slot
        const size_t at = one.size() + (two.size() - one.size()) * k / 64;
        torn(one.substr(0, 192) + two.substr(192, at - 192), "data cut", at);
    }
    CHECK(older == 65 && newer == 0, "%d older, %d newer", older, newer);
    for (size_t k = 0; k <= 64; ++k) torn(one.substr(0, slot) + two.substr(slot, k) + one.substr(slot + k, 192 - slot - k) + two.substr(192), "slot cut", k);
    CHECK(newer >= 1, "the whole slot is the new save");
    {   // a save onto such a file
        write_file(cut / "conv-1.sgcv", one.substr(0, 192) + two.substr(192, (one.size() + two.size()) / 2 - 192));
        {
            conv::Store x(s, mem, cc);
            x.load_dir();
            conv::Record* q = x.records()[0];
            while (q->tier == conv::Tier::file) x.fetch(*q), x.wait_io();
            CHECK(x.make_resident(*q, err), "%s", err.c_str());
            feed(s, x, *q, 40, 9);
            CHECK(x.save(*q, err) && x.stats().save_bytes < first / 3, "a chat read back goes on with what is new: %llu", (unsigned long long) x.stats().save_bytes);
        }
        CHECK(back(s, mem, cc) == 940, "the save after a torn one");
        std::string bad = read_file(cut / "conv-1.sgcv");
        bad[4000] ^= 1;
        write_file(cut / "conv-1.sgcv", bad);
        CHECK(back(s, mem, cc) == -3, "a damaged piece is found");
    }

    // back to a point, another way on, past the K/V window: the file holds the new history
    CHECK(st.restore_checkpoint(*r, err, 900) && st.unslide(*r, 900, err), "%s", err.c_str());
    feed(s, st, *r, 25, 5);
    CHECK(st.save(*r, err) && back(s, mem, c) == 925, "after a step back");
    CHECK(st.park(*r, err), "%s", err.c_str());
    r->dirty = true;
    CHECK(st.save(*r, err) && back(s, mem, c) == 925, "from RAM");
    CHECK(st.make_resident(*r, err), "%s", err.c_str());
    // other cells for the same tokens (SeqView::mark), then the same chat from its start
    uint64_t was = st.stats().save_bytes;
    r->mark = 1, r->dirty = true;
    CHECK(st.save(*r, err) && back(s, mem, c) == 925, "another mark");
    st.restart(*r);
    feed(s, st, *r, 500, 6);
    CHECK(st.save(*r, err) && back(s, mem, c) == 500, "started over");

    // many turns: the file is written whole now and then, never more than twice the chat (append_spare 0)
    int whole = 0;
    for (int i = 0; i < 40; ++i) {
        feed(s, st, *r, 5, 10 + i);
        was = st.stats().save_bytes;
        CHECK(st.save(*r, err), "%s", err.c_str());
        whole += st.stats().save_bytes - was > 500 * 9216;
        CHECK(fs::file_size(r->file) < 3 * 700 * 9216, "%llu", (unsigned long long) fs::file_size(r->file));
    }
    CHECK(whole >= 1 && whole < 15 && back(s, mem, c) == 700, "%d of 40 whole", whole);

    // the file changed behind the store: written whole
    write_file(r->file, one);
    feed(s, st, *r, 5, 77);
    const std::string said = capture_stderr(root, [&] { CHECK(st.save(*r, err), "%s", err.c_str()); st.wait_io(); });
    CHECK(has(said, "written whole") && back(s, mem, c) == 705, "%s", said.c_str());

    // the same, but its chat is taken up before the store hears of it: nothing may read the state from then on
    write_file(r->file, one);
    feed(s, st, *r, 5, 78);
    CHECK(st.begin_save(*r, err), "%s", err.c_str());
    while (r->save->state == conv::IoState::queued || r->save->state == conv::IoState::running) st.io()->feed(SIZE_MAX), st.io()->wait_change(0.01);
    CHECK(r->save->state == conv::IoState::failed, "not at its base");
    st.claim(*r);
    CHECK(!r->save && r->dirty, "a claimed chat has no save under way");
    CHECK(st.save(*r, err) && back(s, mem, c) == 710, "the next save writes it");

    {   // a save that breaks off leaves nothing behind the last commit; one file has one writer
        conv::StoreConfig bc = kv_cfg(root / "broken");
        int writes = -1;   // (that many go well)
        bc.io_tap = [&](bool write) {
            if (write && writes >= 0 && writes-- == 0) throw std::runtime_error("the disk is full");
        };
        conv::Store x(s, mem, bc);
        conv::Record* q = x.create(1, err);
        feed(s, x, *q, 600, 1);
        CHECK(x.save(*q, err), "%s", err.c_str());
        const auto size = fs::file_size(q->file);
        feed(s, x, *q, 100, 2);
        writes = 2;
        CHECK(!x.save(*q, err) && fs::file_size(q->file) == size && back(s, mem, kv_cfg(root / "broken")) == 600, "broken off: %llu of %llu",
              (unsigned long long) fs::file_size(q->file), (unsigned long long) size);
        writes = -1;
        {
            conv::LogFile other;
            CHECK(other.open(q->file, true) && other.lock(), "another writer");
            CHECK(!x.save(*q, err) && has(err, "another engine") && fs::file_size(q->file) == size, "%s", err.c_str());
        }
        CHECK(x.save(*q, err) && back(s, mem, kv_cfg(root / "broken")) == 700, "%s", err.c_str());

        // another engine's save comes between this one's look at the folder and its read
        conv::Store y(s, mem, kv_cfg(root / "broken"));
        CHECK(y.load_dir() == 1, "one chat");
        feed(s, x, *q, 40, 3);
        CHECK(x.save(*q, err), "%s", err.c_str());
        conv::Record* z = y.records()[0];
        (void) y.fetch(*z), y.wait_io();
        CHECK(z->tier == conv::Tier::file && y.fetch(*z) == conv::IoState::failed, "not this chat's cells");
    }

    // a chat that must leave the RAM and cannot be saved stays as last saved - growing or whole files
    for (const bool on : {true, false}) {
        const fs::path l = root / (on ? "leave" : "leave_whole");
        conv::StoreConfig lc = kv_cfg(l);
        lc.append = on;
        bool full = false;
        std::atomic<bool> hold{false};
        lc.io_tap = [&](bool write) {
            if (write && full) throw std::runtime_error("the disk is full");
            while (hold) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        };
        lc.keep = 1;
        conv::Store x(s, mem, lc);
        conv::Record* q = x.create(1, err);
        feed(s, x, *q, 300, 1);
        CHECK(x.save(*q, err), "%s", err.c_str());
        feed(s, x, *q, 40, 2);
        conv::Record* young = x.create(2, err);
        feed(s, x, *young, 20, 3);
        x.touch(*q), x.touch(*young);
        full = true;
        settled(x);
        CHECK(x.records().size() == 2 && q->tier == conv::Tier::file && q->fed.size() == 300 && fs::exists(q->file), "it stays as saved");
        full = false;
        while (q->tier == conv::Tier::file && x.fetch(*q) != conv::IoState::failed) x.wait_io();
        CHECK(x.make_resident(*q, err) && state_of(s, *q, 0, false), "%s", err.c_str());
        // the card is lost while a save is under way: the last one stays
        feed(s, x, *q, 40, 4);
        const fs::path f = q->file;
        hold = true;
        CHECK(x.begin_save(*q, err), "%s", err.c_str());
        std::thread later([&] { std::this_thread::sleep_for(std::chrono::milliseconds(50)); hold = false; });
        x.drop(*q, true);
        later.join();
        x.drop(*young);
        CHECK(fs::exists(f) && back(s, mem, kv_cfg(l)) >= 300, "the file after a lost card");
    }
    {   // due to be written whole, and no room for that: what is new goes onto the file
        conv::StoreConfig rc = kv_cfg(root / "room");
        uint64_t room = UINT64_MAX;
        rc.disk_free = [&] { return room; };
        rc.dir_keep_free = 0;
        conv::Store x(s, mem, rc);
        conv::Record* q = x.create(1, err);
        feed(s, x, *q, 600, 1);
        CHECK(x.save(*q, err), "%s", err.c_str());
        room = 3 << 20;   // (a turn is about 1.5 MB here, the chat 5.8)
        uint64_t most = 0;
        for (int i = 0; i < 12; ++i) {
            feed(s, x, *q, 3, 20 + i);
            const uint64_t b = x.stats().save_bytes;
            CHECK(x.save(*q, err), "%s", err.c_str());
            most = std::max(most, x.stats().save_bytes - b);
        }
        CHECK(most < room && fs::file_size(q->file) > 2 * 636 * 9216 && back(s, mem, kv_cfg(root / "room")) == 636, "%llu", (unsigned long long) most);
        room = UINT64_MAX;
        feed(s, x, *q, 3, 40);
        CHECK(x.save(*q, err) && fs::file_size(q->file) < 2 * 640 * 9216, "whole again once there is room");
    }
    {   // the newest save damaged: the one before it comes back, and the chat goes on from that
        const fs::path g = root / "older";
        fs::create_directories(g);
        std::string b = two;
        b[one.size() + 1000] ^= 1;
        write_file(g / "conv-1.sgcv", b);
        const conv::StoreConfig gc = kv_cfg(g);
        CHECK(back(s, mem, gc) == 900, "the save before");
        conv::Store x(s, mem, gc);
        x.load_dir();
        conv::Record* q = x.records()[0];
        CHECK(q->fed.size() == 933, "the index knows the newest");
        while (q->tier == conv::Tier::file && x.fetch(*q) != conv::IoState::failed) x.wait_io();
        CHECK(q->older && x.make_resident(*q, err) && q->fed.size() == 900, "%s", err.c_str());
        q->older = false;
        feed(s, x, *q, 10, 8);
        CHECK(x.save(*q, err) && back(s, mem, gc) == 910, "%s", err.c_str());
        b[5000] ^= 1;
        write_file(g / "conv-1.sgcv", b);
        CHECK(back(s, mem, gc) == -3 || back(s, mem, gc) == -2, "both damaged");
    }

    // a file of the version before is read, and written new; off: whole files
    const fs::path o = root / "old_format";
    conv::StoreConfig oc = kv_cfg(o);
    oc.append = false;
    {
        conv::Store x(s, mem, oc);
        conv::Record* q = x.create(1, err);
        feed(s, x, *q, 300, 1);
        CHECK(x.save(*q, err) && read_file(one_file(o)).compare(0, 6, "SGCV00") == 0, "off: a whole file");
        feed(s, x, *q, 5, 1);
        was = x.stats().save_bytes;
        CHECK(x.save(*q, err) && x.stats().save_bytes - was > 300 * 9216, "off: whole again");
    }
    for (const bool on : {true, false}) {
        oc.append = on;
        {
            conv::Store x(s, mem, oc);
            x.load_dir();
            conv::Record* q = x.records()[0];
            const int64_t n = (int64_t) q->fed.size();
            while (q->tier == conv::Tier::file) x.fetch(*q), x.wait_io();
            CHECK(x.make_resident(*q, err) && state_of(s, *q, 0, false), "%s", err.c_str());
            feed(s, x, *q, 5, 3);
            CHECK(x.save(*q, err), "%s", err.c_str());
            CHECK((read_file(one_file(o)).compare(0, 8, "SGCVLOG1") == 0) == on, "the other format");
            CHECK(back(s, mem, oc) == n + 5, "after the change of format");
        }
    }
    {   // a turn that goes on from the last end writes one state, not three: the point there is in the file already, and stands for the checkpoint
        const conv::StoreConfig oc = kv_cfg(root / "one");
        uint64_t two[2];
        for (const bool point : {false, true}) {
            fs::remove_all(root / "one");
            conv::Store x(s, mem, oc);
            conv::Record* q = x.create(1, err);
            feed(s, x, *q, 600, 1);
            CHECK(x.save(*q, err), "%s", err.c_str());
            const uint64_t before = x.stats().save_bytes;
            if (point) CHECK(x.keep_point(*q, err), "%s", err.c_str());
            feed(s, x, *q, 6, 2);
            CHECK(x.checkpoint(*q, q->fed, err), "%s", err.c_str());
            feed(s, x, *q, 6, 3);
            CHECK(x.save(*q, err), "%s", err.c_str());
            two[point] = x.stats().save_bytes - before;
            CHECK(q->ckpt_tokens.size() == 606, "in memory the checkpoint is the nearer one");
        }
        CHECK(two[0] - two[1] > 290000, "%llu with the checkpoint, %llu without", (unsigned long long) two[0], (unsigned long long) two[1]);
        CHECK(back(s, mem, oc) == 612, "all of it is there");
        conv::Store x(s, mem, oc);
        x.load_dir();
        conv::Record* q = x.records()[0];
        CHECK(q->ckpt_tokens.size() == 600, "%zu", q->ckpt_tokens.size());
        while (q->tier == conv::Tier::file) x.fetch(*q), x.wait_io();
        CHECK(x.make_resident(*q, err) && x.restore_checkpoint(*q, err, 600) && x.unslide(*q, 600, err) && q->fed.size() == 600 &&
                  state_of(s, *q, 0, false), "back to the point: %s", err.c_str());
        std::vector<int32_t> ids(9000, 5);
        ids[8900] = ids[8950] = 1;   // the message, the reply's opening
        CHECK(conv::message_point(ids, 8898, 8950, 1) == 8898 && conv::message_point(ids, 8800, 8950, 1) == 8900 &&
                  conv::message_point(ids, 0, 8950, 1) == 8900, "where the point stands");
    }
    {   // all of it in plain RAM copies (no K/V window: a park, Store::take_over): only what is new is written from there too
        conv::StoreConfig wc = kv_cfg(root / "ram");
        wc.window_cells = 0, wc.append_verify = true;
        conv::Store x(s, mem, wc);
        conv::Record* q = x.create(1, err);
        feed(s, x, *q, 600, 1);
        CHECK(x.save(*q, err), "%s", err.c_str());
        feed(s, x, *q, 30, 2);
        was = x.stats().save_bytes;
        CHECK(x.park(*q, err) && x.save(*q, err) && x.stats().save_bad == 0 && x.stats().save_bytes - was < first / 3, "%s", err.c_str());
        CHECK(back(s, mem, wc) == 630, "from plain RAM copies");
    }
    // append_verify: what would be left out is as in the file - or is counted
    conv::StoreConfig vc = kv_cfg(root / "verify");
    vc.append_verify = true;
    conv::Store v(s, mem, vc);
    r = v.create(1, err);
    feed(s, v, *r, 600, 1);
    CHECK(v.save(*r, err), "%s", err.c_str());
    feed(s, v, *r, 20, 2);
    const std::string checked = capture_stderr(root, [&] { CHECK(v.save(*r, err) && v.stats().save_bad == 0, "%llu", (unsigned long long) v.stats().save_bad); });
    CHECK(has(checked, "compared, 0 differ") && !has(checked, "VERIFY: 0 pieces"), "%s", checked.c_str());
    static_cast<uint8_t*>(r->views[1].host.base)[5] ^= 1;
    r->dirty = true;
    CHECK(v.save(*r, err) && v.stats().save_bad == 1, "%llu", (unsigned long long) v.stats().save_bad);
}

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
        CHECK(m.rec == r && m.from_ckpt && m.reuse == (conv::log_supported() ? 2 : 3), "it matches at its checkpoint, or the point that stands for it: %lld", (long long) m.reuse);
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
        conv::StoreConfig wc = cfg(d, 10, 10);
        wc.append = false;   // (a file written whole: a growing one has a hash a chunk, growing_files)
        conv::Store st(s, mem, wc);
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
            conv::StoreConfig wc = cfg(d, 10, 10);
            wc.append = false;
            conv::Store st(s, mem, wc);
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

    // a growing file: the save has synced its data before its pointer, so it is whole while the flush still hangs; one
    // checksum a byte - the chunks' hashes, no trailer; a whole file it takes over from goes only after the flush
    if (conv::log_supported()) {
        const fs::path d = root / "flush_grown";
        fs::create_directories(d);
        std::mutex mu;
        std::condition_variable cv;
        bool open = false;
        fs::path whole, grown;
        std::string err;
        {
            conv::StoreConfig wc = cfg(d, 10, 10);
            wc.append = false;
            conv::Store st(s, mem, wc);
            conv::Record* r = st.create(7, err);
            r->fed = {1, 2, 3};
            CHECK(st.save(*r, err), "flush, grown: the whole file (%s)", err.c_str());
            whole = r->file;
        }
        {
            conv::Store st(s, mem, cfg(d, 10, 10));
            st.io()->flush_tap_ = [&] {
                std::unique_lock lk(mu);
                cv.wait(lk, [&] { return open; });
            };
            CHECK(st.load_dir() == 1, "flush, grown: the whole file is read");
            conv::Record* r = st.records()[0];
            CHECK(st.make_resident(*r, err), "flush, grown: back (%s)", err.c_str());
            r->fed.push_back(4), r->dirty = true;
            CHECK(st.save(*r, err), "flush, grown: the new file (%s)", err.c_str());
            grown = r->file;
            CHECK(grown != whole && fs::exists(whole), "flush, grown: the whole file stays until the flush");
            r->fed.push_back(5), r->dirty = true;
            CHECK(st.save(*r, err) && grown == fs::path(r->file), "flush, grown: the append does not wait (%s)", err.c_str());
            const std::string b = read_file(grown);
            CHECK(b.compare(0, 8, conv::kLogMagic, 8) == 0 && b.find(std::string(conv::kTrailerMark, 8)) == std::string::npos, "flush, grown: no trailer");
            conv::LogFile f;
            conv::LogCommit c;
            CHECK(f.open(grown.string(), false) && conv::log_open(f, c, err) && c.seq == 2 && c.end == f.size(), "flush, grown: the last save reads (%s)", err.c_str());
            {
                std::lock_guard lk(mu);
                open = true;
            }
            cv.notify_all();
        }
        CHECK(!fs::exists(whole) && fs::exists(grown), "flush, grown: then the whole file goes");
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

#ifndef _WIN32
    growing_files(root);
#endif
    points_by_card(root);

    fs::remove_all(root);
    std::printf("store_test: %s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
