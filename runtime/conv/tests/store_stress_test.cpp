// runtime/conv/tests/store_stress_test.cpp - hunt-store-143: a random stress of conv::Store (runtime/conv/src/store.cpp)
// over a toy model - a seeded random mix of open (create, two chats with one beginning over the same tokens, a shared
// opening kept as a root and mounted, a fork), extend (a prompt then a reply, a checkpoint at the turn's start, restore
// points), edit an earlier turn (restore_checkpoint + unslide, then another way on), park and restore (the three tiers),
// card and RAM limits that rise and fall (the seat's card room, the RAM free, give_card, the window moving, a shortfall,
// a busy chat no limit may move), a slow or failing disk (SessionIo's tap), and a stop and a new start on the same
// folder (save, the store ends, a new store loads the dir).
// After every step: a restored state equals a fresh read of the same tokens (state_of), no cell is counted twice or
// leaked (the seat's live bytes equal what the records hold, a release of memory that is not live fails), and no record
// nobody can free (the seed ends with every record dropped and the seat whole).
// The suite runs a fixed set of seeds under 20 s; off the suite: --seeds N [--start K] runs N seeds from K and prints
// the seed on a failure.  CPU only: a counting malloc-backed PartMemory, no GPU, no engine.
#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#define TEST_GETPID() _getpid()
#else
#include <unistd.h>
#define TEST_GETPID() ::getpid()
#endif

#ifndef STRESS_TEST_DIR
#define STRESS_TEST_DIR "store_stress_test_files"
#endif

namespace fs = std::filesystem;
using namespace saguaro;
using Clock = std::chrono::steady_clock;

static int fails = 0;
static uint64_t g_seed = 0;
static int g_op = 0;
static const char* g_op_name = "";

#define CHECK(c, ...)                                                                             \
    do {                                                                                         \
        if (!(c)) {                                                                              \
            ++fails;                                                                             \
            std::fprintf(stderr, "FAIL seed=%llu op=%d (%s): %s: ", (unsigned long long) g_seed, \
                         g_op, g_op_name, #c);                                                    \
            std::fprintf(stderr, __VA_ARGS__);                                                    \
            std::fprintf(stderr, "\n");                                                           \
        }                                                                                        \
    } while (0)

namespace {

// The seat: every region with its size, what is live counted.  dev_cap: the card room (dev >= 0) - a limit that
// rises and falls; past it an allocation is refused, as a full card refuses one.
struct Seat : mem::PartMemory {
    std::map<void*, std::pair<size_t, int>> live;
    int64_t live_bytes = 0, dev_bytes = 0;
    int64_t dev_cap = INT64_MAX;
    int double_free = 0;

    void* alloc(int dev, size_t bytes) override {
        if (dev >= 0 && dev_bytes + (int64_t) bytes > dev_cap) return nullptr;
        void* p = std::calloc(bytes ? bytes : 1, 1);
        if (!p) return nullptr;
        live[p] = {bytes, dev};
        live_bytes += (int64_t) bytes;
        if (dev >= 0) dev_bytes += (int64_t) bytes;
        return p;
    }
    void release(void* p, int /*dev*/) override {
        const auto it = live.find(p);
        if (it == live.end()) {
            ++double_free;
            std::fprintf(stderr, "FAIL seed=%llu: a release of memory that is not live\n", (unsigned long long) g_seed);
            ++fails;
            return;
        }
        live_bytes -= (int64_t) it->second.first;
        if (it->second.second >= 0) dev_bytes -= (int64_t) it->second.first;
        live.erase(it);
    }
    bool copy(void* d, int, const void* s, int, size_t n) override {
        std::memcpy(d, s, n);
        return true;
    }
    bool device_backed() const override { return false; }
    void mem_info(int, size_t* f, size_t* t) override { *f = 0; *t = 0; }
    const char* name() const override { return "stress seat"; }
};

// ---- the toy model: a fixed part, a windowed K/V, a host-only part, and (some variants) a pinned host part

struct Toy {
    model::ModelSpec spec;
    int64_t unit = 1;
};

Toy toy_spec(int variant) {
    model::ModelSpec s;
    s.info.family = "stress";
    s.info.name = "toy_store_stress";
    model::StatePart fix;
    fix.name = "fix";
    fix.tiers = model::Tier::vram;
    fix.fixed_bytes = 1024 + (size_t) (variant % 3) * 1536;
    s.state.push_back(fix);
    model::StatePart kv;
    kv.name = "kv";
    kv.tiers = model::Tier::both;
    // (16 KiB: a file that grows goes on from whole chunks of 256 KiB, kLogChunk; the small ones never fill one)
    kv.bytes_per_cell = variant % 4 == 1 ? 16384 : (variant % 2) ? 256 : 64;
    kv.blocks = (variant / 2) % 2 ? 2 : 1;
    kv.unit = (variant / 4) % 2 ? 16 : 1;
    s.state.push_back(kv);
    model::StatePart hkv;
    hkv.name = "hkv";
    hkv.tiers = model::Tier::host;
    hkv.bytes_per_cell = 32 + (size_t) (variant % 3) * 32;
    s.state.push_back(hkv);
    if (variant % 4 == 3) {
        model::StatePart pin;
        pin.name = "pin";
        pin.tiers = model::Tier::host;
        pin.bytes_per_cell = 48;
        pin.unit = 8;
        pin.pinned = true;
        s.state.push_back(pin);
    }
    Toy t;
    t.spec = s;
    for (const model::StatePart& p : s.state) t.unit = std::max(t.unit, (int64_t) std::max(1, p.unit));
    return t;
}

uint8_t mix(uint64_t a, uint64_t b, uint64_t c) {
    uint64_t h = (a * 0x9E3779B97F4A7C15ull ^ b) * 0xC2B2AE3D27D4EB4Full ^ c;
    return (uint8_t) ((h * 0x165667B19E3779F9ull) >> 40);
}

// Every byte the record's tokens make, as store_test's state_of has it: a fixed part a function of all of them, a
// per-cell position's a function of the token there and the position.  `put` writes it, else it is compared - a
// state that equals a fresh read of the same tokens passes, anything else fails.
bool state_of(const Toy& t, conv::Record& r, int64_t from, bool put) {
    if (!put && r.fed.empty()) return true;   // (a new chat has no state yet)
    bool same = true;
    const auto& s = t.spec;
    auto cell = [&](void* at, size_t n, uint64_t a, uint64_t b) {
        auto* p = static_cast<uint8_t*>(at);
        for (size_t x = 0; x < n; ++x)
            if (const uint8_t v = mix(a, b, x); put) p[x] = v;
            else if (p[x] != v) same = false;
    };
    uint64_t all = 7;
    for (const int32_t tok : r.fed) all = all * 31 + (uint64_t) tok;
    for (size_t i = 0; i < s.state.size(); ++i) {
        const model::StatePart& p = s.state[i];
        if (i >= r.views.size()) {
            same = false;
            continue;
        }
        const model::PartView& v = r.views[i];
        if (!p.bytes_per_cell) {
            const model::PartRegion& reg = p.tiers == model::Tier::host ? v.host : v.vram;
            if (!reg.base) same = false;
            else cell(reg.base, p.fixed_bytes, all, i);
            continue;
        }
        const size_t runs = std::max<uint64_t>(1, (uint64_t) p.blocks);
        const size_t rb = (size_t) (p.bytes_per_cell / runs);
        for (size_t k = 0; k < runs; ++k)
            for (int64_t c = from; c < (int64_t) r.fed.size(); ++c) {
                const bool host = p.tiers == model::Tier::host || c < v.split;
                const model::PartRegion& reg = host ? v.host : v.vram;
                if (!reg.base) {
                    same = false;
                    continue;
                }
                const int64_t at = host ? c : c - v.split;
                cell(static_cast<uint8_t*>(reg.base) + (size_t) (k * reg.stride() + at) * rb, rb,
                     (uint64_t) r.fed[(size_t) c] * 4096 + (uint64_t) c, i * 16 + k);
            }
    }
    return same;
}

// The host marks a chat busy before it is opened, read or stepped: what makes room for another then leaves it alone.
struct Busy {
    conv::Record* r;
    explicit Busy(conv::Record* x) : r(x) { if (r) r->busy = true; }
    ~Busy() { if (r) r->busy = false; }
    Busy(const Busy&) = delete;
};

struct Run {
    uint64_t seed;
    std::mt19937_64 rng;
    Seat seat;
    Toy toy;
    fs::path dir;

    std::atomic<bool> disk_fail{false}, disk_slow{false}, hold_disk{false};   // (hold_disk: a write waits until it is over)
    std::atomic<uint64_t> tap_n{0};
    uint64_t ram_free = 1ull << 40;
    bool shortfall_arm = false;

    conv::StoreConfig cfg;
    std::unique_ptr<conv::Store> st;   // (last: it goes before the config and the tap's state)

    struct Chat {
        int64_t hint = 0;
        std::vector<int32_t> fed;
        bool in_sync = true;   // the state equals a fresh read of fed (the test's own figure of it)
    };
    std::vector<Chat> chats;
    int64_t next_hint = 1;

    Run(uint64_t seed_, const fs::path& root) : seed(seed_), rng(seed_ * 0x9E3779B97F4A7C15ull + 0x5DEECE66Dull + 13), toy(toy_spec((int) (seed_ % 8))) {
        dir = root / ("seed-" + std::to_string(seed));
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir, ec);
    }

    // ---- the config: the toy's limits, some of them moving with the seed (and again at a new start)

    void pick_window(uint64_t x) {
        // 0 (no window), or a window past two units: a smaller window's slide rounds its new split down onto the
        // unit the window already stands on, the shift falls to 0 and the slide's loop turns for ever - the slide
        // edge test pins that configuration apart (a window of one unit slides once, then hangs on the next grow).
        const int64_t w = (int64_t) (x % 3);
        cfg.window_cells = w == 0 ? 0 : std::min<int64_t>(2 * toy.unit + (int64_t) (x % 5) * 16, cfg.max_cells - 1);
        cfg.window_floor = cfg.window_cells ? std::max<int64_t>(1, toy.unit) : 0;
    }

    // a bound that a few chats of this toy pass
    uint64_t ram_bound() const { return toy.spec.state[1].bytes_per_cell > 1024 ? 8ull << 20 : 1ull << 20; }

    void make_cfg() {
        conv::StoreConfig c;
        c.initial_cells = std::vector<int64_t>{8, 16, 64}[seed % 3];
        c.max_cells = std::vector<int64_t>{64, 128, 256}[(seed / 3) % 3];
        c.initial_cells = std::min(c.initial_cells, c.max_cells);
        c.resident = 1 + seed % 3;
        c.keep = 4 + (seed / 5) % 60;
        c.dir = dir.string();
        c.identity = "store_stress_toy";
        c.host_step_cells = 16 + (seed % 3) * 16;
        c.point_every = (seed / 11) % 2 ? 0 : 4 + (seed % 3) * 4;
        c.append = (seed / 13) % 2 == 0;
        c.append_spare = (seed % 2) ? (1ull << 20) : 0;
        c.disk_free = [] { return 1ull << 40; };
        c.dir_keep_free = 0;
        c.readers = 2;
        c.keep_bytes = (seed / 17) % 2 ? ram_bound() : 0;
        if (c.keep_bytes) {
            c.host_free = [this] { return ram_free; };
            c.host_give = [](uint64_t) { return 0; };
        }
        c.io_tap = [this](bool write) {
            const uint64_t n = tap_n.fetch_add(1);
            while (write && hold_disk.load()) std::this_thread::sleep_for(std::chrono::microseconds(200));
            if (write && disk_fail.load()) throw std::runtime_error("the disk is full");
            if (disk_slow.load() && n % 4 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        };
        c.shortfall = [this](int, size_t) { return shortfall_arm ? 1 : 0; };
        c.recent_split = (seed / 19) % 2 == 0;
        c.clock = [] { return Clock::time_point{} + std::chrono::seconds(10000); };
        c.recent_s = config::kRecentS;
        cfg = c;
        pick_window(seed);
    }

    // a new start on the same folder: the folder, the model and the context stay; the limits rise or fall
    void reconfigure() {
        cfg.resident = 1 + rng() % 4;
        cfg.keep = 2 + rng() % 20;
        cfg.initial_cells = std::min<int64_t>(std::vector<int64_t>{8, 16, 64}[rng() % 3], cfg.max_cells);
        cfg.point_every = (rng() % 2) ? 0 : 4 + (rng() % 3) * 4;
        cfg.append = rng() % 2 == 0;
        cfg.append_spare = (rng() % 2) ? (1ull << 20) : 0;
        cfg.keep_bytes = (rng() % 2) ? ram_bound() : 0;
        cfg.host_free = cfg.keep_bytes ? std::function<uint64_t()>{[this] { return ram_free; }} : nullptr;
        cfg.host_give = cfg.keep_bytes ? std::function<uint64_t(uint64_t)>{[](uint64_t) { return 0; }} : nullptr;
        cfg.recent_split = rng() % 2 == 0;
        pick_window(rng());
    }

    // ---- the chats and their records

    conv::Record* find(int64_t hint) {
        for (conv::Record* r : st->records())
            if (!r->root && r->hint == hint) return r;
        return nullptr;
    }

    // a chat's record back onto the cards (its file read, its parked bytes copied); false: it could not come
    bool bring(conv::Record* r) {
        std::string err;
        return r && st->make_resident(*r, err);
    }

    void sync_chats() {
        std::vector<Chat> kept;
        for (Chat& c : chats)
            if (find(c.hint)) kept.push_back(c);
        chats = std::move(kept);
    }

    // grow a chat to `need` tokens: the cells ensured, the tokens fed (the host's job after a read or a step),
    // the state the model would have written there.  false: the memory is short - the chat stays as it is.
    bool grow_to(conv::Record& r, Chat& c, int64_t need) {
        std::string err;
        const int64_t from = (int64_t) r.fed.size();
        if (!st->ensure_cells(r, need, err)) return false;
        while ((int64_t) r.fed.size() < need) r.fed.push_back((int32_t) (1 + rng() % 30000));
        CHECK(state_of(toy, r, from, true), "the bytes the new tokens make");
        c.fed = r.fed;
        return true;
    }

    // ---- the operations

    void op_twins() {   // two chats with one beginning: the same tokens opened twice
        std::string err;
        const int64_t h1 = next_hint++, h2 = next_hint++;
        conv::Record* a = st->create(h1, err);
        if (!a) return;
        a->busy = true;
        conv::Record* b = st->create(h2, err);
        if (!b) return a->busy = false, st->drop(*a);
        b->busy = true;
        const int n = 4 + (int) (rng() % 12);
        std::vector<int32_t> opening((size_t) n);
        for (int32_t& t : opening) t = (int32_t) (1 + rng() % 30000);
        for (conv::Record* x : {a, b}) {
            if (!st->ensure_cells(*x, n, err)) {
                a->busy = b->busy = false;
                st->drop(*a), st->drop(*b);
                return;
            }
            x->fed = opening;
            CHECK(state_of(toy, *x, 0, true), "the opening's bytes");
        }
        a->busy = b->busy = false;
        chats.push_back({h1, opening, true});
        chats.push_back({h2, opening, true});
    }

    void op_open() {
        sync_chats();
        while (chats.size() >= 12) {
            if (conv::Record* r = find(chats.front().hint)) st->drop(*r);
            chats.erase(chats.begin());
        }
        std::string err;
        const int kind = (int) (rng() % 10);
        if (kind < 4) {
            conv::Record* r = st->create(next_hint++, err);
            if (r) chats.push_back({r->hint, {}, true});
            return;
        }
        if (kind < 6) return op_twins();
        if (kind < 8) {   // a shared opening: a chat's state kept as a root, a new chat mounts it and reads on
            conv::Record* a = mature();
            if (!a) return;
            if (!st->save_root(*a, err)) return;
            std::vector<int32_t> prompt = a->fed;
            CHECK(st->find_root([&] { auto p = prompt; p.push_back(1); return p; }()) != nullptr, "the prompt that starts with the shared opening finds it");
            prompt.push_back((int32_t) (1 + rng() % 30000));
            const int64_t h2 = next_hint++;
            conv::Record* b = st->create(h2, err);   // (first, as the host does: its room may take a root)
            if (!b) return;
            const Busy at_work(b);
            chats.push_back({h2, {}, true});
            conv::Record* root = st->find_root(prompt);
            if (!root) return;
            while (root->tier == conv::Tier::file) {
                if (st->fetch(*root) == conv::IoState::failed) return;
                st->wait_io();
            }
            if (!st->mount_root(*b, *root, err)) return;   // (a root that cannot be mounted: the chat reads anew)
            CHECK(b->fed == root->fed, "the mounted chat starts at the shared opening");
            CHECK(state_of(toy, *b, 0, false), "the mounted state is a fresh read of the opening's tokens");
            chats.back().fed = b->fed;
            return;
        }
        {   // a fork: another chat's history stays its own
            conv::Record* a = mature();
            if (!a) return;
            std::vector<int64_t> at;
            if (!a->ckpt_tokens.empty()) at.push_back((int64_t) a->ckpt_tokens.size());
            for (const conv::Point& q : a->points)
                if (q.pos > 0 && q.pos <= (int64_t) a->fed.size()) at.push_back(q.pos);
            if (at.empty()) return;
            const int64_t pos = at[rng() % at.size()];
            const int64_t h2 = next_hint++;
            std::string err;
            conv::Record* x = st->fork(*a, pos, h2, err);
            if (!x) return;   // (no point at pos any more: thinned)
            CHECK(x->fed.size() == (size_t) pos, "the fork holds the opening: %zu of %lld", x->fed.size(), (long long) pos);
            CHECK(state_of(toy, *x, 0, false), "the fork's state is a fresh read of the opening");
            chats.push_back({h2, x->fed, true});
            return;
        }
    }

    // a chat mature enough to open from: at least 8 tokens, on the cards, room to go on
    conv::Record* mature() {
        for (int attempt = 0; attempt < 4; ++attempt) {
            if (chats.empty()) return nullptr;
            Chat& c = chats[rng() % chats.size()];
            conv::Record* r = find(c.hint);
            if (!r) return nullptr;
            if (!c.in_sync || r->fed.size() < 8 || (int64_t) r->fed.size() + 2 >= cfg.max_cells) continue;
            if (!bring(r)) return nullptr;
            return r;
        }
        return nullptr;
    }

    void op_extend() {
        if (chats.empty()) return;
        Chat& c = chats[rng() % chats.size()];
        conv::Record* r = find(c.hint);
        if (!r) return;
        if (!bring(r)) return;
        const Busy at_work(r);
        const int64_t cap = cfg.max_cells - 4;
        if ((int64_t) c.fed.size() >= cap) return;
        int n1 = std::min<int>(1 + (int) (rng() % 12), (int) (cap - (int64_t) c.fed.size()));
        int n2 = (int) (rng() % 2) ? std::min<int>(1 + (int) (rng() % 6), (int) (cap - (int64_t) c.fed.size() - n1)) : 0;
        if (n1 + n2 <= 0) return;
        if (!grow_to(*r, c, (int64_t) c.fed.size() + n1)) return;
        if (n2 && (rng() % 2)) {   // the turn's start: the checkpoint the reply goes on from
            std::string err;
            (void) st->checkpoint(*r, r->fed, err);
        }
        if (n2) grow_to(*r, c, (int64_t) c.fed.size() + n2);
        if (cfg.point_every > 0 && (rng() % 2)) {
            std::string err;
            (void) st->keep_point(*r, err);
        }
        r->dirty = true;
    }

    void op_edit() {   // an earlier turn edited: back to a checkpoint or a point, then another way on
        if (chats.empty()) return;
        for (int attempt = 0; attempt < 4; ++attempt) {
            if (chats.empty()) return;
            Chat& c = chats[rng() % chats.size()];
            conv::Record* r = find(c.hint);
            if (!r) return;
            if (!c.in_sync || !bring(r)) return;
            std::vector<int64_t> at;
            if (!r->ckpt_tokens.empty()) at.push_back((int64_t) r->ckpt_tokens.size());
            for (const conv::Point& q : r->points)
                if (q.pos > 0 && q.pos < (int64_t) r->fed.size()) at.push_back(q.pos);
            if (at.empty()) return;
            const int64_t pos = at[rng() % at.size()];
            std::string err;
            const Busy at_work(r);
            if (!st->restore_checkpoint(*r, err, pos)) return;
            CHECK(st->unslide(*r, pos, err), "the window comes back over the edit: %s", err.c_str());
            CHECK((int64_t) r->fed.size() == pos, "the edit rolls the chat back: %zu of %lld", r->fed.size(), (long long) pos);
            CHECK(state_of(toy, *r, 0, false), "the edited chat's state is a fresh read of its tokens");
            c.fed.assign(r->fed.begin(), r->fed.end());
            // the edited way on (a chat that fills the context is kept in its file and not served after a new start)
            grow_to(*r, c, std::min(pos + 1 + (int64_t) (rng() % 12), cfg.max_cells - 1));
            return;
        }
    }

    void op_park() {
        if (chats.empty()) return;
        Chat& c = chats[rng() % chats.size()];
        conv::Record* r = find(c.hint);
        if (!r || r->tier != conv::Tier::device || !c.in_sync) return;
        std::string err;
        if (st->park(*r, err)) CHECK(r->tier == conv::Tier::host, "a parked chat is on the host tier");
    }

    void op_restore() {
        if (chats.empty()) return;
        Chat& c = chats[rng() % chats.size()];
        conv::Record* r = find(c.hint);
        if (!r || r->tier == conv::Tier::device) return;
        std::string err;
        if (!st->make_resident(*r, err)) return;   // (short of memory: it stays where it is)
        CHECK(r->tier == conv::Tier::device, "the chat is back on the cards");
        CHECK(r->fed == c.fed, "the restored chat holds its tokens");
        CHECK(state_of(toy, *r, 0, false), "the restored state is a fresh read of the same tokens");
    }

    void op_save() {
        if (chats.empty()) return;
        Chat& c = chats[rng() % chats.size()];
        conv::Record* r = find(c.hint);
        if (!r || r->tier == conv::Tier::file || !c.in_sync) return;
        std::string err;
        CHECK(st->save(*r, err), "the chat saves: %s", err.c_str());
        CHECK(!r->dirty, "a saved chat is clean");
    }

    void op_limits() {
        std::string err;
        const int pick = (int) (rng() % 7);
        if (pick == 0)
            ram_free = (rng() % 2) ? (1ull << 40) : (1ull << 14);   // the RAM free rises and falls
        else if (pick == 1)
            seat.dev_cap = (rng() % 2) ? INT64_MAX : (int64_t) (ram_bound() + rng() % ram_bound());   // the card room
        else if (pick == 2)
            (void) st->give_card();   // the longest idle chat leaves the cards for a read or a step
        else if (pick == 3 && cfg.window_cells) {
            int64_t w = std::max<int64_t>(2 * toy.unit, 8 + (int64_t) (rng() % 64));
            w = std::min(w, cfg.max_cells - 1);
            if (w != cfg.window_cells && st->resize_window(w, err)) {   // (soft: a record that cannot move stays)
                for (conv::Record* r : st->records()) {
                    if (r->tier != conv::Tier::device || r->busy) continue;
                    for (size_t i = 0; i < toy.spec.state.size(); ++i)
                        if (toy.spec.state[i].bytes_per_cell && toy.spec.state[i].tiers == model::Tier::both)
                            CHECK(r->views[i].vram.cells <= w, "an idle chat keeps at most the window: %lld of %lld",
                                  (long long) r->views[i].vram.cells, (long long) w);
                }
            }
        } else if (pick == 4) {   // a card short: a new chat's admission parks the idle ones first
            shortfall_arm = true;
            std::string e2;
            (void) st->create(next_hint++, e2);   // (refused or taken: either is fine - the idle ones parked)
            shortfall_arm = false;
        } else if (pick == 6) {   // a busy chat: no limit moves it
            conv::Record* r = nullptr;
            for (conv::Record* x : st->records())
                if (x->tier == conv::Tier::device && !x->busy && !x->root) r = x;
            if (r) {
                std::vector<int64_t> cells;
                for (const model::PartView& v : r->views) cells.push_back(v.vram.cells);
                r->busy = true;
                st->settle();
                CHECK(r->tier == conv::Tier::device, "a busy chat does not park");
                (void) st->give_card();
                CHECK(r->tier == conv::Tier::device, "a busy chat does not leave the cards");
                if (cfg.window_cells) {
                    int64_t w = std::max<int64_t>(2 * toy.unit, 8);
                    if (w == cfg.window_cells) w = std::min(cfg.max_cells - 1, w + 16);
                    if (w != cfg.window_cells) {
                        (void) st->resize_window(w, err);   // (soft: a busy chat keeps what it has either way)
                        std::vector<int64_t> after;
                        for (const model::PartView& v : r->views) after.push_back(v.vram.cells);
                        CHECK(cells == after, "a busy chat keeps the window it has");
                    }
                }
                r->busy = false;
            }
        }
        st->settle();
        st->wait_io();
        sync_chats();
    }

    void op_disk() {
        const int pick = (int) (rng() % 4);
        if (pick == 3) {
            disk_slow.store(!disk_slow.load());
            return;
        }
        disk_fail.store(pick == 0);
        disk_slow.store(false);
        if (pick < 2) {   // a save the disk refuses, and the one with the disk back
            conv::Record* r = nullptr;
            for (conv::Record* x : st->records())
                if (x->tier != conv::Tier::file && !x->busy && !x->root) r = x;
            if (r) {
                r->dirty = true;
                std::string err;
                const bool ok = st->save(*r, err);
                if (pick == 0) {
                    CHECK(!ok, "a save the disk refuses fails");
                    CHECK(r->dirty, "the refused chat stays as it is");
                } else {
                    CHECK(ok, "the save with the disk back goes: %s", err.c_str());
                }
                if (r->tier == conv::Tier::device)
                    CHECK(state_of(toy, *r, 0, false), "the refused save leaves the state alone");
            }
        }
        disk_fail.store(false);
        disk_slow.store(false);
        st->wait_io();
    }

    void op_match() {
        if (chats.empty()) return;
        Chat& c = chats[rng() % chats.size()];
        conv::Record* r = find(c.hint);
        if (!r || r->busy || c.fed.size() < 2) return;
        std::vector<int32_t> prompt = c.fed;   // a true continuation: the chat's whole history, then new tokens
        prompt.push_back((int32_t) (1 + rng() % 30000));
        if (rng() % 2) prompt.push_back((int32_t) (1 + rng() % 30000));
        const conv::Match m = st->match(prompt, c.hint);
        CHECK(m.rec == r, "the continuation matches the chat it goes on from");
        if (m.rec == r) CHECK(m.reuse == (int64_t) c.fed.size(), "it matches at the chat's whole history: %lld of %zu",
                              (long long) m.reuse, c.fed.size());
        // a prompt no chat continues matches nothing (the tokens are drawn from 30000: a chance prefix is negligible)
        std::vector<int32_t> cold(8 + (int64_t) (rng() % 8));
        for (int32_t& t : cold) t = (int32_t) (1 + rng() % 30000);
        CHECK(st->match(cold, 0).rec == nullptr, "a prompt that continues no chat matches none");
    }

    void op_drop() {
        if (chats.empty()) return;
        Chat& c = chats[rng() % chats.size()];
        if (conv::Record* r = find(c.hint)) st->drop(*r);
        sync_chats();
    }

    void op_drop_unsafe() {   // non-finite logits in one chat: what may hold the poison leaves
        if (chats.empty()) return;
        conv::Record* r = nullptr;
        for (conv::Record* x : st->records())
            if (!x->root && x->tier != conv::Tier::file) r = x;
        if (!r) return;
        r->busy = true;
        st->drop_unsafe();
        CHECK(r->tainted, "the chat at work is kept to go when its reply ends");
        CHECK(find(r->hint) == r, "the chat at work stays until its reply ends");
        r->busy = false;
        st->drop(*r);   // (its reply ended: the host drops it)
        sync_chats();
    }

    void op_restart() {   // a stop and a new start on the same folder
        disk_fail.store(false);
        disk_slow.store(false);
        seat.dev_cap = INT64_MAX;   // (the round trip is about the folder, not about a short card)
        ram_free = 1ull << 40;
        st->wait_io();
        for (Chat& c : chats)
            if (conv::Record* r = find(c.hint)) {
                std::string err;
                (void) st->save(*r, err);
            }
        st->save_all(false);
        st->wait_io();
        settle_dir();
        struct Expected {
            int64_t hint;
            std::vector<int32_t> fed;
        };
        std::vector<Expected> expected;
        for (Chat& c : chats)
            if (!c.fed.empty()) expected.push_back({c.hint, c.fed});
        struct Pre {
            bool exists = false;
            size_t fed = 0;
            int tier = -1;
            std::string file;
            bool file_exists = false;
            int64_t id = -1;
            uint64_t stamp = 0;
            int64_t commit = -1;
        };
        std::vector<Pre> pre;
        for (const Expected& e : expected) {
            Pre p;
            if (conv::Record* r = find(e.hint)) {
                p.exists = true;
                p.fed = r->fed.size();
                p.tier = (int) r->tier;
                p.file = r->file;
                p.id = r->id;
                p.stamp = r->stamp;
                p.commit = r->commit;
                std::error_code ec;
                p.file_exists = !r->file.empty() && fs::exists(r->file, ec);
            }
            pre.push_back(p);
        }
        if (getenv("STRESS_DEBUG"))
            for (size_t ei = 0; ei < expected.size(); ++ei) {
                const Pre& p = pre[ei];
                std::fprintf(stderr, "[dbg] pre hint %lld fed %zu: record %s id %lld stamp %llu commit %lld tier %d file %s on disk %s\n",
                             (long long) expected[ei].hint, p.fed, p.exists ? "yes" : "NO", (long long) p.id,
                             (unsigned long long) p.stamp, (long long) p.commit, p.tier,
                             p.file.empty() ? "(none)" : fs::path(p.file).filename().string().c_str(),
                             p.file_exists ? "yes" : "NO");
            }
        st.reset();
        CHECK(seat.live_bytes == 0, "the store that ended leaks no memory (%lld bytes live)", (long long) seat.live_bytes);
        CHECK(seat.double_free == 0, "the store that ended frees no cell twice");
        reconfigure();
        st = std::make_unique<conv::Store>(toy.spec, seat, cfg);
        st->load_dir();
        if (getenv("STRESS_DEBUG"))
            for (conv::Record* x : st->records())
                std::fprintf(stderr, "[dbg] indexed: hint %lld fed %zu tier %d file %s\n", (long long) x->hint,
                             x->fed.size(), (int) x->tier, fs::path(x->file).filename().string().c_str());
        for (size_t ei = 0; ei < expected.size(); ++ei) {
            const Expected& e = expected[ei];
            conv::Record* r = nullptr;
            for (conv::Record* x : st->records())
                if (!x->root && x->hint == e.hint && (!r || x->fed == e.fed)) r = x;
            if (!r) {
                const Pre& p = pre[ei];
                std::fprintf(stderr, "[dbg] hint %lld before reset: record %s id %lld stamp %llu commit %lld fed %zu tier %d file %s on disk: %s\n",
                             (long long) e.hint, p.exists ? "yes" : "NO", (long long) p.id, (unsigned long long) p.stamp,
                             (long long) p.commit, p.fed, p.tier,
                             p.file.empty() ? "(none)" : fs::path(p.file).filename().string().c_str(),
                             p.file_exists ? "yes" : "NO");
                CHECK(false, "the chat of %lld tokens is not in the folder after the restart (hint %lld)",
                      (long long) e.fed.size(), (long long) e.hint);
                continue;
            }
            CHECK(r->fed == e.fed, "the restarted chat holds its tokens (hint %lld): its file has %zu, the test fed %zu",
                  (long long) e.hint, r->fed.size(), e.fed.size());
            std::string err;
            if (!st->make_resident(*r, err)) {
                CHECK(false, "the restarted chat comes back (hint %lld): %s", (long long) e.hint, err.c_str());
                continue;
            }
            CHECK(state_of(toy, *r, 0, false), "the restarted chat's state is a fresh read of its tokens");
        }
        sync_chats();
    }

    // the folder settles: the files a save replaced leave once the new one is on the disk (the flush is async)
    void settle_dir() {
        int last = -1, stable = 0;
        for (int i = 0; i < 150 && stable < 5; ++i) {
            std::error_code ec;
            int n = 0;
            for (const auto& e : fs::directory_iterator(dir, ec))
                if (e.path().extension() == ".sgcv") ++n;
            stable = n == last ? stable + 1 : 0;
            last = n;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }

    // ---- what holds after every step

    void check_state() {
        for (Chat& c : chats) {
            conv::Record* r = find(c.hint);
            if (!r) continue;   // gone: sync_chats takes it out
            CHECK(r->fed == c.fed, "chat %lld holds the tokens the test fed it", (long long) c.hint);
            if (c.in_sync && r->tier == conv::Tier::device)
                CHECK(state_of(toy, *r, 0, false), "chat %lld's state is a fresh read of its tokens", (long long) c.hint);
        }
    }

    // every cell accounted for: the seat's live bytes are what the records hold - a cell counted twice (two records
    // over one region) or leaked (the seat holds what no record does) shows here; a double free shows in the seat
    void check_accounting() {
        uint64_t held = 0;
        for (conv::Record* r : st->records()) {
            if (r->tier == conv::Tier::device) {
                for (size_t i = 0; i < toy.spec.state.size() && i < r->views.size(); ++i) {
                    const bool host_part = toy.spec.state[i].tiers == model::Tier::host;
                    const model::PartRegion& g = host_part ? r->views[i].host : r->views[i].vram;
                    held += g.base ? g.bytes : 0;
                    if (!host_part) held += r->views[i].host.base ? r->views[i].host.bytes : 0;
                }
            } else if (r->tier == conv::Tier::host) {
                for (const model::PartRegion& k : r->kept) held += k.base ? k.bytes : 0;
            }
        }
        CHECK(seat.live_bytes == (int64_t) held, "every cell accounted: the seat holds %lld bytes, the records %llu",
              (long long) seat.live_bytes, (unsigned long long) held);
        CHECK(seat.double_free == 0, "no cell freed twice");
    }

    void run_all() {
        make_cfg();
        st = std::make_unique<conv::Store>(toy.spec, seat, cfg);
        const int base = fails;
        const int ops = 100 + (int) (rng() % 100);
        for (int k = 0; k < ops && fails == base; ++k) {
            ++g_op;
            const int x = (int) (rng() % 100);
            if (x < 14) {
                g_op_name = "open";
                op_open();
            } else if (x < 44) {
                g_op_name = "extend";
                op_extend();
            } else if (x < 56) {
                g_op_name = "edit";
                op_edit();
            } else if (x < 63) {
                g_op_name = "park";
                op_park();
            } else if (x < 70) {
                g_op_name = "restore";
                op_restore();
            } else if (x < 76) {
                g_op_name = "save";
                op_save();
            } else if (x < 84) {
                g_op_name = "limits";
                op_limits();
            } else if (x < 88) {
                g_op_name = "disk";
                op_disk();
            } else if (x < 93) {
                g_op_name = "match";
                op_match();
            } else if (x < 96) {
                g_op_name = "drop";
                op_drop();
            } else if (x < 98) {
                g_op_name = "drop_unsafe";
                op_drop_unsafe();
            } else {
                g_op_name = "restart";
                op_restart();
            }
            check_state();
            check_accounting();
        }
        if (fails != base) {   // (its folder stays as the failure found it)
            std::error_code ec;
            for (const auto& e : fs::directory_iterator(dir, ec))
                std::fprintf(stderr, "  %s: %llu bytes\n", e.path().filename().c_str(),
                             (unsigned long long) fs::file_size(e.path(), ec));
            return;
        }
        // two chats that hold the same tokens, saved in one go as at an exit (the second queued before the first one's file
        // stands): each has a file of its own after the new start.  A chat before them moves their ids and stamps along.
        g_op_name = "twins, restart";
        disk_fail.store(false);
        disk_slow.store(false);
        seat.dev_cap = INT64_MAX;
        ram_free = 1ull << 40;
        while (!chats.empty()) {
            if (conv::Record* r = find(chats.front().hint)) st->drop(*r);
            chats.erase(chats.begin());
        }
        for (int k = 0; k < 6 && fails == base; ++k) {
            std::string err;
            if (k % 2)
                if (conv::Record* r = st->create(next_hint++, err)) chats.push_back({r->hint, {}, true});
            if (k % 3 == 1 && !chats.empty())
                if (conv::Record* r = find(chats.back().hint)) st->touch(*r);
            op_twins();
            for (conv::Record* r : st->records())
                if (!r->root && r->tier != conv::Tier::file) r->dirty = true;
            hold_disk.store(true);
            std::thread go([this] {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                hold_disk.store(false);
            });
            st->save_all(false);
            go.join();
            st->wait_io();
            sync_chats();
            if (k % 3 == 2) op_restart();
            check_state();
            check_accounting();
        }
        if (fails != base) return;
        // no record nobody can free: every one goes - to its file or for good - and the seat is whole again
        g_op_name = "finish";
        disk_fail.store(false);
        disk_slow.store(false);
        st->save_all(false);
        st->wait_io();
        for (;;) {
            const auto rs = st->records();
            if (rs.empty()) break;
            st->drop(*rs.front());
        }
        CHECK(st->records().empty(), "every record can be freed");
        CHECK(seat.live_bytes == 0, "the seed ends with no memory left (%lld bytes live)", (long long) seat.live_bytes);
        CHECK(seat.double_free == 0, "the seed ends with no cell freed twice");
        std::error_code ec;
        if (fails == base) fs::remove_all(dir, ec);
        else std::printf("seed %llu failed - its folder is kept at %s\n", (unsigned long long) seed, dir.c_str());
    }
};

// ---- the slide edge, pinned apart from the seeds (pick_window keeps every seed's window past two units)

void slide_edge(const fs::path& root) {
    // A window of one unit: QFN's K/V pages are units of several cells and --kv-window takes any count, so a
    // window below two units is a configuration a user can reach.  The first grow slides the window a unit
    // down (here split 0 -> 32 at 16 cells); the next position's grow computes the same rounded split - the
    // shift falls to 0, copy_cells of nothing succeeds, the slide's loop steps by 0 and turns for ever: the
    // request hangs.  A thread runs the grow; five seconds without a return is the hang.
    g_op_name = "slide_edge";
    Toy toy = toy_spec(4);   // kv.unit = 16, no pinned part
    Seat seat;
    const fs::path dir = root / "slide-edge";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    conv::StoreConfig c;
    c.initial_cells = 16;
    c.max_cells = 64;
    c.resident = 1;
    c.keep = 8;
    c.dir = dir.string();
    c.identity = "store_stress_toy";
    c.host_step_cells = 16;
    c.point_every = 0;
    c.append = false;
    c.disk_free = [] { return 1ull << 40; };
    c.dir_keep_free = 0;
    c.readers = 1;
    c.window_cells = 16;   // one unit: the edge
    c.window_floor = 1;
    c.clock = [] { return Clock::time_point{} + std::chrono::seconds(10000); };
    c.recent_s = config::kRecentS;
    conv::Store st(toy.spec, seat, c);
    std::string err;
    conv::Record* r = st.create(1, err);
    CHECK(r != nullptr, "the edge chat is created: %s", err.c_str());
    if (!r) return;
    CHECK(st.ensure_cells(*r, 16, err), "the first grow at a one-unit window: %s", err.c_str());
    r->fed.assign(16, 7);
    CHECK(state_of(toy, *r, 0, true), "the tokens under the slid window are written");
    std::atomic<bool> done{false}, ok{false};
    std::thread grow([&] {
        ok.store(st.ensure_cells(*r, 17, err));
        done.store(true);
    });
    grow.detach();
    for (int i = 0; i < 50 && !done.load(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    if (!done.load()) {
        CHECK(false, "the slide hung: one position past a one-unit window never returns");
        std::fflush(nullptr);
        std::_Exit(1);   // (the spinning thread would eat a core for the rest of the run)
    }
    CHECK(ok.load(), "the chat one position past a one-unit window grows: %s", err.c_str());
    CHECK(r->cells >= 17 + 32, "the grown chat covers what it was asked for (%lld cells)", (long long) r->cells);
    CHECK(state_of(toy, *r, 0, false), "the slid window still holds what was written under it");
}

}  // namespace

int main(int argc, char** argv) {
    uint64_t n_seeds = 0, start = 1;
    bool off_suite = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--seeds") && i + 1 < argc) {
            n_seeds = std::strtoull(argv[++i], nullptr, 10);
            off_suite = true;
        } else if (!std::strcmp(argv[i], "--start") && i + 1 < argc) {
            start = std::strtoull(argv[++i], nullptr, 10);
        }
    }
    const fs::path root = std::string(STRESS_TEST_DIR) + "-" + std::to_string(TEST_GETPID());   // (two runs at once)
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);
    slide_edge(root);   // (the hang a one-unit window reaches: pinned apart from the seeds, and first)
    std::vector<uint64_t> seeds;
    if (off_suite) {
        for (uint64_t k = 0; k < n_seeds; ++k) seeds.push_back(start + k);
    } else {
        seeds = {8, 9, 10, 11, 12, 13, 14, 15, 17, 41};   // the fixed set: one per toy variant, and two that grow a file after an edit
    }
    const auto t0 = Clock::now();
    int run = 0, failed_seeds = 0;
    for (const uint64_t s : seeds) {
        if (!off_suite) {
            const double elapsed = std::chrono::duration<double>(Clock::now() - t0).count();
            if (elapsed > 15.0) {
                std::printf("store_stress_test: the suite's budget met after %d seeds (%.1f s)\n", run, elapsed);
                break;
            }
        }
        g_seed = s;
        const int base = fails;
        {
            Run r(s, root);
            r.run_all();
        }
        ++run;
        if (fails > base) {
            ++failed_seeds;
            if (!off_suite) break;
            if (failed_seeds >= 25) break;
        }
    }
    if (!fails) fs::remove_all(root, ec);
    std::printf("store_stress_test: %s (%d seeds)\n", fails ? "FAIL" : "ok", run);
    return fails ? 1 : 0;
}