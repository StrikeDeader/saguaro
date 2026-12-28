// app/model_host/tests/host_stress_test.cpp - the model host's loop under a seeded random mix (hunt-loop-143):
// 1-16 chats of short and long prompts, follow-up turns, cancels at any moment, card memory refused for reads
// and steps (for a few steps, for a while, for ever), failed calls, parked chats and pictures waiting on the
// synthetic tower - all on the toy family, on CPU, on the host seat and on the device seat over gpu::fake.
// Two seeds in three have steps and reads under way in lanes, with several prompts in one read call; in half of
// those three chats or more are refused for ever at once (host_loop_test's "never any room for several").
//
// After every run, each request must have exactly one end; every complete answer must equal toy_greedy of its
// prompt; the loop must be idle within a time bound; and the Store must be back at rest (no record busy, no
// save or fetch under way).  A seed that fails prints its seed, so a fault found out of the suite is replayable.
//
// Usage:
//   host_stress_test                 the suite's fixed seed set (finishes well under 20 s)
//   host_stress_test --seeds N       seeds 1..N (off-suite runs)
//   host_stress_test --range A B     seeds A..B-1
//   host_stress_test --seed S        one seed
#include "../host_plan.hpp"
#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"
#include "saguaro/sched/host_loop.hpp"
#include "toy_family.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#define TEST_GETPID() _getpid()
#else
#include <unistd.h>
#define TEST_GETPID() ::getpid()
#endif

namespace sm = saguaro::model;
using namespace saguaro;

namespace {

uint64_t g_seed = 0;
int g_fail = 0;
uint64_t g_refuse_seeds = 0;    // seeds whose model-level refusal actually fired (a path-coverage signal)
uint64_t g_refusals = 0;        // model-level reads/steps refused across the run
uint64_t g_joined = 0;          // parts that joined a read call under way
uint64_t g_shared_refusals = 0; // calls for three rows or more that were refused whole
uint64_t g_held_cancels = 0;    // cancels that came while three chats or more waited for memory
uint64_t g_held_turns = 0;      // ... and answered chats that came back then
uint64_t g_held_faults = 0;     // ... and reads or steps that failed then
#define CHECK(c)                                                                             \
    do {                                                                                     \
        if (!(c)) {                                                                          \
            std::fprintf(stderr, "FAIL seed %llu: %s:%d: %s\n",                              \
                         (unsigned long long) g_seed, __FILE__, __LINE__, #c);               \
            ++g_fail;                                                                        \
        }                                                                                    \
    } while (0)

// ---- one request, as the loop's events see it -------------------------------------------------------------------------

struct Req {
    int slot = -1;
    std::vector<int32_t> prompt;
    int64_t max_new = 0;
    int32_t stop = -1;
    std::string pictures;
    std::vector<int32_t> toks;
    std::string finish, error;
    int ends = 0;          // done() events for this request (exactly one: the hunt's first invariant)
    bool held = false;     // a waiting() event arrived
    bool open = true;      // not yet ended
    bool followed = false; // its chat's next turn is another request
};

struct Rec : sched::Events {
    std::vector<Req> reqs;
    std::map<int, int> open_of;   // slot -> the request's index (a slot holds at most one open request)
    std::string lost_msg;
    int stray_tokens = 0;         // a token that arrived with no open request on its slot
    int stray_dones = 0;          // a done() with no open request on its slot (a second end: the hunt's bug class)

    int open_idx(int slot) const {
        auto i = open_of.find(slot);
        return i == open_of.end() ? -1 : i->second;
    }
    void placed(int, const char*, const char*, int64_t) override {}
    void queued(int, bool) override {}
    void waiting(int slot, const char*) override {
        int i = open_idx(slot);
        if (i >= 0) reqs[i].held = true;
    }
    void read_progress(int, int64_t, int64_t, double, int64_t) override {}
    void read_done(int, int64_t, int64_t, double, double) override {}
    void token(int slot, int32_t tok) override {
        int i = open_idx(slot);
        if (i < 0) { ++stray_tokens; return; }
        reqs[i].toks.push_back(tok);
    }
    void done(int slot, int64_t, const char* finish, double, int64_t, int64_t) override {
        int i = open_idx(slot);
        if (i < 0) { ++stray_dones; return; }
        ++reqs[i].ends;
        reqs[i].finish = finish;
        reqs[i].open = false;
        open_of.erase(slot);
    }
    void failed(int slot, const std::string& m) override {
        int i = open_idx(slot);
        if (i >= 0) reqs[i].error = m;
    }
    void lost(const std::string& m) override { lost_msg = m; }
    void sent(const conv::Sent&) override {}

    int add(int slot, std::vector<int32_t> prompt, int64_t max_new, int32_t stop, std::string pictures) {
        Req r;
        r.slot = slot;
        r.prompt = std::move(prompt);
        r.max_new = max_new;
        r.stop = stop;
        r.pictures = std::move(pictures);
        reqs.push_back(std::move(r));
        open_of[slot] = (int) reqs.size() - 1;
        return (int) reqs.size() - 1;
    }
};

// ---- the seat's memory with switches (host_loop_test's Gate, trimmed to what the stress drives) -----------------------

struct Gate final : mem::PartMemory {
    std::unique_ptr<mem::PartMemory> m;
    bool short_ = false;      // every allocation refused (the shortfall the hold path waits behind)
    int bad_copies = 0;       // this many of the next copies fail
    size_t cap = SIZE_MAX;    // the card's bytes bounded (device seat only)
    size_t card = 0;
    std::map<void*, size_t> sizes;
    explicit Gate(std::unique_ptr<mem::PartMemory> x) : m(std::move(x)) {}
    void* alloc(int dev, size_t bytes) override {
        if (short_ || (dev >= 0 && (bytes > cap || card > cap - bytes))) return nullptr;
        void* p = m->alloc(dev, bytes);
        if (p && dev >= 0) card += sizes[p] = bytes;
        return p;
    }
    std::function<bool()> waits;   // work under way on the card needs the loop's thread: a free there would never return
    int hangs = 0;
    void release(void* p, int dev) override {
        if (dev >= 0) hangs += waits && waits();
        if (auto it = sizes.find(p); it != sizes.end()) card -= it->second, sizes.erase(it);
        m->release(p, dev);
    }
    bool copy(void* d, int dd, const void* s, int sd, size_t n) override {
        if (bad_copies > 0) return --bad_copies, false;
        if (toy::faults().lost) return false;
        return m->copy(d, dd, s, sd, n);
    }
    bool device_backed() const override { return m->device_backed(); }
    void mem_info(int dev, size_t* f, size_t* t) override { m->mem_info(dev, f, t); }
    const char* name() const override { return m->name(); }
};

// The shapes a real family's calls have; the toy alone has one lane and reads one prompt a call.
struct Shape {
    int lanes = 1, together = 1;
    bool beside = false, yields = false, whole = false;
    int asks = 0;        // a read lands after so many questions, a step after a quarter of them
    int over_after = 0;  // 0: a shared read's parts end with the call; else each is through after so many questions more
    bool joins = false;  // a call beside steps takes the parts that come, and goes on until all of them are through
    int cut = 0;         // 1 in `cut` parts of a shared read comes back stopped (0: none)
};

// The model over the toy.  It refuses a read or a step for card memory (Status::wait, the refused row named), as an
// engine does when a card's VRAM is gone: read_ended and begin_group then clear or renew the chat's hold.  With a Shape
// it also has steps and reads under way: what it was given is worked only at finish() / read_finish(), so it has to
// stand until then, and `wrong` counts what the host may not do.
struct RefusingModel final : sm::Model {
    std::unique_ptr<sm::Model> m;
    Shape sh;
    std::mt19937_64 rng;
    std::function<bool(uint64_t)> no_room;   // a conversation's id -> refuse its read and its step
    int refused_reads = 0, refused_steps = 0, refused_whole = 0, wrong = 0;

    struct Under {
        const sm::SeqView* rows;
        const int32_t* tokens;
        sm::StepShape shape;
        sm::StepOut* out;
        std::vector<uint64_t> convs;
        int asked = 0;
    };
    std::map<int, Under> under;
    std::deque<int> order;
    sm::StepShape largest{0, 0};
    bool reading = false, down = false;
    int asked = 0;
    const sm::SeqView* row_ = nullptr;
    std::span<const int32_t> chunk_;
    sm::ReadCtx* ctx_ = nullptr;
    std::span<ReadPart> parts;
    std::set<const ReadPart*> over;
    std::vector<ReadPart*> open;   // (a call others join)
    int joined = 0;
    std::vector<uint64_t> read_convs;
    const std::atomic<bool>* stop = nullptr;

    RefusingModel(std::unique_ptr<sm::Model> inner, Shape s, uint64_t seed) : m(std::move(inner)), sh(s), rng(seed) {}
    bool waits() const { return !down && (!under.empty() || reading); }
    bool stepping(uint64_t conv) const {
        return std::any_of(under.begin(), under.end(), [&](const auto& u) {
            return std::find(u.second.convs.begin(), u.second.convs.end(), conv) != u.second.convs.end();
        });
    }
    bool being_read(uint64_t conv) const { return reading && std::find(read_convs.begin(), read_convs.end(), conv) != read_convs.end(); }
    bool refuses(uint64_t conv) { return no_room && no_room(conv); }
    static sm::Status no_vram() { return sm::Status::wait("no VRAM for the rows (out of memory)"); }

    sm::Status bind(const BindInput& in) override { return m->bind(in); }
    int lanes() const override { return sh.lanes; }
    bool reads_beside() const override { return sh.beside; }
    bool reads_yield() const override { return sh.yields; }
    int reads_together() const override { return sh.together; }
    bool backs_whole_read() const override { return sh.whole; }
    void set_stop_flag(const std::atomic<bool>* f) override { stop = f; m->set_stop_flag(f); }
    sm::Status reserve(const sm::StepShape& s) override { return largest = s, m->reserve(s); }
    bool land() override { return down = true; }

    // a chunk's work; `n` tokens of it only where the host's flags or the draw end it early
    sm::Status work(const sm::SeqView& row, std::span<const int32_t> chunk, sm::ReadCtx& ctx, bool draw) {
        int64_t n = (int64_t) chunk.size();
        const bool ends = (stop && stop->load()) || (ctx.yield && ctx.yield->load());
        if (sh.together > 1 || sh.yields)
            if (ends || (draw && sh.cut > 0 && rng() % (uint64_t) sh.cut == 0)) n = (int64_t) (rng() % (uint64_t) n);
        if (n == (int64_t) chunk.size()) return m->prefill(row, chunk, ctx);
        sm::ReadCtx c = ctx;
        c.logits = nullptr;
        sm::Status s;
        if (n > 0) s = m->prefill(row, chunk.first((size_t) n), c);
        if (s.ok) s.stopped = true, s.done = n;
        return s;
    }
    sm::Status prefill(const sm::SeqView& row, std::span<const int32_t> chunk, sm::ReadCtx& ctx) override {
        wrong += reading || stepping(row.conv);
        if (refuses(row.conv)) return ++refused_reads, no_vram();
        return work(row, chunk, ctx, false);
    }
    sm::Status read_begin(const sm::SeqView& row, std::span<const int32_t> chunk, sm::ReadCtx& ctx) override {
        wrong += reading || stepping(row.conv) || !sh.beside;
        if (refuses(row.conv)) return ++refused_reads, no_vram();
        open.clear(), reading = true, down = false, asked = 0, row_ = &row, chunk_ = chunk, ctx_ = &ctx, parts = {}, read_convs = {row.conv};
        return {};
    }
    sm::Status read_begin(std::span<ReadPart> ps) override {
        wrong += reading || !sh.beside || ps.size() < (reads_join() && ps[0].ctx->decode_share >= 0 ? 1u : 2u) || (int) ps.size() > sh.together;
        std::vector<uint64_t> convs;
        for (ReadPart& p : ps) {
            wrong += stepping(p.row.conv) || std::find(convs.begin(), convs.end(), p.row.conv) != convs.end();
            convs.push_back(p.row.conv);
            if (refuses(p.row.conv)) ++refused_reads, p.st = no_vram();
        }
        if (std::none_of(ps.begin(), ps.end(), [](const ReadPart& p) { return p.st.ok; }))
            return refused_whole += ps.size() > 2, ps[0].st;
        reading = true, down = false, asked = 0, parts = ps, over.clear(), read_convs = convs, open.clear();
        if (reads_join() && ps[0].ctx->decode_share >= 0)
            for (ReadPart& p : ps)
                if (p.st.ok) open.push_back(&p);
        return {};
    }
    bool reads_join() const override { return sh.joins && sh.beside && sh.together > 1; }
    bool read_join(ReadPart& p) override {
        wrong += !reading || open.empty() || stepping(p.row.conv) || being_read(p.row.conv) || (int) (open.size() - over.size()) >= sh.together;
        std::erase_if(open, [&](ReadPart* x) { return over.count(x) > 0; });
        over.clear();
        if (open.empty() || rng() % 5 == 0 || refuses(p.row.conv)) return false;
        p.st = {};
        open.push_back(&p), read_convs.push_back(p.row.conv), ++joined;
        return true;
    }
    bool ends_now(const ReadPart& p) const { return (stop && stop->load()) || (p.ctx->yield && p.ctx->yield->load()); }
    bool read_landed() override {
        wrong += !reading, ++asked;
        if (open.empty()) return asked > sh.asks;
        for (const ReadPart* p : open)
            if (!over.count(p)) return ends_now(*p);
        return true;
    }
    bool read_part_over(ReadPart& p) override {
        wrong += !reading || (open.empty() && (&p < parts.data() || &p >= parts.data() + parts.size()));
        if (over.count(&p)) return true;
        if (!open.empty()) {
            if (std::find(open.begin(), open.end(), &p) == open.end() || ends_now(p) || rng() % (uint64_t) (sh.asks + 1) != 0) return false;
            over.insert(&p);
            std::erase(read_convs, p.row.conv);
            p.st = work(p.row, p.chunk, *p.ctx, false);
            return true;
        }
        if (!p.st.ok || sh.over_after == 0 || asked < sh.over_after * (int) (over.size() + 1)) return false;
        over.insert(&p);
        std::erase(read_convs, p.row.conv);
        p.st = work(p.row, p.chunk, *p.ctx, false);
        return true;
    }
    sm::Status read_finish() override {
        wrong += !reading;
        reading = false;
        if (!open.empty()) {
            parts = {};
            for (ReadPart* p : std::exchange(open, {}))
                if (!over.count(p)) p->st = work(p->row, p->chunk, *p->ctx, true);
            return {};
        }
        if (parts.empty()) return work(*row_, chunk_, *ctx_, false);
        for (ReadPart& p : std::exchange(parts, {}))
            if (p.st.ok && !over.count(&p)) p.st = work(p.row, p.chunk, *p.ctx, true);
        return {};
    }

    sm::Status decode(const sm::Step& s, sm::StepOut& out) override { return m->decode(s, out); }
    sm::Status begin(int lane, const sm::Step& s, sm::StepOut& out) override {
        for (int i = 0; i < (int) s.rows.size(); ++i)
            if (refuses(s.rows[(size_t) i].conv)) {
                ++refused_steps;
                out.refused = i;
                return no_vram();
            }
        wrong += lane < 0 || lane >= sh.lanes || under.count(lane) || s.shape.rows > largest.rows || s.shape.width > largest.width;
        Under u{s.rows.data(), s.tokens.data(), s.shape, &out, {}};
        for (const sm::SeqView& r : s.rows) wrong += stepping(r.conv) || being_read(r.conv), u.convs.push_back(r.conv);
        under[lane] = std::move(u), down = false;
        order.push_back(lane);
        return {};
    }
    bool landed(int lane) override {
        const auto u = under.find(lane);
        if (u == under.end()) return ++wrong, true;
        return ++u->second.asked > sh.asks / 4;
    }
    sm::Status finish(int lane) override {
        if (order.empty() || order.front() != lane) return ++wrong, sm::Status::fail("a step finished out of order");
        const Under u = under[lane];
        under.erase(lane);
        order.pop_front();
        sm::HandleSet hs;
        return m->decode({{u.rows, (size_t) u.shape.rows}, {u.tokens, (size_t) (u.shape.rows * u.shape.width)}, u.shape, {}, hs}, *u.out);
    }
    sm::spec::ModelDrafter* drafter() override { return m->drafter(); }
    sm::vision::Tower* tower() override { return m->tower(); }
};

// ---- the rig -----------------------------------------------------------------------------------------------

struct Rig {
    std::unique_ptr<Gate> mem;
    sm::ModelSpec spec;
    std::unique_ptr<RefusingModel> refuse;   // owns the wrapper (and the toy model inside it) when model refusal is on
    std::unique_ptr<sm::Model> toy;          // owns the toy model when it is not
    std::unique_ptr<conv::Store> store;
    Rec ev;
    std::unique_ptr<sched::HostLoop> loop;
    toy::SyntheticTower* tower = nullptr;

    sm::Model& model() { return refuse ? static_cast<sm::Model&>(*refuse) : *toy; }
    RefusingModel* refuse_model() { return refuse.get(); }

    Rig(bool device, const std::string& pack, int rows, int draft, int resident, int keep, std::string dir,
        int chunk, int64_t stuck_ms, int64_t retry_ms, bool wait_on_shortfall, bool model_refuse, Shape shape,
        std::function<void(conv::StoreConfig&, sched::HostConfig&)> set = {}) {
        mem = std::make_unique<Gate>(device ? mem::make_device_part_memory() : mem::make_host_part_memory());
        sm::ModelConfig cfg;
        cfg.pack = pack;
        spec = toy::describe(cfg);
        auto inner = toy::make(cfg);
        inner->bind({});
        if (model_refuse) refuse = std::make_unique<RefusingModel>(std::move(inner), shape, g_seed);
        else toy = std::move(inner);
        tower = toy::synth_tower(model());
        conv::StoreConfig sc;
        sc.initial_cells = 16;
        sc.max_cells = toy::kContext;
        sc.resident = resident;
        sc.keep = keep;
        sc.dir = dir;
        sc.dir_keep_free = 0;
        sc.identity = conv::spec_identity(spec, "toy");
        for (const sm::StatePart& p : spec.state) sc.part_dev.push_back(p.tiers == sm::Tier::host ? -1 : 0);
        sched::HostConfig hc;
        hc.rows = rows;
        hc.max_draft = draft;
        hc.chunk = chunk;
        hc.stuck_ms = stuck_ms;
        hc.retry_ms = retry_ms;
        hc.wait_on_shortfall = wait_on_shortfall;
        hc.head_dev = mem->device_backed() ? 0 : -1;
        hc.vision_dev = 0;
        hc.pic_idle_s = 0.05;
        hc.save_delay_s = 0.02;
        if (set) set(sc, hc);
        store = std::make_unique<conv::Store>(spec, *mem, sc);
        store->load_dir();
        if (refuse) mem->waits = [m = refuse.get()] { return m->waits(); };
        loop = std::make_unique<sched::HostLoop>(model(), spec, *store, *mem, hc, ev);
    }

    void submit(int slot, const std::vector<int32_t>& prompt, int64_t max_new, int32_t stop,
                const std::string& pictures = "") {
        sched::Submit s;
        s.slot = slot;
        s.prompt = prompt;
        s.max_new = max_new;
        s.params.greedy = true;
        s.params.temperature = 0.0f;
        if (stop >= 0) s.stop = {stop};
        s.pictures = pictures;
        loop->submit(std::move(s));
        ev.add(slot, prompt, max_new, stop, pictures);
    }

    int held() const {   // the chats whose request waits for memory, as far as its events say
        int n = 0;
        for (const auto& [slot, i] : ev.open_of) n += ev.reqs[(size_t) i].held;
        return n;
    }

    int answering() const {
        int n = 0;
        for (const auto& [slot, i] : ev.open_of) n += !ev.reqs[(size_t) i].toks.empty();
        return n;
    }

    // step until idle or the budget runs out; false when the budget ran out first (a hang)
    bool drain(int max_steps, double seconds, int64_t pause_us = 100) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < max_steps; ++i) {
            if (loop->idle() && !store->io_pending()) return true;
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > seconds) return false;
            if (!loop->step()) std::this_thread::sleep_for(std::chrono::microseconds(pause_us));
        }
        return loop->idle() && !store->io_pending();
    }
};

std::vector<int32_t> prompt_of(int seed, int n) {
    std::vector<int32_t> p;
    for (int i = 0; i < n; ++i) p.push_back((seed * 31 + i * 7) % toy::kVocab);
    return p;
}

std::vector<int32_t> cat(std::vector<int32_t> a, const std::vector<int32_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

bool is_prefix(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    return a.size() <= b.size() && std::equal(a.begin(), a.end(), b.begin());
}

// ---- the IMG1 blob's writer (host_pictures_test's, trimmed) -----------------------------------------------------------

struct Pic {
    int64_t start = -1;
    int width = 2, height = 2;
    std::vector<uint8_t> rgb;
};

void put32(std::vector<uint8_t>& b, uint32_t v) {
    b.push_back(v & 0xFF);
    b.push_back((v >> 8) & 0xFF);
    b.push_back((v >> 16) & 0xFF);
    b.push_back((v >> 24) & 0xFF);
}
void put64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back((uint8_t) (v >> (8 * i)));
}

void write_img1(const std::string& path, const std::vector<Pic>& pics) {
    std::vector<uint8_t> b;
    b.insert(b.end(), {'I', 'M', 'G', '1'});
    put32(b, (uint32_t) pics.size());
    for (const Pic& p : pics) {
        put64(b, (uint64_t) p.start);
        put32(b, (uint32_t) p.width);
        put32(b, (uint32_t) p.height);
        b.insert(b.end(), p.rgb.begin(), p.rgb.end());
    }
    FILE* f = std::fopen(path.c_str(), "wb");
    std::fwrite(b.data(), 1, b.size(), f);
    std::fclose(f);
}

Pic solid(int64_t start, int v) {
    Pic p;
    p.start = start;
    p.width = 2;
    p.height = 2;
    p.rgb.assign(2 * 2 * 3, (uint8_t) v);
    return p;
}

// ---- one seed --------------------------------------------------------------------------------------------------

struct Chat {
    std::vector<int32_t> prompt;
    int64_t max_new = 1;
    int32_t stop = -1;
    std::string blob;      // non-empty: a picture chat's IMG1 blob
    int submit_step = 0;
};

// The mix one seed draws: how many chats, their prompts, the refusals, the cancels, the failed calls, the
// pictures.  Every draw is a legitimate scenario - the loop must end each request exactly once, correctly.
void run_seed(uint64_t seed) {
    g_seed = seed;
    std::mt19937_64 rng(seed);
    auto ri = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    auto pick = [&](double p) { return std::uniform_real_distribution<double>(0.0, 1.0)(rng) < p; };

    const bool device = seed % 2 == 1;
    int n_chats = ri(1, 16);
    int rows = ri(1, 4);
    const int resident = ri(1, 4);
    const int keep = ri(1, 64);
    const int chunk = ri(7, 64);
    const int draft = ri(0, 3);
    const int64_t stuck_ms = ri(30, 130);
    const int64_t retry_ms = ri(2, 10);
    bool wait_on_shortfall = pick(0.5);
    const bool has_pic = pick(0.25);
    const bool use_dir = pick(0.33);
    bool model_refuse = pick(0.3);   // the model itself refuses reads/steps for card memory (Status::wait)

    // two seeds in three: steps and reads under way, several prompts a call (draws of their own: the rest of a seed's mix stays)
    std::mt19937_64 rng2(seed * 0x9E3779B97F4A7C15ull + 1);
    auto ri2 = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng2); };
    auto pick2 = [&](double p) { return std::uniform_real_distribution<double>(0.0, 1.0)(rng2) < p; };
    const bool shaped = seed % 3 != 0;
    // ... half of those: three chats or more, all refused for ever while they are read or answer, and all stay on the card
    const bool corner = shaped && pick2(0.5);
    Shape shape;
    int refuse_who = 0;   // 0: every chat, 1: every other one, 2: all but one, 3: by chance at each try
    std::vector<int> more_cancels;
    std::function<void(conv::StoreConfig&, sched::HostConfig&)> set;
    const int turn = shaped && pick2(0.4) ? toy::kVocab - 1 : -1;   // some chats start with one opening, read once
    if (shaped) {
        rows = ri2(2, 6);
        shape.lanes = ri2(1, 3);
        shape.together = pick2(0.8) ? ri2(2, 4) : 1;
        shape.beside = pick2(0.85);
        shape.yields = pick2(0.4);
        shape.whole = pick2(0.2);
        shape.asks = pick2(0.6) ? ri2(1, 12) : 0;
        shape.over_after = pick2(0.4) ? ri2(1, 4) : 0;
        shape.cut = pick2(0.3) ? ri2(2, 6) : 0;
        shape.joins = (seed / 3) % 2 == 0;
        wait_on_shortfall = pick2(0.2);
        refuse_who = pick2(0.5) ? 0 : ri2(1, 3);
        if (corner) {
            n_chats = std::max(n_chats, 4), rows = std::max(rows, 4);
            shape.together = std::max(shape.together, 3), shape.beside = true;
            wait_on_shortfall = false, refuse_who = 0;
        }
        const bool one_step = corner && pick2(0.7), homes = !one_step && pick2(0.3);   // (one step over all of them)
        const uint64_t ram = pick2(corner ? 0.2 : 0.5) ? 0 : pick2(corner ? 0.9 : 0.6) ? 1 : (uint64_t) 1 << 14;   // (0: every chat may pause in RAM, 1: none)
        const int on_card = corner || pick2(0.7) ? 8 : resident;
        const int group_min = one_step ? 6 : ri2(1, 3), read_turn = ri2(8, 60), alone_over = ri2(8, 400), lone_chunk = pick2(0.3) ? ri2(32, 300) : 0;
        const double starve = pick2(0.3) ? 0.002 : 20, idle_give = pick2(0.2) ? 0.01 : 0, share = pick2(0.8) ? 1.0 : 0.3;
        set = [=](conv::StoreConfig& sc, sched::HostConfig& hc) {
            sc.keep_bytes = ram;
            sc.resident = on_card;
            hc.keep_lanes = homes;
            hc.group_min = group_min;
            hc.read_turn = read_turn;
            hc.read_alone_over = alone_over;
            hc.lone_chunk = lone_chunk;
            hc.read_starve_s = starve;
            hc.idle_give_s = idle_give;
            hc.decode_share = share;
            hc.turn_token = turn;
            hc.root_min = 8;
        };
    }
    const bool refuse_seed = corner || (shaped ? pick2(0.6) : model_refuse);
    model_refuse = model_refuse || shaped;   // (the wrapper carries the shape)

    const std::string pack = has_pic ? "toy-pic" : "toy";
    const std::string dir = use_dir
                                ? (std::filesystem::temp_directory_path() /
                                   ("host_stress_test-dir-" + std::to_string(TEST_GETPID()) + "-" + std::to_string(seed))).string()
                                : "";
    if (use_dir) std::filesystem::remove_all(dir);

    Rig r(device, pack, rows, draft, resident, keep, dir, chunk, stuck_ms, retry_ms, wait_on_shortfall, model_refuse, shape, set);

    // the chats' prompts
    std::vector<Chat> chats;
    for (int i = 0; i < n_chats; ++i) {
        Chat c;
        const bool pic_chat = has_pic && pick(0.35);
        if (pic_chat) {
            const auto head = prompt_of((int) (seed * 100 + i), ri(4, 20));
            const auto tail = prompt_of((int) (seed * 200 + i), ri(0, 10));
            c.prompt = cat(cat(head, std::vector<int32_t>(4, 200 + (int) (seed % 50))), tail);
            c.blob = (std::filesystem::temp_directory_path() /
                      ("host_stress_test-" + std::to_string(TEST_GETPID()) + "-" + std::to_string(seed) + "-" + std::to_string(i) + ".img1")).string();
            write_img1(c.blob, {solid(10, ri(1, 255))});
        } else {
            const int n = pick(2.0 / 3.0) ? ri(4, 40) : ri(200, 900);
            c.prompt = prompt_of((int) (seed * 1000 + i), n);
            if (turn >= 0 && pick2(0.6)) {   // <turn> role .. <turn> another role ..: the opening is every such chat's
                std::vector<int32_t> open = cat({turn, 1}, std::vector<int32_t>((size_t) (20 + seed % 60), 3));
                c.prompt = cat(cat(open, {turn, 2}), c.prompt);
            }
        }
        c.max_new = ri(1, 40);
        if (shaped) c.max_new += corner ? 60 : ri2(0, 80);
        c.max_new = std::min<int64_t>(c.max_new, toy::kContext - 2 - (int64_t) c.prompt.size());   // (else the context ends it)
        if (pick(0.2) && c.max_new > 2) {   // a stop token from the expected continuation: a "stop" end
            const auto g = toy::toy_greedy(c.prompt, (int) c.max_new);
            c.stop = g[ri(0, (int) g.size() - 1)];
        }
        c.submit_step = (int) ((int64_t) i * 800 / n_chats) + ri(0, 40);
        chats.push_back(std::move(c));
    }

    // the injections' moments
    const int phase_a = 800 + ri(0, 2200);
    if (corner || (shaped && pick2(0.7)))   // the chats come close together: several are read, wait and step at once
        for (Chat& c : chats) c.submit_step = ri2(0, 60);
    std::stable_sort(chats.begin(), chats.end(), [](const Chat& a, const Chat& b) { return a.submit_step < b.submit_step; });
    const int refusal_kind = corner ? 0 : ri(0, 4);   // 0: none, 1: a window, 2: a longer window, 3: for ever
    int short_on = -1, short_off = -1;   // -1: never; short_off -1 inside a run: for ever
    if (refusal_kind == 1) {
        short_on = ri(0, phase_a);
        short_off = short_on + ri(10, 150);
    } else if (refusal_kind == 2) {
        short_on = ri(0, phase_a);
        short_off = short_on + ri(400, 1500);
    } else if (refusal_kind == 3) {
        short_on = ri(0, phase_a);
    }
    int cap_on = -1, cap_off = -1;
    if (device && refusal_kind != 0 && pick(0.5)) {
        cap_on = ri(0, phase_a);
        cap_off = pick(0.5) ? cap_on + ri(100, 800) : -1;
    }
    int mr_on = -1, mr_off = -1;   // the model-level refusal's window (-1: never; mr_off -1 inside a run: for ever)
    if (refuse_seed) {
        mr_on = ri(0, phase_a / 2);
        mr_off = pick(0.4) ? mr_on + ri(30, 600) : -1;
        if (shaped && pick2(0.8)) mr_on = pick2(0.5) ? ri2(0, 20) : ri2(0, 150), mr_off = mr_off < 0 ? -1 : mr_on + ri2(30, 600);
    }
    // ... or from the moment so many chats answer at once: a step over all of them is refused row by row
    int mr_when = 0;
    const int mr_len = corner || mr_off < 0 ? -1 : mr_off - mr_on;
    if (corner) mr_off = -1;
    if (shaped && refuse_seed && pick2(corner ? 0.8 : 0.6)) mr_when = ri2(corner ? 3 : 2, std::max(3, std::min(rows, n_chats))), mr_on = mr_off = -1;
    std::mt19937_64 rng3(seed + 7);
    const std::function<bool(uint64_t)> refusal = [&rng3, refuse_who](uint64_t conv) {
        return refuse_who == 0 || (refuse_who == 1 && conv % 2 == 0) || (refuse_who == 2 && conv != 1) || (refuse_who == 3 && rng3() % 10 < 7);
    };
    if (shaped && pick2(0.6))
        for (int i = ri2(1, 5); i > 0; --i) more_cancels.push_back(ri2(0, phase_a));
    const int held_fault = shaped && pick2(0.4) ? ri2(0, phase_a) : -1;   // from here on: a fault as soon as three chats wait
    bool fault_given = false;
    const int cancel_step = pick(0.8) ? ri(0, phase_a) : -1;
    const int cancel_slot = cancel_step >= 0 ? ri(0, n_chats - 1) : -1;
    const int read_fail_step = pick(0.5) ? ri(0, phase_a) : -1;
    const int bad_copy_step = pick(0.3) ? ri(0, phase_a) : -1;
    const bool decode_fail = pick(0.2);
    const bool tower_fail = has_pic && pick(0.15);

    if (decode_fail) toy::faults().fail_at = 1;
    if (tower_fail && r.tower) r.tower->fail_msg = "toy: the encode failed (stress)";
    if (has_pic && r.tower) r.tower->hold_ms = ri(0, 15);

    // a cleanly answered chat's next turn: its state, its pictures, its whole history
    auto next_turn = [&](size_t i, auto& ri, auto& pick) {
        Req& q = r.ev.reqs[i];
        std::vector<int32_t> p2 = cat(cat(q.prompt, q.toks), prompt_of((int) (seed * 10 + i), ri(1, 20)));
        if ((int64_t) p2.size() > toy::kContext - 24) return false;
        const int64_t max_new = ri(1, 20);
        int32_t stop = -1;
        if (pick(0.2) && max_new > 2) {
            const auto g = toy::toy_greedy(p2, (int) max_new);
            stop = g[ri(0, (int) g.size() - 1)];
        }
        const int slot = q.slot;
        const std::string pictures = q.pictures;
        q.followed = true;   // (submit() adds to reqs: q is gone after it)
        r.submit(slot, p2, max_new, stop, pictures);
        return true;
    };
    auto may_follow = [&](size_t i) {
        const Req& q = r.ev.reqs[i];
        return q.ends == 1 && !q.open && !q.followed && (q.finish == "length" || q.finish == "stop");
    };
    int early_turns = shaped && pick2(0.5) ? ri2(1, 6) : 0;   // so many come while the mix runs: parked chats wait beside the refused

    // phase A: the mix runs - chats arrive, the injections fire, the loop steps
    int next_chat = 0;
    const auto a0 = std::chrono::steady_clock::now();
    for (int s = 0; s < phase_a; ++s) {
        while (next_chat < (int) chats.size() && chats[next_chat].submit_step <= s) {
            const Chat& c = chats[next_chat];
            r.submit(next_chat, c.prompt, c.max_new, c.stop, c.blob);
            ++next_chat;
        }
        if (s == short_on) r.mem->short_ = true;
        if (short_off >= 0 && s == short_off) r.mem->short_ = false;
        if (device && s == cap_on) r.mem->cap = r.mem->card;
        if (device && cap_off >= 0 && s == cap_off) r.mem->cap = SIZE_MAX;
        if (mr_when > 0 && r.answering() >= mr_when) mr_when = 0, mr_on = s, mr_off = mr_len < 0 ? -1 : s + mr_len;
        if (s == mr_on && r.refuse_model()) r.refuse_model()->no_room = refusal;
        if (mr_off >= 0 && s == mr_off && r.refuse_model()) r.refuse_model()->no_room = nullptr;
        if (s == cancel_step && r.ev.open_idx(cancel_slot) >= 0) r.loop->cancel(cancel_slot);
        for (const int at : more_cancels)
            if (at == s && !r.ev.open_of.empty()) {
                g_held_cancels += r.held() > 2;
                r.loop->cancel(std::next(r.ev.open_of.begin(), ri2(0, (int) r.ev.open_of.size() - 1))->first);
            }
        if (held_fault >= 0 && s >= held_fault && !fault_given && r.held() > 2) {
            fault_given = true, ++g_held_faults;
            if (pick2(0.5)) toy::faults().read = true;
            else r.mem->bad_copies = 1;
        }
        if (early_turns > 0 && s % 16 == 0)
            for (size_t i = 0; i < r.ev.reqs.size(); ++i)
                if (may_follow(i) && pick2(0.3)) {
                    g_held_turns += r.held() > 2;
                    if (next_turn(i, ri2, pick2)) --early_turns;
                    break;
                }
        if (s == read_fail_step) toy::faults().read = true;
        if (s == bad_copy_step) r.mem->bad_copies = 1;
        if (!r.loop->step()) std::this_thread::sleep_for(std::chrono::microseconds(50));
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - a0).count() > 3.0) break;
    }
    while (next_chat < (int) chats.size()) {   // the wall clock cut the phase short: the rest still run
        const Chat& c = chats[next_chat];
        r.submit(next_chat, c.prompt, c.max_new, c.stop, c.blob);
        ++next_chat;
    }

    // a refusal that never ends: every request must still get its end (the stuck clock), before anything is cleared
    const bool short_for_ever = short_on >= 0 && short_off < 0, cap_for_ever = cap_on >= 0 && cap_off < 0;
    const bool model_for_ever = mr_on >= 0 && mr_off < 0;
    if (!wait_on_shortfall && (short_for_ever || cap_for_ever || model_for_ever)) {
        if (short_for_ever) r.mem->short_ = true;
        if (model_for_ever) r.refuse_model()->no_room = refusal;
        if (r.tower) r.tower->gate_open = true;
        // (past the retry time, as beside real steps: the waiting chats then come due together, in one call)
        CHECK(r.drain(400000, 8.0, corner ? (retry_ms + 1) * 1000 : 100));
    }

    // the faults clear; the loop must drain - a row that never does is the hang the hunt is for
    r.mem->short_ = false;
    r.mem->cap = SIZE_MAX;
    r.mem->bad_copies = 0;
    if (r.refuse_model()) r.refuse_model()->no_room = nullptr;
    toy::faults() = toy::Faults{};
    if (r.tower) {
        r.tower->fail_msg.clear();
        r.tower->gate_open = true;
    }
    CHECK(r.drain(60000, 8.0));

    // follow-up turns: the cleanly answered chats continue (their state, their pictures, their whole history)
    bool followed = false;
    const size_t n0 = r.ev.reqs.size();
    for (size_t i = 0; i < n0; ++i)
        if (may_follow(i) && pick(0.5)) followed |= next_turn(i, ri, pick);
    if (followed) CHECK(r.drain(60000, 8.0));

    // the invariants: exactly one end per request; complete answers whole; the loop at rest; the Store at rest
    CHECK(r.ev.stray_tokens == 0);
    CHECK(r.ev.stray_dones == 0);
    for (size_t i = 0; i < r.ev.reqs.size(); ++i) {
        const Req& q = r.ev.reqs[i];
        CHECK(q.ends == 1);
        if (q.open) {
            CHECK(false);   // never ended: the hang
            continue;
        }
        const auto want = toy::toy_greedy(q.prompt, (int) q.max_new, q.stop);
        if (q.finish == "length") {
            CHECK(q.toks == want && (int64_t) q.toks.size() == q.max_new);
        } else if (q.finish == "stop") {
            CHECK(q.stop >= 0 && q.toks == want && (int64_t) q.toks.size() <= q.max_new &&
                  !q.toks.empty() && q.toks.back() == q.stop);
        } else if (q.finish == "cancel" || q.finish == "error" || q.finish == "memory") {
            CHECK(is_prefix(q.toks, want));
        } else {
            CHECK(false);   // an end the loop does not know
        }
    }
    CHECK(r.loop->idle());
    CHECK(r.mem->hangs == 0);
    CHECK(!r.refuse_model() || r.refuse_model()->wrong == 0);
    bool at_rest = !r.store->io_pending();
    for (conv::Record* rec : r.store->records())
        at_rest = at_rest && !rec->busy && !rec->save && !rec->fetch;
    CHECK(at_rest);

    if (r.refuse_model()) {   // a path-coverage signal: the model-level refusal did fire for this seed
        const uint64_t n = (uint64_t) r.refuse_model()->refused_reads + (uint64_t) r.refuse_model()->refused_steps;
        g_refusals += n;
        g_shared_refusals += (uint64_t) r.refuse_model()->refused_whole;
        g_joined += (uint64_t) r.refuse_model()->joined;
        if (n > 0) ++g_refuse_seeds;
    }

    // the seed's files
    for (const Chat& c : chats)
        if (!c.blob.empty()) std::filesystem::remove(c.blob);
    if (use_dir) std::filesystem::remove_all(dir);
    toy::faults() = toy::Faults{};
}

// ---- the suite's fixed seed set and the off-suite runners ---------------------------------------------------------------------------------

int run_range(uint64_t lo, uint64_t hi) {
    int before = g_fail;
    for (uint64_t s = lo; s < hi; ++s) {
        const int f0 = g_fail;
        run_seed(s);
        if (g_fail > f0) std::fprintf(stderr, "host_stress_test: seed %llu failed\n", (unsigned long long) s);
    }
    return g_fail - before;
}

void print_coverage() {   // (a REPORT signal: the model-level refusal path - where the double-clear hang lived - ran)
    std::fprintf(stderr, "host_stress_test: model-level refusals fired in %llu seeds (%llu refused reads/steps)\n",
                 (unsigned long long) g_refuse_seeds, (unsigned long long) g_refusals);
    std::fprintf(stderr, "host_stress_test: %llu calls for three rows or more refused whole; while three or more waited: %llu cancels, %llu faults, %llu chats back\n",
                 (unsigned long long) g_shared_refusals, (unsigned long long) g_held_cancels, (unsigned long long) g_held_faults, (unsigned long long) g_held_turns);
    std::fprintf(stderr, "host_stress_test: %llu parts joined a read call under way\n", (unsigned long long) g_joined);
}

}  // namespace

int main(int argc, char** argv) {
    uint64_t lo = 1, hi = 41;   // the suite's fixed set: seeds 1..40 (kept well under 20 s)
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--seeds") && i + 1 < argc) {
            lo = 1;
            hi = strtoull(argv[++i], nullptr, 10) + 1;
        } else if (!strcmp(argv[i], "--range") && i + 2 < argc) {
            lo = strtoull(argv[++i], nullptr, 10);
            hi = strtoull(argv[++i], nullptr, 10);
        } else if (!strcmp(argv[i], "--seed") && i + 1 < argc) {
            lo = hi = strtoull(argv[++i], nullptr, 10);
            ++hi;
        }
    }
    const int fails = run_range(lo, hi);
    print_coverage();
    if (fails) {
        std::fprintf(stderr, "host_stress_test: %d failures (seeds %llu..%llu)\n", fails,
                     (unsigned long long) lo, (unsigned long long) (hi - 1));
        return 1;
    }
    std::fprintf(stderr, "host_stress_test: OK (seeds %llu..%llu)\n", (unsigned long long) lo,
                 (unsigned long long) (hi - 1));
    return 0;
}